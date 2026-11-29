// test_session.cpp — persistence must survive a killed process without
// losing the conversation, and must refuse to silently start over.

#include "winnex/session.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int failures = 0;
fs::path directory;

void check(bool condition, const char* what) {
    if (condition) {
        std::printf("  ok    %s\n", what);
    } else {
        std::printf("  FAIL  %s\n", what);
        ++failures;
    }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

winnex::SessionState sample() {
    winnex::SessionState state;
    state.messages.push_back(
        winnex::Message::user({winnex::ContentBlock::make_text("first question")}));
    state.messages.push_back(
        winnex::Message::assistant({winnex::ContentBlock::make_text("first answer")}));
    state.input_tokens = 100;
    state.output_tokens = 50;
    state.cache_read_tokens = 900;
    return state;
}

void test_roundtrip() {
    section("round trip");

    const auto original = sample();
    winnex::save_session("roundtrip", original);

    const auto loaded = winnex::load_session("roundtrip");
    check(loaded.messages.size() == 2, "both messages survive");
    check(loaded.messages[0].flat_text() == "first question", "user text preserved");
    check(loaded.messages[1].flat_text() == "first answer", "assistant text preserved");
    check(loaded.input_tokens == 100, "input tokens preserved");
    check(loaded.cache_read_tokens == 900, "cache tokens preserved");
}

void test_absent_session_is_empty_not_an_error() {
    section("absent session");

    const auto state = winnex::load_session("never-created");
    check(state.empty(), "an absent session is empty, not an exception");
}

void test_corrupt_session_is_an_error() {
    section("corrupt session");

    // A broken line in the middle means the file is not a session; starting
    // over would discard history the caller asked to continue.
    std::ofstream out(winnex::session_path("corrupt"));
    out << "{\"message\":{\"role\":\"user\",\"content\":\"ok\"}}\n";
    out << "this is not json\n";
    out << "{\"message\":{\"role\":\"user\",\"content\":\"more\"}}\n";
    out.close();

    bool threw = false;
    try {
        winnex::load_session("corrupt");
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "corruption in the middle is reported");
}

void test_truncated_tail_is_tolerated() {
    section("truncated tail");

    // A process killed mid-write leaves a partial last line. That is the
    // damage this format is chosen to survive.
    std::ofstream out(winnex::session_path("truncated"));
    out << "{\"message\":{\"role\":\"user\",\"content\":\"complete\"}}\n";
    out << "{\"message\":{\"role\":\"assis";
    out.close();

    bool threw = false;
    winnex::SessionState state;
    try {
        state = winnex::load_session("truncated");
    } catch (const std::exception&) {
        threw = true;
    }
    check(!threw, "a truncated final line does not fail the load");
    check(state.messages.size() == 1, "the complete message is kept");
}

void test_sanitises_the_id() {
    section("id sanitisation");

    // Checked on the filename, not the whole path: the directory itself is
    // under /tmp and may legitimately contain any substring.
    const std::string escaped = winnex::session_path("../../etc/passwd");
    const std::string filename = fs::path(escaped).filename().string();

    check(filename.find("..") == std::string::npos, "the filename holds no traversal");
    check(filename.find('/') == std::string::npos, "the filename is a single component");
    check(fs::path(escaped).parent_path() == directory, "path stays inside the directory");

    // The sanitised name must still be usable, not an empty string.
    check(!filename.empty() && filename != ".jsonl", "a name survives sanitisation");
}

// Regression: replacing every unsafe character with '_' is not injective.
// Measured on this machine, "projeto/alpha", "projeto:alpha", "projeto alpha"
// and "projeto_alpha" all became "projeto_alpha.jsonl" — four distinct tasks
// sharing, and overwriting, one conversation.
void test_distinct_ids_never_share_a_file() {
    section("distinct ids get distinct files");

    const char* ids[] = {"projeto/alpha", "projeto:alpha", "projeto alpha",
                         "projeto_alpha", "a/b/c",          "a_b_c",
                         "../etc/passwd", ".._.._etc_passwd"};
    const int count = static_cast<int>(sizeof(ids) / sizeof(ids[0]));

    std::vector<std::string> paths;
    for (int i = 0; i < count; ++i) paths.push_back(winnex::session_path(ids[i]));

    bool all_distinct = true;
    for (int i = 0; i < count && all_distinct; ++i) {
        for (int j = i + 1; j < count; ++j) {
            if (paths[i] == paths[j]) all_distinct = false;
        }
    }
    check(all_distinct, "eight different ids produce eight different paths");

    // The same id must still map to the same path, or resuming breaks.
    check(winnex::session_path("projeto/alpha") == paths[0],
          "the same id maps to the same path every time");

    // And the readable part must still be there: a digest alone would make
    // the store impossible to inspect by hand.
    const std::string filename = fs::path(paths[0]).filename().string();
    check(filename.find("projeto_alpha") == 0, "the name stays readable");

    // Nothing may escape the directory, whatever the id.
    for (int i = 0; i < count; ++i) {
        if (fs::path(paths[i]).parent_path() != directory) {
            check(false, "every path stays inside the session directory");
            return;
        }
    }
    check(true, "every path stays inside the session directory");
}

// A session saved under one id must be found by that same id, and must not be
// found under a lookalike.
void test_sessions_do_not_collide() {
    section("two sessions with lookalike ids");

    winnex::SessionState one;
    one.messages.push_back(
        winnex::Message::user({winnex::ContentBlock::make_text("sessao barra")}));
    winnex::save_session("projeto/alpha", one);

    winnex::SessionState two;
    two.messages.push_back(
        winnex::Message::user({winnex::ContentBlock::make_text("sessao dois pontos")}));
    winnex::save_session("projeto:alpha", two);

    const auto back_one = winnex::load_session("projeto/alpha");
    const auto back_two = winnex::load_session("projeto:alpha");

    check(back_one.messages.size() == 1, "the first session loads");
    check(back_two.messages.size() == 1, "the second session loads");
    check(back_one.messages.at(0).flat_text() == "sessao barra",
          "the first session kept its own content");
    check(back_two.messages.at(0).flat_text() == "sessao dois pontos",
          "the second session kept its own content, not the first one's");
}

void test_overwrite_is_atomic() {
    section("atomic overwrite");

    winnex::save_session("atomic", sample());
    auto second = sample();
    second.messages.push_back(
        winnex::Message::user({winnex::ContentBlock::make_text("third")}));
    winnex::save_session("atomic", second);

    check(winnex::load_session("atomic").messages.size() == 3, "second write replaced the first");

    // The temporary file must not linger.
    bool leftovers = false;
    for (const auto& entry : fs::directory_iterator(directory)) {
        if (entry.path().string().find(".tmp") != std::string::npos) leftovers = true;
    }
    check(!leftovers, "no temporary file is left behind");
}

void test_delete() {
    section("delete");

    winnex::save_session("gone", sample());
    winnex::delete_session("gone");
    check(winnex::load_session("gone").empty(), "deleted session is absent");
}

void test_thinking_survives() {
    section("block types survive");

    winnex::SessionState state;
    state.messages.push_back(winnex::Message::assistant(
        {winnex::ContentBlock::make_thinking("why", "sig-1"),
         winnex::ContentBlock::make_tool_use("c1", "Read", {{"file_path", "/x"}})}));
    winnex::save_session("blocks", state);

    const auto loaded = winnex::load_session("blocks");
    check(loaded.messages.size() == 1, "message count");
    check(loaded.messages[0].content.size() == 2, "both blocks survive");
    check(loaded.messages[0].content[0].signature == "sig-1", "thinking signature survives");
    check(loaded.messages[0].content[1].tool_name == "Read", "tool_use survives");
}

}  // namespace

int main() {
    directory = fs::temp_directory_path() / ("winnex_session_" + std::to_string(::getpid()));
    fs::create_directories(directory);
    ::setenv("WNNEX_SESSION_DIR", directory.c_str(), 1);

    test_roundtrip();
    test_absent_session_is_empty_not_an_error();
    test_corrupt_session_is_an_error();
    test_truncated_tail_is_tolerated();
    test_sanitises_the_id();
    test_distinct_ids_never_share_a_file();
    test_sessions_do_not_collide();
    test_overwrite_is_atomic();
    test_delete();
    test_thinking_survives();

    fs::remove_all(directory);
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
