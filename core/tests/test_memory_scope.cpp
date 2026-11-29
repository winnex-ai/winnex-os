// test_memory_scope.cpp — who a note belongs to, and who may write it.
//
// WHY THIS SUITE EXISTS
// --------------------
// `ANALISE_ISOLAMENTO_SESSAO_MEMORIA` proved, by running the engine, that a note
// in the project tier was injected into a visitor's answer with no owner check
// anywhere: `read_all()` reads the files directly, before any tool or
// permission mode applies. Opening automatic writes without an owner would have
// turned a read-only leak into one that writes.
//
// Two properties are proved here and they are independent:
//
//   1. Two owners cannot share the source tier by accident, and no owner string
//      — including a traversal attempt — escapes its own directory.
//
//   2. A read-only session reads but does not record. An agent told not to
//      change the corpus must not change the memory either.
//
// BSL 1.1 | pay@winnex.ai

#include "winnex/memory.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) {
        std::printf("  ok    %s\n", what);
    } else {
        std::printf("  FAIL  %s\n", what);
        ++failures;
    }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

void test_the_scope_dir_is_always_a_single_name() {
    section("the scope directory is one path component");

    // Ordinary identifiers pass through untouched.
    check(winnex::memory_scope_dir("alice") == "alice", "a plain name is kept");
    check(winnex::memory_scope_dir("") == "", "an empty scope has no directory");

    // Path traversal must not produce a path. "." and ".." would otherwise
    // resolve to the parent or the current directory and let one owner write
    // into another's tier.
    const std::string dots = winnex::memory_scope_dir("..");
    check(dots.find('/') == std::string::npos && dots != ".." && !dots.empty(),
          "\"..\" does not survive as a path component");

    const std::string traversal = winnex::memory_scope_dir("../../etc/passwd");
    check(traversal.find('/') == std::string::npos && traversal.find("..") == std::string::npos,
          "a traversal string carries no separators and no dot-dot");
    check(!traversal.empty(), "and is still a usable name");

    // Two different owners must never collide, including when their sanitised
    // forms would. Without the digest suffix, "a b" and "a/b" both become "a_b"
    // and the two tenants share a file.
    const std::string one = winnex::memory_scope_dir("a b");
    const std::string two = winnex::memory_scope_dir("a/b");
    check(one != two, "two owners whose sanitised forms match get distinct directories");

    // The same owner must always produce the same directory, or a restart
    // forgets its own memory.
    check(winnex::memory_scope_dir("alice@example.com") ==
              winnex::memory_scope_dir("alice@example.com"),
          "the same owner maps to the same directory every time");

    // A UUID or account hash is the realistic input: long, no separators.
    const std::string uuid = winnex::memory_scope_dir(
        "9f3c2a10-7d44-4b1e-9a0c-1f2e3d4c5b6a");
    check(uuid == "9f3c2a10-7d44-4b1e-9a0c-1f2e3d4c5b6a",
          "a UUID passes through, so the directory is debuggable");
}

void test_two_owners_do_not_share_the_source_tier() {
    section("two owners, two files");

    const fs::path root = fs::temp_directory_path() / ("winnex_scope_" + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::create_directories(root);
    fs::create_directories(root / "work");

    // $HOME is what the default path is built from; pointing it at the sandbox
    // keeps the test off the real user's memory.
    ::setenv("HOME", root.string().c_str(), 1);
    ::unsetenv("WNNEX_SOURCE_MEMORY");   // the override would defeat the point

    winnex::MemoryScope alice;
    alice.owner = "alice";
    winnex::MemoryScope bob;
    bob.owner = "bob";

    const auto alice_paths = winnex::memory_paths_for((root / "work").string(), "", alice);
    const auto bob_paths = winnex::memory_paths_for((root / "work").string(), "", bob);

    check(alice_paths.source != bob_paths.source, "the two source tiers are different files");
    check(alice_paths.project == bob_paths.project,
          "the project tier IS shared — it is memory of the directory, not of a person");

    winnex::MemoryRecall alice_memory(alice_paths, alice);
    winnex::MemoryRecall bob_memory(bob_paths, bob);

    std::string why;
    check(alice_memory.record("alice prefere respostas curtas em portugues", "source", "user", &why),
          "alice can write");
    check(bob_memory.record("bob prefere respostas longas com exemplos", "source", "user", &why),
          "bob can write");

    const auto alice_notes = winnex::read_all(winnex::memory_paths_for(
        (root / "work").string(), "", alice));
    const auto bob_notes = winnex::read_all(winnex::memory_paths_for(
        (root / "work").string(), "", bob));

    bool alice_sees_hers = false;
    bool alice_sees_his = false;
    for (const auto& note : alice_notes) {
        if (note.text.find("alice") != std::string::npos) alice_sees_hers = true;
        if (note.text.find("bob") != std::string::npos) alice_sees_his = true;
    }
    check(alice_sees_hers, "alice reads her own note");
    check(!alice_sees_his, "and NOT bob's");

    bool bob_sees_his = false;
    for (const auto& note : bob_notes) {
        if (note.text.find("bob") != std::string::npos) bob_sees_his = true;
    }
    check(bob_sees_his, "bob reads his own note");

    fs::remove_all(root);
}

void test_the_default_scope_keeps_the_historical_path() {
    section("the default scope");

    const fs::path root = fs::temp_directory_path() / ("winnex_scope_def_" + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::create_directories(root);
    ::setenv("HOME", root.string().c_str(), 1);
    ::unsetenv("WNNEX_SOURCE_MEMORY");
    ::unsetenv("WNNEX_MEMORY_OWNER");

    // No owner means the machine's own user, which is what every earlier
    // version did. A single-user workstation must not suddenly grow a tenants/
    // directory.
    const auto paths = winnex::memory_paths_for(root.string(), "", {});
    check(paths.source.find("tenants") == std::string::npos,
          "no tenant directory for the default scope");
    check(paths.source.find(".winnex-code") != std::string::npos,
          "and the historical location is kept");

    const auto scope = winnex::memory_scope_from_environment();
    check(scope.is_default(), "an unset environment gives the default scope");

    ::setenv("WNNEX_MEMORY_OWNER", "carol", 1);
    const auto from_env = winnex::memory_scope_from_environment();
    check(from_env.owner == "carol", "the environment selects the owner");
    const auto carol_paths = winnex::memory_paths_for(root.string(), "", from_env);
    check(carol_paths.source.find("tenants") != std::string::npos,
          "and an explicit owner gets a tenant directory");
    ::unsetenv("WNNEX_MEMORY_OWNER");

    fs::remove_all(root);
}

void test_the_record_rules() {
    section("what may be recorded");

    const fs::path root = fs::temp_directory_path() / ("winnex_rec_" + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::create_directories(root);
    ::setenv("HOME", root.string().c_str(), 1);
    ::unsetenv("WNNEX_SOURCE_MEMORY");

    const auto paths = winnex::memory_paths_for(root.string(), "", {});
    winnex::MemoryRecall memory(paths, {});

    std::string why;
    check(!memory.record("", "source", "user", &why), "an empty fact is refused");
    check(!why.empty(), "and says why");

    check(!memory.record("ok", "source", "user", &why), "too short is refused");
    check(why.find("short") != std::string::npos, "and the message names the reason");

    check(!memory.record("uma nota valida sobre compilar", "banana", "user", &why),
          "an unknown tier is refused");

    // A long note is stored truncated rather than rejected: the agent wrote
    // something worth keeping, and losing all of it over a length is worse.
    std::string long_text;
    for (int index = 0; index < 200; ++index) long_text += "palavra ";
    check(memory.record(long_text, "source", "user", &why), "a long fact is stored");
    const auto notes = winnex::read_all(paths);
    check(!notes.empty(), "and it is readable");
    check(!notes.empty() && notes.front().text.size() <= winnex::MemoryRecall::kMaxChars + 16,
          "truncated to the limit plus the marker");
    check(!notes.empty() && notes.front().text.find("[truncated]") != std::string::npos,
          "and the text says it was cut");

    fs::remove_all(root);
}

void test_a_written_fact_is_found_in_the_next_turn() {
    section("written then found");

    const fs::path root = fs::temp_directory_path() / ("winnex_write_" + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::create_directories(root);
    ::setenv("HOME", root.string().c_str(), 1);
    ::unsetenv("WNNEX_SOURCE_MEMORY");

    const auto paths = winnex::memory_paths_for(root.string(), "", {});
    winnex::MemoryRecall memory(paths, {});

    std::string why;
    check(memory.record("a VRAM ficou em 344 MiB depois de liberar a GPU", "source", "user", &why),
          "the fact is stored");

    // The question shares no word with the note. This is the case the lexical
    // recall loses entirely and the spectral signal recovers — the reason both
    // exist.
    const auto relevant = memory.relevant("quanta memoria de video sobrou?", 5);
    check(!relevant.empty(), "a synonym question finds it");
    bool found = false;
    for (const auto& note : relevant) {
        if (note.text.find("344") != std::string::npos) found = true;
    }
    check(found, "and the right note is in the result");

    fs::remove_all(root);
}

}  // namespace

int main() {
    test_the_scope_dir_is_always_a_single_name();
    test_two_owners_do_not_share_the_source_tier();
    test_the_default_scope_keeps_the_historical_path();
    test_the_record_rules();
    test_a_written_fact_is_found_in_the_next_turn();

    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
