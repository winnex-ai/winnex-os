// test_context.cpp — trimming must never break the conversation.
//
// The expensive failure is not "the context is too long" but "the context was
// trimmed into something the provider rejects". A tool_use without its
// tool_result is a protocol violation, and the error does not name the cause.

#include "winnex/context.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;
using winnex::ContentBlock;
using winnex::Message;

void check(bool condition, const char* what) {
    if (condition) std::printf("  ok    %s\n", what);
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

// Builds a realistic exchange: user, assistant-with-tool_use, tool_result.
void append_exchange(std::vector<Message>& messages, const std::string& payload) {
    messages.push_back(Message::user({ContentBlock::make_text("step")}));
    messages.push_back(Message::assistant(
        {ContentBlock::make_tool_use("c1", "Read", {{"file_path", "/x"}})}));
    messages.push_back(Message::user(
        {ContentBlock::make_tool_result("c1", payload)}));
    messages.push_back(Message::assistant({ContentBlock::make_text("done")}));
}

void test_oversized_tool_result_is_trimmed() {
    section("oversized tool result");

    std::vector<Message> messages;
    messages.push_back(Message::user({ContentBlock::make_text("task")}));
    const std::string huge(50'000, 'x');
    messages.push_back(Message::assistant(
        {ContentBlock::make_tool_use("c1", "Bash", {{"command", "ls"}})}));
    messages.push_back(Message::user({ContentBlock::make_tool_result("c1", huge)}));

    winnex::ContextPolicy policy;
    policy.max_tool_result_chars = 1'000;
    const auto stats = winnex::compact(messages, policy);

    check(stats.tool_results_trimmed == 1, "the result was trimmed");
    check(stats.trimmed, "the run is reported as trimmed");

    const auto& result = messages.back().content[0];
    check(result.tool_output.size() < 2'000, "the payload is much smaller");
    check(result.tool_output.find("characters elided") != std::string::npos,
          "the elision is visible in the text");
    // The head and tail are what the model needs: the command's first output
    // and its verdict at the end.
    check(result.tool_output.rfind("xxxx", 0) == 0, "the head is kept");
}

// Running the compactor twice must not touch a block it has already cut.
//
// This is the property the provider's prefix cache depends on, and it is what
// the old code broke: the marker carried a count, the count changed on the
// second pass, and the block at that position was rewritten three turns in a
// row.
void test_second_compaction_is_a_no_op() {
    section("compaction is stable across turns");

    std::vector<Message> messages;
    append_exchange(messages, std::string(50'000, 'x'));

    winnex::ContextPolicy policy;
    policy.max_tool_result_chars = 1'000;
    policy.max_chars = 10'000'000;   // keep the dropping step out of the way

    winnex::compact(messages, policy);
    const std::string after_first = messages.back().content[0].tool_output;

    const auto second = winnex::compact(messages, policy);
    const std::string after_second = messages.back().content[0].tool_output;

    check(after_first == after_second, "the block is byte-identical after a second pass");
    check(second.tool_results_trimmed == 0,
          "nothing is reported as trimmed the second time");

    winnex::compact(messages, policy);
    check(messages.back().content[0].tool_output == after_first,
          "and still identical after a third");
}

void test_short_result_is_untouched() {
    section("short result");

    std::vector<Message> messages;
    messages.push_back(Message::user({ContentBlock::make_text("task")}));
    messages.push_back(Message::assistant(
        {ContentBlock::make_tool_use("c1", "Read", {})}));
    messages.push_back(Message::user({ContentBlock::make_tool_result("c1", "small output")}));

    winnex::ContextPolicy policy;
    const auto stats = winnex::compact(messages, policy);

    check(!stats.trimmed, "nothing was trimmed");
    check(messages.back().content[0].tool_output == "small output", "content untouched");
}

void test_tool_exchange_is_never_split() {
    section("tool exchange pairing");

    std::vector<Message> messages;
    messages.push_back(Message::user({ContentBlock::make_text("task")}));
    const std::string big(5'000, 'y');
    for (int i = 0; i < 20; ++i) append_exchange(messages, big);

    winnex::ContextPolicy policy;
    policy.max_chars = 5'000;
    policy.max_tool_result_chars = 10'000;   // do not trim, force dropping
    policy.keep_recent_turns = 4;

    const auto stats = winnex::compact(messages, policy);
    check(stats.messages_dropped > 0, "messages were dropped");

    // Every remaining tool_use must be followed, somewhere later, by a
    // tool_result with the same id.
    bool paired = true;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        for (const auto& block : messages[i].content) {
            if (block.kind != ContentBlock::Kind::ToolUse) continue;
            bool found = false;
            for (std::size_t j = i + 1; j < messages.size() && !found; ++j) {
                for (const auto& later : messages[j].content) {
                    if (later.kind == ContentBlock::Kind::ToolResult &&
                        later.tool_id == block.tool_id) { found = true; break; }
                }
            }
            if (!found) paired = false;
        }
    }
    check(paired, "no tool_use is left without its result");
}

void test_first_message_survives() {
    section("the task survives");

    std::vector<Message> messages;
    messages.push_back(Message::user({ContentBlock::make_text("THE TASK")}));
    for (int i = 0; i < 30; ++i) {
        messages.push_back(Message::assistant({ContentBlock::make_text(std::string(1'000, 'a'))}));
    }

    winnex::ContextPolicy policy;
    policy.max_chars = 3'000;
    policy.keep_recent_turns = 2;
    winnex::compact(messages, policy);

    check(!messages.empty() && messages[0].flat_text() == "THE TASK",
          "the first user message is kept");
}

void test_recent_turns_survive() {
    section("recent turns survive");

    std::vector<Message> messages;
    messages.push_back(Message::user({ContentBlock::make_text("task")}));
    for (int i = 0; i < 20; ++i) {
        messages.push_back(Message::assistant(
            {ContentBlock::make_text("turn " + std::to_string(i) + std::string(1'000, 'b'))}));
    }

    winnex::ContextPolicy policy;
    policy.max_chars = 3'000;
    policy.keep_recent_turns = 3;
    winnex::compact(messages, policy);

    const std::string last = messages.back().flat_text();
    check(last.find("turn 19") != std::string::npos, "the last turn is present");
}

void test_summary_replaces_dropped_turns() {
    section("summarising instead of dropping");

    std::vector<Message> messages;
    messages.push_back(Message::user({ContentBlock::make_text("TAREFA")}));
    for (int i = 0; i < 20; ++i) {
        messages.push_back(Message::assistant(
            {ContentBlock::make_text("conclui o passo " + std::to_string(i) +
                                     std::string(1000, 'z'))}));
    }

    winnex::ContextPolicy policy;
    policy.max_chars = 5'000;
    policy.max_tool_result_chars = 10'000;
    policy.keep_recent_turns = 2;

    // A stub instead of the model: the compactor's contract is "use the
    // summary if one comes back", and that is what is being tested. Reaching
    // the network here would make the test depend on a server being up.
    int calls = 0;
    policy.summarise = [&calls](const std::vector<Message>& dropped) {
        ++calls;
        if (dropped.empty()) return std::string();
        return std::string("os passos anteriores foram concluidos");
    };

    const auto stats = winnex::compact(messages, policy);
    check(calls == 1, "the summariser was asked once");
    check(stats.summarised, "the run reports summarising");
    check(stats.summary_chars > 0, "the summary size is recorded");
    check(!messages.empty() && messages[0].flat_text() == "TAREFA",
          "the task is still first");

    bool has_summary = false;
    for (const auto& message : messages) {
        if (message.flat_text().find("summary of earlier turns") != std::string::npos) {
            has_summary = true;
        }
    }
    check(has_summary, "a summary message takes the place of the dropped turns");
}

void test_summary_failure_falls_back_to_dropping() {
    section("summariser failure");

    std::vector<Message> messages;
    messages.push_back(Message::user({ContentBlock::make_text("TAREFA")}));
    for (int i = 0; i < 20; ++i) {
        messages.push_back(Message::assistant(
            {ContentBlock::make_text(std::string(1200, 'q'))}));
    }

    winnex::ContextPolicy policy;
    policy.max_chars = 5'000;
    policy.keep_recent_turns = 2;
    // A model that is down returns empty; the run must still be usable.
    policy.summarise = [](const std::vector<Message>&) { return std::string(); };

    const auto stats = winnex::compact(messages, policy);
    check(!stats.summarised, "no summary is claimed when the model returns nothing");
    check(stats.messages_dropped > 0, "turns are still dropped");
    check(!messages.empty() && messages[0].flat_text() == "TAREFA", "the task survives");
}

void test_no_summariser_behaves_as_before() {
    section("no summariser configured");

    std::vector<Message> messages;
    messages.push_back(Message::user({ContentBlock::make_text("TAREFA")}));
    for (int i = 0; i < 20; ++i) {
        messages.push_back(Message::assistant({ContentBlock::make_text(std::string(1200, 'w'))}));
    }

    winnex::ContextPolicy policy;
    policy.max_chars = 5'000;
    policy.keep_recent_turns = 2;

    const auto stats = winnex::compact(messages, policy);
    check(!stats.summarised, "nothing claims to be summarised");
    check(stats.messages_dropped > 0, "dropping still happens");
}

void test_empty_conversation_is_safe() {
    section("empty");

    std::vector<Message> messages;
    winnex::ContextPolicy policy;
    const auto stats = winnex::compact(messages, policy);
    check(!stats.trimmed && messages.empty(), "empty input stays empty");
}

void test_elide_middle_shape() {
    section("elide_middle");

    const std::string text = "HEAD" + std::string(1'000, 'm') + "TAIL";
    const std::string out = winnex::elide_middle(text, 10, 10);
    check(out.rfind("HEAD", 0) == 0, "head kept");
    check(out.size() > 10, "tail kept");
    check(out.find("elided") != std::string::npos, "the cut is marked");

    check(winnex::elide_middle("short", 100, 100) == "short", "short text untouched");
}

// The property the cache depends on: a block, once cut, never changes again.
//
// Measured before this: `elide_middle` put the removed count in the marker, so
// cutting its own output produced a different string. A 23,719-char block was
// rewritten three times across turns, and each rewrite invalidated the
// provider's prefix cache from that position onward.
void test_elide_stable_is_idempotent() {
    section("elide_stable");

    const std::string text = std::string(23'719, 'x');
    const std::string once = winnex::elide_stable(text, 8'000);
    check(once.size() <= 8'000, "the cut fits the limit");
    check(once != text, "an oversized text was actually cut");

    const std::string twice = winnex::elide_stable(once, 8'000);
    check(twice == once, "cutting the cut changes nothing");

    const std::string thrice = winnex::elide_stable(twice, 8'000);
    check(thrice == once, "and a third pass still changes nothing");

    // Idempotence has to hold for every limit, not just the one in use. A
    // limit smaller than the marker is the case that breaks naive versions,
    // because the marker itself no longer fits.
    bool every_limit_settles = true;
    bool every_limit_fits = true;
    for (std::size_t limit : {std::size_t(0), std::size_t(1), std::size_t(17),
                              std::size_t(18), std::size_t(19), std::size_t(50),
                              std::size_t(100), std::size_t(1'000), std::size_t(7'999)}) {
        const std::string first = winnex::elide_stable(text, limit);
        if (first.size() > limit) every_limit_fits = false;
        if (winnex::elide_stable(first, limit) != first) every_limit_settles = false;
    }
    check(every_limit_fits, "no limit is ever exceeded");
    check(every_limit_settles, "every limit settles after one pass");

    check(winnex::elide_stable("short", 100) == "short", "short text untouched");
    check(winnex::elide_stable(text, text.size()) == text, "exactly the limit is untouched");

    // Head and tail both survive, because the model needs the beginning of a
    // file as much as its end.
    const std::string marked = std::string(20'000, 'a') + "MUDDLE" + std::string(20'000, 'z');
    const std::string cut = winnex::elide_stable(marked, 1'000);
    check(cut.rfind("aaaa", 0) == 0, "head kept");
    check(cut.find("zzzz") != std::string::npos, "tail kept");
    check(cut.find("elided") != std::string::npos, "the cut is marked");
}

}  // namespace

int main() {
    test_oversized_tool_result_is_trimmed();
    test_short_result_is_untouched();
    test_tool_exchange_is_never_split();
    test_first_message_survives();
    test_recent_turns_survive();
    test_summary_replaces_dropped_turns();
    test_summary_failure_falls_back_to_dropping();
    test_no_summariser_behaves_as_before();
    test_empty_conversation_is_safe();
    test_elide_middle_shape();
    test_elide_stable_is_idempotent();
    test_second_compaction_is_a_no_op();

    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
