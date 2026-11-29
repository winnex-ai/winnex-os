// test_client.cpp — the agent loop, against the live API.
//
// The point of these tests is not "does it compile" but "does a model,
// given four tools and a system prompt, actually use them". Everything below
// is a real round trip.

#include "winnex/client.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

namespace {

int failures = 0;
fs::path sandbox;

void check(bool condition, const char* what) {
    if (condition) {
        std::printf("  ok    %s\n", what);
    } else {
        std::printf("  FAIL  %s\n", what);
        ++failures;
    }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

const char* SYSTEM_PROMPT =
    "You are an agent working with the user toward their goals, using your own judgment.\n"
    "\n"
    "# Harness\n"
    " - Text you output outside of tool use is shown to the user.\n"
    " - Prefer the dedicated file tools over shell commands when one fits.\n"
    " - When the task is done, say so in one short sentence.";

winnex::ClientConfig config() {
    winnex::ClientConfig cfg;
    cfg.api_key = std::getenv("WNNEX_TEST_KEY") ? std::getenv("WNNEX_TEST_KEY") : "";
    cfg.base_url = std::getenv("WNNEX_TEST_URL")
        ? std::getenv("WNNEX_TEST_URL")
        : "https://api.deepseek.com/anthropic";
    cfg.model = "deepseek-flash";
    cfg.system_prompt = SYSTEM_PROMPT;
    cfg.max_tokens = 2048;
    cfg.max_turns = 8;
    return cfg;
}

winnex::ToolContext context() {
    winnex::ToolContext ctx;
    ctx.working_dir = sandbox.string();
    ctx.allowed_root = sandbox.string();
    ctx.command_timeout_seconds = 15;
    return ctx;
}

// A tool call is the only proof that the loop works; text alone could come
// from the model's own knowledge.
struct Trace {
    int texts = 0;
    int tool_starts = 0;
    int tool_ends = 0;
    std::string tool_names;
};

winnex::Observer observer(Trace* trace) {
    winnex::Observer obs;
    obs.on_text = [trace](int, const std::string&) { ++trace->texts; };
    obs.on_tool_start = [trace](int, const winnex::ContentBlock& call) {
        ++trace->tool_starts;
        trace->tool_names += call.tool_name + " ";
    };
    obs.on_tool_end = [trace](int, const winnex::ContentBlock&, const winnex::ToolResult&) {
        ++trace->tool_ends;
    };
    return obs;
}

void test_uses_a_tool() {
    section("the model uses a tool");

    winnex::Client client(config(), context());
    Trace trace;
    const auto result = client.run(
        "Create a file named hello.txt in the current directory containing exactly "
        "the word: ping. Then tell me you are done.",
        observer(&trace));

    check(result.completed, "task completed");
    check(trace.tool_starts > 0, "the model called a tool");
    check(trace.tool_names.find("Write") != std::string::npos, "it chose Write");
    check(trace.tool_starts == trace.tool_ends, "every call produced a result");
    check(fs::exists(sandbox / "hello.txt"), "the file exists");

    if (fs::exists(sandbox / "hello.txt")) {
        std::ifstream in(sandbox / "hello.txt");
        std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        check(content.find("ping") != std::string::npos, "the file holds what was asked");
    }
}

void test_reads_then_edits() {
    section("multi-turn: read, then edit");

    {
        std::ofstream out(sandbox / "config.txt");
        out << "port = 3000\nhost = localhost\n";
    }

    winnex::Client client(config(), context());
    Trace trace;
    const auto result = client.run(
        "In config.txt, change the port from 3000 to 8080 using the Edit tool, "
        "then say done.",
        observer(&trace));

    check(result.completed, "task completed");
    check(trace.tool_starts >= 2, "at least two tool calls (read + edit)");
    check(result.turns >= 2, "the loop ran more than one turn");

    std::ifstream in(sandbox / "config.txt");
    const std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    check(content.find("8080") != std::string::npos, "the edit was applied");
    check(content.find("3000") == std::string::npos, "the old value is gone");
}

void test_reports_usage() {
    section("usage accounting");

    winnex::Client client(config(), context());
    const auto result = client.run("Say only: ok");

    check(result.completed, "completed");
    check(result.usage.input_tokens > 0, "input tokens counted");
    check(result.usage.output_tokens > 0, "output tokens counted");
    check(result.turns == 1, "a plain answer takes one turn");

    const double cost = winnex::cost_usd(result.usage, 0.28, 0.42, 0.028);
    check(cost > 0.0, "cost computed");
    std::printf("      cost of this call: US$ %.6f\n", cost);
}

void test_bad_key_fails_cleanly() {
    section("failure is reported, not thrown");

    auto cfg = config();
    cfg.api_key = "sk-definitely-not-valid";
    winnex::Client client(cfg, context());

    const auto result = client.run("Say ok");
    check(!result.completed, "did not report completion");
    check(result.stop_reason.find("401") != std::string::npos ||
          result.stop_reason.find("400") != std::string::npos,
          "stop_reason names the HTTP status");
    // A caller driving a queue of tasks needs to record and continue, so the
    // failure must not escape as an exception.
    check(!result.messages.empty(), "the conversation is still returned");
}

void test_turn_limit() {
    section("the loop is bounded");

    auto cfg = config();
    cfg.max_turns = 1;
    winnex::Client client(cfg, context());

    // This task needs at least two turns for anyone sane.
    const auto result = client.run(
        "Create a.txt with the word alpha, then read it back and tell me what it says.");

    check(result.turns == 1, "stopped at the limit");
    check(!result.completed, "not reported as complete");
    check(result.hit_turn_limit, "the limit is flagged");
}

}  // namespace

int main() {
    const char* key = std::getenv("WNNEX_TEST_KEY");
    if (!key || !*key) {
        std::printf("WNNEX_TEST_KEY not set: skipping live tests\n");
        return 0;
    }

    sandbox = fs::temp_directory_path() / ("winnex_client_" + std::to_string(::getpid()));
    fs::create_directories(sandbox);

    test_uses_a_tool();
    test_reads_then_edits();
    test_reports_usage();
    test_bad_key_fails_cleanly();
    test_turn_limit();

    fs::remove_all(sandbox);
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
