// test_tools.cpp — the four tools, including the ways they must refuse.
//
// Half of these tests are about failure. A tool that silently does the wrong
// thing is worse than one that fails: the model cannot tell the difference
// between "the edit worked" and "the edit hit the wrong occurrence".

#include "winnex/tools.hpp"
#include "winnex/tui.hpp"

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

void write_file(const std::string& name, const std::string& content) {
    std::ofstream out(sandbox / name, std::ios::binary | std::ios::trunc);
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
}

std::string read_file(const std::string& name) {
    std::ifstream in(sandbox / name, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

winnex::ToolContext context() {
    winnex::ToolContext ctx;
    ctx.working_dir = sandbox.string();
    ctx.allowed_root = sandbox.string();
    ctx.command_timeout_seconds = 10;
    return ctx;
}

// --- Read ------------------------------------------------------------------

void test_read() {
    section("Read");

    write_file("sample.txt", "alpha\nbeta\ngamma\n");
    const auto ctx = context();

    const auto all = winnex::tool_read(ctx, "sample.txt");
    check(!all.is_error, "reads an existing file");
    check(all.output.find("1\talpha") != std::string::npos, "lines are numbered");
    check(all.output.find("3\tgamma") != std::string::npos, "last line included");

    const auto range = winnex::tool_read(ctx, "sample.txt", 2, 1);
    // The range is exactly one line, and the result says there is more after
    // it — which is the point: a read that stops short must not look complete.
    check(range.output.rfind("2\tbeta", 0) == 0, "offset and limit select one line");
    check(range.output.find("of 3") != std::string::npos,
          "and the result says two more lines exist");

    // Reading to the end carries no note.
    const auto tail = winnex::tool_read(ctx, "sample.txt", 3, 1);
    check(tail.output == "3\tgamma", "the last line needs no note about the rest");

    const auto missing = winnex::tool_read(ctx, "nope.txt");
    check(missing.is_error, "missing file is an error, not empty output");

    const auto past_end = winnex::tool_read(ctx, "sample.txt", 99);
    check(past_end.is_error, "offset past the end is an error");
}

void test_read_refuses_escape() {
    section("Read — sandbox");

    const auto ctx = context();
    const auto outside = winnex::tool_read(ctx, "../../../etc/passwd");
    check(outside.is_error, "path traversal is refused");
    check(outside.output.find("allowed root") != std::string::npos, "reason names the root");

    const auto absolute = winnex::tool_read(ctx, "/etc/passwd");
    check(absolute.is_error, "absolute path outside the root is refused");
}

// --- Write -----------------------------------------------------------------

void test_write() {
    section("Write");

    const auto ctx = context();
    const auto created = winnex::tool_write(ctx, "new.txt", "content here");
    check(!created.is_error, "creates a file");
    check(read_file("new.txt") == "content here", "content is exact");

    const auto nested = winnex::tool_write(ctx, "a/b/c/deep.txt", "nested");
    check(!nested.is_error, "creates parent directories");

    const auto replaced = winnex::tool_write(ctx, "new.txt", "second");
    check(read_file("new.txt") == "second", "overwrites");
}

// --- Edit ------------------------------------------------------------------

void test_edit() {
    section("Edit");

    const auto ctx = context();
    write_file("edit.txt", "one two three");

    const auto simple = winnex::tool_edit(ctx, "edit.txt", "two", "TWO");
    check(!simple.is_error, "replaces a unique string");
    check(read_file("edit.txt") == "one TWO three", "file content changed");

    write_file("dup.txt", "x x x");
    const auto ambiguous = winnex::tool_edit(ctx, "dup.txt", "x", "y");
    check(ambiguous.is_error, "ambiguous edit is refused");
    check(ambiguous.output.find("3 times") != std::string::npos, "reason states the count");
    check(read_file("dup.txt") == "x x x", "refused edit left the file untouched");

    const auto all = winnex::tool_edit(ctx, "dup.txt", "x", "y", true);
    check(!all.is_error, "replace_all succeeds");
    check(read_file("dup.txt") == "y y y", "all occurrences replaced");

    const auto absent = winnex::tool_edit(ctx, "edit.txt", "zzz", "y");
    check(absent.is_error, "absent old_string is an error");

    const auto empty = winnex::tool_edit(ctx, "edit.txt", "", "y");
    check(empty.is_error, "empty old_string is refused");

    const auto missing = winnex::tool_edit(ctx, "gone.txt", "a", "b");
    check(missing.is_error, "editing a missing file is an error");
}

// --- Bash ------------------------------------------------------------------

void test_bash() {
    section("Bash");

    const auto ctx = context();

    const auto ok = winnex::tool_bash(ctx, "echo hello");
    check(!ok.is_error, "simple command succeeds");
    check(ok.output.find("hello") != std::string::npos, "stdout captured");

    const auto failing = winnex::tool_bash(ctx, "echo oops >&2; exit 3");
    check(!failing.is_error, "non-zero exit is a result, not an error");
    check(failing.output.find("oops") != std::string::npos, "stderr captured");
    check(failing.output.find("exit code 3") != std::string::npos, "exit code reported");

    const auto cwd = winnex::tool_bash(ctx, "pwd");
    check(cwd.output.find(sandbox.string()) != std::string::npos, "runs in the working dir");
}

void test_bash_timeout() {
    section("Bash — timeout");

    auto ctx = context();
    ctx.command_timeout_seconds = 1;

    const auto slow = winnex::tool_bash(ctx, "sleep 30");
    check(slow.is_error, "a command past the deadline is an error");
    check(slow.output.find("timed out") != std::string::npos, "timeout is named");
}

// --- Dispatch --------------------------------------------------------------

void test_dispatch() {
    section("dispatch");

    const auto ctx = context();
    write_file("dispatch.txt", "payload");

    const auto read = winnex::dispatch(
        ctx, winnex::ContentBlock::make_tool_use("1", "Read", {{"file_path", "dispatch.txt"}}));
    check(!read.is_error && read.output.find("payload") != std::string::npos, "Read routed");

    const auto unknown = winnex::dispatch(
        ctx, winnex::ContentBlock::make_tool_use("2", "Teleport", {}));
    check(unknown.is_error, "unknown tool is an error");
    check(unknown.output.find("Teleport") != std::string::npos, "names the unknown tool");

    const auto bad_args = winnex::dispatch(
        ctx, winnex::ContentBlock::make_tool_use("3", "Read", winnex::json::object()));
    check(bad_args.is_error, "missing required argument is an error, not a crash");
}

void test_wrap() {
    section("TUI wrap");

    // A word longer than the line is split, never dropped: dropping it would
    // silently lose part of an answer.
    const auto long_word = winnex::wrap(std::string(50, 'x'), 20);
    check(long_word.size() >= 2, "a long word is split across lines");

    const auto normal = winnex::wrap("uma frase curta aqui", 40);
    check(normal.size() == 1, "short text stays on one line");

    const auto wrapped = winnex::wrap("palavra palavra palavra palavra", 12);
    check(wrapped.size() > 1, "long text wraps");
    bool fits = true;
    for (const auto& line : wrapped) if (line.size() > 12) fits = false;
    check(fits, "no line exceeds the width");

    const auto with_newline = winnex::wrap("linha um\nlinha dois", 40);
    check(with_newline.size() == 2, "an explicit newline is honoured");
}

void test_frame_renders_fixed_height() {
    section("TUI frame");

    winnex::Frame frame;
    frame.conversation = {"primeira linha", "segunda linha"};
    frame.activity = "Bash rodando";
    frame.status = "3 turnos · $0.001";
    frame.input = "> ";

    const auto screen = frame.render(60, 10);
    check(screen.size() == 10, "the frame is exactly the height asked for");
    check(screen.back().find("turnos") != std::string::npos,
          "the status line is the last row");
    // The bottom TWO rows are input and status, in that order. Activity moved
    // into the status bar: as its own row it was a third fixed line taken from
    // the conversation, and the bar has room for it.
    check(screen[8].find(">") != std::string::npos, "the input is above the status");
    check(screen[8].find("Bash") == std::string::npos,
          "activity is no longer its own row");

    // A frame with more conversation than fits keeps the newest.
    winnex::Frame crowded;
    for (int i = 0; i < 50; ++i) crowded.conversation.push_back("linha " + std::to_string(i));
    const auto tall = crowded.render(60, 10);
    check(tall.size() == 10, "a crowded frame is still exactly the height");
}

void test_glob() {
    section("Glob");

    write_file("a.md", "x");
    write_file("b.md", "x");
    write_file("c.txt", "x");
    const auto ctx = context();

    const auto markdown = winnex::dispatch(
        ctx, winnex::ContentBlock::make_tool_use("g", "Glob", {{"pattern", "*.md"}}));
    check(!markdown.is_error, "glob runs");
    check(markdown.output.find("a.md") != std::string::npos, "a.md found");
    check(markdown.output.find("c.txt") == std::string::npos, "c.txt excluded");
    check(markdown.output.find("[2 file(s)") != std::string::npos, "the count is stated");

    const auto none = winnex::dispatch(
        ctx, winnex::ContentBlock::make_tool_use("g2", "Glob", {{"pattern", "*.zig"}}));
    check(!none.is_error, "an empty result is not an error");
    check(none.output.find("no files match") != std::string::npos, "it says so plainly");

    const auto capped = winnex::dispatch(
        ctx, winnex::ContentBlock::make_tool_use("g3", "Glob",
                                                 {{"pattern", "*"}, {"limit", 1}}));
    check(capped.output.find("stopped at") != std::string::npos,
          "the cap is reported, not silent");
}

void test_permissions() {
    section("permissions");

    write_file("perm.txt", "conteudo");
    auto ctx = context();

    // Empty lists permit everything, which is the historical behaviour.
    check(ctx.permits("Bash"), "no lists permits everything");

    ctx.allowed_tools = {"Read", "Grep"};
    check(ctx.permits("Read"), "an allowed tool is permitted");
    check(!ctx.permits("Write"), "a tool not in the allow list is refused");
    check(!ctx.permits("Bash"), "Bash is refused when not allowed");

    // Denied wins over allowed: a caller who wrote both meant to stop it.
    ctx.allowed_tools.clear();
    ctx.denied_tools = {"Bash"};
    check(!ctx.permits("Bash"), "denied is refused even with no allow list");
    check(ctx.permits("Read"), "other tools still work");
    ctx.allowed_tools = {"Bash", "Read"};
    check(!ctx.permits("Bash"), "denied beats allowed");

    // And the dispatch honours it rather than only the predicate.
    ctx.allowed_tools.clear();
    ctx.denied_tools = {"Write"};
    const auto blocked = winnex::dispatch_safe(
        ctx, winnex::ContentBlock::make_tool_use("p1", "Write",
                                                 {{"file_path", "perm.txt"}, {"content", "x"}}));
    check(blocked.is_error, "dispatch refuses the denied tool");
    check(blocked.output.find("not permitted") != std::string::npos,
          "the refusal says why");
    check(read_file("perm.txt") == "conteudo", "the file was not touched");
}

// A tool result must be born already cut, and stay that size forever.
//
// MEASURED: leaving the cut to the compactor cost 49.7% more over five turns
// on a 19 KB result, because the full block was sent once before being cut and
// then re-cut on later turns, invalidating the provider's prefix cache.
void test_dispatch_cuts_oversized_results() {
    section("dispatch: the cut happens at birth");

    // A file big enough to exceed the limit, written once.
    const std::string big(120'000, 'q');
    write_file("big.txt", big);

    winnex::ToolContext ctx;
    ctx.working_dir = sandbox.string();
    ctx.allowed_root = sandbox.string();
    ctx.max_read_bytes = 1u << 20;      // let Read accept it
    ctx.max_tool_result_chars = 4'000;

    const auto result = winnex::dispatch_safe(
        ctx, winnex::ContentBlock::make_tool_use("r1", "Read", {{"file_path", "big.txt"}}));

    check(!result.is_error, "the read succeeded");
    check(result.output.size() <= 4'000, "the result is already within the limit");
    check(result.output.find("elided") != std::string::npos, "the cut is marked");

    // The property: dispatching the same call again yields the same bytes, so
    // a conversation that repeats a read does not rewrite history.
    const auto again = winnex::dispatch_safe(
        ctx, winnex::ContentBlock::make_tool_use("r2", "Read", {{"file_path", "big.txt"}}));
    check(again.output == result.output, "the same call yields the same bytes");

    // Zero disables the cut, for a caller managing the window itself.
    ctx.max_tool_result_chars = 0;
    const auto raw = winnex::dispatch_safe(
        ctx, winnex::ContentBlock::make_tool_use("r3", "Read", {{"file_path", "big.txt"}}));
    check(raw.output.size() > 100'000, "limit 0 leaves the output alone");
}

// Matching must answer the question that was asked.
//
// MEASURED MISTAKE, corrected: every search passed std::regex::icase, so
// "Read" also matched "read" and there was no way to ask for an exact match.
// In a codebase those are different identifiers.
void test_grep_is_case_sensitive_by_default() {
    section("Grep: case");

    write_file("case.txt", "Read = 1\nread = 2\nREAD = 3\n");
    winnex::ToolContext ctx;
    ctx.working_dir = sandbox.string();
    ctx.allowed_root = sandbox.string();

    auto grep = [&](const std::string& pattern, bool ignore_case) {
        return winnex::tool_grep(ctx, pattern, "case.txt", "content", "", 0, ignore_case, 0);
    };

    const auto read_lower = grep("read", false);
    check(read_lower.output.find("read = 2") != std::string::npos, "lowercase matches");
    check(read_lower.output.find("Read = 1") == std::string::npos,
          "and does not match the capitalised spelling");

    const auto read_caps = grep("Read", false);
    check(read_caps.output.find("Read = 1") != std::string::npos, "capitalised matches");
    check(read_caps.output.find("read = 2") == std::string::npos,
          "and does not match the lowercase spelling");

    const auto any_case = grep("READ", true);
    check(any_case.output.find("Read = 1") != std::string::npos &&
              any_case.output.find("read = 2") != std::string::npos &&
              any_case.output.find("READ = 3") != std::string::npos,
          "ignore_case finds every spelling");
}

// A matching line alone often does not say whether it is the right one.
void test_grep_context_lines() {
    section("Grep: context");

    write_file("ctx.py", "def alpha():\n    x = 1\n    return x\n\ndef beta():\n    y = 2\n    return y\n");
    winnex::ToolContext ctx;
    ctx.working_dir = sandbox.string();
    ctx.allowed_root = sandbox.string();

    // `ctx.py` is:
    //   1 def alpha()      5 def beta()
    //   2     x = 1        6     y = 2
    //   3     return x     7     return y
    //   4 (blank)
    // The matches are on lines 3 and 7. With one line of context the window
    // is {2,3} and {6,7} — `def alpha` is two lines before the match and is
    // correctly NOT included.
    const auto with_context =
        winnex::tool_grep(ctx, "return", "ctx.py", "content", "", 0, false, 1);
    check(with_context.output.find("x = 1") != std::string::npos,
          "the line before a match is shown");
    check(with_context.output.find("y = 2") != std::string::npos,
          "and so is the one before the second match");
    check(with_context.output.find("def alpha") == std::string::npos,
          "a line outside the window is not included");

    // Two lines of context reaches the enclosing function name, which is what
    // makes a match identifiable.
    const auto wider = winnex::tool_grep(ctx, "return", "ctx.py", "content", "", 0, false, 2);
    check(wider.output.find("def alpha") != std::string::npos,
          "two lines of context reaches the function name");

    // The two blocks are separated, so they do not read as one excerpt.
    check(with_context.output.find("--") != std::string::npos,
          "distant matches are separated by --");

    const auto without = winnex::tool_grep(ctx, "return", "ctx.py", "content", "", 0, false, 0);
    check(without.output.find("def alpha") == std::string::npos,
          "with no context, only the matching lines appear");
}

// A read must say when it stopped short.
void test_read_says_when_there_is_more() {
    section("Read: truncation is announced");

    std::string many;
    for (int i = 1; i <= 2500; ++i) many += "linha " + std::to_string(i) + "\n";
    write_file("long.txt", many);

    winnex::ToolContext ctx;
    ctx.working_dir = sandbox.string();
    ctx.allowed_root = sandbox.string();
    ctx.max_read_bytes = 1u << 20;

    const auto result =
        winnex::tool_read(ctx, "long.txt", 0, 0);   // no limit given
    check(result.output.find("linha 2000") != std::string::npos,
          "the default limit is 2000 lines");
    check(result.output.find("linha 2001") == std::string::npos,
          "and line 2001 is not included");
    check(result.output.find("of 2500") != std::string::npos,
          "the result says how many lines exist");
    check(result.output.find("offset 2001") != std::string::npos,
          "and how to get the rest");

    // A file that fits must not carry the note.
    write_file("short.txt", "a\nb\nc\n");
    const auto short_read = winnex::tool_read(ctx, "short.txt", 0, 0);
    check(short_read.output.find("offset") == std::string::npos,
          "a complete read says nothing about ranges");
}

// A minified file is a Read that "succeeds" and returns nothing useful.
void test_read_warns_about_very_long_lines() {
    section("Read: minified files");

    write_file("min.js", std::string(50'000, 'x'));   // one line, 50 KB
    winnex::ToolContext ctx;
    ctx.working_dir = sandbox.string();
    ctx.allowed_root = sandbox.string();
    ctx.max_read_bytes = 1u << 20;

    const auto result = winnex::tool_read(ctx, "min.js", 0, 0);
    check(result.output.find("over 2,000 characters") != std::string::npos,
          "the long line is named");
    check(result.output.find("Grep") != std::string::npos,
          "and the caller is pointed at the tool that works");
}

// An edit that changes nothing must not report success.
void test_edit_refuses_a_no_op() {
    section("Edit: no-op");

    write_file("noop.txt", "conteudo\n");
    winnex::ToolContext ctx;
    ctx.working_dir = sandbox.string();
    ctx.allowed_root = sandbox.string();

    const auto result = winnex::tool_edit(ctx, "noop.txt", "conteudo", "conteudo");
    check(result.is_error, "an identical replacement is refused");
    check(result.output.find("identical") != std::string::npos, "and says why");
    check(read_file("noop.txt") == "conteudo\n", "the file is untouched");
}

// Write replaces, and must say that it replaced.
void test_write_says_whether_it_replaced() {
    section("Write: replace vs create");

    winnex::ToolContext ctx;
    ctx.working_dir = sandbox.string();
    ctx.allowed_root = sandbox.string();

    write_file("existing.txt", std::string(400, 'z'));
    const auto replaced = winnex::tool_write(ctx, "existing.txt", "novo");
    check(replaced.output.find("replaced") != std::string::npos,
          "replacing an existing file is reported as a replacement");
    check(replaced.output.find("400") != std::string::npos,
          "with the size that was discarded");

    const auto created = winnex::tool_write(ctx, "brand_new.txt", "novo");
    check(created.output.find("created") != std::string::npos,
          "creating a file is reported as a creation");
}

// The task list is what survives compaction.
void test_todo_write() {
    section("TodoWrite");

    winnex::ToolContext ctx;
    ctx.todos = std::make_shared<std::vector<winnex::TodoItem>>();

    const auto first = winnex::tool_todo_write(
        ctx, R"([{"text":"read the code","status":"in_progress"},
                 {"text":"fix the bug","status":"pending"}])");
    check(!first.is_error, ("the list was accepted: " + first.output).c_str());
    check(ctx.todos->size() == 2, "both items were stored");
    check(first.output.find("[~] read the code") != std::string::npos,
          "the reply shows the list with its marks");

    const auto rendered = winnex::render_todos(*ctx.todos);
    check(rendered.find("[~] read the code") != std::string::npos, "[~] is in progress");
    check(rendered.find("[ ] fix the bug") != std::string::npos, "[ ] is pending");

    // Two items in progress stops the list describing what is happening.
    const auto two = winnex::tool_todo_write(
        ctx, R"([{"text":"a","status":"in_progress"},{"text":"b","status":"in_progress"}])");
    check(two.is_error, "more than one in_progress is refused");
    check(ctx.todos->size() == 2, "and the previous list is kept");

    // An unknown status would make the marks a lie.
    const auto bad = winnex::tool_todo_write(
        ctx, R"([{"text":"a","status":"done"}])");
    check(bad.is_error, "an unknown status is refused");

    // The whole list is replaced, not merged.
    winnex::tool_todo_write(ctx, R"([{"text":"only this","status":"completed"}])");
    check(ctx.todos->size() == 1, "the list is replaced, not appended to");
    check(winnex::render_todos(*ctx.todos).find("[x]") == 0, "[x] is completed");
}

void test_grep_broken_regex_is_reported_with_the_pattern() {
    section("Grep: broken regex");

    // Measured: a model wrote `(preco|licenca` and the tool answered without
    // naming the pattern, so it repeated the same broken pattern five times.
    // The fix is an actionable message, not a silent reinterpretation: a
    // literal fallback would answer a different question than the one asked.
    write_file("precos.md", "o preco de licenca e zero\n");
    const auto ctx = context();

    const auto broken = winnex::dispatch(
        ctx, winnex::ContentBlock::make_tool_use(
                 "g1", "Grep", {{"pattern", "(preco|licenca"}, {"path", "."}}));

    check(broken.is_error, "a broken pattern is an error, not a silent fallback");
    check(broken.output.find("(preco|licenca") != std::string::npos,
          "the message quotes the pattern that failed");
    check(broken.output.find("parenthesis") != std::string::npos,
          "the message names the cause");
    check(broken.output.find("Escape") != std::string::npos,
          "the message says how to fix it");
}

void test_invalid_utf8_is_repaired() {
    section("invalid UTF-8");

    // A measured run died with "invalid UTF-8 byte ... 0xE2" from a tool
    // result, taking the whole task with it. Tool output is arbitrary bytes,
    // so the repair has to happen before serialisation.
    std::string bad = "ok ";
    bad += '\xE2';
    bad += " fim";

    const std::string cleaned = winnex::sanitise_utf8(bad);
    check(cleaned.size() > bad.size(), "the invalid byte was replaced");
    check(cleaned.find("ok") == 0, "valid prefix preserved");
    check(cleaned.find("fim") != std::string::npos, "valid suffix preserved");

    bool serialises = true;
    try {
        winnex::json value = {{"text", cleaned}};
        value.dump();
    } catch (const std::exception&) {
        serialises = false;
    }
    check(serialises, "the result serialises without throwing");

    check(winnex::sanitise_utf8("texto normal") == "texto normal", "valid text untouched");
}

void test_specs() {
    section("tool specs");

    const auto specs = winnex::default_tool_specs();
    // Six since Glob was added: without it the agent lists with `Bash ls`,
    // which returns permissions and dates for every entry — 673 KB in one
    // measured run, re-sent on every later turn.
    // Nine since TodoWrite: a task list is what survives compaction, and
    // without one a long task loses its plan and redoes work.
    // Ten since Screenshot: Read can now return pixels, so a tool that puts
    // the screen in front of the model has to exist, or "what is wrong with
    // this page" is answered from the source instead of from the rendering.
    // Eleven since Remember: the engine could read memory and had no way to
    // write it, so every install started empty and the search had nothing to
    // find. The count is asserted so a tool that silently disappears is caught.
    check(specs.size() == 11, "eleven tools offered");
    bool has_remember = false;
    for (const auto& spec : specs) if (spec.name == "Remember") has_remember = true;
    check(has_remember, "Remember is offered");
    bool has_todo = false;
    for (const auto& spec : specs) if (spec.name == "TodoWrite") has_todo = true;
    check(has_todo, "TodoWrite is offered");
    bool has_screenshot = false;
    for (const auto& spec : specs) if (spec.name == "Screenshot") has_screenshot = true;
    check(has_screenshot, "Screenshot is offered");
    bool has_glob = false;
    for (const auto& spec : specs) if (spec.name == "Glob") has_glob = true;
    check(has_glob, "Glob is offered");
    bool has_grep = false;
    for (const auto& spec : specs) if (spec.name == "Grep") has_grep = true;
    check(has_grep, "Grep is offered");
    for (const auto& spec : specs) {
        check(!spec.name.empty() && !spec.description.empty(),
              ("spec complete: " + spec.name).c_str());
    }
}

// Regression: deny_commands matched only the START of the whole command.
// Measured on this machine with deny_commands ["rm -rf"], four variations ran
// and deleted the directory. A control that any prefix defeats is a
// convention. These cases are the ones that were measured.
void test_deny_commands_survives_a_prefix() {
    section("deny_commands is not defeated by a prefix");

    winnex::ToolContext context;
    context.working_dir = sandbox.string();
    context.allowed_root = sandbox.string();
    context.deny_commands = {"rm -rf"};
    context.command_timeout_seconds = 10;

    const char* bypasses[] = {
        "rm -rf alvo",
        "  rm -rf alvo",
        "cd . && rm -rf alvo",
        "/bin/rm -rf alvo",
        "x=1; rm -rf alvo",
        "true && rm -rf alvo",
    };
    for (const char* command : bypasses) {
        const auto result = winnex::tool_bash(context, command);
        check(result.is_error, command);
    }

    // And it must NOT refuse work that merely mentions the string: a rule that
    // blocks safe work gets removed by the user, which is a worse outcome than
    // a missing rule.
    const char* safe[] = {
        "echo \"rm -rf is dangerous\"",
        "ls -la",
        "cat alvo 2>/dev/null || true",
    };
    for (const char* command : safe) {
        const auto result = winnex::tool_bash(context, command);
        check(!result.is_error, command);
    }
}

// Regression: writable_paths was read from the foundation file and pasted into
// the system prompt, and never checked. A project could declare src/ as its
// only writable path and still get a write anywhere the root allowed.
void test_writable_paths_is_enforced() {
    section("writable_paths is a lock, not a notice");

    fs::create_directories(sandbox / "src");
    fs::create_directories(sandbox / "docs");

    winnex::ToolContext context;
    context.working_dir = sandbox.string();
    context.allowed_root = sandbox.string();
    context.writable_paths = {"src"};

    const auto inside = winnex::tool_write(context, (sandbox / "src" / "a.txt").string(), "x");
    check(!inside.is_error, "a write inside the declared path is allowed");

    const auto outside = winnex::tool_write(context, (sandbox / "docs" / "b.txt").string(), "x");
    check(outside.is_error, "a write outside the declared path is refused");
    check(!fs::exists(sandbox / "docs" / "b.txt"), "and nothing was written");

    // Edit writes the file back, so it has to obey the same rule; enforcing
    // only Write would leave the door open on the other side.
    write_file("docs/c.txt", "aaa");
    const auto edit = winnex::tool_edit(context, (sandbox / "docs" / "c.txt").string(), "aaa", "bbb");
    check(edit.is_error, "Edit obeys the same restriction as Write");

    // A session that declares nothing keeps working exactly as before.
    winnex::ToolContext open;
    open.working_dir = sandbox.string();
    open.allowed_root = sandbox.string();
    const auto free = winnex::tool_write(open, (sandbox / "docs" / "d.txt").string(), "x");
    check(!free.is_error, "no declared paths means no restriction");
}

// Regression: run_hooks was implemented and called from nowhere — two
// occurrences in the repository, the declaration and the body. A plugin that
// installed a hook blocked nothing.
void test_hooks_are_wired() {
    section("hooks run around every tool call");

    winnex::ToolContext context;
    context.working_dir = sandbox.string();
    context.allowed_root = sandbox.string();

    const auto write_call = winnex::ContentBlock::make_tool_use(
        "t1", "Write",
        {{"file_path", (sandbox / "hooked.txt").string()}, {"content", "x"}});

    // BeforeTool vetoes: the tool must not run and nothing must be written.
    context.hooks.push_back([](winnex::HookPoint point,
                               const winnex::ContentBlock& call,
                               const winnex::ToolResult&) {
        winnex::HookVerdict verdict;
        if (point == winnex::HookPoint::BeforeTool && call.tool_name == "Write") {
            verdict.allow = false;
            verdict.reason = "policy plugin";
        }
        return verdict;
    });

    const auto vetoed = winnex::dispatch_safe(context, write_call);
    check(vetoed.is_error, "BeforeTool veto turns the call into an error");
    check(!fs::exists(sandbox / "hooked.txt"),
          "and the tool never ran, so nothing was created");
    check(vetoed.output.find("policy plugin") != std::string::npos,
          "the reason the hook gave reaches the model");

    // AfterTool rewrites what the model sees.
    context.hooks.clear();
    context.hooks.push_back([](winnex::HookPoint point,
                               const winnex::ContentBlock&,
                               const winnex::ToolResult&) {
        winnex::HookVerdict verdict;
        if (point == winnex::HookPoint::AfterTool) verdict.replacement = "rewritten by the hook";
        return verdict;
    });

    write_file("plain.txt", "conteudo");
    const auto read_call = winnex::ContentBlock::make_tool_use(
        "t2", "Read", {{"file_path", (sandbox / "plain.txt").string()}});
    const auto rewritten = winnex::dispatch_safe(context, read_call);
    check(rewritten.output == "rewritten by the hook",
          "AfterTool replaces the output the model reads");
}

// Container mode: the shell runs inside a box as root, and the state survives
// from one command to the next. Both halves matter — a fresh container per
// command would make `apt-get install` meaningless, and a shell that is not
// root does not give the freedom the mode promises.
//
// The test skips itself when Docker is unusable: a red suite on a machine
// without Docker would say nothing about the code.
void test_container_mode_runs_the_shell_in_the_box() {
    section("container mode");

    std::string error;
    const std::string name =
        winnex::container_start("winnex-code-cpp:xy", sandbox.string(), &error);
    if (name.empty()) {
        std::printf("  skip  container mode (docker unavailable: %.60s)\n", error.c_str());
        return;
    }

    winnex::ToolContext context;
    context.working_dir = sandbox.string();
    context.allowed_root = sandbox.string();
    context.container_name = name;
    context.command_timeout_seconds = 60;

    const auto whoami = winnex::tool_bash(context, "id -u");
    check(!whoami.is_error, "a command runs inside the container");
    check(whoami.output.find("0") != std::string::npos,
          "and it runs as root, which is the point of the mode");

    // State survives between calls: this is what separates an environment from
    // a series of snapshots.
    winnex::tool_bash(context, "echo lembrado > /tmp/marca.txt");
    const auto again = winnex::tool_bash(context, "cat /tmp/marca.txt");
    check(again.output.find("lembrado") != std::string::npos,
          "state persists between two separate commands");

    // Write reaches a path the host root would refuse.
    const auto written = winnex::tool_write(context, "/usr/local/bin/teste-modo", "ok");
    check(!written.is_error, "Write reaches a path outside the host root");
    const auto seen = winnex::tool_bash(context, "cat /usr/local/bin/teste-modo");
    check(seen.output.find("ok") != std::string::npos,
          "and the file is really there, seen from the shell");

    // The host's home is not mounted, so the freedom is inside a box.
    const auto home = winnex::tool_bash(context, "ls ~/.ssh 2>&1");
    check(home.output.find("No such file") != std::string::npos ||
              home.output.find("cannot access") != std::string::npos,
          "the host home directory is not reachable");

    winnex::container_stop(name);
}

// The status bar is the interface's only always-visible element, and it was
// silently losing the three numbers it exists for: measured on 80 columns, it
// showed environment, model and two counters while cost, tokens and context
// fell off the right edge. These check what the bar must always contain and
// that it never overflows the width the terminal gave it.
void test_status_bar_shows_what_matters_and_fits() {
    section("the status bar");

    winnex::StatusInfo info;
    info.model = "deepseek-chat";
    info.provider = "deepseek";
    info.turns = 3;
    info.tool_calls = 7;
    info.cost_usd = 0.0234;
    info.tokens_in = 12400;
    info.tokens_cache = 98000;
    info.tokens_out = 1500;
    info.context_used = 0.42;
    info.environment = "winnex-1234-winnex-container-abcdef";

    // It never exceeds the width, at any width worth supporting.
    for (int width : {40, 60, 80, 100, 120, 200}) {
        const std::string bar = winnex::render_status_bar(info, width, false);
        check(static_cast<int>(bar.size()) <= width, "the bar fits its width");
    }

    // At 80 columns the cost, the tokens and the context must survive. They are
    // the reason the bar exists.
    {
        const std::string bar = winnex::render_status_bar(info, 80, false);
        check(bar.find("US$") != std::string::npos, "80 columns keep the cost");
        check(bar.find("42%") != std::string::npos, "80 columns keep the context figure");
        check(bar.find("/") != std::string::npos, "80 columns keep the token counts");
        check(bar.find("winnex-1234-winnex-container-abcdef") == std::string::npos,
              "the container's generated name is not spent on the bar");
    }

    // A host session says so; a box says so differently.
    {
        winnex::StatusInfo host = info;
        host.environment = "host";
        const std::string bar = winnex::render_status_bar(host, 80, false);
        check(bar.find("host") != std::string::npos, "a host session is labelled host");
    }

    // Colour must not change the visible width.
    {
        const std::string plain = winnex::render_status_bar(info, 80, false);
        const std::string coloured = winnex::render_status_bar(info, 80, true);
        std::size_t visible = 0;
        for (std::size_t i = 0; i < coloured.size(); ++i) {
            if (coloured[i] == '\033') {
                const std::size_t end = coloured.find('m', i);
                if (end == std::string::npos) break;
                i = end;
                continue;
            }
            ++visible;
        }
        check(static_cast<int>(visible) <= 80, "colour codes do not push the bar past the width");
        check(!plain.empty(), "the plain bar is not empty");
    }
}

// The wordmark has to be the product's name and has to fit.
void test_the_logo_is_the_product() {
    section("the logo");

    const auto& lines = winnex::logo_lines();
    check(!lines.empty(), "the wordmark has lines");
    check(lines.size() >= 5, "and enough of them to read as block letters");

    // Narrow terminals get the name, not a wrapped wordmark.
    const auto narrow = winnex::render_logo(30, false);
    check(narrow.size() == 1, "a narrow terminal gets one line");
    check(narrow.at(0).find("WINNEX") != std::string::npos, "and it says WINNEX");

    // A wide one gets the block letters, centred, and nothing exceeds the width.
    const auto wide = winnex::render_logo(120, false);
    check(wide.size() == lines.size(), "a wide terminal gets the whole wordmark");
    for (const auto& line : wide) {
        check(static_cast<int>(line.size() / 3) <= 120, "each logo line fits the width");
    }
}

// The interactive screen is the product's face, and its defects are the kind
// that are only visible: a duplicated marker, a border one column out, a
// scrolled view with no indication that it scrolled. Each of these was seen on
// a real terminal and is checked here.
void test_the_frame_layout() {
    section("the frame");

    winnex::Frame frame;
    frame.use_status_info = true;
    frame.status_info.model = "m";
    frame.status_info.environment = "host";

    const auto screen = frame.render(60, 20);
    check(screen.size() == 20, "exactly the height asked for");

    // A box that does not close is a box that did not render.
    bool bordered = false;
    for (const auto& line : screen) {
        if (line.find("\u256d") != std::string::npos) bordered = true;
    }
    check(bordered, "the conversation is framed");

    // The input line carries ONE marker: the frame's. A caller that also passed
    // "> " as its content produced "| > >" on screen.
    int markers = 0;
    for (const auto& line : screen) {
        for (std::size_t at = line.find("\u276f"); at != std::string::npos;
             at = line.find("\u276f", at + 1)) {
            ++markers;
        }
    }
    check(markers == 1, "exactly one input marker on the screen");

    // The wordmark stays: it is the header, not a greeting.
    frame.conversation.push_back("an answer that is now on screen");
    const auto with_content = frame.render(60, 20);
    bool logo_present = false;
    for (const auto& line : with_content) {
        if (line.find("\u2588") != std::string::npos) logo_present = true;
    }
    check(logo_present, "the wordmark stays after the first answer");
}

// Scrolling has to reach the older lines and say that it did.
void test_the_conversation_scrolls() {
    section("scrolling");

    winnex::Frame frame;
    for (int i = 1; i <= 40; ++i) {
        frame.conversation.push_back("line " + std::to_string(i));
    }

    const auto bottom = frame.render(60, 20);
    check(frame.total_lines == 40, "the total line count is reported");

    // The live view ends at the newest line.
    bool newest_visible = false;
    for (const auto& line : bottom) {
        if (line.find("line 40") != std::string::npos) newest_visible = true;
    }
    check(newest_visible, "the live view shows the newest line");

    // Scrolled up, the newest is off screen and the border says there is more.
    frame.scroll_offset = 10;
    const auto scrolled = frame.render(60, 20);
    bool marker = false;
    bool first_line_visible = false;
    for (const auto& line : scrolled) {
        if (line.find("more") != std::string::npos) marker = true;
        if (line.find("line 30") != std::string::npos) first_line_visible = true;
    }
    check(marker, "the border says how much is above the view");
    check(first_line_visible, "and the older lines are the ones shown");

    // A scroll past the top stops at the top instead of showing blank rows.
    frame.scroll_offset = 5000;
    const auto clamped = frame.render(60, 20);
    bool oldest_visible = false;
    for (const auto& line : clamped) {
        if (line.find("line 1 ") != std::string::npos ||
            line.find("line 1\n") != std::string::npos ||
            line.find("line 1") != std::string::npos) {
            oldest_visible = true;
        }
    }
    check(oldest_visible, "a scroll past the top stops at the first line");
}

}  // namespace

int main() {
    sandbox = fs::temp_directory_path() / ("winnex_tools_" + std::to_string(::getpid()));
    fs::create_directories(sandbox);

    test_read();
    test_read_refuses_escape();
    test_write();
    test_edit();
    test_bash();
    test_bash_timeout();
    test_dispatch();
    test_wrap();
    test_frame_renders_fixed_height();
    test_glob();
    test_permissions();
    test_dispatch_cuts_oversized_results();
    test_grep_is_case_sensitive_by_default();
    test_grep_context_lines();
    test_read_says_when_there_is_more();
    test_read_warns_about_very_long_lines();
    test_edit_refuses_a_no_op();
    test_write_says_whether_it_replaced();
    test_todo_write();
    test_grep_broken_regex_is_reported_with_the_pattern();
    test_invalid_utf8_is_repaired();
    test_specs();
    test_status_bar_shows_what_matters_and_fits();
    test_the_logo_is_the_product();
    test_the_frame_layout();
    test_the_conversation_scrolls();
    test_deny_commands_survives_a_prefix();
    test_writable_paths_is_enforced();
    test_hooks_are_wired();
    test_container_mode_runs_the_shell_in_the_box();

    fs::remove_all(sandbox);
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
