// test_app_report.cpp — the sentence the operator reads.
//
// WHY THIS FILE EXISTS
// --------------------
// MEASURED 2026-11-19: `app_report.cpp` was extracted from `main.cpp` with no
// test. It is the only place where a tool name and the model's raw `input`
// become human text, and it is the one string in the codebase that is
// deliberately Portuguese — the product's voice, not the code's language.
//
// What is worth pinning: every tool the engine offers must produce a sentence,
// and a tool it does not know must still produce one rather than an empty
// string. An empty sentence in the event stream is a UI showing a blank row.
#include "winnex/cli_options.hpp"
#include "winnex/message.hpp"

#include <cstdio>
#include <string>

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

bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

// -------------------------------------------------------------------------

void test_each_tool_names_its_target() {
    section("each tool names its target when the input carries one");
    // A frase serve para o operador saber O QUE esta sendo lido, e nao so que
    // "uma ferramenta rodou". Quando o argumento existe, ele tem de aparecer.
    struct Case { const char* tool; const char* key; const char* value; };
    const Case cases[] = {
        {"Read", "file_path", "arquitetura.md"},
        {"Write", "file_path", "saida.txt"},
        {"Edit", "file_path", "main.cpp"},
        {"Grep", "pattern", "TODO"},
        {"Glob", "pattern", "*.hpp"},
        {"Bash", "command", "ls -la"},
    };
    for (const auto& c : cases) {
        winnex::json input = {{c.key, c.value}};
        const std::string s = winnex::describe_tool_call(c.tool, input);
        check(contains(s, c.value), c.tool);
    }
}

void test_a_missing_argument_still_produces_a_sentence() {
    section("a missing argument still produces a sentence");
    // O modelo pode chamar Read sem `file_path` (e o chamador recusa depois).
    // O evento, nesse instante, nao pode sair vazio.
    winnex::json empty = winnex::json::object();
    const char* tools[] = {"Read", "Grep", "Glob", "Bash", "Write", "Edit"};
    for (const char* t : tools) {
        const std::string s = winnex::describe_tool_call(t, empty);
        check(!s.empty(), t);
    }
}

void test_a_non_string_argument_is_not_crash() {
    section("a non-string argument does not crash and does not leak JSON");
    // `input` vem do modelo e nao e confiavel. Um `file_path` numerico nao pode
    // virar a frase "lendo 42" nem estourar: a frase e descricao, nao eco.
    winnex::json input = {{"file_path", 42}};
    const std::string s = winnex::describe_tool_call("Read", input);
    check(!s.empty(), "a sentence exists");
    check(!contains(s, "42"), "the numeric value is not echoed as a path");
}

void test_an_object_that_is_not_an_object() {
    section("input that is not an object");
    winnex::json not_an_object = "texto solto";
    const std::string s = winnex::describe_tool_call("Read", not_an_object);
    check(!s.empty(), "still a sentence");
}

void test_an_unknown_tool_is_named() {
    section("an unknown tool is named, not swallowed");
    // Uma ferramenta nova aparece antes de alguem escrever sua traducao. O
    // evento deve dizer o nome dela — nao "usando algo".
    const std::string s = winnex::describe_tool_call("FutureTool", winnex::json::object());
    check(contains(s, "FutureTool"), "the unknown tool's name appears");
}

void test_a_long_command_is_truncated() {
    section("a long command is truncated");
    std::string longo(400, 'x');
    winnex::json input = {{"command", longo}};
    const std::string s = winnex::describe_tool_call("Bash", input);
    check(s.size() < 200, "the sentence stays short");
}

void test_web_tools_do_not_need_an_argument() {
    section("web tools describe themselves");
    const std::string a = winnex::describe_tool_call("WebFetch", winnex::json::object());
    const std::string b = winnex::describe_tool_call("WebSearch", winnex::json::object());
    check(!a.empty() && !b.empty(), "both produce a sentence");
    check(a == b, "and the same one, because the operator sees the same thing");
}

}  // namespace

int main() {
    std::printf("test_app_report — what happened, described\n");
    test_each_tool_names_its_target();
    test_a_missing_argument_still_produces_a_sentence();
    test_a_non_string_argument_is_not_crash();
    test_an_object_that_is_not_an_object();
    test_an_unknown_tool_is_named();
    test_a_long_command_is_truncated();
    test_web_tools_do_not_need_an_argument();
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
