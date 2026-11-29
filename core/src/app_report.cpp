// app_report.cpp — what happened, described for whoever reads it.
//
// WHY THIS FILE EXISTS
// --------------------
// The engine has the events; a UI and the user have only stdout. Translating
// "Read with {file_path: arquitetura.md}" into "reading arquitetura.md" is a
// PURE FUNCTION — a tool name and JSON go in, one sentence comes out. It keeps
// no state, depends on no `observer`, and depends on no `stream_json`.
//
// MEASURED 2026-11-19: it was a 40-line lambda inside `main()`, next to
// `emit_event` and the five observer callbacks — separated by nothing but
// proximity. The data-flow matrix showed that no variable of `main()` feeds it:
// it needs only `winnex::json`.
//
// WHY THE FRASE IS NOT IN ENGLISH
// -------------------------------
// The grammar of the sentence is Portuguese because it is what the operator
// reads in the terminal, and because changing it would change the product's
// visible output. The project convention says code is English end to end, and
// the sentence the user sees IS output — see README, Conventions. This is the
// one string in the file that is deliberately exempt, and it is exempt because
// it is the product's voice, not the code's.
#include "winnex/cli_options.hpp"

#include <string>

#include "winnex/message.hpp"   // winnex::json

namespace winnex {

// Portuguese tool descriptions, next to the English code that produces them.
std::string describe_tool_call(const std::string& name,
                               const winnex::json& input) {
    auto text_of = [&input](const char* key) -> std::string {
        if (!input.is_object() || !input.contains(key)) return "";
        if (!input[key].is_string()) return "";
        return input[key].get<std::string>();
    };
    if (name == "Read") {
        const std::string file = text_of("file_path");
        return file.empty() ? "lendo um arquivo" : "lendo " + file;
    }
    if (name == "Grep") {
        const std::string pattern = text_of("pattern");
        return pattern.empty() ? "procurando no código" : "procurando \"" + pattern + "\"";
    }
    if (name == "Glob") {
        const std::string pattern = text_of("pattern");
        return pattern.empty() ? "listando arquivos" : "listando " + pattern;
    }
    if (name == "Bash") {
        std::string command = text_of("command");
        if (command.size() > 60) command = command.substr(0, 60) + "…";
        return command.empty() ? "executando um comando" : "executando: " + command;
    }
    if (name == "Write") {
        const std::string file = text_of("file_path");
        return file.empty() ? "escrevendo um arquivo" : "escrevendo " + file;
    }
    if (name == "Edit") {
        const std::string file = text_of("file_path");
        return file.empty() ? "editando um arquivo" : "editando " + file;
    }
    if (name == "WebFetch" || name == "WebSearch") {
        return "consultando a web";
    }
    if (name == "TodoWrite") {
        return "organizando as etapas";
    }
    return "usando " + name;
}

}  // namespace winnex
