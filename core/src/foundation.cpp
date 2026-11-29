// foundation.cpp — reading and rendering the project's rules.

#include "winnex/foundation.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

#include <nlohmann/json.hpp>

#include "winnex/message.hpp"   // nlohmann::json

namespace fs = std::filesystem;
using nlohmann::json;

namespace winnex {
namespace {

std::vector<std::string> string_list(const json& value, const char* key) {
    std::vector<std::string> out;
    if (!value.contains(key)) return out;
    const json& entry = value[key];
    if (entry.is_string()) {
        // A single string is accepted for a one-element list: a file with
        // five commands and one is not worth a syntax error.
        out.push_back(entry.get<std::string>());
    } else if (entry.is_array()) {
        for (const auto& item : entry) {
            if (item.is_string()) out.push_back(item.get<std::string>());
        }
    }
    return out;
}

bool read_file(const std::string& path, std::string* text, std::string* error) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        *error = "cannot open " + path;
        return false;
    }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    *text = buffer.str();
    return true;
}

}  // namespace

bool load_foundation(const std::string& directory, Foundation* foundation,
                     std::vector<std::string>* errors) {
    *foundation = Foundation{};
    auto report = [errors](const std::string& message) {
        if (errors) errors->push_back(message);
    };

    // The explicit override first: a test or a wrapper script needs to point
    // at a file without changing the working directory.
    std::vector<std::string> candidates;
    if (const char* explicit_path = std::getenv("WNNEX_FOUNDATION")) {
        if (*explicit_path) candidates.emplace_back(explicit_path);
    }
    candidates.push_back((fs::path(directory) / "winnex_foundation.json").string());
    candidates.push_back((fs::path(directory) / ".winnex" / "foundation.json").string());

    std::string chosen;
    std::error_code ec;
    for (const auto& candidate : candidates) {
        if (fs::is_regular_file(candidate, ec)) {
            chosen = candidate;
            break;
        }
    }
    if (chosen.empty()) return true;   // no file: the defaults are the answer

    std::string text;
    std::string error;
    if (!read_file(chosen, &text, &error)) {
        report(error);
        return false;
    }

    const json parsed = json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded()) {
        // Not silently ignored. A project that forbids a command and has a
        // broken file must not run unguarded while claiming to be guarded.
        report("the foundation file is not valid JSON: " + chosen +
               " — the project's rules are NOT in effect");
        return false;
    }
    if (!parsed.is_object()) {
        report("the foundation file must contain a JSON object: " + chosen);
        return false;
    }

    foundation->source_path = chosen;
    foundation->instructions = parsed.value("instructions", "");
    foundation->deny_commands = string_list(parsed, "deny_commands");
    foundation->deny_tools = string_list(parsed, "deny_tools");
    foundation->writable_paths = string_list(parsed, "writable_paths");
    foundation->verify_commands = string_list(parsed, "verify_commands");
    foundation->plugin_dirs = string_list(parsed, "plugin_dirs");

    // The mode is a closed set. An unknown value is reported and falls back to
    // host, which is the restrictive default: a typo must not silently widen
    // what the agent may do.
    foundation->mode = parsed.value("mode", "container");
    // `host` is accepted as a synonym for `device`: the field used to be called
    // host, and a project file written before this change must keep working.
    if (foundation->mode == "host") foundation->mode = "device";
    if (foundation->mode != "device" && foundation->mode != "container" &&
        foundation->mode != "remote" && foundation->mode != "plan") {
        report("unknown mode \"" + foundation->mode +
               "\" in the foundation file; using container — the default that does "
               "not touch this machine. Accepted: device, container, remote, plan");
        foundation->mode = "container";
    }

    foundation->remote_host = parsed.value("remote_host", "");
    foundation->remote_dir = parsed.value("remote_dir", "");
    foundation->remote_ssh_args = parsed.value("remote_ssh_args", "");
    foundation->container_image = parsed.value("container_image", "");

    // A remote mode with no host is a configuration a user will hit: reported
    // here, and the run refuses rather than silently doing the work locally.
    if (foundation->mode == "remote" && foundation->remote_host.empty()) {
        report("mode is \"remote\" but remote_host is empty; the agent cannot reach "
               "a machine that was not named");
    }

    // A deny entry that is empty would match every command.
    for (const auto& command : foundation->deny_commands) {
        if (command.empty()) {
            report("the foundation lists an empty deny_commands entry, which would "
                   "match every command; it is ignored");
        }
    }
    return true;
}

std::string foundation_prompt(const Foundation& foundation) {
    if (foundation.empty()) return "";

    std::string block = "\n\n# Project rules";
    if (!foundation.source_path.empty()) {
        block += " (from " + foundation.source_path + ")";
    }
    block += "\n";

    if (!foundation.instructions.empty()) {
        block += "\n" + foundation.instructions + "\n";
    }
    if (!foundation.deny_commands.empty()) {
        block += "\nCommands that must NOT be run in this project:\n";
        for (const auto& command : foundation.deny_commands) {
            block += "  - " + command + "\n";
        }
    }
    if (!foundation.deny_tools.empty()) {
        block += "\nTools that are not available in this project:";
        for (const auto& tool : foundation.deny_tools) block += " " + tool;
        block += "\n";
    }
    if (!foundation.writable_paths.empty()) {
        block += "\nOnly these paths may be written:";
        for (const auto& path : foundation.writable_paths) block += " " + path;
        block += "\n";
    }
    if (!foundation.verify_commands.empty()) {
        block += "\nBefore saying a task is done, run these and report the result:\n";
        for (const auto& command : foundation.verify_commands) {
            block += "  - " + command + "\n";
        }
        block += "A non-zero exit is a failure you must report; do not describe a "
                 "task as complete when one of these fails.\n";
    }
    return block;
}

}  // namespace winnex

namespace winnex {

bool write_default_foundation(const std::string& directory, bool force,
                              std::string* created_path, std::string* error) {
    std::error_code ec;
    const fs::path dir(directory);
    if (!fs::is_directory(dir, ec)) {
        if (error) *error = directory + " is not a directory";
        return false;
    }

    const fs::path file = dir / "winnex_foundation.json";
    if (fs::exists(file, ec) && !force) {
        if (created_path) *created_path = file.string();
        return false;
    }

    // The default is container, and the file says why in a field the model
    // reads. A user who wants the machine can change one word; a user who does
    // nothing gets the setting that does not leave anything behind.
    // Built with the JSON library, not written as a literal: a hand-written
    // file with an escaped newline inside a string is one editor away from
    // being invalid JSON, and an invalid foundation is fatal at load — measured
    // on this very file, which shipped with a literal newline in "instructions"
    // and refused to start.
    const json default_foundation = {
        {"mode", "container"},
        {"instructions",
         "This file tells winnex-code how to work in this directory. It was "
         "created on first use and you are meant to edit it.\n\n"
         "mode decides where the agent works:\n"
         "  container  a disposable container, mounted only at this project. Nothing "
         "lands on the machine: no packages, no ~/.cache, no /usr/local/bin entries. "
         "This is the default and the reason it exists.\n"
         "  device     this machine, under bubblewrap and the allowed root. For work "
         "that needs the real hardware: a GPU, a serial port, a service already "
         "installed.\n"
         "  remote     another machine over SSH. Set remote_host below.\n"
         "  plan       read-only investigation that ends in a plan; nothing runs."},
        {"deny_commands", json::array()},
        {"deny_tools", json::array()},
        {"writable_paths", json::array()},
        {"verify_commands", json::array()},
        {"remote_host", ""},
        {"remote_dir", ""},
        {"remote_ssh_args", ""},
        {"container_image", "winnex-code-cpp:xy"},
    };
    const std::string content = default_foundation.dump(2) + "\n";

    {
        std::ofstream output(file, std::ios::trunc);
        if (!output) {
            if (error) *error = "cannot write " + file.string();
            return false;
        }
        output << content;
        if (!output) {
            if (error) *error = "write failed for " + file.string();
            return false;
        }
    }
    if (created_path) *created_path = file.string();
    return true;
}

}  // namespace winnex
