// test_foundation.cpp — the project's rules, and the ways they must not fail.
//
// A rules file has one job: when it says a command may not run, that command
// does not run. The failure that matters is the quiet one — a file with a typo
// that parses as "no rules", so the session runs unguarded while the
// repository believes itself protected.

#include "winnex/foundation.hpp"
#include "winnex/tools.hpp"

#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int failures = 0;
fs::path sandbox;

void check(bool condition, const char* what) {
    if (condition) std::printf("  ok    %s\n", what);
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

void write_foundation(const std::string& content) {
    std::ofstream out(sandbox / "winnex_foundation.json", std::ios::trunc);
    out << content;
}

void test_reads_every_field() {
    section("a complete file");

    write_foundation(R"({
      "instructions": "This is a payments service. Never touch migrations/.",
      "deny_commands": ["rm -rf", "git push"],
      "deny_tools": ["WebFetch"],
      "writable_paths": ["src/", "tests/"],
      "verify_commands": ["python3 -m pytest -q"]
    })");

    winnex::Foundation foundation;
    std::vector<std::string> errors;
    const bool loaded = winnex::load_foundation(sandbox.string(), &foundation, &errors);

    check(loaded, "the file loads");
    check(errors.empty(), "without errors");
    check(foundation.instructions.find("payments") != std::string::npos,
          "instructions are read");
    check(foundation.deny_commands.size() == 2, "both forbidden commands are read");
    check(foundation.deny_tools.size() == 1, "the forbidden tool is read");
    check(foundation.writable_paths.size() == 2, "the writable paths are read");
    check(foundation.verify_commands.size() == 1, "the verify command is read");
    check(!foundation.source_path.empty(), "the source path is recorded");
}

// The quiet failure: a broken file must not read as "no rules".
void test_broken_file_is_an_error_not_a_default() {
    section("a file that does not parse");

    write_foundation("{ this is not json ");
    winnex::Foundation foundation;
    std::vector<std::string> errors;
    const bool loaded = winnex::load_foundation(sandbox.string(), &foundation, &errors);

    check(!loaded, "a broken file is reported as a failure");
    check(!errors.empty(), "with an explanation");
    check(errors.front().find("NOT in effect") != std::string::npos,
          "and says plainly that the rules are not in effect");
}

void test_no_file_means_defaults() {
    section("no file");

    fs::remove(sandbox / "winnex_foundation.json");
    winnex::Foundation foundation;
    std::vector<std::string> errors;
    const bool loaded = winnex::load_foundation(sandbox.string(), &foundation, &errors);

    check(loaded, "a missing file is not an error");
    check(foundation.empty(), "and yields no rules");
    check(foundation.source_path.empty(), "with no source recorded");
}

// The rule has to hold where it counts: at the tool.
void test_deny_commands_stops_the_shell() {
    section("deny_commands reaches the shell");

    fs::create_directories(sandbox / "victim");
    std::ofstream(sandbox / "victim" / "keep.txt") << "keep me";

    winnex::ToolContext context;
    context.working_dir = sandbox.string();
    context.allowed_root = sandbox.string();
    context.deny_commands = {"rm -rf"};

    const auto blocked = winnex::dispatch_safe(
        context, winnex::ContentBlock::make_tool_use(
                     "1", "Bash", {{"command", "rm -rf victim"}}));

    check(blocked.is_error, "the command is refused");
    check(blocked.output.find("forbids") != std::string::npos, "and says why");
    check(fs::exists(sandbox / "victim" / "keep.txt"), "the files are untouched");

    // Leading whitespace must not slip past the check.
    const auto padded = winnex::dispatch_safe(
        context, winnex::ContentBlock::make_tool_use(
                     "2", "Bash", {{"command", "   rm -rf victim"}}));
    check(padded.is_error, "leading whitespace does not evade the rule");
    check(fs::exists(sandbox / "victim" / "keep.txt"), "and the files are still there");

    // A command that merely mentions the forbidden one is not blocked: the
    // rule is a prefix, and saying what the prefix costs is more honest than
    // pretending it is a parser.
    const auto mentioned = winnex::dispatch_safe(
        context, winnex::ContentBlock::make_tool_use(
                     "3", "Bash", {{"command", "echo 'never run rm -rf here'"}}));
    check(!mentioned.is_error, "a command that only mentions the prefix runs");
    check(mentioned.output.find("never run") != std::string::npos,
          "and its output comes back");
}

void test_prompt_carries_the_rules() {
    section("the prompt block");

    winnex::Foundation foundation;
    foundation.instructions = "Follow PEP 8.";
    foundation.deny_commands = {"git push"};
    foundation.verify_commands = {"python3 -m pytest -q"};

    const std::string block = winnex::foundation_prompt(foundation);
    check(block.find("Follow PEP 8.") != std::string::npos, "instructions are included");
    check(block.find("git push") != std::string::npos, "forbidden commands are listed");
    check(block.find("pytest") != std::string::npos, "verify commands are listed");
    check(block.find("failure you must report") != std::string::npos,
          "and the verify rule says what a failure means");

    winnex::Foundation empty;
    check(winnex::foundation_prompt(empty).empty(), "an empty foundation adds nothing");
}

// The mode is a closed set, and an unknown value falls back to the restrictive
// default. A typo must not widen what the agent may do.
void test_mode_is_read_and_validated() {
    section("mode");

    const std::string dir = (sandbox / "modes").string();
    fs::create_directories(dir);

    auto write_foundation = [&](const std::string& text) {
        std::ofstream out(fs::path(dir) / "winnex_foundation.json");
        out << text;
    };

    auto load = [&] {
        winnex::Foundation found;
        std::vector<std::string> errors;
        winnex::load_foundation(dir, &found, &errors);
        return found;
    };

    write_foundation(R"({"mode":"container","plugin_dirs":["plugins"]})");
    {
        const auto found = load();
        check(found.mode == "container", "container mode is read");
        check(found.plugin_dirs.size() == 1, "plugin_dirs is read");
        check(found.plugin_dirs.at(0) == "plugins", "and kept as written");
    }

    write_foundation(R"({"mode":"plan"})");
    check(load().mode == "plan", "plan mode is read");

    // A mode that does not exist must not be taken at face value.
    write_foundation(R"({"mode":"root-sem-limites"})");
    check(load().mode == "container",
          "an unknown mode falls back to container: the mode that does not dirty "
          "this machine, never the permissive one");

    // No mode at all keeps the previous behaviour.
    write_foundation(R"({"deny_commands":["rm -rf"]})");
    check(load().mode == "container",
          "absent mode means container — a project that says nothing gets the "
          "setting that protects the machine");
}

// The default matters more than any other setting here: a directory that says
// nothing must not dirty the machine. Claude Code runs on the host and leaves
// what it leaves; this is the difference the project exists to make.
void test_a_new_directory_gets_container_mode() {
    section("a new project defaults to container");

    const std::string dir = (sandbox / "fresh").string();
    fs::create_directories(dir);

    std::string created;
    std::string error;
    check(winnex::write_default_foundation(dir, false, &created, &error),
          "a foundation is written for a directory that has none");
    check(fs::exists(created), "and the file is there");

    // It must be valid JSON — measured: the first version of this file wrote a
    // literal newline inside a string and refused to load.
    winnex::Foundation found;
    std::vector<std::string> errors;
    check(winnex::load_foundation(dir, &found, &errors), "the written file loads");
    check(found.mode == "container",
          "and its mode is container, not device: the safe default is the one a "
          "user has to opt out of");
    check(errors.empty(), "without warnings");

    // A second call must not overwrite a file the user has since edited.
    check(!winnex::write_default_foundation(dir, false, &created, &error),
          "an existing foundation is not replaced");
    check(winnex::write_default_foundation(dir, true, &created, &error),
          "unless force is set");
}

// The four modes have to be read, and an unknown one must not be taken at face
// value — a typo that silently widens what the agent does is the failure this
// guards against.
void test_the_four_modes() {
    section("the four modes");

    const std::string dir = (sandbox / "modes4").string();
    fs::create_directories(dir);
    auto load_with = [&](const std::string& text) {
        {
            std::ofstream out(fs::path(dir) / "winnex_foundation.json", std::ios::trunc);
            out << text;
            out.close();
        }
        winnex::Foundation found;
        std::vector<std::string> errors;
        winnex::load_foundation(dir, &found, &errors);
        return found;
    };

    check(load_with(R"({"mode":"device"})").mode == "device", "device is read");
    check(load_with(R"({"mode":"container"})").mode == "container", "container is read");
    check(load_with(R"({"mode":"remote","remote_host":"user@host","remote_dir":"/srv/x"})").mode ==
              "remote",
          "remote is read");
    check(load_with(R"({"mode":"plan"})").mode == "plan", "plan is read");

    // The old name for device keeps working: a project file written before the
    // field was renamed must not change behaviour.
    check(load_with(R"({"mode":"host"})").mode == "device", "host is accepted as device");

    // A typo falls back to the SAFE mode, not the permissive one.
    check(load_with(R"({"mode":"devices"})").mode == "container",
          "an unknown mode falls back to container, never to device");

    // Remote without a host is a configuration the run has to report.
    {
        const auto found = load_with(R"({"mode":"remote"})");
        check(found.mode == "remote", "remote is kept even with no host");
        check(found.remote_host.empty(), "and the missing host is visible to the caller");
    }
}

}  // namespace

int main() {
    sandbox = fs::temp_directory_path() / ("winnex_foundation_" + std::to_string(::getpid()));
    fs::create_directories(sandbox);
    // The override must not leak in from the environment running the tests.
    ::unsetenv("WNNEX_FOUNDATION");

    test_mode_is_read_and_validated();
    test_a_new_directory_gets_container_mode();
    test_the_four_modes();
    test_reads_every_field();
    test_broken_file_is_an_error_not_a_default();
    test_no_file_means_defaults();
    test_deny_commands_stops_the_shell();
    test_prompt_carries_the_rules();

    fs::remove_all(sandbox);
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
