// test_plugin.cpp — loading a real .so, and the ways loading must fail.
//
// The plugin system shipped for a while without this file, and in that time
// nothing called `load_plugins` at all: the plugin compiled, was installed,
// and was unreachable. A test that only checked the loader would not have
// caught that either. So the first test here builds a plugin, loads it, and
// calls it through `ToolResult::from_plugin_json` — the exact path the agent
// uses.

#include "winnex/plugin.hpp"
#include "winnex/tools.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) std::printf("  ok    %s\n", what);
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

// Writes a small plugin in C and compiles it, so the test exercises the real
// ABI rather than a mock of it.
bool build_fixture_plugin(const fs::path& directory, std::string* error) {
    const std::string source = R"C(
const char* winnex_plugin_name(void) { return "fixture"; }
const char* winnex_plugin_version(void) { return "0.0.1"; }
static const char* SPECS[] = {
    "{\"name\":\"fixture_echo\",\"description\":\"Echo a value back.\","
    "\"input_schema\":{\"type\":\"object\",\"properties\":{}}}",
    "{\"name\":\"fixture_bad\",\"description\":\"Not JSON.\","
    "\"input_schema\":{\"type\":\"object\",\"properties\":{}}}",
};
int winnex_plugin_tool_count(void) { return 2; }
const char* winnex_plugin_tool_spec(int i) {
    return (i == 0 || i == 1) ? SPECS[i] : 0;
}
const char* winnex_plugin_tool_call(const char* name, const char* args) {
    (void)args;
    if (name && name[0] == 'f' && name[8] == 'e')
        return "{\"output\":\"echoed\",\"is_error\":false}";
    return "this is not json at all";
}
)C";
    const fs::path source_path = directory / "fixture.c";
    {
        std::ofstream out(source_path);
        if (!out) { *error = "cannot write the fixture source"; return false; }
        out << source;
    }
    const std::string command = "cc -shared -fPIC -o '" +
                                (directory / "fixture.so").string() + "' '" +
                                source_path.string() + "' 2>/dev/null";
    if (std::system(command.c_str()) != 0) {
        *error = "cc is not available; the fixture plugin was not built";
        return false;
    }
    return true;
}

void test_loads_a_real_plugin(const fs::path& directory) {
    section("a plugin written in C is loaded and called");

    std::vector<std::string> errors;
    const auto plugins = winnex::load_plugins(directory.string(), &errors);

    check(errors.empty(), "loading reported no errors");
    check(plugins.size() == 1, "one plugin was loaded");
    if (plugins.empty()) return;

    const auto& plugin = plugins.front();
    check(plugin.name == "fixture", "the name crosses the C boundary");
    check(plugin.version == "0.0.1", "so does the version");
    check(plugin.tools.size() == 2, "both tool specs were read");

    bool echo_found = false;
    for (const auto& spec : plugin.tools) {
        if (spec.name == "fixture_echo") echo_found = true;
        check(!spec.description.empty(), ("spec has a description: " + spec.name).c_str());
    }
    check(echo_found, "the specs carry their names");

    // The whole path the agent uses: call, then read the answer.
    const std::string answer = plugin.call("fixture_echo", "{}");
    check(!answer.empty(), "the call returned something");
    const winnex::ToolResult result = winnex::ToolResult::from_plugin_json(answer);
    check(!result.is_error, "the answer is not an error");
    check(result.output == "echoed", "the output came back intact");

    // A plugin that answers with garbage must be an error, not an empty
    // success — otherwise it looks like a tool that found nothing.
    const winnex::ToolResult bad =
        winnex::ToolResult::from_plugin_json(plugin.call("fixture_bad", "{}"));
    check(bad.is_error, "a non-JSON answer is an error");
    check(bad.output.find("not") != std::string::npos,
          "the error shows what came back");
}

void test_missing_directory_is_reported_not_fatal() {
    section("a missing plugin directory");

    std::vector<std::string> errors;
    const auto plugins = winnex::load_plugins("/nonexistent/plugin/dir/xyz", &errors);
    check(plugins.empty(), "nothing is loaded");
    // Silence here would hide a typo in --plugin-dir.
    check(!errors.empty(), "the failure is reported");
}

void test_empty_answer_is_an_error() {
    section("edge cases of the answer reader");

    check(winnex::ToolResult::from_plugin_json("").is_error,
          "an empty answer is an error");
    check(winnex::ToolResult::from_plugin_json("[]").is_error,
          "an array is not an answer object");
    // An object shaped wrong is still wrong: echoing the raw JSON into
    // `output` would hand the model `{}` as if it were a tool result.
    const auto hollow = winnex::ToolResult::from_plugin_json("{}");
    check(hollow.is_error, "an object with no output is an error");
    check(hollow.output.find("no \"output\"") != std::string::npos,
          "and the error says what was missing");
    const auto flagged = winnex::ToolResult::from_plugin_json(
        "{\"output\":\"nope\",\"is_error\":true}");
    check(flagged.is_error, "is_error is honoured");
    check(flagged.output == "nope", "and the text is kept");
}

}  // namespace

int main() {
    const fs::path sandbox =
        fs::temp_directory_path() / ("winnex_plugin_" + std::to_string(::getpid()));
    fs::create_directories(sandbox);

    std::string error;
    if (build_fixture_plugin(sandbox, &error)) {
        test_loads_a_real_plugin(sandbox);
    } else {
        std::printf("\n== fixture plugin ==\n  SKIP  %s\n", error.c_str());
    }
    test_missing_directory_is_reported_not_fatal();
    test_empty_answer_is_an_error();

    fs::remove_all(sandbox);
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
