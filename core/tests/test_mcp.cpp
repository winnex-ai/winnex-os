// test_mcp.cpp — the MCP client, against a real server.
//
// A mock would prove the JSON-RPC framing agrees with itself. The question
// that matters is whether this client can drive an actual MCP server — the
// one the product ships — and read its tools and results.

#include "winnex/mcp.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) std::printf("  ok    %s\n", what);
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

void test_missing_server_is_an_error() {
    section("a server that cannot start");

    // The failure has to surface here, not as a hang mid-session.
    bool threw = false;
    try {
        winnex::McpServer server("/nonexistent/binary", {}, {});
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "an unreachable server raises instead of hanging");
}

void test_bad_config_is_reported() {
    section("config");

    std::vector<std::string> errors;
    const auto servers = winnex::load_mcp_servers("/nonexistent/config.json", &errors);
    check(servers.empty(), "no servers from a missing file");
    check(!errors.empty(), "the failure is reported");
}

void test_live_men(const char* python, const char* home) {
    section("live: winnex-men");

    winnex::McpServer server(python, {"-m", "winnex_claude_men.server"},
                             {{"WNNX_MEN_HOME", home}});

    check(!server.name().empty(), "the server identified itself");
    std::printf("      server: %s\n", server.name().c_str());

    // The instructions are what tells the model when to use the tools. A
    // server that sends none leaves the model guessing.
    check(!server.instructions().empty(), "the server sent instructions");

    const auto tools = server.list_tools();
    check(!tools.empty(), "the server offers tools");
    std::printf("      %zu tools\n", tools.size());

    // Names are qualified so two servers offering `search` can be told apart.
    bool qualified = true;
    for (const auto& tool : tools) {
        if (tool.name.rfind("mcp__", 0) != 0) qualified = false;
    }
    check(qualified, "tool names are prefixed with the server name");

    // Asking twice must not double the list: it is cached after the first.
    check(server.list_tools().size() == tools.size(), "the tool list is cached");

    if (!tools.empty()) {
        const auto result = server.call(tools[0].name,
                                        {{"query", "VRAM do observer"}, {"k", 2}});
        check(!result.is_error, "a call succeeds");
        check(!result.output.empty(), "the call returns content");
        std::printf("      %.90s...\n", result.output.c_str());
    }

    // An unknown tool is the model's mistake, and it must come back as
    // information rather than an exception that loses the turn.
    const auto missing = server.call("mcp__winnex-men__does_not_exist", {});
    check(missing.is_error, "an unknown tool is reported, not thrown");
}

}  // namespace

int main() {
    test_missing_server_is_an_error();
    test_bad_config_is_reported();

    const char* python = std::getenv("WNNEX_MCP_PYTHON");
    const char* home = std::getenv("WNNEX_MCP_HOME");
    if (python && home) {
        test_live_men(python, home);
    } else {
        std::printf("\nWNNEX_MCP_PYTHON/HOME not set: skipping the live test\n");
    }

    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
