// mcp.hpp — the Model Context Protocol, client side.
//
// WHY THIS EXISTS
// ---------------
// The product's memory — winnex-men — is an MCP server. Without a client, the
// agent cannot reach it, and the thing being sold (memory with a completeness
// proof) is not available to the thing that should be using it. Measured in
// the comparison: 4 of 62 flags surveyed were MCP, and they were the four
// that matter most.
//
// WHAT IT TALKS TO
// ----------------
// MCP over stdio: the client spawns the server as a child process and
// exchanges newline-delimited JSON-RPC on its stdin and stdout. That is the
// transport every MCP server offers, including the ones written in Python.
//
// The three calls an agent needs:
//
//   initialize   handshake, and the server's `instructions` — the text that
//                tells the model when to use the tools it is about to receive
//   tools/list   the tool definitions, which are merged into the model's
//                tool list as if they were built in
//   tools/call   run one, returning text that becomes a tool_result
//
// FAILURE POLICY
// --------------
// A server that will not start, or that dies mid-call, disables MCP for the
// session and says so. It never blocks the session: the agent still works
// without memory, it just works worse, and a silent degradation would be
// worse than a loud one.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_MCP_HPP
#define WINNEX_MCP_HPP

#include <cstdio>
#include <string>
#include <vector>

#include "winnex/message.hpp"
#include "winnex/tools.hpp"

namespace winnex {

// One MCP server, running as a child process.
class McpServer {
public:
    // Starts `command args...` and performs the initialize handshake.
    //
    // Throws std::runtime_error when the process cannot start or the
    // handshake fails — the caller decides whether that disables the session
    // or only this server.
    McpServer(const std::string& command, const std::vector<std::string>& args,
              const std::vector<std::pair<std::string, std::string>>& env,
              int timeout_seconds = 30);
    ~McpServer();

    McpServer(const McpServer&) = delete;
    McpServer& operator=(const McpServer&) = delete;

    // The server's name and the instructions it asked to be shown to the
    // model. Both come from the initialize response.
    const std::string& name() const { return name_; }
    const std::string& instructions() const { return instructions_; }

    // Tool definitions, converted to the shape the model expects. Tool names
    // are prefixed with the server name, because two servers may both offer
    // `search` and the model must be able to tell them apart.
    std::vector<ToolSpec> list_tools();

    // Runs one tool and returns its text output.
    //
    // A JSON-RPC error, or a result marked `isError`, becomes
    // `ToolResult::error` rather than an exception: the model should read the
    // failure and adapt, not lose the turn.
    ToolResult call(const std::string& tool_name, const json& arguments);

    bool alive() const { return process_ != nullptr; }

private:
    // Writes one request and reads until the response with `id` arrives.
    // Notifications from the server are skipped.
    bool request(const std::string& method, const json& params, json* result,
                 std::string* error);

    bool send(const json& message, std::string* error);
    bool receive(json* message, std::string* error);

    FILE* process_ = nullptr;
    int pid_ = -1;
    long next_id_ = 1;
    std::string name_;
    std::string instructions_;

    // Tools discovered once and reused: the list does not change during a
    // session, and re-asking on every turn is a round-trip for nothing.
    std::vector<ToolSpec> tools_;
    bool tools_known_ = false;
};

// Reads an MCP configuration file and starts every server in it.
//
// The shape is the one every MCP client uses:
//
//   {"mcpServers": {"name": {"command": "...", "args": [...], "env": {...}}}}
//
// A server that fails to start is reported in `errors` and skipped; the
// others still load.
std::vector<std::unique_ptr<McpServer>> load_mcp_servers(
    const std::string& config_path, std::vector<std::string>* errors);

}  // namespace winnex

#endif  // WINNEX_MCP_HPP
