// mcp.cpp — MCP over stdio.

#include "winnex/mcp.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>

namespace winnex {
namespace {

constexpr const char* kProtocolVersion = "2024-11-05";

// The prefix applied to MCP tool names. Two servers may both offer `search`,
// and the model must be able to tell which one it is calling.
std::string qualify(const std::string& server, const std::string& tool) {
    return "mcp__" + server + "__" + tool;
}

// FILE* handles for each running server, keyed by pid. Kept here so the class
// carries one stdio handle, not two.
std::map<int, FILE*>& reader_registry() {
    static std::map<int, FILE*> registry;
    return registry;
}

// Splits "mcp__server__tool" back into its parts.
bool unqualify(const std::string& qualified, std::string* server, std::string* tool) {
    const std::string prefix = "mcp__";
    if (qualified.rfind(prefix, 0) != 0) return false;
    const auto separator = qualified.find("__", prefix.size());
    if (separator == std::string::npos) return false;
    *server = qualified.substr(prefix.size(), separator - prefix.size());
    *tool = qualified.substr(separator + 2);
    return true;
}

}  // namespace

McpServer::McpServer(const std::string& command, const std::vector<std::string>& args,
                     const std::vector<std::pair<std::string, std::string>>& env,
                     int timeout_seconds) {
    int to_child[2];
    int from_child[2];
    if (::pipe(to_child) != 0 || ::pipe(from_child) != 0) {
        throw std::runtime_error("cannot create pipes for the MCP server");
    }

    pid_ = ::fork();
    if (pid_ < 0) {
        throw std::runtime_error("cannot fork for the MCP server");
    }

    if (pid_ == 0) {
        // Child: stdin and stdout become the pipes, stderr is left alone so a
        // server's own diagnostics reach the terminal.
        ::dup2(to_child[0], STDIN_FILENO);
        ::dup2(from_child[1], STDOUT_FILENO);
        ::close(to_child[0]);
        ::close(to_child[1]);
        ::close(from_child[0]);
        ::close(from_child[1]);

        for (const auto& [key, value] : env) ::setenv(key.c_str(), value.c_str(), 1);

        std::vector<std::string> owned{command};
        owned.insert(owned.end(), args.begin(), args.end());
        std::vector<char*> argv;
        argv.reserve(owned.size() + 1);
        for (auto& item : owned) argv.push_back(item.data());
        argv.push_back(nullptr);

        ::execvp(command.c_str(), argv.data());
        std::fprintf(stderr, "cannot exec MCP server %s: %s\n", command.c_str(),
                     std::strerror(errno));
        ::_exit(127);
    }

    ::close(to_child[0]);
    ::close(from_child[1]);

    // Buffered FILE* on both ends: the protocol is line-delimited, and
    // line-buffering here would add a flush per character-level write.
    process_ = ::fdopen(to_child[1], "w");
    FILE* reader = ::fdopen(from_child[0], "r");
    if (!process_ || !reader) {
        throw std::runtime_error("cannot wrap the MCP pipes");
    }
    ::setvbuf(process_, nullptr, _IOLBF, 0);
    ::setvbuf(reader, nullptr, _IOLBF, 0);

    reader_registry()[pid_] = reader;

    json result;
    std::string error;
    const json params = {{"protocolVersion", kProtocolVersion},
                         {"capabilities", json::object()},
                         {"clientInfo", {{"name", "winnex-code-cpp"}, {"version", "0.1.0"}}}};

    if (!request("initialize", params, &result, &error)) {
        throw std::runtime_error("MCP initialize failed: " + error);
    }

    if (result.contains("serverInfo")) {
        name_ = result["serverInfo"].value("name", command);
    } else {
        name_ = command;
    }
    instructions_ = result.value("instructions", "");

    // The protocol requires this notification after initialize. Servers that
    // wait for it will not answer tools/list before they get it.
    send({{"jsonrpc", "2.0"}, {"method", "notifications/initialized"}}, &error);

    (void)timeout_seconds;
}

McpServer::~McpServer() {
    if (process_) {
        std::fclose(process_);
        process_ = nullptr;
    }
    auto& registry = reader_registry();
    auto found = registry.find(pid_);
    if (found != registry.end()) {
        std::fclose(found->second);
        registry.erase(found);
    }
    if (pid_ > 0) {
        ::kill(pid_, SIGTERM);
        int status = 0;
        ::waitpid(pid_, &status, WNOHANG);
    }
}

bool McpServer::send(const json& message, std::string* error) {
    if (!process_) {
        *error = "server is not running";
        return false;
    }
    const std::string line = message.dump() + "\n";
    if (std::fwrite(line.data(), 1, line.size(), process_) != line.size()) {
        *error = "cannot write to the MCP server";
        return false;
    }
    std::fflush(process_);
    return true;
}

bool McpServer::receive(json* message, std::string* error) {
    FILE* reader = reader_registry()[pid_];
    if (!reader) {
        *error = "no reader for the MCP server";
        return false;
    }

    char* line = nullptr;
    size_t capacity = 0;
    const ssize_t got = ::getline(&line, &capacity, reader);
    if (got <= 0) {
        std::free(line);
        *error = "the MCP server closed the connection";
        return false;
    }

    try {
        *message = json::parse(std::string(line, static_cast<std::size_t>(got)));
    } catch (const std::exception& exception) {
        std::free(line);
        *error = std::string("the MCP server sent invalid JSON: ") + exception.what();
        return false;
    }
    std::free(line);
    return true;
}

bool McpServer::request(const std::string& method, const json& params, json* result,
                        std::string* error) {
    const long id = next_id_++;
    json message = {{"jsonrpc", "2.0"}, {"id", id}, {"method", method}};
    if (!params.is_null()) message["params"] = params;

    if (!send(message, error)) return false;

    // Read until the response with this id. Servers may emit notifications
    // (logging, progress) between the request and its answer, and treating the
    // first message as the answer would desynchronise the stream.
    for (int guard = 0; guard < 1000; ++guard) {
        json incoming;
        if (!receive(&incoming, error)) return false;

        if (!incoming.contains("id") || incoming["id"].is_null()) continue;   // notification
        if (incoming["id"].get<long>() != id) continue;                        // stale

        if (incoming.contains("error")) {
            const auto& failure = incoming["error"];
            *error = failure.is_object() ? failure.value("message", "unknown error")
                                         : failure.dump();
            return false;
        }
        *result = incoming.value("result", json::object());
        return true;
    }
    *error = "no response after 1000 messages";
    return false;
}

std::vector<ToolSpec> McpServer::list_tools() {
    if (tools_known_) return tools_;

    json result;
    std::string error;
    if (!request("tools/list", json::object(), &result, &error)) {
        throw std::runtime_error("MCP tools/list failed: " + error);
    }

    tools_.clear();
    if (result.contains("tools") && result["tools"].is_array()) {
        for (const auto& tool : result["tools"]) {
            ToolSpec spec;
            spec.name = qualify(name_, tool.value("name", ""));
            spec.description = tool.value("description", "");
            spec.input_schema = tool.value("inputSchema", json{{"type", "object"}});
            tools_.push_back(spec);
        }
    }
    tools_known_ = true;
    return tools_;
}

ToolResult McpServer::call(const std::string& tool_name, const json& arguments) {
    std::string server;
    std::string bare;
    if (!unqualify(tool_name, &server, &bare)) bare = tool_name;

    json result;
    std::string error;
    const json params = {{"name", bare}, {"arguments", arguments}};

    if (!request("tools/call", params, &result, &error)) {
        return ToolResult::error("MCP call failed: " + error);
    }

    // The result is a list of content blocks. Text is what the model reads;
    // other kinds (images, resources) are described so nothing is silently
    // dropped.
    std::string text;
    if (result.contains("content") && result["content"].is_array()) {
        for (const auto& block : result["content"]) {
            const std::string kind = block.value("type", "");
            if (kind == "text") {
                if (!text.empty()) text += "\n";
                text += block.value("text", "");
            } else {
                if (!text.empty()) text += "\n";
                text += "[" + kind + " content]";
            }
        }
    }
    if (text.empty()) text = "(no text content)";

    return result.value("isError", false) ? ToolResult::error(text) : ToolResult::ok(text);
}

std::vector<std::unique_ptr<McpServer>> load_mcp_servers(
    const std::string& config_path, std::vector<std::string>* errors) {
    std::vector<std::unique_ptr<McpServer>> servers;

    std::ifstream input(config_path);
    if (!input) {
        if (errors) errors->push_back("cannot read " + config_path);
        return servers;
    }

    json config;
    try {
        config = json::parse(input);
    } catch (const std::exception& exception) {
        if (errors) errors->push_back(std::string("invalid MCP config: ") + exception.what());
        return servers;
    }

    if (!config.contains("mcpServers")) return servers;

    for (auto it = config["mcpServers"].begin(); it != config["mcpServers"].end(); ++it) {
        const std::string name = it.key();
        const auto& spec = it.value();
        if (!spec.contains("command")) {
            if (errors) errors->push_back(name + ": no command");
            continue;
        }

        std::vector<std::string> args;
        if (spec.contains("args") && spec["args"].is_array()) {
            for (const auto& arg : spec["args"]) args.push_back(arg.get<std::string>());
        }

        std::vector<std::pair<std::string, std::string>> env;
        if (spec.contains("env") && spec["env"].is_object()) {
            for (auto e = spec["env"].begin(); e != spec["env"].end(); ++e) {
                env.emplace_back(e.key(), e.value().get<std::string>());
            }
        }

        try {
            servers.push_back(std::make_unique<McpServer>(
                spec["command"].get<std::string>(), args, env));
        } catch (const std::exception& exception) {
            // One server failing does not take the others down: the session
            // is better with one memory than with none.
            if (errors) errors->push_back(name + ": " + exception.what());
        }
    }
    return servers;
}

}  // namespace winnex
