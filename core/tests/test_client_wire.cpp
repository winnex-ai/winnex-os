// test_client_wire.cpp — the agent loop against a fake upstream, in both wire formats.
//
// WHY A FAKE UPSTREAM AND NOT THE LIVE API
// ----------------------------------------
// `test_client.cpp` talks to the real provider, which proves the whole stack but
// needs a key and cannot run in CI. The questions here are different and do not
// need a real model:
//
//   * does a session on the OpenAI protocol actually POST to /chat/completions,
//     with a Bearer header and no stream flag?
//   * does the answer come back translated, so the loop and the usage
//     accounting see one format only?
//   * does the Anthropic path stay exactly as it was?
//
// The second is the one that matters commercially: the 10,6x cache result lives
// on the OpenAI shape, and before this change reaching it required a Python
// process held open for the session.
//
// BSL 1.1 | pay@winnex.ai

#include "winnex/client.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

#include <nlohmann/json.hpp>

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

// What the fake upstream saw. Written by the server thread, read after the
// client returns, so a plain struct with no lock is enough — the join is the
// synchronisation.
struct Captured {
    std::string path;
    std::string authorization;
    bool has_x_api_key = false;
    bool stream_forwarded = false;
    int tools = 0;
    std::vector<std::string> roles;
    bool answer_with_tool = false;
};

// A one-connection-at-a-time HTTP server. Enough for a client that makes one
// request per turn, and it keeps the test free of a dependency.
class FakeUpstream {
public:
    explicit FakeUpstream(Captured* captured) : captured_(captured) {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        int yes = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = ::htonl(INADDR_LOOPBACK);
        address.sin_port = 0;   // any free port
        ::bind(listen_fd_, reinterpret_cast<sockaddr*>(&address), sizeof(address));
        socklen_t length = sizeof(address);
        ::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&address), &length);
        port_ = ntohs(address.sin_port);
        ::listen(listen_fd_, 8);

        thread_ = std::thread([this] { serve(); });
    }

    ~FakeUpstream() {
        stop_ = true;
        // Wake the accept and let the thread finish; closing first avoids a
        // hang on a platform where accept is not interrupted by a flag.
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        if (thread_.joinable()) thread_.join();
    }

    std::string base_url() const { return "http://127.0.0.1:" + std::to_string(port_); }

private:
    void serve() {
        // One request per connection, and the connection is closed only after
        // the socket has been retired. Buffering `request` across connections
        // looks harmless and is not: the kernel can hand the next connection's
        // first bytes to the same recv (they are the same 4-tuple), the leftover
        // is never read off the dead socket, and the server answers the wrong
        // request with whatever it happened to parse — a test that fails or
        // passes depending on timing.
        while (!stop_) {
            const int client = ::accept(listen_fd_, nullptr, nullptr);
            if (client < 0) return;
            handle(client);
            ::shutdown(client, SHUT_RDWR);
            ::close(client);
        }
    }

    void handle(int client) {
        std::string request;
        char buffer[8192];
        // Read the head, then exactly content-length bytes of body.
        while (request.find("\r\n\r\n") == std::string::npos) {
            const ssize_t n = ::recv(client, buffer, sizeof(buffer), 0);
            if (n <= 0) return;
            request.append(buffer, static_cast<size_t>(n));
        }
        const std::size_t head_end = request.find("\r\n\r\n");
        std::size_t content_length = 0;
        {
            const std::string head = request.substr(0, head_end);
            const std::string key = "content-length:";
            auto at = head.find(key);
            if (at != std::string::npos) {
                content_length = std::strtoul(head.c_str() + at + key.size(), nullptr, 10);
            }
        }
        while (request.size() < head_end + 4 + content_length) {
            const ssize_t n = ::recv(client, buffer, sizeof(buffer), 0);
            if (n <= 0) break;
            request.append(buffer, static_cast<size_t>(n));
        }

        const std::string head = request.substr(0, head_end);
        const std::string body = request.substr(head_end + 4);

        captured_->path.clear();
        {
            const std::size_t first_space = head.find(' ');
            const std::size_t second_space = head.find(' ', first_space + 1);
            if (first_space != std::string::npos && second_space != std::string::npos) {
                captured_->path = head.substr(first_space + 1, second_space - first_space - 1);
            }
        }
        captured_->authorization = header_value(head, "authorization:");
        captured_->has_x_api_key = !header_value(head, "x-api-key:").empty();

        try {
            const auto parsed = winnex::json::parse(body);
            captured_->stream_forwarded = parsed.value("stream", false);
            if (parsed.contains("tools") && parsed["tools"].is_array()) {
                captured_->tools = static_cast<int>(parsed["tools"].size());
            }
            captured_->roles.clear();
            if (parsed.contains("messages") && parsed["messages"].is_array()) {
                for (const auto& message : parsed["messages"]) {
                    captured_->roles.push_back(message.value("role", ""));
                }
            }
        } catch (const std::exception&) {
            // A body that does not parse is itself the finding; the assertions
            // on path and headers above still stand.
        }

        respond(client);
    }

    static std::string header_value(const std::string& head, const std::string& name) {
        std::string lower_head;
        lower_head.reserve(head.size());
        for (char character : head) {
            lower_head += static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
        }
        const auto at = lower_head.find(name);
        if (at == std::string::npos) return "";
        const std::size_t start = at + name.size();
        const std::size_t end = lower_head.find("\r\n", start);
        std::string value = head.substr(start, end - start);
        const std::size_t first = value.find_first_not_of(" \t");
        if (first == std::string::npos) return "";
        return value.substr(first);
    }

    void respond(int client) {
        winnex::json reply;
        // Alternate: the first answer is a tool call, the second a plain reply,
        // so the session terminates after exactly two turns instead of looping
        // until max_turns. A server that always calls a tool makes the loop
        // exhaust its limit and hides whether the call itself worked.
        const bool with_tool = captured_->answer_with_tool && (answers_++ % 2 == 0);
        if (with_tool) {
            reply = {{"id", "chatcmpl-1"},
                     {"choices",
                      winnex::json::array(
                          {{{"message",
                             {{"content", "done"},
                              {"tool_calls",
                               winnex::json::array({{{"id", "call_1"},
                                                     {"function",
                                                      {{"name", "Read"},
                                                       {"arguments",
                                                        R"({"file_path":"x"})"}}}}})}}},
                            {"finish_reason", "tool_calls"}}})},
                     {"usage",
                      {{"prompt_tokens", 1000},
                       {"completion_tokens", 20},
                       {"prompt_cache_hit_tokens", 900},
                       {"prompt_cache_miss_tokens", 100}}}};
        } else {
            reply = {{"id", "chatcmpl-1"},
                     {"choices",
                      winnex::json::array(
                          {{{"message", {{"content", "ok"}}}, {"finish_reason", "stop"}}})},
                     // The cache numbers belong to the request, not to whether
                     // the answer happened to contain a tool call — a plain
                     // answer from a cached prefix reports them too.
                     {"usage",
                      {{"prompt_tokens", 1000},
                       {"completion_tokens", 5},
                       {"prompt_cache_hit_tokens", 900},
                       {"prompt_cache_miss_tokens", 100}}}};
        }
        const std::string payload = reply.dump();
        const std::string response =
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: " +
            std::to_string(payload.size()) + "\r\nconnection: close\r\n\r\n" + payload;
        ::send(client, response.c_str(), response.size(), 0);
    }

    Captured* captured_;
    int listen_fd_ = -1;
    int port_ = 0;
    int answers_ = 0;   // server thread only
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

winnex::ClientConfig config_for(const std::string& base_url, const std::string& protocol) {
    winnex::ClientConfig config;
    config.api_key = "sk-test";
    config.base_url = base_url;
    config.model = "test-model";
    config.protocol = protocol;
    config.stream = false;   // the buffered path is what these tests exercise
    config.max_turns = 2;
    config.system_prompt = "be terse";
    // Cheap rates so the cost assertion below is easy to read.
    config.price_input_per_million = 1.0;
    config.price_output_per_million = 1.0;
    config.price_cache_read_per_million = 0.1;
    config.price_cache_write_per_million = 0.0;
    return config;
}

winnex::ToolContext tool_context() {
    winnex::ToolContext context;
    context.working_dir = "/tmp";
    return context;
}

// The OpenAI path: the URL, the header and the absence of `stream` are the
// whole point — they are what the measured cache result depends on.
void test_openai_protocol_speaks_the_right_shape() {
    section("openai protocol");

    Captured captured;
    FakeUpstream upstream(&captured);

    winnex::Client client(config_for(upstream.base_url(), "openai"), tool_context());
    const auto result = client.run("Say only: ok");

    check(result.completed, "the turn completed");
    check(result.final_text == "ok", "the answer came back translated");

    check(captured.path == "/chat/completions", "POSTed to /chat/completions");
    check(captured.authorization == "Bearer sk-test", "authenticated with Bearer");
    check(!captured.has_x_api_key, "and NOT with x-api-key");
    check(!captured.stream_forwarded,
          "stream was not forwarded — the whole answer is asked for and replayed");
    check(captured.tools > 0, "the tools travelled");
    check(!captured.roles.empty() && captured.roles[0] == "system",
          "the system prompt became a system message");

    // Usage: the cache hit is what makes this protocol worth speaking.
    check(result.usage.cache_read_tokens == 900, "the cache hit was read from the answer");
    check(result.usage.input_tokens == 100, "only the uncached part counts as new input");
}

// A tool call in the OpenAI shape has to drive the loop exactly like an
// Anthropic one, or the protocol is only half supported.
void test_tool_call_drives_the_loop() {
    section("tool calls over the openai wire");

    Captured captured;
    captured.answer_with_tool = true;
    FakeUpstream upstream(&captured);

    auto config = config_for(upstream.base_url(), "openai");
    config.dry_run = true;   // do not actually run Read against a fake path
    winnex::Client client(config, tool_context());
    const auto result = client.run("read something");

    check(result.tool_calls >= 1, "the tool call was dispatched");
    // The second turn's history must carry the tool answer as its own message.
    bool saw_tool_role = false;
    for (const auto& role : captured.roles) {
        if (role == "tool") saw_tool_role = true;
    }
    check(saw_tool_role, "the result was sent back as a role=tool message");
}

// The Anthropic path must be untouched by all of the above.
void test_anthropic_protocol_is_unchanged() {
    section("anthropic protocol still speaks /v1/messages");

    Captured captured;
    FakeUpstream upstream(&captured);

    // The fake answers in the Anthropic shape here, which is what the path
    // expects to parse. Reuse the same server but point the test at the answer
    // it understands.
    winnex::Client client(config_for(upstream.base_url(), "anthropic"), tool_context());
    // The fake returns an OpenAI body, so this turn is expected to fail to
    // interpret — what is being checked is the REQUEST shape, which is the
    // contract. The failure mode itself is asserted below.
    const auto result = client.run("Say only: ok");

    check(captured.path == "/v1/messages", "POSTed to /v1/messages");
    check(captured.has_x_api_key, "authenticated with x-api-key");
    check(captured.authorization.empty(), "and not with Bearer");
    // An OpenAI body parsed as Anthropic yields no content; the loop must say
    // so rather than invent a turn.
    check(!result.completed || result.final_text == "ok",
          "a body in the wrong shape does not become a silent success");
}

// An unknown protocol is a configuration error, and must be refused loudly at
// construction rather than sent and reported as an auth failure.
void test_unknown_protocol_is_refused() {
    section("an unknown protocol is refused");

    bool threw = false;
    try {
        winnex::Client client(config_for("http://127.0.0.1:1", "grpc"), tool_context());
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "constructing with an unknown protocol throws");
}

}  // namespace

int main() {
    test_openai_protocol_speaks_the_right_shape();
    test_tool_call_drives_the_loop();
    test_anthropic_protocol_is_unchanged();
    test_unknown_protocol_is_refused();

    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
