// test_http.cpp — the HTTP layer, tested against a real server.
//
// A mock would prove the parser agrees with itself. These tests talk to
// api.deepseek.com, because the questions worth answering are "does the TLS
// handshake work with a real certificate chain" and "does a real SSE stream
// arrive correctly through the chunked decoder".

#include "winnex/http.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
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

void test_parse_url() {
    section("parse_url");

    const auto url_a = winnex::parse_url("https://api.deepseek.com/anthropic/v1/messages");
    check(url_a.host == "api.deepseek.com", "host");
    check(url_a.path == "/anthropic/v1/messages", "path");
    check(url_a.port == 443, "default port");

    const auto url_b = winnex::parse_url("https://example.com:8443/x");
    check(url_b.port == 8443, "explicit port");
    check(url_b.path == "/x", "path with port");

    const auto url_c = winnex::parse_url("https://example.com");
    check(url_c.path == "/", "empty path becomes /");

    // `invalid_argument` is a macro name on some systems, so the catch is
    // written by type rather than by name.
    bool threw = false;
    try {
        winnex::parse_url("http://insecure.example/x");
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "plain http is refused, not silently upgraded");
}

// A request with a bad key must still produce a parseable status and body:
// that is how the caller distinguishes "bad key" from "network down".
void test_error_response(const char* url) {
    section("error response");

    const auto response = winnex::post(
        url,
        R"({"model":"deepseek-flash","max_tokens":4,"messages":[{"role":"user","content":"x"}]})",
        {{"x-api-key", "sk-invalid-key-for-testing"},
         {"anthropic-version", "2023-06-01"}},
        30);

    check(response.status == 401 || response.status == 400,
          "invalid key yields 401/400, not a crash");
    check(!response.body.empty(), "error body is captured");
    check(!response.ok(), "ok() is false for an error status");
}

void test_live_call(const char* url, const char* key) {
    section("live non-streaming call");

    const std::string body =
        R"({"model":"deepseek-flash","max_tokens":8,)"
        R"("messages":[{"role":"user","content":"say ok"}]})";

    const auto response = winnex::post(
        url, body,
        {{"x-api-key", key}, {"anthropic-version", "2023-06-01"}},
        60);

    check(response.ok(), "status is 2xx");
    check(response.body.find("\"type\":\"message\"") != std::string::npos,
          "body is an Anthropic message");
    check(response.headers.count("content-type") > 0, "headers were parsed");
}

void test_live_stream(const char* url, const char* key) {
    section("live streaming (SSE)");

    const std::string body =
        R"({"model":"deepseek-flash","max_tokens":8,"stream":true,)"
        R"("messages":[{"role":"user","content":"say ok"}]})";

    int events = 0;
    bool saw_message_start = false;
    bool saw_stop = false;
    int lines = 0;

    const int status = winnex::post_stream(
        url, body,
        {{"x-api-key", key}, {"anthropic-version", "2023-06-01"}},
        [&](const std::string& line) {
            ++lines;
            if (line.rfind("event:", 0) == 0) {
                ++events;
                if (line.find("message_start") != std::string::npos) saw_message_start = true;
                if (line.find("message_stop") != std::string::npos) saw_stop = true;
            }
            return true;
        },
        60);

    check(status == 200, "stream status is 200");
    check(lines > 3, "lines arrived incrementally");
    check(events >= 3, "at least three SSE events");
    check(saw_message_start, "message_start seen");
    check(saw_stop, "message_stop seen");
}

}  // namespace

int main() {
    const char* url = std::getenv("WNNEX_TEST_URL");
    const char* key = std::getenv("WNNEX_TEST_KEY");

    if (!url) url = "https://api.deepseek.com/anthropic/v1/messages";

    test_parse_url();
    test_error_response(url);

    if (!key || !*key) {
        std::printf("\nWNNEX_TEST_KEY not set: skipping live tests\n");
    } else {
        test_live_call(url, key);
        test_live_stream(url, key);
    }

    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
