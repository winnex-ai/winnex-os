// http.hpp — HTTPS client with server-sent-events streaming.
//
// Why hand-written rather than libcurl: the only thing this project needs from
// HTTP is "POST JSON, read the body incrementally". libcurl is ~2 MB of code
// and a runtime dependency for that. OpenSSL is already present on every
// machine that has a browser or a package manager, and a blocking TLS socket
// plus a chunked-transfer decoder is a few hundred lines.
//
// Scope, stated so the boundary is visible:
//   * HTTPS only (TLS from the first byte; no plaintext fallback)
//   * POST with a JSON body
//   * response read as a stream of chunks, exposed line by line (SSE)
//   * no redirects, no cookies, no connection pooling
//
// Everything outside that scope fails loudly rather than silently degrading.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_HTTP_HPP
#define WINNEX_HTTP_HPP

#include <cstddef>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace winnex {

// Splits a URL into the pieces the socket layer needs.
struct ParsedUrl {
    std::string scheme;   // "https"
    std::string host;     // "api.deepseek.com"
    std::string path;     // "/anthropic/v1/messages"
    int port = 443;
};

// Parses an https URL. Throws std::invalid_argument on anything it cannot
// serve — a malformed URL discovered here costs a line, discovered mid-stream
// it costs the user's turn.
ParsedUrl parse_url(const std::string& url);

// One response, fully buffered. Used for probes and non-streaming calls.
struct HttpResponse {
    int status = 0;
    std::string body;
    std::map<std::string, std::string> headers;  // lower-cased keys

    bool ok() const { return status >= 200 && status < 300; }
};

// Header list as sent. Authorization and anthropic-version go here.
using Headers = std::vector<std::pair<std::string, std::string>>;

// Performs the request and buffers the whole response.
//
// `timeout_seconds` bounds the entire exchange, not just the connect: a
// provider that accepts the connection and then stalls is the failure mode
// that hangs a session, and a connect-only timeout does not catch it.
HttpResponse post(const std::string& url, const std::string& body,
                  const Headers& headers, int timeout_seconds = 300);

// A GET, for reading a page or a public API.
//
// The layer spoke only POST, and `WebFetch` sent an empty POST to read a page.
// Servers that validate the method answer 403 or 405 — measured 2026-11-18 on
// a public record, where every attempt was refused and the agent concluded the
// content did not exist.
//
// Same transport as `post`; the difference is the request line and the absence
// of a body. Neither timeout nor TLS is reimplemented here.
HttpResponse get(const std::string& url, const Headers& headers,
                 int timeout_seconds = 60);

// Streams the response, calling `on_line` for each newline-terminated line as
// it arrives. Used for SSE, where waiting for the full body would defeat the
// purpose.
//
// Returns the HTTP status. `on_line` returning false stops the read early —
// the caller may have what it needs before the stream ends.
int post_stream(const std::string& url, const std::string& body,
                const Headers& headers,
                const std::function<bool(const std::string&)>& on_line,
                int timeout_seconds = 600);

}  // namespace winnex

#endif  // WINNEX_HTTP_HPP
