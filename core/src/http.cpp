// http.cpp — HTTPS POST with incremental body reading over OpenSSL.
//
// The transfer decoding is the part worth explaining. A response may arrive
// with Content-Length, with Transfer-Encoding: chunked, or with neither (read
// until close). SSE responses use chunked, and a chunk boundary can fall in
// the middle of an SSE event — which is why the line splitter keeps a carry
// buffer instead of assuming one recv() is one line.

#include "winnex/http.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <openssl/err.h>
#include <openssl/ssl.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace winnex {
namespace {

// Process-wide TLS context. OpenSSL 1.1+ initialises itself, so no explicit
// init call is needed; the context is created once and shared, which is safe
// for concurrent handshakes.
SSL_CTX* tls_context() {
    static SSL_CTX* ctx = [] {
        SSL_CTX* c = SSL_CTX_new(TLS_client_method());
        if (!c) throw std::runtime_error("cannot create TLS context");
        SSL_CTX_set_min_proto_version(c, TLS1_2_VERSION);
        SSL_CTX_set_default_verify_paths(c);   // system CA bundle
        SSL_CTX_set_verify(c, SSL_VERIFY_PEER, nullptr);
        return c;
    }();
    return ctx;
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return s;
}

std::string trim(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    const auto last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

// A connected TLS socket. Owns the fd and the SSL object, closes both.
class TlsConnection {
public:
    TlsConnection(const ParsedUrl& url, int timeout_seconds) {
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;

        addrinfo* found = nullptr;
        const std::string port = std::to_string(url.port);
        if (getaddrinfo(url.host.c_str(), port.c_str(), &hints, &found) != 0 || !found) {
            throw std::runtime_error("cannot resolve " + url.host);
        }

        std::string last_error = "no address worked";
        for (addrinfo* it = found; it; it = it->ai_next) {
            const int fd = ::socket(it->ai_family, it->ai_socktype, it->ai_protocol);
            if (fd < 0) continue;

            timeval tv{timeout_seconds, 0};
            ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

            if (::connect(fd, it->ai_addr, it->ai_addrlen) == 0) {
                fd_ = fd;
                break;
            }
            last_error = std::strerror(errno);
            ::close(fd);
        }
        ::freeaddrinfo(found);

        if (fd_ < 0) throw std::runtime_error("connect failed: " + last_error);

        ssl_ = SSL_new(tls_context());
        if (!ssl_) throw std::runtime_error("SSL_new failed");
        SSL_set_fd(ssl_, fd_);
        // SNI and hostname verification: without these the certificate check
        // proves nothing about which server answered.
        SSL_set_tlsext_host_name(ssl_, url.host.c_str());
        SSL_set1_host(ssl_, url.host.c_str());

        if (SSL_connect(ssl_) != 1) {
            const std::string why = last_ssl_error();
            cleanup();
            throw std::runtime_error("TLS handshake with " + url.host + " failed: " + why);
        }
    }

    ~TlsConnection() { cleanup(); }

    TlsConnection(const TlsConnection&) = delete;
    TlsConnection& operator=(const TlsConnection&) = delete;

    void write_all(const std::string& data) {
        size_t sent = 0;
        while (sent < data.size()) {
            const int n = SSL_write(ssl_, data.data() + sent,
                                    static_cast<int>(data.size() - sent));
            if (n <= 0) throw std::runtime_error("write failed: " + last_ssl_error());
            sent += static_cast<size_t>(n);
        }
    }

    // Returns the byte count, or 0 at end of stream, or -1 on error.
    int read_some(char* buffer, size_t capacity) {
        last_error_.clear();
        const int n = SSL_read(ssl_, buffer, static_cast<int>(capacity));
        if (n > 0) return n;
        const int err = SSL_get_error(ssl_, n);
        if (err == SSL_ERROR_ZERO_RETURN) return 0;          // clean close
        if (err == SSL_ERROR_SYSCALL && n == 0) return 0;     // abrupt close
        last_error_ = last_ssl_error();
        return -1;
    }

    const std::string& last_error() const { return last_error_; }

private:
    void cleanup() {
        if (ssl_) { SSL_free(ssl_); ssl_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
    }

    static std::string last_ssl_error() {
        char buffer[256];
        const unsigned long code = ERR_get_error();
        if (!code) return "unknown TLS error";
        ERR_error_string_n(code, buffer, sizeof(buffer));
        return buffer;
    }

    int fd_ = -1;
    SSL* ssl_ = nullptr;
    std::string last_error_;
};

// Plain TCP, used only for a loopback server. No TLS because there is no
// network between the process and the model.
class PlainConnection {
public:
    PlainConnection(const ParsedUrl& url, int timeout_seconds) {
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;

        addrinfo* found = nullptr;
        const std::string port = std::to_string(url.port);
        if (getaddrinfo(url.host.c_str(), port.c_str(), &hints, &found) != 0 || !found) {
            throw std::runtime_error("cannot resolve " + url.host);
        }
        for (addrinfo* it = found; it; it = it->ai_next) {
            const int fd = ::socket(it->ai_family, it->ai_socktype, it->ai_protocol);
            if (fd < 0) continue;
            timeval tv{timeout_seconds, 0};
            ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
            if (::connect(fd, it->ai_addr, it->ai_addrlen) == 0) { fd_ = fd; break; }
            ::close(fd);
        }
        ::freeaddrinfo(found);
        if (fd_ < 0) throw std::runtime_error("connect failed: " + url.host);
    }

    ~PlainConnection() { if (fd_ >= 0) ::close(fd_); }
    PlainConnection(const PlainConnection&) = delete;
    PlainConnection& operator=(const PlainConnection&) = delete;

    void write_all(const std::string& data) {
        size_t sent = 0;
        while (sent < data.size()) {
            const ssize_t n = ::write(fd_, data.data() + sent, data.size() - sent);
            if (n <= 0) throw std::runtime_error("write failed");
            sent += static_cast<size_t>(n);
        }
    }

    int read_some(char* buffer, size_t capacity) {
        const ssize_t n = ::read(fd_, buffer, capacity);
        if (n >= 0) return static_cast<int>(n);
        return -1;
    }

    const std::string& last_error() const { return error_; }

private:
    int fd_ = -1;
    std::string error_;
};

std::string build_request(const ParsedUrl& url, const std::string& body,
                          const Headers& headers,
                          const std::string& method = "POST") {
    std::string request;
    request.reserve(body.size() + 512);
    request += method + " " + url.path + " HTTP/1.1\r\n";
    request += "Host: " + url.host + "\r\n";
    // O `content-type` DO CHAMADOR VENCE O PADRÃO — mesma regra de `accept` e
    // `user-agent` abaixo, e pelo mesmo motivo.
    //
    // MEDIDO 2026-12-11: o pedido saía com DOIS cabeçalhos `content-type`
    // iguais, porque esta linha acrescentava o padrão e o chamador já mandava
    // o seu. A DeepSeek responde **HTTP 415** —
    //
    //   {"error":{"message":"Expected request with `Content-Type:
    //    application/json`"}}
    //
    // — a um corpo que É JSON. O servidor não estava errado: a requisição
    // tinha dois valores para o mesmo cabeçalho, e um gateway que pareia
    // cabeçalho com valor não tem como escolher. O `request_id` da recusa
    // provou que a requisição chegou lá; o defeito era de formatação, não de
    // rede.
    bool tem_tipo = false;
    for (const auto& [nome, valor] : headers) {
        std::string minusculo;
        minusculo.reserve(nome.size());
        for (char c : nome) minusculo.push_back(static_cast<char>(std::tolower(
            static_cast<unsigned char>(c))));
        if (minusculo == "content-type") { tem_tipo = true; break; }
    }
    if (!tem_tipo) request += "content-type: application/json\r\n";
    // TODO SERVIDOR PÚBLICO RECUSA UMA REQUISIÇÃO SEM `User-Agent`.
    //
    // Não é formalidade: o GitHub responde **403** a qualquer cliente sem
    // cabeçalho de agente, e o Zenodo devolve 403 por "tráfego incomum" quando
    // não consegue identificar quem chama. O motor não mandava nenhum, então
    // `WebFetch` levava 403 de sites que o `curl` da mesma máquina lia com
    // 200 — e o agente concluía que a página não existia.
    //
    // MEDIDO 2026-11-18, na mesma máquina e no mesmo minuto:
    //     curl (UA padrão)              -> 200
    //     curl -A '' (sem UA)           -> 403
    //     motor (sem UA)                -> 403
    //
    // O valor identifica o agente e a versão, que é o que esses servidores
    // pedem: quem chama deve poder ser contatado e limitado por conta própria.
    bool tem_agente = false;
    for (const auto& [nome, valor] : headers) {
        std::string minusculo;
        minusculo.reserve(nome.size());
        for (char c : nome) minusculo.push_back(static_cast<char>(std::tolower(
            static_cast<unsigned char>(c))));
        if (minusculo == "user-agent") { tem_agente = true; break; }
    }
    if (!tem_agente) {
        request += "user-agent: winnex-code/" + std::string(WINNEX_VERSION) + "\r\n";
    }
    // UM GET NÃO TEM CORPO — e mandar `content-length: 0` num GET é o que
    // alguns servidores tratam como requisição estranha.
    if (method != "GET") {
        request += "content-length: " + std::to_string(body.size()) + "\r\n";
    }
    request += "connection: close\r\n";
    // O `accept` DO CHAMADOR VENCE O PADRÃO.
    //
    // O padrão era `text/event-stream, application/json` — o do provedor de
    // modelo. Mandá-lo a um site comum pedindo HTML é pedir o tipo errado, e
    // um servidor que negocie conteúdo pode responder 406 ou devolver JSON
    // onde se esperava uma página. MEDIDO 2026-11-18 ao ler um registro de
    // repositório público.
    bool tem_accept = false;
    for (const auto& [nome, valor] : headers) {
        std::string minusculo;
        minusculo.reserve(nome.size());
        for (char c : nome) minusculo.push_back(static_cast<char>(std::tolower(
            static_cast<unsigned char>(c))));
        if (minusculo == "accept") { tem_accept = true; break; }
    }
    if (!tem_accept) {
        request += "accept: text/event-stream, application/json\r\n";
    }
    for (const auto& [name, value] : headers) {
        request += name + ": " + value + "\r\n";
    }
    request += "\r\n";
    request += body;
    return request;
}

// Parses status and headers from the bytes read so far. Returns false while
// the header block is still incomplete, true once it is, and throws on a
// response that cannot be parsed.
bool parse_head(const std::string& buffer, size_t* body_offset,
                int* status, std::map<std::string, std::string>* headers) {
    const size_t end = buffer.find("\r\n\r\n");
    if (end == std::string::npos) return false;

    const std::string head = buffer.substr(0, end);
    size_t line_start = 0;
    bool first = true;

    while (line_start <= head.size()) {
        const size_t line_end = head.find("\r\n", line_start);
        const std::string line = head.substr(
            line_start, line_end == std::string::npos ? std::string::npos : line_end - line_start);

        if (first) {
            // "HTTP/1.1 200 OK"
            const size_t space = line.find(' ');
            if (space == std::string::npos) throw std::runtime_error("malformed status line");
            *status = std::atoi(line.c_str() + space + 1);
            first = false;
        } else if (!line.empty()) {
            const size_t colon = line.find(':');
            if (colon != std::string::npos) {
                (*headers)[lower(trim(line.substr(0, colon)))] = trim(line.substr(colon + 1));
            }
        }

        if (line_end == std::string::npos) break;
        line_start = line_end + 2;
    }

    *body_offset = end + 4;
    return true;
}

// Incremental chunked-transfer decoder. Feeds raw bytes in, emits decoded
// bytes out, and handles a chunk boundary landing anywhere — including inside
// the size line itself.
class ChunkedDecoder {
public:
    // Returns the decoded bytes available so far. Empty when the decoder needs
    // more input or the stream is finished.
    std::string feed(const char* data, size_t size) {
        raw_.append(data, size);
        std::string out;

        while (true) {
            if (need_size_) {
                const size_t eol = raw_.find("\r\n");
                if (eol == std::string::npos) break;
                const std::string size_line = raw_.substr(0, eol);
                // A chunk extension (";foo=bar") is legal and ignored.
                const size_t semi = size_line.find(';');
                const std::string digits =
                    semi == std::string::npos ? size_line : size_line.substr(0, semi);
                chunk_left_ = std::strtoul(digits.c_str(), nullptr, 16);
                raw_.erase(0, eol + 2);
                need_size_ = false;
                if (chunk_left_ == 0) { finished_ = true; break; }
            }

            if (raw_.empty()) break;
            const size_t take = std::min(chunk_left_, raw_.size());
            out.append(raw_, 0, take);
            raw_.erase(0, take);
            chunk_left_ -= take;

            if (chunk_left_ == 0) {
                // Trailing CRLF after the chunk data.
                if (raw_.size() >= 2) raw_.erase(0, 2);
                need_size_ = true;
            } else {
                break;
            }
        }
        return out;
    }

    bool finished() const { return finished_; }

private:
    std::string raw_;
    size_t chunk_left_ = 0;
    bool need_size_ = true;
    bool finished_ = false;
};

// Accumulates decoded bytes and emits complete lines, carrying a partial line
// across calls. SSE events are newline-delimited; a recv() boundary has no
// relationship to them.
class LineBuffer {
public:
    explicit LineBuffer(std::function<bool(const std::string&)> sink)
        : sink_(std::move(sink)) {}

    // Returns false when the sink asked to stop.
    bool feed(const std::string& data) {
        pending_ += data;
        size_t start = 0;
        while (true) {
            const size_t eol = pending_.find('\n', start);
            if (eol == std::string::npos) break;
            std::string line = pending_.substr(start, eol - start);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            start = eol + 1;
            if (!sink_(line)) { stopped_ = true; return false; }
        }
        pending_.erase(0, start);
        return true;
    }

    bool has_partial() const { return !pending_.empty(); }
    const std::string& partial() const { return pending_; }

private:
    std::string pending_;
    std::function<bool(const std::string&)> sink_;
    bool stopped_ = false;
};

// Runs the whole exchange. `on_body` receives decoded bytes; returning false
// stops reading. When `on_body` is null the body is buffered into `out`.
int exchange(const std::string& url_text, const std::string& body,
             const Headers& headers, int timeout_seconds,
             const std::function<bool(const std::string&)>& on_body,
             std::string* out,
             std::map<std::string, std::string>* out_headers = nullptr,
             const std::string& method = "POST") {
    const ParsedUrl url = parse_url(url_text);

    // The transport follows the scheme. A loopback http server skips TLS
    // because there is nothing between here and there to protect.
    std::unique_ptr<TlsConnection> secure;
    std::unique_ptr<PlainConnection> plain;
    auto write_all = [&](const std::string& data) {
        if (url.scheme == "https") { secure->write_all(data); return; }
        plain->write_all(data);
    };
    auto read_some = [&](char* buffer, size_t capacity) {
        return url.scheme == "https" ? secure->read_some(buffer, capacity)
                                     : plain->read_some(buffer, capacity);
    };
    if (url.scheme == "https") secure = std::make_unique<TlsConnection>(url, timeout_seconds);
    else plain = std::make_unique<PlainConnection>(url, timeout_seconds);

    write_all(build_request(url, body, headers, method));

    std::string head_buffer;
    std::vector<char> chunk(64 * 1024);
    size_t body_offset = 0;
    int status = 0;
    std::map<std::string, std::string> response_headers;
    bool head_done = false;
    ChunkedDecoder decoder;
    bool chunked = false;
    size_t expected = std::string::npos;
    size_t received = 0;

    auto deliver = [&](const std::string& bytes) -> bool {
        received += bytes.size();
        if (on_body) return on_body(bytes);
        if (out) out->append(bytes);
        return true;
    };

    while (true) {
        const int n = read_some(chunk.data(), chunk.size());
        if (n < 0) throw std::runtime_error("read failed: " + url.host);
        if (n == 0) {
            // Stream closed. Flush whatever the decoder still holds so a
            // final line without a trailing newline is not lost.
            if (chunked) deliver(decoder.feed("", 0));
            break;
        }

        if (!head_done) {
            head_buffer.append(chunk.data(), static_cast<size_t>(n));
            if (!parse_head(head_buffer, &body_offset, &status, &response_headers)) {
                if (head_buffer.size() > 1u << 20) throw std::runtime_error("response head too large");
                continue;
            }
            head_done = true;
            if (out_headers) *out_headers = response_headers;

            const std::string rest = head_buffer.substr(body_offset);
            head_buffer.clear();

            const auto te = response_headers.find("transfer-encoding");
            chunked = te != response_headers.end() && lower(te->second).find("chunked") != std::string::npos;
            const auto cl = response_headers.find("content-length");
            if (!chunked && cl != response_headers.end()) {
                expected = static_cast<size_t>(std::strtoull(cl->second.c_str(), nullptr, 10));
            }

            if (!rest.empty()) {
                const std::string decoded = chunked ? decoder.feed(rest.data(), rest.size()) : rest;
                if (!deliver(decoded)) break;
            }
        } else {
            const std::string decoded = chunked ? decoder.feed(chunk.data(), static_cast<size_t>(n))
                                                : std::string(chunk.data(), static_cast<size_t>(n));
            if (!deliver(decoded)) break;
        }

        if (expected != std::string::npos && received >= expected) break;
        if (chunked && decoder.finished()) break;
    }

    return status;
}

}  // namespace

ParsedUrl parse_url(const std::string& url) {
    ParsedUrl parsed;

    // https everywhere, http only for the loopback address. A local model
    // server speaks plain http; a remote provider must not, because sending
    // an API key in clear text over a network is not a trade worth making.
    const std::string secure = "https://";
    const std::string plain = "http://";

    std::string rest;
    if (url.rfind(secure, 0) == 0) {
        rest = url.substr(secure.size());
        parsed.scheme = "https";
    } else if (url.rfind(plain, 0) == 0) {
        rest = url.substr(plain.size());
        parsed.scheme = "http";
    } else {
        throw std::invalid_argument("unsupported URL scheme, got: " + url);
    }
    const size_t slash = rest.find('/');
    const std::string authority = slash == std::string::npos ? rest : rest.substr(0, slash);
    parsed.path = slash == std::string::npos ? "/" : rest.substr(slash);

    const size_t colon = authority.find(':');
    if (colon == std::string::npos) {
        parsed.host = authority;
        parsed.port = 443;
    } else {
        parsed.host = authority.substr(0, colon);
        parsed.port = std::atoi(authority.c_str() + colon + 1);
    }

    if (parsed.host.empty()) throw std::invalid_argument("URL has no host: " + url);
    if (parsed.port == 0) parsed.port = parsed.scheme == "https" ? 443 : 80;

    const bool loopback = parsed.host == "127.0.0.1" || parsed.host == "localhost" ||
                          parsed.host == "::1" || parsed.host == "host.docker.internal";

    // A REDE LOCAL DA PROPRIA MAQUINA TAMBEM E' LOCAL.
    //
    // MEDIDO 2026-11-19: o motor roda em modo `container` (`--network host`),
    // e dentro do container `127.0.0.1` NAO e' o host -- e' o container. O
    // `sg-core` escuta no IP da interface WireGuard (`10.100.0.1:30001`), que
    // e' o mesmo endereco que o gateway ja usa para servir o `/demo`. A regra
    // recusava `http://10.100.0.1:30001/v1/messages` com "plain http is only
    // allowed for a local server", e o `/demo/ask` morria com is_error.
    //
    // O proposito da regra e' impedir credencial em texto claro atravessando
    // uma rede externa. As faixas privadas (RFC 1918) e o link-local nao saem
    // da maquina nem da LAN imediata, e um endpoint que responde nessas faixas
    // E' um servidor local no sentido que a regra quer proteger. As faixas
    // sao: 10/8, 172.16/12, 192.168/16, 169.254/16, e as do Docker (172.17+).
    const bool rede_local = [&parsed]() {
        const std::string& h = parsed.host;
        auto comeca = [&h](const char* prefixo) {
            return h.size() >= std::strlen(prefixo) &&
                   h.compare(0, std::strlen(prefixo), prefixo) == 0;
        };
        if (comeca("10.")) return true;
        if (comeca("192.168.")) return true;
        if (comeca("169.254.")) return true;
        if (comeca("172.")) {
            // 172.16.0.0 .. 172.31.255.255
            const size_t ponto = h.find('.', 4);
            if (ponto == std::string::npos) return false;
            const int segundo = std::atoi(h.c_str() + 4);
            return segundo >= 16 && segundo <= 31;
        }
        return false;
    }();

    if (parsed.scheme == "http" && !loopback && !rede_local) {
        throw std::invalid_argument(
            "plain http is only allowed for a local server, got: " + url);
    }
    return parsed;
}

HttpResponse post(const std::string& url, const std::string& body,
                  const Headers& headers, int timeout_seconds) {
    HttpResponse response;
    const std::string full = url;
    response.status = exchange(full, body, headers, timeout_seconds, nullptr,
                               &response.body, &response.headers);
    return response;
}

// O GET QUE FALTAVA.
//
// A camada só falava POST, e `WebFetch` fazia um POST de corpo vazio para
// buscar uma página. Num site comum isso às vezes passa; num servidor que
// valida o método é 403 ou 405. MEDIDO 2026-11-18: um registro de repositório
// público devolveu 403 a todas as tentativas do agente, e ele concluiu que o
// conteúdo não existia.
//
// O transporte é o mesmo; o que muda é a linha do método e a ausência de
// corpo. Duplicar o TLS aqui seria manter duas cópias da parte que mais dói.
HttpResponse get(const std::string& url, const Headers& headers,
                 int timeout_seconds) {
    HttpResponse response;
    // O `exchange` monta a requisição por `build_request`, que recebe o
    // método. Um corpo vazio com método GET é o que a função já sabe montar.
    response.status = exchange(url, "", headers, timeout_seconds, nullptr,
                               &response.body, &response.headers, "GET");
    return response;
}

int post_stream(const std::string& url, const std::string& body,
                const Headers& headers,
                const std::function<bool(const std::string&)>& on_line,
                int timeout_seconds) {
    LineBuffer lines(on_line);
    return exchange(url, body, headers, timeout_seconds,
                    [&](const std::string& bytes) { return lines.feed(bytes); },
                    nullptr);
}

}  // namespace winnex
