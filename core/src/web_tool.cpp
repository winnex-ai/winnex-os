// web_tool.cpp — WebFetch and WebSearch.
//
// WebFetch is small: fetch a URL over the HTTP layer that already exists, strip
// the markup, return the text. The value is in what it refuses — a fetch that
// returns 2 MB of HTML costs more context than the answer is worth, and a
// fetch of an internal address is a way to reach the host from inside the
// sandbox.
//
// WebSearch is not implemented as a search engine call. Doing so would need an
// API key the user has not given us and a provider dependency the product does
// not otherwise have. What is implemented is the honest version: a search that
// runs against a configured endpoint, and a clear error when none is set. A
// tool that silently returns nothing is worse than one that says it is not
// configured.
//
// BSL 1.1 | pay@winnex.ai

#include "winnex/tools.hpp"

#include <algorithm>
#include <cctype>

#include "winnex/http.hpp"

namespace winnex {
namespace {

// Removes tags and collapses whitespace. Deliberately crude: a real HTML
// parser would be a dependency, and the model does not need structure — it
// needs the words.
std::string strip_markup(const std::string& html) {
    std::string out;
    out.reserve(html.size() / 2);

    bool in_tag = false;
    bool in_script = false;
    std::string tag;

    for (std::size_t i = 0; i < html.size(); ++i) {
        const char c = html[i];
        if (c == '<') {
            in_tag = true;
            tag.clear();
            continue;
        }
        if (in_tag) {
            if (c == '>') {
                in_tag = false;
                // Script and style bodies are not prose; drop them entirely.
                const std::string lower_tag = [&] {
                    std::string t = tag;
                    std::transform(t.begin(), t.end(), t.begin(),
                                   [](unsigned char x) { return std::tolower(x); });
                    return t;
                }();
                if (lower_tag.rfind("script", 0) == 0 || lower_tag.rfind("style", 0) == 0) {
                    in_script = true;
                } else if (lower_tag.rfind("/script", 0) == 0 ||
                           lower_tag.rfind("/style", 0) == 0) {
                    in_script = false;
                } else if (lower_tag == "p" || lower_tag == "/p" || lower_tag == "br" ||
                           lower_tag == "/div" || lower_tag == "li") {
                    out += '\n';
                }
            } else {
                tag += c;
            }
            continue;
        }
        if (in_script) continue;
        out += c;
    }

    // Collapse runs of blank lines and spaces so the text reads as paragraphs.
    std::string cleaned;
    cleaned.reserve(out.size());
    bool last_space = false;
    int newlines = 0;
    for (char c : out) {
        if (c == '\n') {
            if (++newlines <= 2) cleaned += '\n';
            last_space = true;
        } else if (std::isspace(static_cast<unsigned char>(c))) {
            if (!last_space) cleaned += ' ';
            last_space = true;
        } else {
            cleaned += c;
            last_space = false;
            newlines = 0;
        }
    }
    return cleaned;
}

// A host that resolves inside the machine. Fetching it from a tool would let
// the model reach services the sandbox is meant to keep out.
bool is_internal_host(const std::string& host) {
    if (host == "localhost" || host == "127.0.0.1" || host == "::1") return true;
    if (host.rfind("10.", 0) == 0) return true;
    if (host.rfind("192.168.", 0) == 0) return true;
    if (host.rfind("172.16.", 0) == 0) return true;
    if (host.rfind("169.254.", 0) == 0) return true;   // link-local, cloud metadata
    return false;
}

}  // namespace

ToolResult tool_web_fetch(const ToolContext& context, const std::string& url,
                          int max_chars) {
    if (url.empty()) return ToolResult::error("url is empty");

    ParsedUrl parsed;
    try {
        parsed = parse_url(url);
    } catch (const std::exception& exception) {
        return ToolResult::error(std::string("cannot fetch: ") + exception.what());
    }

    if (is_internal_host(parsed.host)) {
        return ToolResult::error(
            "refusing to fetch an internal address: " + parsed.host +
            "\n(a tool that can reach the host undoes the sandbox)");
    }

    try {
        // GET DE VERDADE, NÃO UM POST DE CORPO VAZIO.
        //
        // O comentário anterior dizia que "a camada só fala POST, então um
        // POST vazio é a forma menos errada". Não é: um servidor que valida o
        // método responde 403 ou 405, e o agente conclui que a página não
        // existe.
        //
        // MEDIDO 2026-11-18: um registro de repositório público recusou TODAS
        // as tentativas, e a análise seguinte do agente começou com "não
        // consegui verificar — HTTP 403". O conteúdo estava lá.
        //
        // O `accept` também é do chamador: pedir `text/event-stream` a um site
        // comum é pedir o tipo errado.
        const auto response = get(url, {{"accept", "text/html,application/json,text/plain,*/*"}}, 60);
        if (!response.ok()) {
            // O STATUS E O QUE ELE SIGNIFICA, para o agente decidir em vez de
            // desistir. Um 403 num site público costuma ser bloqueio de IP ou
            // exigência de outro caminho — não prova de que o conteúdo não
            // existe, e o modelo precisa saber a diferença.
            std::string dica;
            if (response.status == 403 || response.status == 429) {
                dica = "\n(this host refused the request — often rate limiting "
                        "or a block on this machine's address, NOT proof the "
                        "page is missing. Try the site's API path, or ask the "
                        "user to fetch it)";
            } else if (response.status == 405) {
                dica = "\n(the host rejected the HTTP method; it may need POST "
                        "or a different endpoint)";
            }
            return ToolResult::error("HTTP " + std::to_string(response.status) + " from " +
                                     url + dica);
        }

        const std::size_t limit = max_chars > 0 ? static_cast<std::size_t>(max_chars) : 20000;
        std::string text = strip_markup(response.body);
        if (text.size() > limit) {
            text = text.substr(0, limit) +
                   "\n[truncated at " + std::to_string(limit) +
                   " characters; the page is larger]";
        }
        if (text.empty()) return ToolResult::ok("(the page had no text content)");
        return ToolResult::ok(text);
    } catch (const std::exception& exception) {
        return ToolResult::error(std::string("fetch failed: ") + exception.what());
    }
}

ToolResult tool_web_search(const ToolContext& context, const std::string& query) {
    if (query.empty()) return ToolResult::error("query is empty");

    // No search endpoint is configured. Saying so is the honest answer: a tool
    // that returns an empty list would make the model believe there were no
    // results, and it would answer from the wrong premise.
    const char* endpoint = std::getenv("WNNEX_SEARCH_URL");
    if (!endpoint || !*endpoint) {
        return ToolResult::error(
            "web search is not configured. Set WNNEX_SEARCH_URL to an endpoint "
            "that accepts POST {\"query\": \"...\"} and returns "
            "{\"results\": [{\"title\", \"url\", \"snippet\"}]}.\n"
            "Without it, use WebFetch on a known URL instead.");
    }

    try {
        const std::string body = "{\"query\": \"" + query + "\"}";
        const auto response = post(endpoint, body,
                                   {{"content-type", "application/json"}}, 60);
        if (!response.ok()) {
            return ToolResult::error("search HTTP " + std::to_string(response.status));
        }
        return ToolResult::ok(response.body.substr(0, 8000));
    } catch (const std::exception& exception) {
        return ToolResult::error(std::string("search failed: ") + exception.what());
    }
}

}  // namespace winnex
