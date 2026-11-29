// providers.hpp — the known endpoints, read from a file instead of compiled in.
//
// WHY A FILE AND NOT A TABLE IN THE SOURCE
// ----------------------------------------
// An endpoint changes without this program changing: a provider adds a path, a
// local model moves to another port, a new one appears. A table in the source
// means a rebuild to point at a different host; a file means editing one line.
//
// The file is userspace policy, not code, so it is also the place a user is
// told to look when the list is wrong — which is why the error messages name
// its path.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_PROVIDERS_HPP
#define WINNEX_PROVIDERS_HPP

#include <map>
#include <string>
#include <vector>

namespace winnex {

// One model's rates, per million tokens.
struct ModelPrice {
    double input = 0.0;
    double output = 0.0;
    double cache_read = 0.0;
    double cache_write = 0.0;
};

// One entry from the list, in claude-code-router's shape.
//
// THE FILEDS ARE THE ROUTER'S, plus what this program needs and the router does
// not: the Anthropic-format address, because this agent talks /v1/messages while
// the router's api_base_url points at /chat/completions.
struct Provider {
    //: The router's "name": what Router.default keys on, and what every command
    //: here takes.
    std::string id;
    //: "display_name" when the file has it, else the id.
    std::string name;

    //: The router's fields, kept so one file can be read by both tools.
    std::string type;             // "openai" or "anthropic" — the router's view
    std::string router_base_url;  // api_base_url: the OpenAI-format address
    std::vector<std::string> models;

    //: This program's own: where the same provider speaks the Anthropic wire
    //: format. Empty means it does not, and choosing it is refused.
    std::string base_url;         // anthropic_base_url
    std::string protocol;         // "anthropic" is the only one implemented
    std::string model;            // models[0], the suggestion

    //: The provider accepts `document` content blocks (a PDF as base64).
    //:
    //: PROTOCOL AND CAPABILITY ARE DIFFERENT THINGS, and conflating them was a
    //: measured defect. `deepseek` speaks the Anthropic wire for text — the
    //: alias translates it — but rejects a PDF block with
    //: `[Unsupported document type: application/pdf]`.
    //:
    //: MEASURED 2026-11-18: a visitor attached a 96 KB PDF, the engine
    //: extracted 7.217 bytes of text, and `Read` sent the base64 block anyway,
    //: because the provider claimed `protocol: anthropic`. The model was told
    //: the file existed and never shown it, and the agent answered that it
    //: could not open a document that was already extracted.
    //:
    //: Declared per provider in providers.json as `"aceita_documento": false`.
    //: Default true: the Anthropic endpoint accepts it, and a provider that
    //: does not is the exception worth writing down.
    bool aceita_documento = true;

    //: O provedor LÊ `tools[]` e devolve `tool_calls`?
    //:
    //: ── POR QUE ESTE CAMPO EXISTE, MEDIDO ────────────────────────────────
    //:
    //: MEDIDO 2026-11-24: o `sg-core` manda `tools[]` em todo pedido e o
    //: `sg-core` NÃO FAZ function calling — o proprio cabecalho dele diz
    //: ("Nao faz `tools` / function calling. O que ele faz: responde texto").
    //: Qualquer capacidade que a árvore ganha em C++ passa a valer para todas
    //: as pontas, e as especificações destas ferramentas não são o que o
    //: modelo lê: ele lê as MENSAGENS.
    //:
    //: O `sg-core` mede o tamanho e o DESCARTA (`serve.cpp:643`):
    //:
    //:     tools[]=6227 chars (NAO entra no prompt)
    //:
    //: 6.227 chars são ~1.556 tokens, contra um prompt típico de ~1.750 —
    //: ou seja, **89% do prefill é pago por nada** e descartado do outro
    //: lado. A ~35 tok/s de prefill, são ~44 s por turno jogados fora.
    //:
    //: Declarado no `providers.json` como `"aceita_tools": false`. Padrão
    //: `true`: a maioria dos provedores lê `tools`, e quem não lê é a exceção
    //: que vale escrever.
    bool aceita_tools = true;

    //: What a key from this provider usually starts with. Used only to warn
    //: about a mismatch, never to refuse one: prefixes are a convention.
    std::string key_prefix;

    //: An api_key in the file itself, if the user put one there.
    std::string api_key;

    //: What this provider bills, per million tokens. Read from the same entry
    //: so one file carries the endpoint and its prices: a client that adds a
    //: provider must not have to find the source to also configure the cost.
    //:
    //: MEASURED MISTAKE, corrected: these were literals in main.cpp, set to
    //: DeepSeek's numbers. Every session on another provider reported its cost
    //: at DeepSeek's rates — wrong in the report, and wrong in the budget check
    //: that stops on it. Absent from the file means zero, which understates
    //: rather than inventing a price; `price_known` says which it is so the
    //: caller can warn instead of quietly printing a confident zero.
    //:
    //: THESE ARE THE FALLBACK FOR A MODEL THE FILE DOES NOT NAME. They are not
    //: the provider's prices: price is a property of the MODEL, and the spread
    //: inside one provider is larger than the spread between providers —
    //: measured on the published tables, Opus 5.5 costs 2x Sonnet 5.5, and
    //: deepseek-v4-pro costs 4,4x deepseek-flash. Reporting a session that ran
    //: Opus at Sonnet's rate is the same class of error as reporting Anthropic
    //: at DeepSeek's, which is what this field set was created to fix.
    double price_input = 0.0;
    double price_output = 0.0;
    double price_cache_read = 0.0;
    double price_cache_write = 0.0;
    bool price_known = false;

    //: Per-model prices, keyed by the model name the request carries. Looked up
    //: before the fallback above. Empty when the file names no model prices.
    std::map<std::string, ModelPrice> model_prices;

    //: The price for `model`, or the provider's fallback when the model is not
    //: named. `known` is false only when neither applies.
    ModelPrice price_for(const std::string& model) const;

    bool speaks_anthropic() const { return !base_url.empty() && protocol == "anthropic"; }
};

// Where the list lives: $WNNEX_PROVIDERS, else
// <dir of the credential file>/providers.json, else the copy installed next to
// the binary. Read at call time, not cached, so an edit applies to the next run.
std::string providers_path();

// Reads the list. A missing file yields the built-in fallback (one Anthropic
// entry) rather than an error: a binary without its data file still works, and
// says which file it wanted.
bool providers_load(const std::string& path, std::vector<Provider>* providers,
                    std::string* default_id, std::string* error);

// Looks one up by id. Null when absent.
const Provider* provider_find(const std::vector<Provider>& providers, const std::string& id);

// Which provider an endpoint belongs to, by comparing base_url. Null when the
// endpoint is not in the list — which is not an error, it is a custom endpoint.
const Provider* provider_for_endpoint(const std::vector<Provider>& providers,
                                      const std::string& base_url);

// The menu a caller prints: one line per provider, numbered from 1.
std::string render_provider_menu(const std::vector<Provider>& providers);

}  // namespace winnex

#endif  // WINNEX_PROVIDERS_HPP
