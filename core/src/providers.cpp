// providers.cpp — reading the list, and the fallback when it is not there.

#include "winnex/providers.hpp"
#include "winnex/credentials.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

#include <nlohmann/json.hpp>

#include <cctype>
#include <cstring>

namespace fs = std::filesystem;
using nlohmann::json;

namespace winnex {

std::string providers_path() {
    if (const char* override = std::getenv("WNNEX_PROVIDERS"); override && *override) {
        return override;
    }
    std::error_code ec;

    // MEASURED MISTAKE, corrected: this looked only beside the credential file
    // and beside the binary, and `install(FILES ... DESTINATION share/winnex-code)`
    // puts the shipped list on a different prefix. Measured on this machine:
    // the binary saw ONE provider (the built-in Anthropic fallback) while the
    // repository shipped eight with their prices — the entire per-provider
    // pricing work was unreachable, and the only symptom was the list being
    // shorter than the user's own file.
    //
    // The search order is now: an explicit override, an edited copy beside the
    // credentials, the source tree, then the install prefix — which is the same
    // order a person looks in.

    // 1. Beside the credentials, where a user would put an edited copy.
    const fs::path beside = fs::path(credentials_path()).parent_path() / "providers.json";
    if (fs::exists(beside, ec)) return beside.string();

    // 2. In the source tree, next to the executable's ancestors. A binary built
    //    in place (`build/winnex-code`) is one or two levels below the checkout,
    //    and the file ships in the repository root.
    const fs::path self = fs::weakly_canonical(fs::path("/proc/self/exe"), ec);
    if (!ec) {
        fs::path directory = self.parent_path();
        for (int up = 0; up < 3 && !directory.empty(); ++up) {
            const fs::path candidate = directory / "providers.json";
            if (fs::exists(candidate, ec)) return candidate.string();
            if (directory.parent_path() == directory) break;
            directory = directory.parent_path();
        }
    }

    // 3. The install prefix, both the historical layout and the CMAKE_INSTALL_
    //    PREFIX=DESTDIR one, which nests share/winnex-code under the binary.
    if (!ec) {
        const fs::path base = self.parent_path();
        const fs::path candidates[] = {
            base / ".." / "share" / "winnex-code" / "providers.json",
            base / "share" / "winnex-code" / "providers.json",
            base / ".." / ".." / "share" / "winnex-code" / "providers.json",
        };
        for (const auto& candidate : candidates) {
            if (fs::exists(candidate, ec)) return fs::weakly_canonical(candidate, ec).string();
        }
    }

#ifdef WINNEX_SOURCE_DIR
    // LAST RESORT: the directory this tree was configured from.
    //
    // The search above walks up from the executable, which covers an in-tree
    // build and an install and nothing else. An out-of-tree build (`cmake -B
    // /tmp/x`) has no ancestors that lead anywhere useful, and MEASURED: it
    // fell back to the built-in entry and offered one provider instead of nine.
    //
    // This is compiled in, not a runtime dependency: an installed binary finds
    // the share/ copy first and never reaches here.
    {
        const fs::path from_source = fs::path(WINNEX_SOURCE_DIR) / "providers.json";
        if (fs::exists(from_source, ec)) return from_source.string();
    }
#endif

    return beside.string();
}

bool providers_load(const std::string& path, std::vector<Provider>* providers,
                    std::string* default_id, std::string* error) {
    providers->clear();
    if (default_id) default_id->clear();

    std::ifstream input(path);
    if (!input) {
        // A binary without its data file still works: one entry, the
        // project's default endpoint, and a message naming the file it
        // wanted.
        //
        // THE DEFAULT IS THIS PROGRAM'S OWN, NOT ANOTHER PRODUCT'S.
        //
        // It used to be `anthropic`, with a `claude-*` model compiled in — a
        // holdover from when this program spoke to that provider only. It
        // then became `deepseek`, to match the `providers.json` default of
        // the time.
        //
        // MEASURED 2026-11-20, and this is why it changed again: the compiled
        // fallback is what a binary WITHOUT its data file uses, and it
        // reached `api.deepseek.com` with a plausible price attached. A
        // product whose "no list found, use the built-in one" answer is a
        // PAID VENDOR has its failure mode pointed at someone's bill. The
        // in-tree endpoint costs nothing, leaves the machine to nobody, and
        // is the same one `providers.json` names as default — so a missing
        // file now degrades to "the local server is not answering", which is
        // visible, instead of "a vendor answered".
        if (error) {
            *error = "no provider list at " + path +
                     " — using the built-in default (sg-core, the in-tree "
                     "server). Set $WNNEX_PROVIDERS or install providers.json "
                     "to choose another.";
        }
        Provider fallback;
        fallback.id = "sg-core";
        fallback.name = "sg-core (nativo, dentro da arvore)";
        fallback.type = "anthropic";
        fallback.router_base_url = "http://10.100.0.1:30001/v1/messages";
        fallback.base_url = "http://10.100.0.1:30001";
        fallback.protocol = "anthropic";
        fallback.models = {"qwen3-4b"};
        fallback.model = "qwen3-4b";
        fallback.key_prefix = "";
        // Nothing is billed for in-tree inference, so zero is the honest
        // number rather than a missing one. `price_known` is set: an unpriced
        // entry prints "no pricing for ..." on every run.
        fallback.price_input = 0.0;
        fallback.price_output = 0.0;
        fallback.price_cache_read = 0.0;
        fallback.price_cache_write = 0.0;
        fallback.price_known = true;
        providers->push_back(fallback);
        if (default_id) *default_id = "sg-core";
        return false;
    }

    const json parsed = json::parse(input, nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded() || !parsed.is_object()) {
        if (error) *error = path + " is not a JSON object";
        return false;
    }
    // The router's key is "Providers" (capital). "providers" is accepted too, so
    // a file written for the older shape of this project still loads.
    const json* list = nullptr;
    if (parsed.contains("Providers") && parsed["Providers"].is_array()) {
        list = &parsed["Providers"];
    } else if (parsed.contains("providers") && parsed["providers"].is_array()) {
        list = &parsed["providers"];
    } else {
        if (error) *error = path + " has no \"Providers\" array";
        return false;
    }

    for (const auto& entry : *list) {
        if (!entry.is_object()) continue;
        Provider provider;

        // The router's "name" is this program's id.
        provider.id = entry.value("name", entry.contains("id") ? entry.value("id", "") : "");
        if (provider.id.empty()) continue;

        provider.name = entry.value("display_name", provider.id);
        provider.type = entry.value("type", "openai");
        provider.router_base_url = entry.value("api_base_url", "");
        provider.api_key = entry.value("api_key", "");
        provider.key_prefix = entry.value("key_prefix", "");

        // The Anthropic-format address. "base_url" is accepted for a file that
        // predates the rename.
        provider.base_url = entry.value("anthropic_base_url", "");
        if (provider.base_url.empty() && entry.contains("base_url")) {
            provider.base_url = entry.value("base_url", "");
        }
        provider.protocol = entry.value("protocol", "anthropic");
        // CAPABILITY IS SEPARATE FROM PROTOCOL — see providers.hpp.
        //
        // `protocol: anthropic` says how the provider speaks TEXT. It does not
        // say the provider accepts a `document` block carrying a PDF as
        // base64: DeepSeek refuses one with
        // `[Unsupported document type: application/pdf]`, measured 2026-11-18.
        // Without this key, `Read` sends the binary and the model is told the
        // file exists without ever seeing its content.
        provider.aceita_documento = entry.value("aceita_documento", true);
        provider.aceita_tools = entry.value("aceita_tools", true);

        if (entry.contains("models") && entry["models"].is_array()) {
            for (const auto& model : entry["models"]) {
                if (model.is_string()) provider.models.push_back(model.get<std::string>());
            }
        } else if (entry.contains("model") && entry["model"].is_string()) {
            provider.models.push_back(entry.value("model", ""));
        }
        if (!provider.models.empty()) provider.model = provider.models.front();

        // Prices. Absent means the report cannot be trusted, so `price_known`
        // records the difference between "bills nothing" and "we were not told".
        // A provider that genuinely charges nothing writes zeros explicitly.
        if (entry.contains("pricing") && entry["pricing"].is_object()) {
            const auto& pricing = entry["pricing"];
            provider.price_input = pricing.value("input_per_million", 0.0);
            provider.price_output = pricing.value("output_per_million", 0.0);
            provider.price_cache_read = pricing.value("cache_read_per_million", 0.0);
            provider.price_cache_write = pricing.value("cache_write_per_million", 0.0);
            provider.price_known = true;
        }

        // Per-model prices. The published tables differ by a factor of two to
        // four inside a single provider, so one rate for the whole provider is
        // a report that is confidently wrong for every model but one.
        //
        //   "model_pricing": {
        //     "deepseek-flash": {"input_per_million": 0.28, ...},
        //     "deepseek-v4-pro": {"input_per_million": 1.23, ...}
        //   }
        if (entry.contains("model_pricing") && entry["model_pricing"].is_object()) {
            for (const auto& [model_name, rates] : entry["model_pricing"].items()) {
                if (!rates.is_object()) continue;
                ModelPrice price;
                price.input = rates.value("input_per_million", 0.0);
                price.output = rates.value("output_per_million", 0.0);
                price.cache_read = rates.value("cache_read_per_million", 0.0);
                price.cache_write = rates.value("cache_write_per_million", 0.0);
                provider.model_prices[model_name] = price;
            }
            // A provider that names per-model prices is priced, even if it has
            // no fallback block.
            provider.price_known = true;
        }

        // A provider that cannot be reached in the Anthropic format is still
        // listed: the menu can describe it, and choosing it is refused with the
        // reason. Dropping it would leave a user wondering why the list is
        // shorter than their router's.
        providers->push_back(std::move(provider));
    }

    if (providers->empty()) {
        if (error) *error = path + " lists no usable providers";
        return false;
    }
    if (default_id) *default_id = parsed.value("default", providers->front().id);
    return true;
}

const Provider* provider_find(const std::vector<Provider>& providers, const std::string& id) {
    for (const auto& provider : providers) {
        if (provider.id == id) return &provider;
    }
    return nullptr;
}

ModelPrice Provider::price_for(const std::string& model) const {
    // The model the request names wins. A provider's prices are a property of
    // the model, and the spread inside one provider is larger than the spread
    // between providers — measured on the published tables, Opus 5.5 is 2x
    // Sonnet 5.5 and deepseek-v4-pro is 4,4x deepseek-flash. Reading one rate
    // for the whole provider reports the wrong number with full confidence.
    const auto named = model_prices.find(model);
    if (named != model_prices.end()) return named->second;

    // A model the file does not name falls back to the provider's entry, which
    // is what a user editing the file by hand would expect. `price_known` says
    // whether even that much is known.
    ModelPrice price;
    price.input = price_input;
    price.output = price_output;
    price.cache_read = price_cache_read;
    price.cache_write = price_cache_write;
    return price;
}

namespace {

// Lower-case, without a trailing slash, and without the path the agent appends
// itself.
//
// MEASURED MISTAKE, corrected: the comparison used to be exact string equality,
// so six of seven real spellings of the same endpoint mapped to nothing —
// measured: a trailing slash, a `/v1`, a `/v1/messages`, upper case, and the
// OpenAI path all failed. The URL itself WORKED (the provider answered 401 to a
// bad key in every spelling); what failed was the mapping, and the mapping is
// what carries the price. A session on Anthropic whose URL happened to end in a
// slash was billed at DeepSeek's rates: measured, a 31x understatement, and
// `max_budget_usd` enforced against that same wrong number.
//
// The normalisation strips exactly what changes without changing the endpoint:
// case (hosts are case-insensitive), a trailing slash, and the two paths this
// program or the router appends.
std::string normalise_endpoint(const std::string& url) {
    std::string out;
    out.reserve(url.size());
    for (char character : url) {
        out += static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
    }
    while (!out.empty() && out.back() == '/') out.pop_back();

    // `/v1/messages` is what this agent appends; `/v1/chat/completions` and
    // `/chat/completions` are what the router's field carries. None of them
    // changes which provider answers.
    static const char* kSuffixes[] = {
        "/v1/messages",
        "/v1/chat/completions",
        "/chat/completions",
    };
    for (const char* suffix : kSuffixes) {
        const std::size_t length = std::strlen(suffix);
        if (out.size() >= length && out.compare(out.size() - length, length, suffix) == 0) {
            out.erase(out.size() - length);
            break;
        }
    }
    while (!out.empty() && out.back() == '/') out.pop_back();
    return out;
}

}  // namespace

const Provider* provider_for_endpoint(const std::vector<Provider>& providers,
                                      const std::string& base_url) {
    if (base_url.empty()) return nullptr;

    const std::string wanted = normalise_endpoint(base_url);
    if (wanted.empty()) return nullptr;

    // An EXACT match after normalisation wins, and is the only thing that can
    // claim a provider directly: comparing by prefix would let a future
    // subdomain ("api.example.com" against "api.example.com/v2") pick the wrong
    // entry, and the wrong entry means the wrong price.
    const Provider* exact = nullptr;
    for (const auto& provider : providers) {
        if (provider.base_url.empty()) continue;
        if (normalise_endpoint(provider.base_url) == wanted) {
            exact = &provider;
            break;
        }
    }
    if (exact != nullptr) return exact;

    // No exact match: fall back to the most specific provider whose endpoint is
    // a PREFIX of what was asked, and only when exactly one qualifies. Two
    // candidates means the answer is ambiguous, and an ambiguous price is worse
    // than no price — the caller keeps the default rates and says so.
    const Provider* only = nullptr;
    for (const auto& provider : providers) {
        if (provider.base_url.empty()) continue;
        const std::string base = normalise_endpoint(provider.base_url);
        if (base.empty() || wanted.rfind(base, 0) != 0) continue;
        if (only != nullptr) return nullptr;   // ambiguous
        only = &provider;
    }
    return only;
}

std::string render_provider_menu(const std::vector<Provider>& providers) {
    std::string out;
    for (std::size_t i = 0; i < providers.size(); ++i) {
        std::ostringstream line;
        // The id is printed because it is what every other command takes. A menu
        // that shows only names forces a caller to derive an id from a display
        // string, which is how a shell script ends up with a lookup table of
        // renaming rules that goes stale the first time a name changes.
        line << "      " << (i + 1) << ") ";
        const std::string label = providers[i].name + "  [" + providers[i].id + "]";
        line << label;
        const std::size_t width = 32;
        line << std::string(label.size() < width ? width - label.size() : 1, ' ')
             << providers[i].base_url;
        if (!providers[i].speaks_anthropic()) {
            line << "   [no Anthropic endpoint — cannot be used by this agent]";
        }
        out += line.str() + "\n";
    }
    return out;
}

}  // namespace winnex
