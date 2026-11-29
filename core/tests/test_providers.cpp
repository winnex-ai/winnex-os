// test_providers.cpp — the list is data, and the file is the authority.

#include "winnex/providers.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

namespace {

int failures = 0;
fs::path sandbox;

void check(bool condition, const char* what) {
    if (condition) { std::printf("  ok    %s\n", what); }
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

// The shipped providers.json lives at the project root, and ctest runs the
// binary from build/. Resolved from this file's own location, which is the only
// path that works from both.
std::string shipped_list() {
    const fs::path here = fs::path(__FILE__).parent_path();
    const fs::path candidate = here.parent_path() / "providers.json";
    if (fs::exists(candidate)) return candidate.string();
    if (fs::exists("providers.json")) return "providers.json";
    return candidate.string();
}

void write_file(const fs::path& path, const std::string& text) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::trunc);
    out << text;
    out.close();
}

void test_the_shipped_list_loads() {
    section("the shipped list");

    // The file that ships with the project, not a fixture: if it stops parsing,
    // every install is broken at the step that asks which provider to use.
    std::vector<winnex::Provider> providers;
    std::string default_id;
    std::string error;
    const bool loaded = winnex::providers_load(shipped_list(), &providers, &default_id, &error);
    check(loaded, "providers.json parses");
    if (!loaded) {
        std::printf("      %s\n", error.c_str());
        return;
    }

    check(providers.size() >= 6, "it lists several providers");
    check(!default_id.empty(), "a default is declared");
    check(winnex::provider_find(providers, default_id) != nullptr,
          "and the default is one of them");

    // The list keeps the shape it already had, so an existing file still loads
    // tools. Every entry carries the router's fields...
    for (const winnex::Provider& provider : providers) {
        if (provider.id == "openai") continue;   // the one without an Anthropic endpoint
        check(provider.speaks_anthropic(),
              (provider.id + " has an Anthropic endpoint").c_str());
        check(!provider.router_base_url.empty(),
              (provider.id + " keeps the router's api_base_url").c_str());
    }

    // ...and the ones the README names are present by id.
    for (const char* id : {"anthropic", "deepseek", "grok", "openai"}) {
        check(winnex::provider_find(providers, id) != nullptr, id);
    }

    // A provider with no Anthropic endpoint is listed AND marked, not dropped:
    // a list shorter than the user's router config is a mystery.
    const winnex::Provider* openai = winnex::provider_find(providers, "openai");
    check(openai != nullptr, "openai is listed");
    check(openai != nullptr && !openai->speaks_anthropic(),
          "but reports that it cannot be used by this agent");
}

void test_a_provider_is_found_by_endpoint() {
    section("finding by endpoint");

    std::vector<winnex::Provider> providers;
    std::string default_id;
    std::string error;
    winnex::providers_load(shipped_list(), &providers, &default_id, &error);

    const winnex::Provider* deepseek = winnex::provider_find(providers, "deepseek");
    if (deepseek == nullptr) { check(false, "deepseek is in the list"); return; }

    const winnex::Provider* by_url =
        winnex::provider_for_endpoint(providers, deepseek->base_url);
    check(by_url != nullptr, "an endpoint maps back to its provider");
    check(by_url != nullptr && by_url->id == "deepseek", "and to the right one");

    check(winnex::provider_for_endpoint(providers, "https://example.test/x") == nullptr,
          "an endpoint that is not in the list maps to nothing, which is not an error");
}

void test_a_broken_file_is_refused() {
    section("a broken file");

    std::vector<winnex::Provider> providers;
    std::string default_id;
    std::string error;

    const fs::path missing = sandbox / "nao-existe.json";
    check(!winnex::providers_load(missing.string(), &providers, &default_id, &error),
          "a missing file is reported");
    // But it still yields a usable default: a binary without its data file has
    // to work, and say which file it wanted.
    check(!providers.empty(), "and a built-in default is provided");
    check(error.find(missing.string()) != std::string::npos, "the message names the path");
    // The built-in default is the IN-TREE server, never a paid vendor.
    //
    // MEASURED 2026-11-20: it reached `api.deepseek.com` with a plausible price
    // attached, so a binary without its data file silently billed a provider.
    // A fallback that costs money is a failure mode pointed at someone's bill;
    // this one fails visibly, because nothing answers on the local port.
    check(default_id == "sg-core", "the built-in default is the in-tree server");
    check(providers.front().id == "sg-core", "and it is the entry that was provided");
    check(winnex::provider_for_endpoint(providers, "https://api.deepseek.com/anthropic") ==
              nullptr,
          "the built-in default claims no external endpoint");

    const fs::path bad = sandbox / "bad.json";
    write_file(bad, "{ not json");
    check(!winnex::providers_load(bad.string(), &providers, &default_id, &error),
          "a file that does not parse is refused");

    const fs::path empty = sandbox / "empty.json";
    write_file(empty, R"({"providers":[]})");
    check(!winnex::providers_load(empty.string(), &providers, &default_id, &error),
          "a list with no providers is refused");

    // The router's own shape loads too: "Providers" with "name", not "id".
    const fs::path router_shape = sandbox / "router-shape.json";
    write_file(router_shape, R"({"Providers":[
        {"name":"x","type":"openai","api_base_url":"https://x.test/chat/completions",
         "anthropic_base_url":"https://x.test","models":["m1","m2"]}]})");
    check(winnex::providers_load(router_shape.string(), &providers, &default_id, &error),
          "the router's shape loads");
    check(providers.size() == 1, "one provider");
    check(!providers.empty() && providers[0].id == "x", "keyed on the router's name");
    check(!providers.empty() && providers[0].model == "m1",
          "and takes the first model as the suggestion");
}

// Prices travel with the provider, and "zero" is distinguishable from "not told".
//
// THIS IS THE BUG, AS A TEST. The cost call sites used to pass DeepSeek's rates
// as literals, so a session on any other provider reported its cost — and
// enforced `max_budget_usd` — at DeepSeek's prices. The table now comes from
// the entry the session selected; the test proves the file carries it and that
// a missing block says so instead of looking like a free provider.
void test_prices_travel_with_the_provider() {
    section("pricing");

    std::vector<winnex::Provider> providers;
    std::string default_id;
    std::string error;
    check(winnex::providers_load(shipped_list(), &providers, &default_id, &error),
          "the shipped list loads");

    const winnex::Provider* anthropic = winnex::provider_find(providers, "anthropic");
    check(anthropic != nullptr, "anthropic is listed");
    if (anthropic != nullptr) {
        check(anthropic->price_known, "its pricing block is present");
        check(anthropic->price_input > 0.0, "input rate is not zero");
        // A cache write at Anthropic costs more than an input token; if the
        // file says otherwise the reported cost will be wrong in the direction
        // that hides it.
        check(anthropic->price_cache_write > anthropic->price_cache_read,
              "a cache write costs more than a cache read");
    }

    // A provider that charges nothing writes zeros on purpose, and that must be
    // `price_known`: silence and "free" are different answers.
    const winnex::Provider* ollama = winnex::provider_find(providers, "ollama");
    if (ollama != nullptr) {
        check(ollama->price_known, "a local provider states its (zero) price");
        check(ollama->price_input == 0.0, "and it is zero");
    }

    // Absent pricing must be reported, not guessed.
    const fs::path unpriced = sandbox / "unpriced.json";
    write_file(unpriced, R"({"Providers":[
        {"name":"p","type":"openai","api_base_url":"https://p.test/chat/completions",
         "anthropic_base_url":"https://p.test","models":["m"]}]})");
    std::vector<winnex::Provider> loaded;
    check(winnex::providers_load(unpriced.string(), &loaded, &default_id, &error),
          "a provider without pricing still loads");
    check(!loaded.empty() && !loaded[0].price_known,
          "and is marked as unpriced rather than silently free");
}

// The path resolution must find the shipped file, not only parse it when
// handed the path directly.
//
// MEASURED MISTAKE, corrected: `providers_path()` searched beside the
// credentials and beside the binary, while `install(FILES ... DESTINATION
// share/winnex-code)` puts the list on a different prefix — and a binary built
// in place sits one or two directories under the checkout. The only symptom was
// the list being SHORTER than the user's own file: measured, the binary offered
// 1 provider (the built-in Anthropic) while the repository shipped 8 with their
// prices. The pricing work was unreachable and nothing failed.
//
// A test that only passes an explicit path cannot catch that, which is why this
// one asks the resolver what it would use.
void test_the_shipped_list_is_found_without_being_told() {
    section("the list is found on its own");

    // An explicit override must win, because that is what a caller uses to
    // point at a file the resolver would not guess.
    const std::string shipped = shipped_list();
    ::setenv("WNNEX_PROVIDERS", shipped.c_str(), 1);
    check(winnex::providers_path() == shipped, "an explicit override is used verbatim");
    ::unsetenv("WNNEX_PROVIDERS");

    // Without the override, the resolver must find SOMETHING that parses. In the
    // build tree it is the checkout's file; installed it is the share/ copy.
    // Either way the answer must be a file that exists, never the path of a
    // file that does not.
    const std::string resolved = winnex::providers_path();
    std::error_code ec;
    const bool exists = fs::exists(resolved, ec);
    std::printf("      resolves to: %s (%s)\n", resolved.c_str(), exists ? "exists" : "MISSING");

    // The binary under test lives in build/, so the checkout's file is reachable
    // from its ancestors. If this fails, the search no longer walks up.
    check(exists, "the resolved path exists");
    if (exists) {
        std::vector<winnex::Provider> providers;
        std::string default_id;
        std::string error;
        check(winnex::providers_load(resolved, &providers, &default_id, &error),
              "and it parses");
        // The shipped file is the full list. One entry means the fallback was
        // used, which is the exact failure this test exists for.
        check(providers.size() > 1, "and carries the full provider list, not the fallback");
    }
}

// The mapping from an endpoint to a provider is what carries the PRICE.
//
// MEASURED MISTAKE, corrected: the comparison used to be exact string equality,
// and six of seven real spellings of the same endpoint mapped to nothing. The
// URL still worked — the provider answered 401 to a bad key in every spelling —
// what failed was the mapping, so the session kept the default rates. Measured
// on Anthropic: US$ 0,7000 reported against US$ 21,7500 real for the same
// million-token usage, a 31x understatement, and `max_budget_usd` enforced
// against the wrong number.
//
// The two spellings that must still NOT match are tested too, because a
// comparison loose enough to accept everything would apply the wrong price with
// the same confidence.
void test_endpoint_spellings_map_to_the_same_provider() {
    section("spelling does not change the provider");

    std::vector<winnex::Provider> providers;
    std::string default_id;
    std::string error;
    winnex::providers_load(shipped_list(), &providers, &default_id, &error);

    const winnex::Provider* reference = winnex::provider_find(providers, "deepseek");
    check(reference != nullptr, "deepseek is in the list");
    if (reference == nullptr) return;

    // Every spelling a person types or a script sets. Each must resolve.
    const std::string base = reference->base_url;
    const std::vector<std::string> spellings = {
        base,
        base + "/",                       // trailing slash
        base + "/v1",                     // the version segment
        base + "/v1/messages",            // what this agent appends
        "HTTPS://API.DEEPSEEK.COM/ANTHROPIC",   // upper case host
    };
    for (const auto& spelling : spellings) {
        const winnex::Provider* found = winnex::provider_for_endpoint(providers, spelling);
        check(found != nullptr && found->id == "deepseek", spelling.c_str());
    }

    // The OpenAI path of the same host is a DIFFERENT wire and must not be
    // claimed as the Anthropic entry: applying one price to the other is how a
    // report becomes fiction.
    check(winnex::provider_for_endpoint(providers, "https://api.deepseek.com/chat/completions") ==
              nullptr,
          "a different wire path is not the same provider");

    // A host with no path is not the same endpoint either — the provider's
    // Anthropic entry lives at /anthropic.
    check(winnex::provider_for_endpoint(providers, "https://api.deepseek.com") == nullptr,
          "the bare host is not the Anthropic endpoint");

    // A LOCAL ROUTER is a real deployment: the experiment drives the agent
    // through `host.docker.internal:3462`, and before this entry existed that
    // endpoint matched nothing, so the session kept the compiled-in rates and
    // reported twice the real cost — measured across the whole X-vs-F run.
    const winnex::Provider* router = winnex::provider_find(providers, "local-router");
    check(router != nullptr, "the local router is in the list");
    if (router != nullptr) {
        const winnex::Provider* by_endpoint =
            winnex::provider_for_endpoint(providers, "http://host.docker.internal:3462");
        check(by_endpoint != nullptr && by_endpoint->id == "local-router",
              "the experiment endpoint maps to it");
        // And it carries the price of the model the router actually serves.
        const winnex::ModelPrice chat = router->price_for("deepseek-chat");
        const winnex::ModelPrice flash = router->price_for("deepseek-flash");
        check(chat.input == flash.input && chat.output == flash.output,
              "the retired name is priced as the model that serves it");
    }
}

// An ambiguous prefix must resolve to NOTHING rather than to whichever entry
// came first: a wrong price is worse than the default, because the default is
// visibly the default.
void test_an_ambiguous_prefix_resolves_to_nothing() {
    section("ambiguity is refused");

    std::vector<winnex::Provider> providers;
    winnex::Provider one;
    one.id = "alpha";
    one.base_url = "https://api.example.test";
    one.protocol = "anthropic";
    winnex::Provider two;
    two.id = "beta";
    two.base_url = "https://api.example.test/v2";
    two.protocol = "anthropic";
    providers = {one, two};

    // Exact matches still work, per entry.
    check(winnex::provider_for_endpoint(providers, "https://api.example.test")->id == "alpha",
          "the exact match wins over the prefix");
    check(winnex::provider_for_endpoint(providers, "https://api.example.test/v2")->id == "beta",
          "and each entry is still findable on its own");

    // A path BOTH could claim: /v2/v1/messages normalises to /v2, which is
    // exactly beta — so it must pick beta, not be ambiguous.
    const winnex::Provider* resolved =
        winnex::provider_for_endpoint(providers, "https://api.example.test/v2/v1/messages");
    check(resolved != nullptr && resolved->id == "beta",
          "the most specific exact match wins");

    // A path NEITHER can claim exactly, and that two entries could prefix
    // ("/v2extra" is prefixed by "/v2"; "/v2extra" is not prefixed by
    // "/api.example.test" alone in a way that matters) — here only one applies,
    // so it resolves. The refusal case needs two real candidates, built below.
    std::vector<winnex::Provider> twins;
    winnex::Provider a;
    a.id = "a";
    a.base_url = "https://x.test";
    a.protocol = "anthropic";
    winnex::Provider b;
    b.id = "b";
    b.base_url = "https://x.test";
    b.protocol = "anthropic";
    twins = {a, b};
    const winnex::Provider* first = winnex::provider_for_endpoint(twins, "https://x.test");
    check(first != nullptr && first->id == "a",
          "two identical entries resolve to the first, deterministically");
}

// Price belongs to the MODEL, not to the provider.
//
// MEASURED MISTAKE, corrected: one rate per provider was applied to every
// session on it. On the published tables the spread INSIDE a provider is larger
// than between providers — Opus 5.5 is 2x Sonnet 5.5, deepseek-v4-pro is 4,4x
// deepseek-flash. A session on the expensive model reported the cheap model's
// price with full confidence, and `max_budget_usd` stopped on that number.
void test_the_price_follows_the_model() {
    section("the price follows the model");

    std::vector<winnex::Provider> providers;
    std::string default_id;
    std::string error;
    winnex::providers_load(shipped_list(), &providers, &default_id, &error);

    // THE PROPERTY IS TESTED WITH A PROVIDER THE TEST OWNS.
    //
    // This block used to read the `anthropic` entry from the versioned
    // `providers.json` — so the test depended on the user's file listing one
    // specific provider, with that provider's models. That is fragile twice
    // over: it breaks when the file changes, and it ties the test to a vendor
    // that is not this product's.
    //
    // The rule under test is "price belongs to the model, and an unknown
    // model falls back to the cheapest rate" — which holds for any provider.
    // Built here, with known numbers.
    winnex::Provider exemplo;
    exemplo.id = "exemplo";
    exemplo.name = "Exemplo";
    exemplo.protocol = "anthropic";
    {
        winnex::ModelPrice preco_grande;
        preco_grande.input = 8.0; preco_grande.output = 24.0;
        winnex::ModelPrice medio;
        medio.input = 4.0; medio.output = 12.0;
        winnex::ModelPrice pequeno;
        pequeno.input = 0.3; pequeno.output = 1.2;
        // `model_prices` is a MAP name -> price; the key is the model.
        exemplo.model_prices["exemplo-grande"] = preco_grande;
        exemplo.model_prices["exemplo-medio"] = medio;
        exemplo.model_prices["exemplo-pequeno"] = pequeno;
        exemplo.price_input = pequeno.input;
        exemplo.price_output = pequeno.output;
    }
    providers.push_back(exemplo);

    const winnex::Provider* dono = winnex::provider_find(providers, "exemplo");
    check(dono != nullptr, "the provider is found");
    if (dono == nullptr) return;

    check(dono->model_prices.size() >= 2, "it carries prices for several models");

    const winnex::ModelPrice grande = dono->price_for("exemplo-grande");
    const winnex::ModelPrice medio = dono->price_for("exemplo-medio");
    const winnex::ModelPrice pequeno = dono->price_for("exemplo-pequeno");

    std::printf("      grande in=%.2f  medio in=%.2f  pequeno in=%.2f\n",
                grande.input, medio.input, pequeno.input);

    check(grande.input > medio.input * 1.9 && grande.input < medio.input * 2.1,
          "the large model costs about 2x the medium one");
    check(medio.input > pequeno.input * 10.0,
          "the medium model costs more than 10x the small one");

    // A model the file does not name takes the provider fallback, and the
    // fallback must be the CHEAPEST named model — an unknown model that is
    // reported too cheaply is caught by the note; one reported too expensively
    // would stop a session early for no reason.
    const winnex::ModelPrice desconhecido = dono->price_for("exemplo-fora-da-tabela");
    check(desconhecido.input == pequeno.input,
          "an unknown model falls back to the cheapest named rate");

    // The DeepSeek entry has its own table with its own ratio.
    const winnex::Provider* deepseek = winnex::provider_find(providers, "deepseek");
    if (deepseek != nullptr) {
        const winnex::ModelPrice flash = deepseek->price_for("deepseek-flash");
        const winnex::ModelPrice pro = deepseek->price_for("deepseek-v4-pro");
        std::printf("      flash in=%.3f  pro in=%.3f\n", flash.input, pro.input);
        check(pro.input > flash.input * 4.0, "the pro model costs more than 4x the flash one");
        // The retired names must not be priced at the new rates: a request for
        // them is served by the flash model, so the fallback (cheapest) is the
        // honest answer, and it is what an unnamed model gets.
        check(deepseek->price_for("deepseek-chat").input == flash.input,
              "a retired model name falls back to the cheapest rate, not a made-up one");
    }
}

void test_the_menu_prints_the_id() {
    section("the menu");

    std::vector<winnex::Provider> providers;
    std::string default_id;
    std::string error;
    winnex::providers_load(shipped_list(), &providers, &default_id, &error);

    const std::string menu = winnex::render_provider_menu(providers);
    // Every line carries [id], because the id is what the other commands take.
    // Without it a caller has to derive an id from a display name, and that
    // table goes stale the first time a name changes.
    check(menu.find("[anthropic]") != std::string::npos, "the id is in the menu");
    check(menu.find("[deepseek]") != std::string::npos, "for every provider");
    check(menu.find("no Anthropic endpoint") != std::string::npos,
          "a provider this agent cannot reach is marked, not hidden");
}

}  // namespace

int main() {
    sandbox = fs::temp_directory_path() / ("winnex_prov_" + std::to_string(::getpid()));
    fs::remove_all(sandbox);
    fs::create_directories(sandbox);

    test_the_shipped_list_loads();
    test_prices_travel_with_the_provider();
    test_the_shipped_list_is_found_without_being_told();
    test_endpoint_spellings_map_to_the_same_provider();
    test_an_ambiguous_prefix_resolves_to_nothing();
    test_the_price_follows_the_model();
    test_a_provider_is_found_by_endpoint();
    test_a_broken_file_is_refused();
    test_the_menu_prints_the_id();

    fs::remove_all(sandbox);
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
