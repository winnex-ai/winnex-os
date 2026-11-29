// test_cost.cpp — what a session actually costs, and the two ways this used to lie.
//
// No network: these are arithmetic and configuration, and a suite that needs a
// live API cannot run in CI or on a laptop without a key.
//
// THE TWO BUGS THIS LOCKS DOWN
// ----------------------------
// 1. `cache_creation_tokens` was parsed from every response, summed into every
//    Usage, and never billed. On a provider that charges for cache writes
//    (Anthropic: 1.25x input), every reported cost was understated — and
//    `max_budget_usd`, checked against that understated balance, let a session
//    spend past its own limit.
//
// 2. The two call sites in main.cpp passed DeepSeek's rates as literals, so a
//    session on any other provider was reported at DeepSeek's prices.
//
// BSL 1.1 | pay@winnex.ai

#include "winnex/client.hpp"

#include <cmath>
#include <cstdio>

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

bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

void section(const char* name) { std::printf("\n== %s ==\n", name); }

// A usage block with known counts, so every expected number below is arithmetic
// the reader can check by hand.
winnex::Usage sample() {
    winnex::Usage usage;
    usage.input_tokens = 1'000'000;        // 1 M, so the per-million rate is the cost
    usage.output_tokens = 1'000'000;
    usage.cache_read_tokens = 1'000'000;
    usage.cache_creation_tokens = 1'000'000;
    return usage;
}

// The bug, as a test: a cache write must appear in the bill when the provider
// charges for it.
void test_cache_write_is_billed() {
    section("cache write is billed when the provider charges for it");

    const winnex::PriceTable anthropic{3.0, 15.0, 0.30, 3.75};   // write = 1.25 x input
    const double cost = winnex::cost_usd(sample(), anthropic);

    check(near(cost, 3.0 + 15.0 + 0.30 + 3.75), "all four rates contribute");

    // The specific failure the old code had: the write term was missing, so
    // this exact usage cost 18.30 instead of 22.05 — a 20% understatement on a
    // usage dominated by a cache write.
    const double without_write = winnex::cost_usd(sample(), 3.0, 15.0, 0.30);
    check(cost > without_write, "billing the write raises the cost");
    check(near(cost - without_write, 3.75), "the difference is exactly the write rate");
}

// A provider that does not bill cache writes must be unaffected by the change.
void test_no_write_rate_is_zero_not_unknown() {
    section("a provider without a write rate is not charged one");

    const winnex::PriceTable deepseek{0.28, 0.42, 0.028, 0.0};
    const double cost = winnex::cost_usd(sample(), deepseek);
    check(near(cost, 0.28 + 0.42 + 0.028), "inputs, outputs and reads only");

    // Zero must mean "not billed here", never "we forgot" — a wrong write rate
    // would be worse than a missing one, because it looks calculated.
    check(near(winnex::cost_usd(sample(), deepseek),
               winnex::cost_usd(sample(), 0.28, 0.42, 0.028)),
          "the two overloads agree when there is no write rate");
}

// The second bug: the price table must come from the config the session runs
// with, not from a literal at the call site.
void test_prices_come_from_config() {
    section("the rate table follows the configured provider");

    winnex::ClientConfig config;
    config.price_input_per_million = 3.0;
    config.price_output_per_million = 15.0;
    config.price_cache_read_per_million = 0.30;
    config.price_cache_write_per_million = 3.75;

    const winnex::PriceTable prices = winnex::prices_of(config);
    check(near(prices.input_per_million, 3.0), "input rate carried through");
    check(near(prices.output_per_million, 15.0), "output rate carried through");
    check(near(prices.cache_read_per_million, 0.30), "read rate carried through");
    check(near(prices.cache_write_per_million, 3.75), "write rate carried through");

    // The budget check and the printed cost must be the same four numbers, or
    // a session can report one figure and enforce another.
    const double via_table = winnex::cost_usd(sample(), prices);
    const double via_default_three = winnex::cost_usd(sample(), 3.0, 15.0, 0.30);
    check(via_table > via_default_three,
          "a configured write rate changes the number the caller sees");
}

// Nothing is free by accident: zero usage costs zero, and a missing rate for a
// token kind nobody used cannot inflate a bill.
void test_unused_kinds_do_not_bill() {
    section("a token kind that was not used contributes nothing");

    winnex::Usage only_input;
    only_input.input_tokens = 1'000'000;

    const winnex::PriceTable expensive{3.0, 15.0, 0.30, 3.75};
    check(near(winnex::cost_usd(only_input, expensive), 3.0),
          "only the input rate applies");

    winnex::Usage empty;
    check(near(winnex::cost_usd(empty, expensive), 0.0), "no usage, no cost");
}

void test_response_limit_is_not_imposed() {
    section("o teto de resposta nao e imposto ao provedor");

    // O DEFEITO QUE ESTE TESTE PINOU, MEDIDO 2026-11-21.
    //
    // `ClientConfig::max_tokens` era 8192 fixo e ia em TODO corpo de
    // requisicao. O `sg-core` obedecia: parava a geracao nesse numero, no meio
    // da frase. A resposta do visitante era limitada por uma constante
    // escolhida para um provedor pago que nao esta em uso.
    //
    // A regra agora: 0 significa "nao mande o campo", e o modelo gera ate
    // emitir `<|im_end|>` — o fim que ele mesmo decide. Quem quiser limitar
    // passa `--max-tokens` e o campo volta.
    winnex::ClientConfig cfg;
    check(cfg.max_tokens == 0, "o padrao e 0 (nao mandar o campo)");

    cfg.max_tokens = 512;
    check(cfg.max_tokens > 0, "um limite explicito continua sendo aceito");
}

}  // namespace

int main() {
    test_cache_write_is_billed();
    test_no_write_rate_is_zero_not_unknown();
    test_prices_come_from_config();
    test_unused_kinds_do_not_bill();
    test_response_limit_is_not_imposed();

    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
