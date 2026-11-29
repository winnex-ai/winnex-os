// test_retry.cpp — which failures are worth repeating.

#include "winnex/retry.hpp"

#include <cstdio>
#include <set>

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) std::printf("  ok    %s\n", what);
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

void test_transient_classification() {
    section("transient classification");

    // Repeating these can succeed.
    for (int status : {408, 409, 425, 429, 500, 502, 503, 504}) {
        check(winnex::is_transient(status, false),
              ("retry on HTTP " + std::to_string(status)).c_str());
    }

    // Repeating these sends the same wrong thing again.
    for (int status : {400, 401, 403, 404, 413, 422}) {
        check(!winnex::is_transient(status, false),
              ("no retry on HTTP " + std::to_string(status)).c_str());
    }

    check(winnex::is_transient(0, true), "network errors are retried");
}

void test_401_is_never_retried() {
    section("401");

    // The expensive mistake: a rejected key retried three times burns the
    // budget, and repeated failures can lock the credential.
    check(!winnex::is_transient(401, false), "401 is not retried");
    const std::string reason = winnex::non_retryable_reason(401);
    check(reason.find("lock") != std::string::npos, "the reason mentions locking");
}

void test_backoff_grows_and_caps() {
    section("backoff");

    winnex::RetryPolicy policy;
    policy.base_delay_ms = 100;
    policy.max_delay_ms = 1000;
    policy.jitter = 0.0;   // deterministic for the test

    check(winnex::delay_for_attempt(policy, 1) == 100, "attempt 1 is the base");
    check(winnex::delay_for_attempt(policy, 2) == 200, "attempt 2 doubles");
    check(winnex::delay_for_attempt(policy, 3) == 400, "attempt 3 doubles again");
    check(winnex::delay_for_attempt(policy, 9) == 1000, "the cap holds");

    check(winnex::delay_for_attempt(policy, 0) == 100, "attempt 0 is treated as 1");
    check(winnex::delay_for_attempt(policy, -5) == 100, "negative attempt is treated as 1");
}

void test_jitter_spreads_the_delay() {
    section("jitter");

    winnex::RetryPolicy policy;
    policy.base_delay_ms = 1000;
    policy.max_delay_ms = 60'000;
    policy.jitter = 0.25;

    // Twenty samples must not all be identical: without jitter, agents that
    // fail together retry together and rebuild the same spike.
    std::set<int> seen;
    for (int i = 0; i < 20; ++i) seen.insert(winnex::delay_for_attempt(policy, 2));

    check(seen.size() > 1, "delays vary between calls");
    check(*seen.begin() >= 1500, "the low end is respected (2000 * 0.75)");
    check(*seen.rbegin() <= 2500, "the high end is respected (2000 * 1.25)");
}

void test_every_reason_is_written() {
    section("reasons");

    for (int status : {400, 401, 403, 404, 413, 422}) {
        const std::string reason = winnex::non_retryable_reason(status);
        check(!reason.empty() && reason != "not a transient status",
              ("reason written for " + std::to_string(status)).c_str());
    }
}

}  // namespace

int main() {
    test_transient_classification();
    test_401_is_never_retried();
    test_backoff_grows_and_caps();
    test_jitter_spreads_the_delay();
    test_every_reason_is_written();

    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
