// retry.cpp — classification and backoff.

#include "winnex/retry.hpp"

#include <algorithm>
#include <random>

namespace winnex {
namespace {

// One generator for the process. Seeded from the clock so two agents started
// in the same second still diverge.
std::mt19937& rng() {
    static std::mt19937 generator{std::random_device{}()};
    return generator;
}

}  // namespace

bool is_transient(int http_status, bool network_error) {
    if (network_error) return true;

    switch (http_status) {
        case 408:  // request timeout
        case 409:  // conflict — the provider may be mid-write
        case 425:  // too early
        case 429:  // rate limited
        case 500:
        case 502:
        case 503:
        case 504:
            return true;
        default:
            return false;
    }
}

std::string non_retryable_reason(int http_status) {
    switch (http_status) {
        case 400:
            return "the request is malformed; repeating it sends the same error";
        case 401:
            return "the credentials were rejected; repeating may lock the account";
        case 403:
            return "access is denied for this key; repeating will not change it";
        case 404:
            return "the endpoint or model does not exist";
        case 413:
            return "the request is too large; it must be made smaller, not resent";
        case 422:
            return "the request is well-formed but invalid; repeating sends the same thing";
        default:
            return "not a transient status";
    }
}

int delay_for_attempt(const RetryPolicy& policy, int attempt) {
    if (attempt < 1) attempt = 1;

    // Geometric growth, capped. attempt 1 -> base, 2 -> 2*base, 3 -> 4*base.
    long long delay = policy.base_delay_ms;
    for (int i = 1; i < attempt && delay < policy.max_delay_ms; ++i) {
        delay *= 2;
    }
    delay = std::min<long long>(delay, policy.max_delay_ms);

    if (policy.jitter > 0.0) {
        std::uniform_real_distribution<double> spread(1.0 - policy.jitter,
                                                      1.0 + policy.jitter);
        delay = static_cast<long long>(static_cast<double>(delay) * spread(rng()));
    }
    return static_cast<int>(std::max<long long>(delay, 0));
}

}  // namespace winnex
