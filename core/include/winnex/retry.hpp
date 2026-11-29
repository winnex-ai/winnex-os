// retry.hpp — when to try again, and when trying again is wrong.
//
// An agent that dies on the first 429 loses the whole task. An agent that
// retries a 401 burns the budget three times and still fails. The distinction
// has to be made on the status code, not on "did it throw".
//
// WHAT IS RETRIED
//   network errors, 408, 409, 429, 500, 502, 503, 504
//   These are transient by definition: the same request may succeed.
//
// WHAT IS NOT
//   400, 401, 403, 404, 422
//   These describe the request or the credentials. Retrying sends the same
//   wrong thing again, and for a 401 it can lock an account.
//
// The delay grows geometrically with jitter. Jitter matters when several
// agents start together: without it they retry in lockstep and rebuild the
// same spike that caused the first 429.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_RETRY_HPP
#define WINNEX_RETRY_HPP

#include <chrono>
#include <string>

namespace winnex {

struct RetryPolicy {
    int max_attempts = 4;              // first try plus three retries
    int base_delay_ms = 500;
    int max_delay_ms = 30'000;
    //: Fraction of the delay randomised, 0.0-1.0. 0.25 means the wait is
    //: between 75% and 125% of the computed value.
    double jitter = 0.25;
};

// True when a failure of this kind may succeed if repeated.
bool is_transient(int http_status, bool network_error);

// Delay before attempt `attempt` (1-based: the delay *after* attempt 1 is
// computed with attempt=1). Grows as base * 2^(attempt-1), capped, with
// jitter applied.
int delay_for_attempt(const RetryPolicy& policy, int attempt);

// Human-readable reason a status is not retried, for the error message.
std::string non_retryable_reason(int http_status);

}  // namespace winnex

#endif  // WINNEX_RETRY_HPP
