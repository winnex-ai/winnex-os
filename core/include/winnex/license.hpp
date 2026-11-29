// license.hpp — a signed licence, verified without a network call.
//
// THE SHAPE OF THE PROBLEM
// ------------------------
// The product is sold as a monthly plan. The engine has to know, offline,
// whether this machine is entitled to run — a check that calls winnex.ai on
// every task would stop working when the network does, and would leak which
// tasks a customer runs to whoever watches the connection.
//
// So the entitlement is a SIGNED DOCUMENT, not a remote answer:
//
//   {"sub":"customer-42","plan":"pro","exp":1790000000,"tier":"engine"}
//   + signature by the private key that never leaves winnex.ai
//
// The binary carries only the PUBLIC key. It can verify a licence and cannot
// mint one. That is the whole security property: a customer who reads the binary
// learns nothing that lets them write their own entitlement.
//
// WHAT THIS DOES NOT DO
// ---------------------
// It does not stop a determined person from patching the binary. Nothing that
// runs on someone else's machine can. It stops the ordinary case — a licence
// shared between machines, an expired plan still being used, a key pasted from
// somewhere else — and it does so without a phone-home.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_LICENSE_HPP
#define WINNEX_LICENSE_HPP

#include <cstdint>
#include <string>

namespace winnex {

// A verified entitlement.
struct License {
    std::string subject;    // the customer
    std::string plan;       // "pro", "team"
    std::string tier;       // which product this key unlocks
    std::int64_t expires = 0;   // unix seconds; 0 means no expiry
    std::string issuer;     // who signed it

    bool expired(std::int64_t now) const { return expires != 0 && now >= expires; }
};

// What the verification concluded.
enum class LicenseStatus {
    Valid,
    Missing,     // no licence file and none in the environment
    Malformed,   // not the shape this program signs
    BadSignature,// signed by a key that is not ours
    Expired,
    WrongTier,
};

const char* license_status_name(LicenseStatus status);

// Where the licence is read from: $WNNEX_LICENSE (the token itself, for a
// container), else $WNNEX_LICENSE_FILE, else ~/.config/winnex-code/license.
std::string license_source();

// Verifies a licence blob.
//
// The blob is `<base64 of the payload>.<base64 of the signature>`, one line.
// Base64 and a dot rather than JSON with an embedded signature: the signature
// must cover EXACTLY the bytes that were signed, and re-serialising JSON to
// recompute them is how a verifier ends up accepting a document it did not
// verify.
LicenseStatus license_verify(const std::string& blob, const std::string& public_key_hex,
                             License* out);

// Verifies whatever `license_source()` points at.
LicenseStatus license_check(License* out);

// The public key this build trusts, hex. Empty means the build has none, and
// licensing is disabled — which is what allows the source build and the tests to
// work without a commercial key.
std::string license_public_key();

// The message a user sees for a status. Contains the next action, not just the
// failure: an expired plan and a missing file are the same sentence to a
// program and different sentences to a person.
std::string license_message(LicenseStatus status, const License& license);

}  // namespace winnex

#endif  // WINNEX_LICENSE_HPP
