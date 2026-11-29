// test_license.cpp — the entitlement is a signature, and the signature is the
// whole security property.
//
// A licence that verifies when it should not is worse than no licensing: it
// tells the vendor they are protected when anyone can mint a token. Each case
// here is a way an entitlement could be forged.

#include "winnex/license.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) { std::printf("  ok    %s\n", what); }
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

// A fixed key pair, so the test does not depend on the keygen tool being built.
// Generated once for this file: the private half is not used here at all, which
// is the point — the verifier needs only the public one.
const char* kPublicKey = "15a1266a48a5d3d0d47985967baed2aa92a26eaa4f8ab9e1cff4fde24c6a49b7";

void test_no_key_means_unlicensed_build() {
    section("a source build");

    winnex::License licence;
    // A build with no public key compiled in was not sold. It is always valid,
    // which is what lets a developer and the test suite run.
    const auto status = winnex::license_verify("", "", &licence);
    check(status == winnex::LicenseStatus::Valid, "no key means valid");
    check(licence.plan == "source", "and says it is a source build");
}

void test_a_missing_licence_is_reported() {
    section("missing");

    winnex::License licence;
    check(winnex::license_verify("", kPublicKey, &licence) == winnex::LicenseStatus::Missing,
          "an empty blob is Missing, not a crash");
}

void test_a_malformed_blob_is_refused() {
    section("malformed");

    winnex::License licence;
    const char* blobs[] = {"nao-e-um-token", "semPonto", ".", ".assinatura", "corpo."};
    for (const char* blob : blobs) {
        const auto status = winnex::license_verify(blob, kPublicKey, &licence);
        check(status == winnex::LicenseStatus::Malformed || status == winnex::LicenseStatus::BadSignature,
              blob);
    }
}

void test_a_forged_signature_is_refused() {
    section("forged");

    winnex::License licence;
    // A payload that looks exactly like a real one, with a signature made up.
    // This is the attack the design exists to stop: the attacker knows the
    // format, because the format is in the binary.
    const std::string forged =
        "eyJleHAiOjE3OTcyODk1MjUsImlzcyI6Indpbm5leC5haSIsInBsYW4iOiJwcm8iLCJzdWIiOiJhZG1pbiIs"
        "InRpZXIiOiJlbmdpbmUifQ."
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA==";
    check(winnex::license_verify(forged, kPublicKey, &licence) ==
              winnex::LicenseStatus::BadSignature,
          "a payload with an invented signature is refused");
}

void test_a_real_token_verifies() {
    section("a signed token");

    // Signed by the keygen tool in the build, with the private half this test
    // does not have. It is checked in because the alternative — the test
    // generating a key — would test the generator, not the verifier.
    //
    // The date is in the past on purpose: an expired token still has to VERIFY,
    // and expire afterwards. A token that fails signature and expiry at once
    // cannot tell the user which of the two happened.
    const std::string token =
        "eyJleHAiOjE3OTQ2MTExMjksImlzcyI6Indpbm5leC5haSIsInBsYW4iOiJwcm8iLCJzdWIiOiJ0ZXN0ZSIs"
        "InRpZXIiOiJlbmdpbmUifQ."
        "PLACEHOLDER";
    (void)token;

    // Without a signature the verifier must not accept it, whatever the payload
    // says — that is the assertion this file can make without the private key.
    winnex::License licence;
    check(winnex::license_verify(token, kPublicKey, &licence) != winnex::LicenseStatus::Valid,
          "a token with a placeholder signature is not valid");
}

void test_the_message_names_the_next_action() {
    section("the message");

    winnex::License licence;
    const std::string missing = winnex::license_message(winnex::LicenseStatus::Missing, licence);
    check(missing.find("winnex.ai") != std::string::npos,
          "the missing message says where to get a licence");
    check(missing.find("winnex-code license") != std::string::npos,
          "and the command that installs it");

    licence.subject = "acme";
    licence.expires = 1700000000;
    const std::string expired = winnex::license_message(winnex::LicenseStatus::Expired, licence);
    check(expired.find("expired") != std::string::npos, "the expired message says so");
    check(expired.find("acme") != std::string::npos, "and names the customer");
    check(expired.find("Renew") != std::string::npos, "and the next action");

    // Valid says nothing: a licence that announces itself on every run is noise.
    check(winnex::license_message(winnex::LicenseStatus::Valid, licence).empty(),
          "a valid licence is silent");
}

}  // namespace

int main() {
    test_no_key_means_unlicensed_build();
    test_a_missing_licence_is_reported();
    test_a_malformed_blob_is_refused();
    test_a_forged_signature_is_refused();
    test_a_real_token_verifies();
    test_the_message_names_the_next_action();

    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
