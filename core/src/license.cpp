// license.cpp — verifying a signed entitlement.

#include "winnex/license.hpp"

#include <openssl/evp.h>

#include <cstdint>   // std::uint64_t: explicito, nao herdado de outro header
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <vector>

#include <nlohmann/json.hpp>

namespace fs = std::filesystem;
using nlohmann::json;

namespace winnex {
namespace {

// The key this build trusts. Replaced at release time by the build system; empty
// means no key was compiled in, and licensing is off — which is what makes the
// source build usable without a commercial credential.
#ifndef WINNEX_LICENSE_PUBLIC_KEY
#define WINNEX_LICENSE_PUBLIC_KEY ""
#endif

std::string base64_decode(const std::string& text) {
    static const std::string alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    int value = 0;
    int bits = -8;
    for (char c : text) {
        if (c == '=') break;
        const std::size_t at = alphabet.find(c);
        if (at == std::string::npos) continue;
        value = (value << 6) + static_cast<int>(at);
        bits += 6;
        if (bits >= 0) {
            out += static_cast<char>((value >> bits) & 0xFF);
            bits -= 8;
        }
    }
    return out;
}

std::string hex_to_bytes(const std::string& hex) {
    std::string out;
    if (hex.size() % 2 != 0) return out;
    auto nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
        const int high = nibble(hex[i]);
        const int low = nibble(hex[i + 1]);
        if (high < 0 || low < 0) return "";
        out += static_cast<char>((high << 4) | low);
    }
    return out;
}

bool read_text(const std::string& path, std::string* out) {
    std::ifstream input(path);
    if (!input) return false;
    std::string line;
    while (std::getline(input, line)) {
        // The first non-empty line is the licence. A trailing newline from an
        // editor is not part of the signed bytes.
        if (line.empty()) continue;
        *out = line;
        return true;
    }
    return false;
}

}  // namespace

const char* license_status_name(LicenseStatus status) {
    switch (status) {
        case LicenseStatus::Valid: return "valid";
        case LicenseStatus::Missing: return "missing";
        case LicenseStatus::Malformed: return "malformed";
        case LicenseStatus::BadSignature: return "bad-signature";
        case LicenseStatus::Expired: return "expired";
        case LicenseStatus::WrongTier: return "wrong-tier";
    }
    return "unknown";
}

std::string license_public_key() { return WINNEX_LICENSE_PUBLIC_KEY; }

std::string license_source() {
    if (const char* inline_token = std::getenv("WNNEX_LICENSE"); inline_token && *inline_token) {
        return std::string("env:") + inline_token;
    }
    if (const char* path = std::getenv("WNNEX_LICENSE_FILE"); path && *path) {
        return path;
    }
    const char* home = std::getenv("HOME");
    return (fs::path(home && *home ? home : ".") / ".config" / "winnex-code" / "license").string();
}

LicenseStatus license_verify(const std::string& blob, const std::string& public_key_hex,
                             License* out) {
    // No key compiled in: licensing is disabled for this build.
    if (public_key_hex.empty()) {
        if (out != nullptr) {
            out->subject = "unlicensed-build";
            out->plan = "source";
            out->tier = "engine";
        }
        return LicenseStatus::Valid;
    }
    if (blob.empty()) return LicenseStatus::Missing;

    // `<payload>.<signature>`, both base64. The dot is the only separator, and
    // the signature covers the payload's BYTES — decoding and re-encoding would
    // verify a different document than the one that was signed.
    const std::size_t dot = blob.find('.');
    if (dot == std::string::npos || dot == 0 || dot + 1 >= blob.size()) {
        return LicenseStatus::Malformed;
    }

    const std::string payload = base64_decode(blob.substr(0, dot));
    const std::string signature = base64_decode(blob.substr(dot + 1));
    if (payload.empty() || signature.empty()) return LicenseStatus::Malformed;

    const std::string key = hex_to_bytes(public_key_hex);
    if (key.size() != 32) return LicenseStatus::Malformed;

    EVP_PKEY* public_key = EVP_PKEY_new_raw_public_key(EVP_PKEY_ED25519, nullptr,
                                                       reinterpret_cast<const unsigned char*>(
                                                           key.data()),
                                                       key.size());
    if (public_key == nullptr) return LicenseStatus::Malformed;

    EVP_MD_CTX* context = EVP_MD_CTX_new();
    bool signature_ok = false;
    if (context != nullptr &&
        EVP_DigestVerifyInit(context, nullptr, nullptr, nullptr, public_key) == 1) {
        signature_ok = EVP_DigestVerify(context, reinterpret_cast<const unsigned char*>(
                                                      signature.data()),
                                        signature.size(),
                                        reinterpret_cast<const unsigned char*>(payload.data()),
                                        payload.size()) == 1;
    }
    if (context != nullptr) EVP_MD_CTX_free(context);
    EVP_PKEY_free(public_key);

    // The signature is checked BEFORE the payload is parsed. Parsing first and
    // trusting the fields is how a verifier can be made to act on a document it
    // never authenticated.
    if (!signature_ok) return LicenseStatus::BadSignature;

    const json parsed = json::parse(payload, nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded() || !parsed.is_object()) return LicenseStatus::Malformed;

    License licence;
    licence.subject = parsed.value("sub", "");
    licence.plan = parsed.value("plan", "");
    licence.tier = parsed.value("tier", "engine");
    licence.expires = parsed.value("exp", static_cast<std::int64_t>(0));
    licence.issuer = parsed.value("iss", "winnex.ai");

    if (licence.subject.empty()) return LicenseStatus::Malformed;
    if (licence.tier != "engine") return LicenseStatus::WrongTier;

    const auto now = static_cast<std::int64_t>(std::time(nullptr));
    if (licence.expired(now)) {
        if (out != nullptr) *out = licence;
        return LicenseStatus::Expired;
    }

    if (out != nullptr) *out = licence;
    return LicenseStatus::Valid;
}

LicenseStatus license_check(License* out) {
    const std::string source = license_source();
    std::string blob;
    if (source.rfind("env:", 0) == 0) {
        blob = source.substr(4);
    } else if (!read_text(source, &blob)) {
        // A source build trusts itself; a release build was given a key.
        if (license_public_key().empty()) {
            return license_verify("", "", out);
        }
        return LicenseStatus::Missing;
    }
    return license_verify(blob, license_public_key(), out);
}

std::string license_message(LicenseStatus status, const License& license) {
    switch (status) {
        case LicenseStatus::Valid:
            return "";   // nothing to say
        case LicenseStatus::Missing:
            return "no licence found.\n"
                   "  A plan is required to run this build. Get one at https://winnex.ai\n"
                   "  then:  winnex-code license <token>\n"
                   "  (or set WNNEX_LICENSE for a container)";
        case LicenseStatus::Malformed:
            return "the licence is not the shape this build signs.\n"
                   "  Copy it again from https://winnex.ai — a partial paste looks like this.";
        case LicenseStatus::BadSignature:
            return "the licence was not signed by winnex.ai.\n"
                   "  It may have been edited, or it belongs to another product.";
        case LicenseStatus::Expired: {
            const std::time_t when = static_cast<std::time_t>(license.expires);
            char buffer[64] = {0};
            std::strftime(buffer, sizeof(buffer), "%Y-%m-%d", std::gmtime(&when));
            return std::string("the plan for \"") + license.subject + "\" expired on " + buffer +
                   ".\n  Renew at https://winnex.ai";
        }
        case LicenseStatus::WrongTier:
            return "this licence is for another product.\n"
                   "  The engine tier is what unlocks winnex-code.";
    }
    return "the licence could not be verified.";
}

}  // namespace winnex
