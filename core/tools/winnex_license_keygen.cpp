// winnex_license_keygen — generating and signing entitlements.
//
// THIS TOOL IS NEVER SHIPPED. It holds the private key; the engine holds the
// public half. Keeping them apart is the whole security property: a customer who
// reads the binary learns nothing that lets them mint an entitlement.
//
//   winnex_license_keygen keygen > private.key          # once, kept offline
//   winnex_license_keygen pubkey private.key            # paste into the build
//   winnex_license_keygen sign private.key --sub acme --plan pro --days 30
//
// BSL 1.1 | pay@winnex.ai
#include <openssl/evp.h>
#include <openssl/rand.h>

#include <cctype>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace {

std::string base64_encode(const std::string& bytes) {
    static const char* alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    int value = 0;
    int bits = -6;
    for (unsigned char c : bytes) {
        value = (value << 8) + c;
        bits += 8;
        while (bits >= 0) {
            out += alphabet[(value >> bits) & 0x3F];
            bits -= 6;
        }
    }
    if (bits > -6) out += alphabet[((value << 8) >> (bits + 8)) & 0x3F];
    while (out.size() % 4 != 0) out += '=';
    return out;
}

std::string bytes_to_hex(const unsigned char* data, std::size_t size) {
    static const char* hex = "0123456789abcdef";
    std::string out;
    out.reserve(size * 2);
    for (std::size_t i = 0; i < size; ++i) {
        out += hex[data[i] >> 4];
        out += hex[data[i] & 0x0F];
    }
    return out;
}

bool hex_to_bytes(const std::string& hex, std::vector<unsigned char>* out) {
    out->clear();
    if (hex.size() % 2 != 0) return false;
    auto nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
        const int high = nibble(hex[i]);
        const int low = nibble(hex[i + 1]);
        if (high < 0 || low < 0) return false;
        out->push_back(static_cast<unsigned char>((high << 4) | low));
    }
    return true;
}

EVP_PKEY* load_private(const std::string& path) {
    std::ifstream input(path);
    if (!input) return nullptr;
    std::stringstream buffer;
    buffer << input.rdbuf();
    // The file this tool writes ends with a newline, and an editor may add
    // more. Trimmed before decoding, because a 65-character string is not a key.
    std::string text = buffer.str();
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) text.pop_back();
    std::size_t first = 0;
    while (first < text.size() && std::isspace(static_cast<unsigned char>(text[first]))) ++first;
    text = text.substr(first);

    std::vector<unsigned char> raw;
    if (!hex_to_bytes(text, &raw)) return nullptr;
    if (raw.size() != 32) return nullptr;
    return EVP_PKEY_new_raw_private_key(EVP_PKEY_ED25519, nullptr, raw.data(), raw.size());
}

void usage() {
    std::cout <<
        "usage:\n"
        "  winnex_license_keygen keygen                      a new private key, hex, on stdout\n"
        "  winnex_license_keygen pubkey <private.key>        the public key to compile in\n"
        "  winnex_license_keygen sign <private.key> --sub <who> [opções]\n"
        "\n"
        "sign options:\n"
        "  --sub <id>      the customer; required\n"
        "  --plan <name>   pro, team (default: pro)\n"
        "  --days <n>      how long the entitlement lasts (default: 30)\n"
        "  --tier <name>   which product (default: engine)\n"
        "  --iss <name>    the issuer (default: winnex.ai)\n"
        "\n"
        "The signed token is one line: <payload>.<signature>, both base64.\n"
        "Give it to the customer; they run: winnex-code license <token>\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 2; }
    const std::string command = argv[1];

    if (command == "keygen") {
        EVP_PKEY_CTX* context = EVP_PKEY_CTX_new_id(EVP_PKEY_ED25519, nullptr);
        EVP_PKEY* key = nullptr;
        if (context == nullptr || EVP_PKEY_keygen_init(context) <= 0 ||
            EVP_PKEY_keygen(context, &key) <= 0) {
            std::cerr << "error: cannot generate a key\n";
            return 1;
        }
        unsigned char raw[32];
        std::size_t length = sizeof(raw);
        EVP_PKEY_get_raw_private_key(key, raw, &length);
        std::cout << bytes_to_hex(raw, length) << "\n";
        EVP_PKEY_free(key);
        EVP_PKEY_CTX_free(context);
        return 0;
    }

    if (command == "pubkey") {
        if (argc < 3) { usage(); return 2; }
        EVP_PKEY* key = load_private(argv[2]);
        if (key == nullptr) { std::cerr << "error: cannot read the private key\n"; return 1; }
        unsigned char raw[32];
        std::size_t length = sizeof(raw);
        EVP_PKEY_get_raw_public_key(key, raw, &length);
        std::cout << bytes_to_hex(raw, length) << "\n";
        EVP_PKEY_free(key);
        return 0;
    }

    if (command == "sign") {
        if (argc < 4) { usage(); return 2; }
        EVP_PKEY* key = load_private(argv[2]);
        if (key == nullptr) { std::cerr << "error: cannot read the private key\n"; return 1; }

        std::string subject;
        std::string plan = "pro";
        std::string tier = "engine";
        std::string issuer = "winnex.ai";
        long days = 30;

        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            auto next = [&](const char* what) -> std::string {
                if (i + 1 >= argc) {
                    std::cerr << "error: " << flag << " needs a value\n";
                    std::exit(2);
                }
                (void)what;
                return argv[++i];
            };
            if (flag == "--sub") subject = next("subject");
            else if (flag == "--plan") plan = next("plan");
            else if (flag == "--days") days = std::atol(next("days").c_str());
            else if (flag == "--tier") tier = next("tier");
            else if (flag == "--iss") issuer = next("issuer");
        }

        if (subject.empty()) {
            std::cerr << "error: --sub is required; an entitlement with no customer is not one\n";
            return 2;
        }

        nlohmann::json payload = {{"sub", subject},
                                  {"plan", plan},
                                  {"tier", tier},
                                  {"iss", issuer},
                                  {"exp", static_cast<long long>(std::time(nullptr)) + days * 86400}};
        const std::string body = payload.dump();

        EVP_MD_CTX* context = EVP_MD_CTX_new();
        unsigned char signature[64];
        std::size_t signature_length = sizeof(signature);
        if (context == nullptr ||
            EVP_DigestSignInit(context, nullptr, nullptr, nullptr, key) != 1 ||
            EVP_DigestSign(context, signature, &signature_length,
                           reinterpret_cast<const unsigned char*>(body.data()), body.size()) != 1) {
            std::cerr << "error: signing failed\n";
            return 1;
        }
        EVP_MD_CTX_free(context);
        EVP_PKEY_free(key);

        // One line, two base64 halves. The signature covers the payload's exact
        // bytes, which is why the payload is not re-serialised after signing.
        std::cout << base64_encode(body) << "."
                  << base64_encode(std::string(reinterpret_cast<char*>(signature),
                                               signature_length))
                  << "\n";
        return 0;
    }

    usage();
    return 2;
}
