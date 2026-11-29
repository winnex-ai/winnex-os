// test_credentials.cpp — the key is stored, masked, and never leaked.

#include "winnex/credentials.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/stat.h>

namespace fs = std::filesystem;

namespace {

int failures = 0;
fs::path sandbox;

void check(bool condition, const char* what) {
    if (condition) { std::printf("  ok    %s\n", what); }
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

void test_round_trip() {
    section("store and read");

    const std::string path = (sandbox / "creds").string();
    winnex::Credentials loaded;
    std::string error;

    // A missing file is an empty result, not an error: the first run has none.
    check(winnex::credentials_load(path, &loaded, &error), "a missing file loads as empty");
    check(loaded.empty(), "and nothing is set");

    check(winnex::credentials_set(path, "api_key", "sk-test-1234567890", &error), "the key is set");
    check(winnex::credentials_set(path, "base_url", "https://example.test/anthropic", &error),
          "the endpoint is set");
    check(winnex::credentials_set(path, "model", "some-model", &error), "the model is set");

    check(winnex::credentials_load(path, &loaded, &error), "and reads back");
    check(loaded.api_key == "sk-test-1234567890", "the key survives");
    check(loaded.base_url == "https://example.test/anthropic", "the endpoint survives");
    check(loaded.model == "some-model", "the model survives");

    // Setting one field must not erase the others.
    check(winnex::credentials_set(path, "model", "other-model", &error), "the model is replaced");
    winnex::credentials_load(path, &loaded, &error);
    check(loaded.api_key == "sk-test-1234567890", "the key is untouched by that write");
    check(loaded.model == "other-model", "and the model changed");
}

void test_the_file_is_private() {
    section("the file is 0600");

    const std::string path = (sandbox / "private").string();
    std::string error;
    winnex::credentials_set(path, "api_key", "sk-secret", &error);

    struct stat info{};
    check(::stat(path.c_str(), &info) == 0, "the file exists");
    check((info.st_mode & 0777) == 0600,
          "only the owner can read it — a key readable by other users leaks "
          "without anyone doing anything wrong");
}

void test_the_key_is_never_printed() {
    section("the report masks the key");

    winnex::Credentials credentials;
    credentials.api_key = "sk-abcdefghijklmnopqrstuvwxyz";
    credentials.base_url = "https://example.test";
    const std::string report = winnex::render_credentials(credentials, "/tmp/x");

    check(report.find("abcdefghijklmnop") == std::string::npos,
          "the middle of the key does not appear");
    check(report.find("sk-abcdefghijklmnopqrstuvwxyz") == std::string::npos,
          "the whole key does not appear");
    check(report.find("wxyz") != std::string::npos,
          "the last four characters do, so a user can tell two keys apart");
    check(report.find("https://example.test") != std::string::npos,
          "the endpoint is shown in full — it is not a secret");
}

void test_clear() {
    section("clear");

    const std::string path = (sandbox / "to-clear").string();
    std::string error;
    check(!winnex::credentials_clear(path, &error), "clearing a file that does not exist fails");
    winnex::credentials_set(path, "api_key", "sk-x", &error);
    check(winnex::credentials_clear(path, &error), "clearing a stored file succeeds");
    check(!fs::exists(path), "and the file is gone");
}

void test_no_vendor_is_assumed() {
    section("no vendor is assumed");

    // The default endpoint is a protocol location, and the default model is
    // empty: this build cannot know what a given endpoint offers, and naming
    // one would be wrong the first time a user points elsewhere.
    check(std::string(winnex::default_model()).empty(),
          "the default model is empty, not a vendor's model name");
    const std::string endpoint = winnex::default_base_url();
    check(!endpoint.empty(), "the default endpoint is set");
    check(endpoint.find("anthropic") != std::string::npos,
          "and it is an endpoint, not a vendor-specific path");
}

}  // namespace

int main() {
    sandbox = fs::temp_directory_path() / ("winnex_creds_" + std::to_string(::getpid()));
    fs::remove_all(sandbox);
    fs::create_directories(sandbox);

    test_round_trip();
    test_the_file_is_private();
    test_the_key_is_never_printed();
    test_clear();
    test_no_vendor_is_assumed();

    fs::remove_all(sandbox);
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
