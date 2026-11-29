// credentials.cpp — the file behind `winnex-code key`.

#include "winnex/credentials.hpp"

#include <sys/stat.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

namespace fs = std::filesystem;

namespace winnex {
namespace {

std::string trim(const std::string& text) {
    const std::size_t first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    const std::size_t last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

// Masks a key for display. Shows enough to tell two keys apart and not enough
// to use one: the last four characters are the part a user recognises.
std::string mask(const std::string& key) {
    if (key.empty()) return "(not set)";
    if (key.size() <= 8) return std::string(key.size(), '*');
    return key.substr(0, 4) + std::string(key.size() - 8, '*') + key.substr(key.size() - 4);
}

}  // namespace

std::string credentials_path() {
    if (const char* override = std::getenv("WNNEX_CONFIG"); override && *override) {
        return override;
    }
    if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg && *xdg) {
        return (fs::path(xdg) / "winnex-code" / "credentials").string();
    }
    const char* home = std::getenv("HOME");
    return (fs::path(home && *home ? home : ".") / ".config" / "winnex-code" / "credentials")
        .string();
}

const char* default_base_url() {
    // An Anthropic-compatible endpoint. Not a vendor claim: the field says
    // where the protocol lives, and `winnex-code endpoint` changes it.
    return "https://api.anthropic.com";
}

const char* default_model() {
    // Empty: the endpoint decides. A hard-coded model name would be wrong at
    // whichever provider the user actually points at, and the error would name
    // a model they never asked for.
    return "";
}

bool credentials_load(const std::string& path, Credentials* out, std::string* error) {
    out->api_key.clear();
    out->base_url.clear();
    out->model.clear();

    std::error_code ec;
    if (!fs::exists(path, ec)) return true;   // first run: nothing to read

    std::ifstream input(path);
    if (!input) {
        if (error) *error = "cannot read " + path;
        return false;
    }

    std::string line;
    while (std::getline(input, line)) {
        const std::string trimmed = trim(line);
        if (trimmed.empty() || trimmed[0] == '#') continue;
        const std::size_t equals = trimmed.find('=');
        if (equals == std::string::npos) continue;

        const std::string key = trim(trimmed.substr(0, equals));
        const std::string value = trim(trimmed.substr(equals + 1));
        if (key == "api_key") out->api_key = value;
        else if (key == "base_url") out->base_url = value;
        else if (key == "model") out->model = value;
    }
    return true;
}

bool credentials_set(const std::string& path, const std::string& field,
                     const std::string& value, std::string* error) {
    Credentials current;
    if (!credentials_load(path, &current, error)) return false;

    if (field == "api_key") current.api_key = value;
    else if (field == "base_url") current.base_url = value;
    else if (field == "model") current.model = value;
    else {
        if (error) *error = "unknown field: " + field;
        return false;
    }

    std::error_code ec;
    const fs::path file(path);
    if (!file.parent_path().empty()) {
        fs::create_directories(file.parent_path(), ec);
        if (ec) {
            if (error) *error = "cannot create " + file.parent_path().string();
            return false;
        }
    }

    // Written through a sibling and renamed, so a crash mid-write does not
    // leave a half-written credential file that the next run reads as a key.
    const std::string temporary = path + ".tmp";
    {
        std::ofstream output(temporary, std::ios::trunc);
        if (!output) {
            if (error) *error = "cannot write " + temporary;
            return false;
        }
        output << "# winnex-code credentials\n"
               << "# Plain text. Mode 0600. Delete with: winnex-code key --clear\n";
        if (!current.api_key.empty()) output << "api_key=" << current.api_key << '\n';
        if (!current.base_url.empty()) output << "base_url=" << current.base_url << '\n';
        if (!current.model.empty()) output << "model=" << current.model << '\n';
        if (!output) {
            if (error) *error = "write failed for " + temporary;
            return false;
        }
    }

    // 0600 BEFORE the contents are trusted: the file exists with the key in it
    // from the moment of the rename, and a window where it is world-readable is
    // a window where it is already leaked.
    ::chmod(temporary.c_str(), S_IRUSR | S_IWUSR);
    fs::rename(temporary, path, ec);
    if (ec) {
        if (error) *error = "cannot rename into place: " + ec.message();
        return false;
    }
    ::chmod(path.c_str(), S_IRUSR | S_IWUSR);
    return true;
}

bool credentials_clear(const std::string& path, std::string* error) {
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        if (error) *error = "no credentials at " + path;
        return false;
    }
    fs::remove(path, ec);
    if (ec) {
        if (error) *error = "cannot remove " + path + ": " + ec.message();
        return false;
    }
    return true;
}

std::string render_credentials(const Credentials& credentials, const std::string& path) {
    std::string out;
    out += "  file      : " + path + '\n';
    // The key is masked here and nowhere else in the program is it printed.
    out += "  api key   : " + mask(credentials.api_key) + '\n';
    out += "  endpoint  : " +
           (credentials.base_url.empty() ? std::string("(default) ") + default_base_url()
                                         : credentials.base_url) +
           '\n';
    out += "  model     : " +
           (credentials.model.empty() ? std::string("(whatever the endpoint defaults to)")
                                      : credentials.model) +
           '\n';
    return out;
}

}  // namespace winnex
