// session.cpp — line-delimited JSON session files.

#include "winnex/session.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace fs = std::filesystem;

namespace winnex {
namespace {

// A session id becomes a filename, so it must not be able to leave the
// directory. Replacing every character outside a safe set already removes the
// path separator, which is what makes traversal impossible; the extra rule
// below keeps the result from *looking* like a traversal (".._.._etc_passwd"),
// because a file with that name invites a future bug.
//
// THE SUFFIX IS NOT DECORATION
// ----------------------------
// Replacing every unsafe character with '_' is not injective: measured on
// this machine, "projeto/alpha", "projeto:alpha", "projeto alpha" and
// "projeto_alpha" all became "projeto_alpha.jsonl", so four distinct tasks
// silently shared — and overwrote — one conversation. Appending a short hash
// of the ORIGINAL id keeps the name readable and makes the mapping
// one-to-one, which is what a caller passing an arbitrary task name expects.
std::string id_digest(const std::string& id) {
    // FNV-1a, the same function the checkpoint store uses for filenames. Not a
    // security boundary — the sanitiser is what stops traversal — only a way
    // to keep distinct ids distinct.
    std::uint64_t hash = 1469598103934665603ull;
    for (unsigned char c : id) {
        hash ^= c;
        hash *= 1099511628211ull;
    }
    char buffer[17];
    std::snprintf(buffer, sizeof(buffer), "%016llx", static_cast<unsigned long long>(hash));
    return std::string(buffer, 8);   // 32 bits is far beyond what collisions
                                     // between session ids of one user need
}

std::string sanitise(const std::string& id) {
    std::string safe;
    safe.reserve(id.size());
    for (char c : id) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        safe += ok ? c : '_';
    }
    // Any dot that is not part of a normal name (a.b) is a smell: it makes a
    // hidden file, or it reads as traversal even when the separator has
    // already been removed. Collapse every run of dots to one underscore, then
    // strip leading underscores added by that step.
    std::string cleaned;
    cleaned.reserve(safe.size());
    for (std::size_t i = 0; i < safe.size(); ++i) {
        if (safe[i] == '.' && i + 1 < safe.size() && safe[i + 1] == '.') {
            cleaned += '_';
            while (i + 1 < safe.size() && safe[i + 1] == '.') ++i;
            continue;
        }
        cleaned += safe[i];
    }
    safe = cleaned;
    while (!safe.empty() && (safe.front() == '.' || safe.front() == '_')) safe.erase(safe.begin());
    if (safe.empty()) safe = "session";
    return safe;
}

fs::path home_dir() {
    if (const char* override = std::getenv("WNNEX_SESSION_DIR"); override && *override) {
        return fs::path(override);
    }
    const char* home = std::getenv("HOME");
    return fs::path(home ? home : ".") / ".winnex-agent" / "sessions";
}

}  // namespace

std::string default_session_dir() { return home_dir().string(); }

std::string session_path(const std::string& id) {
    return (home_dir() / (sanitise(id) + "-" + id_digest(id) + ".jsonl")).string();
}

SessionState load_session(const std::string& id) {
    SessionState state;
    const std::string path = session_path(id);

    std::error_code ec;
    if (!fs::exists(path, ec)) return state;

    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot read session " + path);

    std::string line;
    int line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        if (line.empty()) continue;

        json record;
        try {
            record = json::parse(line);
        } catch (const std::exception&) {
            // A truncated final line is the expected damage from a killed
            // process; a broken line anywhere else means the file is not a
            // session and continuing would silently lose history.
            std::string rest;
            if (std::getline(input, rest)) {
                throw std::runtime_error("session " + path + " is corrupt at line " +
                                         std::to_string(line_number));
            }
            break;
        }

        if (record.contains("message")) {
            state.messages.push_back(Message::from_json(record["message"]));
        } else if (record.contains("usage")) {
            const auto& usage = record["usage"];
            state.input_tokens += usage.value("input", 0LL);
            state.output_tokens += usage.value("output", 0LL);
            state.cache_read_tokens += usage.value("cache_read", 0LL);
            state.cache_creation_tokens += usage.value("cache_creation", 0LL);
        }
    }
    return state;
}

void save_session(const std::string& id, const SessionState& state) {
    const fs::path path = session_path(id);
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    if (ec) throw std::runtime_error("cannot create " + path.parent_path().string() + ": " + ec.message());

    // Written to a sibling then renamed: a crash mid-write leaves the previous
    // session intact rather than a truncated one.
    const fs::path temporary = path.string() + ".tmp";
    {
        std::ofstream output(temporary, std::ios::trunc);
        if (!output) throw std::runtime_error("cannot write " + temporary.string());

        for (const auto& message : state.messages) {
            output << json{{"message", message.to_json()}}.dump() << '\n';
        }
        output << json{{"usage",
                        {{"input", state.input_tokens},
                         {"output", state.output_tokens},
                         {"cache_read", state.cache_read_tokens},
                         {"cache_creation", state.cache_creation_tokens}}}}
                      .dump()
               << '\n';

        if (!output) throw std::runtime_error("write failed for " + temporary.string());
    }
    fs::rename(temporary, path, ec);
    if (ec) throw std::runtime_error("cannot rename into place: " + ec.message());
}

void delete_session(const std::string& id) {
    std::error_code ec;
    fs::remove(session_path(id), ec);
}

}  // namespace winnex
