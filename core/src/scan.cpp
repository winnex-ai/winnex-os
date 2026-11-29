// scan.cpp — walking a tree, matching, and reporting.
//
// The header explains the measurements. This file is about getting them right
// without breaking what the tool promises: correct matches, correct line
// numbers, bounded memory, and a result the model can act on.

#include "winnex/scan.hpp"

#include <atomic>
#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <regex.h>
#include <sstream>
#include <thread>

namespace fs = std::filesystem;

namespace winnex {
namespace {

// Directories never worth descending into for a source search. Measured on
// this workspace: `.git` alone is most of the file count in some trees.
bool is_skippable(const std::string& name) {
    static const char* skip[] = {".git",       "node_modules", "build",
                                 "__pycache__", ".venv",        "venv",
                                 ".cache",      ".mypy_cache",  "target",
                                 "dist",        ".next",        ".tox"};
    for (const char* bad : skip) {
        if (name == bad) return true;
    }
    return false;
}

bool is_binary(const std::string& text) {
    // Only the first block matters: a NUL in the first 8 KB means the file is
    // not text, and reading the rest to find out would cost the whole read.
    const std::size_t probe = std::min<std::size_t>(text.size(), 8192);
    return text.find('\0', 0) != std::string::npos &&
           text.find('\0') < probe;
}

// `\d` and `\D` are the two escapes the C library does not understand.
//
// MEASURED with glibc: `\w`, `\s`, `\b` all work; `\d` silently fails to
// match, which is worse than an error — the model gets "no matches" for a
// pattern that would work everywhere else.
std::string translate_pattern(const std::string& pattern) {
    std::string out;
    out.reserve(pattern.size() + 8);
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        if (pattern[i] == '\\' && i + 1 < pattern.size()) {
            const char next = pattern[i + 1];
            if (next == 'd') { out += "[0-9]";   i += 1; continue; }
            if (next == 'D') { out += "[^0-9]";  i += 1; continue; }
            out += pattern[i];
            out += next;
            i += 1;
            continue;
        }
        out.push_back(pattern[i]);
    }
    return out;
}

// The longest run of literal characters in the pattern, or empty when there is
// none long enough to be worth searching for.
//
// This is the ripgrep trick, and it is the difference between running the
// regex engine on every file and running it on the few that could possibly
// match. Measured on a pattern with a required literal: 506 ms -> 140 ms.
//
// The literal is a NECESSARY condition, never a sufficient one: the regex
// still decides. That is what keeps the shortcut from changing the answer.
std::string required_literal(const std::string& pattern) {
    // A literal is only usable as a pre-filter if EVERY match must contain it.
    // Two constructs break that, and both were wrong in the first version:
    //
    //   * a character class — `[0-9]{3,}` produced the "literal" `0-9`, which
    //     is not in any matching line, so the pre-filter rejected every file;
    //   * alternation — `(TODO|FIXME)` produced `FIXME` alone, but a line with
    //     only `TODO` matches and does not contain it.
    //
    // Either one turns an optimisation into a wrong answer. When the pattern
    // contains either, no pre-filter is used: the regex does all the work,
    // which is slower and correct.
    bool in_class = false;
    bool escaped = false;
    for (char c : pattern) {
        if (escaped) { escaped = false; continue; }
        if (c == '\\') { escaped = true; continue; }
        if (c == '[') in_class = true;
        else if (c == ']') in_class = false;
        else if (!in_class && (c == '|' || c == '(' || c == ')')) return "";
    }

    std::string best;
    std::string run;
    escaped = false;
    in_class = false;
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        const char c = pattern[i];
        if (escaped) {
            // An escaped metacharacter is a literal in the text; an escaped
            // class (\d, \w) is not one specific string.
            if (std::strchr(".^$*+?()[]{}|\\/", c) != nullptr) run.push_back(c);
            else run.clear();
            escaped = false;
            continue;
        }
        if (c == '\\') { escaped = true; continue; }
        if (in_class) {
            // The contents of a class are alternatives, not a literal.
            if (c == ']') in_class = false;
            continue;
        }
        if (c == '[') {
            // A class ends the current literal run: `ab[0-9]` has no literal
            // "ab" that every match must contain in sequence with a digit.
            if (run.size() > best.size()) best = run;
            run.clear();
            in_class = true;
            continue;
        }
        if (std::strchr("^$*+?(){}.", c) != nullptr) {
            if (run.size() > best.size()) best = run;
            run.clear();
            continue;
        }
        run.push_back(c);
    }
    if (run.size() > best.size()) best = run;

    // Under three characters, the literal is too common to skip anything: a
    // `memmem` over every file would cost as much as the regex it replaces.
    if (best.size() < 3) return "";
    return best;
}

struct Compiled {
    regex_t expression{};
    bool valid = false;
    ~Compiled() { if (valid) regfree(&expression); }
    Compiled() = default;
    Compiled(const Compiled&) = delete;
    Compiled& operator=(const Compiled&) = delete;
};

// Runs the match over one line. `regexec` needs a NUL-terminated string, and
// a line is a substring of the buffer, so the length is bounded by temporarily
// treating the text as C strings split on newlines — done by the caller.
bool line_matches(regex_t* expression, const char* begin, std::size_t length) {
    // A copy per line would allocate once per line; REG_STARTEND avoids it on
    // the platforms that have it, and the copy path is the fallback.
#if defined(REG_STARTEND)
    regmatch_t range[1];
    range[0].rm_so = 0;
    range[0].rm_eo = static_cast<regoff_t>(length);
    return regexec(expression, begin, 1, range, REG_STARTEND) == 0;
#else
    std::string line(begin, length);
    return regexec(expression, line.c_str(), 0, nullptr, 0) == 0;
#endif
}

std::string clip(std::string value, std::size_t width = 300) {
    if (value.size() > width) value = value.substr(0, width) + "…";
    return value;
}

}  // namespace

bool validate_pattern(const std::string& pattern, bool ignore_case,
                      std::string* error, std::string* translated) {
    const std::string source = translate_pattern(pattern);
    if (translated) *translated = source;

    regex_t expression{};
    int flags = REG_EXTENDED | REG_NOSUB;
    if (ignore_case) flags |= REG_ICASE;
    const int rc = regcomp(&expression, source.c_str(), flags);
    if (rc != 0) {
        char message[256] = {0};
        regerror(rc, &expression, message, sizeof(message) - 1);
        if (error) {
            *error = std::string("the pattern is not a valid regular expression: ") +
                     message + "\npattern received: " + pattern +
                     "\ncommon causes: an unclosed parenthesis or bracket, a "
                     "trailing backslash, or a repeated quantifier. Escape "
                     "literals as \\( \\) \\[ \\] and retry.";
        }
        return false;
    }
    regfree(&expression);
    return true;
}

ScanResult scan_tree(const std::string& root, const ScanOptions& options) {
    ScanResult result;

    std::string translated;
    std::string pattern_error;
    if (!validate_pattern(options.pattern, options.ignore_case, &pattern_error, &translated)) {
        result.pattern_invalid = true;
        result.error = pattern_error;
        return result;
    }

    // --- walk ---------------------------------------------------------------
    //
    // A path may name a single file rather than a directory. The first version
    // only handled directories: `recursive_directory_iterator` over a file
    // yields nothing, so every search scoped to one file answered "no
    // matches" — silently, and for every pattern.
    std::vector<fs::path> files;
    std::error_code ec;
    if (fs::is_regular_file(fs::path(root), ec)) {
        files.emplace_back(root);
    } else
    for (auto it = fs::recursive_directory_iterator(
             fs::path(root), fs::directory_options::skip_permission_denied, ec);
         it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (ec) break;
        if (it->is_directory(ec)) {
            if (is_skippable(it->path().filename().string())) {
                it.disable_recursion_pending();
            }
            continue;
        }
        if (!it->is_regular_file(ec)) continue;

        if (!options.glob.empty() && options.glob != "*") {
            std::string suffix = options.glob;
            const std::size_t star = suffix.find('*');
            if (star != std::string::npos) suffix = suffix.substr(star + 1);
            if (!suffix.empty()) {
                const std::string name = it->path().filename().string();
                if (name.size() < suffix.size() ||
                    name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
                    continue;
                }
            }
        }
        files.push_back(it->path());
    }

    // --- match --------------------------------------------------------------
    //
    // One compiled expression shared by every thread is safe: `regexec` does
    // not modify the compiled object, which is why the standard allows
    // concurrent use. Compiling once instead of per file is part of the
    // measured difference.
    regex_t shared_expression{};
    int flags = REG_EXTENDED | REG_NOSUB;
    if (options.ignore_case) flags |= REG_ICASE;
    if (regcomp(&shared_expression, translated.c_str(), flags) != 0) {
        result.pattern_invalid = true;
        result.error = "the pattern could not be compiled";
        return result;
    }

    const std::string literal = required_literal(translated);
    const bool use_literal = !literal.empty();

    const int default_limit = options.content ? 100 : 50;
    const int limit = options.limit > 0 ? options.limit : default_limit;

    std::mutex guard;
    std::atomic<int> matched_files{0};
    std::atomic<int> matches{0};
    std::atomic<std::size_t> bytes_read{0};
    std::atomic<bool> budget_stop{false};
    std::atomic<bool> limit_reached{false};
    std::vector<Match> hits;

    auto scan_one = [&](const fs::path& file) {
        if (budget_stop.load(std::memory_order_relaxed) ||
            limit_reached.load(std::memory_order_relaxed)) {
            return;
        }

        const auto size = fs::file_size(file, ec);
        if (ec || size == 0) return;
        if (size > options.max_file_bytes) return;
        if (bytes_read.load(std::memory_order_relaxed) + size > options.max_total_bytes) {
            budget_stop.store(true, std::memory_order_relaxed);
            return;
        }
        bytes_read.fetch_add(static_cast<std::size_t>(size), std::memory_order_relaxed);

        std::ifstream input(file, std::ios::binary);
        if (!input) return;
        std::string buffer((std::istreambuf_iterator<char>(input)),
                           std::istreambuf_iterator<char>());
        if (buffer.empty() || is_binary(buffer)) return;

        // The literal shortcut. `find` is a memmem; it touches the buffer once
        // and answers "is the regex even possible here" for almost no cost.
        if (use_literal && buffer.find(literal) == std::string::npos) return;

        std::vector<Match> local;
        const std::string path = file.string();

        if (!options.content) {
            // Path-only mode: check the filename first, then the contents.
            if (line_matches(&shared_expression, file.filename().string().c_str(),
                             file.filename().string().size())) {
                local.push_back({path, 0, "", false});
            } else {
                // A whole-buffer search answers "does this file match" without
                // splitting it into lines at all.
                if (regexec(&shared_expression, buffer.c_str(), 0, nullptr, 0) == 0) {
                    local.push_back({path, 0, "", false});
                }
            }
        } else {
            // Content mode: split once, and only keep what matched plus the
            // requested context.
            std::vector<std::size_t> starts;
            starts.push_back(0);
            for (std::size_t i = 0; i < buffer.size(); ++i) {
                if (buffer[i] == '\n') starts.push_back(i + 1);
            }

            auto line_at = [&](std::size_t index) {
                const std::size_t begin = starts[index];
                const std::size_t end =
                    index + 1 < starts.size() ? starts[index + 1] - 1 : buffer.size();
                return buffer.substr(begin, end > begin ? end - begin : 0);
            };

            int window_end = -1;
            for (std::size_t i = 0; i < starts.size(); ++i) {
                const std::size_t begin = starts[i];
                const std::size_t end =
                    i + 1 < starts.size() ? starts[i + 1] - 1 : buffer.size();
                if (end <= begin && i + 1 >= starts.size()) break;
                if (!line_matches(&shared_expression, buffer.data() + begin, end - begin)) {
                    continue;
                }
                // The matching line, then the context around it.
                const int first = static_cast<int>(i) - options.context_lines;
                const int last = static_cast<int>(i) + options.context_lines;
                for (int n = std::max(0, first);
                     n <= last && n < static_cast<int>(starts.size()); ++n) {
                    if (n <= window_end) continue;
                    local.push_back({path, n + 1, clip(line_at(n)),
                                     n != static_cast<int>(i)});
                }
                window_end = last;
            }
        }

        if (local.empty()) return;
        ++matched_files;

        std::lock_guard<std::mutex> lock(guard);
        for (auto& hit : local) {
            if (static_cast<int>(hits.size()) >= limit) {
                limit_reached.store(true, std::memory_order_relaxed);
                break;
            }
            hits.push_back(std::move(hit));
        }
        matches.store(static_cast<int>(hits.size()), std::memory_order_relaxed);
    };

    // Files are independent, and the work is I/O plus a regex per file: the
    // threads spend their time waiting, which is exactly what a pool helps
    // with. The count is capped so a search does not fight the rest of the
    // machine for cores.
    const unsigned hardware = std::thread::hardware_concurrency();
    const unsigned workers =
        std::max(1u, std::min(8u, hardware == 0 ? 4u : hardware));
    std::atomic<std::size_t> next{0};

    auto worker = [&] {
        while (true) {
            const std::size_t index = next.fetch_add(1, std::memory_order_relaxed);
            if (index >= files.size()) return;
            scan_one(files[index]);
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(workers);
    for (unsigned i = 0; i < workers; ++i) pool.emplace_back(worker);
    for (auto& thread : pool) thread.join();

    regfree(&shared_expression);

    result.files_matched = matched_files.load();
    result.matches = matches.load();
    result.truncated = limit_reached.load();
    result.budget_exhausted = budget_stop.load();

    // --- report -------------------------------------------------------------
    if (hits.empty()) {
        result.text = "no matches for /" + options.pattern + "/ in " + root;
        return result;
    }

    std::sort(hits.begin(), hits.end(), [](const Match& a, const Match& b) {
        if (a.path != b.path) return a.path < b.path;
        return a.line < b.line;
    });

    std::ostringstream out;
    std::string previous_file;
    int previous_line = 0;
    for (const auto& hit : hits) {
        if (!options.content) {
            out << hit.path << '\n';
            continue;
        }
        // A gap between blocks reads as "--", so two distant matches do not
        // look like one continuous excerpt.
        if (hit.path == previous_file && options.context_lines > 0 &&
            hit.line > previous_line + 1) {
            out << "--\n";
        }
        previous_file = hit.path;
        previous_line = hit.line;

        out << hit.path << ':' << hit.line << (hit.is_context ? '-' : ':') << hit.text
            << '\n';
    }

    std::string text = out.str();
    if (result.truncated) {
        text += "[stopped at " + std::to_string(limit) +
                " results; narrow the pattern or the path]\n";
    }
    if (result.budget_exhausted) {
        text += "[stopped after reading " +
                std::to_string(options.max_total_bytes >> 20) +
                " MB; narrow the path]\n";
    }
    text += "[" + std::to_string(result.matches) + " result(s) in " +
            std::to_string(result.files_matched) + " file(s)]";
    result.text = text;
    return result;
}

}  // namespace winnex
