// search_tool.cpp — the Grep tool: find files, then find lines in them.
//
// WHY THIS EXISTS, MEASURED
// -------------------------
// Without a search tool the agent enumerates: a measured run against a
// 5,189-file corpus issued `ls -la` and `wc -l corpus/*`, producing one
// 673,124-character tool result. That result stayed in the conversation for
// every later turn, and the task cost 5x what the same task cost with search.
//
// A transcript of 1,851 tool calls shows the shape of the fix: across those
// results the median was 284 bytes and the largest 150 KB. Agents there
// search; they do not enumerate.
//
// Two modes, mirroring the tool the model already knows how to call:
//   files_with_matches  (default) — paths only, cheap, for "where is X"
//   content             — matching lines with line numbers, for "what does X say"
//
// BSL 1.1 | pay@winnex.ai

#include "winnex/tools.hpp"

#include "winnex/scan.hpp"

#include <algorithm>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

namespace winnex {
namespace {


// Walks `root` collecting files whose name matches `glob` (a simple suffix or
// "*"), skipping the usual build and VCS directories. Bounded so a search in
// the wrong place cannot walk a whole disk.
std::vector<fs::path> collect_files(const fs::path& root, int max_files) {
    static const char* skip[] = {".git", "node_modules", "build", "__pycache__",
                                 ".venv", "venv", ".cache"};
    std::vector<fs::path> found;
    std::error_code ec;

    for (auto it = fs::recursive_directory_iterator(
             root, fs::directory_options::skip_permission_denied, ec);
         it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (ec) break;
        const fs::path& path = it->path();
        const std::string name = path.filename().string();

        if (it->is_directory(ec)) {
            bool skipped = false;
            for (const char* bad : skip) {
                if (name == bad) { skipped = true; break; }
            }
            if (skipped) it.disable_recursion_pending();
            continue;
        }
        if (!it->is_regular_file(ec)) continue;
        found.push_back(path);
        if (static_cast<int>(found.size()) >= max_files) break;
    }
    return found;
}

}  // namespace

ToolResult tool_grep(const ToolContext& context, const std::string& pattern,
                     const std::string& path, const std::string& mode,
                     const std::string& glob, int head_limit,
                     bool ignore_case, int context_lines) {
    if (pattern.empty()) return ToolResult::error("pattern is empty");

    std::string error;
    const std::string target = resolve_path(context, path.empty() ? "." : path, &error);
    if (target.empty()) return ToolResult::error(error);

    std::error_code ec;
    if (!fs::exists(target, ec)) {
        return ToolResult::error("path does not exist: " + target);
    }

    // A single file is scanned as a tree of one, so the two cases share every
    // code path below — including the binary check and the literal shortcut.
    winnex::ScanOptions options;
    options.pattern = pattern;
    options.ignore_case = ignore_case;
    options.content = (mode == "content");
    options.context_lines = context_lines;
    options.limit = head_limit;
    options.glob = glob;

    const winnex::ScanResult scan = winnex::scan_tree(target, options);
    if (scan.pattern_invalid) return ToolResult::error(scan.error);
    if (scan.error.empty() && scan.text.empty()) {
        return ToolResult::ok("no matches for /" + pattern + "/ in " + target);
    }
    return ToolResult::ok(scan.text);
}


}  // namespace winnex

// --- Glob -------------------------------------------------------------------
//
// Listing files is what the agent needs most often, and the reason `Bash ls`
// caused a 673 KB tool result: a shell returns every line with permissions,
// size and date, and the model pays for all of it on every later turn.
//
// Glob returns paths only, sorted, capped, and with the count stated. That is
// the same information the model needs in a fraction of the bytes.
namespace winnex {

namespace {

// Matches a shell-style pattern where `*` is any run of characters, `?` is
// one, and `**` crosses directories. Implemented rather than pulled in: the
// grammar here is small, and a dependency for it would be larger than the
// code.
bool glob_match(const std::string& pattern, const std::string& text) {
    std::size_t p = 0, t = 0, star = std::string::npos, mark = 0;

    while (t < text.size()) {
        if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == text[t])) {
            ++p;
            ++t;
        } else if (p < pattern.size() && pattern[p] == '*') {
            // `**` and `*` behave the same here because the walker already
            // descends; the difference is only what the caller expects.
            star = p++;
            mark = t;
        } else if (star != std::string::npos) {
            p = star + 1;
            t = ++mark;
        } else {
            return false;
        }
    }
    while (p < pattern.size() && pattern[p] == '*') ++p;
    return p == pattern.size();
}

}  // namespace

ToolResult tool_glob(const ToolContext& context, const std::string& pattern,
                     const std::string& path, int limit) {
    if (pattern.empty()) return ToolResult::error("pattern is empty");

    std::string error;
    const std::string target = resolve_path(context, path.empty() ? "." : path, &error);
    if (target.empty()) return ToolResult::error(error);

    std::error_code ec;
    if (!fs::is_directory(target, ec)) {
        return ToolResult::error("not a directory: " + target);
    }

    // Only the basename is matched, which is how the model uses it: `*.md`,
    // `test_*.cpp`. A pattern containing a slash is matched against the
    // relative path instead.
    const bool matches_path = pattern.find('/') != std::string::npos;
    const std::size_t cap = limit > 0 ? static_cast<std::size_t>(limit) : 200;

    std::vector<std::string> found;
    for (const auto& entry : collect_files(target, 50000)) {
        const std::string relative = fs::relative(entry, target, ec).string();
        const std::string subject = matches_path ? relative : entry.filename().string();
        if (glob_match(pattern, subject)) {
            found.push_back(relative);
            if (found.size() >= cap) break;
        }
    }

    if (found.empty()) {
        return ToolResult::ok("no files match " + pattern + " in " + target);
    }

    std::sort(found.begin(), found.end());

    std::string text;
    for (const auto& name : found) text += name + "\n";
    text += "[" + std::to_string(found.size()) + " file(s)";
    if (found.size() >= cap) {
        text += "; stopped at " + std::to_string(cap) + ", narrow the pattern";
    }
    text += "]";
    return ToolResult::ok(text);
}

}  // namespace winnex
