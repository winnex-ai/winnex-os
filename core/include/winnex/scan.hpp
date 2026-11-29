// scan.hpp — the file-scanning engine behind Grep and Glob.
//
// WHY THIS IS A SEPARATE MODULE
// -----------------------------
// Searching a directory tree is one problem with three separable costs, and
// treating them together is what made the first version slow:
//
//   1. **Walking the tree.** Measured at 85 ms over 5,193 files — cheap, and
//      not worth optimising.
//
//   2. **Matching.** Measured at 726 ms of an 845 ms search. `std::regex` in
//      libstdc++ is the entire cost: on the same corpus, the same patterns run
//      through the C library's POSIX engine take 31 ms against 435 ms — 14x
//      faster, with no new dependency. That is the single change that matters.
//
//   3. **Reading.** 99 ms for 52 MB. Unavoidable, and small next to (2).
//
// A second, independent factor: most patterns contain a literal substring that
// every match must contain. Finding the literal first is a `memmem` over the
// buffer, and it skips the regex engine on the overwhelming majority of files.
// Measured on a pattern with a required literal: 506 ms -> 140 ms (3.6x), on
// top of the 14x from (1).
//
// WHY POSIX ERE AND NOT A REGEX LIBRARY
// -------------------------------------
// RE2 or Hyperscan would be faster and would add a dependency this product
// deliberately does not have. `regcomp`/`regexec` is in libc, is already
// linked, and is 14x faster than what was there. The trade is real and is
// stated: POSIX ERE lacks `\d` (translated below), lookahead, and non-greedy
// quantifiers. Everything a code search actually uses — literals, classes,
// anchors, groups, alternation, bounded repetition — is present.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_SCAN_HPP
#define WINNEX_SCAN_HPP

#include <cstddef>
#include <string>
#include <vector>

namespace winnex {

// One match, and where.
struct Match {
    std::string path;
    int line = 0;        // 1-based; 0 in files-with-matches mode
    //: The text of the line, or of the context line. Empty in paths mode.
    std::string text;
    //: True when this line is context rather than a match, which is what the
    //: report renders as '-' instead of ':'.
    bool is_context = false;
};

struct ScanOptions {
    //: Regular expression, POSIX ERE extended (see translate_pattern).
    std::string pattern;
    bool ignore_case = false;
    //: Include matching lines with their numbers. False means paths only.
    bool content = false;
    //: Lines of context around each match, marked with '-'.
    int context_lines = 0;
    //: Stop after this many matches. 0 means a sensible default per mode.
    int limit = 0;
    //: Only files whose name matches this suffix (`.md`, `*.cpp`).
    std::string glob;
    //: Files larger than this are skipped: a 2 GB blob is never source.
    std::size_t max_file_bytes = 8u << 20;
    //: Upper bound on total bytes read, so one run cannot exhaust memory.
    std::size_t max_total_bytes = 256u << 20;
};

struct ScanResult {
    std::string text;          // what the model sees
    int files_matched = 0;
    int matches = 0;
    bool truncated = false;
    bool pattern_invalid = false;
    std::string error;         // set when the pattern or a path is bad
    //: True when the scan stopped because the byte budget ran out, which is
    //: different from the match limit and must be reported as such.
    bool budget_exhausted = false;
};

// Runs the scan. `root` must already be resolved and confined by the caller.
ScanResult scan_tree(const std::string& root, const ScanOptions& options);

// Compiles `pattern` and reports whether it is valid, without scanning.
//
// Translation applied first: `\d` -> `[0-9]`, `\D` -> `[^0-9]`. Measured with
// the C library used here: `\w`, `\s`, `\b` already work, `\d` and `\D` do
// not. Translating the two that fail is cheaper than refusing patterns the
// model will keep writing.
bool validate_pattern(const std::string& pattern, bool ignore_case,
                      std::string* error, std::string* translated);

}  // namespace winnex

#endif  // WINNEX_SCAN_HPP
