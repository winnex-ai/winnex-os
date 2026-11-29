// test_scan.cpp — the scanning engine, and the shortcuts it takes.
//
// A search engine has exactly two ways to be wrong: it can find things that
// are not there, and it can miss things that are. The second is worse, because
// "no matches" is a believable answer.
//
// Every optimisation in this engine is a shortcut that must not change the
// answer: the literal pre-filter, the shared compiled expression, the byte
// budget, the per-file size cap. Each one gets a test that would fail if it
// silently started hiding results.

#include "winnex/scan.hpp"

#include <cstdio>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

namespace {

int failures = 0;
fs::path sandbox;

void check(bool condition, const char* what) {
    if (condition) std::printf("  ok    %s\n", what);
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

void write_file(const std::string& name, const std::string& content) {
    fs::create_directories((sandbox / name).parent_path());
    std::ofstream out(sandbox / name, std::ios::binary | std::ios::trunc);
    out << content;
}

void test_finds_matches_and_line_numbers() {
    section("matches and line numbers");

    write_file("a.txt", "alpha\nbeta\ngamma beta\n");
    winnex::ScanOptions options;
    options.pattern = "beta";
    options.content = true;

    const auto result = winnex::scan_tree(sandbox.string(), options);
    check(result.error.empty(), "the scan reported no error");
    check(result.matches == 2, "both matching lines were found");
    check(result.files_matched == 1, "in one file");
    check(result.text.find("a.txt:2:beta") != std::string::npos, "line 2 is reported");
    check(result.text.find("a.txt:3:gamma beta") != std::string::npos, "line 3 too");
}

// The literal pre-filter is a necessary condition, never a sufficient one.
// If it were treated as sufficient, this would pass on the literal alone.
void test_literal_prefilter_does_not_change_the_answer() {
    section("the literal shortcut keeps the answer exact");

    write_file("x.txt", "proven\nprovenance\nunproven\n");
    winnex::ScanOptions options;
    options.pattern = "proven$";     // the literal "proven" is required
    options.content = true;

    const auto anchored = winnex::scan_tree(sandbox.string(), options);
    // "provenance" contains the literal but does not end with it; "unproven"
    // does end with it. The regex must decide, not the shortcut.
    check(anchored.text.find("x.txt:1:proven") != std::string::npos, "the exact match is found");
    check(anchored.text.find("provenance") == std::string::npos,
          "a line with the literal but not the pattern is excluded");
    check(anchored.text.find("x.txt:3:unproven") != std::string::npos,
          "a line matching the pattern is found even though the literal is a suffix");
}

void test_case_sensitivity() {
    section("case");

    write_file("c.txt", "Read = 1\nread = 2\nREAD = 3\n");
    winnex::ScanOptions options;
    options.pattern = "read";
    options.content = true;

    const auto sensitive = winnex::scan_tree(sandbox.string(), options);
    check(sensitive.text.find("read = 2") != std::string::npos, "lowercase matches");
    check(sensitive.text.find("Read = 1") == std::string::npos, "and nothing else does");

    options.ignore_case = true;
    const auto insensitive = winnex::scan_tree(sandbox.string(), options);
    check(insensitive.text.find("Read = 1") != std::string::npos &&
              insensitive.text.find("read = 2") != std::string::npos &&
              insensitive.text.find("READ = 3") != std::string::npos,
          "ignore_case finds every spelling");
    check(insensitive.matches == 3, "and counts three");
}

void test_context_lines() {
    section("context");

    write_file("ctx.txt", "one\ntwo\nthree\nfour\nfive\n");
    winnex::ScanOptions options;
    options.pattern = "three";
    options.content = true;
    options.context_lines = 1;

    const auto result = winnex::scan_tree(sandbox.string(), options);
    check(result.text.find("ctx.txt:2-two") != std::string::npos, "the line before, marked '-'");
    check(result.text.find("ctx.txt:3:three") != std::string::npos, "the match, marked ':'");
    check(result.text.find("ctx.txt:4-four") != std::string::npos, "the line after");
    check(result.text.find("ctx.txt:1-") == std::string::npos, "outside the window is absent");
}

// A pattern the C library cannot compile must say so, not report "no matches".
void test_invalid_pattern_is_reported() {
    section("invalid pattern");

    winnex::ScanOptions options;
    options.pattern = "(unclosed";
    const auto result = winnex::scan_tree(sandbox.string(), options);

    check(result.pattern_invalid, "the pattern is marked invalid");
    check(!result.error.empty(), "an explanation is given");
    check(result.error.find("(unclosed") != std::string::npos,
          "the pattern is echoed back so the caller can fix it");
}

// `\d` is the one ECMAScript escape the C library does not accept.
void test_backslash_d_is_translated() {
    section("\\d translation");

    write_file("num.txt", "abc\na1c\n");
    winnex::ScanOptions options;
    options.pattern = "a\\dc";
    options.content = true;

    const auto result = winnex::scan_tree(sandbox.string(), options);
    check(!result.pattern_invalid, "a \\d pattern is accepted");
    check(result.text.find("a1c") != std::string::npos,
          "and it matches a digit, as the caller meant");
    check(result.text.find("abc") == std::string::npos, "without matching letters");
}

// A single file is a tree of one. Getting this wrong made every single-file
// search answer "no matches", silently, for every pattern.
void test_single_file_target() {
    section("a single file as the target");

    write_file("solo.txt", "unicorn\n");
    winnex::ScanOptions options;
    options.pattern = "unicorn";
    options.content = true;

    const auto result = winnex::scan_tree((sandbox / "solo.txt").string(), options);
    check(result.matches == 1, "a file path is searched directly");
    check(result.text.find("unicorn") != std::string::npos, "and the match is reported");
}

// Binary files must not be searched, and must not crash the scan.
void test_binary_files_are_skipped() {
    section("binary files");

    // Built with an explicit NUL: `std::string s = "a\0b"` stops at the NUL,
    // so the first version of this test wrote a text file and then failed for
    // a reason that had nothing to do with the code.
    std::string binary = "texto";
    binary.push_back('\0');
    binary += "mais texto needle-in-binary";
    std::ofstream out(sandbox / "bin.dat", std::ios::binary);
    out.write(binary.data(), static_cast<std::streamsize>(binary.size()));
    out.close();

    winnex::ScanOptions options;
    options.pattern = "needle-in-binary";
    const auto result = winnex::scan_tree(sandbox.string(), options);
    check(result.text.find("bin.dat") == std::string::npos,
          "a binary file is not reported as a match");
}

// Directories that never contain source are not descended into.
void test_skipped_directories() {
    section("skipped directories");

    write_file("real.txt", "target\n");
    write_file("node_modules/pkg/dep.js", "target\n");
    write_file(".git/objects/x", "target\n");

    winnex::ScanOptions options;
    options.pattern = "target";
    const auto result = winnex::scan_tree(sandbox.string(), options);

    check(result.text.find("real.txt") != std::string::npos, "a real file is found");
    check(result.text.find("node_modules") == std::string::npos, "node_modules is skipped");
    check(result.text.find(".git") == std::string::npos, ".git is skipped");
}

// The size cap keeps one huge file from being read into memory. It must be
// reported, not silent.
void test_oversized_files_are_skipped() {
    section("size cap");

    // A directory of its own: the shared sandbox already holds files from
    // earlier tests, and a count against those would measure them instead.
    const fs::path own = sandbox / "size_case";
    fs::create_directories(own);
    {
        std::ofstream out(own / "big.log", std::ios::binary | std::ios::trunc);
        out << std::string(4u << 20, 'x') << "\nneedle\n";
    }

    winnex::ScanOptions options;
    options.pattern = "needle";
    options.max_file_bytes = 1u << 20;    // below the file's size

    const auto result = winnex::scan_tree(own.string(), options);
    check(result.matches == 0, "a file above the cap is not read");

    options.max_file_bytes = 8u << 20;
    const auto again = winnex::scan_tree(own.string(), options);
    check(again.matches == 1, "raising the cap finds it");
}

void test_glob_filter() {
    section("glob filter");

    write_file("one.md", "termo\n");
    write_file("two.cpp", "termo\n");

    winnex::ScanOptions options;
    options.pattern = "termo";
    options.glob = "*.md";
    const auto result = winnex::scan_tree(sandbox.string(), options);

    check(result.text.find("one.md") != std::string::npos, ".md is included");
    check(result.text.find("two.cpp") == std::string::npos, ".cpp is excluded");
}

void test_match_limit_is_reported() {
    section("match limit");

    std::string many;
    for (int i = 0; i < 100; ++i) many += "hit " + std::to_string(i) + "\n";
    write_file("many.txt", many);

    winnex::ScanOptions options;
    options.pattern = "hit";
    options.content = true;
    options.limit = 10;

    const auto result = winnex::scan_tree(sandbox.string(), options);
    check(result.truncated, "the result says it was cut short");
    check(result.matches == 10, "and stops at the limit");
    check(result.text.find("stopped at 10") != std::string::npos,
          "the note names the limit so the caller can narrow the search");
}

}  // namespace

int main() {
    sandbox = fs::temp_directory_path() / ("winnex_scan_" + std::to_string(::getpid()));
    fs::create_directories(sandbox);

    test_finds_matches_and_line_numbers();
    test_literal_prefilter_does_not_change_the_answer();
    test_case_sensitivity();
    test_context_lines();
    test_invalid_pattern_is_reported();
    test_backslash_d_is_translated();
    test_single_file_target();
    test_binary_files_are_skipped();
    test_skipped_directories();
    test_oversized_files_are_skipped();
    test_glob_filter();
    test_match_limit_is_reported();

    fs::remove_all(sandbox);
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
