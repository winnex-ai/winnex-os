// test_memory.cpp — three tiers, three lifetimes.
//
// The ladder only helps if each tier is where its lifetime says it is: the
// session tier must die with the box, the project tier must outlive it, and the
// source tier must outlive the project. Getting that wrong is invisible at
// runtime and shows up as a stale fact months later.

#include "winnex/memory.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

int failures = 0;
fs::path sandbox;

void check(bool condition, const char* what) {
    if (condition) { std::printf("  ok    %s\n", what); }
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

void test_the_three_tiers_are_separate() {
    section("the ladder is three files");

    const auto paths = winnex::memory_paths_for((sandbox / "work").string(),
                                                (sandbox / "sess").string());
    check(!paths.source.empty(), "source has a path");
    check(!paths.project.empty(), "project has a path");
    check(!paths.session.empty(), "session has a path");
    check(paths.source != paths.project, "source and project are different files");
    check(paths.project != paths.session, "project and session are different files");

    // The project tier travels with the repository; the session tier does not.
    check(paths.project.find("/.winnex/memory/") != std::string::npos,
          "the project tier lives under .winnex of the project");
    check(paths.session.find("sess") != std::string::npos,
          "the session tier lives under the session directory");
}

void test_entries_are_read_back_per_tier() {
    section("remember and read");

    fs::create_directories(sandbox / "work");
    fs::create_directories(sandbox / "sess");
    const auto paths = winnex::memory_paths_for((sandbox / "work").string(),
                                                (sandbox / "sess").string());

    check(winnex::remember(paths.source, "source", "prefere portugues", "user"),
          "a source memory is stored");
    check(winnex::remember(paths.project, "project", "compila com cmake", "verify"),
          "a project memory is stored");
    check(winnex::remember(paths.session, "session", "build em /work/build", "agent"),
          "a session memory is stored");

    const auto all = winnex::read_all(paths);
    check(all.size() == 3, "all three come back");
    if (all.empty()) return;   // nothing to index; the failure is already counted

    const auto source_only = winnex::read_tier(paths.source, "source");
    check(source_only.size() == 1, "a tier reads only its own entries");
    check(source_only.size() == 1 && source_only[0].text == "prefere portugues",
          "and keeps the text");
}

void test_recall_picks_the_right_tier() {
    section("recall");

    const auto paths = winnex::memory_paths_for((sandbox / "work").string(),
                                                (sandbox / "sess").string());
    const auto all = winnex::read_all(paths);

    const auto about_build = winnex::recall(all, "onde esta o build", 4);
    check(!about_build.empty(), "a question about the build finds something");
    check(!about_build.empty() && about_build[0].tier == "session",
          "and the session note is the first answer");

    const auto about_toolchain = winnex::recall(all, "como compilar o projeto", 4);
    check(!about_toolchain.empty(), "a question about compiling finds something");
    check(!about_toolchain.empty() && about_toolchain[0].tier == "project",
          "and the project note leads");

    // A question with nothing in common must return nothing rather than a
    // confident wrong answer.
    check(winnex::recall(all, "zebra quinhentos", 4).empty(),
          "an unrelated question recalls nothing");
}

void test_render_is_grouped_by_scope() {
    section("render");

    const auto paths = winnex::memory_paths_for((sandbox / "work").string(),
                                                (sandbox / "sess").string());
    const auto all = winnex::read_all(paths);
    if (all.empty()) { check(false, "nothing was stored, so nothing can be rendered"); return; }
    const std::string rendered = winnex::render_memory(all);

    check(rendered.find("[source]") != std::string::npos, "the source tier is marked");
    check(rendered.find("[project]") != std::string::npos, "the project tier is marked");
    check(rendered.find("[session]") != std::string::npos, "the session tier is marked");
    // Widest scope first: that is the order of authority.
    check(rendered.find("[source]") < rendered.find("[session]"),
          "the widest scope is written first");
}

}  // namespace

int main() {
    sandbox = fs::temp_directory_path() / ("winnex_memory_" + std::to_string(::getpid()));
    fs::remove_all(sandbox);
    fs::create_directories(sandbox);
    static std::string source_env;
    source_env = (sandbox / "source.jsonl").string();
    setenv("WNNEX_SOURCE_MEMORY", source_env.c_str(), 1);

    test_the_three_tiers_are_separate();
    test_entries_are_read_back_per_tier();
    test_recall_picks_the_right_tier();
    test_render_is_grouped_by_scope();

    fs::remove_all(sandbox);
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
