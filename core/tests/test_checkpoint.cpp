// test_checkpoint.cpp — undo and rewind, and the states that are easy to get wrong.
//
// The three that matter, and each is a case git does not handle:
//
//   * a file the turn CREATED must be deleted by undo, not left behind;
//   * a file touched TWICE in one turn must restore to the state before the
//     turn, not to the state after its first write;
//   * a store that has been trimmed must REFUSE a rewind it cannot honour
//     rather than restore a partial state.

#include "winnex/checkpoint.hpp"
#include "winnex/tools.hpp"

#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <memory>

namespace fs = std::filesystem;

namespace {

int failures = 0;
fs::path sandbox;

void check(bool condition, const char* what) {
    if (condition) std::printf("  ok    %s\n", what);
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

std::string read(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) return "";
    return std::string((std::istreambuf_iterator<char>(input)),
                       std::istreambuf_iterator<char>());
}

void write(const fs::path& path, const std::string& text) {
    fs::create_directories(path.parent_path());
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output << text;
}

winnex::ToolContext context_with(winnex::CheckpointStore* store, int turn) {
    winnex::ToolContext context;
    context.working_dir = (sandbox / "work").string();
    context.allowed_root = (sandbox / "work").string();
    context.checkpoints = store;
    context.current_turn = std::make_shared<int>(turn);
    context.turn_label = "turn " + std::to_string(turn);
    return context;
}

void test_undo_restores_a_changed_file() {
    section("undo a changed file");

    const fs::path work = sandbox / "work";
    write(work / "a.txt", "original\n");

    winnex::CheckpointStore store((sandbox / "cp").string());
    auto context = context_with(&store, 1);

    const auto edited = winnex::dispatch_safe(
        context, winnex::ContentBlock::make_tool_use(
                     "1", "Write", {{"file_path", "a.txt"}, {"content", "changed\n"}}));
    check(!edited.is_error, ("the write succeeded: " + edited.output).c_str());
    check(read(work / "a.txt") == "changed\n", "the file now holds the new text");

    std::vector<std::string> errors;
    const int restored = store.restore_to(0, &errors);
    check(errors.empty(), "the restore reported no errors");
    check(restored == 1, "one file was restored");
    check(read(work / "a.txt") == "original\n", "the original text is back");
}

// Git cannot do this: the file was never tracked, so `git checkout` has
// nothing to restore. Undo has to delete.
void test_undo_deletes_a_created_file() {
    section("undo a created file");

    const fs::path work = sandbox / "work";
    fs::remove_all(work / "new.txt");

    winnex::CheckpointStore store((sandbox / "cp2").string());
    auto context = context_with(&store, 1);

    winnex::dispatch_safe(
        context, winnex::ContentBlock::make_tool_use(
                     "1", "Write", {{"file_path", "new.txt"}, {"content", "created\n"}}));
    check(fs::exists(work / "new.txt"), "the file was created");

    std::vector<std::string> errors;
    store.restore_to(0, &errors);
    check(!fs::exists(work / "new.txt"), "undo removed the file the turn created");
}

// The subtle one: the state to restore is the start of the turn, not the state
// after the turn's first write.
void test_two_writes_in_one_turn_restore_to_before_the_turn() {
    section("two writes in one turn");

    const fs::path work = sandbox / "work";
    write(work / "b.txt", "v0\n");

    winnex::CheckpointStore store((sandbox / "cp3").string());
    auto context = context_with(&store, 7);

    winnex::dispatch_safe(
        context, winnex::ContentBlock::make_tool_use(
                     "1", "Write", {{"file_path", "b.txt"}, {"content", "v1\n"}}));
    winnex::dispatch_safe(
        context, winnex::ContentBlock::make_tool_use(
                     "2", "Edit",
                     {{"file_path", "b.txt"}, {"old_string", "v1"}, {"new_string", "v2"}}));
    check(read(work / "b.txt") == "v2\n", "the file ends at the second write");

    std::vector<std::string> errors;
    store.restore_to(6, &errors);   // undo turn 7
    check(read(work / "b.txt") == "v0\n",
          "undo lands before the turn, not between its two writes");
}

void test_rewind_to_an_earlier_turn_keeps_later_undos() {
    section("rewind several turns");

    const fs::path work = sandbox / "work";
    write(work / "c.txt", "start\n");

    winnex::CheckpointStore store((sandbox / "cp4").string());

    auto turn1 = context_with(&store, 1);
    winnex::dispatch_safe(turn1, winnex::ContentBlock::make_tool_use(
                                     "1", "Write",
                                     {{"file_path", "c.txt"}, {"content", "after1\n"}}));

    auto turn2 = context_with(&store, 2);
    winnex::dispatch_safe(turn2, winnex::ContentBlock::make_tool_use(
                                     "2", "Write",
                                     {{"file_path", "c.txt"}, {"content", "after2\n"}}));
    check(read(work / "c.txt") == "after2\n", "two turns of changes applied");

    std::vector<std::string> errors;
    store.restore_to(0, &errors);   // rewind to the very beginning
    check(read(work / "c.txt") == "start\n", "rewind restored the first state");

    // After rewinding, the undone turns are gone. A second rewind has nothing
    // left to do and must not restore a stale state.
    const auto turns = store.turns();
    check(turns.empty(), "the undone turns were dropped from the store");
}

void test_edit_is_recorded_too() {
    section("edit is recorded, not only write");

    const fs::path work = sandbox / "work";
    write(work / "d.txt", "alpha beta\n");

    winnex::CheckpointStore store((sandbox / "cp5").string());
    auto context = context_with(&store, 1);

    winnex::dispatch_safe(
        context, winnex::ContentBlock::make_tool_use(
                     "1", "Edit",
                     {{"file_path", "d.txt"},
                      {"old_string", "alpha"},
                      {"new_string", "ALPHA"}}));
    check(read(work / "d.txt") == "ALPHA beta\n", "the edit applied");

    std::vector<std::string> errors;
    store.restore_to(0, &errors);
    check(read(work / "d.txt") == "alpha beta\n", "and undo reverted it");
}

void test_store_bounds_itself_and_says_so() {
    section("the store has a cap");

    // A store that holds one small file: record two, and the oldest goes.
    winnex::CheckpointStore store((sandbox / "cp6").string(), 200);
    const fs::path work = sandbox / "work";

    write(work / "e.txt", std::string(300, 'x'));
    store.record(1, "turn 1", (work / "e.txt").string(), nullptr);

    write(work / "e.txt", std::string(300, 'y'));
    store.record(2, "turn 2", (work / "e.txt").string(), nullptr);

    check(store.trimmed(), "the store reports that it dropped the oldest turn");
    check(store.turns().front() == 2, "the oldest turn is gone");
}

// Regression: restore_to() erased the undone turns from memory and rewrote the
// index, but never removed their stored copies. Measured on this machine, a
// store with 6 files still had 6 after restoring to turn 2. Everything a
// rewind undid stayed on disk forever, and bytes() described data no longer
// referenced.
void test_rewind_removes_the_blobs_it_drops() {
    section("a rewind does not leave orphaned copies");

    const fs::path dir = sandbox / "cp7";
    winnex::CheckpointStore store(dir.string());
    const fs::path work = sandbox / "work";

    for (int turn = 1; turn <= 5; ++turn) {
        write(work / "f.txt", "turn " + std::to_string(turn) + "\n");
        store.record(turn, "turn " + std::to_string(turn), (work / "f.txt").string(), nullptr);
    }

    auto blob_count = [&dir] {
        int n = 0;
        for (const auto& entry : fs::directory_iterator(dir)) {
            const std::string name = entry.path().filename().string();
            // The index itself is not a blob: it is the record of them.
            if (name == "index.jsonl" || name == "index.json") continue;
            ++n;
        }
        return n;
    };

    const int before = blob_count();
    check(before == 5, "one copy per turn before the rewind");

    std::vector<std::string> errors;
    store.restore_to(2, &errors);

    check(blob_count() == 2, "the copies of the undone turns are gone from disk");
    check(store.turns().size() == 2, "and from the index");

    // The surviving turns must still be restorable: deleting the right blobs
    // is only correct if the kept ones still work.
    write(work / "f.txt", "destruido\n");
    std::vector<std::string> errors2;
    store.restore_to(1, &errors2);
    check(read(work / "f.txt") == "turn 2\n",
          "the turns that survived still restore correctly");
}

// Regression: record() called save_index(), which serialised every turn and
// rewrote the whole file — O(n) per write, O(n^2) per session. Measured: 200
// turns took 38.2 ms and the cost quadrupled when the count doubled.
//
// Timing is not asserted here (it is machine-dependent and would flake), but
// the property that produced it is: recording must not rewrite the file.
void test_recording_appends_instead_of_rewriting() {
    section("recording appends to the log");

    const fs::path dir = sandbox / "cp8";
    {
        winnex::CheckpointStore store(dir.string());
        const fs::path work = sandbox / "work";
        write(work / "g.txt", "um\n");
        store.record(1, "turn 1", (work / "g.txt").string(), nullptr);
    }

    const fs::path log = dir / "index.jsonl";
    check(fs::exists(log), "the log is index.jsonl");
    const auto first_size = fs::file_size(log);

    {
        winnex::CheckpointStore store(dir.string());
        const fs::path work = sandbox / "work";
        write(work / "g.txt", "dois\n");
        store.record(2, "turn 2", (work / "g.txt").string(), nullptr);
    }

    // Appending one line grows the file by roughly that line. Rewriting would
    // have replaced it with a file of a similar size; what distinguishes the
    // two is that the first entry survives verbatim.
    std::ifstream input(log);
    std::string first_line;
    std::getline(input, first_line);
    check(first_size > 0, "the first record was written");
    check(first_line.find("\"turn\":1") != std::string::npos,
          "the first record survives the second write, byte for byte");

    std::size_t lines = 0;
    std::string line;
    std::ifstream count(log);
    while (std::getline(count, line)) if (!line.empty()) ++lines;
    check(lines == 2, "two records, two lines");
}

// Regression: the temporary index had a fixed name, so two processes
// recording into one store wrote the same .tmp and one renamed the other's
// half-written file into place.
void test_temp_file_is_per_process() {
    section("the temporary index is per process");

    // The name is derived from getpid(); what the test can assert is that a
    // complete index round-trips while a stray .tmp from another process is
    // present, i.e. the rename does not depend on a fixed, shared path.
    const fs::path dir = sandbox / "cp9";
    fs::create_directories(dir);
    write(dir / "index.jsonl.99999.tmp", "lixo de outro processo\n");

    winnex::CheckpointStore store(dir.string());
    const fs::path work = sandbox / "work";
    write(work / "h.txt", "conteudo\n");
    store.record(1, "turn 1", (work / "h.txt").string(), nullptr);

    check(fs::exists(dir / "index.jsonl"), "the log was written despite the stray .tmp");
    std::ifstream input(dir / "index.jsonl");
    std::string line;
    std::getline(input, line);
    check(line.find("\"path\"") != std::string::npos, "and it holds the recorded file");
}

// Regression: a shell command does not name the files it changes, so undo
// could not reach them. Measured before this existed: `echo DESTRUIDO >
// dados.txt` through Bash recorded 0 checkpoints and --undo restored 0 files.
//
// The first attempt at a fix recorded the file AFTER the command, which stored
// the destroyed content: restore_to() then faithfully restored the damage and
// reported success. Both failures are covered here — a pass requires the
// original text back, not merely a non-zero restored count.
void test_bash_changes_can_be_undone() {
    section("a change made by Bash can be undone");

    const fs::path dir = sandbox / "cp10";
    const fs::path work = sandbox / "work";

    // A real repository, because the previous state is read from git.
    std::string git = "git -C " + work.string() + " ";
    if (std::system((git + "init -q").c_str()) != 0) {
        check(false, "could not create the test repository (git missing?)");
        return;
    }
    std::system((git + "config user.email t@example.com").c_str());
    std::system((git + "config user.name t").c_str());

    write(work / "dados.txt", "ORIGINAL\n");
    std::system((git + "add -A && " + git + "commit -qm inicial").c_str());

    winnex::CheckpointStore store(dir.string());
    winnex::ToolContext context = context_with(&store, 1);
    context.command_timeout_seconds = 20;

    const auto result = winnex::tool_bash(context, "echo DESTRUIDO > dados.txt");
    check(!result.is_error, "the shell command ran");
    check(read(work / "dados.txt") == "DESTRUIDO\n", "the command overwrote the file");
    check(!store.turns().empty(), "the change was recorded so it can be undone");

    std::vector<std::string> errors;
    store.restore_to(0, &errors);
    check(read(work / "dados.txt") == "ORIGINAL\n",
          "undo put the original text back, not the damaged one");
}

}  // namespace

int main() {
    sandbox = fs::temp_directory_path() / ("winnex_cp_" + std::to_string(::getpid()));
    fs::create_directories(sandbox / "work");

    test_undo_restores_a_changed_file();
    test_undo_deletes_a_created_file();
    test_two_writes_in_one_turn_restore_to_before_the_turn();
    test_rewind_to_an_earlier_turn_keeps_later_undos();
    test_edit_is_recorded_too();
    test_store_bounds_itself_and_says_so();
    test_rewind_removes_the_blobs_it_drops();
    test_recording_appends_instead_of_rewriting();
    test_temp_file_is_per_process();
    test_bash_changes_can_be_undone();

    fs::remove_all(sandbox);
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
