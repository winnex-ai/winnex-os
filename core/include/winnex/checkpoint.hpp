// checkpoint.hpp — undoing what the agent did to the filesystem.
//
// WHY NOT GIT
// -----------
// Git is the obvious answer and the wrong one here, for three measured
// reasons:
//
//   * **The agent writes to files git does not track.** A task that creates
//     `saida.txt` or edits a file excluded by `.gitignore` leaves nothing for
//     `git checkout` to restore. Measured: the real-task benchmark created
//     untracked files in every single run.
//   * **The directory is often not a git repository at all.** The agent is
//     pointed at a corpus, a config folder, a scratch directory. `git stash`
//     fails there.
//   * **Git records commits, not agent actions.** "Undo the last turn" is a
//     question about what the agent did, and that boundary does not exist in
//     git's model: one turn can touch five files across three directories.
//
// WHAT THIS DOES INSTEAD
// ----------------------
// Before a file is written, the previous contents are copied aside, keyed by
// the turn that is about to change them. Undo restores the turn; rewind
// restores to a turn number. Only files the agent touched are copied, so the
// cost is proportional to the work rather than to the repository.
//
// WHAT IT COSTS
// -------------
// Disk, and only while a session is live. A checkpoint holds the *previous*
// content of each changed file — the same bytes that were already on disk, so
// a checkpoint roughly doubles the size of what was touched, not of the repo.
// A cap bounds the total; past it, the oldest turn is dropped and the report
// says so, because a rewind that silently stops working is worse than one that
// refuses.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_CHECKPOINT_HPP
#define WINNEX_CHECKPOINT_HPP

#include <cstddef>
#include <string>
#include <vector>

namespace winnex {

// One file as it was before a turn changed it.
struct FileSnapshot {
    std::string path;          // absolute
    bool existed = false;      // false means the turn created it, so undo deletes it
    std::string stored_as;     // where the previous contents live on disk
};

// One turn's worth of changes.
struct Checkpoint {
    int turn = 0;
    //: The prompt that started the turn, so the user can recognise it in a
    //: list rather than by number.
    std::string label;
    std::vector<FileSnapshot> files;
};

// The store for one session.
class CheckpointStore {
public:
    // `directory` is created if absent. `max_bytes` bounds the whole store.
    CheckpointStore(std::string directory, std::size_t max_bytes = 256u << 20);

    // Records `path` as it is right now, before a turn changes it.
    //
    // Called before every write, so the same file touched twice in one turn is
    // recorded once — the state that matters is the one at the start of the
    // turn, not the intermediate steps.
    bool record(int turn, const std::string& label, const std::string& path,
                std::string* error);

    // Records `path` from a state that is no longer on disk — the version git
    // holds in the index — so a change made by a shell command can be undone.
    //
    // `in_index` false means the command created the file, so undo deletes it.
    // Needed because a command does not name its targets: reading the file
    // after the command would store the damage as the state to return to.
    bool record_prior(int turn, const std::string& label, const std::string& path,
                      bool in_index, const std::string& from_index, std::string* error);

    // Everything recorded for turns after `turn`. Used by undo (turn = the
    // last one) and rewind (turn = any earlier one).
    std::vector<Checkpoint> checkpoints_after(int turn) const;

    // Restores every recorded file to its state at the start of `turn`.
    //
    // Files that were created after that point are deleted; files that were
    // changed get their previous contents back. Returns the number of files
    // restored and fills `errors` with anything that could not be.
    int restore_to(int turn, std::vector<std::string>* errors);

    // The turns recorded, newest last.
    std::vector<int> turns() const;

    // Bytes currently held.
    std::size_t bytes() const { return bytes_; }

    // True when the store has hit its cap and has started dropping the oldest
    // turn. A rewind past that point cannot work, and the caller must say so
    // rather than pretend.
    bool trimmed() const { return trimmed_; }

    const std::string& directory() const { return directory_; }

    // Writes the index to disk. Called by `record` and `restore_to`, so a
    // caller does not have to remember.
    //
    // WHY THIS IS STILL HERE
    // ----------------------
    // It is the exception, not the rule: `record` appends instead (see
    // `append_index`). This remains for the one case that genuinely rewrites
    // the whole file — after a rewind the dropped turns must disappear from
    // the log, and a log cannot take entries back.
    bool save_index() const;

private:
    // Shared tail of every record_*: adds the snapshot to the turn and logs it.
    bool remember(int turn, const std::string& label, FileSnapshot snapshot);

    // A file that did not exist before: undo deletes it.
    bool record_absent(int turn, const std::string& label, const std::string& path);

    // Appends one checkpoint's new file to `index.jsonl`.
    //
    // WHY APPEND AND NOT REWRITE
    // --------------------------
    // The previous version called save_index() on every record(), which
    // serialised EVERY turn and rewrote the whole file: O(n) per write, O(n^2)
    // over a session. Measured on this machine: 50 turns 3.7 ms, 100 turns
    // 11.3 ms, 200 turns 38.2 ms — the growth is the squared term. A turn that
    // writes five files paid that five times. Appending one line is O(1) and
    // has no temporary file to collide over.
    bool append_index(int turn, const std::string& label, const FileSnapshot& snapshot);

    // Removes the blobs of turns dropped from the index.
    //
    // Measured bug: restore_to() erased the turns from memory and rewrote the
    // index, but never removed their `stored_as` files. Everything a rewind
    // undid stayed on disk forever, so the store grew without bound and its
    // byte count described data it no longer referenced.
    void discard_blobs(const std::string& checkpoint_dir);

    std::string directory_;
    std::size_t max_bytes_;
    std::size_t bytes_ = 0;
    bool trimmed_ = false;
    std::vector<Checkpoint> checkpoints_;
};

}  // namespace winnex

#endif  // WINNEX_CHECKPOINT_HPP
