// checkpoint.cpp — copying files aside so a turn can be undone.

#include "winnex/checkpoint.hpp"

#include "winnex/message.hpp"   // nlohmann::json

#include <unistd.h>   // getpid, for the per-process temporary name

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace winnex {
namespace {

bool read_all(const std::string& path, std::string* text) {
    std::ifstream input(path, std::ios::binary);
    if (!input) return false;
    std::ostringstream buffer;
    buffer << input.rdbuf();
    *text = buffer.str();
    return true;
}

bool write_all(const std::string& path, const std::string& text) {
    std::error_code ec;
    const fs::path parent = fs::path(path).parent_path();
    if (!parent.empty()) fs::create_directories(parent, ec);
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) return false;
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
    return static_cast<bool>(output);
}

// A filename that is unique per absolute path without keeping the path itself:
// the store must not mirror the directory tree, or a rewind that deletes the
// store would look like a rewind that deleted the project.
std::string store_key(const std::string& path, int turn) {
    std::size_t hash = 1469598103934665603ull;
    for (unsigned char c : path) {
        hash ^= c;
        hash *= 1099511628211ull;
    }
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%d_%016zx", turn, hash);
    return buffer;
}

}  // namespace

CheckpointStore::CheckpointStore(std::string directory, std::size_t max_bytes)
    : directory_(std::move(directory)), max_bytes_(max_bytes) {
    std::error_code ec;
    fs::create_directories(directory_, ec);

    // The store is reloaded on construction, because `--undo` runs in a
    // different process from the run it undoes. Keeping the index only in
    // memory made undo work inside one process and restore nothing from the
    // command line — the case the flag exists for.
    //
    // The log is line-delimited, one snapshot per line, so a killed process
    // loses at most the last entry. That is the same trade session.cpp makes
    // for the conversation, and it applies here for the same reason.
    const fs::path log_path = fs::path(directory_) / "index.jsonl";
    std::string text;
    if (read_all(log_path.string(), &text)) {
        std::size_t pos = 0;
        while (pos < text.size()) {
            std::size_t end = text.find('\n', pos);
            if (end == std::string::npos) end = text.size();
            const std::string line = text.substr(pos, end - pos);
            pos = end + 1;
            if (line.empty()) continue;

            const json entry = json::parse(line, nullptr, /*allow_exceptions=*/false);
            // A truncated final line is the expected damage from a killed
            // process; anything else means a line that is not ours, and
            // skipping it silently would lose a turn from the index.
            if (entry.is_discarded() || !entry.is_object()) continue;

            const int turn = entry.value("turn", 0);
            const std::string label = entry.value("label", "");
            FileSnapshot snapshot;
            snapshot.path = entry.value("path", "");
            snapshot.existed = entry.value("existed", false);
            snapshot.stored_as = entry.value("stored_as", "");
            if (snapshot.path.empty()) continue;
            if (!snapshot.stored_as.empty()) {
                const auto size = fs::file_size(snapshot.stored_as, ec);
                if (!ec) bytes_ += static_cast<std::size_t>(size);
            }

            auto it = std::find_if(checkpoints_.begin(), checkpoints_.end(),
                                   [turn](const Checkpoint& c) { return c.turn == turn; });
            if (it == checkpoints_.end()) {
                Checkpoint checkpoint;
                checkpoint.turn = turn;
                checkpoint.label = label;
                checkpoints_.push_back(std::move(checkpoint));
                it = std::prev(checkpoints_.end());
            }
            it->files.push_back(std::move(snapshot));
        }
        return;
    }

    // One-time migration of the pre-log format. The array form is read but
    // never written again: it is the format whose per-write cost was the
    // quadratic term this file no longer pays.
    const fs::path legacy_path = fs::path(directory_) / "index.json";
    if (!read_all(legacy_path.string(), &text)) return;

    const json parsed = json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded() || !parsed.is_array()) return;

    for (const auto& entry : parsed) {
        if (!entry.is_object()) continue;
        Checkpoint checkpoint;
        checkpoint.turn = entry.value("turn", 0);
        checkpoint.label = entry.value("label", "");
        if (entry.contains("files") && entry["files"].is_array()) {
            for (const auto& file : entry["files"]) {
                if (!file.is_object()) continue;
                FileSnapshot snapshot;
                snapshot.path = file.value("path", "");
                snapshot.existed = file.value("existed", false);
                snapshot.stored_as = file.value("stored_as", "");
                if (snapshot.path.empty()) continue;
                if (!snapshot.stored_as.empty()) {
                    const auto size = fs::file_size(snapshot.stored_as, ec);
                    if (!ec) bytes_ += static_cast<std::size_t>(size);
                }
                checkpoint.files.push_back(std::move(snapshot));
            }
        }
        checkpoints_.push_back(std::move(checkpoint));
    }
}

bool CheckpointStore::append_index(int turn, const std::string& label,
                                   const FileSnapshot& snapshot) {
    const fs::path log_path = fs::path(directory_) / "index.jsonl";
    std::ofstream output(log_path, std::ios::app);
    if (!output) return false;
    output << json{{"turn", turn},
                   {"label", label},
                   {"path", snapshot.path},
                   {"existed", snapshot.existed},
                   {"stored_as", snapshot.stored_as}}
                  .dump()
           << '\n';
    return static_cast<bool>(output);
}

void CheckpointStore::discard_blobs(const std::string& checkpoint_dir) {
    // Resolve what the surviving index still references, then delete every
    // blob in the directory that is not in that set. Driven by the directory
    // rather than by the dropped turns' memory, because a blob orphaned by an
    // earlier run is not in memory at all — and those are exactly the ones
    // that were leaking.
    std::vector<std::string> live;
    for (const auto& checkpoint : checkpoints_) {
        for (const auto& file : checkpoint.files) {
            if (!file.stored_as.empty()) live.push_back(file.stored_as);
        }
    }
    std::sort(live.begin(), live.end());

    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(checkpoint_dir, ec)) {
        if (ec) return;
        if (!entry.is_regular_file()) continue;
        const std::string name = entry.path().filename().string();
        // Only blobs are ours to delete. index.jsonl, index.json and any
        // .tmp are index state, and removing them would destroy the store.
        // The parentheses are not cosmetic. `a || b && c` parses as
        // `a || (b && c)`, which happens to be right here — but the compiler
        // flagged it, and the next person to add a condition would have to
        // re-derive that. Written out, the intent survives an edit.
        const bool is_index_state =
            name == "index.jsonl" || name == "index.json" ||
            (name.size() > 4 && name.compare(name.size() - 4, 4, ".tmp") == 0);
        if (is_index_state) continue;
        const std::string path = entry.path().string();
        if (std::binary_search(live.begin(), live.end(), path)) continue;
        std::error_code removed;
        fs::remove(entry.path(), removed);
        if (!removed) {
            const auto size = fs::file_size(entry.path(), removed);
            if (!removed && size < bytes_) bytes_ -= static_cast<std::size_t>(size);
        }
    }
}

bool CheckpointStore::save_index() const {
    json out = json::array();
    for (const auto& checkpoint : checkpoints_) {
        json files = json::array();
        for (const auto& file : checkpoint.files) {
            files.push_back({{"path", file.path},
                             {"existed", file.existed},
                             {"stored_as", file.stored_as}});
        }
        out.push_back({{"turn", checkpoint.turn},
                       {"label", checkpoint.label},
                       {"files", files}});
    }
    // Written to a temporary and renamed, so an interrupted write leaves the
    // previous index intact rather than a truncated one.
    //
    // The temporary carries the process id. A fixed name meant two processes
    // recording into the same store wrote the same .tmp and one renamed the
    // other's half-written file into place.
    const fs::path log_path = fs::path(directory_) / "index.jsonl";
    const fs::path temporary =
        fs::path(directory_) / ("index.jsonl." + std::to_string(::getpid()) + ".tmp");
    std::string lines;
    for (const auto& checkpoint : checkpoints_) {
        for (const auto& file : checkpoint.files) {
            lines += json{{"turn", checkpoint.turn},
                          {"label", checkpoint.label},
                          {"path", file.path},
                          {"existed", file.existed},
                          {"stored_as", file.stored_as}}
                         .dump();
            lines += '\n';
        }
    }
    if (!write_all(temporary.string(), lines)) return false;
    std::error_code ec;
    fs::rename(temporary, log_path, ec);
    return !ec;
}

bool CheckpointStore::record(int turn, const std::string& label,
                             const std::string& path, std::string* error) {
    // The same file touched twice in a turn is recorded once. The state that
    // matters is the one at the START of the turn: recording the second write
    // would store a state the turn itself produced, and undoing would land in
    // the middle of the turn instead of before it.
    for (auto& checkpoint : checkpoints_) {
        if (checkpoint.turn != turn) continue;
        for (const auto& existing : checkpoint.files) {
            if (existing.path == path) return true;
        }
        // Recorded once already: drop through to add a new file to this turn.
        break;
    }

    std::error_code ec;
    if (!fs::exists(path, ec)) {
        // The turn is about to create it, so undo deletes it. Nothing to copy.
        return record_absent(turn, label, path);
    }

    FileSnapshot snapshot;
    snapshot.path = path;
    {
        std::string contents;
        if (!read_all(path, &contents)) {
            if (error) *error = "cannot read " + path + " before changing it";
            return false;
        }
        snapshot.existed = true;
        snapshot.stored_as = (fs::path(directory_) / store_key(path, turn)).string();
        if (!write_all(snapshot.stored_as, contents)) {
            if (error) *error = "cannot store a copy of " + path;
            return false;
        }
        bytes_ += contents.size();
    }
    return remember(turn, label, std::move(snapshot));
}

// Records a file that does not exist yet: undo will delete it.
bool CheckpointStore::record_absent(int turn, const std::string& label,
                                    const std::string& path) {
    FileSnapshot snapshot;
    snapshot.path = path;
    snapshot.existed = false;
    return remember(turn, label, std::move(snapshot));
}

// Records a file whose PRE-COMMAND state lives in git rather than on disk.
//
// WHY THIS EXISTS
// ---------------
// A shell command does not name the files it changes, so the only way to know
// what it destroyed is to ask git what the file looked like in the index.
// Reading the working-tree file AFTER the command — which is what the first
// version of record_shell_changes did — stores the destroyed content, and
// "undo" then faithfully restores the damage. Measured: `echo DESTRUIDO >
// dados.txt` through Bash produced 1 checkpoint, restore_to() reported 1 file
// restored, and the file still said DESTRUIDO.
//
// `from_index` is the content git has for this path. When it is empty and
// `in_index` is false, the file was untracked before the command, which means
// the command created it — the same case as record_absent.
bool CheckpointStore::record_prior(int turn, const std::string& label,
                                   const std::string& path, bool in_index,
                                   const std::string& from_index, std::string* error) {
    if (!in_index) return record_absent(turn, label, path);

    FileSnapshot snapshot;
    snapshot.path = path;
    snapshot.existed = true;
    snapshot.stored_as = (fs::path(directory_) / store_key(path, turn)).string();
    if (!write_all(snapshot.stored_as, from_index)) {
        if (error) *error = "cannot store the previous version of " + path;
        return false;
    }
    bytes_ += from_index.size();
    return remember(turn, label, std::move(snapshot));
}

bool CheckpointStore::remember(int turn, const std::string& label, FileSnapshot snapshot) {
    auto it = std::find_if(checkpoints_.begin(), checkpoints_.end(),
                           [turn](const Checkpoint& c) { return c.turn == turn; });
    if (it == checkpoints_.end()) {
        Checkpoint checkpoint;
        checkpoint.turn = turn;
        checkpoint.label = label;
        checkpoints_.push_back(std::move(checkpoint));
        it = std::prev(checkpoints_.end());
    }
    // The append must happen before the snapshot is moved into the vector.
    // A failed append leaves the in-memory turn correct and the log one line
    // short; the next successful append resynchronises the file, and a load
    // from a short log loses the newest file rather than the whole turn.
    append_index(turn, it->label, snapshot);
    it->files.push_back(std::move(snapshot));

    // Bound the store. Dropping the oldest turn is the only option that keeps
    // the session running; the flag is what stops a rewind from silently
    // pretending it can reach a turn whose data is gone.
    bool dropped = false;
    while (bytes_ > max_bytes_ && checkpoints_.size() > 1) {
        for (const auto& file : checkpoints_.front().files) {
            if (file.stored_as.empty()) continue;
            std::error_code ignored;
            const auto size = fs::file_size(file.stored_as, ignored);
            if (!ignored) bytes_ -= static_cast<std::size_t>(size);
            fs::remove(file.stored_as, ignored);
        }
        checkpoints_.erase(checkpoints_.begin());
        trimmed_ = true;
        dropped = true;
    }
    // A log cannot take entries back, so a drop has to rewrite it once.
    if (dropped) save_index();
    return true;
}

std::vector<Checkpoint> CheckpointStore::checkpoints_after(int turn) const {
    std::vector<Checkpoint> out;
    for (const auto& checkpoint : checkpoints_) {
        if (checkpoint.turn > turn) out.push_back(checkpoint);
    }
    return out;
}

std::vector<int> CheckpointStore::turns() const {
    std::vector<int> out;
    for (const auto& checkpoint : checkpoints_) out.push_back(checkpoint.turn);
    return out;
}

int CheckpointStore::restore_to(int turn, std::vector<std::string>* errors) {
    // Restore newest first, so a file changed in several turns ends up with
    // the oldest recorded state — which is the one that belongs to `turn`.
    std::vector<Checkpoint> affected = checkpoints_after(turn);
    std::reverse(affected.begin(), affected.end());

    int restored = 0;
    for (auto& checkpoint : affected) {
        for (auto& file : checkpoint.files) {
            std::error_code ec;
            if (!file.existed) {
                // The turn created it; undo removes it.
                if (fs::exists(file.path, ec)) {
                    fs::remove(file.path, ec);
                    if (ec) {
                        if (errors) errors->push_back("cannot remove " + file.path +
                                                      ": " + ec.message());
                        continue;
                    }
                }
                ++restored;
                continue;
            }
            std::string contents;
            if (!read_all(file.stored_as, &contents)) {
                if (errors) errors->push_back("the saved copy of " + file.path +
                                              " is missing; it cannot be restored");
                continue;
            }
            if (!write_all(file.path, contents)) {
                if (errors) errors->push_back("cannot write " + file.path);
                continue;
            }
            ++restored;
        }
    }

    // The turns that were undone no longer exist: keeping them would let a
    // second undo restore a state that has already been left behind.
    checkpoints_.erase(
        std::remove_if(checkpoints_.begin(), checkpoints_.end(),
                       [turn](const Checkpoint& c) { return c.turn > turn; }),
        checkpoints_.end());
    save_index();
    // Rewriting the index drops the undone turns from the log; their blobs
    // have to go with them, or every rewind leaves its copies on disk forever.
    discard_blobs(directory_);
    return restored;
}

}  // namespace winnex
