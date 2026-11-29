// session.hpp — saving and resuming a conversation between process runs.
//
// The agent is invoked once per step, so a task of three steps is three
// processes. Continuity has to survive that, which means the conversation is
// written to disk and read back.
//
// The format is line-delimited JSON, one message per line, so a session that
// was interrupted mid-write loses at most the last line instead of the whole
// file. That matters because the failure mode it protects against is a
// killed process, not a corrupt disk.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_SESSION_HPP
#define WINNEX_SESSION_HPP

#include <string>
#include <vector>

#include "winnex/message.hpp"

namespace winnex {

struct SessionState {
    std::vector<Message> messages;
    //: Cumulative usage across every process that contributed.
    long long input_tokens = 0;
    long long output_tokens = 0;
    long long cache_read_tokens = 0;
    long long cache_creation_tokens = 0;

    bool empty() const { return messages.empty(); }
};

// Default location: $WNNEX_SESSION_DIR, else ~/.winnex-agent/sessions.
std::string default_session_dir();

// Path of the file holding `id`. The id is sanitised to [A-Za-z0-9._-] so a
// caller passing a task name cannot escape the directory, and a short digest
// of the original id is appended so that two different ids cannot collide on
// the same file.
std::string session_path(const std::string& id);

// Loads a session, or an empty state when the file does not exist. A file
// that exists but cannot be parsed is an error: silently starting over would
// discard the conversation the caller asked to continue.
SessionState load_session(const std::string& id);

// Writes the session atomically: a temporary file then a rename, so a crash
// during the write never leaves a half-written session in place.
void save_session(const std::string& id, const SessionState& state);

// Removes a session file if present.
void delete_session(const std::string& id);

}  // namespace winnex

#endif  // WINNEX_SESSION_HPP
