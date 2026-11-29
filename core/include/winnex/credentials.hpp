// credentials.hpp — where the key and the endpoint are kept between runs.
//
// WHY A FILE AND NOT ONLY ENVIRONMENT VARIABLES
// ---------------------------------------------
// An environment variable is the right place for a script and the wrong place
// for a person: it is lost when the shell closes, and setting it means knowing
// which variable name this particular build reads. `winnex-code key <key>`
// writes it once, and the next run finds it.
//
// WHY NOTHING HERE NAMES A PROVIDER
// ---------------------------------
// The agent speaks one protocol (the Anthropic Messages wire format) and every
// provider that speaks it works the same way: a base URL, a model name, a key.
// Putting "deepseek" in the default would be a lie the first time someone
// points it at Anthropic, Moonshot or a local model — and it would make the
// error message name the wrong thing.
//
// The default endpoint is a starting point, not a claim. `winnex-code key`,
// `winnex-code endpoint`, `winnex-code model` set each part, and the file they
// write is plain KEY=VALUE that a user can read and edit.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_CREDENTIALS_HPP
#define WINNEX_CREDENTIALS_HPP

#include <string>

namespace winnex {

// Where the credentials live. $WNNEX_CONFIG if set, else
// $XDG_CONFIG_HOME/winnex-code/credentials, else ~/.config/winnex-code/.
std::string credentials_path();

// What is stored. Every field is optional: an absent key falls back to the
// environment, and an absent endpoint falls back to the default.
struct Credentials {
    std::string api_key;
    std::string base_url;
    std::string model;

    bool empty() const { return api_key.empty() && base_url.empty() && model.empty(); }
};

// Reads the file. A missing file is an empty result, not an error: a first run
// has no file yet.
bool credentials_load(const std::string& path, Credentials* out, std::string* error);

// Sets one field and writes the file back, keeping everything else.
//
// The file is created with mode 0600 — a key readable by other users on a
// shared machine is a key that leaks without anyone doing anything wrong.
// On a filesystem that cannot do permissions the write still succeeds; the
// caller is told.
bool credentials_set(const std::string& path, const std::string& field,
                     const std::string& value, std::string* error);

// Removes the file. Returns false when there was nothing to remove.
bool credentials_clear(const std::string& path, std::string* error);

// The endpoint to use when nothing was configured.
//
// Deliberately a public, well-documented Anthropic-compatible endpoint rather
// than a vendor name: the field is "where the protocol lives", and the user
// changes it with `winnex-code endpoint`.
const char* default_base_url();

// The model to ask for when nothing was configured. Empty means "whatever the
// endpoint defaults to", which is the honest answer when this build cannot know.
const char* default_model();

// Renders the credential block for a report, with the key MASKED. Never
// returns the key itself: this output ends up in terminals, logs and issues.
std::string render_credentials(const Credentials& credentials, const std::string& path);

}  // namespace winnex

#endif  // WINNEX_CREDENTIALS_HPP
