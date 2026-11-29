// foundation.hpp — project instructions the agent obeys.
//
// WHY A JSON FILE AND NOT A MARKDOWN FILE
// ---------------------------------------
// The foundation is prose for a human and a model: readable, and impossible to
// enforce. `winnex_foundation.json` carries the same instructions plus the
// parts that must be *checked* rather than hoped for — which commands are
// forbidden, which paths may be written, what the project considers done.
//
// The shape is deliberately a superset of what a markdown file can express:
// every rule that can be machine-checked is a field, and free prose lives in
// one field that is appended to the system prompt.
//
// WHAT IT IS NOT
// --------------
// Not a sandbox. A rule here is enforced by the tools that read it. A command
// pattern that cannot be matched exactly is advisory, and the file says so by
// putting it under `instructions` rather than under `deny_commands`.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_FOUNDATION_HPP
#define WINNEX_FOUNDATION_HPP

#include <string>
#include <vector>

namespace winnex {

struct Foundation {
    //: Free prose appended to the system prompt. The successor to the body of
    //: of this file: what the project is, how it is laid out, what conventions
    //: it holds to. Not enforced — the model is asked to follow it.
    std::string instructions;

    //: Shell commands that must never run. Matched as a prefix of the command
    //: after trimming, because that is the part a caller can be sure of:
    //: `rm -rf` as a prefix catches `rm -rf /` and cannot be tricked by adding
    //: arguments.
    std::vector<std::string> deny_commands;

    //: Tools that must not run in this project, regardless of the CLI flags.
    //: The project's rule wins over the session's: a script that passes
    //: `--allowed Bash` does not override a repository that forbids it.
    std::vector<std::string> deny_tools;

    //: Paths that may be written, as prefixes. Empty means "the working
    //: directory". A path here is still inside the sandbox root; this narrows,
    //: it does not widen.
    std::vector<std::string> writable_paths;

    //: Commands the project uses to check itself, run by the agent before it
    //: says a task is done. Each is a shell command; a non-zero exit is a
    //: failure the agent must report.
    std::vector<std::string> verify_commands;

    //: Where the agent does its work. This is the field that decides whether a
    //: project dirties the machine it runs on.
    //:
    //:   container  (DEFAULT for a project) a disposable container, mounted
    //:              only at the project directory. The agent is root inside and
    //:              the container is the boundary. The machine is untouched:
    //:              no packages installed on it, no ~/.cache filled by a build,
    //:              no /usr/local/bin entry the user did not ask for. This is
    //:              the day-to-day mode, and the reason this exists.
    //:
    //:   device     the machine itself, under bwrap and the allowed root. For
    //:              work that needs the real hardware: a GPU, a serial port, a
    //:              service already installed, a build against local headers.
    //:              Faster (no container to start) and riskier.
    //:
    //:   remote     another machine, reached over SSH. The agent's commands run
    //:              there; the project directory is synced or mounted. For a
    //:              big build, a different architecture, or a machine the user
    //:              does not want to run anything on.
    //:
    //:   plan       read-only investigation that ends in a plan; nothing runs.
    //:
    //: WHERE THE DEFAULT COMES FROM
    //: ----------------------------
    //: The INSTALL defaults to device: the binary is a local tool and a user
    //: who has not started a project yet is on their own machine.
    //:
    //: A DIRECTORY defaults to container: the first time the agent runs in a
    //: project without a winnex_foundation.json, one is created, and it says
    //: container. That is the opposite of what a directory does without it —
    //: A session without a foundation leaves whatever the machine has. The default
    //: that protects the machine is the one a user has to opt OUT of, not into.
    std::string mode = "container";

    //: For mode = "remote": how to reach the other machine.
    //: `remote_host` is anything ssh accepts (user@host, a Host alias from
    //: ~/.ssh/config, an IP). `remote_dir` is where the work happens there.
    //: Empty host with mode = "remote" is a configuration error, reported.
    std::string remote_host;
    std::string remote_dir;
    //: Extra ssh arguments, for a key or a port: "-i ~/.ssh/key -p 2222".
    std::string remote_ssh_args;

    //: For mode = "container": the image the environment runs.
    std::string container_image;

    //: Plugin directories to load, relative to the project. This is how a
    //: project ships its own tools: the container runner in this repository is
    //: one, and it is loaded from here rather than from a command-line flag.
    std::vector<std::string> plugin_dirs;

    //: Where this file was read from, for the report. Empty when no file was
    //: found and the defaults are in effect.
    std::string source_path;

    bool empty() const {
        return instructions.empty() && deny_commands.empty() && deny_tools.empty() &&
               writable_paths.empty() && verify_commands.empty() &&
               plugin_dirs.empty();
    }
};

// Writes a default winnex_foundation.json into `directory` when none exists.
//
// WHY THIS EXISTS
// ---------------
// The foundation is this project's instruction file: it tells the agent how to
// work in this directory. A machine-wide config runs on the machine and
// leaves what it leaves. Here the file is created on first use and its default
// mode is CONTAINER — a directory that has said nothing yet gets the setting
// that does not dirty the machine, and a user who wants the real hardware opts
// into device explicitly.
//
// Returns true when a file was written, false when one was already there (or
// could not be). `created_path` receives where it was written.
bool write_default_foundation(const std::string& directory, bool force,
                              std::string* created_path, std::string* error);

// Loads the foundation for `directory`.
//
// Lookup order, first match wins:
//   1. $WNNEX_FOUNDATION (an explicit path, for scripts and tests)
//   2. <directory>/winnex_foundation.json
//   3. <directory>/.winnex/foundation.json
//
// A file that exists but does not parse is an ERROR, not a silent fallback to
// defaults: a project that forbids `rm -rf` and has a typo in its foundation
// would otherwise run unguarded while reporting itself as guarded.
bool load_foundation(const std::string& directory, Foundation* foundation,
                     std::vector<std::string>* errors);

// Renders the foundation as the block appended to the system prompt. Empty
// string when there is nothing to say.
std::string foundation_prompt(const Foundation& foundation);

}  // namespace winnex

#endif  // WINNEX_FOUNDATION_HPP
