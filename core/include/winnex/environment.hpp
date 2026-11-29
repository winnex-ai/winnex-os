// environment.hpp — a declarative, isolated environment for the agent.
//
// WHAT THIS IS, AND WHAT IT IS NOT
// --------------------------------
// This is the idea behind Terraform and Kubernetes, implemented in this
// repository's own terms because the tools themselves are not available and
// would be the wrong dependency for a 1.3 MB binary that has to boot from a
// stick:
//
//   * DECLARATIVE (Terraform's central idea): the caller describes the
//     environment it wants — name, image, memory, mount, upstream — and this
//     code makes it exist. It does not record a sequence of commands to replay.
//
//   * STATE (Terraform's other central idea): what was created is written to a
//     state file next to the environment, so `down` removes exactly what this
//     session made and nothing else. A shell script that greps for container
//     names is guessing; state is knowing.
//
//   * NAMESPACE ISOLATION (Kubernetes' central idea): each environment gets its
//     own bridge network with no gateway. Containers on it reach each other by
//     name and nothing beyond. There is no route to drop because there is no
//     route, which is a stronger statement than a firewall rule.
//
//   * RECONCILIATION: `up` on an environment that already exists converges it
//     rather than failing or duplicating. That property is what makes `up` safe
//     to run twice, and it is the one every operator relies on.
//
// WHY A STICK NEEDS THIS AT ALL
// -----------------------------
// A stick is plugged into a machine that is not yours. The environment is what
// keeps that machine out of reach, and the state file is what lets the stick be
// unplugged without leaving containers behind on a stranger's computer.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_ENVIRONMENT_HPP
#define WINNEX_ENVIRONMENT_HPP

#include <cstddef>
#include <string>
#include <vector>

namespace winnex {

// What the caller wants. Every field has a default that is safe on a machine
// that does not belong to the user.
struct EnvironmentSpec {
    //: Identifies the environment, and is the Docker network label.
    std::string name = "winnex-env";

    //: Image the agent runs.
    std::string image = "winnex-code-cpp:xy";

    //: Host directory mounted at /work.
    std::string project_dir = ".";

    //: Extra host directories mounted READ-ONLY at the same path.
    //:
    //: An attachment lives outside the project on purpose (it is the visitor's
    //: data, not the corpus), and the bubblewrap path has always mounted those
    //: roots. The container did not, so a `.xlsx` the visitor attached came
    //: back as "the path does not exist" from inside the box.
    //:
    //: MEASURED 2026-11-18: an agent asked about an attached spreadsheet spent
    //: every turn trying host paths that the container could not see, and the
    //: answer was that the file had been "cleaned up". Read-only because an
    //: attachment is not a write surface.
    std::vector<std::string> extra_roots;

    //: Upstream the model endpoint forwards to. Empty means no forwarder: the
    //: network then has nothing out there at all, and the agent cannot reach a
    //: model. Useful for a task that needs no model.
    std::string endpoint_url;

    //: Caps. A runaway build ends the container, not the machine.
    std::string memory = "4g";
    int cpus = 2;
    int pids_limit = 512;

    //: Where the state file lives. Empty means <project>/.winnex/environment.
    std::string state_dir;

    //: Keep the container running after the command finishes. False is the
    //: default because a stick must not leave work running on a stranger's
    //: machine.
    bool keep_running = false;
};

// What exists, as this code created it. Written to and read from the state
// file; the fields are the identity of what has to be removed later.
struct EnvironmentState {
    std::string name;
    std::string network;
    std::string agent_container;
    std::string endpoint_container;
    std::string project_dir;
    bool running = false;
};

// True when Docker answers. Every operation below needs it, and the caller
// deserves one clear answer instead of an error from the middle of a launch.
bool docker_available(std::string* detail);

// Brings the environment into existence, or converges an existing one.
//
// Returns true and fills `state` on success. On failure `error` names the step
// that failed and what was left behind, because a half-created environment on
// somebody else's machine is exactly what must not be silently abandoned.
bool environment_up(const EnvironmentSpec& spec, EnvironmentState* state, std::string* error);

// Removes what `state` says this code created, and nothing else.
bool environment_down(const EnvironmentState& state, std::string* error);

// Reads the state file, if one exists. A state file that does not parse is
// reported rather than ignored: guessing at what to remove is how a cleanup
// removes the wrong thing.
bool environment_state_load(const EnvironmentSpec& spec, EnvironmentState* state,
                            std::string* error);

// True when `state` describes containers that still exist.
bool environment_is_up(const EnvironmentState& state);

// The full path of the state file for `spec`.
std::string environment_state_path(const EnvironmentSpec& spec);

}  // namespace winnex

#endif  // WINNEX_ENVIRONMENT_HPP
