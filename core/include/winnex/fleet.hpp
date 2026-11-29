// fleet.hpp — instances: one controller, and everything below it.
//
// WHY "INSTANCE" AND NOT "MACHINE"
// --------------------------------
// A machine is one kind of thing this controller operates, and it is not the
// interesting one. What the controller actually manages is a TREE of things it
// can reach: a machine over ssh, a container inside that machine, a service
// inside that container. They differ in how they are accessed, not in what the
// controller does with them — get in, run something, report what happened.
//
// Naming the type after the widest case is what makes a fleet tool unable to
// grow past machines. A name that covers every level is what lets the levels be
// added one at a time.
//
// THE SHAPE
// ---------
//
//   controller                        this process, the root
//     └── machine   "build-box"       reached by ssh
//           └── container "dev"       reached by docker exec on that machine
//
// Each instance names its PARENT. An operation on an instance is composed: to
// run inside "dev", the controller ssh's to "build-box" and runs docker there.
// The composition is data — a parent name — not a special case in the code.
//
// WHAT IS HONEST ABOUT THIS VERSION
// ---------------------------------
// The tree is TWO levels deep in practice: controller → machine → container.
// There is no arbitrary recursion, and pretending there is would be a comment
// that lies. The parent field exists, is validated (a parent must be known, and
// cycles are refused), and is used to compose the access path — which is the
// part that has to be right before depth matters.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_FLEET_HPP
#define WINNEX_FLEET_HPP

#include <string>
#include <vector>

namespace winnex {

// What an instance is, which decides how it is reached and what it can hold.
enum class InstanceKind {
    Machine,    // a host, reached by ssh
    Container,  // runs inside a machine, reached with docker exec there
    Service,    // runs inside a container; used by the stack layer
};

const char* instance_kind_name(InstanceKind kind);

// One thing the controller can operate.
struct Instance {
    //: Unique within the inventory, and the name a parent refers to.
    std::string name;
    InstanceKind kind = InstanceKind::Machine;

    //: For a machine: what ssh accepts (user@host, an IP, a ~/.ssh/config
    //: alias). Empty for a container, which is reached through its parent.
    std::string host;

    //: The parent's name. Empty means the controller itself.
    std::string parent;

    //: Where the work happens.
    //:   machine:   the directory on that host. Empty means the home directory.
    //:   container: the directory inside the container. Empty means /work.
    std::string directory;

    //: machine:   "container" (default) or "device" — where the agent works
    //:            once it has been reached.
    //: container: the image to run.
    std::string mode = "container";
    std::string image = "winnex-code-cpp:xy";

    //: Extra ssh arguments for this instance's machine.
    std::string ssh_args;
};

// The controller's identity: one key, generated here, used everywhere.
struct ControllerKey {
    std::string private_path;
    std::string public_path;
    //: True when this call created the key, false when it already existed.
    bool created = false;
};

// Generates the controller's key if it is not there, and returns its paths.
//
// ed25519, no passphrase: the controller is a machine, and a key that needs a
// human to type something is a key that cannot be used by a scheduled run. The
// private key is written 0600 and never printed, never copied into a report and
// never sent anywhere — it is the one secret the whole tree trusts.
bool controller_key_ensure(const std::string& directory, ControllerKey* key, std::string* error);

// The public line, for installing on a machine with `fleet trust`.
bool controller_key_public(const ControllerKey& key, std::string* line, std::string* error);

// Copies the controller's public key to a machine's authorized_keys.
bool machine_trust(const Instance& machine, const ControllerKey& key, std::string* error);

// The inventory: a JSON file that a human edits and a program reads.
//
//   {
//     "instances": [
//       { "name": "build-box", "kind": "machine", "host": "root@10.0.0.10",
//         "directory": "/srv/app", "mode": "container" },
//       { "name": "dev", "kind": "container", "parent": "build-box",
//         "image": "winnex-code-cpp:xy" }
//     ]
//   }
//
// `kind` is machine or container. A machine names a host; a container names its
// PARENT, which is what makes the tree. The order does not matter — a container
// may be listed before the machine it lives on — because the tree is resolved
// after the whole file is read.
//
// JSON and not line-per-instance: an instance has more fields than a line can
// carry without a grammar, and a hand-rolled grammar in a config file is where
// quoting bugs live. The file is edited by a person and parsed by the JSON
// library this project already links.
//
// An inventory that does not resolve (an unknown parent, a cycle, two instances
// with one name, a container with no parent) is an ERROR, not an empty fleet: a
// controller that thinks it has nothing to do reports success while doing
// nothing.
bool fleet_load(const std::string& path, std::vector<Instance>* instances, std::string* error);

// Looks up an instance by name. Null when absent.
const Instance* fleet_find(const std::vector<Instance>& instances, const std::string& name);

// The chain from the controller down to `name`, root first.
//
// Returns false when the name is unknown or the chain is broken — which cannot
// happen for a loaded inventory, and is checked anyway because a hand-built
// list can reach this function.
bool instance_chain(const std::vector<Instance>& instances, const std::string& name,
                    std::vector<const Instance*>* chain, std::string* error);

// Builds the shell command that reaches `name` and runs `command` there.
//
// This is where the tree becomes real: a container's command is wrapped in a
// docker exec ON its parent machine, which is itself wrapped in ssh. The
// composition is derived from the chain, so adding a level later means adding a
// wrapper here, not a branch in every caller.
bool instance_command(const std::vector<Instance>& instances, const Instance& target,
                      const ControllerKey& key, const std::string& command,
                      std::string* out, std::string* error);

// Runs one command on one instance, through the controller key.
int instance_run(const std::vector<Instance>& instances, const Instance& target,
                 const ControllerKey& key, const std::string& command, std::string* output);

// One result, kept with the instance it belongs to.
struct InstanceResult {
    std::string name;
    std::string kind;
    std::string target;   // host, or parent for a container
    bool ok = false;
    std::string output;
};

// Applies one command to many instances, in parallel up to `workers`.
//
// WHY PARALLEL IS NOT OPTIONAL AT SCALE
// -------------------------------------
// A thousand instances at two seconds of round-trip each is thirty-three minutes
// serially, and every one of those minutes is a minute a failure goes unnoticed.
// The worker count is capped because the failure mode of unbounded parallelism
// is a controller that exhausts its own file descriptors.
std::vector<InstanceResult> fleet_apply(const std::vector<Instance>& instances,
                                        const std::vector<const Instance*>& targets,
                                        const ControllerKey& key, const std::string& command,
                                        int workers = 16);

// The same, but running the agent itself on each target.
//
// `mode` decides what happens there: container means the agent installs its own
// environment on that instance and works inside it, device means it works on the
// instance. That is the escalation: the controller reaches an instance, and the
// instance contains what the agent does.
std::vector<InstanceResult> fleet_run_agent(const std::vector<Instance>& instances,
                                            const std::vector<const Instance*>& targets,
                                            const ControllerKey& key, const std::string& task,
                                            int workers = 16);

// A report a human reads: one line per instance, failures first.
std::string render_fleet_report(const std::vector<InstanceResult>& results);

// The tree, as text. Used by `fleet tree` and by the report that proves the
// hierarchy resolved the way the inventory said.
std::string render_fleet_tree(const std::vector<Instance>& instances);

}  // namespace winnex

#endif  // WINNEX_FLEET_HPP
