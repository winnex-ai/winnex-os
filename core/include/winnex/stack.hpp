// stack.hpp — the four layers, and what each one is allowed to touch.
//
// THE SHAPE
// ---------
// The stick boots into SOURCE. Everything after that is built on top of it, and
// each layer may reach the ones below but never the ones above:
//
//     source     the booted system. The stick itself. PROTECTED.
//                Read-only from the agent's point of view. It holds the binary,
//                the config, the audit log and the key. If this layer can be
//                written, everything above it is a costume: an agent that can
//                rewrite its own binary or its own audit is not auditable.
//
//     environment   Terraform's idea. One isolated network, no gateway, a state
//                file that says what exists. Belongs to one project.
//
//     service     Kubernetes' idea. A named workload inside an environment,
//                with its own image, command and caps, reachable by name from
//                other services in the same environment and from nowhere else.
//
//     container   Docker's idea. What actually runs. Never addressed directly:
//                it is created and removed by the service layer.
//
// WHY THIS ORDER AND NOT THE REVERSE
// ----------------------------------
// Because trust flows down. A service may not widen its own caps, an
// environment may not mount the source partition, and the source may not be
// changed by anything it started. Each layer only ever subtracts freedom from
// the one above it, so the total freedom of a container is the intersection of
// every rule on the path — never the union.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_STACK_HPP
#define WINNEX_STACK_HPP

#include <string>
#include <vector>

namespace winnex {

// Which layer produced a resource. Carried into the label so a cleanup can name
// what it is removing, and so a container that claims to be a service can be
// checked against the layer that made it.
enum class Layer { Source, Environment, Service, Container };

const char* layer_name(Layer layer);

// What the source layer refuses to let anything write.
//
// The list is short and absolute: the binary, the config, the plugins, and the
// audit log. Everything else on a live system is either a mount point or
// rebuilt at boot.
struct SourceGuard {
    std::vector<std::string> protected_paths;

    // The default guard for a booted stick.
    static SourceGuard for_boot();

    // True when `path` is protected, with `reason` naming the rule.
    // Resolution is on the canonical path, so a symlink or ".." does not slip
    // past it — the same reasoning resolve_path uses for the working root.
    bool protects(const std::string& path, std::string* reason) const;
};

// One workload inside an environment.
struct ServiceSpec {
    //: Unique within the environment; also the DNS name the other services use.
    std::string name;
    std::string image;
    //: Empty means the image's own entrypoint.
    std::string command;
    //: Ports the service LISTENS on inside the network. Not published to the
    //: host: a service is reachable by name from its environment, and that is
    //: the whole point of the environment.
    std::vector<int> ports;
    //: Volumes, as "host:container" or just "name" for a named volume.
    std::vector<std::string> volumes;
    //: Extra capabilities. Added to the fixed minimal set, never replacing it.
    std::vector<std::string> caps;
    std::string memory = "512m";
    int cpus = 1;
    int pids_limit = 256;
    //: Replicas. More than one is a horizontal scale-out of the same service.
    int replicas = 1;
};

// The services that make up one environment, and the environment they belong
// to. This is the file a user edits to build something — the Lego box.
struct StackSpec {
    std::string environment;
    std::vector<ServiceSpec> services;

    // Reads a stack description from a JSON file.
    //
    // A file that does not parse is an error, not an empty stack: silently
    // starting nothing is how a user waits for a service that was never asked
    // for.
    static bool from_file(const std::string& path, StackSpec* spec, std::string* error);
};

// Brings every service up, converging rather than duplicating.
//
// Returns the names of what it created. A service that fails is reported with
// its log and the rest continue: one broken Lego brick must not stop the build,
// and the user needs to see which brick it was.
bool stack_up(const StackSpec& spec, const SourceGuard& guard, std::vector<std::string>* created,
              std::vector<std::string>* errors);

// Removes every service of `environment`, by label, and nothing else.
bool stack_down(const std::string& environment, std::string* error);

// What is running in an environment, one line per container.
std::string stack_status(const std::string& environment);

}  // namespace winnex

#endif  // WINNEX_STACK_HPP
