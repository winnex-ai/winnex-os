// fleet.cpp — the tree, the key, and the composition that makes depth real.

#include "winnex/fleet.hpp"
#include "winnex/tools.hpp"   // run_command

#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <fstream>
#include <sstream>
#include <thread>

#include <nlohmann/json.hpp>

namespace fs = std::filesystem;
using nlohmann::json;

namespace winnex {
namespace {

// Quotes one argument for a POSIX shell. Hosts, paths and tasks all travel
// through ssh, where a space would split an argument and a quote would end one.
std::string shell_arg(const std::string& text) {
    std::string out = "'";
    for (char c : text) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

std::string trim(const std::string& text) {
    const std::size_t first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    const std::size_t last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

// The ssh prefix for a machine. Shared by every level so an unreachable host
// fails identically wherever it is reached from.
std::string ssh_prefix(const Instance& machine, const ControllerKey& key) {
    std::string command = "ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new"
                          " -o ConnectTimeout=10 -i " +
                          shell_arg(key.private_path) + " ";
    if (!machine.ssh_args.empty()) command += machine.ssh_args + " ";
    command += shell_arg(machine.host);
    return command;
}

}  // namespace

const char* instance_kind_name(InstanceKind kind) {
    switch (kind) {
        case InstanceKind::Machine: return "machine";
        case InstanceKind::Container: return "container";
        case InstanceKind::Service: return "service";
    }
    return "unknown";
}

bool controller_key_ensure(const std::string& directory, ControllerKey* key, std::string* error) {
    std::error_code ec;
    fs::create_directories(directory, ec);
    if (ec) {
        if (error) *error = "cannot create " + directory + ": " + ec.message();
        return false;
    }

    key->private_path = (fs::path(directory) / "controller_key").string();
    key->public_path = key->private_path + ".pub";
    key->created = false;

    if (fs::exists(key->private_path, ec)) {
        // An existing key is used, never regenerated: regenerating it would
        // silently cut the controller off from every machine it had already
        // trusted.
        if (fs::exists(key->public_path, ec)) return true;
        const auto derived = run_command(
            "ssh-keygen -y -f " + shell_arg(key->private_path) + " > " +
                shell_arg(key->public_path) + " 2>&1",
            "/", 30);
        if (derived.exit_code != 0) {
            if (error) *error = "the key exists but its public half is missing and could "
                                "not be derived: " + derived.text.substr(0, 200);
            return false;
        }
        return true;
    }

    const auto made = run_command(
        "ssh-keygen -t ed25519 -N '' -C 'winnex-code controller' -f " +
            shell_arg(key->private_path) + " 2>&1",
        "/", 60);
    if (made.exit_code != 0) {
        if (error) *error = "ssh-keygen failed: " + made.text.substr(0, 300);
        return false;
    }

    ::chmod(key->private_path.c_str(), S_IRUSR | S_IWUSR);
    key->created = true;
    return true;
}

bool controller_key_public(const ControllerKey& key, std::string* line, std::string* error) {
    std::ifstream input(key.public_path);
    if (!input) {
        if (error) *error = "cannot read " + key.public_path;
        return false;
    }
    std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    *line = trim(text);
    if (line->empty()) {
        if (error) *error = key.public_path + " is empty";
        return false;
    }
    return true;
}

bool machine_trust(const Instance& machine, const ControllerKey& key, std::string* error) {
    if (machine.kind != InstanceKind::Machine) {
        if (error) *error = machine.name + " is not a machine";
        return false;
    }
    if (machine.host.empty()) {
        if (error) *error = machine.name + " has no host";
        return false;
    }

    // ssh-copy-id rather than appending to authorized_keys over ssh: the first
    // copy is the one that cannot use the controller key, so it needs the
    // machine's own credential, and ssh-copy-id already handles that case.
    const std::string command =
        "ssh-copy-id -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -i " +
        shell_arg(key.public_path) + " " + (machine.ssh_args.empty() ? "" : machine.ssh_args + " ") +
        shell_arg(machine.host) + " 2>&1";

    const auto out = run_command(command, "/", 120);
    if (out.exit_code != 0) {
        if (error) {
            *error = "could not install the controller key on " + machine.host + ": " +
                     out.text.substr(0, 300);
        }
        return false;
    }
    return true;
}

bool fleet_load(const std::string& path, std::vector<Instance>* instances, std::string* error) {
    instances->clear();

    std::ifstream input(path);
    if (!input) {
        if (error) *error = "cannot read " + path;
        return false;
    }
    const json parsed = json::parse(input, nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded() || !parsed.is_object()) {
        if (error) *error = path + " is not a JSON object";
        return false;
    }
    if (!parsed.contains("instances") || !parsed["instances"].is_array()) {
        if (error) *error = path + " has no \"instances\" array";
        return false;
    }

    for (const auto& entry : parsed["instances"]) {
        if (!entry.is_object()) continue;
        Instance instance;
        instance.name = entry.value("name", "");
        if (instance.name.empty()) {
            if (error) *error = path + ": an instance has no name";
            return false;
        }

        const std::string kind = entry.value("kind", "machine");
        if (kind == "machine") {
            instance.kind = InstanceKind::Machine;
            instance.host = entry.value("host", "");
            if (instance.host.empty()) {
                if (error) *error = path + ": machine \"" + instance.name + "\" has no host";
                return false;
            }
            if (entry.contains("parent") && !entry["parent"].get<std::string>().empty()) {
                if (error) {
                    *error = path + ": machine \"" + instance.name +
                             "\" declares a parent; a machine is reached directly by ssh";
                }
                return false;
            }
        } else if (kind == "container") {
            instance.kind = InstanceKind::Container;
            instance.parent = entry.value("parent", "");
            if (instance.parent.empty()) {
                if (error) {
                    *error = path + ": container \"" + instance.name +
                             "\" has no parent — a container runs inside a machine, and "
                             "the parent is what says which one";
                }
                return false;
            }
            instance.image = entry.value("image", "winnex-code-cpp:xy");
        } else {
            if (error) *error = path + ": unknown kind \"" + kind + "\" for " + instance.name;
            return false;
        }

        instance.directory = entry.value("directory", "");
        instance.mode = entry.value("mode", "container");
        instance.ssh_args = entry.value("ssh_args", "");
        instances->push_back(std::move(instance));
    }

    if (instances->empty()) {
        if (error) *error = path + " lists no instances";
        return false;
    }

    // Two instances with one name make the tree ambiguous, and ambiguity in an
    // inventory is how an operation reaches the wrong machine.
    for (std::size_t i = 0; i < instances->size(); ++i) {
        for (std::size_t j = i + 1; j < instances->size(); ++j) {
            if ((*instances)[i].name == (*instances)[j].name) {
                if (error) *error = path + ": two instances named \"" + (*instances)[i].name + "\"";
                return false;
            }
        }
    }

    // Every parent must exist. Resolved after the whole file is read, so the
    // order in the file does not matter.
    for (const auto& instance : *instances) {
        if (instance.parent.empty()) continue;
        bool found = false;
        for (const auto& candidate : *instances) {
            if (candidate.name == instance.parent) {
                found = true;
                // A container's parent has to be a machine: the chain is
                // composed by running docker ON that machine.
                if (instance.kind == InstanceKind::Container &&
                    candidate.kind != InstanceKind::Machine) {
                    if (error) {
                        *error = path + ": container \"" + instance.name + "\" has parent \"" +
                                 instance.parent + "\", which is not a machine";
                    }
                    return false;
                }
                break;
            }
        }
        if (!found) {
            if (error) {
                *error = path + ": \"" + instance.name + "\" names parent \"" +
                         instance.parent + "\", which is not in the inventory";
            }
            return false;
        }
    }
    return true;
}

const Instance* fleet_find(const std::vector<Instance>& instances, const std::string& name) {
    for (const auto& instance : instances) {
        if (instance.name == name) return &instance;
    }
    return nullptr;
}

bool instance_chain(const std::vector<Instance>& instances, const std::string& name,
                    std::vector<const Instance*>* chain, std::string* error) {
    chain->clear();

    std::vector<const Instance*> reversed;
    std::string current = name;
    // Bounded by the inventory size: a cycle would otherwise spin forever, and
    // a hand-built list can contain one even though fleet_load refuses it.
    for (std::size_t depth = 0; depth <= instances.size(); ++depth) {
        const Instance* instance = fleet_find(instances, current);
        if (instance == nullptr) {
            if (error) *error = "unknown instance \"" + current + "\"";
            return false;
        }
        reversed.push_back(instance);
        if (instance->parent.empty()) break;
        current = instance->parent;
    }

    if (reversed.empty() || reversed.back()->parent != "") {
        if (error) *error = "the chain from \"" + name + "\" does not reach the controller";
        return false;
    }

    chain->assign(reversed.rbegin(), reversed.rend());
    return true;
}

bool instance_command(const std::vector<Instance>& instances, const Instance& target,
                      const ControllerKey& key, const std::string& command, std::string* out,
                      std::string* error) {
    std::vector<const Instance*> chain;
    if (!instance_chain(instances, target.name, &chain, error)) return false;

    // The tree becomes real here. The innermost command starts as the user's,
    // and each level wraps it in the way that level is reached:
    //
    //   machine   ssh host '<inner>'
    //   container docker exec <name> sh -c '<inner>'
    //
    // Composed from the chain, so a level added later means a wrapper here and
    // not a branch in every caller.
    std::string inner;
    if (!target.directory.empty()) {
        inner = "cd " + shell_arg(target.directory) + " && " + command;
    } else {
        inner = command;
    }

    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        const Instance* level = *it;
        if (level->kind == InstanceKind::Machine) {
            inner = ssh_prefix(*level, key) + " " + shell_arg(inner);
        } else if (level->kind == InstanceKind::Container) {
            // The container runs on the machine above it, so this wrapper sits
            // INSIDE the ssh wrapper — which is what iterating from the target
            // up and wrapping each level produces.
            std::string exec = "docker exec " +
                               (level->directory.empty() ? std::string() : "-w " +
                                    shell_arg(level->directory) + " ") +
                               shell_arg(level->name) + " /bin/sh -c " + shell_arg(inner);
            inner = exec;
        }
    }

    *out = inner;
    return true;
}

int instance_run(const std::vector<Instance>& instances, const Instance& target,
                 const ControllerKey& key, const std::string& command, std::string* output) {
    std::string composed;
    std::string error;
    if (!instance_command(instances, target, key, command, &composed, &error)) {
        if (output) *output = error;
        return 255;
    }

    const auto out = run_command(composed, "/", 600);
    if (output) *output = out.text;
    if (out.timed_out) return 124;
    return out.exit_code;
}

namespace {

std::vector<InstanceResult> apply_in_parallel(const std::vector<const Instance*>& targets,
                                              const std::function<int(const Instance&, std::string*)>& run,
                                              int workers) {
    std::vector<InstanceResult> results(targets.size());
    if (targets.empty()) return results;

    // Capped because the failure mode of unbounded parallelism is the
    // controller exhausting its own file descriptors, one per connection.
    const int count = std::max(1, std::min<int>(workers, static_cast<int>(targets.size())));
    std::atomic<std::size_t> next{0};

    auto worker = [&] {
        for (;;) {
            const std::size_t index = next.fetch_add(1);
            if (index >= targets.size()) return;
            const Instance& target = *targets[index];
            InstanceResult result;
            result.name = target.name;
            result.kind = instance_kind_name(target.kind);
            result.target = target.kind == InstanceKind::Machine ? target.host : target.parent;
            const int status = run(target, &result.output);
            result.ok = status == 0;
            results[index] = std::move(result);
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) pool.emplace_back(worker);
    for (auto& thread : pool) thread.join();

    return results;
}

}  // namespace

std::vector<InstanceResult> fleet_apply(const std::vector<Instance>& instances,
                                        const std::vector<const Instance*>& targets,
                                        const ControllerKey& key, const std::string& command,
                                        int workers) {
    return apply_in_parallel(
        targets,
        [&](const Instance& target, std::string* output) {
            return instance_run(instances, target, key, command, output);
        },
        workers);
}

std::vector<InstanceResult> fleet_run_agent(const std::vector<Instance>& instances,
                                            const std::vector<const Instance*>& targets,
                                            const ControllerKey& key, const std::string& task,
                                            int workers) {
    return apply_in_parallel(
        targets,
        [&](const Instance& target, std::string* output) {
            // The agent has to EXIST on the instance. Checked first, because
            // "winnex-code: not found" three layers deep reads as a broken
            // controller rather than a missing binary, and the fix is different.
            //
            // The check is also the honest answer to "what does the fleet
            // require": sshd, a shell, and this binary. It does not push the
            // binary over the wire — a controller that can install software on
            // every machine is a controller with a much larger blast radius
            // than one that can only run what is already there.
            // `command -v` alone is not enough: a non-interactive ssh session
            // does not read .bashrc, so a binary in ~/.local/bin exists and is
            // reported missing. Measured. The probe looks in the PATH, then in
            // the two places an unprivileged install lands.
            std::string probe;
            const int found = instance_run(
                instances, target, key,
                "command -v winnex-code >/dev/null 2>&1 || "
                "test -x \"$HOME/.local/bin/winnex-code\" || "
                "test -x /usr/local/bin/winnex-code",
                &probe);
            if (found != 0) {
                if (output) {
                    *output = "winnex-code is not installed on " + target.name +
                              ". The fleet runs the binary already there; it does not "
                              "push one. Install it with:\n"
                              "    winnex-code fleet run <inventory> "
                              "'<install command>' " + target.name;
                }
                return 127;
            }

            // The mode travels with the command, and the agent READS it: a
            // measured bug in the previous version was sending a variable
            // nothing consumed, so every instance silently used whatever its
            // foundation said. WNNEX_FORCE_MODE is now honoured by the agent and
            // validated there — an unknown value is refused, not ignored.
            // The binary is located, then invoked by the path that was found.
            // A non-interactive ssh session has a PATH that does not include
            // ~/.local/bin, so invoking it by name fails even after the probe
            // succeeded — measured, and the error was "winnex-code: command not
            // found" from a machine where it demonstrably existed.
            const std::string locate =
                "if command -v winnex-code >/dev/null 2>&1; then command -v winnex-code; "
                "elif test -x \"$HOME/.local/bin/winnex-code\"; then echo \"$HOME/.local/bin/winnex-code\"; "
                "elif test -x /usr/local/bin/winnex-code; then echo /usr/local/bin/winnex-code; "
                "else exit 127; fi";
            std::string binary;
            if (instance_run(instances, target, key, locate, &binary) != 0) {
                if (output) *output = "could not locate the winnex-code binary on " + target.name;
                return 127;
            }
            // The probe prints the path plus a newline; keep the first line.
            const std::size_t end = binary.find('\n');
            if (end != std::string::npos) binary = binary.substr(0, end);
            while (!binary.empty() && (binary.back() == '\r' || binary.back() == ' ')) binary.pop_back();
            if (binary.empty()) {
                if (output) *output = "the binary path came back empty from " + target.name;
                return 127;
            }

            // The remote agent needs the same credential the controller uses.
            // It travels in the command's environment, not in a file on the
            // remote machine: a controller that writes keys onto a thousand
            // machines has created a thousand places for them to leak.
            //
            // Quoted as a single argument so a key with a shell character in it
            // cannot become part of the command.
            std::string env_prefix;
            if (const char* api_key = std::getenv("WNNEX_API_KEY"); api_key && *api_key) {
                env_prefix += "WNNEX_API_KEY=" + shell_arg(api_key) + " ";
            }
            if (const char* base_url = std::getenv("WNNEX_BASE_URL"); base_url && *base_url) {
                env_prefix += "WNNEX_BASE_URL=" + shell_arg(base_url) + " ";
            }
            if (const char* model = std::getenv("WNNEX_MODEL"); model && *model) {
                env_prefix += "WNNEX_MODEL=" + shell_arg(model) + " ";
            }

            const std::string command = env_prefix + "WNNEX_FORCE_MODE=" + target.mode + " " +
                                        shell_arg(binary) + " " + shell_arg(task) + " 2>&1";
            return instance_run(instances, target, key, command, output);
        },
        workers);
}

std::string render_fleet_report(const std::vector<InstanceResult>& results) {
    std::size_t failed = 0;
    for (const auto& result : results) {
        if (!result.ok) ++failed;
    }

    std::string out;
    out += "  " + std::to_string(results.size() - failed) + " ok, " +
           std::to_string(failed) + " failed, " + std::to_string(results.size()) + " total\n";

    // Failures first: a report where the failures are at the bottom is a report
    // a person scrolls past.
    for (const auto& result : results) {
        if (result.ok) continue;
        out += "  FAIL " + result.name + " [" + result.kind + "] (" + result.target + ")\n";
        std::istringstream lines(result.output);
        std::string line;
        int shown = 0;
        while (std::getline(lines, line) && shown < 3) {
            if (line.empty()) continue;
            out += "       " + line + "\n";
            ++shown;
        }
    }
    return out;
}

std::string render_fleet_tree(const std::vector<Instance>& instances) {
    std::string out = "controller\n";

    // Machines first, then the containers under each. Two passes rather than a
    // recursive walk: the tree is two levels and a recursion would suggest a
    // depth this version does not have.
    for (const auto& machine : instances) {
        if (machine.kind != InstanceKind::Machine) continue;
        out += "  +-- " + machine.name + "  [" + machine.host + "]" +
               (machine.directory.empty() ? "" : "  " + machine.directory) +
               "  " + machine.mode + "\n";

        for (const auto& container : instances) {
            if (container.kind != InstanceKind::Container) continue;
            if (container.parent != machine.name) continue;
            out += "        +-- " + container.name + "  [" + container.image + "]" +
                   (container.directory.empty() ? "" : "  " + container.directory) + "\n";
        }
    }
    return out;
}

}  // namespace winnex
