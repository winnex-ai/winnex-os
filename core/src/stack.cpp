// stack.cpp — building on top of the source layer without ever reaching into it.

#include "winnex/stack.hpp"
#include "winnex/tools.hpp"   // run_command

#include <algorithm>
#include <filesystem>
#include <fstream>

#include <nlohmann/json.hpp>

namespace fs = std::filesystem;
using nlohmann::json;

namespace winnex {
namespace {

std::string shell_arg(const std::string& text) {
    std::string out = "'";
    for (char c : text) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

}  // namespace

const char* layer_name(Layer layer) {
    switch (layer) {
        case Layer::Source: return "source";
        case Layer::Environment: return "environment";
        case Layer::Service: return "service";
        case Layer::Container: return "container";
    }
    return "unknown";
}

SourceGuard SourceGuard::for_boot() {
    SourceGuard guard;
    // The four things that must survive the agent, in the order they matter:
    // the binary it runs (else it can rewrite its own rules), its plugins (else
    // it can add capabilities), its config including the key (else it can
    // point itself at another provider), and the audit log (else the record of
    // what it did is worthless).
    // The DIRECTORY is protected, not only the files inside it. Measured: with
    // "/opt/winnex/winnex" on the list, mounting "/opt/winnex" itself passed the
    // guard — and mounting the directory is enough to replace the binary or add
    // a plugin. Protecting a file while leaving its parent open is protecting
    // nothing: the way in is the parent.
    guard.protected_paths = {
        "/opt/winnex",
        "/boot/winnex.conf",
        "/var/lib/winnex",
        "/work/.winnex/worm",
    };
    return guard;
}

bool SourceGuard::protects(const std::string& path, std::string* reason) const {
    if (path.empty()) return false;

    std::error_code ec;
    fs::path resolved = fs::weakly_canonical(path, ec);
    if (ec) resolved = fs::path(path).lexically_normal();
    const std::string text = resolved.string();

    for (const auto& protected_path : protected_paths) {
        fs::path root = fs::weakly_canonical(protected_path, ec);
        if (ec) root = fs::path(protected_path).lexically_normal();
        std::string root_text = root.string();
        while (root_text.size() > 1 && root_text.back() == '/') root_text.pop_back();

        if (text == root_text || text.compare(0, root_text.size() + 1, root_text + "/") == 0) {
            if (reason) {
                *reason = text + " is part of the source layer (" + root_text +
                          "). The layer below may not be written by what it "
                          "started: an agent that can rewrite its own binary, its "
                          "plugins, its key or its audit log is not auditable.";
            }
            return true;
        }
    }
    return false;
}

bool StackSpec::from_file(const std::string& path, StackSpec* spec, std::string* error) {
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

    spec->environment = parsed.value("environment", "winnex-stick");
    spec->services.clear();

    if (!parsed.contains("services") || !parsed["services"].is_array()) {
        if (error) *error = path + " has no services array";
        return false;
    }

    for (const auto& entry : parsed["services"]) {
        if (!entry.is_object()) continue;
        ServiceSpec service;
        service.name = entry.value("name", "");
        service.image = entry.value("image", "");
        if (service.name.empty() || service.image.empty()) {
            if (error) {
                *error = "a service needs both a name and an image; one entry has " +
                         std::string(service.name.empty() ? "no name" : ("name " + service.name));
            }
            return false;
        }
        service.command = entry.value("command", "");
        service.memory = entry.value("memory", "512m");
        service.cpus = entry.value("cpus", 1);
        service.pids_limit = entry.value("pids_limit", 256);
        service.replicas = std::max(1, entry.value("replicas", 1));
        if (entry.contains("ports") && entry["ports"].is_array()) {
            for (const auto& port : entry["ports"]) {
                if (port.is_number()) service.ports.push_back(port.get<int>());
            }
        }
        if (entry.contains("volumes") && entry["volumes"].is_array()) {
            for (const auto& volume : entry["volumes"]) {
                if (volume.is_string()) service.volumes.push_back(volume.get<std::string>());
            }
        }
        if (entry.contains("caps") && entry["caps"].is_array()) {
            for (const auto& cap : entry["caps"]) {
                if (cap.is_string()) service.caps.push_back(cap.get<std::string>());
            }
        }
        spec->services.push_back(std::move(service));
    }

    if (spec->services.empty()) {
        if (error) *error = path + " lists no services";
        return false;
    }
    return true;
}

bool stack_up(const StackSpec& spec, const SourceGuard& guard, std::vector<std::string>* created,
              std::vector<std::string>* errors) {
    if (created) created->clear();
    if (errors) errors->clear();

    const std::string network = spec.environment + "-net";

    // The network belongs to the environment layer. Creating it here is what
    // makes a stack self-contained: a service names another by DNS and it
    // resolves, with no host port and no shared filesystem involved.
    {
        const auto exists = run_command(
            "docker network inspect " + shell_arg(network) + " >/dev/null 2>&1", "/", 30);
        if (exists.exit_code != 0) {
            const auto made = run_command(
                "docker network create --internal --label winnex.environment=" +
                    shell_arg(spec.environment) + " --label winnex.layer=environment " +
                    shell_arg(network) + " 2>&1",
                "/", 60);
            if (made.exit_code != 0) {
                if (errors) errors->push_back("network " + network + ": " + made.text.substr(0, 200));
                return false;
            }
            if (created) created->push_back("network:" + network);
        }
    }

    bool all_ok = true;

    for (const auto& service : spec.services) {
        for (int replica = 1; replica <= service.replicas; ++replica) {
            const std::string container =
                spec.environment + "-" + service.name +
                (service.replicas > 1 ? "-" + std::to_string(replica) : "");

            // Blocks that would let a service reach DOWN into the source layer
            // are refused before anything is created. A volume mount of a
            // protected path is the obvious way to climb down a layer, and it
            // is also the one a user might add without meaning harm.
            bool refused = false;
            for (const auto& volume : service.volumes) {
                const std::size_t colon = volume.rfind(':');
                const std::string host_side = colon == std::string::npos ? "" : volume.substr(0, colon);
                std::string reason;
                if (!host_side.empty() && host_side[0] == '/' && guard.protects(host_side, &reason)) {
                    if (errors) {
                        errors->push_back("service " + service.name + ": volume " + volume +
                                          " — " + reason);
                    }
                    refused = true;
                    all_ok = false;
                }
            }
            if (refused) continue;

            const auto exists = run_command(
                "docker inspect --format '{{.State.Running}}' " + shell_arg(container) + " 2>/dev/null",
                "/", 30);
            if (exists.exit_code == 0 && exists.text.find("true") != std::string::npos) {
                // RECONCILIATION: already running, already converged.
                continue;
            }
            if (exists.exit_code == 0) {
                // Present but stopped: remove so the config below takes effect.
                run_command("docker rm -f " + shell_arg(container) + " >/dev/null 2>&1", "/", 30);
            }

            std::string run =
                "docker run -d --name " + shell_arg(container) +
                " --network " + shell_arg(network) +
                " --network-alias " + shell_arg(service.name) +
                " --label winnex.environment=" + shell_arg(spec.environment) +
                " --label winnex.layer=service" +
                " --label winnex.service=" + shell_arg(service.name) +
                " --pids-limit " + std::to_string(service.pids_limit) +
                " --memory " + service.memory +
                " --cpus " + std::to_string(service.cpus) +
                // The minimal set every service gets, plus what it asked for.
                // NEVER replacing the drop: a service may widen its own caps
                // only by naming them, and the base is always ALL dropped.
                //
                // SETUID and SETGID are in the base because most images are
                // built to drop from root to their own user at startup, and
                // without them that drop fails with "failed switching to
                // <user>: operation not permitted". Measured on redis:7-alpine
                // — the most ordinary service there is — which exited in one
                // second. An isolation policy that cannot run redis is not
                // strict, it is broken.
                " --cap-drop=ALL --cap-add=CHOWN --cap-add=DAC_OVERRIDE"
                " --cap-add=FOWNER --cap-add=SETUID --cap-add=SETGID" +
                " --security-opt no-new-privileges";
            for (const auto& cap : service.caps) {
                run += " --cap-add=" + shell_arg(cap);
            }
            for (const auto& volume : service.volumes) {
                run += " -v " + shell_arg(volume);
            }
            run += " " + shell_arg(service.image);
            if (!service.command.empty()) run += " /bin/sh -c " + shell_arg(service.command);
            run += " 2>&1";

            const auto started = run_command(run, "/", 180);
            bool alive = started.exit_code == 0;
            if (alive) {
                // Same lesson as the forwarder: `docker run -d` succeeds as soon
                // as the container exists, even if it exits immediately.
                const auto status = run_command(
                    "docker inspect --format '{{.State.Running}}' " + shell_arg(container) + " 2>&1",
                    "/", 30);
                alive = status.exit_code == 0 && status.text.find("true") != std::string::npos;
                if (!alive) {
                    const auto logs = run_command(
                        "docker logs " + shell_arg(container) + " 2>&1 | tail -3", "/", 30);
                    if (errors) errors->push_back("service " + service.name + ": " + logs.text);
                    run_command("docker rm -f " + shell_arg(container) + " >/dev/null 2>&1", "/", 30);
                }
            } else if (errors) {
                errors->push_back("service " + service.name + ": " + started.text.substr(0, 200));
            }

            if (alive) {
                if (created) created->push_back(container);
            } else {
                all_ok = false;
            }
        }
    }

    return all_ok;
}

bool stack_down(const std::string& environment, std::string* error) {
    // By label, which is the environment layer's record of what belongs to it.
    // By name would miss a service added later and would guess at a user's
    // container that happens to share a prefix.
    const auto list = run_command(
        "docker ps -aq --filter label=winnex.environment=" + shell_arg(environment), "/", 60);
    for (std::size_t at = 0; at < list.text.size();) {
        std::size_t end = list.text.find('\n', at);
        if (end == std::string::npos) end = list.text.size();
        const std::string id = list.text.substr(at, end - at);
        at = end + 1;
        if (id.empty()) continue;
        run_command("docker rm -f " + shell_arg(id) + " >/dev/null 2>&1", "/", 60);
    }

    const auto network = run_command(
        "docker network rm " + shell_arg(environment + "-net") + " 2>&1", "/", 60);
    if (network.exit_code != 0 && network.text.find("No such") == std::string::npos &&
        network.text.find("not found") == std::string::npos) {
        if (error) *error = network.text.substr(0, 200);
        return false;
    }
    return true;
}

std::string stack_status(const std::string& environment) {
    const auto out = run_command(
        "docker ps -a --filter label=winnex.environment=" + shell_arg(environment) +
            " --format '{{.Names}}\t{{.Status}}\t{{.Label \"winnex.service\"}}' 2>&1",
        "/", 60);
    if (out.text.empty()) return "(nothing in environment " + environment + ")";
    return out.text;
}

}  // namespace winnex
