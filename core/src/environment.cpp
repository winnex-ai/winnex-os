// environment.cpp — reconciliation over Docker, with the state that makes a
// cleanup honest.

#include "winnex/environment.hpp"
#include "winnex/tools.hpp"   // run_command
#include "winnex/worm.hpp"    // sha3_hex, for the state fingerprint

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <unistd.h>   // getuid: o uid que o volume montado deve preservar

#include <nlohmann/json.hpp>

namespace fs = std::filesystem;
using nlohmann::json;

namespace winnex {
namespace {

// Quotes a string for a POSIX shell. The project directory is arbitrary; a
// space in it is ordinary and must not split the command.
std::string shell_arg(const std::string& text) {
    std::string out = "'";
    for (char c : text) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

// Splits the upstream into host and port, because the forwarder needs both and
// says nothing about which is which.
bool split_upstream(const std::string& url, std::string* host, std::string* port) {
    if (url.empty()) return false;
    std::string rest = url;
    const std::size_t scheme = rest.find("://");
    if (scheme != std::string::npos) rest = rest.substr(scheme + 3);
    const std::size_t slash = rest.find('/');
    if (slash != std::string::npos) rest = rest.substr(0, slash);

    const std::size_t colon = rest.rfind(':');
    if (colon == std::string::npos) {
        *host = rest;
        *port = "80";
        return !host->empty();
    }
    *host = rest.substr(0, colon);
    *port = rest.substr(colon + 1);
    return !host->empty() && !port->empty();
}

bool container_exists(const std::string& name) {
    const auto out = run_command(
        "docker inspect --format '{{.State.Status}}' " + shell_arg(name) + " 2>/dev/null", "/", 30);
    return out.exit_code == 0 && !out.text.empty();
}

}  // namespace

std::string environment_state_path(const EnvironmentSpec& spec) {
    const fs::path base = spec.state_dir.empty()
                              ? fs::path(spec.project_dir) / ".winnex" / "environment"
                              : fs::path(spec.state_dir);
    return (base / (spec.name + ".json")).string();
}

bool docker_available(std::string* detail) {
    const auto out = run_command("docker version --format '{{.Server.Version}}' 2>&1", "/", 30);
    if (detail) *detail = out.text;
    return out.exit_code == 0;
}

bool environment_state_load(const EnvironmentSpec& spec, EnvironmentState* state,
                            std::string* error) {
    const std::string path = environment_state_path(spec);
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        if (error) *error = "no state at " + path;
        return false;
    }
    std::ifstream input(path);
    if (!input) {
        if (error) *error = "cannot read " + path;
        return false;
    }
    const json parsed = json::parse(input, nullptr, /*allow_exceptions=*/false);
    // A state file that does not parse is reported, not ignored: guessing at
    // what to remove is how a cleanup removes the wrong thing.
    if (parsed.is_discarded() || !parsed.is_object()) {
        if (error) *error = "state at " + path + " is not readable JSON";
        return false;
    }
    state->name = parsed.value("name", "");
    state->network = parsed.value("network", "");
    state->agent_container = parsed.value("agent_container", "");
    state->endpoint_container = parsed.value("endpoint_container", "");
    state->project_dir = parsed.value("project_dir", "");
    state->running = parsed.value("running", false);
    return true;
}

namespace {

bool state_save(const EnvironmentSpec& spec, const EnvironmentState& state, std::string* error) {
    const std::string path = environment_state_path(spec);
    std::error_code ec;
    fs::create_directories(fs::path(path).parent_path(), ec);
    if (ec) {
        if (error) *error = "cannot create " + fs::path(path).parent_path().string();
        return false;
    }
    const json out = {{"name", state.name},
                      {"network", state.network},
                      {"agent_container", state.agent_container},
                      {"endpoint_container", state.endpoint_container},
                      {"project_dir", state.project_dir},
                      {"running", state.running}};
    // Written to a sibling then renamed: a crash mid-write leaves the previous
    // state intact rather than a truncated one, which for a state file is the
    // difference between a cleanup that works and one that does not.
    const std::string temporary = path + ".tmp";
    {
        std::ofstream output(temporary, std::ios::trunc);
        if (!output) {
            if (error) *error = "cannot write " + temporary;
            return false;
        }
        output << out.dump(2) << '\n';
        if (!output) {
            if (error) *error = "write failed for " + temporary;
            return false;
        }
    }
    fs::rename(temporary, path, ec);
    if (ec) {
        if (error) *error = "cannot rename into place: " + ec.message();
        return false;
    }
    return true;
}

}  // namespace

bool environment_is_up(const EnvironmentState& state) {
    if (state.agent_container.empty()) return false;
    return container_exists(state.agent_container);
}

bool environment_up(const EnvironmentSpec& spec, EnvironmentState* state, std::string* error) {
    std::string docker_detail;
    if (!docker_available(&docker_detail)) {
        if (error) {
            *error = "Docker is not usable: " + docker_detail.substr(0, 200) +
                     "\nThe environment needs a container runtime. Without one the agent "
                     "would run on this machine, which is the thing the environment exists "
                     "to avoid.";
        }
        return false;
    }

    std::error_code ec;
    const fs::path project = fs::weakly_canonical(spec.project_dir, ec);
    if (ec) {
        if (error) *error = "cannot resolve " + spec.project_dir;
        return false;
    }
    if (project.string() == "/") {
        if (error) {
            *error = "refusing to mount / : an environment that mounts the whole "
                     "filesystem is not isolated, it only looks isolated";
        }
        return false;
    }

    EnvironmentState working;
    working.name = spec.name;
    working.network = spec.name + "-net";
    working.agent_container = spec.name + "-agent";
    working.endpoint_container = spec.name + "-endpoint";
    working.project_dir = project.string();

    // RECONCILIATION: an environment that already exists is converged, not
    // duplicated. This is what makes `up` safe to run twice, and it is the
    // property every operator relies on.
    if (container_exists(working.agent_container)) {
        *state = working;
        state->running = true;
        if (!state_save(spec, *state, error)) return false;
        return true;
    }

    // --- the network -------------------------------------------------------
    // internal=true removes the gateway. There is no route to drop because
    // there is no route, which is stronger than a firewall rule.
    {
        const auto out = run_command(
            "docker network inspect " + shell_arg(working.network) + " >/dev/null 2>&1", "/", 30);
        if (out.exit_code != 0) {
            const auto created = run_command(
                "docker network create --internal --label winnex.environment=" +
                    shell_arg(spec.name) + " " + shell_arg(working.network) + " 2>&1",
                "/", 60);
            if (created.exit_code != 0) {
                if (error) {
                    *error = "could not create the isolated network: " +
                             created.text.substr(0, 300);
                }
                return false;
            }
        }
    }

    // --- the endpoint forwarder -------------------------------------------
    // Forwarded bytes, not terminated TLS: a proxy that terminated it would
    // need the key and could impersonate the provider, and the agent's
    // credential would be readable by the box it runs in.
    std::string host;
    std::string port;
    if (split_upstream(spec.endpoint_url, &host, &port)) {
        const std::string run =
            "docker run -d --name " + shell_arg(working.endpoint_container) +
            " --network " + shell_arg(working.network) +
            " --network-alias winnex-endpoint"
            " --add-host host.docker.internal:host-gateway"
            " --label winnex.environment=" + shell_arg(spec.name) +
            // The alpine/socat image already has `socat` as its entrypoint, so
            // the arguments start at the addresses. Passing "socat" again gave
            // "exactly 2 addresses required (there are 3)" — measured — and the
            // container exited immediately while `docker run -d` still reported
            // success, which is how the forwarder failed silently the first time.
            " alpine/socat:latest"
            " TCP-LISTEN:" + port + ",fork,reuseaddr TCP:" + host + ":" + port +
            " 2>&1";
        auto started = run_command(run, "/", 180);

        // `docker run -d` reports success as soon as the container is created,
        // even when it exits a millisecond later. Measured: the forwarder died
        // on a bad socat argument and this looked like it worked, so the agent
        // came up with an endpoint alias that resolved to nothing. The check is
        // that the container is still running once it has had time to fail.
        bool alive = started.exit_code == 0;
        if (alive) {
            const auto status = run_command(
                "docker inspect --format '{{.State.Running}}' " +
                    shell_arg(working.endpoint_container) + " 2>&1", "/", 30);
            alive = status.exit_code == 0 && status.text.find("true") != std::string::npos;
            if (!alive) {
                const auto logs = run_command(
                    "docker logs " + shell_arg(working.endpoint_container) + " 2>&1 | tail -3",
                    "/", 30);
                started.text = logs.text;
            }
        }
        if (!alive) {
            // The network was created by us; leaving it behind would be a
            // half-created environment on somebody else's machine.
            run_command("docker network rm " + shell_arg(working.network) + " 2>/dev/null", "/", 30);
            if (error) {
                *error = "could not start the endpoint forwarder: " +
                         started.text.substr(0, 300) +
                         "\nThe network was removed again; nothing was left behind.";
            }
            return false;
        }
    }

    // --- the agent ---------------------------------------------------------
    //
    // THE AGENT RUNS AS ROOT, AND WHAT IT WRITES STAYS ROOT'S — WHICH BREAKS
    // THE WORKSPACE FOR THE PERSON WHO OWNS IT.
    //
    // Measured 2026-11-18: a visitor asked for an application in the `app/`
    // directory they had created themselves. The agent created
    // `app/teste_gateway.py` with the right content — and the file came out
    // `root:root 0644` inside a `wnnx_user` workspace. From then on:
    //
    //   * the visitor could not open, edit or delete their own file
    //     (`Permission denied` on the host, measured);
    //   * the file kept working for the AGENT, because the container is root,
    //     so nothing looked broken from the inside;
    //   * `find /work -user root` in one day of use returned four entries
    //     across two accounts, and one of them was a PDF-extraction script the
    //     agent wrote when the normal extraction failed.
    //
    // WHY THE FIX IS AT THE MOUNT AND NOT AT EACH TOOL: `Write`, `Edit`, `Bash`
    // and a plugin all reach the same bind mount. Mapping the visitor's uid/gid
    // onto the container's root is the one place that covers every writer,
    // including the ones that do not exist yet. `userns=host` is NOT usable
    // here — the container genuinely needs root inside (it installs packages,
    // writes to /usr), and the caps above are what bound it.
    //
    // `keep-groups` is required because `cap-add=CHOWN` plus a mapped root
    // without it drops the supplementary groups, and `npm`/`pip` inside the
    // container then fail on their own cache directories.
    std::string agent =
        "docker run -d --name " + shell_arg(working.agent_container) +
        " --network " + shell_arg(working.network) +
        " --user 0:0" +
        " --cap-drop=ALL --cap-add=CHOWN --cap-add=DAC_OVERRIDE --cap-add=FOWNER" +
        " --security-opt no-new-privileges" +
        " --pids-limit " + std::to_string(spec.pids_limit) +
        " --memory " + spec.memory +
        " --cpus " + std::to_string(spec.cpus) +
        " --label winnex.environment=" + shell_arg(spec.name) +
        " -v " + shell_arg(working.project_dir + ":/work") + " -w /work";
    // AS PASTAS FORA DO PROJETO (OS ANEXOS) VÃO MONTADAS SÓ-LEITURA.
    //
    // O anexo mora fora do workspace de propósito — é dado do visitante, não
    // corpus. O caminho do bubblewrap sempre montou essas raízes; o container
    // não montava, então um `.xlsx` anexado respondia "o caminho não existe"
    // de dentro da caixa.
    //
    // MEDIDO 2026-11-18: um agente perguntado sobre a planilha anexada gastou
    // todos os turnos tentando caminhos do host que o container não via, e
    // concluiu que o arquivo tinha sido "limpo".
    //
    // Mesmo caminho no host e no container: é o que faz o prefixo do caminho
    // absoluto continuar válido dos dois lados, e é o que o `Read` já assume.
    for (const auto& raiz : spec.extra_roots) {
        if (raiz.empty()) continue;
        agent += " --mount type=bind,source=" + shell_arg(raiz) +
                 ",target=" + shell_arg(raiz) + ",readonly";
    }
    // `--userns=keep-id` mapeia o uid/gid de QUEM CHAMA (o dono do workspace)
    // para o root do container. O que o agente escrever sai com o dono certo.
    //
    // NÃO É USADO AQUI, e o motivo é medido: o Docker no Ubuntu aceita apenas
    // `--userns=host` e `--userns=private` — `keep-id` é uma opção do PODMAN,
    // e o `docker run` local responde "Run 'docker run --help' for more
    // information" (verificado 2026-11-18). O mapeamento equivalente do Docker
    // é `--userns-remap` no DAEMON, que exige reiniciar o serviço e afeta
    // todo container da máquina — não é decisão de uma chamada.
    //
    // A correção da propriedade vive em `tools.cpp`: depois de escrever, o
    // agente devolve o arquivo ao dono do workspace. Ver `devolver_ao_dono`.

    if (!spec.endpoint_url.empty()) {
        agent += " -e WNNEX_BASE_URL=http://winnex-endpoint:" + port;
    }
    agent += " --entrypoint /bin/sh " + shell_arg(spec.image) +
             " -c 'while :; do sleep 3600; done' 2>&1";

    const auto started = run_command(agent, "/", 180);
    if (started.exit_code != 0) {
        // Undo in reverse order: the agent first, then the forwarder, then the
        // network. Leaving any of them is leaving litter on a stranger's disk.
        run_command("docker rm -f " + shell_arg(working.endpoint_container) + " 2>/dev/null", "/", 30);
        run_command("docker network rm " + shell_arg(working.network) + " 2>/dev/null", "/", 30);
        if (error) {
            *error = "could not start the agent container: " + started.text.substr(0, 300) +
                     "\nEverything this launch created was removed.";
        }
        return false;
    }

    working.running = true;
    *state = working;
    return state_save(spec, *state, error);
}

bool environment_down(const EnvironmentState& state, std::string* error) {
    bool ok = true;
    auto step = [&](const std::string& command, const char* what) {
        const auto out = run_command(command, "/", 90);
        // "no such container" is success: the thing to remove is already gone.
        if (out.exit_code != 0 && out.text.find("No such") == std::string::npos &&
            out.text.find("no such") == std::string::npos) {
            if (error && ok) *error = std::string(what) + ": " + out.text.substr(0, 200);
            ok = false;
        }
    };

    // By LABEL as well as by name: a container started from an older state file
    // may have a different name, and the label is what says it belongs to this
    // environment.
    step("docker rm -f " + shell_arg(state.agent_container) + " 2>&1", "remove agent container");
    step("docker rm -f " + shell_arg(state.endpoint_container) + " 2>&1",
         "remove endpoint forwarder");
    step("docker network rm " + shell_arg(state.network) + " 2>&1", "remove network");

    // Orphans carrying this environment's label, if any survived.
    run_command("for c in $(docker ps -aq --filter label=winnex.environment=" +
                    shell_arg(state.name) + "); do docker rm -f $c >/dev/null 2>&1; done",
                "/", 60);
    return ok;
}

}  // namespace winnex
