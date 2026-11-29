// app_boot.cpp — `--init`: when this binary IS PID 1.
//
// WHY IT IS A FILE OF ITS OWN
// ---------------------------
// This is the only path where the kernel starts the agent, with no systemd
// behind it. Everything a minimal system needs — /proc, /sys, signals, network,
// console, configurator, environment — happens here, and afterwards the process
// does not return: it calls `execl("/bin/sh")` and the agent runs inside the
// environment it has just brought up.
//
// MEASURED 2026-11-19, from the data-flow matrix of `main()`: this block had
// the GREATEST separation of the five. None of its variables is read
// afterwards, because there is no "afterwards" — either it does not apply
// (`--init` absent) and returns -1, or it replaces the process. Extracting it
// required no shared state at all; it required only saying so out loud.
//
// The `for (int i = 1; i < argc; ++i) { if (argv[i] != "--init") continue; ... }`
// from `main()` became `has_init_flag` plus a direct call: finding the argument
// was not the work, it was the condition to start.
#include "winnex/cli_options.hpp"

#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <unistd.h>

#include "winnex/environment.hpp"
#include "winnex/init.hpp"

namespace winnex {
namespace {

bool has_init_flag(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (argv != nullptr && argv[i] != nullptr && std::string(argv[i]) == "--init") {
            return true;
        }
    }
    return false;
}

int run_boot(int argc, char** argv) {
    (void)argc;
    (void)argv;

    // The flag was already located by `has_init_flag` before reaching here: if
    // this function runs, `--init` is present. The line left over from the
    // `main()` loop (`if (argv[i] != "--init") continue;`) has nothing left to
    // do.
    std::string boot_error;
    // Mounts first: /proc and /sys do not exist yet, and almost everything
    // below reads them.
    const bool mounted = winnex::init_mount_essentials(&boot_error);
    if (!mounted) {
        std::fprintf(stderr, "winnex-init: %s\n", boot_error.c_str());
        std::fprintf(stderr, "winnex-init: continuing; some tools will fail and say so\n");
    }

    // Signals before the config: a SIGTERM during boot must still clean up.
    static std::string cleanup_environment;
    winnex::init_install_handlers(nullptr);

    winnex::BootConfig boot;
    const char* config_env = std::getenv("WNNEX_CONFIG");
    const std::string config_path = config_env && *config_env ? config_env : "/boot/winnex.conf";
    if (!winnex::boot_config_load(config_path, &boot, &boot_error)) {
        std::fprintf(stderr, "winnex-init: %s; using defaults\n", boot_error.c_str());
    }

    // A minimal system has no getty, so the boot has to own the console.
    //
    // It does that ONLY when stdout is not already going somewhere useful.
    // Measured: redirecting unconditionally to /dev/tty1 swallowed the whole
    // boot output whenever the program ran inside a container or was piped,
    // and the run looked like it did nothing while the environment was in
    // fact being created. Silence is the failure mode that costs the most
    // time to diagnose, so the console is taken only when there is nothing
    // to take it from.
    if (!::isatty(STDOUT_FILENO)) {
        const int tty = ::open("/dev/tty1", O_RDWR);
        if (tty >= 0) {
            // The escape hatch: WNNEX_NO_TTY keeps the original streams, for
            // tests, for a serial console, and for anyone capturing output.
            if (std::getenv("WNNEX_NO_TTY") == nullptr) {
                ::dup2(tty, STDIN_FILENO);
                ::dup2(tty, STDOUT_FILENO);
                ::dup2(tty, STDERR_FILENO);
            }
            if (tty > STDERR_FILENO) ::close(tty);
        }
    }

    std::printf("\n  winnex-code-cpp — PID 1\n");
    std::printf("  provider : %s\n  model    : %s\n  endpoint : %s\n",
                boot.provider.c_str(), boot.model.c_str(), boot.base_url.c_str());
    std::printf("  config   : %s\n", config_path.c_str());

    // --- the graphical configurator -----------------------------------
    //
    // This is the shape of any Linux distribution's first boot: configure
    // the network and the provider, then work. It runs BEFORE the agent
    // because an agent with no network cannot reach a model, and on a
    // stranger's machine the network is never a given.
    //
    // It is skipped when a config with a key is already on the stick: the
    // second boot of the same stick should not ask again.
    const bool needs_setup = !boot.has_credentials() || boot.net_mode == "ask";
    if (needs_setup && !boot.skip_configurator) {
        std::printf("  configurator: opening (network and model)\n");
        ::setenv("WNNEX_CONFIG", config_path.c_str(), 1);
        const int ran = std::system("/opt/winnex/configurador.sh");
        (void)ran;
        // Re-read: the configurator just wrote the answers there.
        winnex::boot_config_load(config_path, &boot, &boot_error);
        ::setenv("WNNEX_API_KEY", boot.api_key.c_str(), 1);
        ::setenv("WNNEX_BASE_URL", boot.base_url.c_str(), 1);
        ::setenv("WNNEX_MODEL", boot.model.c_str(), 1);
    }

    const std::string network = winnex::init_network_up(boot);
    std::printf("  network  : %s\n", network.c_str());

    if (!boot.has_credentials()) {
        std::printf("\n  No API key in %s\n", config_path.c_str());
        std::printf("  Write the line below from any system and reboot:\n");
        std::printf("      api_key=SUA_CHAVE\n");
        std::printf("  Or type it now (it is saved on the stick): ");
        std::fflush(stdout);

        char typed[512] = {0};
        if (std::fgets(typed, sizeof(typed), stdin)) {
            std::string key(typed);
            while (!key.empty() && (key.back() == '\n' || key.back() == '\r')) key.pop_back();
            if (!key.empty()) {
                boot.api_key = key;
                if (winnex::boot_config_save_key(config_path, key)) {
                    std::printf("  key saved to %s\n", config_path.c_str());
                } else {
                    std::printf("  could not save it (read-only partition?)\n");
                }
            }
        }
    }

    ::setenv("WNNEX_API_KEY", boot.api_key.c_str(), 1);
    ::setenv("WNNEX_BASE_URL", boot.base_url.c_str(), 1);
    ::setenv("WNNEX_MODEL", boot.model.c_str(), 1);

    // --- the environment, then the agent inside it --------------------
    if (!boot.api_key.empty() || !boot.one_shot.empty()) {
        winnex::EnvironmentSpec environment;
        environment.name = "winnex-stick";
        environment.project_dir = boot.project_dir.empty() ? "/work" : boot.project_dir;
        environment.endpoint_url = boot.base_url;
        environment.memory = "4g";

        winnex::EnvironmentState state;
        std::string environment_error;
        if (!winnex::environment_up(environment, &state, &environment_error)) {
            std::fprintf(stderr, "winnex-init: the environment did not come up: %s\n",
                         environment_error.c_str());
            std::fprintf(stderr, "winnex-init: the agent will NOT run on the host\n");
            const auto shell = ::execl("/bin/sh", "sh", static_cast<char*>(nullptr));
            (void)shell;
            return 1;
        }
        cleanup_environment = state.agent_container;
        std::printf("  environment: %s\n\n", state.agent_container.c_str());
    }

    if (!boot.one_shot.empty()) {
        const std::string command = "/opt/winnex/winnex-code " + boot.one_shot;
        const int status = std::system(command.c_str());
        (void)status;
    }

    // The prompt. This is the destination of the boot: a terminal where the
    // agent can be asked to build anything, with the environment already up.
    ::execl("/bin/sh", "sh", "-l", static_cast<char*>(nullptr));
    // Unreachable by construction: `execl` does not return on success. The
    // `return 1` exists for the case where `execl` FAILS — and failing here, in
    // a system where this process is PID 1, is the gravest state there is,
    // which is why the code is 1 and not 0.
    return 1;
}

}  // namespace

int run_boot_if_init(int argc, char** argv) {
    if (!has_init_flag(argc, argv)) {
        return -1;
    }
    return run_boot(argc, argv);
}

}  // namespace winnex
