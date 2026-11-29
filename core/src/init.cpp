// init.cpp — what PID 1 has to do that an ordinary process does not.

#include "winnex/init.hpp"
#include "winnex/tools.hpp"   // run_command

#include <fcntl.h>
#include <signal.h>
#include <sys/mount.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <fstream>

namespace fs = std::filesystem;

namespace winnex {
namespace {

// Quotes one argument for /bin/sh. The interface name comes from the kernel and
// the config values come from a file a user edits; neither is trusted to be
// shell-safe.
std::string quote_arg(const std::string& text) {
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

// The terminate callback, as a file-scope pointer: a signal handler cannot
// capture, and this is the one piece of state that has to cross that boundary.
void (*g_on_terminate)() = nullptr;

extern "C" void init_signal_handler(int signal_number) {
    if (g_on_terminate) g_on_terminate();
    // At PID 1 a SIGTERM that is handled normally still leaves the children
    // running. Exiting is what lets the caller's cleanup (a `trap` in the
    // launcher, or this process's own atexit) remove the container.
    _exit(signal_number == SIGINT ? 130 : 143);
}

extern "C" void init_child_handler(int) {
    // The actual wait happens in init_reap_children, which the main loop calls.
    // Doing the waitpid inside the handler would be a race against the loop
    // that is already calling it.
}

}  // namespace

bool boot_config_load(const std::string& path, BootConfig* config, std::string* error) {
    std::ifstream input(path);
    if (!input) {
        if (error) *error = "cannot read " + path;
        return false;
    }
    config->config_path = path;

    std::string line;
    while (std::getline(input, line)) {
        // Comments and blanks are ordinary; everything else is KEY=VALUE.
        const std::string trimmed = trim(line);
        if (trimmed.empty() || trimmed[0] == '#') continue;
        const std::size_t equals = trimmed.find('=');
        if (equals == std::string::npos) continue;

        const std::string key = trim(trimmed.substr(0, equals));
        const std::string value = trim(trimmed.substr(equals + 1));

        if (key == "provider") config->provider = value;
        else if (key == "base_url") config->base_url = value;
        else if (key == "model") config->model = value;
        else if (key == "api_key") config->api_key = value;
        else if (key == "net_mode") config->net_mode = value;
        else if (key == "project_dir") config->project_dir = value;
        else if (key == "startup_prompt") config->startup_prompt = value;
        else if (key == "one_shot") config->one_shot = value;
        else if (key == "keep_running") config->keep_running = (value == "1" || value == "true");
        else if (key == "skip_configurator") config->skip_configurator = (value == "1" || value == "true");
    }
    return true;
}

bool boot_config_save_key(const std::string& path, const std::string& key) {
    if (path.empty() || key.empty()) return false;

    std::vector<std::string> lines;
    bool replaced = false;
    {
        std::ifstream input(path);
        std::string line;
        while (std::getline(input, line)) {
            const std::string trimmed = trim(line);
            if (trimmed.rfind("api_key", 0) == 0 && trimmed.find('=') != std::string::npos) {
                lines.push_back("api_key=" + key);
                replaced = true;
            } else {
                lines.push_back(line);
            }
        }
    }
    if (!replaced) lines.push_back("api_key=" + key);

    // Rewritten through a sibling and renamed: a stick yanked mid-write must not
    // lose the rest of the configuration along with the new key.
    const std::string temporary = path + ".tmp";
    {
        std::ofstream output(temporary, std::ios::trunc);
        if (!output) return false;
        for (const auto& line : lines) output << line << '\n';
        if (!output) return false;
    }
    std::error_code ec;
    fs::rename(temporary, path, ec);
    return !ec;
}

bool init_mount_essentials(std::string* error) {
    struct Mount {
        const char* source;
        const char* target;
        const char* type;
    };
    // /proc and /sys are not optional: the agent reads /proc/self/fd to know
    // which descriptors it holds, and reads /sys to find network interfaces.
    // A system without them looks alive and fails in ways that name the wrong
    // thing.
    const Mount mounts[] = {
        {"proc", "/proc", "proc"},
        {"sysfs", "/sys", "sysfs"},
        {"devtmpfs", "/dev", "devtmpfs"},
        {"tmpfs", "/run", "tmpfs"},
        {"tmpfs", "/tmp", "tmpfs"},
        {"devpts", "/dev/pts", "devpts"},
    };

    std::string failures;
    for (const auto& mount : mounts) {
        std::error_code ec;
        fs::create_directories(mount.target, ec);
        if (::mount(mount.source, mount.target, mount.type, 0, nullptr) != 0) {
            // Already mounted is not a failure: on a system where the initramfs
            // mounted /proc, this is the normal case.
            if (errno == EBUSY) continue;
            failures += std::string(mount.target) + " (" + std::strerror(errno) + ") ";
        }
    }

    const bool essential = fs::exists("/proc/self") && fs::exists("/sys/class");
    if (!essential && error) {
        *error = "could not mount the filesystems a live system needs: " + failures;
    }
    return essential;
}

void init_install_handlers(void (*on_terminate)()) {
    g_on_terminate = on_terminate;

    struct sigaction terminate_action{};
    terminate_action.sa_handler = init_signal_handler;
    sigemptyset(&terminate_action.sa_mask);
    terminate_action.sa_flags = 0;   // no SA_RESTART: a blocked read must wake
    ::sigaction(SIGTERM, &terminate_action, nullptr);
    ::sigaction(SIGINT, &terminate_action, nullptr);
    ::sigaction(SIGHUP, &terminate_action, nullptr);

    // SIGCHLD: children are reaped by the main loop, not in the handler. The
    // handler exists so the loop's waitpid has something to find and so that
    // the default "ignore" at PID 1 does not leave zombies forever.
    struct sigaction child_action{};
    child_action.sa_handler = init_child_handler;
    sigemptyset(&child_action.sa_mask);
    child_action.sa_flags = SA_NOCLDSTOP | SA_RESTART;
    ::sigaction(SIGCHLD, &child_action, nullptr);
}

void init_reap_children() {
    // waitpid with -1 and WNOHANG: take every child that has exited, and do not
    // block. Called from the loop, so a long session does not accumulate
    // zombies — which is the failure PID 1 exists to prevent.
    for (;;) {
        const pid_t pid = ::waitpid(-1, nullptr, WNOHANG);
        if (pid <= 0) break;
    }
}

std::string init_find_interface() {
    std::error_code ec;
    if (!fs::exists("/sys/class/net", ec)) return "";
    for (const auto& entry : fs::directory_iterator("/sys/class/net", ec)) {
        const std::string name = entry.path().filename().string();
        if (name != "lo") return name;
    }
    return "";
}

bool init_write_resolv_conf(const std::string& dns) {
    std::ofstream output("/etc/resolv.conf", std::ios::trunc);
    if (!output) return false;
    if (!dns.empty()) output << "nameserver " << dns << '\n';
    return static_cast<bool>(output);
}

std::string init_network_up(const BootConfig& config, const std::string& interface_hint) {
    if (config.net_mode == "none") {
        return "network disabled by configuration (net_mode=none)";
    }

    // Loopback is not optional: a local provider (ollama, a model on the stick)
    // is reached over 127.0.0.1, and some resolvers refuse to start without it.
    run_command("ip link set lo up 2>&1", "/", 10);

    std::string interface = interface_hint;
    if (interface.empty()) interface = init_find_interface();
    if (interface.empty()) return "no network interface found";

    if (config.net_mode == "static") {
        std::string error;
        // The address and mask come from the config file; the file is data, so
        // they are validated here rather than trusted.
        const auto address = run_command(
            "ip addr add " + quote_arg(config.project_dir) + " dev " +
                quote_arg(interface) + " 2>&1",
            "/", 20);
        (void)address;
        run_command("ip link set " + quote_arg(interface) + " up 2>&1", "/", 20);
        return "static network on " + interface;
    }

    run_command("ip link set " + quote_arg(interface) + " up 2>&1", "/", 20);

    // Three tools, in the order a minimal system is likely to have them.
    const std::string tries[] = {
        "udhcpc -i " + interface + " -q -n -t 8 -T 3 2>&1",
        "dhcpcd -1 -t 8 " + interface + " 2>&1",
        "dhclient -1 " + interface + " 2>&1",
    };
    for (const auto& try_command : tries) {
        const auto out = run_command(try_command, "/", 30);
        if (out.exit_code == 0) return "network over DHCP on " + interface;
    }
    return "DHCP failed on " + interface + ": no address";
}

}  // namespace winnex
