// init.hpp — running as PID 1.
//
// WHY THIS IS NOT "JUST RUN THE AGENT"
// ------------------------------------
// On a normal machine the kernel starts systemd, OpenRC or BusyBox init, and that
// program does three things no ordinary process does. A live stick that boots
// straight into the agent makes the agent that program, so it has to take the
// job:
//
//   1. MOUNT what the rest of the system assumes. /proc, /sys, /dev and /run do
//      not exist until something mounts them, and the agent's own code reads
//      /proc (process state, /proc/self/fd) and /sys (network interfaces).
//
//   2. REAP CHILDREN. PID 1 inherits every orphan. A process that exits and is
//      never waited for becomes a zombie, and a long session that runs hundreds
//      of shell commands would accumulate them until the process table fills.
//      The kernel will not reap them for you at PID 1 — it expects init to.
//
//   3. HANDLE SIGNALS. At PID 1 the kernel ignores signals whose handler is not
//      explicitly installed, so SIGTERM does nothing by default. A container
//      that cannot be stopped with `docker stop` has to be killed, and its
//      cleanup never runs — which on a stick means leaving a container behind
//      on somebody else's machine.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_INIT_HPP
#define WINNEX_INIT_HPP

#include <string>

namespace winnex {

// What the boot needs from its environment, read from winnex.conf.
struct BootConfig {
    std::string provider;
    std::string base_url;   // empty: the config file decides
    std::string model;      // empty: the endpoint decides
    std::string api_key;
    std::string net_mode = "dhcp";
    std::string project_dir = "/work";
    std::string startup_prompt;
    std::string one_shot;
    std::string config_path = "/boot/winnex.conf";
    bool keep_running = false;
    //: Set when the boot is unattended (a test, a serial console, a one-shot
    //: job). The configurator is a screen: without a screen there is nothing to
    //: show, and blocking the boot on it would be a hang, not a setup.
    bool skip_configurator = false;

    // True when a model can be reached. Without a key the boot still comes up —
    // a stick that refuses to boot because a key is missing is useless for
    // fixing the key.
    bool has_credentials() const { return !api_key.empty(); }
};

// Reads a KEY=VALUE config file.
//
// The file is DATA, never sourced: it lives on a FAT partition the user edits
// in a text editor on another machine, and sourcing it would mean a stray line
// runs as PID 1.
bool boot_config_load(const std::string& path, BootConfig* config, std::string* error);

// Writes `api_key` back into the config file, so the next boot does not ask.
// Returns false when the partition is read-only.
bool boot_config_save_key(const std::string& path, const std::string& key);

// Mounts the filesystems a live system needs, and reports what it could not.
// Returns true when the essential ones (/proc, /sys, /dev) are there.
bool init_mount_essentials(std::string* error);

// Installs the PID 1 signal and child handlers.
//
// `on_terminate` runs when SIGTERM or SIGINT arrives, so the caller can remove
// what it created before exiting. Installing it is not optional at PID 1: the
// default action for these signals is "ignore" when the process is init.
void init_install_handlers(void (*on_terminate)());

// Reaps every exited child without blocking. Safe to call anywhere, cheap.
void init_reap_children();

// Brings the network up according to `mode`, and returns a line describing what
// happened. `mode`: "dhcp", "static" or "none".
std::string init_network_up(const BootConfig& config, const std::string& interface_hint = "");

// The first network interface that is not loopback. Empty when there is none.
std::string init_find_interface();

// Writes /etc/resolv.conf. A live system starts with none, and without it every
// name lookup fails with a message that names the host, not the cause.
bool init_write_resolv_conf(const std::string& dns);

}  // namespace winnex

#endif  // WINNEX_INIT_HPP
