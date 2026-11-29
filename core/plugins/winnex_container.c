// winnex_container.c — run the agent inside a container instead of on the host.
//
// WHY THIS IS A PLUGIN AND NOT A FLAG
// -----------------------------------
// Three tools that shell out to Docker do not need the agent to know anything
// about Docker: no libcurl-style dependency, no header, no shared type. A C
// ABI is enough, and this file is the whole implementation. The host loads it
// and the tools appear.
//
// WHAT PROBLEM IT SOLVES
// -----------------------
// On a host, the agent confines Bash with bubblewrap and refuses paths outside
// the working directory, because the host is the machine the user lives on. In
// a container that reasoning inverts: the container IS the boundary, and
// restricting the agent inside it only gets in the way. A user who wants a
// throwaway environment — install a package, run as root, delete the tree — has
// no way to ask for it today.
//
// THE PROPERTY THAT MATTERS
// -------------------------
// The container gets the working directory MOUNTED, nothing else. No $HOME, no
// ~/.ssh, no /etc of the host. What is not mounted cannot be read, and that is
// a stronger statement than any path check.
//
// WHAT IT REFUSES
// ---------------
// A mount of `/`, of `$HOME`, or of `~/.ssh` is rejected outright. A container
// is supposed to keep the host out of reach; mounting the home directory turns
// the isolation into a costume.
//
// BSL 1.1 | pay@winnex.ai

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const char* NAME = "winnex-container";
static const char* VERSION = "0.1.0";

const char* winnex_plugin_name(void) { return NAME; }
const char* winnex_plugin_version(void) { return VERSION; }

// --- JSON helpers ----------------------------------------------------------

static void json_escape(const char* in, char* out, size_t capacity) {
    size_t written = 0;
    for (const char* p = in; *p && written + 8 < capacity; ++p) {
        unsigned char c = (unsigned char)*p;
        if (c == '"' || c == '\\') {
            out[written++] = '\\';
            out[written++] = (char)c;
        } else if (c == '\n') {
            out[written++] = '\\'; out[written++] = 'n';
        } else if (c == '\t') {
            out[written++] = '\\'; out[written++] = 't';
        } else if (c < 0x20) {
            written += (size_t)snprintf(out + written, capacity - written, "\\u%04x", c);
        } else {
            out[written++] = (char)c;
        }
    }
    out[written] = '\0';
}

// Runs a command and captures stdout+stderr, bounded. Returns the exit code,
// or -1 when the command could not be started.
static int run_capture(const char* command, char* out, size_t capacity) {
    FILE* pipe = popen(command, "r");
    if (!pipe) {
        snprintf(out, capacity, "cannot run: %s", command);
        return -1;
    }
    size_t used = 0;
    size_t got;
    while (used + 1 < capacity &&
           (got = fread(out + used, 1, capacity - used - 1, pipe)) > 0) {
        used += got;
    }
    out[used] = '\0';
    const int status = pclose(pipe);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

// Minimal JSON string extraction, so this file needs no JSON library. Returns
// 1 when the key was found. `out` is bounded and escaped input is not
// unescaped — a path with a quote in it is refused rather than guessed at.
static int json_string(const char* json, const char* key, char* out, size_t capacity) {
    if (!json) return 0;
    char needle[128];
    snprintf(needle, sizeof(needle), "\"%s\"", key);
    const char* at = strstr(json, needle);
    if (!at) return 0;
    at = strchr(at + strlen(needle), ':');
    if (!at) return 0;
    at = strchr(at, '"');
    if (!at) return 0;
    ++at;
    size_t i = 0;
    while (*at && *at != '"' && i + 1 < capacity) {
        if (*at == '\\') return 0;   // refuses rather than mis-parses
        out[i++] = *at++;
    }
    out[i] = '\0';
    return 1;
}

// --- the guard -------------------------------------------------------------

// A container that mounts the host's home directory is not isolated. This is
// the one check that has to be right, so it is also the one that is generous:
// anything that resolves to / , $HOME, or a path containing .ssh is refused.
static int mount_is_refused(const char* path) {
    if (!path || !*path) return 1;
    if (strcmp(path, "/") == 0) return 1;

    char cwd[4096];
    char resolved[8192];
    if (realpath(path, resolved)) {
        (void)cwd;
    } else {
        snprintf(resolved, sizeof(resolved), "%s", path);
    }

    if (strcmp(resolved, "/") == 0) return 1;

    // System directories: mounting /etc gives the container the host's
    // passwd and hostname; /root is another user's home; /home is every
    // user's. None of them is project data, and all of them are reachable only
    // because the caller was careless.
    static const char* system_dirs[] = {"/etc", "/root", "/home", "/proc", "/sys",
                                        "/boot", "/dev", "/var/lib/docker"};
    for (size_t i = 0; i < sizeof(system_dirs) / sizeof(system_dirs[0]); ++i) {
        const size_t length = strlen(system_dirs[i]);
        if (strcmp(resolved, system_dirs[i]) == 0 ||
            (strncmp(resolved, system_dirs[i], length) == 0 && resolved[length] == '/')) {
            // /home/<user>/project is fine; /home and /home/<user> are not.
            if (strcmp(system_dirs[i], "/home") == 0) {
                const char* rest = resolved + length + 1;
                if (*rest && !strchr(rest, '/')) return 1;
                break;
            }
            return 1;
        }
    }

    const char* home = getenv("HOME");
    if (home && *home && strcmp(resolved, home) == 0) return 1;

    if (strstr(resolved, "/.ssh") || strstr(resolved, "/.gnupg") ||
        strstr(resolved, "/.aws") || strstr(resolved, "/.config/gh")) {
        return 1;
    }
    return 0;
}

// --- tools -----------------------------------------------------------------

// Runs the agent inside a fresh container, with the current directory mounted.
//
// Detached by default: a task that takes ten minutes must not hold the caller's
// terminal, and the caller reads the log afterwards. `--wait` is what the tests
// and the benchmark use.
static int container_run(const char* json, char* out, size_t capacity) {
    char image[256] = "winnex-code-cpp:xy";
    char command[8192] = "";
    char env_line[4096] = "";
    char extra_mount[4096] = "";
    char work[4096] = ".";

    json_string(json, "image", image, sizeof(image));
    json_string(json, "command", command, sizeof(command));
    json_string(json, "env", env_line, sizeof(env_line));
    json_string(json, "mount", extra_mount, sizeof(extra_mount));
    json_string(json, "workdir", work, sizeof(work));

    if (!*command) {
        snprintf(out, capacity,
                 "{\"output\":\"the command is empty: container_run needs something "
                 "to run inside the container.\",\"is_error\":true}");
        return 0;
    }
    if (mount_is_refused(work)) {
        snprintf(out, capacity,
                 "{\"output\":\"refusing to mount %s: a container that mounts /, "
                 "$HOME or a credentials directory is not isolated, it only looks "
                 "isolated. Mount the project directory instead.\",\"is_error\":true}",
                 work);
        return 0;
    }
    if (*extra_mount && mount_is_refused(extra_mount)) {
        snprintf(out, capacity,
                 "{\"output\":\"refusing to mount %s: it is / or a credentials "
                 "directory.\",\"is_error\":true}", extra_mount);
        return 0;
    }

    char absolute[4096] = "";
    if (!realpath(work, absolute)) {
        snprintf(out, capacity,
                 "{\"output\":\"the working directory %s does not exist\","
                 "\"is_error\":true}", work);
        return 0;
    }

    // The sandbox flags are the difference between "runs in a container" and
    // "runs in a box that cannot reach this machine".
    //
    //   --network none      no network at all. The endpoint the agent talks to
    //                       is NOT in here, so a command cannot exfiltrate a
    //                       file it read, and cannot pull a package the user
    //                       did not approve. A task that needs a package gets
    //                       it from a build step, deliberately, not from a
    //                       shell the model invented.
    //   --cap-drop=ALL      no capability at all: no raw sockets, no mount, no
    //                       ptrace. Root inside is uid 0 with no power over the
    //                       kernel, which is what keeps "root" from meaning
    //                       "escape".
    //   --cap-add=CHOWN     the two that ordinary work needs: package managers
    //   --cap-add=DAC_OVERRIDE  and file tools set ownership and override
    //                       permissions on their own trees.
    //   --security-opt no-new-privileges   a setuid binary inside cannot raise
    //                       privilege, so an escape through one is closed.
    //   --pids-limit 512    a fork bomb ends the container, not the host.
    //   --memory 2g / --cpus 2   a runaway build cannot take the machine with
    //                       it.
    //
    // --rm so a killed run leaves nothing behind. /work is the only mount, and
    // mount_is_refused already refused the ones that would expose the host.
    char docker[16384];
    snprintf(docker, sizeof(docker),
             "docker run --rm -i --network none "
             "--cap-drop=ALL --cap-add=CHOWN --cap-add=DAC_OVERRIDE "
             "--security-opt no-new-privileges "
             "--pids-limit 512 --memory 2g --cpus 2 "
             "-v '%s:/work' -w /work %s%s%s "
             "--entrypoint /bin/sh '%s' -c '%s' 2>&1",
             absolute,
             *env_line ? "-e '" : "",
             env_line,
             *env_line ? "' " : "",
             image, command);

    // The buffer is 128 KB and escaping can expand up to 6x, so the captured
    // output is capped at 16 KB: a build log that needs more than that is
    // truncated by the host's max_tool_result_chars anyway.
    char output[16384];
    const int code = run_capture(docker, output, sizeof(output));

    // Escaping grows the text, so the buffer is sized to what can still
    // fit after escaping (worst case 6x for \uXXXX).
    char escaped[32768];
    json_escape(output, escaped, sizeof(escaped));
    snprintf(out, capacity,
             "{\"output\":\"container ran %s (exit %d):\\n%s\",\"is_error\":%s}",
             image, code, escaped, code == 0 ? "false" : "true");
    return 0;
}

// Lists what the host can offer, and says plainly when Docker is absent.
static int container_status(char* out, size_t capacity) {
    char version[4096];
    const int code = run_capture("docker version --format '{{.Server.Version}}' 2>&1",
                                 version, sizeof(version));
    if (code != 0) {
        char escaped[8192];
        json_escape(version, escaped, sizeof(escaped));
        snprintf(out, capacity,
                 "{\"output\":\"Docker is not usable from here: %s\\n"
                 "The agent keeps working on the host, with the host's "
                 "restrictions (bubblewrap, allowed root).\",\"is_error\":true}",
                 escaped);
        return 0;
    }

    char images[8192];
    run_capture("docker images --format '{{.Repository}}:{{.Tag}} {{.Size}}' 2>&1 | head -20",
                images, sizeof(images));

    char escaped_version[1024], escaped_images[16384];
    json_escape(version, escaped_version, sizeof(escaped_version));
    json_escape(images, escaped_images, sizeof(escaped_images));

    snprintf(out, capacity,
             "{\"output\":\"Docker daemon %s.\\nImages the host can run:\\n%s\\n"
             "container_run mounts ONLY the given directory: no $HOME, no ~/.ssh, "
             "no /etc of this machine.\",\"is_error\":false}",
             escaped_version, escaped_images);
    return 0;
}

// --- tool registry ---------------------------------------------------------

static const char* TOOL_SPECS[] = {
    "{\"name\":\"container_run\","
    "\"description\":\"Runs a shell command inside a disposable container instead "
    "of on this machine. Use it when the work needs freedom the host does not "
    "give: installing packages, running as root, deleting trees, or trying "
    "something you do not want to undo. Only the working directory is mounted; "
    "the host's home and credentials are not reachable. Nothing survives the "
    "container.\","
    "\"input_schema\":{\"type\":\"object\",\"properties\":{"
    "\"command\":{\"type\":\"string\",\"description\":\"Shell command to run inside the container\"},"
    "\"image\":{\"type\":\"string\",\"description\":\"Image to use (default winnex-code-cpp:xy)\"},"
    "\"workdir\":{\"type\":\"string\",\"description\":\"Host directory to mount at /work (default: the current one)\"},"
    "\"env\":{\"type\":\"string\",\"description\":\"Extra VAR=value to pass, one per call\"}"
    "},\"required\":[\"command\"]}}",

    "{\"name\":\"container_status\","
    "\"description\":\"Reports whether Docker is usable and which images the host "
    "can run. Call it before container_run when you are unsure.\","
    "\"input_schema\":{\"type\":\"object\",\"properties\":{}}}",
};

int winnex_plugin_tool_count(void) {
    return (int)(sizeof(TOOL_SPECS) / sizeof(TOOL_SPECS[0]));
}

const char* winnex_plugin_tool_spec(int index) {
    if (index < 0 || index >= winnex_plugin_tool_count()) return NULL;
    return TOOL_SPECS[index];
}

const char* winnex_plugin_tool_call(const char* name, const char* arguments) {
    if (!name) return NULL;

    // 128 KB: a build log fits, and the result is cut to max_tool_result_chars
    // by the host before it reaches the model anyway.
    char* out = malloc(131072);
    if (!out) return NULL;

    if (strcmp(name, "container_run") == 0) {
        container_run(arguments, out, 131072);
    } else if (strcmp(name, "container_status") == 0) {
        container_status(out, 131072);
    } else {
        snprintf(out, 131072, "{\"output\":\"unknown tool: %s\",\"is_error\":true}", name);
    }
    return out;
}
