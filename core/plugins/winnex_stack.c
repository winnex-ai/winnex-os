// winnex_stack.c — a plugin that exposes the Winnex stack to the agent.
//
// WHY A C FILE
// ------------
// The plugin boundary is C on purpose: a C++ plugin would have to match the
// host's compiler, standard library and ABI, and would stop loading the first
// time either changed. A `.so` exporting C functions loads into any host.
//
// WHAT IT EXPOSES
// ---------------
// Three parts of the stack that already exist on this machine, each through
// the tool that owns it rather than through a new interface:
//
//   vault      winnex-vault's rule — refuse to operate without a key
//   maestro    list the modules the Maestro registry knows
//   apis       the module's own registry: name → base URL
//
// The vault tool is the one worth explaining. Its README states the property:
// a key generated silently on first use encrypts successfully, the system
// starts, everything looks fine — and on the next restart the data is
// unrecoverable with no visible error. So this tool refuses when the key is
// absent rather than creating one.
//
// BSL 1.1 | pay@winnex.ai

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const char* NAME = "winnex-stack";
static const char* VERSION = "0.1.0";

const char* winnex_plugin_name(void) { return NAME; }
const char* winnex_plugin_version(void) { return VERSION; }

// --- JSON helpers ----------------------------------------------------------
//
// The answers are built by hand because the plugin cannot link a JSON library
// the host is free to change. The strings are escaped on the way out, which is
// the part that has to be right.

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


// --- vault -----------------------------------------------------------------

// The key resolution chain the vault documents, and nothing beyond it:
// WSAFE_ENCRYPTION_KEY, then a key file. No silent generation.
static const char* VAULT_KEY_ENV = "WSAFE_ENCRYPTION_KEY";
// Caminho relativo ao HOME de quem instala. Constante absoluta num arquivo
// versionado publica o nome de usuário de uma máquina específica.
static const char* VAULT_KEY_FILE_REL = "/winnex-stack/winnex-vault/.vault_key";

// Junta $HOME + sufixo num buffer do chamador. Sem HOME, o caminho fica vazio
// e a checagem de access() falha como deve — nunca cai num caminho de outra
// máquina.
static void caminho_do_home(const char* sufixo, char* destino, size_t capacidade) {
    const char* home = getenv("HOME");
    if (!home || !*home) { destino[0] = '\0'; return; }
    snprintf(destino, capacidade, "%s%s", home, sufixo);
}

static int vault_status(char* out, size_t capacity) {
    char caminho[512];
    caminho_do_home(VAULT_KEY_FILE_REL, caminho, sizeof(caminho));
    const char* env = getenv(VAULT_KEY_ENV);
    if (env && *env) {
        snprintf(out, capacity,
                 "{\"output\":\"vault: key found in $%s (%zu chars). "
                 "The vault can operate.\",\"is_error\":false}",
                 VAULT_KEY_ENV, strlen(env));
        return 0;
    }

    if (caminho[0] && access(caminho, R_OK) == 0) {
        snprintf(out, capacity,
                 "{\"output\":\"vault: key file present at %s. "
                 "The vault can operate.\",\"is_error\":false}",
                 caminho);
        return 0;
    }

    // The important case. Saying "no key" is what stops a caller from
    // proceeding and finding out after the restart.
    snprintf(out, capacity,
             "{\"output\":\"vault: NO KEY. The vault refuses to operate.\\n"
             "Set $%s or create %s.\\n"
             "A key generated silently here would encrypt successfully and "
             "be unrecoverable after a restart, with no visible error — which "
             "is exactly why the vault refuses instead.\",\"is_error\":true}",
             VAULT_KEY_ENV, caminho);
    return 0;
}

// --- maestro ---------------------------------------------------------------

static const char* MAESTRO_MODULES_REL =
    "/winnex_maestro/winnex/backend/app/modules";

static int maestro_modules(char* out, size_t capacity) {
    char caminho[512];
    caminho_do_home(MAESTRO_MODULES_REL, caminho, sizeof(caminho));
    if (!caminho[0]) {
        snprintf(out, capacity,
                 "{\"output\":\"maestro: $HOME is not set\",\"is_error\":true}");
        return 0;
    }
    char command[512];
    snprintf(command, sizeof(command),
             "ls -1 %s 2>/dev/null | grep -v '^__' | grep -v '\\.pyc' | head -40",
             caminho);

    FILE* pipe = popen(command, "r");
    if (!pipe) {
        snprintf(out, capacity, "{\"output\":\"cannot read the Maestro modules\",\"is_error\":true}");
        return 0;
    }

    char listing[4096];
    size_t used = fgets(listing, sizeof(listing), pipe) ? strlen(listing) : 0;
    char line[256];
    while (fgets(line, sizeof(line), pipe) && used + strlen(line) + 8 < sizeof(listing)) {
        size_t length = strlen(line);
        if (length > 0 && line[length - 1] == '\n') line[--length] = '\0';
        used += (size_t)snprintf(listing + used, sizeof(listing) - used, "%s ", line);
    }
    pclose(pipe);

    char escaped[8192];
    json_escape(listing, escaped, sizeof(escaped));
    snprintf(out, capacity,
             "{\"output\":\"Maestro modules (from the registry directory):\\n%s\","
             "\"is_error\":false}", escaped);
    return 0;
}

// --- apis ------------------------------------------------------------------

static const char* API_REGISTRY_REL =
    "/winnex_maestro/winnex/backend/app/utils/registry.py";

static int api_registry(char* out, size_t capacity) {
    char API_REGISTRY[512];
    caminho_do_home(API_REGISTRY_REL, API_REGISTRY, sizeof(API_REGISTRY));
    if (!API_REGISTRY[0] || access(API_REGISTRY, R_OK) != 0) {
        snprintf(out, capacity,
                 "{\"output\":\"the Maestro registry is not present (set $HOME and install Maestro)\",\"is_error\":true}");
        return 0;
    }
    snprintf(out, capacity,
             "{\"output\":\"The dynamic API registry is %s.\\n"
             "It maps a name to a service, a processor or a validator, and the "
             "route modules call get_service(name) at request time.\\n"
             "A module registers by writing to it; nothing is generated.\\n"
             "To add one: create a directory under app/modules with routes.py "
             "exposing `router`, and register the service by name.\","
             "\"is_error\":false}", API_REGISTRY);
    return 0;
}

// --- tool registry ---------------------------------------------------------

static const char* TOOL_SPECS[] = {
    "{\"name\":\"winnex_vault_status\","
    "\"description\":\"Check whether the Winnex vault has a key. "
    "The vault refuses to operate without one: a silently generated key "
    "encrypts successfully and becomes unrecoverable after a restart.\","
    "\"input_schema\":{\"type\":\"object\",\"properties\":{}}}",

    "{\"name\":\"winnex_maestro_modules\","
    "\"description\":\"List the modules the Winnex Maestro backend registers.\","
    "\"input_schema\":{\"type\":\"object\",\"properties\":{}}}",

    "{\"name\":\"winnex_api_registry\","
    "\"description\":\"Explain how the Maestro dynamic API registry works and "
    "where it lives.\","
    "\"input_schema\":{\"type\":\"object\",\"properties\":{}}}",
};

int winnex_plugin_tool_count(void) {
    return (int)(sizeof(TOOL_SPECS) / sizeof(TOOL_SPECS[0]));
}

const char* winnex_plugin_tool_spec(int index) {
    if (index < 0 || index >= winnex_plugin_tool_count()) return NULL;
    return TOOL_SPECS[index];
}

// Returns a malloc'd string; the host copies it and never frees it, so the
// allocation is deliberate and leaks one small block per call.
const char* winnex_plugin_tool_call(const char* name, const char* arguments) {
    (void)arguments;
    if (!name) return NULL;

    char* out = malloc(16384);
    if (!out) return NULL;

    if (strcmp(name, "winnex_vault_status") == 0) {
        vault_status(out, 16384);
    } else if (strcmp(name, "winnex_maestro_modules") == 0) {
        maestro_modules(out, 16384);
    } else if (strcmp(name, "winnex_api_registry") == 0) {
        api_registry(out, 16384);
    } else {
        snprintf(out, 16384,
                 "{\"output\":\"unknown tool: %s\",\"is_error\":true}", name);
    }
    return out;
}
