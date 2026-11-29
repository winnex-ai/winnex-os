// plugin.cpp — loading shared objects and running hooks.

#include "winnex/plugin.hpp"

#include "winnex/tools.hpp"   // ToolResult, for the hook signature

#include <dlfcn.h>

#include <filesystem>
#include <memory>

namespace fs = std::filesystem;

namespace winnex {
namespace {

// The C entry points. Typedef'd rather than declared so a missing one is a
// null pointer, not a link error.
using name_fn = const char* (*)();
using version_fn = const char* (*)();
using count_fn = int (*)();
using spec_fn = const char* (*)(int);
using call_fn = const char* (*)(const char*, const char*);

struct Handle {
    void* library = nullptr;
    ~Handle() {
        if (library) ::dlclose(library);
    }
};

}  // namespace

std::vector<PluginApi> load_plugins(const std::string& directory,
                                    std::vector<std::string>* errors) {
    std::vector<PluginApi> plugins;

    std::error_code ec;
    if (!fs::is_directory(directory, ec)) {
        if (errors) errors->push_back("not a directory: " + directory);
        return plugins;
    }

    for (const auto& entry : fs::directory_iterator(directory, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        if (entry.path().extension() != ".so") continue;

        const std::string path = entry.path().string();

        // RTLD_NOW resolves every symbol at load: a plugin missing an entry
        // point fails here, with the loader's reason, instead of crashing at
        // the first call.
        void* library = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!library) {
            if (errors) errors->push_back(path + ": " + ::dlerror());
            continue;
        }

        auto name = reinterpret_cast<name_fn>(::dlsym(library, "winnex_plugin_name"));
        auto version = reinterpret_cast<version_fn>(::dlsym(library, "winnex_plugin_version"));
        auto count = reinterpret_cast<count_fn>(::dlsym(library, "winnex_plugin_tool_count"));
        auto spec = reinterpret_cast<spec_fn>(::dlsym(library, "winnex_plugin_tool_spec"));
        auto call = reinterpret_cast<call_fn>(::dlsym(library, "winnex_plugin_tool_call"));

        if (!name || !count || !spec || !call) {
            // Naming the missing symbol is what turns "plugin did not load"
            // into something a plugin author can fix.
            std::string missing;
            if (!name) missing += "winnex_plugin_name ";
            if (!count) missing += "winnex_plugin_tool_count ";
            if (!spec) missing += "winnex_plugin_tool_spec ";
            if (!call) missing += "winnex_plugin_tool_call ";
            if (errors) errors->push_back(path + ": missing " + missing);
            ::dlclose(library);
            continue;
        }

        PluginApi plugin;
        plugin.name = name();
        plugin.version = version ? version() : "";

        const int total = count();
        for (int i = 0; i < total; ++i) {
            const char* raw = spec(i);
            if (!raw) continue;
            try {
                const auto parsed = json::parse(raw);
                ToolSpec tool;
                tool.name = parsed.value("name", "");
                tool.description = parsed.value("description", "");
                tool.input_schema = parsed.value("input_schema", json{{"type", "object"}});
                if (!tool.name.empty()) plugin.tools.push_back(tool);
            } catch (const std::exception& exception) {
                if (errors) {
                    errors->push_back(path + ": tool " + std::to_string(i) +
                                      " has an invalid spec: " + exception.what());
                }
            }
        }

        // The library stays open for the process: the call function points
        // into it, and unloading would leave a dangling pointer.
        static std::vector<std::unique_ptr<Handle>> keep_alive;
        auto handle = std::make_unique<Handle>();
        handle->library = library;
        keep_alive.push_back(std::move(handle));

        plugin.call = [call](const std::string& tool, const std::string& arguments) {
            const char* answer = call(tool.c_str(), arguments.c_str());
            return answer ? std::string(answer) : std::string();
        };

        plugins.push_back(std::move(plugin));
    }

    return plugins;
}

HookVerdict run_hooks(const std::vector<Hook>& hooks, HookPoint point,
                      const ContentBlock& call) {
    // The points that run before a result exists pass an empty one; a hook
    // that ignores it cannot tell the difference, and a hook that reads it at
    // BeforeTool has nothing to read either way.
    static const ToolResult kNone;
    return run_hooks(hooks, point, call, kNone);
}

HookVerdict run_hooks(const std::vector<Hook>& hooks, HookPoint point,
                      const ContentBlock& call, const ToolResult& result) {
    HookVerdict verdict;
    for (const auto& hook : hooks) {
        const HookVerdict answer = hook(point, call, result);
        if (!answer.allow) {
            // First veto wins. Averaging policies is how a security rule gets
            // diluted; one hook saying no is enough.
            return answer;
        }
        if (!answer.replacement.empty()) verdict.replacement = answer.replacement;
    }
    return verdict;
}

}  // namespace winnex
