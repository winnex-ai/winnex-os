// plugin.hpp — extending the agent without recompiling it.
//
// WHY THIS SHAPE
// --------------
// Two things need extending at runtime: the tools the model can call, and the
// points where the harness intervenes (before a tool runs, after it returns).
// Both are the same problem — a name, a contract, and a registry — so they
// share one loader.
//
// The contract is deliberately the smallest one that is still useful: a plugin
// is a shared object exposing C functions with a fixed signature. No C++ ABI
// across the boundary (name mangling and stdlib versions differ), no embedded
// interpreter (the point is to avoid one), no reflection.
//
// MODELLED ON THE MAESTRO REGISTRY
// -------------------------------
// The Maestro registers modules by name into a registry and looks them up at
// use time (`app/utils/registry.py`). The same idea, with one difference that
// matters here: a plugin that fails to load is reported and skipped. The
// Maestro runs one process it controls; this agent loads objects it did not
// build, and one broken plugin must not take the session with it.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_PLUGIN_HPP
#define WINNEX_PLUGIN_HPP

#include <functional>
#include <map>
#include <string>
#include <vector>

#include "winnex/message.hpp"

namespace winnex {

// Forward declaration instead of including tools.hpp.
//
// tools.hpp now includes THIS header, because the ToolContext carries the
// hooks. Including tools.hpp here as well closes the cycle and neither header
// ends up with a complete type. The hook signature only needs `ToolResult` by
// reference, so a declaration is enough.
struct ToolResult;

// The ABI a plugin must expose. Every function takes and returns C strings so
// nothing about C++ crosses the boundary.
//
//   const char* winnex_plugin_name()
//   const char* winnex_plugin_version()
//   int         winnex_plugin_tool_count()
//   const char* winnex_plugin_tool_spec(int index)   JSON ToolSpec
//   const char* winnex_plugin_tool_call(const char* name, const char* args_json)
//
// A call returns a JSON object: {"output": "...", "is_error": true|false}
struct PluginApi {
    std::string name;
    std::string version;
    std::vector<ToolSpec> tools;
    // Dispatches a call. The plugin answers in JSON, so a plugin written in C
    // can answer without knowing the C++ types.
    std::function<std::string(const std::string& tool, const std::string& arguments)> call;
};

// Loads every `.so` in a directory. A plugin that fails is reported in
// `errors` and skipped: one bad object must not stop the session.
std::vector<PluginApi> load_plugins(const std::string& directory,
                                    std::vector<std::string>* errors);

// --- hooks -----------------------------------------------------------------
//
// Where the harness may intervene. Each hook is a function the host calls at a
// fixed point, and the decision it returns is what the harness obeys.
enum class HookPoint {
    BeforeTool,   // may veto a call
    AfterTool,    // may rewrite the result
    BeforeTurn,   // may rewrite the prompt
    AfterTurn,    // observes the answer
};

struct HookVerdict {
    bool allow = true;
    std::string replacement;   // used by AfterTool and BeforeTurn
    std::string reason;        // shown to the model when allow is false
};

using Hook = std::function<HookVerdict(HookPoint, const ContentBlock&, const ToolResult&)>;

// Runs the hooks for a point and returns the first veto, if any.
//
// "First veto wins" rather than "majority": a hook that says no is a policy,
// and averaging policies is how a security rule gets diluted.
//
// The two-argument form covers the points that have no result yet
// (BeforeTool, BeforeTurn); the three-argument form is for AfterTool and
// AfterTurn. Splitting them keeps `ToolResult` out of this header's
// requirements, which is what lets tools.hpp include it.
HookVerdict run_hooks(const std::vector<Hook>& hooks, HookPoint point,
                      const ContentBlock& call);
HookVerdict run_hooks(const std::vector<Hook>& hooks, HookPoint point,
                      const ContentBlock& call, const ToolResult& result);

}  // namespace winnex

#endif  // WINNEX_PLUGIN_HPP
