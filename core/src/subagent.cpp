// subagent.cpp — a child agent with its own conversation, tools and budget.
//
// The header explains why a subagent is a thread and not a process, and what
// makes it a role rather than a function call. This file is the part that has
// to be true for those claims to hold:
//
//   * the child's conversation is genuinely separate — it starts empty and
//     only its final text crosses back;
//   * its tool set is genuinely narrower — the child gets a copy of the
//     parent's ToolContext with `allowed_tools` replaced, so a role that may
//     not run Bash cannot run Bash;
//   * its budget is genuinely its own — a child that spends without limit
//     turns one expensive task into N.
//
// WHAT THE CHILD INHERITS AND WHAT IT DOES NOT
// --------------------------------------------
// Inherits: the working directory, the sandbox root, the extra roots, the
// limits, the provider and the model. A child that could widen its own
// filesystem scope would make the parent's restriction meaningless.
//
// Does not inherit: the conversation, the accumulated cost, the tool set.
//
// BSL 1.1 | pay@winnex.ai

#include "winnex/subagent.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "winnex/client.hpp"
#include "winnex/tools.hpp"

namespace winnex {
ToolContext child_context_for(const ToolContext& parent, const AgentSpec& spec) {
    ToolContext child = parent;
    child.allowed_tools = spec.tools;
    // A denied tool stays denied. The child is a narrower view of the parent,
    // never a different view: `--disallowed Bash` in the parent must not be
    // undoable by a child that lists Bash in its own tools.
    for (const auto& denied : parent.denied_tools) {
        if (std::find(child.allowed_tools.begin(), child.allowed_tools.end(), denied) ==
            child.allowed_tools.end()) {
            continue;
        }
        child.allowed_tools.erase(
            std::remove(child.allowed_tools.begin(), child.allowed_tools.end(), denied),
            child.allowed_tools.end());
    }
    return child;
}

namespace {

std::string join(const std::vector<std::string>& values, const char* separator) {
    std::string out;
    for (const auto& value : values) {
        if (!out.empty()) out += separator;
        out += value;
    }
    return out;
}

}  // namespace

ToolSpec delegation_spec(const AgentSpec& spec) {
    // The description is what the model reads when deciding whether to
    // delegate, so it carries the role description verbatim rather than a
    // generic "delegate to a subagent".
    ToolSpec tool;
    tool.name = "delegate_to_" + spec.name;
    tool.description =
        "Hand a task to the '" + spec.name + "' subagent. " + spec.description +
        " The subagent starts with its own empty conversation, can use only: " +
        join(spec.tools, ", ") +
        ". It returns a summary; you do not see its intermediate steps. "
        "Use it for a self-contained job that would otherwise fill your "
        "context with detail you do not need.";
    tool.input_schema = {
        {"type", "object"},
        {"properties",
         {{"task", {{"type", "string"},
                    {"description", "The task, stated fully — the subagent cannot "
                                    "see your conversation."}}}}},
        {"required", json::array({"task"})},
    };
    return tool;
}

SubagentResult run_subagent(const AgentSpec& spec, const std::string& task,
                            const ClientConfig& parent_config,
                            const ToolContext& parent_context) {
    SubagentResult result;

    if (spec.tools.empty()) {
        // Refused at run time as well as at load time: a spec built in code
        // rather than parsed never passes through `parse_agents`.
        result.error = "subagent '" + spec.name +
                       "' has no tools; a role with every tool is not a role";
        return result;
    }
    if (task.empty()) {
        result.error = "the task is empty";
        return result;
    }

    // Each child gets its own config. Copying rather than sharing means a
    // child's budget or turn limit cannot leak back into the parent's.
    ClientConfig child_config = parent_config;
    child_config.max_turns = spec.max_turns > 0 ? spec.max_turns : 8;
    child_config.system_prompt = spec.system_prompt;
    // A child does not grow the parent's cost counters: `Client` accumulates
    // into its own `total_usage_`, and this one is destroyed when the child
    // finishes. The parent adds `result.usage` itself.
    child_config.local_model = {};   // a summariser per child is not worth it

    try {
        Client child(child_config, child_context_for(parent_context, spec));
        const RunResult run = child.run(task);
        result.completed = run.completed;
        result.text = run.final_text;
        result.turns = run.turns;
        result.usage.input_tokens = run.usage.input_tokens;
        result.usage.output_tokens = run.usage.output_tokens;
        result.usage.cache_read_tokens = run.usage.cache_read_tokens;
        if (!run.completed) {
            result.error = run.stop_reason.empty() ? "the subagent did not finish"
                                                   : run.stop_reason;
        }
    } catch (const std::exception& exception) {
        result.error = std::string("the subagent failed to start: ") + exception.what();
    }
    return result;
}

std::vector<AgentSpec> parse_agents(const std::string& source,
                                    std::vector<std::string>* errors) {
    std::vector<AgentSpec> specs;
    auto report = [errors](const std::string& message) {
        if (errors) errors->push_back(message);
    };

    if (source.empty()) return specs;

    // Inline JSON, or a path. A value that starts with '[' or '{' is inline;
    // anything else is a filename. Guessing wrong is worse than failing: a
    // file named like JSON is rare, and a silent parse of a filename as JSON
    // would produce a confusing error.
    std::string text = source;
    const std::size_t first = source.find_first_not_of(" \t\r\n");
    if (first != std::string::npos && source[first] != '[' && source[first] != '{') {
        std::ifstream file(source);
        if (!file) {
            report("cannot read the agents file: " + source);
            return specs;
        }
        std::ostringstream buffer;
        buffer << file.rdbuf();
        text = buffer.str();
    }

    const json parsed = json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded()) {
        report("the agents value is not valid JSON");
        return specs;
    }
    if (!parsed.is_array()) {
        report("the agents value must be a JSON array");
        return specs;
    }

    for (const auto& entry : parsed) {
        if (!entry.is_object()) {
            report("an agent entry is not an object");
            continue;
        }
        AgentSpec spec;
        spec.name = entry.value("name", "");
        // Accept "prompt" as well as "system_prompt": a caller switching from
        // another tool already has the first spelling.
        spec.system_prompt = entry.contains("system_prompt")
                                 ? entry.value("system_prompt", "")
                                 : entry.value("prompt", "");
        spec.description = entry.value("description", "");
        spec.max_turns = entry.value("max_turns", 8);

        if (spec.name.empty()) {
            report("an agent entry has no name");
            continue;
        }
        if (spec.description.empty()) {
            // Without a description the model has no reason to pick this
            // agent over doing the work itself, so the entry is useless even
            // though it would run.
            report("agent '" + spec.name + "' has no description, so the model "
                   "would never choose it");
            continue;
        }
        if (entry.contains("tools") && entry["tools"].is_array()) {
            for (const auto& tool : entry["tools"]) {
                if (tool.is_string()) spec.tools.push_back(tool.get<std::string>());
            }
        }
        if (spec.tools.empty()) {
            // See the header: a role with every tool is the parent with a
            // different prompt.
            report("agent '" + spec.name + "' lists no tools; a restricted role "
                   "must say which tools it may use");
            continue;
        }
        if (spec.max_turns <= 0) {
            report("agent '" + spec.name + "' has max_turns <= 0");
            continue;
        }

        bool duplicate = false;
        for (const auto& existing : specs) {
            if (existing.name == spec.name) duplicate = true;
        }
        if (duplicate) {
            report("two agents are named '" + spec.name + "'");
            continue;
        }
        specs.push_back(std::move(spec));
    }
    return specs;
}

}  // namespace winnex
