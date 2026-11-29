// subagent.hpp — a child agent with its own tools, prompt and context.
//
// WHY THIS IS A THREAD AND NOT A PROCESS
// --------------------------------------
// A subagent is a `Client` with a narrower ToolContext. Running it in a thread
// shares the loaded configuration and the MCP connections, and costs nothing
// to start. A process would reload the tools and re-handshake every server for
// a job that may take one turn.
//
// WHAT MAKES IT A SUBAGENT AND NOT A FUNCTION CALL
// ------------------------------------------------
// Three things, and each one is a decision:
//
//   * **Its own conversation.** The child does not see the parent's history
//     and the parent does not see the child's — only the summary it returns.
//     Sharing the history would make every subagent pay for the parent's
//     context and defeat the purpose.
//
//   * **Its own tool set.** A subagent that can run Bash is not a research
//     assistant, it is the parent with a different prompt. Restricting tools
//     is what makes the role real.
//
//   * **A budget of its own.** A child that spends without limit turns one
//     expensive task into N expensive tasks. The budget is the parent's
//     remaining allowance, divided.
//
// WHAT IT IS NOT
// --------------
// Not a sandbox. A subagent with Bash reaches what the parent reaches. The
// confinement is the same ToolContext, and pretending otherwise would be the
// kind of claim that gets someone hurt.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_SUBAGENT_HPP
#define WINNEX_SUBAGENT_HPP

#include <string>
#include <vector>

#include "winnex/tools.hpp"     // ToolContext, ToolSpec

namespace winnex {

// Declared, not included: client.hpp includes this header to hold a vector of
// AgentSpec, so including it back is a cycle. Only references to these types
// appear below.
struct ClientConfig;

// One role the parent may delegate to.
struct AgentSpec {
    std::string name;         // how the parent asks for it
    std::string description;  // when to ask for it — this is what the model reads
    std::string system_prompt;
    //: Tools the child may use. Empty means "the built-in set", which is the
    //: wrong default for a restricted role and is refused at load time.
    std::vector<std::string> tools;
    int max_turns = 8;
};

// Result of one delegation.
//
// The token counts are repeated here rather than reusing `Usage` from
// client.hpp: this header is included BY client.hpp, so naming a type from it
// would close a cycle. Four integers are cheaper than a cycle.
struct SubagentUsage {
    long long input_tokens = 0;
    long long output_tokens = 0;
    long long cache_read_tokens = 0;
};

struct SubagentResult {
    bool completed = false;
    std::string text;
    std::string error;
    int turns = 0;
    SubagentUsage usage;
};

// Builds the ToolSpec the parent calls to delegate. The description carries
// the role description, because that is what makes the model choose it.
ToolSpec delegation_spec(const AgentSpec& spec);

// Builds the ToolContext a child runs with: the parent's filesystem scope, the
// child's tool list, and any tool the parent denied still denied.
//
// Exposed rather than private because it is the property that makes a role
// real, and a property that cannot be tested is a property that quietly stops
// holding. A child that could re-enable a denied tool would make
// `--disallowed Bash` meaningless the moment a subagent exists.
ToolContext child_context_for(const ToolContext& parent, const AgentSpec& spec);

// Runs one subagent to completion on its own conversation.
//
// `parent_config` supplies the provider and model; `parent_context` supplies
// the filesystem scope, which the child inherits rather than widens.
SubagentResult run_subagent(const AgentSpec& spec, const std::string& task,
                            const ClientConfig& parent_config,
                            const ToolContext& parent_context);

// Parses the `--agents` value: either inline JSON or a path to a JSON file.
//
// Shape, matching what a caller switching from another tool would already
// have:
//
//   [{"name": "researcher", "description": "...", "prompt": "...",
//     "tools": ["Read", "Grep"], "max_turns": 6}]
//
// A spec with no tools is refused: see the note above about what makes a
// role real.
std::vector<AgentSpec> parse_agents(const std::string& source,
                                    std::vector<std::string>* errors);

}  // namespace winnex

#endif  // WINNEX_SUBAGENT_HPP
