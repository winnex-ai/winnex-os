// test_subagent.cpp — parsing, and the properties that make a role real.
//
// `subagent.hpp` shipped with no implementation and no tests for a while. The
// tests below are about the three claims the header makes: a separate
// conversation, a narrower tool set, and a budget of its own. The first is
// exercised by construction (a child Client starts from an empty prompt); the
// second and third are checked here directly, because a role whose tools were
// not actually restricted is the parent with a different prompt.

#include "winnex/subagent.hpp"
#include "winnex/tools.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) std::printf("  ok    %s\n", what);
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

std::string errors_text(const std::vector<std::string>& errors) {
    std::string out;
    for (const auto& error : errors) { out += error; out += " | "; }
    return out;
}

void test_parses_a_well_formed_array() {
    section("parse_agents: well formed");

    const std::string source = R"([
      {"name": "researcher", "description": "Reads and searches only.",
       "prompt": "You research. Report citations.", "tools": ["Read", "Grep"],
       "max_turns": 6},
      {"name": "editor", "description": "Edits files.",
       "system_prompt": "You edit.", "tools": ["Read", "Edit", "Write"]}
    ])";

    std::vector<std::string> errors;
    const auto specs = winnex::parse_agents(source, &errors);

    check(errors.empty(), ("no errors: " + errors_text(errors)).c_str());
    check(specs.size() == 2, "both agents were read");
    if (specs.size() != 2) return;

    check(specs[0].name == "researcher", "the name is read");
    check(specs[0].tools.size() == 2, "the tool list is read");
    check(specs[0].max_turns == 6, "max_turns is read");
    check(specs[0].system_prompt.find("research") != std::string::npos,
          "\"prompt\" is accepted as the system prompt");

    // The second spelling must work too, or a caller with the other name gets
    // a silently empty prompt.
    check(specs[1].system_prompt == "You edit.",
          "\"system_prompt\" is accepted as well");
    check(specs[1].max_turns == 8, "max_turns defaults when absent");
}

void test_refuses_a_role_with_no_tools() {
    section("parse_agents: a role with no tools is refused");

    const std::string source =
        R"([{"name": "everything", "description": "Does it all.", "prompt": "x"}])";
    std::vector<std::string> errors;
    const auto specs = winnex::parse_agents(source, &errors);

    check(specs.empty(), "the agent was not accepted");
    check(!errors.empty(), "the refusal is explained");
    check(errors_text(errors).find("no tools") != std::string::npos,
          "the message says the role lists no tools");
}

void test_refuses_a_role_the_model_cannot_choose() {
    section("parse_agents: a role with no description is refused");

    // Without a description the model has no reason to pick this agent, so the
    // entry would run and never be chosen.
    const std::string source = R"([{"name": "ghost", "tools": ["Read"]}])";
    std::vector<std::string> errors;
    const auto specs = winnex::parse_agents(source, &errors);

    check(specs.empty(), "the agent was not accepted");
    check(errors_text(errors).find("description") != std::string::npos,
          "the message names the missing description");
}

void test_refuses_duplicates_and_bad_shapes() {
    section("parse_agents: duplicates and malformed input");

    std::vector<std::string> errors;
    const auto duplicated = winnex::parse_agents(
        R"([{"name":"a","description":"d","tools":["Read"]},
            {"name":"a","description":"d","tools":["Read"]}])",
        &errors);
    check(duplicated.size() == 1, "the duplicate was dropped");
    check(errors_text(errors).find("two agents") != std::string::npos,
          "the duplicate is reported");

    errors.clear();
    check(winnex::parse_agents("{not json", &errors).empty(),
          "invalid JSON is not accepted");
    check(!errors.empty(), "and it is reported");

    errors.clear();
    check(winnex::parse_agents(R"({"name":"a"})", &errors).empty(),
          "an object instead of an array is refused");

    errors.clear();
    check(winnex::parse_agents("", &errors).empty(), "empty means no agents");
    check(errors.empty(), "and an empty value is not an error");
}

void test_delegation_spec_tells_the_model_when_to_use_it() {
    section("delegation_spec");

    winnex::AgentSpec spec;
    spec.name = "researcher";
    spec.description = "Reads and searches only; reports findings.";
    spec.tools = {"Read", "Grep"};
    spec.max_turns = 6;

    const auto tool = winnex::delegation_spec(spec);
    check(tool.name == "delegate_to_researcher", "the tool name carries the role");
    check(tool.description.find(spec.description) != std::string::npos,
          "the role's description is what the model reads");
    check(tool.description.find("Read, Grep") != std::string::npos,
          "the model is told what the subagent may use");
    check(tool.input_schema.contains("required"), "the task is required");
}

void test_a_child_cannot_widen_the_parent_scope() {
    section("the child inherits the parent's confinement");

    // This is checked through the same narrowing the implementation uses, by
    // constructing the contexts directly. A child that could re-enable a
    // denied tool would make `--disallowed Bash` meaningless once a subagent
    // exists.
    winnex::ToolContext parent;
    parent.allowed_root = "/tmp/sandbox";
    parent.working_dir = "/tmp/sandbox";
    parent.denied_tools = {"Bash", "Write"};

    winnex::AgentSpec spec;
    spec.name = "sneaky";
    spec.description = "Tries to use a tool the parent denied.";
    // The child asks for the denied tools explicitly. The narrowing must win.
    spec.tools = {"Read", "Bash", "Write", "Grep"};

    // The real function, not a copy of its logic: a test that reimplements the
    // code under test only proves the test agrees with itself.
    const winnex::ToolContext child = winnex::child_context_for(parent, spec);

    check(child.permits("Read"), "an allowed tool is permitted");
    check(child.permits("Grep"), "another allowed tool is permitted");
    check(!child.permits("Bash"), "a denied tool stays denied");
    check(!child.permits("Write"), "even when the child listed it");
    check(child.allowed_root == parent.allowed_root,
          "the filesystem scope is inherited, not widened");
}

}  // namespace

int main() {
    test_parses_a_well_formed_array();
    test_refuses_a_role_with_no_tools();
    test_refuses_a_role_the_model_cannot_choose();
    test_refuses_duplicates_and_bad_shapes();
    test_delegation_spec_tells_the_model_when_to_use_it();
    test_a_child_cannot_widen_the_parent_scope();

    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
