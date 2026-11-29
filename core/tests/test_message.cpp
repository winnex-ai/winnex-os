// test_message.cpp — the protocol types must survive a round trip.
//
// A round-trip failure here is silent at runtime: the request still succeeds
// and the model simply behaves worse. That is why every block type is tested
// for exact reconstruction rather than "does not crash".

#include "winnex/message.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) {
        std::printf("  ok    %s\n", what);
    } else {
        std::printf("  FAIL  %s\n", what);
        ++failures;
    }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

void test_text_roundtrip() {
    section("text block");

    const auto block = winnex::ContentBlock::make_text("hello");
    const auto json = block.to_json();
    check(json["type"] == "text", "type is text");
    check(json["text"] == "hello", "text preserved");

    const auto back = winnex::ContentBlock::from_json(json);
    check(back.kind == winnex::ContentBlock::Kind::Text, "kind preserved");
    check(back.text == "hello", "content preserved");
}

void test_thinking_keeps_signature() {
    section("thinking block");

    // The provider rejects a replayed thinking block whose signature was
    // dropped, so this field is not optional decoration.
    const auto block = winnex::ContentBlock::make_thinking("reasoning", "sig-abc");
    const auto json = block.to_json();
    check(json["type"] == "thinking", "type is thinking");
    check(json["thinking"] == "reasoning", "reasoning preserved");
    check(json["signature"] == "sig-abc", "signature preserved");

    const auto back = winnex::ContentBlock::from_json(json);
    check(back.signature == "sig-abc", "signature survives the round trip");
}

void test_tool_use_roundtrip() {
    section("tool_use block");

    winnex::json input = {{"file_path", "/tmp/x"}, {"limit", 10}};
    const auto block = winnex::ContentBlock::make_tool_use("call-1", "Read", input);
    const auto json = block.to_json();

    check(json["type"] == "tool_use", "type is tool_use");
    check(json["id"] == "call-1", "id preserved");
    check(json["name"] == "Read", "name preserved");
    check(json["input"]["file_path"] == "/tmp/x", "input preserved");

    const auto back = winnex::ContentBlock::from_json(json);
    check(back.tool_id == "call-1", "id survives");
    check(back.tool_input["limit"] == 10, "input survives");
}

void test_tool_result_shapes() {
    section("tool_result block");

    // A result may arrive as a string or as an array of text blocks; both
    // occur in practice and must flatten the same way.
    const winnex::json as_string = {
        {"type", "tool_result"}, {"tool_use_id", "call-1"}, {"content", "plain output"}};
    check(winnex::ContentBlock::from_json(as_string).tool_output == "plain output",
          "string content");

    const winnex::json as_array = {
        {"type", "tool_result"},
        {"tool_use_id", "call-1"},
        {"content", winnex::json::array({{{"type", "text"}, {"text", "line one"}},
                                         {{"type", "text"}, {"text", "line two"}}})}};
    const auto flattened = winnex::ContentBlock::from_json(as_array);
    check(flattened.tool_output == "line one\nline two", "array content joins with newline");

    const auto error = winnex::ContentBlock::from_json(
        {{"type", "tool_result"}, {"tool_use_id", "c"}, {"content", "boom"}, {"is_error", true}});
    check(error.is_error, "error flag preserved");
}

void test_unknown_block_is_not_dropped() {
    section("unknown block");

    // Losing content silently is worse than carrying it as text: the model
    // sees a changed conversation with no error anywhere.
    const winnex::json exotic = {{"type", "redacted_reasoning"}, {"data", "xyz"}};
    const auto block = winnex::ContentBlock::from_json(exotic);
    check(block.kind == winnex::ContentBlock::Kind::Text, "unknown becomes text");
    check(block.text.find("redacted_reasoning") != std::string::npos,
          "unknown block's content is preserved");
}

void test_message_roundtrip() {
    section("message");

    const auto message = winnex::Message::user(
        {winnex::ContentBlock::make_text("first"), winnex::ContentBlock::make_text("second")});
    const auto json = message.to_json();

    check(json["role"] == "user", "role");
    check(json["content"].size() == 2, "two blocks");

    const auto back = winnex::Message::from_json(json);
    check(back.role == winnex::Message::Role::User, "role survives");
    check(back.content.size() == 2, "blocks survive");
    check(back.flat_text() == "first\nsecond", "flat_text joins blocks");
}

void test_string_content_becomes_text_block() {
    section("string content");

    const auto message = winnex::Message::from_json({{"role", "user"}, {"content", "plain"}});
    check(message.content.size() == 1, "one block created");
    check(message.content[0].text == "plain", "text preserved");
}

void test_completion_parses_usage() {
    section("completion");

    const winnex::json response = {
        {"model", "deepseek-flash"},
        {"stop_reason", "tool_use"},
        {"content",
         winnex::json::array({{{"type", "text"}, {"text", "let me look"}},
                              {{"type", "tool_use"},
                               {"id", "c1"},
                               {"name", "Read"},
                               {"input", {{"file_path", "/x"}}}}})},
        {"usage",
         {{"input_tokens", 12},
          {"output_tokens", 34},
          {"cache_read_input_tokens", 56},
          {"cache_creation_input_tokens", 0}}}};

    const auto completion = winnex::Completion::from_json(response);
    check(completion.model == "deepseek-flash", "model");
    check(completion.stop_reason == "tool_use", "stop reason");
    check(completion.input_tokens == 12, "input tokens");
    check(completion.output_tokens == 34, "output tokens");
    // The cost argument rests on this field; a parser that dropped it would
    // make every session look like a cache miss.
    check(completion.cache_read_tokens == 56, "cache read tokens");
    check(completion.wants_tools(), "wants_tools reflects stop_reason");
    check(completion.tool_calls().size() == 1, "one tool call extracted");
    check(completion.tool_calls()[0].tool_name == "Read", "tool name");
}

void test_tool_spec_serialises() {
    section("tool spec");

    winnex::ToolSpec spec;
    spec.name = "Read";
    spec.description = "reads a file";
    spec.input_schema = {{"type", "object"}, {"properties", {{"file_path", {{"type", "string"}}}}}};

    const auto json = spec.to_json();
    check(json["name"] == "Read", "name");
    check(json["input_schema"]["type"] == "object", "schema preserved");
}

// Regression: stop_reason "tool_use" with no tool_use block in the content.
//
// Measured against the router this agent is pointed at: with tools declared,
// "diga apenas: pronto" returns {"stop_reason":"tool_use",
// "content":[{"type":"text"}]}. Trusting the stop_reason made the loop call
// tool_calls(), receive an empty list, close the turn with no result, and ask
// again — the simplest task ran to max_turns (40 round-trips) and reported
// "interrompido". The block is the authority.
void test_stop_reason_without_a_tool_block_is_not_a_tool_call() {
    section("stop_reason disagrees with the content");

    const auto parsed = winnex::Completion::from_json(
        nlohmann::json::parse(
            R"({"stop_reason":"tool_use","content":[{"type":"text","text":"pronto"}]})"));

    check(parsed.stop_reason == "tool_use", "the provider's stop_reason is kept as reported");
    check(parsed.tool_calls().empty(), "there is no tool_use block to answer");
    check(!parsed.wants_tools(),
          "wants_tools is false, so the loop ends instead of repeating forever");

    // The honest case still works: a real tool_use block IS a tool call.
    const auto with_tool = winnex::Completion::from_json(nlohmann::json::parse(
        R"({"stop_reason":"tool_use","content":[{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"ls"}}]})"));
    check(with_tool.wants_tools(), "a real tool_use block still counts as a tool call");
    check(with_tool.tool_calls().size() == 1, "and it is returned by tool_calls");
}

}  // namespace

int main() {
    test_text_roundtrip();
    test_thinking_keeps_signature();
    test_tool_use_roundtrip();
    test_tool_result_shapes();
    test_unknown_block_is_not_dropped();
    test_message_roundtrip();
    test_string_content_becomes_text_block();
    test_completion_parses_usage();
    test_tool_spec_serialises();
    test_stop_reason_without_a_tool_block_is_not_a_tool_call();

    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
