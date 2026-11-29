// test_openai_wire.cpp — the translation, both directions, with no network.
//
// This is the layer that carries the 10,6x cache result. A translation bug here
// is the worst kind: the request still succeeds, the model just behaves worse,
// and the only symptom is a number that looks slightly off. So each property
// below is a specific way the earlier Python translator could have been wrong,
// locked down in C++.
//
// BSL 1.1 | pay@winnex.ai

#include "winnex/openai_wire.hpp"

#include <cstdio>
#include <string>

#include <nlohmann/json.hpp>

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

using winnex::json;

void test_system_prompt_becomes_a_message() {
    section("system prompt");

    json body = {{"model", "m"},
                 {"system", json::array({{{"type", "text"},
                                          {"text", "be terse"},
                                          {"cache_control", {{"type", "ephemeral"}}}}})},
                 {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}};

    const json out = winnex::anthropic_to_openai(body);
    check(out["messages"].size() == 2, "system plus the user turn");
    check(out["messages"][0]["role"] == "system", "the first message is the system");
    check(out["messages"][0]["content"] == "be terse",
          "the cache marker does not leak into the text");
    // The marker is meaningless upstream; leaving it in would be sent as prose.
    check(out["messages"][0]["content"].get<std::string>().find("ephemeral") ==
              std::string::npos,
          "no cache_control text in the content");
}

void test_tool_use_becomes_a_call_with_string_arguments() {
    section("tool calls");

    json body = {{"model", "m"},
                 {"messages", json::array({{{"role", "assistant"},
                                            {"content",
                                             json::array({{{"type", "text"}, {"text", "looking"}},
                                                          {{"type", "tool_use"},
                                                           {"id", "call_1"},
                                                           {"name", "Grep"},
                                                           {"input", {{"pattern", "x"}}}}})}}})}};

    const json out = winnex::anthropic_to_openai(body);
    const json& message = out["messages"][0];
    check(message["role"] == "assistant", "assistant turn preserved");
    check(message["content"] == "looking", "text kept beside the call");
    check(message["tool_calls"].size() == 1, "one call");
    check(message["tool_calls"][0]["id"] == "call_1", "the id travels, so the result can match it");
    check(message["tool_calls"][0]["function"]["name"] == "Grep", "the name travels");
    // ARGUMENTS MUST BE A JSON-ENCODED STRING here. Sending the object makes
    // the upstream reject the request with a message that does not name the
    // field, which is the kind of failure that reads as "the provider is down".
    check(message["tool_calls"][0]["function"]["arguments"].is_string(),
          "arguments are a string, not an object");
    const json parsed = json::parse(
        message["tool_calls"][0]["function"]["arguments"].get<std::string>());
    check(parsed["pattern"] == "x", "and the string still carries the input");
}

void test_tool_result_becomes_a_tool_message() {
    section("tool results");

    json body = {{"model", "m"},
                 {"messages",
                  json::array({{{"role", "user"},
                                {"content", json::array({{{"type", "tool_result"},
                                                          {"tool_use_id", "call_1"},
                                                          {"content",
                                                           json::array({{{"type", "text"},
                                                                         {"text", "3 matches"}}})}}})}}})}};

    const json out = winnex::anthropic_to_openai(body);
    check(out["messages"].size() == 1, "one message");
    check(out["messages"][0]["role"] == "tool", "role tool");
    check(out["messages"][0]["tool_call_id"] == "call_1", "matched by id");
    check(out["messages"][0]["content"] == "3 matches", "the block text is flattened");
}

void test_tools_are_translated_with_their_schema() {
    section("tool definitions");

    json body = {{"model", "m"}, {"messages", json::array()},
                 {"tools", json::array({{{"name", "Read"},
                                         {"description", "read a file"},
                                         {"input_schema",
                                          {{"type", "object"},
                                           {"properties", {{"path", {{"type", "string"}}}}}}}}})}};

    const json out = winnex::anthropic_to_openai(body);
    check(out.contains("tools") && out["tools"].size() == 1, "one tool");
    check(out["tools"][0]["type"] == "function", "OpenAI function shape");
    check(out["tools"][0]["function"]["name"] == "Read", "name preserved");
    check(out["tools"][0]["function"]["parameters"]["properties"].contains("path"),
          "schema preserved — a tool without its schema is a tool the model cannot call");
}

void test_stream_is_not_forwarded() {
    section("streaming");

    json body = {{"model", "m"}, {"messages", json::array()}, {"stream", true}};
    const json out = winnex::anthropic_to_openai(body);
    // Forwarding stream:true makes the upstream answer with SSE, which needs a
    // different parser. The client asks for the whole answer and replays it.
    check(!out.contains("stream"), "stream is not forwarded");
}

void test_thinking_blocks_are_counted_when_dropped() {
    section("thinking");

    json body = {{"model", "m"},
                 {"messages", json::array({{{"role", "assistant"},
                                            {"content", json::array({{{"type", "thinking"},
                                                                      {"text", "hmm"}},
                                                                     {{"type", "text"},
                                                                      {"text", "done"}}})}}})}};

    int dropped = 0;
    const json out = winnex::anthropic_to_openai(body, &dropped);
    check(dropped == 1, "the dropped block is counted");
    check(out["messages"][0]["content"] == "done", "the prose survives the drop");
}

void test_response_becomes_an_anthropic_message() {
    section("response");

    json response = {{"id", "x"},
                     {"choices", json::array({{{"message",
                                                {{"content", "the answer"},
                                                 {"tool_calls",
                                                  json::array({{{"id", "c1"},
                                                               {"function",
                                                                {{"name", "Bash"},
                                                                 {"arguments",
                                                                  R"({"command":"ls"})"}}}}})}}},
                                               {"finish_reason", "tool_calls"}}})},
                     {"usage",
                      {{"prompt_tokens", 1000},
                       {"completion_tokens", 50},
                       {"prompt_cache_hit_tokens", 900},
                       {"prompt_cache_miss_tokens", 100}}}};

    const json out = winnex::openai_to_anthropic(response, "deepseek-chat");
    check(out["content"].size() == 2, "text plus the tool call");
    check(out["content"][0]["text"] == "the answer", "prose first");
    check(out["content"][1]["type"] == "tool_use", "the call is a tool_use block");
    check(out["content"][1]["input"]["command"] == "ls", "arguments parsed back to an object");
    check(out["stop_reason"] == "tool_use", "tool_calls maps to tool_use");
    check(out["usage"]["input_tokens"] == 100, "only the uncached part is input");
    check(out["usage"]["cache_read_input_tokens"] == 900, "the cache hit is reported");
}

void test_malformed_arguments_do_not_throw() {
    section("a bad answer is contained");

    json response = {
        {"choices",
         json::array({{{"message",
                        {{"tool_calls",
                          json::array({{{"id", "c1"},
                                       {"function", {{"name", "Bash"}, {"arguments", "{not json"}}}}})}}},
                       {"finish_reason", "tool_calls"}}})}};

    const json out = winnex::openai_to_anthropic(response, "m");
    check(out["content"].size() == 1, "the call still reaches the model");
    check(out["content"][0]["input"].is_object(),
          "malformed arguments become an empty object, not an exception");
}

void test_usage_handles_both_spellings_of_the_cache() {
    section("usage accounting");

    // DeepSeek splits hit/miss explicitly.
    json deepseek = {{"usage", {{"prompt_tokens", 500},
                                {"completion_tokens", 10},
                                {"prompt_cache_hit_tokens", 480},
                                {"prompt_cache_miss_tokens", 20}}}};
    auto usage = winnex::openai_usage(deepseek);
    check(usage.input_tokens == 20, "deepseek: miss is the input");
    check(usage.cache_read_tokens == 480, "deepseek: hit is the cache read");
    check(usage.output_tokens == 10, "output counted");

    // The OpenAI standard nests it, and prompt_tokens INCLUDES the cached part.
    json openai = {{"usage", {{"prompt_tokens", 1000},
                              {"completion_tokens", 10},
                              {"prompt_tokens_details", {{"cached_tokens", 400}}}}}};
    usage = winnex::openai_usage(openai);
    check(usage.cache_read_tokens == 400, "openai: cached_tokens is the read");
    check(usage.input_tokens == 600,
          "openai: the total minus the cached part — counting both would double-bill");

    // No usage at all must not invent numbers.
    usage = winnex::openai_usage(json::object());
    check(usage.input_tokens == 0 && usage.output_tokens == 0, "absent usage is zero");
}

void test_endpoint_is_built_once() {
    section("endpoint");

    check(winnex::openai_endpoint("https://api.deepseek.com") ==
              "https://api.deepseek.com/chat/completions",
          "a base gets the path appended");
    check(winnex::openai_endpoint("https://api.deepseek.com/chat/completions") ==
              "https://api.deepseek.com/chat/completions",
          "a full endpoint is not doubled");
    check(winnex::openai_endpoint("https://host/v1/") == "https://host/v1/chat/completions",
          "a trailing slash does not produce a double slash");
}

}  // namespace

int main() {
    test_system_prompt_becomes_a_message();
    test_tool_use_becomes_a_call_with_string_arguments();
    test_tool_result_becomes_a_tool_message();
    test_tools_are_translated_with_their_schema();
    test_stream_is_not_forwarded();
    test_thinking_blocks_are_counted_when_dropped();
    test_response_becomes_an_anthropic_message();
    test_malformed_arguments_do_not_throw();
    test_usage_handles_both_spellings_of_the_cache();
    test_endpoint_is_built_once();

    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
