// test_stream.cpp — assembling a Completion from SSE events.
//
// The stream is the difference between "the agent is thinking" and "the agent
// is hung". These tests feed recorded event sequences, so they assert the
// assembly rules without touching the network — the live path is covered by
// test_client.cpp.

#include "winnex/stream.hpp"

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

void feed_all(winnex::StreamAssembler& assembler, const std::vector<std::string>& lines) {
    for (const auto& line : lines) {
        if (!assembler.feed(line)) break;
    }
}

void test_text_stream() {
    section("text stream");

    int fragments = 0;
    std::string received;
    winnex::StreamAssembler assembler([&](const std::string& piece) {
        ++fragments;
        received += piece;
    });

    feed_all(assembler,
             {"event: message_start",
              R"(data: {"type":"message_start","message":{"model":"m","usage":{"input_tokens":10}}})",
              "",
              "event: content_block_start",
              R"(data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}})",
              "event: content_block_delta",
              R"(data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ola "}})",
              "event: content_block_delta",
              R"(data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"mundo"}})",
              "event: content_block_stop",
              R"(data: {"type":"content_block_stop","index":0})",
              "event: message_delta",
              R"(data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}})",
              "event: message_stop",
              R"(data: {"type":"message_stop"})"});

    check(assembler.done(), "message_stop ends the stream");
    check(fragments == 2, "text arrived as two fragments");
    check(received == "ola mundo", "the fragments concatenate to the answer");
    check(assembler.completion().input_tokens == 10, "input tokens from message_start");
    check(assembler.completion().output_tokens == 5, "output tokens from message_delta");
    check(assembler.completion().stop_reason == "end_turn", "stop reason captured");
    check(winnex::Message::assistant(assembler.completion().content).flat_text() == "ola mundo",
          "the assembled blocks carry the text");
}

void test_tool_use_arguments_are_concatenated() {
    section("tool_use fragments");

    // The arguments arrive as partial_json fragments that only form valid JSON
    // when joined. Parsing each on arrival fails, which is the mistake this
    // guards against.
    winnex::StreamAssembler assembler;
    feed_all(assembler,
             {"event: content_block_start",
              R"(data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"c1","name":"Read","input":{}}})",
              "event: content_block_delta",
              R"(data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"file_pa"}})",
              "event: content_block_delta",
              R"(data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"th\":\"/x\"}"}})",
              "event: message_delta",
              R"(data: {"type":"message_delta","delta":{"stop_reason":"tool_use"}})",
              "event: message_stop",
              R"(data: {"type":"message_stop"})"});

    check(assembler.error().empty(), "no error assembling the arguments");
    const auto& content = assembler.completion().content;
    check(content.size() == 1, "one block");
    if (!content.empty()) {
        check(content[0].kind == winnex::ContentBlock::Kind::ToolUse, "it is a tool_use");
        check(content[0].tool_name == "Read", "the name survived");
        check(content[0].tool_input["file_path"] == "/x", "the arguments were joined");
    }
    check(assembler.completion().wants_tools(), "stop_reason says tool_use");
}

void test_thinking_signature() {
    section("thinking signature");

    // The signature arrives as its own delta. Without it the provider rejects
    // the block when it is replayed on the next turn.
    winnex::StreamAssembler assembler;
    feed_all(assembler,
             {"event: content_block_start",
              R"(data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}})",
              "event: content_block_delta",
              R"(data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"pondero"}})",
              "event: content_block_delta",
              R"(data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig-1"}})",
              "event: message_stop",
              R"(data: {"type":"message_stop"})"});

    const auto& content = assembler.completion().content;
    check(content.size() == 1, "one block");
    if (!content.empty()) {
        check(content[0].kind == winnex::ContentBlock::Kind::Thinking, "it is thinking");
        check(content[0].text == "pondero", "the reasoning survived");
        check(content[0].signature == "sig-1", "the signature survived");
    }
}

void test_broken_arguments_are_reported() {
    section("broken tool arguments");

    winnex::StreamAssembler assembler;
    feed_all(assembler,
             {"event: content_block_start",
              R"(data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"c1","name":"Read","input":{}}})",
              "event: content_block_delta",
              R"(data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{nao json"}})",
              "event: message_stop",
              R"(data: {"type":"message_stop"})"});

    // UNPARSEABLE ARGUMENTS ARE MARKED, NOT FATAL.
    //
    // This used to check that `error()` was non-empty — and `error()` ends the
    // turn. MEASURED 2026-11-18: a `Bash` call whose Python heredoc broke the
    // JSON turned a finished analysis into an empty answer, because
    // `Client::exchange` discards everything it assembled when the error is
    // set. Running the same question against the provider without streaming
    // worked, and the gateway always streams — which is why only the demo hit
    // it.
    //
    // The contract now: the tool_use is still emitted, its input carries the
    // reason, and `dispatch_safe` turns that into an error RESULT the model
    // can correct. The turn survives.
    check(assembler.error().empty(),
          "unparseable arguments do not end the turn");
    check(assembler.done(), "the stream still completes");
    const auto blocks = assembler.completion().content;
    bool marcado = false;
    for (const auto& bloco : blocks) {
        if (bloco.kind == winnex::ContentBlock::Kind::ToolUse &&
            bloco.tool_input.is_object() &&
            bloco.tool_input.contains("_winnex_parse_error")) {
            marcado = true;
        }
    }
    check(marcado, "the tool_use carries the parse error so it can be answered");
}

void test_error_event() {
    section("error event");

    winnex::StreamAssembler assembler;
    feed_all(assembler,
             {"event: error",
              R"(data: {"type":"error","error":{"type":"overloaded_error","message":"try later"}})"});

    check(assembler.done(), "an error ends the stream");
    check(assembler.error().find("try later") != std::string::npos,
          "the provider message is preserved");
}

void test_ping_is_ignored() {
    section("ping");

    winnex::StreamAssembler assembler;
    feed_all(assembler,
             {"event: ping", R"(data: {"type":"ping"})",
              "event: message_stop", R"(data: {"type":"message_stop"})"});

    check(assembler.done(), "a ping does not break the stream");
    check(assembler.error().empty(), "a ping is not an error");
}

void test_garbage_line_is_skipped() {
    section("garbage");

    winnex::StreamAssembler assembler;
    feed_all(assembler,
             {"data: not json at all",
              "event: message_stop",
              R"(data: {"type":"message_stop"})"});

    check(assembler.done(), "a malformed line does not stop the assembly");
}

}  // namespace

// Regression: the switch that materialises blocks from the stream did not
// handle Image or Document, so an image arriving on the stream was silently
// dropped — the model would be told a picture existed and shown nothing.
// The provider does not stream images today; the point is that a switch which
// drops a case turns a future provider change into a bug three layers away.
void test_an_image_block_survives_the_stream() {
    section("image blocks on the stream");

    winnex::StreamAssembler assembler;
    assembler.feed(R"(event: message_start)");
    assembler.feed(R"(data: {"type":"message_start","message":{"role":"assistant","content":[],"stop_reason":null,"usage":{"input_tokens":5}}})");
    assembler.feed("");
    assembler.feed(R"(event: content_block_start)");
    assembler.feed(R"(data: {"type":"content_block_start","index":0,"content_block":{"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgo="}}})");
    assembler.feed("");
    assembler.feed(R"(event: content_block_stop)");
    assembler.feed(R"(data: {"type":"content_block_stop","index":0})");
    assembler.feed("");
    assembler.feed(R"(event: message_delta)");
    assembler.feed(R"(data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}})");
    assembler.feed("");
    assembler.feed(R"(event: message_stop)");
    assembler.feed(R"(data: {"type":"message_stop"})");
    assembler.feed("");

    const auto& completion = assembler.completion();
    check(completion.content.size() == 1, "the image block is kept, not dropped");
    check(!completion.content.empty() &&
              completion.content[0].kind == winnex::ContentBlock::Kind::Image,
          "and it is still an image");
    check(!completion.content.empty() &&
              completion.content[0].media_data == "iVBORw0KGgo=",
          "with its payload intact");
}

int main() {
    test_an_image_block_survives_the_stream();
    test_text_stream();
    test_tool_use_arguments_are_concatenated();
    test_thinking_signature();
    test_broken_arguments_are_reported();
    test_error_event();
    test_ping_is_ignored();
    test_garbage_line_is_skipped();

    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
