// stream.cpp — SSE to Completion.

#include "winnex/stream.hpp"

namespace winnex {
namespace {

// Extracts the value after "data: " and tolerates the optional space.
std::string data_of(const std::string& line) {
    if (line.rfind("data:", 0) != 0) return "";
    std::string out = line.substr(5);
    if (!out.empty() && out.front() == ' ') out.erase(out.begin());
    return out;
}

std::string event_of(const std::string& line) {
    if (line.rfind("event:", 0) != 0) return "";
    std::string out = line.substr(6);
    if (!out.empty() && out.front() == ' ') out.erase(out.begin());
    return out;
}

}  // namespace

StreamAssembler::StreamAssembler(std::function<void(const std::string&)> on_text)
    : on_text_(std::move(on_text)) {}

bool StreamAssembler::feed(const std::string& line) {
    if (line.empty()) {
        // A blank line ends an SSE frame; nothing to do, the data line that
        // preceded it already carried everything.
        return true;
    }

    const std::string named = event_of(line);
    if (!named.empty()) {
        pending_event_ = named;
        return true;
    }

    const std::string data = data_of(line);
    if (data.empty()) return true;
    if (data == "[DONE]") { done_ = true; return false; }

    handle_event(pending_event_, data);
    return !done_;
}

void StreamAssembler::handle_event(const std::string& event, const std::string& data) {
    json value;
    try {
        value = json::parse(data);
    } catch (const std::exception&) {
        // A fragment that is not JSON is dropped rather than aborting: the
        // stream may carry keep-alive frames or provider-specific noise.
        return;
    }

    // The type is sometimes only in the payload, not in the `event:` line.
    const std::string type = value.value("type", event);

    if (type == "message_start") {
        if (value.contains("message")) {
            const auto& message = value["message"];
            completion_.model = message.value("model", "");
            if (message.contains("usage")) {
                const auto& usage = message["usage"];
                completion_.input_tokens = usage.value("input_tokens", 0LL);
                completion_.cache_read_tokens =
                    usage.value("cache_read_input_tokens", 0LL);
                completion_.cache_creation_tokens =
                    usage.value("cache_creation_input_tokens", 0LL);
            }
        }
        return;
    }

    if (type == "content_block_start") {
        const int index = value.value("index", 0);
        if (index >= static_cast<int>(blocks_.size())) {
            blocks_.resize(static_cast<std::size_t>(index) + 1);
        }
        BlockState state;
        if (value.contains("content_block")) {
            const auto& block = value["content_block"];
            const std::string kind = block.value("type", "text");
            if (kind == "tool_use") {
                state.kind = ContentBlock::Kind::ToolUse;
                state.tool_id = block.value("id", "");
                state.tool_name = block.value("name", "");
            } else if (kind == "thinking") {
                state.kind = ContentBlock::Kind::Thinking;
                state.text = block.value("thinking", "");
            } else {
                state.kind = ContentBlock::Kind::Text;
                state.text = block.value("text", "");
            }
        }
        blocks_[static_cast<std::size_t>(index)] = state;

        // Image and Document arrive WHOLE, in content_block_start, with no
        // deltas following. They are parsed after the assignment above, not
        // before: measured, setting the state first and then assigning the
        // fresh `BlockState` overwrote it and the block came out as Text — the
        // image was kept in the content but with the wrong kind and an empty
        // payload.
        if (value.contains("content_block") && value["content_block"].is_object()) {
            const auto& block = value["content_block"];
            const std::string block_type = block.value("type", "");
            if (block_type == "image" || block_type == "document") {
                auto& slot = blocks_[static_cast<std::size_t>(index)];
                slot.kind = block_type == "image" ? ContentBlock::Kind::Image
                                                  : ContentBlock::Kind::Document;
                slot.block = ContentBlock::from_json(block);
            }
        }
        return;
    }

    if (type == "content_block_delta") {
        const int index = value.value("index", 0);
        if (index >= static_cast<int>(blocks_.size())) return;
        auto& state = blocks_[static_cast<std::size_t>(index)];

        if (!value.contains("delta")) return;
        const auto& delta = value["delta"];
        const std::string kind = delta.value("type", "");

        if (kind == "text_delta") {
            const std::string piece = delta.value("text", "");
            state.text += piece;
            if (on_text_ && !piece.empty()) on_text_(piece);
        } else if (kind == "thinking_delta") {
            state.text += delta.value("thinking", "");
        } else if (kind == "signature_delta") {
            // Its own event, and the provider rejects a replayed thinking
            // block whose signature was dropped.
            state.signature += delta.value("signature", "");
        } else if (kind == "input_json_delta") {
            // Tool arguments arrive as fragments; concatenating them is what
            // produces valid JSON. Parsing each on arrival fails.
            state.text += delta.value("partial_json", "");
        }
        return;
    }

    if (type == "content_block_stop") {
        return;   // nothing to flush: the deltas already accumulated
    }

    if (type == "message_delta") {
        if (value.contains("delta")) {
            completion_.stop_reason = value["delta"].value("stop_reason", "");
        }
        // usage in message_delta carries the REAL token counts; the ones in
        // message_start are placeholders.
        //
        // Measured against the router this agent is pointed at: message_start
        // reports {"input_tokens":0,"output_tokens":0} and message_delta
        // reports {"input_tokens":202,"output_tokens":33,"cache_read_input_tokens":384}.
        // Reading only output_tokens here made every run report "0 novos, 0
        // cache" — the cost line said US$ 0.0010 for a run that had spent real
        // tokens, and the benchmark numbers were wrong for the same reason.
        //
        // Each field is taken when present and non-zero, so a provider that
        // puts them in message_start (which the Anthropic wire format also
        // allows) still works: the zero placeholders there are ignored, and
        // the delta fills them in.
        if (value.contains("usage")) {
            const auto& usage = value["usage"];
            const long long input = usage.value("input_tokens", 0LL);
            const long long output = usage.value("output_tokens", 0LL);
            const long long cache_read = usage.value("cache_read_input_tokens", 0LL);
            const long long cache_write = usage.value("cache_creation_input_tokens", 0LL);
            if (input != 0) completion_.input_tokens = input;
            if (output != 0) completion_.output_tokens = output;
            if (cache_read != 0) completion_.cache_read_tokens = cache_read;
            if (cache_write != 0) completion_.cache_creation_tokens = cache_write;
        }
        return;
    }

    if (type == "message_stop") {
        // Materialise the blocks now that stream ended. Tool input is parsed
        // once, from the complete fragment.
        completion_.content.clear();
        for (const auto& state : blocks_) {
            switch (state.kind) {
                case ContentBlock::Kind::Text:
                    completion_.content.push_back(ContentBlock::make_text(state.text));
                    break;
                case ContentBlock::Kind::Thinking:
                    completion_.content.push_back(
                        ContentBlock::make_thinking(state.text, state.signature));
                    break;
                case ContentBlock::Kind::ToolUse: {
                    json input = json::object();
                    if (!state.text.empty()) {
                        try {
                            input = json::parse(state.text);
                        } catch (const std::exception&) {
                            // A TOOL CALL WITH UNPARSEABLE ARGUMENTS MUST BE
                            // ANSWERED, NOT FATED.
                            //
                            // This used to set `error_`, and `error_` ends the
                            // whole turn: `Client::exchange` returns false on
                            // a non-empty assembler error, the text that WAS
                            // produced is discarded, and the visitor gets an
                            // empty answer.
                            //
                            // MEASURED 2026-11-18: the agent tried to write a
                            // Python heredoc through `Bash`; the JSON string
                            // broke on the quotes and newlines, and a turn
                            // that had already produced two paragraphs of
                            // analysis ended with 0 characters. Running the
                            // same question against the provider directly
                            // worked — the difference was that the buffered
                            // path never hits this code, and the streaming
                            // path (the gateway's) did.
                            //
                            // The fix is the one the comment above always
                            // claimed: the tool_use is still emitted, with an
                            // EMPTY input and the reason attached, so the
                            // dispatch returns an error result and the model
                            // can retry with arguments it can encode. A turn
                            // that can be corrected is worth more than a turn
                            // that is silently over.
                            input = json::object();
                            input["_winnex_parse_error"] =
                                std::string("the arguments were not valid JSON: ") +
                                state.text.substr(0, 200);
                        }
                    }
                    completion_.content.push_back(ContentBlock::make_tool_use(
                        state.tool_id, state.tool_name, input));
                    break;
                }
                case ContentBlock::Kind::ToolResult:
                    break;   // never sent by the provider

                case ContentBlock::Kind::Image:
                case ContentBlock::Kind::Document:
                    // The provider does not stream these back today, but a
                    // switch that silently drops a case is how a future
                    // provider change becomes "the model cannot see the image"
                    // three layers away. The payload is kept so the block
                    // survives the round trip if it ever arrives.
                    completion_.content.push_back(state.block);
                    break;
            }
        }
        done_ = true;
        return;
    }

    if (type == "error") {
        error_ = value.contains("error")
                     ? value["error"].value("message", "provider error")
                     : "provider error";
        done_ = true;
    }
}

}  // namespace winnex
