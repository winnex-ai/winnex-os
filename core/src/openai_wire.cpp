// openai_wire.cpp — the translation, both directions.
//
// Ported from `winnex_code/converter.py`, which was measured working (the
// 10,6x cache result came through it). The shape of the conversion is kept
// deliberately identical so the behaviour that was verified is the behaviour
// that ships; what changes is that it no longer needs a Python runtime, a
// subprocess, a health check or a second copy of the key.
//
// BSL 1.1 | pay@winnex.ai

#include "winnex/openai_wire.hpp"

#include <algorithm>

namespace winnex {
namespace {

// The text of a tool_result, which may be a string, an array of blocks, or an
// object. Anything unrecognised is stringified rather than dropped: a result
// the model cannot read is a tool call it believes failed silently.
std::string tool_result_text(const json& content) {
    if (content.is_string()) return content.get<std::string>();
    if (content.is_array()) {
        std::string joined;
        for (const auto& block : content) {
            if (!block.is_object()) continue;
            if (block.value("type", "") != "text") continue;
            if (!joined.empty()) joined += "\n";
            joined += block.value("text", "");
        }
        return joined;
    }
    if (content.is_null()) return "";
    if (content.is_object()) return content.dump();
    return content.dump();
}

// The system prompt, flattened. The Anthropic shape allows an array of blocks
// with cache markers; the OpenAI shape takes one string, so the markers are
// dropped here and reapplied by the client on the request it builds.
std::string system_text(const json& system) {
    if (system.is_string()) return system.get<std::string>();
    if (!system.is_array()) return "";
    std::string joined;
    for (const auto& block : system) {
        if (!block.is_object()) continue;
        if (block.value("type", "") != "text") continue;
        if (!joined.empty()) joined += "\n\n";
        joined += block.value("text", "");
    }
    return joined;
}

}  // namespace

json anthropic_to_openai(const json& body, int* thinking_blocks_dropped) {
    int dropped = 0;
    json messages = json::array();

    if (body.contains("system")) {
        const std::string text = system_text(body["system"]);
        if (!text.empty()) {
            messages.push_back({{"role", "system"}, {"content", text}});
        }
    }

    if (body.contains("messages") && body["messages"].is_array()) {
        for (const auto& message : body["messages"]) {
            if (!message.is_object()) continue;
            const std::string role = message.value("role", "user");
            const auto& content = message.value("content", json());

            // A plain string needs no translation at all.
            if (content.is_string()) {
                messages.push_back({{"role", role}, {"content", content}});
                continue;
            }
            if (!content.is_array()) continue;

            // Text and tool calls are collected apart: OpenAI expects an
            // assistant's calls in a field of their own, and a tool's answer as
            // its own message with role "tool".
            std::vector<std::string> texts;
            json tool_calls = json::array();

            for (const auto& block : content) {
                if (!block.is_object()) continue;
                const std::string kind = block.value("type", "");

                if (kind == "text") {
                    texts.push_back(block.value("text", ""));
                } else if (kind == "tool_use") {
                    tool_calls.push_back(
                        {{"id", block.value("id", "")},
                         {"type", "function"},
                         {"function",
                          {{"name", block.value("name", "")},
                           // Arguments are a JSON-encoded STRING in this
                           // format, not an object. Sending the object makes
                           // the upstream reject the request with a message
                           // that does not name the field.
                           {"arguments", block.value("input", json::object()).dump()}}}});
                } else if (kind == "tool_result") {
                    messages.push_back({{"role", "tool"},
                                        {"tool_call_id", block.value("tool_use_id", "")},
                                        {"content", tool_result_text(block.value("content", json()))}});
                } else if (kind == "thinking") {
                    // No field for it upstream. Counted, not silently lost.
                    ++dropped;
                }
            }

            if (role == "assistant") {
                json entry = {{"role", "assistant"}};
                if (!texts.empty()) {
                    std::string joined;
                    for (const auto& text : texts) {
                        if (!joined.empty()) joined += "\n";
                        joined += text;
                    }
                    entry["content"] = joined;
                }
                if (!tool_calls.empty()) entry["tool_calls"] = tool_calls;
                // An assistant turn with neither words nor calls would be an
                // empty message the upstream rejects; the block above already
                // guarantees one of them exists when the turn came from a real
                // response.
                if (!texts.empty() || !tool_calls.empty()) messages.push_back(entry);
            } else if (!texts.empty()) {
                std::string joined;
                for (const auto& text : texts) {
                    if (!joined.empty()) joined += "\n";
                    joined += text;
                }
                messages.push_back({{"role", role}, {"content", joined}});
            }
        }
    }

    json result = {{"model", body.value("model", "")}, {"messages", messages}};

    if (body.contains("max_tokens")) result["max_tokens"] = body["max_tokens"];
    // Temperature is only sent when it was chosen. A temperature the caller did
    // not pick overrides the tuning the provider already did.
    if (body.contains("temperature") && !body["temperature"].is_null()) {
        result["temperature"] = body["temperature"];
    }
    if (body.contains("stop_sequences")) result["stop"] = body["stop_sequences"];

    // `stream` is deliberately NOT forwarded. The client asks for the whole
    // answer and replays it; forwarding stream:true would make the upstream
    // answer with SSE, which is a different parser and a different failure
    // mode. A whole-answer call costs the same in tokens as a streamed one.

    if (body.contains("tools") && body["tools"].is_array()) {
        json tools = json::array();
        for (const auto& tool : body["tools"]) {
            if (!tool.is_object()) continue;
            const std::string name = tool.value("name", "");
            if (name.empty()) continue;
            json parameters = tool.contains("input_schema") ? tool["input_schema"]
                                                            : json{{"type", "object"}};
            tools.push_back({{"type", "function"},
                             {"function",
                              {{"name", name},
                               {"description", tool.value("description", "")},
                               {"parameters", parameters}}}});
        }
        if (!tools.empty()) result["tools"] = tools;
    }

    if (thinking_blocks_dropped != nullptr) *thinking_blocks_dropped = dropped;
    return result;
}

OpenAiUsage openai_usage(const json& body) {
    OpenAiUsage usage;
    if (!body.contains("usage") || !body["usage"].is_object()) return usage;
    const auto& source = body["usage"];

    usage.output_tokens = source.value("completion_tokens", 0LL);

    // Two spellings of the same idea, both in the wild. DeepSeek splits prompt
    // tokens into hit and miss; the OpenAI standard nests the cache count under
    // prompt_tokens_details. Reading only one would report a cache miss where
    // there was a hit — the exact number this module exists to get right.
    const long long hit = source.value("prompt_cache_hit_tokens", -1LL);
    if (hit >= 0) {
        usage.cache_read_tokens = hit;
        long long miss = source.value("prompt_cache_miss_tokens", -1LL);
        if (miss < 0) {
            miss = source.value("prompt_tokens", 0LL) - hit;
            if (miss < 0) miss = 0;
        }
        usage.input_tokens = miss;
    } else {
        long long cached = 0;
        if (source.contains("prompt_tokens_details") &&
            source["prompt_tokens_details"].is_object()) {
            cached = source["prompt_tokens_details"].value("cached_tokens", 0LL);
        }
        usage.cache_read_tokens = cached;
        usage.input_tokens = source.value("prompt_tokens", 0LL);
        // The OpenAI shape reports prompt_tokens as the total INCLUDING the
        // cached part, so the uncached remainder is the difference. Reporting
        // the total as "input" while also reporting the cache read would bill
        // the cached tokens twice.
        usage.input_tokens -= cached;
        if (usage.input_tokens < 0) usage.input_tokens = 0;
    }

    // The OpenAI shape does not report a separate cache-write count; writing is
    // not billed apart from the prompt tokens it is part of.
    usage.cache_creation_tokens = 0;
    return usage;
}

json openai_to_anthropic(const json& body, const std::string& requested_model) {
    json choice = json::object();
    if (body.contains("choices") && body["choices"].is_array() && !body["choices"].empty()) {
        choice = body["choices"][0];
    }

    json message = choice.contains("message") ? choice["message"] : json::object();
    json content = json::array();

    if (message.contains("content") && message["content"].is_string()) {
        const std::string text = message["content"].get<std::string>();
        if (!text.empty()) content.push_back({{"type", "text"}, {"text", text}});
    }

    if (message.contains("tool_calls") && message["tool_calls"].is_array()) {
        for (const auto& call : message["tool_calls"]) {
            if (!call.is_object()) continue;
            const auto& function = call.contains("function") ? call["function"] : json::object();
            json arguments = json::object();
            const std::string raw = function.value("arguments", "");
            if (!raw.empty()) {
                arguments = json::parse(raw, nullptr, /*allow_exceptions=*/false);
                // Malformed arguments come back as an empty object rather than
                // throwing: the call still has to reach the model, and an empty
                // input is a tool that will report its own error.
                if (arguments.is_discarded()) arguments = json::object();
            }
            content.push_back({{"type", "tool_use"},
                               {"id", call.value("id", "")},
                               {"name", function.value("name", "")},
                               {"input", arguments}});
        }
    }

    const std::string finish = choice.value("finish_reason", "");
    std::string stop_reason = "end_turn";
    if (finish == "tool_calls" || finish == "function_call") {
        stop_reason = "tool_use";
    } else if (finish == "length") {
        stop_reason = "max_tokens";
    }

    const OpenAiUsage usage = openai_usage(body);

    return {{"id", body.value("id", "msg_local")},
            {"type", "message"},
            {"role", "assistant"},
            {"model", requested_model},
            {"content", content},
            {"stop_reason", stop_reason},
            {"stop_sequence", nullptr},
            {"usage",
             {{"input_tokens", usage.input_tokens},
              {"output_tokens", usage.output_tokens},
              {"cache_read_input_tokens", usage.cache_read_tokens},
              {"cache_creation_input_tokens", usage.cache_creation_tokens}}}};
}

std::string openai_endpoint(const std::string& base_url) {
    std::string base = base_url;
    while (!base.empty() && base.back() == '/') base.pop_back();
    if (base.size() >= 17 &&
        base.compare(base.size() - 17, 17, "/chat/completions") == 0) {
        return base;
    }
    return base + "/chat/completions";
}

}  // namespace winnex
