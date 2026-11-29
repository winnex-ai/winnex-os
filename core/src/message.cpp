// message.cpp — conversion between the protocol types and JSON.

#include "winnex/message.hpp"

#include <stdexcept>

namespace winnex {

// --- ContentBlock ----------------------------------------------------------

ContentBlock ContentBlock::make_text(std::string text) {
    ContentBlock block;
    block.kind = Kind::Text;
    block.text = std::move(text);
    return block;
}

ContentBlock ContentBlock::make_thinking(std::string text, std::string signature) {
    ContentBlock block;
    block.kind = Kind::Thinking;
    block.text = std::move(text);
    block.signature = std::move(signature);
    return block;
}

ContentBlock ContentBlock::make_tool_use(std::string id, std::string name, json input) {
    ContentBlock block;
    block.kind = Kind::ToolUse;
    block.tool_id = std::move(id);
    block.tool_name = std::move(name);
    block.tool_input = std::move(input);
    return block;
}

ContentBlock ContentBlock::make_tool_result(std::string tool_use_id, std::string output,
                                            bool is_error) {
    ContentBlock block;
    block.kind = Kind::ToolResult;
    block.tool_id = std::move(tool_use_id);
    block.tool_output = std::move(output);
    block.is_error = is_error;
    return block;
}

ContentBlock ContentBlock::make_image(std::string base64_data, std::string media_type) {
    ContentBlock block;
    block.kind = Kind::Image;
    block.media_data = std::move(base64_data);
    block.media_type = std::move(media_type);
    return block;
}

ContentBlock ContentBlock::make_document(std::string base64_data, std::string media_type,
                                         std::string title) {
    ContentBlock block;
    block.kind = Kind::Document;
    block.media_data = std::move(base64_data);
    block.media_type = std::move(media_type);
    // A PDF's title is shown to the model as a label. Optional, and dropped
    // when empty rather than sent as "".
    if (!title.empty()) block.text = std::move(title);
    return block;
}

json ContentBlock::to_json() const {
    switch (kind) {
        case Kind::Text:
            return {{"type", "text"}, {"text", text}};

        case Kind::Thinking: {
            json value = {{"type", "thinking"}, {"thinking", text}};
            // The signature is what lets the provider verify the reasoning
            // was not altered in flight. Omitting it makes the next request
            // fail with a 400 in thinking mode.
            if (!signature.empty()) value["signature"] = signature;
            return value;
        }

        case Kind::ToolUse:
            return {{"type", "tool_use"},
                    {"id", tool_id},
                    {"name", tool_name},
                    {"input", tool_input.is_null() ? json::object() : tool_input}};

        case Kind::ToolResult: {
            json value = {{"type", "tool_result"}, {"tool_use_id", tool_id}};
            if (tool_blocks.empty()) {
                value["content"] = tool_output;
            } else {
                // A result with media is an ARRAY: the text first, then the
                // blocks. A plain string cannot carry an image, and the
                // provider rejects an image nested inside a string.
                json blocks = json::array();
                if (!tool_output.empty()) {
                    blocks.push_back({{"type", "text"}, {"text", tool_output}});
                }
                for (const auto& block : tool_blocks) blocks.push_back(block.to_json());
                value["content"] = blocks;
            }
            if (is_error) value["is_error"] = true;
            return value;
        }

        case Kind::Image:
            // The data must be bare base64. A "data:image/png;base64," prefix
            // is what a browser hands you and what the provider rejects, with
            // an error that does not mention the prefix.
            return {{"type", "image"},
                    {"source",
                     {{"type", "base64"},
                      {"media_type", media_type},
                      {"data", media_data}}}};

        case Kind::Document:
            return {{"type", "document"},
                    {"source",
                     {{"type", "base64"},
                      {"media_type", media_type},
                      {"data", media_data}}}};
    }
    throw std::logic_error("unreachable content block kind");
}

ContentBlock ContentBlock::from_json(const json& value) {
    const std::string type = value.value("type", "");

    if (type == "text") {
        return make_text(value.value("text", ""));
    }
    if (type == "thinking") {
        return make_thinking(value.value("thinking", ""), value.value("signature", ""));
    }
    if (type == "image" || type == "document") {
        // The source may be base64 or a URL. A URL source is not fetched here:
        // doing so would make reading a message a network operation, and the
        // provider already accepts the URL form when it is passed through.
        const json& source = value.contains("source") ? value["source"] : json();
        const std::string media_type = source.value("media_type", "");
        const std::string data = source.value("data", "");
        if (type == "image") return make_image(data, media_type);
        return make_document(data, media_type, value.value("title", ""));
    }
    if (type == "tool_use") {
        return make_tool_use(value.value("id", ""), value.value("name", ""),
                             value.value("input", json::object()));
    }
    if (type == "tool_result") {
        // `content` is a string or an array of blocks; both shapes occur, and
        // flattening here keeps the rest of the code free of that branch.
        std::string output;
        const auto& content = value.contains("content") ? value["content"] : json();
        if (content.is_string()) {
            output = content.get<std::string>();
        } else if (content.is_array()) {
            for (const auto& piece : content) {
                if (piece.is_object() && piece.value("type", "") == "text") {
                    if (!output.empty()) output += "\n";
                    output += piece.value("text", "");
                }
            }
        } else if (content.is_object()) {
            output = content.dump();
        }
        return make_tool_result(value.value("tool_use_id", ""), output,
                                value.value("is_error", false));
    }

    // An unknown block is kept as text rather than dropped: losing content
    // silently changes the model's behaviour with no error to trace.
    return make_text(value.dump());
}

// --- Message ---------------------------------------------------------------

Message Message::user(std::vector<ContentBlock> blocks) {
    Message message;
    message.role = Role::User;
    message.content = std::move(blocks);
    return message;
}

Message Message::assistant(std::vector<ContentBlock> blocks) {
    Message message;
    message.role = Role::Assistant;
    message.content = std::move(blocks);
    return message;
}

json Message::to_json() const {
    json blocks = json::array();
    for (const auto& block : content) blocks.push_back(block.to_json());
    return {{"role", role == Role::User ? "user" : "assistant"}, {"content", blocks}};
}

Message Message::from_json(const json& value) {
    Message message;
    message.role = value.value("role", "user") == "assistant" ? Role::Assistant : Role::User;

    const auto& content = value.contains("content") ? value["content"] : json();
    if (content.is_string()) {
        message.content.push_back(ContentBlock::make_text(content.get<std::string>()));
    } else if (content.is_array()) {
        for (const auto& block : content) message.content.push_back(ContentBlock::from_json(block));
    }
    return message;
}

std::string Message::flat_text() const {
    std::string out;
    for (const auto& block : content) {
        if (block.kind != ContentBlock::Kind::Text) continue;
        if (!out.empty()) out += "\n";
        out += block.text;
    }
    return out;
}

// --- ToolSpec --------------------------------------------------------------

json ToolSpec::to_json() const {
    return {{"name", name},
            {"description", description},
            {"input_schema", input_schema.is_null() ? json{{"type", "object"}} : input_schema}};
}

// --- Completion ------------------------------------------------------------

Completion Completion::from_json(const json& value) {
    Completion completion;
    completion.model = value.value("model", "");
    completion.stop_reason = value.value("stop_reason", "");

    if (value.contains("content") && value["content"].is_array()) {
        for (const auto& block : value["content"]) {
            completion.content.push_back(ContentBlock::from_json(block));
        }
    }

    if (value.contains("usage") && value["usage"].is_object()) {
        const auto& usage = value["usage"];
        completion.input_tokens = usage.value("input_tokens", 0LL);
        completion.output_tokens = usage.value("output_tokens", 0LL);
        completion.cache_read_tokens = usage.value("cache_read_input_tokens", 0LL);
        completion.cache_creation_tokens = usage.value("cache_creation_input_tokens", 0LL);
    }
    return completion;
}

std::vector<ContentBlock> Completion::tool_calls() const {
    std::vector<ContentBlock> calls;
    for (const auto& block : content) {
        if (block.kind == ContentBlock::Kind::ToolUse) calls.push_back(block);
    }
    return calls;
}

}  // namespace winnex
