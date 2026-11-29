// message.hpp — the Anthropic Messages protocol, as types.
//
// The wire format has four content block types that matter for an agent:
//
//   text       the model's prose
//   thinking   its reasoning, which must be echoed back in the same shape
//   tool_use   a request to run a tool, with a JSON input
//   tool_result the answer, sent back by us
//
// Getting the round-trip wrong is silent: the request still succeeds and the
// model just behaves worse. That is why these are types with explicit
// conversion rather than ad-hoc JSON building at the call site.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_MESSAGE_HPP
#define WINNEX_MESSAGE_HPP

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace winnex {



using json = nlohmann::json;

// One piece of content inside a message.
//
// The wire format has six block types that matter for an agent. The first four
// are what the model says and does; the last two are what it can be SHOWN, and
// they exist because a screenshot of a broken layout, a photograph of a
// whiteboard, or a scanned PDF page carries information that no amount of text
// transcription preserves.
struct ContentBlock {
    enum class Kind {
        Text,
        Thinking,
        ToolUse,
        ToolResult,
        //: base64 bytes plus a media type. The protocol names these "image"
        //: and "document"; both are carried here because they differ only in
        //: the media type and the provider's size limits.
        Image,
        Document,
    };

    Kind kind = Kind::Text;
    std::string text;          // Text, and Thinking's payload
    std::string signature;     // Thinking
    std::string tool_id;       // ToolUse id, ToolResult tool_use_id
    std::string tool_name;     // ToolUse
    json tool_input;           // ToolUse
    std::string tool_output;   // ToolResult
    bool is_error = false;     // ToolResult
    //: This result came from reading a file the VISITOR attached (`anexos/`).
    //:
    //: It exists because the result cut has two ceilings: 8 KB for tool
    //: output in general, and a higher one for the document the whole
    //: conversation exists to discuss. MEASURED 2026-11-17: without this mark,
    //: the compactor
    //: re-cut the attachment to 8 KB on the next turn and the agent saw the
    //: elision marker again, restarting the read loop until `max_turns`.
    bool eh_anexo = false;
    //: Blocks a tool result carries besides its text — an image the tool
    //: returned. Sent as an array under `content`, which is the shape the
    //: protocol uses for a result that is not pure text.
    std::vector<ContentBlock> tool_blocks;

    //: Image and Document. Base64, without a data: prefix — the provider
    //: rejects the prefix and the error does not say so.
    std::string media_data;
    //: e.g. "image/png", "application/pdf".
    std::string media_type;
    //: Set by the loader when the bytes were re-encoded, so the caller can
    //: report it instead of silently shipping different pixels.
    std::string media_note;

    static ContentBlock make_text(std::string text);
    static ContentBlock make_thinking(std::string text, std::string signature);
    static ContentBlock make_tool_use(std::string id, std::string name, json input);
    static ContentBlock make_tool_result(std::string tool_use_id, std::string output,
                                         bool is_error = false);
    //: Base64 is expected unencoded-separated; `data` is the raw bytes.
    static ContentBlock make_image(std::string base64_data, std::string media_type);
    static ContentBlock make_document(std::string base64_data, std::string media_type,
                                      std::string title = "");

    //: True for a block that carries bytes rather than words. Used by the
    //: compactor, which must not elide an image's payload mid-stream.
    bool is_media() const {
        return kind == Kind::Image || kind == Kind::Document;
    }

    json to_json() const;
    static ContentBlock from_json(const json& value);
};

struct Message {
    enum class Role { User, Assistant };
    Role role = Role::User;
    std::vector<ContentBlock> content;

    static Message user(std::vector<ContentBlock> blocks);
    static Message assistant(std::vector<ContentBlock> blocks);

    json to_json() const;
    static Message from_json(const json& value);

    // Concatenated text of every Text block. Used by the tests and by the
    // transcript writer; not used to build a request.
    std::string flat_text() const;
};

// A tool the model may call.
struct ToolSpec {
    std::string name;
    std::string description;
    json input_schema;   // JSON Schema object

    json to_json() const;
};

// What the model returned for one request.
struct Completion {
    std::vector<ContentBlock> content;
    std::string stop_reason;   // "end_turn", "tool_use", "max_tokens"
    std::string model;

    // Token accounting, including the cache fields. Reported because the
    // whole cost argument rests on cache_read being non-zero.
    long long input_tokens = 0;
    long long output_tokens = 0;
    long long cache_read_tokens = 0;
    long long cache_creation_tokens = 0;

    // True only when the answer ACTUALLY carries a tool_use block.
    //
    // WHY NOT TRUST stop_reason
    // -------------------------
    // Measured against the router this agent is pointed at: with a system
    // prompt and tools declared, asking "diga apenas: pronto" returns
    // stop_reason "tool_use" with content [{"type":"text"}]. There is no
    // tool_use block. A stop_reason-only check called tool_calls(), got an
    // EMPTY list, and closed the turn with no result — so the loop asked
    // again, got the same answer, and ran the whole task to max_turns. The
    // simplest possible task ("say the word ready") cost 40 round-trips.
    //
    // The block is the authority: it is what has an id to answer and an input
    // to run. A stop_reason that disagrees with it is a provider quirk, and
    // acting on it produces a turn that cannot be closed.
    bool wants_tools() const {
        for (const auto& block : content) {
            if (block.kind == ContentBlock::Kind::ToolUse) return true;
        }
        return false;
    }
    std::vector<ContentBlock> tool_calls() const;

    static Completion from_json(const json& value);
};

}  // namespace winnex

#endif  // WINNEX_MESSAGE_HPP
