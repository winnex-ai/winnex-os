// stream.hpp — assembling a Completion from the SSE event stream.
//
// The client buffers today: `post()` reads the whole body before anything is
// shown. A thirty-second answer is thirty seconds of silence, which reads as a
// hang. `post_stream()` already exists in http.cpp and knows how to deliver
// lines as they arrive — this is the layer that turns those lines back into a
// message.
//
// The event sequence the provider sends, and what each one carries:
//
//   message_start        the message envelope, with usage.input_tokens
//   content_block_start  opens a block: text, thinking or tool_use
//   content_block_delta  appends to it — text_delta, thinking_delta,
//                        input_json_delta, or signature_delta
//   content_block_stop   closes it
//   message_delta        stop_reason and the final output token count
//   message_stop         done
//
// Two things this must get right or the round-trip breaks silently:
//
//   * A tool_use `input` arrives as `partial_json` fragments that only form
//     valid JSON when concatenated. Parsing each fragment on arrival fails.
//   * A thinking block's `signature` arrives as its own delta, and the
//     provider rejects a replayed block without it.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_STREAM_HPP
#define WINNEX_STREAM_HPP

#include <functional>
#include <string>

#include "winnex/message.hpp"

namespace winnex {

// Builds a Completion by consuming SSE lines from post_stream.
//
// `on_text` is called with each text fragment as it arrives, for display. It
// is optional and never used to build the result — the result is assembled
// from the same events, so a caller that ignores the callback gets exactly the
// same Completion.
class StreamAssembler {
public:
    explicit StreamAssembler(std::function<void(const std::string&)> on_text = {});

    // Feeds one line from the stream. Returns false when `message_stop`
    // arrives, which lets the caller stop reading.
    bool feed(const std::string& line);

    // The assembled message. Valid once `done()` is true, and useful before
    // that too — it holds whatever has arrived.
    const Completion& completion() const { return completion_; }

    bool done() const { return done_; }

    // Set when the stream carried an error event, or when a delta could not be
    // applied. A stream that ends without message_stop leaves this empty and
    // `done()` false — the caller decides whether a partial answer is usable.
    const std::string& error() const { return error_; }

private:
    void handle_event(const std::string& event, const std::string& data);

    std::function<void(const std::string&)> on_text_;
    Completion completion_;
    bool done_ = false;
    std::string error_;

    // Per-block accumulation, indexed by the event's `index`.
    struct BlockState {
        ContentBlock::Kind kind = ContentBlock::Kind::Text;
        std::string text;         // text, thinking, or raw partial_json
        std::string signature;
        std::string tool_id;
        std::string tool_name;
        //: The block as received, for the kinds that are carried whole rather
        //: than assembled from deltas (Image, Document). Kept so the switch
        //: that materialises blocks cannot silently drop one.
        ContentBlock block;
    };
    std::vector<BlockState> blocks_;

    // SSE frames arrive as "event: <name>" then "data: <json>". The event name
    // is remembered until its data line arrives.
    std::string pending_event_;
};

}  // namespace winnex

#endif  // WINNEX_STREAM_HPP
