// context.hpp — keeping a long conversation inside the window.
//
// A session of 40 turns against a large file will overflow any context
// window. The choice is not "overflow or not" but what to drop — and dropping
// the wrong thing silently degrades every later answer.
//
// The rules here, in the order they are applied:
//
//  1. Tool results are trimmed before anything else. A result is evidence,
//     not conversation: the model has already read it and written down what
//     mattered. A 673 KB directory listing is worth far less than the
//     sentence that summarised it.
//
//  2. Old turns are dropped whole, never split. Half a tool_use with half its
//     tool_result is a protocol violation and the provider rejects it.
//
//  3. The first user message is kept. It is the task, and a conversation that
//     forgets what it was asked to do produces confident nonsense.
//
//  4. The most recent turns are kept intact. They are what the next answer
//     depends on.
//
// What this does NOT do is summarise with another model. That is the right
// long-term answer and it costs a round trip; dropping is the cheap first
// step, and it is honest about what was lost.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_CONTEXT_HPP
#define WINNEX_CONTEXT_HPP

#include <functional>
#include <string>
#include <vector>

#include "winnex/message.hpp"

namespace winnex {

struct ContextPolicy {
    //: Rough ceiling on the characters sent. Four characters per token is the
    //: usual estimate.
    //:
    //: MEASURED MISTAKE, corrected: this was 400,000 characters (100k tokens),
    //: which is ABOVE the provider's window of roughly 64k tokens (256k
    //: characters). The compactor therefore ran only after the provider had
    //: already refused the request — and with max_turns at 40, a session that
    //: reads 1.5 KB per turn would need 266 turns to reach the old limit, so
    //: it never ran at all.
    //:
    //: 200k characters leaves headroom under 64k tokens for the system prompt
    //: and the tool definitions, which are not counted here.
    std::size_t max_chars = 200'000;
    //: Safety net for tool results that enter the history by a path other than
    //: `dispatch_safe` — the caller's own messages, or a client built before
    //: this limit existed.
    //:
    //: MEASURED MISTAKE, corrected: trimming here was the only trimming, and
    //: it is the wrong place. Two costs were measured against the provider:
    //:
    //:   * the oversized block travelled to the provider once at full size
    //:     before being cut (5,680 input tokens against 2,416 when the cut
    //:     happens at dispatch);
    //:   * `elide_middle` recorded the elided count in the marker, so cutting
    //:     an already-cut block produced a different string. The block at
    //:     position N was rewritten three times, and each rewrite invalidated
    //:     the provider's prefix cache from N onward.
    //:
    //: Measured end to end over five turns on a 19 KB block: $0.001189 at
    //: dispatch against $0.002365 here — 49.7% more. The real cut now lives in
    //: `dispatch_safe` and is idempotent; this limit remains as a net.
    std::size_t max_tool_result_chars = 8'000;
    //: O teto de um resultado que veio de um ARQUIVO ANEXADO.
    //:
    //: The dispatch limit and the compactor limit must agree: if the
    //: compactor is tighter, it re-cuts on the next turn what the dispatch
    //: left whole, the agent sees the elision marker again and restarts the
    //: read loop. MEASURED 2026-11-17 — that is how a question about two
    //: 18 KB attachments ended in `max_turns` with an empty answer.
    std::size_t max_anexo_result_chars = 24'000;
    //: Turns at the end kept even when over budget.
    int keep_recent_turns = 6;

    // Summarisation of the turns that are about to be dropped.
    //
    // Dropping a turn loses it; summarising keeps what it concluded. The
    // difference matters in a long session: "the agent remembers what it
    // finished" against "the agent remembers there was a turn".
    //
    // The callback is injected rather than the local model being a dependency
    // of the compactor — a caller with no model still gets the truncating
    // behaviour, which is worse but still correct.
    //
    // Returns the summary, or empty when it cannot summarise. An empty result
    // means the turns are dropped as before, and the report says so.
    std::function<std::string(const std::vector<Message>&)> summarise;

    //: Below this many characters there is nothing worth summarising, and a
    //: call to the model would cost more than the space it frees.
    std::size_t min_chars_to_summarise = 4'000;
};

struct ContextStats {
    std::size_t chars_before = 0;
    std::size_t chars_after = 0;
    int messages_dropped = 0;
    int tool_results_trimmed = 0;
    bool trimmed = false;
    //: True when the dropped turns were replaced by a summary rather than
    //: simply lost.
    bool summarised = false;
    std::size_t summary_chars = 0;
};

// Approximate size of a conversation in characters, as sent.
std::size_t conversation_chars(const std::vector<Message>& messages);

// Trims `messages` in place and reports what was lost.
//
// Never removes a message that carries tool_use without also removing the
// message carrying its tool_result: the provider rejects the pair being
// split, and the error does not name the cause.
ContextStats compact(std::vector<Message>& messages, const ContextPolicy& policy);

// Keeps the first `head_chars` and last `tail_chars` of a long text, with a
// marker in the middle saying how much was removed. Used for tool results.
std::string elide_middle(const std::string& text, std::size_t head_chars,
                         std::size_t tail_chars);

// Cuts `text` to at most `max_chars`, keeping the head and the tail.
//
// IDEMPOTENT, which `elide_middle` is not. Running it on its own output
// returns that same output, so a block already in the history is never
// rewritten and the provider's prefix cache survives.
//
// `elide_middle` is not idempotent because its marker carries the removed
// count: cutting 23,719 chars gives "[… 15,800 characters elided …]", and
// cutting that result again gives a different number and therefore a different
// string. Measured: the block at one position was rewritten three times.
//
// The marker here deliberately omits the count. The count is recoverable from
// the sizes if someone needs it, and it cannot be put in the text without
// making the text depend on its own length.
//
// The result is never longer than `max_chars`, which is the property that
// makes the second pass a no-op.
std::string elide_stable(const std::string& text, std::size_t max_chars);

}  // namespace winnex

#endif  // WINNEX_CONTEXT_HPP
