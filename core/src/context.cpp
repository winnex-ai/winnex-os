// context.cpp — trimming a conversation without breaking it.

#include "winnex/context.hpp"

#include <algorithm>

namespace winnex {
namespace {

std::size_t block_chars(const ContentBlock& block) {
    switch (block.kind) {
        case ContentBlock::Kind::Text:
            return block.text.size();
        case ContentBlock::Kind::Thinking:
            return block.text.size();
        case ContentBlock::Kind::ToolUse:
            return block.tool_name.size() + block.tool_input.dump().size();
        case ContentBlock::Kind::ToolResult:
            return block.tool_output.size();
        case ContentBlock::Kind::Image:
        case ContentBlock::Kind::Document:
            // Counted in full. An image is not "free" context: its base64 is
            // what the provider bills for, and an uncompacted conversation of
            // ten screenshots is well past the window. Counting zero here made
            // the compactor believe the conversation was empty while the
            // request grew — the failure would arrive as a provider rejection
            // with no mention of the images.
            return block.media_data.size() + block.media_type.size();
    }
    return 0;
}

std::size_t message_chars(const Message& message) {
    std::size_t total = 0;
    for (const auto& block : message.content) total += block_chars(block);
    return total;
}

// A message is part of a tool exchange when it carries a tool_use or a
// tool_result. These must be removed as a pair.
bool carries_tool_exchange(const Message& message) {
    for (const auto& block : message.content) {
        if (block.kind == ContentBlock::Kind::ToolUse ||
            block.kind == ContentBlock::Kind::ToolResult) {
            return true;
        }
    }
    return false;
}

bool carries_tool_result(const Message& message) {
    for (const auto& block : message.content) {
        if (block.kind == ContentBlock::Kind::ToolResult) return true;
    }
    return false;
}

}  // namespace

std::size_t conversation_chars(const std::vector<Message>& messages) {
    std::size_t total = 0;
    for (const auto& message : messages) total += message_chars(message);
    return total;
}

std::string elide_middle(const std::string& text, std::size_t head_chars,
                         std::size_t tail_chars) {
    if (text.size() <= head_chars + tail_chars) return text;

    const std::size_t removed = text.size() - head_chars - tail_chars;
    std::string out = text.substr(0, head_chars);
    out += "\n[… " + std::to_string(removed) +
           " characters elided to fit the context window; "
           "read a range or search for the part you need …]\n";
    out += text.substr(text.size() - tail_chars);
    return out;
}

std::string elide_stable(const std::string& text, std::size_t max_chars) {
    if (text.size() <= max_chars) return text;

    // Marker without a count. See the header: a count would be computed from
    // the cut length, which changes when the cut result is cut again, so the
    // block would never settle.
    static const std::string marker = "\n[... ";
    static const std::string suffix = " characters elided to fit the window; "
                                      "read a range or search for the part "
                                      "you need ...]\n";
    // Fixed-width count, so the marker is the same byte length whatever the
    // amount removed. The digits are still useful to a reader, and a fixed
    // width keeps the arithmetic exact instead of approximately exact.
    static constexpr std::size_t count_width = 9;

    const std::size_t overlay = marker.size() + count_width + suffix.size();
    if (max_chars <= overlay + 2) {
        // Too small for a marker: a hard cut is the only honest option.
        return text.substr(0, max_chars);
    }

    const std::size_t room = max_chars - overlay;
    const std::size_t head = room * 3 / 4;
    const std::size_t tail = room - head;

    const std::size_t removed = text.size() - head - tail;
    std::string count = std::to_string(removed);
    if (count.size() < count_width) {
        count = std::string(count_width - count.size(), ' ') + count;
    } else if (count.size() > count_width) {
        count = count.substr(count.size() - count_width);   // keeps the digits
    }

    return text.substr(0, head) + marker + count + suffix + text.substr(text.size() - tail);
}

ContextStats compact(std::vector<Message>& messages, const ContextPolicy& policy) {
    ContextStats stats;
    stats.chars_before = conversation_chars(messages);

    // Step 1: trim oversized tool results that entered by some path other than
    // the dispatch. The real cut happens in `dispatch_safe`, before the block
    // is ever sent; this is the net for everything that did not come through
    // it.
    //
    // `elide_stable`, not `elide_middle`: this runs on every turn, and a
    // rewrite here of a block the provider has already cached costs the cache
    // from that position onward. The stable form returns its own output
    // unchanged on the second pass, so an already-conforming block is a no-op
    // and `tool_results_trimmed` stays 0 — which is the honest report.
    for (auto& message : messages) {
        for (auto& block : message.content) {
            if (block.kind != ContentBlock::Kind::ToolResult) continue;
            // THE COMPACTOR MUST NOT RE-CUT WHAT THE DISPATCH LEFT WHOLE.
            //
            // MEASURED 2026-11-17: the `Read` of an attachment travelled whole
            // (24 KB), and this loop cut it back to 8 KB ON THE FOLLOWING TURN
            // — the agent saw the elision marker again and restarted the read
            // loop. The dispatch cut and the compactor cut must agree; if the
            // second is tighter, it silently undoes the first.
            const std::size_t teto = block.eh_anexo
                ? std::max(policy.max_tool_result_chars, policy.max_anexo_result_chars)
                : policy.max_tool_result_chars;
            if (block.tool_output.size() <= teto) continue;

            block.tool_output = elide_stable(block.tool_output, teto);
            ++stats.tool_results_trimmed;
        }
    }

    // Step 2: drop whole old turns if still over budget.
    //
    // The first user message is the task and is never dropped. The last N
    // turns are what the next answer depends on and are never dropped.
    if (conversation_chars(messages) > policy.max_chars && messages.size() > 2) {
        const std::size_t keep_from = static_cast<std::size_t>(
            std::max<int>(1, static_cast<int>(messages.size()) - policy.keep_recent_turns));

        // Walk from the oldest droppable message forward, removing until the
        // budget is met. Tool exchanges are removed in pairs.
        std::size_t index = 1;
        std::vector<bool> drop(messages.size(), false);

        while (conversation_chars(messages) > policy.max_chars && index < keep_from) {
            if (drop[index]) { ++index; continue; }

            drop[index] = true;
            // If this message carries tool_use, the following tool_result
            // message must go too, or the conversation is invalid.
            if (carries_tool_exchange(messages[index]) &&
                index + 1 < keep_from && carries_tool_result(messages[index + 1])) {
                drop[index + 1] = true;
                ++index;
            }
            ++index;
        }

        // Collect what is about to be lost, so it can be summarised rather
        // than only counted.
        std::vector<Message> dropped;
        for (std::size_t i = 0; i < messages.size(); ++i) {
            if (!drop[i]) continue;
            ++stats.messages_dropped;
            dropped.push_back(messages[i]);
        }

        std::string summary;
        if (policy.summarise && !dropped.empty()) {
            std::size_t dropped_chars = 0;
            for (const auto& message : dropped) dropped_chars += message_chars(message);
            if (dropped_chars >= policy.min_chars_to_summarise) {
                summary = policy.summarise(dropped);
            }
        }

        std::vector<Message> kept;
        kept.reserve(messages.size());
        // The summary takes the place of the dropped turns, right after the
        // task. It is a user message because it is context the caller is
        // supplying, not something the assistant said.
        if (!summary.empty() && messages.size() > 1) {
            kept.push_back(messages[0]);
            kept.push_back(Message::user({ContentBlock::make_text(
                "[summary of earlier turns]\n" + summary)}));
            stats.summarised = true;
            stats.summary_chars = summary.size();
            for (std::size_t i = 1; i < messages.size(); ++i) {
                if (drop[i]) continue;
                kept.push_back(std::move(messages[i]));
            }
        } else {
            for (std::size_t i = 0; i < messages.size(); ++i) {
                if (drop[i]) continue;
                kept.push_back(std::move(messages[i]));
            }
        }
        messages = std::move(kept);
    }

    stats.chars_after = conversation_chars(messages);
    stats.trimmed = stats.messages_dropped > 0 || stats.tool_results_trimmed > 0;
    return stats;
}

}  // namespace winnex
