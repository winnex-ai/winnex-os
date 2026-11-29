// openai_wire.hpp — speak the OpenAI chat format, natively.
//
// WHY THIS EXISTS
// ---------------
// The product's best measured number is the prompt cache: on the same command,
// same container and same question, the Anthropic-shaped endpoint billed
// 11.472 input tokens with 0 cached (US$ 0,0459) while /chat/completions billed
// 251 with 16.384 cached (US$ 0,0043) — 10,6x, reproduced three times.
//
// The provider accepts `cache_control` on the Anthropic shape and reports
// `cache_read_input_tokens`, but does not actually cache the request an agent
// sends. Cache exists on the OpenAI shape, as an automatic prefix match.
//
// Until now that meant every session launched through a Python process
// (`winnex_code/converter.py`, 540 lines) that translated both directions and
// held the key. The engine talked /v1/messages and did not know the translator
// existed — it worked only because ANTHROPIC_BASE_URL pointed at localhost.
// Run the binary directly and the 10,6x was silently given back.
//
// This module is that translator, in the engine, where it belongs. It is
// deliberately a pure translation layer: no sockets, no threads, no provider
// knowledge. The client decides when to use it.
//
// WHAT IT IS NOT
// --------------
// Not a router. It does not pick models, load plugins or manage providers. One
// upstream, one job: keep the cache.
//
// A NOTE ON WHAT IS DROPPED
// -------------------------
// `thinking` blocks are not replayed upstream: the OpenAI shape has no field
// for them, and inventing one would change the model's behaviour with nothing
// to trace. They are dropped deliberately and counted, so a caller can say how
// much reasoning was not carried over rather than assume none was.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_OPENAI_WIRE_HPP
#define WINNEX_OPENAI_WIRE_HPP

#include <string>
#include <vector>

#include "winnex/message.hpp"

namespace winnex {

// One Anthropic-shaped request, in the OpenAI chat shape.
//
// `thinking_blocks_dropped` is an out-parameter rather than a return field so
// the common call reads as one expression while still being honest about loss.
json anthropic_to_openai(const json& anthropic_body, int* thinking_blocks_dropped = nullptr);

// One OpenAI chat completion, in the Anthropic shape.
//
// `requested_model` is echoed into the result because the upstream's own
// "model" field is the one it resolved to, which may differ from what was
// asked for after the provider's alias mapping.
json openai_to_anthropic(const json& openai_body, const std::string& requested_model);

// The URL to POST to, given whatever base the user configured.
//
// A base that already names /chat/completions is used as given; anything else
// gets the path appended. Trailing slashes are absorbed so a configured
// "https://host/v1/" does not produce "//chat/completions".
std::string openai_endpoint(const std::string& base_url);

// The usage in an OpenAI response, as the engine's token counts.
//
// This is where the cache numbers come from, and why the format is worth
// supporting: `prompt_cache_hit_tokens` is the read count the Anthropic shape
// fails to report here. Providers that use the OpenAI-standard
// `prompt_tokens_details.cached_tokens` are handled too, because both spellings
// are in the wild and silently reading zero would look like a cache miss.
struct OpenAiUsage {
    long long input_tokens = 0;
    long long output_tokens = 0;
    long long cache_read_tokens = 0;
    long long cache_creation_tokens = 0;
};

OpenAiUsage openai_usage(const json& openai_body);

}  // namespace winnex

#endif  // WINNEX_OPENAI_WIRE_HPP
