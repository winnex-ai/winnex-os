// client.hpp — the agent loop: send, run tools, send again, until done.
//
// This is the component that turns three libraries into an agent. The shape
// is a loop, not a pipeline:
//
//     send(messages, tools) -> completion
//       if stop_reason == "tool_use":
//           run each tool, append tool_result
//           repeat
//       else: done
//
// Three properties are deliberate and each one is a bug avoided:
//
//   * A tool result is ALWAYS appended, even when the tool failed. Skipping
//     the result leaves a tool_use block with no answer, and the next request
//     is rejected by the provider with a 400 that does not name the cause.
//
//   * Every tool_use block in a completion gets a result. A model may request
//     several at once; answering only the first leaves the rest dangling.
//
//   * The loop is bounded. A model that keeps calling tools forever would
//     burn the budget, so `max_turns` stops it and says so.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_CLIENT_HPP
#define WINNEX_CLIENT_HPP

#include <functional>
#include <string>
#include <vector>

#include "winnex/message.hpp"
#include "winnex/context.hpp"
#include "winnex/retry.hpp"
#include "winnex/local_model.hpp"
#include "winnex/mcp.hpp"
#include "winnex/plugin.hpp"
#include "winnex/subagent.hpp"
#include "winnex/stream.hpp"
#include "winnex/tools.hpp"

namespace winnex {

struct ClientConfig {
    // Where the protocol lives. Empty means the caller did not decide, and
    // request will fail with a message that says so rather than reaching a
    // vendor nobody chose.
    std::string base_url;
    std::string api_key;
    // Empty means "whatever the endpoint defaults to" — this build cannot know
    // which model a given endpoint offers, and guessing names one the user did
    // not ask for.
    std::string model;
    std::string system_prompt;
    //: Teto de tokens da RESPOSTA. 0 significa "não mande o campo" — e a
    //: resposta vai até o modelo terminar (`<|im_end|>`) ou até o contexto
    //: acabar.
    //:
    //: MEDIDO 2026-11-21: era 8192 fixo, e para o `sg-core` isso é um teto que
    //: TRUNCA — ele parava a geração no número, no meio da frase. A resposta do
    //: visitante era limitada por uma constante escolhida para um provedor que
    //: não está em uso. Um limite que ninguém pediu é uma resposta incompleta.
    int max_tokens = 0;
    //: Sampling temperature. Negative means "send nothing" and lets the
    //: provider use its own default — which is the right choice for an agent,
    //: because the default is the one the provider tuned.
    //:
    //: MEASURED MISTAKE, corrected: `--temperature` was parsed by the CLI and
    //: then dropped on the floor. The flag appeared to work and did nothing,
    //: which is worse than not offering it.
    double temperature = -1.0;
    //: Hard stop on the number of model round-trips in one task.
    int max_turns = 40;
    //: Hard stop on money. 0 disables. Checked before each turn, against the
    //: cost accumulated so far — a task that is already over budget must not
    //: be allowed one more round-trip to find out.
    double max_budget_usd = 0.0;
    //: Rates used to compute cost, per million tokens.
    //:
    //: MEASURED MISTAKE, corrected: these defaults were DeepSeek's 2024-era
    //: list prices (0,28 / 0,42 / 0,028). By 2026-11 the published DeepSeek
    //: table is 0,15 / 0,60 / 0,003 off-peak — so a session that could not be
    //: matched to a provider in `providers.json` reported roughly TWICE the
    //: real cost, measured across the whole X-vs-F run.
    //:
    //: The defaults now match the cheapest published model of the default
    //: provider, and the provider list overrides them whenever the endpoint is
    //: recognised. Zero stays zero: a provider that does not bill a cache write
    //: is not charged one.
    double price_input_per_million = 0.15;
    double price_output_per_million = 0.60;
    double price_cache_read_per_million = 0.003;
    //: Billed when an entry is written to the cache. DeepSeek does not charge
    //: it; Anthropic charges 1.25x input (2x for the one-hour TTL). Zero here
    //: means "this provider does not bill cache writes", not "unknown".
    double price_cache_write_per_million = 0.0;
    //: Seconds allowed for one HTTP exchange.
    int request_timeout = 300;
    //: Report each exchange without running tools.
    bool dry_run = false;
    //: Local model, used to summarise turns the compactor is about to drop.
    //: Empty base_url disables it and the compactor falls back to dropping.
    LocalModelConfig local_model;
    //: MCP config files. Each server's tools join the built-in ones, and its
    //: instructions are appended to the system prompt — that is where a memory
    //: server explains when it should be used.
    std::vector<std::string> mcp_configs;
    //: Directories holding plugin `.so` files. Each plugin's tools join the
    //: built-in ones and are dispatched by the same path, so the model cannot
    //: tell a plugin tool from a compiled-in one — which is the point.
    //:
    //: MEASURED MISTAKE, corrected: `plugin.cpp` and the stack plugin existed
    //: and built, but nothing ever called `load_plugins`. The plugin was
    //: compiled, shipped and documented as working while being unreachable
    //: code. A capability that is never loaded is not a capability.
    std::vector<std::string> plugin_dirs;
    //: Roles the model may delegate to. Each becomes a `delegate_to_<name>`
    //: tool whose description is the role's description — that description is
    //: what makes the model choose it.
    //:
    //: MEASURED MISTAKE, corrected: `subagent.hpp` declared this design and
    //: nothing implemented or registered it. A subagent that cannot be called
    //: is a comment.
    std::vector<AgentSpec> agents;
    //: Read the answer as it arrives instead of after it finishes. The result
    //: is identical; what changes is that a slow answer no longer looks like
    //: a hang. Falls back to buffering if the stream fails.
    bool stream = false;
    //: O provedor lê `tools[]`? Falso para o `sg-core`, que responde texto e
    //: DESCARTA o array — medido: 6.227 chars (~1.556 tokens) por pedido,
    //: ~89% de um prompt de ~1.750. Ver `Provider::aceita_tools`.
    bool aceita_tools = true;
    //: O host escolhe a ferramenta quando o modelo não pode pedir.
    //:
    //: Só tem efeito com `aceita_tools == false` — um provedor que fala
    //: `tool_calls` usa o caminho de sempre, e o roteador não entra. Ver
    //: `roteador.hpp` e a nota no `if (!completion.wants_tools())`.
    //:
    //: Desligável para o benchmark A/B: medir o turno com e sem o host
    //: decidindo é o que diz se ele ganha ou perde. Uma decisão que não pode
    //: ser desfeita sem recompilar não pode ser medida.
    bool rotear_sem_tools = true;
    //: The wire format to send. "anthropic" uses `/v1/messages` on `base_url`;
    //: "openai" uses `/chat/completions` and translates both directions in
    //: process.
    //:
    //: WHY THIS EXISTS: the prompt cache — the product's best measured number,
    //: 10,6x on the same command — only happens on the OpenAI shape. Until now
    //: the engine could only reach it through a Python subprocess held open for
    //: the session, and running the binary directly silently gave the 10,6x
    //: back. Speaking the format natively removes the subprocess, the health
    //: check, the second copy of the key, and that failure mode.
    std::string protocol = "anthropic";
    RetryPolicy retry;
    ContextPolicy context;
    //: When true, print each retry to stderr. Useful when a session is slow
    //: for a reason the user cannot see.
    bool verbose_retry = false;
};


// Token and cost accounting for one task, summed across its turns.
//
// The cache fields are the reason this exists: the product's whole claim is
// that a repeated prefix is billed at 10% of the input rate, and that is only
// visible if every turn's usage is kept rather than just the last one.
struct Usage {
    long long input_tokens = 0;
    long long output_tokens = 0;
    long long cache_read_tokens = 0;
    long long cache_creation_tokens = 0;

    void add(const Completion& completion);
};

// What happened on one task.
struct RunResult {
    bool completed = false;
    bool hit_turn_limit = false;
    bool hit_budget = false;
    std::string final_text;      // concatenated text of the last assistant turn
    std::string stop_reason;
    int turns = 0;
    int tool_calls = 0;
    Usage usage;
    //: What compaction removed, so the caller can report it rather than
    //: silently sending a truncated history.
    ContextStats context_stats;
    int retries = 0;
    //: Everything the conversation became, for the caller to persist.
    std::vector<Message> messages;
    //: The files THIS run created or changed, in the order they appeared.
    //:
    //: A client that shows "the agent is working" has to close the loop with
    //: "and this is what it did" — without this record, the end-of-run summary
    //: would have to mine the answer text, which is exactly where the
    //: information is NOT when the agent writes seven files and mentions two.
    //:
    //: Only `Write` and `Edit` land here. `Bash` writes files too, and a shell
    //: command does not name what it created.
    struct WrittenFile {
        std::string path;
        std::string directory;
        std::string name;
        long long bytes = 0;
        bool created = false;    // true = Write, false = Edit
    };
    std::vector<WrittenFile> written_files;
};

// Called for each event, for progress display and tests. Returning false from
// on_tool stops the task.
struct Observer {
    std::function<void(int turn, const std::string& text)> on_text;
    //: Called with each fragment as it streams. Only used when
    //: ClientConfig::stream is on; on_text still fires once per turn with the
    //: complete text.
    std::function<void(int turn, const std::string& fragment)> on_fragment;
    std::function<void(int turn, const ContentBlock& call)> on_tool_start;
    std::function<void(int turn, const ContentBlock& call, const ToolResult& result)> on_tool_end;
    //: Called when the context had to be trimmed. A caller that does not show
    //: this lets the agent forget things silently.
    std::function<void(int turn, const ContextStats& stats)> on_compaction;
};

class Client {
public:

    //: Where the caller's narrator leaves the sentence for the tool about to
    //: run. A shared string, not a member the observer cannot reach: the
    //: observer is a plain std::function the caller builds, so it has no way
    //: to write into this object. The caller keeps the owner and hands the
    //: same pointer to the client, which copies it into every audit record.
    std::shared_ptr<std::string> narracao_atual;
    //: A pergunta DESTE turno, em texto. O roteador a lê para decidir a
    //: ferramenta, e ela é preenchida por `run*` antes do laço — não pelo
    //: observador, que pode nem existir.
    //:
    //: Vive aqui e não no `ToolContext` porque é por CHAMADA, não por sessão:
    //: a sessão interativa faz 20 perguntas com o mesmo `Client`, e um campo
    //: de contexto guardaria a primeira para sempre.
    std::string pergunta_do_turno;
    //: Os anexos DESTE turno, no disco. O roteador só escolhe `Read` com
    //: página quando há um PDF aqui — e o argumento `file_path` sai daqui.
    std::vector<std::string> anexos_do_turno;
    Client(ClientConfig config, ToolContext context);

    // Runs one task to completion. The prompt becomes the first user message.
    //
    // Never throws for a model-side failure: an HTTP error or an unparseable
    // response becomes a RunResult with `completed` false and the reason in
    // `stop_reason`, because a caller driving a queue of tasks needs to record
    // the failure and continue.
    RunResult run(const std::string& prompt, const Observer& observer = {});

    // Continues an existing conversation, for multi-step sessions where the
    // second prompt depends on what the first established.
    RunResult run(const std::vector<Message>& history, const std::string& prompt,
                  const Observer& observer = {});

    // Runs one task whose first user message carries more than words: images
    // and PDFs the model must look at before answering.
    //
    // The blocks are passed rather than a prompt because a media block and a
    // text block go into the SAME message. Sending them as two messages makes
    // the model treat the picture as history and answer the text alone — the
    // failure looks like the model ignoring the image.
    RunResult run_with_content(const std::vector<ContentBlock>& content,
                               const Observer& observer = {});
    RunResult run_with_content(const std::vector<Message>& history,
                               const std::vector<ContentBlock>& content,
                               const Observer& observer = {});

    const Usage& total_usage() const { return total_usage_; }

private:
    // One model round-trip. Returns false and fills `error` on failure.
    // `on_fragment` receives text as it arrives when streaming is on; it is
    // empty otherwise, and the buffered path never calls it.
    bool exchange(const std::vector<Message>& messages, Completion* completion,
                  std::string* error,
                  const std::function<void(const std::string&)>& on_fragment = {});

    ClientConfig config_;
    ToolContext context_;
    std::vector<ToolSpec> tools_;
    std::vector<std::unique_ptr<McpServer>> mcp_servers_;
    std::vector<PluginApi> plugins_;
    Usage total_usage_;
    int retries_ = 0;
    //: The thinking-block notice is worth printing once, not once per turn.
    bool warned_about_thinking_ = false;
};

// The four rates a provider bills, per million tokens.
//
// WHY THIS IS A STRUCT AND NOT FOUR ARGUMENTS
// -------------------------------------------
// MEASURED MISTAKE, corrected: the first version of this function took three
// rates and had no cache-write term at all. `cache_creation_tokens` was parsed
// from every response and summed into every Usage — and then never billed. On
// DeepSeek that is almost harmless (no separate write rate). On Anthropic a
// cache write costs 1.25x the input rate, so every reported cost was
// understated, and `max_budget_usd` compared against a balance that was too
// low, letting a session spend past its own limit.
//
// The second mistake was worse and separate: the two call sites in main.cpp
// passed DeepSeek's numbers as literals (0.28, 0.42, 0.028) regardless of the
// provider actually selected. A client on Anthropic was billed, in the report,
// at DeepSeek's prices. One table, filled from the provider, removes both.
struct PriceTable {
    //: Billed for tokens sent that were neither read from nor written to cache.
    double input_per_million = 0.0;
    double output_per_million = 0.0;
    //: A cache hit. Roughly a tenth of the input rate at most providers.
    double cache_read_per_million = 0.0;
    //: Writing an entry into the cache. Zero at providers that do not bill it
    //: separately (DeepSeek); 1.25x input at Anthropic.
    double cache_write_per_million = 0.0;
};

// Cost of a usage block under these rates, in dollars.
double cost_usd(const Usage& usage, const PriceTable& prices);

// The three-rate form, kept for callers that have no write rate to give — the
// cache-write term is zero, which is correct only where the provider does not
// bill it. Prefer the PriceTable overload.
double cost_usd(const Usage& usage, double input_per_million,
                double output_per_million, double cache_read_per_million);

// The rates a configured session bills at. Defined here so the budget check
// and the reported cost cannot drift apart: they are the same four numbers.
PriceTable prices_of(const ClientConfig& config);

}  // namespace winnex

#endif  // WINNEX_CLIENT_HPP
