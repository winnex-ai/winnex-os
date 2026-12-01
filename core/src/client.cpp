// client.cpp — the agent loop.

#include "winnex/client.hpp"

#include <filesystem>

#include <chrono>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <thread>

#include "winnex/http.hpp"
#include "winnex/openai_wire.hpp"
#include "winnex/roteador.hpp"

namespace winnex {
namespace {

// Builds the request body. Kept in one place so the shape stays stable: a
// field that appears in one turn and not the next invalidates the provider's
// prompt cache, which is the difference between a 1x and a 15x bill.
std::string build_body(const ClientConfig& config, const std::string& system,
                       const std::vector<ToolSpec>& tools,
                       const std::vector<Message>& messages, bool stream) {
    json body = {
        {"model", config.model},
        {"messages", json::array()},
    };

    // O TETO DE RESPOSTA SÓ VAI QUANDO ALGUÉM O PEDIU.
    //
    // MEDIDO 2026-11-21: este campo ia sempre, com 8192 fixos, e o `sg-core`
    // truncava a resposta nesse número. Era um limite escolhido para um
    // provedor pago que não está em uso, imposto à resposta do visitante.
    //
    // Sem o campo, o modelo gera até emitir `<|im_end|>` — o fim que ele mesmo
    // decide — e o único teto físico é a janela de contexto. Quem quiser
    // limitar, passa `--max-tokens` explicitamente.
    if (config.max_tokens > 0) body["max_tokens"] = config.max_tokens;

    // ── A SESSÃO VAI NO CORPO, E É O QUE SEPARA DOIS PREFIXOS ────────────
    //
    // MEDIDO 2026-11-30: o `sg-core` guardava UM prefixo para o processo
    // inteiro. O agente do visitante e o observador de sessões falam com o
    // mesmo motor; alternar entre eles custava o prefill inteiro dos dois, e
    // o `cached_tokens` oscilava entre 1595 e 0.
    //
    // O campo não existe no formato OpenAI, e por isso é inofensivo: um
    // provedor externo o ignora, e o `sg-core` — que é o provedor desta
    // árvore — o usa como chave do cache. É o mesmo raciocínio do
    // `cache_control` acima: um campo que só quem entende lê.
    //
    // Vem do ambiente porque o `session_id` do agente é da CLI (`--session`) e
    // nem toda execução tem um; o gateway põe `WNNEX_SESSION_ID` no ambiente
    // do processo que sobe.
    //
    // `setdefault` no gateway já garante o formato; aqui só se lê.
    if (const char* sessao = std::getenv("WNNEX_SESSION_ID");
        sessao != nullptr && *sessao != '\0') {
        body["session_id"] = std::string(sessao);
    }

    for (const auto& message : messages) body["messages"].push_back(message.to_json());

    // Only sent when the caller asked. An agent that sends a temperature it
    // did not choose overrides the tuning the provider already did.
    if (config.temperature >= 0.0) body["temperature"] = config.temperature;

    if (!system.empty()) {
        // Marked ephemeral so the provider caches the prefix. Without the
        // marker the cache is left to provider heuristics and, measured on
        // this stack, does not happen at all.
        body["system"] = json::array(
            {{{"type", "text"}, {"text", system}, {"cache_control", {{"type", "ephemeral"}}}}});
    }

    // ── SÓ MANDA `tools[]` A QUEM LÊ ──────────────────────────────────────
    //
    // MEDIDO 2026-11-24: o `sg-core` mede o array e o descarta
    // (`serve.cpp:643`: "tools[]=6227 chars (NAO entra no prompt)"). Como o
    // prefill é o custo dominante — 35 tok/s, ~1750 tokens de prompt por
    // turno —, mandar 1.556 tokens que o outro lado joga fora é pagar 89% do
    // prefill por nada.
    //
    // O array sai do corpo inteiro, não vira `[]`: um `tools: []` vazio ainda
    // ocupa o campo e alguns provedores o interpretam como "function calling
    // habilitado, sem funções". Omitir é o que a maioria dos clientes faz.
    if (!tools.empty() && config.aceita_tools) {
        body["tools"] = json::array();
        for (const auto& tool : tools) body["tools"].push_back(tool.to_json());
    }

    // Without this the provider answers with one buffered response, and the
    // streaming reader has nothing to stream — it would appear to work and
    // deliver everything at the end.
    if (stream) body["stream"] = true;

    // `replace`: the request body carries the prompt, and the prompt carries
    // the text extracted from whatever the visitor attached. A stray byte in
    // that text must not abort the run — measured 2026-11-16, a PDF with one
    // invalid byte killed the engine before the request was ever sent.
    return body.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

}  // namespace

void Usage::add(const Completion& completion) {
    input_tokens += completion.input_tokens;
    output_tokens += completion.output_tokens;
    cache_read_tokens += completion.cache_read_tokens;
    cache_creation_tokens += completion.cache_creation_tokens;
}

double cost_usd(const Usage& usage, const PriceTable& prices) {
    return (static_cast<double>(usage.input_tokens) * prices.input_per_million +
            static_cast<double>(usage.output_tokens) * prices.output_per_million +
            static_cast<double>(usage.cache_read_tokens) * prices.cache_read_per_million +
            static_cast<double>(usage.cache_creation_tokens) * prices.cache_write_per_million) /
           1e6;
}

double cost_usd(const Usage& usage, double input_per_million, double output_per_million,
                double cache_read_per_million) {
    // No write rate: correct only for a provider that does not bill one. The
    // overload above is what a real session should use.
    return cost_usd(usage, PriceTable{input_per_million, output_per_million,
                                      cache_read_per_million, 0.0});
}

PriceTable prices_of(const ClientConfig& config) {
    PriceTable prices;
    prices.input_per_million = config.price_input_per_million;
    prices.output_per_million = config.price_output_per_million;
    prices.cache_read_per_million = config.price_cache_read_per_million;
    prices.cache_write_per_million = config.price_cache_write_per_million;
    return prices;
}

Client::Client(ClientConfig config, ToolContext context)
    : config_(std::move(config)), context_(std::move(context)), tools_(default_tool_specs()) {
    // Every session gets a task list, whether or not the caller made one. The
    // alternative is a tool that errors on first use, which the model reads as
    // "this tool does not work" and stops trying.
    if (!context_.todos) {
        context_.todos = std::make_shared<std::vector<TodoItem>>();
    }
    // Summarisation is wired here, not inside the compactor: the compactor
    // stays a pure function over messages, and a run without a model behaves
    // exactly as before.
    //
    // BUT ONLY WHEN THE CALLER ASKED FOR IT. `local_model.hpp` says plainly that
    // summarising is the one job for a local model is wrong for — measured, the
    // 3B "dropped every number from the session" — and that the job stays with
    // the provider. Wiring it unconditionally did the opposite: a caller who set
    // `local_model.base_url` for the cheap jobs silently got a numeric-blind
    // summariser on the durable one. The flag makes that a choice.
    if (config_.local_model.summarise_locally && !config_.local_model.base_url.empty()) {
        const LocalModelConfig local = config_.local_model;
        config_.context.summarise = [local](const std::vector<Message>& dropped) {
            std::vector<std::string> lines;
            for (const auto& message : dropped) {
                const std::string text = message.flat_text();
                if (text.empty()) continue;
                lines.push_back((message.role == Message::Role::User ? "user: " : "assistant: ") +
                                text.substr(0, 1200));
            }
            return summarise_turns(local, lines);
        };
    }

    // The cheap, high-volume jobs — is this result worth keeping whole, and does
    // this quoted file:line really say what was claimed — are what a small local
    // model is for. Both functions existed and neither was ever called from the
    // loop; the classifier is wired through the ToolContext, which is where the
    // size cut already happens.
    if (!config_.local_model.base_url.empty()) {
        context_.classify_with_local_model = true;
        context_.local_model = config_.local_model;
    }
    if (config_.api_key.empty()) throw std::invalid_argument("api_key is empty");
    if (config_.base_url.empty()) throw std::invalid_argument("base_url is empty");
    // Refuse an unknown protocol at construction rather than sending the wrong
    // shape and reporting the provider's confusing rejection later.
    if (config_.protocol != "anthropic" && config_.protocol != "openai") {
        throw std::invalid_argument("unknown protocol: " + config_.protocol +
                                    " (expected \"anthropic\" or \"openai\")");
    }

    // Two limits govern the same thing, and they must not fight.
    //
    // The dispatch cuts every result to `context_.max_tool_result_chars`
    // before it is ever sent. The compactor's `max_tool_result_chars` is a net
    // for blocks that entered by another path. If the net is TIGHTER than the
    // dispatch, every dispatched result gets re-cut on the next turn — exactly
    // the instability the dispatch cut exists to prevent. Relaxing the net to
    // match costs nothing: anything it catches above the dispatch limit is
    // already larger than what the dispatch would have produced.
    if (config_.context.max_tool_result_chars > 0 &&
        config_.context.max_tool_result_chars < context_.max_tool_result_chars) {
        config_.context.max_tool_result_chars = context_.max_tool_result_chars;
    }
    // THE ATTACHMENT CEILING ALSO GOES INTO THE COMPACTOR POLICY.
    //
    // The two cuts must agree. MEASURED 2026-11-17: the dispatch started
    // leaving the attachment whole (24 KB) and the compactor re-cut it to 8 KB
    // on the next turn — the agent saw `[... elided ...]` again, asked for
    // another range, and ended in `max_turns` without writing the answer.
    // Without this line the dispatch fix is undone once per turn.
    if (context_.max_anexo_result_chars > config_.context.max_anexo_result_chars) {
        config_.context.max_anexo_result_chars = context_.max_anexo_result_chars;
    }

    // MCP servers are started here, once. Their tools are merged into the
    // model's tool list and their instructions into the system prompt — a
    // memory server that cannot announce itself is a memory server the model
    // will never call.
    for (const auto& path : config_.mcp_configs) {
        std::vector<std::string> errors;
        auto servers = load_mcp_servers(path, &errors);
        for (const auto& error : errors) {
            std::fprintf(stderr, "warning: MCP %s\n", error.c_str());
        }
        for (auto& server : servers) {
            try {
                for (const auto& spec : server->list_tools()) {
                    tools_.push_back(spec);
                }
                if (!server->instructions().empty()) {
                    config_.system_prompt += "\n\n# " + server->name() + "\n" +
                                             server->instructions();
                }
            } catch (const std::exception& exception) {
                std::fprintf(stderr, "warning: MCP %s: %s\n", server->name().c_str(),
                             exception.what());
                continue;
            }
            mcp_servers_.push_back(std::move(server));
        }
    }

    // Plugins load after MCP, and through the same door: their tools join the
    // model's tool list. A plugin that fails to load is reported and skipped —
    // one bad object must not stop a session.
    for (const auto& directory : config_.plugin_dirs) {
        std::vector<std::string> errors;
        auto loaded = load_plugins(directory, &errors);
        for (const auto& error : errors) {
            std::fprintf(stderr, "warning: plugin %s\n", error.c_str());
        }
        for (auto& plugin : loaded) {
            for (const auto& spec : plugin.tools) {
                tools_.push_back(spec);
            }
            plugins_.push_back(std::move(plugin));
        }
    }

    // Each agent role becomes one more tool. The role's description is copied
    // into the tool description because that is the only thing the model sees
    // when it decides whether to delegate.
    for (const auto& agent : config_.agents) {
        tools_.push_back(delegation_spec(agent));
    }
}

bool Client::exchange(const std::vector<Message>& messages, Completion* completion,
                      std::string* error,
                      const std::function<void(const std::string&)>& on_fragment) {
    // Which wire the session speaks. The protocol decides the URL, the
    // authentication header, the body's shape and how the answer is read —
    // all four move together, so they are chosen together here rather than
    // scattered through the function.
    const bool speak_openai = (config_.protocol == "openai");
    const std::string url =
        speak_openai ? openai_endpoint(config_.base_url) : config_.base_url + "/v1/messages";

    // The task list is re-stated every turn, in the system prompt where it
    // cannot be compacted away. A list the model wrote and then cannot see is
    // worse than no list: it believes it is tracking the work.
    std::string system_text = config_.system_prompt;
    if (context_.todos && !context_.todos->empty()) {
        system_text += "\n\n# Your task list\n" + render_todos(*context_.todos) +
                       "Update it with TodoWrite as you go; [~] is the item in progress.";
    }

    // On the OpenAI path `stream` is not forwarded: the whole answer is asked
    // for and translated, which is what the measured cache result came from.
    std::string body =
        build_body(config_, system_text, tools_, messages, config_.stream && !speak_openai);
    if (speak_openai) {
        int dropped = 0;
        body = anthropic_to_openai(json::parse(body), &dropped).dump();
        // Reasoning blocks have no field upstream. Say so once rather than
        // pretend the conversation travelled whole — a silently shortened
        // history is the failure that looks like the model got worse.
        if (dropped > 0 && !warned_about_thinking_) {
            std::fprintf(stderr,
                         "  note: %d thinking block(s) not sent to this provider — the "
                         "OpenAI wire format has no field for them\n",
                         dropped);
            warned_about_thinking_ = true;
        }
    }

    // The header that carries the key differs, and sending the wrong one
    // produces an authentication error that reads as a bad key.
    const std::vector<std::pair<std::string, std::string>> headers =
        speak_openai ? std::vector<std::pair<std::string, std::string>>{
                           {"authorization", "Bearer " + config_.api_key},
                           {"content-type", "application/json"}}
                     : std::vector<std::pair<std::string, std::string>>{
                           {"x-api-key", config_.api_key},
                           {"anthropic-version", "2023-06-01"}};

    // Retry only what repeating can fix. A 401 retried three times burns the
    // budget and may lock the key; a 429 retried once usually succeeds.
    // Streaming: read events as they arrive and assemble the message from
    // them. The Completion built here is the same one the buffered path
    // produces — the difference is only when the caller sees the text. A
    // stream that fails or ends early falls through to the buffered request
    // rather than failing the turn.
    // The buffered path has to know whether the streaming one already printed
    // the answer. It is set when the stream produced nothing usable and control
    // fell through, which is exactly the case where nothing was shown.
    bool fallback_emitted = false;
    if (config_.stream && !speak_openai) {
        StreamAssembler assembler(on_fragment);
        bool transport_failed = false;
        try {
            const int status = post_stream(
                url, body, headers,
                [&assembler](const std::string& line) { return assembler.feed(line); },
                config_.request_timeout);
            if (status >= 400) {
                *error = "HTTP " + std::to_string(status) + " from the stream";
                transport_failed = true;
            }
        } catch (const std::exception& exception) {
            *error = std::string("stream failed: ") + exception.what();
            transport_failed = true;
        }

        if (!transport_failed && assembler.done() && assembler.error().empty()) {
            *completion = assembler.completion();
            if (!completion->content.empty() || !completion->stop_reason.empty()) {
                return true;
            }
            *error = "stream produced no content";
        } else if (!transport_failed && !assembler.error().empty()) {
            *error = assembler.error();
            return false;
        }
        // Fall through: the buffered request is the retry.
        fallback_emitted = true;
    }

    HttpResponse response;
    for (int attempt = 1;; ++attempt) {
        bool network_error = false;
        try {
            response = post(url, body, headers, config_.request_timeout);
        } catch (const std::exception& exception) {
            network_error = true;
            *error = std::string("request failed: ") + exception.what();
        }

        const bool transient = network_error || is_transient(response.status, false);
        if (!network_error && response.ok()) break;

        if (network_error && attempt < config_.retry.max_attempts) {
            const int wait = delay_for_attempt(config_.retry, attempt);
            if (config_.verbose_retry) {
                std::fprintf(stderr, "  retry %d/%d after network error: %s (%d ms)\n",
                             attempt, config_.retry.max_attempts - 1,
                             error->c_str(), wait);
            }
            ++retries_;
            std::this_thread::sleep_for(std::chrono::milliseconds(wait));
            continue;
        }

        if (!network_error && transient && attempt < config_.retry.max_attempts) {
            const int wait = delay_for_attempt(config_.retry, attempt);
            if (config_.verbose_retry) {
                std::fprintf(stderr, "  retry %d/%d after HTTP %d (%d ms)\n", attempt,
                             config_.retry.max_attempts - 1, response.status, wait);
            }
            ++retries_;
            std::this_thread::sleep_for(std::chrono::milliseconds(wait));
            continue;
        }

        if (network_error) return false;   // error already set

        *error = "HTTP " + std::to_string(response.status) + ": " +
                 response.body.substr(0, 600);
        if (!transient) {
            *error += "\n(" + non_retryable_reason(response.status) + ")";
        } else {
            *error += "\n(retried " + std::to_string(attempt - 1) +
                      " time(s); still failing)";
        }
        return false;
    }

    try {
        json parsed = json::parse(response.body);
        // On the OpenAI path the answer arrives in that shape and is translated
        // back here, so everything upstream of this line — the loop, the usage
        // accounting, the tool dispatch — sees one format only.
        if (speak_openai) parsed = openai_to_anthropic(parsed, config_.model);
        *completion = Completion::from_json(parsed);
    } catch (const std::exception& exception) {
        *error = std::string("cannot parse response: ") + exception.what();
        return false;
    }

    if (completion->content.empty() && completion->stop_reason.empty()) {
        *error = "response carried neither content nor a stop reason";
        return false;
    }

    // A FALLBACK THAT PRODUCED TEXT MUST EMIT IT.
    //
    // When the stream fails or the endpoint answers with plain JSON instead of
    // SSE, control reaches here with the whole answer in `completion`. The
    // streaming consumer (`main.cpp`, `on_text`) knows only two ways to show
    // text: the fragments from `on_fragment`, which this path never calls, and
    // `on_text`, which has `if (stream) return;` because in the streaming case
    // the fragments already printed it.
    //
    // The two together meant the fallback produced a complete answer that
    // NOTHING printed.
    //
    // MEASURED 2026-11-18 against a server that answers a streaming request
    // with a plain JSON body:
    //
    //     $ winnex-code "say hi"                 # default is stream=true
    //                                            <- no text at all
    //     ── done · 1 turn(s) · 0 tool(s) · US$ 0.0000
    //
    //     $ winnex-code --no-stream "say hi"
    //     VISIBLE-OR-NOT
    //
    // `done` read as success, and the answer was on screen nowhere. The bug is
    // in the most-used path (plain text output) and it is SILENT, which is the
    // worst shape a failure can take.
    //
    // Emitting through `on_fragment` — the same channel the real stream uses —
    // is what keeps one printer in the program. The alternative (print here)
    // would put the formatting in two places, and the second would drift.
    if (fallback_emitted) {
        const std::string whole =
            Message::assistant(completion->content).flat_text();
        if (!whole.empty()) on_fragment(whole);
    }
    return true;
}

RunResult Client::run(const std::string& prompt, const Observer& observer) {
    return run({}, prompt, observer);
}

RunResult Client::run(const std::vector<Message>& history, const std::string& prompt,
                      const Observer& observer) {
    return run_with_content(history, {ContentBlock::make_text(prompt)}, observer);
}

RunResult Client::run_with_content(const std::vector<ContentBlock>& content,
                                   const Observer& observer) {
    return run_with_content({}, content, observer);
}

RunResult Client::run_with_content(const std::vector<Message>& history,
                                   const std::vector<ContentBlock>& content,
                                   const Observer& observer) {
    RunResult result;
    result.messages = history;
    result.messages.push_back(Message::user(content));

    // ── A PERGUNTA DO TURNO É O TEXTO DO USUÁRIO, NÃO O PROMPT MONTADO ──
    //
    // O roteador decide a ferramenta lendo o que o VISITANTE escreveu. O
    // `content` que chega aqui pode carregar blocos de mídia e o texto do
    // chamador já vem com o harness — procurar "página 208" no prompt
    // montado acharia também as instruções do sistema, se elas citassem uma
    // página de exemplo.
    //
    // Por isso a extração é do bloco de texto do usuário, e só dele.
    pergunta_do_turno.clear();
    for (const auto& bloco : content) {
        if (bloco.kind == ContentBlock::Kind::Text && !bloco.text.empty()) {
            if (!pergunta_do_turno.empty()) pergunta_do_turno += "\n";
            pergunta_do_turno += bloco.text;
        }
    }

    for (int turn = 1; turn <= config_.max_turns; ++turn) {
        result.turns = turn;

        // Budget is checked BEFORE the round-trip, not after. A task already
        // over budget must not be allowed one more call to discover it: the
        // money is spent the moment the request leaves, and a check afterwards
        // has already paid for the answer it then discards.
        if (config_.max_budget_usd > 0.0) {
            const double spent = cost_usd(result.usage, prices_of(config_));
            if (spent >= config_.max_budget_usd) {
                result.hit_budget = true;
                result.stop_reason = "budget_exceeded";
                result.retries = retries_;
                return result;
            }
        }

        // Compact before sending, not after failing. A conversation that
        // overflows produces a provider error that does not name the cause,
        // and the turn is lost.
        const ContextStats stats = compact(result.messages, config_.context);
        if (stats.trimmed) {
            result.context_stats.messages_dropped += stats.messages_dropped;
            result.context_stats.tool_results_trimmed += stats.tool_results_trimmed;
            result.context_stats.trimmed = true;
            if (observer.on_compaction) observer.on_compaction(turn, stats);
        }

        Completion completion;
        std::string error;
        auto emit = [&observer, turn](const std::string& piece) {
            if (observer.on_fragment) observer.on_fragment(turn, piece);
        };
        if (!exchange(result.messages, &completion, &error, emit)) {
            result.stop_reason = error;
            result.retries = retries_;
            return result;
        }

        result.usage.add(completion);
        total_usage_.add(completion);

        // Keep the assistant turn verbatim, thinking blocks included. Dropping
        // the reasoning makes the next request fail in thinking mode, and
        // rewriting it would invalidate the cache prefix.
        result.messages.push_back(Message::assistant(completion.content));

        const std::string text = Message::assistant(completion.content).flat_text();
        if (observer.on_text && !text.empty()) observer.on_text(turn, text);

        if (!completion.wants_tools()) {
            // ── O HOST AGE QUANDO O MODELO NÃO PODE PEDIR ────────────────
            //
            // MEDIDO 2026-11-26, no demo: o visitante pediu "resumo da página
            // 208 a 209" de um livro anexado. O motor tem
            // `texto_da_pagina(path, 208)` a 20 ms de distância, e o modelo
            // respondeu que não tinha acesso ao conteúdo.
            //
            // A causa é estrutural: o `sg-core` não faz function calling
            // (`serve.cpp:20`), então `wants_tools()` é sempre falso e ESTE
            // `return` encerra o turno com uma chamada só. O laço de 40 turnos
            // vira 1 turno de estatística.
            //
            // A divisão que resolve já está escrita no `serve.cpp`: "O que ele
            // faz: responde texto. O agente continua decidindo o que fazer com
            // ele." Se o MODELO não pode decidir, quem decide é o HOST — e é
            // isso que o roteador faz: olha a pergunta, escolhe a ferramenta e
            // o argumento, executa, e devolve o resultado ao modelo para ele
            // redigir.
            //
            // O GATILHO É `aceita_tools`, não o nome do provedor. Um provedor
            // que fala `tool_calls` usa o caminho de sempre; um que não fala
            // ganha o host no lugar. `providers.json` já declara isso.
            if (!config_.aceita_tools && config_.rotear_sem_tools &&
                !pergunta_do_turno.empty() && !anexos_do_turno.empty()) {
                const FerramentaEscolhida alvo = escolher_ferramenta(
                    pergunta_do_turno, anexos_do_turno);
                if (!alvo.nome.empty() && turn <= config_.max_turns - 1) {
                    // O RESULTADO ENTRA COMO TURNO DE FERRAMENTA, e o laço
                    // continua: o modelo redige na próxima chamada, com o
                    // texto exato no contexto em vez de 39.264 bytes de
                    // começo de livro.
                    ContentBlock chamada;
                    chamada.kind = ContentBlock::Kind::ToolUse;
                    chamada.tool_name = alvo.nome;
                    chamada.tool_input = json::parse(alvo.entrada_json);
                    chamada.tool_id = "host-" + std::to_string(turn);
                    if (observer.on_tool_start) observer.on_tool_start(turn, chamada);
                    context_.narracao_da_ferramenta =
                        "o host escolheu a ferramenta: " + alvo.motivo;

                    ToolResult outcome;
                    try {
                        outcome = dispatch(context_, chamada);
                    } catch (const std::exception& exc) {
                        outcome = ToolResult::error(
                            std::string("a ferramenta falhou: ") + exc.what());
                    }

                    std::vector<ContentBlock> resultados;
                    ContentBlock bloco = ContentBlock::make_tool_result(
                        chamada.tool_id, outcome.output, outcome.is_error);
                    bloco.eh_anexo = outcome.eh_anexo;
                    bloco.tool_blocks = std::move(outcome.extra_blocks);
                    resultados.push_back(std::move(bloco));
                    result.messages.push_back(Message::user(std::move(resultados)));
                    ++result.tool_calls;
                    continue;   // o modelo redige com o resultado no contexto
                }
            }
            result.completed = true;
            result.final_text = text;
            result.stop_reason = completion.stop_reason;
            result.retries = retries_;
            return result;
        }

        // Every tool_use block needs a result, or the next request is rejected
        // for leaving the call unanswered.
        const auto calls = completion.tool_calls();
        std::vector<ContentBlock> results;
        results.reserve(calls.size());

        for (const auto& call : calls) {
            ++result.tool_calls;
            // Cleared first: a run with no narrator must not inherit the
            // previous tool's sentence into the next audit record.
            if (narracao_atual) narracao_atual->clear();
            if (observer.on_tool_start) observer.on_tool_start(turn, call);
            // The observer may have filled it (`main` does, from the local
            // model). Copied into the context so `dispatch_safe` can write it
            // to the WORM alongside the mechanical call.
            context_.narracao_da_ferramenta =
                narracao_atual ? *narracao_atual : std::string();

            ToolResult outcome;
            if (config_.dry_run) {
                outcome = ToolResult::ok("(dry run) tool not executed");
            } else {
                try {
                    // Delegation is checked first: `delegate_to_*` is the one
                    // name the host owns rather than a server or a plugin.
                    const AgentSpec* delegated = nullptr;
                    for (const auto& agent : config_.agents) {
                        if ("delegate_to_" + agent.name == call.tool_name) {
                            delegated = &agent;
                        }
                    }
                    if (delegated != nullptr) {
                        const std::string task =
                            call.tool_input.contains("task") &&
                                    call.tool_input["task"].is_string()
                                ? call.tool_input["task"].get<std::string>()
                                : std::string();
                        const SubagentResult child =
                            run_subagent(*delegated, task, config_, context_);
                        // Only the summary crosses back. The child's
                        // conversation and its cost do not, which is the whole
                        // point of delegating.
                        if (child.completed) {
                            outcome = ToolResult::ok(child.text.empty()
                                                         ? "(the subagent finished with no text)"
                                                         : child.text);
                        } else {
                            // The raw stop reason is a code, not an
                            // explanation. The model has to decide what to do
                            // next, and "max_turns" tells it nothing.
                            std::string why = child.error;
                            if (why == "max_turns") {
                                why = "it hit its " +
                                      std::to_string(delegated->max_turns) +
                                      "-turn limit without finishing — the task was "
                                      "too large for one delegation, so split it or "
                                      "do it here";
                            } else if (why == "budget_exceeded") {
                                why = "it hit its budget limit";
                            }
                            outcome = ToolResult::error(
                                "subagent '" + delegated->name + "' did not finish: " + why);
                        }
                    } else if (call.tool_name.rfind("mcp__", 0) == 0) {
                        // An MCP tool is not a built-in: route it to the
                        // server that owns the prefix. A tool the server no
                        // longer offers still needs a result, or the turn
                        // cannot close.
                        outcome = ToolResult::error("no MCP server owns " + call.tool_name);
                        for (auto& server : mcp_servers_) {
                            const std::string prefix = "mcp__" + server->name() + "__";
                            if (call.tool_name.rfind(prefix, 0) == 0) {
                                outcome = server->call(call.tool_name, call.tool_input);
                                break;
                            }
                        }
                    } else {
                        // A plugin tool is not a built-in either. Plugins are
                        // checked BEFORE the built-ins, and the name is used
                        // as-is.
                        //
                        // THIS USED TO CLAIM that a shadowing plugin "is
                        // refused rather than resolved". No such check exists,
                        // and the claim was harmful in the way an unwritten
                        // guard always is: it told a reader the sandbox held.
                        //
                        // As written, a plugin named `Read` wins over the
                        // compiled tool and this path bypasses `permits`,
                        // the BeforeTool/AfterTool hooks and the WORM audit
                        // record that `dispatch_safe` applies — so
                        // `--disallowed Read`, a `deny_tools` entry and the
                        // audit trail all stop applying to it.
                        //
                        // The same is true of every `mcp__*` call above, which
                        // also goes straight to `server->call`. Fixing this
                        // means routing both through a permission check before
                        // dispatch; it is NOT fixed here, and saying so is the
                        // point of this comment.
                        bool handled = false;
                        for (auto& plugin : plugins_) {
                            for (const auto& spec : plugin.tools) {
                                if (spec.name != call.tool_name) continue;
                                const std::string answer =
                                    plugin.call(call.tool_name, call.tool_input.dump());
                                outcome = ToolResult::from_plugin_json(answer);
                                handled = true;
                                break;
                            }
                            if (handled) break;
                        }
                        if (!handled) {
                            outcome = dispatch_safe(context_, call);
                        }
                    }
                } catch (const std::exception& exception) {
                    // A tool that throws must still produce a result, or the
                    // turn cannot be closed.
                    outcome = ToolResult::error(std::string("tool threw: ") + exception.what());
                }
            }

            if (observer.on_tool_end) observer.on_tool_end(turn, call, outcome);

            // THE RECORD OF WHAT WAS WRITTEN, for the end-of-run summary.
            //
            // Here and not in `main`: `RunResult` belongs to this file, and a
            // caller that is not the CLI (`--output-format json`, a harness, a
            // test) needs the list too. Recorded on success only — a `Write`
            // that returned an error created no file, and announcing it would
            // make the summary lie about what is on disk.
            if (!outcome.is_error &&
                (call.tool_name == "Write" || call.tool_name == "Edit") &&
                call.tool_input.is_object() &&
                call.tool_input.contains("file_path") &&
                call.tool_input["file_path"].is_string()) {
                RunResult::WrittenFile written;
                written.path = call.tool_input["file_path"].get<std::string>();
                written.name = written.path;
                const std::size_t slash = written.path.find_last_of('/');
                if (slash != std::string::npos) {
                    written.directory = written.path.substr(0, slash);
                    written.name = written.path.substr(slash + 1);
                }
                written.created = call.tool_name == "Write";
                std::error_code ec;
                const auto size = std::filesystem::file_size(written.path, ec);
                written.bytes = ec ? 0 : static_cast<long long>(size);
                result.written_files.push_back(std::move(written));
            }

            // O QUE UM COMANDO DE SHELL CRIOU TAMBÉM ENTRA NA LISTA.
            //
            // MEDIDO 2026-11-18: o `.xlsx` que o visitante pediu foi gerado
            // por `python3` através do `Bash` — é o único jeito de usar
            // `openpyxl`. O evento para a página já existia; este resumo, não.
            // O resultado era um turno que entregava a planilha e terminava
            // dizendo `files: none written`.
            //
            // `ToolResult::changed_paths` é preenchido pelo `tool_bash` com a
            // varredura da árvore (funciona sem git). O caminho vem relativo
            // ao diretório de trabalho; o absoluto é montado aqui para o
            // resumo do terminal mostrar o mesmo que o `Write` mostra.
            if (!outcome.is_error && !outcome.changed_paths.empty()) {
                for (const auto& relativo : outcome.changed_paths) {
                    RunResult::WrittenFile written;
                    std::error_code ec;
                    written.path = relativo;
                    if (!relativo.empty() && relativo.front() != '/') {
                        written.path = (context_.working_dir.empty()
                                             ? std::filesystem::path(relativo)
                                             : std::filesystem::path(context_.working_dir) / relativo)
                                            .string();
                    }
                    written.name = relativo;
                    const std::size_t slash = relativo.find_last_of('/');
                    if (slash != std::string::npos) {
                        written.directory = relativo.substr(0, slash);
                        written.name = relativo.substr(slash + 1);
                    } else {
                        written.directory = ".";
                    }
                    const auto size = std::filesystem::file_size(written.path, ec);
                    written.bytes = ec ? 0 : static_cast<long long>(size);
                    written.created = true;
                    result.written_files.push_back(std::move(written));
                }
            }
            {
                ContentBlock block =
                    ContentBlock::make_tool_result(call.tool_id, outcome.output,
                                                   outcome.is_error);
                // THE ATTACHMENT MARK TRAVELS WITH IT. It is what makes the
                // compactor use the higher ceiling on the next turn instead of
                // re-cutting to 8 KB the attachment the dispatch left whole.
                block.eh_anexo = outcome.eh_anexo;
                // The media a tool returned travels with the result, not
                // inside its text.
                block.tool_blocks = std::move(outcome.extra_blocks);
                results.push_back(std::move(block));
            }
        }

        result.messages.push_back(Message::user(std::move(results)));
    }

    result.hit_turn_limit = true;
    result.stop_reason = "max_turns";
    result.retries = retries_;
    return result;
}

}  // namespace winnex
