// main.cpp — the `winnex` command.
//
// A thin shell around Client: it reads configuration from the environment and
// the command line, prints the conversation as it happens, and reports the
// cost at the end. All the behaviour lives in the library; this file decides
// nothing about how the agent works.

#include <chrono>
#include <fcntl.h>
#include <sys/stat.h>
#include <ctime>
#include <cstdio>
#include <unistd.h>
#include <fstream>
#include <sstream>
#include <vector>
#include <algorithm>
#include <filesystem>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "winnex/client.hpp"
#include "winnex/tui.hpp"
#include "winnex/session.hpp"
#include "winnex/foundation.hpp"
#include <memory>
#include "winnex/checkpoint.hpp"
#include "winnex/media.hpp"
#include "winnex/memory.hpp"
#include "winnex/memory_index.hpp"
#include "winnex/environment.hpp"
#include "winnex/stack.hpp"
#include "winnex/init.hpp"
#include "winnex/credentials.hpp"
#include "winnex/providers.hpp"
#include "winnex/prompts.hpp"
#include "winnex/license.hpp"
#include "winnex/fleet.hpp"
#include "winnex/stick.hpp"
#include "winnex/worm.hpp"
#include "winnex/anexo.hpp"
#include "winnex/anexos.hpp"
#include "winnex/anexos_cli.hpp"
#include "winnex/cli_options.hpp"
#include "winnex/local_model.hpp"

namespace {

// The help lives in `cli_options.cpp`, next to the parse, not here.
//
// MEASURED 2026-11-19: there were two descriptions of the same contract — this
// one, and the `if (arg == "--flag")` loop below. `--plan` existed in the parse
// and did not appear in this list; `--stream`/`--no-stream` appeared here and
// were not in the parse. Two copies of one truth produce a lie, and the lie
// does not announce itself.
//
// One now, in the same file that interprets the arguments.
void usage(const char* program) {
    winnex::print_usage(program);
}

std::string env_or(const char* name, const char* fallback) {
    const char* value = std::getenv(name);
    return (value && *value) ? std::string(value) : std::string(fallback);
}

// Trims a tool's output for display: the model sees it whole, the terminal
// shows a summary, because a 300-line file dump would bury the conversation.
std::string preview(const std::string& text, std::size_t limit = 400) {
    if (text.size() <= limit) return text;
    return text.substr(0, limit) + "\n  … (" + std::to_string(text.size() - limit) +
           " more bytes)";
}

}  // namespace

int main(int argc, char** argv) {
    // --- subcommands ------------------------------------------------------
    //
    // Cinco programas que compartilham o binario — key, license, provider,
    // fleet, stick — none of which is about running a task. They left here for
    // `cli_dispatch.cpp`; what remains is the call, because the list of words
    // does not need to exist in two places.
    //
    // Returns -1 when none applies, which is the common case.
    {
        const int sub = winnex::run_subcommand(argc, argv);
        if (sub >= 0) {
            return sub;
        }
    }

    // --- the boot ---------------------------------------------------------
    //
    // With `--init` this binary IS PID 1: the kernel starts the agent with no
    // systemd behind it. It left here for `app_boot.cpp`.
    //
    // It was the first block to leave, and by measurement: in the data-flow
    // matrix of `main()` it is the only one that shares no variable with any
    // other — either it does not apply (and returns -1), or it replaces the
    // process with `execl`. There is no state to draw.
    {
        const int boot = winnex::run_boot_if_init(argc, argv);
        if (boot >= 0) {
            return boot;
        }
    }


    // THE OPTIONS BECAME A TYPE, AND THE PARSE HAS ONE OWNER.
    //
    // There were 42 local variables and a 50-arm `if (arg == ...)` loop in
    // here. See `cli_options.hpp` for why: the compiler could only help once
    // the request had a shape.
    winnex::Options options;
    {
        const int parse = winnex::parse_arguments(argc, argv, &options);
        if (parse >= 0) {
            return parse;
        }
    }
    // AS ROTAS DE DIAGNOSTICO, ANTES DE QUALQUER TRABALHO.
    //
    // `--listar-anexos`, `--resumo-anexos`, `--medir-atribuicao` e `--escada`
    // são chamadas pelo `gateway.py` a cada turno do demo. Nenhuma toca o
    // modelo: leem o registro da sessão e devolvem JSON. Rodam aqui, antes do
    // laço, para não pagarem boot de agente nem uma volta de contexto.
    //
    // Devolve -1 quando nenhuma se aplica — o caso comum.
    {
        const int diagnostico = winnex::run_anexos_diagnostics(options);
        if (diagnostico >= 0) {
            return diagnostico;
        }
    }

    const std::string& prompt = options.prompt;
    const std::string& session_id = options.session_id;
    const std::vector<std::string>& image_paths = options.image_paths;
    const std::vector<std::string>& pdf_paths = options.pdf_paths;
    const bool dry_run = options.dry_run;
    const bool resume = options.resume;
    const bool verbose = options.verbose;
    const double budget = options.budget;
    const std::string& model_override = options.model_override;
    const std::string& protocol_override = options.protocol_override;
    const std::string& system_prompt = options.system_prompt;
    const std::string& append_prompt = options.append_prompt;
    // A FLAG VENCE O AMBIENTE, e o ambiente existe para que um serviço escolha
    // o conjunto sem mudar a linha de comando de quem o lança. Mesma ordem de
    // precedência das outras opções desta árvore.
    const std::string prompt_set_name = [&] {
        if (!options.prompt_set.empty()) return options.prompt_set;
        const char* do_ambiente = std::getenv("WNNEX_PROMPT_SET");
        return std::string(do_ambiente != nullptr ? do_ambiente : "");
    }();
    const std::string& settings_file = options.settings_file;
    std::string allowed = options.allowed;
    const std::string& denied = options.denied;
    const std::vector<std::string>& mcp_configs = options.mcp_configs;
    const std::vector<std::string>& plugin_dirs = options.plugin_dirs;
    const std::string& agents_source = options.agents_source;
    const std::string& checkpoint_dir = options.checkpoint_dir;
    const int undo_turns = options.undo_turns;
    const std::vector<std::string>& extra_dirs = options.extra_dirs;
    // `permission_mode` and `plan_mode` are NOT only command-line options: the
    // directory's foundation changes the default after the parse, and
    // `--permission-mode plan` turns `plan_mode` on further down. So they are
    // mutable copies rather than references into `Options` — the request is
    // not the final state, and that distinction is why `Options` exists.
    std::string permission_mode = options.permission_mode;
    bool plan_mode = options.plan_mode;
    const std::string& image_override = options.image_override;
    const std::string& environment_up_name = options.environment_up_name;
    const std::string& environment_down_name = options.environment_down_name;
    const std::string& environment_project = options.environment_project;
    const std::string& environment_endpoint = options.environment_endpoint;
    const std::string& stack_up_file = options.stack_up_file;
    const std::string& stack_down_name = options.stack_down_name;
    const std::string& stack_status_name = options.stack_status_name;
    const int max_turns = options.max_turns;
    const double temperature = options.temperature;
    // `stream` on by default: a silent answer reads as a hang.
    bool stream = options.output != winnex::Options::Output::Json;
    // Mutable session state: it does not come from the command line.
    std::string container_to_stop;
    double total_cost = 0.0;
    int total_turns = 0;

    // No prompt means "start a conversation" when there is a terminal. With
    // no terminal there is nothing to do, and saying so beats waiting on a
    // --undo and --rewind are commands about a previous run, not a task: they
    // take no prompt, so neither the "no task" check nor the API-key check
    // applies to them. Getting this order wrong printed the help text instead
    // of restoring the files.
    const bool restoring = (undo_turns > 0);

    // stdin that will never arrive.
    const bool interactive_mode =
        prompt.empty() && ::isatty(STDIN_FILENO) && ::isatty(STDOUT_FILENO);
    // Service layer commands. Handled before anything else for the same reason
    // the environment commands are: they are about the box, not a task in it.
    if (!stack_up_file.empty() || !stack_down_name.empty() || !stack_status_name.empty()) {
        const winnex::SourceGuard guard = winnex::SourceGuard::for_boot();

        if (!stack_status_name.empty()) {
            std::printf("%s\n", winnex::stack_status(stack_status_name).c_str());
            return 0;
        }
        if (!stack_down_name.empty()) {
            std::string error;
            if (!winnex::stack_down(stack_down_name, &error)) {
                std::fprintf(stderr, "error: %s\n", error.c_str());
                return 1;
            }
            std::printf("stack %s removed\n", stack_down_name.c_str());
            return 0;
        }

        winnex::StackSpec spec;
        std::string error;
        if (!winnex::StackSpec::from_file(stack_up_file, &spec, &error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 2;
        }
        std::vector<std::string> created;
        std::vector<std::string> errors;
        const bool ok = winnex::stack_up(spec, guard, &created, &errors);
        for (const auto& name : created) std::printf("  created: %s\n", name.c_str());
        for (const auto& message : errors) std::fprintf(stderr, "  failed: %s\n", message.c_str());
        std::printf("stack %s: %zu created, %zu error(s)\n", spec.environment.c_str(),
                    created.size(), errors.size());
        return ok ? 0 : 1;
    }

    // Environment commands run and exit: they are about the box, not a task in
    // it. Handled before the model, the credentials or the session, because
    // none of those are needed to create or remove a network.
    if (!environment_up_name.empty() || !environment_down_name.empty()) {
        winnex::EnvironmentSpec spec;
        if (!environment_up_name.empty()) spec.name = environment_up_name;
        else spec.name = environment_down_name;
        spec.project_dir = environment_project.empty() ? "." : environment_project;
        spec.endpoint_url = environment_endpoint;

        winnex::EnvironmentState state;
        std::string environment_error;

        if (!environment_down_name.empty()) {
            if (!winnex::environment_state_load(spec, &state, &environment_error)) {
                std::fprintf(stderr, "warning: %s; falling back to the derived names\n",
                             environment_error.c_str());
                state.name = spec.name;
                state.network = spec.name + "-net";
                state.agent_container = spec.name + "-agent";
                state.endpoint_container = spec.name + "-endpoint";
            }
            const bool ok = winnex::environment_down(state, &environment_error);
            if (!ok) {
                std::fprintf(stderr, "error: could not remove everything: %s\n",
                             environment_error.c_str());
                return 1;
            }
            std::printf("environment %s removed\n", state.name.c_str());
            return 0;
        }

        if (!winnex::environment_up(spec, &state, &environment_error)) {
            std::fprintf(stderr, "error: %s\n", environment_error.c_str());
            return 2;
        }
        std::printf("environment %s up\n  network : %s\n  agent   : %s\n  enter   : docker exec -it %s /bin/sh\n",
                    state.name.c_str(), state.network.c_str(), state.agent_container.c_str(),
                    state.agent_container.c_str());
        return 0;
    }


    if (prompt.empty() && !interactive_mode && !restoring) { usage(argv[0]); return 2; }

    // Both names are accepted. The other conditions in the experiment read
    // DEEPSEEK_API_KEY, and using a different variable here would make the
    // comparison depend on how the caller sets the key rather than on what
    // the agent does.
    // Precedence: environment, then the credential file, then the default.
    // The environment wins because a script that sets it means it, and a stale
    // file must not override a deliberate export.
    winnex::Credentials stored;
    {
        std::string credential_error;
        if (!winnex::credentials_load(winnex::credentials_path(), &stored, &credential_error)) {
            std::fprintf(stderr, "warning: %s\n", credential_error.c_str());
        }
    }

    std::string api_key = env_or("WNNEX_API_KEY", "");
    if (api_key.empty()) api_key = env_or("DEEPSEEK_API_KEY", "");
    if (api_key.empty()) api_key = stored.api_key;

    // A TERCEIRA FONTE DE CREDENCIAL FOI REMOVIDA JUNTO COM O MÓDULO.
    //
    // Ela lia a configuração do claude-code-router. O `ccr.cpp` e o `ccr.hpp`
    // foram apagados em 2026-11-16 e a remoção parou no meio: a lista de fontes
    // do CMake continuou citando o arquivo (e quebrava o build do zero) e este
    // bloco continuava chamando `ccr_load`, que não existe mais — o que só
    // aparecia quando o cache do build era regenerado.
    //
    // `main.cpp:1350` já documenta a decisão que substituiu esta: "THE
    // CREDENTIAL COMES FROM OUR OWN CONFIG, AND NOWHERE ELSE." Um segundo
    // caminho para a mesma chave era uma segunda resposta para "onde está a
    // chave", e a segunda sempre diverge da primeira.
    // --undo and --rewind restore files from a local store and make no call to
    // a provider, so requiring a key would refuse an operation that does not
    // need one.
    if (api_key.empty() && !restoring) {
        std::fprintf(stderr,
                     "error: no API key. Set one once with:\n"
                     "    winnex-code key <api-key>\n"
                     "or export WNNEX_API_KEY for this shell only.\n");
        return 2;
    }

    winnex::ClientConfig config;
    config.api_key = api_key;

    // O MODELO LOCAL, LIGADO A PARTIR DO AMBIENTE.
    //
    // MEDIDO 2026-11-19: `config.local_model` era lido em `client.cpp` (112,
    // 133) e preenchido em lugar NENHUM. `WNNEX_LOCAL_MODEL_URL` estava no
    // ambiente desde sempre e nunca chegava ao motor -- o caminho local
    // existia, compilava, e nao era alcancado.
    //
    // Agora a URL vem do ambiente, e vazia desliga o caminho (que e' como os
    // testes de comparacao o desejam). O servidor e' o `sg-core`, que fala o
    // mesmo formato OpenAI do `openai_wire.cpp`.
    if (const char* local_url = std::getenv("WNNEX_LOCAL_MODEL_URL");
        local_url != nullptr && *local_url != '\0') {
        config.local_model.base_url = local_url;
        if (const char* local_name = std::getenv("WNNEX_LOCAL_MODEL_NAME");
            local_name != nullptr && *local_name != '\0') {
            config.local_model.model = local_name;
        }
        if (const char* local_timeout = std::getenv("WNNEX_LOCAL_MODEL_TIMEOUT");
            local_timeout != nullptr && *local_timeout != '\0') {
            const int segundos = std::atoi(local_timeout);
            if (segundos > 0) config.local_model.timeout_seconds = segundos;
        }
    }

    // --settings is applied before the flags that override it, so a flag on
    // the command line always beats the file. A settings file that cannot be
    // read is an error: starting with the defaults would silently ignore
    // everything the user configured.
    if (!settings_file.empty()) {
        std::ifstream input(settings_file);
        if (!input) {
            std::fprintf(stderr, "error: cannot read %s\n", settings_file.c_str());
            return 2;
        }
        try {
            const auto settings = winnex::json::parse(input);
            if (settings.contains("model")) config.model = settings["model"].get<std::string>();
            if (settings.contains("system_prompt")) config.system_prompt = settings["system_prompt"].get<std::string>();
            if (settings.contains("max_turns")) config.max_turns = settings["max_turns"].get<int>();
            if (settings.contains("max_budget_usd")) config.max_budget_usd = settings["max_budget_usd"].get<double>();
            if (settings.contains("stream")) config.stream = settings["stream"].get<bool>();
        } catch (const std::exception& exception) {
            std::fprintf(stderr, "error: %s: %s\n", settings_file.c_str(), exception.what());
            return 2;
        }
    }
    // Same precedence as the key. The default is a protocol endpoint, not a
    // vendor: `winnex-code key --endpoint` points it anywhere.
    const std::string stored_url =
        stored.base_url.empty() ? std::string(winnex::default_base_url()) : stored.base_url;
    const std::string stored_model =
        stored.model.empty() ? std::string(winnex::default_model()) : stored.model;

    config.base_url = env_or("WNNEX_BASE_URL", stored_url.c_str());
    config.model = env_or("WNNEX_MODEL", stored_model.c_str());
    if (!model_override.empty()) config.model = model_override;
    config.max_turns = std::atoi(env_or("WNNEX_MAX_TURNS", "40").c_str());
    if (max_turns > 0) config.max_turns = max_turns;
    config.dry_run = dry_run;
    config.verbose_retry = verbose;
    config.max_budget_usd = budget;
    config.stream = stream;
    config.mcp_configs = mcp_configs;
    config.plugin_dirs = plugin_dirs;

    // The prices the session is billed at come from the provider it is actually
    // talking to, not from a literal at each call site.
    //
    // MEASURED MISTAKE, corrected: both cost call sites passed DeepSeek's rates
    // (0,28 / 0,42 / 0,028) unconditionally, so a session pointed at any other
    // provider reported its cost — and enforced its budget — at DeepSeek's
    // prices. `max_budget_usd` is checked against that number, so the wrong
    // rate also let a session overspend its own limit.
    // ── O PROVEDOR ACEITA O BLOCO `document`? ────────────────────────────
    //
    // MEDIDO 2026-11-24, no demo público: um PDF de 10,4 MB virava um corpo de
    // 13,89 MB no `sg-core`, que o recusou (`corpo recusado: 14568709 >
    // 524288 bytes`) e o visitante recebeu uma resposta de 1,5 s sem nada.
    //
    // A causa: `--pdf` mandava o PDF INTEIRO em base64 COMO BLOCO `document`
    // **e** o texto extraído como bloco `text`. O próprio código já dizia,
    // três parágrafos abaixo, que "o `sg-core` não lê o bloco `document` — o
    // parser o descarta". Ou seja: 13,87 MB de base64 atravessavam a rede para
    // serem jogados fora, e estouravam o teto de entrada que este censo criou
    // (§16) no caminho.
    //
    // O campo `aceita_documento` já existia no `providers.json` desde sempre e
    // NÃO era consultado por este caminho — só por `tools.cpp`. Aqui ele passa
    // a decidir: provedor que não lê o bloco não o recebe.
    bool provedor_aceita_documento = true;
    {
        std::vector<winnex::Provider> known;
        std::string default_provider;
        std::string list_error;
        // ── (a flag acima mora FORA deste bloco: o `--pdf` a lê) ─────────
        //
        // MEDIDO 2026-11-24, no demo público: um PDF de 10,4 MB virava um
        // corpo de 13,89 MB no `sg-core`, que o recusou
        // (`corpo recusado: 14568709 > 524288 bytes`) e o visitante recebeu
        // uma resposta de 1,5 s sem nada.
        //
        // A causa: `--pdf` mandava o PDF INTEIRO em base64 COMO BLOCO
        // `document` **e** o texto extraído como bloco `text`. O próprio
        // código já dizia, três parágrafos abaixo, que "o `sg-core` não lê o
        // bloco `document` — o parser o descarta". Ou seja: 13,87 MB de
        // base64 atravessavam a rede para serem jogados fora, e estouravam o
        // teto de entrada que este censo criou (§16) no caminho.
        //
        if (winnex::providers_load(winnex::providers_path(), &known, &default_provider,
                                   &list_error)) {
            const winnex::Provider* chosen = winnex::provider_for_endpoint(known, config.base_url);
            if (chosen != nullptr) {
                provedor_aceita_documento = chosen->aceita_documento;
                config.aceita_tools = chosen->aceita_tools;
            }
            if (chosen != nullptr && chosen->price_known) {
                // Price is a property of the MODEL, so the model this session
                // will actually request decides the rates. The provider's own
                // block is the fallback for a model the file does not name.
                //
                // MEASURED MISTAKE, corrected: this used one rate for the whole
                // provider. On the published tables Opus 5.5 is 2x Sonnet 5.5
                // and deepseek-v4-pro is 4,4x deepseek-flash — so a session on
                // the expensive model reported the cheap one's price, with the
                // same confidence as a correct report, and `max_budget_usd`
                // enforced against it.
                const winnex::ModelPrice price = chosen->price_for(config.model);
                config.price_input_per_million = price.input;
                config.price_output_per_million = price.output;
                config.price_cache_read_per_million = price.cache_read;
                config.price_cache_write_per_million = price.cache_write;
                if (!config.model.empty() &&
                    chosen->model_prices.find(config.model) == chosen->model_prices.end()) {
                    // The model was not named in the file: the fallback was
                    // used. Say so, because a plausible number that belongs to
                    // a different model is the failure this whole path exists
                    // to avoid.
                    std::fprintf(stderr,
                                 "  note: no price for model \"%s\" under \"%s\"; using the "
                                 "provider's default rates. Add a \"model_pricing\" entry.\n",
                                 config.model.c_str(), chosen->id.c_str());
                }
            } else if (chosen != nullptr) {
                // Named but unpriced: say so once. A confident US$ 0,0000 at
                // the end of a session is worse than a note at the start,
                // because it is believed.
                std::fprintf(stderr,
                             "  note: providers.json has no \"pricing\" for \"%s\"; the cost "
                             "reported will be zero. Add it under that entry.\n",
                             chosen->id.c_str());
            }

            // Which wire to speak. A provider that offers the OpenAI format is
            // used in it, because that is where the prompt cache lives: measured
            // on this stack, the same request cost 10,6x more on the Anthropic
            // shape with zero cache than on /chat/completions with 97% cached.
            //
            // Until now that meant launching through a Python translator held
            // open for the session. The engine speaks the format itself, so the
            // cache survives running the binary directly.
            if (chosen != nullptr && chosen->protocol == "openai" &&
                !chosen->router_base_url.empty()) {
                config.protocol = "openai";
                config.base_url = chosen->router_base_url;
                std::fprintf(stderr,
                             "  wire: openai (/chat/completions) for \"%s\" — prompt cache "
                             "is kept in-process, no translator needed\n",
                             chosen->id.c_str());
            }
        }
    }

    // An explicit --protocol wins over the inference above, for an endpoint the
    // list does not name (a local gateway, a test server) and for the case where
    // the inference guessed wrong.
    if (!protocol_override.empty()) {
        if (protocol_override != "anthropic" && protocol_override != "openai") {
            std::fprintf(stderr,
                         "error: --protocol takes \"anthropic\" or \"openai\", not \"%s\"\n",
                         protocol_override.c_str());
            return 2;
        }
        config.protocol = protocol_override;
    }
    if (!agents_source.empty()) {
        std::vector<std::string> agent_errors;
        config.agents = winnex::parse_agents(agents_source, &agent_errors);
        for (const auto& error : agent_errors) {
            std::fprintf(stderr, "warning: agents: %s\n", error.c_str());
        }
    }
    config.temperature = temperature;
    // A session that overflows the window is trimmed here rather than failing
    // at the provider, where the error does not say why.
    //
    // The value comes from ContextPolicy and is NOT overridden here.
    // MEASURED MISTAKE, corrected: this line used to set 400,000 characters
    // (100k tokens), which is above the provider's ~64k-token window. The
    // compactor therefore ran only after the provider had already refused the
    // request — the one place it is useless. The header documents this; a
    // copy of the wrong value here silently undid it.
    // O CORPO DO PROMPT NÃO MORA MAIS AQUI (2026-12-11).
    //
    // Era uma constante de 1.808 caracteres compilada no binário. Agora é um
    // CONJUNTO NOMEADO em `prompts.json`, e quem opera escolhe qual usar com
    // `--prompt-set <nome>` ou `WNNEX_PROMPT_SET`. Ver
    // `include/winnex/prompts.hpp`: o corpo do prompt é decisão de produto,
    // não do binário, e mudá-lo não pode exigir recompilar.
    //
    // O `--system-prompt` continua sendo a substituição total e
    // `--append-system-prompt` continua somando. O que muda é o padrão: deixou
    // de ser constante e passou a ser um conjunto escolhido.
    //
    // Sem o arquivo, o corpo embutido continua valendo — e o motivo vai para
    // o stderr. Um binário que perde o arquivo não pode ficar mudo, e um
    // operador que acha que está com o conjunto dele e está com o embutido é
    // o defeito que esta troca existe para evitar.
    std::string corpo_do_prompt;
    std::string origem_do_prompt;
    {
        std::map<std::string, winnex::PromptSet> conjuntos;
        std::string padrao_do_arquivo;
        std::string erro_prompts;
        winnex::PromptSet escolhido;
        const std::string caminho = winnex::prompts_path();
        if (winnex::prompts_load(caminho, &conjuntos, &padrao_do_arquivo, &erro_prompts)) {
            std::string erro_pick;
            if (winnex::prompts_pick(conjuntos, padrao_do_arquivo, prompt_set_name,
                                     &escolhido, &erro_pick)) {
                corpo_do_prompt = escolhido.corpo();
                origem_do_prompt = "prompts.json: conjunto \"" + escolhido.nome + "\"";
            } else {
                // PEDIDO E NÃO ENCONTRADO É ERRO, NÃO QUEDA PARA O PADRÃO.
                // Uma queda silenciosa faria a pessoa achar que escolheu um
                // corpo e estar rodando outro.
                std::fprintf(stderr, "error: %s\n", erro_pick.c_str());
                return 2;
            }
        } else {
            escolhido = winnex::prompts_embutido();
            corpo_do_prompt = escolhido.corpo();
            origem_do_prompt = std::string("embutido (") + erro_prompts + ")";
            if (!prompt_set_name.empty()) {
                std::fprintf(stderr, "warning: --prompt-set %s ignored: %s\n",
                             prompt_set_name.c_str(), erro_prompts.c_str());
            }
        }
        if (std::getenv("WNNEX_PROMPT_SOURCE") != nullptr) {
            std::fprintf(stderr, "  [diag] corpo do prompt: %s\n", origem_do_prompt.c_str());
        }
    }

    if (config.system_prompt.empty()) config.system_prompt = corpo_do_prompt;
    if (!system_prompt.empty()) config.system_prompt = system_prompt;
    if (!append_prompt.empty()) config.system_prompt += "\n" + append_prompt;

    // The project's own rules, replacing what a CLAUDE.md used to carry.
    //
    // Read before the environment block so a project can describe itself in
    // its own words first, and the machine facts follow.
    // A fleet-wide run may override the mode without editing a file on every
    // instance. It is read here, before the foundation, and it only ever
    // NARROWS freedom: "plan" and "device" are accepted, "container" is
    // accepted, and anything else is refused rather than guessed — a controller
    // that could silently widen what a machine allows would be a controller
    // that can turn a sandbox into a shell.
    const char* forced_mode = std::getenv("WNNEX_FORCE_MODE");
    const std::string force_mode = forced_mode && *forced_mode ? forced_mode : "";

    // The entitlement, checked before any work. A build with a public key
    // compiled in was sold; a source build has none and is always entitled, so
    // this is a no-op for the developer and the tests.
    //
    // Checked here rather than inside the client because a licence failure is
    // not a task failure: nothing should reach the network first.
    {
        winnex::License licence;
        const auto status = winnex::license_check(&licence);
        if (status != winnex::LicenseStatus::Valid) {
            std::fprintf(stderr, "\n%s\n", winnex::license_message(status, licence).c_str());
            return 2;
        }
    }

    // The project's foundation, created on first use.
    //
    // This is the file that decides whether the agent dirties this machine. A
    // directory that has not said anything gets one written for it, with mode
    // container: the default has to be the safe one, because the user who does
    // nothing should not be the one who gets a full disk and a modified /usr.
    //
    // Not created for a command that only reads the session state (--undo,
    // --rewind): those touch nothing on disk, and writing a config file while
    // restoring files would be a surprise.
    winnex::Foundation foundation;
    {
        std::error_code ec;
        const auto cwd = std::filesystem::current_path(ec);
        const std::string project_dir = ec ? "." : cwd.string();

        if (!restoring) {
            std::string created;
            std::string create_error;
            if (winnex::write_default_foundation(project_dir, /*force=*/false, &created,
                                                 &create_error)) {
                std::fprintf(stderr,
                             "  created %s (mode: container — this directory will not "
                             "dirty the machine; edit it to use device or remote)\n",
                             created.c_str());
            }
        }

        std::vector<std::string> foundation_errors;
        if (!winnex::load_foundation(project_dir, &foundation, &foundation_errors)) {
            // A foundation that fails to parse is fatal, not a warning: the
            // project stated rules and they are not in effect. Continuing
            // would run unguarded while looking guarded.
            for (const auto& error : foundation_errors) {
                std::fprintf(stderr, "error: foundation: %s\n", error.c_str());
            }
            return 2;
        }
        for (const auto& error : foundation_errors) {
            std::fprintf(stderr, "warning: foundation: %s\n", error.c_str());
        }
        config.system_prompt += winnex::foundation_prompt(foundation);

        // The override wins over the file, because the controller that sent it
        // knows which instance this is. It is validated: an unknown value is an
        // error, not a fallback, because the fallback would be "do whatever the
        // file says" and the operator would not know the override was ignored.
        if (!force_mode.empty()) {
            // `environment` E UM MODO, E NAO ERA.
            //
            // Medido 2026-11-19: a camada existia (`environment.cpp`) com rede
            // isolada, arquivo de estado e reconciliacao -- tudo provado por
            // `tests/test_environment.cpp` contra Docker de verdade. O que
            // faltava era o motor poder PEDI-LA: um controlador que mandasse
            // `WNNEX_FORCE_MODE=environment` recebia "is not a mode" e o
            // sistema caia no modo do arquivo, sem dizer que a ordem foi
            // ignorada.
            //
            // POR QUE ESTE MODO E O DO MEIO. O modo `container` usa
            // `--network host`, que entrega a rede inteira da maquina para
            // alcancar UM endpoint. O ambiente entrega so a rede isolada e o
            // host nomeado por `--add-host`. E essa diferenca que permite um
            // container criar outro: o neto alcanca o pai pelo nome e nao tem
            // rota para fora.
            if (force_mode != "device" && force_mode != "container" &&
                force_mode != "remote" && force_mode != "plan" &&
                force_mode != "environment") {
                std::fprintf(stderr,
                             "error: WNNEX_FORCE_MODE=\"%s\" is not a mode. "
                             "Accepted: device, environment, container, remote, plan\n",
                             force_mode.c_str());
                return 2;
            }
            if (foundation.mode != force_mode) {
                std::fprintf(stderr, "  mode overridden by the controller: %s -> %s\n",
                             foundation.mode.c_str(), force_mode.c_str());
                foundation.mode = force_mode;
            }
        }
    }


    winnex::ToolContext context;
    context.working_dir = ".";
    context.command_timeout_seconds = 120;
    // --allowed and --disallowed take a comma-separated list. Empty allowed
    // means every offered tool may run, which is the historical behaviour.
    auto split = [](const std::string& list, std::vector<std::string>& out) {
        std::string current;
        for (char c : list) {
            if (c == ',') { if (!current.empty()) out.push_back(current); current.clear(); }
            else if (c != ' ') current += c;
        }
        if (!current.empty()) out.push_back(current);
    };
    split(allowed, context.allowed_tools);
    split(denied, context.denied_tools);

    // The project's rules win over the session's. A script that passes
    // `--allowed Bash` must not override a repository that forbids it: the
    // repository is the thing that has to stay true whoever runs it.
    for (const auto& tool : foundation.deny_tools) {
        bool already = false;
        for (const auto& present : context.denied_tools) {
            if (present == tool) already = true;
        }
        if (!already) context.denied_tools.push_back(tool);
    }
    context.deny_commands = foundation.deny_commands;

    // The audit log. Append-only and hash-chained, so "what did it do" survives
    // the container being thrown away — which is the whole difficulty of a
    // disposable environment. The base lives next to the session state, not
    // inside the working directory: an audit the agent can delete is not one.
    //
    // ── A BASE VEM DA MESMA FUNÇÃO QUE O GATEWAY USA (2026-12-01) ───────
    //
    // Esta linha derivava o diretório de `default_session_dir()`, que devolve
    // `~/.winnex-agent/sessions` SEM olhar `$WNNEX_SESSION_DIR`. O gateway
    // manda `WNNEX_SESSION_DIR=<sessao da conversa>` e depois procura a trilha
    // em `<sessao>/worm/AAAA/MM/DD/records.jsonl` (`gateway.py:_trilha_do_dia`).
    //
    // Resultado medido: o motor gravava em `~/.winnex-agent/worm/`, o gateway
    // procurava em `<sessao>/worm/`, e os dois nunca se encontravam —
    // `trilha_legivel: False` em 100% dos turnos de 01/12, com a trilha
    // existindo no disco, em outro lugar.
    //
    // É a mesma classe do §34: duas implementações de "onde fica a sessão"
    // divergem no primeiro caso em que a variável importa. Aqui passa a haver
    // uma: `diretorio_da_sessao()`, a função que o gateway e a CLI já usam.
    const std::filesystem::path sessao_dir = winnex::diretorio_da_sessao();
    const std::string audit_base = (sessao_dir / "worm").string();
    static winnex::Worm audit(audit_base);
    context.audit = &audit;

    // O CAMINHO DO REGISTRO DE ANEXOS VAI PARA O CONTEXTO DAS FERRAMENTAS.
    //
    // Sem isto o `Read` de um anexo volta ao extrator, que ja' rodou quando o
    // arquivo foi recebido — e paga a `pdftotext` de novo a cada leitura. O
    // `Read` procura o texto neste registro antes de extrair (ver `tool_read`).
    //
    // O registro em si e' aberto mais abaixo, junto dos `--pdf`; aqui so' o
    // caminho, que e' a mesma funcao que as duas pontas usam.
    context.caminho_registro_anexos = winnex::registro_de_anexos_da_sessao();

    // The memory ladder goes into the system prompt, widest scope first, so the
    // model reads the user's rules before the project's notes and the project's
    // notes before this session's. Only what the task recalls is included:
    // dumping every tier would spend the context the agent needs to work.
    const winnex::MemoryScope memory_scope = winnex::memory_scope_from_environment();
    const winnex::MemoryPaths memory = winnex::memory_paths_for(
        context.working_dir,
        session_id.empty() ? winnex::default_session_dir() : winnex::default_session_dir(),
        memory_scope);

    // The channel the agent writes through, and the flag that decides whether
    // it may. Created here so the loop, the tool and the injected block all
    // resolve "memory" to the same directory and the same owner.
    //
    // Read-only and plan sessions inject but do not record: an agent told not
    // to change the corpus must not change the memory either. That is decided
    // by the permission mode, not by asking the model.
    //
    // An EMPTY mode means "no restriction asked for" — the default session —
    // so it is writable. Only the two modes that explicitly restrict are not.
    const bool memory_writable =
        permission_mode != "read-only" && permission_mode != "plan";
    context.memory = std::make_shared<winnex::MemoryRecall>(memory, memory_scope);
    context.memory_writable = memory_writable;
    // The audit trail records who a call belongs to, keyed on the same scope the
    // memory uses — one value, so the two cannot disagree.
    context.actor = memory_scope.owner;

    if (!prompt.empty()) {
        // Both signals, summed, with the spectral vectors cached beside the
        // widest tier.
        //
        // WHY NOT `recall()`: measured, the lexical rule answers 3 of 8 typical
        // questions and returns NOTHING for the other 5 — a question sharing no
        // word with any note gets an empty memory block, not a poor one. Adding
        // the spectral signal, which costs 166 us per note once and nothing
        // after, takes the same set to 6 of 8. Neither signal is a fallback for
        // the other: both always run.
        const auto relevant = context.memory->relevant(prompt, 8);
        const std::string memory_block = winnex::render_memory(relevant);

        // The resolution of the ranking, reported when asked for.
        //
        // This is the metric `winnex-ai-normalize` calls
        // `embedding.resolution`: the spread between the best match and the
        // rest. It is worth a flag because a gap that falls while the corpus
        // stays the same is the signature of something degrading between the
        // text and the vector — the case where the answer still looks right
        // and the ordering has quietly stopped meaning anything.
        if (verbose && !relevant.empty()) {
            const std::string cache_path =
                context.memory->paths().source.empty()
                    ? std::string()
                    : context.memory->paths().source + ".vec";
            const auto index = winnex::memory_index_for(winnex::read_all(context.memory->paths()),
                                                        cache_path);
            const auto resolution = winnex::resolution_of(index, prompt);
            std::fprintf(stderr,
                         "  memory: %zu note(s), %zu scored, gap %.3f "
                         "(%zu distinct), %zu rejected\n",
                         relevant.size(), resolution.entries_scored, resolution.gap,
                         resolution.distinct_scores, index.rejected);
        }
        if (!memory_block.empty()) config.system_prompt += "\n\n" + memory_block;
    }

    // The project's own plugins, resolved against the working directory. This
    // is how a project ships tools of its own — the container runner here —
    // without every caller having to pass --plugin-dir.
    for (const auto& relative : foundation.plugin_dirs) {
        std::error_code ec;
        std::filesystem::path path(relative);
        if (!path.is_absolute()) path = std::filesystem::path(context.working_dir) / path;
        if (std::filesystem::is_directory(path, ec)) {
            config.plugin_dirs.push_back(path.string());
        } else {
            std::fprintf(stderr, "warning: foundation plugin_dirs: %s is not a directory\n",
                         path.string().c_str());
        }
    }

    // The project's declared mode changes the DEFAULT, never overrides an
    // explicit --permission-mode: a caller who typed the flag meant it.
    if (permission_mode.empty() && !foundation.mode.empty() && foundation.mode != "host") {
        if (foundation.mode == "plan") {
            permission_mode = "plan";
            std::fprintf(stderr, "  mode: plan (from winnex_foundation.json)\n");
        } else if (foundation.mode == "remote") {
            // The work happens on another machine. Nothing to start locally:
            // the shell goes through ssh, and the project directory is the one
            // the foundation names there.
            context.remote_host = foundation.remote_host;
            context.remote_dir = foundation.remote_dir;
            context.remote_ssh_args = foundation.remote_ssh_args;
            std::fprintf(stderr,
                         "  mode: remote — commands run on %s%s%s\n",
                         foundation.remote_host.c_str(),
                         foundation.remote_dir.empty() ? "" : " in ",
                         foundation.remote_dir.c_str());
        } else if (foundation.mode == "device") {
            std::fprintf(stderr,
                         "  mode: device — the agent works on this machine, under "
                         "bubblewrap and the allowed root\n");
        } else if (foundation.mode == "environment") {
            // O MODO DO MEIO: O AMBIENTE CRIA O CONTAINER, NAO O MOTOR.
            //
            // A diferenca para o modo `container` nao e de forma, e de rede:
            // `container_start` usa `--network host`, o que entrega a rede
            // inteira da maquina para alcancar um endpoint. `environment_up`
            // cria uma rede `--internal` sem gateway e poe o host atras de um
            // nome (`--add-host host.docker.internal:host-gateway`).
            //
            // E ESSA DIFERENCA QUE PERMITE ANINHAR. Um container em
            // `--network host` dentro de outro herda a rede do Docker interno,
            // e o endpoint some; um container numa rede interna alcanca o pai
            // pelo nome e nao tem rota para fora. Recursao com isolamento e o
            // que este modo existe para dar.
            //
            // SE O AMBIENTE NAO SOBE, A SESSAO RECUSA -- mesma regra do modo
            // container, e pela mesma razao: rodar no host depois de ter
            // pedido um ambiente e a maquina errada com a linha de log certa.
            winnex::EnvironmentSpec ambiente;
            // O nome deriva do usuario quando o controlador nao da um: duas
            // contas na mesma maquina nao podem compartilhar ambiente, ou o
            // isolamento e so o nome.
            const char* dono = std::getenv("WNNEX_ACTOR");
            ambiente.name = (dono && *dono) ? std::string("winnex-env-") + dono
                                            : std::string("winnex-env");
            ambiente.project_dir = context.working_dir;
            if (!image_override.empty()) ambiente.image = image_override;

            winnex::EnvironmentState estado;
            std::string ambiente_erro;
            if (!winnex::environment_up(ambiente, &estado, &ambiente_erro)) {
                std::fprintf(stderr,
                             "error: the foundation asks for environment mode, and it "
                             "could not come up.\n%s\n"
                             "Running on the host instead would not be the isolated "
                             "environment you asked for.\n",
                             ambiente_erro.c_str());
                return 2;
            }
            // O shell passa a rodar no container do ambiente, e nao num criado
            // pelo motor: e o mesmo `container_name` que o modo `container`
            // preenche, entao o resto do motor nao precisa saber a diferenca.
            context.container_name = estado.agent_container;
            container_to_stop = "";
            std::fprintf(stderr,
                         "  mode: environment \u2014 shell runs inside %s on the isolated "
                         "network %s (no gateway; the host is reachable by name only)\n",
                         estado.agent_container.c_str(), estado.network.c_str());
        } else if (foundation.mode == "container") {
            // Container mode is not advisory: the shell is routed into the
            // box, and the box is where the agent has root. If the container
            // cannot start, the session refuses — running on the host after
            // being asked for a container would be the wrong machine with the
            // right log line.
            std::string container_error;
            const std::string name =
                winnex::container_start(
                    image_override.empty() ? foundation.container_image : image_override,
                    context.working_dir, &container_error);
            if (name.empty()) {
                std::fprintf(stderr,
                             "error: winnex_foundation.json asks for container mode, and "
                             "the container could not start.\n%s\n"
                             "Running on the host instead would not be the environment you "
                             "asked for. Use --permission-mode default to run on the host "
                             "deliberately.\n",
                             container_error.c_str());
                return 2;
            }
            context.container_name = name;
            container_to_stop = name;
            std::fprintf(stderr,
                         "  mode: container — shell runs inside %s as root, "
                         "with /work mounted; $HOME and ~/.ssh of this machine are not "
                         "reachable\n",
                         name.c_str());
        }
    }
    // The same rule for writes: declared in the foundation file, enforced by
    // Write and Edit. It used to be pasted into the prompt and never checked,
    // so a project could say "only src/ is writable" and still get a write
    // anywhere the root allowed.
    context.writable_paths = foundation.writable_paths;

    // --add-dir widens what the agent may read. Each directory becomes an
    // extra root, so a corpus mounted elsewhere is reachable without making
    // the whole filesystem readable.
    for (const auto& dir : extra_dirs) {
        std::error_code ec;
        if (std::filesystem::is_directory(dir, ec)) {
            context.extra_roots.push_back(std::filesystem::weakly_canonical(dir, ec).string());
        } else {
            std::fprintf(stderr, "warning: --add-dir %s is not a directory\n", dir.c_str());
        }
    }

    // --permission-mode is a named preset over the two lists above, so there
    // is one decision path rather than two.
    //
    // WHY plan IS NOT read-only
    // -------------------------
    // These two used to share one branch, which made "plan" a synonym for
    // "read the files": nothing was planned and nothing was approved. Plan mode
    // is a different promise — the agent explores, writes its plan, and then
    // performs NOTHING until the plan is approved. In a non-interactive run
    // there is nobody to approve, so it stops after the plan; in an interactive
    // session the plan is shown and a yes is required.
    //
    // The line between them is the hook system: plan mode installs a BeforeTurn
    // hook that refuses the first tool call, which is what "approved only"
    // means when there is no approver.
    if (!permission_mode.empty()) {
        if (permission_mode == "read-only") {
            context.allowed_tools = {"Read", "Grep", "Glob", "WebFetch", "WebSearch"};
        } else if (permission_mode == "plan") {
            // Reading is allowed while planning; every action waits.
            context.allowed_tools = {"Read", "Grep", "Glob", "WebFetch", "WebSearch"};
            plan_mode = true;
        } else if (permission_mode == "acceptEdits") {
            context.denied_tools.push_back("Bash");
        } else if (permission_mode != "bypassPermissions" && permission_mode != "default") {
            std::fprintf(stderr,
                         "error: --permission-mode must be one of: default, "
                         "acceptEdits, plan, bypassPermissions\n");
            return 2;
        }
    }
    // The agent is confined to the directory it was started in. Leaving this
    // empty means "no restriction", and a measured run did exactly that: asked
    // to read /etc/passwd, the agent read it. The root is the current working
    // directory because that is the scope a user expects when they run a tool
    // in a project folder.
    {
        std::error_code ec;
        const auto root = std::filesystem::current_path(ec);
        if (!ec) context.allowed_root = root.string();
    }
    // A read-only corpus mounted elsewhere is readable but not writable: it is
    // added as an extra root, not merged into the working directory.
    for (const char* candidate : {"/corpus", "./corpus"}) {
        std::error_code ec;
        if (std::filesystem::is_directory(candidate, ec)) {
            context.extra_roots.push_back(
                std::filesystem::weakly_canonical(candidate, ec).string());
        }
    }

    // The agent cannot see the directory it was started in, so its first turns
    // are spent finding out: measured on a one-file task, the trace was
    // Grep → Glob → Read before any work happened. Telling it up front costs a
    // few hundred characters once and removes those turns.
    //
    // The listing is bounded on purpose. A directory with 5,000 entries would
    // cost more than the exploration it replaces; past the cap the agent is
    // told to use Glob itself.
    //
    // ── O TETO DESCE DE 60 PARA 20, E O QUE ISSO MEDIU (2026-12-11) ──────
    //
    // O bloco era de 60 nomes, e o nome entra INTEIRO. Medido com o arnês
    // (`testes/benchmark_agente.py`), mesmo binário, mesmo pedido, diretório
    // com 60 arquivos de nome longo contra diretório vazio:
    //
    //     cwd vazio           : 1.690 tokens de entrada
    //     cwd com 60 arquivos : 2.402 tokens de entrada
    //
    // 712 tokens por turno — e o prefill custa 5,65 ms por token de entrada
    // (medido em três pontos: 726 → 5,2; 2.855 → 5,2; 5.694 → 5,6 ms). São
    // **4,0 s por turno** gastos para dizer ao modelo quais arquivos existem,
    // repetido em toda chamada, quando a pergunta é muitas vezes sobre none
    // of them.
    //
    // O que os 60 nomes compravam: a primeira volta sem Glob. O que custavam:
    // 4 s em cada uma das até 40 voltas. Vinte nomes mantêm o caso comum
    // (projeto pequeno cabe inteiro) e devolvem 380 dos 712 tokens nos
    // diretórios grandes.
    //
    // POR QUE 20 E NÃO 0: o `# Environment` com "(none)" mede 50 tokens, e a
    // exploração que ele evita custa um turno inteiro — medido em 2026-11-15:
    // Grep → Glob → Read antes de qualquer trabalho. Tirar a listagem trocaria
    // 380 tokens por um turno, que é pior.
    constexpr int kMaxNomesNoAmbiente = 20;
    {
        std::error_code ec;
        const auto cwd = std::filesystem::current_path(ec);
        if (!ec) {
            std::string block = "\n\n# Environment\nWorking directory: " + cwd.string() +
                                "\nFiles here:";
            int shown = 0;
            std::vector<std::string> names;
            for (const auto& entry :
                 std::filesystem::directory_iterator(cwd, ec)) {
                if (ec) break;
                const std::string name = entry.path().filename().string();
                if (name.empty() || name[0] == '.') continue;
                names.push_back(name + (entry.is_directory(ec) ? "/" : ""));
                if (++shown >= kMaxNomesNoAmbiente) break;
            }
            std::sort(names.begin(), names.end());
            for (const auto& name : names) block += "\n  " + name;
            if (shown >= kMaxNomesNoAmbiente) {
                block += "\n  (shown 20; use Glob for the rest)";
            } else if (names.empty()) {
                block += " (none)";
            }

            // Which interpreters actually exist, checked rather than assumed.
            //
            // MEASURED: `python` is absent on this machine and only `python3`
            // exists, so an agent that reaches for `python -m pytest` fails,
            // retries, then spends three turns discovering why. That is three
            // turns and one failed command paid on every task, for a fact that
            // costs one line to state. Claude Code puts this block in its own
            // system prompt for the same reason.
            block += "\n\nInterpreters and tools present:";
            struct Probe { const char* name; const char* path; };
            const Probe probes[] = {
                {"python3", "/usr/bin/python3"}, {"python", "/usr/bin/python"},
                {"node", "/usr/bin/node"},       {"pip3", "/usr/bin/pip3"},
                {"pytest", "/usr/bin/pytest"},   {"bwrap", "/usr/bin/bwrap"},
            };
            int present = 0;
            for (const auto& probe : probes) {
                if (::access(probe.path, X_OK) != 0) continue;
                block += std::string(" ") + probe.name;
                ++present;
            }
            if (present == 0) block += " (none found in /usr/bin)";
            block += "\nPrefer these exact names; a name not listed is not installed.";

            config.system_prompt += block;
        }
    }

    // The checkpoint store, when the caller asked for one.
    //
    // `--undo` and `--rewind N` restore and exit: they are commands about a
    // previous run, not a task to perform.
    std::unique_ptr<winnex::CheckpointStore> checkpoints;
    std::shared_ptr<int> turn_counter = std::make_shared<int>(0);
    if (!checkpoint_dir.empty() || undo_turns > 0) {
        std::string store_dir = checkpoint_dir;
        if (store_dir.empty()) {
            std::error_code ec;
            const auto cwd = std::filesystem::current_path(ec);
            store_dir = (cwd / ".winnex" / "checkpoints").string();
        }
        checkpoints = std::make_unique<winnex::CheckpointStore>(store_dir);
    }
    if (undo_turns > 0) {
        if (!checkpoints) {
            std::fprintf(stderr, "error: no checkpoint store to rewind\n");
            return 2;
        }
        std::vector<std::string> restore_errors;
        const int restored = checkpoints->restore_to(undo_turns - 1, &restore_errors);
        for (const auto& error : restore_errors) {
            std::fprintf(stderr, "warning: %s\n", error.c_str());
        }
        std::printf("restored %d file(s) to the state before turn %d\n", restored,
                    undo_turns);
        winnex::container_stop(container_to_stop);
        return restore_errors.empty() ? 0 : 1;
    }
    context.checkpoints = checkpoints.get();
    context.current_turn = turn_counter;

    winnex::Client client(config, context);

    const bool json_output = (options.output == winnex::Options::Output::Json);
    // stream-json: one JSON object per line, written as it happens. This is the
    // interface a UI consumes — a Python package, an editor plugin, anything
    // that wants to show the work while it is being done.
    //
    // WHY THE MOTOR OWNS THIS AND NOT THE UI
    // --------------------------------------
    // The C++ side has the events: which tool started, what it returned, how
    // many tokens the turn cost. A UI in another language can only show them by
    // receiving them. Drawing the screen here would put presentation inside the
    // engine and make every interface a reimplementation.
    const bool stream_json = (options.output == winnex::Options::Output::StreamJson);
    winnex::Observer observer;
    int current_turn = 0;

    // One object per line, flushed. A UI reading the pipe sees each event as it
    // THE TRANSLATION LEFT HERE.
    //
    // Turning the model's raw `input` into "lendo arquitetura.md" is a pure
    // function: a tool name and JSON go in, one sentence comes out. It keeps
    // no state and depends on neither `observer` nor `stream_json`. It lives in
    // `app_report.cpp`, with the rest of what describes what happened.

    auto emit_event = [&stream_json](const std::string& kind, const nlohmann::json& fields) {
        if (!stream_json) return;
        nlohmann::json event = fields;
        event["type"] = kind;
        std::printf("%s\n", event.dump().c_str());
        std::fflush(stdout);
    };
    auto situacao = [&emit_event](int turn, const std::string& fase, const std::string& texto) {
        emit_event("situacao", {{"turn", turn}, {"fase", fase}, {"texto", texto}});
    };


    observer.on_text = [&, &situacao](int turn, const std::string& text) {
        if (turn_counter) *turn_counter = turn;
        // With streaming on, the text was already written fragment by
        // fragment. Printing it again would double every answer, and worse,
        // the buffered copy would arrive all at once and hide the fact that
        // the fragments came progressively.
        emit_event("text", {{"turn", turn}, {"text", text}});
        if (json_output || stream_json) {
            situacao(turn, "resposta", "escrevendo a resposta");
            current_turn = turn;
            return;
        }
        if (stream) {
            if (!text.empty()) std::printf("\n");
            current_turn = turn;
            return;
        }
        if (turn != current_turn) {
            std::printf("\n");
            current_turn = turn;
        }
        std::printf("%s\n", text.c_str());
    };
    observer.on_fragment = [json_output, stream_json, &emit_event](int turn,
                                                                   const std::string& piece) {
        if (stream_json) {
            // A fragment event is what lets a UI type the answer out as it
            // arrives instead of waiting for the turn to end. The complete text
            // also arrives later, so a consumer that ignores fragments still
            // gets everything.
            emit_event("text_delta", {{"turn", turn}, {"text", piece}});
            return;
        }
        if (json_output) return;
        // Written straight to stdout as it arrives, so a long answer shows
        // progress instead of appearing all at once at the end.
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
    };
    // Progress goes to stderr in json mode. stdout carries exactly one
    // object, so a caller can parse it without stripping prose — and a line
    // of tool output before the JSON is enough to make json.loads fail.
    FILE* progress = json_output ? stderr : stdout;
    observer.on_tool_start = [progress, turn_counter, &emit_event, &situacao](int turn,
                                                                   const winnex::ContentBlock& call) {
        // The turn is recorded here, not in on_text: a turn can write before
        // it ever produces text, and a checkpoint filed under the previous
        // turn would restore the wrong state. Measured — with the counter
        // updated only on text, every write was recorded as turn 0.
        if (turn_counter) *turn_counter = turn;
        std::fprintf(progress, "  → %s", call.tool_name.c_str());
        if (call.tool_input.contains("file_path")) {
            std::fprintf(progress, " %s", call.tool_input["file_path"].get<std::string>().c_str());
        } else if (call.tool_input.contains("command")) {
            std::string command = call.tool_input["command"].get<std::string>();
            if (command.size() > 80) command = command.substr(0, 80) + "…";
            std::fprintf(progress, " %s", command.c_str());
        }
        std::fprintf(progress, "\n");
        emit_event("tool_start", {{"turn", turn},
                                  {"tool", call.tool_name},
                                  {"input", call.tool_input}});
        situacao(turn, "ferramenta", winnex::describe_tool_call(call.tool_name, call.tool_input));
    };
    observer.on_tool_end = [progress, &emit_event, &situacao](int turn, const winnex::ContentBlock& call,
                                                   const winnex::ToolResult& result) {
        if (result.is_error) {
            std::fprintf(progress, "    ✗ %s\n", preview(result.output, 200).c_str());
        }
        // The output travels whole: a UI shows it, and truncating here would
        // make the UI's copy differ from what the model saw.
        emit_event("tool_end", {{"turn", turn},
                                {"tool", call.tool_name},
                                {"is_error", result.is_error},
                                {"output", result.output}});
        situacao(turn, result.is_error ? "erro" : "concluido",
                 result.is_error ? (call.tool_name + " falhou")
                                 : (call.tool_name + " concluído"));
    };

    // A session that is asked to resume but is absent is an error: silently
    // starting a fresh conversation would answer "and what about the previous
    // step?" from nothing.
    winnex::SessionState state;
    if (!session_id.empty()) {
        state = winnex::load_session(session_id);
        if (resume && state.empty()) {
            std::fprintf(stderr, "error: no session '%s' to resume\n", session_id.c_str());
            return 2;
        }
    }

    observer.on_compaction = [&emit_event](int turn, const winnex::ContextStats& stats) {
        std::fprintf(stderr,
                     "  [compacted at turn %d: %zu chars -> %zu, %d message(s) "
                     "dropped, %d result(s) trimmed]\n",
                     turn, stats.chars_before, stats.chars_after,
                     stats.messages_dropped, stats.tool_results_trimmed);
        emit_event("compaction", {{"turn", turn},
                                  {"chars_before", stats.chars_before},
                                  {"chars_after", stats.chars_after},
                                  {"messages_dropped", stats.messages_dropped}});
    };

    // --- interactive mode --------------------------------------------------
    //
    // With no prompt on the command line and a terminal on both ends, the
    // session runs as a conversation instead of one task. Everything else in
    // this file already works on the session state, so the loop only decides
    // what to send next.
    //
    // The conversation accumulates in `state.messages`, which means the
    // second question sees the first answer. That is the difference between a
    // REPL over a stateless API and a session.
    if (prompt.empty() && interactive_mode) {
        winnex::Terminal terminal;
        winnex::Frame frame;
        std::string line;

        if (!terminal.interactive()) {
            std::fprintf(stderr, "error: interactive mode needs a terminal\n");
            return 2;
        }

        // The status bar, fed from the same counters the run reports. It is
        // built here and updated by the observers below, so what the bar shows
        // and what the final summary prints cannot disagree.
        frame.use_status_info = true;
        frame.colour = true;
        frame.show_logo = true;
        frame.input.clear();   // the frame draws its own marker
        frame.status_info.model = config.model;
        // The provider is the host of the endpoint, which is what the user
        // recognises: a host label says more than the full URL.
        {
            // "via 127" is what a naive split gives for a local router, and it
            // tells the user nothing. A loopback endpoint is named for what it
            // IS — a local router — and a public one by its first label.
            const std::string& url = config.base_url;
            const std::size_t start = url.find("://");
            const std::string rest = start == std::string::npos ? url : url.substr(start + 3);
            const std::size_t end = rest.find('/');
            const std::string host = end == std::string::npos ? rest : rest.substr(0, end);

            if (host.rfind("127.", 0) == 0 || host.rfind("localhost", 0) == 0 ||
                host.rfind("[::1]", 0) == 0) {
                frame.status_info.provider = "local";
            } else if (host.rfind("10.", 0) == 0 || host.rfind("192.168.", 0) == 0) {
                frame.status_info.provider = "lan";
            } else {
                const std::size_t dot = host.find('.');
                frame.status_info.provider = dot == std::string::npos ? host : host.substr(0, dot);
            }
        }
        frame.status_info.environment = context.container_name.empty()
                                            ? "host"
                                            : context.container_name;
        frame.status_info.activity = "ready";

        auto draw = [&] {
            const auto lines = frame.render(terminal.columns(), terminal.rows());
            terminal.clear();
            for (int row = 0; row < static_cast<int>(lines.size()); ++row) {
                terminal.move_to(row + 1, 1);
                terminal.write(lines[row]);
            }
            terminal.flush();
        };

        draw();

        while (true) {
            int scroll = 0;
            try {
                // Empty prompt: the frame already draws the input box with its marker.
                // Passing "> " here produced "│ ❯ >".
                if (!terminal.read_line("", &line, &scroll)) break;   // Ctrl-D
            } catch (const std::exception&) {
                break;                                          // Ctrl-C
            }
            // An arrow key scrolled the conversation: adjust the window and
            // redraw. Clamped here as well as in render, because a scroll held
            // down would otherwise accumulate an offset that takes a hundred
            // presses to come back from.
            if (scroll != 0) {
                frame.scroll_offset += -scroll;   // up (-1) shows older, so +1
                const int max_offset = frame.total_lines - (terminal.rows() - 2);
                if (frame.scroll_offset > max_offset) frame.scroll_offset = max_offset > 0 ? max_offset : 0;
                if (frame.scroll_offset < 0) frame.scroll_offset = 0;
                draw();
                continue;
            }

            if (line.empty()) { draw(); continue; }

            // A new question returns to the live view: the user is watching the
            // answer arrive, not reading history.
            frame.scroll_offset = 0;

            frame.conversation.push_back("you: " + line);

            // Progress goes into the frame rather than the scrollback, so the
            // status line stays on the bottom row where the user looks for it.
            observer.on_tool_start = [&frame, &draw, &terminal](int turn,
                                                                const winnex::ContentBlock& call) {
                frame.activity = "  → " + call.tool_name;
                if (call.tool_input.contains("file_path")) {
                    frame.activity += " " + call.tool_input["file_path"].get<std::string>();
                }
                // The bar moves while the agent works, not only between turns:
                // a status line frozen during a ten-tool turn reads as a hang.
                frame.status_info.turns = turn;
                ++frame.status_info.tool_calls;
                frame.status_info.activity = call.tool_name;
                draw();
                (void)terminal;
            };

            frame.activity = "pensando…";
            draw();

            const auto turn_result = client.run(state.messages, line, observer);
            state.messages = turn_result.messages;

            frame.activity.clear();
            const std::string answer = turn_result.final_text;
            for (const auto& wrapped : winnex::wrap(answer, terminal.columns() - 2)) {
                frame.conversation.push_back(wrapped);
            }
            if (answer.empty() && !turn_result.completed) {
                frame.conversation.push_back("[parado: " + turn_result.stop_reason + "]");
            }

            const double turn_cost = winnex::cost_usd(turn_result.usage, winnex::prices_of(config));
            total_cost += turn_cost;
            total_turns += turn_result.turns;
            char status[160];
            std::snprintf(status, sizeof(status), "%d turns · US$ %.4f · %s",
                          total_turns, total_cost,
                          turn_result.hit_budget ? "budget reached" : "ready");
            frame.status = status;

            // The bar is fed from the SAME counters the summary prints, so the
            // two cannot disagree. Token counts accumulate across turns; the
            // context figure is the conversation as it stands now, which is the
            // number that predicts a compaction.
            {
                auto& info = frame.status_info;
                info.turns = total_turns;
                info.cost_usd = total_cost;
                info.tokens_in += turn_result.usage.input_tokens;
                info.tokens_cache += turn_result.usage.cache_read_tokens;
                info.tokens_out += turn_result.usage.output_tokens;
                info.context_used =
                    config.context.max_chars > 0
                        ? static_cast<double>(winnex::conversation_chars(state.messages)) /
                              static_cast<double>(config.context.max_chars)
                        : -1.0;
                info.activity = turn_result.hit_budget ? "budget reached" : "ready";
                // The logo stays: it is the frame's header. Removing it once
                // there was an answer made the screen lose its anchor, and the
                // user had nothing telling them which program they were in.
            }
            draw();

            if (!turn_result.completed && turn_result.hit_budget) break;
        }

        // Leave the alternate screen before anything else prints, or the
        // summary lands on a screen that is about to be discarded.
        terminal.clear();
        winnex::container_stop(container_to_stop);
        std::printf("session closed · %d turns · US$ %.4f\n", total_turns, total_cost);
        return 0;
    }

    // Attachments become blocks of the first user message, before the text.
    // Order matters to the model: it reads the picture, then the question
    // about the picture. The text is appended last and is never dropped, so a
    // task with attachments still has a question attached to it.
    std::vector<winnex::ContentBlock> first_content;

    // O REGISTRO DA CONVERSA, ABERTO UMA VEZ PARA TODOS OS ANEXOS.
    //
    // POR QUE AQUI, E NÃO EM `anexo.cpp`: a recepção (`receber_anexo`) existia
    // e nunca era chamada — `grep -rn receber_anexo src/` só achava
    // `tests/`. Consequência medida em 2026-11-21: `anexos.jsonl` ficava vazio
    // em TODA conversa, e as rotas `--listar-anexos` / `--resumo-anexos` /
    // `--medir-atribuicao` / `--escada`, que existem para ler esse arquivo,
    // devolviam "—" no painel com razão: não havia o que ler.
    //
    // A `sessao` já está resolvida acima (`$WNNEX_SESSION_DIR`); o registro é
    // `<sessão>/anexos.jsonl`, o mesmo caminho que `anexos_cli.cpp` lê. Um
    // escritor e um leitor, um caminho só.
    const std::string caminho_registro = winnex::registro_de_anexos_da_sessao();
    winnex::RegistroAnexos registro(caminho_registro);

    // Um anexo entra no registro depois de carregado, porque é o carregador que
    // decide o que o arquivo É (pelo conteúdo). Duplicata não duplica: o
    // `adicionar` deduplica por sha256.
    // ── O SEGUNDO PARÂMETRO É O TURNO, E NÃO O TAMANHO ──────────────────
    //
    // MEDIDO 2026-11-25: era `std::size_t bytes`, e o corpo fazia
    // `(void)bytes;` — o argumento nunca foi lido. O turno estava CRAVADO em
    // `registro.adicionar(recebido, 1)`, e por isso todo anexo de toda
    // execução entrava como turno 1. O filtro do `bloco_para_prompt` não
    // tinha como distinguir o documento de ontem do de agora, e o prompt
    // levava os nove (16.913 tokens).
    //
    // Um parâmetro que ninguém lê é um parâmetro que mente sobre o que a
    // função aceita. Agora ele é o turno, e é usado.
    auto registrar = [&registro, &caminho_registro](const std::string& caminho,
                                                    int turno) {
        winnex::AnexoPedido pedido;
        pedido.nome = std::filesystem::path(caminho).filename().string();
        pedido.base_anexos = std::filesystem::path(caminho).parent_path().string();
        {
            std::ifstream entrada(caminho, std::ios::binary);
            std::ostringstream buffer;
            buffer << entrada.rdbuf();
            pedido.bytes = buffer.str();
        }
        if (pedido.bytes.empty()) return;
        const auto recebido = winnex::receber_anexo(pedido);
        if (!recebido.ok) {
            std::fprintf(stderr, "  note: %s: não entrou no registro (%s)\n",
                         caminho.c_str(), recebido.erro.c_str());
            return;
        }
        registro.adicionar(recebido, turno);
    };

    // ── QUANTOS ANEXOS ESTE TURNO TEM, E QUAL E A ORDEM DELES ───────────
    //
    // MEDIDO 2026-11-23, no demo público: um turno com DOIS anexos — uma conta
    // de água (`SGR2026…pdf`, 4.724 bytes) e uma Carta Verde
    // (`CartaVerde-2.pdf`, 6.562 bytes) — com a pergunta "analise o documento
    // em anexo conta de agua". O modelo respondeu:
    //
    //   "O documento em anexo chamado CartaVerde-2.pdf é um Certificado
    //    Internacional de Seguro Automóvel e NÃO contém informações sobre uma
    //    conta de água."
    //
    // Ele VIU os dois: cada bloco tem o seu nome. O que ele não tinha era o
    // inventário do conjunto — dois blocos soltos no prompt viram "o
    // documento em anexo" (singular) na cabeça do modelo, e ele responde
    // sobre o último que leu.
    //
    // O cabeçalho resolve a ambiguidade sem mexer no conteúdo: quem lê sabe
    // que há N, quais são, e que a pergunta pode citar UM deles pelo nome.
    // Um turno com um só anexo não ganha ruído: o cabeçalho só aparece quando
    // há mais de um.
    // ── O INVENTÁRIO SAIU DAQUI E FOI PARA O `RegistroAnexos` ────────────
    //
    // MEDIDO 2026-11-25: `RegistroAnexos::bloco_para_prompt` existia, era
    // testado (`test_anexo.cpp:317`) e NENHUMA rota de produção o chamava —
    // enquanto este bloco escrevia, à mão, um inventário que faz o mesmo
    // trabalho com menos informação.
    //
    // A diferença não é cosmética. O bloco à mão:
    //   - lista por ORDEM DE ARGV, não por relevância para a pergunta;
    //   - não diz o caminho do arquivo (o agente precisa dele e adivinhar
    //     custou 24 turnos, medido em 2026-11-16);
    //   - não diz como o texto foi obtido (`texto` | `ocr` | `ilegivel`);
    //   - não marca `[ANEXO]`, então o modelo cita um PDF do visitante como
    //     se fosse fonte do corpus.
    //
    // O `bloco_para_prompt` faz as quatro, e usa `relevantes()`, que pontua
    // por HRR — a mesma matemática que o resto da árvore usa sem dependência
    // nova. Duas implementações do mesmo inventário é a "construção em cima
    // de construção" que o §23 proíbe; ficou uma, e é a que tem o teste.
    //
    // A ORDEM IMPORTA: o `registrar` roda nos laços abaixo, e o bloco lê o
    // registro. Por isso ele é montado DEPOIS deles — ver o ponto onde
    // `first_content` recebe o bloco.

        // ── O TURNO VEM DO GATEWAY, E ANTES NÃO VINHA DE LUGAR NENHUM ──
        //
        // MEDIDO 2026-11-25: os `registrar(path, 0)` acima gravavam turno 0,
        // e `adicionar` transforma 0 em "não informado". Numa conversa com 9
        // anexos de execuções anteriores, TODOS ficavam com o mesmo turno —
        // e o filtro do `bloco_para_prompt` não tinha como distinguir o
        // documento de ontem do de agora. O prompt levava os nove: 16.913
        // tokens para "qual o prazo de entrega?".
        //
        // `WNNEX_TURNO` é o número do turno NESTA conversa, e quem o conta é
        // o gateway (`_tolerancia_turnos`, que lê o `historico.jsonl`). Sem a
        // variável o turno é 1: uma invocação avulsa do motor é um turno.
        //
        // O registro e o bloco usam O MESMO número, e é isso que faz o
        // filtro valer: gravar com um e ler com outro daria um bloco vazio.
        int turno_da_invocacao = 1;
        if (const char* t = std::getenv("WNNEX_TURNO"); t != nullptr && *t != '\0') {
            const long n = std::strtol(t, nullptr, 10);
            if (n > 0 && n < 1'000'000) turno_da_invocacao = static_cast<int>(n);
        }

    const std::size_t total_anexos = image_paths.size() + pdf_paths.size();

    // ── HÁ TRECHOS? ENTÃO O DOCUMENTO INTEIRO NÃO ENTRA ──────────────────
    //
    // MEDIDO 2026-11-26, e é o defeito que fez o `--vetores` PIORAR o turno:
    //
    //   sem --vetores: prompt =  6.833 tok, 154 s, resposta correta
    //   com --vetores: prompt = 14.539 tok, 400 s+, timeout
    //
    // A causa: o bloco de trechos SUBSTITUÍA o inventário, mas o
    // `first_content.push_back(texto.block)` — os 39.264 chars do documento
    // inteiro — continuava acontecendo. O prompt levava as DUAS coisas.
    //
    // A regra: com trechos, o documento entra por ELES. O texto corrido é o
    // que o §42 existe para evitar, e somá-lo aos trechos anula o ganho.
    //
    // A decisão é tomada AQUI, antes do laço, porque é o laço que injeta.
    // Decidir depois de injetar é remendar — o `§36.8` já registra que uma
    // regra aplicada em dois lugares divergе.
    bool tem_trechos = false;
    if (!options.vetores.empty())
        std::fprintf(stderr, "  [diag] --vetores=%s dim=%d anexos=%zu\n",
                     options.vetores.c_str(), options.dim_vetor, total_anexos);
    // ── O CORPUS TAMBÉM TEM TRECHOS (§174.37) ───────────────────────────
    //
    // MEDIDO 2026-12-01: esta guarda exigia `total_anexos > 0`, e um corpus
    // não tem anexo. O `--vetores` do corpus era lido e descartado, o bloco
    // de trechos nunca era montado, e o agente respondia vendo só os NOMES
    // dos arquivos (`main.cpp:992`) — que é a causa medida da alucinação dos
    // rios (§172, §174.5).
    //
    // A condição que distingue corpus de anexo é a LISTA DE SHAs, e ela não é
    // um palpite: o `_combinar_wnxc` do gateway grava o formato de anexo SEM
    // a lista, e o produtor do corpus a grava com os nomes dos artigos. É a
    // mesma distinção que o `ler_vetores_com_textos` já faz.
    bool vetores_de_corpus = false;
    if (!options.vetores.empty() && options.dim_vetor > 0) {
        std::vector<std::vector<float>> vs;
        std::vector<std::uint32_t> dn;
        std::vector<std::string> tx;
        std::vector<std::string> sh;
        std::string erro_v;
        // A PRIMEIRA LEITURA TAMBÉM RECEBE AS PÁGINAS (§177: G1).
        //
        // Ela só decide `tem_trechos` e `vetores_de_corpus`, e não usa os
        // textos. Mas o leitor precisa do vetor de páginas para acertar o
        // deslocamento até os textos — sem ele, lê N elementos errados e
        // `tem_trechos` sai falso com o arquivo intacto. Foi medido: 7 em vez
        // de 95.
        std::vector<std::uint32_t> pg;
        tem_trechos = winnex::ler_vetores_com_textos(
                          options.vetores, options.dim_vetor, &vs, &erro_v, &dn, &tx,
                          &sh, &pg) &&
                      !tx.empty();
        vetores_de_corpus = !sh.empty();
        std::fprintf(stderr, "  [diag] tem_trechos=%d textos=%zu corpus=%d\n",
                     (int)tem_trechos, tx.size(), (int)vetores_de_corpus);
        if (total_anexos == 0 && !vetores_de_corpus) tem_trechos = false;
    }

    for (const auto& path : image_paths) {
        const auto loaded = winnex::load_image(path);
        if (!loaded.ok) {
            std::fprintf(stderr, "error: --image %s: %s\n", path.c_str(),
                         loaded.error.c_str());
            return 2;
        }
        if (!loaded.note.empty())
            std::fprintf(stderr, "  note: %s: %s\n", path.c_str(), loaded.note.c_str());
        first_content.push_back(loaded.block);
        registrar(path, turno_da_invocacao);
    }
    for (const auto& path : pdf_paths) {
        const auto loaded = winnex::load_document(path);
        if (loaded.ok) {
            if (!loaded.note.empty())
                std::fprintf(stderr, "  note: %s: %s\n", path.c_str(), loaded.note.c_str());
            // O BLOCO BINÁRIO SÓ VAI SE O PROVEDOR SOUBER LÊ-LO.
            //
            // Ver o comentário de `provedor_aceita_documento`: sem esta
            // condição, um PDF de 10,4 MB virava 13,89 MB de base64 que o
            // `sg-core` descarta — e que estouravam o teto de entrada dele.
            // O texto extraído abaixo é o que o modelo realmente lê; o bloco
            // é para quem interpreta o documento do outro lado.
            if (provedor_aceita_documento) first_content.push_back(loaded.block);
            // O TEXTO EXTRAÍDO VAI JUNTO, COMO TEXTO.
            //
            // MEDIDO 2026-11-21: o `sg-core` não lê o bloco `document` — o
            // parser o descarta, e o modelo responde "não tenho acesso a
            // documentos" com o PDF no corpo da requisição. Mandar só o bloco
            // é entregar um arquivo que nenhum elo da cadeia sabe abrir.
            //
            // A extração já existe e já tem cache por sha256
            // (`texto_extraido_cacheado`, anexo.cpp): `pdftotext -layout`, com
            // fallback para `strings`, e — o que importa — o resultado é o
            // MESMO que o painel de anexos mede. Mandar o texto em vez do
            // binário não é um atalho: é o que faz o modelo ler o documento.
            std::string extracao;
            // ── O ORCAMENTO DE TEXTO, E POR QUE ELE DEIXOU DE SER 64 KiB ──
            //
            // MEDIDO 2026-11-23: um PDF de 65.570 bytes de texto entrava
            // INTEIRO no prompt, e o sg-core nao tem janela para isso -- o
            // teto dele e' o que a placa comporta (~4.000 posicoes). O
            // resultado foi `ask(stream) ms=600008` no gateway e, do outro
            // lado, `35165.0s prompt=2482 tok saida=38422 tok`.
            //
            // 64 KiB era o teto certo para um modelo com contexto grande e um
            // caminho so'. Com o orcamento aplicado, o modelo le o INICIO do
            // documento e sabe que ha' mais: o resto e' servido pelas
            // ferramentas de leitura, que ja' existem e ja' leem o arquivo do
            // disco. O contexto passa a custar o orcamento, nao o tamanho do
            // arquivo.
            //
            // Zero devolve o comportamento antigo (tudo no prompt) e fica
            // para a medicao A/B, nao para producao.
            const std::size_t orcamento_texto =
                winnex::orcamento_texto_anexo(64u << 10);
            const std::string texto =
                winnex::texto_extraido_cacheado(path, "application/pdf", &extracao,
                                                orcamento_texto);
            if (!texto.empty()) {
                // ── O INDICE: O QUE FICOU DE FORA E COMO CHEGAR LA' ─────
                //
                // MEDIDO 2026-11-23: um livro de 140 paginas, o texto extraido
                // cortado em 12.000 chars (pagina 13) e a pergunta "resumo da
                // pagina 82". O modelo respondeu que a pagina nao estava no
                // texto — certo, e sem saida: ele nao tinha como saber que o
                // documento continuava, nem que `Read` com `page` o leria.
                //
                // A FERRAMENTA SEM O AVISO NAO SERVE. O bloco passa a dizer
                // quantas paginas o documento tem, ate' onde o texto acima
                // chega e qual e' o caminho para o resto. Uma frase, e ela
                // transforma "nao esta disponivel" em "leia a pagina N".
                const int total_paginas = winnex::paginas_do_pdf(path);
                const bool cortado = winnex::orcamento_texto_anexo(64u << 10)
                                     < 65536u;
                std::string bloco = "# Text of the attached PDF: ";
                bloco += std::filesystem::path(path).filename().string();
                if (total_paginas > 0) {
                    bloco += " (" + std::to_string(total_paginas) + " pages)";
                }
                bloco += "\n\n";
                if (cortado && total_paginas > 0) {
                    bloco += "NOTE: only the beginning of this document is "
                             "included above.";
                    bloco += " To read another page, call Read with this file's "
                             "path and `page`: {\"file_path\": \"";
                    bloco += path;
                    bloco += "\", \"page\": 82}. Do that whenever the question "
                             "names a page.";
                    bloco += "\n\n";
                }
                // ── O QUE ENTRA É ESCOLHIDO PELA PERGUNTA, NÃO PELA POSIÇÃO ──
                //
                // MEDIDO 2026-11-25: `bench_conhecimento_v2.py` (28.638
                // bytes) entrou como os PRIMEIROS 12.000. O modelo leu 44%
                // do arquivo, e as limitações do código — que ficam no fim —
                // não chegaram. A análise que ele produziu omitiu exatamente
                // esses pontos. Não foi o modelo: foi o material.
                //
                // `trechos_que_cabem` divide por separadores (sem regex),
                // pontua cada trecho com o HRR que o ranking padrão já usa,
                // e enche o orçamento com os mais relevantes — devolvendo-os
                // na ORDEM DO ARQUIVO, porque um código lido fora de ordem é
                // pior que um código truncado.
                //
                // Quando o documento cabe inteiro, a função devolve o texto
                // sem tocar nele: o caminho comum não paga a conta.
                const std::string recortado = winnex::trechos_que_cabem(
                    texto, prompt, winnex::orcamento_texto_anexo(64u << 10));
                bloco += recortado;
                bloco += "\n\n# End of the extracted text.";
                if (cortado) {
                    bloco += " (truncated — the document continues; use Read "
                             "with `page` for the rest)";
                }
                // ── A MESMA GUARDA DO OUTRO LAÇO, E ELA FALTAVA AQUI ────
                //
                // MEDIDO 2026-11-26, no demo: o `--vetores` funcionava
                // (`tem_trechos=1 textos=513`) e o prompt continuava em
                // 13.372 tokens, com `text truncated to 39264` no stderr.
                //
                // A causa: este é um SEGUNDO laço — o das páginas, que monta
                // `bloco` com o recorte do documento — e ele injetava o texto
                // corrido sem consultar `tem_trechos`. A guarda do §53.9
                // cobriu só o primeiro laço.
                //
                // É a §36.8 na forma exata que ela descreve: "uma regra
                // aplicada em dois lugares diverge". Eu apliquei em um.
                if (!tem_trechos) {
                    first_content.push_back(
                        winnex::ContentBlock::make_text(std::move(bloco)));
                }
                // ── O CORTE VAI NO STDERR PARA O VISITANTE SABER ─────────
                //
                // A linha abaixo já dizia quantos bytes entraram, mas não dizia
                // que eram MENOS que o documento. O gateway relê o stderr (é
                // dele que sai o `situacao` que a página mostra), e sem a marca
                // de corte não tinha como distinguir "o anexo entrou inteiro"
                // de "entrou um terço dele".
                //
                // MEDIDO 2026-11-24: o bloco já avisa o MODELO (`truncated`,
                // `main.cpp:1526`), e o visitante não era avisado de nada.
                // Cinco anexos de 60 KB entram como cinco começos de documento
                // e a resposta sai confiante sobre material que não foi lido.
                // Um aviso de uma linha resolve, e o formato tem de ser o
                // mesmo que o gateway procura — por isso a palavra `truncated`
                // aparece aqui, literal e estável.
                if (cortado) {
                    std::fprintf(stderr,
                                 "  note: %s: text truncated to %zu bytes "
                                 "(truncated; the rest is on disk)\n",
                                 path.c_str(), texto.size());
                } else {
                    std::fprintf(stderr,
                                 "  note: %s: text extracted (%zu bytes) and sent with the block\n",
                                 path.c_str(), texto.size());
                }
            }
            // E ENTRA NO REGISTRO — é ele que o painel lê.
            registrar(path, turno_da_invocacao);
            continue;
        }
        // UM ARQUIVO QUE NÃO É PDF NÃO DERRUBA O PEDIDO.
        //
        // MEDIDO 2026-11-21: o gateway manda TODO anexo que não é imagem para
        // `--pdf` (`gateway.py:7552`), e `load_document` recusa qualquer coisa
        // que não comece com os magic bytes de PDF. Um `.md`, um `.txt`, um
        // `.csv` — os anexos mais comuns de uma conversa — faziam o motor sair
        // com erro antes de qualquer chamada ao modelo, e o `exit 2` não
        // chegava ao visitante. A pergunta "analise o documento em anexo"
        // respondia "não há um arquivo de anexo fornecido", com o arquivo
        // gravado no disco ao lado.
        //
        // O CAMINHO DE TEXTO É O QUE O PROTOCOLO NÃO PRECISA INVENTAR. Uma
        // imagem ou um PDF exige um bloco `image`/`document` que o servidor
        // tenha sido ensinado a ler; texto é texto, e vai como bloco `text` —
        // o modelo lê sem ferramenta, sem `tool_use` e sem depender de o
        // provedor ter function calling.
        const auto texto = winnex::load_text_document(path);
        if (!texto.ok) {
            // Nem PDF, nem texto: aí sim é recusa, e com o motivo do PDF (que
            // é o mais informativo dos dois: ele diz o que o arquivo É).
            std::fprintf(stderr, "error: --pdf %s: %s\n", path.c_str(),
                         texto.error.empty() ? loaded.error.c_str() : texto.error.c_str());
            return 2;
        }
        if (!texto.note.empty())
            std::fprintf(stderr, "  note: %s: %s\n", path.c_str(), texto.note.c_str());
        // COM TRECHOS, O TEXTO CORRIDO NÃO ENTRA. O bloco deles vem depois,
        // e leva os trechos que o Madhava escolheu — que é o que o §50 existe
        // para fazer. Injetar os dois é pagar o preço sem o ganho.
        if (!tem_trechos) first_content.push_back(texto.block);
        registrar(path, turno_da_invocacao);
    }

    // ── O INVENTÁRIO DOS ANEXOS, PONTUADO E MARCADO ─────────────────────
    //
    // AQUI, E NÃO ANTES: os três laços acima chamam `registrar`, que é o que
    // enche `registro`. Montar o bloco antes daria uma lista vazia — e o
    // modelo responderia sobre um anexo que não sabe que existe.
    //
    // O `limite` é 8: acima disso o bloco começa a competir com o texto dos
    // documentos pelo orçamento de contexto, e os escolhidos são os mais
    // relevantes para a pergunta — o que os outros são, o `# Text of the
    // attached` abaixo já diz.
    // ── A SEGUNDA GUARDA, E A MESMA RAZÃO DA PRIMEIRA (§174.37) ─────────
    //
    // Era `if (total_anexos > 0)`. O bloco de trechos — leitor, Madhava,
    // orçamento, commitment — ficava inteiro atrás dela, e um corpus não tem
    // anexo. Agora ele monta quando há VETORES (de corpus ou de anexo); o
    // inventário de anexos continua exigindo anexo.
    if (total_anexos > 0 || tem_trechos) {
        // ── O BLOCO VEM DOS TRECHOS QUANDO HÁ VETORES ───────────────────
        //
        // MEDIDO 2026-11-25: o `bloco_para_prompt` chamava `relevantes()` sem
        // método — sempre o ranking padrão. O Madhava nunca pontuava o que ia
        // para o prompt, e num livro de 1,2M chars o trecho que responde tem
        // 1 chance em 170 de estar na amostra de 8 KiB.
        //
        // Com `--vetores` no formato `WNXC` (um vetor por TRECHO), o Madhava
        // pontua cada um e o prompt leva os que couberem, com o commitment
        // dizendo quantos foram excluídos com prova.
        std::string bloco_anexos;
        std::vector<std::vector<float>> vetores_do_arquivo;
        std::vector<std::uint32_t> dono_do_chunk;
        std::vector<std::string> textos_dos_chunks;
        std::vector<std::string> shas_dos_anexos;
        //: A página de cada trecho. Vem do `.wnxc` no formato WNXD (§177).
        //: Vazia nos formatos anteriores — e aí o bloco cita só o nome.
        std::vector<std::uint32_t> paginas_dos_chunks;
        bool usou_trechos = false;
        if (!options.vetores.empty() && options.dim_vetor > 0) {
            std::string erro_vet;
            if (winnex::ler_vetores_com_textos(options.vetores, options.dim_vetor,
                                               &vetores_do_arquivo, &erro_vet,
                                               &dono_do_chunk, &textos_dos_chunks,
                                               &shas_dos_anexos, &paginas_dos_chunks) &&
                !textos_dos_chunks.empty()) {
                bloco_anexos = registro.bloco_para_prompt_dos_trechos(
                    prompt, turno_da_invocacao, vetores_do_arquivo,
                    dono_do_chunk, textos_dos_chunks,
                    winnex::orcamento_texto_anexo(64u << 10),
                    nullptr, shas_dos_anexos, paginas_dos_chunks);
                usou_trechos = !bloco_anexos.empty();
            }
        }
        // O PADRÃO É DE ANEXO: sem trechos, ele lista o que foi anexado.
        // Num corpus não há o que listar — e chamá-lo aqui devolveria "" ou,
        // pior, o inventário de uma sessão que não tem anexo nenhum.
        if (!usou_trechos && total_anexos > 0) {
            bloco_anexos = registro.bloco_para_prompt(prompt, turno_da_invocacao, 8);
        }
        if (!bloco_anexos.empty()) {
            first_content.push_back(
                winnex::ContentBlock::make_text(bloco_anexos));
        }
    }
    if (!first_content.empty()) first_content.push_back(
        winnex::ContentBlock::make_text(prompt.empty() ? "Describe what you see."
                                                       : prompt));
    else if (prompt.empty()) {
        // --image with no text: the model needs a question, even an open one.
        first_content.push_back(winnex::ContentBlock::make_text("Describe what you see."));
    }

    // Plan mode: the run produces a plan, not changes.
    //
    // The instruction is prepended rather than replacing the user's prompt so
    // the plan is about what was actually asked. The hook that would stop the
    // first tool call is not needed here — the allowed set already excludes
    // every tool that writes, and the prompt is what makes the answer a plan
    // instead of a one-line summary.
    if (plan_mode) {
        static const char kPlanInstruction[] =
            "You are in PLAN MODE. Investigate as much as you need with the "
            "read-only tools, then reply with a numbered plan of the changes "
            "you WOULD make: each step names the file, what changes in it, and "
            "why. Do not say the work is done. Do not claim to have changed "
            "anything — nothing has been changed, and nothing will be until "
            "the plan is approved.";
        if (first_content.empty()) {
            first_content.push_back(winnex::ContentBlock::make_text(
                std::string(kPlanInstruction) + "\n\n" + prompt));
        } else {
            first_content.push_back(winnex::ContentBlock::make_text(std::string(kPlanInstruction)));
            first_content.push_back(winnex::ContentBlock::make_text(prompt));
        }
    }

    const auto started_at = std::chrono::steady_clock::now();
    // ── OS ANEXOS DO TURNO, PARA O ROTEADOR ─────────────────────────────
    //
    // O host escolhe `Read` com página só quando há um documento no disco, e
    // o `file_path` do argumento sai desta lista. Ela é a mesma que virou
    // `first_content` — os `--pdf` e `--image` deste turno.
    //
    // Vazia quando a sessão não trouxe anexo: o roteador então não escolhe
    // nada, que é o caso comum.
    client.anexos_do_turno.clear();
    for (const auto& caminho : pdf_paths) client.anexos_do_turno.push_back(caminho);
    for (const auto& caminho : image_paths) client.anexos_do_turno.push_back(caminho);

    // ── O TURNO TAMBÉM É UM ATO, E ELE NÃO DEIXAVA RASTRO (2026-12-01) ──
    //
    // MEDIDO: `audit->append` existia em UM lugar (`tools.cpp:2191`, kind
    // `tool_call`). Um turno que não chamou ferramenta nenhuma não gravava
    // nada — e são 96,8% dos turnos com anexo (301 de 311).
    //
    // A consequência não era cosmética. `_trilha_do_dia` no gateway procura o
    // arquivo do dia para decidir `trilha_legivel`; sem o registro, o painel
    // escrevia "não se sabe o que o agente abriu" para um turno que tinha
    // aberto o documento. E `marcar_lidos` — a função que marca no registro
    // de anexos o que o agente REALMENTE leu — nunca rodava, porque não havia
    // trilha para ela ler.
    const auto result = first_content.empty()
                            ? client.run(state.messages, prompt, observer)
                            : client.run_with_content(state.messages, first_content, observer);

    // O REGISTRO DO TURNO, DEPOIS DA CHAMADA E ANTES DE QUALQUER SAÍDA.
    //
    // Depois porque `result` é o que se quer registrar; antes de qualquer
    // `return` porque um turno que termina por erro também é um ato, e é
    // justamente o que se quer poder auditar depois.
    //
    // É deliberadamente magro: o CONTEÚDO da resposta não entra (é saída, e a
    // saída é onde um segredo apareceria); entra o tamanho, que é o número que
    // o painel usa. A sessão vai junto porque o arquivo do dia guarda vinte
    // conversas, e sem ela o bloco não se liga a nenhuma.
    if (context.audit != nullptr) {
        winnex::json registro_turno = {
            {"anexos", static_cast<int>(client.anexos_do_turno.size())},
            {"pergunta_chars", prompt.size()},
            {"turnos_do_agente", result.turns},
            {"tool_calls", result.tool_calls},
            {"stop_reason", result.stop_reason},
            {"input_tokens", result.usage.input_tokens},
            {"output_tokens", result.usage.output_tokens},
            {"sessao", session_id},
        };
        context.audit->append("turno", registro_turno.dump());
    }
    const double elapsed_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started_at).count();

    if (!session_id.empty()) {
        winnex::SessionState updated;
        updated.messages = result.messages;
        updated.input_tokens = state.input_tokens + result.usage.input_tokens;
        updated.output_tokens = state.output_tokens + result.usage.output_tokens;
        updated.cache_read_tokens = state.cache_read_tokens + result.usage.cache_read_tokens;
        updated.cache_creation_tokens =
            state.cache_creation_tokens + result.usage.cache_creation_tokens;
        try {
            winnex::save_session(session_id, updated);
        } catch (const std::exception& exception) {
            std::fprintf(stderr, "warning: could not save session: %s\n", exception.what());
        }
    }

    // ── O QUE O AGENTE REALMENTE ABRIU (2026-12-01) ─────────────────────
    //
    // `RegistroAnexos::marcar_lidos` existia, estava documentada — "reads the
    // WORM records and marks `lido` on every attachment whose absolute path
    // appears in a `Read` tool call" — e NUNCA ERA CHAMADA. Medido:
    //
    //     grep -rn marcar_lidos core/  ->  a declaração e a definição, mais nada
    //
    // O efeito: `lido` ficava preso em `false` para todo anexo, e o painel
    // dizia "citado 0x · lido=nao" para um turno em que o agente tinha lido o
    // documento. O número que separa "o documento foi ENTREGUE" de "o
    // documento foi USADO" — que é a pergunta que o painel faz — era sempre
    // zero por construção.
    //
    // Roda depois do turno porque a trilha só existe então: é o mesmo motivo
    // que o comentário do header dá, e a razão de a função receber o arquivo
    // em vez de achá-lo sozinha.
    //
    // A TRILHA É A MESMA QUE O TURNO ACABOU DE ESCREVER: `audit_base` mais o
    // caminho do dia, calculado pela própria classe para que o formato não
    // seja reimplementado aqui — foi a reimplementação de "onde fica o
    // registro" que produziu o defeito de caminho corrigido acima.
    if (!client.anexos_do_turno.empty() && !registro.vazio()) {
        const std::string trilha_de_hoje = audit.caminho_de_hoje();
        if (std::filesystem::exists(trilha_de_hoje)) {
            const std::size_t lidos = registro.marcar_lidos(trilha_de_hoje, 1);
            if (lidos > 0) {
                std::fprintf(stderr, "  [anexos] o agente abriu %zu de %zu\n",
                             lidos, client.anexos_do_turno.size());
            }
        }
    }

    const double cost = winnex::cost_usd(result.usage, winnex::prices_of(config));

    if (json_output || stream_json) {
        // One object, so a caller can parse it without reading prose. The
        // shape mirrors what the client already returns rather than inventing
        // a second vocabulary.
        //
        // The same object ends both modes: `json` prints only this, and
        // `stream-json` prints the events and then this, so a consumer that
        // reads to end of stream always has the summary.
        winnex::json out = {
            {"type", "result"},
            {"subtype", result.completed ? "success" : "error"},
            // A script that drives the agent needs to correlate the record
            // with a session and to see how long the task took. Both were
            // missing, and both are in the shape callers already parse.
            {"session_id", session_id},
            {"duration_ms", static_cast<long long>(elapsed_seconds * 1000)},
            // SANITISED, because `dump()` throws on invalid UTF-8 and the
            // model's answer is not guaranteed clean — it carries whatever the
            // tools returned, including bytes from a file or a memory server.
            //
            // MEASURED: without this the binary ABORTED on a memory task with
            // `type_error.316: invalid UTF-8 byte at index 5922: 0x0A`, and the
            // only symptom in the harness was a missing JSON line — which read
            // as "the agent failed the task". A crash that looks like a wrong
            // answer is the worst failure shape there is.
            {"result", winnex::sanitise_utf8(result.final_text)},
            {"stop_reason", result.stop_reason},
            {"is_error", !result.completed},
            {"num_turns", result.turns},
            {"tool_calls", result.tool_calls},
            {"retries", result.retries},
            {"cost_usd", cost},
            {"usage", {{"input_tokens", result.usage.input_tokens},
                       {"output_tokens", result.usage.output_tokens},
                       {"cache_read_input_tokens", result.usage.cache_read_tokens}}},
        };
        if (result.context_stats.trimmed) {
            out["context"] = {{"messages_dropped", result.context_stats.messages_dropped},
                              {"tool_results_trimmed", result.context_stats.tool_results_trimmed}};
        }
        std::printf("%s\n", out.dump().c_str());
        // O container tem de morrer ANTES deste return.
        //
        // MEDIDO em 2026-11-15: cada execução com `--output-format stream-json`
        // deixava um container `winnex-<pid>-winnex-container-xxxx` vivo —
        // 83 acumulados em um dia, ~2,3 GB. A causa é esta linha: o return
        // saía da função antes do `container_stop` que a saída em texto e a
        // interativa executam (a comentário abaixo, "the interactive path
        // returns earlier and stops its own", era verdade para o interativo e
        // mentira para o stream-json).
        //
        // `container_stop` já é seguro com nome vazio (`if (name.empty())
        // return;`), então chamar aqui cobre também quem roda em modo device.
        winnex::container_stop(container_to_stop);
        return result.completed ? 0 : 1;
    }
    std::printf("\n── %s · %d turn(s) · %d tool(s) · US$ %.4f\n",
                result.completed ? "done" : "stopped", result.turns,
                result.tool_calls, cost);
    std::printf("   tokens: %lld new, %lld cache, %lld out\n",
                result.usage.input_tokens, result.usage.cache_read_tokens,
                result.usage.output_tokens);
    if (!session_id.empty()) {
        std::printf("   session '%s': %zu messages stored\n", session_id.c_str(),
                    state.messages.size() + result.messages.size() - state.messages.size());
    }

    if (result.hit_budget) {
        std::fprintf(stderr, "stop: budget of US$ %.4f reached\n", budget);
    }
    if (result.retries) {
        std::printf("   retries: %d\n", result.retries);
    }
    if (result.context_stats.trimmed) {
        std::printf("   context: %d message(s) dropped, %d result(s) trimmed\n",
                    result.context_stats.messages_dropped,
                    result.context_stats.tool_results_trimmed);
    }

    // The container is disposable, so it must not outlive the process. This
    // runs on the normal exit and on the failure exit below; the interactive
    // path returns earlier and stops its own.
    winnex::container_stop(container_to_stop);

    if (!result.completed) {
        std::fprintf(stderr, "stop: %s\n", result.stop_reason.c_str());
        return 1;
    }
    return 0;
}
