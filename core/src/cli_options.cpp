// cli_options.cpp — the translation of `argv` into a type, performed once.
//
// THE PRINCIPLE, and it comes from the operating system rather than from
// project fashion: no kernel hands `argv` to its interior. User space
// translates the argument into a structure, and the rest of the system works
// with the structure. That is not aesthetics — it is what gives an error one
// place to live and gives the caller a contract the compiler can verify.
//
// BEFORE: 80 local variables inside `main()`. An `if` forgotten on one path
// left the default holding in silence, and nothing said which combinations
// were refused. AFTER: `parse_arguments` sees `argv`; everything else sees
// `Options`.
#include "winnex/cli_options.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace winnex {

const char* command_name(Command command) {
    switch (command) {
        case Command::Task: return "task";
        case Command::Interactive: return "interactive";
        case Command::Key: return "key";
        case Command::License: return "license";
        case Command::Provider: return "provider";
        case Command::Fleet: return "fleet";
        case Command::Stick: return "stick";
        case Command::Environment: return "environment";
        case Command::Stack: return "stack";
        case Command::Help: return "help";
        case Command::Version: return "version";
    }
    return "unknown";
}

namespace {

// A subcommand is recognised ONLY as the first argument and ONLY when it is a
// known word, so that `winnex-code "create a file"` stays a task and its text
// is never mistaken for a command. This is the same contract `main.cpp`
// already documented; it simply acquires an owner.
bool classify_first(const std::string& first, Command* command) {
    if (first == "key" || first == "credentials") { *command = Command::Key; return true; }
    if (first == "license" || first == "licence") { *command = Command::License; return true; }
    if (first == "provider" || first == "providers") { *command = Command::Provider; return true; }
    if (first == "fleet" || first == "machine") { *command = Command::Fleet; return true; }
    if (first == "stick") { *command = Command::Stick; return true; }
    if (first == "version" || first == "--version") { *command = Command::Version; return true; }
    if (first == "commands" || first == "help" || first == "--help" || first == "-h") {
        *command = Command::Help;
        return true;
    }
    return false;
}

}  // namespace

int parse_arguments(int argc, char** argv, Options* options) {
    if (argv == nullptr || options == nullptr) {
        return 2;
    }

    // --- the subcommand, before everything -------------------------------
    //
    // Before any flag because a subcommand consumes arguments on its own
    // terms: `winnex-code fleet trust build-box` and `winnex-code --verbose`
    // have different grammars, and mixing them into one loop would require
    // each branch to know where the other ends.
    if (argc >= 2) {
        const std::string first = argv[1];
        if (classify_first(first, &options->command) &&
            options->command != Command::Task &&
            options->command != Command::Help &&
            options->command != Command::Version) {
            options->subcommand = first;
            // The rest, uninterpreted: each subcommand knows what to do with
            // its arguments, and this file does not need to know.
            for (int i = 2; i < argc; ++i) {
                options->subrest.push_back(argv[i]);
            }
            if (!options->subrest.empty()) {
                options->subaction = options->subrest.front();
            }
            if (options->subrest.size() >= 2) {
                options->subvalue = options->subrest[1];
            }
            return -1;
        }
        if (options->command == Command::Help || options->command == Command::Version) {
            return -1;
        }
    }

    // --- the flags -------------------------------------------------------
    //
    // `value_of` aborts with 2 when the value is missing, as the previous code
    // did: a flag that requires a value and receives the end of the line is a
    // usage error, and treating it as "optional" would let `--model` with no
    // name run with the environment's model in silence.
    bool output_set = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            options->command = Command::Help;
            return -1;
        }
        // `--` encerra as opcoes: tudo depois e texto da tarefa. E o que a
        // mensagem de erro da flag desconhecida promete, e uma promessa que o
        // codigo nao cumpre e pior que nao prometer.
        if (arg == "--") {
            for (int resto = i + 1; resto < argc; ++resto) {
                if (options->prompt.empty()) {
                    options->prompt = argv[resto];
                } else {
                    options->prompt += " ";
                    options->prompt += argv[resto];
                }
            }
            break;
        }
        if (arg == "--dry-run") { options->dry_run = true; continue; }
        if (arg == "--resume") { options->resume = true; continue; }
        if (arg == "--verbose") { options->verbose = true; continue; }
        if (arg == "--plan") { options->plan_mode = true; continue; }
        if (arg == "--read-only") {
            options->read_only = true;
            options->allowed = "Read,Grep";
            continue;
        }

        auto value_of = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: %s needs a value\n", name);
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "--model") { options->model_override = value_of("--model"); continue; }
        if (arg == "--protocol") { options->protocol_override = value_of("--protocol"); continue; }
        if (arg == "--mcp-config") { options->mcp_configs.push_back(value_of("--mcp-config")); continue; }
        if (arg == "--plugin-dir") { options->plugin_dirs.push_back(value_of("--plugin-dir")); continue; }
        if (arg == "--agents") { options->agents_source = value_of("--agents"); continue; }
        if (arg == "--checkpoint") { options->checkpoint_dir = value_of("--checkpoint"); continue; }
        if (arg == "--undo") { options->undo_turns = 1; continue; }
        if (arg == "--rewind") { options->undo_turns = std::atoi(value_of("--rewind").c_str()); continue; }
        if (arg == "--add-dir") { options->extra_dirs.push_back(value_of("--add-dir")); continue; }
        if (arg == "--permission-mode") { options->permission_mode = value_of("--permission-mode"); continue; }
        if (arg == "--allowed") { options->allowed = value_of("--allowed"); continue; }
        if (arg == "--disallowed") { options->denied = value_of("--disallowed"); continue; }
        if (arg == "--container-image") { options->image_override = value_of("--container-image"); continue; }
        if (arg == "--environment-up") { options->environment_up_name = value_of("--environment-up"); continue; }
        if (arg == "--environment-down") { options->environment_down_name = value_of("--environment-down"); continue; }
        if (arg == "--environment-project") { options->environment_project = value_of("--environment-project"); continue; }
        if (arg == "--environment-endpoint") { options->environment_endpoint = value_of("--environment-endpoint"); continue; }
        if (arg == "--stack-up") { options->stack_up_file = value_of("--stack-up"); continue; }
        if (arg == "--stack-down") { options->stack_down_name = value_of("--stack-down"); continue; }
        if (arg == "--stack-status") { options->stack_status_name = value_of("--stack-status"); continue; }
        if (arg == "--image") { options->image_paths.push_back(value_of("--image")); continue; }
        if (arg == "--pdf") { options->pdf_paths.push_back(value_of("--pdf")); continue; }
        if (arg == "--anexo") { options->anexo_paths.push_back(value_of("--anexo")); continue; }
        if (arg == "--busca") { options->busca = value_of("--busca"); continue; }
        if (arg == "--vetores") { options->vetores = value_of("--vetores"); continue; }
        if (arg == "--dim-vetor") { options->dim_vetor = std::atoi(value_of("--dim-vetor").c_str()); continue; }
        // AS ROTAS DE DIAGNOSTICO QUE O GATEWAY JA CHAMAVA.
        //
        // MEDIDO 2026-11-21: `gateway.py` chamava `--listar-anexos`,
        // `--resumo-anexos`, `--medir-atribuicao` e `--escada`; nenhuma existia
        // neste binario. O `subprocess` voltava `exit=2`, o gateway capturava a
        // excecao e devolvia estrutura vazia COM STATUS 200 — o painel mostrava
        // "—" em todo anexo, o log de requests registrava sucesso, e a
        // funcionalidade estava ausente. Uma rota que nao pode rodar precisa
        // dizer isso, e nao devolver vazio com cara de zero.
        if (arg == "--listar-anexos") { options->listar_anexos = true; continue; }
        if (arg == "--resumo-anexos") { options->resumo_anexos = true; continue; }
        if (arg == "--medir-atribuicao") { options->medir_atribuicao = true; continue; }
        if (arg == "--escada") { options->escada = true; continue; }
        // `--auditar [base]`: revalida a cadeia e responde JSON.
        //
        // A base é OPCIONAL e vem como o argumento seguinte, se ele não for uma
        // flag. O `--auditar` sozinho usa `~/.winnex-agent/worm`, que é onde o
        // agente escreve. O gateway passa a base explicitamente para poder
        // auditar a cadeia que ele vai assinar, e não uma cópia.
        if (arg == "--auditar") {
            options->auditar = true;
            continue;
        }
        if (arg.rfind("--auditar-base=", 0) == 0) {
            options->auditar = true;
            options->auditar_base = arg.substr(std::strlen("--auditar-base="));
            continue;
        }
        // `--orcamento-anexo`: o teto de texto de anexo, como JSON.
        //
        // O gateway chama esta rota em vez de guardar uma segunda cópia do
        // número — ver a nota em `cli_options.hpp` e a §36.4 do TREE.md.
        if (arg == "--orcamento-anexo") {
            options->orcamento_anexo = true;
            continue;
        }
        // `--prova-consulta <pergunta>`: a busca com o certificado do Madhava.
        if (arg == "--prova-consulta") {
            options->prova_consulta = value_of("--prova-consulta");
            continue;
        }
        // `--extrair-texto <arquivo>`: o texto de um documento, como DADO.
        //
        // MEDIDO 2026-11-21: o motor sabe extrair texto de PDF, Office, ZIP e
        // imagem (`texto_extraido_cacheado`), mas nenhuma flag devolvia o
        // resultado — o `--pdf` só o inlinava numa mensagem. A memória
        // permanente precisa do texto cru para vetorizar, e pedi-lo por uma
        // execução de agente custaria turnos e modelo para uma operação que é
        // determinística.
        //
        // Sem modelo, sem container, sem chave de API: ler o arquivo e escrever
        // o texto em stdout. É a metade que faltava do caminho de ingestão.
        if (arg == "--extrair-texto") { options->extrair_texto = value_of("--extrair-texto"); continue; }
        // `--extrair-texto-json <arquivo>`: o texto E a origem, num corpo só.
        //
        // A rota crua acima joga a origem em stderr, onde ela se confunde com
        // aviso e erro. Quem vai MOSTRAR ao usuário "lido por OCR" precisa do
        // campo, e adivinhar por texto de log não é contrato.
        if (arg == "--extrair-texto-json") {
            options->extrair_texto_json = value_of("--extrair-texto-json");
            continue;
        }
        if (arg == "--extrair-limite") {
            const long n = std::atol(value_of("--extrair-limite").c_str());
            options->extrair_texto_json_limite =
                n > 0 ? static_cast<std::size_t>(n) : 0;
            continue;
        }
        // `--extrair-paginas A-B`: o intervalo 1-based a reconhecer.
        //
        // ── POR QUE O CHAMADOR FATIA, E NÃO O MOTOR ──────────────────────
        //
        // MEDIDO 2026-12-04: um CNIS digitalizado de 8 páginas leva 165 s para
        // ser lido inteiro — ~20 s por página, e cada página custa um prefill
        // de visão. O PHP da hospedagem tem 180 s de `max_execution_time`, e o
        // proxy tem outros tantos. Um documento de 12 páginas não cabe em
        // requisição nenhuma, e o usuário vê "o assistente não respondeu".
        //
        // A leitura inteira numa chamada nunca caberia; fatiada, cabe. E o
        // chamador é quem sabe quanto tempo tem — o motor não sabe se está
        // falando com um PHP de 180 s ou com um daemon sem prazo.
        //
        // Sem esta flag, o comportamento é o de sempre: o documento inteiro.
        if (arg == "--extrair-paginas") {
            const std::string faixa = value_of("--extrair-paginas");
            const std::size_t traco = faixa.find('-');
            if (traco != std::string::npos) {
                const long a = std::atol(faixa.substr(0, traco).c_str());
                const long b = std::atol(faixa.substr(traco + 1).c_str());
                if (a > 0 && b >= a) {
                    options->extrair_pagina_de = static_cast<int>(a);
                    options->extrair_pagina_ate = static_cast<int>(b);
                }
            } else {
                const long a = std::atol(faixa.c_str());
                if (a > 0) {
                    options->extrair_pagina_de = static_cast<int>(a);
                    options->extrair_pagina_ate = static_cast<int>(a);
                }
            }
            continue;
        }
        if (arg == "--system-prompt") { options->system_prompt = value_of("--system-prompt"); continue; }
        if (arg == "--append-system-prompt") { options->append_prompt = value_of("--append-system-prompt"); continue; }
        // O CONJUNTO DE PROMPT, ESCOLHIDO POR NOME (2026-12-11). O corpo do
        // prompt deixou de ser constante no binário: ver `prompts.hpp`.
        if (arg == "--prompt-set") { options->prompt_set = value_of("--prompt-set"); continue; }
        if (arg == "--settings") { options->settings_file = value_of("--settings"); continue; }
        if (arg == "--max-turns") { options->max_turns = std::atoi(value_of("--max-turns").c_str()); continue; }
        if (arg == "--temperature") { options->temperature = std::atof(value_of("--temperature").c_str()); continue; }
        if (arg == "--max-budget-usd") { options->budget = std::atof(value_of("--max-budget-usd").c_str()); continue; }
        if (arg == "--session") { options->session_id = value_of("--session"); continue; }
        if (arg == "--output-format") {
            const std::string format = value_of("--output-format");
            if (format == "json") {
                options->output = Options::Output::Json;
            } else if (format == "stream-json") {
                options->output = Options::Output::StreamJson;
            } else if (format == "text") {
                options->output = Options::Output::Text;
            } else {
                // AN UNKNOWN FORMAT IS AN ERROR, NOT A DEFAULT.
                //
                // The previous code compared `output_format == "json"` in two
                // places and fell through to text for everything else — so
                // `--output-format jsom` (a typo) produced readable text for a
                // consumer waiting on JSON, and the symptom showed up far from
                // the error. Refusing is cheaper than debugging.
                std::fprintf(stderr,
                             "error: --output-format \"%s\" is not a format. "
                             "Accepted: text, json, stream-json\n",
                             format.c_str());
                return 2;
            }
            output_set = true;
            continue;
        }

        // AN UNKNOWN FLAG IS A REFUSAL, NOT A WORD OF THE PROMPT.
        //
        // MEASURED 2026-11-19: `gateway.py:7555` passes `--busca`, `--vetores`,
        // `--dim-vetor` and `--anexo` to this binary, and NONE of them existed
        // here. They fell through to the line below and became part of the
        // task text — so the model received
        //
        //     "--busca madhava --vetores /tmp/x.vec diga ok"
        //
        // as its instruction and spent turns exploring the filesystem looking
        // for a flag it was told to run. Measured on the same task:
        //
        //     with  --busca madhava : 3 turns, 2 tool calls
        //     without               : 1 turn,  0 tool calls
        //
        // The old `main.cpp` had the same single line and the same defect, so
        // this is not a regression — it is the reason the gateway's flags were
        // never noticed. A misspelled flag on a person's command line was
        // equally silent: `--modle x` ran a task with "--modle x" as the task.
        //
        // A leading `--` that reaches here matched no known option, so it is a
        // usage error. Text after `--` is still a prompt, and `-` alone is
        // still stdin-shaped input; only the unknown-option case is refused.
        if (arg.size() >= 2 && arg[0] == '-' && arg[1] == '-') {
            std::fprintf(stderr,
                         "error: %s is not an option this build accepts.\n"
                         "Run `winnex-code --help` for the list. If the flag was\n"
                         "meant as text, put it after `--`.\n",
                         arg.c_str());
            return 2;
        }

        // What remains is the task text. Several arguments form one prompt,
        // because `winnex-code write a test` without quotes is normal use.
        if (options->prompt.empty()) {
            options->prompt = arg;
        } else {
            options->prompt += " " + arg;
        }
    }

    (void)output_set;

    // --- the command, when no subcommand decided it ----------------------
    if (options->command == Command::Task) {
        if (!options->environment_up_name.empty() || !options->environment_down_name.empty()) {
            options->command = Command::Environment;
        } else if (!options->stack_up_file.empty() || !options->stack_down_name.empty() ||
                   !options->stack_status_name.empty()) {
            options->command = Command::Stack;
        }
    }
    return -1;
}

void print_usage(const char* program) {
    const char* name = (program != nullptr && *program != '\0') ? program : "winnex";
    std::printf(
        "%s — an agent that runs on your machine\n"
        "\n"
        "usage:\n"
        "  %s \"<task>\"            run one task\n"
        "  %s                     interactive\n"
        "  %s --dry-run \"<task>\"  show what would run, execute nothing\n"
        "  %s --help               this message\n"
        "\n"
        "options that change what runs:\n"
        "  --mcp-config <file>         connect an MCP server (repeatable)\n"
        "  --plugin-dir <dir>          load plugin .so files from a directory\n"
        "  --agents <json|file>        roles the model may delegate to\n"
        "  --checkpoint <dir>          record file changes so a turn can be undone\n"
        "  --undo                      restore the files to before the last turn\n"
        "  --rewind <n>                restore the files to before turn n\n"
        "  --model <name>              override the model\n"
        "  --protocol anthropic|openai  the wire format. \"openai\" uses\n"
        "                              /chat/completions, where the prompt cache\n"
        "                              actually happens (measured 10,6x cheaper).\n"
        "                              Inferred from the provider when omitted.\n"
        "  --temperature <0..2>        omit to use the provider's default\n"
        "  --max-turns <n>             stop after n round-trips (default 40)\n"
        "  --max-budget-usd <amount>   stop before exceeding this (0 disables)\n"
        "  --allowed a,b / --disallowed a,b   which tools may run\n"
        "  --read-only                 Read and Grep only\n"
        "  --add-dir <dir>             allow a subtree outside the working dir\n"
        "  --container-image <name>    image for container mode (default winnex-code-cpp:xy)\n"
        "  --plan                      explore and write a plan, then stop\n"
        "  --image <file>              attach an image to the first message (repeatable)\n"
        "  --pdf <file>                attach a PDF to the first message (repeatable)\n"
        "  --anexo <file>              add a stored file to the conversation's registry\n"
        "  --busca padrao|madhava      ranking method for attachments (default padrao)\n"
        "  --vetores <file> --dim-vetor <n>   query + per-attachment vectors, float32\n"
        "\n"
        "diagnostics, no model call and no tokens:\n"
        "  --listar-anexos             the conversation's attachment registry, as JSON\n"
        "  --resumo-anexos             the attribution summary, as JSON\n"
        "  --medir-atribuicao          measure and persist the shares (needs --vetores)\n"
        "  --escada                    the memory ladder for $WNNEX_ESCADA_QUERY\n"
        "  --extrair-texto <file>      the document's text on stdout, no model\n"
        "  --extrair-texto-json <file> the text AND how it was obtained, as JSON\n"
        "  --extrair-limite <chars>    cap the text returned by the JSON route\n"
        "\n"
        "  --system-prompt <text>      replace the built-in prompt\n"
        "  --append-system-prompt <text>  add to whatever prompt is in effect\n"
        "  --prompt-set <name>         which set from prompts.json (default:"
        " the file's \"default\")\n"
        "  --output-format text|json|stream-json   machine-readable result\n"
        "  --session <id> / --resume   keep and continue a session\n"
        "  --verbose                   show what the agent is doing\n"
        "\n",
        name, name, name, name, name);
}

}  // namespace winnex
