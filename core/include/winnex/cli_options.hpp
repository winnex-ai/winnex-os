// cli_options.hpp — what the command line asked for, as a type.
//
// WHY THIS EXISTS
// ---------------
// Measured 2026-11-19: `src/main.cpp` was 2170 lines, and `main()` alone
// occupied 2067 of them. Inside lived 80 local variables — the entire command
// line — and six different jobs: subcommands, boot, the agent loop, plan mode,
// the event report, and interactive mode.
//
// The size was not the problem. The absence of a CONTRACT was. `reset`,
// `--resume` and `--dry-run` were loose variables that each section read or
// failed to read depending on the path, and nothing stated which combinations
// were valid. The compiler could not help because there was no type.
//
// This is the shape any kernel gives its user space: the argument is
// translated ONCE, into a structure, and the rest of the system works with the
// structure. `parse_arguments` is the only place that sees `argv`; `Options`
// is the only thing the rest sees.
//
// WHAT THIS FILE DOES NOT DO
// --------------------------
// It does not validate combinations that need the system loaded (credential,
// foundation, mode). Those depend on state and live in `app/` — but the TYPE is
// the same one, so validation never needs a second copy of the request.
#pragma once

#include <string>
#include <vector>

#include "winnex/message.hpp"   // json, for describe_tool_call

namespace winnex {

// What to do. One command, not a pile of booleans: with seven `bool`s every
// combination is representable and none is refusable — including the ones that
// mean nothing.
enum class Command {
    Task,        // run one task (the default)
    Interactive, // no prompt, a terminal on both ends
    Key,         // credentials
    License,     // the licence
    Provider,    // providers
    Fleet,       // instances: the controller and everything below it
    Stick,       // build the bootable stick
    Environment, // bring an isolated environment up or down
    Stack,       // the service layer
    Help,
    Version,
};

const char* command_name(Command command);

struct Options {
    // --- what to run ------------------------------------------------------
    Command command = Command::Task;
    std::string prompt;

    // Sub-arguments that only one subcommand uses. They live here because the
    // parse has ONE owner; whoever is not that subcommand simply does not read
    // them.
    std::string subcommand;       // "key" / "license" / "provider" / "fleet" ...
    std::string subaction;        // "init" / "trust" / "list" / "clear" ...
    std::string subvalue;         // the name, the email, the path
    std::vector<std::string> subrest;

    // --- session ----------------------------------------------------------
    std::string session_id;
    bool resume = false;

    // --- model and protocol ----------------------------------------------
    std::string model_override;
    std::string protocol_override;
    double temperature = -1.0;    // <0: use the provider's default
    int max_turns = 0;            // 0: use the default
    double budget = 0.0;          // 0: no ceiling

    // --- tools and permission --------------------------------------------
    std::string allowed;
    std::string denied;
    std::string permission_mode;
    bool read_only = false;
    std::vector<std::string> extra_dirs;
    std::vector<std::string> mcp_configs;
    std::vector<std::string> plugin_dirs;
    std::string agents_source;
    std::string checkpoint_dir;
    int undo_turns = 0;

    // --- attachments ------------------------------------------------------
    std::vector<std::string> image_paths;
    std::vector<std::string> pdf_paths;
    //: `--anexo <caminho>`: a file the CLIENT already received and stored.
    //:
    //: It differs from `--image`/`--pdf`, which the engine reads and inlines
    //: into the first message. An `--anexo` is already on disk under the
    //: session's `anexos/`, and what the engine does with it is add it to the
    //: conversation's REGISTRY — the thing the panel and the attribution read.
    std::vector<std::string> anexo_paths;

    // --- ranking and attribution -----------------------------------------
    //: `--busca padrao|madhava`. The default is `padrao`, the historical
    //: behaviour. `madhava` ranks by exact cosine and proves the exclusion,
    //: but needs the query vector supplied by `--vetores`.
    std::string busca;
    //: `--vetores <arquivo>`: the flat float32 file the gateway's encoder
    //: writes — `[query][anexo 1][anexo 2]...`, each `--dim-vetor` floats,
    //: L2-normalised. The engine never renormalises: the contract is unit
    //: length, and normalising again would hide a vector that arrived wrong.
    std::string vetores;
    int dim_vetor = 0;

    // --- diagnostic routes: no model call, no tokens ----------------------
    //: These are the routes the gateway already calls. They exist so the
    //: panel, the memory ladder and the attribution have an owner in the
    //: engine; before them the gateway called flags this binary rejected and
    //: swallowed the `exit=2` into an empty result with status 200.
    bool listar_anexos = false;    //: the conversation's registry, as JSON
    bool resumo_anexos = false;    //: the attribution summary, as JSON
    bool medir_atribuicao = false; //: measure and PERSIST, as JSON
    bool escada = false;           //: the memory ladder, as JSON
    //: `--auditar [base]`: revalida a cadeia WORM e responde em JSON.
    //:
    //: ── POR QUE ESTE COMANDO EXISTE ────────────────────────────────────
    //:
    //: MEDIDO 2026-11-24: `Worm::verify()` estava implementado e testado, e
    //: NENHUMA rota do produto o chamava — só o teste. O `checklist.py` tinha
    //: uma SEGUNDA implementação da mesma regra em Python justamente porque
    //: não havia comando, com a nota de que "o dia em que elas divergirem é o
    //: dia em que uma está errada".
    //:
    //: Esta flag é o workload que faltava: o gateway a chama para decidir se
    //: PODE emitir um certificado, e o `checklist.py` a chama para saber se o
    //: invariante está verde. Uma regra, um dono.
    //:
    //: `auditar_base` vazio = a base padrão (`~/.winnex-agent/worm`).
    bool auditar = false;
    std::string auditar_base;
    //: `--orcamento-anexo`: quanto texto de anexo entra no prompt, em chars.
    //:
    //: ── POR QUE ESTE COMANDO EXISTE ────────────────────────────────────
    //:
    //: MEDIDO 2026-11-25, na auditoria de engenharia: o número 12.000 vivia
    //: em DOIS lugares que ninguém amarravа. O dono é
    //: `orcamento_texto_anexo()` em `src/anexos.cpp`; o gateway declarava
    //: `WINNEX_ANEXO_ORCAMENTO = int(os.getenv(...))` e **nunca lia a
    //: variável** — uma constante morta com um default que só coincidia por
    //: acaso com o do C++.
    //:
    //: O efeito prático: um operador que exportasse `WINNEX_ANEXO_ORCAMENTO`
    //: acreditava estar ajustando o orçamento, e o valor não mudava nada no
    //: gateway. O valor que valia era o compilado no binário.
    //:
    //: Esta rota faz o gateway PERGUNTAR em vez de guardar cópia. O número
    //: mora num lugar só, e a resposta já vem resolvida — com a variável de
    //: ambiente aplicada, que é o valor que o motor vai usar de fato.
    bool orcamento_anexo = false;
    //: `--prova-consulta <pergunta>`: a busca com o certificado do Madhava.
    //:
    //: É a rota que o §17 do TREE.md chamava de passo 3. Ela emite o ranking
    //: JUNTO com o `AuditCommitment` — quantos documentos a cota provou fora
    //: do top-K, contra que placar, e por qual rota a garantia vale.
    std::string prova_consulta;

    //: `--extrair-texto <arquivo>`: o texto do documento, em stdout.
    //:
    //: É o caminho de INGESTÃO da memória permanente: o gateway (ou a fila de
    //: vetorização) precisa do texto para dividir em chunks e embedar, e pedi-lo
    //: por uma execução de agente custaria turnos para uma operação determinística.
    std::string extrair_texto;

    //: `--extrair-texto-json <arquivo>`: o mesmo, com a ORIGEM da extração.
    //:
    //: POR QUE UMA SEGUNDA ROTA, E NÃO UM MODO DA PRIMEIRA
    //: ---------------------------------------------------
    //: `--extrair-texto` escreve o texto CRU em stdout, porque o consumidor
    //: dele é a fila de vetorização — que quer os bytes do documento, não um
    //: envelope JSON em volta deles. Um chamador que precisa saber DE ONDE o
    //: texto veio (camada do PDF, OCR, `strings`) lê isso em stderr, que é
    //: frágil por construção: stderr também carrega aviso, nota e erro, e
    //: separar um do outro é adivinhação.
    //:
    //: Esta rota devolve os dois num corpo só, com o estado explícito. Quem
    //: precisa do campo é justamente quem vai MOSTRAR ao usuário o quanto
    //: confiar no número — ver `site/app/escritorio.php` no outro repositório.
    //:
    //: O `limite` existe porque um PDF de 400 páginas lido por OCR custa
    //: minutos; o chamador que só quer os primeiros parágrafos o diz aqui.
    std::string extrair_texto_json;
    //: Teto de caracteres para `--extrair-texto-json`. 0 = sem teto (32 MB de
    //: sanidade, o mesmo limite de documento do motor).
    std::size_t extrair_texto_json_limite = 0;

    //: `--extrair-paginas A-B`: o intervalo 1-based a reconhecer.
    //:
    //: Zero em `extrair_pagina_de` significa "o documento inteiro". O
    //: chamador fatia porque é ele que sabe quanto tempo de requisição tem —
    //: ver o comentário da flag em `cli_options.cpp`.
    int extrair_pagina_de = 0;
    int extrair_pagina_ate = 0;

    // --- prompt -----------------------------------------------------------
    std::string system_prompt;
    std::string append_prompt;
    std::string settings_file;
    //: QUAL CONJUNTO DE PROMPT USAR, do `prompts.json` (2026-12-11).
    //:
    //: Vazio significa o `default` declarado no arquivo. Um nome que não existe
    //: é ERRO, não queda para o padrão: quem pediu um conjunto e recebeu outro
    //: sem saber é o defeito que esta opção existe para evitar.
    //:
    //: `--system-prompt` continua vencendo tudo: ele SUBSTITUI o corpo, seja
    //: qual for o conjunto escolhido.
    std::string prompt_set;

    // --- output -----------------------------------------------------------
    // An enum, not three booleans: `--output-format json` and
    // `--output-format stream-json` are states, not combinations.
    enum class Output { Text, Json, StreamJson } output = Output::Text;
    bool verbose = false;
    bool dry_run = false;

    // --- environment / stack ---------------------------------------------
    std::string environment_up_name;
    std::string environment_down_name;
    std::string environment_project;
    std::string environment_endpoint;
    std::string stack_up_file;
    std::string stack_down_name;
    std::string stack_status_name;
    std::string image_override;

    // --- plan mode --------------------------------------------------------
    bool plan_mode = false;
};

// THE ONLY PLACE THAT SEES `argv`.
//
// Returns the exit code when the parse has already decided the whole program
// (`--help`, a syntax error); returns -1 when there is work to do. That way the
// caller never has to repeat the distinction between "finished" and "continue".
int parse_arguments(int argc, char** argv, Options* options);

// The help. It lives next to the parse because it is the same contract seen
// from outside: a `--flag` that exists in the parse and not in the help is a
// bug in both.
void print_usage(const char* program);

// The subcommands that do not run a task: `key`, `license`, `provider`,
// `fleet`, `stick`. Returns -1 when none applies — the common case, and what
// lets the caller fall through to the task without knowing the list.
//
// They live in `cli_dispatch.cpp` and not here because they are five programs,
// with their own dependencies, that share one binary. The parse is one; the
// work is not.
int run_subcommand(int argc, char** argv);

// `--init`: this binary is PID 1. Returns -1 when the flag is absent (the
// common case) and the exit code when the boot ran.
//
// Boot does NOT return: it calls `execl("/bin/sh")` with the environment
// already created. It is the only path where the kernel starts the agent, and
// therefore the only one that shares no state with the rest — it was the first
// to leave `main.cpp`, by measurement rather than by symmetry.
int run_boot_if_init(int argc, char** argv);

// One tool call, as a sentence the operator can read.
//
// A tool name and the model's raw `input` go in; a phrase comes out. This is a
// pure function and lives in `app_report.cpp` because nothing in `main()`
// feeds it beyond `winnex::json` — the data-flow matrix said so before the
// move did.
//
// It returns Portuguese: that is the product's voice in the terminal, not the
// code's language. See the file header for why the exception is deliberate.
std::string describe_tool_call(const std::string& name, const json& input);

}  // namespace winnex
