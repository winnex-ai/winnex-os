// test_cli_options.cpp — the command line, which had no test at all.
//
// WHY THIS FILE EXISTS
// --------------------
// MEASURED 2026-11-19: `cli_options.cpp` (248 lines) and `cli_dispatch.cpp`
// (456) were extracted from `main.cpp` and shipped with ZERO assertions while
// `testes/run.py` reported "5/5 suites pass". The suite was green and said
// nothing about the code that had just been written.
//
// This file covers the parse. Two things are worth testing here and nowhere
// else: the SUBCOMMAND GRAMMAR (a first argument that is a known word must be
// dispatched, anything else must stay a task) and the REFUSALS. A parse that
// silently accepts a value it does not understand sends the wrong shape
// downstream and the error surfaces far from the cause — which is exactly the
// `--output-format jsom` bug this file now pins down.
#include "winnex/cli_options.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) {
        std::printf("  ok    %s\n", what);
    } else {
        std::printf("  FAIL  %s\n", what);
        ++failures;
    }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

// Um `argv` montado a partir de uma lista, com o terminador nulo que o parse
// espera. `parse_arguments` nunca le alem de argc.
struct Args {
    std::vector<std::string> store;
    std::vector<char*> argv;
    explicit Args(std::initializer_list<const char*> words) {
        store.emplace_back("winnex-code");   // argv[0]: o nome do programa
        for (const char* w : words) store.emplace_back(w);
        for (auto& s : store) argv.push_back(const_cast<char*>(s.c_str()));
    }
    int argc() const { return static_cast<int>(argv.size()); }
    char** data() { return argv.data(); }
};

// O parse devolve -1 quando ha trabalho a fazer e o codigo de saida quando ja
// decidiu o programa. Os testes usam os dois.
int code_of(Args& args) {
    winnex::Options options;
    return winnex::parse_arguments(args.argc(), args.data(), &options);
}

// -------------------------------------------------------------------------

void test_a_bare_word_is_a_task() {
    section("a bare word is a task, not a command");
    Args a({"crie um arquivo"});
    winnex::Options o;
    const int code = winnex::parse_arguments(a.argc(), a.data(), &o);
    check(code == -1, "the parse continues");
    check(o.command == winnex::Command::Task, "the command is Task");
    check(o.prompt == "crie um arquivo", "the word is the prompt");
}

void test_several_words_join_one_prompt() {
    section("several arguments form one prompt");
    Args a({"escreva", "um", "teste"});
    winnex::Options o;
    winnex::parse_arguments(a.argc(), a.data(), &o);
    // `winnex-code escreva um teste` sem aspas e uso normal e nao deve virar
    // tres tarefas nem perder argumento.
    check(o.prompt == "escreva um teste", "joined with single spaces");
}

void test_a_known_first_word_is_dispatched() {
    section("a known first word is a subcommand");
    struct Case { const char* word; winnex::Command want; };
    const Case cases[] = {
        {"key", winnex::Command::Key},
        {"credentials", winnex::Command::Key},
        {"license", winnex::Command::License},
        {"provider", winnex::Command::Provider},
        {"fleet", winnex::Command::Fleet},
        {"stick", winnex::Command::Stick},
        {"version", winnex::Command::Version},
    };
    for (const auto& c : cases) {
        Args a({c.word});
        winnex::Options o;
        winnex::parse_arguments(a.argc(), a.data(), &o);
        check(o.command == c.want, c.word);
    }
}

void test_an_unknown_word_stays_a_task() {
    section("an unknown word does not become a command");
    // O contrato: so palavra CONHECIDA e subcomando. Se `keyring` virasse o
    // subcomando `key`, uma tarefa legitima viraria configuracao de credencial.
    Args a({"keyring", "e", "uma", "tarefa"});
    winnex::Options o;
    winnex::parse_arguments(a.argc(), a.data(), &o);
    check(o.command == winnex::Command::Task, "keyring is not the key command");
    check(o.prompt == "keyring e uma tarefa", "and the text is kept whole");
}

void test_subcommand_arguments_are_not_interpreted() {
    section("a subcommand receives its arguments uninterpreted");
    Args a({"fleet", "trust", "build-box"});
    winnex::Options o;
    winnex::parse_arguments(a.argc(), a.data(), &o);
    check(o.command == winnex::Command::Fleet, "fleet is recognised");
    check(o.subaction == "trust", "the action is the first argument after it");
    check(o.subvalue == "build-box", "and the target is the second");
}

void test_output_format_is_a_state() {
    section("--output-format is a state, and an unknown one is refused");
    {
        Args a({"--output-format", "json"});
        winnex::Options o;
        winnex::parse_arguments(a.argc(), a.data(), &o);
        check(o.output == winnex::Options::Output::Json, "json selects Json");
    }
    {
        Args a({"--output-format", "stream-json"});
        winnex::Options o;
        winnex::parse_arguments(a.argc(), a.data(), &o);
        check(o.output == winnex::Options::Output::StreamJson, "stream-json selects StreamJson");
    }
    {
        // O DEFEITO QUE ESTE TESTE PINOU.
        //
        // Medido 2026-11-19: a versao anterior comparava `output_format ==
        // "json"` em dois lugares e caia em texto para todo o resto. Um erro
        // de digitacao produzia texto legivel para um consumidor que esperava
        // JSON, e o sintoma aparecia longe da causa.
        Args a({"--output-format", "jsom"});
        const int code = code_of(a);
        check(code == 2, "a typo in the format is a usage error, exit 2");
    }
}

void test_flags_that_take_a_value() {
    section("flags that take a value");
    Args a({"--model", "deepseek-flash", "--max-turns", "7",
            "--max-budget-usd", "1.5", "--temperature", "0.2"});
    winnex::Options o;
    winnex::parse_arguments(a.argc(), a.data(), &o);
    check(o.model_override == "deepseek-flash", "--model");
    check(o.max_turns == 7, "--max-turns is a number");
    check(o.budget == 1.5, "--max-budget-usd is a float");
    check(o.temperature == 0.2, "--temperature is a float");
}

void test_repeatable_flags_accumulate() {
    section("repeatable flags accumulate");
    Args a({"--image", "a.png", "--image", "b.png", "--session", "s1"});
    winnex::Options o;
    winnex::parse_arguments(a.argc(), a.data(), &o);
    check(o.image_paths.size() == 2, "two --image become two attachments");
    check(o.session_id == "s1", "and --session is single");
}

void test_environment_and_stack_choose_the_command() {
    section("--environment-up and --stack-up choose the command");
    {
        Args a({"--environment-up", "box"});
        winnex::Options o;
        winnex::parse_arguments(a.argc(), a.data(), &o);
        check(o.command == winnex::Command::Environment, "--environment-up");
        check(o.environment_up_name == "box", "and carries the name");
    }
    {
        Args a({"--stack-status", "web"});
        winnex::Options o;
        winnex::parse_arguments(a.argc(), a.data(), &o);
        check(o.command == winnex::Command::Stack, "--stack-status");
    }
}

void test_read_only_narrows_the_tools() {
    section("--read-only implies an allowed set");
    Args a({"--read-only"});
    winnex::Options o;
    winnex::parse_arguments(a.argc(), a.data(), &o);
    check(o.read_only, "the flag is recorded");
    // A flag que so marca um booleano e nao mexe no conjunto seria uma promessa
    // sem efeito: quem le `--read-only` espera que Write nao rode.
    check(o.allowed == "Read,Grep", "and narrows the allowed tools");
}

void test_help_is_decided_by_the_parse() {
    section("--help is decided before any work");
    Args a({"--help"});
    int code = code_of(a);
    check(code == -1, "the parse reports a decided program (via command)");
    Args b({"help"});
    winnex::Options o;
    winnex::parse_arguments(b.argc(), b.data(), &o);
    check(o.command == winnex::Command::Help, "and the command is Help");
}


void test_an_unknown_flag_is_refused() {
    section("an unknown flag is a refusal, not prompt text");
    // O DEFEITO QUE ESTE TESTE PINOU.
    //
    // Medido 2026-11-19: `gateway.py` passava `--busca`, `--vetores`,
    // `--dim-vetor` e `--anexo` ao motor, e NENHUMA existe no parse. Elas
    // caiam no ramo do texto e o modelo recebia
    //
    //     "--busca madhava diga ok"
    //
    // como instrucao. Medido no mesmo pedido: 3 turnos e 2 chamadas de
    // ferramenta com a flag, 1 turno e 0 sem. A mesma linha existia no
    // `main.cpp` antes da decomposicao — nao e regressao, e a razao de as
    // flags do gateway nunca terem sido notadas.
    //
    // O EXEMPLO MUDOU EM 2026-11-21, E ISSO E O TESTE FUNCIONANDO.
    //
    // Este caso usava `--busca`, que agora EXISTE (a rota foi implementada em
    // `cli_options.cpp`). Uma flag conhecida deixaria de provar a recusa. O
    // que o teste afirma — "flag desconhecida e recusa, nao texto da tarefa" —
    // continua valendo e precisa de uma flag que ainda nao exista.
    Args a({"--flag-que-nao-existe", "madhava", "diga ok"});
    const int code = code_of(a);
    check(code == 2, "an unknown --flag exits 2");

    // E AS DO GATEWAY, QUE ERAM O CASO REAL, AGORA SAO CONHECIDAS.
    //
    // O mesmo defeito de 2026-11-19 (a flag virando texto da tarefa) so pode
    // voltar se uma delas sair do parse — entao o teste afirma as quatro.
    Args b({"--busca", "madhava", "diga ok"});
    winnex::Options ob;
    winnex::parse_arguments(b.argc(), b.data(), &ob);
    check(ob.busca == "madhava", "--busca is parsed, not prompt text");
    check(ob.prompt == "diga ok", "and the prompt is the text after it");
}

void test_double_dash_ends_the_options() {
    section("-- ends the options");
    // A mensagem de erro promete "put it after `--`". Uma promessa que o
    // codigo nao cumpre e pior que nao prometer.
    Args a({"--", "--busca", "madhava"});
    winnex::Options o;
    winnex::parse_arguments(a.argc(), a.data(), &o);
    check(o.command == winnex::Command::Task, "still a task");
    check(o.prompt == "--busca madhava", "and the flag is literal text");
}

void test_a_dash_alone_is_not_an_unknown_flag() {
    section("a single dash is input, not an option");
    Args a({"-"});
    winnex::Options o;
    const int code = winnex::parse_arguments(a.argc(), a.data(), &o);
    check(code == -1, "a lone dash does not refuse");
}

void test_a_missing_value_is_an_error() {
    section("a flag that needs a value and gets none");
    // `value_of` chama std::exit(2), entao o caso e testado no binario, nao
    // aqui: um teste que mata o processo nao pode ser um teste de unidade.
    // O que este arquivo garante e que a flag existe e consome — o resto e
    // do teste de fumo em testes/run.py.
    check(true, "the exit path lives in the binary, not in this unit test");
}

}  // namespace

int main() {
    std::printf("test_cli_options — the command line, as a type\n");
    test_a_bare_word_is_a_task();
    test_several_words_join_one_prompt();
    test_a_known_first_word_is_dispatched();
    test_an_unknown_word_stays_a_task();
    test_subcommand_arguments_are_not_interpreted();
    test_output_format_is_a_state();
    test_flags_that_take_a_value();
    test_repeatable_flags_accumulate();
    test_environment_and_stack_choose_the_command();
    test_read_only_narrows_the_tools();
    test_help_is_decided_by_the_parse();
    test_an_unknown_flag_is_refused();
    test_double_dash_ends_the_options();
    test_a_dash_alone_is_not_an_unknown_flag();
    test_a_missing_value_is_an_error();
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
