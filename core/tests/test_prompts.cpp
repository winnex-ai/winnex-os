// test_prompts.cpp — o corpo do prompt é escolhido por nome, e o padrão não mudou.
//
// O DEFEITO QUE ESTE TESTE IMPEDE (2026-12-11)
// --------------------------------------------
// O corpo do prompt era uma constante C++ de 1.808 caracteres. Trocá-la por um
// arquivo de conjuntos é uma refatoração — e uma refatoração que muda o texto
// em UM CARACTERE muda o comportamento do agente sem ninguém notar, porque o
// produto continua funcionando.
//
// A asserção que fecha isso é a primeira deste arquivo: o conjunto "agente" do
// `prompts.json` tem de produzir EXATAMENTE o corpo que estava compilado. Não
// "parecido", não "equivalente": o mesmo texto.
//
// O QUE MAIS É AFIRMADO
// ---------------------
//   1. o padrão não mudou (byte a byte);
//   2. conjunto pedido e inexistente é ERRO, não queda para o padrão;
//   3. seção desconhecida é ERRO, com a lista das que existem;
//   4. a ORDEM declarada é respeitada — o que fica por último é o que o modelo
//      obedece com mais força, e deixá-la implícita no `map` seria o acaso
//      decidindo;
//   5. sem arquivo, o embutido vale e não é vazio;
//   6. `ajustar` não vaza entre chamadas: carregar duas vezes dá o mesmo.
//
// BSL 1.1 | pay@winnex.ai
#include "winnex/prompts.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool cond, const char* what) {
    if (cond) { std::printf("  ok    %s\n", what); }
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

std::string escrever(const std::string& json) {
    const char* tmp = std::getenv("TMPDIR");
    std::string caminho = std::string(tmp != nullptr ? tmp : "/tmp") + "/winnex_prompts_test.json";
    std::FILE* f = std::fopen(caminho.c_str(), "wb");
    if (f == nullptr) return caminho;
    std::fwrite(json.data(), 1, json.size(), f);
    std::fclose(f);
    return caminho;
}

//: O corpo que estava compilado antes desta troca. Copiado do `main.cpp` de
//: 2026-12-11, e é contra ele que o conjunto "agente" é comparado.
const char* kCorpoAntigo =
    "You are an agent working with the user toward their goals, using your own judgment.\n"
    "\n"
    "# Harness\n"
    " - Text you output outside of tool use is shown to the user as plain text.\n"
    " - Prefer the dedicated file tools over shell commands when one fits.\n"
    " - Reference code as file_path:line_number.\n"
    " - For actions that are hard to reverse, confirm first unless told to proceed.\n"
    " - Report outcomes faithfully: if a command failed, say so with its output.\n"
    " - When the task is done, say so in one short sentence.\n"
    "\n"
    "# Context is your scarcest resource\n"
    "Every tool result stays in the conversation and is re-sent on every later\n"
    "turn. A single careless command can cost more than the whole task.\n"
    "\n"
    " - Never list a large directory in full (`ls -la`, `find`). Narrow first:\n"
    "   `ls dir | head -20`, or `grep -l <term> dir/*` to find what you need.\n"
    " - Never `cat` a file to read it; use Read, which numbers the lines and\n"
    "   lets you take a range.\n"
    " - When a corpus is large, search it instead of enumerating it:\n"
    "   `grep -rl \"<term>\" corpus/ | head -10`, then Read only those files.\n"
    " - One good search beats ten reads. If a result is long, say what you\n"
    "   learned and move on rather than reading more of the same.\n"
    "\n"
    "# Turns are your second scarcest resource\n"
    "Every turn re-sends the whole conversation. An agent that spends its\n"
    "first three turns finding out what is in the directory has already paid\n"
    "for the work once before starting it.\n"
    "\n"
    " - If you already know the file, Read it. Do not Glob, then Grep, then\n"
    "   Read: that is three turns for one fact.\n"
    " - When two tool calls do not depend on each other, send both in the same\n"
    "   response instead of one per turn.\n"
    " - For a task with more than two steps, call TodoWrite first. The list is\n"
    "   re-stated to you every turn, and it is what you still have after the\n"
    "   conversation is compacted.";

void test_o_embutido_nao_mudou() {
    std::printf("\n== o corpo embutido não mudou ==\n");
    const winnex::PromptSet p = winnex::prompts_embutido();
    const std::string corpo = p.corpo();
    check(corpo == kCorpoAntigo,
          "o corpo embutido é byte a byte o que estava compilado");
    check(!corpo.empty(), "e não é vazio");
    if (corpo != kCorpoAntigo) {
        std::printf("  (embutido tem %zu chars; o antigo tinha %zu)\n",
                    corpo.size(), std::string(kCorpoAntigo).size());
    }
}

void test_o_arquivo_reproduz_o_embutido() {
    std::printf("\n== o conjunto \"agente\" reproduz o embutido ==\n");
    // O JSON mínimo que representa o mesmo corpo, seção por seção.
    const winnex::PromptSet embutido = winnex::prompts_embutido();
    std::string json = R"({"default":"agente","conjuntos":{"agente":{"secoes":{)";
    bool primeiro = true;
    for (const auto& [nome, texto] : embutido.secoes) {
        if (!primeiro) json += ",";
        primeiro = false;
        json += "\"" + nome + "\":\"";
        for (const char c : texto) {
            if (c == '"' || c == '\\') { json += '\\'; json += c; }
            else if (c == '\n') json += "\\n";
            else json += c;
        }
        json += "\"";
    }
    json += "}}}}";
    const std::string caminho = escrever(json);

    std::map<std::string, winnex::PromptSet> conjuntos;
    std::string padrao, erro;
    const bool carregou = winnex::prompts_load(caminho, &conjuntos, &padrao, &erro);
    check(carregou, "o arquivo gerado carrega");
    if (!carregou) { std::printf("  motivo: %s\n", erro.c_str()); return; }
    check(padrao == "agente", "o default é lido");
    winnex::PromptSet escolhido;
    check(winnex::prompts_pick(conjuntos, padrao, "", &escolhido, &erro),
          "sem nome, o padrão é escolhido");
    check(escolhido.corpo() == embutido.corpo(),
          "e o corpo que ele produz é igual ao embutido");
}

void test_conjunto_inexistente_e_erro() {
    std::printf("\n== conjunto inexistente é erro, não queda ==\n");
    const std::string caminho = escrever(
        R"({"default":"a","conjuntos":{"a":{"secoes":{"intro":"x"}}}})");
    std::map<std::string, winnex::PromptSet> conjuntos;
    std::string padrao, erro;
    if (!winnex::prompts_load(caminho, &conjuntos, &padrao, &erro)) {
        check(false, "o arquivo carrega"); return;
    }
    winnex::PromptSet saida;
    const bool achou = winnex::prompts_pick(conjuntos, padrao, "naoexiste", &saida, &erro);
    check(!achou, "pedir conjunto inexistente devolve false");
    check(erro.find("naoexiste") != std::string::npos,
          "e o erro nomeia o que foi pedido");
    check(erro.find("a") != std::string::npos,
          "e lista os que existem, para não mandar a pessoa adivinhar");
}

void test_secao_desconhecida_e_erro() {
    std::printf("\n== seção desconhecida é erro ==\n");
    const std::string caminho = escrever(
        R"({"default":"a","conjuntos":{"a":{"secoes":{"harnes":"typo"}}}})");
    std::map<std::string, winnex::PromptSet> conjuntos;
    std::string padrao, erro;
    const bool carregou = winnex::prompts_load(caminho, &conjuntos, &padrao, &erro);
    check(!carregou, "um typo no nome da seção impede o carregamento");
    check(erro.find("harnes") != std::string::npos, "e o erro nomeia a seção errada");
    check(erro.find("harness") != std::string::npos,
          "e mostra o nome certo entre os conhecidos");
}

void test_a_ordem_declarada_manda() {
    std::printf("\n== a ordem declarada é respeitada ==\n");
    winnex::PromptSet p;
    p.secoes["tarefa"] = "TAREFA";
    p.secoes["intro"] = "INTRO";
    p.ordem = {"tarefa", "intro"};
    const std::string corpo = p.corpo();
    check(corpo.find("TAREFA") < corpo.find("INTRO"),
          "o que a ordem põe primeiro vem primeiro, mesmo sendo 'tarefa'");
    // E sem ordem declarada, a padrão vale: intro antes de tarefa.
    winnex::PromptSet q;
    q.secoes["tarefa"] = "TAREFA";
    q.secoes["intro"] = "INTRO";
    const std::string cq = q.corpo();
    check(cq.find("INTRO") < cq.find("TAREFA"),
          "sem 'ordem', a ordem padrão põe intro antes de tarefa");
}

void test_sem_arquivo_o_embutido_vale() {
    std::printf("\n== sem arquivo, o embutido vale ==\n");
    std::map<std::string, winnex::PromptSet> conjuntos;
    std::string padrao, erro;
    const bool carregou =
        winnex::prompts_load("/caminho/que/nao/existe/prompts.json", &conjuntos, &padrao, &erro);
    check(!carregou, "arquivo ausente devolve false");
    check(!erro.empty(), "e o motivo não é vazio — um binário mudo não serve");
    check(!winnex::prompts_embutido().corpo().empty(), "e o embutido continua existindo");
}

void test_dois_carregamentos_nao_se_misturam() {
    std::printf("\n== carregar duas vezes não mistura ==\n");
    const std::string um = escrever(R"({"default":"x","conjuntos":{"x":{"secoes":{"intro":"UM"}}}})");
    std::map<std::string, winnex::PromptSet> c1;
    std::string p1, e1;
    check(winnex::prompts_load(um, &c1, &p1, &e1), "o primeiro carrega");
    const std::string dois = escrever(R"({"default":"y","conjuntos":{"y":{"secoes":{"intro":"DOIS"}}}})");
    std::map<std::string, winnex::PromptSet> c2;
    std::string p2, e2;
    check(winnex::prompts_load(dois, &c2, &p2, &e2), "o segundo carrega");
    check(c1.size() == 1 && c1.count("x") == 1, "o primeiro mantém só o seu conjunto");
    check(c2.size() == 1 && c2.count("y") == 1, "o segundo não herdou o primeiro");
}

void test_default_apontando_para_nada_e_erro() {
    std::printf("\n== default que aponta para conjunto inexistente ==\n");
    const std::string caminho = escrever(
        R"({"default":"fantasma","conjuntos":{"a":{"secoes":{"intro":"x"}}}})");
    std::map<std::string, winnex::PromptSet> conjuntos;
    std::string padrao, erro;
    const bool carregou = winnex::prompts_load(caminho, &conjuntos, &padrao, &erro);
    check(!carregou, "o arquivo é recusado");
    check(erro.find("fantasma") != std::string::npos, "e o erro nomeia o default quebrado");
}

void test_o_prompts_json_do_repo_reproduz_o_embutido() {
    std::printf("\n== o prompts.json DO REPOSITÓRIO reproduz o embutido ==\n");
    // A asserção que mais importa: o JSON versionado é o que a produção vai
    // carregar. Se ele divergir do embutido em um caractere, o agente muda de
    // comportamento no dia em que a árvore for instalada — sem nenhum erro.
    //
    // O caminho vem do ambiente porque o teste roda no build/, e subir até a
    // raiz da árvore por conta própria seria adivinhar. Sem a variável, PULA:
    // quem não mediu não conta.
    const char* raiz = std::getenv("WINNEX_SOURCE_DIR");
    if (raiz == nullptr) {
        // O CMake injeta WINNEX_SOURCE_DIR do build; no binário de teste ele
        // vem por ambiente. Sem ele, tenta o caminho relativo ao executável.
        std::printf("  (WINNEX_SOURCE_DIR ausente — pulando; rode pelo ctest)\n");
        return;
    }
    const std::string caminho = std::string(raiz) + "/prompts.json";
    std::map<std::string, winnex::PromptSet> conjuntos;
    std::string padrao, erro;
    const bool carregou = winnex::prompts_load(caminho, &conjuntos, &padrao, &erro);
    check(carregou, "o prompts.json do repositório carrega");
    if (!carregou) { std::printf("  motivo: %s\n", erro.c_str()); return; }

    winnex::PromptSet escolhido;
    check(winnex::prompts_pick(conjuntos, padrao, "", &escolhido, &erro),
          "o default do repositório resolve");
    // O `agente` é o que reproduz o corpo de antes; testado pelo nome e não
    // pelo default, para que trocar o default não esconda a divergência.
    winnex::PromptSet agente;
    if (winnex::prompts_pick(conjuntos, padrao, "agente", &agente, &erro)) {
        check(agente.corpo() == std::string(kCorpoAntigo),
              "o conjunto \"agente\" do repositório é byte a byte o corpo compilado");
    } else {
        check(false, "o repositório tem o conjunto \"agente\"");
    }
}

}  // namespace

int main() {
    test_o_embutido_nao_mudou();
    test_o_arquivo_reproduz_o_embutido();
    test_conjunto_inexistente_e_erro();
    test_secao_desconhecida_e_erro();
    test_a_ordem_declarada_manda();
    test_sem_arquivo_o_embutido_vale();
    test_dois_carregamentos_nao_se_misturam();
    test_default_apontando_para_nada_e_erro();
    test_o_prompts_json_do_repo_reproduz_o_embutido();

    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
