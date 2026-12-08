// test_roteador.cpp — o roteador escolhe a ferramenta certa, e NÃO escolhe
// quando não deve.
//
// O teste que importa não é "ele acha a página 208". É a coluna do meio: as
// perguntas vagas que NÃO podem acionar ferramenta, e as armadilhas numéricas
// ("R$ 208,00", "12 de março") que um `\d+` casaria.
//
// O `numero_ancorado` é testado sem encoder — é função pura, e o teste roda
// sem rede. A escolha por cosseno precisa do encoder vivo, e o teste a pula
// com uma mensagem quando ele não está: um teste que falha por falta de serviço
// externo ensina a ignorar a suíte.

#include "winnex/roteador.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int falhas = 0;

void checar(bool condicao, const std::string& o_que) {
    if (!condicao) {
        std::printf("  FALHOU  %s\n", o_que.c_str());
        ++falhas;
    } else {
        std::printf("  ok      %s\n", o_que.c_str());
    }
}

}  // namespace

int main() {
    using namespace winnex;

    // ── 1. O NÚMERO ANCORADO: o caso que o visitante pediu ────────────────
    std::printf("numero_ancorado — o caso real e as armadilhas\n");
    checar(numero_ancorado("faça um resumo da pagina 208 a 209 do livro",
                           {"pagina", "page"}, 2000) == 208,
           "pagina 208 a 209 -> 208");
    checar(numero_ancorado("resuma a página 12", {"pagina"}, 2000) == 12,
           "com acento -> 12");
    checar(numero_ancorado("read page 47 of the pdf", {"page"}, 2000) == 47,
           "em inglês -> 47");
    checar(numero_ancorado("o capítulo 3 do documento", {"capitulo"}, 2000) == 3,
           "capítulo -> 3");

    // AS ARMADILHAS: um `\d+` casaria as três, e o host leria a "página 208"
    // de um preço.
    checar(numero_ancorado("o valor é R$ 208,00 na pagina", {"pagina"}, 2000) == 0,
           "R$ 208,00 sem âncora antes -> 0");
    checar(numero_ancorado("reunião em 12 de março", {"pagina", "page"}, 2000) == 0,
           "12 de março (sem âncora) -> 0");
    checar(numero_ancorado("a pagina 208,00 tem o total", {"pagina"}, 2000) == 0,
           "pagina 208,00 -> 0 (separador decimal desqualifica)");
    checar(numero_ancorado("a pagina 9999 do livro", {"pagina"}, 2000) == 0,
           "pagina 9999 acima do teto -> 0");
    checar(numero_ancorado("a pagina do livro", {"pagina"}, 2000) == 0,
           "âncora sem número -> 0");
    // ── A FRONTEIRA À ESQUERDA, EXERCITADA DE VERDADE ────────────────
    //
    // MEDIDO 2026-11-26: eu quebrei a fronteira de propósito (troquei o
    // `esquerda_ok` por `true`) e o teste continuou PASSANDO. Este caso,
    // o do `pager`, passava por outro motivo — "pager 5" não tem número
    // depois da âncora "page", então devolvia 0 de qualquer jeito.
    //
    // Um teste que passa com e sem o defeito não mede nada. Os três abaixo
    // só devolvem 0 POR CAUSA da fronteira: sem ela, o `find` acha "page"
    // dentro de "vpage" e o número seguinte vira página.
    checar(numero_ancorado("vpage 33", {"page"}, 2000) == 0,
           "'page' colado a uma letra a esquerda -> 0");
    checar(numero_ancorado("umpagina 33", {"pagina"}, 2000) == 0,
           "'pagina' colado a uma letra a esquerda -> 0");
    checar(numero_ancorado("o pager 5 do sistema", {"page"}, 2000) == 0,
           "'page' dentro de 'pager' -> 0");
    checar(numero_ancorado("a pagina numero 33", {"pagina"}, 2000) == 33,
           "'pagina numero 33' -> 33");

    // ── 2. A ESCOLHA SEM ENCODER: não inventa ferramenta ──────────────────
    std::printf("escolher_ferramenta — sem encoder, a resposta é 'nenhuma'\n");
    ::unsetenv("WINNEX_EMBED_URL");
    const auto sem_encoder = escolher_ferramenta("resuma a pagina 208", {"/tmp/x.pdf"});
    checar(sem_encoder.nome.empty(),
           "sem WINNEX_EMBED_URL, nao escolhe ferramenta");
    checar(sem_encoder.motivo.find("encoder indisponivel") != std::string::npos,
           "e diz por que (nao falha em silencio)");

    // ── 3. A ESCOLHA COM ENCODER: o caso real e o caso vago ───────────────
    std::printf("escolher_ferramenta — com o encoder vivo\n");
    ::setenv("WINNEX_EMBED_URL", "http://127.0.0.1:30002", 1);
    // O PDF TEM DE EXISTIR: o teto do número de páginas vem do ARQUIVO
    // (`paginas_do_pdf`), não de um número escolhido. Com um caminho
    // morto o host não escolhe nada — que é o comportamento correto e
    // faria o teste falhar pelo motivo errado.
    // O caminho é de QUEM RODA o teste, não do repositório. Constante
    // absoluta aqui publicaria o nome de usuário de uma máquina e o nome de
    // um documento de cliente. WINNEX_TESTE_PDF aponta para qualquer PDF.
    std::vector<std::string> um_pdf;
    if (const char* pdf = std::getenv("WINNEX_TESTE_PDF")) {
        if (*pdf) um_pdf.emplace_back(pdf);
    }
    if (um_pdf.empty()) {
        std::printf("  PULADO  defina WINNEX_TESTE_PDF com o caminho de um PDF\n");
        std::printf("\n%d falha(s)\n", falhas);
        return falhas == 0 ? 0 : 1;
    }
    if (!std::filesystem::exists(um_pdf.front())) {
        std::printf("  PULADO  o PDF de referencia nao existe (%s)\n",
                    um_pdf.front().c_str());
        std::printf("\n%d falha(s)\n", falhas);
        return falhas == 0 ? 0 : 1;
    }

    const auto pagina = escolher_ferramenta(
        "faça um resumo da pagina 208 a 209 do livro", um_pdf);
    if (pagina.motivo.find("encoder indisponivel") != std::string::npos) {
        std::printf("  PULADO  encoder fora do ar; a escolha por cosseno "
                    "nao foi testada\n");
    } else {
        checar(pagina.nome == "Read",
               "pagina 208 -> Read (veio " + pagina.nome + ")");
        checar(pagina.entrada_json.find("\"page\":208") != std::string::npos,
               "o argumento carrega page=208: " + pagina.entrada_json);

        // O CASO QUE O LOG DE 2026-11-26 MOSTROU: pergunta vaga sobre o livro
        // não deve acionar leitura de página nenhuma.
        //
        // MEDIDO: "analise o livro" dá cosseno 0,750 contra o gatilho de
        // página, e "resuma a pagina 208" dá 0,771. Nenhum limiar separa os
        // dois — a diferença não é de assunto. Por isso a asserção é sobre o
        // ARGUMENTO: uma pergunta sem número ancorado não pode virar `Read`,
        // e o teste falha se qualquer escolha carregar `"page":`.
        const auto vaga = escolher_ferramenta("analise o livro", um_pdf);
        checar(vaga.entrada_json.find("\"page\"") == std::string::npos,
               "'analise o livro' nao carrega numero de pagina (veio " +
                   (vaga.nome.empty() ? std::string("nenhuma") : vaga.nome +
                    " " + vaga.entrada_json) + ")");

        // A MESMA PERGUNTA, COM O NÚMERO: aí sim, e com o argumento certo.
        const auto resumo = escolher_ferramenta("faça um resumo do livro pagina 208", um_pdf);
        checar(resumo.nome == "Read" &&
                   resumo.entrada_json.find("\"page\":208") != std::string::npos,
               "'resumo do livro pagina 208' -> Read page=208");

        // ── NENHUMA ESCOLHA CARREGA ARGUMENTO VAZIO ──────────────────
        //
        // MEDIDO 2026-11-26: a guarda `if (entrada.empty()) return escolha`
        // existia, e o teste NÃO a exercitava — quebrei a guarda de propósito
        // e a suíte continuou verde. O defeito real que ela impede foi
        // medido: "consulta sql na tabela vendas" caía para `Grep` sobre o
        // PDF do livro, com `{}` de argumento em outros casos.
        //
        // A asserção abaixo vale para QUALQUER pergunta: uma ferramenta
        // escolhida tem de vir com entrada que ela consiga executar.
        const char* perguntas[] = {
            "faca uma consulta sql na tabela vendas",
            "crie um aplicativo de lista de tarefas",
            "edite o arquivo de configuracao",
            "procure a palavra traicao no livro",
        };
        for (const char* q : perguntas) {
            const auto e = escolher_ferramenta(q, um_pdf);
            if (!e.nome.empty()) {
                checar(e.entrada_json != "{}" && !e.entrada_json.empty(),
                       std::string("escolha para \"") + q + "\" tem argumento: " +
                           e.entrada_json.substr(0, 60));
            }
        }

        // SEM ANEXO, `Read` é inviável — e a escolha não pode ser ela.
        const auto sem_anexo = escolher_ferramenta(
            "faça um resumo da pagina 208 do livro", {});
        checar(sem_anexo.nome != "Read",
               "sem anexo no turno, Read nao e' escolhida");
    }

    std::printf("\n%d falha(s)\n", falhas);
    return falhas == 0 ? 0 : 1;
}
