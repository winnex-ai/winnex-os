/**
 * roteador.hpp — a ferramenta certa, escolhida pelo HOST, a partir da pergunta.
 *
 * ══════════════════════════════════════════════════════════════════════════
 * POR QUE ISTO EXISTE
 * ══════════════════════════════════════════════════════════════════════════
 *
 * `Client::run_with_content` (client.cpp:452) executa ferramentas SÓ quando o
 * modelo devolve `tool_calls`. O `sg-core` não faz function calling — ele mesmo
 * documenta por quê (`serve.cpp:20`): "um modelo de 4B local nao tem o formato
 * de function calling treinado de forma confiável, e inventar um parser de tool
 * calls dentro deste servidor seria uma segunda implementação da camada de
 * ferramentas".
 *
 * O resultado medido, no demo de 2026-11-26: o visitante pediu "resumo da
 * página 208 a 209" de um livro anexado. O motor tem `texto_da_pagina(path,
 * 208)` a 20 ms de distância (`tools.cpp:326`). O modelo respondeu que não
 * tinha acesso ao conteúdo.
 *
 * ── A DIVISÃO QUE RESOLVE, E ELA JÁ ESTAVA ESCRITA ──────────────────────
 *
 * `serve.cpp`: "O que ele faz: responde texto. O agente continua decidindo o
 * que fazer com ele." A frase está certa e a conclusão estava incompleta: se o
 * MODELO não pode decidir, quem decide é o HOST. Este arquivo é o host
 * decidindo.
 *
 * A pergunta "que ferramenta esta pergunta exige?" é de RECUPERAÇÃO, não de
 * geração — e a stack já tem a matemática para isso. É a mesma que
 * `embed_vetores.py` usa para escolher trechos de um documento: cosseno no
 * espaço do encoder. As ferramentas entram como um vocabulário a mais.
 *
 * ── O QUE ELE NÃO FAZ ───────────────────────────────────────────────────
 *
 * Não decide SE responde: o `Client` continua dono do laço, do orçamento e da
 * compactação. Não escolhe argumentos que a pergunta não contém: o número da
 * página sai do texto do visitante, e um `ROTEADOR_MINIMO` impede que uma
 * pergunta vaga acione uma ferramenta cara.
 *
 * Não usa `regex` para achar o número — o §23 proíbe, e o motivo é medido: um
 * padrão de página casa com "12 de março" e com "R$ 208,00". O número sai do
 * léxico do que a ferramenta aceita, com a palavra-âncora por perto.
 *
 * BSL 1.1 | pay@winnex.ai | (c) Winnex Brasil Soluções Empresariais LTDA-ME
 */
#ifndef WINNEX_ROTEADOR_HPP
#define WINNEX_ROTEADOR_HPP

#include <cstddef>
#include <string>
#include <vector>

#include "winnex/message.hpp"

namespace winnex {

/**
 * O que o host deve fazer antes de chamar o modelo.
 *
 * `nenhuma` é o caminho comum e não custa nada: a pergunta não nomeia página,
 * nem tabela, e o modelo responde a partir do que já está no prompt.
 */
struct FerramentaEscolhida {
    //: Nome da ferramenta, igual ao de `default_tool_specs()`: "Read", "Bash".
    std::string nome;
    //: O JSON de entrada que ela receberia, já montado.
    std::string entrada_json;
    //: Por que o host escolheu — vai para o log e para o WORM.
    std::string motivo;
    //: Quão perto do vocabulário a pergunta ficou (cosseno, 0..1).
    double pontuacao = 0.0;
};

/**
 * O vocabulário: uma linha por (ferramenta, gatilho).
 *
 * Uma ferramenta pode ter VÁRIOS gatilhos — "leia a página 5", "o capítulo 3",
 * "a seção 2.1" são a mesma `Read`. O vetor de cada gatilho vem do encoder,
 * porque é o mesmo espaço em que a pergunta é medida.
 */
struct Gatilho {
    std::string ferramenta;      // "Read"
    std::string descricao;       // o texto que vira vetor
    std::string tipo_de_alvo;    // "pagina", "tabela", "planilha", "" (nenhum)
};

/** O vocabulário padrão: as ferramentas que o motor tem, com seus gatilhos. */
std::vector<Gatilho> gatilhos_padrao();

/**
 * Decide a ferramenta para `pergunta`, dado o que a conversa tem.
 *
 * `anexos` são os caminhos que o turno vai passar ao motor. Sem anexo, `Read`
 * com página não faz sentido — a ferramenta é descartada, e a escolha cai para
 * a próxima do ranking.
 *
 * Devolve `nome` vazio quando nenhum gatilho passa de `minimo`. O chamador
 * trata isso como "nada a fazer antes do modelo", que é o caso comum.
 *
 * ── O LIMIAR NÃO É UM NÚMERO ESCOLHIDO (2026-11-26) ─────────────────────
 *
 * A primeira versão deste arquivo dizia `minimo = 0.35, "medido contra
 * perguntas vagas"`. NÃO FOI MEDIDO — foi escolhido, e chamado de medido. É
 * exatamente a forma que o TREE §23 proíbe: "número escolhido por intuição e
 * chamado de medido".
 *
 * O que existe agora, medido com o encoder real contra 21 gatilhos:
 *
 *   pergunta                                  nota do melhor gatilho
 *   ----------------------------------------------------------------
 *   "crie um aplicativo de lista de tarefas"       0,744   (Write)
 *   "faça um resumo da pagina 208"                 0,771   (Read)
 *   "analise o livro"                              0,750   (Grep)
 *   "quantas linhas tem a tabela vendas"           0,595   (Bash)
 *   "em que parte do texto fala sobre o pai"       0,432   (Grep)
 *
 * A distribuição inteira vive entre 0,43 e 0,84. Um limiar dentro dessa
 * faixa separa perguntas por ASSUNTO, e o §23-bis já mediu que cosseno não
 * separa isso (a distância entre "analise o livro" e "resuma a página 208" é
 * 0,021, e as duas falam da mesma coisa).
 *
 * Então o limiar deixou de decidir sozinho. Ele é `0.40` — o piso da
 * distribuição medida, não o meio dela —, e o que decide de verdade são duas
 * condições que não são de proximidade:
 *
 *   1. o número ancorado (a pergunta nomeia uma página?);
 *   2. a montagem do argumento (o host sabe preencher a ferramenta?).
 *
 * O limiar só impede o disparo abaixo do que foi medido como "nenhum
 * assunto" — e um gatilho que não monta argumento não escolhe nada, então
 * baixar o limiar não aumenta o risco de escolha errada: aumenta as
 * tentativas que terminam em "não escolhe".
 */
FerramentaEscolhida escolher_ferramenta(
    const std::string& pergunta,
    const std::vector<std::string>& anexos,
    const std::vector<Gatilho>& vocabulario = gatilhos_padrao(),
    double minimo = 0.40);

/**
 * O número que a pergunta nomeia, ou 0.
 *
 * Procura o alvo DEPOIS de uma palavra-âncora ("página", "page", "capítulo",
 * "seção", "linha", "tabela"), e não por padrão numérico solto. `mm` é o teto:
 * um livro de 400 páginas não tem a página 9.999, e aceitar o número faria a
 * ferramenta falhar em vez de o host não escolher nada.
 *
 * Devolve 0 quando não há âncora, quando o número não segue a âncora, ou
 * quando passa de `teto`.
 */
int numero_ancorado(const std::string& pergunta,
                    const std::vector<std::string>& ancoras,
                    int teto);

}  // namespace winnex

#endif  // WINNEX_ROTEADOR_HPP
