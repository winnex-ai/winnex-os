// madhava_bd.hpp — a base vetorial com estrutura de camadas e prova por consulta.
//
// ── O QUE ESTE COMPONENTE É, E O QUE ELE NÃO É ────────────────────────────
//
// A estrutura vem do ZVEC (o documento `254k_Token_SGLang_and_ZVEC`): um
// índice em CAMADAS, com paginação e metadados por trecho, servindo um RAG
// que não cabe no contexto.
//
// A MATEMÁTICA é a do Winnex Madhava: busca EXATA com cota de Cauchy-Schwarz,
// e um `AuditCommitment` por consulta dizendo quantos trechos foram excluídos
// COM PROVA.
//
// ── A DIVERGÊNCIA DELIBERADA, E O MOTIVO ──────────────────────────────────
//
// O ZVEC fecha com "RadixAttention + YaRN para mesclar as posições recuperadas
// na matriz ativa" (página 10 do documento). **Isso não preserva a
// matemática**, e o documento afirma que preserva.
//
// RoPE codifica a posição na FASE de cada dimensão: theta_i = base^(-2i/d), e
// um token na posição p tem fase p·theta_i. Um trecho recuperado da posição
// 150.000 e reinjetado na posição 47 tem OUTRA fase — logo outro vetor. Não há
// "mesclagem" que mantenha <q,k> igual, porque o k mudou de direção.
//
// O madhava-bd não finge o contrário. Ele faz o que o ZVEC não sabe fazer:
// **declara o escopo**. A resposta diz quantos trechos a consulta cobriu e
// quantos foram excluídos com prova — em vez de sugerir um contexto contínuo
// de 254k que o modelo não teve.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_MADHAVA_BD_HPP
#define WINNEX_MADHAVA_BD_HPP

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "winnex/busca.hpp"

namespace winnex {

//: Uma camada do índice. O ZVEC tem três; aqui o critério de promoção é a
//: FREQUÊNCIA de acesso, não a posição no documento.
enum class Camada {
    //: O que já foi recuperado nesta conversa. Custa um acesso à RAM.
    Quente,
    //: O índice inteiro, em memória. É onde o Madhava faz o scan exato.
    Morna,
    //: O disco, sob memmap. Um documento que ninguém perguntou ainda.
    Fria,
};

//: Um trecho no índice — a unidade que o Madhava pontua.
struct Trecho {
    std::string texto;
    std::vector<float> vetor;     //: unitário, do encoder de quem indexou
    std::uint32_t documento = 0;  //: qual anexo/doc do grupo
    std::uint32_t pagina = 0;     //: 0 = desconhecida (falta o bbox-layout)
    std::uint32_t offset = 0;     //: a posição no texto original
    //: Quantas vezes este trecho foi recuperado. É o critério de promoção
    //: para `Quente`: o que a conversa usa vira quente, e o resto esfria.
    std::uint32_t acessos = 0;
};

//: O que uma consulta devolve: os trechos, e a prova de quantos ficaram fora.
struct RespostaBD {
    std::vector<Trecho> trechos;   //: os K melhores, na ordem do Madhava
    //: Quantos trechos a cota provou fora do top-K. `-1` = não houve prova.
    int excluidos_com_prova = -1;
    //: Violações do bound. Zero por construção — e medido, não afirmado.
    int bound_violations = 0;
    //: "pool_only" (a garantia vale sobre o pool carregado) ou "exact_global".
    std::string recall_guarantee;
    //: O commitment inteiro, como JSON, para entrar no Worm.
    std::string commitment_json;
    double latencia_ms = 0.0;

    //: A frase que o produto pode dizer sem mentir.
    //:
    //: É o que substitui o "contexto de 254k" do ZVEC: uma afirmação sobre o
    //: que FOI consultado, não sobre o que caberia.
    std::string escopo_em_portugues() const;
};

//: A base vetorial. Uma instância por grupo/escopo, como o `Store` do men.
class BaseVetorial {
public:
    //: Cria ou abre o índice em `diretorio`. Não carrega nada ainda.
    //:
    //: O diretório é a IDENTIDADE do índice — é o que o `madhava-bd` tem e o
    //: arquivo `.wnxc` em `/tmp` não tinha (ver §54.3). Dois turnos da mesma
    //: conversa abrem o MESMO diretório.
    explicit BaseVetorial(std::string diretorio);
    ~BaseVetorial();
    BaseVetorial(const BaseVetorial&) = delete;
    BaseVetorial& operator=(const BaseVetorial&) = delete;

    //: Acrescenta trechos e grava. Devolve quantos entraram.
    std::size_t acrescentar(const std::vector<Trecho>& trechos);

    //: Carrega o índice do disco para a camada Morna.
    bool abrir(std::string* erro);

    //: A consulta. `k` é quantos trechos voltam.
    //:
    //: Usa `buscar_madhava` — a mesma função que o resto da árvore usa, com a
    //: mesma cota. O `madhava-bd` não reimplementa a matemática; ele a
    //: ORGANIZA em camadas.
    RespostaBD consultar(const std::string& pergunta,
                         const std::vector<float>& vetor_pergunta,
                         int k = 12);

    //: Quantos trechos há em cada camada.
    std::size_t total() const;
    std::size_t quentes() const;

    //: Persiste. Chamado por `acrescentar` e pelo destrutor.
    bool salvar(std::string* erro);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace winnex

#endif  // WINNEX_MADHAVA_BD_HPP
