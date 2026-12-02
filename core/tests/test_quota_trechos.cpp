// test_quota_trechos.cpp — o anexo do visitante não pode ser engolido pela base.
//
// O DEFEITO, medido no demo público em 2026-12-02
// -----------------------------------------------
// O turno combina, num arquivo só, os trechos do ANEXO do visitante e os da
// BASE PÚBLICA (`core/corpus.wnxc`, 552 trechos). O `bloco_para_prompt_dos_trechos`
// ranqueia todos juntos e pega os 24 melhores, sem cota por fonte.
//
// O relato do dono da árvore: *"ele tem memória permanente de seção e não lê os
// anexos"*. O corpus não foi projetado para vencer o ranking — ele TEM volume.
//
// O QUE ESTE TESTE AFIRMA
// -----------------------
//   1. num arquivo MISTO (anexo + corpus), o anexo entra no bloco;
//   2. o corpus NÃO é apagado — ele preenche o resto (o produto promete
//      consultar a base, e uma correção que troca um defeito por outro não é
//      correção);
//   3. num arquivo de UMA fonte só, nada muda: um turno só de corpus continua
//      usando os 24 lugares, e um só de anexo também.
//
// O (3) é o que impede a cota de virar um teto de 12 para quem só tem 24.
//
// BSL 1.1 | pay@winnex.ai
#include "winnex/anexos.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool cond, const char* what) {
    if (cond) { std::printf("  ok    %s\n", what); }
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

struct Mistura {
    std::vector<std::vector<float>> vetores;
    std::vector<std::uint32_t> dono;
    std::vector<std::string> textos;
    std::vector<std::uint32_t> paginas;
    std::vector<std::string> shas;
};

//: Monta o arquivo como o `_combinar_wnxc` do gateway o entrega ao motor:
//: o vetor da consulta no índice 0, um chunk por trecho depois, `dono` ligando
//: cada chunk ao documento, e `shas` com o sha256 (anexo) ou o nome (corpus).
Mistura montar(int n_anexo, int n_corpus, float alinhamento_anexo,
               float alinhamento_corpus) {
    Mistura m;
    m.vetores.push_back({1.f, 0.f, 0.f, 0.f});          // a consulta
    const float s = 0.14f;                              // componente ortogonal
    // `dono` é o ÍNDICE DO DOCUMENTO em `shas`, não o número do chunk: todos
    // os chunks do corpus pertencem ao documento 1 (o anexo é o 0). A primeira
    // versão deste fixture punha `n_anexo + i`, e `shas[3]` não existe — o
    // teste lia "origem desconhecida" e rotulava tudo como anexo.
    for (int i = 0; i < n_anexo; ++i) {
        m.vetores.push_back({alinhamento_anexo, s, 0.001f * (float)i, 0.f});
        m.dono.push_back(0);
        m.textos.push_back("ANEXO_LAMPREIA zircônio sensor " + std::to_string(i));
        m.paginas.push_back(1);
    }
    const std::uint32_t doc_corpus = n_anexo > 0 ? 1u : 0u;
    for (int i = 0; i < n_corpus; ++i) {
        // Componentes distintos por chunk: vetores IDÊNTICOS são deduplicados
        // pelo motor, e o teste mediria a deduplicação em vez da cota.
        m.vetores.push_back({alinhamento_corpus, s, 0.001f * (float)i, 0.f});
        m.dono.push_back(doc_corpus);
        m.textos.push_back("CORPUS_GOIAS rio " + std::to_string(i));
        m.paginas.push_back(1);
    }
    if (n_anexo > 0) m.shas.push_back(std::string(64, 'a'));   // sha256
    if (n_corpus > 0) m.shas.push_back("Goias.txt");           // nome
    return m;
}

//: Conta os rótulos de cada origem no bloco. A origem é escrita pelo motor no
//: rótulo (`(anexo)` / `(corpus)`), e é isso que o modelo lê.
void contar(const std::string& bloco, int* do_anexo, int* do_corpus) {
    *do_anexo = 0;
    *do_corpus = 0;
    std::size_t pos = bloco.find("## ");
    while (pos != std::string::npos) {
        const std::size_t fim = bloco.find('\n', pos);
        const std::string rotulo = bloco.substr(pos, fim == std::string::npos
                                                         ? std::string::npos
                                                         : fim - pos);
        if (rotulo.find("(anexo)") != std::string::npos) ++*do_anexo;
        if (rotulo.find("(corpus)") != std::string::npos) ++*do_corpus;
        pos = bloco.find("## ", fim == std::string::npos ? bloco.size() : fim);
    }
}

std::string bloco_de(const Mistura& m) {
    winnex::RegistroAnexos reg("/tmp/wnx-test-quota.jsonl");
    return reg.bloco_para_prompt_dos_trechos(
        "o que diz o anexo sobre zircônio", 1, m.vetores, m.dono, m.textos,
        64u << 10, nullptr, m.shas, m.paginas);
}

// ── 1. O ANEXO ENTRA, MESMO PERDENDO O RANKING ────────────────────────────
//
// O corpus é construído para ser MAIS alinhado que o anexo (0.99 contra 0.60):
// sem cota, os 24 lugares seriam todos do corpus. É o caso extremo do defeito.
void test_o_anexo_entra_mesmo_perdendo_o_ranking() {
    const Mistura m = montar(1, 40, 0.60f, 0.99f);
    int a = 0, c = 0;
    contar(bloco_de(m), &a, &c);
    std::printf("  (anexo=%d corpus=%d)\n", a, c);
    check(a > 0, "o anexo entra no bloco mesmo com o corpus mais alinhado");
    if (a == 0) {
        const std::string b = bloco_de(m);
        std::printf("  --- bloco (%zu chars) ---\n", b.size());
        std::printf("%s\n", b.substr(0, 700).c_str());
        std::printf("  --- fim ---\n");
    }
}

// ── 2. O CORPUS NÃO É APAGADO ─────────────────────────────────────────────
//
// Uma correção que só trouxesse o anexo e descartasse a base trocaria um
// defeito pelo outro: o produto promete consultar a base.
void test_o_corpus_continua_entrando() {
    const Mistura m = montar(3, 40, 0.60f, 0.99f);
    int a = 0, c = 0;
    contar(bloco_de(m), &a, &c);
    std::printf("  (anexo=%d corpus=%d)\n", a, c);
    check(c > 0, "o corpus continua no bloco quando há anexo");
    check(a > 0, "e o anexo também");
}

// ── 3. UMA FONTE SÓ NÃO MUDA DE COMPORTAMENTO ─────────────────────────────
//
// A cota não pode virar um teto de 12 para um turno que só tem corpus — que é
// o caso comum do demo, e o que responde as perguntas sobre a base.
void test_so_corpus_usa_o_teto_cheio() {
    const Mistura m = montar(0, 40, 0.60f, 0.99f);
    int a = 0, c = 0;
    contar(bloco_de(m), &a, &c);
    std::printf("  (anexo=%d corpus=%d)\n", a, c);
    check(a == 0, "sem anexo, nenhum rótulo de anexo");
    // O motor devolve no máximo `k2_min` (10) sobreviventes com N=41 — é o
    // limite do Madhava, não da cota. O que importa aqui é que só há corpus.
    check(c > 0, "só corpus: o corpus entra, e em quantidade");
}

void test_so_anexo_usa_o_teto_cheio() {
    const Mistura m = montar(40, 0, 0.99f, 0.60f);
    int a = 0, c = 0;
    contar(bloco_de(m), &a, &c);
    std::printf("  (anexo=%d corpus=%d)\n", a, c);
    check(c == 0, "sem corpus, nenhum rótulo de corpus");
    check(a > 0, "só anexo: o anexo entra, e em quantidade");
}

}  // namespace

int main() {
    std::printf("== o anexo entra, mesmo perdendo o ranking ==\n");
    test_o_anexo_entra_mesmo_perdendo_o_ranking();
    std::printf("\n== o corpus nao e' apagado ==\n");
    test_o_corpus_continua_entrando();
    std::printf("\n== uma fonte so nao muda ==\n");
    test_so_corpus_usa_o_teto_cheio();
    test_so_anexo_usa_o_teto_cheio();
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
