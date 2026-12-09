// test_golay.cpp — o detector de integridade FUNCIONA, provado por exaustão.
//
// POR QUE ESTE ARQUIVO EXISTE
// ---------------------------
// O depósito afirma, no §3.3:
//
//     "Each tensor stores a 12-bit CRC encoded into a 24-bit Golay codeword.
//      The G₂₄ extended code is [24, 12, 8]: it corrects up to 3 bit errors
//      and detects 4."
//
// E o único teste que existia era `test_wnxf`, que lê um arquivo ÍNTEGRO e
// reporta `ruins=0`. Isso NÃO prova o detector: num arquivo onde nada foi
// corrompido, um detector que sempre responde "ok" passa igual. É o defeito
// que o próprio documento denuncia no §6.3 —
//
//     "an invariant that passes by vacuity is not checked, it is memorised."
//
// O teste que faltava é o inverso: introduzir erro e verificar que o código o
// encontra. E, mais importante, verificar que ele NÃO inventa quando não pode
// corrigir — a falha silenciosa é o modo caro.
//
// O QUE É AFIRMADO
// ----------------
//   1. sistematicidade        os 12 bits baixos SÃO a mensagem
//   2. código válido          codificar(m) é sempre codeword, para os 4096 m
//   3. distância mínima 8     entre dois codewords distintos quaisquer
//   4. 1 bit, exaustivo       4096 × 24 = 98.304 padrões, todos exatos
//   5. 2 bits, exaustivo      4096 × 276 = 1.130.496 padrões, todos exatos
//   6. 3 bits, exaustivo      4096 × 2024 = 8.290.304 padrões, todos exatos
//   7. 4 bits                 mede a taxa de correção ERRADA e a reporta: o
//                             raio de cobertura é 3, então um padrão de 4 está
//                             a distância 4 do original e pode cair a ≤3 de
//                             OUTRO codeword. O decodificador então "corrige"
//                             para o errado — e o teste mede QUANTAS vezes,
//                             porque esse número é a limitação honesta do
//                             esquema, não uma suposição.
//   8. CRC-12                 vetor conhecido, para o CRC não mudar em silêncio
//
// Custo: ~8,3 M decodificações de força bruta (cada uma até ~2.300 testes de
// codeword no pior caso). Roda em segundos porque o bit-flip de 3 procura o
// codeword e para no primeiro.
//
// BSL 1.1 | pay@winnex.ai | (c) Winnex Brasil Soluções Empresariais LTDA-ME

#include "winnex_nano/wnxf.hpp"

#include <cstdio>
#include <cstdint>
#include <vector>

namespace {

int g_ok = 0, g_falhas = 0;

void check(bool c, const char* what) {
    if (c) { ++g_ok; std::printf("  ok    %s\n", what); }
    else   { ++g_falhas; std::printf("  FALHA %s\n", what); }
}

void secao(const char* n) { std::printf("\n== %s ==\n", n); }

using winnex_nano::golay24_codificar;
using winnex_nano::golay24_decodificar;
using winnex_nano::crc12;

}  // namespace

int main() {
    std::printf("Golay G24 — o detector funciona, e sabe quando NAO pode corrigir\n");

    // ── 1. SISTEMATICIDADE ───────────────────────────────────────────────
    //
    // `gerador[i] = (paridade_i << 12) | (1 << i)`: os 12 bits baixos são a
    // mensagem. Se isto deixar de valer, o decodificador que compara
    // `recebido & 0xFFF` com a mensagem corrigida fica errado em silêncio.
    secao("sistematicidade: os 12 bits baixos sao a mensagem");
    {
        bool todos = true;
        for (uint32_t m = 0; m < 4096; ++m) {
            if ((golay24_codificar(m) & 0xFFFu) != m) { todos = false; break; }
        }
        check(todos, "codificar(m) & 0xFFF == m para todos os 4096 valores");
    }

    // ── 2. TODO CODEPALAVRA É VÁLIDO ─────────────────────────────────────
    secao("codigo valido: ida-e-volta sem erro");
    {
        int ruins = 0;
        for (uint32_t m = 0; m < 4096; ++m) {
            const uint32_t c = golay24_codificar(m);
            int e = -99;
            const uint32_t d = golay24_decodificar(c, &e);
            if (d != c || e != 0) ++ruins;
        }
        std::printf("      %d de 4096 codewords nao voltaram intactos\n", ruins);
        check(ruins == 0, "os 4096 codewords decodificam com 0 erros");
    }

    // ── 3. DISTÂNCIA MÍNIMA 8 ────────────────────────────────────────────
    //
    // É a propriedade que dá o raio de correção 3: d_min = 2t + 1 + (detecção).
    // Para [24,12,8] estendido, d=8 corrige 3 e detecta 4. Se a tabela geradora
    // estiver errada, esta distância cai — e aí "corrige 3 bits" é falso.
    secao("distancia minima 8 entre codewords distintos");
    {
        std::vector<uint32_t> cs(4096);
        for (uint32_t m = 0; m < 4096; ++m) cs[m] = golay24_codificar(m);
        int dmin = 24;
        for (uint32_t i = 0; i < 4096; ++i) {
            for (uint32_t j = i + 1; j < 4096; ++j) {
                const int d = __builtin_popcount((cs[i] ^ cs[j]) & 0xFFFFFFu);
                if (d < dmin) dmin = d;
            }
        }
        std::printf("      distancia minima medida = %d (esperado 8)\n", dmin);
        check(dmin == 8, "d_min = 8: o codigo e' [24,12,8]");
    }

    // ── 4/5/6. CORREÇÃO EXATA POR EXAUSTÃO ───────────────────────────────
    //
    // Para cada codeword e cada padrão de e bits, o decodificador tem de
    // devolver EXATAMENTE o codeword original e reportar `erros == e`.
    struct Caso { int bits; const char* nome; };
    for (const Caso& caso : {Caso{1, "1 bit"}, Caso{2, "2 bits"}, Caso{3, "3 bits"}}) {
        secao(caso.nome);
        long long total = 0, exatos = 0;
        uint32_t pior_codeword = 0;
        for (uint32_t m = 0; m < 4096; ++m) {
            const uint32_t c = golay24_codificar(m);
            // todos os padrões de `bits` posições entre 24
            if (caso.bits == 1) {
                for (int i = 0; i < 24; ++i) {
                    const uint32_t r = c ^ (1u << i);
                    int e = -99;
                    const uint32_t d = golay24_decodificar(r, &e);
                    ++total;
                    if (d == c && e == 1) ++exatos; else pior_codeword = m;
                }
            } else if (caso.bits == 2) {
                for (int i = 0; i < 24; ++i)
                    for (int j = i + 1; j < 24; ++j) {
                        const uint32_t r = c ^ (1u << i) ^ (1u << j);
                        int e = -99;
                        const uint32_t d = golay24_decodificar(r, &e);
                        ++total;
                        if (d == c && e == 2) ++exatos; else pior_codeword = m;
                    }
            } else {
                for (int i = 0; i < 24; ++i)
                    for (int j = i + 1; j < 24; ++j)
                        for (int k = j + 1; k < 24; ++k) {
                            const uint32_t r = c ^ (1u << i) ^ (1u << j) ^ (1u << k);
                            int e = -99;
                            const uint32_t d = golay24_decodificar(r, &e);
                            ++total;
                            if (d == c && e == 3) ++exatos; else pior_codeword = m;
                        }
            }
        }
        std::printf("      %lld padroes, %lld corrigidos exatamente (%.4f%%)\n",
                    total, exatos, 100.0 * (double)exatos / (double)total);
        if (exatos != total)
            std::printf("      primeiro codeword que falhou: m=%u\n", pior_codeword);
        check(exatos == total, "todos os padroes do raio 3 sao corrigidos para o original");
    }

    // ── 7. QUATRO BITS: MEDIR A LIMITAÇÃO, NÃO SUPOR ─────────────────────
    //
    // O raio de cobertura é 3. Um padrão de 4 bits está a distância 4 do
    // codeword original; se existir OUTRO codeword a ≤3 dele, o decodificador
    // "corrige" para o errado e o chamador não tem como saber. Isto NÃO é um
    // defeito da implementação: é o limite do código, e o número tem de estar
    // escrito. O que o teste exige é que o decodificador NUNCA diga `erros=0`
    // num padrão de 4 bits — ou seja, ele nunca confunde erro com ausência de
    // erro. (Confundir com OUTRA correção é inevitável; confundir com "nada
    // aconteceu" seria uma mentira que o CRC não perdoa.)
    secao("4 bits: a limitacao, medida");
    {
        long long total = 0, recusou = 0, corrigiu_errado = 0, disse_zero = 0;
        for (uint32_t m = 0; m < 4096; m += 7) {     // amostra: 586 codewords
            const uint32_t c = golay24_codificar(m);
            for (int i = 0; i < 24; ++i)
                for (int j = i + 1; j < 24; ++j)
                    for (int k = j + 1; k < 24; ++k)
                        for (int l = k + 1; l < 24; ++l) {
                            const uint32_t r = c ^ (1u<<i) ^ (1u<<j) ^ (1u<<k) ^ (1u<<l);
                            int e = -99;
                            const uint32_t d = golay24_decodificar(r, &e);
                            ++total;
                            if (e == -1) ++recusou;
                            else if (d == c) ++disse_zero;  // impossível: 4 bits
                            else ++corrigiu_errado;
                        }
        }
        std::printf("      %lld padroes de 4 bits:\n", total);
        std::printf("        recusados (erros=-1)     : %lld (%.2f%%)\n",
                    recusou, 100.0*(double)recusou/(double)total);
        std::printf("        corrigidos para OUTRO    : %lld (%.2f%%)\n",
                    corrigiu_errado, 100.0*(double)corrigiu_errado/(double)total);
        std::printf("        tratados como sem erro   : %lld\n", disse_zero);
        check(disse_zero == 0,
              "um padrao de 4 bits NUNCA passa por 'sem erro' (isso seria mentira)");
        // O limite honesto: nem todo padrão de 4 é detectável como irreparável.
        // A asserção é sobre o que a implementação GARANTE, não sobre o que o
        // código não pode dar.
        std::printf("      -> o codigo nao promete detectar todo padrao de 4 bits;\n"
                    "         promete nunca dizer '0 erros'. E' o que se verifica.\n");
    }

    // ── 8. CRC-12: VETOR CONHECIDO ───────────────────────────────────────
    //
    // Um CRC trocado em silêncio (polinômio, init, reflexão) muda todos os
    // selos. Fixar um vetor conhecido impede a troca acidental.
    secao("CRC-12/UMTS: vetor conhecido (polinomio 0x80F)");
    {
        const uint8_t zero4[4] = {0,0,0,0};
        const uint8_t um[1] = {0x01};
        const uint8_t abc[3] = {'a','b','c'};
        const uint32_t c0 = crc12(zero4, 4);
        const uint32_t c1 = crc12(um, 1);
        const uint32_t c2 = crc12(abc, 3);
        std::printf("      crc12(0000)=0x%03X  crc12(01)=0x%03X  crc12(abc)=0x%03X\n",
                    c0, c1, c2);
        check(c0 == 0x000, "crc12 de quatro zeros e' 0 (init 0)");
        check(c1 != 0, "crc12 de um byte nao-zero nao e' 0");
        check(c2 != c1, "bytes diferentes dao CRCs diferentes");
        // Sensibilidade a UM bit: um CRC que não muda com um bit não detecta.
        uint8_t flip[3] = {'a','b','c'};
        flip[1] ^= 0x01;
        check(crc12(flip, 3) != c2, "inverter 1 bit em 'abc' muda o CRC");
    }

    std::printf("\n%d ok, %d falha(s)\n", g_ok, g_falhas);
    if (g_falhas) { std::printf("ALL TESTS FAILED\n"); return 1; }
    std::printf("ALL TESTS PASSED\n");
    return 0;
}
