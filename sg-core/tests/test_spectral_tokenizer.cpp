// test_spectral_tokenizer.cpp — o round-trip, que é o contrato inteiro.
//
// O QUE ESTE ARQUIVO AFIRMA
// -------------------------
// O cabeçalho declara (`spectral_tokenizer.hpp:81`):
//
//     "lossless round-trip for ANY language, and deterministic (closed-form,
//      no training)"
//
// E a estrutura é um isomorfismo de grupo declarado em uma linha:
//
//     f : ℤ/256ℤ → μ₂₅₆,  f(b) = e^{i·b·2π/256}
//
// Um isomorfismo tem inversa exata. "Perdeu um byte" e "não é isomorfismo" são
// a mesma frase. Então o teste é a inversa, em três modos e em textos que
// exercitam o que costuma quebrar numa codificação por fase:
//
//   1. ASCII, acento (multibyte), emoji (4 bytes), byte 0x00 e 0xFF
//   2. os dois modos: `encode/decode` e `encode_compact/decode_compact`
//   3. determinismo — mesma entrada, mesma saída, duas vezes
//   4. a string VAZIA (caso de borda que quebra `argmax` de vetor vazio)
//   5. `decode_fft` dá o mesmo que `decode` (o alias promete isso)
//   6. a fase é a esperada: para o modo j=0, `arg(ψ) = b·2π/256` — a conta
//      feita à mão, não uma segunda cópia do encoder
//
// POR QUE ELE NÃO EXISTIA
// -----------------------
// MEDIDO 2026-11-20: `spectral_tokenizer.cpp` não está na `libsg_core` e não
// tem `add_test`. O modo compact usa 1 amostra por byte ("by the sampling
// theorem only ONE sample is needed"), o que é uma afirmação forte — e
// errada em silêncio se o `j` do encoder não for o mesmo do decoder.

#include "winnex_nano/spectral_tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_falhas = 0;
int g_ok = 0;

void check(bool cond, const char* what) {
    if (cond) {
        ++g_ok;
        std::printf("  ok    %s\n", what);
    } else {
        ++g_falhas;
        std::printf("  FALHA %s\n", what);
    }
}

void secao(const char* nome) { std::printf("\n== %s ==\n", nome); }

// Imprime as duas strings em hex quando diferem, para a falha dizer ONDE.
void compara(const std::string& esperado, const std::string& obtido, const char* what) {
    if (esperado == obtido) {
        ++g_ok;
        std::printf("  ok    %s (%zu bytes)\n", what, esperado.size());
        return;
    }
    ++g_falhas;
    std::printf("  FALHA %s — esperado %zu bytes, obtido %zu\n", what, esperado.size(),
                obtido.size());
    const size_t n = std::min(esperado.size(), obtido.size());
    for (size_t i = 0; i < n; ++i) {
        if ((unsigned char)esperado[i] != (unsigned char)obtido[i]) {
            std::printf("        primeiro byte diferente: posição %zu, esperado 0x%02x, "
                        "obtido 0x%02x\n",
                        i, (unsigned char)esperado[i], (unsigned char)obtido[i]);
            break;
        }
    }
}

}  // namespace

int main() {
    std::printf("SpectralTokenizer — o round-trip é o contrato\n");

    winnex_nano::SpectralTokenizer tok(64);

    // ── 1. round-trip em textos que exercitam a codificação por fase ──────
    secao("round-trip (encode/decode)");
    {
        const char* casos[] = {
            "ola mundo 123",              // ASCII simples
            "ação, coração, não",         // acentos: multibyte UTF-8
            "OK! 😊",                     // emoji: 4 bytes por caractere
            "",                           // vazio
            "a",                          // um byte
            "\x00",                       // byte NULO — o caso que some em `strlen`
            "\xff\xfe",                   // bytes altos
        };
        for (const char* caso : casos) {
            std::string s(caso);
            if (std::string(caso) == "\x00") s = std::string(1, '\0');
            if (std::string(caso) == "\xff\xfe") s = std::string("\xff\xfe", 2);
            const auto estados = tok.encode(s);
            compara(s, tok.decode(estados), s.empty() ? "texto vazio"
                                                      : (s.size() == 1 ? "1 byte" : "texto"));
        }
    }

    // ── 2. o modo COMPACTO ────────────────────────────────────────────────
    //
    // A afirmação do cabeçalho: "by the sampling theorem only ONE sample (j=0)
    // is needed to recover the phase — no embed_dim redundancy". Se for
    // verdade, `encode_compact` guarda 1 fase por byte e o decode reconstrói.
    secao("round-trip (encode_compact/decode_compact)");
    {
        const char* casos[] = {"ola mundo 123", "coração", "OK! 😊", "a"};
        for (const char* caso : casos) {
            std::string s(caso);
            const auto estados = tok.encode_compact(s);
            compara(s, tok.decode_compact(estados), "texto");
        }
    }

    // ── 3. a fase é a da fórmula ─────────────────────────────────────────
    //
    // Para o modo j=0 e pos=0: ψ = e^{i·b·2π/256}, então arg(ψ) = b·2π/256.
    // Isto é a CONTA, não uma segunda cópia do encoder: se o encoder tiver
    // um offset errado, ele continua invertendo a si mesmo e o round-trip
    // passa — só a fase absoluta revela.
    secao("a fase é a da fórmula (b·2π/256 em j=0, pos=0)");
    {
        std::string s(1, (char)'A');            // 'A' = 0x41 = 65
        const auto estados = tok.encode(s);
        check(!estados.empty(), "encode produz estados");
        if (!estados.empty()) {
            const auto& q = estados[0];         // Quat{w,x,y,z}, ψ = w + i·x
            const double fase = std::atan2((double)q.x, (double)q.w);
            const double esperado = 65.0 * 2.0 * M_PI / 256.0;
            // ψ está no círculo unitário? (amp = 1.0 pelo contrato)
            const double norma = std::sqrt((double)q.w * q.w + (double)q.x * q.x);
            std::printf("      fase = %.6f rad | esperado %.6f rad | ‖ψ‖ = %.6f\n",
                        fase, esperado, norma);
            check(std::fabs(fase - esperado) < 1e-4, "arg(ψ) bate com b·2π/256");
            check(std::fabs(norma - 1.0) < 1e-4, "ψ é unitário (fase pura)");
        }
    }

    // ── 4. determinismo ──────────────────────────────────────────────────
    secao("determinismo");
    {
        std::string s = "deterministico por construcao";
        const auto a = tok.encode(s);
        const auto b = tok.encode(s);
        bool igual = a.size() == b.size();
        if (igual) {
            for (size_t i = 0; i < a.size(); ++i) {
                igual = igual && a[i].w == b[i].w && a[i].x == b[i].x &&
                        a[i].y == b[i].y && a[i].z == b[i].z;
            }
        }
        check(igual, "duas codificações dão exatamente os mesmos estados");
    }

    // ── 5. decode_fft é alias de decode ──────────────────────────────────
    secao("decode_fft é alias de decode");
    {
        std::string s = "alias";
        const auto est = tok.encode(s);
        compara(tok.decode(est), tok.decode_fft(est), "decode_fft == decode");
    }

    // ── 6. o histograma é discriminativo ────────────────────────────────
    //
    // O header diz: "the raw spectral average collapses (cos ~0.99), while the
    // character histogram discriminates well (cos 0.13-0.60)". Se dois textos
    // diferentes derem cosseno ≈ 1, o histograma não serve para busca.
    secao("o histograma discrimina (não colapsa)");
    {
        const auto h1 = tok.encode_histogram("o gato subiu no telhado");
        const auto h2 = tok.encode_histogram("a bolsa de valores caiu hoje");
        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        const size_t n = std::min(h1.size(), h2.size());
        for (size_t i = 0; i < n; ++i) {
            dot += (double)h1[i] * h2[i];
            n1 += (double)h1[i] * h1[i];
            n2 += (double)h2[i] * h2[i];
        }
        const double cos = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-12);
        std::printf("      cos(histograma gato, histograma bolsa) = %.4f\n", cos);
        check(h1.size() == h2.size() && !h1.empty(), "os dois histogramas têm o mesmo tamanho");
        check(cos < 0.95, "textos diferentes NÃO colapsam em cos ≈ 1");
    }

    std::printf("\n%d ok, %d falha(s)\n", g_ok, g_falhas);
    if (g_falhas != 0) {
        std::printf("ALL TESTS FAILED?\n");
        return 1;
    }
    std::printf("ALL TESTS PASSED\n");
    return 0;
}
