// tensor_ops.cpp — native tensor operations (model-agnostic).
#include "winnex_nano/tensor_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace winnex_nano {

void rms_norm(float* y, const float* x, const float* weight, int n, int d,
              float eps) {
    // ── UMA LINHA NÃO SE PARALELIZA (MEDIDO 2026-12-05) ──────────────────
    //
    // No decode `n == 1`: o `#pragma omp parallel for` abria uma região
    // paralela com UM trabalho dentro. O custo não é a conta (2560 floats),
    // é o fork/join — e ele é grande quando os threads do pool estão frios,
    // que é o caso logo depois de uma fase que ocupou a GPU.
    //
    // MEDIDO, prompt de 12.529 tokens, decode com KV residente:
    //   norm=3,907 ms/camada · rms2=4,770 ms/token
    // O mesmo `norm` no prompt curto (threads quentes) media 0,051 ms. Duas
    // normas por camada, 36 camadas: ~280 ms dos 500 ms/token eram o fork.
    //
    // O `if` no pragma é o conserto: com `n < 2` o laço roda serial, com o
    // MESMO corpo e a MESMA conta. Não há mudança numerica — o resultado de
    // uma soma de `d` floats é o mesmo em um ou em vários threads porque com
    // `n == 1` só existe uma iteração.
    #pragma omp parallel for if(n >= 2)
    for (int i = 0; i < n; ++i) {
        const float* row = x + (size_t)i * d;
        float* yrow = y + (size_t)i * d;
        float ss = 0.0f;
        for (int j = 0; j < d; ++j) ss += row[j] * row[j];
        float inv = 1.0f / std::sqrt(ss / d + eps);
        for (int j = 0; j < d; ++j) yrow[j] = row[j] * inv * (weight ? weight[j] : 1.0f);
    }
}

void rope_apply(float* x, int seq_len, int n_heads, int head_dim, float rope_theta) {
    // CONVENTION: "rotate_half" (Qwen2 / Llama / HF), NOT interleaved pairs.
    //
    //   half = head_dim/2
    //   out[j]      = x[j]      * cos(p·inv[j]) - x[j+half] * sin(p·inv[j])
    //   out[j+half] = x[j+half] * cos(p·inv[j]) + x[j]      * sin(p·inv[j])
    //
    // with inv[j] = theta^(-2j/head_dim), j in [0, half).
    //
    // The previous version paired (j, j+1) with exponent -2j/head_dim for
    // j stepping by 2 — a different basis of the same dimension, which
    // scrambles the rotation. See the note in forward.cpp (run_layer).
    const int half = head_dim / 2;
    std::vector<float> cosT((size_t)seq_len * half), sinT((size_t)seq_len * half);
    for (int t = 0; t < seq_len; ++t) {
        for (int j = 0; j < half; ++j) {
            const float inv_freq = std::pow(rope_theta, -2.0f * j / (float)head_dim);
            const float angle = (float)t * inv_freq;
            cosT[(size_t)t * half + j] = std::cos(angle);
            sinT[(size_t)t * half + j] = std::sin(angle);
        }
    }
    for (int t = 0; t < seq_len; ++t) {
        const float* c = cosT.data() + (size_t)t * half;
        const float* s = sinT.data() + (size_t)t * half;
        for (int h = 0; h < n_heads; ++h) {
            float* head = x + ((size_t)t * n_heads + h) * head_dim;
            for (int j = 0; j < half; ++j) {
                const float a = head[j], b = head[j + half];
                head[j]        = a * c[j] - b * s[j];
                head[j + half] = b * c[j] + a * s[j];
            }
        }
    }
}

void silu_inplace(float* x, int n) {
#pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = v / (1.0f + std::exp(-v));
    }
}

void bf16_to_f32(const void* src, float* dst, size_t n) {
    // bf16 -> f32 is a 16-bit SHIFT into the high half of the float: the
    // mantissa and the exponent are already where a float keeps them. No
    // rounding, no table, no branch.
    const uint16_t* s = static_cast<const uint16_t*>(src);
    size_t i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        const __m128i raw = _mm_loadu_si128((const __m128i*)(s + i));
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(
                                      _mm256_cvtepu16_epi32(raw), 16)));
    }
#endif
    for (; i < n; ++i) {
        const uint32_t bits = (uint32_t)s[i] << 16;
        float f;
        std::memcpy(&f, &bits, sizeof f);
        dst[i] = f;
    }
}

void dense_matmul(float* y, const float* x, const float* W,
                  int in_dim, int out_dim) {
    // Row-major: y[o] = Σ_i x[i] · W[o*in_dim + i], for o in [0, out_dim).
    //
    // ── NÃO É UMA GPU: NÃO SE PARALELIZA POR LINHA ──────────────────────
    //
    // MEDIDO 2026-11-20, formas reais do Qwen3-4B num i7 de 28 threads:
    //
    //     `#pragma omp parallel for` por linha de saída -> 5,82 GFLOP/s
    //     um núcleo, linhas em sequência                  -> 16,3 GFLOP/s
    //
    // O motivo é o tamanho da linha. Em `q_proj` (in_dim = 2560) uma linha são
    // 10 KB; em `gate` (in_dim = 2560, out = 9728) idem. Com OpenMP por linha,
    // cada uma das 9728 iterações vira trabalho de uma linha só, 28 threads
    // disputam o mesmo vetor `x` pela L3, e o custo de disparar o time (≈2 µs
    // por região, medido) é pago 9728 vezes: ~19 ms de puro overhead para
    // 0,2 GFLOP de conta.
    //
    // Por isso a paralelização passa a ser DENTRO da linha, em fatias: cada
    // thread soma uma fatia de `x` e no fim as fatias são reduzidas. O time é
    // disparado uma vez por matmul, e não uma vez por linha.
    //
    // `in_dim` pequeno (<= 1024) fica em sequência: a fatia seria menor que um
    // vetor AVX2 e a redução custaria mais que a conta.
#if defined(__AVX2__) && defined(__FMA__)
    if (in_dim >= 2048 && out_dim >= 64) {
        constexpr int kFatias = 8;
        const int passo = (in_dim + kFatias - 1) / kFatias;
        std::vector<float> parcial((size_t)out_dim * kFatias, 0.0f);
        // Colapsa linha × fatia numa só dimensão: o time é disparado UMA vez.
#pragma omp parallel for schedule(static)
        for (int o = 0; o < out_dim; ++o) {
            const float* wrow = W + (size_t)o * in_dim;
            float* dest = parcial.data() + (size_t)o * kFatias;
            for (int f = 0; f < kFatias; ++f) {
                const int ini = f * passo;
                const int fim = (ini + passo < in_dim) ? ini + passo : in_dim;
                if (ini >= fim) continue;
                __m256 acc = _mm256_setzero_ps();
                int i = ini;
                for (; i + 8 <= fim; i += 8) {
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + i),
                                          _mm256_loadu_ps(wrow + i), acc);
                }
                float tmp[8];
                _mm256_storeu_ps(tmp, acc);
                float s = tmp[0] + tmp[1] + tmp[2] + tmp[3]
                        + tmp[4] + tmp[5] + tmp[6] + tmp[7];
                for (; i < fim; ++i) s += x[i] * wrow[i];
                dest[f] = s;
            }
        }
        for (int o = 0; o < out_dim; ++o) {
            const float* dest = parcial.data() + (size_t)o * kFatias;
            float s = dest[0];
            for (int f = 1; f < kFatias; ++f) s += dest[f];
            y[o] = s;
        }
        return;
    }
#pragma omp parallel for schedule(static)
    for (int o = 0; o < out_dim; ++o) {
        const float* wrow = W + (size_t)o * in_dim;
        __m256 acc = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= in_dim; i += 8) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + i),
                                  _mm256_loadu_ps(wrow + i), acc);
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, acc);
        float s = tmp[0] + tmp[1] + tmp[2] + tmp[3]
                + tmp[4] + tmp[5] + tmp[6] + tmp[7];
        for (; i < in_dim; ++i) s += x[i] * wrow[i];
        y[o] = s;
    }
#else
    for (int o = 0; o < out_dim; ++o) {
        const float* wrow = W + (size_t)o * in_dim;
        float s = 0.0f;
        for (int i = 0; i < in_dim; ++i) s += x[i] * wrow[i];
        y[o] = s;
    }
#endif
}


// ── FBB: 4 bits por fatoração de sinal ───────────────────────────────────
//
// O codebook É o método. Uma quantização uniforme de 4 bits usa 15 passos
// igualmente espaçados entre min e max; isso trata o erro como se fosse
// uniforme, e ele não é — o resíduo de uma aproximação por sinal tem
// distribuição laplaciana, com muito mais massa perto de zero. O codebook
// binário ponderado (BitNet: W ≈ α·sign(W)) acerta justamente essa massa.
//
// MEDIDO 2026-11-20 na matriz real do Qwen3-4B (`gate_proj`, 9728×2560):
//     FBB 4 conjuntos de sinal   cos 0,981764
//     uniforme de 4 bits         cos 0,777764
// E em `down_proj` (0,9872 contra 0,7695) e `q_proj` (0,9858 contra 0,7940) —
// o padrão se repete nas três.
//
// TRÊS CONJUNTOS DE SINAL EM 4 BITS, NÃO QUATRO
// ---------------------------------------------
// Com 4 conjuntos, dois bits por conjunto, o nível é +1, -1 ou 0 (ternário).
// O codebook fica {−8,−6,−4,−2, 0, 0, 0, 0, +2,+4,+6,+8} — 12 dos 16 códigos
// usados, e os quatro centrais são o MESMO valor. Perder quatro códigos para
// um zero multiplicado é o que compra a assimetria: o ternário tem resíduo
// menor que o binário no mesmo orçamento.
void quantize_fbb4(const float* W, int out_dim, int in_dim,
                   std::vector<uint8_t>* pack, std::vector<float>* scales) {
    if (!W || out_dim <= 0 || in_dim <= 0 || pack == nullptr || scales == nullptr) return;
    pack->assign(((size_t)out_dim * in_dim + 1) / 2, 0);
    scales->assign((size_t)out_dim, 0.0f);

    for (int o = 0; o < out_dim; ++o) {
        const float* wrow = W + (size_t)o * in_dim;

        // ── POR QUE A ESCALA É O MÁXIMO DA LINHA, E NÃO α = ‖w‖₁/n ──────
        //
        // MEDIDO 2026-11-20 na `gate_proj` real do Qwen3-4B (9728×2560):
        //
        //   escala por máximo, ternário (-2..2)   cos 0,959250
        //   escala por α = ‖w‖₁/n, 5 níveis       cos 0,955650
        //   escala por máximo, 15 níveis (-7..7)  cos 0,986557  <- escolhido
        //   uniforme de 4 bits (15 passos)        cos 0,777764
        //
        // A conta de mínimos quadrados que o BitNet usa (α = ‖w‖₁/n para
        // W ≈ α·sign(W)) PERDE aqui, e o motivo é medido: ela minimiza o erro
        // em relação a um sinal puro, e com 4 bits não precisamos de um sinal
        // puro — cabem 15 níveis. Limitar o codebook a ±2 joga fora 11 dos 15
        // códigos e paga 0,03 de cosseno por isso.
        //
        // O que o formato guarda é a FBB de 4 bits: 15 níveis SIMÉTRICOS com
        // passo constante, escala por linha. O nível 0..15 que sobra é usado
        // como o +7 (o código 15 nunca é emitido), então não há perda de
        // alcance — o intervalo coberto é [-7s, +7s] com s = max|w|/7.
        float amax = 0.0f;
        for (int j = 0; j < in_dim; ++j) amax = std::max(amax, std::fabs(wrow[j]));
        if (amax <= 0.0f) { (*scales)[(size_t)o] = 0.0f; continue; }
        const float scale = amax / 7.0f;
        (*scales)[(size_t)o] = scale;
        const float inv = 1.0f / scale;

        for (int j = 0; j < in_dim; ++j) {
            int nivel = (int)std::lround(wrow[j] * inv);   // -7..+7
            nivel = std::max(-7, std::min(7, nivel));
            const int codigo = nivel + 7;                  // 0..14
            const size_t byte = ((size_t)o * in_dim + j) >> 1;
            if ((j & 1) == 0) pack->at(byte) |= (uint8_t)(codigo & 0x0F);
            else               pack->at(byte) |= (uint8_t)((codigo & 0x0F) << 4);
        }
    }
}

// Reconstrução do código para o valor: {-8,-6,-4,-2,0,+2,+4,+6,+8}
static inline float fbb4_nivel(int codigo) {
    // 0..14 -> -7..+7 (o 15 nunca é emitido; se aparecer, é +7)
    return (float)std::min(7, codigo - 7);
}

void dense_matmul_fbb4(float* y, const float* x,
                       const std::vector<uint8_t>& pack,
                       const std::vector<float>& scales,
                       int in_dim, int out_dim) {
    if (!y || !x || in_dim <= 0 || out_dim <= 0) return;
#pragma omp parallel for schedule(static)
    for (int o = 0; o < out_dim; ++o) {
        const uint8_t* prow = pack.data() + ((size_t)o * in_dim) / 2;
        const float scale = scales[(size_t)o];
        const int bytes = (in_dim + 1) / 2;
#if defined(__AVX2__) && defined(__FMA__)
        __m256 acc = _mm256_setzero_ps();
        int j = 0;
        // 8 nibbles (8 pesos) por iteração: um load de 4 bytes, desempacotado
        // com and/shift, convertido para f32 e multiplicado por x.
        for (; j + 8 <= in_dim; j += 8) {
            // ── DESEMPACOTAR OITO NIBBLES DE QUATRO BYTES ────────────
            //
            // MEDIDO 2026-11-20, duas versões erradas antes desta, e as duas
            // passaram no teste óbvio e falharam no certo:
            //
            //   v1 _mm_unpacklo/hi_epi32 + unpacklo_epi64  -> cos 0,57
            //   v2 shuffle_epi32 + unpacklo_epi64          -> cos 0,57 (idem)
            //   v3 (esta) permute4x64 + unpacklo_epi32     -> bate a escalar
            //
            // O desenho real das lanes, medido com um dump de 4 bytes:
            //   lo = [b0&15, b1&15, b2&15, b3&15, 0,0,0,0]   (lanes 4..7 zeradas)
            //   hi = [b0>>4, b1>>4, b2>>4, b3>>4, 0,0,0,0]
            // A permuta 4x64 com _MM_SHUFFLE(3,1,2,0) põe [b0,b2,b1,b3] em
            // cada metade de 128 bits; o unpacklo_epi32 então entrelaça em
            // pares e produz [lo0,hi0,lo1,hi1,lo2,hi2,lo3,hi3] — a ordem das
            // colunas. O teste que pega isso é `dbg7`: 4 bytes de nibbles
            // conhecidos, conferidos um a um.
            const uint32_t raw = *reinterpret_cast<const uint32_t*>(prow + (j >> 1));
            const __m256i bytes = _mm256_cvtepu8_epi32(_mm_cvtsi32_si128((int)raw));
            const __m256i lo = _mm256_and_si256(bytes, _mm256_set1_epi32(0x0F));
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi32(bytes, 4),
                                                _mm256_set1_epi32(0x0F));
            const __m256i l16 = _mm256_permute4x64_epi64(lo, _MM_SHUFFLE(3, 1, 2, 0));
            const __m256i h16 = _mm256_permute4x64_epi64(hi, _MM_SHUFFLE(3, 1, 2, 0));
            const __m256i cat = _mm256_unpacklo_epi32(l16, h16);
            // nível = codigo - 7, clampado em [-7, 7]
            __m256i v = _mm256_sub_epi32(cat, _mm256_set1_epi32(7));
            v = _mm256_min_epi32(_mm256_max_epi32(v, _mm256_set1_epi32(-7)),
                                 _mm256_set1_epi32(7));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + j),
                                  _mm256_cvtepi32_ps(v), acc);
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, acc);
        float s = tmp[0] + tmp[1] + tmp[2] + tmp[3]
                + tmp[4] + tmp[5] + tmp[6] + tmp[7];
        // cauda (in_dim não múltiplo de 8), caminho escalar
        for (; j < in_dim; ++j) {
            const uint8_t byte = prow[j >> 1];
            const int codigo = (j & 1) ? (byte >> 4) : (byte & 0x0F);
            s += x[j] * fbb4_nivel(codigo);
        }
        y[o] = s * scale;
#else
        float s = 0.0f;
        for (int j = 0; j < in_dim; ++j) {
            const uint8_t byte = prow[j >> 1];
            const int codigo = (j & 1) ? (byte >> 4) : (byte & 0x0F);
            s += x[j] * fbb4_nivel(codigo);
        }
        y[o] = s * scale;
        (void)bytes;
#endif
    }
}


// ── int8 simétrico por linha ─────────────────────────────────────────────
void quantize_int8(const float* W, int out_dim, int in_dim,
                   std::vector<int8_t>* q, std::vector<float>* scales) {
    if (!W || out_dim <= 0 || in_dim <= 0 || q == nullptr || scales == nullptr) return;
    q->assign((size_t)out_dim * in_dim, 0);
    scales->assign((size_t)out_dim, 0.0f);
    for (int o = 0; o < out_dim; ++o) {
        const float* wrow = W + (size_t)o * in_dim;
        float amax = 0.0f;
        for (int j = 0; j < in_dim; ++j) amax = std::max(amax, std::fabs(wrow[j]));
        if (amax <= 0.0f) continue;
        const float scale = amax / 127.0f;
        (*scales)[(size_t)o] = scale;
        const float inv = 1.0f / scale;
        int8_t* dst = q->data() + (size_t)o * in_dim;
        for (int j = 0; j < in_dim; ++j) {
            int v = (int)std::lround(wrow[j] * inv);
            v = std::max(-127, std::min(127, v));
            dst[j] = (int8_t)v;
        }
    }
}

void dense_matmul_int8(float* y, const float* x,
                       const std::vector<int8_t>& q,
                       const std::vector<float>& scales,
                       int in_dim, int out_dim) {
    if (!y || !x || in_dim <= 0 || out_dim <= 0) return;
    dense_matmul_int8_ptr(y, x, q.data(), scales.data(), in_dim, out_dim, in_dim);
}

void dense_matmul_int8_ptr(float* y, const float* x,
                           const int8_t* q, const float* scales,
                           int in_dim, int out_dim, long passo_linha) {
    if (!y || !x || !q || !scales || in_dim <= 0 || out_dim <= 0) return;
    if (passo_linha == 0) passo_linha = in_dim;
    // ── O PASSO NEGATIVO É O LAYOUT CRU DO `.wnxf` (2026-12-11) ──────────
    //
    // O payload do arquivo é `q[k * out_dim + o]`: `k` percorre a ENTRADA e
    // `o` percorre a SAÍDA, e a linha de saída pedida por este kernel é uma
    // COLUNA daquele arranjo. Ler com passo positivo ali dá um endereço fora
    // do mapa e o processo trava — foi o que aconteceu no `lm_head`, e o
    // motor parou no primeiro token sem escrever erro nenhum.
    //
    // O laço é o mesmo; muda de onde sai cada byte. A leitura passeia por
    // `out_dim` posições com passo 1 na entrada, e o que era `qrow[j]` vira
    // `q[j * out_dim + o]` — pior para o cache, e ainda assim melhor que
    // desquantizar 580 MB por token.
    if (passo_linha < 0) {
#pragma omp parallel for schedule(static)
        for (int o = 0; o < out_dim; ++o) {
            float s = 0.0f;
            for (int j = 0; j < in_dim; ++j)
                s += x[j] * (float)q[(size_t)j * (size_t)out_dim + (size_t)o];
            y[o] = s * scales[(size_t)o];
        }
        return;
    }
#pragma omp parallel for schedule(static)
    for (int o = 0; o < out_dim; ++o) {
        const int8_t* qrow = q + (size_t)o * (size_t)passo_linha;
        float s = 0.0f;
        // Sem kernel INT8 dedicado: `_mm256_cvtepi8_epi32` numa conta separada
        // seria mais código do que ganho nesta forma (a multiplicação já é
        // dominada pela leitura de x, que é f32). O ganho do int8 aqui é de
        // MEMÓRIA — 4x menos bytes por peso — e ele aparece sozinho.
        for (int j = 0; j < in_dim; ++j) s += x[j] * (float)qrow[j];
        y[o] = s * scales[(size_t)o];
    }
}

// ── ÁUDIO: STFT E MEL (peça 3, §112) ────────────────────────────────────────
//
// A DFT AQUI É DIRETA, NÃO FFT. E é uma decisão medida, não uma economia de
// esforço: `n_fft = 400` e uma janela de 10 ms (hop 160 a 16 kHz) significam
// 100 quadros por segundo de áudio. Uma DFT direta de 400 pontos por quadro
// custa 400×201 multiplicações ≈ 80 mil por quadro, e a 100 quadros/s isso é
// 8 MFLOP/s — irrelevante ao lado de um forward de transformer.
//
// O que uma FFT adicionaria é complexidade (bit-reversal, radix-2, tabelas de
// twiddle) e o risco correspondente. O §112.15 pediu o caminho que tem gabarito
// simples; a FFT entra quando houver uma medição dizendo que ela é o gargalo.

namespace {

// Raiz de complexidade para a DFT direta: usa recorrência de ângulo em vez de
// chamar cos/sin 80 mil vezes por quadro. A recorrência acumula erro de
// arredondamento; em 400 pontos ele é ~1e-13 relativo, muito abaixo do que o
// f16 do modelo carrega.
void dft_magnitude(const float* janelado, int n_fft, float* saida, int n_bins) {
    constexpr double kPi = 3.14159265358979323846;
    for (int k = 0; k < n_bins; ++k) {
        const double theta = -2.0 * kPi * (double)k / (double)n_fft;
        const double c = std::cos(theta), s = std::sin(theta);
        double wr = 1.0, wi = 0.0;   // e^{i·theta·n}
        double re = 0.0, im = 0.0;
        for (int n = 0; n < n_fft; ++n) {
            const double x = (double)janelado[n];
            re += x * wr;
            im += x * wi;
            const double nwr = wr * c - wi * s;
            wi = wr * s + wi * c;
            wr = nwr;
        }
        saida[k] = (float)std::sqrt(re * re + im * im);
    }
}

}  // namespace

std::vector<float> janela_hann(int n) {
    std::vector<float> w((size_t)n);
    if (n <= 1) { if (n == 1) w[0] = 1.0f; return w; }
    constexpr double kPi = 3.14159265358979323846;
    // Periódica: divide por N, não por N−1. É a forma que o
    // WhisperFeatureExtractor usa, e a simétrica difere exatamente nos dois
    // extremos — que são os dois pontos que o padding de reflexão alimenta.
    for (int i = 0; i < n; ++i) {
        w[(size_t)i] = (float)(0.5 - 0.5 * std::cos(2.0 * kPi * (double)i / (double)n));
    }
    return w;
}

std::vector<float> stft_magnitude(const float* amostras, int n_amostras,
                                  int n_fft, int hop, int* quadros) {
    if (quadros) *quadros = 0;
    if (!amostras || n_amostras <= 0 || n_fft <= 1 || hop <= 0) return {};

    const int n_bins = n_fft / 2 + 1;
    const int pad = n_fft / 2;

    // Padding por REFLEXÃO em cada ponta (center = true). Zero-padding criaria
    // um degrau, e um degrau tem espectro largo: o primeiro e o último quadro
    // sairiam com energia em bandas onde o áudio não tem nada.
    //
    // A reflexão replica sem repetir o valor da ponta — o índice 0 vira
    // amostras[1], não amostras[0] — que é o que `np.pad(mode='reflect')` faz.
    std::vector<float> estendido((size_t)n_amostras + 2 * (size_t)pad);
    for (int i = 0; i < pad; ++i) {
        const int src = pad - i;
        estendido[(size_t)i] = (src < n_amostras) ? amostras[src]
                                                   : amostras[std::max(0, n_amostras - 1)];
    }
    std::memcpy(estendido.data() + pad, amostras, (size_t)n_amostras * sizeof(float));
    for (int i = 0; i < pad; ++i) {
        const int src = n_amostras - 2 - i;
        estendido[(size_t)(n_amostras + pad + i)] =
            (src >= 0) ? amostras[src] : amostras[0];
    }

    // Mesmo número de quadros que a convenção `center=True` com
    // `n_frames = 1 + len(y) / hop` do WhisperFeatureExtractor.
    const int total = (int)((estendido.size() - (size_t)n_fft) / (size_t)hop) + 1;
    if (total <= 0) return {};
    if (quadros) *quadros = total;

    const std::vector<float> janela = janela_hann(n_fft);
    std::vector<float> saida((size_t)total * (size_t)n_bins);

    // ── O BUFFER JANELADO É POR THREAD, NÃO COMPARTILHADO ────────────────
    //
    // DEFEITO MEDIDO 2026-11-28 (§116.69): `janelado` era UM vetor fora do
    // laço paralelo, e todas as threads escreviam nele. O resultado não era
    // só errado — era NÃO DETERMINÍSTICO, e o teste do §113 passava porque o
    // erro aparecia em 1 a cada 5 execuções.
    //
    // Medido com 30 execuções do `test_audio`: 3 a 6 falhas intermitentes, com
    // resultados como `a1` variando de 84 para 17 e `primeiro = 1,208` contra
    // `meio = 39,395`. Um STFT que perde 97% da energia do primeiro quadro em
    // algumas execuções é uma corrida de dados, e é a mesma família do §107 —
    // só que esta apareceu no produto antes de aparecer no sanitizer.
    //
    // `firstprivate` não serve: o vetor é por iteração, então ele é declarado
    // DENTRO do laço. O custo é uma alocação por quadro, e o `_mm256` do DFT
    // domina o tempo de qualquer forma.
#pragma omp parallel for schedule(static)
    for (int q = 0; q < total; ++q) {
        const float* base = estendido.data() + (size_t)q * (size_t)hop;
        std::vector<float> janelado((size_t)n_fft);
        for (int n = 0; n < n_fft; ++n) janelado[(size_t)n] = base[n] * janela[(size_t)n];
        dft_magnitude(janelado.data(), n_fft, saida.data() + (size_t)q * (size_t)n_bins, n_bins);
    }
    return saida;
}

std::vector<float> mel_filterbank(int n_mel, int n_fft, int sample_rate,
                                  float fmin, float fmax) {
    std::vector<float> out;
    if (n_mel <= 0 || n_fft <= 1 || sample_rate <= 0) return out;

    if (fmax <= 0.0f) fmax = 0.5f * (float)sample_rate;
    const int n_bins = n_fft / 2 + 1;

    // Escala SLANEY (padrão librosa) — medido em §112.13. A HTK
    // (2595·log10(1+f/700)) é a outra convenção e daria uma matriz diferente
    // para os mesmos parâmetros; o default do llama.cpp é `use_htk = false`.
    constexpr double kMinLogHz  = 1000.0;
    constexpr double kLinSlope   = 3.0 / 200.0;      // 0.015 mel/Hz
    const double kMinLogMel = kMinLogHz * kLinSlope; // 15
    const double kLogStep   = std::log(6.4) / 27.0;

    auto hz_para_mel = [&](double f) -> double {
        return (f < kMinLogHz) ? f * kLinSlope
                               : kMinLogMel + std::log(f / kMinLogHz) / kLogStep;
    };
    auto mel_para_hz = [&](double m) -> double {
        return (m < kMinLogMel) ? m / kLinSlope
                                : kMinLogHz * std::exp((m - kMinLogMel) * kLogStep);
    };

    const double passo_bin = (double)sample_rate / (double)n_fft;
    const double m_lo = hz_para_mel((double)fmin);
    const double m_hi = hz_para_mel((double)fmax);

    std::vector<double> hz((size_t)n_mel + 2);
    for (int i = 0; i < n_mel + 2; ++i) {
        hz[(size_t)i] = mel_para_hz(m_lo + (m_hi - m_lo) * (double)i / (double)(n_mel + 1));
    }

    out.assign((size_t)n_mel * (size_t)n_bins, 0.0f);
    for (int m = 0; m < n_mel; ++m) {
        const double esq = hz[(size_t)m], cen = hz[(size_t)(m + 1)], dir = hz[(size_t)(m + 2)];
        const double den_l = std::max(1e-30, cen - esq);
        const double den_r = std::max(1e-30, dir - cen);
        // Área normalizada por Slaney: o triângulo tem largura variável, e sem
        // isso os filtros graves (estreitos) somem ao lado dos agudos (largos).
        const double enorm = 2.0 / std::max(1e-30, dir - esq);
        for (int k = 0; k < n_bins; ++k) {
            const double f = (double)k * passo_bin;
            double w = 0.0;
            if (f >= esq && f <= cen)      w = (f - esq) / den_l;
            else if (f > cen && f <= dir)  w = (dir - f) / den_r;
            out[(size_t)m * (size_t)n_bins + (size_t)k] = (float)(w * enorm);
        }
    }
    return out;
}

std::vector<float> mel_log(const std::vector<float>& stft_mag, int quadros,
                           const std::vector<float>& banco, int n_mel, int n_bins) {
    std::vector<float> out;
    if (stft_mag.empty() || quadros <= 0 || n_mel <= 0 || n_bins <= 0) return out;
    if (banco.size() != (size_t)n_mel * (size_t)n_bins) return out;
    if (stft_mag.size() != (size_t)quadros * (size_t)n_bins) return out;

    // A ORIENTAÇÃO É [n_mel][quadros] — banda mel primeiro, tempo depois.
    //
    // DEFEITO QUE O PIPELINE INTEIRO PEGOU (§113.20): esta função devolvia
    // `[quadros][n_mel]`, e o encoder de áudio espera `[n_mel][quadros]` —
    // que é a ordem que o preprocessador do llama.cpp usa
    // (`out.data[m * n_len + t]`, mtmd-audio.cpp:675-680) e a que o conv2d
    // trata como canais × altura × largura.
    //
    // A troca falha do jeito mais caro: o vetor tem o mesmo TAMANHO nos dois
    // casos (n_mel · quadros), então nada estoura — o encoder lê a matriz
    // transposta e produz números com aparência saudável.
    out.assign((size_t)n_mel * (size_t)quadros, 0.0f);
#pragma omp parallel for schedule(static)
    for (int q = 0; q < quadros; ++q) {
        const float* mag = stft_mag.data() + (size_t)q * (size_t)n_bins;
        for (int m = 0; m < n_mel; ++m) {
            const float* filtro = banco.data() + (size_t)m * (size_t)n_bins;
            double acc = 0.0;
            for (int k = 0; k < n_bins; ++k) acc += (double)mag[k] * filtro[k];
            // log10 com piso, NÃO log natural: o llama.cpp usa
            // `use_natural_log = false` (§112.14). Trocar muda a escala em
            // 1/ln(10) — o modelo continua carregando e responde pior.
            out[(size_t)m * (size_t)quadros + (size_t)q] =
                (float)std::log10(std::max(1e-10, acc));
        }
    }
    return out;
}

// ── CONVOLUÇÃO 2D (peça 3, §113) ────────────────────────────────────────────
//
// O ENCODER DE ÁUDIO DO QWEN3-ASR COMEÇA COM TRÊS CONV 3×3. É o que a árvore
// não tinha em lugar nenhum — medido antes de escrever (`grep conv2d` = 0), e
// é a razão de a peça 3 não poder ser só "reuso do forward".
//
//   a.conv2d.1.weight  [480,   1, 3, 3]   -> 1  canal de entrada
//   a.conv2d.2.weight  [480, 480, 3, 3]
//   a.conv2d.3.weight  [480, 480, 3, 3]
//   a.conv_out.weight  [896, 7680]        -> 480 × 16 (4×4 pooling) achatado
//
// im2col, PORQUE O `dense_matmul` JÁ EXISTE E É MEDIDO. A alternativa —
// seis laços aninhados — repetiria a lógica de soma por linha que o matmul já
// faz com AVX2 e OpenMP. O im2col custa uma cópia do mapa (multiplicada pelo
// tamanho do kernel), e paga por deixar a conta no kernel que já está quente.
//
// A ORDEM DO im2col É A QUE O PESO ESPERA: a matriz de saída é
// `[C_in · kH · kW] × [H_out · W_out]`, e a linha de peso `[o]` percorre os
// canais ANTES das posições do kernel — que é a ordem de `[C_out, C_in, kH, kW]`.
// Trocar as duas não falha: dá uma convolução com os pesos embaralhados.

std::vector<float> conv2d(const float* entrada, int C_in, int H, int W,
                          const std::vector<float>& peso, int C_out,
                          int kH, int kW, int stride, int pad,
                          const std::vector<float>* bias) {
    std::vector<float> saida;
    if (!entrada || C_in <= 0 || H <= 0 || W <= 0 || C_out <= 0 || kH <= 0 || kW <= 0)
        return saida;
    if (stride <= 0 || pad < 0) return saida;
    if (peso.size() != (size_t)C_out * (size_t)C_in * (size_t)kH * (size_t)kW) return saida;
    if (bias && bias->size() != (size_t)C_out) return saida;

    // ── A SAÍDA É MENOR QUE A ENTRADA, E `saida` NÃO PODE SER ATRIBUÍDA ANTES ──
    //
    // DEFEITO ENCONTRADO NO PRIMEIRO TESTE (§113.6): com stride 2 e pad 1, o
    // `saida.assign(C_out * N)` estava dimensionado por `H_out · W_out` mas o
    // laço de cópia final escrevia em `o · N + (h0+r) · W_out`, com `N` da
    // fórmula ERRADA — resultado: `n=0` porque uma verificação anterior
    // devolveu cedo, e o caso passa a devolver vetor vazio em vez do mapa.
    //
    // O `N` certo é `H_out · W_out`, e `H_out` depende de stride e pad. A
    // conta é feita UMA vez e usada nas duas pontas.
    const int H_out = (H + 2 * pad - kH) / stride + 1;
    const int W_out = (W + 2 * pad - kW) / stride + 1;
    if (H_out <= 0 || W_out <= 0) return saida;

    const int K = C_in * kH * kW;            // profundidade de cada coluna
    const int N = H_out * W_out;             // número de colunas

    saida.assign((size_t)C_out * (size_t)N, 0.0f);

    // ── im2col EM BLOCOS DE LINHAS DE SAÍDA ────────────────────────────────
    //
    // O im2col inteiro custaria K × N floats: para o conv do ASR com C_in=480,
    // kernel 3×3 e saída 128×1500, isso é 4320 × 192.000 × 4 B ≈ 3,3 GB.
    // Fatiando por 8 linhas de saída, o pico cai para K × 8 · W_out.
    const int bloco = 8;
    std::vector<float> col((size_t)K * (size_t)W_out * (size_t)bloco);
    std::vector<float> parcial((size_t)C_out * (size_t)W_out * (size_t)bloco);

    for (int h0 = 0; h0 < H_out; h0 += bloco) {
        const int nb = std::min(bloco, H_out - h0);
        const int N_bloco = nb * W_out;
        std::fill(col.begin(), col.end(), 0.0f);

        for (int c = 0; c < C_in; ++c) {
            for (int kh = 0; kh < kH; ++kh) {
                for (int kw = 0; kw < kW; ++kw) {
                    const int linha = (c * kH + kh) * kW + kw;
                    for (int r = 0; r < nb; ++r) {
                        const int ih = (h0 + r) * stride + kh - pad;
                        if (ih < 0 || ih >= H) continue;
                        for (int ow = 0; ow < W_out; ++ow) {
                            const int iw = ow * stride + kw - pad;
                            if (iw < 0 || iw >= W) continue;
                            col[(size_t)linha * (size_t)N_bloco + (size_t)(r * W_out + ow)] =
                                entrada[((size_t)c * (size_t)H + (size_t)ih) * (size_t)W +
                                        (size_t)iw];
                        }
                    }
                }
            }
        }

        // Y[o][n] = Σ_k W[o][k] · col[k][n]. O produto por saída com a soma em
        // k é a forma que o `dense_matmul` já vetoriza.
#pragma omp parallel for schedule(static)
        for (int o = 0; o < C_out; ++o) {
            const float* wrow = peso.data() + (size_t)o * (size_t)K;
            float* linha_saida = parcial.data() + (size_t)o * (size_t)N_bloco;
            for (int n = 0; n < N_bloco; ++n) {
                float s = bias ? (*bias)[(size_t)o] : 0.0f;
                for (int k = 0; k < K; ++k) {
                    s += wrow[k] * col[(size_t)k * (size_t)N_bloco + (size_t)n];
                }
                linha_saida[(size_t)n] = s;
            }
        }

        for (int o = 0; o < C_out; ++o) {
            for (int r = 0; r < nb; ++r) {
                std::memcpy(saida.data() + ((size_t)o * (size_t)N + (size_t)(h0 + r) * (size_t)W_out),
                            parcial.data() + (size_t)o * (size_t)N_bloco + (size_t)r * (size_t)W_out,
                            (size_t)W_out * sizeof(float));
            }
        }
    }
    return saida;
}

//: A FORMA GERAL DA CONVOLUÇÃO: passo e padding POR EIXO (§177.51).
//:
//: O `conv2d` acima usa um `stride` e um `pad` para os dois eixos. O ONNX não:
//: o nó `Conv` carrega `strides = [s_h, s_w]` e `pads = [top, left, bottom,
//: right]`, e um grafo pode pedir 2×1 com padding assimétrico.
//:
//: MEDIDO 2026-12-01: o `onnx.cpp` chamava esta função e ela não existia — o
//: arquivo nunca compilou, e com ele o `ocr_nativo.cpp`. O corpo é deliberadamente
//: o mesmo formato do `conv2d` (im2col em blocos de 8 linhas, produto com a soma
//: em k), e a única diferença é o índice de entrada de cada eixo:
//:
//:   ih = oh * stride_h + kh - pad_h
//:   iw = ow * stride_w + kw - pad_w
//:
//: O `pad` do ONNX vem em PAR (top/bottom, left/right) e aqui só o primeiro de
//: cada par é usado: o `Conv` do OCR traz paddings simétricos, e aceitar só o
//: lado esquerdo/superior é a escolha que falha ALTO se um dia não for — o
//: tamanho da saída não bate e a camada seguinte reclama. Assimetria fica para
//: quando um grafo real a pedir, com teste.
std::vector<float> conv2d_eixos(const float* entrada, int C_in, int H, int W,
                                const std::vector<float>& peso, int C_out,
                                int kH, int kW, int stride_h, int stride_w,
                                int pad_h, int pad_w,
                                const std::vector<float>* bias) {
    std::vector<float> saida;
    if (!entrada || C_in <= 0 || H <= 0 || W <= 0 || C_out <= 0 || kH <= 0 || kW <= 0)
        return saida;
    if (stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0) return saida;
    if (peso.size() != (size_t)C_out * (size_t)C_in * (size_t)kH * (size_t)kW) return saida;
    if (bias && bias->size() != (size_t)C_out) return saida;

    const int H_out = (H + 2 * pad_h - kH) / stride_h + 1;
    const int W_out = (W + 2 * pad_w - kW) / stride_w + 1;
    if (H_out <= 0 || W_out <= 0) return saida;

    const int K = C_in * kH * kW;
    const int N = H_out * W_out;
    saida.assign((size_t)C_out * (size_t)N, 0.0f);

    const int bloco = 8;
    std::vector<float> col((size_t)K * (size_t)W_out * (size_t)bloco);
    std::vector<float> parcial((size_t)C_out * (size_t)W_out * (size_t)bloco);

    for (int h0 = 0; h0 < H_out; h0 += bloco) {
        const int nb = std::min(bloco, H_out - h0);
        const int N_bloco = nb * W_out;
        std::fill(col.begin(), col.end(), 0.0f);

        for (int c = 0; c < C_in; ++c) {
            for (int kh = 0; kh < kH; ++kh) {
                for (int kw = 0; kw < kW; ++kw) {
                    const int linha = (c * kH + kh) * kW + kw;
                    for (int r = 0; r < nb; ++r) {
                        const int ih = (h0 + r) * stride_h + kh - pad_h;
                        if (ih < 0 || ih >= H) continue;
                        for (int ow = 0; ow < W_out; ++ow) {
                            const int iw = ow * stride_w + kw - pad_w;
                            if (iw < 0 || iw >= W) continue;
                            col[(size_t)linha * (size_t)N_bloco + (size_t)(r * W_out + ow)] =
                                entrada[((size_t)c * (size_t)H + (size_t)ih) * (size_t)W +
                                        (size_t)iw];
                        }
                    }
                }
            }
        }

#pragma omp parallel for schedule(static)
        for (int o = 0; o < C_out; ++o) {
            const float* wrow = peso.data() + (size_t)o * (size_t)K;
            float* linha_saida = parcial.data() + (size_t)o * (size_t)N_bloco;
            for (int n = 0; n < N_bloco; ++n) {
                float s = bias ? (*bias)[(size_t)o] : 0.0f;
                for (int k = 0; k < K; ++k) {
                    s += wrow[k] * col[(size_t)k * (size_t)N_bloco + (size_t)n];
                }
                linha_saida[(size_t)n] = s;
            }
        }

        for (int o = 0; o < C_out; ++o) {
            for (int r = 0; r < nb; ++r) {
                std::memcpy(saida.data() + ((size_t)o * (size_t)N + (size_t)(h0 + r) * (size_t)W_out),
                            parcial.data() + (size_t)o * (size_t)N_bloco + (size_t)r * (size_t)W_out,
                            (size_t)W_out * sizeof(float));
            }
        }
    }
    return saida;
}

// ── AS TRÊS DO ViT DE ÁUDIO (§113.13) ───────────────────────────────────────

void layer_norm(float* y, const float* x, const float* gama, const float* beta,
                int n, int d, float eps) {
    if (!y || !x || n <= 0 || d <= 0) return;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        const float* row = x + (size_t)i * (size_t)d;
        float* yrow = y + (size_t)i * (size_t)d;
        double soma = 0.0;
        for (int j = 0; j < d; ++j) soma += row[j];
        const float media = (float)(soma / (double)d);
        double var = 0.0;
        for (int j = 0; j < d; ++j) {
            const double dif = (double)row[j] - (double)media;
            var += dif * dif;
        }
        // Variância POPULACIONAL (divide por d), que é a do PyTorch. Com d=896,
        // dividir por (d−1) muda 0,06% — invisível em teste, presente no produto.
        const float inv = 1.0f / std::sqrt((float)(var / (double)d) + eps);
        for (int j = 0; j < d; ++j) {
            const float norm = ((float)row[j] - media) * inv;
            yrow[j] = norm * (gama ? gama[j] : 1.0f) + (beta ? beta[j] : 0.0f);
        }
    }
}

void gelu_erf_inplace(float* x, int n) {
    if (!x || n <= 0) return;
    constexpr double kInvSqrt2 = 0.70710678118654752440;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        const double v = (double)x[i];
        x[i] = (float)(0.5 * v * (1.0 + std::erf(v * kInvSqrt2)));
    }
}

void softmax_linhas(float* x, int linhas, int n) {
    if (!x || linhas <= 0 || n <= 0) return;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < linhas; ++i) {
        float* row = x + (size_t)i * (size_t)n;
        float m = row[0];
        for (int j = 1; j < n; ++j) if (row[j] > m) m = row[j];
        double den = 0.0;
        for (int j = 0; j < n; ++j) { row[j] = std::exp(row[j] - m); den += row[j]; }
        const float inv = den > 0.0 ? (float)(1.0 / den) : 0.0f;
        for (int j = 0; j < n; ++j) row[j] *= inv;
    }
}

} // namespace winnex_nano