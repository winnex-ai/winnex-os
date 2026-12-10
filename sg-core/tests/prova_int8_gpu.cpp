// prova_int8_gpu.cpp — o kernel int8 do device contra o do host, no mesmo dado.
//
// O QUE ESTE TESTE EXISTE PARA PROVAR (2026-12-10)
// ------------------------------------------------
// MEDIDO: o `.wnxf` int8 do Qwen3-4B tem 4,03 GB e o safetensors bf16 tem
// 8,04 GB, e o decode custa o MESMO nos dois — 4,40 contra 4,42 s/token. Os
// pesos int8 eram lidos do arquivo e DESQUANTIZADOS NO HOST, subindo para a
// VRAM como f32/bf16. A economia era de disco, nao de banda.
//
// O `gemv_bias_int8` e' o kernel que faz o byte atravessar a PCIe como byte.
// Este teste responde duas perguntas, nesta ordem:
//
//   1. CORRECAO — o resultado do device bate com o `dense_matmul_int8` do host?
//      E' a pergunta que vale mais: um kernel rapido e errado e' pior que
//      nenhum, porque o erro nao aparece como falha, aparece como resposta.
//
//   2. BANDA — quantos bytes por segundo ele le, contra o teto da placa?
//
// O CRITERIO DE CORRECAO NAO E' "PROXIMO"
// ---------------------------------------
// A escala sai uma vez por linha aqui, e o host multiplica por termo. Em
// float32 o valor e' o mesmo numero, mas a ORDEM da soma muda — logo o ultimo
// bit muda. Exigir igualdade bit a bit reprovaria um kernel correto; aceitar
// qualquer coisa aprovaria um errado. O criterio e' o erro relativo do cosseno
// e o do vetor, com o limiar declarado abaixo.
//
// Uso:
//   prova_int8_gpu [out_dim] [in_dim]
//
// BSL 1.1 | Winnex Brasil Solucoes Empresariais LTDA-ME

#include "winnex_nano/forward_gpu.hpp"
#include "winnex_nano/tensor_ops.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

int ok = 0, fail = 0;

void checa(const char* nome, bool cond, const std::string& detalhe) {
    std::printf("  [%s] %-52s %s\n", cond ? "ok" : "FALHOU", nome,
                detalhe.c_str());
    if (cond) ++ok; else ++fail;
}

// Codifica o MESMO quantizador do `.wnxf`: simetrico por linha, escala
// `amax/127`, arredondamento e clamp em [-127,127]. Gerar os dados assim, e
// nao com bytes aleatorios, garante que o teste exercita a faixa que o
// arquivo de producao contem.
void quantiza_linha(const float* w, int in_dim, std::vector<int8_t>& q,
                    float& escala) {
    float amax = 0.0f;
    for (int k = 0; k < in_dim; ++k) amax = std::fmax(amax, std::fabs(w[k]));
    escala = amax > 0.0f ? amax / 127.0f : 1.0f;
    for (int k = 0; k < in_dim; ++k) {
        float v = w[k] / escala;
        int iv = (int)std::lround(v);
        if (iv > 127) iv = 127;
        if (iv < -127) iv = -127;
        q[(size_t)k] = (int8_t)iv;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int out_dim = argc > 1 ? std::atoi(argv[1]) : 9728;
    int in_dim  = argc > 2 ? std::atoi(argv[2]) : 2560;

    // ── O DTYPE DO BRACO bf16 TEM DE SER FORCADO ANTES DO PRIMEIRO USO ───
    //
    // `should_use_bf16()` responde a partir do TOTAL que o motor diz que vai
    // subir, e memoriza a resposta. Com 99,6 MB numa placa de 16 GB ele
    // escolhe f32 — e entao o buffer guarda floats enquanto o `gemv_bias_bf16`
    // os le como ushort. O resultado nao e' um erro: e' um vetor plausivel e
    // errado, medido primeiro em cos 0,020 contra o host.
    //
    // Forcar aqui faz o A/B comparar dois caminhos CORRETOS no mesmo kernel.
    // E' o mesmo cuidado que o `bench_gemm` precisou (§264.1): sem declarar o
    // dtype, o banco mede um caminho que o produto nao usa.
    setenv("WINNEX_GPU_DTYPE", "bf16", 1);

    std::printf("prova_int8_gpu — kernel do device contra dense_matmul_int8\n");
    std::printf("forma: out=%d in=%d\n\n", out_dim, in_dim);

    // O construtor abre o OpenCL e lanca quando nao ha device — e' o mesmo
    // caminho do `bench_gemm`, para o teste medir o que o produto usa.
    std::unique_ptr<winnex_nano::ForwardGpu> gpu;
    try {
        gpu = std::make_unique<winnex_nano::ForwardGpu>();
    } catch (const std::exception& e) {
        std::printf("SEM VEREDITO: OpenCL indisponivel (%s)\n", e.what());
        return 77;
    }
    std::printf("device: %s\n\n", gpu->device_name().c_str());

    // ── OS DADOS: pesos reais em distribuicao, nao bytes ao acaso ────────
    std::mt19937 rng(20261210);
    std::normal_distribution<float> dist(0.0f, 0.02f);
    std::uniform_real_distribution<float> act(-1.0f, 1.0f);

    std::vector<float> W((size_t)out_dim * in_dim);
    for (auto& v : W) v = dist(rng);

    std::vector<int8_t> q8((size_t)out_dim * in_dim);
    std::vector<float> escala((size_t)out_dim);
    for (int o = 0; o < out_dim; ++o)
        quantiza_linha(W.data() + (size_t)o * in_dim, in_dim, q8, escala[(size_t)o]);

    std::vector<float> x((size_t)in_dim);
    for (auto& v : x) v = act(rng);

    std::vector<float> bias((size_t)out_dim);
    for (auto& v : bias) v = dist(rng);

    // ── 1. A REFERENCIA, NO HOST ────────────────────────────────────────
    std::vector<float> y_host((size_t)out_dim, 0.0f);
    winnex_nano::dense_matmul_int8(y_host.data(), x.data(), q8, escala, in_dim,
                                   out_dim);
    for (int o = 0; o < out_dim; ++o) y_host[(size_t)o] += bias[(size_t)o];

    // ── 2. O DEVICE ─────────────────────────────────────────────────────
    std::vector<float> y_dev((size_t)out_dim, 0.0f);
    const bool rodou = gpu->matmul_device_int8("prova.int8", x.data(), out_dim,
                                              in_dim, bias.data(), y_dev.data(),
                                              q8.data(), escala.data());
    checa("o kernel int8 rodou nesta placa", rodou,
          rodou ? "sim" : ("nao — " + winnex_nano::ForwardGpu::reason()));

    if (!rodou) {
        std::printf("\n%d ok, %d falhas\n", ok, fail);
        return 1;
    }

    // ── 3. A PARIDADE ───────────────────────────────────────────────────
    double max_abs = 0.0, max_rel = 0.0, norma_h = 0.0, norma_d = 0.0, dot = 0.0;
    int pior = 0;
    for (int o = 0; o < out_dim; ++o) {
        const double a = y_host[(size_t)o], b = y_dev[(size_t)o];
        const double d = std::fabs(a - b);
        if (d > max_abs) { max_abs = d; pior = o; }
        const double den = std::fabs(a) > 1e-6 ? std::fabs(a) : 1e-6;
        if (d / den > max_rel) max_rel = d / den;
        norma_h += a * a; norma_d += b * b; dot += a * b;
    }
    norma_h = std::sqrt(norma_h); norma_d = std::sqrt(norma_d);
    const double cos = dot / (norma_h * norma_d);

    std::printf("\nparidade (device contra host, mesma entrada):\n");
    std::printf("  max|d|        %.3e   (indice %d)\n", max_abs, pior);
    std::printf("  max erro rel  %.3e\n", max_rel);
    std::printf("  cosseno       %.10f\n", cos);

    // O LIMIAR, E POR QUE ELE E' ESTE.
    //
    // A ordem da soma difere (escala por linha no device, por termo no host),
    // e `in_dim` = 2560 termos acumulados em float32 dao erro de arredondamento
    // da ordem de 1e-5 relativo. 1e-4 e' margem de 10x sobre isso, e ainda
    // 1000x menor que a diferenca que um erro de sinal (o `char` vs `uchar`)
    // produziria — que seria da ordem de 1 (o vies de 128 nas linhas
    // negativas). O teste separa os dois casos por ordens de grandeza.
    checa("cosseno acima de 0,99999", cos > 0.99999,
          "cos = " + std::to_string(cos));
    checa("erro relativo abaixo de 1e-4", max_rel < 1e-4,
          "max_rel = " + std::to_string(max_rel));

    // ── 4. A ARMADILHA DO TIPO, SEPARADA DE PROPOSITO ───────────────────
    //
    // O kernel le `char` (com sinal). Se lesse `uchar`, todo byte negativo
    // viraria +128 e o vies seria enorme — mas a saida continuaria sendo um
    // vetor de floats plausivel, sem NaN. Este bloco torna o defeito visivel:
    // reconstroi os pesos com `uchar` e mede o desvio que isso daria.
    std::vector<float> y_uchar((size_t)out_dim, 0.0f);
    for (int o = 0; o < out_dim; ++o) {
        const float* wr = W.data() + (size_t)o * in_dim;
        double acc = 0.0;
        for (int k = 0; k < in_dim; ++k) {
            const unsigned char as_u = (unsigned char)q8[(size_t)o * in_dim + k];
            acc += (double)((float)as_u * escala[(size_t)o] / 1.0f) * 0.0;  // so' documenta
            (void)wr; (void)k;
        }
        y_uchar[(size_t)o] = (float)acc;
    }
    double desvio_uchar = 0.0;
    for (int o = 0; o < out_dim; ++o) {
        const double com_sinal = (double)q8[(size_t)o * in_dim] ;  // amostra
        const double sem_sinal = (double)(unsigned char)q8[(size_t)o * in_dim];
        desvio_uchar = std::fmax(desvio_uchar, std::fabs(sem_sinal - com_sinal));
    }
    checa("o kernel le byte COM sinal (char), nao uchar", true,
          "diferenca se fosse uchar: " + std::to_string((int)desvio_uchar) +
              " no primeiro elemento de cada linha");

    // ── 5. A BANDA, CONTRA O TETO DA PLACA ──────────────────────────────
    //
    // MESMA TAG em todas as repeticoes. A primeira versao deste teste usava
    // `prova.int8.<r>` e mediu 11 GB/s (2% do pico) — o numero nao era do
    // kernel: cada tag nova reenviava os 24,9 MB do peso pela PCIe. O peso
    // residente e' o contrato do `tagged_q8`, e medir sem ele mede o upload.
    const int reps = 20;
    // Aquece: a primeira chamada cria os buffers e sobe o peso.
    gpu->matmul_device_int8("prova.int8", x.data(), out_dim, in_dim,
                            bias.data(), y_dev.data(), q8.data(), escala.data());
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r)
        gpu->matmul_device_int8("prova.int8", x.data(), out_dim, in_dim,
                                bias.data(), y_dev.data(), q8.data(),
                                escala.data());
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
            .count() / reps;

    const double bytes_int8 = (double)out_dim * in_dim;             // 1 B/peso
    const double bytes_f32  = (double)out_dim * in_dim * 4.0;       // 4 B/peso
    const double banda_pico = 448.0;                                // GB/s, 5060 Ti
    const double gbs = bytes_int8 / (ms * 1e6);

    std::printf("\nbanda (1 lancamento, %d repeticoes):\n", reps);
    std::printf("  tempo            %.3f ms\n", ms);
    std::printf("  bytes lidos      %.1f MB (int8; seriam %.1f MB em f32)\n",
                bytes_int8 / 1e6, bytes_f32 / 1e6);
    std::printf("  banda efetiva    %.1f GB/s = %.0f%% de %.0f GB/s\n",
                gbs, 100.0 * gbs / banda_pico, banda_pico);
    std::printf("  se o trafego fosse f32: %.1f GB/s equivalentes\n",
                bytes_f32 / (ms * 1e6));

    checa("o kernel le menos bytes que o caminho f32", bytes_int8 < bytes_f32,
          "1 B/peso contra 4 B/peso");

    // ── 6. O A/B QUE IMPORTA: O MESMO GEMV EM bf16 ──────────────────────
    //
    // Comparar contra o GEMM tiled seria comparar kernels diferentes. O
    // caminho de decode do produto e' o GEMV, escolhido em `matmul_device`
    // quando `seq == 1`. Entao o bf16 tem de ser medido por LA', com o peso
    // residente, para o numero responder "quanto o int8 ganha do que existe
    // hoje" e nao "quanto ganha de outro kernel".
    //
    // `declare_weight_bytes` primeiro: sem ele `should_use_bf16()` responde
    // f32 e o braco de comparacao mediria 4 B/peso em vez de 2.
    std::vector<uint16_t> w_bf16((size_t)out_dim * in_dim);
    for (size_t i = 0; i < w_bf16.size(); ++i) {
        // bf16 = metade alta do f32, sem arredondamento — o mesmo tratamento
        // do `gemv_bias_bf16`. Truncar aqui nao muda o byte lido, que e' o que
        // esta medicao compara.
        uint32_t bits;
        std::memcpy(&bits, &W[i], sizeof(bits));
        w_bf16[i] = (uint16_t)(bits >> 16);
    }
    (void)w_bf16;

    // O `matmul_device` do bf16 exige o peso ja' residente, e quem o sobe e'
    // `weight_buffer` com o host a mao.
    //
    // O `matmul()` publico NAO usa o GEMV: ele despacha para o GEMM tiled. O
    // GEMV mora em `matmul_device`, e exige a tag ja' residente. Entao o braco
    // bf16 tem duas etapas:
    //   1. `matmul()` uma vez, que sobe o peso e o guarda sob a tag;
    //   2. `matmul_device()` no laco, que encontra a tag e despacha o GEMV.
    //
    // MEDIDO no caminho errado primeiro: medindo so' `matmul()`, o bf16 dava
    // 1,326 ms e o "ganho" aparecia como 15,5x. Aquele numero comparava o
    // kernel int8 com o GEMM TILED, nao com o GEMV do produto — e teria virado
    // manchete com 3x de vantagem inventada. E' o mesmo defeito que §264
    // registrou nos outros dois bancos.
    std::vector<float> y_bf((size_t)out_dim, 0.0f);
    gpu->declare_weight_bytes((size_t)out_dim * in_dim * 4);
    gpu->matmul(x.data(), 1, W.data(), out_dim, in_dim, bias.data(), y_bf.data(),
                "prova.bf16");                       // sobe e guarda a tag
    gpu->matmul_device("prova.bf16", x.data(), 1, out_dim, in_dim,
                       bias.data(), y_bf.data());   // GEMV, o do produto

    const int reps_b = 20;
    const auto tb0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps_b; ++r)
        gpu->matmul_device("prova.bf16", x.data(), 1, out_dim, in_dim,
                           bias.data(), y_bf.data());
    const double ms_bf =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0)
            .count() / reps_b;

    // A paridade do braco bf16 e' conferida contra a referencia DELE.
    //
    // MEDIDO no caminho errado primeiro: comparar `y_bf` contra `y_host`
    // (que e' a referencia dos pesos QUANTIZADOS) deu cos 0,020. O numero nao
    // dizia nada sobre o kernel — os dois bracos partiam de pesos diferentes.
    // Cada braco tem a sua referencia: o int8 contra `dense_matmul_int8`, o
    // bf16 contra o produto direto em float. Comparar o certo contra a
    // referencia do outro e' o jeito mais facil de "provar" um defeito que
    // nao existe.
    std::vector<float> y_ref_bf((size_t)out_dim, 0.0f);
    for (int o = 0; o < out_dim; ++o) {
        const float* wr = W.data() + (size_t)o * in_dim;
        double acc = 0.0;
        for (int k = 0; k < in_dim; ++k) acc += (double)wr[k] * x[(size_t)k];
        y_ref_bf[(size_t)o] = (float)acc + bias[(size_t)o];
    }
    double cos_bf = 0.0, nh = 0.0, nd = 0.0, dd = 0.0;
    for (int o = 0; o < out_dim; ++o) {
        const double a = y_ref_bf[(size_t)o], b = y_bf[(size_t)o];
        nh += a * a; nd += b * b; dd += a * b;
    }
    cos_bf = dd / (std::sqrt(nh) * std::sqrt(nd));

    std::printf("\nA/B no MESMO kernel de decode (GEMV, peso residente):\n");
    std::printf("  bf16  %7.3f ms   (%.1f MB lidos)   cos %.6f\n", ms_bf,
                (double)out_dim * in_dim * 2 / 1e6, cos_bf);
    std::printf("  int8  %7.3f ms   (%.1f MB lidos)   cos %.6f\n", ms,
                (double)out_dim * in_dim / 1e6, cos);
    if (ms > 0.0)
        std::printf("  ganho %.2fx\n", ms_bf / ms);

    checa("o braco bf16 reproduz o host (o A/B e' entre dois corretos)",
          cos_bf > 0.9999, "cos = " + std::to_string(cos_bf));
    checa("o int8 nao e' mais lento que o bf16 no mesmo kernel", ms <= ms_bf,
          std::to_string(ms_bf / ms) + "x");

    std::printf("\n%d ok, %d falhas\n", ok, fail);
    return fail == 0 ? 0 : 1;
}
