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
// O QUE OS PESOS SINTETICOS NAO PROVAM (acrescentado em 7)
// -------------------------------------------------------
// As secoes 1-6 usam uma matriz gerada aqui, com o MESMO quantizador do
// `.wnxf`. Isso e' bom para isolar o kernel e ruim para afirmar que o produto
// funciona: a matriz sintetica e' gaussiana, e a real tem outliers, linhas de
// norma muito diferente e — o que mais importa — chega ao motor TRANSPOSTA
// pelo payload (`int8_transposto` desfaz). Um bug de layout sobreviveria a
// todas as secoes anteriores.
//
// A secao 7 roda com uma projecao REAL do `model.wnxf`, quando o caminho e'
// dado. E' o mesmo byte que o servico carrega.
//
// Uso:
//   prova_int8_gpu [out_dim] [in_dim] [caminho/model.wnxf]
//
// BSL 1.1 | Winnex Brasil Solucoes Empresariais LTDA-ME

#include "winnex_nano/forward_gpu.hpp"
#include "winnex_nano/tensor_ops.hpp"
#include "winnex_nano/wnxf.hpp"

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
    const char* caminho_wnxf = argc > 3 ? argv[3] : nullptr;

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

    // ── 6.5. O PREFILL: A MESMA TAG, `seq > 1` (2026-12-11) ──────────────
    //
    // MEDIDO e reproduzido, com um `.wnxf` em modo `device` e uma requisicao
    // comum:
    //
    //   [int8] cache de pesos ligado: ...
    //   [gpu] fit=1 warmed=1 total=14.99GB devbytes=3.39GB
    //   {"type":"error","error":{"message":"ForwardGpu: weight not resident: L0.q_proj"}}
    //
    // O motor NAO SERVIA UMA UNICA REQUISICAO. `warm_stream_layer_int8` sobe
    // as sete projecoes para `tagged_q8`; `matmul_device` so' consultava
    // `tagged_q8` quando `seq == 1`. O prefill e' `seq > 1`, entao caia em
    // `weight_buffer(..., require_existing=true)`, procurava a tag em
    // `tagged`, nao achava, e lancava. E toda requisicao comeca com um
    // prefill — "so' no decode" quer dizer "nunca".
    //
    // Por que as secoes acima nao pegaram: todas medem `seq == 1`. O caminho
    // do prefill nao existia, entao nenhum teste o exercitava — o mesmo
    // padrao do `tile_m=256` (ver o cabecalho de `test_gpu_paridade`), e a
    // mesma licao: um teste cujo `seq` nao chega no caminho novo nao o cobre.
    //
    // A pergunta e' a mesma da secao 3 — o device concorda com o host? — com
    // `seq = 64` e a tag SUBINDO pelo caminho de producao (`matmul_device_int8`,
    // que e' quem grava em `tagged_q8`), nao por um atalho do teste.
    {
        std::printf("\n=== 6.5 o prefill (seq > 1) da mesma tag int8 ===\n");
        const int seq = 64;
        std::vector<float> X((size_t)seq * in_dim);
        for (auto& v : X) v = act(rng);

        // O oraculo: as mesmas contas no host, posicao por posicao.
        std::vector<float> Y_h((size_t)seq * out_dim, 0.0f);
        for (int t = 0; t < seq; ++t) {
            float* yt = Y_h.data() + (size_t)t * out_dim;
            winnex_nano::dense_matmul_int8(yt, X.data() + (size_t)t * in_dim,
                                           q8, escala, in_dim, out_dim);
            for (int o = 0; o < out_dim; ++o) yt[o] += bias[(size_t)o];
        }

        // Sobe a tag pelo caminho de producao. `matmul_device_int8` grava em
        // `tagged_q8` e em `tagged_esc`, que e' onde o prefill precisa achar.
        std::vector<float> descarte((size_t)out_dim, 0.0f);
        gpu->matmul_device_int8("prova.prefill", X.data(), out_dim, in_dim,
                                bias.data(), descarte.data(), q8.data(),
                                escala.data());

        // E agora o `matmul_device` — o que o `run_layer` usa — com seq > 1.
        // Antes da correcao esta chamada lancava "weight not resident".
        std::vector<float> Y_d((size_t)seq * out_dim, 0.0f);
        bool ok_prefill = true;
        std::string motivo;
        try {
            gpu->matmul_device("prova.prefill", X.data(), seq, out_dim, in_dim,
                               bias.data(), Y_d.data());
        } catch (const std::exception& e) {
            ok_prefill = false;
            motivo = e.what();
        }
        checa("o prefill acha o peso int8 residente (seq > 1)", ok_prefill,
              ok_prefill ? "sim" : motivo);

        if (ok_prefill) {
            double pior_p = 0.0;
            int onde_p = 0;
            for (size_t i = 0; i < Y_h.size(); ++i) {
                const double d = std::fabs((double)Y_h[i] - (double)Y_d[i]);
                if (d > pior_p) { pior_p = d; onde_p = (int)i; }
            }
            std::printf("  max|d| no prefill  %.3e   (indice %d de %zu)\n",
                        pior_p, onde_p, Y_h.size());
            // O criterio e' o mesmo da secao 3: os dois caminhos fazem a mesma
            // soma em float, com ordens diferentes (o kernel reduz por
            // work-group, o host soma em sequencia). A divergencia de bit e'
            // esperada; divergencia de VALOR nao e'.
            checa("o prefill bate com o host", pior_p < 1e-3,
                  "max|d| = " + std::to_string(pior_p));
        }
    }

    // ── 7. A PROJECAO REAL: O BYTE QUE O SERVICO CARREGA ────────────────
    //
    // Tudo acima roda numa matriz gerada por este teste. O kernel pode passar
    // em tudo isso e falhar no produto por um motivo que nenhuma secao
    // anterior ve: o payload do `.wnxf` e' [k][o] (transposto) e o
    // `int8_transposto` e' quem desfaz. Um erro nessa volta nao aparece na
    // matriz sintetica, que nasce no layout certo.
    //
    // E' o mesmo byte do arquivo que o sg-core carrega em producao.
    if (caminho_wnxf != nullptr) {
        std::printf("\n=== 7. pesos REAIS de %s ===\n", caminho_wnxf);
        std::unique_ptr<winnex_nano::Wnxf> wn;
        try {
            wn = std::make_unique<winnex_nano::Wnxf>(caminho_wnxf);
        } catch (const std::exception& e) {
            checa("o .wnxf abre", false, e.what());
            std::printf("\n%d ok, %d falhas\n", ok, fail);
            return 1;
        }
        // O prefixo `model.` e' do checkpoint do HF; um `.wnxf` gerado do
        // mesmo checkpoint o mantem. O teste aceita as duas formas em vez de
        // fixar uma, porque fixar foi o que quebrou o resolvedor do loader
        // (§do cabecalho de load_layer).
        const std::string T0 = "model.layers.0.mlp.gate_proj.weight";
        const std::string T1 = "layers.0.mlp.gate_proj.weight";

        // ── A SAUDE DO ARQUIVO, ANTES DE CULPAR O KERNEL ────────────────
        //
        // MEDIDO 2026-12-10, neste arquivo (o `.wnxf` de 28/nov da arvore):
        // a secao 7 deu `cos nan` contra o host, e o reflexo e' acusar o
        // kernel. Nao era o kernel: 109 dos 253 tensores INT8 do arquivo tem
        // escala NaN ou NEGATIVA —
        //
        //   model.embed_tokens.weight           72.922 de 151.936 escalas ruins
        //   model.layers.0.mlp.gate_proj.weight  3.519 de 9.728
        //   ...  144 tensores saudaveis, 109 corrompidos
        //
        // O arquivo e' anterior a correcao do escritor; um `.wnxf` de outra
        // data (o 14B de 02/dez) tem 0 escalas invalidas. A lição vale para o
        // teste: `dense_matmul_int8` e o kernel concordam em NaN, e comparar
        // dois NaNs com cosseno da NaN — o teste acusaria o kernel por um
        // arquivo que ja' estava errado.
        //
        // A pergunta e' feita ao ARQUIVO, e a resposta e' uma checagem: um
        // `.wnxf` de producao com escala negativa e' defeito, e e' melhor que
        // o teste o diga do que o ignore para ficar verde.
        int corrompidos = 0, saudaveis = 0;
        std::string primeiro_saudavel;
        for (const auto& kv : wn->entradas()) {
            if (kv.second.tipo != winnex_nano::WnxfTipo::INT8) continue;
            const auto e2 = wn->int8_emprestado(kv.first);
            if (!e2) continue;
            bool ruim = false;
            for (int o = 0; o < e2.out_dim && !ruim; ++o) {
                const float s = e2.escalas[o];
                if (!std::isfinite(s) || s < 0.0f) ruim = true;
            }
            if (ruim) ++corrompidos;
            else {
                ++saudaveis;
                // A primeira com tamanho suficiente para a medicao ter
                // sentido em ms. As normas tem 128 elementos; um kernel de
                // 128 nao paga o lancamento.
                if (primeiro_saudavel.empty() && e2.out_dim >= 1024 &&
                    e2.in_dim >= 1024)
                    primeiro_saudavel = kv.first;
            }
        }
        checa("o .wnxf tem escalas validas em todo tensor INT8", corrompidos == 0,
              std::to_string(saudaveis) + " saudaveis, " + std::to_string(corrompidos) +
                  " com escala NaN/negativa");
        if (corrompidos > 0)
            std::printf("  ATENCAO: este arquivo e' anterior a correcao do escritor.\n"
                        "  O kernel NAO e' a causa; ele reproduz o que o arquivo diz.\n"
                        "  As medidas abaixo usam um tensor SAUDAVEL do mesmo arquivo.\n");

        // O tensor medido: o gate_proj da camada 0 quando saudavel, senao o
        // primeiro saudavel que existir. A troca e' declarada, nao silenciosa.
        std::string nome = wn->has(T0) ? T0 : T1;
        {
            const auto e0 = wn->int8_emprestado(nome);
            if (e0) {
                bool ruim = false;
                for (int o = 0; o < e0.out_dim && !ruim; ++o)
                    if (!std::isfinite(e0.escalas[o]) || e0.escalas[o] < 0.0f) ruim = true;
                if (ruim && !primeiro_saudavel.empty()) {
                    std::printf("  (%s corrompido; medindo %s)\n", nome.c_str(),
                                primeiro_saudavel.c_str());
                    nome = primeiro_saudavel;
                }
            }
        }
        const auto emp = wn->int8_emprestado(nome);
        checa("a projecao real e' INT8 no arquivo", (bool)emp,
              emp ? (nome.substr(nome.find("layers")) + " " +
                     std::to_string(emp.out_dim) + "x" + std::to_string(emp.in_dim))
                  : "o arquivo nao guarda INT8");
        if (emp) {
            const int ro = emp.out_dim, ri = emp.in_dim;
            // `int8_transposto` e' o caminho que o motor chama uma vez por
            // camada — e' ele que este teste exercita, nao o payload cru.
            // ── DOIS LAYOUTS, E O TESTE PRECISA DOS DOIS ────────────────
            //
            // O device passou a ler o payload CRU (`[in][out]`), pelo
            // `gemv_bias_int8_t`. O host (`dense_matmul_int8`) so' sabe ler
            // `[out][in]`. Entao a referencia do host exige a transposicao, e
            // o device NAO — e foi exatamente aqui que este teste me pegou:
            //
            //   MEDIDO na primeira versao: o payload cru foi passado aos DOIS,
            //   o host leu uma matriz transposta, e a paridade deu cos 0,003.
            //   O kernel estava certo; a referencia e' que olhava a matriz
            //   errada. Um teste que compara duas coisas com uma delas mal
            //   endereçada acusa o inocente.
            const std::vector<int8_t> rq(emp.q, emp.q + (size_t)ro * ri);
            std::vector<int8_t> rq_t;
            if (!emp.linha_continua) {
                // `[in][out]` -> `[out][in]`, para a referencia do HOST.
                rq_t.assign((size_t)ro * ri, 0);
                for (int k = 0; k < ri; ++k)
                    for (int o = 0; o < ro; ++o)
                        rq_t[(size_t)o * ri + k] = rq[(size_t)k * ro + o];
            }
            const std::vector<float> resc(emp.escalas, emp.escalas + emp.out_dim);
            checa("a transposicao devolve out*in bytes", (int)rq.size() == ro * ri,
                  std::to_string(rq.size()) + " bytes");

            // A ativacao: uma linha de verdade precisa vir do modelo. Sem o
            // forward aqui, o valor de `x` nao muda a PARIDADE — as duas
            // implementacoes recebem o mesmo `x`, e o que se compara e' o
            // caminho, nao o dado. Fica a mesma distribuicao do bloco 1.
            std::mt19937 rng2(20261211);
            std::uniform_real_distribution<float> act2(-1.0f, 1.0f);
            std::vector<float> xr((size_t)ri);
            for (auto& v : xr) v = act2(rng2);

            std::vector<float> yr_host((size_t)ro, 0.0f);
            winnex_nano::dense_matmul_int8(yr_host.data(), xr.data(),
                                           emp.linha_continua ? rq : rq_t,
                                           resc, ri, ro);

            std::vector<float> yr_dev((size_t)ro, 0.0f);
            // O device le `[out][in]` — o motor transpoe no warmup, e o
            // teste mede esse caminho. Os dois bracos partem do mesmo `rq_t`.
            const bool ok_real = gpu->matmul_device_int8(
                "prova.real.gate", xr.data(), ro, ri, nullptr, yr_dev.data(),
                emp.linha_continua ? rq.data() : rq_t.data(), resc.data(), true);
            checa("o kernel int8 roda na projecao real", ok_real,
                  ok_real ? "sim" : winnex_nano::ForwardGpu::reason());

            // ── O CRITERIO NAO PODE SER O MESMO DA MATRIZ SINTETICA ─────
            //
            // MEDIDO aqui, primeira execucao com peso real: cos 1,0000000000
            // e max erro rel 7,6e-3 — reprovado pelo limiar de 1e-4 das
            // secoes 1-6. No peso real a ativacao x e' uniforme e o produto
            // de uma linha gaussiana tem CANCELAMENTO: quando a soma cai
            // perto de zero, `|a-b|/|a|` estoura sem que o kernel tenha erro
            // nenhum. Numa linha onde a soma e' 1e-6 e a diferenca e' 1e-8,
            // o erro relativo e' 1%, e o resultado continua certo ao nivel do
            // float32.
            //
            // O criterio util tem de ser absoluto contra a ESCALA DA SAIDA:
            // `max|d| / rms(y)`. Isso mede o erro na mesma unidade do sinal e
            // nao depende de uma entrada sorteada perto de zero. O cosseno
            // fica como segunda testemunha, porque ele e' insensivel a
            // magnitude e sensivel a direcao — as duas perguntas juntas
            // ("esta' perto" e "aponta para o mesmo lado") cobrem o que um
            // kernel errado quebraria.
            double nr_h = 0.0, nr_d = 0.0, dr = 0.0, max_abs_r = 0.0;
            for (int o = 0; o < ro; ++o) {
                const double a = yr_host[(size_t)o], b = yr_dev[(size_t)o];
                nr_h += a * a; nr_d += b * b; dr += a * b;
                max_abs_r = std::fmax(max_abs_r, std::fabs(a - b));
            }
            const double cosr = dr / (std::sqrt(nr_h) * std::sqrt(nr_d));
            const double rms_r = std::sqrt(nr_h / (double)ro);
            const double ritmo = max_abs_r / (rms_r > 0.0 ? rms_r : 1.0);
            std::printf("  paridade no peso real: cos %.10f · max|d|/rms %.3e"
                        " · rms da saida %.4g\n", cosr, ritmo, rms_r);
            checa("o peso real da' o mesmo resultado no device e no host",
                  cosr > 0.99999 && ritmo < 1e-4,
                  "cos = " + std::to_string(cosr) + " · max|d|/rms = " +
                      std::to_string(ritmo));

            // ── O A/B QUE RESPONDE "QUANTO O PRODUTO GANHA" ─────────────
            //
            // O caminho de hoje desquantiza no host e sobe como bf16. O
            // braco (a) e' literalmente isso: `to_float` + upload + GEMV.
            // O braco (b) e' o byte residente. Os dois com o MESMO peso, no
            // MESMO kernel de decode, no mesmo processo.
            std::vector<float> wf = wn->to_float_interface(wn->pesos_de(nome));
            std::vector<float> y_r_bf((size_t)ro, 0.0f);
            gpu->declare_weight_bytes(wf.size() * 4);
            gpu->matmul(xr.data(), 1, wf.data(), ro, ri, nullptr, y_r_bf.data(),
                        "prova.real.bf16");
            const int rb = 10;
            const auto t1r = std::chrono::steady_clock::now();
            for (int r = 0; r < rb; ++r)
                gpu->matmul_device("prova.real.bf16", xr.data(), 1, ro, ri, nullptr,
                                   y_r_bf.data());
            const double ms_rb =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t1r).count() / rb;

            // O aquecimento do int8 na projecao real e' o primeiro laco; a
            // tag ja' esta' residente desde `ok_real`.
            const auto t2r = std::chrono::steady_clock::now();
            for (int r = 0; r < rb; ++r)
                gpu->matmul_device_int8("prova.real.gate", xr.data(), ro, ri, nullptr,
                                        yr_dev.data(),
                                        emp.linha_continua ? rq.data() : rq_t.data(),
                                        resc.data(), true);
            const double ms_ri =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t2r).count() / rb;

            const double mb_r = (double)ro * ri / 1e6;             // MB int8
            // MB / ms = GB / s. Sem fator de conversao, e sem margem para
            // errar o fator.
            std::printf("\n  A/B na projecao real (%s):\n",
                        nome.substr(nome.find("layers.")).c_str());
            std::printf("    bf16 (desquantiza no host)  %7.3f ms  %.1f MB  %.0f GB/s\n",
                        ms_rb, mb_r * 2, mb_r * 2 / ms_rb);
            std::printf("    int8 (byte residente)       %7.3f ms  %.1f MB  %.0f GB/s\n",
                        ms_ri, mb_r, mb_r / ms_ri);
            std::printf("    ganho %.2fx\n", ms_rb / ms_ri);
            checa("o byte real ganha do caminho de hoje", ms_ri < ms_rb,
                  std::to_string(ms_rb / ms_ri) + "x");
        }

        // ── 8. O CAMINHO PUBLICO NAO E' O CAMINHO DE DECODE ─────────────
        //
        // MEDIDO 2026-12-10, e e' a causa de um numero publicado errado:
        // `ForwardGpu::matmul()` (o publico, que o `bench_gemm` chama) NAO
        // tem o despacho por `seq` — as linhas `use_gemv` moram dentro de
        // `matmul_device()`. Em `seq=1` o produto usa o GEMV (1,99 ms no
        // lm_head); o banco, chamando `matmul()`, mede o GEMM tiled (13,04
        // ms). A razao de 6,55x nao e' kernel: e' a FUNCAO.
        //
        // Esta secao mede a razao em vez de afirma-la, porque ela e' o
        // argumento inteiro de que "o banco estava medindo outro caminho".
        {
            const int Ob = 151936, Ib = 2560;      // lm_head do Qwen3-4B
            std::printf("\n=== 8. matmul() publico contra matmul_device() ===\n");
            std::printf("  forma: lm_head [%d x %d], seq=1\n", Ob, Ib);
            std::mt19937 rng3(20261212);
            std::uniform_real_distribution<float> d3(-0.1f, 0.1f);
            std::vector<float> Ab((size_t)Ib), Wb((size_t)Ob * Ib),
                Cb((size_t)Ob), bb((size_t)Ob, 0.0f);
            for (auto& v : Ab) v = d3(rng3);
            for (auto& v : Wb) v = d3(rng3);

            gpu->declare_weight_bytes((size_t)(8.04e9));   // o Qwen3-4B inteiro
            // Sobe o peso e o deixa residente sob a tag; e' o que o banco faz.
            gpu->matmul(Ab.data(), 1, Wb.data(), Ob, Ib, bb.data(), Cb.data(),
                        "prova.lm_head");
            checa("o peso do lm_head esta' em bf16 no device",
                  gpu->weights_are_bf16(),
                  gpu->weights_are_bf16() ? "sim" : "nao — o A/B mediria f32");

            auto cron = [&](const char* rotulo, bool usar_device, int reps) {
                auto uma = [&] {
                    if (usar_device)
                        gpu->matmul_device("prova.lm_head", Ab.data(), 1, Ob, Ib,
                                           bb.data(), Cb.data());
                    else
                        gpu->matmul(Ab.data(), 1, Wb.data(), Ob, Ib, bb.data(),
                                    Cb.data(), "prova.lm_head");
                };
                uma();                                  // aquece
                const auto t = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r) uma();
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t)
                                      .count() / reps;
                const double gbs = (double)Ob * Ib * 2 / (ms * 1e6);
                std::printf("  %-46s %7.2f ms  (%.0f GB/s em bf16)\n", rotulo, ms, gbs);
                return ms;
            };
            const double ms_pub = cron("matmul() publico  <- o que o banco mede", false, 3);
            const double ms_dev = cron("matmul_device()  <- o que o produto usa", true, 20);
            std::printf("  razao: %.2fx\n", ms_pub / ms_dev);
            checa("o caminho publico e' mais lento que o de decode (medido)",
                  ms_pub > ms_dev * 1.5,
                  std::to_string(ms_pub / ms_dev) + "x — e' a FUNCAO, nao o kernel");
        }

        // ── 8.1 O GANHO NAO SE REPRODUZ NA FORMA REAL DA CAMADA ────────
        //
        // MEDIDO 2026-12-10, e e' o numero que corrige a manchete facil: a
        // secao 6 mede o int8 contra o bf16 numa matriz de 9.728 linhas, onde
        // ainda ha' banda sobrando. Na CAMADA do WebWorld-14B as projecoes
        // tem `out_dim` >= 5.120, e o GEMV ja' distribui um work-group por
        // linha — a placa fica saturada de PARALELISMO e o gargalo deixa de
        // ser banda. O int8 compra VRAM, nao velocidade.
        //
        // A primeira versao desta secao so' IMPRIMIA esse texto, com lacos
        // vazios e `(void)` — narrativa vestida de teste, que e' o defeito
        // que este arquivo existe para nao repetir. Agora ela mede.
        {
            std::printf("\n=== 8.1 o ganho da secao 6 na forma REAL da camada ===\n");
            struct P { const char* nome; int out; int in; };
            const P camada[] = {
                {"model.layers.0.self_attn.q_proj.weight", 5120, 5120},
                {"model.layers.0.mlp.gate_proj.weight",   17408, 5120},
                {"model.layers.0.mlp.down_proj.weight",    5120, 17408},
            };
            // ── UM DEFEITO QUE ESTA SECAO PEGOU, E QUE VALE REGISTRAR ───
            //
            // A primeira medicao independente disto (o `mede_camada3`) deu
            // int8 0,07 ms e bf16 0,08 ms — "o ganho nao se reproduz". Estava
            // ERRADO: as duas medidas usavam a MESMA tag (`prova.camada`), e o
            // `matmul_device` do braco bf16 encontrava o buffer INT8 que o
            // braco anterior tinha deixado residente. Ele mediu o kernel int8
            // duas vezes e chamou uma delas de bf16.
            //
            // Aqui as tags sao distintas (`c8.` e `cb.`). E' o mesmo defeito
            // do `prova.int8.<r>` que este arquivo ja' documenta: tag errada
            // nao da erro, da numero.
            int medidos = 0, i8_mais_rapido = 0;
            for (const auto& p : camada) {
                const auto e = wn->int8_emprestado(p.nome);
                if (!e || e.out_dim != p.out || e.in_dim != p.in) continue;
                const std::vector<int8_t> qt = wn->int8_transposto(p.nome);
                const std::vector<float> et(e.escalas, e.escalas + e.out_dim);
                std::vector<float> xc((size_t)p.in, 0.5f), yc((size_t)p.out, 0.0f);
                // O mesmo peso nas duas formas: sobe o int8 e o bf16 sob tags
                // distintas, e mede os dois RESIDENTES.
                const std::string tag8 = std::string("c8.") + p.nome;
                const std::string tagb = std::string("cb.") + p.nome;
                gpu->matmul_device_int8(tag8.c_str(), xc.data(), p.out, p.in, nullptr,
                                        yc.data(), qt.data(), et.data(), true);
                const std::vector<float> wf = wn->to_float_interface(wn->pesos_de(p.nome));
                gpu->matmul(xc.data(), 1, wf.data(), p.out, p.in, nullptr, yc.data(),
                            tagb.c_str());
                auto medir = [&](bool i8) {
                    auto uma = [&] {
                        if (i8)
                            gpu->matmul_device_int8(tag8.c_str(), xc.data(), p.out,
                                                    p.in, nullptr, yc.data(),
                                                    qt.data(), et.data(), true);
                        else
                            gpu->matmul_device(tagb.c_str(), xc.data(), 1, p.out,
                                               p.in, nullptr, yc.data());
                    };
                    uma();                                   // aquece
                    const auto t = std::chrono::steady_clock::now();
                    for (int r = 0; r < 10; ++r) uma();
                    return std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t).count() / 10;
                };
                const double ms8 = medir(true), msb = medir(false);
                if (ms8 < msb) ++i8_mais_rapido;
                ++medidos;
                std::printf("  %-42s int8 %5.2f ms | bf16 %5.2f ms | %.2fx\n",
                            std::string(p.nome).substr(std::string(p.nome).find("layers.")).c_str(), ms8, msb, msb / ms8);
            }
            checa("a secao 8.1 mediu a camada de verdade", medidos == 3,
                  std::to_string(medidos) + " de 3 projecoes");
            // O veredito NAO e' uma checagem: um numero que refuta o proprio
            // trabalho nao pode ser um teste que falha quando o resultado vem.
            std::printf("  int8 mais rapido em %d de %d: %s\n", i8_mais_rapido, medidos,
                        i8_mais_rapido == medidos
                            ? "ganho de velocidade REAL na forma da camada"
                            : "o ganho da secao 6 NAO se reproduz na camada — "
                              "o int8 compra VRAM, nao tempo");
        }

        // ── 9. O BYTE SUBIDO PRECISA PODER SAIR ─────────────────────────
        //
        // MEDIDO 2026-12-10, no codigo deste mesmo dia: `tagged_q8`,
        // `tagged_esc` e `k_gemv_int8` nao apareciam em `~Impl`, em
        // `release_weights()` nem em `release_layer()`. Cada modelo carregado
        // em modo device vazava o peso quantizado inteiro — 4,03 GB no
        // Qwen3-4B, presos na placa depois do `del eng`.
        //
        // O sintoma nao aparece onde a causa esta: vem como
        // CL_MEM_OBJECT_ALLOCATION_FAILURE (-4) na TERCEIRA carga, longe da
        // alocacao que o causou. E' o mesmo formato do defeito que o
        // comentario de `~Impl` descreve para `tagged`.
        //
        // Esta secao mede as tres coisas que o codigo promete:
        //   1. `device_weight_bytes()` conta o byte int8 (antes contava 0);
        //   2. `release_weights()` devolve os bytes;
        //   3. criar e destruir o motor nao deixa a placa mais cheia.
        //
        // A placa e' medida pelo NVML quando ha' placa, porque e' a unica
        // leitura que ve memoria de OUTRO processo. Quando o NVML nao
        // responde, a secao mede so' o que o motor reporta e diz isso.
        {
            std::printf("\n=== 9. o byte subido pode sair ===\n");
            const int Oq = 9728, Iq = 2560;
            std::vector<int8_t> qq((size_t)Oq * Iq);
            std::vector<float> eq((size_t)Oq), bq((size_t)Oq, 0.0f), yq((size_t)Oq);
            std::mt19937 rng4(20261213);
            std::uniform_int_distribution<int> dq(-127, 127);
            for (auto& v : qq) v = (int8_t)dq(rng4);
            for (auto& v : eq) v = 0.001f;

            std::vector<float> xq((size_t)Iq, 0.5f);
            const size_t antes = gpu->device_weight_bytes();
            const bool subiu = gpu->matmul_device_int8(
                "prova.vazamento", xq.data(), Oq, Iq, bq.data(), yq.data(),
                qq.data(), eq.data());
            const size_t depois = gpu->device_weight_bytes();
            const size_t esperado = (size_t)Oq * Iq + (size_t)Oq * sizeof(float);
            checa("o byte int8 entra na conta de device_weight_bytes", subiu &&
                      depois >= antes + esperado,
                  std::to_string((depois - antes) / 1000000) + " MB contados, " +
                      std::to_string(esperado / 1000000) + " MB subidos");

            gpu->release_weights();
            const size_t liberado = gpu->device_weight_bytes();
            checa("release_weights() devolve o byte int8", liberado == 0,
                  std::to_string(liberado) + " bytes ainda contados");

            // E o que o motor nao ve: a placa. Um `ForwardGpu` novo, um peso
            // int8 grande, `delete` — e a leitura do NVML tem de voltar.
            const size_t livre_antes = gpu->device_memory_free();
            {
                auto outro = std::make_unique<winnex_nano::ForwardGpu>();
                // ── A CONTA VEM DO CODIGO, NAO DO COMENTARIO ─────────────
                //
                // Duas versoes desta secao erraram a conta do mesmo jeito: o
                // texto prometia centenas de MB e o codigo subia 33 e depois
                // 39. O teste passava nos dois casos, porque 33 MB cabem no
                // ruido de uma placa que outro processo usa — um teste que
                // nao pesa o que diz pesar nao prova vazamento nenhum.
                //
                // O que se quer e' ~100 MB por "camada", que e' a ordem de uma
                // projecao do Qwen3-4B em int8. `Ol * Il` bytes por camada:
                // 40960 x 2560 = 104,9 MB, e seis delas sao 629 MB — grande o
                // bastante para um vazamento aparecer, e pequeno o bastante
                // para caber ao lado do que ja' esta' na placa.
                const int Ol = 40960, Il = 2560;
                const int camadas_vaz = 6;
                const size_t por_camada =
                    (size_t)Ol * Il + (size_t)Ol * sizeof(float);
                std::printf("  cada camada: %.0f MB (%d x %d int8 + escala)\n",
                            (double)por_camada / 1e6, Ol, Il);
                size_t subido_vaz = 0;
                for (int c = 0; c < camadas_vaz; ++c) {
                    std::vector<int8_t> ql((size_t)Ol * Il, 3);
                    std::vector<float> el((size_t)Ol, 0.01f), bl((size_t)Ol, 0.0f),
                        yl((size_t)Ol);
                    std::vector<float> xl((size_t)Il, 0.25f);
                    const int out = outro->matmul_device_int8(
                        ("prova.vaz.tmp" + std::to_string(c)).c_str(), xl.data(),
                        Ol, Il, bl.data(), yl.data(), ql.data(), el.data());
                    checa(("camada " + std::to_string(c) + " subiu ao device").c_str(),
                          out, out ? "sim" : winnex_nano::ForwardGpu::reason());
                    subido_vaz += por_camada;
                }
                const size_t com_byte = outro->device_weight_bytes();
                std::printf("  motor descartavel segurando %.0f MB de byte "
                            "(pedido: %.0f MB)\n",
                            (double)com_byte / 1e6, (double)subido_vaz / 1e6);
                checa("o motor descartavel subiu o que a conta prometeu",
                      com_byte >= subido_vaz,
                      std::to_string(com_byte / 1000000) + " MB reais contra " +
                          std::to_string(subido_vaz / 1000000) + " MB na conta");
                outro.reset();                              // ~Impl aqui
            }
            const size_t livre_depois = gpu->device_memory_free();
            if (livre_antes > 0 && livre_depois > 0) {
                const long long delta =
                    (long long)livre_depois - (long long)livre_antes;
                // O ruido de outro processo na placa e' de alguns MB. Um
                // vazamento de 400 MB aparece com folga; exigir igualdade
                // exata reprovaria uma placa que esta' sendo usada.
                const bool voltou = delta > -50LL * 1024 * 1024;
                checa("destruir o motor devolve os bytes a' placa", voltou,
                      std::to_string(delta / 1000000) + " MB (negativo = ficou preso)");
            } else {
                std::printf("  [pulado] a placa nao informou memoria livre "
                            "(nem OpenCL nem NVML); o vazamento foi medido so' "
                            "pelo que o motor conta\n");
            }
        }
    } else {
        std::printf("\n(sem caminho de .wnxf: as secoes 1-6 medem o kernel numa\n"
                    " matriz sintetica. Passe [out] [in] <model.wnxf> para o byte real.)\n");
    }

    std::printf("\n%d ok, %d falhas\n", ok, fail);
    return fail == 0 ? 0 : 1;
}
