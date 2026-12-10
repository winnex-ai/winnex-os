// bench_gemm.cpp — o GEMM do sg-core contra o teto de banda da placa.
//
// A PERGUNTA QUE ELE RESPONDE
// ---------------------------
// MEDIDO 2026-11-30, com `pyopencl` direto na placa: uma cópia D2D de 268 MB
// deu 387,3 GB/s contra 448 GB/s teóricos — 86% do pico. E um matmul ingênuo
// deu 105,6 GFLOP/s, que é 0,8% do pico de compute.
//
// Isso NÃO significa "a GPU é lenta": significa que aquele kernel era
// limitado por BANDA (intensidade aritmética 0,25 contra machine balance 29).
// A pergunta que sobrou é a que importa para o produto:
//
//   **o GEMM que o sg-core usa está perto do teto de banda, ou está
//   deixando banda na mesa como o naive?**
//
// Se estiver perto, o gargalo da inferência é o volume de dados (§154: 42 TB
// por prefill) e não o kernel. Se estiver longe, há ganho grátis no kernel.
//
// AS FORMAS MEDIDAS SÃO AS DO MODELO, NÃO ALEATÓRIAS
// --------------------------------------------------
// Medir 4096³ seria medir um shape que o produto não faz. As formas abaixo
// saem do Qwen3-4B (§154): q_proj [4096→2560], gate/up [9728→2560], e o
// lm_head [151936→2560], que é o maior e o que mais pesa por token.
//
// Uso:
//   bench_gemm [--seq N]
//
// BSL 1.1 | pay@winnex.ai

#include "winnex_nano/forward_gpu.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// Bytes por peso que o caminho medido move. 4 = f32 (o `matmul` publico);
// 2 = bf16 (o que o modelo em disco tem e o que o decode le).
#ifndef PESO_B
#define PESO_B 4
#endif

using winnex_nano::ForwardGpu;

namespace {

using Relogio = std::chrono::steady_clock;

double em_ms(Relogio::time_point a) {
    return std::chrono::duration<double, std::milli>(Relogio::now() - a).count();
}

struct Forma {
    const char* nome;
    int out_dim;
    int in_dim;
    //: Quantas vezes aparece por token. q/k/v/o e gate/up/down são por
    //: camada; o `lm_head` e o `embed` aparecem uma vez por forward.
    int por_camada;
};

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    int seq = 128;
    for (int i = 1; i + 1 < argc; i += 2)
        if (std::strcmp(argv[i], "--seq") == 0) seq = std::atoi(argv[i + 1]);

    ForwardGpu gpu;
    if (!gpu.ready()) {
        std::printf("sem dispositivo OpenCL: %s\n", ForwardGpu::reason().c_str());
        return 77;
    }
    std::printf("bench_gemm — %s\n", gpu.device_name().c_str());
    std::printf("seq=%d\n\n", seq);

    const double banda_pico_gbs = 448.0;   // GDDR7 da RTX 5060 Ti
    std::printf("memoria do dispositivo: %.2f GB\n", gpu.device_memory_total() / 1e9);

    // As formas do Qwen3-4B. `por_camada` é quantas matrizes desse tamanho
    // existem por camada: q e o são [4096×2560] (2), k e v [1024×2560] (2),
    // gate/up/down [9728×2560] (3).
    const Forma formas[] = {
        {"q/o_proj [4096x2560]",  4096, 2560, 2},
        {"k/v_proj [1024x2560]",  1024, 2560, 2},
        {"gate/up/down [9728x2560]", 9728, 2560, 3},
        {"lm_head [151936x2560]", 151936, 2560, 0},
    };

    // ── 36 CAMADAS, QUE O TOTAL NAO MULTIPLICAVA (2026-12-10) ────────────
    //
    // O cabecalho do relatorio dizia "POR TOKEN (36 camadas + lm_head)" e a
    // conta somava `bytes * por_camada` e parava ali: o `por_camada` cobre as
    // 2+2+3 matrizes de UMA camada, nunca as 36. Conferido pelos numeros que
    // ele mesmo imprimia em `seq=128`:
    //
    //   q/o 83,9 MB + k/v 21,0 MB + gate/up/down 298,8 MB + lm_head 1.555,8 MB
    //   = 1.959,5 MB  ->  impresso como "2,1 GB por token"
    //
    // e o peso por token do Qwen3-4B e' 8,04 GB em bf16. O numero estava 4x
    // abaixo do proprio nome, e foi assim que "59 GB/s = 13% da banda" virou a
    // manchete da secao 5.2 do deposito sg-core. A banda NAO estava em 13%:
    // com os 36 aplicados, o mesmo tempo da 72%.
    const int kCamadas = 36;
    auto camadas = [kCamadas](int por_camada) { return por_camada > 0 ? kCamadas : 1; };

    // ── DECLARAR O TAMANHO, OU O CAMINHO NAO E' O DO PRODUTO ─────────────
    //
    // `should_use_bf16()` decide o dtype a partir do TOTAL que o motor diz que
    // vai subir (`declare_weight_bytes`). Sem esta chamada `declared_total` fica
    // 0, o motor conclui que tudo cabe em f32 e sobe os pesos assim — mesmo com
    // `WINNEX_GPU_DTYPE=bf16`. MEDIDO 2026-12-10: sem declarar, o lm_head levava
    // 13,0 ms no banco e 1,96 ms no servico; declarando 8,04 GB (o tamanho real
    // do Qwen3-4B), o banco cai para o mesmo caminho que o produto usa.
    {
        double total_f32 = 0.0;
        for (const Forma& f : formas)
            total_f32 += (double)f.out_dim * (double)f.in_dim * 4.0 *
                         (f.por_camada > 0 ? kCamadas : 1);
        gpu.declare_weight_bytes((size_t)total_f32);
        std::printf("declarado ao motor: %.2f GB em f32 (decide f32 vs bf16)\n",
                    total_f32 / 1e9);
    }

    // ── bytes LIDOS != bytes que o dispositivo tem de buscar (2026-12-10) ──
    //
    // `bytes` conta f32 porque os buffers deste banco sao f32. Mas o decode do
    // produto le os pesos em BF16 — o .wnxf/.safetensors tem 2 bytes por peso,
    // e e' ISSOS que o kernel busca na memoria. Contar 4 bytes mede um modelo
    // que nao existe, e dobra o denominador da banda.
    //
    // MEDIDO, e e' o que expoe o erro: em `seq=1` a coluna impressa dava
    // 13,00 ms para o lm_head. O servico de producao gasta 1,96 ms no MESMO
    // lm_head. A razao 6,6x nao e' o kernel — e' o caminho: este banco chama
    // `gpu.matmul()`, que reenvia W pela PCIe a cada chamada e roda o GEMM
    // f32 tiled. O produto usa `gemv_bias_bf16` com o peso ja' residente.
    //
    // O modelo de bytes passa a ser explicito no rotulo, e os dois numeros
    // saem lado a lado. `PESO_B` diz quantos bytes por peso o caminho medido
    // move de fato.
    std::printf("modelo de bytes: %.0f B por peso (f32=4, bf16=2)\n",
                (double)PESO_B);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);

    std::printf("%-26s %10s %12s %12s %10s %8s\n",
                "forma", "ms", "GB/s", "% banda", "GFLOP/s", "AI");
    std::printf("%s\n", std::string(86, '-').c_str());

    double bytes_total = 0.0, ms_total = 0.0;

    for (const Forma& f : formas) {
        const int L = seq;              // linhas de A
        const int O = f.out_dim;        // linhas de W / colunas de C
        const int I = f.in_dim;         // colunas de A e W

        std::vector<float> A((size_t)L * I), W((size_t)O * I), C((size_t)L * O);
        for (auto& v : A) v = dist(rng);
        for (auto& v : W) v = dist(rng);
        std::vector<float> bias((size_t)O, 0.0f);

        // Uma repetição para aquecer (upload dos pesos + compilação do kernel
        // se for a primeira), depois mede.
        try {
            gpu.matmul(A.data(), L, W.data(), O, I, bias.data(), C.data(),
                       f.nome);
        } catch (const std::exception& e) {
            std::printf("%-26s  falhou: %s\n", f.nome, e.what());
            continue;
        }

        const int reps = (O >= 100000) ? 2 : 4;
        const auto t0 = Relogio::now();
        for (int r = 0; r < reps; ++r) {
            // O `tag` muda a cada repetição? NÃO: o cache é por tag, e trocar
            // a tag forçaria um upload que não faz parte da medição. A mesma
            // tag mede o caminho quente, que é o do produto.
            gpu.matmul(A.data(), L, W.data(), O, I, bias.data(), C.data(), f.nome);
        }
        const double ms = em_ms(t0) / reps;

        // Bytes: os pesos são relidos a cada faixa de `tile_m` linhas de A.
        // O piso é `O*I*4` (uma passada) mais `L*I*4` (A) e `L*O*4` (C).
        // Medir o piso é o que dá o "% de banda" comparável ao teto.
        // W pesa PESO_B por elemento (o que o caminho medido le); A e C sao
        // ativacoes f32 nos dois casos. Sem esta distincao o denominador da
        // banda dobrava e o "% de banda" caia pela metade.
        const double bytes = (double)O * I * PESO_B + (double)L * I * 4 + (double)L * O * 4;
        const double gbs = bytes / (ms * 1e6);
        const double flops = 2.0 * L * O * I;
        const double gflops = flops / (ms * 1e6);
        const double ai = flops / bytes;

        std::printf("%-26s %10.2f %12.1f %11.0f%% %10.1f %8.1f\n",
                    f.nome, ms, gbs, 100.0 * gbs / banda_pico_gbs, gflops, ai);

        ms_total += ms * camadas(f.por_camada);
        bytes_total += bytes * camadas(f.por_camada);
    }

    std::printf("%s\n", std::string(86, '-').c_str());

    // ── UMA MEDIÇÃO QUE FALHOU NÃO TEM VEREDITO ─────────────────────────
    //
    // MEDIDO 2026-11-30: com `TMR=4/TNR=8` as duas maiores formas falharam no
    // upload (`weight buffer failed (-5)`), `ms_total` ficou 0, e o bench
    // imprimiu "482% da banda — o GEMM está perto do teto". O veredito era o
    // OPOSTO do que os dados diziam, porque dividir por zero não falha aqui:
    // dá infinito, e infinito passa em qualquer comparação.
    //
    // O instrumento que mente quando falha é pior que nenhum: ele dá
    // confiança a um número que não existe. Esta guarda é o que o impede.
    if (ms_total <= 0.0 || bytes_total <= 0.0) {
        std::printf("SEM VEREDITO: nenhuma forma completou. O kernel ou o "
                    "upload falharam — veja as linhas de erro acima.\n");
        return 1;
    }
    const double gbs_medio = bytes_total / (ms_total * 1e6);
    std::printf("POR TOKEN (36 camadas + lm_head): %.1f ms, %.1f GB lidos, "
                "%.0f GB/s = %.0f%% da banda\n",
                ms_total, bytes_total / 1e9, gbs_medio,
                100.0 * gbs_medio / banda_pico_gbs);

    // A LEITURA, que é o ponto do teste.
    std::printf("\n");
    if (gbs_medio >= 0.65 * banda_pico_gbs) {
        std::printf("VEREDITO: o GEMM esta' perto do teto de banda (%.0f%%). "
                    "O gargalo e' o VOLUME de dados, nao o kernel.\n",
                    100.0 * gbs_medio / banda_pico_gbs);
    } else if (gbs_medio >= 0.40 * banda_pico_gbs) {
        std::printf("VEREDITO: o GEMM usa %.0f%% da banda. Ha' ganho no kernel, "
                    "mas nao e' o maior gargalo.\n",
                    100.0 * gbs_medio / banda_pico_gbs);
    } else {
        std::printf("VEREDITO: o GEMM usa so' %.0f%% da banda — o kernel deixa "
                    "banda na mesa, e isso e' ganho gratis.\n",
                    100.0 * gbs_medio / banda_pico_gbs);
    }
    return 0;
}
