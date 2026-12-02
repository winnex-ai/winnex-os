// bench_encoder.cpp — onde o tempo da vetorização vai, medido no motor.
//
// A PERGUNTA QUE ELE RESPONDE
// ---------------------------
// MEDIDO 2026-12-02, pela rota real (`POST /v1/embeddings`): 24 textos de
// ~130 tokens levaram 6,81 s = **466 tok/s**. Para um modelo de 0,6B numa
// placa de 16 GB isso é duas ordens de grandeza abaixo do que o hardware
// comporta, e ninguém sabia dizer onde o tempo ia — porque o encoder NÃO
// passa por `prefill()`, e é o `prefill` que imprime o relatório de fases.
//
// Este banco chama `forward_hidden` direto, em sequência, e reporta:
//
//   1. ms por texto e tok/s, com o tamanho do texto ao lado;
//   2. a decomposição por fase quando `WINNEX_PHASE_TIMERS=1`;
//   3. a comparação entre o PRIMEIRO texto e os seguintes — a diferença é o
//      que sobra de custo fixo (carga de pesos, primeira alocação, warm-up).
//
// Uso:
//   WINNEX_PHASE_TIMERS=1 sg_bench_encoder <dir-do-encoder> [n_textos] [tokens]
//
// BSL 1.1 | pay@winnex.ai

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>

#include "winnex_nano/forward.hpp"
#include "winnex_nano/safetensors.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "uso: sg_bench_encoder <dir-do-encoder> [n_textos] [tokens]\n");
        return 2;
    }
    const std::string dir = argv[1];
    const int n_textos = argc > 2 ? std::atoi(argv[2]) : 24;
    const int n_tokens = argc > 3 ? std::atoi(argv[3]) : 130;

    std::printf("bench_encoder — encoder de %s\n", dir.c_str());
    std::printf("textos=%d tokens_por_texto=%d\n\n", n_textos, n_tokens);

    auto cfg = winnex_nano::load_config(dir + "/config.json");
    winnex_nano::Safetensors pesos(dir + "/model.safetensors");
    winnex_nano::ForwardEngine engine(cfg, pesos);
    bool gpu = true;
    try {
        engine.enable_gpu();
    } catch (const std::exception& e) {
        std::printf("GPU indisponivel (%s) — medindo na CPU\n", e.what());
        gpu = false;
    }

    // ── O PROFILER DO DEVICE, QUE O MOTOR JÁ TEM ──────────────────────────
    //
    // `profiling_kernel_ms()` soma o tempo DENTRO dos kernels; a parede é o
    // que o visitante sente. A diferença entre os dois é o custo de fila,
    // upload e sincronização — e é ela que decide se o alvo é o kernel ou o
    // transporte. Sem esta separação, otimizar o encoder é chute.
    const bool perfilar = std::getenv("WINNEX_BENCH_PROF") != nullptr;
    if (perfilar) engine.profiling_enable(true);
    std::printf("motor: hidden=%d camadas=%d gpu=%d profiler=%d\n\n",
                cfg.hidden_size, cfg.num_hidden_layers, (int)gpu, (int)perfilar);

    // Textos de tamanhos DIFERENTES, como os chunks reais: um chunker corta em
    // passos fixos, mas o último de cada documento é menor. Medir todos do
    // mesmo tamanho esconderia o custo de crescer o buffer.
    std::vector<std::vector<int>> textos;
    for (int i = 0; i < n_textos; ++i) {
        const int n = n_tokens - (i % 7) * 3;   // varia de 112 a 130
        std::vector<int> ids;
        ids.reserve(n);
        for (int j = 0; j < n; ++j) ids.push_back(1000 + ((i * 31 + j * 7) % 9000));
        textos.push_back(std::move(ids));
    }

    std::vector<double> ms;
    ms.reserve(textos.size());
    const auto total_a = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < textos.size(); ++i) {
        const auto a = std::chrono::steady_clock::now();
        const auto v = engine.forward_hidden(textos[i]);
        const auto b = std::chrono::steady_clock::now();
        const double d =
            std::chrono::duration<double, std::milli>(b - a).count();
        ms.push_back(d);
        if (v.size() != (std::size_t)cfg.hidden_size) {
            std::fprintf(stderr, "vetor de tamanho inesperado: %zu\n", v.size());
            return 1;
        }
        std::printf("  texto %2zu (%3zu tok)  %7.1f ms\n", i, textos[i].size(), d);
    }
    const auto total_b = std::chrono::steady_clock::now();
    const double total_ms =
        std::chrono::duration<double, std::milli>(total_b - total_a).count();

    double soma_tok = 0;
    for (const auto& t : textos) soma_tok += (double)t.size();
    double resto_ms = 0;
    for (std::size_t i = 1; i < ms.size(); ++i) resto_ms += ms[i];

    std::printf("\nmedida                              valor\n");
    std::printf("------------------------------------------\n");
    std::printf("total                              %8.1f ms\n", total_ms);
    std::printf("primeiro texto (custo fixo+warm)   %8.1f ms\n", ms.front());
    std::printf("media dos demais                   %8.1f ms\n",
                ms.size() > 1 ? resto_ms / (double)(ms.size() - 1) : 0.0);
    std::printf("tokens totais                      %8.0f\n", soma_tok);
    std::printf("taxa                               %8.1f tok/s\n",
                soma_tok * 1000.0 / total_ms);
    std::printf("taxa (excluindo o primeiro)        %8.1f tok/s\n",
                ms.size() > 1
                    ? (soma_tok - (double)textos.front().size()) * 1000.0 / resto_ms
                    : 0.0);

    // Ms por token nos dois lados: se o primeiro for muito pior, o custo fixo
    // domina e o alvo é a inicialização, não o cálculo.
    const double ms_tok_primeiro = ms.front() / (double)textos.front().size();
    double ms_tok_resto = 0;
    if (ms.size() > 1) {
        double tok_resto = soma_tok - (double)textos.front().size();
        ms_tok_resto = resto_ms / tok_resto;
    }
    std::printf("\nms/token: primeiro=%.3f  demais=%.3f  razao=%.1fx\n",
                ms_tok_primeiro, ms_tok_resto,
                ms_tok_resto > 0 ? ms_tok_primeiro / ms_tok_resto : 0.0);

    if (perfilar) {
        const double k = engine.profiling_kernel_ms();
        const double w = engine.profiling_wall_ms();
        const double a = engine.profiling_attn_ms();
        std::printf("\n--- onde o tempo foi (device) ---\n");
        std::printf("kernels             %8.1f ms\n", k);
        std::printf("atencao             %8.1f ms  em %d chamadas\n",
                    a, engine.profiling_attn_calls());
        std::printf("parede (device)     %8.1f ms\n", w);
        std::printf("fora dos kernels    %8.1f ms  (%.0f%% da parede)\n",
                    w - k, w > 0 ? 100.0 * (w - k) / w : 0.0);
        std::printf("kernels por token   %8.1f\n",
                    soma_tok > 0 ? engine.profiling_kernels() / soma_tok : 0.0);
        std::printf("\npor matriz (top 12 por tempo):\n");
        auto tags = engine.profiling_by_tag();
        std::sort(tags.begin(), tags.end(),
                  [](const auto& x, const auto& y) {
                      return x.second.second > y.second.second;
                  });
        for (std::size_t i = 0; i < tags.size() && i < 12; ++i) {
            // `by_tag` guarda NANOSSEGUNDOS (é o delta entre
            // CL_PROFILING_COMMAND_START e _END, que o OpenCL dá em ns). O
            // `profiling_kernel_ms()` converte; aqui a conversão é explícita
            // porque este laço imprime o valor CRU.
            std::printf("  %-28s %6d chamadas  %8.1f ms\n",
                        tags[i].first.c_str(), tags[i].second.first,
                        tags[i].second.second / 1e6);
        }
    }
    return 0;
}
