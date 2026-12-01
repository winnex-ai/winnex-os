// test_desempenho.cpp — termina, e em quanto tempo.
//
// POR QUE ESTE TESTE EXISTE, E O QUE O `test_forward` NÃO PEGA
// ------------------------------------------------------------
// MEDIDO 2026-11-30: um kernel de atenção novo dava `max|d| = 2,122e-05` no
// `sg_forward_check` — passava — e **travava o servidor**. O `sg_forward_check`
// mede o VALOR dos logits; um kernel que gira para sempre nunca devolve
// logits, então o teste nem chega a comparar. Ele só exercita o caminho que
// não trava.
//
// Este teste mede três coisas que aquele não mede:
//
//   1. TÉRMINO. O prefill e os passos de decode rodam com PRAZO. Um kernel que
//      não sai falha aqui em vez de pendurar o CI.
//
//   2. VELOCIDADE. Tokens/s no prefill e ms/camada no decode. É o número que
//      diz se o motor está utilizável, e o que o §154 mediu à mão e nunca
//      virou asserção.
//
//   3. VRAM CONTABILIZADA. O que o processo alocou no dispositivo. Uma
//      mudança que faça os pesos subirem em f32 em vez de bf16 dobra o
//      consumo, e nada no `test_forward` percebe.
//
// O teste NÃO falha por lentidão — a velocidade de uma máquina carregada não
// é um defeito do código. Ele IMPRIME e grava a linha, para que a medição
// exista em log em vez de num terminal perdido.
//
// Uso:
//   test_desempenho <model_dir> [--tokens N] [--passos M]
//
// BSL 1.1 | pay@winnex.ai

#include "winnex_nano/forward.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <stdexcept>
#include <string>
#include <vector>

using namespace winnex_nano;

namespace {

using Relogio = std::chrono::steady_clock;

double em_ms(Relogio::time_point a) {
    return std::chrono::duration<double, std::milli>(Relogio::now() - a).count();
}

int falhas = 0;

void ok(const std::string& n) { std::printf("  [PASS] %s\n", n.c_str()); }
void falha(const std::string& n, const std::string& d) {
    ++falhas;
    std::printf("  [FAIL] %s — %s\n", n.c_str(), d.c_str());
}
void nota(const std::string& n) { std::printf("  [medido] %s\n", n.c_str()); }

//: Prazo para uma operação do motor. Um kernel que não sai tem de FALHAR,
//: não pendurar.
//:
//: 180 s é generoso de propósito: a máquina roda o demo e o observador ao
//: mesmo tempo, e o prefill de um 8B em `stream` pode ser lento por razão
//: legítima. O que este prazo caça não é lentidão — é não-terminar, que é
//: infinitamente mais lento que qualquer coisa legítima.
constexpr double kPrazoS = 180.0;

//: Roda `fn` com prazo. Devolve `true` se terminou.
//:
//: `std::async` é a única forma portátil de rodar algo com prazo em C++ sem
//: matar thread (que não existe no padrão). A thread continua viva se o prazo
//: estourar — e é por isso que o chamador SAI depois: um processo que espera
//: uma thread presa num kernel OpenCL não tem como ser salvo de dentro.
template <typename F>
bool com_prazo(F&& fn, double segundos, std::string* erro) {
    auto fut = std::async(std::launch::async, [&fn, erro]() -> bool {
        try {
            fn();
            return true;
        } catch (const std::exception& e) {
            if (erro) *erro = e.what();
            return false;
        }
    });
    if (fut.wait_for(std::chrono::milliseconds((long long)(segundos * 1000))) !=
        std::future_status::ready) {
        if (erro) *erro = "nao terminou em " + std::to_string((int)segundos) + " s";
        return false;
    }
    return fut.get();
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    if (argc < 2) {
        std::fprintf(stderr, "uso: %s <model_dir> [--tokens N] [--passos M]\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];

    int n_tokens = 128;   // prefill curto: o suficiente para medir tok/s
    int n_passos = 32;    // passos de decode
    for (int i = 2; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--tokens") == 0) n_tokens = std::atoi(argv[i + 1]);
        else if (std::strcmp(argv[i], "--passos") == 0) n_passos = std::atoi(argv[i + 1]);
    }

    std::printf("test_desempenho — termino, velocidade e VRAM\n");
    std::printf("modelo: %s\n", dir.c_str());
    std::printf("prefill de %d tokens, %d passos de decode, prazo %.0f s\n\n",
                n_tokens, n_passos, kPrazoS);

    ForwardEngine* motor = nullptr;
    int camadas = 0;
    std::string erro_carga;
    const bool carregou = com_prazo(
        [&]() {
            auto cfg = load_config(dir + "/config.json");
            camadas = cfg.num_hidden_layers;
            auto* st = new Safetensors(dir + "/model.safetensors");
            motor = new ForwardEngine(cfg, *st);
            // A GPU NÃO LIGA SOZINHA. O `serve.cpp` chama `enable_gpu()`
            // explicitamente; um teste que não chama mede o caminho de CPU e
            // reporta um número que não é o do produto.
            //
            // MEDIDO 2026-11-30, na primeira execução deste teste: `gpu=0` e
            // 4.937 ms/passo, contra os ~34 ms/camada do servidor em `device`.
            // O teste estava medindo outro motor.
            try {
                motor->enable_gpu();
            } catch (const std::exception&) {
                // Sem GPU: o teste segue e DIZ que o número é de CPU.
            }
        },
        kPrazoS, &erro_carga);

    if (!carregou || motor == nullptr) {
        falha("o modelo carregou", erro_carga);
        std::printf("\nFAILED (1)\n");
        return 1;
    }
    ok("o modelo carregou");

    if (motor->gpu_enabled()) {
        ok("o dispositivo OpenCL esta ativo");
    } else {
        nota("rodando sem GPU (o numero abaixo e' de CPU)");
    }

    // ── PREFILL ─────────────────────────────────────────────────────────
    //
    // Ids de token válidos: o vocab do Qwen3 é 151936. Uso uma faixa que não
    // inclui nenhum token especial (os especiais ficam acima de 151643).
    std::vector<int> ids((size_t)n_tokens);
    for (int i = 0; i < n_tokens; ++i) ids[(size_t)i] = 1000 + (i * 37) % 20000;

    std::vector<float> logits;
    std::string erro_prefill;
    const auto t_prefill = Relogio::now();
    const bool preencheu = com_prazo(
        [&]() { logits = motor->prefill(ids, 0); }, kPrazoS, &erro_prefill);
    const double ms_prefill = em_ms(t_prefill);

    if (!preencheu) {
        falha("o prefill terminou", erro_prefill);
        std::printf("\nFAILED (1)\n");
        return 1;
    }
    ok("o prefill terminou");

    const double tok_s = n_tokens * 1000.0 / ms_prefill;
    char linha[256];
    std::snprintf(linha, sizeof(linha),
                  "prefill %d tok em %.0f ms = %.1f tok/s", n_tokens, ms_prefill, tok_s);
    nota(linha);

    if (!logits.empty()) ok("o prefill devolveu logits");
    else falha("o prefill devolveu logits", "vetor vazio");

    // ── DECODE ──────────────────────────────────────────────────────────
    //
    // Cada `step` é um token. O tempo POR PASSO é o que diz se o modelo é
    // utilizável: no 4B ele cresce com o contexto (§154), e é aí que um
    // kernel de atenção mal integrado aparece.
    int prox = 1000;
    int passos_ok = 0;
    std::string erro_decode;
    const auto t_decode = Relogio::now();
    const bool decodificou = com_prazo(
        [&]() {
            for (int i = 0; i < n_passos; ++i) {
                logits = motor->step(prox);
                if (logits.empty()) break;
                // Próximo token: argmax. Determinístico, e não precisa de
                // sampler para medir velocidade.
                int melhor = 0;
                float melhor_v = logits[0];
                for (size_t j = 1; j < logits.size(); ++j)
                    if (logits[j] > melhor_v) { melhor_v = logits[j]; melhor = (int)j; }
                prox = melhor;
                ++passos_ok;
            }
        },
        kPrazoS, &erro_decode);
    const double ms_decode = em_ms(t_decode);

    if (!decodificou) {
        falha("os passos de decode terminaram", erro_decode);
        std::printf("\nFAILED (1)\n");
        return 1;
    }
    ok("os passos de decode terminaram");

    if (passos_ok == n_passos) {
        ok("todos os passos produziram logits nao vazios");
    } else {
        falha("todos os passos produziram logits nao vazios",
              std::to_string(passos_ok) + " de " + std::to_string(n_passos));
    }

    const double ms_por_passo = n_passos > 0 ? ms_decode / n_passos : 0.0;
    std::snprintf(linha, sizeof(linha),
                  "decode %d passos em %.0f ms = %.1f ms/passo (%.1f ms/camada, %d camadas)",
                  passos_ok, ms_decode, ms_por_passo,
                  camadas > 0 ? ms_por_passo / camadas : 0.0, camadas);
    nota(linha);

    // ── VRAM ────────────────────────────────────────────────────────────
    //
    // O que ESTE processo alocou no dispositivo, contabilizado. Uma mudança
    // que suba os pesos em f32 em vez de bf16 dobra o número — e nada no
    // `test_forward` percebe, porque os logits continuam certos.
    const size_t vram = motor->device_bytes_in_use();
    const size_t total = motor->device_total_bytes();
    if (total > 0) {
        std::snprintf(linha, sizeof(linha), "VRAM %.2f GB de %.2f GB (%.0f%%)",
                      vram / 1e9, total / 1e9, 100.0 * vram / total);
        nota(linha);
        if (vram > 0) ok("a VRAM foi contabilizada");
        else falha("a VRAM foi contabilizada", "0 bytes com o dispositivo ativo");
    } else {
        nota("sem dispositivo: VRAM nao se aplica");
    }

    // ── A LINHA QUE VAI PARA O LOG ──────────────────────────────────────
    //
    // Uma linha, com tudo, para que a medição fique em arquivo. É o formato
    // que o `grep` acha depois.
    std::printf("\nMEDICAO modelo=%s gpu=%d prefill_tok_s=%.1f decode_ms_passo=%.1f "
                "vram_gb=%.2f\n",
                dir.substr(dir.rfind('/') + 1).c_str(), (int)motor->gpu_enabled(),
                tok_s, ms_por_passo, vram / 1e9);

    std::printf(falhas == 0 ? "\nPASSED\n" : "\nFAILED (%d)\n", falhas);
    return falhas == 0 ? 0 : 1;
}
