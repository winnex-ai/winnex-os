// test_lm_head_gpu.cpp — o `lm_head` roda no dispositivo, ou caiu para a CPU?
//
// O DEFEITO QUE ELE CAÇA
// ----------------------
// MEDIDO 2026-11-30, no serviço de produção:
//
//   [gpu] fit=1 warmed=1 total=13.54GB dev_total=15.48GB dev_free=0.00GB
//         devbytes=6.77GB
//   [phase] lm_head=629.20  (total=634.28 ms/token)
//
// 629 de 634 ms de um token de decode eram a projeção final, na CPU. O motivo:
//
//   total da placa                15,48 GB
//   - reserva da unit (2700 MB)    2,70
//   - pesos bf16                   6,77
//   = livre                        6,01 GB
//   x 7/8 (o que o KV toma)        5,26 GB  = 17.832 posicoes
//   = sobra                        0,75 GB
//   lm_head precisa               0,78 GB   <- FALTAVAM 30 MB
//
// O `clCreateBuffer` devolvia -4 uma vez, no primeiro token, o `catch` marcava
// `lm_head_on_cpu_ = true`, e a tabela ficava na CPU pelo resto da vida do
// processo. O motor continuava CORRETO — gerava texto normalmente — só 240x
// mais devagar numa fase que é 77% do token. Nenhum teste pegava, porque
// nenhum perguntava "onde este trabalho está rodando".
//
// O QUE ESTE TESTE AFIRMA
// -----------------------
//   1. O `lm_head` está no dispositivo DEPOIS de um prefill que já dimensionou
//      o KV. É a ordem que importa: o KV é quem toma o espaço, então um teste
//      que meça antes do prefill não vê o problema.
//   2. A reserva declarada é pelo menos o tamanho da tabela. Se ela for menor,
//      o KV volta a comer o espaço e o item 1 falha na próxima execução.
//   3. Um token de decode com o `lm_head` no dispositivo fica abaixo do teto.
//      O teto é largo (o número exato depende da placa), mas 629 ms e 2,5 ms
//      estão a duas ordens de grandeza — qualquer valor entre eles serve, e o
//      testemunho do defeito é que ele passou de 600.
//
// Uso: test_lm_head_gpu <model_dir>
//
// BSL 1.1 | pay@winnex.ai

#include "winnex_nano/forward.hpp"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

using namespace winnex_nano;

namespace {

using Relogio = std::chrono::steady_clock;

double em_ms(Relogio::time_point a) {
    return std::chrono::duration<double, std::milli>(Relogio::now() - a).count();
}

int falhas = 0;

void ok(const char* n) { std::printf("  [PASS] %s\n", n); }
void falha(const char* n, const std::string& d) {
    ++falhas;
    std::printf("  [FAIL] %s — %s\n", n, d.c_str());
}
void nota(const std::string& s) { std::printf("  [medido] %s\n", s.c_str()); }

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) {
        std::fprintf(stderr, "uso: %s <model_dir>\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];

    std::printf("test_lm_head_gpu — o lm_head esta' no dispositivo?\n");
    std::printf("modelo: %s\n\n", dir.c_str());

    auto cfg = load_config(dir + "/config.json");
    Safetensors st(dir + "/model.safetensors");
    ForwardEngine motor(cfg, st);
    // ── PULAR NAO E' PASSAR (2026-12-08) ────────────────────────────────
    //
    // As saidas abaixo imprimiam "[SKIP]" e devolviam 0, e o `ctest` lia 0
    // como PASSOU. Um teste que nao rodou nao pode contar verde: o relatorio
    // diria que o `lm_head` foi verificado no dispositivo quando ninguem o
    // viu. 2 e' o `SKIP_RETURN_CODE` desta entrada no `CMakeLists.txt`.
    try {
        motor.enable_gpu();
    } catch (const std::exception& e) {
        // Sem dispositivo não há o que afirmar: o teste diz isso e nao conta
        // verde. Um teste que falha por não haver GPU treina a pessoa a
        // ignorá-lo — mas um que passa sem medir ensina pior.
        std::printf("  [SKIP] sem dispositivo OpenCL: %s\n\nNAO RODOU\n", e.what());
        return 2;
    }
    if (!motor.gpu_enabled()) {
        // O motor ABRIU o dispositivo e o RECUSOU: nao ha VRAM para manter os
        // pesos, e ele liberou tudo em vez de ficar pela metade. "Nao ligou a
        // GPU" descreveria mal — ele ligou e mediu. A recusa dele e' o motivo.
        std::printf("  [SKIP] o motor recusou o dispositivo (modo %s)\n"
                    "  %s\n\nNAO RODOU\n", motor.weight_mode().c_str(),
                    motor.gpu_refusal().empty() ? "(sem recusa registrada)"
                                                : motor.gpu_refusal().c_str());
        return 2;
    }
    ok("o dispositivo OpenCL esta ativo");

    // ── A RESERVA TEM DE COBRIR A TABELA ────────────────────────────────
    //
    // O `lm_head` é [vocab, hidden]. O que ele ocupa no device é esse produto
    // no dtype dos pesos — bf16 quando o motor está em bf16, que é o padrão.
    const size_t tabela_bytes = (size_t)cfg.vocab_size * (size_t)cfg.hidden_size *
                                (motor.gpu_weights_bf16() ? 2u : 4u);
    const size_t reserva = motor.gpu_reserva_lm_head_bytes();
    char linha[256];
    std::snprintf(linha, sizeof(linha),
                  "tabela do lm_head %.2f GB | reserva declarada %.2f GB",
                  tabela_bytes / 1e9, reserva / 1e9);
    nota(linha);
    if (reserva >= tabela_bytes) {
        ok("a reserva cobre a tabela do lm_head");
    } else {
        falha("a reserva cobre a tabela do lm_head",
              "reserva " + std::to_string(reserva) + " < tabela " +
                  std::to_string(tabela_bytes) +
                  " — o KV vai tomar o espaco e o lm_head cai para a CPU");
    }

    // ── O PREFILL DIMENSIONA O KV: A ORDEM É O TESTE ────────────────────
    //
    // Se o teste medisse antes daqui, o KV ainda não teria reservado nada e o
    // `lm_head` caberia por acidente. O defeito só aparece DEPOIS que o KV
    // tomou o espaço — e é exatamente o que o primeiro pedido real faz.
    std::vector<int> ids(64);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = 1000 + (int)(i * 37) % 20000;
    const auto t0 = Relogio::now();
    const auto logits = motor.prefill(ids, 0);
    const double ms_prefill = em_ms(t0);
    if (!logits.empty()) {
        ok("o prefill terminou e devolveu logits");
    } else {
        falha("o prefill terminou e devolveu logits", "vetor vazio");
    }
    std::snprintf(linha, sizeof(linha), "prefill de %zu tokens em %.0f ms",
                  ids.size(), ms_prefill);
    nota(linha);

    // ── A PERGUNTA ──────────────────────────────────────────────────────
    //
    // `lm_head_on_cpu` é a única testemunha direta. O tempo é a indireta, e
    // as duas juntas é que dão confiança: uma marca errada com tempo bom
    // seria um bug na marca, não do motor.
    //
    // ── O TESTE NÃO PODE CONFUNDIR "SEM ESPAÇO" COM "DEFEITO" ───────────
    //
    // MEDIDO 2026-11-30, quatro vezes seguidas: este teste FALHAVA com o
    // serviço de produção ocupando 8,29 GB da mesma placa. A placa tem 16,62
    // GB; o serviço ficava com 8,37, o teste pedia 8,14, e o
    // `clEnqueueWriteBuffer` do `lm_head` devolvia -4.
    //
    // O teste estava certo sobre o FATO (o `lm_head` não subiu) e errado sobre
    // a CAUSA. Um teste que reprova porque a máquina está ocupada treina a
    // pessoa a ignorá-lo, e aí ele deixa de pegar o defeito de verdade.
    //
    // A distinção: se a escrita falhou E a placa não tinha espaço para a
    // tabela, é SKIP. Se falhou COM espaço sobrando, é o defeito — e aí sim
    // reprova. A conta é sobre a VRAM real do processo, não sobre o que o
    // driver declara.
    const size_t em_uso = motor.gpu_device_bytes_in_use();
    const size_t total = motor.gpu_device_total_bytes();
    // ── `total - em_uso` E' A CONTA ERRADA, E ELA E' O DEFEITO ─────────
    //
    // `em_uso` conta SO' o que ESTE processo alocou. Subtrair isso do total
    // descreve uma placa onde so' existe este processo — e o teste entao
    // conclui "sobra 6 GB" numa placa em que outro sg-core segura 9,4 GB. A
    // conclusao seguinte seria a pior possivel: com "sobra" grande, a falta de
    // VRAM deixa de ser desculpa e o teste REPROVA o motor por um problema que
    // nao e' dele.
    //
    // A pergunta certa e' quanto ha' livre AGORA, e quem a responde e' o motor
    // (OpenCL quando o driver informa, NVML quando nao — ver `forward_gpu.cpp`).
    const size_t livre = motor.gpu_device_free_bytes();
    const size_t sobra = livre > 0 ? livre : (total > em_uso ? total - em_uso : 0);
    std::snprintf(linha, sizeof(linha),
                  "VRAM: %.2f GB livres (de %.2f GB, %.2f GB alocados por este "
                  "processo); a tabela precisa de %.2f GB",
                  livre / 1e9, total / 1e9, em_uso / 1e9, tabela_bytes / 1e9);
    nota(linha);

    if (!motor.lm_head_na_cpu()) {
        ok("o lm_head esta' no dispositivo depois do prefill");
    } else if (sobra < tabela_bytes) {
        // Honesto: o motor NÃO conseguiu, e a razão é externa a ele.
        std::printf("  [SKIP] o lm_head nao subiu porque faltou VRAM "
                    "(sobra %.2f GB < tabela %.2f GB).\n"
                    "         Isto NAO e' um defeito do motor: outro processo "
                    "esta' usando a placa.\n"
                    "         Rode com a placa livre para exercitar o caminho "
                    "de device.\n",
                    sobra / 1e9, tabela_bytes / 1e9);
        std::printf("\nNAO RODOU (VRAM insuficiente no momento da medicao)\n");
        // 2, nunca 0: a pergunta deste teste — "o lm_head subiu para o
        // dispositivo?" — ficou SEM RESPOSTA. Devolver 0 aqui fez o `ctest`
        // imprimir `Passed` para uma pergunta que ninguem respondeu.
        return 2;
    } else {
        falha("o lm_head esta' no dispositivo depois do prefill",
              "caiu para a CPU COM " + std::to_string(sobra / 1e9) +
                  " GB sobrando — veja [lm_head]/[gpu] no stderr");
    }

    // ── E O TEMPO DE UM TOKEN DE DECODE ─────────────────────────────────
    //
    // O teto é 300 ms: largo de propósito. O caminho de device mede ~2,5 ms
    // nesta placa e o de CPU ~605; 300 separa os dois sem depender da placa
    // exata. Um teste cujo limite fica entre os dois valores pega a regressão
    // e não quebra numa máquina mais lenta.
    const auto t1 = Relogio::now();
    const auto l2 = motor.step(1000);
    const double ms_passo = em_ms(t1);
    std::snprintf(linha, sizeof(linha), "um passo de decode: %.1f ms", ms_passo);
    nota(linha);
    if (!l2.empty()) ok("o passo de decode devolveu logits");
    else falha("o passo de decode devolveu logits", "vetor vazio");

    constexpr double kTetoDecodeMs = 300.0;
    if (ms_passo < kTetoDecodeMs) {
        ok("o passo de decode esta' abaixo do teto");
    } else {
        falha("o passo de decode esta' abaixo do teto",
              std::to_string((int)ms_passo) + " ms >= " +
                  std::to_string((int)kTetoDecodeMs) +
                  " — a assinatura do lm_head na CPU");
    }

    motor.relatar_fallback();

    std::printf(falhas == 0 ? "\nPASSED\n" : "\nFAILED (%d)\n", falhas);
    return falhas == 0 ? 0 : 1;
}
