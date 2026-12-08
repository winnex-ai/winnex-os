// test_vram_livre.cpp — o motor sabe quanto a placa tem LIVRE de verdade?
//
// O DEFEITO QUE ESTE TESTE GUARDA (2026-12-08)
// --------------------------------------------
// O motor decidia se um modelo cabia perguntando a VRAM livre. Na NVIDIA essa
// pergunta NÃO TEM RESPOSTA por OpenCL: `CL_DEVICE_GLOBAL_MEM_FREE_MEMORY`
// devolve 0. O código então usava o TOTAL da placa — um número que descreve
// uma placa VAZIA — e prometia memória que outro processo já tinha.
//
// Medido nesta máquina, com a produção no ar:
//
//   placa                        16.311 MiB
//   outro sg-core segurando       9.411 MiB
//   realmente livre               6.438 MiB
//   os pesos precisam             8.052 MiB
//
// O motor disse "cabe". O driver disse `-4` no `clEnqueueWriteBuffer` do
// `lm_head`, longe da decisão que causou a falha. Quem lia o código procurava
// um bug de kernel; o bug era uma pergunta sem resposta sendo respondida com
// o número errado.
//
// O QUE ESTE TESTE AFIRMA
// -----------------------
//   1. `device_memory_free()` devolve um número (> 0) numa placa que reporta
//      memória — ou seja, a fonte existe e está ligada.
//   2. Esse número é MENOR que o total quando outro processo ocupa a placa.
//      É esta desigualdade que prova que estamos lendo o livre de TODOS os
//      processos, e não `total - o_que_eu_aloguei` (que daria o total, porque
//      este teste não alocou nada).
//   3. `device_memory_free() <= device_memory_total()`, sempre. Um "livre"
//      maior que o total seria um número inventado.
//
// POR QUE A AFIRMAÇÃO 2 PODE FALHAR SEM DEFEITO — e o que o teste faz então:
// numa placa realmente vazia, livre ≈ total, e a desigualdade não vale. Isso
// não é defeito; o teste diz que não conseguiu distinguir os dois casos e
// devolve 77 (skip), porque um verde aqui afirmaria mais do que se mediu.
//
// Uso: test_vram_livre
//
// BSL 1.1 | pay@winnex.ai

#include <cstdio>
#include <cstdlib>
#include <string>
#include "winnex_nano/forward_gpu.hpp"

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    // ── O CAMINHO DE QUEM NÃO TEM O NVML (2026-12-08) ───────────────────
    //
    // A biblioteca é opcional: AMD, Intel, pocl e containers sem o driver
    // NVIDIA montado não a têm. Sem ela o motor tem de cair no comportamento
    // antigo — `livre` devolve 0, que significa "não sei", e a decisão volta a
    // usar o total. O que NÃO pode acontecer é abortar, ou devolver um número
    // inventado.
    //
    // A variável existe para que este ramo seja exercitado AQUI, nesta placa,
    // e não só na máquina de outra pessoa.
    if (const char* off = std::getenv("WINNEX_SEM_NVML")) {
        if (std::string(off) == "1") {
            winnex_nano::ForwardGpu gpu;
            const size_t livre = gpu.device_memory_free();
            const size_t total = gpu.device_memory_total();
            std::printf("test_vram_livre — ramo SEM NVML (WINNEX_SEM_NVML=1)\n");
            std::printf("total=%.2f GB  livre=%.2f GB\n", total / 1e9, livre / 1e9);
            if (livre != 0) {
                std::printf("\nFALHOU: sem a biblioteca o livre tem de ser 0 "
                            "(\"nao sei\"), e veio %.2f GB. Um numero que "
                            "ninguem mediu e' pior que zero.\n", livre / 1e9);
                return 1;
            }
            if (total == 0) {
                std::printf("\nSKIP: sem NVML e sem total do OpenCL nao ha o "
                            "que verificar.\n");
                return 77;
            }
            std::printf("OK: degradou para \"nao sei\", sem abortar e sem "
                        "inventar numero\n\nPASSED\n");
            return 0;
        }
    }

    winnex_nano::ForwardGpu gpu;
    const size_t livre = gpu.device_memory_free();
    const size_t total = gpu.device_memory_total();
    const std::string nome = gpu.device_name();

    std::printf("test_vram_livre — o motor le a VRAM livre de TODOS os "
                "processos?\n");
    std::printf("placa: %s\n", nome.empty() ? "(sem nome)" : nome.c_str());
    std::printf("total=%.2f GB  livre=%.2f GB\n", total / 1e9, livre / 1e9);

    // ── 3. COERÊNCIA: O LIVRE NÃO PODE PASSAR DO TOTAL ──────────────────
    //
    // A primeira, porque é a que pega o defeito mais grosseiro: um número
    // inventado ou lido do campo errado. Vale mesmo quando o resto é skip.
    if (total > 0 && livre > total) {
        std::printf("\nFALHOU: livre (%.2f GB) > total (%.2f GB). Um valor "
                    "assim so' sai de uma conta errada.\n",
                    livre / 1e9, total / 1e9);
        return 1;
    }

    // ── 1. HÁ UMA FONTE? ────────────────────────────────────────────────
    if (total == 0) {
        std::printf("\nSKIP: o dispositivo nao informou nem o total — nao ha "
                    "o que verificar.\n");
        return 77;
    }
    if (livre == 0) {
        // Zero aqui significa "não sei", e é a assinatura EXATA do defeito:
        // é este zero que fazia o motor cair no total. Numa placa que reporta
        // total, o livre tem de ter resposta.
        std::printf("\nFALHOU: o total e' %.2f GB mas o livre e' 0.\n"
                    "  Zero aqui nao e' \"nada livre\", e' \"nao sei\" — e e'\n"
                    "  exatamente esse zero que fazia o motor prometer 8 GB\n"
                    "  numa placa com 6. Se a placa e' NVIDIA, o NVML deixou\n"
                    "  de responder: ver `nvml_free_for_device` em\n"
                    "  `forward_gpu.cpp`.\n",
                    total / 1e9);
        return 1;
    }
    std::printf("OK: o livre tem resposta (nao caiu no total)\n");

    // ── 2. É O LIVRE DE VERDADE, OU SÓ O TOTAL COM OUTRO NOME? ──────────
    //
    // Um erro que devolvesse `total` passaria nas afirmações 1 e 3. O que o
    // separa é a desigualdade — e ela só existe com a placa parcialmente
    // ocupada.
    const double razao = (double)livre / (double)total;
    std::printf("livre/total = %.1f%%\n", razao * 100.0);
    if (razao >= 0.98) {
        std::printf("\nSKIP: a placa esta' praticamente vazia (%.0f%% livre), "
                    "entao este teste NAO consegue distinguir \"leu o livre\" "
                    "de \"leu o total\" — os dois numeros coincidem. Rode com "
                    "a producao no ar para exercitar a diferenca.\n",
                    razao * 100.0);
        return 77;
    }
    std::printf("OK: livre < total, entao o numero vem de quem mede a placa "
                "inteira e nao de `total - o_que_eu_aloguei`\n");

    std::printf("\nPASSED\n");
    return 0;
}
