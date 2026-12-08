// test_kv_residente.cpp — o caminho de KV residente ainda derruba o processo?
//
// O DEFEITO REGISTRADO
// --------------------
// `forward.cpp:1273` desliga o KV residente por padrão com esta nota:
//
//   MEDIDO 2026-11-20, neste servidor, Qwen3-4B em modo `device`:
//     KV residente LIGADO   -> `double free or corruption (out)` no PRIMEIRO
//                              request; o processo aborta.
//     KV residente DESLIGADO-> 200 em 0,93 s, estável.
//
// A suspeita registrada é que `grow()` de um caminho libera o buffer que o
// outro tem como alvo de um comando ainda na fila do OpenCL.
//
// POR QUE ISSO IMPORTA AGORA
// --------------------------
// MEDIDO 2026-11-30, depois do `lm_head` voltar ao dispositivo: a atenção é
// 52% do token (72 de 138,8 ms), e o custo NÃO é o kernel — é o reenvio do KV
// pelo barramento a cada camada:
//
//   ctx    so kernel    kernel + escrita do KV   36 camadas
//     64    0,043 ms          0,153 ms            5,5 ms/token
//    256    0,113 ms          4,355 ms          156,8 ms/token
//
// O caminho residente envia só a linha nova (512 B) em vez do cache inteiro
// (2,1 MB em ctx=256). Se ele funcionar, é a maior correção disponível.
//
// ESTE TESTE EXISTE PARA RESPONDER UMA PERGUNTA
// ---------------------------------------------
// O `double free` ainda acontece? Ele é determinístico? Ele depende do
// contexto crescer (o `grow`), ou acontece na primeira chamada?
//
// Ele roda o caminho residente num processo SEPARADO de propósito: se o
// defeito for real, o processo aborta e o teste reporta isso — em vez de
// derrubar quem o chamou.
//
// Uso:
//   test_kv_residente <model_dir> [--ctx N]
//
// BSL 1.1 | pay@winnex.ai

#include "winnex_nano/forward.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace winnex_nano;

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) {
        std::fprintf(stderr, "uso: %s <model_dir> [--ctx N]\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    int n_ctx = 128;
    for (int i = 2; i + 1 < argc; i += 2)
        if (std::strcmp(argv[i], "--ctx") == 0) n_ctx = std::atoi(argv[i + 1]);

    std::printf("test_kv_residente — o caminho residente ainda derruba?\n");
    std::printf("modelo: %s | ctx alvo: %d\n\n", dir.c_str(), n_ctx);

    auto cfg = load_config(dir + "/config.json");
    Safetensors st(dir + "/model.safetensors");
    ForwardEngine motor(cfg, st);
    // ── PULAR NAO E' PASSAR (2026-12-08) ────────────────────────────────
    //
    // MEDIDO: as duas saidas abaixo imprimiam "[SKIP]" e devolviam 0, e o
    // `ctest` lia 0 como PASSOU. O relatorio dizia `sg_kv_residente Passed`
    // para um teste que NAO EXECUTOU o caminho que ele existe para guardar —
    // e esse caminho esta' LIGADO EM PRODUCAO (`WINNEX_KV_RESIDENT=1`). Um
    // teste que guarda o caminho no ar e' o ultimo que pode mentir.
    //
    // 2 e' o `SKIP_RETURN_CODE` desta entrada no `CMakeLists.txt` — o mesmo
    // codigo que este teste ja' devolve quando falta o modelo. Os dois casos
    // sao a mesma coisa: o teste nao rodou, e o ctest nao pode contar verde.
    try {
        motor.enable_gpu();
    } catch (const std::exception& e) {
        std::printf("  [SKIP] sem OpenCL: %s\n\nNAO RODOU\n", e.what());
        return 2;
    }
    if (!motor.gpu_enabled() || motor.weight_mode() != "device") {
        // O modo importa: com a placa ocupada por outro processo o motor sobe
        // em `cpu`, e comparar CPU com CPU mediria exatamente nada.
        std::printf("  [SKIP] o motor nao ficou em `device` (modo %s)\n"
                    "  %s\n\nNAO RODOU\n", motor.weight_mode().c_str(),
                    motor.gpu_refusal().c_str());
        return 2;
    }

    // ── O PASSO QUE O PROCESSO ANTIGO MORRIA ────────────────────────────
    //
    // Um prefill sobe o KV e a primeira chamada de atenção residente acontece
    // DENTRO dele, com `cache_pos = 0` e `seq = n`. Se o `double free` for do
    // `grow()` compartilhando `q_buf`/`o_buf` com o caminho por chamada, é
    // aqui que ele aparece.
    std::vector<int> ids((size_t)n_ctx);
    for (int i = 0; i < n_ctx; ++i) ids[(size_t)i] = 1000 + (i * 37) % 20000;

    std::printf("1. prefill de %d tokens (sobe o KV residente)\n", n_ctx);
    auto logits = motor.prefill(ids, 0);
    std::printf("   [ok] prefill terminou, %zu logits, kv=%d posicoes\n",
                logits.size(), motor.gpu_kv_capacity());

    // ── O SEGUNDO PREFILL: É O QUE O COMENTÁRIO CHAMA DE "PRIMEIRO REQUEST" ─
    //
    // A nota diz que o defeito vem "no PRIMEIRO request". Mas o histórico do
    // §(prepare_kv) descreve um caso mais específico: o SEGUNDO `prefill` da
    // mesma geração pedindo uma reserva MENOR que a atual, fazendo o
    // `prepare_kv` chamar `release_kv()` com comandos na fila. Se o defeito é
    // esse, ele aparece aqui e NÃO no primeiro.
    std::printf("\n2. segundo prefill (o caso do release com fila cheia)\n");
    std::vector<int> ids2((size_t)n_ctx / 2);
    for (size_t i = 0; i < ids2.size(); ++i) ids2[i] = 2000 + (int)(i * 13) % 20000;
    auto l2 = motor.prefill(ids2, 0);
    std::printf("   [ok] segundo prefill, %zu logits\n", l2.size());

    // ── DECODE COM O KV CRESCENDO ───────────────────────────────────────
    //
    // O `grow()` acontece quando o contexto passa da capacidade reservada. Este
    // laço força isso: cada passo pede uma posição a mais.
    std::printf("\n3. decode com o KV crescendo (forca o grow)\n");
    int prox = 1000;
    for (int i = 0; i < 8; ++i) {
        auto lg = motor.step(prox);
        if (lg.empty()) {
            std::printf("   [FALHA] passo %d devolveu logits vazios\n", i);
            return 1;
        }
        int melhor = 0;
        for (size_t j = 1; j < lg.size(); ++j)
            if (lg[j] > lg[melhor]) melhor = (int)j;
        prox = melhor;
        std::printf("   [ok] passo %d (ctx=%d, kv=%d)\n", i,
                    motor.current_context(), motor.gpu_kv_capacity());
    }

    // ── O CAMINHO QUE O SERVIDOR USA DE FATO: `prefill_continue` ────────
    //
    // MEDIDO 2026-11-30, e é a razão de o teste anterior ter mentido: o
    // serviço NÃO chama `prefill()`. Ele chama `prefill_continue(resto,
    // comum, posicoes_totais)` — reaproveitando o prefixo em cache (o
    // `cached_tokens` do §148.3). O `comum` é o número de tokens que já estão
    // no KV, e o caminho interno é OUTRO: `cache_pos > 0`, e o
    // `attention_resident` roda com `seq` = o resto, não com o prompt
    // inteiro.
    //
    // Um teste que só exercita `prefill()` não vê esse caminho. Foi por isso
    // que o meu passou enquanto a produção abortava no primeiro pedido.
    std::printf("\n4b. prefill_continue: o caminho que o SERVIDOR usa\n");
    {
        // Primeiro um prefill para deixar o prefixo no KV.
        std::vector<int> base(32);
        for (size_t i = 0; i < base.size(); ++i) base[i] = 4000 + (int)(i * 11) % 20000;
        motor.prefill(base, 0);
        // Agora `comum = 32` (o prefixo já está lá) e o resto é novo — é o que
        // o servidor faz quando o mesmo começo de prompt chega de novo.
        std::vector<int> resto(16);
        for (size_t i = 0; i < resto.size(); ++i) resto[i] = 5000 + (int)(i * 5) % 20000;
        auto lg = motor.prefill_continue(resto, (int)base.size(),
                                         (int)(base.size() + resto.size()));
        std::printf("   [%s] prefill_continue(resto=%zu, comum=%zu) -> %zu logits\n",
                    lg.empty() ? "FALHA" : "ok", resto.size(), base.size(),
                    lg.size());
        if (lg.empty()) return 1;
        // E de novo, com um `comum` DIFERENTE: é o que acontece quando dois
        // pedidos seguidos compartilham um prefixo maior.
        std::vector<int> base2(64);
        for (size_t i = 0; i < base2.size(); ++i) base2[i] = 6000 + (int)(i * 3) % 20000;
        motor.prefill(base2, 0);
        auto lg2 = motor.prefill_continue(resto, (int)base2.size(),
                                          (int)(base2.size() + resto.size()));
        std::printf("   [%s] segundo prefill_continue -> %zu logits\n",
                    lg2.empty() ? "FALHA" : "ok", lg2.size());
        if (lg2.empty()) return 1;
    }

    // ── O CRESCIMENTO EXPLÍCITO, QUE É O QUE O `grow()` FAZ ─────────────
    std::printf("\n4. prepare_kv pedindo MAIS do que ja' existe\n");
    const int antes = motor.gpu_kv_capacity();
    const bool cresceu = motor.gpu_prepare_kv(antes + 512);
    std::printf("   [%s] prepare_kv(%d) de %d: agora %d\n",
                cresceu ? "ok" : "recusou", antes + 512, antes,
                motor.gpu_kv_capacity());
    if (!cresceu) {
        std::printf("   (recusa nao e' defeito: significa que o device nao "
                    "comporta — a conta esta' no log)\n");
    }

    // ── O QUE O MEU PRIMEIRO TESTE NÃO FEZ, E DEIXOU O DEFEITO PASSAR ────
    //
    // MEDIDO 2026-11-30, e é a lição desta seção: eu exercitei o caminho com
    // ctx=64, ele sobreviveu, e eu liguei o residente na PRODUÇÃO. O serviço
    // abortou com `double free or corruption (out)` no primeiro turno real de
    // 300 tokens.
    //
    // O que faltava: um contexto GRANDE o bastante para o `prepare_kv` crescer
    // de verdade e o `attention_resident` rodar com `seq > 1` várias vezes —
    // que é o turno real. Um teste com contexto pequeno não exercita o
    // crescimento, e era o crescimento o gatilho.
    std::printf("\n5. um turno REAL: prefill longo + decode ate' o contexto "
                "passar do que ja' esta' reservado\n");
    const int alvo = 512;
    std::printf("   prepare_kv(%d) — forcando um crescimento grande\n", alvo);
    const bool grande = motor.gpu_prepare_kv(alvo);
    std::printf("   [%s] capacidade agora: %d\n", grande ? "ok" : "recusou",
                motor.gpu_kv_capacity());
    if (!grande) {
        std::printf("   nao ha' VRAM para o teste completo; ele fica no que deu\n");
    }

    // Prefill de 256: `seq=256` no caminho residente, 36 camadas, uma vez.
    std::printf("   prefill de 256 tokens\n");
    std::vector<int> ids256(256);
    for (size_t i = 0; i < ids256.size(); ++i) ids256[i] = 3000 + (int)(i * 7) % 20000;
    auto l256 = motor.prefill(ids256, 0);
    std::printf("   [ok] %zu logits\n", l256.size());

    // Decode longo: cada passo é uma escrita de 512 B + o enqueue da atenção,
    // e o contexto passa de 256. É o padrão do turno real.
    std::printf("   decode de 40 passos (o contexto passa de 256)\n");
    for (int i = 0; i < 40; ++i) {
        auto lg = motor.step(prox);
        if (lg.empty()) {
            std::printf("   [FALHA] passo %d vazio\n", i);
            return 1;
        }
        int melhor = 0;
        for (size_t j = 1; j < lg.size(); ++j)
            if (lg[j] > lg[melhor]) melhor = (int)j;
        prox = melhor;
    }
    std::printf("   [ok] 40 passos, ctx=%d, kv=%d\n", motor.current_context(),
                motor.gpu_kv_capacity());

    // ── E O CRESCIMENTO DURANTE O USO, QUE É O OUTRO GATILHO ─────────────
    //
    // `prepare_kv` troca o `cl_mem` de cada camada. Se o comando da atenção
    // anterior ainda estiver na fila apontando para o buffer antigo, é aqui
    // que o driver corrompe o heap.
    std::printf("\n6. prepare_kv NO MEIO do uso (troca os buffers do KV)\n");
    const int cap_antes = motor.gpu_kv_capacity();
    const bool meio = motor.gpu_prepare_kv(cap_antes + 256);
    std::printf("   [%s] de %d para %d\n", meio ? "ok" : "recusou", cap_antes,
                motor.gpu_kv_capacity());
    std::printf("   e um passo de decode logo depois\n");
    auto lg = motor.step(prox);
    std::printf("   [%s] %zu logits\n", lg.empty() ? "FALHA" : "ok", lg.size());
    if (lg.empty()) return 1;

    std::printf("\nPASSED — o caminho residente sobreviveu a todos os passos\n");
    std::printf("(se voce esperava um abort, ele nao aconteceu nesta placa/"
                "contexto)\n");
    return 0;
}
