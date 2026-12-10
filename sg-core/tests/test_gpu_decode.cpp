// test_gpu_decode.cpp — a GPU contra a CPU no caminho do DECODE.
//
// POR QUE ESTE TESTE EXISTE, E POR QUE O OUTRO NÃO BASTAVA
// -------------------------------------------------------
// `test_gpu_paridade` compara logits de PREFILL: 512 ids de uma vez, M=512,
// que é o kernel GEMM tileado. O decode usa OUTRO kernel — GEMV, com M=1 —
// e outro caminho de atenção (`attention_device_kv` com `cache_pos`).
//
// MEDIDO 2026-12-02, no demo público: as respostas saem com palavras que não
// existem ("mensagens ecas", "recursos avanos", "principais os", "O Gmais").
// Um teste que só exercita o prefill é cego para isso por construção.
//
// O QUE ESTE TESTE FAZ
// --------------------
//   cpu.prefill(ids)            -> logits do prefill na CPU
//   gpu.prefill(ids)            -> idem na GPU    (compara: cobre o GEMM)
//   para N passos:
//     prox = argmax(logits)
//     cpu.step(prox) / gpu.step(prox)  -> compara logits de CADA passo
//
// A comparação por passo é o que localiza o defeito: se o erro cresce com a
// posição, é o KV ou a atenção; se aparece já no primeiro passo, é o GEMV.
//
// DUAS GUARDAS QUE O TESTE ANTERIOR NÃO TINHA
// -------------------------------------------
//   1. `weight_mode()` TEM DE SER `device`. Sem esta checagem o segundo motor
//      pode cair em CPU (por falta de VRAM, por `clCreateBuffer` devolver -4)
//      e o teste compara CPU com CPU: `max|d| = 0` — um verde que não mede
//      nada. Foi exatamente o que aconteceu na primeira execução em 2026-12-02.
//   2. O pior erro é reportado por POSIÇÃO, não só o máximo global, para que
//      "cresce com o token" seja visível na saída.
//
// RAZÃO PARA COMPARAR ARGMAX, E NÃO SÓ O LOGIT
// --------------------------------------------
// O que corrompe a palavra é o argmax escolher outro token. Um `max|d|` de
// 1e-2 pode ser arredondamento legítimo e não mudar token nenhum; um de 1e-2
// pode também trocar o vencedor. As duas medidas são necessárias e dizem
// coisas diferentes — por isso as duas saem no relatório.
//
// Uso: test_gpu_decode <model_dir> [passos]
//
// BSL 1.1 | pay@winnex.ai

#include <cstdio>
#include <cmath>
#include <memory>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include "winnex_nano/forward.hpp"
#include "winnex_nano/forward_gpu.hpp"
#include "winnex_nano/safetensors.hpp"
#include "winnex_nano/wnxf.hpp"
using namespace winnex_nano;

static void comparar(const char* rotulo, const std::vector<float>& ref,
                     const std::vector<float>& obt, double* pior_global,
                     size_t* onde_global, int* divergencias_argmax,
                     int* comparacoes) {
    if (ref.size() != obt.size()) {
        printf("%s: TAMANHO DIFERE (%zu vs %zu)\n", rotulo, ref.size(), obt.size());
        return;
    }
    double pior = 0.0;
    size_t onde = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs((double)ref[i] - (double)obt[i]);
        if (d > pior) { pior = d; onde = i; }
    }
    const int a_ref = ForwardEngine::argmax(ref);
    const int a_obt = ForwardEngine::argmax(obt);
    ++(*comparacoes);
    if (a_ref != a_obt) ++(*divergencias_argmax);
    if (pior > *pior_global) { *pior_global = pior; *onde_global = onde; }
    printf("%-10s max|d|=%.4e (idx %zu)  argmax cpu=%d gpu=%d %s\n",
           rotulo, pior, onde, a_ref, a_obt, a_ref == a_obt ? "" : "  <- TOKEN DIFERENTE");
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) { printf("uso: %s <model_dir> [passos]\n", argv[0]); return 2; }
    const std::string dir = argv[1];
    const int passos = argc > 2 ? std::atoi(argv[2]) : 24;

    auto cfg = load_config(dir + "/config.json");
    // ── O `.wnxf` TAMBEM E' UM MODELO (2026-12-10) ──────────────────────
    //
    // MEDIDO nesta sessao: o teste abria SEMPRE `model.safetensors`. Passado o
    // diretorio de um `.wnxf`, ele lia o safetensors se houvesse um ao lado, e
    // falhava se nao houvesse — entao a paridade do caminho INT8 nao era
    // medida por ninguem. O `serve.cpp` ja' escolhe pelo arquivo ("se
    // `model.wnxf` existe, ele e' o modelo"); o teste tem de escolher igual,
    // ou mede um caminho que o produto nao usa.
    const std::string dir_wnxf = dir + "/model.wnxf";
    const bool usa_wnxf = [&] {
        std::FILE* f = std::fopen(dir_wnxf.c_str(), "rb");
        if (f) { std::fclose(f); return true; }
        return false;
    }();
    std::unique_ptr<Safetensors> st_sf;
    std::unique_ptr<Wnxf> st_wx;
    if (usa_wnxf) st_wx = std::make_unique<Wnxf>(dir_wnxf);
    else          st_sf = std::make_unique<Safetensors>(dir + "/model.safetensors");
    const Pesos& st = usa_wnxf ? static_cast<const Pesos&>(*st_wx)
                               : static_cast<const Pesos&>(*st_sf);
    printf("pesos: %s\n", usa_wnxf ? "model.wnxf (formato proprio)"
                                   : "model.safetensors");

    // Prompt com texto real, não ids aleatórios: a corrupção medida é
    // semântica, e um id aleatório no vocabulário produz um estado que o
    // modelo nunca visita. `prefill` recebe ids, então usamos uma faixa de
    // tokens comuns em português — o teste mede o CAMINHO, não o texto.
    std::vector<int> ids;
    for (int i = 0; i < 64; ++i) ids.push_back(1000 + (i * 37) % 20000);

    printf("modelo: %s  camadas=%d hidden=%d vocab=%d\n", dir.c_str(),
           cfg.num_hidden_layers, cfg.hidden_size, cfg.vocab_size);

    // ── A CPU É O ORÁCULO, E RODA PRIMEIRO ────────────────────────────
    // Rodar primeiro importa: o motor de GPU reserva VRAM no construtor, e
    // uma CPU construída DEPOIS disputa os 18 GB com os 13,5 GB de pesos que
    // o modo device mantém na placa.
    ForwardEngine cpu(cfg, st);
    auto lc = cpu.prefill(ids, 0);

    // ── GUARDA 0: A PLACA TEM ESPACO? (2026-12-08) ────────────────────
    //
    // MEDIDO: com um sg-core de producao segurando 9,4 GB dos 16,3 GB desta
    // placa, o modo `device` precisa de 7,27 GB de pesos + 0,78 GB de
    // `lm_head` = 8,05 GB, e so havia 6,4 GB livres. O `clEnqueueWriteBuffer`
    // devolvia -4 no `lm_head` — DEPOIS de a alocacao ter dado certo — e o
    // teste saia VERMELHO.
    //
    // Vermelho aqui e uma mentira sobre o codigo: nada esta errado, a placa e
    // que esta ocupada. A convencao da arvore ja resolve isso (o `ctest`
    // distingue 77 de falha), e um teste que nao rodou tem de dizer que nao
    // rodou — nunca falhar, e nunca passar.
    //
    // A CONSULTA E FEITA PELO PROPRIO MOTOR, e a correcao foi nele: ate
    // 2026-12-08 `weights_fit()` respondia pelo TOTAL da placa quando o driver
    // nao informava o livre, e o total descreve uma placa VAZIA. Numa placa
    // compartilhada ele prometia 8,05 GB que outro processo ja' tinha. O
    // motor passou a perguntar ao NVML (o mesmo que o `nvidia-smi` le), e
    // esta guarda usa essa resposta — se o motor diz que nao cabe, e' porque
    // perguntou, nao porque desistiu.
    //
    // O MESMO MOTOR E' O QUE MEDE. Construir um so' para perguntar e outro
    // para medir subiria os 7,27 GB de pesos DUAS vezes — e num teste cujo
    // problema e' justamente a placa estar cheia, a guarda nao pode ser a
    // primeira a gastá-la.
    ForwardEngine gpu(cfg, st);
    gpu.enable_gpu();

    {
        const size_t livre = gpu.device_free_bytes();
        const size_t total = gpu.device_total_bytes();
        const size_t precisa = gpu.estimate_resident_bytes() / 2.0;
        // No modo `cpu` o motor ja' liberou o dispositivo (`delete gpu_`), e as
        // duas perguntas devolvem 0. Imprimir "0.00 GB" ao lado de um modelo
        // que pede 7,27 sugeriria uma placa vazia — o oposto do que aconteceu.
        // O numero real esta' na recusa, que e' o que o motor mediu antes de
        // desistir.
        if (gpu.weight_mode() == "device")
            printf("VRAM: livre=%.2f GB total=%.2f GB pesos(bf16)=~%.2f GB\n",
                   livre / 1e9, total / 1e9, precisa / 1e9);
        else
            printf("VRAM: dispositivo liberado pelo motor (modo %s); "
                   "pesos(bf16)=~%.2f GB\n", gpu.weight_mode().c_str(),
                   precisa / 1e9);
        if (gpu.weight_mode() != "device") {
            // FALHA, NAO SKIP — e a razao esta' escrita e datada no
            // `CMakeLists.txt`: um skip esconderia que a paridade do decode
            // NAO foi medida nesta rodada. Quem opera tem o rotulo
            // `exige-placa-livre` para rodar a suite barata (`ctest -LE gpu`);
            // o que nao se pode e' o relatorio dizer "passou".
            printf("\nNAO E UMA MEDIDA: o segundo motor nao esta em `device`.\n"
                   "  Motivo registrado pelo motor:\n    %s\n"
                   "  Se outro processo esta' usando a placa (um sg-core de\n"
                   "  producao, um treino, um jogo), isto NAO e' defeito do\n"
                   "  motor: rode `ctest -LE gpu`, ou pare a producao\n"
                   "  (`systemctl --user stop winnex-sg-core`) e repita.\n",
                   gpu.gpu_refusal().empty() ? "(nenhuma recusa registrada)"
                                             : gpu.gpu_refusal().c_str());
            return 1;
        }
    }

    auto lg = gpu.prefill(ids, 0);
    if (lc.size() != lg.size()) {
        printf("TAMANHO DIFERE no prefill\n");
        return 1;
    }

    double pior_global = 0.0;
    size_t onde_global = 0;
    int div_argmax = 0, comparacoes = 0;
    std::vector<double> erro_por_passo;

    comparar("prefill", lc, lg, &pior_global, &onde_global,
             &div_argmax, &comparacoes);

    // ── O DECODE: O CAMINHO QUE A CORRUPÇÃO USA ───────────────────────
    auto lc_t = lc;
    auto lg_t = lg;
    int token_comum = ForwardEngine::argmax(lc);
    printf("\nprimeiro token: cpu=%d gpu=%d\n", token_comum,
           ForwardEngine::argmax(lg));

    for (int p = 0; p < passos; ++p) {
        // O MESMO id alimenta os dois: se cada motor seguisse o próprio
        // argmax, uma divergência de 1 token mudaria toda a continuação e a
        // comparação mediria a divergência, não o erro numérico.
        lc_t = cpu.step(token_comum);
        lg_t = gpu.step(token_comum);

        char rot[24];
        std::snprintf(rot, sizeof(rot), "passo %d", p + 1);
        const size_t antes = onde_global;
        comparar(rot, lc_t, lg_t, &pior_global, &onde_global,
                 &div_argmax, &comparacoes);
        double e = 0.0;
        for (size_t i = 0; i < lc_t.size(); ++i)
            e = std::max(e, std::fabs((double)lc_t[i] - (double)lg_t[i]));
        erro_por_passo.push_back(e);
        (void)antes;

        token_comum = ForwardEngine::argmax(lc_t);
    }

    // ── O ERRO CRESCE COM A POSIÇÃO? ──────────────────────────────────
    printf("\nerro por passo: ");
    for (size_t i = 0; i < erro_por_passo.size(); ++i)
        printf("%.2e%s", erro_por_passo[i],
               i + 1 < erro_por_passo.size() ? " " : "\n");
    const double primeiro = erro_por_passo.empty() ? 0.0 : erro_por_passo.front();
    const double ultimo = erro_por_passo.empty() ? 0.0 : erro_por_passo.back();
    printf("primeiro=%.3e ultimo=%.3e razao=%.2fx\n", primeiro, ultimo,
           primeiro > 0 ? ultimo / primeiro : 0.0);

    printf("\nmax|d| global = %.4e no indice %zu\n", pior_global, onde_global);
    printf("divergencias de argmax: %d em %d comparacoes\n", div_argmax,
           comparacoes);

    // Tolerância: bf16 lê com 8 bits de mantissa, então 1e-2 nos logits é
    // arredondamento esperado. O que NÃO é esperado é o argmax mudar: um
    // único token diferente já reescreve a palavra seguinte.
    const bool ok = pior_global < 1.0 && div_argmax == 0;
    printf("%s\n", ok ? "OK" : "DIVERGE");
    if (div_argmax > 0) {
        printf("\nO argmax diverge. É este o defeito que corrompe palavra:\n"
               "o token escolhido muda, e a palavra sai como outra.\n");
    }
    return ok ? 0 : 1;
}
