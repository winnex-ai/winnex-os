// test_gpu_paridade.cpp — a GPU contra a CPU, nos MESMOS ids.
//
// POR QUE ESTE TESTE EXISTE
// -------------------------
// MEDIDO 2026-11-30: eu mudei `TMR` de 8 para 4 para reduzir acumuladores por
// thread, o `bench_gemm` mostrou 3% de ganho, e o `sg_forward_check` continuou
// VERDE. Mas com TMR=4 o work-group de 16x16 cobre 16*4 = 64 linhas de um tile
// de 128 — metade da saída ficava sem calcular, e `max|d|` contra a CPU era
// **108,5**, divergência total.
//
// O `sg_forward_check` não pegou por dois motivos, e os dois importam:
//
//   1. Ele compara contra uma REFERÊNCIA GRAVADA, e a referência foi gravada
//      pela CPU. Um caminho de GPU errado só aparece se alguém o executar.
//   2. A verificação padrão roda em CPU; o `enable_gpu` está no ramo
//      `--growth`, que checa TAMANHO de logits, não valor.
//
// Este teste fecha a lacuna: os dois motores, os mesmos ids, os mesmos pesos,
// comparação elemento a elemento. É o único que vê um kernel que cobre menos
// que o tile.
//
// `seq=512` de propósito: `tile_m` é 64 para `seq<=128` e 128 acima disso
// (`forward_gpu.cpp:2007`), então um teste com seq curto NÃO exercita o tile
// grande — foi exatamente onde o bug se escondeu.
//
// Uso: test_gpu_paridade <model_dir>
//
// BSL 1.1 | pay@winnex.ai

#include <cstdio>
#include <cmath>
#include <vector>
#include "winnex_nano/forward.hpp"
#include "winnex_nano/safetensors.hpp"
using namespace winnex_nano;
int main(int, char** argv){
    std::setvbuf(stdout,nullptr,_IONBF,0);
    auto cfg = load_config(std::string(argv[1]) + "/config.json");
    Safetensors st(std::string(argv[1]) + "/model.safetensors");
    std::vector<int> ids(512);
    for (int i=0;i<512;++i) ids[i] = 1000 + (i*37)%20000;

    // A CPU primeiro: é o oráculo. O mesmo checkpoint, o mesmo código de
    // álgebra, sem kernel OpenCL no caminho.
    ForwardEngine cpu(cfg, st);
    auto lc = cpu.prefill(ids, 0);

    ForwardEngine gpu(cfg, st);
    gpu.enable_gpu();
    auto lg = gpu.prefill(ids, 0);

    printf("CPU logits: %zu   GPU logits: %zu\n", lc.size(), lg.size());
    if (lc.size()!=lg.size()) { printf("TAMANHO DIFERE\n"); return 1; }
    double pior=0; size_t onde=0; int nz_cpu=0, nz_gpu=0;
    for (size_t i=0;i<lc.size();++i){
        double d=std::fabs((double)lc[i]-(double)lg[i]);
        if (d>pior){pior=d;onde=i;}
        if (lc[i]!=0.0f) ++nz_cpu;
        if (lg[i]!=0.0f) ++nz_gpu;
    }
    printf("max|d| = %.3e no indice %zu\n", pior, onde);
    printf("nao-zero: CPU=%d  GPU=%d\n", nz_cpu, nz_gpu);
    // TOLERÂNCIA: 1e-3 absoluto. O `test_forward` usa 5e-05 contra uma
    // referência f32 gravada; aqui a comparação é GPU (que acumula em f32 mas
    // lê pesos bf16) contra CPU (que converte tudo para f32 antes). A
    // diferença de arredondamento entre os dois caminhos é legítima e pequena;
    // um kernel que cobre METADE do tile dá 1e+02, três ordens acima.
    const bool ok = pior < 1e-3;
    printf("%s\n", ok ? "OK" : "DIVERGE");
    if (!ok) {
        printf("\nUm kernel que cobre menos que o tile aparece aqui como 1e+02.\n"
               "Verifique TMR x 16 >= tile_m (128 para seq>128).\n");
    }
    return ok ? 0 : 1;
}
