// O round-trip do formato próprio: safetensors -> .wnxf -> Pesos
// CONTROLE POSITIVO: um tensor F32 tem de voltar IDÊNTICO.
#include "winnex_nano/wnxf.hpp"
#include "winnex_nano/safetensors.hpp"
#include "winnex_nano/tensor_ops.hpp"
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    using namespace winnex_nano;
    if (argc < 3) {
        // 77 e' o skip do CTest, como no test_gguf e no test_weight_quant: sem
        // modelo o teste nao roda, e o relatorio diz isso em vez de contar um
        // "passou" que nao verificou nada.
        std::printf("[SKIP] sem argumentos — uso: %s <in.safetensors> <out.wnxf>\n", argv[0]);
        return 77;
    }

    Safetensors st(argv[1]);
    std::printf("origem: %zu tensores\n", st.count());

    std::map<std::string, std::vector<float>> dados;
    std::map<std::string, std::vector<int64_t>> formas;
    for (const auto& [nome, t] : st.tensors()) {
        if (nome == "__metadata__") continue;
        auto v = st.to_float(t);
        dados[nome] = std::move(v);
        formas[nome] = t.shape;
    }

    WnxfOpcoes op;
    std::string erro;
    const size_t n = escrever_wnxf(argv[2], dados, formas, op, &erro);
    if (n == 0) { std::printf("[FAIL] escritor: %s\n", erro.c_str()); return 1; }
    std::printf("escrito: %zu tensores\n", n);

    Wnxf w(argv[2]);
    std::printf("lido: %zu tensores, payload %.1f MB, corrompidos %zu, bits corrigidos %zu\n",
                w.count(), w.tamanho_payload()/1e6, w.tensores_corrompidos(), w.bits_corrigidos());

    // CONTROLE: compara cada tensor lido contra o original
    int falhas = 0, comparados = 0;
    for (const auto& [nome, orig] : dados) {
        if (!w.has(nome)) { std::printf("[FAIL] faltou %s\n", nome.c_str()); ++falhas; continue; }
        const auto volta = w.to_float_interface(w.pesos_de(nome));
        if (volta.size() != orig.size()) {
            std::printf("[FAIL] %s: %zu vs %zu valores\n", nome.c_str(), volta.size(), orig.size());
            ++falhas; continue;
        }
        double num=0, na=0, nb=0, dmax=0;
        for (size_t i=0;i<orig.size();++i) {
            num += (double)orig[i]*volta[i]; na += (double)orig[i]*orig[i]; nb += (double)volta[i]*volta[i];
            dmax = std::max(dmax, std::fabs((double)orig[i]-volta[i]));
        }
        const double cos = (na>0&&nb>0) ? num/(std::sqrt(na)*std::sqrt(nb)) : 1.0;
        ++comparados;        // F32 volta exato; BF16 tem 8 bits de mantissa; INT8 tem cos > 0.998
        const char* tipo = "?";
        if (cos < 0.997) { std::printf("[FAIL] %s cos=%.8f\n", nome.c_str(), cos); ++falhas; tipo="BAIXO"; }
        else if (dmax > 0.0) tipo="aprox";
        else tipo="exato";
        if (comparados <= 6 || cos < 0.999)
            std::printf("  %-44s cos=%.8f max|d|=%.3e %s\n", nome.c_str(), cos, dmax, tipo);
    }
    std::printf("\ncomparados: %d  falhas: %d\n", comparados, falhas);

    // ── O TESTE QUE FALTAVA: UMA LINHA, ELEMENTO A ELEMENTO (§123.28) ─────
    //
    // O cosseno acima compara o vetor ACHATADO, e um cosseno não vê ordem nem
    // sobreposição: ele aprovou um tensor reordenado (§123.20) e teria
    // aprovado um payload escrito por cima do heap — porque o `to_float` lê o
    // MESMO payload que o escritor corrompeu, e por isso os dois sempre
    // concordavam entre si.
    //
    // O que um FORMATO promete é outra coisa: que para a linha `o`, os valores
    // voltam na mesma posição. É isso que o `read_rows` faz e o
    // `to_float` não, e é onde a inferência usa `embed_tokens` e `lm_head`.
    //
    // A tolerância contra o safetensors é MEIO PASSO de quantização, não 1e-6:
    // exigir exatidão de um INT8 reprova o que o formato promete. O que separa
    // "quantizado" de "índice trocado" é a ordem de grandeza — 1e-4 contra
    // 1e-1 —, e é essa que o teste exige.
    int linhas_ok = 0, linhas_falhas = 0;
    for (const auto& [nome, orig] : dados) {
        const auto forma = w.pesos_de(nome);
        if (forma.shape.size() != 2) continue;
        const int L = (int)forma.shape[0], C = (int)forma.shape[1];
        double amax = 0;
        for (float v : orig) amax = std::max(amax, (double)std::fabs(v));
        const double passo = amax / 127.0;   // meio passo, com folga de 2x
        const auto full = w.to_float_interface(forma);
        for (int o : {0, 1, 7, L / 2, L - 1}) {
            if (o < 0 || o >= L) continue;
            const auto linha = w.read_rows_interface(forma, o, 1);
            if ((int)linha.size() != C) {
                std::printf("[FAIL] %s linha %d: %zu valores, esperado %d\n",
                            nome.c_str(), o, linha.size(), C);
                ++linhas_falhas; continue;
            }
            double d_tf = 0, d_st = 0;
            for (int k = 0; k < C; ++k) {
                d_tf = std::max(d_tf, std::fabs((double)linha[k] - (double)full[(size_t)o * C + k]));
                d_st = std::max(d_st, std::fabs((double)linha[k] - (double)orig[(size_t)o * C + k]));
            }
            if (d_tf > 1e-6 || d_st > passo) {
                ++linhas_falhas;
                std::printf("[FAIL] %-44s linha %-6d vs to_float=%.2e vs safetensors=%.2e (passo %.2e)\n",
                            nome.c_str(), o, d_tf, d_st, passo);
            } else {
                ++linhas_ok;
            }
        }
    }
    std::printf("linhas (elemento a elemento): %d ok, %d falhas\n", linhas_ok, linhas_falhas);
    falhas += linhas_falhas;

    // ── O ATALHO INT8 (§199): a transposição, elemento a elemento ────────
    //
    // O motor passou a consumir o payload INT8 DIRETO (`int8_transposto`), sem
    // passar por f32. Isso põe uma segunda implementação da mesma leitura ao
    // lado da primeira — e a árvore já registrou o que acontece quando duas
    // descrições do mesmo layout divergem (§123.27, sete versões erradas).
    //
    // A verificação é a única que fecha as duas pontas: o produto INT8 tem de
    // bater com o `to_float` do MESMO tensor, elemento a elemento. Se a
    // transposição inverter, o resultado aqui é ruído, e no motor seria ruído
    // também — só que aparecendo como "o modelo responde pior".
    int q8_ok = 0, q8_falhas = 0;
    for (const auto& [nome, orig] : dados) {
        const auto emp = w.int8_emprestado(nome);
        if (!emp) continue;                      // bf16/f32: não é o alvo
        const auto forma = w.pesos_de(nome);
        const int L = (int)forma.shape[0], C = (int)forma.shape[1];
        const auto q = w.int8_transposto(nome);
        if ((int)q.size() != L * C) {
            std::printf("[FAIL] q8 %s: %zu bytes, esperado %d\n",
                        nome.c_str(), q.size(), L * C);
            ++q8_falhas; continue;
        }
        const auto ref = w.to_float_interface(forma);
        double pior = 0;
        for (int o = 0; o < L; o += std::max(1, L / 17)) {
            const float s = emp.escalas[o];
            for (int k = 0; k < C; k += std::max(1, C / 23)) {
                const double a = s * (double)q[(size_t)o * C + (size_t)k];
                const double b = (double)ref[(size_t)o * C + (size_t)k];
                pior = std::max(pior, std::fabs(a - b));
            }
        }
        if (pior > 1e-4) {   // mesma ordem de grandeza do teste de linha
            ++q8_falhas;
            std::printf("[FAIL] q8 %-44s pior=%.2e (transposicao errada?)\n",
                        nome.c_str(), pior);
        } else {
            ++q8_ok;
        }
    }
    std::printf("int8 direto: %d ok, %d falhas\n", q8_ok, q8_falhas);
    falhas += q8_falhas;

    return falhas == 0 ? 0 : 1;
}
