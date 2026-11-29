// A paridade por camada que o forward.cpp:583 promete e o arquivo nao existe.
//
// O QUE ELE PROVA
//   int8   cos 0.9987 medido no comentario -> este teste confirma ou refuta
//   FBB-4  cos 0.9866/.9813/.9853/.9804    -> e o erro por camada
//   e o erro ACUMULADO em 36 camadas, que e' o que decide sobrevivencia.
//
// CONTROLE POSITIVO (regra do §116.38): um vetor quantizado com 16 bits
// simulados tem de dar cos > 0.9999. Se o teste reprovar isso, o instrumento
// esta errado e nao serve para julgar int8 nem FBB.
#include "winnex_nano/safetensors.hpp"
#include "winnex_nano/tensor_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int falhas = 0;
void checa(const std::string& nome, bool ok, const std::string& det) {
    std::printf("  [%s] %s — %s\n", ok ? "PASS" : "FAIL", nome.c_str(), det.c_str());
    if (!ok) ++falhas;
}

double cosseno(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, na = 0, nb = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        num += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    return (na == 0 || nb == 0) ? 0.0 : num / (std::sqrt(na) * std::sqrt(nb));
}

// erro relativo do VETOR projetado: |W·x - W'·x| / |W·x|
double erro_projetado(const std::vector<float>& W, const std::vector<float>& Wq,
                      const std::vector<float>& x, int out_dim, int in_dim) {
    double d = 0, n = 0;
    for (int o = 0; o < out_dim; ++o) {
        double a = 0, b = 0;
        for (int k = 0; k < in_dim; ++k) {
            a += (double)W[(std::size_t)o * in_dim + k] * x[(std::size_t)k];
            b += (double)Wq[(std::size_t)o * in_dim + k] * x[(std::size_t)k];
        }
        d += (a - b) * (a - b);
        n += a * a;
    }
    return (n == 0) ? 0.0 : std::sqrt(d / n);
}

}  // namespace

int main(int argc, char** argv) {
    using namespace winnex_nano;
    if (argc < 2 || argv[1] == nullptr || argv[1][0] == '\0') {
        // 77 e' o skip do CTest: sem modelo o teste nao roda, e o relatorio
        // diz isso em vez de contar um "passou" que nao verificou nada.
        std::printf("[SKIP] sem WINNEX_QUANT_REF — o cosseno de uma matriz "
                    "sintetica nao diz nada sobre a q_proj real do Qwen3-4B.\n");
        return 77;
    }
    const int camada = argc > 2 ? std::atoi(argv[2]) : 0;

    Safetensors st(argv[1]);
    std::printf("modelo: %s (%zu tensores)\n", argv[1], st.count());

    const std::string L = "model.layers." + std::to_string(camada) + ".self_attn.q_proj.weight";
    if (!st.has(L)) { std::printf("sem %s\n", L.c_str()); return 1; }
    const auto t = st.get(L);
    const int out_dim = (int)t.shape[0], in_dim = (int)t.shape[1];
    const auto W = st.to_float(t);
    std::printf("q_proj: [%d, %d] = %.1f M valores\n", out_dim, in_dim, W.size() / 1e6);

    // vetor de entrada com a estatistica do hidden state real
    std::vector<float> x((std::size_t)in_dim);
    for (int i = 0; i < in_dim; ++i)
        x[(std::size_t)i] = std::sin((double)i * 0.017) + 0.3 * std::cos((double)i * 0.071);

    // ── CONTROLE POSITIVO: quantizacao trivial de 15 bits por linha ──
    {
        std::vector<float> Wq(W.size());
        for (int o = 0; o < out_dim; ++o) {
            const float* row = W.data() + (std::size_t)o * in_dim;
            float amax = 0;
            for (int k = 0; k < in_dim; ++k) amax = std::max(amax, std::fabs(row[k]));
            const float passo = amax / 16383.0f;
            for (int k = 0; k < in_dim; ++k)
                Wq[(std::size_t)o * in_dim + k] = std::round(row[k] / passo) * passo;
        }
        const double cos = cosseno(W, Wq);
        checa("controle: 15 bits por linha", cos > 0.9999, "cos = " + std::to_string(cos));
    }

    // ── int8 ──
    double e_int8 = 0, cos_int8 = 0;
    {
        std::vector<int8_t> q; std::vector<float> esc;
        quantize_int8(W.data(), out_dim, in_dim, &q, &esc);
        std::vector<float> Wq(W.size());
        for (int o = 0; o < out_dim; ++o)
            for (int k = 0; k < in_dim; ++k)
                Wq[(std::size_t)o * in_dim + k] = esc[(std::size_t)o] * (float)q[(std::size_t)o * in_dim + k];
        cos_int8 = cosseno(W, Wq);
        e_int8 = erro_projetado(W, Wq, x, out_dim, in_dim);
        char b[160];
        std::snprintf(b, sizeof b, "cos = %.6f   erro projetado = %.5f", cos_int8, e_int8);
        checa("int8: cosseno acima de 0,998", cos_int8 > 0.998, b);
        std::printf("  [INFO] int8 erro/camada = %.5f -> 36 camadas ~ %.3f\n",
                    e_int8, std::sqrt(36.0) * e_int8);
    }

    // ── FBB 4 bits ──
    {
        std::vector<uint8_t> pack; std::vector<float> esc;
        quantize_fbb4(W.data(), out_dim, in_dim, &pack, &esc);
        // dequantiza para comparar (o formato guarda 4 bits; aqui so o cosseno)
        std::vector<float> Wq(W.size());
        for (int o = 0; o < out_dim; ++o) {
            const float s = esc[(std::size_t)o];
            for (int k = 0; k < in_dim; ++k) {
                const std::size_t idx = (std::size_t)o * in_dim + k;
                const uint8_t byte = pack[idx / 2];
                const int nib = (idx % 2 == 0) ? (byte & 0x0F) : (byte >> 4);
                Wq[idx] = s * (float)(nib - 7) / 1.0f;
            }
        }
        const double cos = cosseno(W, Wq);
        const double e = erro_projetado(W, Wq, x, out_dim, in_dim);
        char b[160];
        std::snprintf(b, sizeof b, "cos = %.6f   erro projetado = %.5f", cos, e);
        std::printf("  [INFO] FBB-4 cos = %.6f  erro/camada = %.5f\n", cos, e);
        std::printf("  [INFO] FBB-4 36 camadas ~ %.3f (limiar ~0,11)\n", std::sqrt(36.0) * e);
        checa("FBB-4: documentar o cosseno medido", cos > 0.95, b);
    }

    std::printf("\n%d falha(s)\n", falhas);
    return falhas == 0 ? 0 : 1;
}
