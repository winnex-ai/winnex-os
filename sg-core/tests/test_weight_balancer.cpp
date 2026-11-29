// test_weight_balancer.cpp — a segunda garantia matemática do produto.
//
// O contrato, escrito no cabeçalho:
//
//     W' = Σᵢ αᵢ · R(qᵢ) · Wᵢ        com Σᵢ αᵢ = 1, 0 ≤ αᵢ ≤ 1
//
// E a razão declarada da rotação: "a 'control knob' que deixa o operador
// alinhar a fase das matrizes antes de misturar, evitando a interferência
// destrutiva da interpolação linear de modelos treinados independentemente."
//
// O QUE ESTE ARQUIVO AFIRMA, e por quê
// ------------------------------------
// 1. Σα = 1 com pesos iguais devolve a MÉDIA — a conta trivial do contrato.
// 2. R(q) com θ=0 é a IDENTIDADE — a condição que o próprio cabeçalho declara
//    ("If theta==0 for all, this reduces to the plain weighted sum").
// 3. R(q) é uma ROTAÇÃO: preserva a norma. Se perdesse norma, o "blend" estaria
//    apagando sinal e ninguém veria — os pesos continuariam plausíveis.
// 4. Nomes de tensor fora da interseção não desaparecem: vêm do primeiro
//    modelo que os tem. Perder um tensor em silêncio quebra o forward depois.
// 5. Determinismo.
//
// A referência é aritmética de mão sobre vetores conhecidos, não uma segunda
// cópia do algoritmo.

#include "winnex_nano/weight_balancer.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_falhas = 0;
int g_ok = 0;

void check(bool cond, const char* what) {
    if (cond) {
        ++g_ok;
        std::printf("  ok    %s\n", what);
    } else {
        ++g_falhas;
        std::printf("  FALHA %s\n", what);
    }
}

void secao(const char* nome) { std::printf("\n== %s ==\n", nome); }

const std::vector<float>& val(const winnex_nano::WeightMap& m, const char* nome) {
    static const std::vector<float> vazio;
    const auto it = m.find(nome);
    return it == m.end() ? vazio : it->second;
}

double norma(const std::vector<float>& v) {
    double s = 0.0;
    for (float x : v) s += (double)x * x;
    return std::sqrt(s);
}

}  // namespace

int main() {
    std::printf("WeightBalancer — a segunda garantia matemática do produto\n");

    winnex_nano::WeightBalancer wb;

    // Dois "modelos" com um tensor conhecido: [1,1,1,1] e [3,3,3,3].
    winnex_nano::WeightMap A, B;
    A["t"] = {1.0f, 1.0f, 1.0f, 1.0f};
    B["t"] = {3.0f, 3.0f, 3.0f, 3.0f};

    // ── 1. Σα = 1 devolve a média ponderada ──────────────────────────────
    secao("Σα = 1 devolve a média ponderada");
    {
        winnex_nano::BlendWeight wa;
        wa.alpha = 0.5;
        winnex_nano::BlendWeight wbb;
        wbb.alpha = 0.5;
        const auto out = wb.blend({A, B}, {wa, wbb});
        const auto& t = val(out, "t");
        std::printf("      blend([1…],[3…], α=0,5/0,5) = %.4f em %zu posições\n",
                    t.empty() ? 0.0f : t[0], t.size());
        bool todos2 = t.size() == 4;
        for (float x : t) todos2 = todos2 && std::fabs(x - 2.0f) < 1e-6f;
        check(todos2, "cada posição vale 2,0 (a média)");
    }

    // ── 2. pesos desiguais respeitam α ───────────────────────────────────
    secao("pesos desiguais respeitam α");
    {
        winnex_nano::BlendWeight wa;
        wa.alpha = 0.25;
        winnex_nano::BlendWeight wbb;
        wbb.alpha = 0.75;
        const auto out = wb.blend({A, B}, {wa, wbb});
        const auto& t = val(out, "t");
        // 0,25·1 + 0,75·3 = 2,5
        const float esperado = 0.25f * 1.0f + 0.75f * 3.0f;
        bool ok = t.size() == 4;
        for (float x : t) ok = ok && std::fabs(x - esperado) < 1e-6f;
        std::printf("      esperado %.4f, obtido %.4f\n", esperado,
                    t.empty() ? 0.0f : t[0]);
        check(ok, "α=0,25/0,75 dá a combinação certa");
    }

    // ── 3. θ = 0 é a identidade ──────────────────────────────────────────
    secao("θ = 0 é a identidade (o próprio contrato declara)");
    {
        winnex_nano::BlendWeight wa;
        wa.alpha = 0.5;
        winnex_nano::BlendWeight wbb;
        wbb.alpha = 0.5;
        const auto out = wb.blend_with_rotation({A, B}, {wa, wbb});
        const auto& t = val(out, "t");
        bool ok = t.size() == 4;
        for (float x : t) ok = ok && std::fabs(x - 2.0f) < 1e-5f;
        check(ok, "blend_with_rotation com θ=0 reduz à soma ponderada");
    }

    // ── 4. a rotação preserva a norma ────────────────────────────────────
    //
    // Quaternion unitário aplicado a grupos de 4 é uma rotação em ℝ⁴: rotação
    // não muda comprimento. Se mudasse, o blend estaria apagando sinal — e o
    // operador veria pesos plausíveis sem saber que a norma caiu.
    secao("a rotação preserva a norma");
    {
        winnex_nano::WeightMap C;
        C["t"] = {0.5f, -0.25f, 0.75f, -1.0f, 1.25f, 0.5f, -0.5f, 0.25f};
        winnex_nano::BlendWeight wc;
        wc.alpha = 1.0;
        wc.theta = 1.0;    // rotação não trivial
        wc.omega = 0.5;
        wc.phi = 0.3;
        const auto out = wb.blend_with_rotation({C}, {wc});
        const auto& t = val(out, "t");
        const double antes = norma(val(C, "t"));
        const double depois = norma(t);
        std::printf("      ‖W‖ antes = %.6f | depois = %.6f | razão = %.9f\n",
                    antes, depois, antes > 0 ? depois / antes : 0.0);
        check(t.size() == 8, "o tensor mantém o tamanho");
        check(antes > 0 && std::fabs(depois / antes - 1.0) < 1e-4,
              "a norma é preservada (é rotação, não decaimento)");
    }

    // ── 5. tensor fora da interseção não desaparece ──────────────────────
    secao("tensor fora da interseção não desaparece");
    {
        winnex_nano::WeightMap D = A, E = A;
        D["so_no_D"] = {7.0f, 7.0f, 7.0f, 7.0f};
        winnex_nano::BlendWeight wa;
        wa.alpha = 0.5;
        winnex_nano::BlendWeight wbb;
        wbb.alpha = 0.5;
        const auto out = wb.blend({D, E}, {wa, wbb});
        const auto& so = val(out, "so_no_D");
        check(so.size() == 4, "o tensor que existe só num modelo é preservado");
        check(!so.empty() && std::fabs(so[0] - 7.0f) < 1e-6f,
              "e vem do modelo que o tem (não vira zero)");
    }

    // ── 6. determinismo ──────────────────────────────────────────────────
    secao("determinismo");
    {
        winnex_nano::BlendWeight wa;
        wa.alpha = 0.3;
        wa.theta = 0.7;
        winnex_nano::BlendWeight wbb;
        wbb.alpha = 0.7;
        wbb.theta = 0.2;
        const auto a = wb.blend_with_rotation({A, B}, {wa, wbb});
        const auto b = wb.blend_with_rotation({A, B}, {wa, wbb});
        double maxd = 0.0;
        const auto& ta = val(a, "t");
        const auto& tb = val(b, "t");
        for (size_t i = 0; i < ta.size() && i < tb.size(); ++i) {
            const double d = std::fabs((double)ta[i] - (double)tb[i]);
            if (d > maxd) maxd = d;
        }
        std::printf("      max|blend₁ − blend₂| = %.3e\n", maxd);
        check(ta.size() == tb.size() && maxd < 1e-9, "mesma entrada, mesmo blend");
    }

    std::printf("\n%d ok, %d falha(s)\n", g_ok, g_falhas);
    if (g_falhas != 0) {
        std::printf("ALL TESTS FAILED?\n");
        return 1;
    }
    std::printf("ALL TESTS PASSED\n");
    return 0;
}
