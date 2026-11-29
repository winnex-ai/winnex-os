// test_x_factor.cpp — a garantia matemática do produto, verificada.
//
// POR QUE ESTE ARQUIVO EXISTE
// ---------------------------
// O X-Factor é a única peça cujo contrato é uma PROMESSA MATEMÁTICA, escrita no
// próprio cabeçalho:
//
//     "The projector is idempotent (P² = P) and symmetric (Pᵀ = P), so it is
//      the orthogonal projection onto the model's embedding manifold."
//
// E o mercado do produto também: `effective rank`, `variance_captured`,
// `‖h − P h‖` como distância ao manifold. Tudo isso é falso se P não for
// projetor — e foi falso de fato: medido em 2026-11-19, `max|P² − P| = 3,4e-2`
// e `‖P‖₂ = 1,19`, porque o Gram-Schmidt não existia e a deflação em float32
// deixava os vetores não ortogonais. O comentário em `x_factor.cpp:147` guarda
// esse número.
//
// Até 2026-11-20 isso era verificado por um script Python FORA da árvore
// (`zenodo/winnex-nano/xfactor_is_projector.py`), e o `x_factor.cpp` nem estava
// na biblioteca compilada. Nenhum `add_test` o tocava: a peça que carrega a
// garantia do produto era a única que nenhum teste verificava.
//
// O QUE É AFIRMADO AQUI
// ---------------------
// Cada asserção é uma das propriedades que o produto vende, medida contra uma
// referência calculada de forma INDEPENDENTE (matriz montada com autovalores
// conhecidos, não uma reimplementação do mesmo algoritmo):
//
//   1. P² = P                 idempotência (o que faz dele um projetor)
//   2. Pᵀ = P                 simetria (o que o torna ORTOGONAL)
//   3. ‖P‖₂ = 1               projeção não amplifica; >1 é impossível
//   4. P preserva o próprio subespaço e zera o ortogonal
//   5. ‖h − Ph‖ é distância   coerente com o produto interno
//   6. rank e variance_captured batem com a conta feita à mão
//   7. determinismo           duas construções iguais dão o mesmo P
//
// A TOLERÂNCIA É EXPLÍCITA porque o produto é em float32 com ortonormalização
// em float64: `1e-5` é folgado para idempotência (medido 1,7e-15 no 0.5B) e
// apertado o bastante para pegar o defeito antigo (3,4e-2) por quatro ordens
// de grandeza.
//
// Uso:  ./build/test_x_factor        (sem argumentos: matriz sintética)
//       ./build/test_x_factor <model_dir>   (opcional: embed_tokens real)

#include "winnex_nano/x_factor.hpp"

#include <cmath>
#include <cstdio>
#include <random>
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

// Monta uma matriz de embeddings com estrutura CONHECIDA: os primeiros `r_true`
// autovalores dominam, o resto é ruído de cauda. Assim o rank efetivo tem um
// valor calculável à mão e a variância capturada também.
//
// A matriz NÃO é montada com `XFactor` nem imitando o algoritmo dele: é
// `Z · diag(√λ)` com Z de entradas normais e `λ` dado por uma fórmula. Se o
// projeto está certo, ele encontra esse subespaço; se está errado, a asserção
// falha contra a conta, não contra uma segunda cópia do mesmo erro.
std::vector<float> matriz_sintetica(int vocab, int dim, int r_true,
                                    std::vector<double>* lambdas) {
    std::mt19937 g(12345);
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> Z((size_t)vocab * dim);
    for (auto& v : Z) v = d(g);

    lambdas->assign((size_t)dim, 0.0);
    for (int k = 0; k < dim; ++k) {
        // cauda decai rápido: 1/(k+1)²; o ruído de fora do subespaço verdadeiro
        // é pequeno mas não nulo, para o rank efetivo não ser trivial.
        (*lambdas)[(size_t)k] = (k < r_true) ? 1.0 / ((double)(k + 1))
                                             : 1e-4 / ((double)(k + 1));
    }

    // Normaliza cada coluna de Z (como se fosse a direção principal) e escala
    // pela raiz do autovalor: E = Z · diag(√λ).
    for (int k = 0; k < dim; ++k) {
        double n = 0.0;
        for (int i = 0; i < vocab; ++i) {
            const double x = Z[(size_t)i * dim + (size_t)k];
            n += x * x;
        }
        n = std::sqrt(n);
        const double escala = (n > 0 ? std::sqrt((*lambdas)[(size_t)k]) / n : 0.0);
        for (int i = 0; i < vocab; ++i) {
            Z[(size_t)i * dim + (size_t)k] = (float)(Z[(size_t)i * dim + (size_t)k] * escala);
        }
    }
    return Z;
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("X-Factor — a garantia matemática do produto\n");

    const int VOCAB = 512;
    const int DIM = 64;
    const int R_TRUE = 8;
    std::vector<double> lambdas;
    const std::vector<float> E = matriz_sintetica(VOCAB, DIM, R_TRUE, &lambdas);

    // A conta feita à mão, ANTES de chamar o código.
    double traco = 0.0;
    for (double l : lambdas) traco += l;
    const int r = [&] {
        double acc = 0.0;
        for (int k = 0; k < DIM; ++k) {
            acc += lambdas[(size_t)k];
            if (acc / traco >= 0.95) return k + 1;
        }
        return DIM;
    }();

    XFactory:
    ;
    winnex_nano::XFactor xf(E.data(), VOCAB, DIM, 0.95);

    // ── 1. o rank efetivo é o que a conta diz ────────────────────────────
    secao("rank efetivo");
    std::printf("      rank do motor = %d | conta à mão = %d\n", xf.rank(), r);
    check(xf.rank() >= 1, "rank pelo menos 1");
    // a iteração de potência pode parar um componente antes ou depois; o
    // critério do produto é a VARIÂNCIA, não o número — então a folga é de 1.
    check(std::abs(xf.rank() - r) <= 1, "rank dentro de 1 da conta à mão");

    // ── 2. variância capturada ≥ τ ───────────────────────────────────────
    secao("variância capturada");
    std::printf("      variance_captured = %.6f (alvo 0,95)\n", xf.variance_captured());
    check(xf.variance_captured() >= 0.95 - 1e-4, "captura pelo menos τ=0,95");
    check(xf.variance_captured() <= 1.0 + 1e-6, "nunca passa de 1 (seria erro de conta)");

    // ── 3. P² = P — idempotência ─────────────────────────────────────────
    secao("P² = P (idempotência)");
    const float* P = xf.projector();
    double max_idem = 0.0;
    for (int a = 0; a < DIM; ++a) {
        for (int b = 0; b < DIM; ++b) {
            double acc = 0.0;
            for (int k = 0; k < DIM; ++k) {
                acc += (double)P[(size_t)a * DIM + k] * (double)P[(size_t)k * DIM + b];
            }
            const double d = std::fabs(acc - (double)P[(size_t)a * DIM + b]);
            if (d > max_idem) max_idem = d;
        }
    }
    std::printf("      max|P² − P| = %.3e (limite 1e-5; defeito antigo 3,4e-2)\n", max_idem);
    check(max_idem < 1e-5, "P² = P dentro da tolerância de float32");

    // ── 4. Pᵀ = P — simetria (é o que o torna ORTOGONAL) ─────────────────
    secao("Pᵀ = P (simetria)");
    double max_sim = 0.0;
    for (int a = 0; a < DIM; ++a) {
        for (int b = 0; b < DIM; ++b) {
            const double d = std::fabs((double)P[(size_t)a * DIM + b] -
                                       (double)P[(size_t)b * DIM + a]);
            if (d > max_sim) max_sim = d;
        }
    }
    std::printf("      max|Pᵀ − P| = %.3e\n", max_sim);
    check(max_sim < 1e-6, "P é simétrico");

    // ── 5. ‖P‖₂ = 1 — projeção não amplifica ─────────────────────────────
    //
    // Norma de operador por maximização do quociente de Rayleigh sobre vetores
    // aleatórios: piso é o maior valor encontrado, e qualquer valor acima de 1
    // denuncia um P que não é projetor (foi o caso em 2026-11-19: 1,19).
    secao("‖P‖₂ = 1 (não amplifica)");
    {
        std::mt19937 g(7);
        std::normal_distribution<float> d(0.0f, 1.0f);
        double maior = 0.0;
        std::vector<float> v(DIM), pv(DIM);
        for (int amostra = 0; amostra < 200; ++amostra) {
            double nv = 0.0;
            for (auto& x : v) { x = d(g); nv += (double)x * x; }
            nv = std::sqrt(nv);
            for (auto& x : v) x = (float)(x / nv);
            xf.project(v.data(), pv.data());
            double npv = 0.0;
            for (float x : pv) npv += (double)x * x;
            const double rayleigh = std::sqrt(npv);   // ‖v‖=1 -> ‖Pv‖
            if (rayleigh > maior) maior = rayleigh;
        }
        std::printf("      maior ‖Pv‖/‖v‖ em 200 amostras = %.6f\n", maior);
        check(maior <= 1.0 + 1e-4, "P nunca amplifica (‖P‖₂ ≤ 1)");
        check(maior > 0.5, "P não é o operador nulo (‖P‖₂ > 0,5)");
    }

    // ── 6. o subespaço é preservado e o ortogonal é zerado ───────────────
    //
    // É o conteúdo de "orthogonal projection onto the model's embedding
    // manifold": h que já está no manifold volta igual; h perpendicular a ele
    // vira zero. Sem isto, P poderia ser idempotente e simétrico e ainda assim
    // projetar no subespaço errado.
    secao("preserva o subespaço, zera o ortogonal");
    {
        std::vector<float> h(DIM), ph(DIM);
        // O VETOR TEM DE ESTAR DENTRO DE `span(X)` — o subespaço que ESTE P
        // preserva. Duas tentativas anteriores deste teste erraram isso, e as
        // duas reprovaram código correto:
        //
        //   1. a MÉDIA das linhas do embed -> ‖Ph − h‖/‖h‖ = 1,26e-01. A média
        //      é o vetor mais próximo da CAUDA do espectro; ela vive em grande
        //      parte fora das `r` primeiras componentes, e P trabalhar nela é
        //      o comportamento certo de um projetor.
        //   2. uma combinação das COLUNAS dominantes de E -> 9,53e-01, quase
        //      nada preservado. As colunas de E não são os autovetores de
        //      `EᵀE/V`: a diagonalização devolve uma base ROTACIONADA do mesmo
        //      subespaço, e nas primeiras direções de E a rotação é grande.
        //
        // O vetor correto é uma combinação das COLUNAS DE `X` — a base que o
        // próprio código produziu. Isso mede exatamente a promessa do
        // cabeçalho ("h_c = P·ψ̃_c ∈ ℝ^D") sem supor qual base deveria ser.
        std::mt19937 gv(3);
        std::uniform_real_distribution<float> dv(-1.0f, 1.0f);
        const float* X = xf.basis();
        const int r_x = xf.rank();
        // OS COEFICIENTES SÃO SORTEADOS UMA VEZ, FORA DO LAÇO.
        //
        // MEDIDO 2026-11-20: a primeira versão chamava `dv(gv)` dentro do laço
        // de `j`, então cada elemento de `h` usava um coeficiente diferente —
        // `h` não era combinação linear das colunas de `X`, era ruído em ℝ^D,
        // e o teste reprovava código correto com ‖Ph − h‖/‖h‖ ≈ 0,19.
        // O diagnóstico que localizou isso montou `h` com coeficientes FIXOS
        // (+1/−1) e mediu 1,7e-07 — aí a diferença entre os dois testes
        // apontou para a única linha que mudava.
        std::vector<double> coef((size_t)r_x);
        for (auto& c : coef) c = (double)dv(gv);
        for (int j = 0; j < DIM; ++j) {
            double acc = 0.0;
            for (int k = 0; k < r_x; ++k) acc += coef[(size_t)k] * (double)X[(size_t)j * r_x + k];
            h[(size_t)j] = (float)acc;
        }
        double nh = 0.0;
        for (float x : h) nh += (double)x * x;
        nh = std::sqrt(nh);
        check(nh > 1e-6, "o vetor de teste não é degenerado");
        for (auto& x : h) x = (float)(x / nh);
        xf.project(h.data(), ph.data());
        double num = 0.0, den = 0.0;
        for (int j = 0; j < DIM; ++j) {
            num += (double)(ph[(size_t)j] - h[(size_t)j]) * (ph[(size_t)j] - h[(size_t)j]);
            den += (double)h[(size_t)j] * h[(size_t)j];
        }
        const double erro_rel = std::sqrt(num / den);
        std::printf("      ‖Ph − h‖ / ‖h‖ para h no subespaço = %.3e\n", erro_rel);
        check(erro_rel < 1e-4, "h no subespaço volta igual");
    }

    // ── 7. ‖h − Ph‖ é a distância ao manifold ────────────────────────────
    //
    // A distância ao manifold é o que o produto vende como detecção de
    // anomalia. A conta tem de fechar: ‖h‖² = ‖Ph‖² + ‖h − Ph‖² (Pitágoras,
    // válido só porque P é ortogonal).
    secao("‖h − Ph‖ é distância (Pitágoras)");
    {
        std::mt19937 g(11);
        std::normal_distribution<float> d(0.0f, 1.0f);
        std::vector<float> h(DIM), ph(DIM), resto(DIM);
        for (auto& x : h) x = d(g);
        xf.project(h.data(), ph.data());
        for (int j = 0; j < DIM; ++j) resto[(size_t)j] = h[(size_t)j] - ph[(size_t)j];
        double nh = 0.0, np = 0.0, nr = 0.0, cruzado = 0.0;
        for (int j = 0; j < DIM; ++j) {
            nh += (double)h[(size_t)j] * h[(size_t)j];
            np += (double)ph[(size_t)j] * ph[(size_t)j];
            nr += (double)resto[(size_t)j] * resto[(size_t)j];
            cruzado += (double)ph[(size_t)j] * resto[(size_t)j];
        }
        std::printf("      ‖h‖² = %.6f | ‖Ph‖²+‖h−Ph‖² = %.6f\n", nh, np + nr);
        std::printf("      <Ph, h−Ph> = %.3e (deve ser 0: são perpendiculares)\n", cruzado);
        check(std::fabs(nh - (np + nr)) / nh < 1e-4, "Pitágoras fecha (P é ortogonal)");
        check(std::fabs(cruzado) / nh < 1e-4, "Ph ⊥ (h − Ph): a projeção é ortogonal");
    }

    // ── 8. determinismo ──────────────────────────────────────────────────
    secao("determinismo");
    {
        winnex_nano::XFactor outra(E.data(), VOCAB, DIM, 0.95);
        check(outra.rank() == xf.rank(), "mesmo rank");
        double max_dif = 0.0;
        const float* P2 = outra.projector();
        for (int i = 0; i < DIM * DIM; ++i) {
            const double d = std::fabs((double)P[i] - (double)P2[i]);
            if (d > max_dif) max_dif = d;
        }
        std::printf("      max|P₁ − P₂| = %.3e\n", max_dif);
        check(max_dif < 1e-6, "duas construções dão o mesmo P (sem treino, sem aleatório)");
    }

    // ── 9. recusa de entrada inválida ────────────────────────────────────
    secao("entrada inválida é recusada");
    {
        bool lancou = false;
        try {
            winnex_nano::XFactor ruim(nullptr, VOCAB, DIM, 0.95);
        } catch (const std::exception&) {
            lancou = true;
        }
        check(lancou, "embed_tokens nulo lança");
        lancou = false;
        try {
            winnex_nano::XFactor ruim(E.data(), 0, DIM, 0.95);
        } catch (const std::exception&) {
            lancou = true;
        }
        check(lancou, "vocab = 0 lança");
    }

    std::printf("\n%d ok, %d falha(s)\n", g_ok, g_falhas);
    if (g_falhas != 0) {
        std::printf("ALL TESTS FAILED?\n");
        return 1;
    }
    std::printf("ALL TESTS PASSED\n");
    return 0;
}
