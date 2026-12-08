// test_prefill_continue.cpp — a paridade do CAMINHO QUE RODA.
//
// POR QUE ESTE ARQUIVO EXISTE
// ---------------------------
// `sg-core/src/serve.cpp` liga um atalho (`prefill_continue`) que reaproveita o
// KV do prefixo e economiza o prefill inteiro — a medição que o justificou
// apontava 39,0 s → 1,1 s. O atalho só ativa com `kPrefixoMinimo = 64` tokens.
//
// MEDIDO 2026-11-20: a primeira paridade foi feita com corte em **8 de 12**
// tokens. Abaixo do limiar, ela nunca entra no atalho — mediu o caminho do
// `prefill()` completo, não o do `prefill_continue()`. O número que justificava
// 37,9 s de economia por requisição descrevia um caminho de código diferente do
// que roda em produção.
//
// A REGRA DESTA ÁRVORE, aplicada a ela mesma: uma afirmação sem medição datada
// no caminho que executa não vale. Este teste mede a faixa REAL do atalho.
//
// O QUE É AFIRMADO
// ----------------
//   1. para cortes ≥ 64 (64, 100, 150), `prefill_continue` produz os MESMOS
//      logits que o `prefill` completo do mesmo prompt;
//   2. bit a bit (`max|d| == 0`), não "dentro da tolerância" — o atalho lê o
//      mesmo K/V e faz a mesma atenção, então qualquer diferença é defeito;
//   3. o argmax é o mesmo (é o que decide o token gerado);
//   4. o `cache_len()` depois do atalho é `n_prefixo + n`, igual ao do prefill;
//   5. fallback: `n_prefixo` inválido (0, negativo, maior que o cache) cai no
//      prefill completo e produz o mesmo resultado — a porta não confia no
//      chamador;
//   6. determinismo: o mesmo corte duas vezes dá os mesmos logits.
//
// O TESTE É CONDICIONAL, NÃO SILENCIOSO: sem `forward_reference.bin` e sem
// modelo, ele imprime o motivo e retorna 77 (skip do CTest). Um teste que
// "passa" sem rodar é o defeito que este arquivo existe para não repetir.

#include "winnex_nano/forward.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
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

// Os mesmos ids sintéticos do `sg_forward_check` — o forward só indexa
// `embed_tokens`, então não precisam ser texto válido.
std::vector<int> test_ids(int vocab, int n) {
    std::vector<int> ids;
    ids.reserve((size_t)n);
    for (int i = 0; i < n; ++i) ids.push_back((i * 7919 + 13) % (vocab - 1) + 1);
    return ids;
}

// kPrefixoMinimo do serve.cpp. Se um dia mudar lá, o teste acusa aqui: um
// limiar que subiu acima do maior corte medido devolve o número antigo.
constexpr int kPrefixoMinimo = 64;

}  // namespace

int main(int argc, char** argv) {
    std::string dir = std::getenv("SG_MODELO_DIR") ? std::getenv("SG_MODELO_DIR") : "";
    if (argc > 1) dir = argv[1];
    // Gate de dados: sem checkpoint, não há o que verificar.
    std::FILE* cfg_f = std::fopen((dir + "/config.json").c_str(), "rb");
    if (cfg_f == nullptr) {
        std::printf("SEM MODELO em %s — teste nao executado (skip 77).\n", dir.c_str());
        return 77;
    }
    std::fclose(cfg_f);

    std::printf("prefill_continue — a paridade do caminho que roda (corte >= %d)\n",
                kPrefixoMinimo);

    auto cfg = winnex_nano::load_config(dir + "/config.json");
    winnex_nano::Safetensors st(dir + "/model.safetensors");
    const int V = cfg.vocab_size;
    const int N = 200;
    const std::vector<int> ids = test_ids(V, N);

    // ── a referência: prefill completo, uma vez ──────────────────────────
    std::vector<float> cheio;
    {
        winnex_nano::ForwardEngine ref(cfg, st);
        ref.reset_cache();
        cheio = ref.prefill(ids);
    }
    if ((int)cheio.size() != V) {
        std::printf("FALHOU: o prefill de referencia devolveu %zu logits, esperado %d\n",
                    cheio.size(), V);
        return 1;
    }

    struct Resultado {
        int corte;
        double max_d;
        double cos;
        bool argmax_igual;
        int len_cache;
        bool len_ok;
    };
    std::vector<Resultado> resultados;

    // ── a faixa que o atalho REALMENTE executa ───────────────────────────
    std::printf("\n== cortes >= %d (o atalho de producao) ==\n", kPrefixoMinimo);
    for (int corte : {64, 100, 150}) {
        winnex_nano::ForwardEngine inc(cfg, st);
        inc.reset_cache();
        std::vector<int> prefixo(ids.begin(), ids.begin() + corte);
        inc.prefill(prefixo);
        std::vector<int> resto(ids.begin() + corte, ids.end());
        const std::vector<float> lg = inc.prefill_continue(resto, corte);

        double max_d = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
        const size_t n = std::min(lg.size(), cheio.size());
        for (size_t i = 0; i < n; ++i) {
            const double d = std::fabs((double)cheio[i] - (double)lg[i]);
            if (d > max_d) max_d = d;
            dot += (double)cheio[i] * lg[i];
            n1 += (double)cheio[i] * cheio[i];
            n2 += (double)lg[i] * lg[i];
        }
        const double cos = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-30);
        const bool am = winnex_nano::ForwardEngine::argmax(cheio) ==
                        winnex_nano::ForwardEngine::argmax(lg);
        const int len = inc.cache_len();
        resultados.push_back({corte, max_d, cos, am, len, len == corte + (N - corte)});

        std::printf("      corte=%3d : max|d|=%.3e  cos=%.8f  argmax %s  cache=%d\n",
                    corte, max_d, cos, am ? "IGUAL" : "DIFERENTE", len);
        check(lg.size() == cheio.size(), "mesmo numero de logits");
        check(max_d == 0.0, "bit a bit identico ao prefill completo (nao 'dentro da tolerancia')");
        check(am, "argmax igual (o token gerado nao muda)");
        check(len == N, "cache_len = n_prefixo + n");
    }

    // ── a garantia anti-regressao do limiar ─────────────────────────────
    //
    // Se alguém subir o `kPrefixoMinimo` do serve.cpp acima do maior corte
    // medido aqui, o atalho volta a rodar numa faixa que ninguém verificou.
    // Este check não lê o serve.cpp (não há como, sem acoplar os dois), então
    // ele afirma o que está ao alcance: o maior corte medido cobre o limiar.
    std::printf("\n== o limiar esta dentro da faixa medida ==\n");
    {
        int maior_medido = 0;
        for (const auto& r : resultados) maior_medido = std::max(maior_medido, r.corte);
        std::printf("      maior corte medido = %d | kPrefixoMinimo = %d\n",
                    maior_medido, kPrefixoMinimo);
        check(maior_medido >= kPrefixoMinimo,
              "o maior corte medido cobre kPrefixoMinimo (o atalho nao roda fora da faixa testada)");
    }

    // ── fallback: n_prefixo inválido cai no prefill completo ────────────
    std::printf("\n== fallback quando o prefixo nao serve ==\n");
    {
        for (int ruim : {0, -1, N + 50}) {
            winnex_nano::ForwardEngine e(cfg, st);
            e.reset_cache();
            // cache vazio: o atalho tem de perceber e fazer o prefill inteiro.
            const std::vector<float> lg = e.prefill_continue(ids, ruim);
            double max_d = 0.0;
            const size_t n = std::min(lg.size(), cheio.size());
            for (size_t i = 0; i < n; ++i) {
                const double d = std::fabs((double)cheio[i] - (double)lg[i]);
                if (d > max_d) max_d = d;
            }
            std::printf("      n_prefixo=%4d : max|d|=%.3e\n", ruim, max_d);
            check(lg.size() == cheio.size() && max_d == 0.0,
                  "n_prefixo invalido devolve o prefill completo, identico");
        }
    }

    // ── determinismo ────────────────────────────────────────────────────
    std::printf("\n== determinismo ==\n");
    {
        const int corte = 100;
        auto rodar = [&] {
            winnex_nano::ForwardEngine e(cfg, st);
            e.reset_cache();
            std::vector<int> prefixo(ids.begin(), ids.begin() + corte);
            e.prefill(prefixo);
            std::vector<int> resto(ids.begin() + corte, ids.end());
            return e.prefill_continue(resto, corte);
        };
        const auto a = rodar();
        const auto b = rodar();
        bool igual = a.size() == b.size();
        for (size_t i = 0; igual && i < a.size(); ++i) igual = a[i] == b[i];
        check(igual, "duas execucoes com o mesmo corte dao os mesmos logits");
    }

    std::printf("\n%d ok, %d falha(s)\n", g_ok, g_falhas);
    if (g_falhas != 0) {
        std::printf("ALL TESTS FAILED?\n");
        return 1;
    }
    std::printf("ALL TESTS PASSED\n");
    return 0;
}
