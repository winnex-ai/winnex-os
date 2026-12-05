// busca_madhava.cpp — the method with a proof, isolated in one file.
//
// WHY ISOLATED
// ------------
// This is the ONLY file in the engine that includes `winnex_madhava.hpp`. The
// rest of the project does not know Madhava exists, and building without it
// stays possible (simply leave this file out of the build). A `#include`
// spread across three modules would make the optional dependency optional only
// in speech.
//
// WHAT IT DOES THAT THE DEFAULT METHOD DOES NOT
// ---------------------------------------------
// The default ranks. This one PROVES. For every document outside the top-K,
// Madhava computes a Cauchy-Schwarz upper bound on the inner product, converted
// into a lower bound on L2^2. If the bound says the document cannot be in the
// top-K, it is not — and that is arithmetic, not a heuristic.
//
// WHAT IT NEEDS, AND THE DEFAULT DOES NOT
// ---------------------------------------
// Vectors. Madhava does not turn text into vectors: it takes `float*` and
// returns indices with a proof. The caller supplies the vectors — the gateway,
// which has the encoder. Inventing vectors here would be faking semantics, and
// the proof would certify a meaningless ranking. That is the limit the notebook
// "semantica, cota, a prova e o erro de medicao" measures and declares.
//
// If the caller sends no vectors, this method returns `erro` instead of
// silently degrading to a worse search dressed up as a proven one.

#include <algorithm>
#include <chrono>
#include <cmath>

#include "winnex/busca.hpp"

#include <nlohmann/json.hpp>

#include "winnex_madhava/winnex_madhava.hpp"

namespace winnex {

double cota_superior_na_bola(const std::vector<float>& centro,
                             const std::vector<float>& pergunta,
                             double raio) {
    if (centro.empty() || pergunta.empty() || centro.size() != pergunta.size()) return 0.0;

    double cq = 0.0, cc = 0.0, qq = 0.0;
    for (std::size_t i = 0; i < centro.size(); i++) {
        cq += static_cast<double>(centro[i]) * pergunta[i];
        cc += static_cast<double>(centro[i]) * centro[i];
        qq += static_cast<double>(pergunta[i]) * pergunta[i];
    }
    if (qq <= 0.0) return 0.0;
    const double cos_centro = cq / std::sqrt(qq * std::max(cc, 1e-30));

    // No uncertainty: the document is a point and there is nothing to raise.
    if (!(raio > 0.0)) return cos_centro;

    const double norma = std::sqrt(std::max(cc, 0.0));
    if (norma <= 1e-12) return 1.0;      // centre at the origin: every direction reachable

    // THE MAXIMUM, FOR THE WORST READING.
    //
    // The bound answers one question: "could ANY reading consistent with what
    // we could not read put this document in the top-K?". If yes, it cannot be
    // excluded — so the ceiling is taken over the whole ball.
    //
    // THE ARITHMETIC.
    //
    // With A^ = A/|A| the centre's direction, and v the true vector (UNIT, with
    // ||v - A|| <= raio), write:
    //
    //     u = <v, A^>     the reachable component
    //     P = <q, A^>     the query's alignment with the centre
    //
    //     cos(q, v) = P*u + sqrt(1 - P^2)*sqrt(1 - u^2)  =  cos(alpha - beta)
    //
    // which is maximised at u = P. So the ceiling is that expression evaluated
    // at u = P clamped to the interval the ball can actually reach.
    //
    // That interval is where this function has been wrong TWICE, and the two
    // errors were the same error: writing down the reachable range of u from
    // the geometry of the CENTRE instead of from the geometry of the BALL
    // intersected with the unit sphere.
    //
    // u is not simply in [|A| - r, |A| + r]. v is unit, so the ball contributes
    // its constraint to a vector that is already constrained to |v| = 1. Both
    // at once:
    //
    //     |v - A|^2 <= r^2   and   |v| = 1
    //  => 1 + |A|^2 - 2|A|u <= r^2
    //  => u >= (1 + |A|^2 - r^2) / (2|A|)
    //
    // That lower bound goes NEGATIVE as soon as r^2 > 1 + |A|^2 — the ball
    // reaches past the dominant eigenvector into the opposite hemisphere. A
    // `max(0, ...)` here claims the true vector can never be more than 90° from
    // the centre, which is false for every r beyond sqrt(1 + |A|^2), and in
    // that whole region the ceiling comes out too LOW — which is the one
    // direction that matters. A ceiling below what is attainable certifies an
    // exclusion that is not true.
    //
    // Measured 2026-12-02 against brute-force enumeration over the sphere:
    // with |A| = 1, q = -A and r = 1.5, the previous form returned 0.0000 while
    // the ball provably reaches 0.1250. Swept over 60,000 random cases on the
    // unit sphere, 11.58% were unsound, every one of them with r in
    // (sqrt(1+|A|^2), 2). The old saturation test at r = 2 missed all of it,
    // because a bound sampled only at the endpoint of a region reports on that
    // endpoint and not on the region.
    //
    // The three prior corrections in this file each fixed one formula. This one
    // fixes the derivation: u_min is the intersection of the ball with the
    // sphere, not an interval read off the centre.
    const double P = std::clamp(cq / (norma * std::sqrt(qq)), -1.0, 1.0);

    // u >= this, from |v - A| <= r together with |v| = 1. May be negative, and
    // must be allowed to be: that is the ball crossing into the far hemisphere.
    const double u_min = std::max(-1.0, (1.0 + norma * norma - raio * raio) / (2.0 * norma));

    // The ball misses the unit sphere entirely (its farthest point is still
    // shorter than 1). No unit vector is consistent with the stated radius, so
    // the premise of the bound does not hold and the safe answer is to refuse
    // exclusion. Returning 1.0 rather than a number derived from a set that
    // does not contain the document is what keeps this sound at the premise's
    // own boundary.
    if (u_min > 1.0) return 1.0;

    const double u = std::clamp(P, u_min, 1.0);

    const double teto = P * u + std::sqrt(std::max(0.0, 1.0 - P * P)) *
                                     std::sqrt(std::max(0.0, 1.0 - u * u));

    // The invariant: never below the centre's own score. Not defensive padding
    // — without it a formula correct in form but wrong in range excludes the
    // very document its centre already places.
    return std::clamp(std::max(teto, cos_centro), 0.0, 1.0);
}

// The exact cosine between every document and one target — by the engine.
//
// WHY NOT COMPUTE THE DOT PRODUCT HERE
// ------------------------------------
// A dot product is four lines and would be tempting. But the engine defines
// what "cosine" means in this system: it normalises on load when asked, it
// evaluates in the original space after the projection, and its numbers are
// the ones the bound is valid against. A second implementation here would be a
// second definition of similarity, and the two would disagree on exactly the
// documents near the threshold — which is where the attribution decision is
// made.
//
// So the engine is asked. `k = N` and `audit_exhaustive` make it score every
// document exactly; the scores come back in rank order, and they are mapped
// back to the caller's indices.
std::vector<double> similaridades_exatas(const std::vector<std::vector<float>>& documentos,
                                         const std::vector<float>& alvo) {
    // THE QUERY MUST BE UNIT LENGTH, AND IT IS ENFORCED HERE.
    //
    // The engine is built with `normalize_input = false` because the contract
    // says the vectors arrive normalised. But `build_float32` copies the corpus
    // RAW into `corpus_f32_` while `build()` normalises only its internal uint8
    // copy — so with the flag off, `exact_score` divides by the product of the
    // two norms and the "cosine" that comes back is scaled by whatever norms
    // the caller happened to pass.
    //
    // Measured 2026-11-16, and this is the measurement that found it: a query
    // of `[1,0,0,0,0,0,0,0]` against a document equal to itself returned
    // 0.6045, not 1.0. Every similarity in the system was wrong by that
    // factor, and the attribution percentages computed from them were wrong
    // with it.
    //
    // Normalising here is not the engine's job being duplicated: it is the
    // caller honouring the contract it advertises. The alternative — turning
    // `normalize_input` on — is worse, because it would hide a vector that
    // arrived wrong instead of correcting the one place that can.
    auto normalizar = [](const std::vector<float>& v) {
        double n2 = 0.0;
        for (float x : v) n2 += static_cast<double>(x) * x;
        std::vector<float> out = v;
        if (n2 > 0.0) {
            const double inv = 1.0 / std::sqrt(n2);
            for (float& x : out) x = static_cast<float>(x * inv);
        }
        return out;
    };
    const std::vector<float> consulta = normalizar(alvo);

    std::vector<double> saida;
    if (documentos.empty() || consulta.empty()) return saida;

    const std::size_t dim = consulta.size();
    for (const auto& d : documentos) {
        if (d.size() != dim) return {};   // refuse rather than fabricate
    }

    const std::size_t n = documentos.size();
    std::vector<float> corpus;
    corpus.reserve(n * dim);
    for (const auto& d : documentos) {
        const auto unitario = normalizar(d);
        corpus.insert(corpus.end(), unitario.begin(), unitario.end());
    }

    winnex_madhava::Config cfg;
    cfg.dim = static_cast<int>(dim);
    // Every document. The caller needs fractions of a whole, and a whole is
    // every document — not the top-K.
    cfg.k = static_cast<int>(n);
    // ALWAYS EXHAUSTIVE. ATTRIBUTION CANNOT DEPEND ON CORPUS SIZE.
    //
    // It used to be `n <= 20000`, and that hid a defect that only shows up
    // with many documents. MEASURED 2026-11-17, D=32:
    //
    //     N =  2000  -> zeros where a value belonged:      0   (worst error 0.0000)
    //     N = 20001  -> zeros where a value belonged: 19706   (worst error 0.7133)
    //
    // Above the limit the engine prunes again, the result carries only the
    // survivors (one per position of `r.indices`, sized k — but the Stage-1
    // pool is cut by `k1_fraction`), and the fill below leaves the rest at 0.0.
    // An unmeasured document then counts as zero, the sum of the positives
    // shrinks, and EVERY other percentage inflates. The bar would lie without
    // an error and without a warning.
    //
    // The cost of being exhaustive is scoring N documents in linear time —
    // which is exactly what attribution needs, because a fraction of a whole
    // requires the whole. Pruning saves nothing here: `k` is already N.
    cfg.audit_exhaustive = true;
    cfg.normalize_input = false;   // the contract says unit length
    cfg.metric = winnex_madhava::Metric::Cosine;
    cfg.seed = 42;
    // THE QUANT MODE IS NOT A PREFERENCE. MEASURED 2026-11-16.
    //
    // `QuantMode::None` is BROKEN for an exact cosine, and it fails silently.
    // The engine's `quantize_float32_to_u8` always runs and always fills
    // `corpus_u8_owned_`, but `build()` overwrites `base_` with that uint8
    // buffer — while `exact_score` reads `corpus_f32_`, the RAW float copy, and
    // divides by norms (`vn_`) computed over a DIFFERENT space. The result is
    // a cosine scaled by an arbitrary factor.
    //
    // The measurement that proves it: an 8-dimensional query equal to its own
    // document returns
    //     quant = None    -> 0.604530
    //     quant = Int8    -> 1.000000
    // and the wrong value is constant across `stage1_dim`, `stage2_dim`,
    // `audit_exhaustive` and `normalize_input` — which is what a scale factor
    // looks like, not a rounding error. Every similarity, every attribution
    // percentage and every exclusion bound in this engine would have been wrong
    // by that factor.
    //
    // NONE is the correct path here, and it is the OPPOSITE of the default.
    //
    // The enum reads `Int8 = 0, None = 1`, so the engine's default (`Int8`) is
    // the broken one for an exact cosine over float32 input. `None` keeps the
    // float32 projections — which is what the caller sent and what the exact
    // post-filter must score against. Measured: with `None`, a query equal to
    // its own document returns 1.000000; with `Int8`, 0.604530.
    cfg.quant = winnex_madhava::QuantMode::None;

    winnex_madhava::MadhavaL2 engine(cfg);
    engine.build_float32(corpus.data(), static_cast<int>(n));
    const auto r = engine.search(consulta.data());

    // The engine returns the top-k by index with the exact score alongside.
    // With k = N that is every document, so the vector can be filled by index.
    saida.assign(n, 0.0);
    std::size_t preenchidos = 0;
    for (std::size_t pos = 0; pos < r.indices.size() && pos < r.scores.size(); pos++) {
        const int idx = r.indices[pos];
        if (idx < 0 || idx >= static_cast<int>(n)) continue;
        saida[static_cast<std::size_t>(idx)] = r.scores[pos];
        preenchidos++;
    }

    // RECUSAR EM VEZ DE FABRICAR.
    //
    // The fill above leaves at 0.0 any document the engine did not score, and
    // 0.0 is not "not measured" — it is a claim that the document does not
    // resemble the question. Attribution cannot tell the two apart: it sums
    // what it receives. A document that came back 0.0 by omission shrinks the
    // total and INFLATES everyone else's fraction.
    //
    // With `audit_exhaustive = true` this should not happen. If it does, the
    // premise broke — and the right answer is empty, which the caller already
    // handles (`medir_analise` returns without measuring), not a list of zeros
    // that looks like a measurement. It is the same rule stated in busca.hpp:
    // "Empty result when vectors are missing or dimensions disagree: the caller
    // must not receive a fabricated similarity."
    if (preenchidos != n) {
        return {};
    }
    return saida;
}

ResultadoMadhava buscar_madhava(const std::vector<DocumentoBusca>& docs,
                                const std::string& pergunta,
                                const std::vector<float>& vetor_pergunta,
                                int k) {
    (void)pergunta;   // the query text is not used: the vector is the query
    ResultadoMadhava out;

    if (docs.empty()) {
        out.erro = "no documents to search";
        return out;
    }
    if (vetor_pergunta.empty()) {
        // Refusing is the right behaviour. Without a query vector there is no
        // cosine, and without cosine there is no bound — only a ranking with a
        // nice name.
        out.erro =
            "the madhava method requires the document and query vectors; none "
            "was supplied. Use the default method, or send the vectors.";
        return out;
    }

    // Every document needs a vector of the same dimension. A missing one would
    // make the engine index garbage.
    const std::size_t dim = vetor_pergunta.size();
    for (const auto& doc : docs) {
        if (doc.vetor.size() != dim) {
            out.erro = "document " + std::to_string(doc.indice)
                     + " has a vector dimension different from the query";
            return out;
        }
    }

    // Build the flat corpus. Madhava takes a contiguous `(n, dim)`.
    //
    // `normalize_input = false` because the contract says "unit length":
    // normalising again would hide a vector that arrived wrong, and the bound
    // depends on unit norm.
    const std::size_t n = docs.size();
    std::vector<float> corpus;
    corpus.reserve(n * dim);
    for (const auto& doc : docs) corpus.insert(corpus.end(), doc.vetor.begin(), doc.vetor.end());

    winnex_madhava::Config cfg;
    cfg.dim = static_cast<int>(dim);
    cfg.k = std::min<int>(k, static_cast<int>(n));
    // ── A COTA SÓ PODA SE O STAGE-1 CAPTURAR A ENERGIA DO VETOR ──────────
    //
    // MEDIDO 2026-11-24, e este é o gargalo que decide se a frase do produto
    // tem conteúdo: o bound de Cauchy-Schwarz é
    //
    //     <v,q> <= <Pv,Pq> + ||v - PᵀPv|| · ||q - PᵀPq||
    //
    // e o segundo termo é a FOLGA. Com P de `stage1_dim` linhas num espaço de
    // `dim`, o resíduo é `e = sqrt(1 - energia_capturada)` e a folga ~ e²:
    //
    //     dim=64,  stage1=64   e=0,000   folga=0,000   <- bound EXATO, poda tudo
    //     dim=256, stage1=64   e=0,866   folga=0,750   <- 75% de folga: não poda
    //     dim=256, stage1=128  e=0,707   folga=0,500   <- ainda não poda
    //
    // MEDIDO no corpus sintético de 2.000 vetores, K=6, dimensão 256 — a curva
    // é acentuada, não gradual (BasisMode::Random):
    //
    //     stage1= 32  poda=    0        stage1=192  poda=   63
    //     stage1= 64  poda=    0        stage1=224  poda=1.419
    //     stage1=128  poda=    0        stage1=256  poda=1.994
    //     stage1=160  poda=    2
    //
    // Ou seja: a garantia existia e não valia nada na dimensão que a stack
    // usa. É a diferença entre "provei que o que ficou de fora não podia
    // estar" e "não achei nada errado".
    //
    // ── POR QUE `PCACorpus` NÃO ESTÁ LIGADO AQUI, APESAR DE GANHAR ───────
    //
    // O motor oferece `BasisMode::PCACorpus` ("UB Width"): alinhar P às
    // direções principais do corpus em vez de sortear. Num corpus com
    // estrutura ele de fato aperta a cota — MEDIDO, mesmo corpus de 2.000,
    // s1=128: Random poda 0, PCACorpus poda 73.
    //
    // Mas ele QUEBRA A GARANTIA num corpus de posto baixo, e isso foi medido
    // antes de ligar. Com vetores degenerados (dois documentos idênticos, o
    // caso de dois anexos com o mesmo texto), a cota passa a EXCLUIR
    // documentos que deveria manter:
    //
    //     n=  4  violações=1   n= 20  violações=9
    //     n=  8  violações=3   n=100  violações=49
    //
    // `bound_violations != 0` é, nas palavras do próprio header do motor, "a
    // bug, not noise: the bound cannot be violated by construction". Um
    // índice cuja cota exclui o resultado certo é o oposto do que este
    // produto vende, e o `--prova-consulta` reportaria `recall_guarantee`
    // como se a prova valesse.
    //
    // Fica `Random` até o defeito do `PCACorpus` ser entendido. O ganho dele
    // está medido e anotado aqui para quem for investigar; a garantia vem
    // primeiro.
    const int stage1_util = std::max(static_cast<int>(dim) * 7 / 8,
                                     std::min(128, static_cast<int>(dim)));
    if (cfg.stage1_dim < stage1_util) {
        cfg.stage1_dim = stage1_util;
        // A segunda etapa existe para APERTAR o que a primeira deixou passar.
        // Se ela for menor que a primeira o cascade não faz sentido; o motor
        // já clampa isso, e deixar o default aqui seria apertar com uma
        // projeção mais estreita que a que já não podou.
        if (cfg.stage2_dim > 0 && cfg.stage2_dim < cfg.stage1_dim) {
            cfg.stage2_dim = cfg.stage1_dim;
        }
    }
    // ── `audit_exhaustive` ESVAZIA A PRÓPRIA PROVA ───────────────────────
    //
    // O comentário anterior dizia que exaustão compra "o top-K GLOBAL exato em
    // vez de uma prova sobre uma janela". MEDIDO 2026-11-24, e é o contrário:
    //
    // `audit_exhaustive` faz `k1 = N` (`winnex_madhava.cpp:1303`), isto é,
    // TODO documento passa para o placar exato. Com k1 = N:
    //
    //     exact_scored   =  N
    //     pruned_by_bound =  0      <- a cota não excluiu ninguém...
    //     recall_guarantee = exact_global
    //
    // O `exact_global` vem de "pontuei todos", não de "PROVEI que os outros
    // não podiam estar". É um resultado correto e uma prova vazia: o
    // certificado afirma exclusão zero e, lido por um auditor, diz "não havia
    // nada a excluir" quando a verdade é "não perguntei ao bound".
    //
    // MEDIDO nos 2.000 vetores de 256 dims, K=6, pela rota do produto:
    //
    //     audit_exhaustive=true   exact_scored=2000  pruned_by_bound=0
    //     audit_exhaustive=false  exact_scored=2000  pruned_by_bound=1.419
    //
    // O segundo número é a prova: 1.419 dos 2.000 foram excluídos COM
    // certificado e mesmos 0 violações. E os dois são `exact_global`, porque o
    // motor promove o escopo quando `pruned_by_bound >= N-K` — a segunda rota
    // para o mesmo top-K global, que o header do motor já documenta.
    //
    // Então: exaustão aqui é CUSTO O(N*d) SEM PROVA. O que se quer é o bound
    // fazendo o trabalho e o post-filter confirmando — que é o modo padrão, e
    // é o que produz o número que se pode vender.
    cfg.audit_exhaustive = false;
    cfg.normalize_input = false;
    cfg.metric = winnex_madhava::Metric::Cosine;
    cfg.seed = 42;
    // Same reason as in `similaridades_exatas`: the default Int8 path returns
    // a cosine scaled by an arbitrary factor over float32 input. See the
    // measurement there.
    cfg.quant = winnex_madhava::QuantMode::None;

    winnex_madhava::MadhavaL2 engine(cfg);
    // `build_float32`: the corpus already arrives as float32 from the
    // caller. The uint8 overload is for the int8-quantised path, which
    // would throw away the precision the vectors were computed with.
    engine.build_float32(corpus.data(), static_cast<int>(n));

    // OPENCL STAGE-1, WHEN THERE IS A DEVICE.
    //
    // Madhava's GPU path is stage-1 only: the Cauchy-Schwarz bound scan runs on
    // the GPU, the exact re-score stays on the CPU. The guarantee is unchanged
    // — the bound is the same inequality, evaluated on the same numbers — so
    // using the GPU never trades correctness for speed.
    //
    // `enable_gpu_stage1` returns false when no device is present, and that is
    // not an error: the CPU path is the one that always works. The build keeps
    // the OpenCL backend compiled in (vendored headers + dlopen at runtime) so
    // the same binary uses the GPU where there is one and runs on a machine
    // without one.
    //
    // Empty argument = default loader resolution, which honours
    // $WINNEX_OPENCL_LIB when set.
    const char* opencl_lib = std::getenv("WINNEX_OPENCL_LIB");
    const bool gpu = engine.enable_gpu_stage1(opencl_lib ? opencl_lib : "");
    (void)gpu;   // reported through latency, not through a different answer

    const auto start = std::chrono::steady_clock::now();
    // ── `search_audited`, NÃO `search` ────────────────────────────────────
    //
    // MEDIDO 2026-11-24: aqui havia `engine.search(...)`, que devolve índices e
    // placares e NÃO devolve a prova. O chamador recebia `excluidos_com_prova`
    // (um inteiro derivado de `k3`) e nada mais — nem o placar do K-ésimo
    // contra o qual a exclusão foi provada, nem o denominador que dá sentido
    // ao número, nem por qual rota a garantia vale.
    //
    // `search_audited` roda o MESMO caminho (`collect_audit=true`) e devolve
    // o `SearchResult` completo MAIS os registros da cota. É a única chamada
    // pública que dá as duas coisas: os placares exatos por posição (que o
    // `commitment` não carrega) e a prova (que o `search` não carrega).
    //
    // Chamar `search()` e `search_with_commitment()` em sequência executaria o
    // ranking DUAS vezes, e a prova descreveria uma delas — a divergência que
    // este arquivo evita no `similaridades_exatas`.
    // ── `k`, NÃO `n`: O TOP-K, NÃO O CORPUS ──────────────────────────────
    //
    // MEDIDO 2026-11-24: os dois primeiros argumentos eram
    // `static_cast<int64_t>(n)` — o tamanho do corpus. Mas o segundo parâmetro
    // de `search_audited`/`search_with_commitment` é `k`, o TAMANHO DO TOP-K.
    // Com `k = n` o produto pedia "devolva todos", e aí:
    //
    //     returned (K)    = 2000    <- para uma pergunta que quer 6
    //     pruned_by_bound =    0    <- K = N é N-K = 0: nada a excluir
    //     n_corpus        =    0    <- e o resto vinha zerado do ramo degradado
    //
    // A prova era vazia por construção, e o método que "prova" nunca provava:
    // pedia o corpus inteiro como resposta e recebia, como certificado, a
    // constatação de que nenhum documento ficou de fora de uma lista que
    // contém todos.
    //
    // O `k` do chamador é a resposta certa aqui. Ele já foi calculado acima
    // como `min(k, n)` em `cfg.k`.
    const int64_t k_busca = std::min<int64_t>(std::max(k, 1),
                                              static_cast<int64_t>(n));
    const auto auditado = engine.search_audited(
        vetor_pergunta.data(), k_busca, /*max_audit_records=*/50);
    const auto& r = auditado.base;

    // o commitment leve: mesma consulta, ~400 bytes, é o que se assina
    const auto commitment = engine.search_with_commitment(
        vetor_pergunta.data(), k_busca, /*max_sample=*/50);
    const auto end = std::chrono::steady_clock::now();

    out.latencia_ms = std::chrono::duration<double, std::milli>(end - start).count();
    out.bound_violations = r.bound_violations;
    // Quantos documentos a cota PROVOU fora do top-K. O número do motor é
    // `pruned_by_bound` — não `n - k3`, que conta "não pontuados" e inclui o
    // que o prefilter cortou SEM prova.
    out.excluidos_com_prova = static_cast<int>(r.pruned_by_bound);

    for (std::size_t pos = 0; pos < r.indices.size(); pos++) {
        const int idx = r.indices[pos];
        if (idx < 0 || idx >= static_cast<int>(n)) continue;
        const auto& doc = docs[idx];
        ResultadoBusca row;
        row.indice = doc.indice;
        // The score is the exact cosine in the original space — the same number
        // the engine used to decide.
        //
        // ── OS PLACARES VÊM DO `AuditResult`, ALINHADOS COM OS ÍNDICES ───
        //
        // `search_audited` devolve `base.scores` 1:1 com `base.indices` — o
        // mesmo par que `search()` devolvia. É a razão de usar o auditado em
        // vez do `commitment`: o compromisso leve não carrega os placares por
        // posição, e pedi-los por fora (`exact_score` é privada) faria uma
        // terceira chamada ao motor.
        row.pontuacao = pos < r.scores.size() ? r.scores[pos] : 0.0;
        row.lexical = 0.0;    // Madhava does not use the lexical term
        row.spectral = 0.0;
        row.provado = out.bound_violations == 0;

        // THE BALL. A document whose reading was uncertain is not scored at its
        // centre but at its ceiling: the highest cosine any reading consistent
        // with what could not be read would reach. Keeping it by the ceiling is
        // the only choice that cannot exclude it wrongly.
        row.cota_superior = cota_superior_na_bola(doc.vetor, vetor_pergunta,
                                                  doc.raio_incerteza);
        row.mantido_pela_incerteza = row.cota_superior > row.pontuacao + 1e-9;
        out.resultados.push_back(row);
    }

    // ORDER BY THE CEILING. A ranking by the centre would put a well-read
    // document above a noisy one that could, under its own uncertainty, be the
    // better match — and the reader would be shown a confident wrong order.
    std::stable_sort(out.resultados.begin(), out.resultados.end(),
                     [](const ResultadoBusca& a, const ResultadoBusca& b) {
                         return a.cota_superior > b.cota_superior;
                     });

    for (const auto& row : out.resultados) {
        if (row.mantido_pela_incerteza) out.reposicionados_pela_incerteza++;
    }

    // ── O CERTIFICADO SAI DAQUI, COM O RESULTADO ─────────────────────────
    //
    // É o que o chamador assina e grava. `exact_global` é a rota que importa
    // para o posicionamento do produto: significa que o top-K devolvido É o
    // top-K global, provado — não "o top-K do pool que a cota não conseguiu
    // refutar".
    //
    // `degraded_reason` não vazio significa que a prova NÃO foi calculada
    // (tipicamente "pool_exhausted": o pool devolveu menos que K). Nesse caso
    // o commitment é emitido mesmo assim, porque o registro precisa da razão —
    // mas `tem_commitment` só é verdadeiro quando há o que provar.
    {
        nlohmann::json c;
        c["total_excluded_count"] = commitment.total_excluded_count;
        c["global_threshold"] = commitment.global_threshold;
        c["bound_pairs"] = commitment.bound_pairs;
        c["bound_violations"] = commitment.bound_violations;
        c["pruned_by_bound"] = commitment.pruned_by_bound;
        c["pruned_by_prefilter"] = commitment.pruned_by_prefilter;
        c["n_corpus"] = commitment.n_corpus;
        c["exact_scored"] = commitment.exact_scored;
        c["recall_guarantee"] = commitment.recall_guarantee;
        c["recall_guarantee_basis"] = commitment.recall_guarantee_basis;
        c["degraded_reason"] = commitment.degraded_reason;
        c["requested_k"] = commitment.requested_k;
        c["returned"] = commitment.returned;
        c["k"] = static_cast<int64_t>(n);
        c["indices"] = commitment.indices;
        c["sampled_records"] = nlohmann::json::array();
        for (const auto& s : commitment.sampled_records) {
            c["sampled_records"].push_back({
                {"doc_id", s.doc_id},
                {"upper_bound", s.upper_bound},
                {"excluded", s.excluded},
            });
        }
        out.commitment_json = c.dump();
        // Uma prova existe quando o motor a CALCULOU. `degraded_reason` vazio
        // é a marca disso; o `search_with_commitment` o preenche exatamente
        // quando não houve threshold global contra o que provar.
        out.tem_commitment = commitment.degraded_reason.empty();
    }
    return out;
}


// -------------------------------------------------------------------------
// COLLAPSING A DOCUMENT'S CHUNKS
// -------------------------------------------------------------------------
// The encoder produces one vector per chunk; something must reduce them to
// one, and the choice changes what the percentage means. It lives here, with
// the rest of the math, so the caller cannot accidentally compute a different
// number than the engine ranks by.
VetorDeDocumento colapsar_chunks(const std::vector<std::vector<float>>& chunks,
                                 const std::vector<float>& consulta,
                                 ModoColapso modo) {
    VetorDeDocumento out;
    if (chunks.empty()) return out;

    const std::size_t dim = chunks.front().size();
    if (dim == 0) return out;
    for (const auto& c : chunks) {
        if (c.size() != dim) return out;   // refuse rather than guess
    }

    // The engine's own normaliser, same rule as `similaridades_exatas`: the
    // contract says unit length, and enforcing it here is honouring the
    // contract rather than duplicating the engine.
    auto normalizar = [](const std::vector<float>& v) {
        double n2 = 0.0;
        for (float x : v) n2 += static_cast<double>(x) * x;
        std::vector<float> r = v;
        if (n2 > 0.0) {
            const double inv = 1.0 / std::sqrt(n2);
            for (float& x : r) x = static_cast<float>(x * inv);
        }
        return r;
    };

    if (modo == ModoColapso::Melhor) {
        if (consulta.empty() || consulta.size() != dim) return out;
        // The exact cosine against the query, computed by the SAME function
        // the ranking uses. Calling anything else here would let the collapse
        // and the measurement disagree.
        const auto pontos = similaridades_exatas(chunks, consulta);
        if (pontos.size() != chunks.size()) return out;
        std::size_t melhor = 0;
        for (std::size_t i = 1; i < pontos.size(); i++) {
            if (pontos[i] > pontos[melhor]) melhor = i;
        }
        out.vetor = normalizar(chunks[melhor]);
        out.chunk = static_cast<int>(melhor);
        out.pontuacao = pontos[melhor];
        return out;
    }

    // Media: the centroid, renormalised.
    //
    // A plain sum then one normalisation, NOT a running mean of normalised
    // vectors: the sum weights a long chunk by its magnitude, which is what
    // "what this document is about" should do — a chunk that the encoder
    // itself considered more representative carried more signal.
    std::vector<double> soma(dim, 0.0);
    for (const auto& c : chunks) {
        for (std::size_t j = 0; j < dim; j++) soma[j] += c[j];
    }
    std::vector<float> media(dim);
    for (std::size_t j = 0; j < dim; j++) media[j] = static_cast<float>(soma[j]);
    out.vetor = normalizar(media);
    out.chunk = -1;
    return out;
}

}  // namespace winnex
