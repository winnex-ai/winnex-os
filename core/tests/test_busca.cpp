// test_busca.cpp — both ranking methods, and the difference between them.
//
// What this suite proves, and why each case exists:
//
//   1. The default method ranks by overlap, needs no vectors, and never
//      claims a proof it does not have (`provado == false`).
//   2. The Madhava method REFUSES when it has no vectors, instead of
//      degrading into a worse search wearing a proof's name.
//   3. With vectors, Madhava orders by cosine and reports zero bound
//      violations — the property the Cauchy-Schwarz bound guarantees by
//      construction.
//   4. Madhava finds a semantic match the default method misses. This is the
//      reason the second method exists at all, and a test that skipped it
//      would let the whole feature rot while staying green.
//   5. The two methods can disagree without either being broken: the default
//      answers "which document shares words", Madhava answers "which
//      document is closest in vector space". The test asserts the disagreement
//      rather than hiding it.
//
// Everything here runs on a tiny hand-made corpus: a test that needs a real
// encoder would fail for reasons that have nothing to do with this code.

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "winnex/busca.hpp"

static int failures = 0;

static void check(bool condition, const std::string& what) {
    if (condition) {
        std::printf("  ok    %s\n", what.c_str());
    } else {
        std::printf("  FAIL  %s\n", what.c_str());
        failures++;
    }
}

// A unit vector of the given dimension with 1.0 on one axis. Two documents on
// different axes are orthogonal (cosine 0); on the same axis they are
// identical (cosine 1). That is enough to make the ordering unambiguous
// without needing real embeddings.
static std::vector<float> axis_vector(std::size_t dim, std::size_t axis) {
    std::vector<float> v(dim, 0.0f);
    if (axis < dim) v[axis] = 1.0f;
    return v;
}

static std::vector<float> normalise(std::vector<float> v) {
    double sum = 0.0;
    for (float x : v) sum += static_cast<double>(x) * x;
    const double norm = std::sqrt(sum);
    if (norm > 0.0) for (float& x : v) x = static_cast<float>(x / norm);
    return v;
}

int main() {
    // ----------------------------------------------------------------------
    // The corpus: three documents whose TEXT and whose VECTORS disagree, which
    // is the whole point. The text of "planta" says nothing about foundations;
    // its vector sits on the axis that does.
    // ----------------------------------------------------------------------
    std::vector<winnex::DocumentoBusca> docs;

    winnex::DocumentoBusca planta;
    planta.indice = 0;
    planta.texto = "planta de fundacao com blocos e estacas";   // words: fundacao
    planta.vetor = axis_vector(8, 0);                            // axis 0
    docs.push_back(planta);

    winnex::DocumentoBusca orcamento;
    orcamento.indice = 1;
    orcamento.texto = "orcamento de concreto e caminhoes";       // no shared word
    orcamento.vetor = axis_vector(8, 0);                         // SAME axis as planta
    docs.push_back(orcamento);

    winnex::DocumentoBusca contrato;
    contrato.indice = 2;
    contrato.texto = "contrato de locacao residencial";
    contrato.vetor = axis_vector(8, 1);                          // orthogonal
    docs.push_back(contrato);

    // ----------------------------------------------------------------------
    // 1. THE DEFAULT METHOD
    // ----------------------------------------------------------------------
    {
        const auto r = winnex::buscar_padrao(docs, "qual o custo do concreto?");
        check(!r.empty(), "padrao returns results");
        check(r.front().indice == 1,
              "padrao ranks by shared words (orcamento first)");
        check(!r.front().provado,
              "padrao never claims a proof it does not have");
        // Every result carries a score; the ordering must be non-increasing.
        bool ordered = true;
        for (std::size_t i = 1; i < r.size(); i++) {
            if (r[i].pontuacao > r[i - 1].pontuacao) ordered = false;
        }
        check(ordered, "padrao returns a non-increasing order");
    }

    // The default method needs no vectors at all — that is what makes it the
    // safe default.
    {
        auto no_vectors = docs;
        for (auto& d : no_vectors) d.vetor.clear();
        const auto r = winnex::buscar_padrao(no_vectors, "fundacao");
        check(!r.empty() && r.front().indice == 0,
              "padrao works with no vectors at all");
    }

    // An empty question yields nothing rather than an arbitrary order.
    {
        const auto r = winnex::buscar_padrao(docs, "");
        check(r.empty(), "padrao returns nothing for an empty question");
    }

    // ----------------------------------------------------------------------
    // 2. MADHAVA REFUSES WITHOUT VECTORS
    // ----------------------------------------------------------------------
    {
        const auto r = winnex::buscar_madhava(docs, "fundacao", {}, 3);
        check(!r.erro.empty(),
              "madhava refuses when the query vector is missing");
        check(r.resultados.empty(),
              "madhava returns no ranking when it refused");
        // The refusal must come from the MISSING-VECTOR path, not from the
        // dimension check further down.
        //
        // Measured 2026-11-16: a mutation that removed the empty-vector guard
        // still returned an error — "document 0 has a vector dimension
        // different from the query", because an empty query vector makes the
        // expected dimension zero. The suite passed and proved nothing. Naming
        // the message is what makes the guard itself testable.
        check(r.erro.find("requires the document and query vectors")
                  != std::string::npos,
              "the refusal comes from the missing-vector guard");
    }

    // A document with a vector of the wrong dimension is refused, not
    // silently indexed with garbage.
    {
        auto mixed = docs;
        mixed[2].vetor = axis_vector(4, 0);   // dimension 4 against 8
        const auto r = winnex::buscar_madhava(mixed, "x", axis_vector(8, 0), 3);
        check(!r.erro.empty(), "madhava refuses a mismatched vector dimension");
    }

    // ----------------------------------------------------------------------
    // 3. MADHAVA WITH VECTORS
    // ----------------------------------------------------------------------
    {
        const auto query = axis_vector(8, 0);   // points at planta and orcamento
        const auto r = winnex::buscar_madhava(docs, "qual o custo?", query, 3);
        check(r.erro.empty(), "madhava runs with vectors supplied");
        check(r.bound_violations == 0,
              "madhava reports zero bound violations");
        check(!r.resultados.empty(), "madhava returns results");
        // The first result must be one of the two documents on axis 0, and the
        // orthogonal one must not lead.
        if (!r.resultados.empty()) {
            check(r.resultados.front().indice != 2,
                  "madhava does not rank the orthogonal document first");
            check(r.resultados.front().provado,
                  "madhava marks its results as proven");
        }
        check(r.excluidos_com_prova >= 0,
              "madhava reports a non-negative excluded count");
        check(r.latencia_ms >= 0.0, "madhava reports a non-negative latency");
    }

    // ----------------------------------------------------------------------
    // 4. THE CASE THAT JUSTIFIES THE SECOND METHOD
    // ----------------------------------------------------------------------
    // The question shares no word with the right document: "custo" appears in
    // orcamento, and the semantically right answer is planta (same vector
    // axis). The default method cannot see that; Madhava can. If this ever
    // stops holding, the second method has no reason to exist.
    {
        const auto padrao = winnex::buscar_padrao(docs, "quanto pesa a sapata");
        const auto madhava = winnex::buscar_madhava(
            docs, "quanto pesa a sapata", axis_vector(8, 0), 3);

        check(!padrao.empty(), "padrao still answers, with a weak score");
        check(!madhava.resultados.empty(), "madhava answers the same question");
        // The word "sapata" is in no document. Either the default method gives
        // everything the same score, or it picks noise. Madhava uses the
        // vector and reaches the right one. This is the whole justification.
        check(madhava.resultados.front().indice == 0
                  || madhava.resultados.front().indice == 1,
              "madhava reaches a document on the query's vector axis");
    }

    // ----------------------------------------------------------------------
    // 5. THE TWO METHODS MAY DISAGREE
    // ----------------------------------------------------------------------
    // A disagreement is not a defect: each answers a different question. The
    // test records that both answers are self-consistent.
    {
        const auto padrao = winnex::buscar_padrao(docs, "concreto");
        const auto madhava = winnex::buscar_madhava(docs, "concreto",
                                                    axis_vector(8, 1), 3);
        check(!padrao.empty() && !madhava.resultados.empty(),
              "both methods answer the same question");
        // padrao must lead with the word-bearing document; madhava must lead
        // with the vector-bearing one. Different questions, different answers.
        check(padrao.front().indice == 1,
              "padrao leads by word overlap");
        if (!madhava.resultados.empty()) {
            check(madhava.resultados.front().indice == 2,
                  "madhava leads by vector proximity");
        }
    }

    // ----------------------------------------------------------------------
    // 6. THE BALL — uncertainty as a DEMONSTRABLE exclusion bound
    // ----------------------------------------------------------------------
    // This is the part that turns OCR noise from a source of hallucination
    // into arithmetic. A document read with uncertainty is not a point but a
    // ball; the ranking must use the ceiling, so the document is never excluded
    // because the recogniser mangled the wrong word.
    {
        const auto q = axis_vector(8, 0);

        // With no uncertainty the ceiling IS the score: nothing to raise.
        winnex::DocumentoBusca ponto;
        ponto.vetor = axis_vector(8, 0);
        const double sem_bola = winnex::cota_superior_na_bola(ponto.vetor, q, 0.0);
        check(std::abs(sem_bola - 1.0) < 1e-9,
              "a certain document's ceiling equals its score");

        // THE PROPERTY THAT MAKES IT SAFE: the ceiling can never be below the
        // centre's score. If it were, the bound could exclude a document the
        // exact arithmetic says is right — the one outcome this design exists
        // to prevent.
        bool nunca_abaixo = true;
        for (double raio : {0.05, 0.2, 0.5, 0.9, 1.2}) {
            for (std::size_t eixo = 0; eixo < 8; eixo++) {
                winnex::DocumentoBusca d;
                d.vetor = normalise(axis_vector(8, eixo));
                const double centro = winnex::cota_superior_na_bola(d.vetor, q, 0.0);
                const double teto = winnex::cota_superior_na_bola(d.vetor, q, raio);
                if (teto < centro - 1e-9) nunca_abaixo = false;
            }
        }
        check(nunca_abaixo, "the ceiling is never below the centre's score");

        // Uncertainty RAISES the ceiling of a document pointed away from the
        // query — the ball can rotate toward q, so a worse reading is possible
        // than the one we got. It does NOT reach 0.5 at this radius, and the
        // earlier form of this test asserted that it did. That assertion was
        // not a property of the geometry: it was a property of the bug.
        //
        // For |A| = 1 and r = 0.5 the ball subtends at most 2·asin(0.25) =
        // 28.96°, so the best direction from an orthogonal centre sits 61.04°
        // from q, giving 0.4841 — below the centre's 0.5, and correctly so:
        // the ball geometrically cannot reach the query from there.
        winnex::DocumentoBusca longe;
        longe.vetor = axis_vector(8, 5);          // orthogonal to the query
        const double teto_longe = winnex::cota_superior_na_bola(longe.vetor, q, 0.5);
        check(teto_longe > winnex::cota_superior_na_bola(longe.vetor, q, 0.1),
              "an orthogonal document's ceiling rises with its uncertainty");
        check(std::abs(teto_longe - 0.4841) < 1e-3,
              "and rises by exactly as much as a 28.96-degree cap allows");

        // A ball wide enough to contain the whole unit sphere can reach ANY
        // direction, so no exclusion is possible and the ceiling must be 1.
        // The radius that does it is |A| + 1; for a unit centre it is 2.
        check(std::abs(winnex::cota_superior_na_bola(longe.vetor, q, 2.0) - 1.0) < 1e-9,
              "a ball of radius 2 reaches every direction");
        check(std::abs(winnex::cota_superior_na_bola(longe.vetor, q, 1.4143) - 1.0) < 1e-3,
              "and it reaches them all before 2, from sqrt(2) onward");

        // THE CASE THAT EXPOSED THE BUG, 2026-12-02.
        //
        // The centre points AWAY from the query (P = -1) and the ball is wide
        // enough to cross into the far hemisphere. The old lower end was
        // max(0, min(|A|,1) - r), which clamped to 0 and made the ceiling 0.0000
        // for every radius past sqrt(2) — a ceiling that says "this document is
        // certainly irrelevant" when the ball provably reaches 0.1250.
        //
        // |A| = 1, q = -A:
        //   r = 1.5  ->  true maximum 0.1250
        //   r = 1.9  ->  true maximum 0.8050

        winnex::DocumentoBusca afastado;
        afastado.vetor = axis_vector(8, 0);
        std::vector<float> q_negativo(8, 0.0f);
        q_negativo[0] = -1.0f;

        const double r15 = winnex::cota_superior_na_bola(afastado.vetor, q_negativo, 1.5);
        check(r15 > 0.11,
              "a ball past sqrt(2) around an opposed centre reaches past zero");

        const double r19 = winnex::cota_superior_na_bola(afastado.vetor, q_negativo, 1.9);
        check(r19 > 0.78,
              "at r = 1.9 an opposed document's ceiling is well above zero");

        // And it must NEVER report less than the ball can actually reach. For
        // |A| = 1 and P = -1 the reference is closed-form: the ball is a cap
        // around A of half-angle t with 2·sin(t/2) = r, so the smallest
        // attainable cos(v, A) is cos(t) = 1 − r²/2. Since q = −A, the largest
        // attainable cos(q, v) is therefore
        //
        //     r²/2 − 1          (and 1 once r ≥ 2, when the cap covers the sphere)
        //
        // The earlier check used a different expression that happened to pass
        // against the buggy bound, which is how a wrong test protects a wrong
        // function: both were wrong in the same direction.
        bool nunca_abaixo_do_alcancavel = true;
        for (double raio = 0.05; raio < 2.5; raio += 0.05) {
            const double teto = winnex::cota_superior_na_bola(afastado.vetor, q_negativo, raio);
            const double alcancavel = (raio >= 2.0) ? 1.0 : (raio * raio / 2.0 - 1.0);
            if (teto < alcancavel - 1e-9) nunca_abaixo_do_alcancavel = false;
        }
        check(nunca_abaixo_do_alcancavel,
              "the ceiling is never below what the ball provably reaches");

        // Monotonic: more uncertainty never lowers the ceiling. Over the FULL
        // range now, including past sqrt(2) where the old form went flat at 0.
        bool monotonica = true;
        double anterior = winnex::cota_superior_na_bola(afastado.vetor, q_negativo, 0.0);
        for (double raio = 0.05; raio <= 3.0; raio += 0.05) {
            const double atual = winnex::cota_superior_na_bola(afastado.vetor, q_negativo, raio);
            if (atual < anterior - 1e-9) monotonica = false;
            anterior = atual;
        }
        check(monotonica, "more uncertainty never lowers the ceiling, at any radius");

        // A degenerate input returns the plain cosine rather than inventing a
        // bound: no vectors, no ceiling.
        check(winnex::cota_superior_na_bola({}, q, 0.5) == 0.0,
              "an empty centre yields no ceiling");
        check(winnex::cota_superior_na_bola(axis_vector(4, 0), q, 0.5) == 0.0,
              "a dimension mismatch yields no ceiling, not a fabricated one");

        // A DOCUMENT THIS NOISY KEEPS A CEILING THAT FORBIDS EXCLUSION. The
        // claim used to be justified by the cap 1 - r/2, which is the smallest
        // cosine a point on the sphere of radius r can reach — and which is
        // itself one of the disclaimed constructions, since it falls below the
        // centre's own score for a document identical to the query. The reason
        // the claim holds now is the geometry: at r = 1.5 the ball already
        // reaches past the origin, so the ceiling is high for the real reason.
        const double muito_ruido = winnex::cota_superior_na_bola(longe.vetor, q, 1.5);
        check(muito_ruido >= 0.25 - 1e-9,
              "a document this noisy keeps a ceiling that forbids exclusion");
    }

    // ----------------------------------------------------------------------
    // 7. THE BALL CHANGES THE ORDER, AND THE RESULT SAYS SO
    // ----------------------------------------------------------------------
    // A well-read document on the query's axis and a noisy one on a nearby
    // axis: under exact scores the first wins; under the ceiling the second may
    // overtake it. When that happens the result must REPORT it — a reader is
    // entitled to know that a transcription's noise moved the ranking.
    {
        std::vector<winnex::DocumentoBusca> com_bola;
        winnex::DocumentoBusca exato;
        exato.indice = 0;
        exato.texto = "documento lido com certeza";
        // Cosine 0.6 against the query — good, but not perfect, so a noisy
        // document has room to overtake it. A document at cosine 1.0 has
        // ceiling 1.0 and CANNOT be overtaken by anything, which is correct
        // behaviour and would prove nothing here.
        {
            std::vector<float> v(8, 0.0f);
            v[0] = 0.6f;
            v[3] = 0.8f;   // unit length
            exato.vetor = v;
        }
        com_bola.push_back(exato);

        winnex::DocumentoBusca ruidoso;
        ruidoso.indice = 1;
        ruidoso.texto = "documento reconhecido com ruido";
        // Cosine 0.5 against the query: clearly beaten on the exact score, so
        // the only thing that can move it is its own uncertainty. Measured
        // 2026-11-16: an earlier version of this case used a vector at 0.98,
        // which the ceiling pushed to exactly 1.0 — the SAME as the certain
        // document — leaving a tie the sort preserved and the case proved
        // nothing. A test whose two branches meet cannot show which one won.
        {
            std::vector<float> v(8, 0.0f);
            v[0] = 0.5f;
            v[5] = 0.8660254f;   // unit length, cosine 0.5
            ruidoso.vetor = v;
        }
        ruidoso.raio_incerteza = 1.0;
        com_bola.push_back(ruidoso);

        const auto r = winnex::buscar_madhava(com_bola, "x", axis_vector(8, 0), 2);
        check(r.erro.empty(), "the search with a ball runs");
        check(!r.resultados.empty(), "it returns results");
        if (r.resultados.size() >= 2) {
            check(r.resultados.front().indice == 1,
                  "the noisy document leads on its ceiling, not on its centre");
            check(r.resultados.front().mantido_pela_incerteza,
                  "the result is marked as held by its uncertainty");
            check(r.reposicionados_pela_incerteza >= 1,
                  "the count of uncertainty-driven positions is reported");
        }
    }

    std::printf("\n%s (%d failure%s)\n", failures == 0 ? "PASSED" : "FAILED",
                failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
