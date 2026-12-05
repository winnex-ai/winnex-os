// busca.hpp — ranking of attached material, with two methods to choose from.
//
// The engine had ONE method (lexical + spectral over the text). Madhava brings
// another (cosine over vectors, with an exhaustion proof). They solve different
// problems, so both exist and the client picks one through the API.
//
// See src/busca.cpp for why each one exists, and why the default is NOT
// Madhava.

#pragma once

#include <cstddef>
#include <string>
#include <unordered_set>
#include <vector>

namespace winnex {

//: Which method ranks. The client sets it per request.
enum class MetodoBusca {
    //: Overlap + shape over the extracted text. Fast, dependency-free, no
    //: proof. This is the historical behaviour and the default.
    Padrao,

    //: Cosine over caller-supplied vectors, with a Cauchy-Schwarz bound. Every
    //: excluded document carries the proof that it could not be in the top-K.
    //: Requires `DocumentoBusca::vetor` to be filled in.
    Madhava,
};

const char* nome_do_metodo(MetodoBusca metodo);
MetodoBusca metodo_por_nome(const std::string& nome);

//: A candidate document for ranking.
struct DocumentoBusca {
    int indice = 0;
    //: The text that stands for the document. For an attachment: name, type
    //: and the extracted excerpt. This is what the Padrao method reads.
    std::string texto;
    //: The document vector, unit length. Only the Madhava method uses it, and
    //: only it may be empty without breaking the other.
    std::vector<float> vetor;
    //: The spectral term from hrr, already computed by the caller. Padrao adds
    //: it; Madhava ignores it.
    double espectral = 0.0;
    //: How far the TRUE document vector may be from `vetor`.
    //:
    //: Zero means the document was read with certainty and `vetor` is a point.
    //: Above zero the document is not a point but a BALL — every reading
    //: consistent with what could not be read — and the ranking must account
    //: for all of them. See `cota_superior_na_bola`.
    //:
    //: The value comes from whoever HAS the encoder: a recognised page is read
    //: several times over its plausible corrections, and the spread of those
    //: embeddings is the radius. The engine does not invent it, for the same
    //: reason it does not invent the vectors.
    double raio_incerteza = 0.0;
};

//: A document in the result.
struct ResultadoBusca {
    int indice = 0;
    double lexical = 0.0;
    double spectral = 0.0;
    double pontuacao = 0.0;
    //: `true` when the exclusion of the others was PROVEN (Madhava only).
    //: `false` means "I ranked", not "I proved" — and the difference matters.
    bool provado = false;
    //: The score the document COULD reach under the least favourable reading
    //: consistent with its uncertainty (see `cota_superior_na_bola`). Equal to
    //: `pontuacao` when the document was read with certainty.
    double cota_superior = 0.0;
    //: True when this document was kept in the top-K ONLY because its
    //: uncertainty widened its ceiling — that is, under the exact vector it
    //: would have fallen below the cut. It is the honest signal that noise,
    //: not evidence, put the document in front of the reader.
    bool mantido_pela_incerteza = false;
};

//: The spectral term constant, the same as in memory_index.cpp.
inline constexpr double kSpectralWeightSimbolico = 1.0;

//: A word that carries no discriminative signal: the Portuguese and English
//: articles and prepositions that match almost any document.
//:
//: Shared here because two places need it — the ranking and the attribution
//: measurement — and a third copy would be the third to drift.
inline bool empty_word(const std::string& w) {
    static const std::unordered_set<std::string> stop = {
        "a", "o", "as", "os", "de", "da", "do", "das", "dos", "em", "no", "na",
        "nos", "nas", "por", "para", "que", "qual", "quais", "com", "sem",
        "um", "uma", "uns", "umas", "e", "ou", "se", "ao", "aos", "the", "of",
        "and", "or", "to", "in", "on", "at", "for", "with", "is", "are", "was",
        "this", "that", "it", "be", "by", "an", "me", "my", "your",
    };
    return stop.count(w) != 0;
}

//: The default method. Returns sorted by score.
std::vector<ResultadoBusca> buscar_padrao(const std::vector<DocumentoBusca>& docs,
                                          const std::string& pergunta);

//: The Madhava method. Defined in busca_madhava.cpp, the only file that
//: includes the embedded engine header — so the rest of the project does not
//: depend on it, and building without Madhava stays possible.
//:
//: Returns the results plus, in `excluidos_com_prova`, how many documents the
//: engine proved to be outside the top-K. `bound_violations` other than zero is
//: a bug, not noise: the bound cannot be violated by construction.
struct ResultadoMadhava {
    std::vector<ResultadoBusca> resultados;
    int excluidos_com_prova = 0;
    int bound_violations = 0;
    double latencia_ms = 0.0;
    //: How many results hold their place only because their uncertainty raised
    //: their ceiling above their true score. Zero means every position was
    //: earned by what the document actually contains.
    //:
    //: It is reported, not hidden: a reader looking at a ranking deserves to
    //: know whether a transcription's noise is what put a document in front of
    //: them.
    int reposicionados_pela_incerteza = 0;
    //: Empty when everything worked; explains it when the method could not be
    //: used.
    std::string erro;

    //: ── O COMMITMENT: A PROVA QUE NÃO CHEGAVA AO CHAMADOR ─────────────
    //:
    //: MEDIDO 2026-11-24: o motor do Madhava tem `search_with_commitment`,
    //: que devolve ~400 bytes dizendo quantos documentos a cota PROVOU fora do
    //: top-K, o placar exato do K-ésimo, o denominador (`n_corpus`,
    //: `exact_scored`) e por qual das duas rotas a garantia vale
    //: (`recall_guarantee`: `pool_only` | `exact_global`). Esta função chamava
    //: `search()` e devolvia só dois inteiros: o chamador recebia "provado" sem
    //: receber a prova.
    //:
    //: É o que decide se a frase de posicionamento é verdadeira — "recall é
    //: garantia provável por consulta, não média de benchmark". Sem o
    //: commitment, a única coisa verificável é que `bound_violations == 0`.
    //:
    //: JSON porque `busca.hpp` NÃO deve incluir o header do Madhava: a
    //: dependência é opcional e o include está isolado em `busca_madhava.cpp`.
    //:
    //: Vazio quando não houve prova. `tem_commitment` distingue "não há prova"
    //: de "a prova diz zero" — a mesma distinção que o `degraded_reason` do
    //: motor faz, e que se perde se o chamador só olhar os inteiros.
    std::string commitment_json;
    bool tem_commitment = false;
};

ResultadoMadhava buscar_madhava(const std::vector<DocumentoBusca>& docs,
                                const std::string& pergunta,
                                const std::vector<float>& vetor_pergunta,
                                int k = 6);

//: The EXACT cosine between every document vector and one target vector.
//:
//: This is the engine's own metric, evaluated on every document — not a
//: lexical approximation of it. It is what the attribution measurement uses:
//: "how much of the answer came from this document" is the cosine between the
//: answer's vector and the document's vector, and it is a number the engine
//: already knows how to compute exactly.
//:
//: The Madhava search returns the top-K by index; here the caller needs the
//: score of ALL of them, because a fraction of a whole needs a whole. The
//: engine is built with k = N and the exhaustive audit, so every score is the
//: exact metric on the surviving set — which, with k = N, is every document.
//:
//: Empty result when vectors are missing or dimensions disagree: the caller
//: must not receive a fabricated similarity.
std::vector<double> similaridades_exatas(const std::vector<std::vector<float>>& documentos,
                                         const std::vector<float>& alvo);

//: A DOCUMENT'S VECTOR, TAKEN FROM ITS CHUNKS — and the reason it is here.
//:
//: A long attachment does not fit one vector: the encoder produces one per
//: chunk. Something must collapse them into one, and WHICH WAY is a decision
//: that changes the measurement, so it belongs in the engine with the rest of
//: the math — not in a Python helper that the gateway happens to call.
//:
//: TWO WAYS, AND THE DIFFERENCE IS MEASURED
//: ----------------------------------------
//:   media  — the centroid of all chunks, renormalised. It stands for "what
//:            this document is about as a whole". The problem is arithmetical:
//:            averaging N chunks divides every direction by N, so a paragraph
//:            about ONE topic is diluted by the N-1 paragraphs about others.
//:            Measured 2026-11-17: with three documents whose correct answer
//:            sits in one paragraph each, the cosine spread was 5,5% — too
//:            small for a percentage to distinguish them.
//:
//:   melhor — the chunk that best answers the question. It is the same
//:            question the search asks ("which document answers this?"), so
//:            the vector should represent the best answer the document can
//:            give, not its average paragraph.
//:
//: The engine cannot choose for the caller: `media` is the right choice for
//: "what is this document about", `melhor` for "does this document answer
//: this question". Both are offered, and the choice is stated at the call.
struct VetorDeDocumento {
    //: The collapsed vector, unit length. Empty when the input was empty or
    //: the chunks disagree in dimension.
    std::vector<float> vetor;
    //: Which chunk won, for `ModoColapso::Melhor`. -1 for `Media`.
    int chunk = -1;
    //: The exact cosine between the winning chunk and the query, for
    //: `Melhor`. It is reported so a caller can say HOW much better the best
    //: chunk was — a document whose best chunk barely beats its average is a
    //: document that talks about the subject throughout.
    double pontuacao = 0.0;
};

enum class ModoColapso {
    //: Centroid of the chunks, renormalised. The historical behaviour.
    Media,
    //: The chunk with the highest exact cosine against `consulta`.
    Melhor,
};

//: Collapses a document's chunks into one vector.
//:
//: `consulta` is required for `ModoColapso::Melhor` — without a query there is
//: no "best" to pick, and picking arbitrarily would be a fabricated answer.
//: Empty result rather than a guess.
VetorDeDocumento colapsar_chunks(const std::vector<std::vector<float>>& chunks,
                                 const std::vector<float>& consulta,
                                 ModoColapso modo);

//: THE UNKNOWN DOCUMENT'S CEILING — how high a score can a ball reach?
//:
//: A document read with uncertainty is not a point in vector space but a BALL:
//: its true vector lies within `raio` of `centro` (both unit length). The
//: question the ranking must answer for it is not "what is its score" but "what
//: is the HIGHEST score any reading consistent with what we could not read
//: would give".
//:
//: WHY THE MAXIMUM AND NOT THE CENTRE
//: ----------------------------------
//: Excluding a document means asserting it cannot be relevant. That assertion
//: is only safe if it holds for EVERY reading of the document — including the
//: most favourable one. Using the centre would exclude a noisy document because
//: the OCR happened to mangle the wrong word; using the ceiling cannot.
//:
//: THE ARITHMETIC
//: --------------
//: With `centro` = A, `pergunta` = q (unit), and the true vector v UNIT inside
//: the ball of radius r about A. Write A^ = A/|A|, P = <q, A^> and u = <v, A^>.
//: Then
//:
//:   cos(q, v) = P*u + sqrt(1 - P^2) * sqrt(1 - u^2)  =  cos(alpha - beta)
//:
//: which is maximised at u = P. The ceiling is that expression at u = P clamped
//: to the range of u the ball can actually reach.
//:
//: That range is the intersection of the ball with the unit sphere, and it is
//: NOT the interval [|A| - r, |A| + r]. Two conditions hold at once:
//:
//:   |v - A|^2 <= r^2   and   |v| = 1
//:   =>  u >= (1 + |A|^2 - r^2) / (2|A|)
//:
//: The lower end is negative whenever r^2 > 1 + |A|^2 — the ball reaches into
//: the hemisphere opposite A^. Treating it as 0 (or as |A| - r, clipped at 0)
//: asserts that the true vector is never more than 90 degrees from the centre.
//: That is false past that radius, and it makes the ceiling too LOW exactly
//: where the document is hardest to exclude. A ceiling below what the ball can
//: reach certifies an exclusion that is not true.
//:
//: So the lower end is kept signed, and the upper end is 1 because |v| = 1.
//:
//: SATURATION
//: ----------
//: The ceiling reaches 1 — exclusion becomes impossible — at r >= |A| + 1, when
//: the ball contains the whole unit sphere and every direction is reachable.
//: For a centre on the unit sphere (|A| = 1) that radius is 2. The value falls
//: out of the geometry rather than being asserted: at r = |A| + 1 the lower end
//: of u is exactly -1, every u in [-1, 1] is reachable, and the formula returns
//: 1 on its own.
//:
//: If the ball does not reach the unit sphere at all (its farthest point is
//: still shorter than 1), no unit vector is consistent with the stated radius.
//: The premise of the bound is broken and the function returns 1, refusing to
//: certify anything: a bound derived from a set that does not contain the
//: document is not a bound about the document.
//:
//: WHAT THIS BUYS
//: --------------
//: A document whose ceiling falls below the cut is excluded WITH PROOF even
//: though its text is noisy — the noise does not lower the ceiling on what can
//: be proven, it only widens the ball the proof accounts for. That is the whole
//: point: OCR noise stops being a source of hallucination and becomes a
//: demonstrable exclusion bound.
//:
//: An empty `centro`, or a zero `raio`, returns the plain cosine: with no
//: uncertainty there is no ceiling to raise.
double cota_superior_na_bola(const std::vector<float>& centro,
                             const std::vector<float>& pergunta,
                             double raio);

}  // namespace winnex
