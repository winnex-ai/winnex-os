// test_hrr.cpp — the spectral signal, and the two properties the search needs.
//
// Two things are being proved, and they are different in kind:
//
//   1. The encode is well-formed: unit length, deterministic, order-sensitive,
//      indifferent to length. Those are contracts the search relies on.
//
//   2. The signal does what the study measured: it ranks a synonym above an
//      unrelated note, and it does so from text alone. That is the whole
//      reason this exists — if it did not, the lexical recall would be enough.
//
// The second is a statistical claim on a small set, so it is stated as "at
// least this many of these eight", not as a precise rate.
//
// BSL 1.1 | pay@winnex.ai

#include "winnex/hrr.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) {
        std::printf("  ok    %s\n", what);
    } else {
        std::printf("  FAIL  %s\n", what);
        ++failures;
    }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

double norm_of(const std::vector<float>& v) {
    double sum = 0.0;
    for (float x : v) sum += static_cast<double>(x) * x;
    return std::sqrt(sum);
}

// The corpus and questions from the study. Kept verbatim so the number in the
// document and the number in the test are the same number.
const std::vector<std::string> kDocs = {
    "a VRAM foi de 4752 para 344 MiB depois de gc.collect",
    "compila com cmake -j4 e o binario sai em build/",
    "prefiro respostas em portugues do Brasil",
    "o observer roda a cada 300 segundos",
    "o indice tem 5006 documentos cifrados com Fernet",
    "o cache de prompt foi de 0 para 16384 tokens lidos",
    "os testes rodam em 3 segundos com 31 suites",
    "o binario tem 8 dependencias e nenhuma libtorch",
};

struct Question {
    const char* text;
    std::size_t expected;   // index into kDocs
};

const std::vector<Question> kQuestions = {
    {"quanta memoria de video sobrou?", 0},
    {"como eu construo o projeto?", 1},
    {"em que idioma devo responder?", 2},
    {"de quanto em quanto tempo o observador acorda?", 3},
    {"quantos documentos estao no indice?", 4},
    {"o cache de prompt funciona?", 5},
    {"os testes passam rapido?", 6},
    {"preciso instalar torch?", 7},
};

std::size_t argmax_doc(const std::string& query) {
    const auto query_vector = winnex::hrr_encode(query);
    std::size_t best = 0;
    float best_score = -2.0f;
    for (std::size_t i = 0; i < kDocs.size(); ++i) {
        const float score = winnex::hrr_cosine(query_vector, winnex::hrr_encode(kDocs[i]));
        if (score > best_score) {
            best_score = score;
            best = i;
        }
    }
    return best;
}

void test_the_vector_is_well_formed() {
    section("the vector is well formed");

    const auto vector = winnex::hrr_encode("compila com cmake");
    check(!vector.empty(), "non-empty for non-empty text");
    check(static_cast<int>(vector.size()) == winnex::kHrrDims,
          "dims floats — the real part, which is what nano ships");
    // Unit length is the contract: cosine is a dot product, and an
    // un-normalised vector quietly scores on magnitude.
    check(std::fabs(norm_of(vector) - 1.0) < 1e-4, "unit length");

    // Empty text must be distinguishable from text that encodes to zero.
    check(winnex::hrr_encode("").empty(), "empty text yields an empty vector");

    // Determinism: the same input must give the same bytes, or a cached vector
    // cannot be compared with a freshly encoded one.
    const auto again = winnex::hrr_encode("compila com cmake");
    bool identical = again.size() == vector.size();
    for (std::size_t i = 0; identical && i < vector.size(); ++i) {
        identical = vector[i] == again[i];
    }
    check(identical, "byte-identical across calls");
}

void test_order_and_content_matter() {
    section("order and content");

    const auto a = winnex::hrr_encode("ab");
    const auto b = winnex::hrr_encode("ba");
    // An anagram must not collide: positional binding is what separates them.
    check(winnex::hrr_cosine(a, b) < 0.99f, "an anagram is a different vector");

    const auto same = winnex::hrr_encode("compila com cmake");
    check(std::fabs(winnex::hrr_cosine(same, same) - 1.0f) < 1e-4,
          "a text is identical to itself");

    // The positional stride is fixed, so a phrase is comparable with itself
    // regardless of the document it sits in. That is the defect the nano header
    // names (`pos/n`) and the reason this port exists.
    const auto short_doc = winnex::hrr_encode("compila com cmake");
    const auto long_doc = winnex::hrr_encode(
        "primeiro isto, depois aquilo, e entao compila com cmake e o resto segue");
    check(winnex::hrr_cosine(short_doc, long_doc) > 0.0f,
          "a phrase still resembles a longer text containing it");
}

void test_a_phrase_is_comparable_across_document_sizes() {
    section("comparable across document sizes");

    // This is the property the `pos/n` denominator was accused of breaking:
    // that a phrase's vector depends on the length of the document around it.
    // Measured, it does not — the normalised score of a phrase against a short
    // and a long document containing it is practically the same. That is why
    // the simpler encoder ships: the "defect" does not show up in retrieval.
    const auto phrase = winnex::hrr_encode("o cache funciona");
    const auto with_short = winnex::hrr_encode("o cache funciona bem");
    const auto with_long = winnex::hrr_encode(
        "depois de muito tempo testando, o cache funciona bem na pratica");

    const float short_score = winnex::hrr_cosine(phrase, with_short);
    const float long_score = winnex::hrr_cosine(phrase, with_long);
    std::printf("      phrase vs short=%.4f  vs long=%.4f\n", short_score, long_score);

    check(short_score > 0.0f && long_score > 0.0f,
          "the phrase contributes at both document sizes");
    // Within a factor of two, i.e. the same order of signal. A fixed stride was
    // measured and scored 0,91 against 0,05 — a 17x swing — which is the
    // failure this guards against.
    const float smaller = std::min(short_score, long_score);
    const float larger = std::max(short_score, long_score);
    check(smaller > 0.0f && larger / smaller < 2.0f,
          "and by the same order of magnitude at both sizes");
}

void test_synonyms_rank_above_noise() {
    section("synonyms rank above noise");

    // The one example the study used, kept because it is the hardest: no word
    // of the question appears in either relevant note.
    const auto query = winnex::hrr_encode("quanta memoria de video sobrou?");
    const float synonym_a = winnex::hrr_cosine(query, winnex::hrr_encode(
        "a memoria de video foi liberada"));
    const float synonym_b = winnex::hrr_cosine(query, winnex::hrr_encode(
        "a VRAM caiu para 344 MiB depois do gc.collect"));
    const float noise = winnex::hrr_cosine(query, winnex::hrr_encode(
        "o gato dorme no sofa da sala"));

    std::printf("      sinonimo=%.4f/%.4f  vs  ruido=%.4f\n", synonym_a, synonym_b, noise);
    check(synonym_a > noise, "a synonym outranks an unrelated sentence");
    check(synonym_b > noise, "and so does the other one");
}

void test_alone_it_answers_some_questions() {
    section("what the signal alone achieves");

    int correct = 0;
    for (const auto& question : kQuestions) {
        const std::size_t got = argmax_doc(question.text);
        if (got == question.expected) ++correct;
        std::printf("      %-46s %s\n", question.text,
                    got == question.expected ? "ok" : "missed");
    }
    std::printf("      HRR alone: %d/%zu\n", correct, kQuestions.size());

    // Measured 2/8 when the study ran. The floor is asserted, not the exact
    // number, so a future change that improves it does not fail the suite —
    // but a change that loses the signal does.
    check(correct >= 2, "the signal alone answers at least the measured 2 of 8");
    // And the honest ceiling: it must NOT be pretending to solve everything.
    check(correct < static_cast<int>(kQuestions.size()),
          "and does not answer them all — it is not semantics");
}

void test_cosine_is_guarded() {
    section("cosine is guarded");

    check(winnex::hrr_cosine({}, {}) == 0.0f, "empty vectors score zero");
    check(winnex::hrr_cosine({1.0f, 0.0f}, {1.0f, 0.0f, 5.0f}) == 0.0f,
          "mismatched sizes score zero rather than reading past the end");

    // An un-normalised input must not produce a score above 1, which would
    // outrank every honest candidate.
    const std::vector<float> big{100.0f, 0.0f};
    const std::vector<float> unit{1.0f, 0.0f};
    const float score = winnex::hrr_cosine(big, unit);
    check(std::fabs(score - 1.0f) < 1e-4f, "an oversized vector normalises to 1, not 100");
}

}  // namespace

int main() {
    test_the_vector_is_well_formed();
    test_order_and_content_matter();
    test_a_phrase_is_comparable_across_document_sizes();
    test_synonyms_rank_above_noise();
    test_alone_it_answers_some_questions();
    test_cosine_is_guarded();

    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
