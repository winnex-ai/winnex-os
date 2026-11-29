// busca.cpp — ranking of attached material, with two methods.
//
// WHY TWO METHODS AND NOT ONE
// ---------------------------
// The engine already had a ranking that works: `lexical + 1.0 * spectral`, the
// same formula as memory_index.cpp, measured at 6/8 on a corpus of notes. It is
// cheap (microseconds) and needs no vectors — they are computed from the text
// itself by `hrr_encode`.
//
// Madhava is something else: vector search with a CAUCHY-SCHWARZ BOUND, where
// every excluded document carries the proof that it could not be in the top-K.
// It requires real vectors — a semantic encoder — and it costs more.
//
// Replacing one with the other would swap a method that works for another that
// solves a different problem. So both exist, and the client chooses.
//
// WHAT EACH ONE GUARANTEES
// ------------------------
//
//   padrao     — ranking by overlap and shape. Fast, dependency-free, NO
//                proof. Good for "which of my attachments talk about this?".
//
//   madhava    — ranking by cosine over supplied vectors, with a per-document
//                exhaustion proof. `bound_violations == 0` by construction.
//                Good for "prove that no relevant excerpt was left out".
//                Requires the caller to supply the vectors — the engine does
//                not invent them, because inventing them would be faking
//                semantics.
//
// WHY THE DEFAULT IS NOT MADHAVA
// ------------------------------
// Measured 2026-11-16: without a real encoder, Madhava receives vectors that
// carry no meaning, and the proof certifies a ranking devoid of sense. The
// notebook "semantica, cota, a prova e o erro de medicao" says the same about
// another corpus: the proof answers "was anything omitted?", not "was the right
// thing found?".
//
// So Madhava is OPT-IN. Whoever turns it on knows they have meaningful vectors,
// and gains the proof. Whoever does not stays on the method that does not
// promise what it cannot deliver.

#include "winnex/busca.hpp"

#include <algorithm>
#include <cctype>
#include <unordered_set>

namespace winnex {
namespace {

std::vector<std::string> words(const std::string& text) {
    std::vector<std::string> out;
    std::string current;
    for (char c : text) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (std::isalnum(u) || c == '_') {
            current.push_back(static_cast<char>(std::tolower(u)));
        } else if (!current.empty()) {
            if (current.size() >= 2) out.push_back(current);
            current.clear();
        }
    }
    if (current.size() >= 2) out.push_back(current);
    return out;
}

}  // namespace

const char* nome_do_metodo(MetodoBusca m) {
    switch (m) {
        case MetodoBusca::Padrao:  return "padrao";
        case MetodoBusca::Madhava: return "madhava";
    }
    return "padrao";
}

MetodoBusca metodo_por_nome(const std::string& nome) {
    if (nome == "madhava" || nome == "audit") return MetodoBusca::Madhava;
    return MetodoBusca::Padrao;
}

// -------------------------------------------------------------------------
// THE DEFAULT METHOD — what already existed, with the same formula
// -------------------------------------------------------------------------
// `lexical + kSpectralWeight * spectral` over name + type + extracted text.
// This is what runs today and keeps running when the client asks for nothing
// else.
std::vector<ResultadoBusca> buscar_padrao(const std::vector<DocumentoBusca>& docs,
                                          const std::string& pergunta) {
    std::vector<ResultadoBusca> out;
    if (docs.empty() || pergunta.empty()) return out;

    const auto query = words(pergunta);
    std::size_t useful = 0;
    for (const auto& q : query) if (!empty_word(q)) useful++;

    for (const auto& doc : docs) {
        const auto target = words(doc.texto);
        std::size_t hits = 0;
        for (const auto& q : query) {
            if (empty_word(q)) continue;
            for (const auto& w : target) {
                const std::size_t n = std::min(q.size(), w.size());
                if (q == w || (n >= 4 && q.compare(0, n, w, 0, n) == 0)) {
                    hits++;
                    break;
                }
            }
        }
        ResultadoBusca r;
        r.indice = doc.indice;
        r.lexical = useful ? static_cast<double>(hits) / static_cast<double>(useful) : 0.0;
        r.spectral = doc.espectral;
        r.pontuacao = r.lexical + kSpectralWeightSimbolico * r.spectral;
        r.provado = false;
        out.push_back(r);
    }

    std::sort(out.begin(), out.end(),
              [](const ResultadoBusca& a, const ResultadoBusca& b) {
                  return a.pontuacao > b.pontuacao;
              });
    return out;
}

}  // namespace winnex
