// hrr.cpp — the spectral encode, matching the implementation already proven.
//
// MEASURED, AND A CORRECTION TO THIS FILE'S FIRST VERSION
// -------------------------------------------------------
// The first version of this file made two changes to winnex-nano's encoder,
// each justified by a defect the nano header itself documents. Both changes
// were measured on the eight-question set, and BOTH MADE RETRIEVAL WORSE:
//
//   variant              HRR alone   with lexical   synonyms above noise?
//   real   + pos/n  (nano)   2/8         6/8              yes   (0,194 vs 0,146)
//   real   + fixed stride    2/8         3/8              NO    (0,229 vs 0,342)
//   complex+ fixed stride    3/8         4/8              NO    (0,134 vs 0,246)
//   complex+ pos/n           2/8         5/8              yes   (0,124 vs 0,076)
//
// The nano encoder's two "defects" are real in the sense the header states —
// length coupling, and half the signal discarded — but they do not translate
// into worse ranking, and undoing them costs 3 of 8 questions. The safest
// implementation is therefore the one already in production, not the one that
// reads better on paper.
//
// On top-3 all four variants score 7/8, which is why this choice is not
// fragile: the agent reads the top of the list, and every variant puts the
// right note near it.
//
// The math, per Holographic Reduced Representations (Plate, 1995):
//
//   symbol for a byte    s(b)   = e^{i·2π·j·b/256}       j = mode (frequency)
//   positional binding   p(pos) = e^{i·2π·j·pos/n}       n = text length
//   binding              psi    = s(b)·p(pos)
//   aggregation          Z      = Σ over positions         (a coherent sum)
//
// A coherent sum conserves energy; a plain average cancels it — the defect the
// nano header records as measured ("mean norm -> 0 with random phases").
//
// BSL 1.1 | pay@winnex.ai

#include "winnex/hrr.hpp"

#include <cmath>

namespace winnex {
namespace {

constexpr double kPi = 3.14159265358979323846;

}  // namespace

std::vector<float> hrr_encode(const std::string& text, int dims) {
    if (text.empty() || dims <= 0) return {};

    const int D = dims;
    std::vector<double> real(static_cast<std::size_t>(D), 0.0);

    const double inverse_length = 1.0 / static_cast<double>(text.size());

    for (std::size_t pos = 0; pos < text.size(); ++pos) {
        const int byte = static_cast<int>(static_cast<unsigned char>(text[pos]));
        const double positional = static_cast<double>(pos) * inverse_length;
        for (int j = 0; j < D; ++j) {
            const double angle =
                2.0 * kPi * static_cast<double>(j) *
                (static_cast<double>(byte) / 256.0 + positional);
            real[static_cast<std::size_t>(j)] += std::cos(angle);
        }
    }

    // The real part only, scaled so the result does not depend on the length of
    // the document: `n` removes the growth of the sum, `sqrt(D)` normalises the
    // sum of D modes. Keeping the imaginary part as well was measured and
    // ranked worse (see the header); it is not carried here.
    const double scale =
        1.0 / (static_cast<double>(text.size()) * std::sqrt(static_cast<double>(D)));

    std::vector<float> out(static_cast<std::size_t>(D));
    double sum_squares = 0.0;
    for (int j = 0; j < D; ++j) {
        const double value = real[static_cast<std::size_t>(j)] * scale;
        out[static_cast<std::size_t>(j)] = static_cast<float>(value);
        sum_squares += value * value;
    }

    // Unit length is the contract the search relies on: cosine is a dot
    // product, so a vector that is not normalised quietly scores on magnitude.
    const double norm = std::sqrt(sum_squares);
    if (norm > 1e-12) {
        const double inverse = 1.0 / norm;
        for (float& value : out) value = static_cast<float>(value * inverse);
    }
    return out;
}

float hrr_cosine(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty() || a.size() != b.size()) return 0.0f;

    double dot = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        norm_a += static_cast<double>(a[i]) * a[i];
        norm_b += static_cast<double>(b[i]) * b[i];
    }
    if (norm_a <= 1e-12 || norm_b <= 1e-12) return 0.0f;

    // Normalising here rather than trusting the input: a vector read from a
    // cache written by another version could have any norm, and a score above 1
    // would silently outrank every honest candidate.
    return static_cast<float>(dot / (std::sqrt(norm_a) * std::sqrt(norm_b)));
}

}  // namespace winnex
