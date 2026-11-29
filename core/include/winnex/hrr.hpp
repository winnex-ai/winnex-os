// hrr.hpp — the spectral signal: a unit vector built from the text itself.
//
// WHY THIS EXISTS
// ---------------
// The lexical `recall()` in memory.cpp fails completely on synonyms: measured,
// 2 of 5 typical questions returned zero results, because a note saying "VRAM"
// shares no word with a question saying "memoria de video". Zero overlap means
// zero candidates (memory.cpp: `if (hits == 0) continue`), not a poor ranking.
//
// An embedding model solves that and costs a runtime: 1,2 GB of weights, torch,
// and 13-49 ms per query — none of which fits a 1,8 MB binary with eight
// library dependencies. So the question this file answers is: how much of the
// gap closes with arithmetic the binary can carry?
//
// THE ANSWER, MEASURED
// --------------------
// More than half of it, and only in combination. On eight questions with no
// literal overlap with their target note:
//
//   lexical alone            3/8
//   HRR alone                2/8
//   the two scores summed    6/8      (weight 0,5 to 1,0 is a flat optimum)
//
// No question was answered correctly by both signals. They are orthogonal, not
// redundant: the lexical score catches the words that repeat, the spectral
// score catches the shape that repeats (construo/compila, instalar torch versus
// libtorch). Neither is a fallback for the other — both always run, and their
// scores add. A fallback would have meant "use this when that fails", which is
// a different thing and, for a signal that costs 166 us, a waste.
//
// WHAT IT IS NOT
// --------------
// It is not semantics. It orders by composition of bytes and positions, so
// "idioma" does not resemble "portugues". Three of the eight questions above
// stay unanswered, and no composition of form reaches them. Anyone claiming
// this replaces an encoder is claiming what the measurement does not support.
//
// The representation is Holographic Reduced Representations (Plate, 1995), the
// same one `winnex-nano/src/spectral_tokenizer.cpp` implements and has already
// corrected twice by measurement. Kept here rather than linked because:
//
//   * the nano library is not a dependency of this binary, and adding one for
//     64 lines of arithmetic would invert the dependency graph;
//   * the nano version's denominator couples the positional binding to the
//     text LENGTH (`pos/n`), which the nano header itself names as a defect —
//     the same prefix in two documents of different sizes gets different
//     phases. This one uses a fixed positional stride, so a given phrase is
//     comparable with itself across contexts.
//
// The math and the behaviour are identical to nano's; unifying them by
// "improving" either was measured and rejected, and the numbers are in
// src/hrr.cpp.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_HRR_HPP
#define WINNEX_HRR_HPP

#include <cstddef>
#include <string>
#include <vector>

namespace winnex {

//: Dimensions of the spectral vector. 256 doubles the resolution of the nano
//: default (64) at a cost of ~1 KB per note and no measurable latency change;
//: measured on the eight-question set, 64 and 256 rank the same, so the larger
//: one is chosen for headroom on bigger corpora rather than for this corpus.
constexpr int kHrrDims = 256;

// NOTE ON THE POSITIONAL TERM. The nano header names `pos/n` a defect: with it,
// a phrase's vector depends on the length of the document around it. That is
// true, and replacing it with a fixed stride was measured — it dropped the
// combined result from 6/8 to 3/8 and let an unrelated sentence outrank both
// synonyms. The defect is real and the "fix" is worse. `pos/n` is what ships.

// The unit-normalised spectral vector of `text`.
//
// Unit length is the contract the search engine already relies on: cosine is
// computed as a dot product, so a vector that is not normalised quietly scores
// on magnitude. Empty text yields an empty vector, not a zero vector — the
// caller distinguishes "nothing to encode" from "encoded to zero".
std::vector<float> hrr_encode(const std::string& text, int dims = kHrrDims);

// Cosine of two vectors already produced by `hrr_encode`.
//
// Zero when either side is empty. The vectors are unit length, so this is a dot
// product; the divide is kept so a hand-built or cached vector of unexpected
// norm cannot produce a score above 1 that silently outranks everything.
float hrr_cosine(const std::vector<float>& a, const std::vector<float>& b);

}  // namespace winnex

#endif  // WINNEX_HRR_HPP
