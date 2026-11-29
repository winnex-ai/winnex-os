// memory_index.hpp — the two signals, cached, additive, always both.
//
// WHY A CACHE AND NOT A RECOMPUTE
// -------------------------------
// `hrr_encode` costs 166 us for a 66-character note. Recomputing the spectral
// vector of 500 notes on every query is 83 ms — measured — which would make the
// memory block the slowest part of a turn. The vectors are stable (same text,
// same bytes), so they are computed once and kept.
//
// The cache lives next to the tier file (`.vec`) and is invalidated by the set
// of (timestamp, text) the tier currently holds. A note edited in place changes
// its timestamp or its text and the whole index is rebuilt; nothing is served
// against a stale vector.
//
// WHY THE SIGNALS ARE SUMMED AND NOT RANKED IN SEQUENCE
// ----------------------------------------------------
// Measured on the eight-question set: lexical alone 3/8, spectral alone 2/8,
// the two scores summed 6/8. No question was answered by both. They are
// orthogonal, so both always contribute — there is no "try one, fall back to
// the other" path, and therefore no state in which the agent silently gets the
// weaker signal.
//
// The combined score is `lexical + spectral`, each in [0,1]. The lexical term
// keeps its existing definition (overlap over query words, plus a small recency
// term); the spectral term is a cosine in [0,1] because the vectors are unit
// length and the encoder never produces a negative cosine for non-empty text.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_MEMORY_INDEX_HPP
#define WINNEX_MEMORY_INDEX_HPP

#include <cstddef>
#include <string>
#include <vector>

#include "winnex/hrr.hpp"
#include "winnex/memory.hpp"

namespace winnex {

//: How much the spectral signal contributes relative to the lexical one.
//
// Measured: 0,0 gives 4/8, 0,5 and 1,0 both give 6/8, 2,0 and 3,0 give 5/8. The
// optimum is a plateau, not a peak, which is why 1,0 is chosen — the middle of
// the flat region rather than a tuned point that a slightly different corpus
// would fall off.
constexpr double kSpectralWeight = 1.0;

// One entry with its spectral vector, and the cache identity that produced it.
struct IndexedEntry {
    MemoryEntry entry;
    std::vector<float> vector;
};

// The entries plus their vectors, in the order they were given.
struct MemoryIndex {
    std::vector<IndexedEntry> entries;
    //: True when the vectors came from the `.vec` file rather than being
    //: computed now. Reported so a caller can say whether the first query paid
    //: the cost — an honest number matters more than a hidden optimisation.
    bool loaded_from_cache = false;
    //: How many entries had to be encoded because the cache was missing or
    //: stale. Zero on a warm cache.
    std::size_t encoded = 0;
    //: Entries dropped because they would poison the index: empty text, text
    //: that encodes to a degenerate vector, or a vector that is not finite.
    //:
    //: WHY THIS IS COUNTED AND NOT SILENT: a NaN vector scores against nothing
    //: and sorts unpredictably, and a zero vector scores 0 against everything —
    //: both survive a "did the build work" check while making the ranking
    //: meaningless. `winnex-ai-normalize` calls this class of failure
    //: `dataset.nan` / `dataset.degenerate`; this is the same gate, twelve lines
    //: wide, at the point where the vector is born.
    std::size_t rejected = 0;
    //: Why the last rejection happened, for a caller that reports it.
    std::string last_rejection;
};

// Builds (or loads) the index for `entries`, caching beside `cache_path`.
//
// A cache that cannot be read, or whose identity does not match, is rebuilt
// rather than trusted: a stale vector would rank a note by text it no longer
// has.
MemoryIndex memory_index_for(const std::vector<MemoryEntry>& entries,
                             const std::string& cache_path);

// The spread of the relevance scores: the combined score of the best entry
// minus that of the entry at `depth`, over the entries that scored above zero.
//
// WHY THIS IS EXPOSED: it is the metric `winnex-ai-normalize` calls
// `embedding.resolution` — the gap between top-1 and the rest. Measured on this
// index: 0,33–0,52 across four questions, and every score distinct. The same
// metric on a quantized corpus collapses to 0,013 with all scores at ≈0,99 —
// the engine stays faithful to its input and the ordering after the first place
// stops being trustworthy. A gap that falls without the corpus changing is the
// signal that something between the text and the vector has degraded.
struct Resolution {
    std::size_t entries_scored = 0;   // entries with a combined score above zero
    double top_score = 0.0;
    double depth_score = 0.0;
    double gap = 0.0;                 // top_score - depth_score
    std::size_t distinct_scores = 0;  // how many different combined values
};

Resolution resolution_of(const MemoryIndex& index, const std::string& query,
                         std::size_t depth = 9);


// Ranks `entries` for `query` using both signals summed.
//
// This is the function the loop calls. The result is ordered best-first and
// carries the combined score, so a caller can log why a note was chosen.
struct ScoredEntry {
    const MemoryEntry* entry;
    double lexical = 0.0;
    double spectral = 0.0;
    double combined = 0.0;
};

std::vector<ScoredEntry> recall_ranked(const MemoryIndex& index, const std::string& query);

}  // namespace winnex

#endif  // WINNEX_MEMORY_INDEX_HPP
