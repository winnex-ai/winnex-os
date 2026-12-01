// memory_index.cpp — cache the spectral vectors, sum the two scores.
//
// THE CACHE FORMAT is a small header and a flat float array, deliberately
// boring: it is written by this binary and read by this binary, and a format
// that needs a parser is a format that fails at the worst moment.
//
//   line 1: WNNXVEC1 <dims> <count> <identity>
//   line 2..: <identity-of-entry> then <dims> floats, one entry per line
//
// The identity of an entry is (timestamp, text) hashed. If any entry's identity
// changed — edited note, new note, removed note — the cached file does not
// match and the index is rebuilt. Partial invalidation is not attempted: notes
// are hundreds, encoding them all is 83 ms once, and a partial cache is a
// correctness risk for a latency gain nobody would notice.
//
// BSL 1.1 | pay@winnex.ai

#include "winnex/memory_index.hpp"

#include <cstdint>   // std::uint64_t: explicito, nao herdado de outro header
#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>
#include <cstdio>
#include <fstream>

#include "winnex/memory.hpp"   // words_of lives here, via the internal header below

namespace winnex {
namespace {

// FNV-1a over the identity string. Not cryptographic: it distinguishes states
// of one cache file, it does not resist an adversary who can write the file.
std::uint64_t hash_text(const std::string& text) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (unsigned char character : text) {
        hash ^= character;
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::string identity_of(const MemoryEntry& entry) {
    // Timestamp with enough precision to catch an in-place edit, plus the text
    // itself: a note rewritten at the same second still changes.
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.6f|", entry.timestamp);
    return std::string(buffer) + entry.text;
}

std::string fingerprint(const std::vector<MemoryEntry>& entries) {
    std::uint64_t rolling = 1469598103934665603ULL;
    for (const auto& entry : entries) {
        const std::uint64_t one = hash_text(identity_of(entry));
        rolling ^= one;
        rolling *= 1099511628211ULL;
    }
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%016llx",
                  static_cast<unsigned long long>(rolling));
    return buffer;
}

// WHICH ENCODER PRODUCED THESE VECTORS.
//
// The cache identity above covers the TEXT: edit a note and the fingerprint
// changes. It says nothing about the FUNCTION that turned the text into the
// vector. If `hrr_encode` ever changes — a different dimension, a fixed
// positional stride instead of `pos/n`, the imaginary part added back — the
// cache key stays the same while the new vectors become incomparable with the
// old ones, and the ranking degrades with no error anywhere.
//
// `winnex-ai-normalize` names this class `embedding.provider_drift` and gives
// it a fingerprint of its own: same provider, space moved. This is that
// fingerprint, kept deliberately small: the name of the encoder, its dimension,
// and one probe vector encoded here. The probe catches a change to the math
// that the two constants would miss — a different normalisation, a different
// aggregation order.
//
// A mismatch invalidates the cache. That is the whole mechanism, and it costs
// one encode per index build (~166 us).
std::string encoder_fingerprint() {
    static const char* kName = "hrr-real-posn-v1";
    // A fixed probe, short enough to be cheap and structured enough that a
    // change in the aggregation shows up in more than one dimension.
    const std::vector<float> probe = hrr_encode("winnex encoder probe 12345", kHrrDims);
    std::uint64_t hash = 1469598103934665603ULL;
    for (char character : std::string(kName)) {
        hash ^= static_cast<unsigned char>(character);
        hash *= 1099511628211ULL;
    }
    hash ^= static_cast<std::uint64_t>(kHrrDims);
    hash *= 1099511628211ULL;
    // Quantised to 1e-4 before hashing: the last bits of a float can differ
    // between compilers and optimisation levels without the encoder having
    // changed, and a cache that invalidates on a rebuild is not a cache.
    for (float value : probe) {
        const long long quantised = static_cast<long long>(value * 10000.0f);
        hash ^= static_cast<std::uint64_t>(quantised);
        hash *= 1099511628211ULL;
    }
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%016llx",
                  static_cast<unsigned long long>(hash));
    return buffer;
}

// The words of a note, for the lexical term. Same splitting rule as the engine's
// recall: alphanumerics, lowercased, at least two characters.
std::vector<std::string> split_words(const std::string& text) {
    std::vector<std::string> out;
    std::string current;
    for (unsigned char character : text) {
        if (std::isalnum(character) != 0) {
            current += static_cast<char>(std::tolower(character));
        } else {
            if (current.size() > 1) out.push_back(current);
            current.clear();
        }
    }
    if (current.size() > 1) out.push_back(current);
    return out;
}

// A shared prefix of at least four characters counts as the same word. This is
// the rule memory.cpp uses and the reason `compilar` finds a note saying
// `compila`; keeping it identical means the two signals measure what they
// measured when the numbers were taken.
bool same_word(const std::string& a, const std::string& b) {
    if (a == b) return true;
    const std::string& shorter = a.size() <= b.size() ? a : b;
    const std::string& longer = a.size() <= b.size() ? b : a;
    if (shorter.size() < 4) return false;
    return longer.compare(0, shorter.size(), shorter) == 0;
}

double lexical_score(const std::vector<std::string>& query_words,
                     const std::string& note) {
    if (query_words.empty()) return 0.0;
    const std::vector<std::string> note_words = split_words(note);
    if (note_words.empty()) return 0.0;

    std::size_t hits = 0;
    for (const auto& word : query_words) {
        for (const auto& present : note_words) {
            if (same_word(word, present)) {
                ++hits;
                break;
            }
        }
    }
    return static_cast<double>(hits) / static_cast<double>(query_words.size());
}

// The vectors are written as BINARY floats, not as text.
//
// MEASURED MISTAKE, corrected: the first version wrote them with `<<` as
// decimal, which does not round-trip a float exactly. The loaded vector
// differed in the last bits, which was enough to change the order of two notes
// whose scores were close — measured, a warm index ranked differently from a
// cold one. A cache that changes the answer is not a cache.
//
// The identity still lives in a text header, where being human-readable is
// worth more than the bytes: it is what a person inspects when a cache is
// suspected of being stale.
bool write_cache(const std::string& path, const std::vector<IndexedEntry>& entries,
                 const std::string& identity) {
    if (path.empty()) return false;

    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) return false;

    output << "WNNXVEC2 " << kHrrDims << " " << entries.size() << " " << identity << "\n";
    for (const auto& item : entries) {
        if (static_cast<int>(item.vector.size()) != kHrrDims) return false;
        output.write(reinterpret_cast<const char*>(item.vector.data()),
                     static_cast<std::streamsize>(sizeof(float) * item.vector.size()));
    }
    output.flush();
    return static_cast<bool>(output);
}

bool read_cache(const std::string& path, const std::string& identity,
                std::vector<IndexedEntry>* out) {
    if (path.empty()) return false;
    std::ifstream input(path, std::ios::binary);
    if (!input) return false;

    std::string magic;
    int dims = 0;
    std::size_t count = 0;
    std::string cached_identity;
    if (!(input >> magic >> dims >> count >> cached_identity)) return false;
    if (magic != "WNNXVEC2" || dims != kHrrDims) return false;
    // The whole point of the identity: a cache for a different set of notes is
    // not reused, because a stale vector would rank a note by text it no longer
    // has.
    if (cached_identity != identity) return false;

    // The header ends at the newline that follows the identity; the floats start
    // immediately after it.
    char newline = 0;
    input.get(newline);
    if (newline != '\n') return false;

    std::vector<IndexedEntry> loaded;
    loaded.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        IndexedEntry item;
        item.vector.resize(kHrrDims);
        input.read(reinterpret_cast<char*>(item.vector.data()),
                   static_cast<std::streamsize>(sizeof(float) * kHrrDims));
        if (input.gcount() != static_cast<std::streamsize>(sizeof(float) * kHrrDims)) {
            return false;
        }
        loaded.push_back(std::move(item));
    }

    *out = std::move(loaded);
    return true;
}

// A vector is usable when it is non-empty, finite, and not degenerate.
//
// WHY: a NaN score compares false against everything, so `std::sort` leaves it
// wherever the comparison happened to put it — the ranking is not wrong in a
// way anyone can see, it is arbitrary. A zero vector scores 0 against every
// query, which is indistinguishable from "irrelevant" and quietly consumes a
// slot the top-k should have given to a relevant note.
//
// `winnex-ai-normalize` calls these classes `dataset.nan` and
// `dataset.degenerate` and gates the corpus on them before it reaches the
// engine. This index is not the Madhava, but the failure is the same, so the
// gate is the same — applied where the vector is born.
bool vector_is_usable(const std::vector<float>& vector, std::string* why) {
    if (vector.empty()) {
        if (why) *why = "empty text encodes to an empty vector";
        return false;
    }
    double sum_squares = 0.0;
    for (float value : vector) {
        if (!std::isfinite(value)) {
            if (why) *why = "vector contains NaN or inf";
            return false;
        }
        sum_squares += static_cast<double>(value) * value;
    }
    // The encoder normalises to unit length; anything far from it means the
    // text produced no signal at all.
    if (sum_squares <= 1e-12) {
        if (why) *why = "vector has zero norm (degenerate text)";
        return false;
    }
    return true;
}

// Whether the TEXT carries anything, independent of what the encoder does with
// it.
//
// MEASURED MISTAKE, corrected: the first version of this gate checked only the
// vector, and a note of three spaces passed — `hrr_encode("   ")` is a
// perfectly well-formed unit vector, because the encoder faithfully encodes
// three space characters. A zero vector was never the failure mode; the failure
// is a note that has no word in it. Checking the text is the check that matches
// the intent, and it is what `remember()` already refuses at write time — this
// catches the notes that were written before that rule existed, or by hand.
bool text_has_content(const std::string& text) {
    for (unsigned char character : text) {
        // A letter or a digit, in any alphabet the byte range can carry. Space,
        // tab, newline and punctuation alone are not a memory.
        if (std::isalnum(character) != 0) return true;
        // Bytes above ASCII count: a note in a non-Latin script has no
        // `isalnum` classification in the C locale, and rejecting it would be a
        // silent refusal to store a whole language.
        if (character >= 0x80) return true;
    }
    return false;
}

}  // namespace

MemoryIndex memory_index_for(const std::vector<MemoryEntry>& entries,
                             const std::string& cache_path) {
    MemoryIndex index;

    // VALIDATE BEFORE INDEXING, not after the ranking looks strange.
    //
    // The bad entries are removed here rather than filtered at query time, for
    // one reason: they must not take part in the cache identity either. A note
    // made of spaces is stable text, so it would keep matching the same cache
    // forever while contributing a zero vector every turn.
    std::vector<MemoryEntry> usable;
    usable.reserve(entries.size());
    for (const auto& entry : entries) {
        if (!text_has_content(entry.text)) {
            ++index.rejected;
            index.last_rejection = "text has no word in it (spaces or punctuation only)";
            continue;
        }
        std::string why;
        const std::vector<float> vector = hrr_encode(entry.text);
        if (!vector_is_usable(vector, &why)) {
            ++index.rejected;
            index.last_rejection = why;
            continue;
        }
        usable.push_back(entry);
    }

    // The identity covers the text AND the encoder. The second half is what
    // makes a change to hrr_encode invalidate the cache instead of silently
    // mixing incomparable vectors.
    const std::string identity = fingerprint(usable) + "-" + encoder_fingerprint();

    std::vector<IndexedEntry> cached;
    if (read_cache(cache_path, identity, &cached) && cached.size() == usable.size()) {
        // The vectors are keyed to this exact set of notes; attach the entries
        // the caller holds, so nothing served comes from a different read.
        index.entries.reserve(usable.size());
        for (std::size_t i = 0; i < usable.size(); ++i) {
            IndexedEntry item;
            item.entry = usable[i];
            item.vector = std::move(cached[i].vector);
            index.entries.push_back(std::move(item));
        }
        index.loaded_from_cache = true;
        return index;
    }

    index.entries.reserve(usable.size());
    for (const auto& entry : usable) {
        IndexedEntry item;
        item.entry = entry;
        item.vector = hrr_encode(entry.text);
        index.entries.push_back(std::move(item));
        ++index.encoded;
    }

    // A cache that cannot be written is not an error: the next run pays the
    // 83 ms again. Failing the query because a file could not be written would
    // turn an optimisation into a dependency.
    write_cache(cache_path, index.entries, identity);
    index.loaded_from_cache = false;
    return index;
}

Resolution resolution_of(const MemoryIndex& index, const std::string& query,
                         std::size_t depth) {
    Resolution out;
    const std::vector<ScoredEntry> ranked = recall_ranked(index, query);
    if (ranked.empty()) return out;

    // Only entries that scored something. An entry with a combined score of
    // zero shares no word and no shape with the query; counting it would make
    // the gap look large on a corpus where almost nothing is relevant, which is
    // the opposite of what the metric is for.
    std::vector<double> scored;
    for (const auto& row : ranked) {
        if (row.combined > 0.0) scored.push_back(row.combined);
    }
    out.entries_scored = scored.size();
    if (scored.empty()) return out;

    out.top_score = scored.front();
    const std::size_t at = std::min(depth, scored.size() - 1);
    out.depth_score = scored[at];
    out.gap = out.top_score - out.depth_score;

    // How many different values appear among the scored entries. A corpus that
    // has been quantized to a coarse grid reports few distinct values with a
    // tiny gap — that pair is the signature the normalize package flags as
    // `embedding.resolution`.
    std::size_t distinct = 1;
    for (std::size_t i = 1; i < scored.size(); ++i) {
        if (scored[i] != scored[i - 1]) ++distinct;
    }
    out.distinct_scores = distinct;
    return out;
}

std::vector<ScoredEntry> recall_ranked(const MemoryIndex& index, const std::string& query) {
    std::vector<ScoredEntry> scored;
    if (query.empty() || index.entries.empty()) return scored;

    const std::vector<std::string> query_words = split_words(query);
    const std::vector<float> query_vector = hrr_encode(query);

    scored.reserve(index.entries.size());
    for (const auto& item : index.entries) {
        ScoredEntry row;
        row.entry = &item.entry;
        row.lexical = lexical_score(query_words, item.entry.text);
        // Both signals always run. There is no branch in which one of them is
        // skipped, so there is no state in which the agent gets the weaker one
        // without knowing.
        row.spectral = static_cast<double>(hrr_cosine(query_vector, item.vector));
        // O DEGRAU ENTRA NO PRODUTO, não no desempate.
        //
        // MEDIDO 2026-12-01: o comentário do `sort` prometia "then by tier" e
        // o código desempatava por data — o degrau não pesava nada. Ver a nota
        // de `peso_do_degrau` (memory_index.hpp) para o porquê de o fator ser
        // multiplicativo: um desempate só age quando dois números coincidem, e
        // uma nota de sessão recém-escrita coincidia com tudo.
        row.combined = (row.lexical + kSpectralWeight * row.spectral) *
                       peso_do_degrau(item.entry.tier);
        scored.push_back(row);
    }

    std::sort(scored.begin(), scored.end(), [](const ScoredEntry& a, const ScoredEntry& b) {
        if (a.combined != b.combined) return a.combined > b.combined;
        // A tie is broken by the lexical term, then by recency.
        //
        // The tier is NOT here any more: it multiplies `combined` above, where
        // it can actually change the order. A tiebreak only acts when two
        // numbers coincide — which was why a session note written two seconds
        // ago beat the owner's preference written two months ago.
        if (a.lexical != b.lexical) return a.lexical > b.lexical;
        return a.entry->timestamp > b.entry->timestamp;
    });
    return scored;
}

}  // namespace winnex
