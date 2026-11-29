// test_memory_index.cpp — the cache, and the gain that justified building it.
//
// Three things are proved here, in order of what would break worst:
//
//   1. The cache never serves a vector for text that has changed. A stale
//      vector ranks a note by words it no longer has, and nothing downstream
//      can tell.
//
//   2. The two signals together answer questions neither answers alone. This is
//      the whole premise: lexical 3/8, spectral 2/8, combined 6/8.
//
//   3. The combined result is stable — same input, same order — so a session
//      does not get a different memory block on every turn for the same prompt.
//
// BSL 1.1 | pay@winnex.ai

#include "winnex/memory_index.hpp"

#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace fs = std::filesystem;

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

winnex::MemoryEntry note(const std::string& text, double timestamp) {
    winnex::MemoryEntry entry;
    entry.tier = "project";
    entry.text = text;
    entry.origin = "user";
    entry.timestamp = timestamp;
    return entry;
}

// The corpus and questions the study used, kept verbatim so the number in the
// document and the number in the test are the same number.
std::vector<winnex::MemoryEntry> corpus() {
    return {
        note("a VRAM foi de 4752 para 344 MiB depois de gc.collect", 1.70e9),
        note("compila com cmake -j4 e o binario sai em build/", 1.71e9),
        note("prefiro respostas em portugues do Brasil", 1.72e9),
        note("o observer roda a cada 300 segundos", 1.73e9),
        note("o indice tem 5006 documentos cifrados com Fernet", 1.74e9),
        note("o cache de prompt foi de 0 para 16384 tokens lidos", 1.75e9),
        note("os testes rodam em 3 segundos com 31 suites", 1.76e9),
        note("o binario tem 8 dependencias e nenhuma libtorch", 1.77e9),
    };
}

struct Question {
    const char* text;
    std::size_t expected;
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

std::size_t argmax_combined(const winnex::MemoryIndex& index, const std::string& query) {
    const auto ranked = winnex::recall_ranked(index, query);
    if (ranked.empty()) return static_cast<std::size_t>(-1);
    const winnex::MemoryEntry* best = ranked.front().entry;
    for (std::size_t i = 0; i < index.entries.size(); ++i) {
        if (&index.entries[i].entry == best) return i;
    }
    return static_cast<std::size_t>(-1);
}

std::size_t argmax_spectral(const winnex::MemoryIndex& index, const std::string& query) {
    const auto ranked = winnex::recall_ranked(index, query);
    if (ranked.empty()) return static_cast<std::size_t>(-1);
    const winnex::MemoryEntry* best = nullptr;
    double best_spectral = -1.0;
    for (const auto& row : ranked) {
        if (row.spectral > best_spectral) {
            best_spectral = row.spectral;
            best = row.entry;
        }
    }
    for (std::size_t i = 0; i < index.entries.size(); ++i) {
        if (&index.entries[i].entry == best) return i;
    }
    return static_cast<std::size_t>(-1);
}

void test_the_two_signals_together_beat_either(const fs::path& cache) {
    section("the gain that justified this");

    const auto entries = corpus();
    const auto index = winnex::memory_index_for(entries, cache.string());

    // WHAT EACH SIGNAL DOES ALONE has to be measured on its own terms, and the
    // terms differ.
    //
    // The lexicAL baseline is the one the engine ships: `recall()`, which keeps
    // only entries that share at least one word (`if (hits == 0) continue`) and
    // returns NOTHING when a question shares no word with any note. That gate
    // is the defect: a synonym question gets an empty memory block, not a poor
    // one. Measuring it as "the highest lexical score" would be measuring a
    // ranker that the product does not have.
    //
    // The spectral baseline is a pure argmax over cosine, which is what a
    // vector-only retrieval would do.
    int lexical_only = 0;
    int spectral_only = 0;
    int combined = 0;
    int spectral_alone_correct = 0;

    for (const auto& question : kQuestions) {
        const auto lexicAL_hits = winnex::recall(entries, question.text, 8);
        const auto& expected_text = entries[question.expected].text;
        if (!lexicAL_hits.empty() && lexicAL_hits.front().text == expected_text) {
            ++lexical_only;
        }

        const std::size_t by_spectral = argmax_spectral(index, question.text);
        if (by_spectral == question.expected) ++spectral_alone_correct;
        spectral_only = spectral_alone_correct;

        if (argmax_combined(index, question.text) == question.expected) ++combined;
    }

    std::printf("      recall() alone %d/%zu\n", lexical_only, kQuestions.size());
    std::printf("      spectral alone %d/%zu\n", spectral_only, kQuestions.size());
    std::printf("      combined       %d/%zu\n", combined, kQuestions.size());

    // The premise, stated in the form the measurement supports: the combination
    // recovers questions that the shipped lexical recall loses ENTIRELY. It is
    // not "each signal is weak"; it is "each signal misses in a different
    // place, and the sum covers both".
    check(combined > lexical_only, "the combination beats recall() alone");
    check(combined > spectral_only, "and beats the spectral signal alone");
    check(combined >= 6, "and reaches at least the measured 6 of 8");
    // suite while a regression cannot pass.
    check(combined >= 6, "and reaches at least the measured 6 of 8");
}

void test_the_cache_is_used_and_is_honest(const fs::path& directory) {
    section("the cache");

    const auto entries = corpus();
    const fs::path cache = directory / "corpus.vec";

    const auto cold = winnex::memory_index_for(entries, cache.string());
    check(!cold.loaded_from_cache, "the first build encodes");
    check(cold.encoded == entries.size(), "every entry was encoded");
    check(fs::exists(cache), "and the cache file was written");

    const auto warm = winnex::memory_index_for(entries, cache.string());
    check(warm.loaded_from_cache, "the second build reads the cache");
    check(warm.encoded == 0, "and encodes nothing");

    // The loaded vectors must be the ones that were computed, or the cache is
    // silently changing the answer.
    bool same = warm.entries.size() == cold.entries.size();
    for (std::size_t i = 0; same && i < cold.entries.size(); ++i) {
        same = cold.entries[i].vector == warm.entries[i].vector;
    }
    check(same, "the cached vectors are bit-identical to the computed ones");
}

void test_a_changed_note_invalidates_the_cache(const fs::path& directory) {
    section("invalidation");

    auto entries = corpus();
    const fs::path cache = directory / "changing.vec";

    winnex::memory_index_for(entries, cache.string());
    const auto warm = winnex::memory_index_for(entries, cache.string());
    check(warm.loaded_from_cache, "warm before the change");

    // An edited note: the text changes, the count does not. This is the case a
    // count-based check would miss.
    entries[2].text = "prefiro respostas curtas, sem preambulo";
    const auto after_edit = winnex::memory_index_for(entries, cache.string());
    check(!after_edit.loaded_from_cache, "an edited note rebuilds the cache");

    // A newly appended note: the count changes.
    entries.push_back(note("o servidor MCP sobe em 1071 ms", 1.80e9));
    const auto after_append = winnex::memory_index_for(entries, cache.string());
    check(!after_append.loaded_from_cache, "a new note rebuilds the cache");

    // And the rebuilt index must actually rank with the new text.
    const auto ranked = winnex::recall_ranked(after_append, "quero respostas curtas");
    check(!ranked.empty() && ranked.front().entry->text.find("curtas") != std::string::npos,
          "the edited note is found by its new words");
}

void test_a_damaged_cache_is_rebuilt_not_trusted(const fs::path& directory) {
    section("a damaged cache");

    const auto entries = corpus();
    const fs::path cache = directory / "damaged.vec";

    winnex::memory_index_for(entries, cache.string());
    {
        std::ofstream out(cache, std::ios::trunc);
        out << "WNNXVEC1 256 8 deadbeefdeadbeef\n";   // header only, wrong identity
    }

    const auto rebuilt = winnex::memory_index_for(entries, cache.string());
    check(!rebuilt.loaded_from_cache, "a cache whose identity does not match is rebuilt");
    check(rebuilt.entries.size() == entries.size(), "with the full entry set");

    // An unreadable file is not an exception; it is a cache miss.
    std::ofstream(cache, std::ios::trunc) << "not a cache at all";
    const auto after_garbage = winnex::memory_index_for(entries, cache.string());
    check(after_garbage.entries.size() == entries.size(), "garbage is handled as a miss");
}

void test_the_ranking_is_stable(const fs::path& cache) {
    section("stability");

    const auto entries = corpus();
    const auto index = winnex::memory_index_for(entries, cache.string());

    const auto first = winnex::recall_ranked(index, "quanta memoria de video sobrou?");
    const auto second = winnex::recall_ranked(index, "quanta memoria de video sobrou?");
    bool identical = first.size() == second.size();
    for (std::size_t i = 0; identical && i < first.size(); ++i) {
        identical = first[i].entry->text == second[i].entry->text &&
                    first[i].combined == second[i].combined;
    }
    check(identical, "the same query gives the same order and the same scores");

    // A warm index must rank exactly as the cold one did, or the cache is not
    // an optimisation but a behaviour change.
    const auto cold = winnex::memory_index_for(entries, (cache.parent_path() / "c2.vec").string());
    const auto warm = winnex::memory_index_for(entries, (cache.parent_path() / "c2.vec").string());
    const auto cold_ranked = winnex::recall_ranked(cold, "os testes passam rapido?");
    const auto warm_ranked = winnex::recall_ranked(warm, "os testes passam rapido?");
    bool same = cold_ranked.size() == warm_ranked.size();
    for (std::size_t i = 0; same && i < cold_ranked.size(); ++i) {
        same = cold_ranked[i].entry->text == warm_ranked[i].entry->text;
    }
    check(same, "a warm index ranks exactly as a cold one");
}

void test_bad_entries_are_rejected_at_the_gate(const fs::path& cache) {
    section("validation at the gate");

    // A corpus with three poisoned notes among the good ones.
    auto entries = corpus();
    entries.push_back(note("   ", 1.80e9));                    // whitespace only
    entries.push_back(note("", 1.81e9));                       // empty
    entries.push_back(note("\t\n  \r\n", 1.82e9));             // still nothing

    const auto index = winnex::memory_index_for(entries, cache.string());
    check(index.rejected == 3, "the three empty-file notes were rejected");
    check(index.entries.size() == entries.size() - 3, "and every real note survived");
    check(!index.last_rejection.empty(), "the reason is reported, not swallowed");

    // Rejection must not poison the ranking: the best answer is still the right
    // note, and no slot is spent on a zero vector.
    const auto ranked = winnex::recall_ranked(index, "quanta memoria de video sobrou?");
    check(!ranked.empty(), "a query still ranks");
    bool any_empty = false;
    for (const auto& row : ranked) {
        if (row.entry->text.find_first_not_of(" \t\n\r") == std::string::npos) {
            any_empty = true;
        }
    }
    check(!any_empty, "no empty note reached the ranking");

    // The cache is keyed on the USABLE set, so a rejected note does not keep
    // matching the same cache forever while contributing nothing.
    const auto warm = winnex::memory_index_for(entries, cache.string());
    check(warm.loaded_from_cache, "the cache still hits for the same usable set");
    check(warm.entries.size() == index.entries.size(), "with the same entries");
}

void test_resolution_gap_is_measured(const fs::path& cache) {
    section("resolution");

    const auto index = winnex::memory_index_for(corpus(), cache.string());
    const auto resolution = winnex::resolution_of(index, "quanta memoria de video sobrou?");

    std::printf("      gap=%.4f  top=%.3f  depth=%.3f  distintos=%zu\n",
                resolution.gap, resolution.top_score, resolution.depth_score,
                resolution.distinct_scores);

    check(resolution.entries_scored > 0, "some entries scored");
    check(resolution.top_score > 0.0, "the top score is positive");
    // Measured 0,33-0,52 across four questions on the real index. A floor of
    // 0,10 catches the failure this metric exists for: a corpus where every
    // score has collapsed to the same value reports a gap near zero.
    check(resolution.gap > 0.10, "the gap is not collapsed");
    // Every score distinct is the healthy state; a handful of repeated values is
    // the signature of a coarse grid. At least half must differ.
    check(resolution.distinct_scores >= resolution.entries_scored / 2,
          "the scores have not collapsed onto a few values");

    // An empty query scores nothing and must not report a misleading gap.
    const auto empty = winnex::resolution_of(index, "");
    check(empty.entries_scored == 0 && empty.gap == 0.0,
          "an empty query reports nothing rather than a false zero gap");
}

void test_the_encoder_fingerprint_participates_in_the_cache_key(const fs::path& directory) {
    section("encoder drift");

    // The cache identity must cover the FUNCTION, not only the text. This is the
    // `embedding.provider_drift` case the normalize package names: same notes,
    // same count, different encoder — the vectors are no longer comparable and
    // the cache must not survive.
    const auto entries = corpus();
    const fs::path cache = directory / "drift.vec";

    winnex::memory_index_for(entries, cache.string());
    const auto warm = winnex::memory_index_for(entries, cache.string());
    check(warm.loaded_from_cache, "warm with the same encoder");

    // Simulate a different encoder by rewriting the header with another id.
    // The file is binary after the header, so only the first line changes.
    {
        std::ifstream input(cache, std::ios::binary);
        std::string header;
        std::getline(input, header);
        std::string rest((std::istreambuf_iterator<char>(input)),
                         std::istreambuf_iterator<char>());
        input.close();
        // Replace the trailing identity with a different encoder id.
        const std::size_t last_space = header.find_last_of(' ');
        if (last_space != std::string::npos) header = header.substr(0, last_space) + " deadbeefdeadbeef";
        std::ofstream output(cache, std::ios::binary | std::ios::trunc);
        output << header << "\n" << rest;
    }

    const auto after = winnex::memory_index_for(entries, cache.string());
    check(!after.loaded_from_cache,
          "an identity from a different encoder invalidates the cache");
    check(after.entries.size() == entries.size(), "and the index is rebuilt whole");
}

void test_the_lexical_term_still_works_for_morphology(const fs::path& cache) {
    section("the lexical rule survived the port");

    // `compilar` must still find a note saying `compila`. That rule was already
    // correct in memory.cpp, and moving the ranking here must not lose it.
    const auto index = winnex::memory_index_for(corpus(), cache.string());
    const auto ranked = winnex::recall_ranked(index, "como compilar o projeto");
    check(!ranked.empty(), "something was ranked");
    check(!ranked.empty() && ranked.front().entry->text.find("compila") != std::string::npos,
          "the morphological match is in front");
    check(!ranked.empty() && ranked.front().lexical > 0.0,
          "and it won on the lexical term, not by accident");
}

}  // namespace

int main() {
    const fs::path directory =
        fs::temp_directory_path() / ("winnex_index_" + std::to_string(::getpid()));
    fs::remove_all(directory);
    fs::create_directories(directory);

    test_the_two_signals_together_beat_either(directory / "shared.vec");
    test_the_cache_is_used_and_is_honest(directory);
    test_a_changed_note_invalidates_the_cache(directory);
    test_a_damaged_cache_is_rebuilt_not_trusted(directory);
    test_the_ranking_is_stable(directory / "shared2.vec");
    test_bad_entries_are_rejected_at_the_gate(directory / "gate.vec");
    test_resolution_gap_is_measured(directory / "res.vec");
    test_the_encoder_fingerprint_participates_in_the_cache_key(directory);
    test_the_lexical_term_still_works_for_morphology(directory / "morph.vec");

    fs::remove_all(directory);
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
