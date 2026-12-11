// memory.cpp — three tiers, each with the lifetime its scope deserves.

#include "winnex/memory.hpp"

#include "winnex/memory_index.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <ctime>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include <nlohmann/json.hpp>

namespace fs = std::filesystem;
using nlohmann::json;

namespace winnex {
namespace {

// Lower-case words of three or more characters, with the noise words removed.
//
// The length floor is what keeps "de", "a", "o" from matching everything, and
// the stop list is small on purpose: a long list tuned for English would miss
// what a Portuguese note says, and this project's notes are Portuguese.
std::vector<std::string> words_of(const std::string& text) {
    static const char* kStop[] = {"que", "com", "para", "dos", "das", "uma", "por",
                                  "the", "and", "for", "with", "this", "that", "from"};
    std::vector<std::string> words;
    std::string current;
    auto flush = [&] {
        if (current.size() >= 3) {
            bool stop = false;
            for (const char* word : kStop) {
                if (current == word) stop = true;
            }
            if (!stop) words.push_back(current);
        }
        current.clear();
    };
    for (unsigned char c : text) {
        if (std::isalnum(c)) {
            current += static_cast<char>(std::tolower(c));
        } else {
            flush();
        }
    }
    flush();
    return words;
}

const char* home_dir() {
    const char* home = std::getenv("HOME");
    return (home && *home) ? home : ".";
}

// A short, stable hex digest. FNV-1a is enough here: the digest distinguishes
// owners on one machine, it is not a security boundary.
std::string short_hash(const std::string& text) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (unsigned char character : text) {
        hash ^= character;
        hash *= 1099511628211ULL;
    }
    char buffer[24];
    std::snprintf(buffer, sizeof(buffer), "%016llx",
                  static_cast<unsigned long long>(hash));
    return buffer;
}

}  // namespace

std::string memory_scope_dir(const std::string& owner) {
    if (owner.empty()) return "";

    std::string safe;
    safe.reserve(owner.size());
    bool last_was_filler = false;
    for (unsigned char character : owner) {
        const bool usable = (character >= 'a' && character <= 'z') ||
                            (character >= 'A' && character <= 'Z') ||
                            (character >= '0' && character <= '9') ||
                            character == '_' || character == '-';
        if (usable) {
            safe += static_cast<char>(character);
            last_was_filler = false;
        } else if (!last_was_filler) {
            safe += '_';
            last_was_filler = true;
        }
    }
    // Trailing separators carry no information and make "a/" and "a" differ.
    while (!safe.empty() && (safe.back() == '_' || safe.back() == '-')) safe.pop_back();
    while (!safe.empty() && (safe.front() == '_' || safe.front() == '-')) safe.erase(0, 1);

    // Two distinct owners must never collide. A string that sanitises to
    // nothing (".", "..", "../../x") or to a form that lost information is
    // replaced by a digest of the ORIGINAL, which cannot.
    if (safe.empty() || safe == owner) {
        return safe.empty() ? "owner-" + short_hash(owner) : safe;
    }
    // The sanitised form differs from the input only when characters were
    // replaced, so append a short digest to keep two inputs that sanitise to the
    // same string distinct.
    return safe + "-" + short_hash(owner).substr(0, 8);
}

MemoryPaths memory_paths_for(const std::string& working_dir, const std::string& session_dir,
                             const MemoryScope& scope) {
    MemoryPaths paths;

    // source: the OWNER, not the project and not the machine.
    //
    // $WNNEX_SOURCE_MEMORY still wins, because the demo daemon and the tests
    // need to point one run at a specific file — and because an isolation
    // enforced from outside the binary is the only kind that survives a bug
    // inside it.
    const char* override = std::getenv("WNNEX_SOURCE_MEMORY");
    if (override && *override) {
        paths.source = override;
    } else {
        fs::path base = fs::path(home_dir()) / ".winnex-code";
        if (!scope.owner.empty()) {
            // Per-owner directory. Without this, two visitors of a shared
            // install wrote into one file, and `read_all` handed every note to
            // whoever asked next.
            base = base / "tenants" / memory_scope_dir(scope.owner);
        }
        paths.source = (base / "memory" / "source.jsonl").string();
    }

    // project: travels with the repository, so a clone carries what was learned
    // about it. Shared by design — it is memory OF THE PROJECT, not of a
    // person — which is exactly why user facts must not be written here.
    paths.project = (fs::path(working_dir) / ".winnex" / "memory" / "project.jsonl").string();

    // session: inside the session directory. In container mode that directory
    // is under /work, which is mounted from the host — so the file survives the
    // container only if the project directory does, and is removed with the box
    // otherwise. Both are correct, and neither is a special case here.
    const std::string base = session_dir.empty()
                                 ? (fs::path(working_dir) / ".winnex" / "memory").string()
                                 : session_dir;
    paths.session = (fs::path(base) / "session.jsonl").string();
    return paths;
}

bool remember(const std::string& path, const std::string& tier, const std::string& text,
              const std::string& origin) {
    if (path.empty() || text.empty()) return false;

    std::error_code ec;
    const fs::path file(path);
    if (!file.parent_path().empty()) {
        fs::create_directories(file.parent_path(), ec);
        if (ec) return false;
    }

    const json entry = {{"tier", tier},
                        {"text", text},
                        {"origin", origin},
                        {"timestamp", static_cast<double>(std::time(nullptr))}};

    std::ofstream output(file, std::ios::app);
    if (!output) return false;
    output << entry.dump() << '\n';
    output.flush();
    return static_cast<bool>(output);
}

std::vector<MemoryEntry> read_tier(const std::string& path, const std::string& tier,
                                   std::size_t max_entries) {
    std::vector<MemoryEntry> entries;
    if (path.empty()) return entries;

    std::ifstream input(path);
    if (!input) return entries;

    std::string line;
    while (std::getline(input, line)) {
        if (line.empty()) continue;
        const json record = json::parse(line, nullptr, /*allow_exceptions=*/false);
        // A truncated final line is the expected damage from a killed process;
        // skipping it loses one memory, keeping the rest.
        if (record.is_discarded() || !record.is_object()) continue;

        MemoryEntry entry;
        entry.tier = tier;
        entry.text = record.value("text", "");
        entry.origin = record.value("origin", "");
        entry.timestamp = record.value("timestamp", 0.0);
        if (entry.text.empty()) continue;
        entries.push_back(std::move(entry));
    }

    // Newest first, and bounded: a tier that grew without a cap would end up in
    // the system prompt, which is the one place memory must never be large.
    std::sort(entries.begin(), entries.end(),
              [](const MemoryEntry& a, const MemoryEntry& b) { return a.timestamp > b.timestamp; });
    if (entries.size() > max_entries) entries.resize(max_entries);
    return entries;
}

std::vector<MemoryEntry> read_all(const MemoryPaths& paths) {
    std::vector<MemoryEntry> all;
    // The order is the ladder, from the widest scope to the narrowest. The
    // renderer keeps it, so the model reads the user's rules before the
    // session's notes — which is the order of authority.
    for (const auto& entry : read_tier(paths.source, "source")) all.push_back(entry);
    for (const auto& entry : read_tier(paths.project, "project")) all.push_back(entry);
    for (const auto& entry : read_tier(paths.session, "session")) all.push_back(entry);
    return all;
}

std::vector<MemoryEntry> recall(const std::vector<MemoryEntry>& entries,
                                const std::string& query, std::size_t limit) {
    if (query.empty() || entries.empty()) return {};

    const std::vector<std::string> wanted = words_of(query);
    if (wanted.empty()) return {};

    struct Scored {
        const MemoryEntry* entry;
        double score;
        int tier_rank;
    };
    std::vector<Scored> scored;

    auto tier_rank = [](const std::string& tier) {
        // A narrower tier wins a tie: a note about this session is more likely
        // to be what the question is about than a note from last month.
        if (tier == "session") return 0;
        if (tier == "project") return 1;
        return 2;
    };

    // Two words count as the same when one is a prefix of the other and the
    // shorter one is at least four characters. Without it, "compilar" misses a
    // note that says "compila" — measured: the question "como compilar o
    // projeto" recalled nothing from the note "compila com cmake", which is the
    // note written for exactly that question.
    //
    // Prefix and not stemming: a stemmer is a language-specific table and this
    // project's notes are in two languages. The four-character floor is what
    // keeps "compra" from matching "comprimento" through the stop word "com"
    // that was already removed.
    auto same_word = [](const std::string& a, const std::string& b) {
        if (a == b) return true;
        const std::string& shorter = a.size() <= b.size() ? a : b;
        const std::string& longer = a.size() <= b.size() ? b : a;
        if (shorter.size() < 4) return false;
        return longer.compare(0, shorter.size(), shorter) == 0;
    };

    for (const auto& entry : entries) {
        const std::vector<std::string> have = words_of(entry.text);
        if (have.empty()) continue;
        std::size_t hits = 0;
        for (const auto& word : wanted) {
            for (const auto& present : have) {
                if (same_word(word, present)) { ++hits; break; }
            }
        }
        if (hits == 0) continue;

        // Overlap first, then recency, then tier. The recency term is small
        // enough that it can only break a tie between two equally relevant
        // notes, which is what it is for.
        const double overlap = static_cast<double>(hits) /
                               static_cast<double>(wanted.size());
        const double recency = entry.timestamp > 0
                                   ? std::min(1.0, (entry.timestamp - 1.6e9) / 3.0e7)
                                   : 0.0;
        scored.push_back({&entry, overlap + 0.05 * recency,
                          tier_rank(entry.tier)});
    }

    std::sort(scored.begin(), scored.end(), [](const Scored& a, const Scored& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.tier_rank < b.tier_rank;
    });

    std::vector<MemoryEntry> out;
    for (const auto& item : scored) {
        out.push_back(*item.entry);
        if (out.size() >= limit) break;
    }
    return out;
}

MemoryScope memory_scope_from_environment() {
    MemoryScope scope;
    const char* owner = std::getenv("WNNEX_MEMORY_OWNER");
    if (owner != nullptr && *owner != '\0') scope.owner = owner;
    return scope;
}

std::string MemoryRecall::path_for(const std::string& tier) const {
    if (tier == "source") return paths_.source;
    if (tier == "project") return paths_.project;
    if (tier == "session") return paths_.session;
    return "";
}

std::vector<MemoryEntry> MemoryRecall::relevant(const std::string& query,
                                               std::size_t limit) const {
    if (query.empty() || paths_.empty()) return {};

    const std::vector<MemoryEntry> known = read_all(paths_);
    if (known.empty()) return {};

    // The combined ranking (lexical + spectral) lives in memory_index.cpp; it is
    // included here rather than inverted so there is one implementation of
    // "which note is relevant", and both signals always run.
    const std::string cache_path =
        paths_.source.empty() ? std::string() : paths_.source + ".vec";
    const MemoryIndex index = memory_index_for(known, cache_path);
    const std::vector<ScoredEntry> ranked = recall_ranked(index, query);

    std::vector<MemoryEntry> out;
    out.reserve(limit);
    for (const auto& row : ranked) {
        // A note with no shared word and no structural resemblance is noise
        // that happens to have a score. The floor is low on purpose — finding
        // notes with no shared word is the point of the spectral term — but
        // it is not zero.
        if (row.combined < 0.15) break;
        out.push_back(*row.entry);
        if (out.size() >= limit) break;
    }
    return out;
}

std::vector<EntradaPontuada> MemoryRecall::relevant_pontuado(const std::string& query,
                                                            std::size_t limit) const {
    // THE SAME SELECTION AS `relevant`, WITH THE NUMBERS PRESERVED.
    //
    // `relevant` returns only the entries and discards `lexical`, `spectral`
    // and `combined` after sorting. Those three are exactly what turns the
    // ladder into a percentage: without them, the reporter can say WHICH rungs
    // came in, but not HOW MUCH each weighed.
    //
    // The order, the 0.15 floor and the count are identical to `relevant` on
    // purpose — two different selections for the same prompt would make the
    // panel measure one thing and the agent read another.
    //
    // THE ENTRY IS COPIED. `recall_ranked` returns `ScoredEntry`, which points
    // into the `MemoryIndex` — a local of this function. Returning it would
    // mean returning a pointer into freed heap; measured with AddressSanitizer
    // on 2026-11-17 (`heap-use-after-free` on `entry->text`).
    if (query.empty() || paths_.empty()) return {};

    const std::vector<MemoryEntry> known = read_all(paths_);
    if (known.empty()) return {};

    const std::string cache_path =
        paths_.source.empty() ? std::string() : paths_.source + ".vec";
    const MemoryIndex index = memory_index_for(known, cache_path);
    const std::vector<ScoredEntry> ranked = recall_ranked(index, query);

    std::vector<EntradaPontuada> out;
    out.reserve(limit);
    for (const auto& row : ranked) {
        if (row.combined < 0.15) break;
        out.push_back({*row.entry, row.lexical, row.spectral, row.combined});
        if (out.size() >= limit) break;
    }
    return out;
}

bool MemoryRecall::record(const std::string& text, const std::string& tier,
                          const std::string& origin, std::string* error) {
    auto fail = [error](const std::string& why) {
        if (error != nullptr) *error = why;
        return false;
    };

    if (text.empty()) return fail("the memory text is empty");
    if (tier != "source" && tier != "project" && tier != "session") {
        return fail("unknown tier '" + tier + "'; use source, project or session");
    }
    // Short notes are noise: "ok" and "done" both score as content. Long notes
    // spend the prompt the memory exists to save.
    if (text.size() < kMinChars) {
        return fail("too short to be useful (" + std::to_string(text.size()) + " characters; " +
                    std::to_string(kMinChars) + " is the minimum)");
    }

    std::string body = text;
    if (body.size() > kMaxChars) {
        body = body.substr(0, kMaxChars);
        // Say it was cut rather than silently storing a prefix that reads like
        // a complete thought.
        body += " [truncated]";
    }

    const std::string path = path_for(tier);
    if (path.empty()) return fail("no path for tier '" + tier + "'");

    if (!remember(path, tier, body, origin.empty() ? "agent" : origin)) {
        return fail("could not write to " + path);
    }

    // The cache beside the source tier is now stale. Removing it is the
    // cheapest correct invalidation: the next read rebuilds, and a note the
    // agent just stored is findable in the turn that follows.
    if (!paths_.source.empty()) {
        std::error_code ec;
        fs::remove(paths_.source + ".vec", ec);
    }
    return true;
}

std::string render_memory(const std::vector<MemoryEntry>& entries) {
    if (entries.empty()) return "";

    std::string out =
        "What you already know, widest scope first. A narrower tier was learned "
        "closer to this task and wins a conflict with a wider one:\n";

    // ── O TETO É POR CARACTERE, NÃO POR NOTA (medido 2026-12-11) ──────────
    //
    // `relevant(prompt, 8)` já limita a OITO notas. Oito é pouco — mas o
    // tamanho de cada nota não é limitado por nada, e a memória desta árvore
    // tem nota de 610 caracteres. Medido no arquivo real (129 notas):
    //
    //     maior nota  : 610 chars
    //     mediana     : 350 chars
    //     as 8 maiores: 4.854 chars  ~1.213 tokens
    //
    // Com o prefill a 5,65 ms por token de entrada, oito notas longas custam
    // **6,9 s por turno** — em até 40 turnos. E o custo é por TURNO, não por
    // sessão: a memória é recalculada a cada chamada.
    //
    // O corte é por TETO DE CARACTERE porque é o caractere que vira token, não
    // a nota. `kMaxCaracteresMemoria` = 1.600 cabe as oito notas de tamanho
    // mediano (8 × 350 = 2.800 é demais; 8 × 200 = 1.600 é o alvo) e deixa a
    // nota inteira quando ela é curta.
    //
    // A NOTA TRUNCADA DIZ QUE FOI TRUNCADA. Uma memória que termina no meio de
    // uma frase sem avisar é pior que uma memória curta: o modelo cita uma
    // regra que não leu inteira. O sufixo `(truncada)` custa 12 caracteres e
    // remove essa classe de erro.
    constexpr std::size_t kMaxCaracteresMemoria = 1600;
    constexpr std::size_t kMinPorNota = 120;

    // ── SEM PRÉ-CONTAGEM (corrigido 2026-12-11, segunda vez) ─────────────
    //
    // Havia um laço anterior que contava quantas notas INTEIRAS cabiam e
    // parava na primeira que estourava. Com duas curtas seguidas de uma de
    // 3.000 caracteres, ele contava 2 — e a grande era descartada antes de o
    // laço de render chegar nela. O teto existe para limitar o CUSTO, não
    // para escolher quais notas o modelo pode ler: uma regra longa é
    // justamente a que tem mais conteúdo.
    //
    // Agora há UM laço, e ele pergunta o espaço a cada nota: inteira se cabe,
    // truncada e avisando se sobra o mínimo, e para quando não sobra.
    // A garantia de "pelo menos uma nota" sai de graça: o espaço é checado
    // contra `out.size()`, que começa no cabeçalho — se o cabeçalho sozinho
    // estourasse o teto, o `restante` seria 0 e o laço pararia com o cabeçalho
    // já emitido, que é o comportamento certo.
    std::string current;
    for (const auto& entry : entries) {
        if (entry.tier != current) {
            current = entry.tier;
            out += "\n[" + current + "]\n";
        }
        const std::size_t precisa = entry.text.size() + 4;
        const std::size_t restante =
            kMaxCaracteresMemoria > (out.size() + 4) ? kMaxCaracteresMemoria - out.size() - 4 : 0;
        if (precisa <= restante) {
            out += "- " + entry.text + "\n";
        } else if (restante >= kMinPorNota) {
            out += "- " + entry.text.substr(0, restante - 12) + " (truncada)\n";
        } else {
            break;   // não cabe nem o mínimo: parar é melhor que cortar em 10 chars
        }
    }
    return out;
}

}  // namespace winnex
