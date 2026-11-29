// memory.hpp — the ladder: three tiers of memory with different lifetimes.
//
// WHY A LADDER AND NOT ONE STORE
// ------------------------------
// An agent that runs in a disposable container has a problem a single store
// cannot solve. What it learned about THIS box — where it put the build, which
// package it installed — must die with the box, or the next box inherits facts
// that are no longer true. What it learned about the PROJECT — the conventions,
// the commands that verify it — must outlive every box. And what it learned
// about the USER must outlive the project.
//
// Those are three different lifetimes, so they are three different tiers:
//
//   source   ~/.winnex-code/memory/source.jsonl      survives everything
//            The user's own notes: preferences, conventions, decisions. Written
//            by the agent only when it is told to remember, never automatically.
//
//   project  <project>/.winnex/memory/project.jsonl  survives the container,
//            dies with the project. Facts about this repository.
//
//   session  <container or host>/.winnex/memory/session.jsonl
//            Dies with the session. In container mode it is inside /work, so
//            it dies with the box — which is the point: what was true about a
//            throwaway environment is not true afterwards.
//
// WHY THE TIERS ARE FILES AND NOT A DATABASE
// ------------------------------------------
// Each tier is line-delimited JSON, one memory per line, appended. It matches
// session.cpp and the checkpoint log, it survives a killed process, and it needs
// no engine. The retrieval that matters — "which of these is relevant" — is the
// one thing this repository already does well elsewhere; here the tiers are
// small enough (hundreds of lines, not millions) that a literal and recency
// match beats an index, and an index would need the embeddings the binary does
// not have.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_MEMORY_HPP
#define WINNEX_MEMORY_HPP

#include <cstddef>
#include <string>
#include <utility>
#include <vector>
namespace winnex {

// One remembered fact.
struct MemoryEntry {
    //: "source", "project" or "session".
    std::string tier;
    //: Free text, as the user or the agent wrote it.
    std::string text;
    //: Where it came from: "user", "agent", "verify".
    std::string origin;
    //: Seconds since the epoch, for ordering and for "how stale is this".
    double timestamp = 0.0;
};

//: One selected memory entry, WITH the scores that selected it.
//:
//: The values are COPIED, not pointed to, and `ScoredEntry` is deliberately not
//: reused: it holds a `const MemoryEntry*` into the `MemoryIndex`, which is a
//: local of the ranking function. Returning those pointers produced a
//: use-after-free measured with AddressSanitizer on 2026-11-17 — the caller
//: read freed heap. A reporting API that hands out dangling pointers is worse
//: than no API, because it works on the first call and corrupts the second.
struct EntradaPontuada {
    MemoryEntry entrada;      //: copied — the caller owns it
    double lexical = 0.0;     //: shared words
    double spectral = 0.0;    //: hrr structural similarity
    double combinado = 0.0;   //: lexical + 1.0 * spectral, the ranking key
};

// Where the three tiers live for one run. Resolved once, by the caller.
struct MemoryPaths {
    std::string source;
    std::string project;
    std::string session;

    bool empty() const { return source.empty() && project.empty() && session.empty(); }
};

// Which person this session's memory belongs to.
//
// WHY THIS EXISTS
// ---------------
// Until now the engine had no notion of a user — only a process and a working
// directory. `ANALISE_ISOLAMENTO_SESSAO_MEMORIA` proved the consequence: a note
// written into the project tier was injected into a visitor's answer, with no
// owner check anywhere, because `read_all()` reads the files directly before any
// tool or permission mode applies. Opening automatic memory writes without an
// owner would have turned a read-only leak into a leak that writes.
//
// The scope is a NAME, not an authentication scheme: the engine cannot verify
// who is calling, and pretending otherwise by inventing a credential check here
// would be worse than being explicit. What it does is make the separation
// possible and impossible to skip by accident — the path is derived from the
// scope, so two owners cannot share a tier unless a caller deliberately points
// both at one file.
struct MemoryScope {
    //: Stable identifier for the owner, e.g. a hash of an account id. Empty
    //: means the machine's own user — the historical behaviour, and the only
    //: correct default for a single-user workstation.
    //:
    //: It is NOT validated as "safe" here: path traversal is prevented below by
    //: sanitising, because a caller that passes "../other-tenant" must not be
    //: able to escape its own directory by accident or by injection.
    std::string owner;

    bool is_default() const { return owner.empty(); }
};

//: Turns an arbitrary owner string into one directory name. Empty input stays
//: empty; everything else is reduced to [A-Za-z0-9_-], with any other run
//: collapsed to '_'. A string that would become empty (e.g. "../../") or that
//: carries no usable characters yields a hash of the original instead, so two
//: distinct owners can never collide on the sanitised form.
std::string memory_scope_dir(const std::string& owner);

// Resolves the three tiers for a working directory, a session and an owner.
//
// The source tier is per OWNER and independent of the project: two owners on
// the same machine do not share it. The project tier travels with the
// repository — that is its purpose — so it is shared by everyone who works in
// that directory, and the caller that does not want that must not use it for
// user facts (see the note on `remember` below). The session tier is under
// `session_dir`, which in container mode dies with the box.
MemoryPaths memory_paths_for(const std::string& working_dir, const std::string& session_dir,
                             const MemoryScope& scope = {});

// Appends one entry to a tier. Creates the file and its directory on first use.
// Returns false when the write failed, which the caller must report rather than
// swallow: a memory that was not stored and is believed stored is worse than
// no memory.
bool remember(const std::string& path, const std::string& tier, const std::string& text,
              const std::string& origin);

// Reads every entry of one tier. A truncated last line is skipped, because that
// is the expected damage from a killed process and not a reason to lose the
// rest.
std::vector<MemoryEntry> read_tier(const std::string& path, const std::string& tier,
                                   std::size_t max_entries = 500);

// The whole ladder, newest first within each tier.
std::vector<MemoryEntry> read_all(const MemoryPaths& paths);

// The entries that share a word with `query`, newest first, up to `limit`.
//
// Kept for callers that want the lexical rule alone; the loop uses the combined
// lexical+spectral ranking in memory_index.hpp, because this one answers only 3
// of 8 typical questions and returns NOTHING for the rest — a question sharing
// no word with any note gets an empty block, not a poor one.
std::vector<MemoryEntry> recall(const std::vector<MemoryEntry>& entries,
                                const std::string& query, std::size_t limit = 8);

// The agent's memory channel: what it may read, and where it may write.
//
// One object owns the resolved paths and the owner scope, so the loop, the tool
// and the writer cannot disagree about which directory "memory" means. This is
// the piece that was missing: `remember()` existed and nothing called it, so
// every install started with an empty memory and the semantic search had
// nothing to find.
class MemoryRecall {
public:
    MemoryRecall(MemoryPaths paths, MemoryScope scope)
        : paths_(std::move(paths)), scope_(std::move(scope)) {}

    const MemoryPaths& paths() const { return paths_; }
    const MemoryScope& scope() const { return scope_; }

    // The entries the prompt should carry for this query, best first.
    //
    // An empty query or an empty memory yields nothing — the caller renders an
    // empty block rather than a header with no content.
    std::vector<MemoryEntry> relevant(const std::string& query, std::size_t limit = 8) const;

    // The same selection, WITH the scores that produced it — for the caller
    // that needs to report the ladder in percent rather than only as text.
    //
    // The decomposition is the one `memory_index.cpp` already computes:
    // `combined = lexical + 1.0 * spectral`. Exposing it does not change the
    // ranking; it only stops the number from being thrown away after sorting.
    //
    // (A comment in memory.cpp promises a narrower tier "wins a conflict with a
    // wider one". What the code does is ORDER — the narrower appears first —
    // and both entries reach the prompt. Returning the scores lets a reporting
    // layer show that instead of assuming the promise holds.)
    //
    // `ScoredEntry` is declared in memory_index.hpp, which includes THIS file;
    // returning `EntradaPontuada` instead avoids both the circular include and
    // the dangling pointer that reusing `ScoredEntry` would bring.
    std::vector<EntradaPontuada> relevant_pontuado(const std::string& query,
                                                   std::size_t limit = 8) const;

    // Records one fact. `tier` is "source", "project" or "session".
    //
    // A user fact belongs in "source", which is scoped to the owner. "project"
    // is shared by everyone who works in the directory — it is memory OF the
    // project — and "session" dies with the run. Writing a personal fact into
    // "project" is how one person's note reaches the next person's prompt, so
    // the default is the owner-scoped tier and the tool description says so.
    //
    // Returns false when the write failed, which the caller must report: a fact
    // the agent believes it stored and did not is worse than one it never tried
    // to store.
    bool record(const std::string& text, const std::string& tier, const std::string& origin,
                std::string* error = nullptr);

    // The path a tier writes to, for a caller that needs to report it.
    std::string path_for(const std::string& tier) const;

    // Below this many characters a note is not worth keeping: "ok" and "done"
    // would fill the tier with noise that the lexical and spectral signals both
    // score as if it were content.
    static constexpr std::size_t kMinChars = 12;
    //: Above this the note is truncated, because a memory that holds a whole
    //: document is a memory that spends the prompt it was meant to save.
    static constexpr std::size_t kMaxChars = 600;

private:
    MemoryPaths paths_;
    MemoryScope scope_;
};

//: The scope the process was launched with, from $WNNEX_MEMORY_OWNER. Empty
//: means the machine's own user — the single-user workstation case, and the
//: behaviour every earlier version had.
MemoryScope memory_scope_from_environment();

// Renders recalled entries as the block that goes into the system prompt.
// Empty when there is nothing to recall.
std::string render_memory(const std::vector<MemoryEntry>& entries);

}  // namespace winnex

#endif  // WINNEX_MEMORY_HPP
