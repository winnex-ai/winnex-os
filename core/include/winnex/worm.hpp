// worm.hpp — an append-only, tamper-evident record of what the agent did.
//
// WHY THE AGENT NEEDS THIS
// ------------------------
// Everything else in this project can be undone: a checkpoint restores a file,
// a container is thrown away, a session is deleted. The one thing that cannot
// be undone is "what did it actually do", and that is exactly the question
// asked after damage. A disposable environment makes the question more urgent,
// not less: the evidence disappears with the box.
//
// BORROWED FROM winnex-tracer-core
// --------------------------------
// The WORM in tracer-gov (persistence/worm.py) already solves this and is the
// reason this file is short: a hash chain over JSON lines, one block per
// record, `prev_hash` linking to the previous block, SHA3-256 computed over the
// block without its own hash. This is the same construction in C++, verified
// the same way — replay the chain and compare every hash.
//
// WHAT IT PROVES AND WHAT IT DOES NOT
// -----------------------------------
// It proves the record was not altered after the fact, as long as the attacker
// did not rewrite the whole chain. It does NOT prove the record is complete: a
// deleted tail leaves a valid chain. Completeness comes from the `seq` field
// being checked against the last block, which catches a gap in the middle but
// not a truncation. A signature over the last hash, published elsewhere, would
// close that; it is not here, and this comment is the honest boundary.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_WORM_HPP
#define WINNEX_WORM_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace winnex {

// One entry in the chain, as stored.
struct WormBlock {
    std::uint64_t seq = 0;
    std::string kind;          // "tool", "container", "session", "memory"
    std::string payload;       // JSON, as the caller wrote it
    std::string prev_hash;     // hex of the previous block, "" for the first
    std::string block_hash;    // hex of this block, computed by append()
    double timestamp = 0.0;
};

// Append-only log with a hash chain, laid out as
// <base>/YYYY/MM/DD/records.jsonl — the same daily layout tracer-gov uses, so
// an operator reading one can read the other.
class Worm {
public:
    // `base` is created on the first append; reading from a base that does not
    // exist is not an error and yields an empty log.
    explicit Worm(std::string base);

    // Appends one record and returns the hash of the block just written.
    //
    // Each line is flushed and fsynced before returning: a record that is in
    // the log survived a crash, and a record that is not in the log was never
    // claimed. The cost is one fsync per tool call, which is not measurable
    // next to the model round-trip.
    std::string append(const std::string& kind, const std::string& payload);

    // Replays every daily file and checks each `prev_hash` and each recomputed
    // `block_hash`. `details` names the first failure with its block number.
    bool verify(std::string* details) const;

    // The number of blocks on disk. Used by the report and by tests.
    std::uint64_t size() const;

    const std::string& base() const { return base_; }

    //: The file this process is writing to right now,
    //: `<base>/YYYY/MM/DD/records.jsonl`.
    //:
    //: Public because there is a legitimate reader outside the audit: the
    //: attachment registry must know WHICH reads happened this turn, and the
    //: trace is where they are. Returning the path — not the records — keeps
    //: the worm as the single source: whoever reads the trace reads what the
    //: audit reads, not a copy that could drift.
    std::string caminho_de_hoje() const { return daily_path_for_today(); }

    // SHA3-256 of `text`, hex. Exposed because the tests check it against a
    // known vector: a hash function that is subtly wrong still produces a
    // chain that verifies against itself.
    static std::string sha3_hex(const std::string& text);

private:
    std::string base_;
    std::uint64_t last_seq_ = 0;
    std::string last_hash_;
    bool loaded_ = false;

    // Reads the tail of the log to learn the last seq and hash. Called on the
    // first append, not in the constructor, so constructing a Worm is free and
    // cannot fail.
    void load_tail();

    std::string daily_path_for_today() const;
};

}  // namespace winnex

#endif  // WINNEX_WORM_HPP
