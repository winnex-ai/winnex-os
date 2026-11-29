// local_model.hpp — the small local model, used only where being wrong is cheap.
//
// WHY THIS EXISTS
// ---------------
// Two jobs in an agent session are high-volume and low-stakes:
//
//   * deciding whether a tool result is worth keeping in context
//   * checking whether a quoted `file:line` really says what was claimed
//
// Both are sent to the provider today, ten and twenty times per task, and
// both are binary or mechanical. A 3B model on the local GPU answers them in
// under a second at zero marginal cost.
//
// WHAT IT IS NOT FOR
// ------------------
// Summarising a session into memory. That output becomes permanent, is what
// retrieval later returns, and is the one place where a generic sentence is
// worse than no sentence. Measured: the 3B produced valid JSON in 1 s and
// dropped every number from the session — "the code was modified to free
// memory" instead of "VRAM went from 4752 to 344 MiB with gc.collect before
// empty_cache". That job stays with the provider.
//
// FAILURE POLICY
// --------------
// The local model is an optimisation, never a dependency. If the server is
// down, slow, or returns something unparseable, every call reports failure
// and the caller falls back to its deterministic path. A session must not
// break because a convenience model is unavailable.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_LOCAL_MODEL_HPP
#define WINNEX_LOCAL_MODEL_HPP

#include <string>
#include <vector>

namespace winnex {

struct LocalModelConfig {
    //: Base URL of an OpenAI-compatible server. Empty disables the local path
    //: entirely, which is how the comparison runs without it.
    std::string base_url;
    std::string model;
    int timeout_seconds = 20;
    //: Temperature 0: the same input must give the same decision, or the
    //: experiment is not reproducible.
    double temperature = 0.0;
    //: Whether to also use this model for summarising dropped turns.
    //:
    //: FALSE BY DEFAULT, and that is the correction, not a preference. The note
    //: at the top of this file says summarising is the one job that must stay
    //: with the provider, and measured why: the 3B "dropped every number from
    //: the session" — 'the code was modified to free memory' instead of 'VRAM
    //: went from 4752 to 344 MiB'. Summaries become permanent memory, so a
    //: number lost there is lost for good. Setting `base_url` to get the cheap
    //: jobs used to opt a caller into the expensive mistake silently.
    bool summarise_locally = false;
};

// Whether the server answers. Checked once; a false result disables the
// local path for the rest of the run rather than paying the timeout on every
// call.
bool local_model_available(const LocalModelConfig& config);

// Asks the local model a question and returns its raw text. Returns false on
// any failure; `*error` says which.
bool local_generate(const LocalModelConfig& config, const std::string& prompt,
                    int max_tokens, std::string* output, std::string* error);

// Decides whether a tool result should stay whole in the context.
//
// Returns false when the model could not decide — the caller then keeps the
// result, because dropping evidence is the worse mistake.
bool classify_tool_result(const LocalModelConfig& config, const std::string& tool_name,
                          const std::string& output, bool* keep);

// Checks a claim of the form "file:line says X".
//
// The check is mechanical: the file is read, the line is extracted, and the
// quoted text is compared. The model is used only for the fuzzy case — when
// the quote does not appear verbatim — to decide whether it is a paraphrase
// of that line or a different line entirely.
struct CitationCheck {
    enum class Verdict { Exact, Paraphrase, Wrong, Unreadable };
    Verdict verdict = Verdict::Unreadable;
    std::string detail;   // what was actually on that line
    bool ok() const { return verdict == Verdict::Exact || verdict == Verdict::Paraphrase; }
};

CitationCheck verify_citation(const LocalModelConfig& config, const std::string& file,
                              int line, const std::string& claim,
                              const std::string& root);

// --- memory enrichment -----------------------------------------------------
//
// Measured on the 3B, and the reason this shape exists:
//
//   "does this memory answer this question? SIM/NAO"   -> 4/8, always NAO
//   "what is the subject, in three words?"             -> consistent and useful
//
// A binary judgement on short text is the task the model fails. Extracting a
// subject is the task it does. Relevance is then decided in code, by comparing
// subjects — which is deterministic and costs nothing when they clearly differ.

// The subject of a text in at most three words. Empty on failure.
std::string extract_subject(const LocalModelConfig& config, const std::string& text);

// Whether two subjects share enough to be worth comparing further.
//
// Deliberately permissive: its job is to discard the obviously unrelated, not
// to judge relevance. A wrong discard loses a memory forever; a wrong keep
// costs one comparison that a deterministic check then settles.
bool subjects_related(const std::string& a, const std::string& b);

// Classifies a fact as a measurement, a decision, or an action. Measured at
// 4/4 correct on the local model, and used to weight memories: a measurement
// without its number is worthless, a decision is worth keeping even without
// one.
enum class FactKind { Measurement, Decision, Action, Unknown };
FactKind classify_fact(const LocalModelConfig& config, const std::string& fact);

// Summarises a run of conversation turns that are about to leave the context.
//
// MEASURED LIMIT: the 3B drops numbers. Asked to summarise a session where
// VRAM went from 4752 to 344 MiB, it produced "the code was modified to free
// memory" — correct in outline, useless as a record. So the caller keeps tool
// results (truncated, never summarised — the numbers live there) and
// summarises only the conversation between them, where the conclusion matters
// more than the digits.
//
// Returns empty when the model is unavailable or the answer is unusable; the
// caller then drops the turns as before.
std::string summarise_turns(const LocalModelConfig& config,
                            const std::vector<std::string>& lines,
                            int max_words = 120);

// Turns one mechanical fact about what the agent is doing into one short,
// natural sentence, for the live progress line.
//
// WHY THE FACT COMES IN AND NOT THE TOOL CALL
// -------------------------------------------
// The small model does NOT know what the tools do. Measured 2026-11-16 on the
// 3B, given the tool name and raw arguments:
//
//   Grep {"pattern":"memory_writable"}   -> "Gerando o conteudo de..."  (it searches)
//   Glob {"pattern":"**/*.hpp"}          -> "Gerando arquivos..."       (it lists)
//
// (The quoted strings are the narrator's OUTPUT, which speaks Portuguese to
// the visitor; the code and its comments are English.)
//
// Both are wrong about the verb, and a progress line that names the wrong
// action is worse than the mechanical one it replaced. Given the sentence the
// engine already derives — `procurando "memory_writable" em src` — the same
// model rewrites it correctly, because now it only has to phrase a fact, not
// know a tool.
//
// WHAT IT IS FOR, AND WHAT IT IS NOT
// ----------------------------------
// This narration is DISPLAY ONLY: it is read once and thrown away, which is
// why the numeric-blindness documented on `summarise_turns` does not apply
// here. Anything that becomes a record (memory, a decision) stays with the
// provider — the exact opposite trade, and the reason the two functions are
// separate.
//
// FAILURE: returns `fallback` unchanged. A run must never stall or lose its
// progress line because a convenience model is slow or down.
std::string narrate_step(const LocalModelConfig& config, const std::string& fact,
                         const std::string& fallback);

}  // namespace winnex

#endif  // WINNEX_LOCAL_MODEL_HPP
