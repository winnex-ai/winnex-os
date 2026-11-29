// tools.hpp — the tools the agent can run, and the sandbox they run in.
//
// Four tools are 97% of real usage (measured over 3,007 turns of a live
// session): Bash 78%, Edit 10%, Write 5%, Read 4%. These are those four,
// implemented to the same contract the model expects.
//
// Two decisions worth stating:
//
//   * Every tool returns a Result with an `is_error` flag rather than
//     throwing. A failed tool is information the model needs; an exception
//     here would end the turn instead of letting it recover.
//   * Reads are bounded. An agent that can read a 2 GB log into a string
//     kills the session with an allocation, so the limit is enforced in the
//     tool, not left to the caller.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_TOOLS_HPP
#define WINNEX_TOOLS_HPP

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "winnex/local_model.hpp"
#include "winnex/memory.hpp"
#include "winnex/message.hpp"
#include "winnex/plugin.hpp"

namespace winnex {

class Worm;   // audit log, see worm.hpp

// Outcome of one tool call. `output` is what the model reads.
struct ToolResult {
    std::string output;
    bool is_error = false;
    //: Este resultado veio de ler um arquivo ANEXADO pelo visitante.
    //:
    //: Propagates to `ContentBlock::eh_anexo` so the compactor uses the
    //: attachment ceiling instead of the general 8 KB one. MEASURED 2026-11-17:
    //: without the mark, an attachment read in full was re-cut on the next
    //: turn and the agent restarted the read until `max_turns` — without ever
    //: writing the answer.
    bool eh_anexo = false;

    //: Extra blocks the result carries besides its text: an image the model
    //: can look at, or a PDF page. A tool result is not only words — `Read` of
    //: a screenshot has to return pixels, or the model is told a file exists
    //: and never shown it.
    //:
    //: Kept out of `output` because base64 in a text field would be counted,
    //: truncated and re-sent as text; these blocks travel as blocks.
    std::vector<ContentBlock> extra_blocks;

    //: Files this call CREATED OR CHANGED on disk, relative to the working
    //: directory.
    //:
    //: `Write` and `Edit` already name their target in the input, so the caller
    //: can read it from there. A SHELL COMMAND DOES NOT — and a shell command
    //: is how a real artifact gets made: measured 2026-11-18, the agent
    //: generated the `.xlsx` the visitor asked for by running `python3` through
    //: `Bash`, and the page showed "no files written" because the event was
    //: emitted only for `Write`/`Edit`.
    //:
    //: The list comes from the same `git ls-files -m -o` diff the undo path
    //: already computes, so it costs nothing extra and cannot disagree with
    //: what `--undo` would restore. Empty when the working directory is not a
    //: repository — a stated limit, not a silent zero.
    std::vector<std::string> changed_paths;

    static ToolResult ok(std::string output);
    static ToolResult error(std::string message);

    // Reads what a plugin answered: {"output": "...", "is_error": true|false}
    //
    // The plugin answers in JSON because it is written in C and cannot see
    // these types. A malformed answer becomes an error rather than an empty
    // success: a plugin that fails to answer must not look like a tool that
    // returned nothing.
    static ToolResult from_plugin_json(const std::string& json_text);
};

// Working directory and limits shared by every tool in a session.
//
// A single ToolContext is passed to each call so a session has one notion of
// "where am I" and one set of limits, instead of each tool inventing its own.
// One item on the agent's own task list.
//
// Why this exists: an agent working a long task loses the plan the moment the
// conversation is compacted, and starts redoing work or declaring a
// half-finished task complete. A list the model writes and reads back is the
// cheapest fix, and it is the one thing that makes progress visible to the
// user while the agent works.
struct TodoItem {
    std::string text;
    //: pending | in_progress | completed
    std::string status = "pending";
};

struct ToolContext {
    std::string working_dir = ".";
    //: The conversation's attachment registry, when this session has one.
    //:
    //: WHY THE `Read` TOOL NEEDS IT: an attachment is text that was already
    //: extracted once, when it was received (`AnexoRegistro::texto_extraido`).
    //: Without this path every `Read` of the file reaches the extractor
    //: again — `pdftotext` on a PDF, OCR on a scan — and pays twice for
    //: work the registry is already holding.
    //:
    //: Empty when the session has no registry, which is how the read-only and
    //: comparison modes run; `Read` then extracts as before.
    std::string caminho_registro_anexos;
    // Refuse to leave this subtree. Empty means "no restriction", which is
    // only appropriate for a session the user is watching.
    std::string allowed_root;
    // Additional subtrees the agent may read, such as a corpus mounted
    // read-only elsewhere. Kept separate from allowed_root so a read-only
    // source is not made writable just by being reachable.
    std::vector<std::string> extra_roots;
    // Measured on a recorded transcript: the largest tool_result in
    // 1,851 calls was 150 KB and the median was 284 bytes. A limit near that
    // ceiling keeps a runaway `ls` from poisoning every later turn — one
    // measured run put 673 KB of directory listing into the context, which
    // stayed there for the rest of the session and cost 5x the whole task.
    std::size_t max_read_bytes = 2u << 20;    // 2 MB
    // Ceiling on what one tool result may put into the history.
    //
    // This is applied at the dispatch, not by the compactor, because a cut
    // made later costs twice: the oversized block is sent once at full size,
    // and each later re-cut changes the string and invalidates the provider's
    // prefix cache from that position onward. Measured at 49.7% over five
    // turns.
    //
    // 8,000 characters is roughly 2,000 tokens: enough for a full source file,
    // small enough that several fit in one conversation. Zero disables the
    // cut — for a caller that wants the raw output and manages the window
    // itself.
    std::size_t max_tool_result_chars = 8'000;
    //: The ceiling for a `Read` of a FILE THE VISITOR ATTACHED.
    //:
    //: MEASURED 2026-11-17: two attachments of 18.5 KB and 20.9 KB against the
    //: 8 KB ceiling above. Every `Read` came back elided, the agent saw
    //: `[... N characters elided ...]`, asked for another range, received an
    //: elided one again, and spent 12 turns reading WITHOUT WRITING THE ANSWER
    //: (`stop_reason: max_turns`, `result: ""`). The 8 KB ceiling is right for
    //: tool output in general; it is wrong for the document the whole
    //: conversation exists to discuss.
    //:
    //: 24 KB covers a README and a CMakeLists with room to spare. Above that,
    //: elision is the right behaviour again — and the WINDOW ceiling
    //: (`max_chars`) remains the budget that actually protects the bill.
    std::size_t max_anexo_result_chars = 24'000;
    int command_timeout_seconds = 120;

    //: The agent's own memory channel. Null when the session has none, which is
    //: how the read-only and comparison modes run.
    //:
    //: WHY THIS IS NOT JUST A TOOL: a `Remember` tool that writes where the
    //: tier files live would have to encode the owner, the tier rules and the
    //: size limits, and every one of those is a place to get isolation wrong.
    //: The interface takes the fact and the tier and resolves the rest inside
    //: memory.cpp, where the paths and the scope already live.
    std::shared_ptr<MemoryRecall> memory;
    //: True when the agent may write. Read-only sessions inject but do not
    //: record: an agent that writes into a corpus it was told not to change is
    //: the kind of surprise a demo cannot afford.
    bool memory_writable = false;
    //: Who this session acts for, for the audit trail. Copied from the memory
    //: scope so the two cannot disagree about which person a record belongs to.
    //:
    //: WHY: the audit record used to hold `tool`, `input` and `output_bytes`
    //: and nothing else — "this tool was called" was answerable, "in whose name"
    //: was not. With two departments in one pilot the trail could not separate
    //: them, which is the difference between an audit log and a log.
    std::string actor;

    //: When true, spend the local model on ONE question per oversized result:
    //: does this need to stay whole, or can it be cut?
    //:
    //: WHY THIS EXISTS: the cut below is by size alone, so a 200 KB directory
    //: listing and a 200 KB source file are treated identically — and the source
    //: file, whose numbers and paths the task depends on, is exactly what the
    //: size rule discards first. `local_model.hpp` declares this job and the
    //: function has existed since it was written; nothing ever called it, so the
    //: engine kept the cheap rule and threw away the expensive result.
    //:
    //: Off by default, and it fails open: when the local server is down, slow or
    //: unparseable, `classify_tool_result` returns false and the result is kept.
    //: A convenience model must never be able to destroy context.
    //: The sentence the user was shown for the tool about to run, if the
    //: caller narrates. Empty on a machine without a local model.
    //:
    //: It travels into the audit record because the WORM's job is to answer
    //: "what did the agent do" in terms a person can read. `{"tool":"Read",
    //: "input":{...}}` answers it for a machine; the narration answers it for
    //: whoever reads the trail a month later, which is the reader the trail
    //: exists for.
    std::string narracao_da_ferramenta;

    //: The settings in force for this run, as the audit record must preserve
    //: them.
    //:
    //: WHY THIS EXISTS, and it is the difference between a log and evidence:
    //: the record already held `tool`, `failed` and `output_bytes`, so "Read
    //: failed" was answerable. "Read failed under which settings" was not --
    //: and without that, a record from before a change and a record from after
    //: it are indistinguishable, so no change can ever be credited or blamed.
    //:
    //: MEASURED 2026-11-19, replaying 2.264 tool calls from the WORM: 129 Read
    //: failures. They looked like one problem and were two -- 120 came from a
    //: single test fixture (`/tmp/wire_test/alvo.txt`) that the suite leaves
    //: behind, and 9 were real. The record could not tell them apart; the only
    //: way to find out was to open every `input.file_path` by hand.
    //:
    //: A run whose caller does not set this records an empty object, which is
    //: honest: it says "nobody told me", not "there were no settings".
    std::string run_settings;

    bool classify_with_local_model = false;
    LocalModelConfig local_model;

    //: The provider accepts `document` content blocks (PDF as base64).
    //:
    //: MEASURED 2026-11-18, from a real conversation: a visitor attached a
    //: 96 KB PDF, the engine extracted 7.217 bytes of text from it, and the
    //: `Read` still sent the PDF as a base64 block. DeepSeek answered
    //: `[Unsupported document type: application/pdf]` — the model was told the
    //: file existed and never shown its content, and the agent had to tell the
    //: visitor it could not open a document that was already extracted.
    //:
    //: When false, `Read` returns the EXTRACTED TEXT instead of the block. The
    //: text is what the model can actually use; the block is what a provider
    //: that does not speak `document` will refuse.
    bool aceita_documento = true;

    // Shell commands that must never run, from the project's foundation file.
    //
    // Matched against EVERY segment of the command, not just its start: a
    // prefix match let `cd . && rm -rf build` through. The splitter lives in
    // tools.cpp and the reasoning is documented there.
    std::vector<std::string> deny_commands;

    // Directories Write and Edit may touch, relative to `working_dir` or
    // absolute, from the project's foundation file.
    //
    // WAS A PROMISE, NOW A RULE
    // -------------------------
    // This field used to be read and then only pasted into the system prompt:
    // a project that declared `src/` as its only writable path still accepted
    // a write to /etc if the model decided to. The difference between a stated
    // rule and an enforced one is the difference between a notice and a lock.
    //
    // Empty means unrestricted, which is what every existing caller gets: a
    // session that never declared the field keeps working exactly as before.
    std::vector<std::string> writable_paths;

    // The name of a running container that every shell command is routed into.
    //
    // WHAT CONTAINER MODE MEANS
    // -------------------------
    // Empty (the default): Bash runs on the host, under bubblewrap and the
    // allowed root, because the host is the machine the user lives on.
    //
    // Non-empty: Bash runs INSIDE that container, as root, with full freedom —
    // install packages, delete trees, change /usr. Here the container IS the
    // boundary, so restricting the agent inside it protects nothing and only
    // gets in the way. The project directory is mounted at /work, so the work
    // the user asked for still lands on disk.
    //
    // The container is created once and kept alive for the whole session. A
    // fresh container per command would make `apt-get install` useless: the
    // next command would not find the package. Measured: that is the difference
    // between an environment and a series of snapshots.
    //
    // What still applies inside: nothing of this machine. $HOME, ~/.ssh and
    // /etc of the host are not mounted. The freedom is inside a box the user
    // can throw away.
    std::string container_name;

    //: For mode = "remote": the machine the shell runs on, and the directory
    //: there. Empty `remote_host` means local (container or device).
    std::string remote_host;
    std::string remote_dir;
    std::string remote_ssh_args;

    // The audit log, when the session asked for one.
    //
    // Every call is recorded with its name, its input, whether it failed and
    // the size of what it returned — not the output itself, which is where a
    // secret would be. The record is what answers "what did it actually do"
    // after a box is gone, and the WORM's hash chain is what makes the answer
    // trustworthy.
    //
    // Written here, in dispatch_safe, because that is the single place every
    // built-in call passes through. Plugin tools are recorded by the caller,
    // which is the only place that knows a plugin answered instead.
    class Worm* audit = nullptr;

    // Hooks the harness may run around every tool call.
    //
    // WAS DEAD CODE, NOW WIRED
    // ------------------------
    // `run_hooks` was implemented in plugin.cpp (around 30 lines, "first veto
    // wins") and called from nowhere: two occurrences in the whole repository,
    // the declaration and the body. A plugin that installed a hook blocked
    // nothing, and the header promised exactly the PreToolUse/PostToolUse
    // behaviour this program has.
    //
    // They run here rather than in the loop because `dispatch_safe` is the one
    // place every tool call passes through — including the ones the client
    // runs and the ones a test drives directly. Wiring it in the caller would
    // leave the second path unguarded.
    std::vector<std::function<HookVerdict(HookPoint, const ContentBlock&,
                                          const ToolResult&)>> hooks;

    // The checkpoint that a write must record into, and the turn it belongs
    // to. Null means "no undo for this session", which is the right default
    // for a one-shot run that nobody will rewind.
    //
    // Recording happens inside the tool, not in the caller, because the tool
    // is the only place that knows a write is about to happen — and a
    // checkpoint taken after the write would store the new contents as the
    // state to restore to.
    class CheckpointStore* checkpoints = nullptr;
    //: The turn in progress. Shared because `ToolContext` is passed as const
    //: everywhere else and the turn changes between calls; a copy would freeze
    //: the first turn and record every later write against it.
    std::shared_ptr<int> current_turn;
    std::string turn_label;

    // The agent's task list. Shared rather than copied so the tool and the
    // caller see the same list — `ToolContext` is passed as const everywhere
    // else, and a mutable copy would let a tool update a list nobody reads.
    std::shared_ptr<std::vector<TodoItem>> todos;
    // When true, writes and commands are reported but not performed. The
    // tests use it; a preview mode can too.
    bool dry_run = false;

    // Which tools may run. Empty means "all that are offered".
    //
    // The decision is per tool name, not per argument: a rule that has to
    // judge whether `Bash "rm -rf /"` is safe is a rule that will get it
    // wrong. Restricting the set is the part that can be enforced.
    std::vector<std::string> allowed_tools;
    std::vector<std::string> denied_tools;

    // True when this tool may run. Denied wins over allowed: a name in both
    // lists is refused, because the caller who wrote both meant to stop it.
    bool permits(const std::string& tool_name) const;
};

// Replaces invalid UTF-8 with U+FFFD, so a tool result containing arbitrary
// bytes cannot abort serialisation. Tool output is not guaranteed to be text.
std::string sanitise_utf8(const std::string& input);

// Resolves `path` against the context and checks the root restriction.
// Returns the absolute path, or an empty string with `error` set.
std::string resolve_path(const ToolContext& context, const std::string& path, std::string* error);

// True when `path` (already resolved and absolute) lies inside a directory the
// project declared writable. Always true when the project declared none.
//
// Separate from resolve_path because reading is allowed everywhere the root
// permits, and only writing is restricted: a project that says "only src/ may
// change" still expects `Read` to open CHANGELOG.md.
bool is_writable(const ToolContext& context, const std::string& path, std::string* error);

// --- Read ------------------------------------------------------------------

// Reads a file as `cat -n` style text, with a line range. Matches the model's
// expectation: numbered lines so it can reference `file:line`.
//: `page` > 0 reads THAT PAGE of a PDF and nothing else.
//:
//: MEASURED 2026-11-23: "resumo da pagina 82" de um livro de 140 paginas. O
//: texto extraido do anexo para em 64 KiB (pagina 41) e o orcamento do prompt
//: em 12.000 chars (pagina 13) — a pagina 82 nao existia para ferramenta
//: nenhuma, e o modelo respondeu, com razao, que ela nao estava no texto.
//: Esta e' a unica porta ate' uma pagina que o recorte deixou de fora.
ToolResult tool_read(const ToolContext& context, const std::string& file_path,
                     int offset = 0, int limit = 0, int page = 0);

// --- Write -----------------------------------------------------------------

// Creates or replaces a file. Creates parent directories.
ToolResult tool_write(const ToolContext& context, const std::string& file_path,
                      const std::string& content);

// --- Edit ------------------------------------------------------------------

// Exact string replacement. Fails when `old_string` is absent or, without
// replace_all, when it occurs more than once — an ambiguous edit applied to
// the wrong occurrence is worse than a refused one.
ToolResult tool_edit(const ToolContext& context, const std::string& file_path,
                     const std::string& old_string, const std::string& new_string,
                     bool replace_all = false);

// --- Bash ------------------------------------------------------------------

struct CommandOutput {
    std::string text;      // combined stdout and stderr, as the model sees it
    int exit_code = -1;
    bool timed_out = false;
    bool truncated = false;
};

// Runs a command through /bin/sh in the working directory, capturing combined
// output. A non-zero exit is not an error at this layer: the model decides.
CommandOutput run_command(const std::string& command, const std::string& working_dir,
                          int timeout_seconds, std::size_t max_output_bytes = 160u << 10);

ToolResult tool_bash(const ToolContext& context, const std::string& command);

// --- container mode --------------------------------------------------------

// Starts the container every shell command will run in, and returns its name.
//
// `image` empty means the default. `working_dir` is mounted at /work. The
// container runs detached with a long sleep as its pid 1, so `docker exec` can
// reach it for as long as the session lasts.
//
// On failure `error` explains what is missing — Docker absent, image absent —
// and the caller decides: refusing the session is better than silently running
// on the host when the user asked for a box.
std::string container_start(const std::string& image, const std::string& working_dir,
                            std::string* error,
                            const std::vector<std::string>& extra_roots = {});

// Stops and removes a container started by container_start. Safe to call with
// an empty name.
void container_stop(const std::string& name);

// Writes a file from inside the container, so Write and Edit reach the places
// a root shell reaches.
//
// Without this, container mode had a hole worth naming: the shell ran as root
// and could write anywhere, but `Write` still refused /usr/local/bin because it
// resolved the path against the HOST. Measured in a real run — the model asked
// for a file in /usr/local/bin, was refused, and worked around it with a shell
// heredoc. The workaround is fine; the refusal taught the wrong lesson.
//
// The caller checks nothing about the path: inside the box, the box is the
// boundary, and it is disposable.
ToolResult container_write(const ToolContext& context, const std::string& path,
                           const std::string& content);

// Reads a file from inside the container. Empty `error` means the file could
// not be read and `content` holds whatever the shell said.
bool container_read(const ToolContext& context, const std::string& path,
                    std::string* content, std::string* error);

// --- Screenshot ------------------------------------------------------------

// Captures the screen into an image block the model can see. Refuses with a
// message naming what is missing when there is no display or no capture tool,
// rather than returning a blank image the model would describe.
ToolResult tool_screenshot(const ToolContext& context, const std::string& target = "");

// --- TodoWrite -------------------------------------------------------------

// Replaces the agent's task list. The list is the agent's own record of what
// it set out to do; this tool exists so that record survives compaction and is
// visible while the work happens.
//
// The whole list is written at once rather than patched item by item: a model
// that can delete item 3 by index will eventually delete the wrong one, and
// the list is short enough that resending it is cheap.
ToolResult tool_todo_write(const ToolContext& context, const std::string& items_json);

// Renders the list for the model to read back. Empty when there is no list.
std::string render_todos(const std::vector<TodoItem>& items);

// --- Grep ------------------------------------------------------------------

// Finds files by name or lines by content. The tool that makes a large corpus
// searchable instead of enumerable: without it the agent lists directories and
// the listing costs more than the task.
//
//   mode "files_with_matches" (default) — paths only
//   mode "content"                      — matching lines as file:line:text
//
// Matching is case-SENSITIVE unless `ignore_case` is set, which is what
// `grep` does and what a caller searching for an identifier needs: "Read" and
// "read" are different things in most languages.
//
// `context_lines` includes the surrounding lines, marked with '-'. It costs a
// little context and saves a whole turn: a matching line alone often does not
// say whether it is the right one.
ToolResult tool_grep(const ToolContext& context, const std::string& pattern,
                     const std::string& path = "", const std::string& mode = "files_with_matches",
                     const std::string& glob = "", int head_limit = 0,
                     bool ignore_case = false, int context_lines = 0);

// --- Glob ------------------------------------------------------------------

// Lists files whose name matches a shell-style pattern: `*.md`, `test_*.cpp`,
// `**/*.hpp`. Returns paths only.
//
// This is the cheap alternative to `Bash ls`, which returns permissions, size
// and date for every entry — measured at 673 KB for one directory listing, and
// re-sent on every later turn.
ToolResult tool_glob(const ToolContext& context, const std::string& pattern,
                     const std::string& path = "", int limit = 0);

// --- Web -------------------------------------------------------------------

// Fetches a URL and returns its text with the markup removed. Refuses internal
// addresses: a tool that can reach the host undoes the sandbox. Truncates at
// `max_chars` so one page cannot crowd out the conversation.
ToolResult tool_web_fetch(const ToolContext& context, const std::string& url,
                          int max_chars = 0);

// Searches the web through WNNEX_SEARCH_URL. With no endpoint configured it
// reports that plainly rather than returning an empty list — an empty list
// would tell the model there were no results.
ToolResult tool_web_search(const ToolContext& context, const std::string& query);

// --- Registry --------------------------------------------------------------

// The tool specifications handed to the model. Names, descriptions and
// schemas match what the model was trained to call.
std::vector<ToolSpec> default_tool_specs();

// Dispatches a tool_use block. Unknown names and bad arguments come back as
// ToolResult::error, never as an exception.
ToolResult dispatch(const ToolContext& context, const ContentBlock& call);

// Same as dispatch, with the output made valid UTF-8. The agent loop calls
// this, not dispatch: a tool result holding invalid bytes aborts JSON
// serialisation and kills the whole task.
ToolResult dispatch_safe(const ToolContext& context, const ContentBlock& call);

}  // namespace winnex

#endif  // WINNEX_TOOLS_HPP
