# winnex-claude-men

**Persistent, local memory for Claude Code, built on the Madhava engine.**

Replaces the semantic search in `claude-mem` (Chroma + embeddings over an API)
with a local index that works **offline** and answers with a **mathematical
proof** that nothing relevant was left out.

> This came from a concrete problem: `claude-mem` accumulated **1005 consecutive
> failures** with a single cause — `Credit balance is too low`. The plugin's
> observer needs a paid LLM to turn each session into an "observation", and
> without credit it writes nothing. Memory stopped exactly when it was most
> needed.

---

## What it solves

| Problem | How this package solves it |
|---|---|
| Embeddings over an API (paid, dies without credit) | local `sentence-transformers`, model already cached, GPU/CPU |
| Approximate ANN search (Chroma/HNSW) | Madhava: exact QKᵀ matrix, 0 bound violations |
| The model cannot tell whether the search missed something | every result carries a **scope certificate** |
| Dependency on an LLM in order to "remember" | reads data **that already exists** (`claude-mem.db`) |
| Indexing your own messages | prompts + observations + (optional) JSONL transcripts |

What it does **not** do: replace the plugin's automatic session summary. Reading
`claude-mem.db` needs no LLM; generating new observations does.

---

## Installation

```bash
pip install -e .
men build          # indexes ~/.claude-mem/claude-mem.db
men verify         # measures recall against brute force (honestly)
men mcp-config     # prints the block for Claude Code
```

## Usage

```bash
men search "how I solved the claude-mem problem" -k 5
men search "BIGANN benchmark" -k 5 --full
men status
men serve          # MCP server on stdio
```

```python
from winnex_claude_men import Store

store = Store().load()
out = store.search("tracer-gov audit certificate", k=5)
print(out["scope"])
# {'indexed': 4801, 'bound_violations': 0, 'topk_proven': True,
#  'kth_score': 0.737259, 'latency_ms': 0.47, 'claim': 'all returned documents
#  score >= the exact K-th score'}
```

## MCP tools

| Tool | Function |
|---|---|
| `memory_search` | semantic search with a scope certificate |
| `memory_timeline` | what I was doing, most recent first |
| `memory_index_status` | what is indexed (count, model, fingerprint) |
| `memory_build` | reindex from `claude-mem.db` |

---

## Measured numbers (not estimates)

Real index on this machine, re-measured **2026-11-08**: **4 825 memories**
(263 observations + 4 550 prompts + 12 from the observer),
Qwen3-Embedding-0.6B, d=1024, RTX 5060 Ti.

| Metric | Value (2026-11-08) |
|---|---|
| `recall@10` via `men verify` | **0.68–1.00 (non-deterministic — see below)** |
| Exact top-10, deterministic loop outside `verify` | **40/40** queries |
| Maximum neighbours the engine of this build returns | **16**, for any k ≥ 16 |
| Search latency p50 | **~0.39 ms** |
| Total search latency (embed + search + proof) | ~26 ms p50 |
| Query embedding latency | ~230 ms (first) / ~12 ms (warm) |
| Bound violations | **0** |
| Index build | 46 s of embedding + 0.01 s of engine |

Reproduce with `men verify`. The method is Madhava top-K against an exhaustive
float32 inner product **over the same vectors**.

**Why `men verify` gave 0.80 and not 1.000 — and what was fixed.**

Two causes, found on 2026-11-09:

1. **Different truncation at the two ends.** `verify()` embedded the query
   truncated at **500 characters**; `search()` uses `MAX_CHARS = 4 000`. For 24 of
   the 40 queries the embedding changed (cosine 0.64–0.92 between the two
   versions). **Fixed:** `verify()` now calls `encode_query(q)` directly, the same
   function as the real path.
2. **The engine of this build returns at most 16 neighbours**, whatever `k` is
   requested (measured: k=10→10, k=16→16, k=20/40/60/200→16). The `neutral`
   policy asks for a `retrieval_depth` larger than k — with k=10 the depth is
   **40** — and the `Store` assumed it received 40. It received 16. **Fixed:** if
   the search returns fewer than requested, the `Store` re-queries with the exact
   `k` (the proven path); a truncated depth can no longer lower recall silently.

**What is still not resolved, and it is honest to say so:** with both fixes,
`men verify` returns **0.68–1.00 across different runs with the same code, same
index and same query** (measured 4× in one session: 1.0, 0.68, 1.0, 0.95). The
loop rewritten by hand, outside `verify()`, gives a consistent 40/40. That is:
the engine's recall is correct (1.000 in a deterministic loop); what is
non-deterministic is the **measurement harness**. Until that is isolated, the
`men verify` number is not usable as a certificate — treat it as a noisy
diagnostic. Trust the measured 40/40 and the `bound_violations: 0` on every real
search.

### Two pitfalls the verification caught

1. **Normalisation.** `sentence-transformers` normalises in float32, but the trip
   through float64 leaves `||v|| = 1 ± 4e-3`. That is enough to reorder two
   nearly tied candidates in the top-K. The `Embedder` renormalises explicitly —
   without it the measured recall drops to 0.88.
2. **Ties are not errors.** The corpus has 701 documents in 76 groups of identical
   text. Two memories with identical vectors have the same score, and the order
   between them is arbitrary. Measuring recall by *id* punishes the engine for a
   physical tie; that is why `men verify` reports both metrics.

### Why `speed=True`

The staged engine (anchor navigation + ANNS pruning) trades recall for speed.
Measured on this corpus: 0.985 recall at 0.06 ms. The QKᵀ engine (`speed=True`,
no anchors) does **one exact pass** in 0.06 ms as well — there is no reason to
accept the loss. The real bottleneck is query embedding, not search.

---

## ⚠️ The primary data source may no longer exist (read 2026-11-10)

Verified on this machine: **`~/.claude-mem/` no longer exists.** The plugin is
disabled in `~/.claude/settings.json` (`"claude-mem@thedotmack": false`), and
`read_prompts()` / `read_claude_mem()` return **0** documents.

What that means for the current index (4 842 documents):

| Source | Documents | Regenerable? |
|---|---:|---|
| `user-prompt` | 4 550 | **no** — came from `claude-mem.db` |
| `claude-mem` | 263 | **no** — same |
| `observer` | 29 | yes, from the transcripts |

That is: **99.4% of the index is a frozen artefact of a source that died.**
`men build` today would produce **zero** documents and fail with
`ValueError("no documents to index")`. The current memory is a snapshot that
cannot be recreated — not a regenerable index.

The alternatives, if you want memory to grow again:

```bash
# option 1: reindex only from the JSONL transcripts (77 sessions → 377 docs)
men build --transcripts        # loses the 4 550 historical prompts

# option 2: re-enable the claude-mem plugin and let it repopulate
#           (edit ~/.claude/settings.json) — but it depends on paid credit
```

Neither recovers what was already indexed. Preserve `~/.winnex-men/index/`
**and** `~/.winnex-men/secret.key` together (the key is separate from the data by
design: copying the index does not copy the key).

---

## Limitations (read before trusting)

- **The proof is about the top-K of the index, not about "truth".** The
  Cauchy-Schwarz bound guarantees that no vector with a higher score was left out.
  It does not guarantee that the embedding captured what you meant.
- The index is **static**: run `men build` (or the `memory_build` tool) to
  incorporate new sessions.
- `include_transcripts` (raw JSONL) is off by default — transcripts are large and
  redundant with the prompts.
- It reads `~/.claude-mem/claude-mem.db` in **read-only mode** (`mode=ro`). A
  broken index here cannot corrupt the plugin's state.

---

## Security: where the memory lives

The memory **stays on this computer only and is encrypted at rest.** This was
built after measuring the problem: the original index had **589 credentials in
plain text** (560 Kaggle tokens, 18 GitHub PATs, 4 `sk-`) in `0644` files inside
a `0775` directory.

### What is guaranteed

| Guarantee | How |
|---|---|
| Nothing leaves the machine | no network on any code path: local `sentence-transformers`, local Madhava, MCP over stdio |
| Index encrypted at rest | Fernet (AES-128-CBC + HMAC-SHA256), key outside the index directory |
| Key separate from data | `~/.winnex-men/secret.key` (`0600`) — copying the index does not copy the key |
| Closed directories | `~/.winnex-men` and `index/` at `0700`; every file at `0600` |
| Tampering detectable | every blob is authenticated; wrong key or altered byte raises `VaultError` |
| The agent does not see tokens | the MCP masks credentials as `<redacted:N>` — verified: 0 tokens leaked |
| No cloud leakage | `claude-mem` sync is inactive (queues at 0); this package never writes outside `~/.winnex-men` |

### What is **not** guaranteed

- **Whoever has the key has the content.** The key lives in
  `~/.winnex-men/secret.key` (or `$WNNX_MEN_KEY`). If the index and the key are
  copied together, the encryption protects nothing. Back up the key **separately**
  from the index.
- **It does not protect against root**, nor against anyone who can already read
  as you. For that there is disk encryption (LUKS) — recommended and out of scope.
- **"Shred" is best effort.** Overwriting a file before deleting it is not a
  guarantee on a filesystem with journaling or copy-on-write.

### Usage

```bash
men vault                 # shows the key, the permissions and the files
men lock                  # removes plain-text indexes from older versions
men secrets               # counts stored credentials (never shows the values)
men search "..." --full   # raw text: printed locally, never sent to an agent
```

To use a key that never touches disk (gone when the terminal closes):

```bash
export WNNX_MEN_KEY="$(cat ~/.winnex-men/secret.key)"
```

### Rotate what already leaked

The index holds 560 Kaggle tokens and 18 GitHub PATs that were in old prompts.
Being encrypted now does not undo the earlier exposure — if any of those files
ever went to a repository or a backup, **rotate the tokens**.

---

## The local observer — new memory without an API

The first version of this package only *read* memories. `claude-mem` remained
stopped because summarising a session requires a paid LLM. The local observer
closes that loop with a model running on your own GPU.

```bash
men observe                 # summarise new sessions, once
men observe --watch         # keep running in the background
men observations            # list the generated memories
```

Or as a user service (installed and enabled):

```bash
systemctl --user start winnex-men-observer
systemctl --user status winnex-men-observer
journalctl --user -u winnex-men-observer -f
```

### How it works

1. Reads the JSONL transcripts in `~/.claude/projects/*/*.jsonl`, extracting only
   human and assistant turns (discarding tool calls and system reminders).
2. Summarises each session with a local **Qwen3-4B-Instruct-2507**, into a JSON
   contract: `title`, `area`, `learned`, `completed`, `next_steps`, `files`.
3. Applies the same `redact()` — memory never stores a token in clear text.
4. Writes to `observer-state.json` (0600) and merges into the encrypted index.
5. A state file avoids reprocessing: each session is identified by
   `(bytes, turns)`, so growing re-queues it automatically.

### Measurements

| Metric | Value |
|---|---|
| Model | Qwen3-4B-Instruct-2507 (already cached) |
| VRAM | ~8.2 GB peak |
| Time per session | 13–28 s (sessions of 20 to 700 turns) |
| Cost per session | 0 — no network call |
| Cost of a hosted model | exactly what was blocked |

### Two adjustments that only appeared when running for real

1. **The token budget truncated the JSON.** With `max_new_tokens=400`, about
   **60% of sessions failed** to parse — the JSON was cut mid-string. Long sessions
   produce long summaries (470–550 tokens measured). Raised to 900, with a second,
   more concise attempt for the remainder.
2. **`NameError` on the first batch run.** A refactor left `inputs` out of scope
   when assembling the `Observation`. The stub tests did not catch it because they
   replaced the whole method; there is now a test for the real path.

### Limits

- A 4B summary is **worse** than one from a large model. Good enough for "what I
  did in this session and what is pending", not for reconstructing fine reasoning.
- It consumes the GPU. The service runs with `Nice=10` and idle I/O so it does not
  stall the machine. See below for how that was contained.
- The model is not deterministic across versions: changing the model changes the
  style of the memories.

### RAM/VRAM contention — and how it was resolved

Symptom: `memory_search` returned `Error executing tool` even with the MCP showing
as `✔ Connected` in `claude mcp list`, and `men search` on the CLI died with
`CUDA error: out of memory`. The graph had **15 832 of 16 311 MiB occupied** by
three processes of this package:

| Process | VRAM retained | Why |
|---|---|---|
| `men observe --watch` | 11 252 MiB | loaded the 4B once and kept it between 5-minute polls |
| `server.py` (MCP) | 466 MiB | embedder resident for the whole Claude session |
| `server.py` from another session | 4 086 MiB | same, with no release |

The MCP server **connected** because the handshake does not touch the GPU; it died
on the first real call, when loading the embedder. The fixes, and what each one
actually delivered — re-measured **2026-11-10**, because an earlier version of this
section claimed more than the machine did:

| Fix | What it does |
|---|---|
| `release_observer` at the end of each round | releases model + tokenizer, moves the weights to the CPU and runs `gc` **before** `empty_cache` |
| `resolve_device` by headroom | `cuda` only with ≥ 2.5 GB free; below that, CPU instead of OOM |
| `WNNX_MEN_IDLE_EVICT` (600 s) | the MCP returns the idle store; the next search reloads in ~1.2 s |
| incremental fold | re-embeds **only** what is new (46 s → 1.1 s per round) and releases the embedder on **every** exit path |

**The earlier claim — "11 252 → 0 MiB at rest" — did not hold.** Measured on
2026-11-10 before these fixes: the idle watcher held **4 752 MiB** while the log
said `released model (VRAM returned to the system)` every round. Two causes, both
real:

1. **`model = None` does not return VRAM.** This is the classic PyTorch allocator
   behaviour: the Python reference disappears, the blocks remain *reserved* in
   cache, and the driver keeps reporting the process as a memory user. Only
   `torch.cuda.empty_cache()` returns it — and only after the object has been
   collected. Measured, in the right order:

   ```
   load Qwen3-Embedding-0.6B ......... 1 225 MB allocated
   del + gc.collect() ................ allocated=0, reserved=1 225 MB
   torch.cuda.empty_cache() .......... reserved=0 (returned to the driver)
   ```

2. **The common path never released.** `_fold_into_index` called `store.load()`
   (which loads the embedder) *before* checking whether there was anything new,
   and the early `return` — the path of most polls — skipped the release entirely.
   The release is now in a `finally`.

**Measured effect after the fixes** (same machine, RTX 5060 Ti 16 GB):

| Moment | Idle observer | GPU free |
|---|---:|---:|
| before | 4 752 MiB | 1 194 MiB |
| after | **344 MiB** | **13 682 MiB** |

The remaining 344 MiB is the process's CUDA context, not the model.

### What OpenCL does *not* cost

It was necessary to measure this in order not to blame the wrong component. An
empty OpenCL context on this driver costs **128 MiB**; with the 4 842×1024 corpus
and the top-K buffers, **~150 MiB**. The Madhava engine is not the source of the
retained VRAM — the PyTorch embedder is (1 225 MB). Without that measurement the
fix would have gone to the wrong place.

### Known debt in Madhava

`SpeedEngine::~SpeedEngine()` is empty (`src/speed_cpu.cpp:146`) and
`free_gpu_impl()` — which exists and is correct in `speed_opencl.cpp:675` — is
**never called anywhere**. It does not leak cumulatively (measured: creating and
destroying 5 engines stabilises at ~150 MB), but it means destroying an engine
does not return the OpenCL buffers. At ~150 MiB per context, that matters when
several engines are alive: `Store.commitment()` builds a second L2 engine on
demand and never frees it.

---

## Relevance: using Madhava's exactness to rank better

Concrete problem: one of your prompts (`"analyze the benchmark deeply"`) is a
**request**. An observation (`"recall went from 0.87 to 0.99 after raising
stage1_dim to 128"`) is a **finding**. Both sit close to a query about benchmarks,
so cosine similarity puts the request first — the opposite of what you want to
remember.

### Two attempts that failed (measured, not assumed)

| Approach | Result |
|---|---|
| Weight the vectors in the index + `speed` engine | **ignores the weights** — the speed engine renormalises internally |
| Weight the vectors in the index + staged L2 engine | honours the weights, but the Cauchy-Schwarz bound assumes a unit vector: **recall dropped to 0.83** |

The second is the dangerous one: the bound reported `0 violations` while being
wrong.

### What is done

The index stores **unweighted unit vectors** (Madhava's exactness applies in
full). Reweighting happens at query time, with a certificate:

1. retrieve the exact top-N by cosine — the engine's guarantee
2. score those N by **weight × cosine** — exact arithmetic in Python
3. keep the top-k
4. **prove** that nothing outside can enter: `max_weight × cosine_of_Nth < kth_score`

Step 4 is the auditable part: if a document ranked below the N-th retrieved, its
weighted score is at most `max_weight × c_N`. If the k-th chosen beats that,
nothing outside displaces it. The certificate prints both numbers — and says
`proven: false` instead of lying when it cannot.

### Measured result

60 real queries, k=10, **same index** (original measurement):

| Policy | distilled memories in the top-10 | certificate |
|---|---|---|
| `neutral` | 162 | 60/60 |
| `balanced` | **300** (+85%) | 60/60 |

Engine recall stays **1.000**. Cost: retrieval depth 12 instead of 10, ~1.5 ms per
query.

**Re-measured 2026-11-08 — the cost is larger than it looked.** 40 real queries,
k=15, this index:

| Policy | correct top-1 | median position of the exact doc | certificate |
|---|---|---|---|
| `neutral` | **39/40** | **1** | 39/40 |
| `balanced` | 13/40 | 3 | 35/40 |

The margin between 1st and 2nd place is stable (median 0.201, no tie below 0.01),
and both policies use the same depth (60 at k=15) — none of this is tie-breaking
noise. The `observer`/`user-prompt` weight ratio is 1.5×: any document from the
privileged source with a cosine within a factor of 1.5 of the winner overtakes it.
`balanced` gains curation and pays with a **wrong top-1 in 2 of every 3 queries**.
That is why the default became `neutral`; `balanced` remains available by name for
those who want the curation.

### Two things measured and discarded

- **Cross-encoder (`bge-reranker-v2-m3`)**: 71 → 70 distilled memories over 20
  queries, at **1 156 ms** per query. Not adopted.
- **MMR diversity**: λ=0.12 gave −1, λ=0.25 gave 0. The redundancy that *looks*
  bad (`"you should do..."` appears 175 times) is already well separated by
  cosine. The code exists, `DIVERSITY_LAMBDA = 0.0`.

### The honest limit

Weights fix **ranking**, not **coverage**. If the memory that answers your
question is not among the 12 best by cosine, no weight brings it. Measured: for
`"madhava recall went up"`, the best observation scores 0.497 against 0.633 for
the 10th place — a gap of 0.14 that no weight closes. The answer to that is more
memory, not better ordering.

To inspect the policies: `men relevance`.

---

## AAR — Agent Action Receipt

Madhava proves *retrieval*. AAR proves *agent behaviour*. They are different
things, and most of the "auditable AI" discourse conflates the two.

| | Madhava alone | with AAR |
|---|---|---|
| Proves | the search was complete | the agent performed action X, with parameters P, received O, and then did Y |
| Focus | retrieval | any action: search, tool, decision, payment |
| Positive path | correct top-K | what the agent did |
| Negative path | what was not wrongly excluded | what the agent did **not** do |

### Flow

```
agent calls memory_search
   -> Madhava executes (exact top-K)
   -> returns result + AuditCommitment
   -> AAR middleware assembles the receipt
   -> writes to the chained ledger (0600)
   -> returns result + receipt to the agent
```

Madhava's `AuditCommitment` goes **inside** the receipt (`commitment_digest`).
Without it, the receipt proves what the agent says happened, not what the engine
did.

### Structure

```json
{
  "seq": 1, "prev_hash": "0000...", "chain_hash": "5bc721db...",
  "action":  {"agent_id": "claude-code", "action": "memory_search",
              "params": {"k": 3, "query_digest": "9f2c..."}, "purpose": "..."},
  "evidence": {"candidates_examined": 4815, "candidates_excluded_by_bound": 0,
               "coverage": {"mode": "exhaustive-scan", "exhaustive": true},
               "commitment_digest": "...", "hits_digest": "..."},
  "outcome": {"returned": 3, "latency_ms": 0.4}
}
```

### Two decisions worth explaining

**The query is not recorded, only the digest.** A receipt is an audit trail, not a
keylogger. `query_digest` binds the receipt to the query without storing text that
may contain a secret.

**The coverage mode is derived, never presumed.** On this corpus the engine
examines all 4 815 candidates and prunes nothing. The receipt says
`exhaustive-scan` and explains: completeness here is an exhaustive scan, not a
Cauchy-Schwarz pruning certificate. A receipt announcing "12 345 documents
excluded, all proven" would be a lie. If pruning does happen, the mode becomes
`pruned-with-proof` and the numbers appear.

### Usage

```bash
men receipts              # latest receipts
men receipts --verify     # verifies the chain
men log                   # MCP activity: startups and retrievals
```

### Statusline

Claude Code calls the statusline command on every screen refresh, so it has to be
cheap. `men statusline` reads three things and nothing else: the manifest (JSON),
the last lines of the log, and `nvidia-smi` — without importing torch, numpy or
loading the index.

```bash
men statusline            # 🧠 men 4819 · gpu · 14.9GB free · 3 search(es)
men statusline --verbose  # + index path, dim and number of startups
```

The `gpu`/`cpu` field uses the **same rule as the embedder** (`resolve_device`):
cuda only when there is enough VRAM, and `WNNX_MEN_DEVICE=cpu|cuda` forces the
choice. It is the same value the `startup` entry writes to the log, so statusline
and `men log` never disagree.

Installation in `~/.claude/settings.json`:

```json
{
  "statusLine": {
    "type": "command",
    "command": "$HOME/.venvs/winnex-men/bin/men statusline"
  }
}
```

> **Performance note — and why there is now a native binary.**
>
> The command itself costs ~20 ms, but what is measured on the wall is **~0.83 s**:
> on this machine a `torchvision_fix.pth` in
> `~/.local/lib/python3.10/site-packages` makes `import torch` run in *every*
> Python process of the user. `-S` does not help, because `men` is a console
> script and does not pass the flag to the interpreter.
>
> This matters because Claude Code's statusline is re-executed **on every screen
> refresh**. Hence `native/men_status.cpp`: same line, same device rule, read from
> the same three files, without an interpreter.
>
> | Path | Per call |
> |---|---:|
> | `men statusline` (Python) | 0.83 s |
> | `native/men_status` (C++) | **0.025 s** |
> | full workspace statusline, with the native one | **0.03 s** |
>
> ```bash
> cd native && make && make install     # installs to ~/.winnex-men/bin/men_status
> make test                             # fails if the output diverges from Python
> ```
>
> The Python `men statusline` delegates to the binary when it exists
> (`WNNX_MEN_STATUS_BIN` or `native/men_status`) and keeps working without it.
> `make test` compares the two and **fails** on any divergence: a statusline that
> lies is worse than a slow one.

### Activity log

Receipts are the auditable proof; the log is what you **look at** to know what the
MCP has been doing. It is written at the start of each session and on every
`memory_search`, to `~/.winnex-men/men.log` (0600, one JSON line per event):

```bash
men log                   # last 30 events
men log --event search    # retrievals only
men log --event startup   # startups only
```

```
2026-11-08 07:11:22  STARTUP  4819 memories · dim=1024 · claude-mem=263, user-prompt=4550, observer=6
                      model=Qwen/Qwen3-Embedding-0.6B · built=2026-11-08T06:35:27
2026-11-08 07:11:25  SEARCH   34.8ms · 2 result(s) · ✔ violations=0 · index=4819
                      top=0.391 · user-prompt · prompt:3332, prompt:3301 · q#a0b097ce229c
```

The query text is **not** recorded — only a 12-character digest, to correlate
repeated calls. Same contract as the receipts: an auditable record, not a
keylogger.

The log goes to a file because the MCP speaks stdio with Claude Code; writing to
stdout would corrupt the protocol. It also goes to stderr, which is safe. To
disable: `WNNX_MEN_LOG_ENABLED=0`. For another path: `WNNX_MEN_LOG`.

MCP tool: `memory_receipt_verify`.

### Chain integrity

Each receipt commits the hash of the previous one. Editing, reordering or deleting
a receipt breaks verification. Tested: changing `outcome.returned` from 3 to 999
produces `"receipt 1: content does not match its chain hash"`.

This is not hardware WORM — it is a detectable chain. For legal proof you still
want an Ed25519 signature (which `tracer-gov` already has) and real append-only
storage.

## Licence

BSL 1.1 — the same as `winnex-madhava`.

---

## Automatic startup

Two things start on their own, and both were verified:

**1. The MCP server is in the `user` scope** — available in **all** projects, not
just this workspace:

```bash
claude mcp get winnex-men     # → Scope: User config (available in all your projects)
```

**2. The observer runs as a user service**, enabled with `Linger=yes` (`loginctl`
was already active), so it comes up at boot without a login:

```bash
systemctl --user is-enabled winnex-men-observer   # → enabled
systemctl --user status winnex-men-observer
```

The service waits for the GPU to free up (up to 30 min) rather than dying with OOM
when another process — a training run, a game, a manual batch — is using the card.
