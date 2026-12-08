# Winnex AI OS

A sovereign AI stack: a native transformer engine with its own weight format, a
coding agent, a retrieval layer with a proven pruning bound, and a bootable USB
stick that brings its own model.

**Nothing between the weights and the token is interpreted.** No Python in the
inference path, no model server, no framework.

```
149 C++   ·   85 Python   ·   464 files   ·   one 2.7 MB agent binary
```

---

## Why this exists

Running a model usually means renting three layers you do not control: the
inference server, the weight format, and the data path. This tree replaces each
with something that can be read, measured and audited on the machine it runs on.

That is not a slogan here — it is the structure of the code. The engine refuses
to load a model whose `config.json` declares something the forward pass cannot
execute. It does not fall back to another weight file silently. It fails with the
field named.

---

## The pieces

| | | |
|---|---|---|
| **[`sg-core/`](sg-core/README.md)** | Inference engine | C++ transformer, CPU or OpenCL. Reads its own `.wnxf` format. OpenAI/Anthropic-compatible HTTP surface: `/v1/chat/completions`, `/v1/messages`, `/v1/embeddings`, `/v1/ocr`, `/v1/audio/transcriptions`. |
| **[`core/`](core/README.md)** | Coding agent | C++20, Anthropic Messages protocol, runs tools, keeps context inside a budget. Only OpenSSL and a vendored JSON library. Also builds the bootable disk. |
| **[`gateway/`](gateway/README.md)** | HTTP gateway | Exposes the agent to a web front end. Per-account workspace isolation, attachments, sessions, rate limits. |
| **[`memoria/`](memoria/README.md)** | Permanent memory | What an operator uploads through the panel, vectorised and grouped, is what a visitor of that group receives in the prompt. |
| **[`men/`](men/README.md)** | Local memory for Claude Code | Replaces API-based semantic search with a local index that works offline and answers with a mathematical proof of what it excluded. |
| **[`men-nano/`](men-nano/README.md)** | Isolated memory | Independent of Claude. Native inference, no MCP, no external API. |
| **[`demo/`](demo/README.md)** | Public demo | Operations notes for the deployed instance. |

---

## `.wnxf` — the weight format

Measured on Qwen3-4B:

| format | size | what it holds |
|---|---|---|
| safetensors (bf16) | 8.04 GB | bf16, 3 dtypes |
| GGUF Q8_0 | 4.27 GB | 13 dtypes declared, 3 usable here |
| **`.wnxf` INT8** | **4.03 GB** | **3 dtypes, all executable** |

The size gain against Q8_0 is **5.7%**, and it is stated plainly because it is
not the reason the format exists. These are:

- **Memory is the ceiling.** 4.03 GB against 8.04 GB is the difference between a
  model that fits beside a browser and one that does not.
- **No unreachable dtype.** GGUF declares `Q4_0` through `Q6_K` and this engine
  rejects all of them. A format that declares only what the engine executes has
  no branch to discover at load time.
- **Integrity per tensor.** Every tensor carries a 12-bit CRC in a Golay G₂₄
  code: a corrupted block is detected, and up to 3 bits of it corrected. A
  truncated download fails on the damaged tensor, with its name.

Quantisation is symmetric INT8 with **one f32 scale per row** — error bounded by
half a step, per-matrix cosine 0.9987. A per-row scale costs 4 bytes for 2 560
values (0.0016 B/value) against GGUF's f16 scale every 32 (0.0625 B/value).

```bash
# convert, verify, serve
./build/sg_converter in.safetensors model.wnxf
./build/comparar_wnxf in.safetensors model.wnxf    # tensor by tensor
./build/sg-core /path/to/model --port 30001
```

Full details — layout, dtype table, alignment, which models convert — in
**[`sg-core/README.md`](sg-core/README.md)**.

---

## The mathematics

Every equation below is read out of the code that executes it, with the
measurement that justifies it. The complete document, with the rejected
proposals and their numbers, is the archived deposit:

**DOI [10.5281/zenodo.24980334](https://zenodo.org/records/24980334)**

| | |
|---|---|
| Normalisation | RMSNorm — no mean subtraction |
| Position | RoPE, `rotate_half` convention. Two wrong conventions are documented in the code with the perplexity they produced (2.5·10⁷ against 37.4) |
| Attention | Causal, grouped-query (32 query / 8 KV heads), **exact softmax** — no top-k, no sparsity |
| MLP | SwiGLU |
| Numerics | bf16 in the projections, **f32 in norms, attention and the residual stream** — so the error stays confined instead of compounding over 36 layers |
| Search | Cauchy–Schwarz pruning with a proven slack term; `bound_violations ≠ 0` is a bug by construction |
| Audit | SHA3-256 append-only chain, signature kept outside the block by design |

Measured: prefill **133.1 tok/s** at 64 tokens, **75.6** at 1024; end-to-end
service **101–107 tok/s** (previously 46.0); a **6.5×** kernel speedup; search
certificate proving **10 of 17** documents outside the top-6 with zero
violations and exact recall.

---

## The bootable stick

`core/boot/mkstick.sh` builds a minimal Linux that boots straight into the agent
and carries **its own engine and model**. It does not need a network, and it does
not ask for someone else's API key — that is the point of the artifact.

```
GPT → p1 FAT32 (EFI/BOOT/BOOTX64.EFI, /boot/vmlinuz, /boot/initramfs.img)
    → grub → /init (busybox) → mount p2 squashfs
    → switch_root /opt/winnex/winnex --init
```

The engine inside must be **musl**, not glibc; the script refuses to copy a host
binary that would not run on the target. `core/boot/Dockerfile.minimal` builds it.

---

## Building

```bash
# the engine
cd sg-core
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure

# the agent
cd core
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
```

Requirements: a C++20 compiler, CMake ≥ 3.16, OpenSSL. The GPU path needs an
OpenCL ICD; without one the engine runs on the CPU and says so.
`sg-core` has no external dependencies at all — the JSON parser and the
tokeniser are in the tree.

Tests that need a model **skip with exit code 77 and say so**. A skip is reported
as a skip, never as a pass.

---

## What this is not

Stated plainly, because a repository that only lists strengths cannot be audited:

- **Mixture-of-experts checkpoints are not supported.** There is no router in the
  forward pass. The engine fails at load, with the field named.
- **A GGUF with no `tokenizer.json` is not servable.** The tokeniser is JSON and
  is not read back out of GGUF metadata.
- **The 4-bit path is opt-in and compounds.** Per-matrix cosine 0.98 is not a
  quality claim; perplexity is the honest metric and it is worse.
- **Embeddings have no batch.** One text at a time — the ceiling on document
  ingestion is real and measured.
- **ASR and TTS are declared but not started by default.** They need codecs that
  are not on disk.

The archived deposit lists three further proposals that were measured and
**rejected**, including one measurement that is invalid as implemented. They are
there because a negative result with a number is worth more than a positive claim
without one.

---

## Licence

**BSL 1.1** — Business Source Licence, converting to an open licence after the
change date. See [LICENSE](LICENSE).

`pay@winnex.ai` · Winnex Brasil Soluções Empresariais LTDA-ME
