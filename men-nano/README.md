# winnex-men-nano

Isolated memory and native inference from Winnex. **Independent of Claude.**

This package grew out of `winnex-claude-men`: it reuses the *idea* (Store +
madhava + embedder) but not the coupled code. It does not import `mcp`, does not
read session transcripts, and does not touch `~/.winnex-men`.

## The only two sources

| base | content | origin |
|---|---|---|
| `docs` | public documentation | `winnex-mail/docs/` (source of docs.winnex.ai) |
| `geral` | factual knowledge (geography, history, science) | Wikipedia PT-BR |

**There is no third source and no fallback.** If the search returns nothing above
the similarity floor, the answer is "I do not have that information" — the model is
not called.

This is a design decision, not a limitation: a 0.5B answering from its own memory
hallucinates (*"the capital of France is in the São Paulo region"*, measured
2026-11-11). Retrieved context is what sustains quality.

## Installation

```bash
pip install -e .              # core
pip install -e ".[datasets]"  # + MMLU ingest (pandas, pyarrow)
```

Requires `winnex-madhava`, `winnex-nano` and `winnex-claude-men` **only** for the
embedder (`Qwen3-Embedding-0.6B`) — the same model, so the indexes are comparable.

## Building the bases

```bash
# docs.winnex.ai
python -m winnex_men_nano.cli build --base docs \
    --root ~/winnex-mail/docs --device cuda

# factual knowledge (Wikipedia PT-BR)
python -m winnex_men_nano.cli build --base geral \
    --wiki /path/to/0000.parquet --limit 5000 --device cuda
```

## Querying

```bash
python -m winnex_men_nano.cli search --base docs \
    --query "what is madhava" -k 3
```

## Serving

```bash
export WINNEX_GATEWAY_TOKEN=$(cat ~/winnex-ai-gateway/gateway-secret.conf)
export WINNEX_NANO_MODEL=~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/<hash>
python -m winnex_men_nano.server --port 8084
```

The server listens on `127.0.0.1` and expects a reverse proxy in front of it.

## Measured decisions (2026-11-11)

| Decision | Evidence |
|---|---|
| `audit_exhaustive=True` in the index | With the fast path, dim=1024/n=1000 returned `[0,441,943]` instead of `[0,287,481]` (brute force). With exhaustive, exact. |
| `min_score = 0.34` | A PT-BR query against an English document scores ~0.386; English ~0.467; noise ≤0.30. |
| engine `k` fixed | `search(k=3)` returned 6 items because the engine cut by its own k. |
| 0.5B instead of 1.5B | 81.9 tok/s vs 42.8 tok/s on OpenCL. RAG compensates for the smaller capacity. |
| No fallback | The 0.5B hallucinates without context; with context it is correct. |

## Known bottlenecks

- **Embedder on GPU: 88 docs/s** (measured: 89 859 chunks in 1017 s). On CPU it
  drops to 6.4 docs/s — always use `--device cuda` for indexing.
- **The madhava build is not a bottleneck**: 1.54 s for 89 859 vectors of dim 1024.
- **Cross-lingual lowers the score**: English document + PT-BR question gives ~0.386
  against ~0.467 in English. That is why the factual base is in Portuguese — with
  it, scores rise to 0.69–0.81.
- **Sharded checkpoints** (`model.safetensors.index.json`) are not supported by
  `winnex-nano` — single-file `model.safetensors` only.
- NVIDIA does not answer `CL_DEVICE_GLOBAL_MEM_FREE_MEMORY` (returns 0); nano works
  around it by using the total memory.
