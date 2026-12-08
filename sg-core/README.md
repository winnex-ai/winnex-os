# sg-core

The inference engine of Winnex AI OS. It reads weights from disk and runs a
transformer — CPU or OpenCL GPU — behind an OpenAI/Anthropic-compatible HTTP
surface.

```
/v1/chat/completions   /v1/messages   /v1/embeddings   /v1/models
/v1/device             /v1/ocr        /v1/audio/transcriptions
```

It has no Python in the inference path. The binary loads the checkpoint, runs
the forward pass and streams tokens; nothing between the file and the token is
interpreted.

## The `.wnxf` format — why it exists

`sg-core` can read safetensors (the Hugging Face checkpoint format) and GGUF
(from `llama.cpp`). Neither stores what this engine actually executes. `.wnxf`
is the format that does.

The measured baseline, Qwen3-4B:

| format | size | what it holds |
|---|---|---|
| safetensors (bf16) | 8,04 GB | bf16, 3 dtypes |
| GGUF Q8_0 | 4,27 GB | 13 dtypes declared, 3 usable by this engine |
| **`.wnxf` INT8** | **4,03 GB** | **3 dtypes, all executable** |

The size saving is modest and it is stated plainly: **5,7%** against GGUF Q8_0.
That is not the reason the format exists. These are:

**Memory is the ceiling, and the format is what moves it.** 4,03 GB against
8,04 GB is not a convenience — it is the difference between a model that fits
in a laptop alongside its browser and one that does not. The quantisation used
is symmetric INT8 with **one f32 scale per row**, measured at cosine 0,9987 per
matrix. A per-row scale costs 4 bytes for 2 560 values (0,0016 B/value) against
GGUF's f16 scale every 32 values (0,0625 B/value) — that gap is where the 5,7%
comes from.

**Three dtypes, and none of them can be refused.** The GGUF reader in this tree
declares names for `Q4_0` through `Q6_K` and then rejects all of them
(`gguf.cpp`: "only F32, F16, Q8_0"). A format that declares only what the engine
executes has no unreachable branch to discover at load time.

**Integrity per tensor, not per file.** Every tensor carries a 12-bit CRC in a
Golay G₂₄ code (`[24,12,8]`). A corrupted block is detected, and by construction
up to 3 bits of it are corrected. A truncated download or a bad sector fails on
the tensor that is damaged, with its name, instead of surfacing as a model that
loads and answers nonsense.

**Alignment to 64 bytes per tensor**, so the SIMD loads in the matmul kernels
work on aligned addresses in practice.

**The engine does not guess the format from the file extension — it takes the
file that is there.** If `model.wnxf` exists in the model directory, it *is* the
model. There is no silent fallback to `model.safetensors`, because a server
that loads a different file without saying so is the failure mode this format
exists to remove.

### Layout

Little-endian, like GGUF.

```
offset 0    "WNXF"                4 bytes
offset 4    version   uint32      4 bytes   (2)
offset 8    n_tensors uint32      4 bytes
offset 12   reserved  uint32      4 bytes
offset 16   tensor index          n_tensors × 112 bytes
...         padding to a multiple of 64
offset P    payload, each tensor aligned to 64
```

Each index entry is 112 bytes: `char name[56]`, `uint32 type`, `uint32 n_dims`,
`uint64 dims[4]`, `uint64 offset`, `uint32 n_bytes`, `uint32 golay`.

| type | bytes/value |
|---|---|
| `INT8 = 0` | 1 byte + one f32 scale per row (2-D tensors only) |
| `BF16 = 1` | 2 |
| `F32 = 2` | 4 |

Tensors smaller than `min_dim` on their first axis are stored as BF16 rather
than INT8: below that size the per-row scale costs more than the quantisation
saves.

## Converting a model

The converter streams. It reads one tensor, quantises it, writes it and frees
it — peak memory is the largest single tensor (99,6 MB in the 4B), not the
model. Converting the 4B by loading it whole took 19,9 GB of RSS and was killed
by the OOM killer; that path no longer exists.

```sh
# build it
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target sg_converter -j"$(nproc)"

# safetensors -> .wnxf
./build/sg_converter /path/to/model.safetensors /path/to/model.wnxf

# GGUF -> .wnxf
./build/sg_converter /path/to/model.gguf /path/to/model.wnxf

# third argument: minimum first-axis size for INT8 (default 256)
./build/sg_converter in.safetensors out.wnxf 512
```

The input format comes from the **extension** — `.gguf` or `.safetensors`. The
tensor names are normalised to the Hugging Face vocabulary on the way in, so the
engine asks for `model.layers.0.self_attn.q_proj.weight` no matter which file
the numbers came from.

### Sharded checkpoints

Large checkpoints ship as `model-00001-of-0000N.safetensors` with an index.
Join them first:

```sh
cmake --build build --target juntar_shards -j"$(nproc)"
./build/juntar_shards /path/to/snapshot /path/to/model.safetensors
./build/sg_converter /path/to/model.safetensors /path/to/model.wnxf
```

`sg-core` itself reads sharded safetensors directly through the index (with
`mmap`, so the payload is paged on demand), but the converter takes one file.

### A model directory

The engine is given a **directory**, not a file:

```
/path/to/model/
    config.json            required — architecture and dimensions
    tokenizer.json         required — the engine refuses to guess a vocabulary
    model.wnxf             the weights (or model.safetensors)
    tokenizer_config.json  optional — chat template
```

The tokenizer must travel with the weights. A `.wnxf` on its own is not
servable, and the engine says so by name instead of producing tokens from a
vocabulary that does not match the weights.

## Which models can be converted

Anything whose weights can be read as a matrix in `[out_features,
in_features]` order — which is every decoder-only transformer checkpoint in
safetensors or GGUF.

**Tested end to end**, converted and run: Qwen3-4B (36 layers, GQA 32/8,
per-head QK RMSNorm, tied embeddings), Qwen2.5-0.5B, the 0.6B embedding encoder.

**Architectures the engine has code paths for**: Qwen3, Qwen2/Qwen2.5, Llama.
The forward pass implements RoPE in the `rotate_half` convention, GQA, RMSNorm,
SwiGLU and both tied and separate `lm_head`.

**Not convertible today**: Mixture-of-Experts checkpoints (the forward pass has
no router), and models whose vocabulary exists only inside a GGUF — a GGUF-only
checkpoint has to be exported with a `tokenizer.json` first, because this engine
takes the tokenizer as JSON and will not read it back out of GGUF metadata.

If `config.json` says something the forward pass cannot execute, the engine
fails at load with the field named. It does not run a partial model.

## Running it

```sh
./build/sg-core /path/to/model --port 30001
./build/sg-core /path/to/model --port 30001 --cpu      # no OpenCL
```

```sh
curl -s http://127.0.0.1:30001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"A capital do Brasil e"}],
       "max_tokens":16,"temperature":0}'
```

```json
{"choices":[{"message":{"role":"assistant",
  "content":"A capital do Brasil é **Brasília**"}}]}
```

## Verifying a conversion

Two questions, and they are different questions:

**"Did the numbers survive the conversion?"** — compare the `.wnxf` against the
safetensors it came from, tensor by tensor:

```sh
cmake --build build --target comparar_wnxf -j"$(nproc)"
./build/comparar_wnxf /path/to/model.safetensors /path/to/model.wnxf
#  comparados=398 ruins=0 ausentes=0 | pior cos=0.99988977 ...
```

**"Does it still answer?"** — run the same prompt against both and read the
text. This is the check that catches a defect a cosine cannot see. On
2026-12-08 the tensor comparison above reported `ruins=0` while the `.wnxf`
answered `"\n do\n do \n \n do\n"` — the file was correct and the loading path
was not. The cause is in `src/forward.cpp` under `load_layer`, and the test that
now guards it is `tests/test_ramos_de_carga.cpp`.

## Environment

| variable | effect |
|---|---|
| `WINNEX_WEIGHT_QUANT=0` | ignore the quantised path and run everything in f32 |
| `WINNEX_WEIGHT_QUANT=8` | quantise on load (for checkpoints that are not `.wnxf`) |
| `WINNEX_WEIGHT_QUANT=4` | 4-bit FBB path — cosine 0,98 per matrix, compounds over layers |
| `WINNEX_LMHEAD_BLOCK` | rows per `lm_head` block; tuning knob, measured defaults |
| `WINNEX_PHASE_TIMERS=1` | per-phase timing on stderr |

For a `.wnxf`, the quantised path is the default and needs no variable: the file
already holds the bytes the kernel wants. `WINNEX_WEIGHT_QUANT=0` exists to
measure the difference.

## Tests

```sh
cmake -B build -DBUILD_TESTING=ON
cd build && ctest --output-on-failure
```

Tests that need a model skip with exit code 77 and say so — a skip is reported
as a skip, never as a pass.
