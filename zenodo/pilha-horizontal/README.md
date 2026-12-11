# The Horizontal Stack of a Native Inference Engine: Docker Deployment, Per-Phase Token Anatomy, and the int8 Weight-Format Bugs Found by Building It

**Date:** 2026-12-11
**Author:** Winnex AI (`pay@winnex.ai`)
**License:** BSL 1.1

---

## Abstract

This deposit documents the horizontal serving stack of Winnex AI OS — a
C++17/C++20 inference engine with no machine-learning runtime underneath it —
packaged as two Docker images (`winnexai/sg-core`, `winnexai/gateway`) and
published to Docker Hub. It contains four things that are not commonly
published together:

1. **A per-phase decomposition of the cost of a single decoded token**, at
   per-layer granularity, with an explicit *unmeasured residual* that states
   how much of the layer fell outside the instrument. Measured on Qwen3-4B,
   both on CPU and on an NVIDIA RTX 5060 Ti, from the same binary that serves
   the model.

2. **Three cases where the aggregate number pointed at the wrong place**, and
   the decomposition refuted it. In each case the bottleneck *moved* rather
   than disappeared — which is what a correct measurement of a correct fix
   looks like, and what no throughput figure can show.

3. **Two real defects in the engine's own weight format (`.wnxf`) on GPU**,
   found only by building and running the container, with the reproduction
   and the regression test that now guards each.

4. **A measured account of what a container gives up** when it hosts an agent
   that normally isolates itself with bubblewrap, stated as a declared loss
   rather than a silent workaround.

---

## 1. The stack

```
   client
      │  POST /v1/chat/completions   Authorization: Bearer <token>
      ▼
┌──────────────────────────────────────────┐
│ winnexai/gateway            134 MB image │
│   FastAPI :8084 → token, quota, rate limit│
│   │                                       │
│   └─ subprocess ──> winnex-code (agent)   │
│        │  HTTP :30001                     │
└────────┼─────────────────────────────────┘
         │   shared network namespace
┌────────▼─────────────────────────────────┐
│ winnexai/sg-core            469 MB image │
│   the engine: OpenCL, tokenizer, forward  │
│   └─ reads /modelo/... (read-only mount)  │
└──────────────────────────────────────────┘
```

Three layers, **two images**. The agent has no image of its own because the
gateway runs it as a child process; the engine has one because it is the only
component that speaks OpenCL.

The model is **mounted, never baked**: 4.03 GB (int8 `.wnxf`) or 8.04 GB
(safetensors bf16) as a read-only volume. An image that embedded the weights
would be 8 GB and would make changing models a rebuild.

---

## 2. The instrument

`PhaseTimers` is a global struct with a scoped accumulator per phase, enabled
by `--medir-fases` or `WINNEX_PHASE_TIMERS=1`.

Per layer, in decode (`seq_len == 1`):

| slot | what it measures |
|---|---|
| `qkv` | the three Q/K/V projections |
| `attn` | the attention itself, separate from building Q/K/V |
| `oproj` | the O projection, alone |
| `mlp` | gate + up + down + SiLU |
| `norm` | RMSNorm (input and post-attention) |
| `rope` | RoPE |
| `kvmem` | the K/V memcpy into the cache |
| `load` | `load_layer` — weight loading |
| **`NAO_MEDIDO`** | **`1 layer − Σ phases`** |

The last row is what gives the rest its value. Without it, every measured
phase looks larger than it is and the diagnosis closes early.

### 2.1. An instrument defect that cost a session

The `--medir-fases` flag **enabled nothing**. The `medir_fases` field was
written in four places and read in zero; the real state came from `getenv`,
evaluated during static initialisation of `forward.cpp` — before `main`
existed.

The symptom was exactly what a broken instrument produces: the flag was set,
nothing appeared, and the natural conclusion ("the engine does not have this
information") was false. The fix was a tri-state field plus a runtime setter,
because `setenv` after static-init does not change what was already read.

**Recorded lesson:** an instrument that measures nothing must *fail loudly*. A
silent `false` is indistinguishable from "this phase does not exist".

---

## 3. The decomposition, and what it refuted

### 3.1. The dominant phase was `load`, and it was not I/O

Qwen3-4B on CPU:

```
1 layer  = 84.56 ms
  load   = 71.54 ms   (84.6%)
  attn   =  0.001 ms
```

`load` is the engine's name for weight loading. The natural reading is **disk
I/O**. It was wrong: the file is 4.03 GB, the mmap is lazy, and the disk
delivers 6.40 GB/s — 0.63 s for the whole model, once.

What `load` measured was `Wnxf::int8_transposto`: allocate a new matrix and
transpose, for seven projections of every layer, **on every token**. Work that
does not depend on the token. Measured in isolation: 74.4 ms per layer,
2,679 ms per token.

| configuration | wall | tok/s | `load`/layer | `TOTAL` |
|---|---|---|---|---|
| no cache | 294.7 s | 0.16 | 70.1 ms | 4,470 ms/tok |
| with cache | 100.0 s | 0.48 | 0.015 ms | 1,511 ms/tok |

`load` fell 4,600×; the token fell 2.96×. **The gap between the two declines is
the diagnosis**: `load` was 84% of the token and stopped being so, and what
remained was something else the instrument then named.

### 3.2. The fix moved the bottleneck

With `load` resolved, the same instrument pointed at `lm_head = 1,448 ms`, 96%
of the token: it read the `vocab × H` table (151,669 × 2,560, 1.55 GB in f32)
to produce **one** vector of logits, dequantising 580 MB per token.

| stage | `lm_head` | token |
|---|---|---|
| before | 1,448 ms | 1,511 ms |
| after | 137 ms | 238.8 ms |

Same 192-token request, whole chain: **275.6 s → 47.1 s (5.86×)**. At no step
was the bandwidth ceiling the limiter.

### 3.3. The device execution shows something different

Same instrument, same model, `device` mode on an RTX 5060 Ti:

| phase | ms/layer | % of layer |
|---|---|---|
| `mlp` | 0.447 | 48.6% |
| `attn` | 0.265 | 28.8% |
| `qkv` | 0.106 | 11.5% |
| `oproj` | 0.078 | 8.5% |
| `load` | 0.003 | 0.3% |
| `NAO_MEDIDO` | 0.055 | 6.0% |
| **1 layer** | **0.92** | |
| `lm_head` | 2.80 | (outside the layer) |
| **TOTAL** | **35.46 ms/token** | **28.2 tok/s** |

Two readings change on the GPU:

1. **`load` stops being a problem in both modes** — 0.003 ms here, 0.015 ms on
   CPU. The fix is not an artefact of the CPU path.
2. **The dominant phase becomes the MLP, not attention.** Optimising `attn`
   first would be looking at second place.

And a third number only the GPU produces: `NAO_MEDIDO` falls from 66% (CPU) to
6% (device). On CPU, two thirds of the layer was outside the stopwatch; on the
device the instrument sees almost everything.

### 3.4. The full int8 path

The `.wnxf` served in `device` mode is the path the format exists to enable.
Same machine, same 256-token request:

| path | TOTAL | tok/s | `load`/layer |
|---|---|---|---|
| safetensors bf16 (`device`) | 35.46 ms | 28.2 | 0.003 ms |
| `.wnxf` int8 (`device`) | 34.1 ms | 29.3 | 0.005 ms |

The difference is small, and that is a result. On this card decode is **not
weight-bandwidth-bound**: 4.03 GB per token at 34 ms would be 118 GB/s,
against ~448 GB/s peak. What limits is kernel launch and per-projection
synchronisation latency — 7 × 36 = 252 per token — which the format does not
change.

"int8 equals bf16" and "int8 halves the bytes" are both true, and only the
decomposition says which one matters here.

### 3.5. A negative residual: the instrument audits itself

In one measurement `NAO_MEDIDO` came out at **−5%**. A negative residual is
impossible if the phases are disjoint and the layer is the whole — and that is
exactly what revealed two `ScopedTimer`s nested over the same region. The slot
was wrong not by imprecision but by **double counting**, and the sign exposed
it.

An instrument that only reports what it measured has no way to audit itself.
The residual is what turns the table into an argument.

---

## 4. Two real defects in the int8 weight format on GPU

Both were found by building and running the container, and neither was visible
from the source.

### 4.1. The prefill could not find the int8 weight

`.wnxf` in `device` mode **served not a single request**:

```
[int8] cache de pesos ligado: ...
[gpu] fit=1 warmed=1 total=14.99GB devbytes=3.39GB
{"type":"error":{"error":{"message":"ForwardGpu: weight not resident: L0.q_proj"}}}
```

`warm_stream_layer_int8` uploads the seven projections into `tagged_q8`;
`matmul_device` consulted `tagged_q8` only when `seq == 1`. Prefill is
`seq > 1`, so it fell through to `weight_buffer(..., require_existing=true)`,
looked in `tagged` — where the byte never was — and threw. **Every request
begins with a prefill**, so "decode only" means "never".

The fix is a `gemm_bias_int8` kernel plus the `seq > 1` dispatch. The kernel
loads `char` and multiplies by the per-row scale **after** the reduction;
pointing an 8-bit buffer at the float `gemm_bias` would read 4 bytes per
weight, which is what the format exists to avoid.

### 4.2. The `.wnxf` on disk was corrupt

After the fix the engine stopped refusing and answered `!!!!!!!!!!!!!!!!`.

Not the same bug. The `.wnxf` was written by the defective writer:
**109 of 253 INT8 tensors had NaN or negative scales.** Regenerated with the
current `sg_converter`: 253 healthy, 0 corrupt, correct text at 29.3 tok/s.

### 4.3. Why no test caught the first one

Every section of `sg_prova_int8_gpu` measured `seq == 1`. The prefill path did
not exist, so none exercised it — the same pattern as the `tile_m=256` defect:
**a test whose `seq` never reaches the new path does not cover it.** The new
section 6.5 drives the tag through the production path and compares 64
positions against the host: `max|d| = 5.96e-08`.

---

## 5. What the container gives up

The agent normally isolates each shell inside a disposable container, or under
bubblewrap in `device` mode. Inside a container, neither works:
`bwrap: Creating new namespace failed: Operation not permitted` — Docker
blocks unprivileged user namespaces.

The agent's available modes, and the verdict of each inside a container:

| mode | inside a container |
|---|---|
| `container` | no — needs a Docker daemon |
| `environment` | no — same |
| `remote` | no — needs another host |
| `plan` | works, but **returns a plan, not an answer** |
| `device` | **works** — this is the one |

`plan` was measured and rejected: the agent answered *"1. Research the
geographical... 2. Identify key facts..."*. That is the mode's contract — an
investigation ending in a plan — and for a chat endpoint it is the wrong
answer in the right format.

**The declared loss:** the agent has one isolation layer (the container), not
two. `allowed_root` still pins it to the account directory within that layer.
Anyone wanting the second layer runs the stack on the host under systemd.

---

## 6. Reproduction

```bash
WINNEX_MODELO=/path/to/qwen3-4b \
WINNEX_GATEWAY_TOKEN=$(openssl rand -hex 24) \
docker compose -f docker-compose.horizontal.yml up -d
```

Measured with the images pulled from Docker Hub (not the local build cache):

```
GET  /health  no token             200  status ok, engine_present true
POST /v1/chat/completions no token 401
POST with invalid token            401
POST with valid token              200  correct answer, 2.0 s
POST ... "stream": true            200  data: {...} token by token
engine mode                        device
VRAM                               7,980 MiB
card                               RTX 5060 Ti, 16 GB
```

Digests:

```
winnexai/sg-core:v1   sha256:93bdc79c81bde858859d729025d98259a0a49d14fdf18c1d1c258dbc67c8606f
winnexai/gateway:v1   sha256:c20f4ed302514cfffb72d6e10111b01eae3cf33894b045035b94758d4c4799f2
```

The engine's own test suite inside the build: **100% tests passed, 12 of 12**.

---

## 7. Limitations

- **One card, one model.** Every figure is Qwen3-4B on two 16 GB cards. The
  shape of the cost should hold across sizes; the magnitude will not.
- **CPU `NAO_MEDIDO` is still 66%.** The decomposition is good in `device`
  and incomplete on CPU. The missing phases are named in §2; what is missing
  is instrumentation for them.
- **GPU figures use the accumulated average.** `[decode]` reports the mean
  since process start, not steady state. Measured: over a 243-token run
  `lm_head` gave 29.01 → 25.09 → 22.19 (decreasing, converging on 10.67
  measured in a fresh process). The §3.3 numbers are steady state, measured
  after warm-up — but the 2× gap between accumulated average and steady state
  is real and is stated rather than hidden.
- **Prefill is not in this decomposition.** It has its own slots
  (`p_proj`, `p_attn`, `p_mlp`, `p_norm`, `p_rope`, `p_kv`, `p_load`),
  measured with `seq_len > 1`, and deserves its own document.
- **Scanned-PDF OCR is off in the image.** The build uses the explicit
  `WINNEX_SEM_LLAMA=ON` opt-out. A PDF whose page is an image comes back as
  `"ilegivel"`; text and text-layer PDFs keep working.

---

## 8. Files in this deposit

| file | what it is |
|---|---|
| `ANATOMIA_DO_TOKEN_20261211.md` | the per-phase breakdown in full |
| `INT8_GPU_DOIS_BUGS_20261211.md` | both defects, with reproduction |
| `DOCKER.md` | the deployment guide for the horizontal stack |
| `docker-compose.horizontal.yml` | the stack definition, with the why of each option |

Code references: `sg-core/src/forward.cpp` (`PhaseTimers`, `ScopedTimer`,
`fases_ligar`, `materialise_int8`), `sg-core/src/forward_gpu.cpp`
(`gemm_bias_int8`, `gemv_bias_int8`, `lanca_gemm_int8_tag`),
`sg-core/src/serve.cpp` (`--medir-fases`), `sg-core/tests/prova_int8_gpu.cpp`
(section 6.5), `sg-core/tests/test_cache_int8.cpp`.

Source: <https://github.com/winnex-ai/winnex-os>
Images: <https://hub.docker.com/u/winnexai>
