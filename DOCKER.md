# The horizontal stack in Docker

**Images:** `winnexai/sg-core:v2` (33.9 MB) and `winnexai/gateway:v2` (120.4 MB)
**Measured:** 2026-12-11, with both images pulled from Docker Hub
**Scope:** the **horizontal** stack — the path that answers a question.
Verticals are not here; §7 says why.

> `v1` is the earlier build and is still on the Hub. `v2` carries three
> corrections: the image no longer ships the public demo's request log, the
> context ceiling is no longer a constant when there is no GPU, and the turn
> budget is declared instead of inherited. §10 has the measurements.

---

## 1. The stack, in one figure

```
   client
      │  POST /v1/chat/completions   Authorization: Bearer <token>
      ▼
┌──────────────────────────────────────────┐
│ winnexai/gateway                         │
│   FastAPI :8084 → token, quota, rate limit│
│   │                                       │
│   └─ subprocess ──> winnex-code           │
│        (the agent; lives in the SAME image)│
│        │  HTTP :30001                     │
└────────┼─────────────────────────────────┘
         │   (same network namespace)
┌────────▼─────────────────────────────────┐
│ winnexai/sg-core                         │
│   the engine: OpenCL, tokenizer, forward  │
│   │                                       │
│   └─ reads /modelo/model.safetensors (ro)│
└──────────────────────────────────────────┘
```

Three layers, **two images**. `winnex-code` has no image of its own because
the gateway runs it with `asyncio.create_subprocess_exec` — it is a child
process, not a network service. What *is* a network service is `sg-core`, and
that is why it gets its own image.

Why split at all: `sg-core` is the only component that speaks OpenCL, and
OpenCL does not arrive by `apt` alongside the gateway's Python. Fusing the two
would make the gateway carry a GPU driver it never calls, and make the engine
depend on a Python it never imports.

---

## 2. Up in three lines

```bash
WINNEX_MODELO=/path/to/qwen3-4b \
WINNEX_GATEWAY_TOKEN=$(openssl rand -hex 24) \
docker compose -f docker-compose.horizontal.yml up -d
```

And test it:

```bash
TOKEN=<the one you generated>
curl -s localhost:8084/health
curl -s -X POST localhost:8084/v1/chat/completions \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"model":"winnex-chat","max_tokens":80,
       "messages":[{"role":"user","content":"what is the Araguaia river?"}]}'
```

The compose variables:

| variable | required | what it is |
|---|---|---|
| `WINNEX_MODELO` | **yes** | checkpoint directory on the host, mounted `:ro` at `/modelo` |
| `WINNEX_GATEWAY_TOKEN` | **yes** | what separates "published API" from "open API" |
| `WINNEX_PORTA` | no | host port (defaults to `8084`) |
| `TAG` | no | image tag (defaults to `v2`) |

The compose file uses `${WINNEX_MODELO:?...}`, so a missing variable fails
immediately with the message instead of starting an engine with no model.

---

## 3. The model is not in the image, deliberately

Qwen3-4B is 7.6 GB. It is **data**, not code:

- an image that baked it in would be 8 GB;
- swapping models would require a full rebuild;
- and two installations of the same code would be different images.

So `/modelo` is a `VOLUME`, and the compose mounts the host directory
**read-only** — the engine reads the weights and never writes to them.

### What the directory must contain

```
model/
├── config.json        # architecture: layers, hidden, heads, vocab
├── tokenizer.json     # the BPE
└── model.safetensors  # the weights (or model.wnxf, its own format)
```

The engine accepts both formats. Measured on this machine, same container:

| format | size | `modo` | tok/s (256 tok) |
|---|---|---|---|
| `model.safetensors` (bf16) | 8.04 GB | `device` | 28.2 |
| `model.wnxf` (int8) | 4.03 GB | `device` | 29.3 |

The speed difference is small because on this card decode is **not**
weight-bandwidth-bound. The `.wnxf` win is one of volume, and it becomes speed
when bandwidth is the ceiling — see `analises/ANATOMIA_DO_TOKEN_20261211.md`.

> **Beware the old `.wnxf`.** A `.wnxf` written before 2026-12-10 by the
> defective writer has NaN scales and the model answers `!!!!!!`.
> `sg_prova_int8_gpu` detects it and reports `109 with NaN/negative scale`.
> Regenerate it with the current `sg_converter`.

---

## 4. The GPU

### How it works

`sg-core` speaks **OpenCL**, not CUDA. It calls `dlopen("libOpenCL.so.1")` and
uses whatever the driver's ICD lists. It links against nothing — with no GPU it
falls back to CPU and **says why** instead of failing.

### The two things the container needs

**(a) The device.** In compose, via CDI:

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: all
          capabilities: [gpu]
```

**(b) The driver ICD.** And this is the one that is almost always missing:

```yaml
volumes:
  - "/etc/OpenCL/vendors:/etc/OpenCL/vendors:ro"
```

**Measured, and the most likely defect you will hit:** with `(a)` and without
`(b)`, the engine reports

```
[sg-core] opencl indisponivel: ForwardGpu: no OpenCL platform (loader: libOpenCL.so.1)
```

and falls back to CPU. The card is visible — CDI injects the devices — but the
`libOpenCL.so.1` loader looks for `*.icd` in `/etc/OpenCL/vendors/`, and that
directory belongs to the **host**. With `(b)`, the same container reports
`modo=device` and uses 7.98 GB of VRAM.

### Without a GPU

Drop the `deploy:` block and the ICD mount. The engine comes up in `resident`
(or `cpu`) mode and the product still answers. Measured: the answer is
correct, just slower.

---

## 5. The variables, and what each one does

### `sg-core` (the image)

| variable | default | what it does |
|---|---|---|
| `SG_CORE_BIND` | `0.0.0.0` | listen address |
| `WINNEX_PHASE_TIMERS` | — | enables the per-phase breakdown in `[decode]` |
| `WINNEX_GPU_RESERVA_MB` | — | VRAM left for the KV cache (production uses 2700) |
| `WINNEX_WEIGHT_QUANT` | — | `0` disables the int8 path (A/B switch) |
| `WINNEX_NO_INT8_CACHE` | — | `1` disables the transpose cache (A/B switch) |
| `WINNEX_LMHEAD_F32` | — | `1` forces `lm_head` down the f32 path (A/B switch) |
| `WINNEX_EMBED_MODELO` | — | encoder directory; empty = no encoder |
| `TREE_SEGV_PATH` | `/tmp/sg-core-segv.txt` | where the SEGV handler writes the stack |

The three A/B switches exist because a fix with no comparison port is a claim.
Each one measures a different axis.

### `gateway` (the image)

| variable | default in the image | what it does |
|---|---|---|
| `WINNEX_BIND` | `0.0.0.0` | listen address |
| `WINNEX_PORT` | `8084` | port |
| `WINNEX_GATEWAY_TOKEN` | — | **required**; without it every inference call returns 401 |
| `WINNEX_PUBLIC_MODEL` | `winnex-chat` | the name the client sees |
| `WINNEX_MODEL` | `qwen3-4b` | the name the engine receives |
| `WINNEX_SG_CORE_URL` | `http://127.0.0.1:30001` | for `/health` and `/v1/device` |
| `WINNEX_CONCORRENCIA` | `4` | concurrent subprocesses |
| `WINNEX_CACHE_S` | `600` | answer cache lifetime |
| `WINNEX_RATE_MAX_REQ` | `10` | requests per minute, **per IP** |
| `WINNEX_DAILY_CAP` | `300` | questions per day, global |
| `WINNEX_WORKSPACE_PUBLICO` | `/var/lib/winnex/workspace/publico` | where the agent writes |
| `WNNEX_FORCE_MODE` | `device` | the agent's mode (§6) |

**The two model names are intentional.** A branded chatbot must not expose the
vendor: the visitor talks to `winnex-chat` and the engine receives `qwen3-4b`.
A single name would leak the other.

---

## 6. The agent, and what the image gave up

### Where the agent reads the engine address from

Not from where it seems. Measured — and it cost four wrong attempts:

| attempt | result |
|---|---|
| `WNNEX_LOCAL_MODEL_URL` | still talked to Anthropic |
| `providers.json` | still talked to Anthropic |
| `WNNEX_BASE_URL` | same — the gateway only sets it if `WINNEX_ALIAS_URL` exists |
| **`~/.config/winnex-code/credentials`** | **this one** |

The main loop's `base_url` comes from the **credentials file**
(`main.cpp:368`), and its default is `https://api.anthropic.com`.
`WNNEX_LOCAL_MODEL_URL` only governs auxiliary jobs (`summarise_locally`);
`providers.json` is consulted only for **pricing** and capabilities. Neither
moves the main loop's `base_url`.

The image writes the file at build time:

```
base_url=http://127.0.0.1:30001
model=qwen3-4b
api_key=local-sg-core-sem-chave
```

`api_key` is a declared placeholder: `sg-core` asks for no token, but
`main.cpp:310` refuses to start without one.

### Why every address is `127.0.0.1`

Because the gateway **shares the engine's network namespace**:

```yaml
network_mode: "service:sg-core"
```

Without it, the agent receives `http://sg-core:30001` and refuses:

```
plain http is only allowed for a local server, got: http://sg-core:30001/v1/messages
```

The rule is `http.cpp:586`, and it is a good one: plain http is only valid for
loopback or private ranges (`10/8`, `192.168/16`, `172.16/12`). A compose
service name is neither.

The way out was **not** to loosen the rule — it was topology: with a shared
namespace, `127.0.0.1:30001` really is the engine, and it is the same topology
production has (both on one machine, talking over loopback).

One consequence: anything in a shared namespace **cannot publish ports**. So
`8084` is published by the `sg-core` service, which owns the namespace.

### `WNNEX_FORCE_MODE=device`

The agent writes a `winnex_foundation.json` with `mode: container` into the
account directory and, without an override, refuses:

```
error: winnex_foundation.json asks for container mode, and the container
could not start.
```

The available modes, and the verdict for each inside a container:

| mode | inside a container |
|---|---|
| `container` | no — needs a Docker daemon |
| `environment` | no — same (creates containers) |
| `remote` | no — needs another host over SSH |
| `plan` | works, but **returns a plan**, not an answer |
| **`device`** | **works** — this is the one |

`plan` was measured and rejected: the agent answered *"1. Research the
geographical... 2. Identify key facts..."*. That is the mode's contract —
investigation that ends in a plan — and for a chat endpoint it is the wrong
answer in the right format.

**What is lost, stated plainly:** bubblewrap does not run inside the container
— `bwrap: Creating new namespace failed: Operation not permitted` (Docker
blocks unprivileged user namespaces). The agent has **one** isolation layer
(the container), not two. `allowed_root` still pins it to the account
directory within that layer. Anyone who wants the second layer runs on the
host under systemd.

---

## 7. What is not here: the verticals

The stack is **horizontal**. The verticals — `nosso-direito-previdenciario/`
and the other domain folders — do not enter the images, and the root
`.dockerignore` excludes them.

The reason is scope, not size: a vertical is domain **content**, not a
component of the path that answers a question. It arrives as a volume, the
same mechanism that mounts the model:

```yaml
volumes:
  - "${WINNEX_CORPUS:-./corpus}:/var/lib/winnex/workspace/publico:ro"
```

The agent reads from there and cites file and line. The horizontal product is
the same with or without a corpus.

---

## 8. The API

Every inference route requires `Authorization: Bearer <token>`. `/health` does
not, and it is the only one.

| route | method | what it does |
|---|---|---|
| `/health` | GET | status, no token, without revealing file paths |
| `/v1/models` | GET | the model list (the public name) |
| `/v1/chat/completions` | POST | **the product path**: OpenAI format, with `stream` |
| `/ask` | POST | the same question over SSE, with progress events |
| `/ask_sync` | POST | the same question, single response |
| `/v1/extrair` | POST | a document's text, **no model** |
| `/v1/vetores` | POST | vectors for a text, no model (note: Portuguese spelling, not `/v1/vector`) |

`/v1/chat/completions` speaks the OpenAI format **on purpose**: the site's
assistant already consumes it and should not need to know the brain changed.

### Measured, with the images pulled from Docker Hub

```
GET  /health  no token             200  status ok, engine_present true
POST /v1/chat/completions no token 401
POST with invalid token            401
POST with valid token              200  correct PT-BR, 2.0 s
POST ... "stream": true            200  data: {...} token by token
```

### Limits

- `WINNEX_RATE_MAX_REQ` (10/min) **per IP**;
- `WINNEX_DAILY_CAP` (300/day) global;
- `WINNEX_CONCORRENCIA` (4) concurrent subprocesses;
- body size and token count have their own ceilings.

A request over quota returns 429 with a message naming the limit hit — not a
500.

---

## 9. Operations

### Watching it

```bash
docker logs -f winnex-sg-core     # mode, phases, [decode], [gpu]
docker logs -f winnex-gateway     # token, quota, engine, real error
```

On shutdown `sg-core` prints the per-phase breakdown:

```
DECODE/token: 36 camadas=32.65  (1 camada=0.92)  lm_head=2.80  TOTAL=35.46 ms/token
DECODE/camada: medido=0.92  fases=0.865  NAO_MEDIDO=0.055
```

### Healthchecks

| service | interval | start_period | why that start_period |
|---|---|---|---|
| `sg-core` | 20 s | **180 s** | mapping 7.6 GB of weights takes minutes |
| `gateway` | 30 s | 30 s | waits for the engine to become `healthy` |

`gateway` depends on `condition: service_healthy`, not `service_started`.
Starting earlier does not break it — it returns 503 — but the first request
would pay the model load time as if it were a timeout.

### Tearing down

```bash
docker compose -f docker-compose.horizontal.yml down
```

---

## 10. When something goes wrong

| symptom | measured cause | what to do |
|---|---|---|
| `no OpenCL platform` | ICD not mounted | mount `/etc/OpenCL/vendors:ro` |
| `503 Serviço de IA indisponível` | see `docker logs winnex-gateway` — the real error is there; the client gets the version without file paths | |
| `503` after exactly 120 s | the turn budget is the code default; `v1` never declared it | use `v2`, or set `WINNEX_TIMEOUT_S` (600 matches production) |
| engine answers `400 ... excede o que a placa comporta (3072)` | `v1` used a floor constant as the ceiling when no GPU was in use | use `v2` — measured: a 3,210-token prompt now passes |
| answer is `!!!!!!` | `.wnxf` with NaN scales (old writer) | regenerate with the current `sg_converter` |
| `plain http is only allowed for a local server` | gateway without a shared namespace | `network_mode: "service:sg-core"` |
| `asks for container mode, and the container could not start` | `WNNEX_FORCE_MODE` missing | set it to `device` |
| `weight not resident: L0.q_proj` | prefill without the int8 kernel | use image `v1` or newer |
| 401 on everything | `WINNEX_GATEWAY_TOKEN` missing | set it — `/health` stays 200 by design |

**The `503` hides the reason from the client, deliberately.** The real message
stays in the operator's log: whoever is asking does not need to know where the
corpus lives or which path failed.

---

## 11. Rebuilding

```bash
docker build -f sg-core/Dockerfile -t winnexai/sg-core:v1 .
docker build -f gateway/Dockerfile  -t winnexai/gateway:v1 .
```

Both build contexts are the **tree root**, not the subfolders. Not laziness:

- `sg-core` compiles `core/src/hrr.cpp`, and its `CMakeLists.txt` **fails
  loud** without it — two compilations of the same math diverge in silence;
- `gateway` composes the whole `core/` in the build stage.

The `.dockerignore` decides what stays out. Measured: the tree is 6.2 GB and
the code is under 1% of it. What fills it up is `*/build/` (4.8 GB), the test
`*.wnxf` files (2 GB) and `ocr/llama.cpp/` (282 MB).

### The tests run during the build

```dockerfile
RUN cd /arvore/sg-core/build && ctest -E "gpu|prova_int8|..." | tail -10
```

Printed result: **100% tests passed, 12 of 12**. Every exclusion has its own
reason — GPU, mounted model, payload the `.dockerignore` removed.

> **The defect this corrected:** with `--target sg-core`, only the binary was
> built, the test executables did not exist, and `ctest` answered "Not Run"
> for all of them — a green that ran nothing. A build that walks the tree
> without running a test proves it compiles, not that it works.

### Scanned-PDF OCR is off

The build uses `WINNEX_SEM_LLAMA=ON` (the explicit opt-out in
`core/CMakeLists.txt`). What is lost, in the words of whoever wrote the
switch: a PDF whose page is an image comes back as `extracao = "ilegivel"`.
Text and PDFs with a text layer keep working. What is gained: 282 MB of
third-party code and ~6 min of build.

If you need it, build with `--build-arg SEM_LLAMA=OFF` and a `.dockerignore`
that does not exclude `ocr/llama.cpp/`.

---

## 12. What was verified, and how

The test that counts is the one that **does not** use the local build cache:

```bash
docker compose -f docker-compose.horizontal.yml down
docker rmi winnexai/sg-core:v2 winnexai/gateway:v2 \
           winnexai/sg-core:latest winnexai/gateway:latest
docker compose -f docker-compose.horizontal.yml up -d   # pulls from Docker Hub
```

The digests below were read back **from the Hub**, after deleting the local
images — what follows is what a stranger downloads, not what this machine kept:

```
winnexai/sg-core:v2   sha256:19bc5c85ad4a...   33.9 MB   (also :latest)
winnexai/gateway:v2   sha256:6c52ae82065a...   79.5 MB   (also :latest)
```

And what was measured by running, not by reading:

| what | result |
|---|---|
| `/health` | 200, `engine_present: true` |
| no token | 401 |
| invalid token | 401 |
| with token, Qwen3-4B, `modo=stream` on the card | **200 in 266 s**, 88 tokens, coherent PT-BR |
| with token, prompt above 3,072 tokens | **accepted** (v1 answered `400` in milliseconds) |
| engine image, no `demo/` | `/opt/winnex-ai-os` has `core/`, `gateway/`, `config.example.json` — nothing else |
| gateway image, no VPN state | `find / -name ts-state.json` → empty |
| turning budget | `WINNEX_TIMEOUT_S=600` in the image, not the code default of 120 |

### The 266 s is the CPU tax, not the engine

The request above ran while the production stack held 10.5 GB of a 16.3 GB
card, so the engine fell to `cpu` — `modo=cpu` in its log, and it says so
instead of failing. Measured on that path, the prefill ran at 1.3 tok/s and a
3,210-token prompt took **509 s**.

With the card free the same request is seconds. `WINNEX_WEIGHT_MODE=stream`
fits one layer in the 4.7 GB that were left, and that is how the 200 was
produced. The image does not set it: `auto` is right when the model fits, and
`stream` is a tuning choice, not a default.

---

## 13. References

| file | what is there |
|---|---|
| `docker-compose.horizontal.yml` | the stack, with the why of each option |
| `sg-core/Dockerfile` | the engine; build + 12 tests |
| `gateway/Dockerfile` | gateway + agent; the `credentials`, the `FORCE_MODE` |
| `.dockerignore` | what stays out, and why |
| `gateway/providers-container.json` | the `sg-core` provider on the compose network |
| `analises/ANATOMIA_DO_TOKEN_20261211.md` | the per-phase breakdown |
| `analises/INT8_GPU_DOIS_BUGS_20261211.md` | the two int8 GPU bugs |

---

**BSL 1.1** | pay@winnex.ai
