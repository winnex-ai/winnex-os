# winnex-ai-gateway

Serves the **winnex-code** engine over HTTP so a PHP site can consume it.

The engine is not a model server: it receives a question, decides which files to
open, opens them, and answers **citing file and line**. This gateway translates
HTTP ⇄ process, applies quota and cache, and keeps the response format compatible
with the OpenAI API — so a client that already speaks `/v1/chat/completions` does
not need to know what changed underneath.

## Why a gateway, and not the engine directly

| Reason | What the gateway solves |
|---|---|
| The engine starts **one process per question** | a queue with a ceiling (`WINNEX_CONCORRENCIA`) |
| Every question costs tokens | a daily quota in a file + a 10-minute cache |
| The engine does not speak HTTP | three endpoints over the same internal function |
| The binary is not reachable from outside | bind on the WireGuard tunnel address (`<tunnel-ip>`) |

## Endpoints

| Route | Format | For whom |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI | existing clients; returns `choices[0].message.content` |
| `POST /ask_sync` | proprietary JSON | the site's `ask.php`: text + metadata in a single response |
| `POST /ask` | SSE | whoever reaches the tunnel and wants the real events |
| `GET /health` | JSON | says **which engine** and whether it exists on disk — **without** the absolute path |

The three question routes accept **`max_turns`** (optional, 1–200, default
**40** — the same as the binary). Absent, the default applies; outside the range,
**400**. A turn is one round trip with the model, and it is the unit of an
agent's work: the client asks, the service does not decide for it.

All of them require `Authorization: Bearer <token>`; `/health` does not.

**Why `/health` reports the engine:** a health check that returns `ok` with a
dead upstream is a health check that lies. That is how this service spent weeks
pointing at an SGLang instance that would not start.

**Why it does NOT report the path** (fixed 2026-11-15): `/health` is public and
asks for no token. Returning `/home/<user>/...` hands the system user name, the
directory tree and the project layout to anyone who sends `GET /health`. What the
operator needs is "is it serving? what is it serving?" — the absolute path is a
matter for logs, not for HTTP. The response therefore carries `engine_name`
(basename only), `engine_present` and `corpus_present`, and the full path stays in
`journalctl --user -u winnex-ai-gateway`.

## Configuration

Everything through the environment. **No path has a default value** — a default
pointing at the machine of whoever wrote the code would work only there, and a
clone would run pointing at nothing.

| Variable | Purpose |
|---|---|
| `WINNEX_ENGINE` | the `winnex-code` binary (required) |
| `WINNEX_WORKSPACE` | the corpus it reads (required) |
| `WINNEX_PUBLIC_MODEL` | model name the **client** sees (default `winnex-chat`) |
| `WINNEX_MODEL` | name sent to the **provider** (default `qwen3-4b`, the `sg-core`) |
| `WNNEX_CONFIG` | AI provider credentials (required) |
| `WNNEX_PROVIDERS` | provider list (required) |
| `WINNEX_GATEWAY_TOKEN` | token the client presents |
| `WINNEX_BIND` / `WINNEX_PORT` | where it listens (default `127.0.0.1:8084`) |
| `WINNEX_CONCORRENCIA` | simultaneous processes (default 4) |
| `WINNEX_CACHE_S` | cache lifetime (default 600 s) |
| `WINNEX_DAILY_CAP` | questions per day (default 300) |

The token does **not** go in `Environment=`: that line appears in `systemctl show`
and in any configuration dump. The unit reads it from a `0600` file at run time.

## Operating

```bash
./start-demo.sh --status    # what is up (gateway, engine, corpus, tunnel)
./start-demo.sh             # start
./start-demo.sh --public    # explain the public path (VPS + nginx)
./start-demo.sh --stop
```

## The public path, with no third parties

Decision of 2026-11-15: **no third-party service in the data path.** Tailscale was
removed (service stopped, binaries and node identity moved to
`.removido-tailscale-20261115/`). The path is WireGuard directly to the VPS, and
its nginx publishes:

```
site/consumer → https://<vps-ip>/v1/chat/completions
                     │  VPS nginx :443
                     ▼
               <tunnel-ip>:8084   (this gateway, over wg0)
```

The VPS (`<vps-ip>`) is the WireGuard **client**, not the server: it dials in with
`PersistentKeepalive` because this machine sits behind NAT with a dynamic address.
See `setup-wg-peer.sh`.

Only `/health` and `/v1/` are routed by nginx. `/ask` and `/ask_sync` arrive only
from inside the tunnel.

## Measured numbers

| Measurement | Result |
|---|---|
| gateway → engine, simple question | 980 ms (engine alone: 988 ms) |
| gateway overhead | ~0 — all of the time is the model |
| cache hit | **15 ms** against 4 022 ms (268×) |
| 10 simultaneous | 4 complete in ~1 s; 6 refused by quota |
| 10 all accepted | ~9.6 s — per-question time doubles |

Hence the queue: queueing is better than degrading. Without it, everyone gets a
timeout; with it, the visitor waits longer and **receives an answer**.

## What is not in this repository

| Item | Why |
|---|---|
| `models/` (7.6 GB) | local model weights, from when the upstream was SGLang |
| `wg/*.key` | WireGuard private keys |
| `gateway-secret.conf` | the gateway token |
| `mail.config.php` | SMTP credentials |

All in `.gitignore`. What the gateway needs to run lives in environment variables
and in the engine — none of it is a file in this repository.

## Pitfalls found

1. **Tailscale's `funnel` hangs without the `funnel` capability** (rc=124, no
   message). Reproduced with `--bg`, `--yes`, another port, and after turning off
   `serve` on 443 — always hangs. `serve` responds immediately.
   *Solved differently: Tailscale was removed on 2026-11-15, and the public path
   became the VPS's own nginx over WireGuard.*
2. **`plan` is not `read-only`.** Both allow the same tools, but `plan` carries the
   "propose changes" persona: a simple question came back with a three-item plan
   to edit the corpus.
3. **Three copies of `subprocess`** (one per endpoint) meant three places to forget
   the permission mode and the timeout. There is now a single function,
   `responder_com_motor`.
4. **`DEFAULT_MODEL` and `WINNEX_MODEL` were different variables with different
   defaults**, and `/health` said `deepseek-chat` while `/v1/models` said
   `Qwen2.5-Coder-3B-Instruct-GPTQ` — neither was what the engine used. **Fixed
   2026-11-15** by separating the public name from the technical one:
   `WINNEX_PUBLIC_MODEL` (`winnex-chat`) is what the client sees, `WINNEX_MODEL`
   (`qwen3-4b`) is what the provider receives. `/health` shows both, labelled.
5. **The provider refuses a model name that is not on its list.** Measured
   2026-11-15 with DeepSeek: `winnex-chat` returned `HTTP 400 — The supported API
   model names are deepseek-flash, deepseek-v4-pro`. That is why the alias
   `winnex-chat` existed, as a separate process on port 8085. **The alias was
   disabled on 2026-11-19** (`WINNEX_ALIAS_URL=` empty) and the default provider
   became `sg-core`, which refuses no name: the gateway sends `WINNEX_MODEL`
   directly.
6. **systemd's `EnvironmentFile` is not a shell script.** A value containing `(`
   breaks a bash `source` (systemd reads it as plain text). That is how
   `start-demo.sh --status` came to print engine and corpus as blank.

## Licence

BSL 1.1 — Winnex Brasil Soluções Empresariais LTDA-ME.
