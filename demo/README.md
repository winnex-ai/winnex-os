# Winnex AI public demo — operations

## Live

| URL | What it is |
|---|---|
| `https://demo.winnex.ai/` | the chatbot — **account required** |
| `https://api.winnex.ai/auth.php` | accounts and sessions: `signup`, `login`, `logout`, `whoami` |
| `https://api.winnex.ai/ask.php` | the API: `POST {"q","history"}` → `{"id"}`; `GET ?id=` → answer |

Latency: **~1.5 s** on a cache hit, **~3 s** when the engine has to read.

## Access: registration required

The visitor creates an account with e-mail and password; in return they get a
**session token** and a **LED** (the account's public code, 8 hex digits, shown in
the header).

**Where the decision happens:** in the API, not the chatbot. `ask.php` refuses any
question without a valid `Authorization: Bearer <token>`. This matters because the
interface is only a layer: if the check lived in `demo.winnex.ai`, a single `curl`
against the API would use the service for free.

| Data | How it is stored |
|---|---|
| password | `password_hash()` (bcrypt, per-account salt) — never the text |
| token | **sha256** on disk; the clear value exists only in the login response and in the browser |
| LED | in clear (it is public, identifies the account in support; it authenticates nothing) |

Token lifetime: 30 days. Maximum 5 sessions per account (the oldest is dropped).
Logout deletes the token from disk.

**E-mail confirmation: mandatory.** The visitor receives a link and the chat answers
**403** until they click it. The link token is single-use, valid for 24 h, and is
stored as sha256 — the clear value exists only in the e-mail.

### Sending e-mail (working since 2026-11-15)

| Item | Value |
|---|---|
| Sender | `nao-responda@winnex.ai` (created via the cPanel API, 250 MB quota) |
| SMTP | `mail.<domain>:465`, **implicit TLS**, AUTH PLAIN/LOGIN |
| Config | `~/.config/winnex-demo/mail.config.php` (0600) and `/mail.config.php` on the server (403) |

**Two measured pitfalls, and the second cost time:**

1. **PHP's `mail()` returns `true` without delivering** on this host. It is
   therefore not used as an alternative: without SMTP the send fails on purpose and
   the screen shows the link.
2. **STARTTLS on 587 fails from PHP** with "TLS handshake failed", even with
   `verify_peer=false`. The cause: PHP does not consume the **multiline** `EHLO`
   response before sending `STARTTLS`, and Exim answers on several lines. The
   **implicit TLS of 465** works and is what is in use.

> `pay@winnex.ai` is an **alias** forwarding to an external mailbox (confirmed by
> `Email/trace_delivery`). A message sent there does not stay on the originating
> server. The destination is DNS configuration for the domain, not a fact of this
> repository.

Any syntactically valid e-mail creates an account (there is no ownership check
beyond clicking the link). What limits abuse is the quota: **40 questions/day per
account** and **300/day** in total, plus 10 login/signup attempts per IP every
15 min — format validation does not consume an attempt.

## How the answer is produced

The engine is not reachable from outside (ports 80/443/8443 on the public IP are
closed). The host does not enter a tunnel either. This machine has outbound
connectivity — so the API writes, and the daemon here fetches:

```
browser ──POST──► ask.php ──writes──► /data/pedidos.jsonl
  (+ token)                                     │
                                  daemon fetches over FTPS
                                  runs winnex-code
                                                │
browser ◄─GET──── ask.php?id= ◄──/data/respostas/<id>.json
  (+ token)                          (only for the owning account)
```

The answer carries the e-mail of the account that asked; `ask.php` only delivers it
if the session belongs to the same e-mail. Having the `id` is not enough.

`ask.php` can also use the direct path (`WINNEX_TUNNEL`): today the URL is the
gateway published by the VPS's nginx over WireGuard (`https://<vps-ip>/`), with no
third-party service. The VPS nginx still needs to route `/ask_sync` (it only routes
`/health` and `/v1/`); until then the FTPS path is what is in use.

## Operating

```bash
# the daemon (starts on its own, restarts on its own)
systemctl --user status  winnex-demo.service
systemctl --user restart winnex-demo.service
journalctl --user -u winnex-demo.service -f

# the engine gateway (another repository: winnex-ai-gateway)
./start-demo.sh --status
./start-demo.sh
./start-demo.sh --public     # explains the public path (VPS + nginx, no third parties)
```

Credentials: `~/.config/winnex-demo/env` (0600, outside any repo).

## Two FTP accounts, and the difference matters

| Account | Writes to | Served at |
|---|---|---|
| `*-api` | docroot of `api.winnex.ai` | `https://api.winnex.ai/` |
| `*-demo` | docroot of `demo.winnex.ai` | `https://demo.winnex.ai/` |

The daemon uses both: it **reads** from the API account and **publishes to both**,
because the API looks for the file where it writes it itself.

> Measured: an account whose `chroot` is a subdirectory (e.g. `/api/`) makes a file
> published at `/ask.php` appear at `/api/ask.php` and return 404 at the root. The
> account must land in the docroot.

## Four server pitfalls

1. **FTPS requires `PROT C`.** With `PROT P` every `list`/`STOR` dies with
   `SSL: LENGTH_MISMATCH`. The password is still encrypted (control channel).
2. **`winnex.ai` replaces all new HTML** with the React SPA shell. That is why the
   chatbot lives at `demo.winnex.ai`, which has no such layer.
3. **The webroot served `/data/`.** Fixed with a deny-by-default `.htaccess`.
   Allowing a new file means editing the list — `ask.php`, `auth.php`, `index.html`,
   `favicon.ico`.
4. **`Authorization` must be in `Access-Control-Allow-Headers`**, otherwise the
   preflight blocks the call and PHP never runs.

## Limits and retention

| Where | Ceiling | Survives restart |
|---|---|---|
| `ask.php` | 40/day per account + 300/day global | yes (file) |
| `auth.php` | 10 attempts/15 min per IP | yes (file) |
| `daemon.py` | 300 answers/day | yes (file) |
| gateway | 300/day + 10/min per IP | yes (`~/.local/state/winnex-ai-gateway/quota.json`) |
| gateway cache | 10 min per question | no (memory) — and that is correct |

Retention: answers older than 24 h are deleted by `ask.php` itself.

## Files

| File | Role |
|---|---|
| `site/api/auth.php` | accounts, sessions, LED |
| `site/api/ask.php` | the API, session required |
| `site/api/mailer.php` | e-mail sending (SMTP, no PHPMailer) |
| `site/root/.htaccess` | deny-by-default in the API webroot |
| `site/daemon.py` | fetches requests over FTPS, runs the engine, publishes to both hosts |
| `workspace/` | the public corpus (4 files) |
| `workspace/winnex_foundation.json` | instructions and corpus policy |

**External dependencies, which are not in this repository:**

- **the engine** — `winnex-code-cpp`, the binary that reads the corpus and answers;
- **the gateway** — `winnex-ai-gateway`, which serves the engine over HTTP;
- **the chatbot** — the page at `demo.winnex.ai` (single-file HTML/JS).

This repository is the bridge between them: the PHP endpoints, the daemon that
closes the loop, and the corpus.

## Architecture notes

The reason for each decision — with the measured numbers — is in the documents of
the originating workspace (`analises/arquitetura/`), which are local and do not go
to GitHub.
