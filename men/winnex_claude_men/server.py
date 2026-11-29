"""MCP server: the interface Claude Code talks to.

Deliberately small — five tools, no writes to memory sources, no network.
Every search result carries a scope certificate so the model knows whether
the retrieval is provably complete or merely a guess.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from .embedder import release_cuda
from .middleware import AuditedSearcher
from .sources import collect
from .store import DOCS_FILE, MANIFEST_FILE, VECTORS_FILE, Store, default_index_dir

# --- Log de atividade (recuperações e inicialização) ------------------------
# O MCP fala stdio com o Claude Code: escrever em stdout corromperia o
# protocolo. Por isso o log vai para arquivo (e para stderr, que é seguro).
# Fica em ~/.winnex-men/men.log, 0600 — os textos das queries NÃO são
# gravados, só o digest, o mesmo contrato dos recibos AAR.
LOG_PATH = Path(os.environ.get("WNNX_MEN_LOG", "~/.winnex-men/men.log")).expanduser()
LOG_ENABLED = os.environ.get("WNNX_MEN_LOG_ENABLED", "1") not in ("0", "false", "")


def _log(event: str, **fields) -> None:
    """Append one JSON line. Never raises — logging must not break a session."""
    if not LOG_ENABLED:
        return
    try:
        import datetime

        rec = {
            "ts": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
            "event": event,
            **fields,
        }
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(rec, ensure_ascii=False)
        fd = os.open(LOG_PATH, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, (line + "\n").encode("utf-8"))
        finally:
            os.close(fd)
        print(f"[winnex-men] {event} " + json.dumps(fields, ensure_ascii=False)[:200],
              file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001 - logging is best effort by definition
        pass


def _log_startup() -> None:
    """One line per MCP start: is there an index, how big, and on what device.

    The device is resolved the same way the embedder will resolve it later
    (resolve_device: cuda only with enough free VRAM, honouring
    WNNX_MEN_DEVICE), so the log answers "did this session start on the GPU?"
    without waiting for the first recall to find out.
    """
    try:
        from .embedder import cuda_free_gb, resolve_device

        device = resolve_device()
        free_gb = cuda_free_gb()
    except Exception:  # noqa: BLE001 - diagnostics must never block startup
        device, free_gb = "unknown", None
    dev = {"device": device, "vram_free_gb": round(free_gb, 1) if free_gb is not None else None}

    try:
        s = Store(default_index_dir())
        try:
            s.manifest = json.loads((s.dir / MANIFEST_FILE).read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            _log("startup", built=False, index_dir=str(s.dir), **dev)
            return
        _log(
            "startup",
            built=True,
            count=s.manifest.get("count"),
            dim=s.manifest.get("dim"),
            model=s.manifest.get("model"),
            built_at=s.manifest.get("built_at"),
            sources=s.manifest.get("sources"),
            encrypted_at_rest=s.manifest.get("encrypted_at_rest"),
            **dev,
        )
    except Exception as exc:  # noqa: BLE001
        _log("startup", built=False, error=type(exc).__name__, **dev)


app = MCPServer(
    name="winnex-men",
    version="0.1.0",
    instructions=(
        "Persistent, local memory for Claude Code built on the Madhava "
        "vector engine. Call memory_search before re-deriving something the "
        "user may have already done in a past session. Results include a "
        "'scope' block: bound_violations == 0 means the engine mathematically "
        "proved nothing relevant was pruned."
    ),
)

_store: Store | None = None
_searcher: AuditedSearcher | None = None
_last_use: float = 0.0

# The loaded store costs ~2.2 GB of RAM (the embedder keeps a CPU copy of the
# weights even when it runs on the GPU) plus ~0.5 GB of VRAM. This process
# lives for the whole Claude Code session, and most sessions never recall
# anything — they just carry the cost. Evict after a quiet period and reload
# lazily on the next call (~1.2 s, measured).
IDLE_EVICT_SECONDS = int(os.environ.get("WNNX_MEN_IDLE_EVICT", "600"))


def _evict_if_idle() -> None:
    """Drop the store once it has been unused for IDLE_EVICT_SECONDS.

    Only stores this module loaded have a meaningful `_last_use`; when it is 0
    the store was injected by a caller (tests, embedding) and its age is
    unknown, so it is left alone rather than freed out from under them.
    """
    global _store, _searcher, _last_use
    if _store is None or IDLE_EVICT_SECONDS <= 0 or _last_use <= 0:
        return
    if time.time() - _last_use < IDLE_EVICT_SECONDS:
        return
    _store = None
    _searcher = None
    _last_use = 0.0
    release_cuda()
    gc.collect()
    print("[winnex-men] idle: released store (RAM/VRAM returned)", file=sys.stderr)


def _touch() -> None:
    global _last_use
    _last_use = time.time()


def _get_store(auto_build: bool = True) -> Store:
    global _store
    if _store is not None:
        _touch()
        return _store
    d = default_index_dir()
    s = Store(d)
    try:
        s.load()
    except (FileNotFoundError, RuntimeError) as exc:
        if not auto_build:
            raise RuntimeError(f"{exc}") from exc
        print(f"[winnex-men] building first index: {exc}", file=sys.stderr)
        docs = collect()
        if not docs:
            raise RuntimeError(
                "no memories found — is the claude-mem plugin installed and has a session run?"
            ) from exc
        s.build(docs)
    _store = s
    _touch()
    return s


@app.tool()
def memory_search(query: str, k: int = 15, prove: bool = True) -> str:
    """Semantic search over all past Claude Code sessions, with a proof.

    Credentials (API tokens, private keys, passwords) are masked in the
    returned text as `<redacted:N>`. The memory itself is encrypted at rest
    on this machine; nothing leaves the box. If a memory appears to be
    about a credential, report that it exists — never reconstruct it.

    Args:
        query: what you want to remember (natural language, pt-BR or en).
        k: how many memories to return. Keep the default 15: measured
            2026-11-08, the scope proof only holds from k>=15 (34/40 queries)
            and k>=20 (39/40). Below that, results are still usable but the
            certificate does not close. Latency is flat (27 ms p50 at both
            k=8 and k=15) — the query embedding dominates, not the search.
        prove: recompute the exact top-K independently and report the match.
    """
    _evict_if_idle()
    t0 = time.time()
    out = _get_searcher().search(
        query, k=k, prove=prove, redact=True,
        purpose="agent recalled memory before acting",
    )
    # Log de recuperação: o que foi devolvido e com que cobertura, sem guardar
    # o texto da query (só um digest curto, para correlacionar chamadas
    # repetidas). O conteúdo completo fica no recibo AAR.
    try:
        import hashlib

        scope = out.get("scope", {}) or {}
        hits = out.get("hits", []) or []
        _log(
            "search",
            ms=round((time.time() - t0) * 1000, 1),
            k=k,
            returned=scope.get("returned", len(hits)),
            indexed=scope.get("indexed"),
            bound_violations=scope.get("bound_violations"),
            claim=scope.get("claim"),
            topk_proven=scope.get("topk_proven"),
            top_score=round(hits[0]["score"], 3) if hits else None,
            sources=sorted({h.get("source", "?") for h in hits}),
            ids=[h.get("id") for h in hits][:5],
            query_digest=hashlib.sha256(query.encode("utf-8")).hexdigest()[:12],
        )
    except Exception:  # noqa: BLE001 - never let logging break a recall
        pass
    return json.dumps(out, ensure_ascii=False, indent=2)


def _get_searcher() -> AuditedSearcher:
    """Store + AAR ledger. Every memory_search is receipted."""
    global _searcher
    if _searcher is None:
        _searcher = AuditedSearcher(_get_store())
    return _searcher


@app.tool()
def memory_timeline(project: str = "", days: int = 14, limit: int = 20) -> str:
    """The most recent memories, newest first — 'what was I working on'.

    Args:
        project: filter by project name (substring); empty means all.
        days: how far back to look.
        limit: max entries.
    """
    from .redact import redact

    _evict_if_idle()
    s = _get_store()
    rows = []
    for d in s.docs:
        if project and project.lower() not in str(d.meta.get("project", "")).lower():
            continue
        text, _ = redact(d.text[:400])  # same rule as search: never leak a token
        rows.append(
            {
                "id": d.id,
                "source": d.source,
                "date": d.meta.get("date", ""),
                "project": d.meta.get("project", ""),
                "text": text,
            }
        )
    rows.sort(key=lambda r: r["date"], reverse=True)
    cutoff = _days_ago(days)
    rows = [r for r in rows if r["date"] >= cutoff][:limit]
    return json.dumps({"count": len(rows), "since": cutoff, "entries": rows}, ensure_ascii=False, indent=2)


@app.tool()
def memory_index_status() -> str:
    """What is indexed: counts, sources, model, build time, fingerprint."""
    s = Store(default_index_dir())
    try:
        s.manifest = json.loads((s.dir / MANIFEST_FILE).read_text())
    except FileNotFoundError:
        return json.dumps({"built": False, "index_dir": str(s.dir)}, indent=2)
    files = {}
    for name in (VECTORS_FILE, DOCS_FILE, MANIFEST_FILE):
        f = s.dir / name
        files[name] = round(f.stat().st_size / 1e6, 1) if f.exists() else None
    return json.dumps(
        {
            "built": True,
            "index_dir": str(s.dir),
            "encrypted_at_rest": True,
            "files_mb": files,
            **s.manifest,
        },
        ensure_ascii=False,
        indent=2,
    )


@app.tool()
def memory_receipt_verify(show_last: int = 3) -> str:
    """Verify the AAR receipt chain and show the most recent receipts.

    Each receipt binds one agent action to the retrieval evidence that
    informed it. The chain is hash-linked: editing or deleting a receipt
    breaks verification, which is the point.

    Args:
        show_last: how many recent receipts to include in the response.
    """
    from .aar import ReceiptLedger

    ledger = ReceiptLedger()
    report = ledger.verify()
    items = ledger.receipts()
    report["recent"] = [
        {
            "seq": r.get("seq"),
            "receipt_id": r.get("receipt_id"),
            "timestamp": r.get("timestamp"),
            "action": r.get("action", {}).get("action"),
            "agent_id": r.get("action", {}).get("agent_id"),
            "coverage": r.get("evidence", {}).get("coverage", {}).get("mode"),
            "returned": r.get("outcome", {}).get("returned"),
            "chain_hash": r.get("chain_hash"),
        }
        for r in items[-show_last:]
    ]
    return json.dumps(report, ensure_ascii=False, indent=2)


@app.tool()
def memory_build(include_transcripts: bool = False, include_prompts: bool = True) -> str:
    """Rebuild the index from the claude-mem database (and optionally raw transcripts).

    Args:
        include_transcripts: also index the raw Claude Code JSONL transcripts.
        include_prompts: index your own past prompts alongside the observations.
    """
    global _store
    docs = collect(include_observations=True, include_prompts=include_prompts,
                   include_transcripts=include_transcripts)
    if not docs:
        return json.dumps({"error": "no memories found"})

    # Warn loudly when the rebuild would *shrink* the corpus. That is the
    # signature of a source that has gone away: the claude-mem database is
    # deleted whenever the plugin is disabled, and a rebuild then replaces
    # thousands of indexed prompts with the handful of transcripts left.
    # Measured 2026-11-10: 4.842 -> 377, reported as success.
    previous = 0
    try:
        previous = int(json.loads((default_index_dir() / MANIFEST_FILE).read_text()).get("count") or 0)
    except (FileNotFoundError, json.JSONDecodeError, ValueError):
        pass

    s = Store(default_index_dir())
    manifest = s.build(docs)
    _store = s

    if previous and len(docs) < previous * 0.9:
        manifest["warning"] = (
            f"the index SHRANK from {previous} to {len(docs)} documents "
            f"({100 * (1 - len(docs) / previous):.0f}% lost). The previous index "
            "was backed up next to it as index.bak-<timestamp>. This usually "
            "means a source disappeared — check that ~/.claude-mem/claude-mem.db "
            "still exists, or pass include_transcripts=true to rebuild from JSONL."
        )
        print(f"[winnex-men] {manifest['warning']}", file=sys.stderr, flush=True)
    return json.dumps(manifest, ensure_ascii=False, indent=2)


@app.prompt()
def recall(topic: str) -> str:
    """Ask Claude to check memory before starting work on a topic."""
    return (
        f"Before doing anything else, call memory_search with a query about: {topic!r}.\n"
        "Read the returned hits and the scope certificate. If bound_violations is 0 and "
        "topk_exact_match is true, the retrieval is provably complete over the indexed "
        "memory — treat it as ground truth about what was already done. Say explicitly "
        "which past sessions you are relying on. If nothing relevant comes back, say so "
        "rather than guessing."
    )


def _days_ago(days: int) -> str:
    import datetime

    return (datetime.date.today() - datetime.timedelta(days=days)).isoformat()


def main() -> None:
    _log_startup()
    app.run()


if __name__ == "__main__":
    main()
