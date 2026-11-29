"""Where memories come from.

Two readers, both read-only:

* ``claude_mem`` — the SQLite database written by the claude-mem plugin
  (observations + session summaries). Opened with ``mode=ro`` so a broken
  index here can never corrupt the plugin's own state.
* ``transcripts`` — the raw Claude Code JSONL transcripts under
  ``~/.claude/projects/*/``. Only user/assistant text is kept; tool payloads
  are dropped because they are huge and mostly duplicate the bash commands.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Doc:
    id: str
    text: str
    source: str
    meta: dict = field(default_factory=dict)


def _connect_ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)


def read_claude_mem(data_dir: str | None = None) -> list[Doc]:
    """Observations and session summaries from the claude-mem plugin."""
    root = Path(data_dir or os.environ.get("CLAUDE_MEM_DATA_DIR", "~/.claude-mem")).expanduser()
    db = root / "claude-mem.db"
    if not db.exists():
        return []

    docs: list[Doc] = []
    con = _connect_ro(db)
    try:
        for row in con.execute(
            "select id, project, coalesce(title,''), coalesce(subtitle,''),"
            " coalesce(narrative,''), coalesce(text,''), coalesce(facts,''),"
            " coalesce(concepts,''), created_at from observations order by id"
        ):
            oid, proj, title, sub, narrative, text, facts, concepts, ts = row
            body = " | ".join(x for x in (title, sub, narrative or text) if x)
            tags = " ".join(x for x in (facts, concepts) if x)
            content = f"{body}\n{tags}".strip()
            if not content:
                continue
            docs.append(
                Doc(
                    id=f"obs:{oid}",
                    text=content,
                    source="claude-mem",
                    meta={"project": proj, "date": (ts or "")[:10], "kind": "observation"},
                )
            )
    except sqlite3.DatabaseError:
        pass
    finally:
        con.close()
    return docs


def read_prompts(data_dir: str | None = None, min_chars: int = 24) -> list[Doc]:
    """The user's own past prompts — the cheapest signal for 'what was I doing'."""
    root = Path(data_dir or os.environ.get("CLAUDE_MEM_DATA_DIR", "~/.claude-mem")).expanduser()
    db = root / "claude-mem.db"
    if not db.exists():
        return []

    docs: list[Doc] = []
    con = _connect_ro(db)
    try:
        for pid, text, ts in con.execute(
            "select id, prompt_text, created_at from user_prompts order by id"
        ):
            text = (text or "").strip()
            if len(text) < min_chars:
                continue
            docs.append(
                Doc(
                    id=f"prompt:{pid}",
                    text=text,
                    source="user-prompt",
                    meta={"date": (ts or "")[:10], "kind": "prompt"},
                )
            )
    except sqlite3.DatabaseError:
        pass
    finally:
        con.close()
    return docs


def read_directory(
    root: str | Path,
    *,
    glob: str = "**/*",
    max_chars: int = 1800,
    overlap: int = 200,
    max_file_bytes: int = 5_000_000,
    source_label: str | None = None,
) -> list[Doc]:
    """Read every text file under ``root`` into overlapping chunks.

    This is the reader that makes the tool usable without the claude-mem
    plugin: any directory of notes, docs or source becomes a corpus. ``root``
    may be a single file.

    Files are chunked rather than embedded whole — a 400-page document
    embedded as one vector is an average over every topic in it and retrieves
    nothing. Chunks split on sentence boundaries and carry ``overlap`` chars
    of the previous chunk so a sentence spanning the cut is still findable.

    The id is a content hash of the chunk text plus its path, so re-ingesting
    is idempotent: the same directory twice produces the same ids and the
    store de-duplicates instead of doubling.

    Binary files are skipped, not guessed at. Run ``pdftotext`` first and
    point this at the extracted ``.txt``.
    """
    root = Path(root).expanduser()
    if root.is_file():
        paths = [root]
        base = root.parent
    elif root.is_dir():
        paths = sorted(p for p in root.glob(glob) if p.is_file())
        base = root
    else:
        return []

    label = source_label or root.name or "directory"
    docs: list[Doc] = []
    for path in paths:
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            if path.stat().st_size > max_file_bytes:
                continue
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        text = _clean_text(raw)
        if not text.strip():
            continue
        try:
            rel = str(path.relative_to(base))
        except ValueError:
            rel = path.name
        for i, chunk in enumerate(_chunk_text(text, max_chars=max_chars, overlap=overlap)):
            if len(chunk) < MIN_CHUNK_CHARS:
                continue
            docs.append(
                Doc(
                    id=f"dir:{hashlib.sha256((rel + chr(0) + chunk).encode()).hexdigest()[:24]}",
                    text=chunk,
                    source=label,
                    meta={"path": str(path), "rel": rel, "chunk": i, "kind": "file"},
                )
            )
    return docs


# Text formats worth reading. Anything else needs an extraction step first.
TEXT_SUFFIXES = {
    ".txt", ".md", ".markdown", ".rst", ".org",
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".h", ".cpp", ".hpp",
    ".rs", ".go", ".rb", ".php", ".cs", ".swift", ".kt",
    ".sql", ".sh", ".bash", ".zsh",
    ".yml", ".yaml", ".toml", ".ini", ".cfg", ".conf",
    ".json", ".jsonl", ".csv", ".tsv", ".xml", ".html", ".css",
}

# Below this a chunk is a heading or a stray line — it matches everything and
# answers nothing. Measured: a third of the live index was fragments under 100
# chars, and none of them were usable memory.
MIN_CHUNK_CHARS = 80

_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _chunk_text(text: str, *, max_chars: int, overlap: int) -> list[str]:
    """Pack sentences up to ``max_chars``, carrying ``overlap`` to the next."""
    sentences = [s for s in _SENTENCE_BREAK.split(text) if s.strip()]
    chunks: list[str] = []
    buf = ""
    for s in sentences:
        while len(s) > max_chars:  # a single huge line: hard-split, never drop
            if buf:
                chunks.append(buf.strip())
                buf = ""
            chunks.append(s[:max_chars].strip())
            s = s[max_chars:]
        if len(buf) + len(s) + 1 > max_chars and buf:
            chunks.append(buf.strip())
            buf = buf[-overlap:] if overlap > 0 else ""
        buf = f"{buf} {s}".strip() if buf else s
    if buf.strip():
        chunks.append(buf.strip())
    return chunks


def read_transcripts(projects_dir: str | None = None, max_bytes: int = 200_000_000) -> list[Doc]:
    """Claude Code JSONL transcripts, text turns only."""
    root = Path(projects_dir or os.environ.get("CLAUDE_PROJECTS_DIR", "~/.claude/projects")).expanduser()
    if not root.is_dir():
        return []

    docs: list[Doc] = []
    budget = max_bytes
    for path in sorted(root.glob("*/*.jsonl")):
        size = path.stat().st_size
        if size > budget:
            continue
        budget -= size
        session = path.stem
        buf: list[str] = []
        buf_turn = 0
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                typ = rec.get("type")
                if typ not in ("user", "assistant"):
                    continue
                text = _extract_text(rec.get("message", {}).get("content"))
                if not text or text.lstrip().startswith("<"):
                    continue  # system reminders / injected context
                buf.append(f"{typ}: {text}")
                buf_turn += 1
                if buf_turn >= 20:
                    docs.append(_turn_doc(session, path.parent.name, buf))
                    buf, buf_turn = [], 0
        if buf:
            docs.append(_turn_doc(session, path.parent.name, buf))
    return docs


def _turn_doc(session: str, project: str, turns: list[str]) -> Doc:
    text = "\n".join(turns)
    return Doc(
        id=f"tx:{session}:{hash(text) & 0xFFFFFFFF:08x}",
        text=text[:8000],
        source="transcript",
        meta={"session": session, "project": project, "kind": "transcript"},
    )


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [c["text"] for c in content if isinstance(c, dict) and c.get("type") == "text"]
        return "\n".join(parts).strip()
    return ""


def read_human_prompts(projects_dir: str | None = None, min_chars: int = 24) -> list[Doc]:
    """One document per human turn in the Claude Code transcripts.

    This is the replacement for the 4.550 prompts that came from
    `claude-mem.db` — the same kind of content (what the user actually asked),
    read from a source that still exists. Measured 2026-11-10 on this machine:
    144 sessions, 1.392 human turns, 957 distinct, back to 2026-10-16.

    Why not just use `read_transcripts`: that one chunks 20 turns into a single
    ~6.000-char document mixing user *and* assistant text. Two problems. The
    assistant's half is mostly tool narration, which dilutes the embedding of
    the question — the same "requests vs findings" imbalance `relevance.py`
    documents. And the chunks begin anywhere, so a document often opens with
    `assistant: API Error: 402 ...`, which is noise that reads like content.

    A human turn is the unit that actually answers "what was I working on",
    so it gets its own document, timestamped and tagged with its session.

    Noise is dropped deliberately:
      * turns under `min_chars` — "ok", "continue", "prossiga";
      * injected context (system reminders start with `<`);
      * tool-interrupt markers, which are events, not questions. Measured:
      1.006 of the 1.392 turns are under 200 chars and many are exactly this.
    """
    root = Path(projects_dir or os.environ.get("CLAUDE_PROJECTS_DIR", "~/.claude/projects")).expanduser()
    if not root.is_dir():
        return []

    outlines = {
        "[Request interrupted by user]",
        "[Request interrupted by user for tool use]",
        "[Request cancelled]",
    }

    docs: list[Doc] = []
    for path in sorted(root.glob("*/*.jsonl")):
        session = path.stem
        project = path.parent.name.lstrip("-") or "unknown"
        try:
            stat = path.stat()
        except OSError:
            continue
        # Transcripts carry no reliable per-line timestamp for the turn, so the
        # file mtime is the honest date: it is when the session was last active.
        date = time.strftime("%Y-%m-%d", time.localtime(stat.st_mtime))
        seen_in_session: set[str] = set()

        try:
            fh = path.open("r", encoding="utf-8", errors="replace")
        except OSError:
            continue
        with fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict) or rec.get("type") != "user":
                    continue
                text = _extract_text((rec.get("message") or {}).get("content"))
                if not text:
                    continue
                text = text.strip()
                if len(text) < min_chars or text.startswith("<"):
                    continue
                if any(text.startswith(marker) for marker in outlines):
                    continue
                # The same prompt is echoed in several records (resume, retry).
                key = text[:400]
                if key in seen_in_session:
                    continue
                seen_in_session.add(key)
                docs.append(
                    Doc(
                        id=f"prompt:tx:{session}:{hash(key) & 0xFFFFFFFF:08x}",
                        text=text[:4000],
                        source="user-prompt",
                        meta={"session": session, "project": project,
                              "date": date, "kind": "human-turn"},
                    )
                )
    return docs


def collect(
    include_observations: bool = True,
    include_prompts: bool = True,
    include_transcripts: bool = False,
    include_human_prompts: bool = False,
    claude_mem_dir: str | None = None,
    projects_dir: str | None = None,
    directories: list[str] | None = None,
) -> list[Doc]:
    """Gather documents from every enabled source.

    ``directories`` is what makes the tool independent of the claude-mem
    ecosystem: any path passed here is walked and chunked by
    :func:`read_directory`. On a machine with no claude-mem db and no Claude
    transcripts, ``directories`` alone is a complete corpus.
    """
    docs: list[Doc] = []
    if include_observations:
        docs += read_claude_mem(claude_mem_dir)
    if include_prompts:
        docs += read_prompts(claude_mem_dir)
    if include_human_prompts:
        docs += read_human_prompts(projects_dir)
    if include_transcripts:
        docs += read_transcripts(projects_dir)
    for root in directories or []:
        docs += read_directory(root)
    return docs
