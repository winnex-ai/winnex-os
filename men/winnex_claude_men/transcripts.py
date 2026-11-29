"""Claude Code JSONL transcripts → sessions worth summarising.

A transcript is one JSON object per line: user turns, assistant turns, tool
calls, tool results, system reminders. Only the *conversation* is useful for
memory — the tool payloads are megabytes of shell output that the assistant
already reacted to in its text.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# Turns shorter than this are almost always "ok", "continue", "yes" — they
# add tokens without adding meaning.
MIN_TURN_CHARS = 40


@dataclass
class Session:
    id: str
    project: str
    path: Path
    turns: list[str] = field(default_factory=list)
    started: str = ""
    bytes_read: int = 0

    @property
    def n_turns(self) -> int:
        return len(self.turns)

    def text(self, max_chars: int = 0) -> str:
        body = "\n".join(self.turns)
        return body[:max_chars] if max_chars else body


def default_projects_dir() -> Path:
    return Path(os.environ.get("CLAUDE_PROJECTS_DIR", "~/.claude/projects")).expanduser()


def _message_text(rec: dict) -> str:
    """Pull the human/assistant text out of one transcript record."""
    msg = rec.get("message") or {}
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(parts).strip()
    return ""


def load_session(path: Path, max_bytes: int | None = None) -> Session:
    session = Session(
        id=path.stem,
        project=path.parent.name,
        path=path,
        started=datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d"),
    )
    budget = max_bytes if max_bytes is not None else path.stat().st_size
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            budget -= len(line)
            if budget < 0:
                break
            session.bytes_read += len(line)
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            # A line can be valid JSON and still not be an object (a bare
            # string or number), and transcripts do contain those.
            if not isinstance(rec, dict):
                continue
            if rec.get("type") not in ("user", "assistant"):
                continue
            text = _message_text(rec)
            if len(text) < MIN_TURN_CHARS:
                continue
            if text.lstrip().startswith("<"):  # injected system context
                continue
            role = "user" if rec["type"] == "user" else "assistant"
            session.turns.append(f"{role}: {text}")
    return session


def iter_sessions(
    projects_dir: Path | str | None = None,
    *,
    max_sessions: int | None = None,
    newest_first: bool = True,
    min_turns: int = 2,
) -> list[Session]:
    root = Path(projects_dir) if projects_dir else default_projects_dir()
    if not root.is_dir():
        return []
    paths = list(root.glob("*/*.jsonl"))
    paths.sort(key=lambda p: p.stat().st_mtime, reverse=newest_first)

    sessions: list[Session] = []
    for path in paths:
        try:
            session = load_session(path)
        except OSError:
            continue
        if session.n_turns < min_turns:
            continue
        sessions.append(session)
        if max_sessions and len(sessions) >= max_sessions:
            break
    return sessions
