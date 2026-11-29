"""The terminal interface, in Python.

WHY THIS IS PYTHON AND NOT C++
------------------------------
The engine has the events; a screen is presentation. Drawing it in C++ put the
wordmark, the borders and the status bar inside the binary that runs the tools —
so every interface was a reimplementation, and a change to a border meant
recompiling the agent.

This module draws, and the engine only reports. Rich is used when it is
installed, because a terminal UI is a solved problem and hand-writing ANSI was
what produced a duplicated prompt marker and a border one column out.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field

from ._engine import Event, run

__all__ = ["Session", "main"]


@dataclass
class Session:
    """What the screen shows, kept apart from how it is drawn."""

    messages: list[tuple[str, str]] = field(default_factory=list)   # (kind, text)
    activity: str = "ready"
    turns: int = 0
    tool_calls: int = 0
    cost_usd: float = 0.0
    tokens_in: int = 0
    tokens_cache: int = 0
    tokens_out: int = 0
    context_used: float = 0.0
    model: str = ""
    environment: str = "host"

    def add(self, kind: str, text: str) -> None:
        self.messages.append((kind, text))

    def status(self) -> str:
        parts = [f"● {self.activity}"]
        if self.environment != "host":
            parts.append(f"▣ {self.environment}")
        if self.model:
            parts.append(self.model)
        parts.append(f"${self.cost_usd:.4f}")
        if self.tokens_in or self.tokens_out:
            parts.append(f"{_k(self.tokens_in)}/{_k(self.tokens_cache)}/{_k(self.tokens_out)}")
        if self.context_used:
            filled = int(self.context_used * 8)
            bar = "#" * filled + "·" * (8 - filled)
            parts.append(f"[{bar}] {self.context_used * 100:.0f}%")
        return " │ ".join(parts)


def _k(n: int) -> str:
    if n < 1000:
        return str(n)
    if n < 1_000_000:
        return f"{n // 1000}k"
    return f"{n / 1e6:.1f}M"


WORDMARK = r"""
 ██╗    ██╗██╗███╗   ██╗███╗   ██╗███████╗██╗  ██╗
 ██║    ██║██║████╗  ██║████╗  ██║██╔════╝╚██╗██╔╝
 ██║ █╗ ██║██║██╔██╗ ██║██╔██╗ ██║█████╗   ╚███╔╝
 ██║███╗██║██║██║╚██╗██║██║╚██╗██║██╔══╝   ██╔██╗
 ╚███╔███╔╝██║██║ ╚████║██║ ╚████║███████╗██╔╝ ██╗
  ╚══╝╚══╝ ╚═╝╚═╝  ╚═══╝╚═╝  ╚═══╝╚══════╝╚═╝  ╚═╝
"""


def _rich() -> bool:
    try:
        import rich  # noqa: F401
        return True
    except ImportError:
        return False


def main() -> int:
    """The interactive loop.

    Rich when it is installed, plain lines when it is not: a package that only
    works with an optional dependency is a package that fails on the first
    machine without it.
    """
    session = Session()
    if _rich():
        return _main_rich(session)
    return _main_plain(session)


def _main_plain(session: Session) -> int:
    print(WORDMARK)
    while True:
        try:
            line = input("❯ ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line in ("exit", "quit"):
            return 0

        session.add("you", line)
        session.activity = "working"
        print(f"\n{session.status()}")
        for event in run(line):
            _consume(session, event)
        print(f"\n{session.status()}\n")


def _main_rich(session: Session) -> int:
    from rich.console import Console
    from rich.live import Live
    from rich.panel import Panel
    from rich.text import Text

    console = Console()

    def body() -> Panel:
        text = Text()
        for kind, value in session.messages[-200:]:
            if kind == "you":
                text.append("❯ ", style="bold cyan")
                text.append(value + "\n", style="bold white")
            elif kind == "tool":
                text.append("  " + value + "\n", style="dim")
            else:
                text.append(value + "\n")
        return Panel(text, border_style="cyan", title="WINNEX", title_align="left")

    console.print(Panel(Text(WORDMARK, style="bold cyan"), border_style="cyan"))

    while True:
        try:
            line = console.input("[bold cyan]❯[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if not line:
            continue
        if line in ("exit", "quit"):
            return 0

        session.add("you", line)
        session.activity = "working"

        with Live(body(), console=console, refresh_per_second=8) as live:
            for event in run(line):
                _consume(session, event)
                live.update(body())

        console.print(f"[dim]{session.status()}[/dim]")


def _consume(session: Session, event: Event) -> None:
    """Folds one engine event into the session."""
    if event.type == "tool_start":
        session.tool_calls += 1
        session.activity = f"→ {event.tool}"
        summary = event.get("input", {})
        detail = summary.get("file_path") or summary.get("command") or ""
        session.add("tool", f"→ {event.tool} {str(detail)[:60]}")
    elif event.type == "tool_end":
        if event.get("is_error"):
            session.add("tool", f"  ✗ {str(event.get('output', ''))[:120]}")
        session.activity = "thinking"
    elif event.type == "text_delta":
        # Deltas build the live answer; the complete text arrives next and
        # replaces them, so a consumer that ignores deltas is not wrong.
        session.activity = "replying"
    elif event.type == "text":
        session.add("answer", event.text)
        session.turns = event.get("turn", session.turns)
    elif event.type == "compaction":
        session.add("tool", "[context compacted]")
    elif event.type == "result":
        session.activity = "ready"
        session.turns = event.get("num_turns", session.turns)
        session.tool_calls = event.get("tool_calls", session.tool_calls)
        session.cost_usd = event.get("cost_usd", session.cost_usd)
        usage = event.get("usage", {})
        session.tokens_in = usage.get("input_tokens", session.tokens_in)
        session.tokens_cache = usage.get("cache_read_input_tokens", session.tokens_cache)
        session.tokens_out = usage.get("output_tokens", session.tokens_out)
