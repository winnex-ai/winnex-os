"""Invoking the C++ engine, and reading its event stream.

WHY THE ENGINE IS A SUBPROCESS
------------------------------
The agent is a 1.8 MB binary with no runtime. Calling it as a subprocess keeps
that: no FFI, no build step on install, no ABI to keep in step. The contract is
one line of JSON per event on stdout — a contract a shell script can read as
easily as this module can.

WHAT THIS MODULE DOES NOT DO
----------------------------
It does not draw anything. Presentation is the caller's, and that is the point:
the same engine serves a terminal, a web page and a notebook.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

__all__ = ["EngineNotFound", "Event", "find_engine", "run"]


class EngineNotFound(RuntimeError):
    """The engine binary is not on PATH and not installed beside this package."""


def find_engine() -> str:
    """Locate the engine binary.

    Tried in order: the environment, PATH, then the copy an install puts beside
    the package. The environment wins because a container and a test both need
    to point it somewhere else.
    """
    explicit = os.environ.get("WNNEX_CODE_BIN")
    if explicit:
        if not Path(explicit).is_file():
            raise EngineNotFound(f"WNNEX_CODE_BIN is set to {explicit}, which is not a file")
        return explicit

    # The wheel's own copy comes BEFORE PATH. The copy shipped here is the one
    # this package was tested against; an older binary on PATH would be used
    # silently, and the events it emits are the contract — a mismatch shows up
    # as missing fields, not as an error. Measured: a wheel installed in a venv
    # resolved to ~/.local/bin/winnex-code and ran the wrong engine.
    beside = Path(__file__).parent / "bin" / "winnex-code"
    if beside.is_file():
        return str(beside)

    on_path = shutil.which("winnex-code")
    if on_path:
        return on_path

    raise EngineNotFound(
        "winnex-code not found. Install the engine:\n"
        "    pip install winnex-code        (which carries the binary)\n"
        "  or build it from source and put it on PATH."
    )


@dataclass
class Event:
    """One line of the engine's stream."""

    type: str
    data: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.data.get("text", "")

    @property
    def tool(self) -> str:
        return self.data.get("tool", "")

    def __getitem__(self, key: str):
        return self.data[key]

    def get(self, key: str, default=None):
        return self.data.get(key, default)


def run(
    task: str,
    *,
    cwd: str | Path | None = None,
    model: str | None = None,
    mode: str | None = None,
    allowed: list[str] | None = None,
    max_turns: int | None = None,
    extra_args: list[str] | None = None,
) -> Iterator[Event]:
    """Runs one task and yields its events as they arrive.

    The generator returns when the engine exits. The last event is always
    ``result``, carrying the final text, the cost and the exit status — so a
    caller that reads to the end always has the summary, whether or not it
    looked at the events before it.

    The engine writes progress about tools to stderr in this mode; stdout
    carries only events, one per line.
    """
    argv = [find_engine(), "--output-format", "stream-json"]
    if model:
        argv += ["--model", model]
    if mode:
        argv += ["--permission-mode", mode]
    if allowed:
        argv += ["--allowed", ",".join(allowed)]
    if max_turns:
        argv += ["--max-turns", str(max_turns)]
    argv += extra_args or []
    argv.append(task)

    env = dict(os.environ)
    # A UI that shows the work must not also be shown the engine's progress
    # lines, which are prose. They go to stderr and are dropped unless asked
    # for; set WNNEX_DEBUG=1 to see them.
    stderr = None if os.environ.get("WNNEX_DEBUG") else subprocess.DEVNULL

    process = subprocess.Popen(
        argv,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=stderr,
        text=True,
        bufsize=1,          # line buffered: an event is not held back
    )

    try:
        assert process.stdout is not None
        for line in process.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                # A line that is not JSON is the engine's own output that leaked
                # into stdout. Surfaced as an event rather than dropped, so a
                # broken contract is visible instead of silent.
                yield Event("malformed", {"line": line})
                continue
            kind = payload.pop("type", "unknown")
            yield Event(kind, payload)
    finally:
        process.stdout and process.stdout.close()
        process.wait()
