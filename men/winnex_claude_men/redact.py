"""Secret detection and redaction.

Used for two different jobs, and it matters that they are different:

1. ``redact`` — what goes out over MCP. The agent sees ``KGAT_<redacted>``,
   not the credential. This is the guard against an agent pasting your
   token into a file, a commit, or a remote service.
2. ``describe`` — a count for the user, so you know the memory contains
   credentials at all. The user's own CLI shows the raw text on purpose;
   the vault exists so that storing a token is safe, not so that reading
   your own memory back is impossible.
"""

from __future__ import annotations

import re

# Ordered most-specific first: a Kaggle token should not be caught and
# mangled by the generic sk- rule, etc.
PATTERNS: dict[str, str] = {
    "kaggle": r"KGAT_[A-Za-z0-9]{15,}",
    "github": r"gh[pousr]_[A-Za-z0-9]{20,}",
    "anthropic": r"sk-ant-[A-Za-z0-9\-_]{20,}",
    "openai": r"sk-[A-Za-z0-9]{20,}",
    "aws": r"(?:AKIA|ASIA)[0-9A-Z]{16}",
    "zenodo": r"access_token=[A-Za-z0-9\-_\.]{20,}",
    "huggingface": r"hf_[A-Za-z0-9]{25,}",
    "jwt": r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
    "private_key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "url_basic_auth": r"[a-z][a-z0-9+.-]*://[^\s/:@]{1,64}:[^\s/@]{6,}@",
    "generic_assignment": (
        r"(?i)\b(?:api[_-]?key|secret|token|password|passwd|senha)\b\s*[:=]\s*"
        r"['\"]?([A-Za-z0-9\-_\./+=]{16,})"
    ),
}

_COMPILED = {name: re.compile(rx) for name, rx in PATTERNS.items()}


def _mask(match: re.Match, name: str) -> str:
    original = match.group(0)
    if name == "generic_assignment":
        # keep the "token =" prefix, mask only the value
        value = match.group(1)
        return original.replace(value, f"<redacted:{len(value)}>")
    if name == "url_basic_auth":
        return original.split("://")[0] + "://<redacted>@"
    prefix = original[:5] if len(original) > 12 else ""
    return f"{prefix}<redacted:{len(original)}>"


def redact(text: str) -> tuple[str, int]:
    """Return (text with secrets masked, number of secrets masked)."""
    if not text:
        return text, 0
    count = 0
    out = text
    for name, rx in _COMPILED.items():
        def repl(m, _n=name):
            nonlocal count
            count += 1
            return _mask(m, _n)

        out = rx.sub(repl, out)
    return out, count


def scan(text: str) -> dict[str, int]:
    """Count findings per pattern, without modifying the text."""
    if not text:
        return {}
    found = {}
    for name, rx in _COMPILED.items():
        n = len(rx.findall(text))
        if n:
            found[name] = n
    return found
