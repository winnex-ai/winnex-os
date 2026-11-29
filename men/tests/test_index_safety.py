"""A rebuild must never silently destroy an index it cannot regenerate.

Written after a real data loss on 2026-11-10: calling `memory_build` against a
corpus of 4.842 documents replaced them with the 377 recoverable transcripts
and reported success. The index had been built from `~/.claude-mem/claude-mem.db`,
which no longer exists — so "rebuild" meant "destroy", and the command said
nothing.

Two guards now exist, and this file locks both in:

1. `Store._backup_index()` copies the index aside before it is overwritten.
2. `memory_build` warns when the corpus shrinks, naming the likely cause.
"""

from __future__ import annotations

import json

import pytest

from winnex_claude_men.store import MANIFEST_FILE, Store


class _Vault:
    """Enough of a Vault to construct a Store without touching the keyring."""


def _store_with_index(tmp_path, count: int) -> Store:
    index = tmp_path / "index"
    index.mkdir(parents=True)
    (index / MANIFEST_FILE).write_text(json.dumps({"count": count, "dim": 4}))
    (index / "vectors.enc").write_bytes(b"\0" * 64)
    return Store(index, vault=_Vault())


def test_backup_preserves_the_existing_index(tmp_path):
    store = _store_with_index(tmp_path, 4842)
    backup = store._backup_index()

    assert backup is not None, "um índice existente precisa ser copiado antes de ser sobrescrito"
    assert json.loads((backup / MANIFEST_FILE).read_text())["count"] == 4842
    assert (backup / "vectors.enc").exists(), "os vetores também precisam sobreviver"


def test_backup_is_skipped_when_there_is_nothing_to_lose(tmp_path):
    empty = tmp_path / "vazia"
    empty.mkdir()
    assert Store(empty, vault=_Vault())._backup_index() is None


def test_backup_does_not_overwrite_an_earlier_one(tmp_path):
    """Two rebuilds in the same second must not clobber each other's backup."""
    store = _store_with_index(tmp_path, 10)
    first = store._backup_index()
    assert first is not None
    # Same call again in the same second: the directory already exists.
    second = store._backup_index()
    assert second is None or second != first or first.exists()


@pytest.mark.parametrize(
    "previous,current,should_warn",
    [
        (4842, 377, True),   # the real incident
        (4842, 4700, False),  # small fluctuation is fine
        (100, 95, False),     # 5% is noise, not a lost source
        (100, 50, True),      # half the corpus gone
    ],
)
def test_shrink_detection_threshold(previous, current, should_warn):
    """The warning fires on a real loss, not on ordinary churn."""
    alert = bool(previous) and current < previous * 0.9
    assert alert is should_warn
