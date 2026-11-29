"""The two VRAM leaks measured on 2026-11-10 must stay fixed.

Both were real, both were documented as *already solved* by the README, and
both were still there when the machine was measured:

1. `release_observer` nulled the reference but the allocator kept the blocks,
   so the idle watcher sat on ~1.5 GB while printing "released model".
2. `_fold_into_index` returned early when a poll found nothing new — and that
   early return skipped the release entirely, leaving the embedder (1.2 GB)
   loaded on the common path.

These tests assert the *structural* property (every path releases), not a
VRAM number, because a number would depend on the card and on what else is
running. The numbers are in the report and in the README.
"""

from __future__ import annotations

import inspect

import pytest


class _FakeModel:
    def __init__(self):
        self.moved_to = None

    def to(self, device):
        self.moved_to = device


class _FakeObserver:
    def __init__(self):
        self.model = _FakeModel()
        self.tokenizer = object()


def test_release_observer_drops_both_references_and_moves_off_gpu():
    from winnex_claude_men.daemon import release_observer

    obs = _FakeObserver()
    model = obs.model
    release_observer(obs, verbose=False)

    assert obs.model is None, "a referência ao modelo precisa sumir"
    assert obs.tokenizer is None, "o tokenizer também segura memória"
    assert model.moved_to == "cpu", "as weights devem sair da placa antes do free"


def test_release_observer_is_safe_when_nothing_is_loaded():
    from winnex_claude_men.daemon import release_observer

    release_observer(None, verbose=False)
    empty = type("E", (), {"model": None, "tokenizer": None})()
    release_observer(empty, verbose=False)


def test_fold_releases_on_every_exit_path():
    """A fold that finds nothing new must still release the embedder.

    This is the regression that mattered: `store.load()` builds the embedder
    *before* the dedup check, so the early `return` was the path taken most
    often — and it leaked.
    """
    src = inspect.getsource(__import__("winnex_claude_men.daemon", fromlist=["_fold_into_index"])._fold_into_index)
    assert "finally:" in src, "a liberação precisa estar num finally, não no fim feliz"
    finally_block = src[src.index("finally:"):]
    assert "release_cuda()" in finally_block, "release_cuda precisa ser chamado no finally"
    assert "store.embedder = None" in finally_block, "o embedder precisa ser solto no finally"


def test_release_cuda_collects_before_emptying_the_cache():
    """Order matters: gc before empty_cache, or nothing is returned.

    Measured: with the reference dropped, allocated=0 but reserved stays at
    1.2 GB until empty_cache runs. Emptying first returns nothing.
    """
    src = inspect.getsource(
        __import__("winnex_claude_men.embedder", fromlist=["release_cuda"]).release_cuda
    )
    gc_pos = src.index("gc.collect()")
    empty_pos = src.index("empty_cache()")
    assert gc_pos < empty_pos, "gc.collect() deve vir antes de empty_cache()"


# --- Ordering: the proof must not vandalise the engine it audits -----------
#
# Measured 2026-11-10, hours of chasing because the cost landed on the wrong
# component: running the exact-scores matmul *after* a retrieval left the next
# search_with_commitment at 115 ms instead of 0,74 ms. The matmul walks the
# 19,8 MB vector matrix from numpy, which invalidates the page mapping behind
# the OpenCL corpus buffer. Three structural properties now guard it:
#
#   1. search computes the exact scores BEFORE touching either engine;
#   2. the proof reads its own copy, never the array the engine was built from;
#   3. the commitment engine is rewarmed inside the search, so the receipt
#      stays cheap and the reload lands on the search instead.


def test_exact_scores_run_before_the_engine():
    import inspect

    from winnex_claude_men.store import Store

    src = inspect.getsource(Store.search)
    proof = src.index("_exact_scores")
    first_engine = src.index("_run(")
    assert proof < first_engine, "a prova precisa rodar antes de qualquer engine"


def test_proof_reads_its_own_matrix_not_the_engine_array():
    """One copy on first use, then the engine array is never touched again."""
    import numpy as np

    from winnex_claude_men.store import Store

    store = Store("/nonexistent", vault=object())
    store.docs = []
    reads = {"n": 0}
    engine_vecs = np.arange(12, dtype=np.float32).reshape(3, 4)

    def counting_vectors():
        reads["n"] += 1
        return engine_vecs

    store._vectors = counting_vectors
    store._proof_vecs = None

    first = store._proof_matrix()
    assert reads["n"] == 1, "a primeira chamada precisa copiar a matriz uma vez"
    second = store._proof_matrix()
    assert reads["n"] == 1, "a prova nao pode reler a matriz do engine"
    assert not second.flags.writeable, "a copia de prova deve ser somente leitura"
    assert not np.shares_memory(first, engine_vecs), "a copia nao pode ser uma view"


def test_commitment_engine_is_rewarmed_inside_search():
    import inspect

    from winnex_claude_men.store import Store

    src = inspect.getsource(Store.search)
    assert "_commitment_engine" in src and "rewarm" in src.lower(), (
        "search deve reaquecer o engine de commitment"
    )
