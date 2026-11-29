"""End-to-end tests on a synthetic corpus — no claude-mem install required."""

from __future__ import annotations

import numpy as np
import pytest

from winnex_claude_men.sources import Doc
from winnex_claude_men.store import Store


class FakeEmbedder:
    """Deterministic bag-of-words embedder so tests never touch a GPU."""

    model_id = "fake"
    dim = 64

    _VOCAB = ("alpha", "beta", "gamma", "delta", "tracer", "madhava", "bench", "recall")

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        words = text.lower().replace(",", " ").split()
        for w in words:
            if w in self._VOCAB:
                v[self._VOCAB.index(w)] += 1.0
            else:
                v[hash(w) % self.dim] += 0.5
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_documents(self, texts, batch_size=None):
        return np.stack([self._vec(t) for t in texts])

    def encode_query(self, text):
        return self._vec(text)


@pytest.fixture()
def store(tmp_path):
    docs = [
        Doc(id=f"d{i}", text=t, source="t", meta={"date": f"2026-01-{i + 1:02d}"})
        for i, t in enumerate(
            [
                "alpha beta gamma",
                "delta tracer audit",
                "madhava bench recall",
                "alpha delta tracer",
                "gamma beta madhava",
            ]
        )
    ]
    s = Store(tmp_path / "index")
    s.build(docs, embedder=FakeEmbedder(), verbose=False)
    return s


def test_roundtrip_persistence(store):
    """A rebuilt Store off disk gives the same answers as the one in memory."""
    reloaded = Store(store.dir, vault=store.vault)
    reloaded.manifest = store.manifest
    reloaded.docs = reloaded._read_docs()
    reloaded.engine = reloaded._make_engine(reloaded._vectors())
    reloaded.embedder = FakeEmbedder()

    before = store.search("alpha beta", k=2, prove=False)
    after = reloaded.search("alpha beta", k=2, prove=False)
    assert [h["id"] for h in before["hits"]] == [h["id"] for h in after["hits"]]
    assert after["hits"][0]["text"] == "alpha beta gamma"


def test_search_returns_k_and_is_ordered(store):
    out = store.search("alpha beta gamma", k=3, prove=False)
    assert len(out["hits"]) == 3
    scores = [h["score"] for h in out["hits"]]
    assert scores == sorted(scores, reverse=True)
    assert out["hits"][0]["text"] == "alpha beta gamma"


def test_proof_is_reported_and_honest(store):
    out = store.search("tracer audit", k=2, prove=True)
    scope = out["scope"]
    assert scope["bound_violations"] == 0
    assert scope["topk_proven"] is True
    assert scope["topk_id_overlap"] == 1.0
    assert "score >=" in scope["claim"]


def test_hits_are_json_safe(store):
    import json

    out = store.search("madhava", k=2)
    assert json.loads(json.dumps(out))  # would raise on a dataclass


def test_empty_build_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        Store(tmp_path / "x").build([], embedder=FakeEmbedder(), verbose=False)


def test_load_without_index_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        Store(tmp_path / "missing").load()
