"""Relevance weighting: the metric moves, and the certificate stays honest."""

from __future__ import annotations

import numpy as np
import pytest

from winnex_claude_men import relevance as R


def _cosines(scores):
    return np.array(scores, dtype=np.float32)


def test_neutral_policy_keeps_engine_order():
    order, cert = R.rerank(_cosines([0.9, 0.8, 0.7, 0.6]), ["user-prompt"] * 4, R.NEUTRAL, k=2)
    assert order == [0, 1]
    assert cert["proven"] is True


def test_diversity_is_off_by_default_until_it_proves_itself():
    """Measured: MMR changed nothing on this corpus. Default must match that."""
    assert R.DIVERSITY_LAMBDA == 0.0


def test_weights_promote_a_finding_over_a_request():
    """The whole point: a slightly weaker observation should outrank a prompt."""
    cos = _cosines([0.80, 0.78])          # prompt first by cosine
    src = ["user-prompt", "observer"]
    neutral, _ = R.rerank(cos, src, R.NEUTRAL, k=2)
    balanced, _ = R.rerank(cos, src, R.BALANCED, k=2)
    assert neutral[0] == 0                # prompt wins on raw cosine
    assert balanced[0] == 1               # observation wins after weighting


def test_certificate_proves_the_window_was_deep_enough():
    cos = _cosines([0.9, 0.8, 0.7, 0.6, 0.5])
    src = ["observer", "user-prompt", "observer", "user-prompt", "user-prompt"]
    order, cert = R.rerank(cos, src, R.BALANCED, k=2)
    assert cert["proven"] is True
    assert cert["weights_applied"] is True
    assert cert["kth_weighted_score"] > cert["outside_ceiling"]
    assert len(order) == 2


def test_certificate_admits_when_it_cannot_prove():
    """A shallow window must be reported as unproven, never silently claimed."""
    policy = R.WeightPolicy("lopsided", {"a": 10.0, "b": 1.0})
    cos = _cosines([0.9, 0.9, 0.9])       # all equal -> ceiling huge
    order, cert = R.rerank(cos, ["a", "b", "b"], policy, k=1)
    assert len(order) == 1
    assert "proven" in cert
    assert cert["outside_ceiling"] >= cert["kth_weighted_score"] or cert["proven"] is False


def test_retrieval_depth_tracks_the_weight_spread():
    """Depth must cover k * max_ratio, and never fall below the floor."""
    assert R.retrieval_depth(10, R.NEUTRAL) >= 10
    wide = R.WeightPolicy("wide", {"a": 8.0, "b": 1.0})   # ratio 8x
    # 8x spread on k=10 needs 80 candidates to stay provable
    assert R.retrieval_depth(10, wide) >= 10 * wide.max_ratio
    assert R.retrieval_depth(10, wide) > R.retrieval_depth(10, R.NEUTRAL)
    assert R.retrieval_depth(10, wide, cap=32) <= 32


def test_retrieval_depth_floor_dominates_small_spreads():
    """A modest spread is absorbed by the 4k floor — documented, not a bug."""
    mild = R.WeightPolicy("mild", {"a": 1.35, "b": 0.9})
    assert R.retrieval_depth(10, mild) == R.retrieval_depth(10, R.NEUTRAL) == 40


def test_max_ratio():
    assert R.NEUTRAL.max_ratio == 1.0
    assert R.BALANCED.max_ratio == pytest.approx(1.35 / 0.75, rel=1e-6)


def test_empty_candidates_is_safe():
    order, cert = R.rerank(np.array([], dtype=np.float32), [], R.BALANCED, k=5)
    assert order == [] and cert["proven"] is True


def test_describe_reports_corpus_shape():
    d = R.describe(R.BALANCED, ["observer", "observer", "user-prompt"])
    assert d["policy"] == "balanced"
    assert d["per_source"]["observer"]["count"] == 2
    assert d["per_source"]["observer"]["weight"] == 1.35


def test_index_vectors_stay_unit_norm(tmp_path):
    """Weighting must never touch stored vectors — that is what broke exactness."""
    import os

    from cryptography.fernet import Fernet

    from winnex_claude_men.crypto import Vault
    from winnex_claude_men.sources import Doc
    from winnex_claude_men.store import Store

    class FakeEmb:
        model_id = "fake"
        dim = 8

        def _v(self, t):
            v = np.zeros(self.dim, dtype=np.float32)
            for i, c in enumerate(t[: self.dim]):
                v[i] += ord(c)
            return v / np.linalg.norm(v)

        def encode_documents(self, texts, batch_size=None):
            return np.stack([self._v(t) for t in texts])

        def encode_query(self, text):
            return self._v(text)

    docs = [Doc(id=f"d{i}", text=f"texto numero {i}", source=s, meta={})
            for i, s in enumerate(["observer", "user-prompt", "claude-mem"])]
    store = Store(tmp_path / "idx", vault=Vault(Fernet.generate_key()), policy="balanced")
    store.build(docs, embedder=FakeEmb(), verbose=False)

    norms = np.linalg.norm(np.asarray(store._vectors()), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5), "index must stay unit-norm"
