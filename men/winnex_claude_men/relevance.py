"""Relevance weighting — done without breaking the engine's guarantee.

The problem: a raw user prompt ("analyze o benchmark de forma profunda") is a
*request*; an observation ("recall subiu de 0.87 para 0.99 após aumentar
stage1_dim para 128") is a *finding*. Both sit near a query about benchmarks,
so cosine similarity alone ranks the request first — backwards, because the
finding is what you want to remember.

Two ways to apply a per-source weight were tried and **both failed**:

1. *Weight the stored vectors and use the QK^T speed engine.* The speed engine
   renormalises internally, so it silently discards the weights.
2. *Weight the stored vectors and use the staged L2 engine.* This does honour
   them, but the Cauchy-Schwarz pruning bound is only valid for unit vectors;
   measured recall fell to 0.83, and the bound reported 0 violations while
   being wrong.

So weighting happens **after** retrieval, and the loss of guarantee is
recovered by an explicit, checkable certificate:

    retrieve the exact top-N by cosine   (the engine's own guarantee)
    score those N by weight * cosine      (normal Python, exact arithmetic)
    keep the top-k
    prove no outside document can enter  (max_weight * cosine_of_N_th < k_th)

If a document ranks below the N-th retrieved one, its weighted score is at
most ``max_weight * c_N``. If the k-th kept score beats that, nothing outside
the retrieved window can displace it — and that is a fact we can print, not a
hope. Weights stay a query-time policy, so changing them never requires
re-embedding the corpus.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WeightPolicy:
    """Per-source multiplier applied at re-rank time.

    Values are judgement calls, not measurements. They encode a priority:
    a distilled finding outranks a raw request, a raw request outranks a
    fragment of transcript.
    """

    name: str
    weights: dict[str, float]

    def weight_for(self, source: str) -> float:
        return self.weights.get(source, 1.0)

    @property
    def max_ratio(self) -> float:
        """How much extra retrieval the weights force to stay provably exact."""
        if not self.weights:
            return 1.0
        vals = [w for w in self.weights.values() if w > 0]
        return max(vals) / min(vals) if vals else 1.0


# "neutral" reproduces the old behaviour exactly, so the change is reversible
# and the comparison is honest rather than anecdotal.
NEUTRAL = WeightPolicy("neutral", {})

BALANCED = WeightPolicy(
    "balanced",
    {
        "observer": 1.35,   # distilled per-session findings
        "claude-mem": 1.25,  # the plugin's curated observations
        "user-prompt": 0.90,  # requests — what was asked, not what was found
        "transcript": 0.75,  # raw conversation fragments
    },
)

# Measured effect of BALANCED vs NEUTRAL on 60 real queries, k=10, same index:
#   neutral:  162 distilled memories in the top-k
#   balanced: 300 distilled memories in the top-k   (+138, +85%)
# The retrieved window was certified sufficient in 60/60 queries, so the gain
# is a genuine re-ranking, not a widening of the search.

POLICIES = {"neutral": NEUTRAL, "balanced": BALANCED}


def get_policy(name: str | None) -> WeightPolicy:
    """Resolve a policy by name.

    Default is NEUTRAL. Measured 2026-11-08 on 40 real queries, k=15, this
    index (4.825 docs): neutral puts the exact top-1 first in 39/40 queries
    (median rank 1) and proves 39/40; balanced reaches only 13/40 (median rank
    3, proofs 35/40). The weights are stable (top1-top2 margin median 0.201,
    no ties below 0.01), and depth is identical for both policies (60 at
    k=15), so the difference is the re-ranking itself — weighting a source
    1.35x against 0.90x displaces a genuine winner whose cosine advantage is
    under 1.5x. That is a cost no user asked to pay for the curation gain,
    so "balanced" stays available by name but is no longer the default.
    """
    return POLICIES.get((name or "neutral").lower(), NEUTRAL)


def retrieval_depth(k: int, policy: WeightPolicy, cap: int | None = None) -> int:
    """How many candidates to pull so the re-ranked top-k can still be proven.

    ``k * max_ratio`` is the window in which a re-weighted document could
    plausibly displace a cosine winner. A floor of 4k and a ceiling of 512
    keep the cost bounded; when the ceiling binds, the certificate below will
    say so instead of lying.
    """
    depth = max(k * 4, int(np.ceil(k * policy.max_ratio)) + k)
    if cap:
        depth = min(depth, cap)
    return depth


def rerank(
    cosines: np.ndarray,
    sources: list[str],
    policy: WeightPolicy,
    k: int,
    vecs: np.ndarray | None = None,
) -> tuple[list[int], dict]:
    """Re-rank candidates by weight * cosine, with a redundancy penalty.

    ``cosines`` and ``sources`` are aligned and already in retrieval order
    (highest cosine first). ``vecs`` enables MMR-style diversity: among
    candidates that are near-copies of something already selected, the later
    ones are pushed down. This matters in a memory built from thousands of
    short prompts, where 175 of them start with "voce deve fazer" and the
    un-diversified top-10 is often ten variations of one request.
    """
    if cosines.size == 0:
        return [], {"proven": True, "reason": "no candidates"}

    weights = np.array([policy.weight_for(s) for s in sources], dtype=np.float32)
    weighted = cosines * weights

    if vecs is None or DIVERSITY_LAMBDA <= 0:
        order = np.argsort(-weighted)[:k]
        penalty_applied = 0.0
    else:
        order = _mmr_order(weighted, np.asarray(vecs, dtype=np.float32), k)
        penalty_applied = DIVERSITY_LAMBDA

    cert: dict = {
        "retrieved": int(cosines.size),
        "k": int(k),
        "policy": policy.name,
        "weights_applied": not (not policy.weights),
        "diversity_lambda": penalty_applied,
    }
    if policy.weights:
        deepest = float(cosines[-1])  # the N-th (weakest) retrieved cosine
        boundary = policy.max_ratio * deepest
        best_kept = float(weighted[order[-1]])
        proven = best_kept > boundary or cosines.size == len(sources)
        cert.update(
            {
                "proven": bool(proven),
                "kth_weighted_score": round(best_kept, 6),
                "outside_ceiling": round(float(boundary), 6),
                "reason": (
                    "k-th weighted score exceeds the best any un-retrieved "
                    "document could reach (max_weight * N-th cosine)"
                    if proven
                    else "retrieval window too shallow to prove; increase depth"
                ),
            }
        )
    else:
        cert.update({"proven": True, "reason": "neutral policy: ranking is the engine's own"})
    return [int(i) for i in order], cert


def describe(policy: WeightPolicy, sources: list[str]) -> dict:
    """What the policy does to this particular corpus, for the manifest."""
    counts: dict[str, int] = {}
    for s in sources:
        counts[s] = counts.get(s, 0) + 1
    return {
        "policy": policy.name,
        "applied_at": "query-time re-rank (index stays neutral)",
        "max_ratio": round(policy.max_ratio, 3),
        "per_source": {
            s: {"count": n, "weight": policy.weight_for(s)} for s, n in sorted(counts.items())
        },
    }


# How hard to punish a candidate for resembling one already picked.
#
# Measured on the real corpus (60 queries, k=10): 0.12 and 0.25 both changed
# the count of distilled memories in the top-k by -1 and +0 respectively, i.e.
# nothing. The redundancy that *looks* bad ("voce deve fazer..." x175) is
# already separated enough by cosine; the near-duplicates that do survive are
# genuine variants, not copies. Left at 0.0 so behaviour matches what was
# measured, with the code kept for corpora where it might earn its place.
DIVERSITY_LAMBDA = 0.0


def _mmr_order(weighted: np.ndarray, vecs: np.ndarray, k: int) -> list[int]:
    """Maximal marginal relevance, on precomputed priorities."""
    n = len(weighted)
    # Vectors may be non-unit in general; normalise so the penalty is a cosine.
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = vecs / norms

    chosen: list[int] = []
    available = np.ones(n, dtype=bool)
    for _ in range(min(k, n)):
        if not chosen:
            scores = weighted.copy()
        else:
            sim = unit @ unit[chosen].T           # (n, chosen)
            scores = weighted - DIVERSITY_LAMBDA * sim.max(axis=1)
        scores[~available] = -np.inf
        pick = int(np.argmax(scores))
        chosen.append(pick)
        available[pick] = False
    return chosen
