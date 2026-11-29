"""AAR — Agent Action Receipt.

Madhava proves something about *retrieval*: no relevant document was excluded.
AAR proves something about the *agent*: it performed action X, with parameters
P, produced output O, and then did Y. A document audit trail cannot answer
"did the agent decide to do that?", and an agent audit trail cannot answer
"was the search complete?" — you need both, and they have to be bound together
so neither can be swapped after the fact.

Design constraints that shaped this file:

* **The Madhava commitment goes inside the receipt.** Otherwise the receipt
  proves what the agent claims happened, not what the engine actually did.
* **Hash chain, not a database.** Each receipt commits to the previous one, so
  deleting or editing a record in the middle is detectable. A row in a table
  with a timestamp proves nothing about tampering.
* **Honesty over completeness.** On this corpus the engine prunes nothing: it
  examines every candidate. A receipt that reported "12,345 documents excluded,
  all proven" would be a lie. ``evidence.note`` says so explicitly, and
  ``coverage`` is derived from what the engine actually reported.
* **Receipts stay local.** They are written 0600 under ~/.winnex-men and are
  never sent anywhere by this module.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

RECEIPT_VERSION = 1


def _canonical(obj) -> bytes:
    """Deterministic serialisation — two equal payloads must hash equally."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def sha256(payload) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


@dataclass
class AgentAction:
    """What the agent did, independent of any engine."""

    agent_id: str
    action: str                    # "memory_search" | "tool_call" | "decision" | ...
    params: dict = field(default_factory=dict)
    session: str = ""
    purpose: str = ""              # the agent's stated reason, if any


@dataclass
class AAR:
    """One receipt: action + evidence + the chain pointer."""

    receipt_id: str
    seq: int
    prev_hash: str
    timestamp: str
    action: dict
    evidence: dict
    outcome: dict
    chain_hash: str = ""

    def compute_chain_hash(self) -> str:
        body = {
            "receipt_version": RECEIPT_VERSION,
            "receipt_id": self.receipt_id,
            "seq": self.seq,
            "prev_hash": self.prev_hash,
            "timestamp": self.timestamp,
            "action": self.action,
            "evidence": self.evidence,
            "outcome": self.outcome,
        }
        return sha256(body)

    def to_dict(self) -> dict:
        d = {
            "receipt_version": RECEIPT_VERSION,
            "receipt_id": self.receipt_id,
            "seq": self.seq,
            "prev_hash": self.prev_hash,
            "timestamp": self.timestamp,
            "action": self.action,
            "evidence": self.evidence,
            "outcome": self.outcome,
            "chain_hash": self.chain_hash,
        }
        return d


# --------------------------------------------------------------------------
# Evidence builders — the "positive path" (what was done) and the "negative
# path" (what was not done / not excluded), kept as separate, labelled facts.
# --------------------------------------------------------------------------


def retrieval_evidence(scope: dict, hits: list[dict], commitment: dict | None = None) -> dict:
    """Evidence for a retrieval action, from what the engine actually reported.

    ``coverage`` is derived, never assumed. When the engine examines every
    candidate there is no negative path to prove, and the note says so rather
    than dressing up a zero as a guarantee.
    """
    examined = int(scope.get("exact_evals") or 0)
    pruned = int(scope.get("pruned_by_bound") or 0)
    indexed = int(scope.get("indexed") or 0)

    if commitment is not None:
        excluded = int(commitment.get("total_excluded_count") or 0)
        threshold = commitment.get("global_threshold")
        sampled = commitment.get("sampled_records") or []
        guarantee = commitment.get("recall_guarantee")
        # The commitment knows how many bound pairs were evaluated; the speed
        # engine does not report exact_evals at all. Prefer the real figure.
        examined = int(commitment.get("bound_pairs") or examined)
    else:
        excluded, threshold, sampled, guarantee = pruned, None, [], None

    if excluded > 0:
        note = (
            f"{excluded} documents were mathematically excluded from the top-K; "
            f"{len(sampled)} boundary records are included as a deterministic sample"
        )
        mode = "pruned-with-proof"
    else:
        note = (
            "the engine examined every candidate (no pruning), so the exclusion "
            "set is empty by construction — completeness here is exhaustive scan, "
            "not a Cauchy-Schwarz pruning certificate"
        )
        mode = "exhaustive-scan"

    return {
        "engine": scope.get("engine", "madhava"),
        "bound_violations": int(scope.get("bound_violations") or 0),
        "candidates_examined": examined,
        "candidates_excluded_by_bound": excluded,
        "indexed_at_time": indexed,
        "coverage": {
            "mode": mode,
            "exhaustive": excluded == 0 and examined > 0,
            "note": note,
        },
        "global_threshold": threshold,
        "recall_guarantee": guarantee,
        "sampled_excluded": sampled[:10],
        "hits": [
            {"id": h.get("id"), "score": h.get("score"), "source": h.get("source")}
            for h in hits
        ],
        "hits_digest": sha256([h.get("id") for h in hits]),
        "rerank": scope.get("rerank", {}),
        "commitment_present": commitment is not None,
        "commitment_digest": sha256(commitment) if commitment is not None else None,
    }


class ReceiptLedger:
    """Append-only, hash-chained receipt log. Local, 0600, no network."""

    def __init__(self, path: Path | str | None = None):
        home = Path(os.environ.get("WNNX_MEN_HOME", "~/.winnex-men")).expanduser()
        self.path = Path(path) if path else home / "aar" / "receipts.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(self.path.parent, 0o700)

    # ---------------------------------------------------------------- write
    def append(self, action: AgentAction, evidence: dict, outcome: dict) -> AAR:
        seq, prev = self._tail()
        receipt = AAR(
            receipt_id=f"aar_{seq:08d}_{int(time.time()*1000)}",
            seq=seq,
            prev_hash=prev,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            action={
                "agent_id": action.agent_id,
                "action": action.action,
                "params": action.params,
                "session": action.session,
                "purpose": action.purpose,
            },
            evidence=evidence,
            outcome=outcome,
        )
        receipt.chain_hash = receipt.compute_chain_hash()
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(receipt.to_dict(), ensure_ascii=False) + "\n")
        return receipt

    def _tail(self) -> tuple[int, str]:
        last = self.last()
        if last is None:
            return 1, "0" * 64
        return last["seq"] + 1, last["chain_hash"]

    # ----------------------------------------------------------------- read
    def receipts(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return out

    def last(self) -> dict | None:
        items = self.receipts()
        return items[-1] if items else None

    # --------------------------------------------------------------- verify
    def verify(self) -> dict:
        """Walk the chain. Detects edited, reordered, or deleted receipts."""
        items = self.receipts()
        if not items:
            return {"ok": True, "receipts": 0, "reason": "empty ledger"}

        problems = []
        prev = "0" * 64
        for i, r in enumerate(items, 1):
            rec = AAR(
                receipt_id=r.get("receipt_id", ""),
                seq=r.get("seq", -1),
                prev_hash=r.get("prev_hash", ""),
                timestamp=r.get("timestamp", ""),
                action=r.get("action", {}),
                evidence=r.get("evidence", {}),
                outcome=r.get("outcome", {}),
            )
            if r.get("seq") != i:
                problems.append(f"receipt {i}: seq is {r.get('seq')}, expected {i}")
            if r.get("prev_hash") != prev:
                problems.append(f"receipt {i}: prev_hash does not match receipt {i-1}")
            expected = rec.compute_chain_hash()
            if r.get("chain_hash") != expected:
                problems.append(f"receipt {i}: content does not match its chain hash")
            prev = r.get("chain_hash", "")

        return {
            "ok": not problems,
            "receipts": len(items),
            "problems": problems[:20],
            "head": items[-1]["chain_hash"],
        }
