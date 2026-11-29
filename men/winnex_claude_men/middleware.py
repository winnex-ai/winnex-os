"""The AAR middleware: wraps a retrieval and emits a receipt.

Flow, exactly as specified:

    agent calls search  ->  Madhava runs the retrieval
                        ->  result + AuditCommitment
                        ->  AAR middleware builds the receipt
                        ->  appends to the hash-chained ledger
                        ->  returns result + receipt to the agent

The receipt is what makes the agent's behaviour auditable. Madhava alone
proves "the search was complete"; the receipt proves "this agent called this
search, with these parameters, got this output, and did this with it".
"""

from __future__ import annotations

import os
import uuid

from .aar import AgentAction, AAR, ReceiptLedger, retrieval_evidence, sha256


def default_agent_id() -> str:
    return os.environ.get("WNNX_AGENT_ID") or "claude-code"


class AuditedSearcher:
    """A Store + a ledger. Every search is receipted unless told otherwise."""

    def __init__(self, store, *, ledger: ReceiptLedger | None = None,
                 agent_id: str | None = None, session: str | None = None,
                 enabled: bool = True):
        self.store = store
        self.ledger = ledger if ledger is not None else ReceiptLedger()
        self.agent_id = agent_id or default_agent_id()
        self.session = session or os.environ.get("CLAUDE_SESSION_ID") or ""
        self.enabled = enabled

    def search(
        self,
        query: str,
        k: int = 10,
        *,
        prove: bool = True,
        redact: bool = False,
        purpose: str = "",
        params_extra: dict | None = None,
    ) -> dict:
        result = self.store.search(query, k=k, prove=prove, redact=redact)
        if not self.enabled:
            return result

        scope = result["scope"]
        commitment = None
        if hasattr(self.store, "commitment"):
            try:
                commitment = self.store.commitment(query, k=k)
            except Exception:  # noqa: BLE001 - a missing commitment must not break search
                commitment = None
            # Deliberately NOT released here. Keeping the L2 engine resident
            # costs ~150 MB of OpenCL context, but rebuilding it costs ~30 ms
            # on every single search — measured: releasing per call made the
            # search 156 ms instead of 12 ms. The 150 MB is the cheaper rent,
            # and `release_commitment_engine()` stays available for a caller
            # that knows it is done (a CLI run, a batch job).

        evidence = retrieval_evidence(scope, result["hits"], commitment)

        # The query text is not stored: it is input the user typed, and a
        # receipt is meant to be auditable, not a keylogger. Its digest binds
        # the receipt to this exact query without retaining the string.
        action = AgentAction(
            agent_id=self.agent_id,
            action="memory_search",
            params={
                "k": k,
                "prove": prove,
                "redact": redact,
                "query_digest": sha256(query),
                "query_length": len(query),
                **(params_extra or {}),
            },
            session=self.session,
            purpose=purpose,
        )

        outcome = {
            "returned": len(result["hits"]),
            "hits_digest": evidence["hits_digest"],
            "latency_ms": scope.get("latency_ms"),
            "answered": bool(result["hits"]),
        }

        receipt = self.ledger.append(action, evidence, outcome)
        result = dict(result)
        result["receipt"] = receipt.to_dict()
        result["scope"] = dict(scope)
        result["scope"]["aar"] = {
            "receipt_id": receipt.receipt_id,
            "seq": receipt.seq,
            "chain_hash": receipt.chain_hash,
            "ledger": str(self.ledger.path),
        }
        return result

    # Convenience: record an action the agent took *after* seeing a receipt,
    # so the downstream use is chained to the retrieval that informed it.
    def record_followup(
        self,
        prior_receipt_id: str,
        action: str,
        *,
        purpose: str = "",
        outcome: dict | None = None,
    ) -> AAR:
        prior = next(
            (r for r in self.ledger.receipts() if r.get("receipt_id") == prior_receipt_id),
            None,
        )
        act = AgentAction(
            agent_id=self.agent_id,
            action=action,
            params={"informed_by": prior_receipt_id},
            session=self.session,
            purpose=purpose,
        )
        evidence = {
            "engine": "aar",
            "informed_by": prior_receipt_id,
            "informed_by_hash": (prior or {}).get("chain_hash"),
            "coverage": {"mode": "agent-action", "exhaustive": False,
                         "note": "this receipt records behaviour, not retrieval"},
        }
        return self.ledger.append(
            act,
            evidence,
            outcome or {"status": "recorded"},
        )


def new_session_id() -> str:
    return uuid.uuid4().hex
