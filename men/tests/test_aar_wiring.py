"""The middleware must be wired into the MCP path, not just importable."""

from __future__ import annotations

import json
import os

import numpy as np

from winnex_claude_men.aar import ReceiptLedger
from winnex_claude_men.middleware import AuditedSearcher


class FakeStore:
    """Minimal Store stand-in: hits + a commitment, no GPU."""

    def __init__(self, excluded=0):
        self._excluded = excluded

    def search(self, query, k=10, prove=True, redact=False):
        return {
            "query": query,
            "hits": [{"id": f"d{i}", "text": "x", "source": "observer",
                      "score": 0.9 - i * 0.1, "meta": {}} for i in range(min(k, 3))],
            "scope": {"indexed": 100, "bound_violations": 0, "exact_evals": 42,
                      "pruned_by_bound": self._excluded, "latency_ms": 0.5,
                      "rerank": {"proven": True}},
        }

    def commitment(self, query, k=10):
        return {"bound_pairs": 100, "bound_violations": 0,
                "total_excluded_count": self._excluded,
                "global_threshold": 0.5, "sampled_records": []}


def test_mcp_search_emits_a_receipt(tmp_path, monkeypatch):
    """The receipt must appear on the MCP response, not only in the library."""
    import winnex_claude_men.server as server

    ledger = ReceiptLedger(tmp_path / "aar" / "receipts.jsonl")
    server._store = FakeStore()
    server._searcher = AuditedSearcher(FakeStore(), ledger=ledger, agent_id="mcp-test")
    try:
        payload = json.loads(server.memory_search("recall benchmark", k=2))
    finally:
        server._store = None
        server._searcher = None

    assert "receipt" in payload
    assert payload["scope"]["aar"]["seq"] == 1
    assert payload["receipt"]["evidence"]["coverage"]["mode"] == "exhaustive-scan"
    assert payload["receipt"]["evidence"]["candidates_examined"] == 100
    assert ledger.verify()["ok"] is True


def test_pruned_mode_reports_the_exclusion_count(tmp_path):
    ledger = ReceiptLedger(tmp_path / "aar" / "receipts.jsonl")
    out = AuditedSearcher(FakeStore(excluded=17), ledger=ledger).search("q", k=2)
    ev = out["receipt"]["evidence"]
    assert ev["coverage"]["mode"] == "pruned-with-proof"
    assert ev["candidates_excluded_by_bound"] == 17
    assert "deterministic sample" in ev["coverage"]["note"]


def test_receipt_verify_tool_reports_the_chain(tmp_path, monkeypatch):
    import winnex_claude_men.server as server

    ledger = ReceiptLedger(tmp_path / "aar" / "receipts.jsonl")
    ledger.append(
        __import__("winnex_claude_men.aar", fromlist=["AgentAction"]).AgentAction(
            "a", "memory_search", {}),
        {"coverage": {"mode": "exhaustive-scan"}, "candidates_examined": 5},
        {"returned": 1},
    )
    monkeypatch.setenv("WNNX_MEN_HOME", str(tmp_path))
    report = json.loads(server.memory_receipt_verify(show_last=1))
    assert report["ok"] is True
    assert report["receipts"] == 1
    assert report["recent"][0]["action"] == "memory_search"
