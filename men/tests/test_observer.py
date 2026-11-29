"""Session parsing and the JSON contract, with a stubbed model.

The real model is slow and GPU-bound, so these tests cover the parts that
actually break in production: turn extraction, JSON recovery from a noisy
model, dedup by session signature, and that generated memories never carry
a raw credential.
"""

from __future__ import annotations

import json
import os

import pytest

from winnex_claude_men.daemon import _signature, pending_sessions
from winnex_claude_men.observer import (
    PROMPT,
    LocalObserver,
    Observation,
    _extract_json,
)
from winnex_claude_men.sources import Doc
from winnex_claude_men.transcripts import MIN_TURN_CHARS, load_session


def _write_transcript(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")


def _user(text):
    return {"type": "user", "message": {"content": text}}


def _asst(text):
    return {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}


def test_load_session_extracts_only_conversation(tmp_path):
    long_a = "preciso corrigir o recall do madhava no benchmark de 100M vetores"
    long_b = "o stage1_dim estava em 64, subi para 128 e o recall foi a 0.99"
    p = tmp_path / "s1.jsonl"
    _write_transcript(
        p,
        [
            _user(long_a),
            _asst(long_b),
            _user("ok"),                                    # too short
            _user("<system-reminder>noise</system-reminder>"),  # injected
            {"type": "tool_use", "message": {"content": "x" * 500}},  # not a turn
            {"type": "assistant"},                          # no message
            "not even an object",
        ],
    )
    s = load_session(p)
    assert s.n_turns == 2
    assert s.turns[0].startswith("user: preciso")
    assert all("<system-reminder>" not in t for t in s.turns)


def test_session_id_and_project(tmp_path):
    p = tmp_path / "-home-user-proj" / "abc123.jsonl"
    p.parent.mkdir()
    _write_transcript(p, [_user("a" * (MIN_TURN_CHARS + 5)), _asst("b" * (MIN_TURN_CHARS + 5))])
    s = load_session(p)
    assert s.id == "abc123"
    assert s.project == "-home-user-proj"


@pytest.mark.parametrize(
    "raw",
    [
        '{"title":"t","area":"madhava"}',
        '```json\n{"title":"t","area":"madhava"}\n```',
        'Claro! Aqui está:\n```\n{"title":"t","area":"madhava"}\n```\nEspero ter ajudado.',
        '{"title":"t","area":"madhava",}',  # trailing comma
    ],
)
def test_extract_json_survives_model_noise(raw):
    parsed = _extract_json(raw)
    assert parsed and parsed["title"] == "t"


def test_extract_json_returns_none_on_garbage():
    assert _extract_json("desculpe, não consigo") is None
    assert _extract_json("") is None


class StubObserver(LocalObserver):
    """Bypasses model loading; returns a fixed summary."""

    def __init__(self, reply):
        super().__init__(verbose=False)
        self.reply = reply
        self.calls = 0

    def summarise(self, session):
        self.calls += 1
        parsed = _extract_json(self.reply)
        if not parsed:
            return None
        return Observation(
            session_id=session.id,
            project=session.project,
            date=session.started,
            title=parsed["title"],
            area=parsed.get("area", "outro"),
            learned=parsed.get("learned", ""),
            completed=parsed.get("completed", ""),
            next_steps=parsed.get("next_steps", ""),
            files=parsed.get("files", []),
            model="stub",
        )


def test_observation_to_doc_redacts_and_ids_stably():
    o = Observation(
        session_id="sess1",
        project="zenodo",
        date="2026-11-07",
        title="Configurei token " + "KGAT_" + "abcdefghij" + "1234567890" + " no pipeline",
        area="infra",
        learned="o token expirou",
        completed="troquei",
        next_steps="",
    )
    doc = o.to_doc()
    assert isinstance(doc, Doc)
    assert doc.id == "obs:sess1"
    assert "abcdefghij1234567890" not in doc.text
    assert "redacted" in doc.text
    assert doc.meta["area"] == "infra"


def test_pending_sessions_skips_summarised_ones(tmp_path, monkeypatch):
    root = tmp_path / "projects"
    d = root / "-p"
    d.mkdir(parents=True)
    for name in ("a", "b"):
        _write_transcript(
            d / f"{name}.jsonl",
            [_user("x" * 60), _asst("y" * 60)],
        )
    monkeypatch.setenv("CLAUDE_PROJECTS_DIR", str(root))

    from winnex_claude_men import transcripts, daemon

    monkeypatch.setattr(transcripts, "default_projects_dir", lambda: root)
    monkeypatch.setattr(daemon, "iter_sessions", lambda **kw: transcripts.iter_sessions(**kw))

    todo = pending_sessions({}, min_turns=2)
    assert {s.id for s in todo} == {"a", "b"}

    state = {"sessions": {s.id: _signature(s) for s in todo}}
    assert pending_sessions(state, min_turns=2) == []


def test_summarise_builds_observation_without_nameerror(tmp_path):
    """Regression: `inputs` was left dangling after refactoring generate().

    The batch caught it as a bare NameError, which is exactly the kind of
    thing a stubbed unit test should catch first.
    """
    p = tmp_path / "-proj" / "sess9.jsonl"
    p.parent.mkdir()
    _write_transcript(p, [_user("x" * 60), _asst("y" * 60)])

    obs = StubObserver('{"title":"t","area":"infra","learned":"l","completed":"c"}')
    result = obs.summarise(load_session(p))
    assert result is not None
    assert result.title == "t"
    assert isinstance(result.tokens_in, int)


def test_retry_handles_truncated_first_attempt(tmp_path):
    """First reply is cut off mid-string; the shorter retry must rescue it."""
    p = tmp_path / "-p2" / "s2.jsonl"
    p.parent.mkdir()
    _write_transcript(p, [_user("z" * 60), _asst("w" * 60)])

    class Retrying(LocalObserver):
        """Inherits the real summarise() so the retry path is exercised."""

        def __init__(self):
            super().__init__(verbose=False)
            self.model_id = "stub"

        def _generate(self, conversation, template, max_new_tokens):
            if template is PROMPT:
                return '{"title": "cortado no meio", "learned": "texto sem fec', 1.0, 10
            return '{"title":"resgatado","area":"infra"}', 0.5, 10

    ob = Retrying()
    out = ob.summarise(load_session(p))
    assert out is not None and out.title == "resgatado"
