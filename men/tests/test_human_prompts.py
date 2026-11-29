"""Reading human turns back out of the transcripts.

The `claude-mem` database is gone on this machine, and with it the 4.550
prompts that made up 94% of the memory index. The transcripts still hold the
same content — what the user actually asked — but `read_transcripts` was
chunking 20 turns into one ~6.000-char document, so the human question was
diluted by assistant narration and often not a unit of its own.

These tests pin down the replacement reader, and — more importantly — pin down
what must *not* be filtered. A length threshold is the obvious way to drop
noise and it is wrong: measured on the real corpus, 200 of 1.025 prompts are
under 60 chars, and they include "analise mais oportunidades" (26) and
"qual o lance que eu posso dar" (29). Those are requests, and requests are the
point of the memory.
"""

from __future__ import annotations

import json

import pytest

from winnex_claude_men.sources import read_human_prompts


def _write_session(root, name: str, turns: list[tuple[str, str]]) -> None:
    project = root / "-home-user-proj"
    project.mkdir(parents=True, exist_ok=True)
    path = project / f"{name}.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for role, text in turns:
            fh.write(json.dumps({"type": role, "message": {"content": text}}) + "\n")


def test_keeps_short_but_real_requests(tmp_path):
    """A 26-char request is a memory, not noise. Do not filter by length."""
    _write_session(
        tmp_path,
        "s1",
        [
            ("user", "analise mais oportunidades"),
            ("user", "qual o lance que eu posso dar"),
        ],
    )
    docs = read_human_prompts(str(tmp_path))
    texts = {d.text for d in docs}
    assert "analise mais oportunidades" in texts
    assert "qual o lance que eu posso dar" in texts


def test_drops_interrupt_markers_and_injected_context(tmp_path):
    _write_session(
        tmp_path,
        "s2",
        [
            ("user", "[Request interrupted by user for tool use]"),
            ("user", "<system-reminder>injected context that is not a question</system-reminder>"),
            ("user", "esta pergunta de verdade deve ficar no indice"),
        ],
    )
    texts = {d.text for d in read_human_prompts(str(tmp_path))}
    assert texts == {"esta pergunta de verdade deve ficar no indice"}


def test_only_human_turns_become_documents(tmp_path):
    """Assistant narration is what diluted the old chunks; it must not enter."""
    _write_session(
        tmp_path,
        "s3",
        [
            ("user", "como resolvo o problema de VRAM no opencl"),
            ("assistant", "API Error: 402 Error from provider(deepseek)"),
            ("assistant", "Vou verificar o consumo de memoria agora."),
        ],
    )
    docs = read_human_prompts(str(tmp_path))
    assert len(docs) == 1
    assert docs[0].text.startswith("como resolvo o problema")
    assert "API Error" not in docs[0].text


def test_documents_carry_date_source_and_project(tmp_path):
    _write_session(tmp_path, "s4", [("user", "uma pergunta suficientemente longa para passar")])
    doc = read_human_prompts(str(tmp_path))[0]
    assert doc.source == "user-prompt"
    assert doc.meta["kind"] == "human-turn"
    assert doc.meta["project"] == "home-user-proj"
    assert len(doc.meta["date"]) == 10


def test_ids_are_stable_between_runs(tmp_path):
    """The id must not depend on iteration order, or every build re-embeds."""
    _write_session(tmp_path, "s5", [("user", "a mesma pergunta precisa do mesmo id sempre")])
    first = {d.id for d in read_human_prompts(str(tmp_path))}
    second = {d.id for d in read_human_prompts(str(tmp_path))}
    assert first == second


def test_repeated_prompt_within_a_session_is_indexed_once(tmp_path):
    """A resumed session echoes the same prompt in several records."""
    repeated = "essa pergunta aparece repetida no transcript da sessao"
    _write_session(tmp_path, "s6", [("user", repeated), ("user", repeated), ("user", repeated)])
    assert len(read_human_prompts(str(tmp_path))) == 1


def test_missing_directory_is_not_an_error(tmp_path):
    assert read_human_prompts(str(tmp_path / "nao-existe")) == []
