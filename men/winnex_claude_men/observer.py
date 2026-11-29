"""Local session observer — the piece that was blocked on API credit.

The claude-mem observer needs a paid model to turn a session into a memory.
This does the same job with a local causal LM, so memory generation keeps
working offline, without a subscription, and without the transcript ever
leaving the machine.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import redact as redaction
from .sources import Doc
from .transcripts import Session

# Preference order: smallest model that reliably follows the JSON contract on
# this hardware. Measured on the RTX 5060 Ti: Qwen3-4B-Instruct-2507 holds
# ~8 GB and produces valid pt-BR JSON in ~6 s/session.
DEFAULT_MODELS = [
    "Qwen/Qwen3-4B-Instruct-2507",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
]

MAX_INPUT_CHARS = 24000  # ~6k tokens; keeps long sessions inside budget

# A long session yields a long summary. Measured: detailed sessions need
# 470-550 tokens, so a 400-token cap truncated the JSON mid-string and the
# parse failed for ~60% of sessions. 900 leaves headroom; the retry covers
# the rest.
DEFAULT_MAX_NEW_TOKENS = 900
RETRY_MAX_NEW_TOKENS = 320

PROMPT = """Resuma a sessão de programação abaixo em português do Brasil.

Responda SOMENTE com JSON válido, sem markdown, exatamente neste formato:
{{"title": "titulo curto e específico",
 "area": "madhava|maestro|tracer|benchmark|seguranca|infra|outro",
 "learned": "o que foi descoberto, diagnosticado ou entendido",
 "completed": "o que foi feito, corrigido ou decidido",
 "next_steps": "o que ficou pendente ou precisa continuar",
 "files": ["caminhos de arquivos citados"]}}

Regras:
- Escreva fatos concretos, não generalidades.
- Se a sessão não concluiu nada, diga isso em completed.
- Se um token ou senha aparecer, escreva <redacted> no lugar.
- Não invente números que não estejam na sessão.

SESSÃO:
{conversation}
"""

# Used only when the first attempt fails to produce parseable JSON. Asking for
# less is what fixes truncation; repeating the same request would not.
SHORT_PROMPT = """Resuma a sessão abaixo em português do Brasil, de forma CONCISA.
Cada campo deve ter no máximo 2 frases curtas.

Responda SOMENTE com JSON válido, sem markdown:
{{"title": "titulo curto", "area": "madhava|maestro|tracer|benchmark|seguranca|infra|outro",
 "learned": "o que foi descoberto", "completed": "o que foi feito",
 "next_steps": "o que ficou pendente", "files": []}}

SESSÃO:
{conversation}
"""


@dataclass
class Observation:
    session_id: str
    project: str
    date: str
    title: str
    area: str
    learned: str
    completed: str
    next_steps: str
    files: list[str] = field(default_factory=list)
    model: str = ""
    seconds: float = 0.0
    tokens_in: int = 0

    def to_doc(self) -> Doc:
        """Flatten into one searchable memory string."""
        parts = [self.title]
        for label, value in (
            ("Aprendido", self.learned),
            ("Concluído", self.completed),
            ("Próximos passos", self.next_steps),
        ):
            if value:
                parts.append(f"{label}: {value}")
        if self.files:
            parts.append("Arquivos: " + ", ".join(self.files))
        text, _ = redaction.redact("\n".join(parts))
        return Doc(
            id=f"obs:{self.session_id}",
            text=text,
            source="observer",
            meta={
                "project": self.project,
                "date": self.date,
                "kind": "observation",
                "area": self.area,
                "session": self.session_id,
                "model": self.model,
            },
        )


def _extract_json(text: str) -> dict | None:
    """Models sometimes wrap JSON in prose or fences. Recover it anyway."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.+?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    candidate = text[start : end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        # Trailing commas or stray newlines inside strings.
        cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return None


class LocalObserver:
    def __init__(
        self,
        model_id: str | None = None,
        device: str | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        verbose: bool = True,
    ):
        self.model_id = ""
        self.model = None
        self.tokenizer = None
        self.max_new_tokens = max_new_tokens
        self.verbose = verbose
        # Honour the same WNNX_MEN_DEVICE switch the embedder uses, so a user
        # can pin the whole package off the GPU with one variable.
        self.device = device or (os.environ.get("WNNX_MEN_DEVICE") or None)
        self._candidates = [model_id] if model_id else DEFAULT_MODELS

    # ------------------------------------------------------------- loading
    def load(self) -> "LocalObserver":
        import torch
        import warnings
        from transformers import AutoModelForCausalLM, AutoTokenizer

        warnings.filterwarnings("ignore")
        # Only models already on disk. A background observer must never start
        # a multi-gigabyte download on its own: that is a surprise network
        # call, a surprise disk cost, and it happens exactly when the GPU is
        # busy and the load is going to fail anyway.
        candidates = []
        for mid in self._candidates:
            if not mid:
                continue
            snapshot = _hf_snapshot(mid)
            if snapshot is None:
                if self.verbose:
                    print(f"observer: {mid} not cached locally — skipped")
                continue
            candidates.append((mid, snapshot))
        if not candidates:
            raise RuntimeError(
                "no local model available; cache one first, e.g. "
                "'huggingface-cli download Qwen/Qwen3-4B-Instruct-2507'"
            )

        last: Exception | None = None
        for mid, local in candidates:
            try:
                t0 = time.time()
                self.tokenizer = AutoTokenizer.from_pretrained(local or mid)
                kwargs = {"dtype": torch.bfloat16}
                if self.device == "cpu":
                    kwargs["device_map"] = "cpu"
                elif torch.cuda.is_available():
                    kwargs["device_map"] = "cuda"
                else:
                    kwargs["device_map"] = "cpu"
                self.model = AutoModelForCausalLM.from_pretrained(local or mid, **kwargs)
                self.model.eval()
                self.model_id = mid
                if self.verbose:
                    where = "cuda" if torch.cuda.is_available() and self.device != "cpu" else "cpu"
                    print(f"observer: {mid} loaded on {where} in {time.time()-t0:.0f}s")
                return self
            except Exception as exc:  # noqa: BLE001 - OOM on a big model, try smaller
                last = exc
                if self.verbose:
                    print(f"observer: {mid} unavailable ({type(exc).__name__}), trying next")
                import torch as _t

                if _t.cuda.is_available():
                    _t.cuda.empty_cache()
        raise RuntimeError(f"no local model could be loaded (tried {self._candidates}): {last}")

    # ----------------------------------------------------------- inference
    def _generate(self, conversation: str, template: str, max_new_tokens: int):
        import torch

        prompt = template.format(conversation=conversation)
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        raw = self.tokenizer.decode(
            out[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
        return raw, time.time() - t0, int(inputs.input_ids.shape[1])

    def summarise(self, session: Session) -> Observation | None:
        conversation = session.text(MAX_INPUT_CHARS)
        raw, seconds, tokens_in = self._generate(
            conversation, PROMPT, self.max_new_tokens
        )
        parsed = _extract_json(raw)

        if not parsed or not parsed.get("title"):
            # Second attempt: a shorter answer is the standard cure for a
            # JSON that was cut off mid-string, and it is cheap compared to
            # silently dropping the session.
            if self.verbose:
                print("retry(short)", end=" ", flush=True)
            raw2, s2, t2 = self._generate(
                conversation, SHORT_PROMPT, RETRY_MAX_NEW_TOKENS
            )
            parsed = _extract_json(raw2)
            seconds += s2

        if not parsed or not parsed.get("title"):
            if self.verbose:
                print(f"observer: could not parse JSON for {session.id} — skipping")
            return None

        return Observation(
            session_id=session.id,
            project=session.project.lstrip("-") or "unknown",
            date=session.started,
            title=str(parsed.get("title", "")).strip()[:200],
            area=str(parsed.get("area", "outro")).strip()[:40],
            learned=str(parsed.get("learned", "")).strip(),
            completed=str(parsed.get("completed", "")).strip(),
            next_steps=str(parsed.get("next_steps", "")).strip(),
            files=[str(f).strip() for f in (parsed.get("files") or []) if str(f).strip()][:20],
            model=self.model_id,
            seconds=round(seconds, 2),
            tokens_in=tokens_in,
        )

    def summarise_many(
        self, sessions: list[Session], progress: bool = True
    ) -> tuple[list[Observation], list[str]]:
        observations: list[Observation] = []
        failed: list[str] = []
        for i, session in enumerate(sessions, 1):
            if progress:
                print(
                    f"  [{i}/{len(sessions)}] {session.id[:8]} "
                    f"({session.n_turns} turns, {session.bytes_read/1024:.0f} KB)",
                    end=" ... ",
                    flush=True,
                )
            try:
                obs = self.summarise(session)
            except Exception as exc:  # noqa: BLE001 - one bad session must not stop a batch
                if progress:
                    print(f"error: {type(exc).__name__}")
                failed.append(session.id)
                continue
            if obs is None:
                failed.append(session.id)
                continue
            observations.append(obs)
            if progress:
                print(f"{obs.seconds:.1f}s · {obs.title[:60]}")
        return observations, failed


def _hf_snapshot(model_id: str) -> str | None:
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    snaps = hub / ("models--" + model_id.replace("/", "--")) / "snapshots"
    if not snaps.is_dir():
        return None
    for s in sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if (s / "config.json").exists():
            return str(s)
    return None
