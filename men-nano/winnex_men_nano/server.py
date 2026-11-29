"""Servidor de inferência nativa da Winnex — independente do Claude.

`winnex-men-nano serve` sobe uma API OpenAI-compatible que responde usando:

    docs.winnex.ai + dataset de conhecimento geral  →  madhava  →  winnex-nano/Qwen

Regras que este servidor garante:

  1. SEM FALLBACK. Se o madhava não devolver nenhum trecho acima do piso de
     similaridade, a resposta é a frase de "não sei". O modelo não é chamado.
     Não existe caminho em que o 0.5B responda de memória própria.

  2. Duas fontes, e só duas. As bases são `docs` e `geral`, apontadas em
     BASES. Nada de ~/.winnex-men, analises/ ou código interno.

  3. Autenticação obrigatória por Bearer token quando WINNEX_GATEWAY_TOKEN
     estiver definido. Comparação em tempo constante.

  4. Bind em 127.0.0.1 por padrão — o túnel (Tailscale Funnel) é quem expõe.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
import uvicorn

from .memory import BASES, SITE_POLICY, load_store

log = logging.getLogger("winnex.men_nano")

HOME = Path(os.environ.get("WNNX_MEN_NANO_HOME", "~/.winnex-men-nano")).expanduser()

# As duas bases, e só duas.
BASES = {
    "docs": HOME / "docs",
    "geral": HOME / "geral",
}

SYSTEM_PROMPT = (
    "Você é o assistente oficial da Winnex. Responda SEMPRE em português do "
    "Brasil, de forma curta, direta e cordial. Use exclusivamente o CONTEXTO "
    "fornecido. Se o contexto não contiver a resposta, diga que não tem essa "
    "informação. Nunca invente dados, preços ou prazos."
)

SEM_INFO = (
    "Não tenho essa informação na minha base de conhecimento. "
    "Posso te encaminhar para um consultor da Winnex."
)

_noanswer = {"modelo": None, "store": {}}
_lock = threading.Lock()


# ────────────────────────────────────────────────────────────────────────────
# Token
# ────────────────────────────────────────────────────────────────────────────
TOKEN = os.getenv("WINNEX_GATEWAY_TOKEN", "").strip()


def _fingerprint(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()[:8]


def _check_token(request: Request) -> str:
    ip = (request.headers.get("x-forwarded-for", "").split(",")[0].strip()
          or (request.client.host if request.client else "?"))
    if not TOKEN:
        raise HTTPException(503, "gateway sem token configurado")
    hdr = request.headers.get("authorization", "")
    if not hdr.lower().startswith("bearer "):
        raise HTTPException(401, "credencial ausente")
    got = hdr[7:].strip()
    if not secrets.compare_digest(got, TOKEN):
        log.warning("token invalido ip=%s fp=%s", ip, _fingerprint(got))
        raise HTTPException(401, "credencial inválida")
    return ip


# ────────────────────────────────────────────────────────────────────────────
# Modelo nano (carregado sob demanda, uma vez)
# ────────────────────────────────────────────────────────────────────────────
def _load_model():
    if _noanswer["modelo"] is not None:
        return _noanswer["modelo"]

    with _lock:
        if _noanswer["modelo"] is not None:
            return _noanswer["modelo"]

        import winnex_nano._winnex_nano as wn
        model_dir = os.environ.get("WINNEX_NANO_MODEL", "")
        if not model_dir:
            raise RuntimeError("WINNEX_NANO_MODEL não definido")

        t0 = time.time()
        cfg = wn.load_config(os.path.join(model_dir, "config.json"))
        st = wn.Safetensors.open_dir(model_dir)
        eng = wn.ForwardEngine(cfg, st)
        if os.environ.get("WINNEX_NANO_CPU", "").lower() not in ("1", "true", "yes"):
            eng.enable_gpu()

        # O TOKENIZER E' O BPE DO sg-core, NAO O `transformers`.
        #
        # MEDIDO 2026-11-19: este servidor importava `AutoTokenizer` apenas para
        # converter texto <-> ids (linhas 155, 167, 172) -- e o pacote `sg_bpe`
        # faz o mesmo em C++, com os ids IDENTICOS ao de referencia:
        #
        #     "diga ok"      -> [67, 16551, 5394]
        #     "hello world"  -> [14990, 1879]
        #     "OK! <emoji>"  -> [3925, 0, 26525, 232]
        #
        # O `Backend` abaixo da' ao resto do arquivo a mesma interface que o
        # `AutoTokenizer` dava: `encode(str) -> list[int]` e
        # `decode(list[int]) -> str`. Sem essa interface, as tres chamadas
        # abaixo teriam de mudar de forma -- e mudar tres pontos por causa de
        # um import espalha o risco.
        import sg_bpe

        class _BpeBackend:
            """A interface do AutoTokenizer que este arquivo usa, e so' ela."""

            def __init__(self, caminho: str) -> None:
                self._bpe = sg_bpe.Bpe()
                if not self._bpe.load(caminho):
                    raise RuntimeError(
                        "sg_bpe: nao conseguiu ler " + caminho
                        + ": " + self._bpe.last_error())

            def encode(self, texto: str) -> list[int]:
                return self._bpe.encode(texto)

            def decode(self, ids: list[int]) -> str:
                return self._bpe.decode(ids)

        tok = _BpeBackend(os.path.join(model_dir, "tokenizer.json"))
        # O ForwardEngine guarda um PONTEIRO C++ para o Safetensors, sem
        # manter referência Python a ele. Se `st` ficasse só como variável
        # local, o GC o coletaria ao sair desta função e o primeiro prefill
        # estouraria com "Safetensors: tensor not found:
        # model.embed_tokens.weight" — erro medido em 2026-11-11, que só
        # aparecia no servidor (na bateria o `st` era global e sobrevivia).
        _noanswer["modelo"] = {"eng": eng, "tok": tok, "cfg": cfg, "st": st}
        log.info(
            "modelo carregado em %.1fs | modo=%s | gpu=%s",
            time.time() - t0, eng.weight_mode, eng.gpu_enabled,
        )
        return _noanswer["modelo"]


def _load_stores():
    """Carrega as bases no formato v2 do men (cifradas, com prova)."""
    if _noanswer["store"]:
        return _noanswer["store"]

    for nome in BASES:
        d = BASES[nome]
        if not (d / "manifest.json").exists():
            log.warning("base '%s' ausente em %s (ignorada)", nome, d)
            continue
        try:
            st = load_store(nome, policy=SITE_POLICY)
            _noanswer["store"][nome] = st
            log.info("base '%s': %s docs | prova=on | politica=%s",
                     nome, st.manifest.get("count"), SITE_POLICY.name)
        except Exception as exc:
            log.error("base '%s' falhou ao carregar: %s", nome, exc)
    return _noanswer["store"]


def _generate(prompt: str, max_tokens: int = 220) -> str:
    m = _load_model()
    eng, tok, cfg = m["eng"], m["tok"], m["cfg"]
    ids = tok.encode(prompt)

    limite = getattr(cfg, "max_position_embeddings", 2048) or 2048
    if len(ids) > limite - max_tokens:
        ids = ids[-(limite - max_tokens):]

    eng.reset_cache()
    logits = eng.prefill(ids)
    nxt = int(np.asarray(logits).argmax())
    out: list[int] = []
    for _ in range(max_tokens):
        out.append(nxt)
        piece = tok.decode([nxt])
        if "<|im_end|>" in piece or piece.endswith("\n\n"):
            break
        logits = eng.step(nxt)
        nxt = int(np.asarray(logits).argmax())
    return tok.decode(out).replace("<|im_end|>", "").strip()


def _buscar(pergunta: str, k: int = 6) -> list[dict]:
    """Busca com PROVA em cada base, usando o Store do men.

    O Store devolve `scope` com `topk_proven`, `bound_violations` e o
    certificado de re-ranking — é o diferencial da stack, e agora vai junto
    na resposta ao visitante.

    A política por fonte (SITE_POLICY) já resolve a desambiguação: a doc
    oficial pesa 1.40 contra 1.00 da Wikipedia, então "madhava" traz o motor
    antes do filósofo, sem precisar de regra especial.
    """
    stores = _load_stores()
    candidatos: list[dict] = []
    provas: list[dict] = []

    for nome, st in stores.items():
        try:
            r = st.search(pergunta, k=k, prove=True, redact=True)
        except Exception as exc:
            log.error("busca falhou em '%s': %s", nome, exc)
            continue

        sc = r.get("scope", {})
        provas.append({
            "base": nome,
            "topk_proven": bool(sc.get("topk_proven")),
            "bound_violations": int(sc.get("bound_violations") or 0),
            "kth_score": sc.get("kth_score"),
        })

        for h in r.get("hits", []):
            h = dict(h)
            h["base"] = nome
            candidatos.append(h)

    if not candidatos:
        return []

    # `score` do Store já é peso x cosseno — a ordenação dele é a correta.
    candidatos.sort(key=lambda x: -float(x.get("score") or 0))
    escolhidos = candidatos[:k]
    for c in escolhidos:
        c["_provas"] = provas
    return escolhidos


def _montar_prompt(pergunta: str, trechos: list[dict]) -> str:
    ctx = "\n\n".join(
        f"[{i+1}] ({t['source']}) {t['text']}" for i, t in enumerate(trechos)
    )
    return (
        f"CONTEXTO:\n{ctx}\n\n"
        f"PERGUNTA: {pergunta}\n\n"
        "Resposta:"
    )


# ────────────────────────────────────────────────────────────────────────────
# App
# ────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Winnex Native Inference", version="0.1.0")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "winnex-men-nano",
        "bases": list(_noanswer["store"]) or [n for n, d in BASES.items()
                                              if (d / "manifest.json").exists()],
        "modelo": "carregado" if _noanswer["modelo"] else "sob demanda",
        "politica": SITE_POLICY.name,
        "prova": True,
    }


@app.get("/v1/models")
async def models(request: Request):
    _check_token(request)
    return {"object": "list",
            "data": [{"id": os.environ.get("WINNEX_MODEL_ID", "winnex-nano"),
                      "object": "model", "owned_by": "winnex"}]}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    ip = _check_token(request)

    corpo = await request.body()
    if len(corpo) > 64 * 1024:
        raise HTTPException(413, "corpo muito grande")

    try:
        pedido = json.loads(corpo)
        msgs = pedido.get("messages") or []
        pergunta = next(
            (m["content"] for m in reversed(msgs) if m.get("role") == "user"), ""
        ).strip()
    except Exception:
        raise HTTPException(400, "JSON inválido")

    if not pergunta:
        raise HTTPException(400, "mensagem vazia")
    if len(pergunta) > 2000:
        raise HTTPException(400, "mensagem muito longa")

    t0 = time.time()
    trechos = _buscar(pergunta)
    lat_busca = time.time() - t0

    # ── SEM FALLBACK ────────────────────────────────────────────────────
    if not trechos:
        log.info("sem resultado ip=%s busca=%.3fs", ip, lat_busca)
        return JSONResponse(
            {
                "id": f"chatcmpl-wnx-{os.urandom(6).hex()}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": os.environ.get("WINNEX_MODEL_ID", "winnex-nano"),
                "choices": [{"index": 0,
                             "message": {"role": "assistant", "content": SEM_INFO},
                             "finish_reason": "no_context"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "winnex": {"fonte": [], "busca_ms": round(lat_busca * 1000, 1),
                           "sem_contexto": True},
            }
        )

    prompt = _montar_prompt(pergunta, trechos)
    t1 = time.time()
    try:
        texto = _generate(prompt)
    except Exception as exc:
        log.error("falha na geração ip=%s erro=%s", ip, exc)
        raise HTTPException(503, "serviço de inferência indisponível")
    lat_gen = time.time() - t1

    log.info(
        "ok ip=%s trechos=%d busca=%.3fs gen=%.2fs",
        ip, len(trechos), lat_busca, lat_gen,
    )

    return JSONResponse(
        {
            "id": f"chatcmpl-wnx-{os.urandom(6).hex()}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": os.environ.get("WINNEX_MODEL_ID", "winnex-nano"),
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": texto},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "winnex": {
                "fonte": [{"base": t["base"], "source": t["source"],
                           "score": round(float(t.get("score") or 0), 4),
                           "cosine": round(float(t.get("cosine") or 0), 4),
                           "peso": round(float(t.get("weight") or 1.0), 2)}
                          for t in trechos],
                "prova": trechos[0].get("_provas", []) if trechos else [],
                "busca_ms": round(lat_busca * 1000, 1),
                "geracao_ms": round(lat_gen * 1000, 1),
                "sem_contexto": False,
            },
        }
    )


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="winnex-men-nano serve")
    ap.add_argument("--host", default=os.environ.get("WINNEX_BIND", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("WINNEX_PORT", "8084")))
    ap.add_argument("--model", default=os.environ.get("WINNEX_NANO_MODEL", ""))
    a = ap.parse_args(argv)

    if a.model:
        os.environ["WINNEX_NANO_MODEL"] = a.model

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    log.info("escutando em %s:%s | bases=%s", a.host, a.port, list(BASES))
    uvicorn.run(app, host=a.host, port=a.port, log_level="info", access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
