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
import urllib.error
import urllib.request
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

# ── A GERAÇÃO PASSA A SER DO sg-core, PELO MESMO CAMINHO DO EMBEDDING ────
#
# MEDIDO 2026-12-09, na mesma pergunta ("Em duas frases, o que é a clorofila?"):
#
#     men-nano, geração local    538,88 s   (gen=538.88s busca=0.306s)
#     sg-core, /v1/chat/...        2,10 s   (57 tokens = 0,04 s/token)
#
# 256× de diferença, e a causa NÃO é o motor do men-nano estar errado: é ele
# estar rodando em CPU. O `enable_gpu()` recusa quando o modelo não cabe, e
# não cabe de fato — o `sg-core` de produção segura 10,7 GB dos 15,5 GB da
# placa, sobram 4,5 GB, e o Qwen3-4B em bf16 precisa 6,8 GB. A recusa está
# certa; o arranjo é que estava errado.
#
# Dois processos com o MESMO modelo na mesma placa: um na GPU, o outro na CPU
# por falta dos 2,3 GB que o primeiro segura. Manter o segundo é pagar duas
# vezes pelo mesmo peso.
#
# O caminho já existia no repositório e só não era usado para isto: o
# embedding vai ao `sg-core` por HTTP desde o §85 (`WNNEX_MEN_EMBED_URL`), com
# a mesma justificativa — uma segunda cópia do mesmo modelo no processo não
# paga o que custa. A geração agora usa a mesma regra.
#
# O QUE ISSO NÃO MUDA, e é o que importa:
#   · a busca continua aqui, com o Store e a prova de cada base;
#   · a política SEM FALLBACK continua aqui — sem trecho, ele nem chama o
#     modelo, e responde a frase de "não sei";
#   · é o MESMO modelo e o MESMO checkpoint (`qwen3-4b-instruct-2507`), então
#     não há resposta de outra origem sendo apresentada como desta;
#   · sg-core fora do ar = 503 com o motivo. Não existe caminho em que o
#     men-nano invente uma resposta para não falhar.
#
# `WNNEX_MEN_GEN=local` volta ao motor do próprio processo (útil para medir o
# motor isolado); `WNNEX_MEN_GEN_URL` aponta o sg-core, e o padrão é o desta
# máquina, igual ao do embedding.
os.environ.setdefault("WNNEX_MEN_GEN_URL", "http://10.100.0.1:30001")
GEN_MODO = os.getenv("WNNEX_MEN_GEN", "sg-core").strip().lower()
GEN_URL = os.environ["WNNEX_MEN_GEN_URL"].rstrip("/")
GEN_MODELO = os.getenv("WINNEX_MODEL_ID", "qwen3-4b-instruct-2507")
# O prazo do caminho remoto. O modo local levava 539 s e não tinha prazo
# nenhum — uma geração travada prendia a requisição do visitante para sempre.
# 300 s é folga sobre os ~2 s medidos, e curto o bastante para o túnel não
# deixar o visitante esperando por uma resposta que não vem.
GEN_TIMEOUT_S = int(os.getenv("WNNEX_MEN_GEN_TIMEOUT", "300"))

# O teto de tokens era um literal `220` repetido no `_generate()`. Com dois
# caminhos de geração ele passaria a existir em dois lugares, e um deles
# ficaria para trás — o defeito clássico de constante duplicada.
MAX_TOKENS = int(os.getenv("WINNEX_MEN_MAX_TOKENS", "220"))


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


def _gerar_no_sg_core(pergunta: str, trechos: list[dict],
                      max_tokens: int) -> str:
    """Pede a geração ao sg-core, que já tem o modelo NA GPU.

    O prompt NÃO vai cru: o `/v1/chat/completions` aplica o template do
    modelo, e mandar o texto já formatado o aplicaria duas vezes. O contexto
    vira a mensagem de sistema e a pergunta a do usuário — que é a mesma
    informação que `_montar_prompt()` monta à mão para o caminho local.
    """
    ctx = "\n\n".join(
        f"[{i+1}] ({t['source']}) {t['text']}" for i, t in enumerate(trechos)
    )
    corpo = json.dumps({
        "model": GEN_MODELO,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"CONTEXTO:\n{ctx}\n\nPERGUNTA: {pergunta}"},
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
    }).encode()

    # O `urlopen` com timeout é o que impede uma geração travada de segurar a
    # requisição do visitante para sempre — o modo local levava 539 s e não
    # tinha prazo nenhum.
    req = urllib.request.Request(
        GEN_URL + "/v1/chat/completions", corpo,
        {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=GEN_TIMEOUT_S) as r:
        d = json.load(r)
    return (d["choices"][0]["message"]["content"] or "").strip()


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

    t1 = time.time()
    try:
        if GEN_MODO == "local":
            # O motor do próprio processo. 539 s medidos com a placa nas mãos
            # de outro processo — existe para medir o motor isolado.
            texto = _generate(_montar_prompt(pergunta, trechos), MAX_TOKENS)
        else:
            texto = _gerar_no_sg_core(pergunta, trechos, MAX_TOKENS)
    except Exception as exc:
        # Sem resposta de reserva: se o sg-core não responder, o visitante
        # recebe 503 com o motivo, e não um texto de outra origem.
        log.error("falha na geração modo=%s ip=%s erro=%s", GEN_MODO, ip, exc)
        raise HTTPException(503, "serviço de inferência indisponível")
    lat_gen = time.time() - t1

    log.info(
        "ok ip=%s modo=%s trechos=%d busca=%.3fs gen=%.2fs",
        ip, GEN_MODO, len(trechos), lat_busca, lat_gen,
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
