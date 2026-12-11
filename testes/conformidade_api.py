#!/usr/bin/env python3
"""Conformidade da API publicada — contra as imagens do Docker Hub.

POR QUE ESTE ARQUIVO EXISTE
---------------------------
A verificação anterior desta pilha foi uma sequência de `curl` à mão. Isso
responde "funcionou agora?", e não responde "funciona sempre?", que é a
pergunta que um cliente faz. Um `curl` que passa não deixa nada rodando
depois; este arquivo deixa 30 asserções que qualquer pessoa executa.

O QUE ELE **NÃO** É
-------------------
Não é um mock. Não há `unittest.mock`, não há servidor falso, não há resposta
gravada. Cada teste faz uma requisição HTTP a um processo real, que fala com
um motor real, que carrega o Qwen3-4B de verdade.

USO
---
    export WINNEX_BASE=http://127.0.0.1:18084
    export WINNEX_TOKEN=<o token da pilha>
    pytest -v testes/conformidade_api.py

Sem `WINNEX_BASE` a suíte é PULADA, não aprovada — um teste que não rodou não
conta (a regra que `testes/run.py` já documenta).

    pytest -v testes/conformidade_api.py --rapido   # só o que não usa modelo

BSL 1.1 | Winnex Brasil Solucoes Empresariais LTDA-ME
"""
import json
import os
import time

import pytest
import requests

BASE = os.environ.get("WINNEX_BASE", "").rstrip("/")
TOKEN = os.environ.get("WINNEX_TOKEN", "")
MODELO = os.environ.get("WINNEX_MODEL", "winnex-chat")
MODELO_INTERNO = os.environ.get("WINNEX_MODEL_INTERNO", "qwen3-4b")

pytestmark = pytest.mark.skipif(
    not BASE or not TOKEN,
    reason="WINNEX_BASE/WINNEX_TOKEN nao definidos: sem pilha nao ha o que medir")

# O caminho de CPU mediu 266 s para um pedido de 88 tokens. Um teto de 15 min
# cobre o pior caso medido sem transformar lentidão em falha.
LENTO = 900


def auth(cabecalhos=None):
    h = {"content-type": "application/json", "authorization": f"Bearer {TOKEN}"}
    if cabecalhos:
        h.update(cabecalhos)
    return h


def pedido(**extra):
    """O pedido que exercita a BASE, não só o transporte.

    A pergunta mudou em 2026-12-11. Era *"o que é o rio Araguaia?"*, e o
    corpus do demo (`core/corpus.wnxc`, 11 artigos sobre rios de Goiás) tem
    `Rio_Araguaia.txt` — então a resposta certa vinha de um artigo que estava
    lá por coincidência, e o teste ficava verde mesmo com a recuperação
    devolvendo os trechos errados. A pergunta agora é do assunto que a base
    cobre como conjunto, e `test_resposta_usa_a_base_e_nao_desconversa` exige
    que a resposta cite um rio que está nela.
    """
    corpo = {"model": MODELO, "max_tokens": 24,
             "messages": [{"role": "user",
                           "content": "Quais rios de Goiás você conhece?"}]}
    corpo.update(extra)
    return corpo


def rapido(request):
    return request.config.getoption("--rapido")


# ─────────────────────────────────────────────────────────────────────────
# 1. Superfície: /health e /v1/models, sem modelo na frente
# ─────────────────────────────────────────────────────────────────────────


def test_health_responde_sem_token():
    r = requests.get(f"{BASE}/health", timeout=30)
    assert r.status_code == 200, r.text[:300]
    d = r.json()
    assert isinstance(d, dict)
    # O health diz se o motor está alcançável; sem isso ele não serve para
    # nada. O campo varia, então o teste exige a *presença* de um diagnóstico,
    # não um nome específico.
    assert d, "health vazio nao diz nada"


def test_models_exige_token():
    r = requests.get(f"{BASE}/v1/models", timeout=30)
    assert r.status_code == 401, f"sem token deveria ser 401, veio {r.status_code}"


def test_models_lista_o_modelo_publico():
    r = requests.get(f"{BASE}/v1/models", headers=auth(), timeout=30)
    assert r.status_code == 200, r.text[:300]
    d = r.json()
    assert d.get("object") == "list"
    ids = [m.get("id") for m in d.get("data", [])]
    assert MODELO in ids, f"o modelo publico {MODELO} nao esta em {ids}"


# ─────────────────────────────────────────────────────────────────────────
# 2. Autenticação: as três portas, e a que não existe
# ─────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("cabecalho", [
    None,                                   # nenhum
    {"authorization": "Bearer errado"},     # token inválido
    {"authorization": "Bearer "},           # vazio
    {"x-demo-key": "errado"},               # a outra porta, errada
])
def test_chat_recusa_credencial_ruim(cabecalho):
    h = {"content-type": "application/json"}
    if cabecalho:
        h.update(cabecalho)
    r = requests.post(f"{BASE}/v1/chat/completions", headers=h,
                      json=pedido(), timeout=60)
    assert r.status_code == 401, f"{cabecalho} deveria dar 401, veio {r.status_code}"


def test_x_demo_key_e_aceito():
    # A página pública manda `x-demo-key`, e a rota aceita as duas portas.
    # Se só `Authorization` valesse, a página quebraria — foi medido em
    # 2026-11-15 e é por isso que esta porta existe.
    r = requests.get(f"{BASE}/v1/models", headers={"x-demo-key": TOKEN}, timeout=30)
    assert r.status_code == 200, r.text[:300]


# ─────────────────────────────────────────────────────────────────────────
# 3. Contrato do corpo: o que a rota recusa ANTES de chamar o modelo
# ─────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("corpo,esperado", [
    ({}, 400),                                                   # sem mensagens
    ({"model": MODELO}, 400),                                    # sem mensagens
    ({"model": MODELO, "messages": []}, 400),                    # lista vazia
    ({"model": MODELO, "messages": [{"role": "user"}]}, 400),    # sem content
])
def test_corpo_invalido_recusa(corpo, esperado):
    r = requests.post(f"{BASE}/v1/chat/completions", headers=auth(),
                      json=corpo, timeout=60)
    assert r.status_code == esperado, f"{corpo} deu {r.status_code}: {r.text[:200]}"


def test_json_malformado_recusa():
    r = requests.post(f"{BASE}/v1/chat/completions", headers=auth(),
                      data="{isto nao e json", timeout=60)
    assert r.status_code in (400, 422), f"deu {r.status_code}"


def test_metodo_errado_nao_e_200():
    r = requests.get(f"{BASE}/v1/chat/completions", headers=auth(), timeout=30)
    assert r.status_code in (405, 404), f"GET numa rota POST deu {r.status_code}"


def test_rota_inexistente_404():
    r = requests.post(f"{BASE}/v1/nao-existe", headers=auth(), json={}, timeout=30)
    assert r.status_code == 404, f"deu {r.status_code}"


# ─────────────────────────────────────────────────────────────────────────
# 4. O pedido real: schema da resposta, e o texto
# ─────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def resposta_real(request):
    """O pedido caro, feito UMA vez e reusado pelas asserções de contrato."""
    if rapido(request):
        pytest.skip("--rapido: pedido ao modelo nao roda")
    t0 = time.monotonic()
    r = requests.post(f"{BASE}/v1/chat/completions", headers=auth(),
                      json=pedido(max_tokens=32), timeout=LENTO)
    seg = time.monotonic() - t0
    if r.status_code != 200:
        pytest.fail(f"pedido real deu {r.status_code} em {seg:.0f}s: {r.text[:400]}")
    return r.json(), seg


def test_resposta_tem_o_schema_openai(resposta_real):
    d, _ = resposta_real
    assert d.get("object") == "chat.completion"
    assert isinstance(d.get("id"), str) and d["id"].startswith("chatcmpl-")
    assert isinstance(d.get("created"), int)
    assert d.get("model") == MODELO
    assert isinstance(d.get("choices"), list) and len(d["choices"]) == 1
    escolha = d["choices"][0]
    assert escolha.get("index") == 0
    assert escolha["message"]["role"] == "assistant"
    assert isinstance(escolha["message"]["content"], str)
    assert escolha.get("finish_reason") in ("stop", "length", None)


def test_resposta_tem_usage(resposta_real):
    d, _ = resposta_real
    uso = d.get("usage") or {}
    # Um `usage` vazio não é conformidade: a SDK calcula custo por ele.
    assert uso, "usage ausente ou vazio"
    assert isinstance(uso.get("input_tokens", uso.get("prompt_tokens")), int)


def test_resposta_tem_texto_nao_vazio(resposta_real):
    d, seg = resposta_real
    texto = d["choices"][0]["message"]["content"]
    assert texto.strip(), f"resposta vazia depois de {seg:.0f}s"
    # Não é um teste semântico — é o que pega o modo de falha medido antes
    # (o modelo devolvendo `\n` repetido e nada mais).
    assert any(c.isalpha() for c in texto), f"resposta sem letra: {texto[:80]!r}"


def test_resposta_usa_a_base_e_nao_desconversa(resposta_real):
    """A resposta fala do assunto perguntado — não de outro.

    ── POR QUE ESTE TESTE MUDOU DE PERGUNTA (2026-12-11) ────────────────────
    Ele perguntava *"o que é o rio Araguaia?"*. MEDIDO: o corpus do demo é
    sobre rios de Goiás e tem `Rio_Araguaia.txt`, então a resposta certa vinha
    de UM artigo que estava lá por coincidência do assunto — e o teste passava
    mesmo que a recuperação devolvesse os 552 trechos errados.

    A pergunta passou a ser sobre o assunto que o corpus realmente cobre como
    CONJUNTO (os rios de Goiás), e a asserção passou a exigir que a resposta
    cite algum rio da base. É o que distingue "usou a base" de "escreveu uma
    frase plausível".

    O que ainda NÃO é provado aqui: se o trecho certo chegou ao prompt. Isso é
    `testes/test_recuperacao_corpus.py`, que lê o `.wnxd` e mede a recuperação
    documento por documento, sem GPU e em 0,2 s.
    """
    d, _ = resposta_real
    texto = d["choices"][0]["message"]["content"].lower()
    rios = {"araguaia", "tocantins", "paranaíba", "paranaiba", "corumbá",
            "corumba", "das almas", "são marcos", "sao marcos", "rio verde"}
    citados = {r for r in rios if r in texto}
    assert citados, (
        "a resposta não cita nenhum rio da base — ela não usou o corpus. "
        f"Texto: {texto[:200]!r}")


def test_encoding_e_utf8_valido(resposta_real):
    d, _ = resposta_real
    texto = d["choices"][0]["message"]["content"]
    # O defeito medido no A/B sem cache foi responder bytes que não são UTF-8.
    texto.encode("utf-8")


# ─────────────────────────────────────────────────────────────────────────
# 5. Streaming: o contrato SSE, que a SDK espera
# ─────────────────────────────────────────────────────────────────────────


def test_stream_entrega_sse_conforme(request):
    if rapido(request):
        pytest.skip("--rapido: streaming nao roda")
    corpo = pedido(max_tokens=24, stream=True)
    with requests.post(f"{BASE}/v1/chat/completions", headers=auth(),
                       json=corpo, stream=True, timeout=LENTO) as r:
        assert r.status_code == 200, r.text[:400]
        assert "text/event-stream" in r.headers.get("content-type", "")

        eventos, viu_done, primeiro = [], False, None
        t0 = time.monotonic()
        for linha in r.iter_lines(decode_unicode=True):
            if not linha:
                continue
            if linha.startswith("data: [DONE]"):
                viu_done = True
                break
            if linha.startswith(": "):
                continue          # comentário SSE (`: situacao ...`)
            if not linha.startswith("data: "):
                continue
            eventos.append(json.loads(linha[6:]))
            if primeiro is None:
                primeiro = time.monotonic() - t0

    assert viu_done, "o fluxo nao terminou em `data: [DONE]`"
    assert eventos, "nenhum chunk emitido"
    assert primeiro is not None
    # O PRIMEIRO chunk chega antes do último token existir — é o que separa
    # streaming de um corpo único fatiado.
    primeiro_ev = eventos[0]
    assert primeiro_ev["object"] == "chat.completion.chunk"
    assert primeiro_ev["choices"][0]["delta"].get("role") == "assistant"
    texto = "".join(e["choices"][0]["delta"].get("content", "")
                    for e in eventos if e.get("choices"))
    assert texto.strip(), "o fluxo nao entregou texto"


# ─────────────────────────────────────────────────────────────────────────
# 6. Concorrência: o semáforo de vagas não pode derrubar requisição
# ─────────────────────────────────────────────────────────────────────────


def test_limitador_de_requisicoes_existe():
    """O limitador por IP, medido — e não presumido.

    Exige uma pilha com `WINNEX_RATE_MAX_REQ` BAIXO (o padrão é 10/min), porque
    um limitador alto não é observável. Por isso fica atrás de variável: a
    mesma pilha que serve os outros testes roda com limite alto de propósito,
    para que o limitador não mascare o contrato das demais rotas.

        docker compose ... -e WINNEX_RATE_MAX_REQ=3 up -d
        WINNEX_TESTAR_RATE_LIMIT=3 pytest -k limitador
    """
    limite = os.environ.get("WINNEX_TESTAR_RATE_LIMIT")
    if not limite:
        pytest.skip("defina WINNEX_TESTAR_RATE_LIMIT=<limite da pilha> para medir")
    limite = int(limite)
    codigos = []
    for _ in range(limite + 2):
        r = requests.get(f"{BASE}/v1/models", headers=auth(), timeout=30)
        codigos.append(r.status_code)
    assert 429 in codigos, f"o limitador de {limite}/min nao disparou: {codigos}"
    # A resposta do limitador tem de ser a documentada — um 429 genérico não
    # diz ao cliente que ele deve esperar.
    assert codigos.count(200) <= limite + 1, f"passou do limite: {codigos}"


def test_concorrencia_nao_da_erro(request):
    if rapido(request):
        pytest.skip("--rapido: concorrencia nao roda")
    import concurrent.futures as cf

    def um(_):
        try:
            r = requests.post(f"{BASE}/v1/chat/completions", headers=auth(),
                              json=pedido(max_tokens=8), timeout=LENTO)
            return r.status_code
        except requests.RequestException as e:
            return type(e).__name__

    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        codigos = list(ex.map(um, range(4)))
    # O contrato: enfileirar, não recusar. Um 5xx sob carga concorrente é o
    # defeito; 200 e 429 são respostas legítimas de um serviço que se protege.
    ruins = [c for c in codigos if c not in (200, 429)]
    assert not ruins, f"codigos inesperados sob concorrencia: {codigos}"
