#!/usr/bin/env python3
"""test_endpoints_lentos.py — as 4 rotas que sobem o motor.

POR QUE ESTA SUÍTE É SEPARADA
=============================
`/demo/ask`, `/ask`, `/ask_sync` e `/v1/chat/completions` custam 10-180 s cada.
Testá-las junto com os outros 25 endpoints faria a suíte inteira demorar
minutos, e uma suíte que demora é desligada.

O QUE SE TESTA SEM ESPERAR O MOTOR
==================================
A maior parte do contrato NÃO depende de o modelo responder:

  • autenticação (401 sem credencial)
  • validação de entrada (pergunta vazia, pergunta gigante)
  • contrato de evento (o primeiro `pedido` chega, com id válido)
  • cancelamento (fechar a conexão não deixa motor órfão)
  • entrega em background (o resultado chega pelo polling)

Só a ÚLTIMA pergunta sobe o motor de verdade, e com pergunta trivial e teto de
turnos baixo — porque um teste que nunca exercita o caminho real não prova
nada.

Uso:
    python3 test_endpoints_lentos.py [--base URL] [--com-motor]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import httpx

BASE = "http://10.100.0.1:8084"
res: list[dict] = []


def anotar(nome: str, ok: bool, detalhe: str = "") -> None:
    res.append({"nome": nome, "ok": ok, "detalhe": detalhe})


ID_VALIDO = re.compile(r"^[0-9a-f]{24}$")


async def testar_demo_ask(email: str, senha: str, com_motor: bool) -> None:
    """A rota da página: contrato de evento e entrega em background."""
    async with httpx.AsyncClient(timeout=200) as c:
        await c.post(BASE + "/demo/login", json={"email": email, "senha": senha})

        # 1. SEM CREDENCIAL
        async with httpx.AsyncClient(timeout=20) as anon:
            r = await anon.post(BASE + "/demo/ask", json={"q": "oi"})
            anotar("/demo/ask · sem credencial", r.status_code == 401, str(r.status_code))

        # 2. PERGUNTA VAZIA
        r = await c.post(BASE + "/demo/ask", json={"q": "   "})
        anotar("/demo/ask · pergunta vazia", 400 <= r.status_code < 500,
               str(r.status_code))

        # 3. CORPO QUE NÃO É JSON NEM MULTIPART
        r = await c.post(BASE + "/demo/ask", content=b"lixo",
                         headers={"content-type": "application/json"})
        anotar("/demo/ask · corpo inválido", 400 <= r.status_code < 500,
               str(r.status_code))

        if not com_motor:
            anotar("/demo/ask · com motor", True, "pulado (use --com-motor)")
            return

        # 4. O CONTRATO DO EVENTO `pedido`
        pedido_id = None
        t0 = time.monotonic()
        async with c.stream("POST", BASE + "/demo/ask",
                            # ── A PERGUNTA DO TESTE NÃO PODE SER "responda ok" ──
                            #
                            # MEDIDO 2026-11-27: a asserção "resposta tem
                            # conteudo (>=40 chars)" falhava com 2 chars — e
                            # o modelo estava CERTO. A pergunta era
                            # "responda apenas: ok", e ele respondeu "ok".
                            #
                            # Um teste que pede uma resposta de duas letras e
                            # depois exige quarenta mede a si mesmo. A
                            # pergunta tem de ser do tamanho da asserção:
                            # uma que exija do sistema uma resposta de
                            # verdade, para que "2 caracteres" signifique
                            # falha de verdade.
                            json={"q": "explique em duas frases o que e' um "
                                       "indice vetorial", "conversa": "v1",
                                  "max_turns": "2"}) as r:
            anotar("/demo/ask · stream abre", r.status_code == 200, str(r.status_code))
            async for linha in r.aiter_lines():
                if not linha.startswith("data:"):
                    continue
                try:
                    ev = json.loads(linha[5:])
                except json.JSONDecodeError:
                    anotar("/demo/ask · evento é JSON", False, linha[:60])
                    break
                if ev.get("type") == "pedido":
                    pedido_id = ev.get("id")
                    anotar("/demo/ask · primeiro evento é `pedido`", True,
                           f"id={pedido_id}")
                    anotar("/demo/ask · id tem 24 hex",
                           bool(pedido_id and ID_VALIDO.match(pedido_id)),
                           str(pedido_id))
                    break
                if time.monotonic() - t0 > 60:
                    break
        anotar("/demo/ask · evento `pedido` chegou", pedido_id is not None,
               "nenhum evento em 60 s" if not pedido_id else "ok")

        # 5. O POLLING ENTREGA
        if pedido_id:
            await c.aclose()
            async with httpx.AsyncClient(timeout=60) as c2:
                await c2.post(BASE + "/demo/login",
                              json={"email": email, "senha": senha})
                d = None
                for _ in range(50):
                    await asyncio.sleep(3)
                    try:
                        rr = await c2.get(BASE + "/demo/ask",
                                          params={"id": pedido_id})
                    except Exception:               # noqa: BLE001
                        continue
                    if rr.status_code != 200:
                        continue
                    d = rr.json()
                    if d.get("estado") == "pronto":
                        break
                if d:
                    anotar("/demo/ask · polling devolve o pedido", True,
                           f"estado={d.get('estado')}")
                    anotar("/demo/ask · campo `texto` existe",
                           "texto" in d, str(list(d.keys())[:6]))
                    # ── "NÃO VAZIA" NÃO É "RESPONDEU" ────────────────
                    #
                    # MEDIDO 2026-11-27: esta asserção aceitava 2 caracteres.
                    # O turno respondia "OK." e passava — enquanto 186 de 677
                    # turnos reais saíam com ZERO caractere, e o produto
                    # falhava do lado do visitante sem que nada acusasse.
                    #
                    # O piso é 40: uma resposta que o visitante usa tem ao
                    # menos duas frases. Não é um número escolhido — é o menor
                    # valor que rejeita o "OK." que a asserção anterior
                    # aprovava, e está dito aqui para poder ser contestado.
                    texto_resposta = (d.get("texto") or "").strip()
                    anotar("/demo/ask · resposta tem conteudo (>=40 chars)",
                           len(texto_resposta) >= 40,
                           f"{len(texto_resposta)} chars: {texto_resposta[:50]!r}")
                else:
                    anotar("/demo/ask · polling devolve o pedido", False,
                           "nunca respondeu 200")

                # 6. ID INVÁLIDO É RECUSADO — o id vira chave de dicionário
                for ruim in ["abc", "../etc", "0" * 23, "Z" * 24]:
                    rr = await c2.get(BASE + "/demo/ask", params={"id": ruim})
                    anotar(f"/demo/ask · id inválido {ruim[:8]!r}",
                           rr.status_code == 400, str(rr.status_code))


async def testar_ask(token: str, com_motor: bool) -> None:
    """/ask exige o token do gateway (header Authorization)."""
    async with httpx.AsyncClient(timeout=200) as c:
        r = await c.post(BASE + "/ask", json={"q": "oi"})
        anotar("/ask · sem token", r.status_code in (401, 403), str(r.status_code))

        r = await c.post(BASE + "/ask", json={"q": "oi"},
                         headers={"Authorization": "Bearer token-invalido"})
        anotar("/ask · token inválido", r.status_code in (401, 403),
               str(r.status_code))

        if token:
            async with c.stream("POST", BASE + "/ask",
                                json={"q": "responda apenas: ok", "max_turns": 1},
                                headers={"Authorization": f"Bearer {token}"}) as r:
                anotar("/ask · com token", r.status_code == 200, str(r.status_code))
        else:
            anotar("/ask · com token", True,
                   "pulado: WINNEX_GATEWAY_TOKEN não legível por esta suíte")


async def testar_ask_sync(token: str) -> None:
    async with httpx.AsyncClient(timeout=200) as c:
        r = await c.post(BASE + "/ask_sync", json={"q": "oi"})
        anotar("/ask_sync · sem token", r.status_code in (401, 403),
               str(r.status_code))


async def testar_v1(token: str) -> None:
    """/v1/chat/completions — o formato OpenAI, o que um cliente de API usaria."""
    async with httpx.AsyncClient(timeout=200) as c:
        r = await c.post(BASE + "/v1/chat/completions",
                         json={"model": "x", "messages": [{"role": "user",
                                                          "content": "oi"}]})
        anotar("/v1/chat/completions · sem token",
               r.status_code in (401, 403), str(r.status_code))
        r = await c.get(BASE + "/v1/models")
        anotar("/v1/models · responde", r.status_code in (200, 401, 403),
               str(r.status_code))

        if not token:
            anotar("/v1/models · formato OpenAI", True, "pulado sem token")
            anotar("/v1/chat/completions · com token", True, "pulado sem token")
            return

        h = {"Authorization": f"Bearer {token}"}
        r = await c.get(BASE + "/v1/models", headers=h)
        d = {}
        try:
            d = r.json()
        except Exception:                               # noqa: BLE001
            pass
        anotar("/v1/models · formato OpenAI",
               r.status_code == 200 and isinstance(d, dict) and "data" in d,
               str(r.status_code))

        # O CAMINHO FELIZ DO FORMATO QUE UM CLIENTE DE API USA.
        #
        # Estava declarado como lacuna: só o 401 sem token era testado. Se este
        # caminho quebrasse, nenhum teste acusaria — e é a rota que integra com
        # qualquer ferramenta que fale OpenAI.
        r = await c.post(BASE + "/v1/chat/completions", headers=h,
                         json={"model": "winnex-chat", "max_tokens": 20,
                               "messages": [{"role": "user",
                                             "content": "responda apenas: ok"}]})
        corpo = {}
        try:
            corpo = r.json()
        except Exception:                               # noqa: BLE001
            pass
        tem_forma = ("choices" in corpo and "usage" in corpo
                     and isinstance(corpo.get("choices"), list)
                     and corpo["choices"]
                     and "message" in (corpo["choices"][0] or {}))
        anotar("/v1/chat/completions · com token e formato OpenAI",
               r.status_code == 200 and tem_forma, str(r.status_code))
        if r.status_code == 200:
            texto = ((corpo.get("choices") or [{}])[0].get("message") or {}).get("content", "")
            anotar("/v1/chat/completions · resposta não vazia",
                   bool((texto or "").strip()), f"{len(texto or '')} chars")


async def main() -> int:
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--com-motor", action="store_true",
                    help="executa também as perguntas que sobem o motor")
    ap.add_argument("--token", default="", help="token do gateway para /ask")
    args = ap.parse_args()
    BASE = args.base.rstrip("/")

    # ── O MÓDULO MORA NA ÁRVORE, NÃO AO LADO DO TESTE (2026-11-27) ──────
    #
    # MEDIDO: `import winnex_demo_auth` levantava ModuleNotFoundError, e o
    # arquivo inteiro — o único que exercita `/demo/ask` COM MOTOR — morria
    # antes do primeiro teste. A suíte reportava verde porque o runner não
    # o inclui (ele exige `--com-motor`), e ninguém rodava à mão.
    #
    # O `sys.path` apontava para `testes/gateway/`, onde o módulo não está:
    # ele é `gateway/winnex_demo_auth.py`. Um teste que não roda é pior que
    # um teste ausente — o ausente aparece como "SEM SUITE", o quebrado
    # aparece como verde.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gateway"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import winnex_demo_auth as auth

    email = f"lento-{int(time.time())}@exemplo.invalid"
    senha = "Teste%Lento123456"
    auth.criar_conta(email, senha)

    await testar_demo_ask(email, senha, args.com_motor)
    await testar_ask(args.token, args.com_motor)
    await testar_ask_sync(args.token)
    await testar_v1(args.token)

    falhas = [x for x in res if not x["ok"]]
    print(f"\n{'=' * 66}")
    for x in res:
        print(f"  {'ok ' if x['ok'] else 'FALHA'} {x['nome']:<44} {x['detalhe']}")
    print(f"{'=' * 66}")
    print(f"{len(res) - len(falhas)}/{len(res)} passaram")
    if falhas:
        print("\nFALHAS:")
        for x in falhas:
            print(f"  {x['nome']}: {x['detalhe']}")
    return 0 if not falhas else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
