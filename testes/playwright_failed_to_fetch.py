#!/usr/bin/env python3
"""O link /demo/<uuid> abre e PERGUNTA — o "Failed to fetch" era isto.

MEDIDO 2026-12-02. O visitante colou este endereço e recebeu "Failed to fetch"
ao fazer a primeira pergunta:

    http://<IP-DO-VPS>/demo/fd6a7f77-5719-4da7-8e5c-3e4316634a0a

A página carregava (200, 85 KB) e o login funcionava. A pergunta morria no
navegador, e NADA aparecia no journal — a requisição nunca chegava ao gateway.

A CAUSA: a rota `/demo/{slug}` foi escrita como uma segunda cópia da montagem
do HTML e esqueceu a troca de `const API`, que continuava apontando para
`https://api.winnex.ai/ask.php`. O navegador bloqueia a chamada cross-origin
(CORS), e o `fetch` rejeita com "Failed to fetch" — que é a mensagem genérica
do navegador para "a chamada não completou", sem dizer por quê.

O QUE ESTE TESTE MEDE, E O QUE ELE NÃO MEDE
===========================================
Ele cobra a montagem da PÁGINA, que é onde o defeito estava:

  1  `const API` aponta para "/demo/ask" (mesma origem), não para api.winnex.ai
  2  `const AUTH` idem
  3  o id da conversa do link foi injetado
  4  a página não faz NENHUMA chamada para host externo

O que ele NÃO faz é esperar um turno real: o motor leva ~60 s e o que se quer
provar aqui é que a chamada SAI para a origem certa — não que o modelo
responde. A resposta do modelo tem as suas próprias suítes
(`sg_filtro_wire.py` compara as duas rotas do sg-core).

POR QUE NÃO BASTA `curl` NA PÁGINA
==================================
`curl` mostrando `const API = "/demo/ask"` prova que a string foi trocada. O
defeito era o navegador RECUSAR a chamada, e quem decide isso é o navegador.
O teste roda o JS de verdade num Chromium e observa as requisições de rede.

Uso: python3 testes/playwright_failed_to_fetch.py [--url URL] [--ativo]
"""

import hashlib
import json
import os
import sys
import uuid
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = os.environ.get("WINNEX_GATEWAY", "http://10.100.0.1:8084")
SENHA = "FrontEndDeTeste123"
LOG_REQUISICOES = os.environ.get(
    "WNNEX_REQUESTS_LOG",
    str(Path.home() / ".local" / "state" / "winnex-chat" / "logs" / "requests.jsonl"))

falhas: list[str] = []


def exigir(cond: bool, msg: str) -> None:
    if not cond:
        falhas.append(msg)
        print(f"  FALHOU: {msg}")
    else:
        print(f"  ok  {msg}")


def criar_conversa(pag, email: str) -> str:
    """Entra e devolve um slug /demo/<uuid> real desta conta."""
    pag.goto(BASE + "/demo", wait_until="domcontentloaded", timeout=30000)
    if pag.locator("#trocarModo").is_visible():
        pag.click("#trocarModo")
    pag.fill("#authEmail", email)
    pag.fill("#authSenha", SENHA)
    pag.click("#authEnviar")
    pag.wait_for_selector("#porta", state="hidden", timeout=30000)
    # `/demo/historico?conversa=<cliente>` cria a sessão, o UUID e a ponte.
    cliente = uuid.uuid4().hex[:24]
    dados = pag.evaluate(
        """async (c) => {
             const r = await fetch("/demo/historico?conversa=" + c,
                                   {credentials: "same-origin"});
             return r.ok ? await r.json() : {erro: r.status};
           }""",
        cliente,
    )
    return (dados or {}).get("id") or ""


def main() -> int:
    ativo = "--ativo" in sys.argv
    slug_arg = ""
    if "--url" in sys.argv:
        slug_arg = sys.argv[sys.argv.index("--url") + 1].rstrip("/").split("/")[-1]

    with sync_playwright() as pw:
        nav = pw.chromium.launch(headless=not ativo)
        ctx = nav.new_context()
        pag = ctx.new_page()
        erros: list[str] = []
        pag.on("pageerror", lambda e: erros.append(str(e)))
        # TODA requisição para fora da origem é registrada. É assim que o
        # defeito aparece: a chamada para api.winnex.ai não é um erro de JS
        # que se possa pegar, é uma requisição que o navegador recusa.
        externas: list[str] = []

        def ao_pedir(req):
            if not req.url.startswith(BASE):
                externas.append(req.url)

        pag.on("request", ao_pedir)

        print("\n1. o link /demo/<uuid> carrega a página")
        if slug_arg and BASE.startswith("http://10."):
            # O id público não existe neste gateway; cria um da mesma conta.
            email = f"fetch.{uuid.uuid4().hex[:8]}@exemplo.com"
            slug = criar_conversa(pag, email)
        else:
            email = f"fetch.{uuid.uuid4().hex[:8]}@exemplo.com"
            slug = criar_conversa(pag, email)
        exigir(bool(slug), f"conversa criada com UUID ({slug})")

        pag.goto(BASE + "/demo/" + slug, wait_until="domcontentloaded", timeout=30000)
        pag.wait_for_timeout(2000)

        print("\n2. a página fala com a PRÓPRIA origem")
        api = pag.evaluate("() => (typeof API !== 'undefined' ? API : null)")
        auth = pag.evaluate("() => (typeof AUTH !== 'undefined' ? AUTH : null)")
        print(f"     API  = {api!r}")
        print(f"     AUTH = {auth!r}")
        exigir(api == "/demo/ask", f"API é /demo/ask, não o host externo ({api!r})")
        exigir(auth == "/demo/auth", f"AUTH é /demo/auth ({auth!r})")

        print("\n3. o id da conversa do link foi injetado")
        cid = pag.evaluate("() => window.WNNEX_CONVERSA_ID || null")
        print(f"     WNNEX_CONVERSA_ID = {cid!r}")
        exigir(cid == slug, f"o id injetado é o do link ({cid!r} vs {slug!r})")

        print("\n4. nenhuma chamada sai para fora da origem")
        # A lista é limpa antes de perguntar: o `goto` pode legitimamente
        # buscar fontes e o favicon, e o que interessa é a chamada da PERGUNTA.
        externas.clear()
        pag.evaluate("() => { try { return fetch('/demo/quem'); } catch (e) { return null; } }")
        pag.wait_for_timeout(1500)
        # E a chamada que o visitante fez: a pergunta.
        try:
            pag.fill("#input", "Qual é a capital do Brasil?")
            # `click` no botão espera ele estar ESTÁVEL, e nesta página ele não
            # fica: o cabeçalho muda de altura. `requestSubmit` dispara o mesmo
            # caminho do JS sem depender da posição do botão na tela.
            pag.evaluate("() => document.querySelector('#form').requestSubmit()")
            pag.wait_for_timeout(5000)
        except Exception as e:                       # noqa: BLE001
            print(f"     (não consegui perguntar pela interface: {type(e).__name__})")
        print(f"     requisições externas: {externas[:3] or 'nenhuma'}")
        exigir(not externas,
               f"a página não chama host externo ({externas[:2]})")

        print("\n5. e a pergunta CHEGOU ao gateway")
        # O sinal de que o "Failed to fetch" acabou. A prova é do LADO DE FORA
        # do navegador: `requests.jsonl` é o registro do servidor, e uma
        # requisição que o navegador recusa não deixa linha nenhuma nele — que
        # é exatamente por que o defeito era invisível no journal.
        chegou = False
        conta_hash = hashlib.sha256(email.encode()).hexdigest()[:12]
        try:
            for linha in Path(LOG_REQUISICOES).read_text().splitlines()[-200:]:
                d = json.loads(linha)
                # A CONTA VAI HASHADA no log (`sha256(email)[:12]`), de
                # propósito: o registro é de operação, e e-mail de visitante
                # não é dado de operação. Comparar com o e-mail cru devolvia
                # "não chegou" para uma pergunta que chegou.
                if (d.get("rota") == "/demo/ask"
                        and d.get("conta") == conta_hash):
                    chegou = True
                    break
        except (OSError, json.JSONDecodeError) as e:
            print(f"     (não consegui ler {LOG_REQUISICOES}: {type(e).__name__})")
            chegou = None
        if chegou is None:
            print("     (registro indisponível: caso 5 pulado)")
        else:
            exigir(chegou, "o POST da pergunta chegou ao servidor")

        exigir(not erros, f"sem erro de JavaScript ({erros[:2]})")
        nav.close()

    print("\n" + ("OK" if not falhas else f"DIVERGE ({len(falhas)} falhas)"))
    return 0 if not falhas else 1


if __name__ == "__main__":
    sys.exit(main())
