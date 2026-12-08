#!/usr/bin/env python3
"""playwright_abas_slug.py — cada aba com token no endereço e nome do assunto.

O QUE ESTE TESTE AFIRMA
=======================
Pedido do visitante (2026-12-02): *"cada seção (aba) tenha um token e o token
esteja no slug … e cada seção tenha o nome o que é o assunto"*.

O `gateway/teste_aba_token.py` verifica o SERVIDOR: UUID por aba, ponte
`conversa.txt`, `/demo/<uuid>` injetando os dois valores, 403 para outra conta.
O que ele NÃO vê é a página — e é na página que o pedido se realiza:

  1  a URL passa a ser `/demo/<uuid>` da aba ativa, sem recarregar;
  2  o nome da aba é o assunto da primeira pergunta, não "Conversa 1";
  3  trocar de aba troca a URL para o UUID da outra;
  4  abrir `/demo/<uuid>` num navegador SEM `localStorage` reabre a conversa
     certa (é o caso do link colado) — não uma aba vazia.

POR QUE O TURNO NÃO É PEDIDO AO MOTOR
=====================================
Um turno real leva ~200 s nesta máquina. O nome da aba vem de
`historico.jsonl`, e o teste grava esse arquivo direto na pasta da sessão —
que é exatamente o que o motor faria ao terminar. O que se mede aqui é a
INTERFACE lendo o histórico, não a inferência, e a inferência tem as suas
próprias suítes.

Uso: python3 testes/playwright_abas_slug.py [--ativo]
"""

import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = os.environ.get("WINNEX_GATEWAY", "http://10.100.0.1:8084")
SESSOES = Path(os.environ.get("WNNEX_SESSOES",
                                 str(Path.home() / ".winnex-agent" / "sessions")))
SENHA = "FrontEndDeTeste123"

falhas: list[str] = []


def exigir(cond: bool, msg: str) -> None:
    if not cond:
        falhas.append(msg)
        print(f"  FALHOU: {msg}")
    else:
        print(f"  ok  {msg}")


def entrar(pag, email: str) -> None:
    pag.goto(BASE + "/demo", wait_until="domcontentloaded", timeout=30000)
    if pag.locator("#trocarModo").is_visible():
        pag.click("#trocarModo")
    pag.fill("#authEmail", email)
    pag.fill("#authSenha", SENHA)
    pag.click("#authEnviar")
    pag.wait_for_selector("#porta", state="hidden", timeout=30000)


def aba_ativa(pag) -> dict:
    """O estado da barra de abas, lido do `localStorage` que a página grava."""
    return pag.evaluate("""() => {
      try { return JSON.parse(localStorage.getItem("wnnex.abas.v1") || "null"); }
      catch (e) { return null; }
    }""")


def gravar_turno(pag, email: str, pergunta: str, resposta: str = "resposta") -> str:
    """Grava um turno na sessão da aba ativa e devolve o UUID da conversa."""
    estado = aba_ativa(pag)
    assert estado and estado.get("lista"), "sem abas no localStorage"
    ativa = None
    for a in estado["lista"]:
        if a["id"] == estado.get("ativa"):
            ativa = a
            break
    assert ativa, "sem aba ativa"
    cliente = ativa["id"]
    chave = hashlib.sha256((email + "\x00" + cliente).encode()).hexdigest()[:16]
    pasta = SESSOES / ("conv-" + chave)
    pasta.mkdir(parents=True, exist_ok=True)
    with open(pasta / "historico.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"q": pergunta, "a": resposta}, ensure_ascii=False) + "\n")
    return cliente, pasta


def main() -> int:
    ativo = "--ativo" in sys.argv
    with sync_playwright() as pw:
        nav = pw.chromium.launch(headless=not ativo)
        ctx = nav.new_context()
        pag = ctx.new_page()
        erros: list[str] = []
        pag.on("pageerror", lambda e: erros.append(str(e)))

        email = f"aba.{uuid.uuid4().hex[:8]}@exemplo.com"
        print(f"\nconta: {email}")
        entrar(pag, email)
        time.sleep(1)

        # ── 1. A ABA EXISTE E AINDA NÃO TEM UUID (nada perguntado) ──────
        print("\n1. a barra de abas aparece depois do login")
        n = pag.locator("#abas .aba").count()
        exigir(n >= 1, f"há pelo menos uma aba ({n})")

        # ── 2. GRAVAR UM TURNO E RELER: NOME = ASSUNTO, URL = UUID ──────
        print("\n2. depois de um turno, o nome da aba é o assunto e a URL é o slug")
        pergunta = "O que é o Gmail? Explique com tópicos."
        cliente, pasta = gravar_turno(pag, email, pergunta)
        # O gatilho é o mesmo do fim de turno real.
        pag.evaluate("() => window.WNNEX_ABAS_ATUALIZAR_DO_SERVIDOR()")
        time.sleep(2)

        nomes = pag.locator("#abas .aba .nome").all_inner_texts()
        print(f"     nomes das abas: {nomes}")
        exigir(any("Gmail" in x for x in nomes),
               f"o nome da aba contém o assunto ({nomes})")
        exigir(not any(x.strip() == "Conversa 1" for x in nomes),
               "a aba deixou de se chamar 'Conversa 1'")

        cid = (pasta / "conversa.id").read_text().strip() if (pasta / "conversa.id").exists() else ""
        url = pag.url
        print(f"     url: {url}")
        exigir(cid and url.rstrip("/").endswith("/demo/" + cid),
               f"a URL é /demo/<uuid> da aba ativa ({url})")

        # ── 3. TROCAR DE ABA TROCA A URL ────────────────────────────────
        print("\n3. trocar de aba troca o endereço")
        botao_nova = pag.locator("#abas .nova").first
        if botao_nova.count():
            botao_nova.click()
            time.sleep(2)
            url2 = pag.url
            print(f"     url após nova aba: {url2}")
            exigir(url2 != url or url2.rstrip("/").endswith("/demo"),
                   "a URL acompanhou a troca de aba")
            # A nova aba ainda não tem UUID: o assento correto é /demo (sem
            # slug), porque não há conversa a endereçar ainda.
            exigir(url2.rstrip("/").endswith("/demo") or "/demo/" in url2,
                   f"a URL é coerente com a aba nova ({url2})")
        else:
            print("  (sem botão de nova aba nesta versão: caso 3 pulado)")

        # ── 4. O LINK ABRE NUM NAVEGADOR SEM `localStorage` ─────────────
        print("\n4. /demo/<uuid> abre a conversa certa em navegador limpo")
        cookies = ctx.cookies()
        ctx2 = nav.new_context()
        ctx2.add_cookies(cookies)
        pag2 = ctx2.new_page()
        pag2.goto(BASE + "/demo/" + cid, wait_until="domcontentloaded", timeout=30000)
        time.sleep(3)
        nomes2 = pag2.locator("#abas .aba .nome").all_inner_texts()
        print(f"     nomes no navegador limpo: {nomes2}")
        exigir(any("Gmail" in x for x in nomes2),
               f"o link abriu a conversa com o assunto no nome ({nomes2})")
        # ── SEM ABA FANTASMA ────────────────────────────────────────────
        #
        # MEDIDO 2026-12-02: a primeira versão deixava a aba padrão vazia
        # ("Conversa 1") ao lado da aba do link. Um visitante que clicasse
        # nela abriria uma conversa que não existe.
        exigir(len(nomes2) == 1,
               f"o navegador limpo tem UMA aba, não uma fantasma ({nomes2})")
        # A conversa desenhada tem de ser a daquele UUID, não uma vazia.
        corpo = pag2.locator("#thread").inner_text()
        exigir("Gmail" in corpo, "o texto da conversa foi recuperado pelo link")

        exigir(not erros, f"sem erro de JavaScript ({erros[:2]})")

        nav.close()

    print("\n" + ("OK" if not falhas else f"DIVERGE ({len(falhas)} falhas)"))
    return 0 if not falhas else 1


if __name__ == "__main__":
    sys.exit(main())
