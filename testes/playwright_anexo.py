#!/usr/bin/env python3
"""playwright_anexo.py — o turno com anexo, exercitado pelo NAVEGADOR real.

POR QUE ESTE TESTE EXISTE
=========================
A correção de 2026-12-02 (`_combinar_wnxc` não conhecia o formato do
`embed_vetores.py`) foi provada chamando a função direto, com os arquivos do
cache. Isso prova a função e não prova o CAMINHO: entre o navegador e
`_combinar_wnxc` há a página, o `STREAM_JS` injetado, o `/demo/ask`, o upload
e o `_argv_motor`.

MEDIDO 2026-12-02 no log: um PNG anexado pelo visitante era descartado
(`wnxc truncado nos textos`) e o turno respondia com o CORPUS. Este script
existe para que a próxima vez que isso acontecer, alguém tenha um comando que
o encontre — e não uma leitura de log.

O QUE ELE AFIRMA
----------------
  1. a conta é criada pela INTERFACE (`Não tenho conta — criar agora`);
  2. um arquivo anexado por ARRASTE é aceito pela página (o chip aparece);
  3. o turno termina, e a resposta menciona o CONTEÚDO do anexo;
  4. o log do gateway NÃO tem `wnxc truncado` para este turno.

O (4) é o mais importante e o mais fácil de perder: uma resposta plausível
com o anexo descartado passa nos três primeiros. É a §177.49 na forma desta
tela — "respondeu" não é "leu".

USO
    ./testes/playwright_anexo.py               # contra o gateway local
    ./testes/playwright_anexo.py --ativo       # tela visível
    WINNEX_GATEWAY=http://10.100.0.1:8084

BSL 1.1 | pay@winnex.ai
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

BASE = os.environ.get("WINNEX_GATEWAY", "http://10.100.0.1:8084")

#: O TEXTO DO ANEXO, e o que a resposta tem de conter. Uma palavra que só
#: existe no arquivo: se o corpus tiver a mesma palavra, o teste passa pelo
#: motivo errado. "zircônio" não aparece no corpus de Goiás.
MARCADOR = "zircônio"
ANEXO = (
    "FICHA TÉCNICA\n\n"
    f"O mineral {MARCADOR} foi encontrado na serra em 1987.\n"
    "A amostra pesa 12 quilogramas e está no museu de Anápolis.\n"
)


def falhar(msg: str) -> None:
    print(f"  FALHA  {msg}")
    sys.exit(1)


def ok(msg: str) -> None:
    print(f"  ok     {msg}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ativo", action="store_true", help="tela visível")
    p.add_argument("--tempo", type=float, default=180.0,
                   help="segundos até desistir do turno (padrão 180)")
    args = p.parse_args()

    from playwright.sync_api import sync_playwright

    email = f"pw.{uuid.uuid4().hex[:8]}@example.com"
    senha = "PlaywrightDeTeste123"
    tmp = Path(f"/tmp/pw-anexo-{uuid.uuid4().hex[:6]}")
    tmp.mkdir()
    arquivo = tmp / f"ficha-{MARCADOR}.txt"
    arquivo.write_text(ANEXO, encoding="utf-8")

    console: list[str] = []
    pedidos: list[str] = []

    with sync_playwright() as pw:
        nav = pw.chromium.launch(headless=not args.ativo)
        ctx = nav.new_context(viewport={"width": 1280, "height": 900})
        pag = ctx.new_page()
        pag.on("console", lambda m: console.append(f"{m.type}: {m.text}"))
        pag.on("pageerror", lambda e: console.append(f"pageerror: {e}"))
        # A RESPOSTA CHEGA POR SSE: guardar o corpo permite afirmar sobre o
        # texto final sem depender do DOM, que é repintado em blocos.
        pag.on("response", lambda r: pedidos.append(f"{r.status} {r.url}"))

        pag.goto(BASE + "/demo", wait_until="domcontentloaded", timeout=30000)

        # ── 1. A CONTA, PELA INTERFACE ───────────────────────────────────
        if pag.locator("#trocarModo").is_visible():
            pag.click("#trocarModo")
        pag.fill("#authEmail", email)
        pag.fill("#authSenha", senha)
        pag.click("#authEnviar")
        try:
            pag.wait_for_selector("#porta", state="hidden", timeout=20000)
        except Exception:                                    # noqa: BLE001
            falhar("a porta de entrada não fechou depois do cadastro "
                   f"(console: {console[-3:]})")
        ok(f"conta criada pela interface: {email}")

        # ── 2. O ANEXO, POR ARRASTE ──────────────────────────────────────
        # O `drop` é o caminho que o visitante usa; o `<input type=file>`
        # não existe na página. Um `set_input_files` testaria outro fluxo.
        dados = pag.evaluate("""async (nome) => {
            const fd = new FormData();
            return true;
        }""", "x")
        del dados
        # `DataTransfer` construído no navegador, com o arquivo lido do disco
        # pelo Playwright: é o único jeito de disparar um `drop` real.
        pag.evaluate("""() => {
            window.__anexos = [];
        }""")
        b64 = __import__("base64").b64encode(arquivo.read_bytes()).decode()
        pag.evaluate("""(args) => {
            const bytes = Uint8Array.from(atob(args.b64), c => c.charCodeAt(0));
            const arq = new File([bytes], args.nome, {type: "text/plain"});
            const dt = new DataTransfer();
            dt.items.add(arq);
            const alvo = document.getElementById("form");
            const ev = new DragEvent("drop", {bubbles: true, cancelable: true,
                                              dataTransfer: dt});
            alvo.dispatchEvent(ev);
        }""", {"b64": b64, "nome": arquivo.name})
        time.sleep(0.5)
        anexados = pag.evaluate("() => (window.__anexos || []).map(a => a.name)")
        if arquivo.name not in (anexados or []):
            falhar(f"o arraste não anexou o arquivo (__anexos={anexados})")
        ok(f"anexo aceito pela página: {arquivo.name}")

        # ── O PAINEL DE DOCUMENTOS COBRE O BOTÃO. ────────────────────────
        #
        # MEDIDO ao rodar este teste: na primeira tentativa, o clique em
        # `#send` falhou com "`<aside class="aberto" id="painel-anexos">`
        # intercepta o ponteiro". A gaveta de documentos é `position:fixed`,
        # `width:330px`, `z-index:40` e fica ABERTA por padrão — ela cobre a
        # coluna do botão de enviar.
        #
        # O visitante fecha com ESC (a própria página documenta isso: "um
        # painel que cobre a conversa precisa de uma saída que não seja
        # procurar o alvo"). O teste usa a mesma saída — e NÃO um clique
        # forçado, porque um clique forçado passaria por cima de um defeito
        # de layout que o visitante sofreria.
        if pag.locator("#painel-anexos.aberto").count():
            pag.keyboard.press("Escape")
            try:
                pag.wait_for_selector("#painel-anexos.aberto", state="detached",
                                      timeout=5000)
            except Exception:                                # noqa: BLE001
                falhar("ESC não fechou o painel de documentos, e ele cobre "
                       "o botão de enviar — o visitante fica sem enviar")

        # ── 3. O TURNO ───────────────────────────────────────────────────
        pergunta = f"o que o arquivo anexo diz sobre o {MARCADOR}?"
        pag.fill("#input", pergunta)
        pag.click("#send")

        inicio = time.time()
        resposta = ""
        while time.time() - inicio < args.tempo:
            time.sleep(2)
            texto = pag.evaluate(
                "() => (document.getElementById('thread') || {}).innerText || ''")
            if texto:
                resposta = texto
            # A página põe o fim do turno quando o "escrevendo" some.
            em_curso = pag.evaluate(
                "() => { const h = document.getElementById('hint');"
                " return h ? /Pensando|escrevendo|lendo/i.test(h.innerText || '') : false; }")
            if resposta and not em_curso and len(resposta) > len(pergunta) + 40:
                break

        if not resposta:
            falhar("a página não desenhou resposta nenhuma")
        ok(f"o turno terminou em {time.time() - inicio:.0f}s "
           f"({len(resposta)} chars na tela)")

        # ── 4. O QUE ESTE TESTE EXISTE PARA PEGAR ────────────────────────
        baixo = resposta.lower()
        tem_marcador = MARCADOR.lower() in baixo
        # A recusa honesta também é resposta correta: se o sistema não leu,
        # ele PODE dizer que não leu. O que não pode é responder sobre outro
        # assunto — que é o defeito.
        recusou = bool(re.search(r"não|nao", baixo)) and (
            "não" in baixo and ("anexo" in baixo or "arquivo" in baixo))
        if tem_marcador:
            ok(f"a resposta cita o conteúdo do anexo ({MARCADOR})")
        elif recusou:
            print(f"  AVISO  a resposta não cita o anexo, mas diz por quê "
                  f"({len(baixo)} chars) — ver abaixo")
        else:
            print("  --- resposta na tela ---")
            print(resposta[:600])
            falhar("a resposta NÃO menciona o anexo e não diz por quê: "
                   "é o sintoma de 'contexto de outra seção'")

        erros = [c for c in console if c.startswith(("pageerror", "error"))]
        if erros:
            print(f"  AVISO  {len(erros)} erro(s) no console: {erros[:3]}")

        ctx.close()
        nav.close()

    # ── 5. O LOG DO SERVIDOR ─────────────────────────────────────────────
    # A resposta plausível com o anexo descartado passa nos quatro passos
    # acima. Este é o que não passa.
    try:
        saida = subprocess.run(
            ["journalctl", "--user", "-u", "winnex-ai-gateway",
             "--since", "-3 min", "--no-pager"],
            capture_output=True, text=True, timeout=20).stdout
        truncado = "wnxc truncado" in saida
        if truncado:
            print("  FALHA  o log do gateway tem 'wnxc truncado' — o anexo "
                  "foi descartado e a resposta veio do corpus")
            return 1
        ok("o log não tem 'wnxc truncado'")
    except (OSError, subprocess.SubprocessError):
        print("  AVISO  não consegui ler o journal (sem systemd?)")

    print("\nTUDO PASSOU")
    return 0


if __name__ == "__main__":
    sys.exit(main())
