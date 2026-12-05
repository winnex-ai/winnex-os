#!/usr/bin/env python3
"""test_conversas.py — arquivar, reabrir e excluir uma conversa.

POR QUE ESTE TESTE EXISTE
=========================
MEDIDO 2026-11-24, pelo relato do visitante: a barra de abas só tinha o "×",
que ESCONDE a aba. Não havia como guardar uma conversa sem perdê-la da vista,
nem como apagá-la. O "×" era a única saída, e ele não é nem uma coisa nem
outra.

As três ações têm consequências diferentes, e o teste afirma as três:

    fechar (×)   a aba sai da barra e some          — não é este arquivo
    arquivar     sai da barra, entra no Histórico   — reversível, no navegador
    excluir      o histórico em disco é apagado     — irreversível, no servidor

A metade que o teste cobre de verdade é a do SERVIDOR, porque é ela que apaga
bytes: o `DELETE /demo/conversa`. A do navegador (`localStorage`) é exercitada
pelo `test_estado_de_abas`, que roda o JavaScript real num ambiente mínimo.

Uso:
    python3 test_conversas.py [--base URL]

BSL 1.1 | pay@winnex.ai
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import httpx

BASE = "http://10.100.0.1:8084"
EMAIL = "teste-suites-admin@exemplo.invalid"
SENHA = "Teste%Ep123456"
SESSOES = Path.home() / ".winnex-agent" / "sessions"

resultados: list[tuple[bool, str, str]] = []


def anotar(ok: bool, nome: str, detalhe: str = "") -> None:
    resultados.append((ok, nome, detalhe))
    print(f"  {'ok   ' if ok else 'FALHA'}  {nome}")
    if detalhe and not ok:
        print(f"         {detalhe}")


def sessao_de(conversa: str) -> Path:
    chave = hashlib.sha256((EMAIL + "\x00" + conversa).encode()).hexdigest()[:16]
    return SESSOES / ("conv-" + chave)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=BASE)
    base = p.parse_args().base

    print("=" * 74)
    print("CONVERSAS — arquivar é reversível; excluir apaga em disco")
    print("=" * 74)

    with httpx.Client(timeout=90, follow_redirects=False) as c:
        r = c.post(base + "/demo/login", json={"email": EMAIL, "senha": SENHA})
        if r.status_code != 200:
            print(f"\nNÃO CONSEGUI ENTRAR: {r.status_code}")
            return 2

        # ── 1. EXCLUIR SEM DIZER O QUE ───────────────────────────────────
        #
        # Sem `?conversa=`, `_sessao_da_conversa` cai em "padrao" e apagaria
        # a conversa ERRADA. Uma exclusão não pode adivinhar o alvo.
        print("\n1. a exclusão exige o alvo explícito")
        r = c.delete(base + "/demo/conversa")
        anotar(r.status_code == 400, "sem ?conversa= a rota recusa",
               f"status {r.status_code}")

        # ── 2. EXCLUIR APAGA O QUE É DA CONVERSA ─────────────────────────
        print("\n2. excluir apaga histórico, anexos e método")
        conversa = "teste-exclusao-" + os.urandom(4).hex()
        d = sessao_de(conversa)
        d.mkdir(parents=True, exist_ok=True)
        (d / "historico.jsonl").write_text('{"q":"oi","a":"ola","ts":1}\n')
        (d / "anexos.jsonl").write_text('{"nome":"x.txt"}\n')
        (d / "metodo.txt").write_text("madhava")
        # ── `conversa.txt`, A PONTE ABA↔SESSÃO (§193) ───────────────────
        #
        # MEDIDO 2026-12-02: o teste cobria TRÊS arquivos, e a sessão ganhou
        # um quarto quando a rota `/demo/<uuid>` passou a gravar o id de
        # cliente aqui. A exclusão não o apagava — e o teste só descobriu
        # porque o diretório tinha de ficar vazio.
        #
        # Ele entra na montagem para que a lista de apagáveis seja cobrada
        # INTEIRA: um arquivo novo na sessão que não entre em
        # `_APAGAVEIS_DA_CONVERSA` faz este caso falhar pelo nome.
        (d / "conversa.txt").write_text(conversa)
        antes = sorted(x.name for x in d.iterdir())
        anotar(len(antes) == 4, "a conversa de teste existe com 4 arquivos",
               str(antes))

        r = c.delete(base + "/demo/conversa", params={"conversa": conversa})
        anotar(r.status_code == 200, "a exclusão responde 200", f"{r.status_code}")
        corpo = r.json() if r.status_code == 200 else {}
        anotar(sorted(corpo.get("apagados") or []) ==
               ["anexos.jsonl", "conversa.txt", "historico.jsonl", "metodo.txt"],
               "os quatro arquivos foram apagados", str(corpo.get("apagados")))
        restantes = sorted(x.name for x in d.iterdir())
        anotar(restantes == [], "o diretório da conversa ficou vazio", str(restantes))

        # ── 3. O QUE NÃO SE APAGA É DITO ─────────────────────────────────
        #
        # Um visitante que clica "excluir" precisa saber o alcance do que fez.
        # A trilha de auditoria é do SISTEMA: um agente que apagou um arquivo e
        # depois apagou o registro do que fez não é auditável (§18).
        print("\n3. a resposta diz o que NÃO foi apagado")
        mantidos = " ".join(corpo.get("mantidos") or [])
        anotar("workspace" in mantidos.lower(),
               "a resposta nomeia o workspace como mantido", mantidos)
        anotar("worm" in mantidos.lower() or "auditoria" in mantidos.lower(),
               "a resposta nomeia a cadeia de auditoria como mantida", mantidos)

        # ── 4. O HISTÓRICO DE UMA CONVERSA VIVA CONTINUA LEGÍVEL ─────────
        #
        # A exclusão da conversa de teste não pode ter tocado em outra. Este é
        # o defeito que um caminho errado produziria em silêncio.
        print("\n4. excluir uma conversa não toca nas outras")
        viva = "teste-viva-" + os.urandom(4).hex()
        dv = sessao_de(viva)
        dv.mkdir(parents=True, exist_ok=True)
        (dv / "historico.jsonl").write_text('{"q":"ficou","a":"aqui","ts":2}\n')
        r = c.delete(base + "/demo/conversa", params={"conversa": conversa})
        anotar((dv / "historico.jsonl").exists(),
               "a conversa vizinha continua em disco")
        r = c.get(base + "/demo/historico", params={"conversa": viva})
        turnos = (r.json() or {}).get("turnos") if r.status_code == 200 else None
        anotar(bool(turnos), "e o histórico dela ainda responde", str(turnos))
        # limpa
        for f in dv.iterdir():
            f.unlink()

    falhas = [r for r in resultados if not r[0]]
    print("\n" + "=" * 74)
    print(f"{len(resultados) - len(falhas)}/{len(resultados)} passaram")
    for _, nome, det in falhas:
        print(f"  FALHA: {nome}: {det}")
    print("=" * 74)
    return 0 if not falhas else 1


if __name__ == "__main__":
    sys.exit(main())
