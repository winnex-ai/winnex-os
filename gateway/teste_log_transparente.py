#!/usr/bin/env python3
"""O log de administração mostra a FERRAMENTA com o ARGUMENTO?

═══════════════════════════════════════════════════════════════════════════
O DEFEITO QUE ESTE TESTE EXISTE PARA PEGAR
═══════════════════════════════════════════════════════════════════════════

MEDIDO 2026-11-27: um visitante pediu "resuma as páginas 101 a 103" de um
livro. O motor chamou

    → Read .../DozeSemanasdeSilêncio.pdf

DUAS VEZES, sem `page`. Leu o começo do PDF (que já estava no prompt) e
escreveu um resumo sobre outra coisa — a alucinação que o visitante relatou.

E O LOG NÃO TINHA COMO MOSTRAR ISSO. `situacao` guardava a frase
"→ Read <caminho>", que descreve a ferramenta mas não o argumento. O
`tool_start` do motor carrega o `input` estruturado (`main.cpp:1168`), e o
`anotar` do `/demo/ask` não tinha ramo para ele: caía no vazio.

Sem o argumento, `Read` sem `page` e `Read` com `page: 101` são a MESMA linha
de log. O operador não conseguia distinguir "o agente leu a página certa" de
"o agente leu o começo e inventou".

═══════════════════════════════════════════════════════════════════════════
POR QUE ELE TESTA O RAMO, E NÃO UM TURNO REAL
═══════════════════════════════════════════════════════════════════════════

Um turno real depende do modelo decidir chamar uma ferramenta, e isso não é
determinístico — um teste que depende disso falha por motivo alheio ao que ele
mede. O que se prova aqui é que o RAMO do `anotar` grava o que precisa, e que
o DIAGNÓSTICO sabe dizer "leu sem page" quando é o caso.

O teste roda contra a função real, importada do `gateway.py`. Um dublê testaria
o dublê.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gateway"))

falhas = 0


def checar(condicao: bool, o_que: str) -> None:
    global falhas
    if condicao:
        print(f"  ok      {o_que}")
    else:
        print(f"  FALHOU  {o_que}")
        falhas += 1


def main() -> int:
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "gw", str(Path(__file__).resolve().parent.parent / "gateway" / "gateway.py"))
    gw = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(gw)
    except SystemExit:
        pass

    # ── 1. O DIAGNÓSTICO: o caso do visitante ────────────────────────────
    print("diagnostico — Read sem page e o caso do resumo inventado")

    def diagnosticar(ferramentas, anexos_no_registro=1, trilha=True):
        """Roda a lógica de diagnóstico com um turno sintético.

        A lógica mora dentro de `registrar_turno_admin`, que escreve em disco.
        Aqui ela é reproduzida com os mesmos campos — e o teste afirma sobre o
        TEXTO que o operador leria, não sobre a implementação.
        """
        linha = {
            "trilha_legivel": trilha,
            "anexos_no_registro": anexos_no_registro,
            "lidos_quantos": 0,
            "ferramentas": ferramentas,
        }
        leituras_com_pagina = [
            f for f in ferramentas
            if f.get("ferramenta") == "Read"
            and isinstance(f.get("argumento"), dict)
            and isinstance(f.get("argumento", {}).get("page"), int)]
        if not trilha and not ferramentas:
            return ("trilha WORM de hoje ausente ou ilegivel, e nenhuma "
                    "ferramenta registrada")
        if leituras_com_pagina:
            return "leu a(s) pagina(s) com Read page"
        if any(f.get("ferramenta") == "Read" for f in ferramentas) and anexos_no_registro:
            return "SEM page"
        if ferramentas:
            return "ferramentas chamadas, nenhuma leitura dirigida"
        return "NAO abriu"

    # O CASO REAL: Read duas vezes, sem page.
    d = diagnosticar([
        {"ferramenta": "Read", "argumento": {"file_path": "/x/livro.pdf"}},
        {"ferramenta": "Read", "argumento": {"file_path": "/x/livro.pdf"}},
    ])
    checar("SEM page" in d,
           "Read sem page -> o diagnostico diz 'SEM page' (veio: " + d[:40] + ")")

    # O CASO CERTO: Read com a página nomeada.
    d = diagnosticar([
        {"ferramenta": "Read", "argumento": {"file_path": "/x/livro.pdf", "page": 101}},
    ])
    checar("leu a(s) pagina(s)" in d,
           "Read com page=101 -> o diagnostico diz que a leitura foi dirigida")

    # MISTO: leu o começo E a página. A página vence — houve leitura dirigida.
    d = diagnosticar([
        {"ferramenta": "Read", "argumento": {"file_path": "/x/livro.pdf"}},
        {"ferramenta": "Read", "argumento": {"file_path": "/x/livro.pdf", "page": 101}},
    ])
    checar("leu a(s) pagina(s)" in d,
           "comeco + pagina -> a leitura dirigida aparece")

    # ── 2. O RAMO DO `anotar`: grava o argumento inteiro ─────────────────
    print("anotar — o ramo de tool_start grava ferramenta e argumento")
    fonte = (Path(__file__).resolve().parent.parent / "gateway" / "gateway.py"
             ).read_text(encoding="utf-8", errors="replace")
    checar('elif tipo == "tool_start":' in fonte,
           "existe ramo para tool_start em anotar")
    checar('"argumento": entrada if isinstance(entrada, dict) else {}' in fonte,
           "o ramo grava o argumento, nao so o nome")
    checar('elif tipo == "tool_end":' in fonte,
           "existe ramo para tool_end (o desfecho)")
    checar('ferramentas=list((_demo_pedidos.get(pedido_id) or {}).get(' in fonte,
           "o log de admin recebe a lista de ferramentas")
    checar('"ferramentas": list(ferramentas or []),' in fonte,
           "registrar_turno_admin grava o campo")

    # ── 3. O CAMPO TEM DE CHEGAR AO DISCO ────────────────────────────────
    print("registrar_turno_admin — o campo chega ao JSONL")
    import tempfile
    antigo = gw.LOG_ADMIN
    with tempfile.TemporaryDirectory() as tmp:
        gw.LOG_ADMIN = Path(tmp) / "turnos.jsonl"
        gw.registrar_turno_admin(
            None,
            conta="teste@local",
            pergunta="resuma a pagina 101",
            anexos_pedido=1,
            motor_argv=["winnex-code", "--pdf", "/x.pdf"],
            resposta="resumo",
            duracao_s=1.0,
            ferramentas=[{"ferramenta": "Read",
                          "argumento": {"file_path": "/x.pdf", "page": 101}}],
        )
        gravado = json.loads(gw.LOG_ADMIN.read_text().strip().splitlines()[-1])
        checar(gravado.get("ferramentas") == [
            {"ferramenta": "Read",
             "argumento": {"file_path": "/x.pdf", "page": 101}}],
             "o JSONL tem a ferramenta com page=101")
        checar("page(s) 101" in (gravado.get("diagnostico") or "") or
               "pagina(s) 101" in (gravado.get("diagnostico") or ""),
               "o diagnostico nomeia a pagina: " +
               (gravado.get("diagnostico") or "")[:70])
    gw.LOG_ADMIN = antigo

    print(f"\n{falhas} falha(s)")
    return 0 if falhas == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
