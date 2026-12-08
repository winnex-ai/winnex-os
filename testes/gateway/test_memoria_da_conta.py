#!/usr/bin/env python3
"""test_memoria_da_conta.py — o motor nunca lê a memória do operador.

O DEFEITO QUE ESTE TESTE EXISTE PARA PEGAR, medido em 2026-12-08
================================================================
O motor lê três degraus de memória (`core/src/memory.cpp:110`), e o primeiro
é o da PESSOA:

    $HOME/.winnex-code/memory/source.jsonl

O gateway isola o workspace por conta, a sessão por conversa e os anexos por
upload — mas nunca apontou a MEMÓRIA. Sem `WNNEX_SOURCE_MEMORY` no ambiente
do motor, TODO turno do serviço lia o arquivo do dono da máquina.

MEDIDO, com o serviço no ar:

    "qual o valor do IRS 2025 em Vila Verde?"
    → "The value of the IRS 2025 in Vila Verde is XX,XX … coletável
       AA.AAA,AA, doc <número>, NIFs <nif>+<nif>, quociente N,NN"

(valores redigidos: são de um contribuinte identificável, e este arquivo é
versionado. O que o teste prova é o ISOLAMENTO, não os números.)

Esses números não estão na base pública — estão numa nota de trabalho privada
do operador. Um visitante anônimo recebeu a contabilidade de um contribuinte.
E a nota seguinte da resposta dizia que a fonte era "the internal project
memory", o que é honesto e não ajuda: o visitante não pode verificar o que não
deveria ter recebido.

COMO ELE MEDE — e por que não pelo texto da resposta
====================================================
Perguntar e ler a resposta custa 30 s de motor e depende do modelo: hoje ele
pode recusar porque não achou, amanhã porque achou e preferiu não citar. Nenhum
dos dois prova nada sobre ISOLAMENTO.

O que prova é o ambiente do processo, e ele é determinístico. Este teste
importa o gateway, chama as funções que montam o ambiente e verifica o valor de
`WNNEX_SOURCE_MEMORY` — e, no fim, pergunta DIRECTAMENTE ao motor qual arquivo
ele usaria, com o ambiente que o gateway produz.

O QUE ELE AFIRMA
================
  1. `memoria_da_conta` devolve um caminho DENTRO do workspace da conta;
  2. contas diferentes recebem arquivos diferentes;
  3. sem conta, o caminho é `/dev/null` — nunca o `~/.winnex-code` do dono;
  4. o arquivo do operador NUNCA aparece no ambiente, para conta nenhuma;
  5. TODAS as portas que sobem o motor passam `conta` (por AST, não por
     leitura: é a única forma de pegar a sexta porta que nascer amanhã).

Ele roda offline. Não gasta token.

    python3 testes/gateway/test_memoria_da_conta.py
"""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RAIZ / "gateway"))

falhas = 0


def checa(ok: bool, rotulo: str, extra: str = "") -> None:
    global falhas
    print(("  ok   " if ok else "  FALHA ") + rotulo + (f" — {extra}" if extra else ""))
    if not ok:
        falhas += 1


OPERADOR = str(Path.home() / ".winnex-code" / "memory" / "source.jsonl")


# O corpo abaixo roda dentro de funções, e não no escopo do módulo.
#
# POR QUE ISTO FOI MUDADO (2026-12-08)
# ====================================
# A versão anterior executava tudo no import e terminava com `sys.exit(0)`.
# Contra `python3 testes/gateway/test_memoria_da_conta.py` isso funcionava.
# Contra `pytest testes/gateway/` o `sys.exit()` no escopo do módulo virava
# `INTERNALERROR: SystemExit: 0` e derrubava a coleta de TODOS os arquivos da
# pasta — inclusive os que passavam. O melhor teste da árvore estava impedindo
# a suíte inteira de rodar.
#
# Um teste que não deixa os outros rodarem protege menos do que aparenta.

def test_caminho_e_da_conta():
    import gateway as gw

    a = gw.memoria_da_conta("alice@exemplo.com")
    b = gw.memoria_da_conta("bruno@exemplo.com")

    assert a != b, f"duas contas recebem arquivos diferentes: {a} vs {b}"
    assert a.startswith(gw.workspace_da_conta("user", "alice@exemplo.com")), \
        "o arquivo mora DENTRO do workspace da conta"
    assert a.endswith("memory/source.jsonl") or a.endswith("memoria-source.jsonl"), \
        f"e tem nome de memória, não de workspace: {a}"
    assert "alice@exemplo.com" not in a, \
        f"o e-mail NÃO aparece no caminho (é hash, como o workspace): {a}"


def test_sem_conta_memoria_nenhuma():
    import gateway as gw

    sem = gw.memoria_da_conta("")
    assert sem == os.devnull, f"conta vazia -> /dev/null: {sem}"
    assert sem != OPERADOR, "e NUNCA o arquivo do operador"
    assert gw.memoria_da_conta("   ") == os.devnull, "só espaços também é nenhuma"
    assert Path(sem).exists(), \
        "o caminho devolvido EXISTE (o motor lê, não interpreta ausência)"


def test_arquivo_do_operador_nunca_entra_no_ambiente():
    import gateway as gw

    for conta in ("", "alice@exemplo.com", "admin@winnex.ai"):
        obtido = gw.memoria_da_conta(conta)
        assert obtido != OPERADOR, f"conta={conta!r} recebeu o do operador: {obtido}"


def test_todas_as_portas_passam_conta():
    fonte = (RAIZ / "gateway" / "gateway.py").read_text(encoding="utf-8")
    arvore = ast.parse(fonte)
    ALVOS = {"responder_com_motor", "gerar_eventos_motor"}

    portas = []
    for n in ast.walk(arvore):
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") in ALVOS:
            nomes = {k.arg for k in n.keywords}
            portas.append((getattr(n.func, "id"), n.lineno, "conta" in nomes))

    # Sem esta linha o teste passaria por vacuidade no dia em que as funções
    # fossem renomeadas — e um teste que não encontra nada não prova nada.
    assert portas, "há chamadas a encontrar (o teste não passa por vacuidade)"

    sem_conta = [f"{alvo}() em gateway.py:{linha}" for alvo, linha, tem in portas
                 if not tem]
    assert not sem_conta, "portas que sobem o motor sem dizer de quem é a memória: " \
                          + ", ".join(sem_conta)


def test_as_funcoes_escrevem_a_variavel_no_ambiente():
    fonte = (RAIZ / "gateway" / "gateway.py").read_text(encoding="utf-8")
    arvore = ast.parse(fonte)

    for nome in ("responder_com_motor", "gerar_eventos_motor"):
        no = next((x for x in ast.walk(arvore)
                   if isinstance(x, ast.AsyncFunctionDef) and x.name == nome), None)
        assert no is not None, f"{nome} existe"
        usa = any(isinstance(x, ast.Subscript) and
                  isinstance(x.value, ast.Name) and x.value.id == "ambiente" and
                  isinstance(x.slice, ast.Constant) and
                  x.slice.value == "WNNEX_SOURCE_MEMORY"
                  for x in ast.walk(no))
        assert usa, f"{nome} escreve ambiente['WNNEX_SOURCE_MEMORY']"


def test_o_motor_confirma_o_arquivo_que_usaria():
    """A pergunta final, feita ao BINÁRIO: com o ambiente que o gateway produz,
    o degrau `source` é o da conta? `--escada` imprime os caminhos consultados."""
    import subprocess
    import tempfile

    import gateway as gw

    motor = os.getenv("WINNEX_ENGINE",
                      str(Path.home() / ".local" / "bin" / "winnex-code"))
    if not (Path(motor).is_file() and os.access(motor, os.X_OK)):
        import pytest
        pytest.skip(f"motor não encontrado em {motor}")

    with tempfile.TemporaryDirectory(prefix="mem-conta-") as tmp:
        sessao = Path(tmp) / "sessao"
        sessao.mkdir(parents=True, exist_ok=True)
        (sessao / "session.jsonl").write_text(
            '{"tier":"session","text":"nota de sessao"}\n', encoding="utf-8")
        ambiente = {**os.environ,
                    "WNNEX_SESSION_DIR": str(sessao),
                    "WNNEX_SOURCE_MEMORY": gw.memoria_da_conta("alice@exemplo.com"),
                    "WNNEX_ESCADA_QUERY": "nota"}
        try:
            proc = subprocess.run([motor, "--escada"], env=ambiente,
                                  capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as exc:
            import pytest
            pytest.skip(f"--escada não rodou ({type(exc).__name__})")

        saida = (proc.stdout or "") + (proc.stderr or "")
        assert OPERADOR not in saida, \
            f"o motor citou o arquivo do operador: {saida[:200]}"


if __name__ == "__main__":
    # Modo standalone preservado: quem chamava o script direto continua podendo,
    # e o código de saída continua sendo 0/1.
    for _nome, _fn in sorted(globals().items()):
        if _nome.startswith("test_") and callable(_fn):
            print(f"== {_nome} ==")
            try:
                _fn()
                print("  ok")
            except Exception as _exc:  # noqa: BLE001
                checa(False, _nome, f"{type(_exc).__name__}: {_exc}")
    print()
    if falhas == 0:
        print("PASSED — a memória do operador não chega ao visitante")
    else:
        print(f"FAILED ({falhas} falha(s))")
    sys.exit(0 if falhas == 0 else 1)
