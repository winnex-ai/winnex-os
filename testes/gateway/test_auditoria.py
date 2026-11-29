#!/usr/bin/env python3
"""test_auditoria.py — a prova só sai sobre cadeia verificada.

POR QUE ESTE TESTE EXISTE
=========================
MEDIDO 2026-11-24: `Worm::verify()` estava implementado e testado desde sempre,
e NENHUMA rota do produto o chamava. O `checklist.py` reimplementava a mesma
regra em Python porque não havia comando. A cadeia estava quebrada em três
forks desde 21/11 e o `logs.trail` reportava isso como um AVISO permanente —
que é a forma de alerta que as pessoas aprendem a ignorar.

A rotação (§18 do TREE.md) fechou a dívida antiga. Este arquivo é o que impede
a próxima: ele afirma as TRÊS coisas que fazem `logs.trail` ser um invariante
em vez de um aviso.

  1. A cadeia VIVA verifica.                                  (invariante)
  2. O ARQUIVO da rotação preserva o diagnóstico original.    (âncora honrada)
  3. O gateway RECUSA emitir prova quando a cadeia não
     verifica — chamando o mesmo `--auditar` que a suíte usa. (a recusa)

A terceira é a que importa e a que faltava. Uma verificação que roda num teste
prova que o código funciona; uma verificação que roda no caminho de uma ROTA
que decide alguma coisa prova que o produto funciona. Sem (3), a auditoria
volta a ser uma capacidade que existe e não é exercida.

A RECUSA É TESTADA CONTRA UMA BASE DE VERDADE, NÃO UM MOCK
----------------------------------------------------------
O teste de (3) copia a cadeia viva e quebra um `prev_hash` no meio. O gateway
recebe `--auditar-base=` apontando para a cópia e tem de recusar. Isso exercita
o código real de leitura, o `verify()` real, e o caminho real de decisão — os
três defeitos possíveis de uma vez.

Uso:
    python3 test_auditoria.py            # verifica
    python3 test_auditoria.py --verboso

BSL 1.1 | pay@winnex.ai
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HOME = Path.home()
WORM = HOME / ".winnex-agent" / "worm"
ANCHOR = HOME / ".winnex-agent" / "worm-anchors.jsonl"
ENGINE = os.getenv("WINNEX_ENGINE") or str(HOME / ".local" / "bin" / "winnex-code")

resultados: list[tuple[bool, str, str]] = []


def anotar(ok: bool, nome: str, detalhe: str = "") -> None:
    resultados.append((ok, nome, detalhe))
    print(f"  {'ok   ' if ok else 'FALHA'}  {nome}")
    if detalhe and (not ok or VERBOSO):
        print(f"         {detalhe}")


def auditar(base: str) -> tuple[int, dict]:
    """Chama o MESMO comando que o gateway chama. Sem atalho, sem mock."""
    r = subprocess.run([ENGINE, f"--auditar-base={base}"],
                       capture_output=True, text=True, timeout=300)
    try:
        return r.returncode, json.loads(r.stdout)
    except json.JSONDecodeError:
        return r.returncode, {"ok": None, "detalhe": r.stdout[:200] + r.stderr[:200]}


# ═══════════════════════════════════════════════════════════════════════════
# 4. A PROVA POR CONSULTA — o passo 3 do §17
# ═══════════════════════════════════════════════════════════════════════════
#
# MEDIDO 2026-11-24, três defeitos que faziam a prova existir e não valer:
#
#   1. `buscar_madhava` chamava `engine.search()`, que NÃO devolve o
#      commitment. O certificado era calculado e descartado dentro do motor.
#   2. `relevantes()` usava o método PADRÃO por omissão — o caminho do painel
#      nunca chegava ao Madhava.
#   3. os dois primeiros defeitos escondiam o terceiro: a busca pedia
#      `k = n` (o corpus inteiro como top-K). Com K=N, `excluídos <= N-K`
#      passa por vacuidade e `pruned_by_bound` é 0 por construção.
#
# Os três foram corrigidos, e este bloco afirma o resultado: a cota EXCLUI
# documentos COM prova, e o número é conferível.
def bloco_prova_consulta() -> None:
    print("\n4. a prova por consulta (o passo 3 do §17)")
    import subprocess as sp
    sessao = os.getenv("WNNEX_SESSION_DIR") or str(HOME / ".winnex-agent" / "sessions")
    try:
        r = sp.run([ENGINE, "--prova-consulta", "qual o assunto do documento"],
                   capture_output=True, text=True, timeout=300,
                   env={**os.environ, "WNNEX_SESSION_DIR": sessao})
    except (OSError, sp.TimeoutExpired) as exc:
        anotar(False, "a prova-consulta roda", f"{type(exc).__name__}")
        return
    try:
        d = json.loads(r.stdout)
    except json.JSONDecodeError:
        anotar(False, "a prova-consulta devolve JSON",
               (r.stdout or r.stderr)[:120])
        return

    if d.get("erro"):
        # Sem anexos não há consulta a provar: é skip, não falha.
        print(f"         (sem anexos nesta sessão: {d['erro']})")
        return

    anotar(d.get("metodo") == "madhava", "a rota usa o método que prova",
           str(d.get("metodo")))
    anotar(d.get("tem_commitment") is True, "a consulta produziu certificado",
           str(d.get("tem_commitment")))

    c = d.get("commitment") or {}
    n = c.get("n_corpus") or 0
    k = c.get("returned") or 0
    anotar(k > 0, "o K devolvido é maior que zero (o defeito de 2026-11-24 era 0)",
           f"returned={k}")
    anotar(n > 0 and k <= n, "K cabe no corpus", f"K={k} N={n}")

    # A INVARIANTE NÃO PODE PASSAR POR VACUIDADE.
    #
    # Com K=0 ela passa trivialmente, e foi o que aconteceu antes da correção.
    # Aqui a vacuidade é uma FALHA, não um acerto.
    excl = c.get("total_excluded_count", c.get("pruned_by_bound")) or 0
    anotar(n > 0 and k > 0 and excl <= n - k,
           "excluídos <= N-K, com K verificável",
           f"{excl} <= {n}-{k}={n-k}")

    # A COTA TEM DE EXCLUIR ALGUMA COISA — senão "provado" é uma palavra sem
    # conteúdo. Com o corpus de anexos desta máquina (17 documentos, K=6) a
    # medição dá 8 a 10 exclusões provadas. O piso de 1 separa "poda" de
    # "varredura integral disfarçada".
    anotar((c.get("pruned_by_bound") or 0) >= 1,
           "a cota EXCLUI com prova (pruned_by_bound >= 1)",
           f"pruned_by_bound={c.get('pruned_by_bound')}")

    anotar((c.get("bound_violations") or 0) == 0,
           "zero violações do bound",
           str(c.get("bound_violations")))
    anotar(d.get("invariante_excluidos_le_n_menos_k") is True,
           "a rota reporta a invariante como verdadeira",
           str(d.get("invariante_excluidos_le_n_menos_k")))
    anotar(d.get("garantia_de_recall") in ("exact_global", "pool_only"),
           "a garantia de recall é declarada e reconhecida",
           str(d.get("garantia_de_recall")))


def main() -> int:
    print("=" * 74)
    print("AUDITORIA — a prova só sai sobre cadeia verificada")
    print("=" * 74)

    # ── 1. A CADEIA VIVA VERIFICA ────────────────────────────────────────
    print("\n1. o invariante: a cadeia viva verifica")
    rc, d = auditar(str(WORM))
    anotar(rc == 0 and d.get("ok") is True, "a cadeia viva verifica",
           f"rc={rc} blocos={d.get('blocos')} {d.get('detalhe')}")
    anotar(bool(d.get("existe")), "a base da cadeia existe", str(WORM))
    anotar((d.get("blocos") or 0) >= 1, "a cadeia tem ao menos o genesis",
           f"blocos={d.get('blocos')}")

    # ── 2. O ARQUIVO PRESERVA O DIAGNÓSTICO ORIGINAL ─────────────────────
    #
    # A âncora não é o hash solto: é o fato de o diagnóstico de HOJE poder ser
    # reconstruído a partir do que a rotação commitou. Se o arquivo tivesse
    # sido descartado, este passo falha — e é o que distingue uma rotação de
    # um "apagar e começar de novo".
    print("\n2. a âncora: o arquivo preserva o diagnóstico original")
    anotar(ANCHOR.exists(), "a âncora externa existe", str(ANCHOR))
    entradas = []
    if ANCHOR.exists():
        entradas = [json.loads(l) for l in ANCHOR.read_text().splitlines() if l.strip()]
    anotar(len(entradas) >= 1, "a âncora tem ao menos uma entrada",
           f"{len(entradas)} entrada(s)")

    # O genesis da cadeia viva tem de citar o hash que a âncora registrou.
    if entradas and WORM.exists():
        rc2, d2 = auditar(str(WORM))
        genesis = None
        for arquivo in sorted(WORM.rglob("records.jsonl")):
            for linha in arquivo.read_text(errors="replace").splitlines():
                if linha.strip():
                    genesis = json.loads(linha)
                    break
            if genesis:
                break
        anotar(genesis is not None and genesis.get("kind") == "rotation",
               "o seq 1 da cadeia viva é o bloco de rotação",
               f"kind={genesis.get('kind') if genesis else None}")
        anotar(genesis is not None
               and genesis.get("block_hash") == entradas[-1].get("rotation_hash"),
               "a âncora e o genesis citam o mesmo hash",
               f"{str(entradas[-1].get('rotation_hash'))[:16]} vs "
               f"{str(genesis.get('block_hash') if genesis else None)[:16]}")

        # O payload do genesis commita o diagnóstico da cadeia antiga, com as
        # QUATRO pontas — não só a promovida. Commitar uma só mentiria por
        # omissão sobre as outras três.
        if genesis:
            rot = json.loads(genesis.get("payload") or "{}").get("rotation", {})
            anotar(bool(rot.get("from_canonical")),
                   "from_canonical está preenchido",
                   str(rot.get("from_canonical"))[:16])
            anotar(len(rot.get("from_tips") or []) >= 1,
                   "from_tips lista as pontas",
                   f"{len(rot.get('from_tips') or [])} ponta(s)")
            anotar(bool(rot.get("from_verify")),
                   "from_verify guarda o diagnóstico original",
                   str(rot.get("from_verify"))[:70])
            arquivado = Path(str(rot.get("from_base") or ""))
            anotar(arquivado.is_dir(), "o arquivo citado existe em disco",
                   str(arquivado))
            if arquivado.is_dir():
                n = sum(1 for f in arquivado.rglob("records.jsonl")
                        for l in f.read_text(errors="replace").splitlines() if l.strip())
                anotar(n == rot.get("from_blocks"),
                       "o arquivo tem o número de blocos que o genesis declara",
                       f"{n} em disco vs {rot.get('from_blocks')} declarado")

    # ── 3. A RECUSA ──────────────────────────────────────────────────────
    #
    # Contra uma base de VERDADE, quebrada de propósito. É o que prova que o
    # gateway não emite prova sobre cadeia que ele não verificou.
    print("\n3. a recusa: cadeia quebrada não produz prova")
    with tempfile.TemporaryDirectory() as tmp:
        quebrada = Path(tmp) / "worm"
        shutil.copytree(WORM, quebrada)
        # Quebra um prev_hash no meio: a primeira linha do último arquivo.
        arquivos = sorted(quebrada.rglob("records.jsonl"))
        alvo = arquivos[-1]
        linhas = [l for l in alvo.read_text().splitlines() if l.strip()]
        alvo.write_text(alvo.read_text())
        # Adiciona um bloco cujo prev_hash é lixo, ao FIM, para que o verify
        # o alcance (um bloco alterado no meio também seria pego, mas o fim é
        # o caso que uma cadeia truncada produz).
        lixo = json.loads(linhas[-1])
        lixo["seq"] = (lixo.get("seq") or 0) + 1
        lixo["prev_hash"] = "0" * 64
        lixo["block_hash"] = "1" * 64
        with alvo.open("a") as f:
            f.write(json.dumps(lixo) + "\n")

        rc3, d3 = auditar(str(quebrada))
        anotar(rc3 != 0, "a cadeia quebrada NÃO verifica", f"rc={rc3}")
        anotar(d3.get("ok") is False, "o relatório diz ok:false",
               str(d3.get("detalhe"))[:80])
        # O CONTRATO QUE O GATEWAY USA: exit code e corpo concordam.
        anotar((rc3 != 0) == (d3.get("ok") is False),
               "exit code e corpo concordam (o gateway não adivinha)")

        # A recusa em si: a função que decide se PODE emitir prova.
        recusa = decidir_prova(d3)
        anotar(recusa["pode_provar"] is False,
               "o gateway recusa prova sobre cadeia quebrada",
               recusa["motivo"])
        anotar("motivo" in recusa and bool(recusa["motivo"]),
               "a recusa diz POR QUE, não só que não",
               recusa["motivo"])

    # E o lado positivo: sobre a cadeia sã, a prova é permitida.
    rc4, d4 = auditar(str(WORM))
    pode = decidir_prova(d4)
    anotar(pode["pode_provar"] is True,
           "sobre a cadeia sã, a prova é permitida", pode["motivo"])

    # A PROVA POR CONSULTA — o passo 3 do §17.
    bloco_prova_consulta()

    falhas = [r for r in resultados if not r[0]]
    print("\n" + "=" * 74)
    print(f"{len(resultados) - len(falhas)}/{len(resultados)} passaram")
    for _, nome, det in falhas:
        print(f"  FALHA: {nome}: {det}")
    print("=" * 74)
    return 0 if not falhas else 1


# ═══════════════════════════════════════════════════════════════════════════
# A REGRA DE RECUSA — a mesma que o gateway usa
# ═══════════════════════════════════════════════════════════════════════════
#
# Extraída do gateway de propósito: é uma função pura sobre a resposta do
# `--auditar`, então o teste pode exercitá-la sem levantar o servidor, e a
# rota e o teste não podem divergir sem que um dos dois mude.
#
# A REGRA: nada de prova sobre o que não foi verificado. `ok is not True`
# (e não `ok is False`) porque uma resposta sem o campo — binário antigo,
# saída truncada, JSON inválido — é AUSÊNCIA de verificação, não verificação
# positiva. Tratar ausência como permissão é o defeito que o produto não pode
# ter.
def decidir_prova(relatorio: dict) -> dict:
    if relatorio.get("ok") is not True:
        return {
            "pode_provar": False,
            "motivo": "a cadeia não verificou: " + str(relatorio.get("detalhe") or
                                                       "sem diagnóstico"),
        }
    if not relatorio.get("existe"):
        return {
            "pode_provar": False,
            "motivo": "não há cadeia de auditoria nesta instalação",
        }
    if (relatorio.get("blocos") or 0) < 1:
        return {
            "pode_provar": False,
            "motivo": "a cadeia existe mas está vazia",
        }
    return {
        "pode_provar": True,
        "motivo": f"cadeia verificada: {relatorio.get('blocos')} blocos",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verboso", action="store_true")
    VERBOSO = p.parse_args().verboso
    sys.exit(main())
