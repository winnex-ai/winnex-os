"""auditoria.py — a prova só sai sobre cadeia verificada.

POR QUE ESTE MÓDULO EXISTE SEPARADO
===================================
MEDIDO 2026-11-24: `Worm::verify()` estava implementado e testado desde sempre,
e nenhuma rota do produto o chamava. O `checklist.py` reimplementava a mesma
regra em Python porque não havia comando — duas implementações de uma regra de
integridade, com a nota de que "o dia em que elas divergirem é o dia em que uma
das duas está errada".

A dívida foi paga em três peças:

  1. `winnex-code --auditar` é o DONO da regra (o `verify()` do C++);
  2. `core/tools/rotacionar_cadeia.py` encerrou a cadeia antiga e abriu uma
     verificável, com o diagnóstico commitado no `genesis-v2`;
  3. ESTE arquivo é a única coisa que o gateway faz com o veredito: decidir se
     pode emitir prova.

Ele é separado do `gateway.py` por um motivo prático: são 13 mil linhas, e uma
função de decisão de integridade enterrada ali não seria exercitável sem subir
o servidor. Aqui ela é pura sobre o relatório do `--auditar`, e o teste
`testes/gateway/test_auditoria.py` a chama exatamente como a rota chama.

A REGRA, E O QUE ELA NÃO FAZ
============================
Não repara, não rotaciona, não apaga nada. Uma auditoria que conserta não é
auditoria. O veredito é sobre PODER PROVAR, e a única ação permitida é recusar.

`ok is not True` (e não `ok is False`) é deliberado: uma resposta sem o campo
— binário antigo, saída truncada, JSON inválido — é AUSÊNCIA de verificação,
não verificação positiva. Tratar ausência como permissão é o defeito que este
módulo existe para impedir.

BSL 1.1 | pay@winnex.ai
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

#: O motor. O mesmo que o resto do gateway chama.
#:
#: O padrão NÃO é vazio: `WINNEX_ENGINE` só existe no env do serviço, e um
#: módulo que só funciona lá dentro não pode ser testado fora — que é o oposto
#: do que este arquivo existe para permitir. O `--auditar` não usa modelo, então
#: o binário instalado basta e a resolução não depende de configuração.
WINNEX_ENGINE = os.getenv("WINNEX_ENGINE") or str(
    Path.home() / ".local" / "bin" / "winnex-code")

#: A base da cadeia que este gateway assina. `--auditar-base` explícito porque
#: a prova tem de ser sobre a cadeia que ele usa, não sobre a de outro usuário.
WORM_BASE = os.getenv(
    "WINNEX_WORM_BASE",
    str(Path.home() / ".winnex-agent" / "worm"))


def decidir_prova(relatorio: dict) -> dict:
    """A regra, sobre a resposta do `--auditar`.

    Pura de propósito: o teste a chama sem servidor, e a rota não pode
    divergir dela sem que o teste mude.
    """
    if relatorio.get("ok") is not True:
        return {
            "pode_provar": False,
            "motivo": "a cadeia não verificou: "
                      + str(relatorio.get("detalhe") or "sem diagnóstico"),
            "blocos": relatorio.get("blocos"),
        }
    if not relatorio.get("existe"):
        return {
            "pode_provar": False,
            "motivo": "não há cadeia de auditoria nesta instalação",
            "blocos": relatorio.get("blocos"),
        }
    if (relatorio.get("blocos") or 0) < 1:
        return {
            "pode_provar": False,
            "motivo": "a cadeia existe mas está vazia",
            "blocos": relatorio.get("blocos"),
        }
    return {
        "pode_provar": True,
        "motivo": f"cadeia verificada: {relatorio.get('blocos')} blocos",
        "blocos": relatorio.get("blocos"),
    }


async def auditar(base: str | None = None, espera: float = 60.0) -> dict:
    """Roda `--auditar` e devolve o relatório. Nunca levanta por integridade.

    Uma falha do BINÁRIO (não existe, não executa, trava) devolve
    `pode_provar: False` com o motivo — pelo mesmo argumento do
    `ok is not True`: não sabendo, não se prova.
    """
    if not WINNEX_ENGINE or not os.access(WINNEX_ENGINE, os.X_OK):
        return {
            "ok": None, "existe": False, "blocos": 0,
            "detalhe": f"o motor não está em {WINNEX_ENGINE or '(vazio)'}",
        }
    argv = [WINNEX_ENGINE, f"--auditar-base={base or WORM_BASE}"]
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        saida, erro = await asyncio.wait_for(proc.communicate(), timeout=espera)
    except (OSError, asyncio.TimeoutError) as exc:
        return {
            "ok": None, "existe": False, "blocos": 0,
            "detalhe": f"a auditoria não respondeu: {type(exc).__name__}",
        }
    try:
        return json.loads(saida.decode("utf-8", "replace"))
    except json.JSONDecodeError:
        return {
            "ok": None, "existe": False, "blocos": 0,
            "detalhe": "a auditoria devolveu saída que não é JSON: "
                       + (saida.decode("utf-8", "replace") or
                          erro.decode("utf-8", "replace"))[:160],
        }


async def veredito(base: str | None = None) -> dict:
    """O que uma rota chama: audita e decide, numa só passada."""
    return decidir_prova(await auditar(base))


# ═══════════════════════════════════════════════════════════════════════════
# A PROVA POR CONSULTA
# ═══════════════════════════════════════════════════════════════════════════
#
# O §17 do TREE.md chamava isto de "passo 3": assinar o commitment, gravar o
# bloco e apontar o QR para o `seq`. O QUE MUDOU AO MEDIR:
#
#   * o commitment existia no motor e NÃO saía — `buscar_madhava` chamava
#     `search()`, que não o devolve. Corrigido (`--prova-consulta`).
#   * a cota não podava nada porque o produto pedia `k = n`. Corrigido.
#   * com isso, a prova passou a ter conteúdo: MEDIDO, 10 de 17 anexos
#     provados fora do top-6, zero violações, `exact_global`.
#
# A GRAVAÇÃO NO WORM DEPENDE DA CADEIA VERIFICAR. É a regra que a §18 pôs na
# frente de tudo: nada de prova sobre o que não foi verificado. Por isso
# `provar_consulta` audita ANTES e recusa depois — e a recusa é o produto,
# não um caso de erro.
#
# O QUE ESTE MÓDULO NÃO É: ele não assina. A assinatura exige a chave privada,
# que mora FORA do gateway (`~/.winnex-agent/rotation.key`, 0600) e cujo dono é
# `core/tools/rotacionar_cadeia.py`. Um gateway que assinasse com a chave da
# cadeia poderia forjar registros que a cadeia aceitaria — exatamente o ataque
# que o header do Madhava neutraliza mantendo a chave fora do binário.


def decisao_de_prova(relatorio: dict) -> dict:
    """A pergunta que o produto faz: esta consulta pode ser PROVADA?

    Diferente de `decidir_prova`, que é sobre a CADEIA. Esta é sobre a
    CONSULTA, e exige três coisas independentes:

      1. a cadeia verifica (sem isso não há onde registrar);
      2. o método produziu um commitment (sem isso não há o que registrar);
      3. a invariante `excluidos <= N - K` vale, com K verificável.

    A terceira é a que fecha o buraco de 2026-11-24: a primeira versão da
    checagem passava por vacuidade porque o motor devolvia `K = 0`. Uma
    invariante que passa por vacuidade não é checada — é decorada.
    """
    if not relatorio:
        return {"pode_provar": False, "motivo": "a consulta não devolveu resultado"}
    if not relatorio.get("tem_commitment"):
        return {
            "pode_provar": False,
            "motivo": "a consulta não produziu certificado "
                      "(o método não rodou ou o pool não sustentou o K)",
        }
    c = relatorio.get("commitment") or {}
    garantia = relatorio.get("garantia_de_recall") or c.get("recall_guarantee")
    if garantia not in ("exact_global", "pool_only"):
        return {
            "pode_provar": False,
            "motivo": f"garantia de recall não reconhecida: {garantia!r}",
        }
    if c.get("bound_violations", 1) != 0:
        return {
            "pode_provar": False,
            "motivo": f"a cota foi violada {c.get('bound_violations')} vez(es) — "
                      "o bound não pode ser violado por construção, então o "
                      "índice não é confiável",
        }
    if not relatorio.get("invariante_excluidos_le_n_menos_k"):
        return {
            "pode_provar": False,
            "motivo": "a invariante excluídos <= N-K não vale para esta consulta",
        }
    return {
        "pode_provar": True,
        "motivo": (f"{c.get('pruned_by_bound', 0)} de {c.get('n_corpus', 0)} "
                   f"documentos provados fora do top-{relatorio.get('k_da_prova')}"),
        "garantia": garantia,
        "escopo": ("o top-K devolvido É o top-K global, por prova"
                   if garantia == "exact_global"
                   else "a exclusão vale contra o top-K do pool, não do corpus"),
    }


async def provar_consulta(pergunta: str, sessao: str,
                          espera: float = 120.0) -> dict:
    """Roda `--prova-consulta` e devolve a prova, ou a recusa COM motivo."""
    if not WINNEX_ENGINE or not os.access(WINNEX_ENGINE, os.X_OK):
        return {"pode_provar": False,
                "motivo": f"o motor não está em {WINNEX_ENGINE or '(vazio)'}"}
    argv = [WINNEX_ENGINE, "--prova-consulta", pergunta]
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            env={**os.environ, "WNNEX_SESSION_DIR": str(sessao)},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        saida, erro = await asyncio.wait_for(proc.communicate(), timeout=espera)
    except (OSError, asyncio.TimeoutError) as exc:
        return {"pode_provar": False,
                "motivo": f"a prova não respondeu: {type(exc).__name__}"}
    try:
        relatorio = json.loads(saida.decode("utf-8", "replace"))
    except json.JSONDecodeError:
        return {"pode_provar": False,
                "motivo": "a prova devolveu saída que não é JSON: "
                          + (saida.decode("utf-8", "replace") or
                             erro.decode("utf-8", "replace"))[:160]}
    if relatorio.get("erro"):
        return {"pode_provar": False, "motivo": str(relatorio["erro"])}
    decisao = decisao_de_prova(relatorio)
    decisao["prova"] = relatorio
    return decisao


def qr_ascii(texto: str) -> str:
    """Um QR em blocos de texto, para terminal e para SVG inline.

    Por que gerar aqui e não desenhar no navegador: o certificado tem de ser
    verificável SEM a página. Um QR é a forma de um auditor com um telefone
    conferir o `seq` do bloco a partir do papel — e o conteúdo é curto o
    bastante (a URL da prova) para caber numa versão 3.

    Sem dependência: `qrcode` está instalado, e o fallback devolve vazio em vez
    de levantar — uma prova sem QR ainda é uma prova; um endpoint que devolve
    500 por falta de uma biblioteca gráfica não é.
    """
    try:
        import qrcode                                    # noqa: PLC0415
    except ImportError:
        return ""
    try:
        q = qrcode.QRCode(border=1, box_size=1)
        q.add_data(texto)
        q.make(fit=True)
        m = q.get_matrix()
    except Exception:                                    # noqa: BLE001
        return ""
    # Meio-bloco: uma linha de texto cobre DUAS linhas de módulos, o que
    # mantém a proporção sem precisar de fonte monoespaçada quadrada.
    linhas = []
    for y in range(0, len(m), 2):
        linha = []
        for x in range(len(m[0])):
            cima = m[y][x]
            baixo = m[y + 1][x] if y + 1 < len(m) else False
            linha.append("█" if cima and baixo else
                         "▀" if cima else
                         "▄" if baixo else " ")
        linhas.append("".join(linha))
    return "\n".join(linhas)
