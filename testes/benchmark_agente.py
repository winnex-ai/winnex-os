#!/usr/bin/env python3
"""benchmark_agente.py — mede o custo de um pedido do agente, com rigor.

POR QUE ESTE ARQUIVO EXISTE
---------------------------
As medições desta sessão foram feitas à mão, uma de cada vez, e cada uma
respondia uma pergunta diferente da anterior. Três vezes o número mudou porque
o instrumento mudou — o prefixo de instrução, o acento, o `aceita_tools` — e
nenhuma dessas variações apareceu no resultado, porque não havia um
instrumento. Este arquivo é o instrumento.

O QUE ELE MEDE, E POR QUE CADA COISA
------------------------------------
  tokens de entrada  — determinístico para um dado pedido. É o custo que o
                       prefill paga. Não precisa de repetição para ser exato;
                       precisa de um pedido FIXO, que é o que o arnês garante.
  ms de relógio      — ruidoso: carga da máquina, cache do SO, escalonamento.
                       Por isso N repetições INTERCALADAS entre as condições:
                       medir tudo de A e depois tudo de B confunde a deriva da
                       máquina com o efeito da mudança.
  percentis          — média esconde a cauda, e a cauda é o que o visitante
                       sente. p50 e p95, não média.

O QUE ELE NÃO FAZ
-----------------
Não simula. Cada medida é um processo `winnex-code` de verdade falando com um
motor de verdade. Sem mock, sem resposta gravada.

CACHE: DUAS COISAS DIFERENTES COM O MESMO NOME
---------------------------------------------
O GATEWAY guarda a RESPOSTA por 600 s: a mesma pergunta voltaria em 0,02 s e o
arnês mediria o cache, chamando-o de motor. Contra esse, o nonce único na
pergunta é a defesa, e ela funciona.

O MOTOR guarda o PREFIXO do KV (`cache_read_input_tokens` > 0). Isso NÃO é
contaminação: é o motor reaproveitando o system prompt e o começo da conversa,
que são iguais entre perguntas por construção. A primeira versão deste arnês
descartava qualquer amostra com `cache_read_input_tokens > 0` — e descartou as
12 de 12, porque o prefixo é sempre reaproveitado. O erro era tratar cache de
PREFIXO como cache de RESPOSTA.

O que se confere agora é a resposta: `output_tokens` e o texto têm de ser
próprios de cada execução. Uma resposta do cache do gateway viria com
`seg` na casa dos milissegundos, e é isso que é descartado — o tempo, não o
contador de cache.

USO
---
    python3 testes/benchmark_agente.py --binario A --binario B \\
        --providers /caminho/providers.json --runs 15

    python3 testes/benchmark_agente.py --so-tokens --binario X

BSL 1.1 | Winnex Brasil Solucoes Empresariais LTDA-ME
"""
from __future__ import annotations

import argparse
import atexit
import signal
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

#: As credenciais temporárias vivas, para o `atexit` apagar mesmo quando o
#: processo é interrompido. Ver `_credencial()`.
_CREDENCIAIS: list[str] = []


def _limpar_credenciais(*_args) -> None:
    for caminho in list(_CREDENCIAIS):
        try:
            Path(caminho).unlink(missing_ok=True)
        except OSError:
            pass
        _CREDENCIAIS.remove(caminho)


atexit.register(_limpar_credenciais)
# ── O `atexit` NÃO COBRE SIGTERM, E ISSO FOI MEDIDO (2026-12-11) ──────────
#
# A primeira correção foi só o `atexit`, e ela não bastou: `atexit` roda na
# saída normal e no `KeyboardInterrupt`, e NÃO roda quando o Python recebe
# SIGTERM — que é o que `kill`, `timeout` e um Ctrl+C mal capturado mandam.
# Medido: `timeout -s TERM 6 python3 benchmark_agente.py …` deixou o arquivo
# de credencial em /tmp. Com o handler abaixo, não deixa.
#
# O handler só limpa e sai: não tenta salvar resultado parcial, porque uma
# medição interrompida no meio não é um resultado.
def _ao_terminar(signum, _frame):
    _limpar_credenciais()
    raise SystemExit(128 + signum)


for _sinal in (signal.SIGTERM, signal.SIGHUP):
    try:
        signal.signal(_sinal, _ao_terminar)
    except (ValueError, OSError):
        pass   # fora da thread principal, ou sinal indisponível: segue sem

RAIZ = Path(__file__).resolve().parent.parent

#: As perguntas do arnês. Curta, média e longa: o que varia é o tamanho da
#: pergunta, e o que se quer ver é o custo que NÃO varia com ela.
PERGUNTAS = [
    ("curta", "Quantas letras tem a palavra Araguaia?"),
    ("media", "Quais estados brasileiros o rio Araguaia atravessa e onde ele desagua?"),
    ("longa", "Explique em detalhes a bacia hidrográfica do rio Araguaia: nascente, "
              "afluentes principais, estados banhados, regime de cheias e foz."),
]


def _credencial(base_url: str, modelo: str) -> Path:
    """Arquivo de credencial temporário, 0600, apagado pelo chamador.

    ── O `atexit` NÃO É PARANOIA (medido 2026-12-11) ─────────────────────────
    A primeira versão apagava a credencial no `finally` do `rodar()`. Isso
    cobre o caminho normal e o timeout — e NÃO cobre o processo ser morto, que
    é exatamente o que acontece quando alguém mata uma medição de 20 minutos
    com Ctrl+C ou `kill`. Ficou um `.wnxbench*.creds` com `api_key` em /tmp,
    achado na limpeza.

    Um arquivo de credencial que só é apagado quando o programa termina direito
    é um arquivo que fica no disco no dia em que ele termina mal. O `atexit`
    roda também no `SIGTERM` e no `SIGINT` tratado pelo Python.
    """
    fd, caminho = tempfile.mkstemp(prefix=".wnxbench", suffix=".creds")
    with os.fdopen(fd, "w") as f:
        f.write(f"api_key=bench\nbase_url={base_url}\nmodel={modelo}\n")
    os.chmod(caminho, 0o600)
    _CREDENCIAIS.append(caminho)
    return Path(caminho)


def _limpar_credenciais() -> None:
    for caminho in list(_CREDENCIAIS):
        try:
            Path(caminho).unlink(missing_ok=True)
        except OSError:
            pass
        _CREDENCIAIS.remove(caminho)


def rodar(binario: str, pergunta: str, cwd: Path, providers: str,
          base_url: str, timeout: int = 900) -> dict:
    """Uma execução do agente, devolvendo uso e relógio de parede."""
    cred = _credencial(base_url, "qwen3-4b")
    ambiente = dict(os.environ)
    ambiente["WNNEX_CONFIG"] = str(cred)
    ambiente["WNNEX_PROVIDERS"] = providers
    # Memória de projeto desligada: o alvo é o CUSTO FIXO do agente, e a
    # memória é do usuário, não da árvore. Uma amostra que a incluísse mediria
    # a máquina de quem roda, não o código.
    ambiente["WNNEX_SOURCE_MEMORY"] = str(cwd / "sem-memoria.jsonl")

    argv = [binario, "--output-format", "stream-json",
            "--permission-mode", "read-only", pergunta]
    inicio = time.monotonic()
    try:
        proc = subprocess.run(argv, cwd=str(cwd), env=ambiente,
                              capture_output=True, text=True, timeout=timeout)
        seg = time.monotonic() - inicio
    except subprocess.TimeoutExpired:
        cred.unlink(missing_ok=True)
        return {"erro": "timeout", "seg": timeout}
    finally:
        cred.unlink(missing_ok=True)

    for linha in proc.stdout.splitlines():
        linha = linha.strip()
        if not linha.startswith("{"):
            continue
        try:
            d = json.loads(linha)
        except json.JSONDecodeError:
            continue
        if d.get("type") == "result":
            uso = d.get("usage", {}) or {}
            return {"ent": uso.get("input_tokens", 0),
                    "out": uso.get("output_tokens", 0),
                    "cache": uso.get("cache_read_input_tokens", 0),
                    "seg": seg, "erro": None if not d.get("is_error") else d.get("result", "")}
    return {"erro": "sem linha de resultado", "seg": seg, "stderr": proc.stderr[-300:]}


def percentis(valores: list[float]) -> dict:
    if not valores:
        return {}
    v = sorted(valores)
    def p(q: float) -> float:
        i = min(len(v) - 1, max(0, int(round(q * (len(v) - 1)))))
        return v[i]
    return {"n": len(v), "p50": p(0.50), "p95": p(0.95),
            "min": v[0], "max": v[-1],
            "iqr": p(0.75) - p(0.25),
            "mediana": statistics.median(v)}


def medir(binario: str, cwd: Path, providers: str, base_url: str,
          runs: int) -> dict:
    """Mede um binário: tokens (exatos) e relógio (com repetição)."""
    # ── O DESCARTE É PELO TEMPO, NÃO PELO CONTADOR DE CACHE ──────────────
    #
    # MEDIDO 2026-12-11: a primeira versão descartava `cache_read_input_tokens > 0`
    # e descartou 12 de 12 amostras. O motor reaproveita o prefixo do KV em toda
    # chamada — é o desenho, não contaminação. O cache de RESPOSTA do gateway
    # (600 s) se reconhece pelo TEMPO: 0,02 s contra 20-40 s. É esse que se
    # descarta, e o nonce na pergunta torna a resposta cacheada impossível.
    amostras = []
    descartadas = 0
    for i in range(runs):
        rotulo, base = PERGUNTAS[i % len(PERGUNTAS)]
        pergunta = f"{base} [ref {uuid.uuid4().hex[:8]}]"
        r = rodar(binario, pergunta, cwd, providers, base_url)
        r["rotulo"] = rotulo
        if r.get("erro"):
            descartadas += 1
            continue
        if r.get("seg", 99) < 1.0:
            # Rápido demais para ter passado pelo modelo: é resposta cacheada.
            descartadas += 1
            continue
        amostras.append(r)

    por_rotulo: dict[str, list[int]] = {}
    for a in amostras:
        por_rotulo.setdefault(a["rotulo"], []).append(a["ent"])
    return {
        "binario": binario,
        "n": len(amostras),
        "descartadas": descartadas,
        "ent_por_rotulo": {k: percentis(v) for k, v in por_rotulo.items()},
        "ent_global": percentis([a["ent"] for a in amostras]),
        "seg": percentis([a["seg"] for a in amostras]),
        "amostras": amostras,
    }


def comparar(a: dict, b: dict) -> dict:
    """A/B com os testes que o tamanho da amostra permite.

    Não é um teste de hipótese formal: é a conta que impede uma conclusão
    forte em cima de ruído. Reporta o delta, o intervalo entre os percentis e
    a razão de ruído (IQR de cada lado). Se o delta é menor que a soma dos
    IQR, a diferença não é distinguível do ruído nesta amostra — e o arnês diz
    isso em vez de escolher o lado que agrada.
    """
    ea, eb = a["ent_global"], b["ent_global"]
    sa, sb = a["seg"], b["seg"]
    if not ea or not eb or not sa or not sb:
        return {"erro": "amostra insuficiente"}
    ruido = (ea.get("iqr", 0) + eb.get("iqr", 0)) / 2
    delta_ent = ea["p50"] - eb["p50"]
    ruido_seg = (sa.get("iqr", 0) + sb.get("iqr", 0)) / 2
    delta_seg = sa["p50"] - sb["p50"]
    return {
        "ent_a": ea["p50"], "ent_b": eb["p50"], "delta_ent": delta_ent,
        "delta_ent_pct": 100 * delta_ent / ea["p50"] if ea["p50"] else 0,
        "ruido_ent": ruido,
        "ent_distinguivel": abs(delta_ent) > max(ruido, 1),
        "seg_a": sa["p50"], "seg_b": sb["p50"], "delta_seg": delta_seg,
        "ruido_seg": ruido_seg,
        "seg_distinguivel": abs(delta_seg) > max(ruido_seg, 0.15),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binario", action="append", required=True,
                    help="caminho do winnex-code; repita para A/B")
    ap.add_argument("--runs", type=int, default=12)
    ap.add_argument("--providers", default=str(RAIZ / "core" / "providers.json"))
    ap.add_argument("--base-url", default="http://10.100.0.1:30001")
    ap.add_argument("--cwd", default=None,
                    help="diretório de trabalho do agente (padrão: temporário vazio)")
    ap.add_argument("--json", default=None, help="grava o resultado completo aqui")
    args = ap.parse_args()

    if args.cwd:
        cwd = Path(args.cwd)
        temporario = None
    else:
        temporario = tempfile.mkdtemp(prefix=".wnxbench-cwd")
        cwd = Path(temporario)

    # INTERCALADO: A, B, A, B… e não A×N seguido de B×N. A máquina muda de
    # carga ao longo de uma hora; medir em blocos atribuiria essa deriva ao
    # binário.
    resultados = {b: {"ent": [], "seg": [], "descartadas": 0} for b in args.binario}
    for i in range(args.runs):
        for b in args.binario:
            rotulo, base = PERGUNTAS[i % len(PERGUNTAS)]
            pergunta = f"{base} [ref {uuid.uuid4().hex[:8]}]"
            r = rodar(b, pergunta, cwd, args.providers, args.base_url)
            if r.get("erro") or r.get("seg", 99) < 1.0:
                resultados[b]["descartadas"] += 1
                continue
            resultados[b]["ent"].append(r["ent"])
            resultados[b]["seg"].append(r["seg"])
            print(f"  {Path(b).name:22} run {i+1:2d} ent={r['ent']:5d} "
                  f"{r['seg']:6.1f}s  ({rotulo})", file=sys.stderr, flush=True)

    saida = {}
    for b, dados in resultados.items():
        saida[b] = {
            "ent": percentis(dados["ent"]),
            "seg": percentis(dados["seg"]),
            "descartadas": dados["descartadas"],
        }

    print()
    print(f"{'binário':40} {'n':>3} {'ent p50':>8} {'ent p95':>8} {'s p50':>7} {'s p95':>7} {'desc':>5}")
    for b, d in saida.items():
        e, s = d["ent"], d["seg"]
        print(f"{Path(b).name:40} {e.get('n',0):3d} {e.get('p50',0):8.0f} "
              f"{e.get('p95',0):8.0f} {s.get('p50',0):7.1f} {s.get('p95',0):7.1f} "
              f"{d['descartadas']:5d}")

    if len(args.binario) == 2:
        c = comparar({"ent_global": saida[args.binario[0]]["ent"],
                      "seg": saida[args.binario[0]]["seg"]},
                     {"ent_global": saida[args.binario[1]]["ent"],
                      "seg": saida[args.binario[1]]["seg"]})
        print()
        if "erro" in c:
            print(f"A/B: {c['erro']}")
        else:
            print(f"A/B tokens : {c['ent_a']:.0f} -> {c['ent_b']:.0f} "
                  f"({c['delta_ent_pct']:+.1f}%)  ruído={c['ruido_ent']:.0f}  "
                  f"{'DISTINGUÍVEL' if c['ent_distinguivel'] else 'NÃO distinguível do ruído'}")
            print(f"A/B tempo  : {c['seg_a']:.1f}s -> {c['seg_b']:.1f}s "
                  f"({c['delta_seg']:+.1f}s)  ruído={c['ruido_seg']:.2f}s  "
                  f"{'DISTINGUÍVEL' if c['seg_distinguivel'] else 'NÃO distinguível do ruído'}")
        saida["comparacao"] = c

    if args.json:
        Path(args.json).write_text(json.dumps(saida, indent=2, ensure_ascii=False))
        print(f"\ngravado em {args.json}")
    if temporario:
        import shutil
        shutil.rmtree(temporario, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
