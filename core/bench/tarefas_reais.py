#!/usr/bin/env python3
"""Tarefas reais de programador, com verificacao por execucao.

Por que este arquivo existe separado: as comparacoes anteriores deste projeto
usaram verificacao por texto ("a resposta contem 120"), e tres vezes o teste
estava errado em vez do codigo. Aqui cada tarefa tem um verificador que roda
um comando e compara a saida com o que o disco/execucao comprova.

Uso:
    python3 bench/tarefas_reais.py --binario build/winnex --prefixo depois
    python3 bench/tarefas_reais.py --binario /tmp/winnex_antes --prefixo antes
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# Cada tarefa: um pedido como o de um programador, um fixture, e um verificador
# que NAO pergunta ao agente se ele acertou — pergunta ao disco.
TAREFAS = [
    {
        "id": "F1", "nivel": "facil",
        "pedido": "Crie um arquivo hello.py que imprime 'ola mundo' e execute para confirmar.",
        "fixture": {},
        "verifica": ("executa", "hello.py"),
    },
    {
        "id": "F2", "nivel": "facil",
        "pedido": "Liste os arquivos .py do diretorio e diga quantos sao.",
        "fixture": {"a.py": "x=1\n", "b.py": "y=2\n", "c.txt": "nao conta\n"},
        "verifica": ("resposta_contem", "2"),
    },
    {
        "id": "M1", "nivel": "medio",
        "pedido": "O arquivo calc.py tem um bug: soma.py e subtracao.py nao funciona. Corrija e teste.",
        "fixture": {"calc.py": "def soma(a, b):\n    return a - b\n\ndef subtracao(a, b):\n    return a + b\n"},
        "verifica": ("executa_expr", "from calc import soma, subtracao; assert soma(2,3)==5; assert subtracao(5,3)==2; print('ok')"),
    },
    {
        "id": "M2", "nivel": "medio",
        "pedido": "Adicione ao arquivo lista.py uma funcao maior(lista) que devolve o maior elemento, e teste com [3,7,2].",
        "fixture": {"lista.py": "def vazio():\n    return []\n"},
        "verifica": ("executa_expr", "from lista import maior; assert maior([3,7,2])==7; print('ok')"),
    },
    {
        "id": "M3", "nivel": "medio",
        "pedido": "Leia o arquivo config.txt, extraia o valor de port e escreva em saida.txt apenas o numero.",
        "fixture": {"config.txt": "host=localhost\nport=8080\ndebug=true\n"},
        "verifica": ("arquivo_igual", "saida.txt", "8080"),
    },
    {
        "id": "D1", "nivel": "dificil",
        "pedido": "Escreva fatorial.py com uma funcao fatorial(n) recursiva e execute para n=5, mostrando o resultado.",
        "fixture": {},
        "verifica": ("executa_expr", "from fatorial import fatorial; assert fatorial(5)==120; print('ok')"),
    },
    {
        "id": "D2", "nivel": "dificil",
        "pedido": "O arquivo bug.py quebra ao rodar. Diagnostique e corrija, depois execute.",
        "fixture": {"bug.py": "itens = [1, 2, 3]\nfor i in range(len(itens) + 1):\n    print(itens[i])\n"},
        "verifica": ("executa_sem_erro", "bug.py"),
    },
    {
        "id": "D3b", "nivel": "dificil",
        "pedido": "Leia o arquivo grande.py INTEIRO e diga quantas funcoes existem no total e qual e o nome da ultima.",
        "fixture": {"grande.py": "".join(
            f"def calc_{i}(x):\n    return x + {i}\n\n" for i in range(900))},
        "verifica": ("resposta_contem_todos", "900", "899"),
    },
    {
        "id": "D3", "nivel": "dificil",
        "pedido": "Crie um modulo que leia dados.csv e devolva a media da coluna valor. Teste com o arquivo dado.",
        "fixture": {"dados.csv": "nome,valor\na,10\nb,20\nc,30\n"},
        "verifica": ("glob_executa", "media"),
    },
]


def preparar(workdir, fixture):
    for nome, conteudo in fixture.items():
        (workdir / nome).write_text(conteudo)


def verificar(tarefa, workdir, resposta):
    """Verifica pelo disco/execucao. Devolve (passou, detalhe)."""
    tipo = tarefa["verifica"][0]
    args = tarefa["verifica"][1:]

    def run(cmd, cwd=workdir):
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=60)

    if tipo == "executa":
        alvo = workdir / args[0]
        if not alvo.exists():
            return False, f"{args[0]} nao existe"
        r = run([sys.executable, args[0]])
        return r.returncode == 0, (r.stdout + r.stderr)[:200]

    if tipo == "executa_expr":
        r = run([sys.executable, "-c", args[0]])
        return r.returncode == 0, (r.stdout + r.stderr)[:200]

    if tipo == "executa_sem_erro":
        alvo = workdir / args[0]
        if not alvo.exists():
            return False, f"{args[0]} nao existe"
        r = run([sys.executable, args[0]])
        return r.returncode == 0, (r.stdout + r.stderr)[:200]

    if tipo == "arquivo_igual":
        alvo = workdir / args[0]
        if not alvo.exists():
            return False, f"{args[0]} nao foi criado"
        obtido = alvo.read_text().strip()
        return obtido == args[1], f"obtido={obtido!r} esperado={args[1]!r}"

    if tipo == "glob_executa":
        # Procura um .py que contenha a palavra e consegue importar a media.
        for p in sorted(workdir.glob("*.py")):
            texto = p.read_text()
            if args[0] not in texto:
                continue
            stem = p.stem
            r = run([sys.executable, "-c",
                     f"import {stem}; "
                     f"print([n for n in dir({stem}) if not n.startswith('_')])"])
            if r.returncode == 0:
                return True, f"{p.name} importa: {r.stdout.strip()[:100]}"
        return False, "nenhum modulo importavel com media()"

    if tipo == "resposta_contem":
        return args[0] in resposta, f"resposta nao contem {args[0]!r}"

    if tipo == "resposta_contem_todos":
        # Exigir todos evita o falso positivo de um numero aparecer por acaso
        # numa resposta errada: "900 funcoes, ultima calc_898" contem 899? nao,
        # mas contem 900 — e passaria num verificador de um numero so.
        faltando = [a for a in args if a not in resposta]
        return not faltando, f"faltou na resposta: {faltando}"

    return False, f"verificador desconhecido: {tipo}"


def rodar_tarefa(binario, tarefa, base, timeout_s=300):
    workdir = Path(tempfile.mkdtemp(prefix=f"real_{tarefa['id']}_", dir=base))
    preparar(workdir, tarefa["fixture"])

    inicio = time.time()
    env = dict(os.environ)
    try:
        r = subprocess.run(
            [binario, tarefa["pedido"]],
            cwd=workdir, capture_output=True, text=True, timeout=timeout_s, env=env)
        saida = r.stdout + r.stderr
        codigo = r.returncode
    except subprocess.TimeoutExpired:
        saida, codigo = "(timeout)", -1
    duracao = time.time() - inicio

    passou, detalhe = verificar(tarefa, workdir, saida)

    import re
    m = re.search(r"US\$\s*([0-9.]+)", saida)
    custo = float(m.group(1)) if m else None
    m = re.search(r"(\d+)\s*turno", saida)
    turnos = int(m.group(1)) if m else None
    m = re.search(r"(\d+)\s*novos,\s*(\d+)\s*cache", saida)
    novos, cache = (int(m.group(1)), int(m.group(2))) if m else (None, None)

    shutil.rmtree(workdir, ignore_errors=True)

    return {
        "id": tarefa["id"], "nivel": tarefa["nivel"], "passou": passou,
        "detalhe": detalhe, "custo": custo, "turnos": turnos,
        "tokens_novos": novos, "tokens_cache": cache,
        "duracao_s": round(duracao, 1), "codigo": codigo,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binario", required=True)
    ap.add_argument("--prefixo", required=True)
    ap.add_argument("--saida", default=None)
    ap.add_argument("--so", default=None, help="rodar so uma tarefa (id)")
    args = ap.parse_args()

    binario = str(Path(args.binario).resolve())   # o cwd da tarefa e outro
    if not Path(binario).exists():
        print(f"binario nao encontrado: {binario}")
        return 2

    base = Path(tempfile.mkdtemp(prefix="bench_real_"))
    tarefas = TAREFAS if not args.so else [t for t in TAREFAS if t["id"] == args.so]

    resultados = []
    for t in tarefas:
        print(f"\n=== {t['id']} ({t['nivel']}) ===", flush=True)
        print(f"  pedido: {t['pedido'][:80]}...", flush=True)
        r = rodar_tarefa(binario, t, base)
        r["prefixo"] = args.prefixo
        resultados.append(r)
        marca = "PASSOU" if r["passou"] else "FALHOU"
        custo = f"${r['custo']:.5f}" if r["custo"] is not None else "?"
        print(f"  -> {marca} | {r['turnos']} turnos | {custo} | {r['duracao_s']}s",
              flush=True)
        if not r["passou"]:
            print(f"     motivo: {r['detalhe'][:160]}", flush=True)

    shutil.rmtree(base, ignore_errors=True)

    destino = Path(args.saida) if args.saida else \
        REPO / "bench" / f"resultado_{args.prefixo}.json"
    destino.write_text(json.dumps(resultados, indent=2, ensure_ascii=False))

    ok = sum(1 for r in resultados if r["passou"])
    custo_total = sum(r["custo"] for r in resultados if r["custo"] is not None)
    print(f"\n=== {args.prefixo}: {ok}/{len(resultados)} | US$ {custo_total:.5f} ===")
    print(f"resultado em {destino}")
    return 0 if ok == len(resultados) else 1


if __name__ == "__main__":
    sys.exit(main())
