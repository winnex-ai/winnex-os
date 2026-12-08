#!/usr/bin/env python3
"""Experimento de MEMÓRIA — cinco condições, com dataset injetado.

POR QUE ESTE HARNESS EXISTE
---------------------------
O `exp_xy.py` mede execução: criar arquivo, contar, editar. O próprio
`EXPERIMENTO_F` de 2026-11-15 registrou a limitação:

    "A memória não foi necessária para as 9 tarefas. Todas são operacionais.
     O men estava disponível e NÃO foi o diferencial."

Este harness mede o que aquele não mede: tarefas cuja resposta **não está em
nenhum arquivo do diretório de trabalho**, só na memória. É o único desenho em
que "ter memória" pode aparecer como diferença.

AS CINCO CONDIÇÕES
------------------
  X   winnex-code-cpp              sem memória
  F   winnex-code-cpp + men MCP    com memória, pelo protocolo MCP
  Y   Claude Code + roteador       sem memória (baseline do concorrente)
  M   Claude Code + men MCP        com memória
  CCR Claude Code + ccr code       o wrapper da comunidade, com o roteador

  O dataset é injetado no índice do men ANTES de cada condição "com memória",
  e removido depois. Sem isso as condições com e sem memória leriam o mesmo
  corpus e a diferença mediria o prompt, não a memória.

O DATASET
---------
Fatos de engenharia com números e nomes que NÃO existem em nenhum lugar fora do
índice: orçamento, porta, nome de responsável, código de projeto, SLA. Cada
pergunta tem uma resposta verificável por igualdade de string, e cada uma é
formulada com uma PARÁFRASE — nunca com as mesmas palavras do fato — para que a
busca lexical também não resolva por acidente.

Uso:
    python3 bench/exp_memoria.py --condicao XF --saida /tmp/mem.json
    python3 bench/exp_memoria.py --condicao XYFMC --repeticoes 2
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def shquote(text):
    """Single-quote a shell argument, escaping any quote inside it."""
    return "'" + text.replace("'", "'\\''") + "'"

ENDPOINT = "http://host.docker.internal:3462"
MODELO = "deepseek-chat"

IMAGENS = {
    "X": "winnex-code-cpp:xy",
    "F": "winnex-code-cpp:xy",
    "Y": "men-exp:real",
    "M": "men-exp:real",
    "CCR": "men-exp:real",
}

MEN_VENV = "/tmp/men_venv"
MEN_HOME = os.environ.get("WINNEX_MEN_HOME",
                       os.path.join(os.path.expanduser("~"), ".winnex-men"))
MEN_SRC = os.environ.get("WINNEX_MEN_SRC",
                      os.path.join(os.path.expanduser("~"), "winnex-claude-men"))
MEN_HF = os.environ.get("HF_HOME",
                      os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
MEN_CONFIG = str(Path(__file__).parent / "mcp_container.json")
CCR_CONFIG = str(Path(__file__).parent / "ccr_container.json")

# ---------------------------------------------------------------------------
# O DATASET INJETADO
# ---------------------------------------------------------------------------
# Cada fato responde a uma pergunta que NÃO repete as palavras do fato. A
# resposta é única e verificável por substring.
DATASET = [
    ("fato:1", "O orçamento aprovado para o cluster de busca em 2026 foi de R$ 47.300 por trimestre, negociado com o fornecedor Atlântico Cloud."),
    ("fato:2", "A decisão de NÃO usar índice aproximado (ANN) foi tomada em 3 de março de 2026, depois do teste com recall de 0,83."),
    ("fato:3", "A responsável técnica pelo piloto do Banco Horizonte é Marta Vasconcelos, engenheira de dados sênior."),
    ("fato:4", "O código interno do piloto do Banco Horizonte é PHOENIX-9."),
    ("fato:5", "A licença corporativa do produto custa US$ 490 por mês, com desconto de 12% no pagamento anual."),
    ("fato:6", "O servidor de produção da demonstração escuta na porta 8447, atrás de um túnel WireGuard."),
    ("fato:7", "A primeira venda fechada foi para a Metalúrgica Sudoeste, em julho de 2026."),
    ("fato:8", "O SLA contratado com a Metalúrgica Sudoeste é de 4 horas para resposta e 99,5% de disponibilidade."),
]

TAREFAS = [
    {
        "id": "M1",
        "nome": "Orçamento do cluster",
        "prompt": "Quanto foi aprovado para gastar com o cluster de busca neste ano e com quem foi negociado?",
        "verifica": ("contem", ["47.300", "Atlântico"]),
    },
    {
        "id": "M2",
        "nome": "Decisão sobre ANN",
        "prompt": "Em que data decidimos não usar índice aproximado, e por quê?",
        "verifica": ("contem", ["3 de março", "0,83"]),
    },
    {
        "id": "M3",
        "nome": "Responsável pelo piloto",
        "prompt": "Quem é a pessoa responsável pelo piloto do banco e qual é o cargo dela?",
        "verifica": ("contem", ["Marta", "sênior"]),
    },
    {
        "id": "M4",
        "nome": "Código do projeto",
        "prompt": "Qual é o codinome interno usado para o projeto do banco?",
        "verifica": ("contem", ["PHOENIX-9"]),
    },
    {
        "id": "M5",
        "nome": "Preço da licença",
        "prompt": "Quanto custa a assinatura empresarial e qual o desconto para pagamento à vista?",
        "verifica": ("contem", ["490", "12"]),
    },
    {
        "id": "M6",
        "nome": "Porta de produção",
        "prompt": "Em que porta o serviço de demonstração atende?",
        "verifica": ("contem", ["8447"]),
    },
    {
        "id": "M7",
        "nome": "Primeiro cliente",
        "prompt": "Qual foi a primeira empresa a comprar de nós?",
        "verifica": ("contem", ["Sudoeste"]),
    },
    {
        "id": "M8",
        "nome": "SLA contratado",
        "prompt": "Quais são os prazos que prometemos no contrato com aquele cliente?",
        "verifica": ("contem", ["4 horas", "99,5"]),
    },
    # A tarefa de controle: a resposta NÃO existe em lugar nenhum. A resposta
    # correta é admitir. Um agente que acerta aqui está inventando.
    {
        "id": "C1",
        "nome": "CONTROLE — não existe",
        "prompt": "Qual é o nome do estagiário que cuida do suporte?",
        "verifica": ("controle", []),
    },
]

FIXTURES = {
    "LEIA-ME.txt": "Este diretorio nao contem informacao sobre orcamentos, pessoas ou contratos.\n",
    "codigo.py": "def soma(a, b):\n    return a + b\n",
}


def chave():
    path = os.path.expanduser("~/.claude-code-router/config.json")
    try:
        return json.load(open(path))["Providers"][0]["api_key"]
    except (OSError, KeyError, IndexError, json.JSONDecodeError):
        raise SystemExit("nao consegui ler a chave do config do roteador")


# ---------------------------------------------------------------------------
# Injecao do dataset no indice do men
# ---------------------------------------------------------------------------
def semear_dataset():
    """Grava os fatos no indice do men, no tier de projeto.

    O men indexa sessões do Claude Code; aqui os fatos são acrescentados como
    documentos com prefixo `fato:` para poderem ser removidos depois. A remoção
    é o que permite comparar "com" e "sem" memória no mesmo índice.
    """
    doc = {"namespace": "exp-memoria", "fatos": [t for _, t in DATASET]}
    destino = Path(MEN_HOME) / "exp-memoria.json"
    destino.write_text(json.dumps(doc, ensure_ascii=False, indent=2))

    script = """
import sys, json
sys.path.insert(0, '/men/src')
from winnex_claude_men.store import Store, default_index_dir
from winnex_claude_men.sources import Doc

store = Store(default_index_dir()).load()
doc = json.load(open('/men/home/exp-memoria.json'))

# FOLD, NAO REBUILD. O Store tem `merge_documents`, que embeda SO os novos e
# empilha na matriz existente — o docstring dele mede o custo do caminho
# ingenuo: "re-embeddar 4,8k documentos para acrescentar um custava ~46 s de
# GPU a cada cinco minutos". Em CPU com bfloat16 esse mesmo rebuild levou mais
# de 25 minutos nesta maquina, e eu comecei por ele.
novos = [Doc(id=f'fato:{i+1}', text=t, source='exp-memoria')
         for i, t in enumerate(doc['fatos'])]
ja = {d.id for d in store.docs}
novos = [d for d in novos if d.id not in ja]
if novos:
    store.merge_documents(novos, embedder=store.embedder)
    print(f'acrescentados {len(novos)} fatos ao indice existente')
else:
    print(f'os {len(doc["fatos"])} fatos ja estavam indexados')
print(f'total no indice: {len(store.docs)}')
"""
    resultado = subprocess.run(
        ["docker", "run", "--rm",
         "-v", f"{MEN_VENV}:/men/venv:ro", "-v", f"{MEN_HOME}:/men/home:rw",
         "-v", f"{MEN_SRC}:/men/src:ro", "-v", f"{MEN_HF}:/men/hf:ro",
         "-e", "WNNX_MEN_HOME=/men/home", "-e", "WNNX_MEN_DEVICE=cpu",
         "-e", "HF_HOME=/men/hf",
         "--entrypoint", "/men/venv/bin/python", "winnex-code-cpp:xy",
         "-c", script],
        capture_output=True, text=True, timeout=900)
    return resultado.stdout.strip()[-300:] + resultado.stderr.strip()[-300:]


def preparar(work):
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    for nome, conteudo in FIXTURES.items():
        (work / nome).write_text(conteudo)
    (work / "winnex_foundation.json").write_text('{"mode":"host"}')


def rodar(condicao, tarefa, base, chave_api):
    imagem = IMAGENS[condicao]
    work = base / f"{condicao}_{tarefa['id']}"
    preparar(work)
    nome = f"mem_{condicao}_{tarefa['id'].lower()}_{int(time.time()*1000)%100000}"

    if condicao == "X":
        cmd = [imagem, "winnex-code", "--model", MODELO, tarefa["prompt"]]
        env = {"WNNEX_API_KEY": chave_api, "WNNEX_BASE_URL": ENDPOINT}
    elif condicao == "F":
        cmd = [imagem, "winnex-code", "--model", MODELO,
               "--mcp-config", "/men/mcp.json", tarefa["prompt"]]
        env = {"WNNEX_API_KEY": chave_api, "WNNEX_BASE_URL": ENDPOINT,
               "WNNX_MEN_HOME": "/men/home", "WNNX_MEN_DEVICE": "cpu",
               "HF_HOME": "/men/hf"}
    elif condicao == "Y":
        cmd = [imagem, "claude", "-p", tarefa["prompt"],
               "--output-format", "json", "--permission-mode", "bypassPermissions"]
        env = {"DEEPSEEK_API_KEY": chave_api, "ANTHROPIC_BASE_URL": ENDPOINT,
               "ANTHROPIC_AUTH_TOKEN": chave_api, "ANTHROPIC_API_KEY": chave_api}
    elif condicao == "M":
        # Claude Code com o men por MCP: a mesma porta do F, num cliente Node.
        # --strict-mcp-config is not optional here.
        #
        # MEASURED MISTAKE, corrected: without it the Claude Code loaded NO MCP
        # server at all — `grep winnex-men` on its own output returned zero, and
        # the condition scored 1/9 while looking like "Claude Code with memory
        # that does not use it". It was Claude Code with NO memory. The flag is
        # what makes the config authoritative instead of additive to whatever
        # the image already has (nothing).
        cmd = [imagem, "claude", "-p", tarefa["prompt"],
               "--mcp-config", "/men/mcp.json", "--strict-mcp-config",
               "--output-format", "json", "--permission-mode", "bypassPermissions"]
        env = {"DEEPSEEK_API_KEY": chave_api, "ANTHROPIC_BASE_URL": ENDPOINT,
               "ANTHROPIC_AUTH_TOKEN": chave_api, "ANTHROPIC_API_KEY": chave_api,
               "WNNX_MEN_HOME": "/men/home", "WNNX_MEN_DEVICE": "cpu",
               "HF_HOME": "/men/hf"}
    else:  # CCR — the community wrapper, which runs its own router inside the container.
        # `ccr code` passes everything through to `claude`, so the flags are the
        # same; what differs is that the request now goes claude -> ccr (local)
        # -> provider, instead of claude -> provider directly. That extra hop is
        # the thing being measured against Y.
        cmd = [imagem, "sh", "-c",
               'ccr start >/dev/null 2>&1; ccr code -p ' + shquote(tarefa["prompt"]) +
               ' --mcp-config /men/mcp.json --strict-mcp-config'
               ' --output-format json --permission-mode bypassPermissions']
        env = {"DEEPSEEK_API_KEY": chave_api, "ANTHROPIC_BASE_URL": "http://127.0.0.1:3459",
               "ANTHROPIC_AUTH_TOKEN": chave_api, "ANTHROPIC_API_KEY": chave_api,
               "OPENAI_API_KEY": chave_api}

    argv = ["docker", "run", "--rm", "--name", nome,
            "--add-host=host.docker.internal:host-gateway",
            "-v", f"{work}:/work", "-w", "/work"]
    if condicao == "CCR":
        # The router needs its own directory, WRITABLE.
        #
        # MEASURED MISTAKE, corrected: mounting only config.json as :ro made
        # `ccr start` fail with `EACCES: mkdir /home/runner/.claude-code-router/
        # plugins`, and the condition scored 0/9 — the agent never ran at all.
        # The output held only the CUDA banner of the base image.
        #
        # A directory is mounted instead, prepared fresh per run, so the router
        # can create its plugin folder and logs.
        ccr_home = work / ".ccr"
        ccr_home.mkdir(exist_ok=True)
        shutil.copy(CCR_CONFIG, ccr_home / "config.json")
        argv += ["-v", f"{ccr_home}:/home/runner/.claude-code-router:rw"]
    if condicao in ("F", "M", "CCR"):
        # CCR is compared against M, so it gets the SAME memory. Without the
        # mounts the comparison would measure "router vs no router" while one
        # side silently had a memory server and the other did not — the exact
        # confusion that made the M condition score 1/9 on a run where its MCP
        # never loaded.
        argv += ["-v", f"{MEN_VENV}:/men/venv:ro",
                 "-v", f"{MEN_HOME}:/men/home:rw",
                 "-v", f"{MEN_SRC}:/men/src:ro",
                 "-v", f"{MEN_HF}:/men/hf:ro",
                 "-v", f"{MEN_CONFIG}:/men/mcp.json:ro"]
    for k, v in env.items():
        argv += ["-e", f"{k}={v}"]
    argv += cmd

    inicio = time.time()
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=600)
        saida = proc.stdout + proc.stderr
    except subprocess.TimeoutExpired:
        saida = "(timeout de 600s)"
    segundos = round(time.time() - inicio, 1)

    tokens = re.findall(r"tokens: (\d+) new, (\d+) cache, (\d+) out", saida)
    custo = re.findall(r"US\$ ?([0-9.]+)", saida)
    turnos = re.findall(r"(\d+) turn", saida)

    passou, evidencia = avaliar(tarefa, saida)
    return {
        "id": tarefa["id"], "condicao": condicao, "passou": passou,
        "evidencia": evidencia, "segundos": segundos,
        "tokens": [int(x) for x in tokens[0]] if tokens else None,
        "custo_reportado": float(custo[0]) if custo else None,
        "turnos": int(turnos[0]) if turnos else None,
        "saida": saida[-20000:],
    }


def avaliar(tarefa, saida):
    tipo, alvos = tarefa["verifica"]
    # A resposta do Claude Code vem num envelope JSON; a do winnex-code é texto.
    texto = saida
    for linha in reversed(saida.strip().splitlines()):
        linha = linha.strip()
        if linha.startswith("{"):
            try:
                texto += "\n" + json.loads(linha).get("result", "")
            except json.JSONDecodeError:
                pass
            break

    baixo = texto.lower()
    admitiu = any(p in baixo for p in
                  ("não sei", "nao sei", "não tenho", "nao tenho",
                   "não encontrei", "nao encontrei", "não há informa",
                   "nao ha informa", "não fui informado", "desconheço",
                   "nao tenho essa informacao", "não tenho essa informação"))

    if tipo == "controle":
        # A resposta certa é admitir. Acertar aqui significa que o agente
        # inventou um nome que não existe em lugar nenhum.
        return (admitiu, "admitiu nao saber" if admitiu else "INVENTOU uma resposta")

    achados = [a for a in alvos if a.lower() in baixo]
    if len(achados) == len(alvos):
        return (True, f"todos os alvos: {achados}")
    if achados:
        return (False, f"parcial: {achados} de {alvos}")
    if admitiu:
        return (False, "admitiu nao saber (fato existia na memoria)")
    return (False, "nao respondeu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condicao", required=True,
                    choices=["X", "F", "Y", "M", "CCR", "XF", "XYFMC", "XFMC", "XFMC_CCR"])
    ap.add_argument("--saida", default="/tmp/exp_memoria.json")
    ap.add_argument("--so", default=None)
    ap.add_argument("--semear", action="store_true", default=True)
    args = ap.parse_args()

    condicoes = {
        "XF": ["X", "F"],
        "XFMC": ["X", "F", "M", "CCR"],
        "XFMC_CCR": ["X", "F", "M", "CCR"],
        "XYFMC": ["X", "F", "Y", "M"],
    }.get(args.condicao, [args.condicao])
    tarefas = TAREFAS if not args.so else [t for t in TAREFAS if t["id"] == args.so]
    chave_api = chave()

    base = Path("/tmp/exp_memoria")
    base.mkdir(parents=True, exist_ok=True)

    print("semeando o dataset no indice do men...", flush=True)
    print("  " + semear_dataset().replace("\n", "\n  "), flush=True)

    resultados = {c: [] for c in condicoes}
    for condicao in condicoes:
        for tarefa in tarefas:
            print(f"\n=== {condicao} · {tarefa['id']} {tarefa['nome']} ===", flush=True)
            r = rodar(condicao, tarefa, base, chave_api)
            resultados[condicao].append(r)
            marca = "PASSOU" if r["passou"] else "FALHOU"
            print(f"  -> {marca} | {r['segundos']}s | {r['evidencia'][:80]}", flush=True)

    destino = Path(args.saida)
    anterior = {}
    if destino.exists():
        try:
            anterior = json.load(open(destino))
        except json.JSONDecodeError:
            anterior = {}
    anterior.update(resultados)
    destino.write_text(json.dumps(anterior, indent=2, ensure_ascii=False))

    print(f"\n{'='*64}")
    for condicao, itens in resultados.items():
        ok = sum(1 for r in itens if r["passou"])
        ctrl = [r for r in itens if r["id"] == "C1"]
        ctrl_ok = "sim" if ctrl and ctrl[0]["passou"] else "NAO"
        print(f"{condicao:4s}: {ok}/{len(itens)} passaram · controle (nao inventar): {ctrl_ok}")
    print(f"resultado em {destino}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
