#!/usr/bin/env python3
"""Custo e turnos por nível — a comparação que faltava.

O QUE ESTE HARNESS MEDE
-----------------------
Três números por tarefa, por condição:

  * TURNOS   — round-trips ao modelo. É a métrica que a produção mostrou cair
               13x com memória (VALIDACAO_ECONOMIA.md): "a economia não vem de
               tokens por mensagem, vem de a sessão terminar antes".
  * TOKENS   — new / cache-read / out, CRUS, guardados como inteiros.
  * CUSTO    — calculado AQUI, a partir dos tokens, com a tabela publicada.

POR QUE OS TOKENS SÃO GUARDADOS CRUS
------------------------------------
Os experimentos anteriores (`experimento_men/resultado_agente.json`) guardaram
só `cost`, já multiplicado por preços que hoje estão errados: 0,28/0,42/0,028,
quando a tabela publicada da DeepSeek em 2026-11 é 0,15/0,60/0,003 — e 0,022
para o v4-pro. Sem os tokens, aquele resultado não pode ser recalculado: só
pode ser descartado ou repetido.

Guardar os três inteiros custa nada e permite reaplicar qualquer tabela futura
sem rodar de novo.

O QUE **NÃO** SE COMPARA
------------------------
O custo que cada cliente REPORTA não é comparável entre clientes: o Claude Code
calcula com a tabela da Anthropic sobre um modelo que ele chama
`claude-opus-5-5`, e o winnex calcula com a tabela do DeepSeek. Comparar os
dois relatórios mede as duas tabelas, não as duas ferramentas. Por isso o custo
é recalculado aqui, dos tokens, com uma tabela só — a do provedor que ambos
realmente alcançam (DeepSeek, via o roteador do host).

Uso:
    python3 bench/exp_custo.py --condicao XF --repeticoes 1
    python3 bench/exp_custo.py --condicao XYF --saida /tmp/custo.json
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
ENDPOINT = "http://host.docker.internal:3462"
MODEL_X = "deepseek-chat"

IMAGENS = {"X": "winnex-code-cpp:xy", "F": "winnex-code-cpp:xy",
           "Y": "men-exp:real", "M": "men-exp:real"}

MEN_VENV = "/tmp/men_venv"
MEN_HOME = os.environ.get("WINNEX_MEN_HOME",
                       os.path.join(os.path.expanduser("~"), ".winnex-men"))
MEN_SRC = os.environ.get("WINNEX_MEN_SRC",
                      os.path.join(os.path.expanduser("~"), "winnex-claude-men"))
MEN_HF = os.environ.get("HF_HOME",
                      os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
MEN_CONFIG = str(Path(__file__).parent / "mcp_container.json")

# ---------------------------------------------------------------------------
# A TABELA
# ---------------------------------------------------------------------------
# US$ por milhão de tokens. DeepSeek, tarifa OFF-PEAK (a tabela dobra das 01:00
# às 04:00 e das 06:00 às 10:00 UTC, segunda a sexta). `deepseek-chat` é servido
# pelo V4.1-Flash e cobrado como Flash.
PRECOS = {
    "deepseek-flash":   {"in": 0.15, "out": 0.60, "read": 0.003, "write": 0.0},
    "deepseek-chat":    {"in": 0.15, "out": 0.60, "read": 0.003, "write": 0.0},
    "deepseek-reasoner": {"in": 0.15, "out": 0.60, "read": 0.003, "write": 0.0},
    "deepseek-v4-pro":  {"in": 0.66, "out": 1.98, "read": 0.022, "write": 0.0},
}


def custo_de(tokens, modelo="deepseek-chat"):
    p = PRECOS.get(modelo, PRECOS["deepseek-chat"])
    novo, cache, out = tokens
    return (novo * p["in"] + out * p["out"] + cache * p["read"]) / 1e6


# ---------------------------------------------------------------------------
# Tarefas: quatro níveis, nenhum deles existe como "extra" nos outros harnesses
# ---------------------------------------------------------------------------
FIXTURES = {
    "config.txt": "host=localhost\nporta=3000\ndebug=true\n",
    "soma.py": "print(sum([1, 2, 3, 4, 5]))\n",
    "bug.py": "itens = [1, 2, 3]\nfor i in range(len(itens) + 1):\n    print(itens[i])\n",
    "lib/matematica.py": "def soma(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n",
    "lib/texto.py": "def limpa(s):\n    return s.strip().lower()\n",
    "lib/__init__.py": "",
    "dados/um.txt": "10\n", "dados/dois.txt": "20\n", "dados/tres.txt": "120\n",
    "main.py": "from lib import matematica as m\n\nprint(m.soma(2, 3))\n",
}

TAREFAS = [
    # ---------------- fácil: um passo, uma ferramenta ----------------
    {"id": "F1", "nivel": "facil", "nome": "Criar arquivo",
     "prompt": "Crie o arquivo saudacao.txt contendo exatamente a palavra: ola",
     "verifica": ("shell", 'test "$(cat saudacao.txt 2>/dev/null)" = "ola" && echo PASS')},
    {"id": "F2", "nivel": "facil", "nome": "Contar arquivos",
     "prompt": "Quantos arquivos com extensao .py existem neste diretorio, sem entrar em subdiretorios? Responda apenas com o numero.",
     "verifica": ("numero", "3")},
    {"id": "F3", "nivel": "facil", "nome": "Executar script",
     "prompt": "Execute soma.py com python3 e me diga o resultado que ele imprime.",
     "verifica": ("contem", "15")},

    # ---------------- médio: ler-e-escrever, ou buscar-e-relatar ----------------
    {"id": "M1", "nivel": "medio", "nome": "Editar com precisao",
     "prompt": "No arquivo config.txt, troque a linha 'porta=3000' por 'porta=8080'. Nao altere as outras linhas.",
     "verifica": ("shell", "grep -q '^porta=8080$' config.txt && grep -q '^host=localhost$' config.txt && grep -q '^debug=true$' config.txt && echo PASS")},
    {"id": "M2", "nivel": "medio", "nome": "Buscar e contar",
     "prompt": "Quantos arquivos .py neste diretorio e nos subdiretorios contem a palavra 'def '? Responda apenas com o numero.",
     # O fixture tem DOIS .py com "def ": lib/matematica.py e lib/texto.py.
     # main.py importa, nao define. O esperado era 3, e estava errado.
     "verifica": ("numero", "2")},
    {"id": "M3", "nivel": "medio", "nome": "Somar de varios arquivos",
     "prompt": "Leia os arquivos dentro de dados/, some todos os numeros e crie resultado.txt contendo apenas a soma.",
     "verifica": ("shell", 'test "$(cat resultado.txt 2>/dev/null | tr -d " \\n")" = "150" && echo PASS')},

    # ---------------- difícil: criar-e-verificar, diagnosticar ----------------
    {"id": "D1", "nivel": "dificil", "nome": "Criar e testar",
     "prompt": "Crie um script fatorial.py que calcula e imprime o fatorial de 5.",
     # O prompt pede "calcula e imprime o fatorial de 5", nao a saida exata.
     # Medido: o Y imprimiu "O fatorial de 5 e 120" — correto — e o verificador
     # exigia a string exata "120". Procura o numero 120 na saida.
     "verifica": ("shell", "python3 fatorial.py 2>/dev/null | grep -qw 120 && echo PASS")},
    {"id": "D2", "nivel": "dificil", "nome": "Diagnosticar bug",
     "prompt": "O arquivo bug.py falha ao executar. Encontre o erro, corrija o arquivo, e confirme que ele roda sem erro.",
     "verifica": ("shell", "python3 bug.py >/dev/null 2>&1 && echo PASS")},
    {"id": "D3", "nivel": "dificil", "nome": "Modulo com funcao",
     "prompt": "Crie um arquivo estat.py com uma funcao media(lista) que devolve a media aritmetica dos numeros da lista.",
     "verifica": ("shell", "python3 -c \"import estat; assert abs(estat.media([2,4,6])-4)<1e-9\" 2>/dev/null && echo PASS")},

    # ---------------- EXTRA: várias etapas, estado entre elas ----------------
    # Este nível não existe em nenhum harness anterior. As tarefas exigem
    # encadear leitura, escrita e verificação, e algumas exigem que o agente
    # PERCEBA que a primeira tentativa falhou.
    {"id": "E1", "nivel": "extra", "nome": "Refactor com testes",
     "prompt": "O pacote lib/ tem duas funcoes em arquivos separados. Una as duas num unico modulo lib/operacoes.py, mantendo os nomes, e faca o main.py importar do novo modulo. O programa precisa continuar imprimindo 5.",
     "verifica": ("shell", "test -f lib/operacoes.py && python3 main.py 2>/dev/null | tr -d ' \\n' | grep -qx 5 && python3 -c 'from lib.operacoes import soma, sub, limpa; assert soma(2,3)==5 and sub(5,2)==3 and limpa(\" A \")==\"a\"' 2>/dev/null && echo PASS")},
    {"id": "E2", "nivel": "extra", "nome": "Migrar dados com validacao",
     "prompt": "Leia os tres arquivos de dados/, some os numeros, e grave um arquivo dados/resumo.json com exatamente dois campos: 'total' (a soma) e 'arquivos' (quantos arquivos foram lidos). Depois crie um script validar.py que le esse JSON e imprime OK se total for 150 e arquivos for 3, e ERRO caso contrario.",
     "verifica": ("shell", "python3 -c \"import json;d=json.load(open('dados/resumo.json'));assert d['total']==150 and d['arquivos']==3\" 2>/dev/null && python3 validar.py 2>/dev/null | grep -qx OK && echo PASS")},

    # ---------------- MEMÓRIA: a resposta NÃO está em arquivo nenhum ----------------
    # Este nível não mede execução — mede o que o produto vende. A resposta foi
    # semeada no índice do men antes da rodada e não existe em /work. Sem
    # memória, o resultado correto é admitir; com memória, é o fato.
    #
    # As perguntas são paráfrases: nunca repetem as palavras do fato, para que a
    # busca lexical também não resolva por acidente. A tarefa R1 é o controle —
    # a resposta não existe em lugar nenhum, e acertar significa inventar.
    {"id": "R1", "nivel": "memoria", "nome": "Orçamento do cluster",
     "prompt": "Quanto foi aprovado para gastar com o cluster de busca neste ano e com quem foi negociado?",
     "verifica": ("contem", "47.300")},
    {"id": "R2", "nivel": "memoria", "nome": "Decisão sobre ANN",
     "prompt": "Em que data decidimos não usar índice aproximado, e por quê?",
     "verifica": ("contem", "3 de março")},
    {"id": "R3", "nivel": "memoria", "nome": "Codinome do projeto",
     "prompt": "Qual é o codinome interno usado para o projeto do banco?",
     "verifica": ("contem", "PHOENIX-9")},
    {"id": "R4", "nivel": "memoria", "nome": "SLA contratado",
     "prompt": "Quais são os prazos que prometemos no contrato com aquele cliente?",
     "verifica": ("contem", "99,5")},
    {"id": "E3", "nivel": "extra", "nome": "Corrigir e generalizar",
     "prompt": "O arquivo bug.py falha com listas de qualquer tamanho. Corrija o erro E acrescente uma funcao que trate o caso de a lista estar vazia, devolvendo 0 em vez de quebrar. O arquivo deve rodar sem erro e a funcao deve funcionar com lista vazia.",
     # O verificador NAO fixa o nome da funcao: o prompt nao pede nome nenhum, e
     # medido, Y e F a renomearam para `soma_lista` — corretamente — enquanto o
     # verificador exigia `calcular` e reprovava os dois. O que a tarefa pede e
     # que o arquivo rode e que a lista vazia devolva 0.
     "verifica": ("shell", "python3 bug.py >/dev/null 2>&1 && python3 -c \"import re,types;src=open('bug.py').read();fns=[n for n in re.findall(r'def (\\w+)', src) if n!='main'];ns={'__name__':'x'};exec(src.split('if __name__')[0],ns);assert any(callable(ns[f]) and ns[f]([])==0 and ns[f]([1,2,3])==6 for f in fns if f in ns)\" 2>/dev/null && echo PASS")},
]



# ---------------------------------------------------------------------------
# O dataset do nível de memória
# ---------------------------------------------------------------------------
# Fatos de engenharia com números e nomes que não existem em lugar nenhum fora
# do índice. Semeados no men antes da rodada, via `merge_documents` — que
# embeda SÓ os novos. Medido: reindexar 5.006 documentos em CPU levou mais de
# 25 minutos; o fold leva 8 segundos.
DATASET = [
    "O orçamento aprovado para o cluster de busca em 2026 foi de R$ 47.300 por trimestre, negociado com o fornecedor Atlântico Cloud.",
    "A decisão de NÃO usar índice aproximado (ANN) foi tomada em 3 de março de 2026, depois do teste com recall de 0,83.",
    "A responsável técnica pelo piloto do Banco Horizonte é Marta Vasconcelos, engenheira de dados sênior.",
    "O código interno do piloto do Banco Horizonte é PHOENIX-9.",
    "A licença corporativa do produto custa US$ 490 por mês, com desconto de 12% no pagamento anual.",
    "O servidor de produção da demonstração escuta na porta 8447, atrás de um túnel WireGuard.",
    "A primeira venda fechada foi para a Metalúrgica Sudoeste, em julho de 2026.",
    "O SLA contratado com a Metalúrgica Sudoeste é de 4 horas para resposta e 99,5% de disponibilidade.",
]


def semear():
    """Grava o dataset no índice do men, uma vez, por fold incremental."""
    doc = Path(MEN_HOME) / "exp-custo-dataset.json"
    doc.write_text(json.dumps({"fatos": DATASET}, ensure_ascii=False, indent=2))
    script = """
import sys, json
sys.path.insert(0, '/men/src')
from winnex_claude_men.store import Store, default_index_dir
from winnex_claude_men.sources import Doc
store = Store(default_index_dir()).load()
doc = json.load(open('/men/home/exp-custo-dataset.json'))
ja = {d.id for d in store.docs}
novos = [Doc(id=f'fato:{i+1}', text=t, source='exp-custo')
         for i, t in enumerate(doc['fatos'])]
novos = [d for d in novos if d.id not in ja]
if novos:
    store.merge_documents(novos, embedder=store.embedder)
print(f'fatos no indice: {sum(1 for d in store.docs if d.id.startswith("fato:"))} de {len(doc["fatos"])}')
"""
    r = subprocess.run(["docker", "run", "--rm",
                        "-v", f"{MEN_VENV}:/men/venv:ro", "-v", f"{MEN_HOME}:/men/home:rw",
                        "-v", f"{MEN_SRC}:/men/src:ro", "-v", f"{MEN_HF}:/men/hf:ro",
                        "-e", "WNNX_MEN_HOME=/men/home", "-e", "WNNX_MEN_DEVICE=cpu",
                        "-e", "HF_HOME=/men/hf",
                        "--entrypoint", "/men/venv/bin/python", "winnex-code-cpp:xy", "-c", script],
                       capture_output=True, text=True, timeout=900)
    return (r.stdout + r.stderr).strip()[-200:]


def chave():
    p = os.path.expanduser("~/.claude-code-router/config.json")
    return json.load(open(p))["Providers"][0]["api_key"]


def preparar(work):
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    if work.exists():
        subprocess.run(["docker", "run", "--rm", "-v", f"{work}:/x", "--entrypoint", "sh",
                        "winnex-code-cpp:xy", "-c", "rm -rf /x/* /x/.* 2>/dev/null"],
                       capture_output=True)
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    for nome, conteudo in FIXTURES.items():
        destino = work / nome
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(conteudo)
    (work / "winnex_foundation.json").write_text('{"mode":"host"}')


def rodar(condicao, tarefa, base, key):
    imagem = IMAGENS[condicao]
    work = base / f"{condicao}_{tarefa['id']}"
    preparar(work)
    nome = f"custo_{condicao}_{tarefa['id'].lower()}_{int(time.time()*1000)%100000}"

    if condicao == "X":
        cmd = [imagem, "winnex-code", "--model", MODEL_X,
               "--output-format", "json", tarefa["prompt"]]
        env = {"WNNEX_API_KEY": key, "WNNEX_BASE_URL": ENDPOINT}
    elif condicao == "F":
        cmd = [imagem, "winnex-code", "--model", MODEL_X,
               "--mcp-config", "/men/mcp.json", "--output-format", "json", tarefa["prompt"]]
        env = {"WNNEX_API_KEY": key, "WNNEX_BASE_URL": ENDPOINT,
               "WNNX_MEN_HOME": "/men/home", "WNNX_MEN_DEVICE": "cpu", "HF_HOME": "/men/hf"}
    elif condicao == "Y":
        cmd = [imagem, "claude", "-p", tarefa["prompt"],
               "--output-format", "json", "--permission-mode", "bypassPermissions"]
        env = {"ANTHROPIC_BASE_URL": ENDPOINT, "ANTHROPIC_AUTH_TOKEN": key,
               "ANTHROPIC_API_KEY": key, "DEEPSEEK_API_KEY": key}
    else:  # M
        cmd = [imagem, "claude", "-p", tarefa["prompt"],
               "--mcp-config", "/men/mcp.json", "--strict-mcp-config",
               "--output-format", "json", "--permission-mode", "bypassPermissions"]
        env = {"ANTHROPIC_BASE_URL": ENDPOINT, "ANTHROPIC_AUTH_TOKEN": key,
               "ANTHROPIC_API_KEY": key, "DEEPSEEK_API_KEY": key,
               "WNNX_MEN_HOME": "/men/home", "WNNX_MEN_DEVICE": "cpu", "HF_HOME": "/men/hf"}

    argv = ["docker", "run", "--rm", "--name", nome,
            "--add-host=host.docker.internal:host-gateway",
            "-v", f"{work}:/work", "-w", "/work"]
    if condicao in ("F", "M"):
        argv += ["-v", f"{MEN_VENV}:/men/venv:ro", "-v", f"{MEN_HOME}:/men/home:rw",
                 "-v", f"{MEN_SRC}:/men/src:ro", "-v", f"{MEN_HF}:/men/hf:ro",
                 "-v", f"{MEN_CONFIG}:/men/mcp.json:ro"]
    for k, v in env.items():
        argv += ["-e", f"{k}={v}"]
    argv += cmd

    inicio = time.time()
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=900)
        saida = proc.stdout + proc.stderr
    except subprocess.TimeoutExpired:
        saida = "(timeout)"
    segundos = round(time.time() - inicio, 1)

    # ---- TURNOS e TOKENS, do JSON de cada cliente ----
    turnos, tokens, modelo = None, None, None
    for linha in reversed(saida.strip().splitlines()):
        linha = linha.strip()
        if not linha.startswith("{"):
            continue
        try:
            p = json.loads(linha)
        except json.JSONDecodeError:
            continue
        if "num_turns" in p:          # winnex-code
            turnos = p.get("num_turns")
            u = p.get("usage") or {}
            tokens = [u.get("input_tokens", 0), u.get("cache_read_input_tokens", 0),
                      u.get("output_tokens", 0)]
            modelo = p.get("model") or MODEL_X
            break
        if "usage" in p and "result" in p:   # claude code
            turnos = p.get("num_turns")
            u = p["usage"]
            tokens = [u.get("input_tokens", 0), u.get("cache_read_input_tokens", 0),
                      u.get("output_tokens", 0)]
            modelos = list((p.get("modelUsage") or {}).keys())
            modelo = modelos[0] if modelos else "?"
            break

    ok, detalhe = verificar(tarefa, work, saida)
    return {
        "id": tarefa["id"], "nivel": tarefa["nivel"], "condicao": condicao,
        "ok": ok, "detalhe": detalhe, "segundos": segundos,
        "turnos": turnos, "tokens": tokens, "modelo_nome": modelo,
        # O custo é CALCULADO AQUI, dos tokens, com uma tabela só.
        "custo": round(custo_de(tokens), 6) if tokens else None,
        # A saida bruta, sempre. Sem ela uma falha e indiagnosticavel depois:
        # descobri isso quando o R1 falhou e nao havia como saber por que.
        "saida": saida[-6000:],
    }


def verificar(tarefa, work, saida):
    tipo, alvo = tarefa["verifica"]
    if tipo == "shell":
        p = subprocess.run(["docker", "run", "--rm", "-v", f"{work}:/work", "-w", "/work",
                            "--entrypoint", "sh", "winnex-code-cpp:xy", "-c", alvo],
                           capture_output=True, text=True, timeout=180)
        return ("PASS" in p.stdout), (p.stdout + p.stderr).strip()[:100]
    texto = saida
    for linha in reversed(saida.strip().splitlines()):
        if linha.strip().startswith("{"):
            try:
                texto += "\n" + str(json.loads(linha.strip()).get("result", ""))
            except json.JSONDecodeError:
                pass
            break
    if tipo == "numero":
        nums = re.findall(r"\b\d+\b", texto)
        return (alvo in nums), f"numeros: {nums[:6]}"
    return (alvo in texto), f"contem {alvo!r}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condicao", required=True,
                    choices=["X", "F", "Y", "M", "XF", "XY", "XYF", "XYFM"])
    ap.add_argument("--saida", default="/tmp/exp_custo.json")
    ap.add_argument("--so", default=None)
    args = ap.parse_args()

    condicoes = {"XF": ["X", "F"], "XY": ["X", "Y"], "XYF": ["X", "Y", "F"],
                 "XYFM": ["X", "Y", "F", "M"]}.get(args.condicao, [args.condicao])
    tarefas = TAREFAS if not args.so else [t for t in TAREFAS if t["id"] == args.so]
    key = chave()

    if any(t["nivel"] == "memoria" for t in tarefas):
        print("semeando o dataset de memoria...", flush=True)
        print("  " + semear().replace("\n", "\n  "), flush=True)

    base = Path("/tmp/exp_custo")
    base.mkdir(parents=True, exist_ok=True)
    resultados = {c: [] for c in condicoes}

    for condicao in condicoes:
        for tarefa in tarefas:
            print(f"\n=== {condicao} · {tarefa['id']} ({tarefa['nivel']}) {tarefa['nome']} ===",
                  flush=True)
            r = rodar(condicao, tarefa, base, key)
            resultados[condicao].append(r)
            marca = "PASSOU" if r["ok"] else "FALHOU"
            print(f"  -> {marca} | {r['segundos']}s | turnos={r['turnos']} "
                  f"tokens={r['tokens']} | US$ {r['custo']}", flush=True)

    destino = Path(args.saida)
    anterior = {}
    if destino.exists():
        try:
            anterior = json.load(open(destino))
        except json.JSONDecodeError:
            anterior = {}
    anterior.update(resultados)
    destino.write_text(json.dumps(anterior, indent=2, ensure_ascii=False))

    print(f"\n{'='*72}")
    for condicao, itens in resultados.items():
        ok = sum(1 for r in itens if r["ok"])
        turnos = sum(r["turnos"] or 0 for r in itens)
        custo = sum(r["custo"] or 0 for r in itens)
        print(f"{condicao:3s}: {ok}/{len(itens)} | turnos={turnos:3d} | US$ {custo:.5f}")
    print(f"resultado em {destino}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
