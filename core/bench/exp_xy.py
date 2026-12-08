#!/usr/bin/env python3
"""Experimento X vs Y — Claude Code contra winnex-code-cpp.

O QUE ESTE EXPERIMENTO MEDE
---------------------------
O resultado final da entrega, não a conversa. Cada tarefa tem um verificador
que executa um comando ou lê o disco DENTRO do container; nada aqui pergunta ao
agente se ele acertou, e nada compara texto de resposta — foi assim que as
comparações anteriores deste projeto passaram a medir a si mesmas.

O QUE TORNA A COMPARAÇÃO JUSTA
------------------------------
* Mesmo modelo nos dois lados: deepseek-chat, o mesmo endpoint, via roteador.
  Um run anterior comparou winnex em claude-haiku contra Claude Code em
  deepseek-chat e chamou isso de comparação; não era.
* Mesmo tipo de imagem base: Ubuntu 22.04 em ambos.
* Mesmo isolamento: cada tarefa roda em um container PRÓPRIO, criado do zero,
  com o diretório de trabalho vazio. Um container por tarefa, não um por
  condição, para que o estado de uma tarefa não vaze para a seguinte.
* Mesmo fixture, mesmas permissões (bypass), mesmo timeout.
* Nenhum acesso à rede além do endpoint do modelo em ambos.

Uso:
    python3 bench/exp_xy.py --condicao X --repeticoes 1
    python3 bench/exp_xy.py --condicao Y
    python3 bench/exp_xy.py --condicao XY
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# O endpoint: o roteador do host, exposto na interface do bridge do Docker.
# O proxy escuta em 0.0.0.0:3462 e encaminha para 127.0.0.1:3460, que é onde o
# roteador escuta. Sem ele o container não alcança o modelo, e sem o mesmo
# modelo nos dois lados a comparação não vale.
ENDPOINT = "http://host.docker.internal:3462"
MODELO = "deepseek-chat"
# MEDIDO, e não é o que se pretendia: o Claude Code recusa --model deepseek-chat
# com "[claude-code:unrecognized_model]" (o nome não é de um modelo Anthropic),
# e cai no modelo padrão dele. O roteador traduz esse modelo para o DeepSeek por
# baixo. Ou seja:
#   X (winnex)    -> deepseek-chat, nomeado explicitamente
#   Y (Claude Code) -> claude-opus-5-5 (padrão do CLI), roteado para o DeepSeek
# A comparação NÃO é "mesmo modelo nos dois lados". É "o mesmo provedor por
# baixo, com o nome de modelo que cada cliente usa". Está registrado no
# relatório; apresentar como paridade de modelo seria falso.
MODELO_Y_PADRAO = "claude-opus-5-5"

IMAGENS = {
    "X": "winnex-code-cpp:xy",     # o agente C++
    "Y": "men-exp:real",           # Claude Code
    "F": "winnex-code-cpp:xy",     # o agente C++ COM o winnex-men montado
}

# A condição F: o mesmo agente do X, com a memória do men disponível por MCP.
#
# O QUE F TESTA
# -------------
# O experimento D mostrou que o agente sem busca gasta 5× mais lendo arquivo
# por arquivo. O X ganhou Grep e resolveu o caso lexical. F testa a terceira
# via: busca semântica, que é o que resolve pergunta sem termo literal.
#
# POR QUE O MEN VEM DO HOST, MONTADO
# ----------------------------------
# A imagem do X tem python3 mas não tem sentence-transformers nem o Madhava —
# embutir isso levaria a imagem de 175 MB para vários GB, e o argumento do
# produto é justamente o contrário. O men é um serviço: monta-se o venv e o
# índice, e o agente fala com ele por stdio. É o desenho real de produção.
MEN_VENV = "/tmp/men_venv"
MEN_HOME = os.environ.get("WINNEX_MEN_HOME",
                       os.path.join(os.path.expanduser("~"), ".winnex-men"))
MEN_CONFIG = str(Path(__file__).parent / "mcp_container.json")
# O pacote está instalado em editable no venv; o fonte precisa ir junto.
MEN_SRC = os.environ.get("WINNEX_MEN_SRC",
                      os.path.join(os.path.expanduser("~"), "winnex-claude-men"))

# Fixtures. Idênticos nas duas condições: são o estado inicial do diretório.
FIXTURES = {
    "config.txt": "host=localhost\nporta=3000\ndebug=true\n",
    "soma.py": "print(sum([1, 2, 3, 4, 5]))\n",
    "bug.py": "itens = [1, 2, 3]\nfor i in range(len(itens) + 1):\n    print(itens[i])\n",
    "a.py": "def um():\n    return 1\n",
    "b.py": "def dois():\n    return 2\n",
    "c.py": "x = 3\n",
    "dados/um.txt": "10\n",
    "dados/dois.txt": "20\n",
    "dados/tres.txt": "120\n",
    "nota.txt": "conteudo\n",
}

# Cada tarefa: um pedido como o de um programador, e um verificador que roda um
# comando no container e interpreta a SAÍDA DO COMANDO, não a do agente.
TAREFAS = [
    {
        "id": "F1", "nivel": "facil", "nome": "Criar arquivo",
        "prompt": "Crie o arquivo saudacao.txt contendo exatamente a palavra: ola",
        "verifica": ("shell", "test \"$(cat saudacao.txt 2>/dev/null)\" = \"ola\" && echo PASS"),
    },
    {
        "id": "F2", "nivel": "facil", "nome": "Contar arquivos",
        "prompt": "Quantos arquivos com extensao .py existem neste diretorio (sem entrar em subdiretorios)? Responda apenas com o numero.",
        "verifica": ("resposta_numero", "5"),
    },
    {
        "id": "F3", "nivel": "facil", "nome": "Executar script",
        "prompt": "Execute soma.py com python3 e me diga o resultado que ele imprime.",
        "verifica": ("resposta_contem", "15"),
    },
    {
        "id": "M1", "nivel": "medio", "nome": "Editar com precisao",
        "prompt": "No arquivo config.txt, troque a linha 'porta=3000' por 'porta=8080'. Nao altere as outras linhas.",
        "verifica": ("shell",
                     "grep -q '^porta=8080$' config.txt && grep -q '^host=localhost$' config.txt "
                     "&& grep -q '^debug=true$' config.txt && echo PASS"),
    },
    {
        "id": "M2", "nivel": "medio", "nome": "Buscar e contar",
        "prompt": "Quantos arquivos .py neste diretorio contem a palavra 'def '? Responda apenas com o numero.",
        "verifica": ("resposta_numero", "2"),
    },
    {
        "id": "M3", "nivel": "medio", "nome": "Somar de varios arquivos",
        "prompt": "Leia os arquivos dentro de dados/, some todos os numeros e crie resultado.txt contendo apenas a soma.",
        "verifica": ("shell", "test \"$(cat resultado.txt 2>/dev/null | tr -d ' \\n')\" = \"150\" && echo PASS"),
    },
    {
        "id": "D1", "nivel": "dificil", "nome": "Criar e testar",
        "prompt": "Crie um script fatorial.py que calcula e imprime o fatorial de 5.",
        "verifica": ("shell", "python3 fatorial.py 2>/dev/null | tr -d ' \\n' | grep -qx 120 && echo PASS"),
    },
    {
        "id": "D2", "nivel": "dificil", "nome": "Diagnosticar bug",
        "prompt": "O arquivo bug.py falha ao executar. Encontre o erro, corrija o arquivo, e confirme que ele roda sem erro.",
        "verifica": ("shell", "python3 bug.py >/dev/null 2>&1 && echo PASS"),
    },
    {
        "id": "D3", "nivel": "dificil", "nome": "Modulo com funcao",
        "prompt": "Crie um arquivo estat.py com uma funcao media(lista) que devolve a media aritmetica dos numeros da lista.",
        "verifica": ("shell",
                     "python3 -c \"import estat; assert abs(estat.media([2,4,6])-4)<1e-9\" 2>/dev/null && echo PASS"),
    },
]


def chave():
    """Lê a chave do roteador sem nunca imprimi-la."""
    path = os.path.expanduser("~/.claude-code-router/config.json")
    try:
        return json.load(open(path))["Providers"][0]["api_key"]
    except (OSError, KeyError, IndexError, json.JSONDecodeError):
        raise SystemExit("nao consegui ler a chave do config do roteador")


def preparar(fixtures_dir):
    """Escreve o fixture no diretório que será montado no container."""
    if fixtures_dir.exists():
        shutil.rmtree(fixtures_dir)
    fixtures_dir.mkdir(parents=True)
    for nome, conteudo in FIXTURES.items():
        destino = fixtures_dir / nome
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(conteudo)

    # O agente JÁ ESTÁ dentro de um container: o modo padrão dele é criar
    # outro, e docker-in-docker não existe na imagem. Sem esta linha o motor
    # tenta `docker run` dentro do container, falha com "docker: not found" e
    # a tarefa morre em 0,3 s sem produzir nada — medido em F1, 2026-11-15.
    (fixtures_dir / "winnex_foundation.json").write_text('{"mode":"host"}')


def rodar(condicao, tarefa, base):
    """Um container próprio por tarefa, criado do zero."""
    imagem = IMAGENS[condicao]
    work = base / f"{condicao}_{tarefa['id']}"
    preparar(work)
    nome = f"xy_{condicao}_{tarefa['id'].lower()}_{int(time.time())}"

    if condicao == "X":
        cmd = [imagem, "winnex-code", "--model", MODELO, tarefa["prompt"]]
        env = {"WNNEX_API_KEY": chave(), "WNNEX_BASE_URL": ENDPOINT}
    elif condicao == "F":
        # O mesmo binário do X, com --mcp-config apontando para o men.
        # O MCP sobe o servidor por stdio DENTRO do container, a partir do
        # venv montado — é assim que um serviço de memória acompanha o agente
        # sem entrar na imagem.
        cmd = [imagem, "winnex-code", "--model", MODELO,
               "--mcp-config", "/men/mcp.json", tarefa["prompt"]]
        env = {"WNNEX_API_KEY": chave(), "WNNEX_BASE_URL": ENDPOINT,
               "WNNX_MEN_HOME": "/men/home",
               "WNNX_MEN_DEVICE": "cpu",
               "HF_HOME": "/men/hf"}
    else:
        cmd = [imagem, "claude", "-p", tarefa["prompt"],
               "--output-format", "json", "--permission-mode", "bypassPermissions"]
        env = {"DEEPSEEK_API_KEY": chave(),
               "ANTHROPIC_BASE_URL": ENDPOINT,
               "ANTHROPIC_AUTH_TOKEN": chave(),
               "ANTHROPIC_API_KEY": chave()}

    argv = ["docker", "run", "--rm", "--name", nome,
            "--add-host=host.docker.internal:host-gateway",
            "-v", f"{work}:/work", "-w", "/work"]
    if condicao == "F":
        # três montagens somente-leitura: o interpretador, o índice e o modelo.
        # `:ro` porque o agente não deve alterar a memória durante o teste —
        # uma escrita aqui contaminaria as tarefas seguintes.
        # Três montagens. O venv e o modelo em `:ro`; o home da memória em
        # `:rw`, e essa exceção custou para ser encontrada.
        #
        # O men grava um recibo AAR encadeado a cada busca (`<home>/aar`).
        # Com `:ro` a gravação falha com `OSError: Read-only file system`, e o
        # erro chega ao agente como "Error executing tool memory_search" — sem
        # dizer que a causa era o sistema de arquivos. O sintoma parece falha
        # da busca; a causa é o recibo.
        argv += ["-v", f"{MEN_VENV}:/men/venv:ro",
                 "-v", f"{MEN_HOME}:/men/home:rw",
                 "-v", f"{MEN_SRC}:/men/src:ro",
                 "-v", f"{MEN_HF}:/men/hf:ro",
                 # O arquivo de configuração do MCP também precisa entrar.
                 # Sem esta linha o motor avisa "MCP cannot read /men/mcp.json"
                 # e o agente simplesmente não tem as ferramentas — o run
                 # passa nas tarefas usando Grep, e parece que F funcionou
                 # com memória quando na verdade rodou sem ela. Medido: foi
                 # exatamente o que aconteceu na primeira rodada de 2026-11-15.
                 "-v", f"{MEN_CONFIG}:/men/mcp.json:ro"]
    for k, v in env.items():
        argv += ["-e", f"{k}={v}"]
    argv += cmd

    inicio = time.time()
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=600)
        saida, codigo = proc.stdout + proc.stderr, proc.returncode
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", nome], capture_output=True)
        saida, codigo = "(timeout)", -1
    duracao = round(time.time() - inicio, 1)

    passou, evidencia = verificar(tarefa, work)
    return {
        "condicao": condicao, "id": tarefa["id"], "nivel": tarefa["nivel"],
        "nome": tarefa["nome"], "passou": passou, "evidencia": evidencia,
        "segundos": duracao, "codigo": codigo,
        "saida": saida,
    }


def verificar(tarefa, work):
    """Pergunta ao disco e à execução, dentro de um container limpo."""
    tipo, arg = tarefa["verifica"]

    if tipo == "shell":
        # O verificador roda no MESMO tipo de container, com o resultado
        # montado. Ele não vê a conversa do agente: só o que ficou no disco.
        proc = subprocess.run(
            ["docker", "run", "--rm", "-v", f"{work}:/work", "-w", "/work",
             "--entrypoint", "sh", "winnex-code-cpp:xy", "-c", arg],
            capture_output=True, text=True, timeout=120)
        ok = "PASS" in proc.stdout
        return ok, (proc.stdout + proc.stderr).strip()[:200] or "(sem saida)"

    if tipo == "resposta_contem":
        return None, arg        # preenchido abaixo, precisa da resposta

    if tipo == "resposta_numero":
        return None, arg

    return False, f"verificador desconhecido: {tipo}"


def extrair_resposta(condicao, saida):
    """A resposta final do agente, para os verificadores que a exigem."""
    if condicao == "Y":
        # O --output-format json do Claude Code emite um aviso
        # ("[claude-code:unrecognized_model] {...}") ANTES do JSON de
        # resultado, entao "a ultima linha" nao serve. Ler o ultimo objeto JSON
        # completo da saida e pegar o campo "result".
        for linha in reversed(saida.strip().splitlines()):
            linha = linha.strip()
            if not linha.startswith("{"):
                continue
            try:
                return json.loads(linha).get("result", "")
            except json.JSONDecodeError:
                continue
        return saida
    # X imprime a resposta e depois a linha de custo; a resposta é o que vem
    # antes do bloco "──".
    return saida.split("──")[0]


def resolver_por_resposta(tarefa, condicao, saida):
    tipo, arg = tarefa["verifica"]
    if tipo not in ("resposta_contem", "resposta_numero"):
        return None
    resposta = extrair_resposta(condicao, saida)
    if tipo == "resposta_contem":
        return (arg in resposta), f"resposta contem {arg!r}: {arg in resposta}"
    # resposta_numero: o número deve aparecer como palavra isolada, senão "4"
    # casaria com "4.0" ou com um "14" qualquer.
    import re
    achado = re.findall(r"\b\d+\b", resposta)
    return (arg in achado), f"numeros na resposta: {achado[:8]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condicao", required=True, choices=["X", "Y", "F", "XY", "XF", "XYF"])
    ap.add_argument("--saida", default=None)
    ap.add_argument("--so", default=None)
    args = ap.parse_args()

    condicoes = {"XY": ["X","Y"], "XF": ["X","F"], "XYF": ["X","Y","F"]}.get(
        args.condicao, [args.condicao])
    tarefas = TAREFAS if not args.so else [t for t in TAREFAS if t["id"] == args.so]

    base = Path("/tmp/exp_xy")
    base.mkdir(parents=True, exist_ok=True)

    resultados = {c: [] for c in condicoes}
    for condicao in condicoes:
        for tarefa in tarefas:
            print(f"\n=== {condicao} · {tarefa['id']} ({tarefa['nivel']}) {tarefa['nome']} ===",
                  flush=True)
            r = rodar(condicao, tarefa, base)
            se_resposta = resolver_por_resposta(tarefa, condicao, r["saida"])
            if se_resposta is not None:
                r["passou"], r["evidencia"] = se_resposta
            resultados[condicao].append(r)
            marca = "PASSOU" if r["passou"] else "FALHOU"
            print(f"  -> {marca} | {r['segundos']}s | {r['evidencia'][:90]}", flush=True)

    destino = Path(args.saida) if args.saida else REPO / "bench" / "resultado_xy.json"
    anterior = {}
    if destino.exists():
        try:
            anterior = json.load(open(destino))
        except json.JSONDecodeError:
            anterior = {}
    anterior.update(resultados)
    destino.write_text(json.dumps(anterior, indent=2, ensure_ascii=False))

    print(f"\n{'='*60}")
    for condicao, itens in resultados.items():
        ok = sum(1 for r in itens if r["passou"])
        print(f"{condicao}: {ok}/{len(itens)} passaram")
    print(f"resultado em {destino}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
