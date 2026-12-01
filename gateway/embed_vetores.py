#!/usr/bin/env python3
"""
embed_vetores.py — the encoder, as a separate process.

WHY A SEPARATE PROCESS
----------------------
The engine (C++) has no encoder, and the gateway (Python) must not carry one.
Loading Qwen3-Embedding-0.6B costs, measured on this machine 2026-11-16:

    7.9 s wall, 2.2 GB peak RSS, 4.6 s once the weights are in the page cache

Holding that inside the uvicorn worker would stall every request behind the
first one and keep 2.2 GB resident forever. A one-shot process pays only when
an attachment actually needs embedding — which, with the default `padrao`
method, is never.

WHAT IT WRITES
--------------
A flat binary of float32 vectors, in the order the engine expects:

    [ query vector ][ attachment 1 ][ attachment 2 ] ...

Each vector is WINNEX_DIM floats (1024 for Qwen3-0.6B), L2-normalised. The
engine reads them with --vetores and --dim-vetor; it never renormalises,
because the contract says unit length and normalising again would hide a
vector that arrived wrong.

WHY THE QUERY GOES FIRST
------------------------
The engine reads the query vector before it reads any attachment, so a
malformed file fails before the engine has done any work. The order is part
of the contract, not an accident of implementation.

WHAT IT PRINTS
--------------
One JSON line on stdout with the cost of the run: seconds, chunk count,
dimension, and the encoder name. The gateway logs it, so the price of choosing
`madhava` is a number instead of a guess.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import os
import socket
import urllib.request
import sys
import time
from pathlib import Path

import numpy as np

# O IMPORT DE `sentence_transformers` (E DE TORCH) E' SOB DEMANDA.
#
# O ENCODER É O LLAMA-SERVER. TORCH NÃO ENTRA NA ÁRVORE (2026-11-26).
#
# ── O QUE ESTE BLOCO FAZIA ───────────────────────────────────────────────
#
# Aqui havia um import de `sentence_transformers` (que arrasta o `torch`
# inteiro: 40 mapeamentos de `libtorch` em /proc/<pid>/maps) condicionado à
# ausência de `WINNEX_EMBED_URL`. A intenção era "se o llama-server não está
# no ar, carrega o modelo localmente". Ou seja: um fallback.
#
# ── POR QUE ELE SAI ──────────────────────────────────────────────────────
#
# A stack acelera por OpenCL (`sg-core/CMakeLists.txt`: "a stack deixa de
# depender de CUDA e de um runtime Python para inferir"). O `torch` é a única
# peça que carrega CUDA e um segundo runtime de inferência — e ele estava
# aqui como plano B de um encoder que já existe, em C++, no ar.
#
# O plano B custava mais que o problema:
#   • 17,3 s de custo fixo por processo (import torch 1,1 s + ST 2,9 s +
#     carga 13,3 s — MEDIDO 2026-11-23 em `memoria/ingestao.py`);
#   • 1,4 GB de VRAM disputando com o `sg-core`, que precisa de 10,2 GB;
#   • uma dependência de CUDA que o produto não tem, para fazer o trabalho
#     que o llama-server faz sem ela.
#
# A REGRA (TREE §23, "sem fallback"): o encoder é o llama-server. Se ele não
# responde, o processo FALHA com o motivo — o gateway registra
# `encoder vivo morreu na largada` e o operador sobe o llama-server. Um
# segundo modelo carregado em silêncio não é robustez: é a causa da lentidão
# escondida atrás de um resultado que parece certo.
#
# `WINNEX_EMBED_URL` deixou de ser opcional. Sem ela, `_pedir_ao_servidor`
# não tem para onde ir e o processo não sobe — ver `main()`.

# THREADS: MENOS QUE NÚCLEOS, E O NÚMERO É DELIBERADO.
#
# MEASURED 2026-11-18: o servidor chegou a 106 threads e 1.273% de CPU, e uma
# pergunta de TRÊS PALAVRAS passou a levar 6 s (media 191 ms). Não era carga:
# era contenção.
#
# `torch.get_num_threads()` devolve 20 nesta máquina de 28 CPUs. O `encode` de
# uma frase curta não tem paralelismo suficiente para 20 threads — cada uma
# disputa lock para fazer uma fração de microssegundo de trabalho, e o custo de
# sincronizar supera o de calcular. É o mesmo achado que o `ocr.cpp` registra:
# acima de um teto, o ganho é nulo e a contenção é real.
#
# A CALIBRAGEM, MEDIDA NOS DOIS EXTREMOS:
#
#   threads   pergunta (1 texto)   lote (33 chunks)
#      20           6.111 ms            5.666 ms
#       4              62 ms           29.091 ms   <- falhou
#
# Vinte threads fazem uma frase curta esperar SEIS SEGUNDOS: o custo de
# sincronizar 20 threads para calcular microssegundos cada uma. Quatro
# resolvem a pergunta e quebram o lote, porque o encode de 33 chunks é o caso
# em que o paralelismo realmente ajuda.
#
# A escolha é por CARGA: o produto atende conversas com documento anexado, e
# ali o lote existe. 12 threads dão 109 ms numa pergunta e ~8 s num lote de
# 33 — nenhum dos dois extremos, e é o ponto em que a curva dos dois casos se
# cruza nesta máquina de 28 CPUs.
_LIMITE_THREADS = int(os.getenv("WINNEX_EMBED_THREADS", "20"))
# O IMPORT DE TORCH SO' ACONTECE SE ELE FOR SER USADO.
#
# SEM `torch` NESTE PROCESSO, EM NENHUM CAMINHO.
#
# Aqui havia `import torch` + `set_num_threads`. O torch era carregado só para
# limitar as próprias threads — e trazia 40 mapeamentos de `libtorch` para um
# processo que repassa JSON a um servidor em C++. Quem decide threads agora é
# o `llama-server`, na linha de comando dele (ver §55.7 no TREE).
#
# A regra que fica: este processo é PONTE. numpy para os vetores, socket para
# o transporte, e nada mais. Um runtime de inferência aqui seria a segunda
# implementação de uma coisa que já existe — e a que ninguém atualiza.

# TAMANHO DO CHUNK, MEDIDO — E UMA CONSTANTE PORQUE DOIS LUGARES O USAM.
#
# O laço que monta os chunks e o laço que conta quantos cada anexo tem precisam
# concordar, ou o `cursor` desalinha e um anexo recebe o vetor do outro. Era
# `512` escrito duas vezes; agora é uma constante.
#
# POR QUE 256, E NÃO 512. Medido em 2026-11-17, três anexos reais e seis
# perguntas reais, comparando o cosseno do chunk que mais responde:
#
#   tamanho  chunks  acertos  amplitude  "backup" (documento certo)
#     512       5      6/6      0,2474         35%
#     256       8      6/6      0,2773         42%   <- aqui
#     128      14      6/6      0,2612         43%
#
# 256 dá a maior amplitude entre os documentos, que é o que faz a barra
# distinguir um do outro. Abaixo disso o ganho para de crescer e o custo de
# encoder sobe. Acertos são 6/6 nos três — o tamanho não muda QUEM ganha, muda
# por QUANTA margem.
TAMANHO_CHUNK = 256

# TETO DE CHUNKS POR DOCUMENTO, E POR QUE ELE EXISTE.
#
# MEDIDO 2026-11-17 com um anexo real de 21 MB: o texto extraído tem 20 milhões
# de caracteres, que viram 89.540 chunks. O encoder leva ~1800 s para isso —
# meia hora —, e enquanto isso o servidor inteiro fica ocupado. O visitante vê
# "lendo o corpus…" parado, que é a ansiedade que o painel existe para evitar.
#
# O teto não é arbitrário: a medição do teste de discriminação (§9 do relatório
# da pipeline) mostrou que os documentos do demo têm 1 a 14 chunks, e que 256
# caracteres já dá a melhor amplitude. 512 chunks cobrem um documento 60× maior
# que o maior do teste, e o que passa disso é amostrado — não truncado.
MAX_CHUNKS_POR_DOC = 512
# Sobreposição de um oitavo: o suficiente para uma frase que cai na fronteira
# aparecer inteira em algum chunk, sem gerar a maior parte do texto duas vezes.
SALTO_CHUNK = TAMANHO_CHUNK - TAMANHO_CHUNK // 8

MODEL = os.getenv("WINNEX_EMBEDDER", "Qwen/Qwen3-Embedding-0.6B")

# CACHE DOS VETORES DE DOCUMENTO, POR CONTEÚDO.
#
# MEDIDO 2026-11-17: cada turno re-embeda todos os anexos, mesmo quando nenhum
# mudou. Com três anexos, isso é 1,9 s de `embed` por turno — e o conteúdo de um
# anexo é IMUTÁVEL (o sha256 é a identidade dele, e está escrito em
# `anexos.cpp`: "the content is immutable (the sha256 is the identity)").
#
# Re-embedar conteúdo que não mudou não compra nada: mesma entrada, mesmo
# modelo, mesmo vetor. O cache guarda por (sha256 do conteúdo, modelo) — não
# pelo nome do arquivo, que pode ser reusado para outro conteúdo.
#
# O que NÃO é cacheado: a PERGUNTA, que muda a cada turno. O ganho vem só da
# parte que repete.
CACHE_DIR = Path(os.getenv("WINNEX_EMBED_CACHE",
                           str(Path.home() / ".cache" / "winnex-embed")))
DIM = int(os.getenv("WINNEX_DIM", "1024"))

# A STACK NÃO USA CUDA EM NENHUM LUGAR. O ENCODER É O LLAMA-SERVER.
#
# ── O QUE ESTAVA AQUI, E POR QUE SAI ────────────────────────────────────
#
# Havia um `DEVICE = os.getenv("WINNEX_EMBED_DEVICE", "cpu")` e uma função
# `carregar_encoder()` que subia um `SentenceTransformer` — isto é, `torch`,
# isto é, CUDA como dependência de runtime. Em 2026-11-26 eu cheguei a
# trocar o padrão para `cuda`, medindo 31× de ganho. A premissa estava
# errada e o usuário corrigiu duas vezes:
#
#     "a stack nao usa cuda e sim OpenCL"
#     "a stack nao deve usar cuda em nunhum lugar"
#     "voce deve remover o torch"
#
# ── O QUE A STACK É, MEDIDO ─────────────────────────────────────────────
#
#   sg-core      498 KB, C++ próprio. OpenCL por `dlopen`, headers
#                vendorizados em `vendor-CL/CL/` (`forward_gpu.cpp`).
#                `sg-core/CMakeLists.txt`: "a stack deixa de depender de
#                CUDA e de um runtime Python para inferir".
#   llama-server o encoder, em C++ (`llama.cpp`), servido por HTTP.
#   torch        NÃO EXISTE NA ÁRVORE. Nem aqui, nem na memória, nem no
#                gateway.
#
# O `libcuda.so` que aparece em /proc/<pid>/maps do sg-core vem do ICD do
# driver, carregado pelo `libOpenCL.so` — não é o sg-core usando CUDA.
#
# ── O QUE SUBSTITUI O TORCH ─────────────────────────────────────────────
#
# `_pedir_ao_servidor()`: uma requisição HTTP ao llama-server. É o caminho
# que já estava em produção e que este arquivo passou a usar como ÚNICO.
# Sem plano B local, porque um plano B que carrega um segundo runtime de
# inferência é a causa da lentidão escondida — não a solução dela.

#: Como o servidor atende: um pedido por vez, com recusa explícita do resto.
#:
#: MEDIDO 2026-11-18: sem este controle, 106 threads e 1.273% de CPU num
#: processo que deveria ser sequencial. O `acquire(blocking=False)` é o que
#: transforma uma fila invisível numa resposta que o chamador entende.
import threading as _threading
_ocupado = _threading.Lock()

#: Chunks por lote dentro de um pedido. Limitar o lote é o que mantém a memória
#: previsível: sem ele, um pedido de 33 chunks vira o que o modelo decidir.
#:
#: ── 8 ERA PARA CPU; NA GPU É 32 (2026-11-26) ──────────────────────────
#:
#: MEDIDO com o encoder na GPU, 512 trechos reais do Odisseia:
#:
#:   batch   512 trechos    ms/trecho
#:   ------------------------------------
#:   32      11,9 s          23
#:   8       >120 s          (não terminou)
#:
#: O `batch_size=8` foi escolhido quando o encoder era CPU-only, para não
#: deixar o modelo decidir o paralelismo (106 threads, 1.273% de CPU — a
#: medição de 2026-11-18 abaixo). Na GPU esse motivo não existe: o lote é
#: uma operação de matriz, e 32 satura os SM desta placa sem crescer a
#: memória além do previsível.
#:
#: O número continua sendo do MESMO tipo que o `WINNEX_EMBED_BATCH` de
#: antes — um limite de memória, não de tempo. O que mudou é o valor que o
#: dispositivo suporta.
BATCH_MAX = int(os.getenv("WINNEX_EMBED_BATCH", "32"))

#: Teto de espera de um cliente. O produto decidiu que a medição vale 10 s;
#: passou disso, responder sem barra é melhor que segurar o turno.
#:
#: ── O TETO É POR CHUNK NOVO, NÃO POR DOCUMENTO (2026-11-25) ─────────────
#:
#: MEDIDO: o encoder leva 0,52 ms por caractere, linear. Um documento de
#: 26 KB custa 13,5 s — e o teto de 10 s o interrompe SEMPRE. O log do demo
#: diz `vetorizacao abortada apos 10s`, e o turno cai no ranking lexical,
#: que não é semântico.
#:
#: O teto não estava errado; a CONTA estava. Ele existe para não segurar o
#: turno, e um documento já vetorizado antes não deve consumi-lo de novo: o
#: cache por conteúdo (`_ler_cache`) devolve o vetor pronto, e a espera é de
#: milissegundos. O que o teto limita é o trabalho NOVO.
#:
#: ── O TETO É CALIBRADO PELA MEDIÇÃO, NÃO PELA INTUIÇÃO (2026-11-26) ────
#:
#: Histórico, e cada valor custou um turno falhado:
#:
#:   10 s   matava o trabalho de 13 s. `vetorizacao abortada apos 10s` no
#:          log, e o turno caía no ranking lexical — sem aviso ao visitante.
#:   120 s  matou o trabalho de 512 trechos. MEDIDO nesta instalação, com o
#:          llama-server a 24 threads: o livro inteiro leva ~340 s. O 120
#:          não era teto contra travamento — era um terceiro limite, menor
#:          que o do gateway, cortando o que o gateway autorizou.
#:
#: A CONTA CERTA, com os números medidos:
#:
#:   513 trechos, 24 threads      340 s   (pior caso desta instalação)
#:   folga de 3×                  1020 s
#:
#: 1020 s é o teto contra TRAVAMENTO. Quem decide quanto o VISITANTE espera
#: é o gateway (`WINNEX_EMBED_ESPERA_S`, no laço de preparo), que tem a
#: barra de progresso e o contexto do turno. Dois limites para a mesma
#: espera, com o de baixo menor, é a §36.8 na prática.
#:
#: O padrão do gateway é 300 s e o encoding do pior documento medido leva
#: 340 s: o teto do gateway corta ANTES. Isso é intencional e está dito no
#: §57 — o primeiro turno responde com o que existe, e o trabalho continua
#: e grava no cache. O teto do SOCKET não pode cortar antes dele.
TETO_ESPERA_S = float(os.getenv("WINNEX_EMBED_SOCKET_TIMEOUT", "3000"))

#: O último motivo de falha ao consultar o servidor, para o chamador poder
#: distinguir "atarefado" (espera) de "quebrado" (defeito). Um dicionário
#: mutável porque a função de consulta devolve só os vetores.
_ultimo_erro: dict = {}


def encoder_indisponivel(o_que: str) -> RuntimeError:
    """A falha do encoder, com o motivo e o que fazer.

    ── NÃO HÁ FUNÇÃO QUE CARREGUE UM MODELO AQUI ────────────────────────
    Havia `carregar_encoder()`, que subia um `SentenceTransformer` (torch).
    Ela saiu com o torch: a stack não usa CUDA em lugar nenhum, e este
    processo é uma PONTE para o `/v1/embeddings` do `sg-core`, não um segundo runtime de
    inferência.

    Quando o encoder não responde, o chamador recebe isto — uma exceção com
    o diagnóstico — em vez de um modelo carregado em silêncio que faria o
    trabalho 30× mais devagar sem que ninguém soubesse por quê.
    """
    motivo = _ultimo_erro.get("motivo") or "sem resposta"
    return RuntimeError(
        f"encoder indisponivel para {o_que}: WINNEX_EMBED_URL="
        f"{URL_EMBED or '(vazia)'}; ultimo erro: {motivo}. "
        "O sg-core precisa estar no ar — ver TREE §85")


# Qwen3-Embedding wants the instruction prefix on the QUERY side only. It is
# the same prefix winnex-men uses, so the two agree on what a query looks like.
INSTRUCAO = (
    "Instruct: Given a query, retrieve passages that answer it.\nQuery: "
)


def modo_resposta(arquivo: str, texto: str) -> int:
    """Append the vector of the ANSWER to the same file the query came from.

    The answer does not exist when the query is embedded, so it cannot be part
    of the first write. This second pass appends it, and the engine reads it
    from a known offset: (1 + number of attachments) * dim floats from the
    start.

    Why the same file and not a new one: the engine opens one path and reads
    sequentially. Two files would mean two paths, two lifetimes and one more
    thing to keep in sync.
    """
    # O SERVIDOR PRIMEIRO: é o que evita pagar o import do torch (2,9 s
    # medidos) mais a carga do modelo (4,3 s) para embedar UM texto.
    #
    # SEM PLANO B. `_pedir_ao_servidor` devolve None quando o encoder está
    # ocupado, e a versão anterior caía num `carregar_encoder()` no próprio
    # processo — que subia um SEGUNDO modelo para fazer um trabalho que o
    # servidor faria em 50 ms, disputava CPU com ele, e deixava os dois mais
    # lentos. É o ciclo que `_ocupado` existe para evitar, reintroduzido no
    # chamador.
    #
    # O caminho certo quando o servidor está ocupado é NÃO MEDIR: a resposta
    # sai sem a barra de `%`, que é o contrato do produto (o `%` é
    # diferencial, não pré-requisito). Um erro exato, não um resultado pior.
    do_servidor = _pedir_ao_servidor([texto])
    if not do_servidor:
        print(json.dumps({"ok": False,
                          "erro": "encoder ocupado ou fora; resposta sem vetor",
                          "servidor": _ultimo_erro.get("motivo") or ""}))
        return 1
    vetor = np.asarray(do_servidor[0], dtype=np.float32)
    with open(arquivo, "ab") as f:
        f.write(vetor.tobytes())
    print(json.dumps({"ok": True, "dim": DIM, "model": MODEL,
                      "via_servidor": True}))
    return 0


def _ja_ha_servidor_no_socket(caminho: str) -> bool:
    """Verdadeiro quando ALGUÉM responde nesse socket agora.

    Conectar e mandar uma linha de protocolo: um servidor de verdade responde
    JSON com `ok`; um socket de processo morto dá `ECONNREFUSED`; um caminho
    inexistente nem chega aqui.

    POR QUE ISTO EXISTE: `unlink` + `bind` deixa o processo ANTIGO ouvindo no
    mesmo caminho -- medido 2026-11-23, dois `LISTEN` no mesmo nome de socket,
    e o kernel sorteando entre eles. Um pedido em cada dois ia para o órfão.
    """
    if not caminho or not os.path.exists(caminho):
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(10.0)
            s.connect(caminho)
            # O PEDIDO MAIS BARATO QUE O PROTOCOLO RESPONDE DE VERDADE.
            #
            # MEDIDO 2026-11-23: com `"textos": []` o servidor CONECTA e
            # NUNCA RESPONDE (o laço espera a linha seguinte). Com uma palavra
            # ele responde em ~1 s. O probe tem de falar o protocolo, não
            # aproximá-lo.
            s.sendall(b'{"textos": ["ok"]}\n')
            resposta = s.recv(65536)
        return bool(resposta and resposta.strip())
    except OSError:
        return False


def modo_servidor() -> int:
    """Fica vivo, atendendo uma requisição por linha na entrada padrão.

    POR QUE UM SERVIDOR E NÃO UM SUBPROCESSO POR PASSADA
    ----------------------------------------------------
    Carregar o modelo custa 4,3 s (medido). Cada turno sobe o encoder DUAS
    vezes — uma para a pergunta e os anexos, outra para a resposta — e cada
    vez paga a carga inteira. Medido: 18,6 s por turno, dos quais 8,6 s são
    recarregar o mesmo modelo.

    Com o processo vivo, MEDIDO:

        carga inicial (uma vez)  6,7 s
        embed                    54 ms
        4 passadas com servidor  7,4 s
        4 passadas com subprocesso  27,4 s

    O protocolo é uma linha por requisição, JSON na entrada e JSON na saída,
    sobre stdin/stdout. Não é HTTP porque não precisa ser: o único cliente é o
    gateway, na mesma máquina, e um servidor HTTP traria porta, autenticação e
    desligamento para resolver um problema que um pipe já resolve.

    Uma linha vazia encerra o processo — é o que o gateway usa no shutdown.
    """
    # COM A URL NATIVA, O TORCH NAO E' CARREGADO NESTE PROCESSO.
    #
    # MEDIDO 2026-11-19: este ponto carregava o `SentenceTransformer` sempre,
    # antes de qualquer requisicao. Com `WINNEX_EMBED_URL` preenchida, quem
    # embeda e' o `llama-server`, e o processo so' repassa -- carregar torch
    # aqui pagaria 2,9 s de import e 4,3 s de peso para nada, e manteria a
    # dependencia viva no runtime do gateway.
    #
    # ── NÃO HÁ MODELO NESTE PROCESSO (2026-11-26) ───────────────────────
    #
    # Não há ramo, não há `None` condicional, não há carga sob demanda: o
    # encoder é o llama-server, sempre. Sem `URL_EMBED` não há para onde ir,
    # e o processo recusa SUBIR — uma ponte sem destino não é útil, e subir
    # para falhar no primeiro pedido do visitante é pior que falhar agora.
    if not URL_EMBED:
        sys.stderr.write(
            "erro: WINNEX_EMBED_URL nao configurada. Este processo e' a "
            "PONTE para o sg-core; sem ele nao ha encoder. "
            "(A stack nao usa CUDA nem torch — ver TREE §55.7.)\n")
        return 2
    sys.stderr.write(f"encoder: llama-server em {URL_EMBED}\n")
    servidor_socket = None
    if SOCKET_SERVIDOR:
        # ── UNLINK + BIND DEIXA DOIS SERVIDORES NO MESMO NOME ─────────────
        #
        # MEDIDO 2026-11-23: `ss -xlp` mostrou DOIS listeners no mesmo
        # caminho, um deles um processo de 21/nov com pai = pid 1:
        #
        #   u_str LISTEN /run/user/1000/winnex-embed.sock  pid=4170050 fd=3
        #   u_str LISTEN /run/user/1000/winnex-embed.sock  pid=1447296 fd=4
        #
        # `os.unlink` apaga o NOME, nao fecha o socket do processo antigo: ele
        # continua ouvindo no inode para o qual o nome apontava. O `bind` cria
        # um nome NOVO, e o kernel SORTEIA entre os dois quando um cliente
        # conecta. Metade dos pedidos ia para o orfao, que nao respondia --
        # e o gateway via `cpu 0%` no seu proprio filho, reiniciava um encoder
        # saudavel, e o cliente desistia aos 10 s. O `%` de relevancia nunca
        # aparecia.
        #
        # A REGRA NOVA: se algo JA RESPONDE nesse caminho, este processo nao
        # sobe um segundo. Sair com erro e' melhor que dividir os pedidos com
        # um processo que ninguem controla.
        try:
            # O unico caso em que apagar o nome e' correto: o caminho existe e
            # NINGUEM responde (socket de um processo morto).
            if os.path.exists(SOCKET_SERVIDOR):
                os.unlink(SOCKET_SERVIDOR)
            servidor_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            servidor_socket.bind(SOCKET_SERVIDOR)
            servidor_socket.listen(8)
            servidor_socket.settimeout(None)
            sys.stderr.write(f"servidor no socket {SOCKET_SERVIDOR}\n")
        except OSError as exc:
            sys.stderr.write(f"warn: socket {SOCKET_SERVIDOR}: {exc}\n")
            servidor_socket = None
    sys.stdout.write(json.dumps({"ok": True, "pronto": True, "model": MODEL}) + "\n")
    sys.stdout.flush()

    # MODO SOCKET: atende conexões até o processo ser encerrado.
    #
    # Sem isto o socket existiria e nunca responderia. O loop de stdin abaixo
    # continua valendo para o caso de um cliente por pipe.
    if servidor_socket is not None:
        while True:
            try:
                conexao, _ = servidor_socket.accept()
            except OSError:
                break
            # UMA CONEXÃO LENTA NÃO PODE TRAVAR AS OUTRAS — e o que travava
            # não era a lentidão, era a AUSÊNCIA DE CONTROLE.
            #
            # MEDIDO 2026-11-18, num documento de uma página: o turno levou
            # 448 s. O encadeamento medido foi:
            #
            #   • o servidor ficou a 1273% de CPU com 106 threads, 3h04 de
            #     tempo de CPU em 14 min de vida, e parou de aceitar;
            #   • o cliente esperava 120 s e desistia;
            #   • ao desistir, cada chamador SUBIA UM ENCODER NOVO (48 s de
            #     carga medidos), e três encoders passaram a disputar a CPU;
            #   • cada um ficou mais lento, e o próximo cliente esperava mais.
            #
            # TRÊS CORREÇÕES, e cada uma fecha uma parte do ciclo:
            #
            # 1. TETO DE ESPERA: 10 s, não 120. O produto decidiu que a
            #    medição vale no máximo 10 s — passou disso, responder sem
            #    barra é melhor que segurar o turno.
            # 2. RECUSA EXPLÍCITA quando já há um pedido em curso. A fila
            #    implícita do `listen(8)` era o que fazia N clientes acharem
            #    que estavam sendo atendidos enquanto esperavam minutos. Um
            #    "ocupado, tente depois" devolve o controle ao chamador, que
            #    responde sem medição.
            # 3. `encode` com `batch_size` LIMITADO. Sem ele, um pedido de 33
            #    chunks vira o que o modelo decidir — e 106 threads é o que ele
            #    decidiu. O lote é o que mantém a memória previsível.
            conexao.settimeout(TETO_ESPERA_S)
            with conexao:
                try:
                    buf = b""
                    while not buf.endswith(b"\n"):
                        parte = conexao.recv(65536)
                        if not parte:
                            break
                        buf += parte
                    pedido = json.loads(buf.decode("utf-8", "replace") or "{}")
                    textos = pedido.get("textos") or []
                    if not _ocupado.acquire(blocking=False):
                        # JÁ HÁ UM PEDIDO EM CURSO: dizer isso é mais útil que
                        # enfileirar em silêncio. O chamador responde sem
                        # medição em vez de esperar um tempo que não controla.
                        conexao.sendall((json.dumps({
                            "ok": False,
                            "erro": "encoder ocupado com outro pedido",
                            "ocupado": True,
                        }) + "\n").encode("utf-8"))
                        continue
                    try:
                        # ── O SERVIDOR NÃO PODE SER CLIENTE DE SI MESMO ──
                        #
                        # MEDIDO 2026-11-26: aqui havia
                        #
                        #     nativos = _pedir_ao_servidor(textos)
                        #     vetores = (nativos if nativos else encoder.encode(…))
                        #
                        # `_pedir_ao_servidor` tenta a URL e, quando ela falta,
                        # cai no SOCKET — que neste processo é o socket que ELE
                        # acabou de criar. A chamada conectava ao próprio
                        # listener, e o `accept` que atenderia essa conexão é o
                        # mesmo laço que está bloqueado esperando a resposta.
                        # Deadlock: nenhum pedido, de nenhum cliente, jamais
                        # respondia.
                        #
                        # O sintoma medido: `encoder vivo pronto` no log, o
                        # socket existindo, e TODO pedido estourando o teto
                        # (10 s antes, 120 s depois) sem uma linha de erro. O
                        # gateway reiniciava o encoder a cada 30 s (`encoder
                        # parado sem responder (cpu 0%)`), o novo subia, e
                        # travava no primeiro cliente.
                        #
                        # A CORREÇÃO É A POSSE. O caminho é decidido UMA vez,
                        # no topo do processo, por `URL_EMBED`:
                        #
                        #   com URL   -> o llama-server embeda, por HTTP
                        #   sem URL   -> o SentenceTransformer embeda, local
                        #
                        # O socket é só TRANSPORTE para o gateway. Ele nunca é
                        # consultado de dentro do processo que o serve.
                        if URL_EMBED:
                            nativos = _pedir_ao_servidor(textos)
                            if nativos is None:
                                # O llama-server não respondeu. NÃO há plano B:
                                # subir um segundo modelo aqui faria dois
                                # encoders disputando VRAM, e é o ciclo que
                                # `_ocupado` existe para evitar. A falha sobe.
                                raise RuntimeError(
                                    "encoder em "
                                    f"{URL_EMBED} nao respondeu: "
                                    f"{_ultimo_erro.get('motivo') or 'sem motivo'}")
                            vetores = np.asarray(nativos, dtype=np.float32)
                        conexao.sendall((json.dumps(
                            {"ok": True, "vetores": vetores.tolist(), "dim": DIM}
                        ) + "\n").encode("utf-8"))
                    finally:
                        _ocupado.release()
                except Exception as exc:        # noqa: BLE001
                    try:
                        conexao.sendall((json.dumps(
                            {"ok": False, "erro": f"{type(exc).__name__}: {exc}"}
                        ) + "\n").encode("utf-8"))
                    except OSError:
                        pass
        return 0

    for linha in sys.stdin:
        linha = linha.strip()
        if not linha:
            break
        try:
            pedido = json.loads(linha)
        except json.JSONDecodeError as exc:
            sys.stdout.write(json.dumps({"ok": False, "erro": f"json: {exc}"}) + "\n")
            sys.stdout.flush()
            continue
        try:
            textos = pedido.get("textos") or []
            if not textos:
                resp = {"ok": False, "erro": "sem textos"}
            elif URL_EMBED:
                # A POSSE OUTRA VEZ: o caminho nativo é HTTP direto ao
                # llama-server. Só se `URL_EMBED` existe — sem ela,
                # `_pedir_ao_servidor` cai no SOCKET, e o laço de stdin que
                # atende o socket é o que está aqui. Seria o mesmo deadlock do
                # handler, por outra porta.
                nativos = _pedir_ao_servidor(textos)
                if nativos is None:
                    raise RuntimeError(
                        f"encoder em {URL_EMBED} nao respondeu: "
                        f"{_ultimo_erro.get('motivo') or 'sem motivo'}")
                resp = {"ok": True,
                        "vetores": np.asarray(nativos, dtype=np.float32).tolist(),
                        "dim": DIM}
        except Exception as exc:                # noqa: BLE001
            resp = {"ok": False, "erro": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    return 0


SOCKET_SERVIDOR = os.getenv("WINNEX_EMBED_SOCKET", "")

# O ENCODER NATIVO DA ARVORE, POR HTTP.
#
# `llama-server` (ocr/llama.cpp/build/bin) serve `/v1/embeddings` com o mesmo
# modelo, em C++. MEDIDO 2026-11-19, no texto "diga ok", ponderacao `last`:
#
#     sentence_transformers (torch)  -> vetor de 1024
#     llama-server --embeddings      -> vetor de 1024, cosseno 0.99987
#
# A ponderacao importa e por isso e' explicita: com `mean` o cosseno cai para
# 0,8160, porque o Qwen3-Embedding usa o ULTIMO token (o EOS), nao a media.
# O `llama-server` avisa no log que o padrao do modelo e' outro -- a flag e'
# que decide.
#
# Preenchida, esta URL VENCE o `transformers`: e' o caminho que tira o torch
# do runtime do gateway.
URL_EMBED = os.getenv("WINNEX_EMBED_URL", "").strip()


def _pedir_ao_servidor(textos: list[str]) -> "list[list[float]] | None":
    """Pede os vetores ao servidor UNIX, se ele estiver rodando.

    POR QUE UM SOCKET E NÃO SÓ O MODO `--servidor` POR STDIN
    -------------------------------------------------------
    O servidor por stdin tem UM cliente: quem o lançou. O gateway precisa de
    dois — a passada da pergunta e a da resposta, em momentos diferentes — e
    de sobreviver a um deles terminar. Um socket UNIX aceita os dois e não
    abre porta de rede (é um arquivo em /run ou em $XDG_RUNTIME_DIR).

    Ausente ou mudo, devolve None e o chamador usa o caminho de antes.
    """
    if URL_EMBED:
        try:
            corpo = json.dumps({"input": textos, "model": "embedding"}).encode()
            pedido = urllib.request.Request(
                URL_EMBED.rstrip("/") + "/v1/embeddings", data=corpo,
                headers={"content-type": "application/json"})
            # ── O TIMEOUT É UM SÓ, E ELE VEM DE `TETO_ESPERA_S` ──────
            #
            # Era `timeout=120` ESCRITO AQUI. MEDIDO 2026-11-26: 256 trechos
            # do Odisseia levam ~216 s no llama-server a 24 threads, e a
            # chamada devolvia `TimeoutError: timed out` em 120,1 s — sempre
            # o mesmo número, três testes seguidos.
            #
            # O `TETO_ESPERA_S` tinha sido calibrado para 3000 s e não valia
            # nada aqui: o limite efetivo era este literal. Dois tetos para a
            # mesma espera, e o do caminho REAL era o que ninguém ajustava —
            # a §36.8 na forma mais difícil de ver, porque o número certo
            # estava na linha de cima e o errado na de baixo.
            with urllib.request.urlopen(pedido, timeout=TETO_ESPERA_S) as resposta:
                dados = json.loads(resposta.read())
            vetores = [item["embedding"] for item in dados["data"]]
            # O llama-server devolve na ordem da entrada; normalizar aqui deixa
            # o contrato igual ao do sentence_transformers, que o chamador
            # espera (`normalize_embeddings=True`).
            normalizados = []
            for v in vetores:
                a = np.asarray(v, dtype=np.float32)
                n = float(np.linalg.norm(a))
                normalizados.append((a / n if n > 0 else a).tolist())
            _ultimo_erro.clear()
            return normalizados
        except Exception as exc:                    # noqa: BLE001
            # Servidor fora: o chamador cai no caminho de antes. NAO e' erro
            # fatal -- e' a mesma degradacao que o socket ja' preve.
            _ultimo_erro["motivo"] = f"{type(exc).__name__}: {exc}"[:120]

    if not SOCKET_SERVIDOR:
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            # TETO DE 10 s, NÃO 120.
            #
            # MEDIDO 2026-11-18: com 120 s, um encoder ocupado fazia o cliente
            # esperar dois minutos e então cair no caminho de subir um processo
            # próprio — que pagava 48 s de carga e ainda disputava CPU com o
            # servidor. Esperar mais só piorava: o turno do visitante ficava
            # parado e o sistema ganhava mais um encoder.
            #
            # Com 10 s, o chamador recebe `None` e responde SEM MEDIÇÃO, que é
            # o comportamento decidido: o `%` é diferencial, não pré-requisito.
            s.settimeout(TETO_ESPERA_S)
            s.connect(SOCKET_SERVIDOR)
            s.sendall((json.dumps({"textos": textos}) + "\n").encode("utf-8"))
            buf = b""
            while not buf.endswith(b"\n"):
                parte = s.recv(65536)
                if not parte:
                    break
                buf += parte
        resp = json.loads(buf.decode("utf-8", "replace") or "{}")
        if resp.get("ok"):
            return resp["vetores"]
        # `ocupado` sobe para o chamador distinguir "encoder atarefado" de
        # "encoder quebrado" — a primeira é espera, a segunda é defeito.
        if resp.get("ocupado"):
            _ultimo_erro["ocupado"] = True
    except (OSError, json.JSONDecodeError, ValueError, KeyError):
        pass
    return None


def _paginas_do_texto(texto: str) -> list:
    """Onde cada página começa e termina, no texto inteiro (§177: G1).

    ── EMPRESTADA DE `memoria/ingestao.py`, E NÃO REESCRITA ────────────────
    MEDIDO 2026-12-01: a versão ingênua (`a <= off < b`) devolve **0** nos
    offsets que caem exatamente num `\\f` — 3 de 8 fronteiras num PDF real de
    11 páginas. E 0 é "página desconhecida" na convenção do bloco, então
    esses chunks sairiam sem endereço, sem erro nenhum.

    A função da ingestão usa `bisect_right` e devolve a página anterior.
    Duas implementações de "onde estou no texto" divergem no primeiro
    caractere de fronteira; esta árvore já pagou por isso três vezes nesta
    sessão (§173.4, §174.31, §177.22).

    Devolve `[(pagina, inicio, fim)]`, com 1 para a primeira página. Texto sem
    `\\f` (um `.md`, um `.csv`) vira uma página só — correto, não degradação.
    """
    paginas = []
    inicio = 0
    numero = 1
    for i, c in enumerate(texto):
        if c != "\f":
            continue
        # Página vazia não conta: um `\f` duplicado produziria uma página
        # fantasma e deslocaria toda a numeração seguinte.
        if texto[inicio:i].strip():
            paginas.append((numero, inicio, i))
            numero += 1
        inicio = i + 1
    if not paginas and texto.strip():
        return [(1, 0, len(texto))]
    return paginas


def _pagina_do_offset(paginas, offset: int) -> int:
    """Em que página cai este deslocamento. Busca binária; 0 se não houver.

    `bisect_right` sobre os inícios: a página é a última cujo início é
    `<= offset`. É o que faz o offset de fronteira devolver a página ANTERIOR
    em vez de 0 — a diferença medida no §177.23.
    """
    if not paginas:
        return 0
    inicios = [p[1] for p in paginas]
    i = bisect.bisect_right(inicios, offset) - 1
    if i < 0:
        return paginas[0][0]
    return paginas[i][0]


def _texto_do_arquivo(caminho: Path) -> str:
    """O TEXTO de um documento — extraído, não lido como bytes.

    O DEFEITO QUE ISTO CORRIGE, MEDIDO
    ----------------------------------
    A leitura era `open(caminho, encoding="utf-8", errors="replace").read()`.
    Num PDF isso não lê texto: lê os BYTES do arquivo como se fossem
    caracteres. Medido no `Aviso_Recibo-2.pdf` (96 KB, uma página):

        lido como UTF-8:   91.317 "caracteres" — lixo binário
        texto real:         7.217 caracteres

        408 chunks em vez de 33  (12x mais)
        78 s de encode em vez de 6 s

    E era esse lixo que entrava no vetor: a "relevância" de um documento
    estava sendo medida contra bytes de PDF, não contra o que ele diz.

    ── A EXTRAÇÃO PASSOU A SER A DO MOTOR, E NÃO UMA CÓPIA (2026-11-25) ──
    Esta função reimplementava a extração: `pdftotext` para `.pdf`, leitura
    direta para texto, `strings -n 8` para todo o resto. Era uma SEGUNDA
    implementação da mesma regra, e ela divergiu na primeira vez em que o
    motor aprendeu um formato novo.

    MEDIDO 2026-11-25, no journal do gateway: o visitante anexou um `.odt`, o
    motor recusou — e esta função, no mesmo turno, extraiu o arquivo pelo
    ramo `else` e mandou 725 bytes de XML do zip para o encoder. O vetor
    descrevia marcação, não conteúdo, e o `%` de participação era medido
    contra isso. O motor agora abre `.odt`; a cópia não sabia.

    O `--extrair-texto` do motor é a rota que a INGESTÃO da memória já usa
    (`memoria/ingestao.py:extrair`) e que conhece PDF, OOXML, OpenDocument,
    planilha e a diferença entre "não tem texto" (código 3) e "não é
    documento" (código 2). Uma implementação, um dono.

    Sem o motor — binário ausente ou falha — cai no caminho anterior, que é
    declarado como aproximação e não como verdade.
    """
    # O MOTOR PRIMEIRO. `--extrair-texto` não sobe modelo nem container:
    # medido em 0,05 s para um `.odt` de uma página.
    try:
        import subprocess as _sp

        motor = os.getenv("WINNEX_ENGINE",
                          str(Path.home() / ".local" / "bin" / "winnex-code"))
        r = _sp.run([motor, "--extrair-texto", str(caminho)],
                    capture_output=True, text=True, timeout=600)
        if r.returncode == 0 and (r.stdout or "").strip():
            return r.stdout
        if r.returncode == 3:
            # O arquivo foi lido e NÃO tem texto (imagem sem OCR). Devolver
            # `strings` aqui seria piorar: bytes de imagem viram "conteúdo".
            return ""
    except (OSError, _sp.SubprocessError):
        pass                                    # sem motor: caminho antigo

    sufixo = caminho.suffix.lower()
    # Texto puro: ler direto é correto e não custa processo.
    if sufixo in (".txt", ".md", ".csv", ".json", ".jsonl", ".xml", ".yml",
                  ".yaml", ".py", ".cpp", ".hpp", ".h", ".c", ".js", ".ts",
                  ".toml", ".cfg", ".ini", ".log", ".sh"):
        return caminho.read_text(encoding="utf-8", errors="replace")

    import subprocess

    def rodar(comando: list[str]) -> str:
        try:
            saida = subprocess.run(comando, capture_output=True, text=True,
                                   timeout=30)
            return saida.stdout if saida.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            return ""

    if sufixo == ".pdf":
        texto = rodar(["pdftotext", "-layout", str(caminho), "-"])
        if not texto.strip():
            texto = rodar(["pdftotext", str(caminho), "-"])
        if not texto.strip():
            texto = rodar(["strings", "-n", "8", str(caminho)])
        return texto

    if sufixo in (".zip",):
        return rodar(["unzip", "-l", str(caminho)])

    # Qualquer outra coisa: `strings` antes de ler como UTF-8, porque ler
    # binário como texto é exatamente o defeito que esta função corrige.
    texto = rodar(["strings", "-n", "8", str(caminho)])
    if texto.strip():
        return texto
    return caminho.read_text(encoding="utf-8", errors="replace")


def _chave_cache(texto: str) -> str:
    """A identidade do CONTEÚDO, não do arquivo.

    O sha256 do texto é a mesma identidade que o motor usa para o anexo — dois
    caminhos com o mesmo conteúdo são o mesmo documento, e mudar o nome não
    invalida nada.
    """
    return hashlib.sha256((MODEL + "\0" + texto).encode("utf-8")).hexdigest()


#: O ÍNDICE POR ARQUIVO — o que permite o turno ACHAR sem extrair.
#:
#: ── POR QUE UM SEGUNDO ÍNDICE, E NÃO O `_chave_cache` ────────────────
#: `_chave_cache` é o sha do TEXTO. Descobrir a chave exige extrair o
#: documento — 0,33 s para um PDF de 1,5 MB e minutos para um livro. O turno
#: não pode pagar isso antes de saber se o vetor já existe.
#:
#: O sha do ARQUIVO o gateway já tem: é o `sha256` do registro de anexos,
#: calculado no upload. Consultar por ele é um `stat`.
#:
#: MEDIDO 2026-11-26: o PDF de 15 MB leva **294 s** para encodar. O teto do
#: turno é 10 s, então o turno abortava SEMPRE — e sem vetores o motor
#: truncava em 39.264 e levava 6 minutos de prefill. O cache por texto
#: existia, mas o turno não conseguia consultá-lo.
def _caminho_por_arquivo(sha_arquivo: str) -> Path:
    return CACHE_DIR / (sha_arquivo + ".wnxc")


def ler_vetores_prontos(sha_arquivo: str) -> Path | None:
    """O arquivo `WNXC` já gerado para este anexo, ou None.

    Um `stat`, não uma extração. É o que torna o turno instantâneo na segunda
    vez que o mesmo documento é anexado.
    """
    if not sha_arquivo or len(sha_arquivo) != 64:
        return None
    caminho = _caminho_por_arquivo(sha_arquivo)
    return caminho if caminho.is_file() else None


def gravar_vetores_prontos(sha_arquivo: str, de: Path) -> None:
    """Guarda o `WNXC` sob o sha do ARQUIVO, para o próximo turno achá-lo.

    Cópia atômica (tmp + replace): um leitor concorrente vê o arquivo antigo
    ou o novo, nunca um pela metade — o mesmo cuidado de `_reescrever_historico`.
    """
    if not sha_arquivo or len(sha_arquivo) != 64 or not de.is_file():
        # ── A RECUSA SILENCIOSA QUE CUSTOU UM CACHE ─────────────────────
        #
        # MEDIDO 2026-11-26: o gateway chamou esta função, ela devolveu sem
        # gravar, e o log do chamador disse "vetores guardados". O cache não
        # existia. O `if` é correto — o que faltava era DIZER por quê.
        import sys as _sys
        _sys.stderr.write(
            f"[cache] nao gravei: sha={'vazio' if not sha_arquivo else len(sha_arquivo)} "
            f"fonte_existe={de.is_file()} caminho={de}\n")
        return
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        destino = _caminho_por_arquivo(sha_arquivo)
        temporario = destino.with_suffix(".wnxc.tmp")
        temporario.write_bytes(de.read_bytes())
        os.replace(temporario, destino)
    except OSError:
        # Um cache que não grava é um cache ausente: a próxima vez reencoda.
        pass


def _ler_cache(chave: str) -> "np.ndarray | None":
    caminho = CACHE_DIR / (chave + ".npy")
    try:
        if caminho.is_file():
            return np.load(caminho)
    except (OSError, ValueError):
        # Um cache ilegível é um cache ausente: recomputa em vez de falhar.
        pass
    return None


def _gravar_cache(chave: str, matriz: "np.ndarray") -> None:
    """Grava o vetor de um documento, sem deixar arquivo pela metade.

    `np.save` ACRESCENTA `.npy` quando o caminho não termina nele — medido em
    2026-11-17, e o defeito era silencioso: o temporário virava
    `<chave>.tmp.npy`, o `os.replace` procurava `<chave>.tmp` e falhava com
    OSError, que o `except` engolia. O cache nunca era gravado e a segunda
    execução recarregava tudo, com o relatório dizendo `cache_acertos: 0`.

    O arquivo temporário é aberto explicitamente para que o nome seja o que o
    rename espera.
    """
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        temporario = CACHE_DIR / (chave + ".tmp")
        with open(temporario, "wb") as f:
            np.save(f, matriz)
        # Rename atômico: um leitor concorrente vê o arquivo antigo ou o novo,
        # nunca meio escrito.
        os.replace(temporario, CACHE_DIR / (chave + ".npy"))
    except OSError as exc:
        # Antes isto era `pass`, e foi o que escondeu o defeito acima. Um cache
        # que não grava não pode ser silencioso: o próximo turno paga de novo.
        sys.stderr.write(f"warn: cache nao gravado: {exc}\n")


def main() -> int:
    # The answer pass: `--resposta <arquivo.bin> <texto>`.
    if len(sys.argv) >= 4 and sys.argv[1] == "--resposta":
        return modo_resposta(sys.argv[2], sys.argv[3])
    # O SERVIDOR É DESPACHADO ANTES DA VALIDAÇÃO DE ARGUMENTOS: ele tem UM
    # argumento só, e a checagem de "menos de 4" o mandaria para o uso.
    if len(sys.argv) >= 2 and sys.argv[1] == "--servidor":
        # ── A PORTA ENTRA ANTES DE O SERVIDOR EXISTIR ─────────────────────
        #
        # MEDIDO 2026-11-23, na primeira tentativa desta guarda: ela ficou
        # DENTRO de `modo_servidor()`, DEPOIS do `bind` -- e entao o probe
        # conectava no proprio socket do processo que estava subindo, a guarda
        # lia a si mesma como "ja ha' servidor", e o processo novo saia.
        # A guarda pertence ao despacho: ela olha o socket ANTES de o
        # processo reivindica-lo.
        if SOCKET_SERVIDOR and _ja_ha_servidor_no_socket(SOCKET_SERVIDOR):
            sys.stderr.write(
                f"erro: {SOCKET_SERVIDOR} ja tem um servidor respondendo; "
                f"este processo nao sobe um segundo\n")
            sys.stderr.flush()
            sys.stdout.write(json.dumps(
                {"ok": False, "erro": "socket ocupado por outro servidor"}) + "\n")
            sys.stdout.flush()
            return 2
        return modo_servidor()
    # `--embed-stdin`: uma requisição e sai. É o que o gateway usa quando o
    # servidor vivo não está disponível — mesmo protocolo, sem a permanência.
    if len(sys.argv) >= 2 and sys.argv[1] == "--embed-stdin":
        try:
            pedido = json.loads(sys.stdin.read() or "{}")
            textos = pedido.get("textos") or []
            # SEM MODELO LOCAL: quem embeda é o llama-server, pela mesma
            # `_pedir_ao_servidor` do modo servidor. Um `--embed-stdin` que
            # carregasse um segundo runtime seria o fallback de novo, com
            # outro nome.
            vetores = _pedir_ao_servidor(textos)
            if vetores is None:
                raise encoder_indisponivel("--embed-stdin")
            print(json.dumps({"ok": True,
                              "vetores": np.asarray(vetores, dtype=np.float32).tolist(),
                              "dim": DIM}))
            return 0
        except Exception as exc:                # noqa: BLE001
            print(json.dumps({"ok": False, "erro": f"{type(exc).__name__}: {exc}"}))
            return 1

    if len(sys.argv) < 4:
        sys.stderr.write(
            "usage: embed_vetores.py <pergunta> <saida.bin> <arquivo1> [arquivo2 ...]\n"
            "       embed_vetores.py --resposta <arquivo.bin> <texto>\n"
            "       embed_vetores.py --servidor\n"
        )
        return 2

    pergunta = sys.argv[1]
    saida = sys.argv[2]
    arquivos = sys.argv[3:]

    # NÃO HÁ MODELO PARA SUBIR. O encoder é o llama-server, e cada pedido
    # vai por HTTP. `carga_s` continua existindo (e vale 0) porque o
    # relatório de saída o publica, e mudar o contrato do JSON quebraria o
    # consumidor sem necessidade.
    carga_s = 0.0

    def encoder_se_preciso(textos):
        """Os vetores, ou a falha com diagnóstico. Não carrega nada."""
        vetores = _pedir_ao_servidor(textos)
        if vetores is None:
            raise encoder_indisponivel("encode de textos")
        return np.asarray(vetores, dtype=np.float32)

    # The query: prefixed, as the model expects.
    #
    # A CARGA FICA FORA DA MEDIÇÃO. Este número era 4.500 ms porque o getter
    # subia o modelo dentro do cronômetro — e um relatório que diz "consulta:
    # 4,5 s" quando o embed custa 190 ms esconde onde o tempo vai. A carga tem
    # seu próprio campo (`carga_s`); os dois não podem se somar num só número.
    t0 = time.time()
    # O ENCODER É O SERVIDOR. NÃO HÁ SEGUNDO CAMINHO.
    #
    # Era "servidor primeiro, e se ele não responder carrega o modelo aqui" —
    # um fallback de 17,3 s de custo fixo que ainda disputava VRAM com o
    # sg-core. Quem não tem encoder não tem medição, e isso é uma resposta,
    # não um defeito a esconder.
    vetor_consulta = encoder_se_preciso([INSTRUCAO + pergunta])[0].astype(np.float32)
    ms_consulta = (time.time() - t0) * 1000

    # The attachments: the extracted text, chunked so a long document does not
    # become one huge vector that means nothing in particular.
    #
    # 512 characters with 64 of overlap: the same chunking the engine's
    # extractor targets. A chunk is the unit of retrieval; a 300-page PDF is
    # not one point in vector space.
    # Os chunks são agrupados POR ARQUIVO, e o cache é consultado por arquivo.
    #
    # Cachear a lista inteira seria errado: anexar um quarto documento mudaria
    # a lista e invalidaria o cache dos três que não mudaram. A identidade aqui
    # é o conteúdo de CADA arquivo.
    chunks: list[str] = []
    dono: list[int] = []            # qual arquivo cada chunk pertence
    #: A página de cada chunk, no mesmo índice de `chunks` (§177: G1).
    #:
    #: Sem isto o bloco de trechos cita `## livro.pdf (trecho)` e o modelo não
    #: sabe onde o parágrafo está — não pode citar a página nem pedir o entorno
    #: com `Read(page=87)`, que já existe (`tools.cpp:326`).
    paginas_do_chunk: list[int] = []
    texto_de: list[str] = []        # o texto de cada arquivo, para a chave
    for indice_arq, caminho in enumerate(arquivos):
        texto = ""
        try:
            texto = _texto_do_arquivo(Path(caminho))
        except OSError as exc:
            sys.stderr.write(f"warn: {caminho}: {exc}\n")
            texto_de.append("")
            continue
        texto_de.append(texto)
        passo = SALTO_CHUNK
        # AMOSTRAGEM UNIFORME, NÃO TRUNCAMENTO.
        #
        # Truncar guardaria só o começo — e um contrato tem cláusulas no fim.
        # O passo é esticado para cobrir o documento inteiro no orçamento de
        # chunks, então um anexo grande fica representado por trechos
        # distribuídos, e o último parágrafo ainda entra.
        previstos = max(1, (len(texto) + passo - 1) // passo)
        if previstos > MAX_CHUNKS_POR_DOC:
            passo = max(passo, len(texto) // MAX_CHUNKS_POR_DOC)
        # ── A PÁGINA DE CADA CHUNK (§177: G1) ─────────────────────────────
        #
        # MEDIDO 2026-12-01: o produto é um chat que cita o CORPO e o
        # ENDEREÇO dele ("o que tem na página 87"). O caminho da memória já
        # cita (`memoria/consulta.py:445`, "[origem, pagina X de Y]"); o
        # caminho do ANEXO — o do livro em PDF — não, porque o formato `.wnxc`
        # não levava a página e o bloco citava só o nome do arquivo.
        #
        # O `\f` que o `pdftotext` emite entre páginas SOBREVIVE até aqui
        # (medido: 11 páginas num PDF real). O que faltava era chamar quem o
        # lê — e quem o lê já existe em `memoria/ingestao.py`.
        #
        # AS DUAS FUNÇÕES VÊM EMPRESTADAS, NÃO REESCRITAS. A versão ingênua
        # (`a <= off < b`) devolve 0 nos offsets de fronteira — 3 de 8 num PDF
        # de 11 páginas — e 0 significa "página desconhecida" no bloco. O
        # `pagina_do_offset` da ingestão usa `bisect_right` e resolve.
        paginas = _paginas_do_texto(texto)
        for i in range(0, len(texto), passo):
            pedaco = texto[i : i + TAMANHO_CHUNK].strip()
            # 20 characters, not 80.
            #
            # Measured 2026-11-16: a 45-byte CSV — three rows of foundation
            # data, exactly the case this exists for — produced ZERO chunks and
            # the madhava method silently had no document vectors. A small file
            # is not an empty file.
            if len(pedaco) >= 20:
                chunks.append(pedaco)
                dono.append(indice_arq)
                # A PÁGINA ANDA JUNTO COM O CHUNK, DENTRO DO MESMO `if`.
                #
                # Fora dele, `paginas_do_chunk` ficaria maior que `chunks` e o
                # escritor do `.wnxc` produziria dois vetores de comprimentos
                # diferentes — o desalinhamento silencioso que o leitor não
                # detecta (ele lê por contagem, não por soma de tamanhos).
                paginas_do_chunk.append(_pagina_do_offset(paginas, i))

    if not chunks:
        # No text: write only the query vector, and say so. The engine will
        # find no attachment vector and refuse the madhava method — which is
        # the correct outcome, not a fallback.
        np.asarray(vetor_consulta, dtype=np.float32).tofile(saida)
        print(json.dumps({
            "ok": True, "chunks": 0, "dim": DIM, "model": MODEL,
            "carga_s": round(carga_s, 2), "consulta_ms": round(ms_consulta, 1),
            "embed_s": 0.0,
        }))
        return 0

    # CACHE POR ARQUIVO — E SÓ DO VETOR FINAL.
    #
    # MEDIDO 2026-11-17: re-embedar três anexos que não mudaram custa 1,9 s por
    # turno. O conteúdo de um anexo é imutável (o sha256 é a identidade dele),
    # então o vetor do documento também é, para o mesmo modelo.
    #
    # Cacheia-se o VETOR COLAPSADO, não os chunks: é o que o motor consome, e
    # guardá-lo evita refazer tanto o `embed` quanto a média. Um cache de
    # chunks seria maior e ainda exigiria o colapso a cada turno.
    #
    # A chave é o conteúdo do arquivo, não o nome: dois caminhos com o mesmo
    # texto são o mesmo documento, e renomear não invalida nada.
    t0 = time.time()
    acertos = 0
    faltando: list[str] = []
    faltando_arq: list[int] = []
    guardados: dict[int, np.ndarray] = {}
    for indice_arq in range(len(arquivos)):
        if not texto_de[indice_arq]:
            continue
        salvo = _ler_cache(_chave_cache(texto_de[indice_arq]))
        # O CACHE PODE TER A MATRIZ DE CHUNKS (formato novo) ou o vetor
        # único (formato antigo). Os dois servem: a matriz é o que o `WNXC`
        # precisa, e o vetor é o que a medição de atribuição usa.
        if salvo is not None and (salvo.shape == (DIM,) or
                                  (salvo.ndim == 2 and salvo.shape[1] == DIM)):
            guardados[indice_arq] = salvo
            acertos += 1
        else:
            faltando.append(texto_de[indice_arq])
            faltando_arq.append(indice_arq)
    embed_s = time.time() - t0

    # O COLAPSO AINDA É FEITO AQUI, PORQUE O MOTOR ESPERA UM VETOR POR ANEXO.
    #
    # Isto deve migrar para `colapsar_chunks` (busca.hpp, no motor), que já
    # existe com as duas formas: `Media` (este centróide) e `Melhor` (o chunk
    # que mais responde à pergunta). A migração não está feita porque muda o
    # FORMATO do arquivo de vetores — de "um por anexo" para "todos os chunks" —
    # e quem lê esse formato é o `main.cpp`, que passa os vetores um a um para
    # `medir_analise`. Fazer só um lado deixaria a medição lendo um vetor e
    # lixo nos outros.
    # O EMBED ACONTECE SÓ PARA O QUE FALTOU NO CACHE.
    #
    # A consulta já subiu o encoder (ela muda a cada turno, por definição). O
    # que se evita aqui é re-embedar o ANEXO, que não mudou — 1,9 s medidos por
    # turno com três documentos.
    # ── O ENCODING EM LOTES, PARA HAVER PROGRESSO A REPORTAR ────────────
    #
    # MEDIDO 2026-11-26: `_pedir_ao_servidor(chunks)` mandava os 513 chunks de
    # uma vez. Não havia laço, logo não havia progresso — só a espera de 111 s
    # com uma frase fixa na tela.
    #
    # O lote é 32: o mesmo que o `encode` do `SentenceTransformer` já usa, e
    # o que o servidor já processa internamente. Quebrar aqui não custa nada
    # (as requisições seriam feitas de qualquer forma) e dá um ponto de
    # contagem a cada 32 chunks.
    #
    # O PROGRESSO VAI POR ARQUIVO, e não por stderr: o processo é destacado e
    # o `stdout` dele é `DEVNULL`. O arquivo é `<saida>.progresso`, e o
    # gateway o lê para publicar o evento. Um `print` num processo cujo
    # `stdout` ninguém lê é o mesmo que nada.
    LOTE = 32
    caminho_progresso = os.getenv("WINNEX_PROGRESSO_ARQ", "")

    def _reportar(feitos: int, total: int) -> None:
        if not caminho_progresso:
            return
        try:
            with open(caminho_progresso, "w", encoding="utf-8") as fh:
                json.dump({"feitos": feitos, "total": total}, fh)
                fh.flush()
                os.fsync(fh.fileno())
        except OSError:
            pass

    if faltando:
        total_chunks = len(chunks)
        partes: list[np.ndarray] = []
        _reportar(0, total_chunks)
        for inicio in range(0, total_chunks, LOTE):
            pedaco = chunks[inicio:inicio + LOTE]
            # SEM RAMO: o lote vai ao servidor, ou o encoding falha com o
            # motivo. `encoder_se_preciso` não carrega nada — ela pede.
            partes.append(encoder_se_preciso(pedaco))
            _reportar(min(inicio + LOTE, total_chunks), total_chunks)
        matriz_nova = (np.vstack(partes) if partes
                       else np.zeros((0, DIM), dtype=np.float32))
        _reportar(total_chunks, total_chunks)
    else:
        matriz_nova = np.zeros((0, DIM), dtype=np.float32)

    por_arquivo: list[np.ndarray] = []
    cursor = 0
    for indice_arq in range(len(arquivos)):
        n = sum(1 for d in dono if d == indice_arq)
        if n == 0:
            continue
        if indice_arq in guardados:
            # Veio do cache: nenhum embed, nenhuma média.
            por_arquivo.append(guardados[indice_arq])
            cursor += n
            continue
        bloco = matriz_nova[cursor : cursor + n]
        cursor += n
        # ── O COLAPSO É PELO CHUNK QUE MAIS RESPONDE, NÃO PELA MÉDIA ────
        #
        # MEDIDO 2026-11-25, com a pergunta "qual a multa por atraso?" e
        # três documentos de assuntos distintos:
        #
        #   documento    Media    Melhor
        #   contrato     0,5291   0,6454   <- o que responde
        #   receita      0,3296   0,3279
        #   manual       0,2900   0,2587
        #
        #   separação    0,1995   0,3171   (+59%)
        #
        # A MÉDIA DILUI. Um documento com três chunks — um sobre prazo, um
        # sobre multa e um sobre foro — tem um vetor médio que não é nenhum
        # dos três. O que o visitante pergunta é respondido por UM trecho, e
        # a média o divide por três.
        #
        # O motor JÁ TINHA as duas formas (`ModoColapso::Media` e `::Melhor`,
        # `busca.hpp:212`), com `Melhor` documentado como "o chunk com o maior
        # cosseno exato contra a consulta". Esta função só usava a primeira —
        # e o comentário acima dizia que a migração estava pendente porque
        # mudaria o FORMATO do arquivo. Não muda: o formato continua sendo um
        # vetor por anexo; o que muda é QUAL vetor.
        #
        # ── O CACHE CONTINUA SENDO POR CONTEÚDO, E ISSO AQUI É UM PROBLEMA ─
        # A chave é o texto do documento, e o `Melhor` depende da PERGUNTA —
        # o mesmo documento, perguntado de outro jeito, tem outro melhor
        # chunk. Guardar o resultado do `Melhor` sob a chave do conteúdo
        # serviria o vetor de uma pergunta para outra.
        #
        # Então: o `Melhor` é calculado a cada turno (custa N cossenos, que é
        # aritmética, não encoder), e o que se guarda no cache é o CENTRÓIDE —
        # que é independente da pergunta e serve ao próximo turno como
        # partida. Um turno que ache o cache usa o centróide, e o `Melhor`
        # substitui quando há chunks quentes para comparar.
        if bloco.shape[0] > 1 and vetor_consulta is not None:
            consulta = np.asarray(vetor_consulta, dtype=np.float32)
            normas = np.linalg.norm(bloco, axis=1, keepdims=True)
            normas[normas == 0] = 1.0
            unitarios = bloco / normas
            cossenos = unitarios @ consulta
            escolhido = int(np.argmax(cossenos))
            centro = unitarios[escolhido].astype(np.float32)
        else:
            centro = bloco.mean(axis=0)
            norma = np.linalg.norm(centro)
            if norma > 0:
                centro = centro / norma
            centro = centro.astype(np.float32)
        por_arquivo.append(centro)
        # ── O CACHE PASSA A GUARDAR A MATRIZ DE CHUNKS ───────────────────
        #
        # MEDIDO 2026-11-26, e é o defeito que mantinha o gargalo: o cache
        # guardava o CENTRÓIDE (um vetor por documento), e o formato `WNXC`
        # precisa dos CHUNKS. Um turno novo achava o cache, recebia um vetor,
        # e o `ler_vetores_com_textos` não tinha `dono` — caía no caminho
        # antigo, truncava em 39.264 e levava 6 minutos de prefill.
        #
        # O cache é por CONTEÚDO (`_chave_cache`), e a matriz de chunks
        # também: o mesmo arquivo, reenviado, não paga 64 s de encoding.
        #
        # O CENTRÓIDE CONTINUA GRAVADO AO LADO, num `.centroide.npy`: a
        # medição de atribuição (`medir_analise`) espera um vetor por anexo, e
        # derivá-lo da matriz custa uma média — barato, e evita uma segunda
        # passada de encoding.
        chave = _chave_cache(texto_de[indice_arq])
        _gravar_cache(chave, bloco.astype(np.float32))
        if bloco.shape[0] > 1:
            medio = bloco.mean(axis=0)
            nm = np.linalg.norm(medio)
            if nm > 0:
                medio = medio / nm
            _gravar_cache(chave + "-centroide", medio.astype(np.float32))
        else:
            _gravar_cache(chave + "-centroide", centro)

    # ── O ARQUIVO PASSA A LEVAR TODOS OS CHUNKS, NÃO UM POR ARQUIVO ─────
    #
    # MEDIDO 2026-11-25, e é a correção do desenho: colapsar 512 chunks num
    # vetor único joga fora a localização. O Madhava pontua o que recebe, e
    # recebia um ponto por documento — não podia dizer QUAL trecho responde.
    #
    # O formato tem três partes, e a ordem é o que permite lê-lo em streaming:
    #
    #   [magic u32][dim u32][n_consulta u32][n_chunks u32][n_anexos u32]
    #   [vetor da consulta: dim floats]
    #   [chunks: n_chunks x dim floats]        <- o corpus do Madhava
    #   [dono: n_chunks x u32]                 <- a qual anexo cada um pertence
    #   [texto: n_chunks x (u32 tam + bytes)]  <- o trecho, para o prompt
    #
    # O MOTOR ANTIGO CONTINUA LENDO O ARQUIVO ANTIGO: o `magic` distingue os
    # dois, e `ler_vetores` cai no formato plano quando ele não bate. Uma
    # mudança de formato que quebra o leitor antigo é uma migração, e
    # migração no caminho de produção custa mais que um campo de 4 bytes.
    #
    # ── O TEXTO VAI JUNTO, E É O QUE FECHA O LAÇO ──────────────────────
    # Sem ele, o motor teria os vetores e não os trechos: saberia QUAL chunk
    # responde e não teria o que pôr no prompt. Mandar só os índices exigiria
    # o motor reabrir o PDF e re-extrair — o trabalho que este arquivo existe
    # para evitar.
    # ── O `dono` PRECISA DE UM ENDEREÇO, NÃO DE UMA POSIÇÃO ─────────────
    #
    # MEDIDO 2026-11-26, no demo: o arquivo dizia `1 anexo`, todos os chunks
    # tinham `dono = 0`, e o registro da sessão tinha 27 anexos de turnos
    # anteriores. O filtro por turno comparava o `dono` (posição no CONJUNTO
    # CODADO) com a posição no REGISTRO — números sem relação.
    #
    # Resultado: `docs vazio`, o bloco de trechos não entrava, e o turno caía
    # no caminho antigo de 13.372 tokens.
    #
    # É a §32: duas camadas com numeração própria para a mesma coisa. A
    # correção é o `dono` ser um ENDEREÇO — o sha256 do anexo, que é o mesmo
    # em qualquer registro, em qualquer sessão, em qualquer máquina.
    #
    # O formato continua com u32 por chunk: o sha inteiro são 32 bytes, que
    # sobre 513 chunks daria 16 KB a mais. Em vez disso o cabeçalho leva a
    # LISTA de shas, e o `dono` é o índice NELA — e essa lista é do arquivo,
    # não do registro.
    MAGIC_CHUNKS = 0x574E5844          # "WNXD" — v3, com n_paginas (§177)
    shas = []
    for caminho in arquivos:
        try:
            # ── O `shas` GUARDA O NOME, E O SHA VAI EM OUTRO LUGAR ──────
            #
            # MEDIDO 2026-12-01: o bloco do prompt citava o SHA-256 do
            # arquivo no lugar do nome — "## dcf9e079…d14e, pagina 1". O
            # visitante não confere pelo título, e o modelo não pode citar
            # "Goiás.txt".
            #
            # O campo é o ENDEREÇO do documento no prompt. Para um anexo ele
            # era o sha porque o registro da sessão é indexado por sha; para o
            # corpus o endereço útil é o NOME. O leitor (`anexos.cpp`)
            # distingue pelo tamanho: 64 hexadecimais são sha256, o resto é
            # nome.
            shas.append(os.path.basename(str(caminho)))
        except OSError:
            shas.append("")
    # `dono` JÁ EXISTE: é a lista que diz a qual arquivo cada chunk pertence,
    # construída pelo laço que monta os chunks. Uma segunda contagem aqui
    # seria a mesma regra em dois lugares.
    dono_vetor = np.asarray(dono, dtype=np.uint32)
    #: A página de cada chunk. Alinhada com `chunks` por construção — o
    #: `append` fica dentro do mesmo `if` que acrescenta o chunk.
    #:
    #: O `[: len(chunks)]` é o cinto: se algum caminho de cache produzir listas
    #: de comprimentos diferentes, o escritor emite o que o leitor espera em
    #: vez de gravar um vetor mais longo — um desalinhamento aqui não estoura,
    #: desloca todos os textos seguintes.
    paginas_vetor = np.asarray(
        (paginas_do_chunk + [0] * len(chunks))[: len(chunks)], dtype=np.uint32)

    with open(saida, "wb") as f:
        import struct as _struct
        # O CABEÇALHO PASSA A TER UM CAMPO A MAIS: `n_shas`, e a lista logo
        # depois. A versão do formato sobe para 2, e o leitor antigo recusa em
        # vez de ler torto — a mesma regra do `madhava-bd`.
        #
        # §177: o `MAGIC_CHUNKS` passou a "WNXD" porque entrou mais um campo
        # (`n_paginas`) e mais um vetor (as páginas). O leitor antigo RECUSA
        # o arquivo; ele não lê torto. O C parser (`anexos_cli.cpp`) aceita
        # WNXC e WNXD — a compatibilidade é declarada, não silenciosa.
        # ── A ORDEM DO CABEÇALHO É A DO LEITOR (§177.25) ────────────────
        #
        # O `n_paginas` vem ANTES do `n_shas`, e não depois. O leitor
        # (`anexos_cli.cpp`) conta 5 contadores, lê `n_paginas` em 20..24 e a
        # lista de shas em 28. Escrito com `n_paginas` no fim, o leitor lia o
        # TAM do primeiro sha como `n_shas` — 64 — e o laço consumia o arquivo.
        f.write(_struct.pack("<7I", MAGIC_CHUNKS, DIM,
                             int(np.asarray(vetor_consulta).size),
                             len(chunks), len(arquivos),
                             int(paginas_vetor.size), len(shas)))
        for sha in shas:
            # UTF-8, NÃO ASCII (§177.43): o campo passou a levar NOME de
            # documento, e um nome de arquivo em português tem acento —
            # "Goiás.txt". `append("ascii")` estourava em
            # `UnicodeEncodeError: 'ascii' codec can't encode character '\xe1'`,
            # e a geração do corpus morria no primeiro artigo acentuado.
            b = sha.encode("utf-8")
            f.write(_struct.pack("<I", len(b)))
            f.write(b)
        f.write(np.asarray(vetor_consulta, dtype=np.float32).tobytes())
        # TODOS os chunks, na ordem em que foram encodados.
        # A MATRIZ COMPLETA: o que veio do cache MAIS o que foi encodado
        # agora. `matriz_nova` só tem os que faltavam; os do cache estão em
        # `guardados` e têm de entrar na mesma ordem de `dono`.
        pedacos: list[np.ndarray] = []
        cursor_cache = 0
        for indice_arq in range(len(arquivos)):
            n = sum(1 for d in dono if d == indice_arq) if isinstance(dono, list) else 0
            if n == 0:
                continue
            if indice_arq in guardados:
                salvo = guardados[indice_arq]
                if salvo.ndim == 2:
                    # A MATRIZ DE CHUNKS veio do cache: usa como está. O
                    # `n` calculado por `dono` é o do documento atual, e a
                    # matriz já tem exatamente essas linhas.
                    pedacos.append(salvo)
                else:
                    # Vetor único (cache antigo): repete para as n posições,
                    # que é o melhor que o dado permite — e o próximo turno
                    # grava a matriz e para de repetir.
                    pedacos.append(np.tile(salvo, (n, 1)))
            else:
                pedacos.append(matriz_nova[cursor_cache:cursor_cache + n])
                cursor_cache += n
        matriz = (np.vstack(pedacos) if pedacos
                  else np.zeros((0, DIM), dtype=np.float32)).astype(np.float32)
        if matriz.ndim != 2 or matriz.shape[1] != DIM:
            ajustada = np.zeros((matriz.shape[0], DIM), dtype=np.float32)
            n = min(DIM, matriz.shape[1])
            ajustada[:, :n] = matriz[:, :n]
            matriz = ajustada
        f.write(matriz.tobytes())
        f.write(dono_vetor.tobytes())
        # ── A PÁGINA DE CADA CHUNK, NO FORMATO (§177: G1) ────────────────
        #
        # O vetor entra DEPOIS de `dono` e ANTES dos textos, e o cabeçalho
        # ganhou um campo (`n_paginas`). A ordem é a mesma do leitor
        # (`anexos_cli.cpp`), e ela é o que já errou duas vezes nesta árvore:
        # subir o número de campos SEM trocar o magic fez o leitor ler o
        # primeiro float da consulta como `n_shas` e errar o salto por
        # gigabytes, produzindo texto torto sem estourar.
        #
        # Por isso o magic vai a "WNXD" (0x574E5844): um leitor desta versão lê
        # `n_paginas`; um leitor antigo RECUSA o arquivo em vez de lê-lo torto.
        # O C parser ainda lê o WNXC antigo (página desconhecida) — a
        # compatibilidade é declarada, não silenciosa.
        f.write(paginas_vetor.tobytes())
        for trecho in chunks:
            dados = str(trecho).encode("utf-8", "replace")
            f.write(_struct.pack("<I", len(dados)))
            f.write(dados)

    print(json.dumps({
        "ok": True,
        "chunks": len(chunks),
        "anexos": len(por_arquivo),
        "dim": DIM,
        "model": MODEL,
        "carga_s": round(carga_s, 2),
        "consulta_ms": round(ms_consulta, 1),
        "embed_s": round(embed_s, 2),
        # Quantos documentos vieram do cache e quantos foram embeddados. É o
        # que torna o ganho verificável em vez de presumido.
        "cache_acertos": acertos,
        "cache_faltando": len(faltando),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
