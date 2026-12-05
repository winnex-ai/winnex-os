#!/usr/bin/env python3
"""ingestao.py — transforma o arquivo que o admin subiu em memória consultável.

O CAMINHO, EM QUATRO PASSOS, E POR QUE CADA UM É SEPARADO
---------------------------------------------------------
  1. TEXTO      `winnex-code --extrair-texto` — determinístico, sem modelo.
  2. CHUNKS     divisão por tamanho com sobreposição, aqui.
  3. VETORES    `Store.merge_documents` — acrescenta ao índice do grupo.
  4. REGISTRO   `registro.anexar` — o estado que o painel lê.

Eles não se juntam porque cada um falha de um jeito, e o painel precisa dizer
QUAL. "Falhou" sem motivo é a mesma coisa que não ter painel: o admin não sabe
se ré-envia o arquivo ou se o problema é o texto que o PDF não tem.

AS DECISÕES QUE A MEDIÇÃO IMPÔS
-------------------------------
- `merge_documents`, NUNCA `add`. Medido: `add` chama `build()` com o corpus
  inteiro — um upload de 10 documentos reembeda os 10.000 do grupo.
- O ENCODER É CARREGADO UMA VEZ POR LOTE (2,4 s medidos), não por arquivo.
- NÃO se usa o `ChunkEngine` do `winnex_nano`: medido, ele é model-driven e sem
  um modelo na outra ponta devolve `[{doc_id: -1, text: ""}]`. A memória divide
  por tamanho, como o coletor do site já faz (`meta: {file, chunk}`).
- O `meta` de cada chunk guarda o `doc` do registro. É o que dá a rastreabilidade
  de um vetor até o documento que o produziu — o `Store` não filtra por
  metadado, então quem precisa apagar um documento reconstrói o índice do grupo
  a partir do diário (`registro.documentos()`), e o `meta` é a única ligação
  entre a linha do diário e o texto vetorizado.

O QUE ELE NÃO FAZ: não decide escopo. `para` chega pronto do upload; aqui só é
repassado ao registro. A regra de quem recebe é `registro.pode_receber`.

BSL 1.1 | pay@winnex.ai
"""
from __future__ import annotations

import bisect
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import registro  # noqa: E402

#: O motor que sabe extrair texto. O mesmo que o gateway usa — uma
#: implementação da extração, não duas.
MOTOR = os.getenv("WINNEX_ENGINE", str(Path.home() / ".local" / "bin" / "winnex-code"))

#: Onde o `winnex_claude_men` vive: o venv do men, não o python do sistema.
PYTHON_MEN = os.getenv("WINNEX_PYTHON_MEN", str(Path.home() / ".venvs" / "winnex-men" / "bin" / "python"))

#: Tamanho do chunk e sobreposição. 800 caracteres cabem com folga no
#: `MAX_CHARS = 4000` do encoder e no `MAX_SEQ_LENGTH = 1024` — e a
#: sobreposição de 100 evita que uma frase na fronteira fique invisível para a
#: busca nos dois lados.
TAMANHO_CHUNK = int(os.getenv("WINNEX_CHUNK_CHARS", "800"))
SOBREPOSICAO = int(os.getenv("WINNEX_CHUNK_OVERLAP", "100"))


# ---------------------------------------------------------------------------
# 1. Texto
# ---------------------------------------------------------------------------
@dataclass
class Texto:
    ok: bool
    texto: str = ""
    origem: str = ""       # "texto" | "ocr" | "binario" | ""
    erro: str = ""
    codigo: int = 0


#: Onde o OCR nativo do motor responde (§177.52). Mesmo host do encoder: o
#: `sg-core` é o processo que tem os `.onnx` carregados.
URL_OCR = os.getenv("WINNEX_OCR_URL", "http://10.100.0.1:30001").strip()


def _ocr_do_pdf(caminho: Path) -> tuple[str, str]:
    """O texto de um PDF SEM camada de texto, pelo OCR nativo do motor.

    Devolve `(texto, origem)`. Vazio quando não há como reconhecer — e vazio
    NÃO é erro: o chamador continua com o código 3.

    ── O QUE ELE SUBSTITUI (§177.54) ──────────────────────────────────────
    A mensagem de `extrair` dizia "sem OCR instalado", e o OCR responde em
    `:30001/v1/ocr` a 0,10 s desde o §177.52. Um PDF escaneado era marcado
    "sem texto", a página não existia para vetorizar, e a pergunta "o que tem
    na página 87" era impossível num livro sem camada de texto.

    ── POR QUE RASTERIZAR AQUI ────────────────────────────────────────────
    A rota recebe RGB CRU, 3 bytes por pixel. PNG/JPEG exigiriam um
    decodificador no motor; o `pdftoppm` está na mesma família do
    `pdftotext` que a árvore já usa e escreve PPM — que é RGB cru com um
    cabeçalho de texto de três linhas.

    ── O TETO É DE PÁGINAS, NÃO DE BYTES ──────────────────────────────────
    O teto de 20 páginas existe porque o OCR é caro. O número que estava aqui
    — "~0,1 s por página, um livro de 300 páginas levaria 30 s" — era FALSO, e
    a origem do erro é instrutiva: ele veio do §177.52, onde a rota foi
    provada com uma imagem de **4x4 pixels em branco** (0,104 s). Uma página
    A4 a 200 dpi tem 3,87 milhões de pixels, 966 mil vezes mais.

    MEDIDO 2026-12-02, numa página real:

        4x4 em branco        0,02-0,16 s
        1653x2339, 34 linhas 6,5 s   (depois da correção do motor, ver abaixo)

    e antes da correção do motor a MESMA página levava **32,5 s** — que,
    vezes 20 páginas, é o "580 s" do relato "está demorando muito para ler um
    arquivo". O comentário aqui mandava o admin esperar 30 s para um livro; o
    certo é esperar minutos, e é isso que o teto precisa refletir.

    As duas correções do motor (`sg-core/src/ocr_nativo.cpp`, §194.8): o
    fallback de quatro reconhecedores disparava em todas as linhas, e as
    linhas rodavam uma de cada vez. 32,5 s -> 6,5 s, texto idêntico.
    """
    if caminho.suffix.lower() != ".pdf":
        return "", ""
    import re                                            # noqa: PLC0415
    import tempfile                                      # noqa: PLC0415
    import urllib.error                                  # noqa: PLC0415
    import urllib.request                                # noqa: PLC0415

    max_paginas = int(os.getenv("WINNEX_OCR_MAX_PAGINAS", "20") or "20")
    try:
        with tempfile.TemporaryDirectory(prefix="wnnx-ocr-") as tmp:
            # 200 dpi é o que o OCRia espera; `-png` não, `-r` sim: PPM é o
            # formato sem decodificador do outro lado.
            subprocess.run(
                # SEM `-ppm`: esta versão do poppler (22.02) não aceita a
                # flag, e P6 JÁ É o padrão da saída de cor. MEDIDO
                # 2026-12-01: `pdftoppm: rc=99` e zero arquivos — o OCR
                # recebia nada e o código 3 saía como "sem texto".
                ["pdftoppm", "-r", "200", "-f", "1", "-l", str(max_paginas),
                 str(caminho), f"{tmp}/p"],
                capture_output=True, timeout=300, check=False)
            partes = sorted(Path(tmp).glob("p*.ppm"))
            if not partes:
                return "", ""

            # ── AS PÁGINAS SÃO INDEPENDENTES, E RODAM JUNTAS ────────────
            #
            # MEDIDO 2026-12-02, numa página A4 a 200 dpi: 6,5 s de OCR. Vinte
            # páginas em fila davam os ~580 s do relato "está demorando muito
            # para ler um arquivo". O servidor é uma thread por conexão e a
            # rota do OCR não usa trava — duas páginas não compartilham nada.
            #
            # MEDIDO com o mesmo livro, três páginas:
            #     em fila:     18,5 s
            #     em paralelo: 10,7 s   (mesmos textos, byte a byte)
            #
            # O ganho é menor que 3x porque o OCR já usa 8 threads dentro de
            # si (os reconhecedores de linha), e a máquina tem 28. Quatro
            # páginas em voo saturam a banda de memória sem acelerar o resto.
            def _uma(parte: Path) -> str:
                dados = parte.read_bytes()
                # CABEÇALHO PPM (P6): "P6\n<largura> <altura>\n<255>\n".
                m = re.match(rb"P6\s+(\d+)\s+(\d+)\s+255\s", dados)
                if not m:
                    return ""
                largura, altura = int(m.group(1)), int(m.group(2))
                rgb = dados[m.end():]
                if len(rgb) < largura * altura * 3:
                    return ""
                req = urllib.request.Request(
                    URL_OCR.rstrip("/") + "/v1/ocr", data=rgb,
                    headers={"content-type": "application/octet-stream",
                             "x-winnex-largura": str(largura),
                             "x-winnex-altura": str(altura)})
                # O PRAZO É POR PÁGINA, e era 120 s. Com 4 em voo numa máquina
                # carregada, uma página pode passar disso sem nada estar
                # errado — e um timeout no meio do livro marca "sem texto" para
                # o arquivo inteiro (a exceção sobe para o `except` de fora).
                with urllib.request.urlopen(req, timeout=300) as r:
                    resp = json.loads(r.read())
                if resp.get("ok") and resp.get("texto", "").strip():
                    return resp["texto"].strip()
                return ""

            from concurrent.futures import ThreadPoolExecutor   # noqa: PLC0415

            em_voo = max(1, int(os.getenv("WINNEX_OCR_PARALELO", "4") or "4"))
            with ThreadPoolExecutor(max_workers=em_voo) as pool:
                # `map` PRESERVA A ORDEM — e a ordem das páginas é o texto.
                # Um `as_completed` aqui embaralharia o livro.
                textos = [t for t in pool.map(_uma, partes) if t]
            if not textos:
                return "", ""
            return "\n\n".join(textos), "ocr"
    except (OSError, ValueError, subprocess.SubprocessError,
            urllib.error.URLError, json.JSONDecodeError):
        # O OCR não respondeu: o código 3 continua sendo a resposta certa.
        return "", ""


def extrair(caminho: Path) -> Texto:
    """O texto de um documento, pelo motor. Sem modelo, sem container.

    CÓDIGOS, e o que cada um quer dizer para o admin:
      0  há texto
      3  o arquivo foi lido e NÃO tem texto (imagem sem OCR)
      2  não é documento reconhecível
    Os três levam a ações diferentes, e por isso o `erro` é dito em português.
    """
    try:
        saida = subprocess.run([MOTOR, "--extrair-texto", str(caminho)],
                               capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as exc:
        return Texto(False, erro=f"motor indisponível: {type(exc).__name__}", codigo=-1)

    origem = (saida.stderr or "").strip().splitlines()
    origem = origem[-1] if origem else ""
    # ── "TEM TEXTO" NÃO É "TEM BYTES" (§177.57) ─────────────────────────
    #
    # MEDIDO 2026-12-01, com um PDF de imagem gerado para exercitar o OCR:
    #
    #   motor --extrair-texto  ->  rc=0 · stdout='\x0c\n' · stderr='texto'
    #
    # O `\x0c` é o SEPARADOR DE PÁGINA do `pdftotext`. Um PDF sem camada de
    # texto produz uma página vazia, e o texto inteiro é esse caractere. O
    # `stdout.strip()` do Python NÃO remove `\x0c`, então o teste antigo dava
    # "tem texto": o código 3 nunca chegava, o OCR nunca era chamado, e a
    # página vazia ia para o índice como se fosse conteúdo.
    #
    # A regra: o texto TEM de ter algo além de espaço, quebra de linha e
    # separador de página. É o que a extração da árvore chama de "sem texto".
    def _tem_conteudo(t: str) -> bool:
        return any(not c.isspace() and c != "\x0c" for c in t)

    if saida.returncode == 0 and _tem_conteudo(saida.stdout):
        return Texto(True, texto=saida.stdout, origem=origem, codigo=0)
    if saida.returncode == 0 or saida.returncode == 3:
        # ── O OCR, QUE EXISTE E NÃO ERA CHAMADO (§177.54) ────────────────
        #
        # MEDIDO 2026-12-01: a mensagem dizia "sem OCR instalado" — e o OCR
        # responde em `:30001/v1/ocr`, 200 em 0,10 s, desde o §177.52. Um PDF
        # escaneado era marcado "sem texto" e a página não existia para
        # vetorizar; a pergunta "o que tem na página 87" era impossível num
        # livro sem camada de texto.
        #
        # O OCR do motor recebe RGB CRU (3 bytes por pixel) e as dimensões em
        # cabeçalho, então quem rasteriza é esta função. `pdftoppm` está na
        # mesma família do `pdftotext` que a árvore já usa, e rasteriza UMA
        # página por vez, em PPM — que é RGB cru com um cabeçalho de 3 linhas.
        #
        # Falha do OCR não muda o resultado: o código 3 continua sendo a
        # resposta certa quando não há como extrair texto.
        texto_ocr, como = _ocr_do_pdf(caminho)
        if texto_ocr.strip():
            return Texto(True, texto=texto_ocr, origem=como, codigo=0)
        return Texto(False, erro="o arquivo foi lido e não tem texto (o OCR não "
                                 "devolveu texto para as páginas)",
                     origem=origem, codigo=3)
    return Texto(False, erro=(saida.stderr or "").strip()[:300] or "extração falhou",
                 origem=origem, codigo=saida.returncode)


# ---------------------------------------------------------------------------
# 2. Chunks
# ---------------------------------------------------------------------------
def paginas_do_texto(texto: str) -> list[tuple[int, int, int]]:
    """Onde cada página começa e termina, no texto inteiro.

    Devolve `[(pagina, inicio, fim)]`, com `inicio`/`fim` em CARACTERES do
    texto. É a única estrutura de que a ingestão precisa, e ela não lê o
    SIGNIFICADO de nada: usa o `\\f` que o extrator emite entre páginas.

    ── POR QUE ISTO É O QUE FALTAVA ────────────────────────────────────────
    MEDIDO 2026-11-24: um visitante anexou um livro de 141 páginas e perguntou
    sobre o começo. O chunk que a busca devolveria dizia "chunk 412" — um
    identificador que só existe dentro do índice. O leitor humano, a ferramenta
    `Read` e a resposta precisam de "página 87", e nada no `meta` do chunk
    levava de um ao outro.

    Com o mapa, todo chunk sabe a página onde começa. É aritmética de
    deslocamento, não classificação de texto.

    ── O QUE NÃO TEM `\\f` ─────────────────────────────────────────────────
    Um `.txt`, um `.md`, um `.csv` não paginam: `paginas_do_texto` devolve uma
    página só (a 1). Isso é correto, não degradação — o documento tem uma
    página. Quem precisar de granularidade menor usa o `chunk`, que já existe.
    """
    paginas: list[tuple[int, int, int]] = []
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
    if texto[inicio:].strip():
        paginas.append((numero, inicio, len(texto)))
    return paginas


def pagina_do_offset(paginas: list[tuple[int, int, int]], offset: int) -> int:
    """Em que página cai este deslocamento. Busca binária; 0 se não houver."""
    if not paginas:
        return 0
    # `bisect` sobre os inícios: a página é a última cujo início <= offset.
    inicios = [p[1] for p in paginas]
    i = bisect.bisect_right(inicios, offset) - 1
    if i < 0:
        return paginas[0][0]
    return paginas[i][0]


def chunkear(texto: str, tam: int = TAMANHO_CHUNK, sobre: int = SOBREPOSICAO) -> list[str]:
    """Divide o texto em pedaços com sobreposição.

    A FRONTEIRA TENTA ACHAR UM SEPARADOR. Cortar no meio de uma palavra põe
    metade dela em dois chunks e nenhuma das metades mantém o sentido; cortar
    depois de um `\\n\\n`, `.`, ou espaço preserva a frase. A busca para trás é
    limitada: se não há separador nos últimos 20% do chunk, corta onde está —
    um texto sem pontuação nenhuma não pode virar um chunk de 1 caractere.
    """
    texto = (texto or "").strip()
    if not texto:
        return []
    if len(texto) <= tam:
        return [texto]
    if sobre >= tam:
        raise ValueError("sobreposição tem de ser menor que o tamanho do chunk")

    saida: list[str] = []
    i = 0
    limite_volta = max(1, tam // 5)
    while i < len(texto):
        fim = i + tam
        if fim < len(texto):
            for separador in ("\n\n", "\n", ". ", " "):
                corte = texto.rfind(separador, i + tam - limite_volta, fim)
                if corte > i:
                    fim = corte + len(separador)
                    break
        pedaco = texto[i:fim].strip()
        if pedaco:
            saida.append(pedaco)
        if fim >= len(texto):
            break
        i = max(i + 1, fim - sobre)
    return saida


# ---------------------------------------------------------------------------
# 3 e 4. Vetorizar e registrar
# ---------------------------------------------------------------------------
def _import_store():
    """Importa o `Store` do venv do men.

    O gateway roda no python do sistema, e o `winnex_claude_men` só existe no
    venv do men (`~/.venvs/winnex-men`). Por isso a ingestão é um PROCESSO com o
    interpretador certo, e não uma função importada pelo gateway — o mesmo
    motivo de o encoder do gateway ser um subprocesso.

    Se o import falhar aqui, o processo inteiro não tem como trabalhar, e o erro
    tem de dizer isso em vez de estourar num `except` genérico depois.
    """
    from winnex_claude_men.store import Doc, Store     # noqa: PLC0415
    return Doc, Store


#: O BINDING DO ENCODER DA STACK (sg_bpe), procurado em ordem.
#:
#: `sg_bpe` é o módulo Python do `sg-core`: ele expõe `hrr_encode`, o encoder
#: espectral do MOTOR — 256 dims, unit-norm, a mesma função que o ranking de
#: anexos usa. MEDIDO 2026-11-23, em lote de 64: **46 µs por chunk** contra os
#: **503 ms** do `SentenceTransformer` do `Store` (10.800×). Um livro de 140
#: páginas: 18 ms contra 193 s.
#:
#: A ordem é: a variável de ambiente (o operador decide), o build da árvore, e
#: o site-packages do venv. Nenhum caminho é inventado pela ingestão.
_SG_BPE_CAMINHOS = [
    os.getenv("WNNEX_SG_BPE_DIR", ""),
    str(Path(__file__).resolve().parent.parent / "sg-core" / "build"),
]


def _importar_hrr():
    """O `hrr_encode` da stack, ou None quando o binding não está disponível.

    DEVOLVER None É DELIBERADO. Sem o binding, a ingestão cai no encoder do
    `Store` (o `SentenceTransformer`), que funciona e é caro — um admin que
    sobe um documento num ambiente sem o módulo compilado recebe o índice, não
    um erro. O que ela NÃO faz é inventar uma terceira implementação da mesma
    conta em Python: seria a segunda verdade sobre "o vetor deste trecho".
    """
    import sys                                            # noqa: PLC0415
    for caminho in _SG_BPE_CAMINHOS:
        if not caminho:
            continue
        if caminho not in sys.path:
            sys.path.insert(0, caminho)
        try:
            import sg_bpe                                  # noqa: PLC0415
            if hasattr(sg_bpe, "hrr_encode"):
                return sg_bpe
        except ImportError:
            continue
    return None


class _EncoderDaStack:
    """O encoder da memória, pela matemática do motor.

    A INTERFACE É A DO `Store`, e nada mais: `encode_documents(textos)` devolve
    uma matriz `(N, 256)` float32 de linhas unit-norm, e `encode_query(texto)`
    devolve uma linha. O `Store` já aceita um embedder injetado
    (`merge_documents(..., embedder=...)`, `build(..., embedder=...)`); este
    objeto é o que se injeta, e ele chama `hrr_encode` — não uma cópia.

    O QUE ELE NÃO É: um modelo semântico. O HRR casa vocabulário e forma, não
    sentido; para "o que significa" o `Store` continua tendo o
    `SentenceTransformer` disponível. O que muda é que o caminho PADRÃO da
    ingestão passa a ser o encoder da stack, que é o que o pedido descreve.
    """

    #: O nome que vai no manifest e que identifica o encoder.
    #:
    #: NÃO leva barra: o `Store` passa este valor a `Embedder(model=...)` em
    #: qualquer caminho que abra sozinho o índice (`load`), e o
    #: `SentenceTransformer` trata nome com `/` como id do HuggingFace e tenta
    #: baixar. Medido 2026-11-23: sete testes da ingestão falharam com
    #: "sentence-transformers/winnex-hrr-256 is not a local folder".
    IDENTIDADE = "winnex-hrr-256"

    def __init__(self, sg_bpe):
        import numpy as np                                # noqa: PLC0415
        self._np = np
        self._hrr = sg_bpe.hrr_encode
        self.dim = int(sg_bpe.hrr_dims())
        self.model_id = self.IDENTIDADE
        self.device = "cpu"
        self.needs_instruction = False
        #: O `Store` grava isto no manifest; um índice construído aqui e outro
        #: construído com o SentenceTransformer têm dimensões diferentes e o
        #: manifest precisa dizer qual é qual.
        self.model = self.model_id

    def encode_documents(self, textos, batch_size=None):
        # UM LOTE POR CHAMADA, e não um texto por chamada: medido, o custo é
        # cruzar o binding (251 µs por chamada de 1, 46 µs por texto num lote
        # de 64). A ingestão sempre tem um lote — é o arquivo inteiro.
        if not textos:
            return self._np.zeros((0, self.dim), dtype=self._np.float32)
        return self._hrr(list(textos))

    def encode_query(self, texto):
        return self._hrr([texto])[0]


#: O ENCODER DA INGESTÃO É ESCOLHA DO OPERADOR, E O PADRÃO É O SEMÂNTICO.
#:
#: MEDIDO 2026-11-23, a mesma pergunta e os mesmos dois documentos (um
#: contrato e uma receita de bolo):
#:
#:   pergunta             QT = "multa por atraso"
#:                        contrato   receita   separação
#:   Qwen3-Embedding      0,5584     0,2370    0,3214
#:   hrr_encode (stack)   0,2091     0,2029    0,0062
#:
#: O HRR do motor casa VOCABULÁRIO e FORMA — é a matemática certa para o
#: ranking de anexos, a 46 µs por chunk contra 503 ms. Mas na memória uma
#: separação de 0,006 é ruído: "respondeu sem citar" e "o documento dos
#: outros" ficam indistinguíveis, e pior, indistinguíveis ACIMA do piso.
#:
#: Então o padrão continua o SEMÂNTICO — mas servido pelo `llama-server`, que
#: também é Qwen3-Embedding e também está em C++. Existem três caminhos, e os
#: nomes dizem qual código roda:
#:
#:   nativo     (padrão) `/v1/embeddings` do llama-server 30002 — C++, mesmo
#:              modelo, mesma separação. Não paga 17,3 s de torch por processo.
#:   semantico  `SentenceTransformer` no venv do men — o caminho de antes, para
#:              quando o nativo não estiver de pé.
#:   hrr        `hrr_encode` do motor — 46 µs por chunk, separação de ruído.
#:
#: MEDIDO 2026-11-23, custo fixo por processo de ingestão: import torch 1,1 s +
#: sentence_transformers 2,9 s + carga do modelo 13,3 s = **17,3 s**, pagos
#: pelo mesmo Qwen3-Embedding que o `llama-server` já tem carregado em 1,2 GB.
#: O produto não deve ter duas cópias do mesmo modelo em dois runtimes.
ENCODER = os.getenv("WNNEX_MEMORIA_ENCODER", "nativo").strip().lower()

#: O encoder nativo da árvore. O MESMO endpoint que o gateway usa em
#: `embed_vetores.py` (`WINNEX_EMBED_URL`) — uma implementação, não duas.
# ── O ENCODER MUDOU DE CASA (2026-11-27, §84) ──────────────────────────
#
# Era `http://127.0.0.1:30002` — o `llama-server` do `winnex-embed`. Esse
# serviço SINTOU-SE substituído: a rota `/v1/embeddings` do `sg-core` (:30001)
# devolve o MESMO vetor do mesmo modelo, com cosseno 0,99999988 medido.
#
# MEDIDO depois da troca, com o `winnex-embed` PARADO:
#   `_pedir_ao_servidor(['o prazo e de 45 dias'])` → (1, 1024) ✓
#
# O default acompanha o serviço que existe. Um default que aponta para um
# serviço desligado é a §6 desta árvore — oito dias de retry silencioso, 24,5%
# dos turnos na faixa de 10-20 s.
URL_EMBED = os.getenv("WINNEX_EMBED_URL", "http://10.100.0.1:30001").strip()


class _EncoderNativo:
    """O Qwen3-Embedding que o `sg-core` (C++) já serve em `/v1/embeddings`.

    A INTERFACE É A DO `Store`, e nada mais: `encode_documents(textos)` devolve
    `(N, 1024)` float32 de linhas unit-norm, `encode_query(texto)` uma linha.

    O QUE ELE SUBSTITUI: o `SentenceTransformer` do `winnex_claude_men`. Não é
    outra conta — é o MESMO modelo (`Qwen3-Embedding-0.6B`, medido em
    0,99987 de cosseno contra o torch para o mesmo texto), servido pelo
    `llama-server` que a árvore já mantém de pé para o gateway. O que muda é
    que a ingestão deixa de carregar o torch.

    MEDIDO 2026-11-23: import torch 1,1 s + sentence_transformers 2,9 s +
    carga 13,3 s = 17,3 s por processo, só para chegar ao mesmo vetor.
    """

    #: O que vai no manifest, e a CHAVE que escolhe este encoder ao abrir.
    #:
    #: ── O `Qwen/` NÃO É DECORAÇÃO (medido 2026-11-25) ────────────────────
    #:
    #: Era `"Qwen3-Embedding-0.6B"`, sem o prefixo. O manifest que o `Store`
    #: grava diz `"Qwen/Qwen3-Embedding-0.6B"` — o nome do modelo no
    #: HuggingFace, porque é ESSE que o `SentenceTransformer` recebe. As duas
    #: strings nunca casavam, `abrir_grupo` caía no ramo `else` e chamava
    #: `store.load()`, que constrói o `Embedder` do torch.
    #:
    #: O custo medido: 3.350 ms por PRIMEIRA consulta de cada grupo, e o
    #: `encoder_nativo` — que existe justamente para não pagar isso — nunca
    #: era usado. O `warmup()` de 90 ms do caminho nativo era trocado por
    #: 3.300 ms de `sentence_transformers`.
    #:
    #: É a classe do §32: duas camadas com nomes diferentes para a mesma
    #: coisa, e nenhuma falha quando divergem — só lentidão.
    IDENTIDADE = "Qwen/Qwen3-Embedding-0.6B"

    def __init__(self, url: str):
        import urllib.error                               # noqa: PLC0415
        import urllib.request                             # noqa: PLC0415
        import json as _json                              # noqa: PLC0415
        import numpy as np                                # noqa: PLC0415
        self._np = np
        self._url = url.rstrip("/") + "/v1/embeddings"
        self.model_id = self.IDENTIDADE
        self.model = self.model_id
        self.device = "cpu"
        self.needs_instruction = False
        self.dim = 0
        # A sonda mede a dimensão e prova que o serviço responde ANTES de a
        # ingestão começar: um endpoint mudo tem de falhar na primeira linha,
        # não no meio do arquivo 300.
        v = self._pedir(["winnex encoder probe"])
        if not v:
            raise RuntimeError(f"{self._url} nao respondeu")
        self.dim = len(v[0])

    def _pedir(self, textos):
        import json as _json                              # noqa: PLC0415
        import urllib.request                             # noqa: PLC0415
        corpo = _json.dumps({"input": list(textos), "model": "e"}).encode()
        pedido = urllib.request.Request(
            self._url, data=corpo,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(pedido, timeout=300) as resposta:
            dados = _json.loads(resposta.read().decode("utf-8"))
        # A ORDEM É A DA REQUISIÇÃO, e o índice vem explícito: o servidor não
        # promete ordem, e um vetor trocado ligaria o trecho A ao documento B.
        itens = sorted(dados["data"], key=lambda d: d.get("index", 0))
        return [d["embedding"] for d in itens]

    def encode_documents(self, textos, batch_size=None):
        if not textos:
            return self._np.zeros((0, self.dim), dtype=self._np.float32)
        # LOTE DE 32: acima disso a requisição fica grande sem ganho — o
        # servidor já processa a lista internamente.
        lote = 32
        linhas = []
        for i in range(0, len(textos), lote):
            linhas.extend(self._pedir(textos[i:i + lote]))
        v = self._np.asarray(linhas, dtype=self._np.float32)
        # O CONTRATO DO STORE EXIGE LINHAS UNIT-NORM: o cosseno vira produto
        # interno e a cota de Cauchy-Schwarz assume norma 1.
        normas = self._np.linalg.norm(v, axis=1, keepdims=True)
        normas[normas == 0] = 1.0
        return v / normas

    def encode_query(self, texto):
        return self.encode_documents([texto])[0]


def _encoder_nativo():
    """O encoder servido pelo `sg-core`, quando ele responde.

    UM ENCODER QUE CAI PARA OUTRO É UMA MEDIÇÃO FALSA (2026-11-30)

    Esta função devolvia `None` em QUALQUER exceção, e o chamador então caía no
    `Store.load()`, que constrói o `SentenceTransformer` do torch. O comentário
    anterior chamava isso de "funciona e é caro".

    Não é caro: é OUTRO ENCODER. Um índice gravado por ele tem vetores de outra
    conta, e a consulta passa a comparar coisas diferentes — com o
    `manifest["model"]` dizendo `Qwen/Qwen3-Embedding-0.6B` de qualquer forma.
    O resultado é uma busca que responde, com números, e está errada.

    Um dataset medido em cima disso não mede o produto: mede qual encoder o
    ambiente escolheu. Por isso a falha agora LEVANTA, com o endereço no texto.
    Quem quiser o outro encoder pede `WNNEX_MEMORIA_ENCODER=hrr`, que é
    declarado e fica no manifest.

    É a mesma regra do `embedder_nativo.py` (TREE §55.5): "se o servidor não
    responde, isto levanta. Não há caminho alternativo".
    """
    if ENCODER != "nativo":
        return None
    try:
        return _EncoderNativo(URL_EMBED)
    except Exception as exc:                              # noqa: BLE001
        raise RuntimeError(
            "o encoder '" + _EncoderNativo.IDENTIDADE + "' nao respondeu em "
            + URL_EMBED + ": " + str(exc)[:200] +
            ". Nao ha fallback: um indice gravado por outro encoder teria "
            "vetores de outra conta. Suba o servico "
            "(systemctl --user start winnex-sg-core) ou peca o encoder da "
            "stack com WNNEX_MEMORIA_ENCODER=hrr.") from exc


def _encoder_da_stack():
    """O encoder da stack, só quando o operador o pediu E o binding existe.

    `WNNEX_MEMORIA_ENCODER=hrr` liga. Pedido explícito e não atendido LEVANTA:
    cair no encoder do Store gravaria um índice de 1024 dims num grupo que o
    operador pediu de 256, com o manifest dizendo 256.
    """
    if ENCODER != "hrr":
        return None
    sg_bpe = _importar_hrr()
    if sg_bpe is None:
        raise RuntimeError(
            "WNNEX_MEMORIA_ENCODER=hrr foi pedido e o binding `sg_bpe` nao "
            "esta disponivel; sem fallback para outro encoder")
    try:
        return _EncoderDaStack(sg_bpe)
    except Exception as exc:                              # noqa: BLE001
        raise RuntimeError(
            "o encoder da stack (hrr) foi pedido e falhou: "
            + str(exc)[:200] + ". Sem fallback para outro encoder.") from exc


def abrir_grupo(grupo: str):
    """Abre o índice de um grupo, com o encoder da stack quando ele o construiu.

    POR QUE ESTA FUNÇÃO EXISTE: `Store.load()` reconstrói o embedder a partir
    do `manifest["model"]` e passa esse nome ao `SentenceTransformer`. Para um
    índice de 256 dims construído pelo HRR, esse caminho tenta BAIXAR um modelo
    chamado `winnex-hrr-256` do HuggingFace — medido 2026-11-23, sete testes da
    ingestão falharam assim, e qualquer leitor do grupo (a consulta da memória,
    o painel, o `--escada`) bateria no mesmo erro.

    A correção é injetar o MESMO encoder que escreveu os vetores, antes de o
    `load` adivinhar. O `Store` já aceita `embedder`; o que faltava era uma
    porta única que o encontrasse.
    """
    _, Store = _import_store()
    destino = registro.dir_do_grupo(grupo)
    store = Store(index_dir=destino)
    import json                                           # noqa: PLC0415
    try:
        modelo = json.loads((destino / "manifest.json").read_text()).get("model", "")
    except (OSError, ValueError):
        modelo = ""
    if modelo == _EncoderDaStack.IDENTIDADE:
        encoder = _encoder_da_stack()
    elif modelo == _EncoderNativo.IDENTIDADE:
        encoder = _encoder_nativo()
    else:
        encoder = None
    if encoder is not None:
        # ── O `load` NÃO PODE CRIAR O `Embedder` ─────────────────────────
        #
        # `Store.load()` faz `self.embedder = Embedder(model=manifest["model"])`
        # SEMPRE — e o `Embedder` é `SentenceTransformer`, que para o nome
        # "winnex-hrr-256" tenta BAIXAR um modelo do HuggingFace. Injetar em
        # `store.embedder` antes não adianta: o `load` o substitui.
        #
        # A saída é carregar tudo o que o `load` carrega, MENOS o embedder, e
        # pôr no lugar o codificador que o manifest nomeia. São os mesmos
        # passos do `Store.load` (store.py:301-323).
        store.manifest = json.loads((destino / "manifest.json").read_text())
        vecs = store._vectors_loaded()                    # noqa: SLF001
        store.docs = store._read_docs()                   # noqa: SLF001
        store.engine = store._make_engine(vecs)           # noqa: SLF001
        store.embedder = encoder
        if encoder.dim != vecs.shape[1]:
            raise RuntimeError(
                f"encoder {encoder.model_id} tem dim {encoder.dim} e o "
                f"índice {vecs.shape[1]} — o grupo precisa ser reconstruído")
        store.warmup()
        return store
    if modelo in (_EncoderDaStack.IDENTIDADE, _EncoderNativo.IDENTIDADE):
        raise RuntimeError(
            f"o índice deste grupo foi construído com '{modelo}' e esse "
            "codificador não está disponível agora; sem ele os vetores da "
            "consulta seriam de outra conta")
    return store.load() if (destino / "manifest.json").is_file() else store


def _esquecer_cache(grupo: str) -> None:
    """Descarta o índice em memória deste grupo, para a próxima leitura reler.

    O CACHE MORA EM `consulta._CACHE`, E NÃO AQUI. Trazê-lo para cá criaria
    uma segunda cópia da mesma estrutura — a classe de defeito que o §23
    proíbe. O import é tardio porque `consulta` importa `ingestao`; importá-lo
    no topo fecharia o ciclo.
    """
    try:
        import consulta                                   # noqa: PLC0415
        consulta._CACHE.pop(grupo, None)                  # noqa: SLF001
    except Exception:                                     # noqa: BLE001
        # Sem `consulta` carregado não há cache a esquecer.
        pass


def compactar(grupo: str, *, verbose: bool = False) -> dict:
    """Reconstrói o índice de um grupo SEM os documentos removidos.

    ── O QUE ESTE PASSO EXISTE PARA RESOLVER ────────────────────────────────
    `registro.remover` e `registro.zerar` mudam o ESCOPO — nenhum turno
    seguinte entrega o documento. Mas o vetor continua no `.enc`, porque o
    `Store` não tem `remove`. Medido 2026-11-25: um livro de 384 chunks
    removido do registro seguia ocupando 1,1 MB no índice, e não havia nenhuma
    rota que o tirasse de lá. "Removi" e "o espaço voltou" eram coisas
    diferentes, e a tela prometia a primeira.

    ── COMO, SEM INVENTAR INDEXAÇÃO ─────────────────────────────────────────
    Os vetores e os docs que ficam são LIDOS do índice atual e reescritos por
    `build_from_vectors` — não há re-encodificação, então o resultado é
    bit-a-bit o mesmo vetor para os documentos que sobrevivem. Reconstruir por
    re-encode seria pagar o encoder de novo e arriscar um vetor ligeiramente
    diferente para o mesmo texto, que é a pior forma de "limpar".

    ── A GUARDA QUE IMPEDE O GRUPO VAZIO ────────────────────────────────────
    Se todos os documentos foram removidos, o índice fica vazio — e um grupo
    sem índice não abre (`abrir_grupo` devolve um `Store` sem embedder, medido
    hoje no grupo `teste-nativo`, que ficou órfão de uma ingestão morta).
    Nesse caso o diretório é REMOVIDO inteiro, e é isso que se reporta. Um
    grupo vazio é um grupo que não existe, não um índice de zero linhas.
    """
    import shutil

    destino = registro.dir_do_grupo(grupo)
    if not (destino / "manifest.json").is_file():
        return {"ok": True, "grupo": grupo, "antes": 0, "depois": 0,
                "bytes_liberados": 0,
                "nota": "o grupo não tem índice — nada a compactar"}

    vivos = {d.doc for d in registro.documentos(grupo).values()
             if d.estado != "removido"}
    antes_bytes = sum(f.stat().st_size for f in destino.glob("*") if f.is_file())

    if not vivos:
        # GRUPO INTEIRO VAZIO: o diretório sai, e o espaço volta de uma vez.
        shutil.rmtree(destino, ignore_errors=True)
        _esquecer_cache(grupo)
        return {"ok": True, "grupo": grupo, "antes": -1, "depois": 0,
                "bytes_liberados": antes_bytes,
                "nota": "nenhum documento vivo: o índice foi removido"}

    _, Store = _import_store()
    store = abrir_grupo(grupo)
    vecs = store._vectors_loaded()                        # noqa: SLF001
    docs = store._read_docs()                             # noqa: SLF001
    # O ID DO `Doc` É `mem:<hash>:<chunk>`, e o registro fala de `mem:<hash>`.
    # O que decide se o chunk sobrevive é a METAÇÃO (`meta["doc"]`), não o
    # prefixo do id: comparar por prefixo casaria `mem:abc:1` com `mem:abc`
    # por acidente hoje e por engano quando os ids mudarem.
    manter = [i for i, d in enumerate(docs)
              if (getattr(d, "meta", None) or {}).get("doc") in vivos]
    if len(manter) == len(docs):
        return {"ok": True, "grupo": grupo, "antes": len(docs),
                "depois": len(docs), "bytes_liberados": 0,
                "nota": "nada a compactar: nenhum documento removido"}

    novos_vecs = vecs[manter]
    novos_docs = [docs[i] for i in manter]
    # A ORDEM É `(docs, vecs)` — E ERRAR É SILENCIOSO.
    #
    # `build_from_vectors(docs, vecs)` confere `len(docs) != len(vecs)`, e com
    # os dois argumentos trocados o numpy aceita a comparação e o erro que
    # aparece é `The truth value of an array ... is ambiguous`, três quadros
    # abaixo, sem dizer qual argumento está errado. Medido nesta sessão.
    #
    # ── `force=True` PORQUE ENCOLHER É A TAREFA AQUI (§196) ────────────
    #
    # MEDIDO 2026-12-02: o `Store` ganhou uma guarda que recusa reescrever o
    # índice por um corpus MENOR — ela existe para o acidente que apagou um
    # índice de 5.641 documentos (§ o comentário dela). Aqui o corpus menor é
    # o RESULTADO PEDIDO: `compactar` remove o que já foi removido e devolve o
    # espaço. Sem `force`, a guarda derrubava toda compactação — e o teste que
    # a cobra (`test_compactar_preserva_o_vetor_de_quem_fica`) era o único a
    # notar.
    #
    # A guarda continua valendo onde importa: em `build`, em `add` e em
    # qualquer chamada que não seja esta, que já passou por `remover` e sabe
    # exatamente quantos documentos devem sobrar.
    store.build_from_vectors(novos_docs, novos_vecs, force=True)
    depois_bytes = sum(f.stat().st_size for f in destino.glob("*") if f.is_file())
    _esquecer_cache(grupo)                                # a próxima abre o novo
    return {"ok": True, "grupo": grupo, "antes": len(docs), "depois": len(manter),
            "bytes_liberados": max(0, antes_bytes - depois_bytes)}


def vetorizar(grupo: str, docs_chunks: list[tuple[str, str, dict]],
              *, verbose: bool = False) -> dict:
    """Acrescenta os chunks ao índice do grupo. Devolve o manifest.

    `docs_chunks` é `[(id, texto, meta)]`. Cada um vira um `Doc` do Store.

    O ÍNDICE NASCE VAZIO E CRESCE. Se o grupo ainda não tem diretório, `load()`
    falha e o primeiro lote o cria — um grupo novo é o caso comum, não a
    exceção. Um `build` no vazio é o que `merge_documents` não sabe fazer, então
    a primeira vez passa por `build`.
    """
    Doc, Store = _import_store()
    docs = [Doc(id=id_, text=texto, source="admin:upload", meta=meta)
            for id_, texto, meta in docs_chunks]
    if not docs:
        raise ValueError("nenhum chunk para vetorizar")

    destino = registro.dir_do_grupo(grupo)
    destino.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(destino, 0o700)
    except OSError:
        pass

    # O ENCODER DA STACK, INJETADO — e o `Store` continua sendo o índice.
    #
    # `hrr_encode` do motor: 46 µs por chunk em lote, contra 503 ms do
    # `SentenceTransformer`. O `Store` já aceita `embedder=` nas duas portas
    # (`merge_documents` e `build`), então não há caminho novo de índice: só
    # uma troca do codificador.
    #
    # `None` mantém o encoder do próprio Store. A ingestão nunca falha por
    # causa do codificador: o pior caso é o caminho de antes, mais lento.
    #
    # A ORDEM É A DO PEDIDO: `nativo` (o Qwen3-Embedding em C++ que a árvore já
    # serve) primeiro; `hrr` só quando pedido; `semantico` (torch) é o plano B.
    encoder = _encoder_nativo()
    if encoder is None:
        encoder = _encoder_da_stack()
    manifest_anterior = None
    if (destino / "manifest.json").is_file():
        import json                                       # noqa: PLC0415
        try:
            manifest_anterior = json.loads((destino / "manifest.json").read_text())
        except (OSError, ValueError):
            manifest_anterior = None
    # O ÍNDICE É HOMOGÊNEO: misturar vetores de 256 dims com 1024 de um índice
    # anterior corromperia a busca.
    #
    # MEDIDO 2026-11-23: um grupo que já foi vetorizado pelo
    # `SentenceTransformer` tem `model: "Qwen/Qwen3-Embedding-0.6B"` no
    # manifest. Injetar o HRR nesse índice daria `np.vstack` de (N,1024) com
    # (M,256) — erro, ou pior, um índice de dimensões misturadas. Quando o
    # modelo do manifest não é o do encoder atual, o grupo é RECONSTRUÍDO com
    # o diário, que é a fonte de verdade (`registro.documentos`).
    modelo_atual = (encoder.model_id if encoder is not None
                    else (manifest_anterior or {}).get("model", ""))
    modelo_anterior = (manifest_anterior or {}).get("model")
    reconstruir = bool(manifest_anterior) and modelo_anterior != modelo_atual
    if reconstruir and model_anterior is not None:
        raise ValueError(
            f"o índice do grupo foi construído com '{modelo_anterior}' e o "
            f"encoder deste processo é '{modelo_atual}': reconstrua o grupo "
            f"antes de acrescentar (dim {manifest_anterior.get('dim')} != "
            f"{(encoder.dim if encoder is not None else '?')})")

    store = Store(index_dir=destino)
    if (destino / "manifest.json").is_file():
        store.load()
        manifest = store.merge_documents(docs, embedder=encoder, verbose=verbose)
    else:
        manifest = store.build(docs, embedder=encoder, verbose=verbose)
    return manifest


def ingerir(*, caminho: Path, grupo: str, de: str, para: list[str],
            doc: str | None = None, verbose: bool = False) -> dict:
    """O fluxo inteiro para UM arquivo. Devolve o estado final.

    CADA PASSO REGISTRA O QUE ACONTECEU. Um arquivo cuja extração falha tem
    `falhou:sem texto` no diário ANTES de qualquer trabalho de embedding — o
    admin não espera o encoder para saber que o PDF é uma imagem sem OCR.
    """
    caminho = Path(caminho)
    if not caminho.is_file():
        registro.anexar(doc=doc or "mem:desconhecido", grupo=grupo, de=de, para=para,
                        estado=f"falhou:arquivo ausente: {caminho}", nome=caminho.name)
        return {"ok": False, "motivo": "arquivo ausente"}

    digest = registro.sha256_de(caminho)
    id_ = doc or ("mem:" + digest[:16])

    # Reenviar o mesmo conteúdo não reingere: a identidade é o sha256, e o
    # registro guarda a história de cada tentativa sob o mesmo id.
    atual = registro.documentos(grupo).get(id_)
    if atual is not None and atual.vetorizado:
        return {"ok": True, "doc": id_, "motivo": "já vetorizado", "manifest": None}

    registro.anexar(doc=id_, grupo=grupo, de=de, para=para, estado="vetorizando",
                    nome=caminho.name, arquivo=str(caminho), sha256=digest,
                    bytes_=caminho.stat().st_size)

    texto = extrair(caminho)
    if not texto.ok:
        registro.anexar(doc=id_, grupo=grupo, de=de, para=para,
                        estado=f"falhou:{texto.erro}", nome=caminho.name)
        return {"ok": False, "doc": id_, "motivo": texto.erro}

    pedacos = chunkear(texto.texto)
    if not pedacos:
        registro.anexar(doc=id_, grupo=grupo, de=de, para=para,
                        estado="falhou:texto vazio depois de dividir", nome=caminho.name)
        return {"ok": False, "doc": id_, "motivo": "texto vazio"}

    # ── O MAPA DE POSIÇÃO ANTES DE FATIAR ────────────────────────────────
    #
    # `chunkear` devolve só os pedaços; o deslocamento de cada um no texto
    # original é o que permite perguntar "em que página isto está?". A busca é
    # feita enquanto se fatia, porque depois o pedaço não sabe de onde veio.
    paginas = paginas_do_texto(texto.texto)

    def _com_paginas(pedacos: list[str]) -> list[tuple[str, int]]:
        """Cada pedaço com a página onde ele começa.

        O deslocamento é achado com `str.find` a partir da posição do pedaço
        anterior: `chunkear` produz pedaços que são SUBSTRINGS do texto, então
        a busca é exata e o custo total é linear (o cursor nunca volta).
        """
        saida: list[tuple[str, int]] = []
        cursor = 0
        for pedaco in pedacos:
            pos = texto.texto.find(pedaco, cursor)
            if pos < 0:
                # Não deveria acontecer; se acontecer, é melhor ter a página 0
                # — que o chamador lê como "desconhecida" — do que uma página
                # errada citada com confiança.
                pos = cursor
            saida.append((pedaco, pagina_do_offset(paginas, pos)))
            cursor = pos + max(1, len(pedaco) - SOBREPOSICAO)
        return saida

    docs_chunks = [
        (f"{id_}:{n}", pedaco,
         {"doc": id_, "nome": caminho.name, "chunk": n, "total": len(pedacos),
          "extracao": texto.origem, "grupo": registro.normalizar_grupo(grupo),
          # A PÁGINA DO CHUNK. É o que transforma o resultado de uma busca em
          # algo que o leitor pode citar e o `Read` pode abrir.
          "pagina": pagina,
          "total_paginas": len(paginas)})
        for n, (pedaco, pagina) in enumerate(_com_paginas(pedacos))
    ]
    try:
        manifest = vetorizar(grupo, docs_chunks, verbose=verbose)
    except Exception as exc:                                        # noqa: BLE001
        # O QUE IMPORTA NÃO É O TIPO DA EXCEÇÃO, É QUE ELA NÃO DESAPAREÇA.
        # Uma ingestão que falha em silêncio deixa o painel em "vetorizando"
        # para sempre, e o admin não sabe se espera ou reenvia.
        motivo = f"{type(exc).__name__}: {str(exc)[:200]}"
        registro.anexar(doc=id_, grupo=grupo, de=de, para=para,
                        estado=f"falhou:{motivo}", nome=caminho.name)
        return {"ok": False, "doc": id_, "motivo": motivo}

    registro.anexar(doc=id_, grupo=grupo, de=de, para=para, estado="vetorizado",
                    nome=caminho.name,
                    extra={"chunks": len(pedacos), "extracao": texto.origem,
                           "no_indice": manifest.get("count")},
                    )
    return {"ok": True, "doc": id_, "chunks": len(pedacos),
            "extracao": texto.origem, "manifest": manifest}


if __name__ == "__main__":                                       # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(prog="ingestao", description="vetoriza para a memória")
    ap.add_argument("caminho", help="o arquivo a ingerir")
    ap.add_argument("--grupo", required=True)
    ap.add_argument("--de", required=True, help="quem está subindo")
    ap.add_argument("--para", action="append", default=[],
                    help="um e-mail por flag; combina com --para-json")
    ap.add_argument("--para-json", default="", help="lista JSON de e-mails")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    destinatarios = list(args.para)
    if args.para_json:
        destinatarios += list(json.loads(args.para_json))
    resultado = ingerir(caminho=Path(args.caminho), grupo=args.grupo,
                        de=args.de, para=destinatarios, verbose=args.verbose)
    print(json.dumps(resultado, ensure_ascii=False, indent=2, default=str))
    raise SystemExit(0 if resultado.get("ok") else 1)
