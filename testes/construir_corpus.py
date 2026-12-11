#!/usr/bin/env python3
"""construir_corpus.py — um `.wnxd` a partir da Wikipédia, com o encoder real.

POR QUE ESTE ARQUIVO EXISTE
---------------------------
O corpus do demo (`core/corpus.wnxc`) são 11 artigos sobre rios de Goiás, e o
teste de conformidade perguntava do Araguaia sabendo que a resposta vinha de
um único artigo: mede o transporte, não a base. O usuário apontou isso —
*"esse teste de rios só faz sentido se for com o wiki injetado para que ele
realmente possa usar um dataset"*.

Este script faz a outra metade: pega o dataset da Wikipédia que já está nesta
máquina (`~/.winnex-men-nano/_download/0000.parquet`, 185.375 artigos), corta
em trechos, encoda com o MESMO encoder da produção (`sg-core`
`/v1/embeddings`, Qwen3-Embedding-0.6B, 1024 dimensões) e grava o formato
`WNXD` que o motor lê.

NÃO HÁ MOCK EM NENHUM PONTO
---------------------------
- o dataset é o parquet da Wikipédia em português, lido de verdade;
- o encoder é o `sg-core` da produção, por HTTP;
- o formato é o `WNXD` (v3), escrito campo a campo na ordem do LEITOR C
  (`core/src/anexos_cli.cpp`), que é quem decide se o arquivo presta.

A ORDEM DO CABEÇALHO JÁ ERROU DUAS VEZES NESTA ÁRVORE
-----------------------------------------------------
`n_paginas` vem ANTES de `n_shas`, e o vetor de páginas vem DEPOIS de `dono`.
Escrita fora de ordem, o leitor lê o tamanho do primeiro sha como `n_shas` (64)
e consome o arquivo — o sintoma é `textos=0`, o motor com os vetores e sem os
trechos.

USO
---
    python3 testes/construir_corpus.py --assunto rios --saida /tmp/wiki-rios.wnxd
    python3 testes/construir_corpus.py --assunto rios --limite 200 --saida x.wnxd

    --assunto   filtra artigos por palavra no título (padrão: todos)
    --limite    quantos artigos usar (padrão: 120)
    --encoder   URL do /v1/embeddings (padrão: WINNEX_EMBED_URL ou :30001)

BSL 1.1 | Winnex Brasil Solucoes Empresariais LTDA-ME
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
PARQUET = Path(os.path.expanduser(
    "~/.winnex-men-nano/_download/0000.parquet"))
ENCODER = os.environ.get("WINNEX_EMBED_URL", "http://10.100.0.1:30001")

MAGIC = 0x574E5844  # "WNXD" — v3, com shas e páginas
DIM = 1024

#: O prefixo de instrução do Qwen3-Embedding, do lado da CONSULTA só.
#:
#: MEDIDO 2026-12-11: sem ele, o cosseno entre uma consulta recém-encodada e o
#: vetor gravado no corpus cai de 0,91 para 0,81 — e a diferença é a mesma que
#: separa "o artigo certo no topo" de "o artigo certo em quinto". O encoder é
#: assimétrico por desenho, e ignorar isso é metade do motivo de o Madhava
#: pontuar errado.
INSTRUCAO = "Instruct: Given a query, retrieve passages that answer it.\nQuery: "

#: Mesmos números do `men-nano` (`sources.py`), para o corpus novo e o antigo
#: serem comparáveis: 900 caracteres com 120 de sobreposição.
CHUNK = 900
SOBREPOSICAO = 120

#: As formas pelas quais um artigo se define como sendo um rio.
#:
#: Estreito de propósito. "é uma das 27 unidades federativas" (Rio Grande do
#: Norte), "é uma freguesia portuguesa" (Rio de Moinhos) e "é uma universidade"
#: (UFRJ) contêm a palavra "Rio" no título e não são rios. A abertura diz o que
#: o artigo é, e é ela que decide.
_DEFINICOES_DE_RIO = (
    "é um rio",
    "é o rio",
    "é uma das principais",
    "curso de água",
    "curso de agua",
    "curso d'água",
    "curso d’água",
    "curso d'agua",
    "é um afluente",
    "é o afluente",
)


def cortar(texto: str) -> list[str]:
    if len(texto) <= CHUNK:
        return [texto]
    partes, inicio = [], 0
    while inicio < len(texto):
        partes.append(texto[inicio:inicio + CHUNK])
        inicio += CHUNK - SOBREPOSICAO
    return partes


def primeira_frase(texto: str, teto: int = 240) -> str:
    """A definição do artigo costuma estar na primeira frase.

    Sem ela no começo de cada trecho, a busca não acha "a capital é Paris": o
    `men-nano` mediu isso no artigo da França, com 2 de 122 trechos contendo o
    par "capital"+"Paris".
    """
    m = re.search(r"(.{20,%d}?[.!?])\s" % teto, texto, re.DOTALL)
    return (m.group(1) if m else texto[:teto]).strip()


def artigos(parquet: Path, assunto: str | None, limite: int,
            exigir_trecho: str | None = None) -> list[tuple[str, str]]:
    """Artigos cujo TÍTULO começa com o assunto, ou o contém como palavra.

    ── O FILTRO INGÊNUO, E O QUE ELE TROUXE (medido 2026-12-11) ─────────────
    A primeira versão era `assunto in titulo.lower()`. Rodado com
    `--assunto rio`, trouxe 40 artigos e **nenhum rio brasileiro**:

        Mário Soares · Calendário islâmico · Utilitário
        Bulbo olfactório · Memória de acesso aleatório · Rio Grande do Norte

    `mário`, `calendário` e `utilitário` contêm "rio". `Rio Grande do Norte` e
    `Rio de Janeiro (estado)` contêm a palavra e não são rios. O filtro por
    substring acha a string, não o assunto — e a base gerada parecia cobrir
    rios sem cobrir nenhum.

    Duas condições, e a segunda é a que faz a base servir para alguma coisa:

      `titulo` começa com "Rio " ou contém " rio " (a palavra, não o sufixo);
      o TEXTO contém o `exigir_trecho` (padrão: "rio"), que descarta
      município, estado e planeta que só têm "Rio" no nome.
    """
    import pyarrow.parquet as pq

    if not parquet.is_file():
        sys.exit(f"parquet ausente: {parquet}")

    pf = pq.ParquetFile(parquet)
    alvo = (assunto or "").lower()
    exigir = (exigir_trecho or "").lower()

    def titulo_serve(titulo: str) -> bool:
        if not alvo:
            return True
        t = titulo.lower()
        # A PALAVRA no início ("Rio Araguaia") ou no meio ("São Miguel do Rio
        # Torto"), nunca o sufixo de outra palavra.
        return t.startswith(alvo + " ") or (" " + alvo + " ") in (" " + t + " ")

    def texto_serve(texto: str) -> bool:
        """O ARTIGO é sobre a coisa, e a primeira frase é quem diz.

        ── O TÍTULO NÃO BASTA, E ISSO FOI MEDIDO TRÊS VEZES ────────────────
        1ª tentativa, `assunto in titulo`: trouxe Mário, Calendário e
        Utilitário (o sufixo "-rio") e nenhum rio.
        2ª, exigindo "rio" no texto: trouxe `Rio Grande do Norte` ("unidades
        federativas"), `Rio de Janeiro (estado)`, museus, universidades e 12
        freguesias portuguesas — todas contêm a palavra, nenhuma é um rio.
        3ª, exigindo "rio" na PRIMEIRA FRASE: `Rio Grande do Norte` continuou
        passando, porque a primeira frase é *"Rio Grande do Norte é uma das 27
        unidades federativas"* — a palavra "Rio" ali é o nome próprio, não o
        assunto.

        O critério que separa é a frase DEFINIR o artigo como rio, na forma do
        SUJEITO — o artigo começa dizendo "O rio X é…" ou "O X é um rio…".
        Medido nas primeiras frases:

            'O rio Mondego é o quinto maior rio português...'   <- rio
            'O rio Tejo é o rio mais extenso da Península...'   <- rio
            'O rio Amazonas, localizado na América do Sul...'   <- rio
            'Rio Grande do Norte é uma das 27 unidades...'      <- não
            'Rio de Moinhos é uma freguesia portuguesa...'      <- não
            'A Universidade Federal do Rio de Janeiro...'       <- não

        ── A 4ª TENTATIVA, E POR QUE " rio " NÃO BASTA ────────────────────
        Exigir a substring " rio " na abertura ainda deixava passar `UFRJ`,
        `Rio Grande do Sul`, `Rio de Moinhos`, `Santa Eugénia de Rio Covo` e
        a `Bandeira do Rio Grande do Norte`: em todos, "Rio" é parte de um
        NOME PRÓPRIO que aparece na frase, não o que o artigo define.

        A regex exige o sujeito: a frase abre com `(O|A|Os|As)? (rio|Rio) X`
        ou afirma `é (um|o) rio` / `é um curso de água` / `é um afluente`.
        """
        if not exigir:
            return True
        abertura = primeira_frase(texto, 320)
        if re.match(r"^(O|A|Os|As)\s+rio\s+\S", abertura):
            return True
        minuscula = abertura.lower()
        return any(m in minuscula for m in _DEFINICOES_DE_RIO)

    saida: list[tuple[str, str]] = []
    lidos = 0
    for rg in range(pf.metadata.num_row_groups):
        tabela = pf.read_row_group(rg, columns=["id", "title", "text"])
        for linha in tabela.to_pylist():
            lidos += 1
            titulo = (linha["title"] or "").strip()
            texto = (linha["text"] or "").strip()
            if len(texto) < 400:
                continue
            if not titulo_serve(titulo):
                continue
            if not texto_serve(texto):
                continue
            saida.append((titulo, texto))
            if len(saida) >= limite:
                return saida
    print(f"  ({lidos} artigos lidos no parquet)", file=sys.stderr)
    return saida


def encodar(textos: list[str], url: str, lote: int = 16) -> np.ndarray:
    """Encoda em lotes, pelo `/v1/embeddings` da produção.

    Lotes de 16: medido 1,9 trechos/s no `sg-core` a 32 por pedido, e um lote
    grande demais segura o turno de quem estiver usando o motor. 16 mantém o
    pedido curto e a vazão igual.
    """
    vetores = []
    for i in range(0, len(textos), lote):
        pedaco = textos[i:i + lote]
        corpo = json.dumps({"input": pedaco, "model": "embedding"}).encode()
        pedido = urllib.request.Request(
            url.rstrip("/") + "/v1/embeddings", data=corpo,
            headers={"content-type": "application/json"})
        with urllib.request.urlopen(pedido, timeout=1800) as resposta:
            dados = json.load(resposta)
        if len(dados.get("data", [])) != len(pedaco):
            sys.exit(f"encoder devolveu {len(dados.get('data', []))} vetores "
                     f"para {len(pedaco)} textos")
        vetores.extend(item["embedding"] for item in dados["data"])
        print(f"\r  encodados {min(i + lote, len(textos))}/{len(textos)}",
              end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    m = np.asarray(vetores, dtype=np.float32)
    # O contrato diz unitário, e o motor NÃO renormaliza. Normalizar aqui é o
    # que faz o cosseno do Madhava ser cosseno.
    normas = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.maximum(normas, 1e-30)).astype(np.float32)


def ler_pergunta(caminho: Path) -> str:
    return caminho.read_text(encoding="utf-8").strip()


def escrever(saida: Path, shas: list[str], consulta: np.ndarray,
             matriz: np.ndarray, dono: list[int], paginas: list[int],
             textos: list[str]) -> None:
    with open(saida, "wb") as f:
        f.write(struct.pack("<7I", MAGIC, DIM, int(consulta.size),
                            len(textos), len(shas), len(paginas), len(shas)))
        for sha in shas:
            b = sha.encode("utf-8")
            f.write(struct.pack("<I", len(b)))
            f.write(b)
        f.write(consulta.astype(np.float32).tobytes())
        f.write(matriz.astype(np.float32).tobytes())
        f.write(np.asarray(dono, dtype=np.uint32).tobytes())
        f.write(np.asarray(paginas, dtype=np.uint32).tobytes())
        for texto in textos:
            b = texto.encode("utf-8")
            f.write(struct.pack("<I", len(b)))
            f.write(b)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assunto", default=None)
    ap.add_argument("--exigir-trecho", default=None,
                    help="palavra que o TEXTO tem de conter (descarta "
                         "'Rio Grande do Norte' e 'Rio de Janeiro' quando "
                         "o assunto é 'rio')")
    ap.add_argument("--limite", type=int, default=120)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--pergunta", default=None,
                    help="arquivo com a pergunta; padrão: a do demo")
    ap.add_argument("--parquet", default=str(PARQUET))
    ap.add_argument("--encoder", default=ENCODER)
    args = ap.parse_args()

    pergunta = (ler_pergunta(Path(args.pergunta)) if args.pergunta
                else "Em uma frase, o que e o rio Araguaia?")

    print(f"dataset : {args.parquet}", file=sys.stderr)
    print(f"assunto : {args.assunto or '(todos)'}  limite={args.limite}",
          file=sys.stderr)
    print(f"encoder : {args.encoder}", file=sys.stderr)

    t0 = time.time()
    escolhidos = artigos(Path(args.parquet), args.assunto, args.limite,
                         args.exigir_trecho)
    if not escolhidos:
        sys.exit("nenhum artigo bateu o filtro")
    print(f"artigos : {len(escolhidos)}", file=sys.stderr)

    shas, textos, dono, paginas = [], [], [], []
    for indice, (titulo, texto) in enumerate(escolhidos):
        # ── O CABEÇALHO NÃO PODE IR EM TODOS OS TRECHOS (medido 2026-12-11) ─
        #
        # O `men-nano` põe `titulo + primeira_frase` no INÍCIO DE CADA TRECHO,
        # e a razão dele é boa: sem ela a definição do artigo se perde e a
        # busca não acha "a capital é Paris". Apliquei igual — e o resultado
        # foi o oposto do pretendido.
        #
        # MEDIDO nos dois trechos do mesmo artigo, com o encoder de produção:
        #
        #     sem cabeçalho:  cosseno 0,2247   <- são trechos diferentes
        #     com cabeçalho:  cosseno 0,9294   <- parecem o mesmo trecho
        #
        # O cabeçalho tem 175 caracteres e o trecho 900, então ele é ~20% do
        # texto e o encoder pesa a repetição. O efeito no corpus inteiro:
        #
        #     cosseno médio DENTRO do mesmo documento: 0,8272
        #     (o corpus antigo, montado sem cabeçalho por trecho: 0,4465)
        #
        # E o sintoma que aparece na busca: os 6 melhores trechos para "o que
        # é o rio Araguaia" eram SEIS TRECHOS DO MESMO ARTIGO, todos com a
        # mesma abertura. O bloco que vai ao prompt fica com um documento só e
        # o modelo nunca vê o resto da base — a diversidade que a recuperação
        # existe para dar é zerada pelo cabeçalho.
        #
        # A definição continua disponível, mas UMA vez: no primeiro trecho do
        # artigo, que é o que a busca traz quando a pergunta é sobre o artigo
        # em si. É o mesmo motivo do `men-nano` sem o custo que ele tem.
        # O título é o ENDEREÇO do documento no prompt — o motor distingue sha
        # de nome pelo tamanho (64 hex = sha256, senão nome), e é por ele que o
        # modelo cita a fonte. Ele continua indo para a lista de documentos;
        # o que sai do corpo dos trechos é a REPETIÇÃO do cabeçalho, não o nome.
        shas.append(f"{titulo}.txt")
        cabeca = f"{titulo}. {primeira_frase(texto)} "
        for n, parte in enumerate(cortar(texto)):
            textos.append((cabeca if n == 0 else "") + parte)
            dono.append(indice)
            paginas.append(n)

    print(f"trechos : {len(textos)}", file=sys.stderr)
    matriz = encodar(textos, args.encoder)
    consulta = encodar([INSTRUCAO + pergunta], args.encoder)[0]

    saida = Path(args.saida)
    escrever(saida, shas, consulta, matriz, dono, paginas, textos)
    print(f"gravado : {saida}  {saida.stat().st_size / 1e6:.1f} MB  "
          f"em {time.time() - t0:.0f} s", file=sys.stderr)
    print(json.dumps({"saida": str(saida), "documentos": len(shas),
                      "trechos": len(textos), "dim": int(matriz.shape[1]),
                      "pergunta": pergunta}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
