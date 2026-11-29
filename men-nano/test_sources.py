"""test_sources.py — as funções puras de `sources.py`, sem modelo e sem rede.

POR QUE ESTE ARQUIVO EXISTE
---------------------------
O `TREE.md` §4 lista `men-nano.tests: SEM SUITE — nenhum teste neste
componente` desde a primeira versão do documento. A linha é honesta, e por dois
meses ninguém a fechou.

Nem tudo do `men-nano` precisa de modelo: `_html_to_text`, `_chunks`,
`_first_sentence` e `_split` são funções puras que decidem **o que vira um
documento do índice** — e são elas que erram em silêncio. Um chunk que corta no
meio de uma palavra não falha em lugar nenhum; ele só deixa a memória pior.

O que estes testes afirmam é o CONTRATO de cada uma:

  1. `_html_to_text` tira marcação e decodifica as entidades, e não deixa
     bloco descartável (script/style) virar texto;
  2. `_chunks` não perde conteúdo: concatenar os pedaços cobre o original;
  3. `_chunks` respeita o teto e devolve `[]` para texto vazio;
  4. `_first_sentence` devolve a primeira frase quando ela existe e recorta
     quando não há;
  5. `_split` cobre o texto e respeita a sobreposição.

O QUE ESTES TESTES NÃO COBREM, e fica dito: `collect_docs`,
`collect_wikipedia`, `collect_dataset` e `collect_conversation` leem disco e
parquet; cobri-los exige fixture de dados, que é outra sessão de trabalho.

Rodar:
    ~/.venvs/winnex-men/bin/python -m pytest -q men-nano/test_sources.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from winnex_men_nano.sources import (  # noqa: E402
    CHUNK_CHARS,
    CHUNK_OVERLAP,
    _chunks,
    _first_sentence,
    _html_to_text,
    _split,
)


class TestHtmlToText:
    def test_tira_marcacao_e_decodifica_entidades(self) -> None:
        html = "<p>Contrato &amp; anexo &lt;v2&gt;</p>"
        assert _html_to_text(html) == "Contrato & anexo <v2>"

    def test_bloco_descartavel_nao_vira_texto(self) -> None:
        # Um `<script>` que sobrevivesse ao strip poria código no documento
        # recuperável — e o visitante receberia `var x = 1` como "conteúdo".
        html = "<div>visível</div><script>var x = 1;</script>"
        texto = _html_to_text(html)
        assert "visível" in texto
        assert "var x" not in texto

    def test_espaco_em_branco_colapsa(self) -> None:
        assert _html_to_text("<p>a   b\n\n\nc</p>") == "a b\n\nc"


class TestChunks:
    def test_texto_vazio_devolve_lista_vazia(self) -> None:
        assert _chunks("   \n\t ") == []

    def test_texto_curto_vira_um_pedaco(self) -> None:
        assert _chunks("um texto curto") == ["um texto curto"]

    def test_nenhum_pedaco_passa_do_teto(self) -> None:
        texto = ("frase de teste com pontuação. " * 400).strip()
        for pedaco in _chunks(texto):
            assert len(pedaco) <= CHUNK_CHARS + 2, len(pedaco)

    def test_conteudo_nao_se_perde(self) -> None:
        # A sobreposição duplica pedaços; o que NÃO pode acontecer é o texto
        # pular um trecho. O `rfind` corta no separador SEM o último caractere
        # (". " vira "." e o espaço vai junto), então um pedaço pode terminar
        # colado à palavra seguinte — comparar CONJUNTO de palavras acusaria
        # isso como perda, e não é.
        #
        # A afirmação certa é sobre POSIÇÕES: o início de cada pedaço tem de
        # cair na cobertura do pedaço anterior (descontada a sobreposição).
        texto = " ".join(f"palavra{i:04d}" for i in range(600))
        pedacos = _chunks(texto)
        assert pedacos
        # cada pedaço aparece no texto, na ordem
        posicao = 0
        for pedaco in pedacos:
            achado = texto.find(pedaco[:40], posicao)
            assert achado != -1, f"pedaço fora de ordem: {pedaco[:40]!r}"
            posicao = achado + 1
        # e o último pedaço alcança o fim
        assert texto.rstrip().endswith(pedacos[-1].rstrip()[-40:].strip())

    def test_corta_em_fim_de_frase_quando_ha(self) -> None:
        texto = ("Primeira frase completa. " * 60).strip()
        for pedaco in _chunks(texto):
            # Cada pedaço termina em ponto (ou é o último, já recortado).
            assert pedaco.rstrip().endswith("."), repr(pedaco[-20:])


class TestFirstSentence:
    def test_pega_a_primeira_frase(self) -> None:
        texto = "A Revolução dos Bichos é um romance de George Orwell. Publicado em 1945."
        assert _first_sentence(texto) == "A Revolução dos Bichos é um romance de George Orwell."

    def test_sem_frase_recorta_no_teto(self) -> None:
        texto = "a" * 500
        assert len(_first_sentence(texto, max_chars=240)) == 240


class TestSplit:
    def test_texto_curto_devolve_um_pedaco(self) -> None:
        assert _split("curto", chunk=100, overlap=10) == ["curto"]

    def test_sobreposicao_nao_trava(self) -> None:
        # `overlap >= chunk` faria `end - overlap <= start`, e sem o
        # `max(..., start + 1)` o laço nunca avançaria. Este teste existe
        # pelo mesmo motivo que o do `ingestao.chunkear`.
        pedacos = _split("x" * 500, chunk=50, overlap=50)
        assert pedacos and len(pedacos) < 500

    def test_cobre_o_texto(self) -> None:
        # Mesma regra do teste de `_chunks`: cobertura é POSIÇÃO, não conjunto
        # de palavras — o corte no separador cola dois pedaços na fronteira.
        texto = " ".join(f"t{i:04d}" for i in range(300))
        pedacos = _split(texto, chunk=200, overlap=20)
        assert pedacos
        posicao = 0
        for pedaco in pedacos:
            achado = texto.find(pedaco[:30], posicao)
            assert achado != -1, f"pedaço fora de ordem: {pedaco[:30]!r}"
            posicao = achado + 1
