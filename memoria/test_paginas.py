"""test_paginas.py — a página de um chunk, sem inferir estrutura.

POR QUE ESTE TESTE EXISTE
=========================
MEDIDO 2026-11-24: um visitante anexou um livro de 141 páginas e perguntou
sobre o começo. O modelo respondeu que o documento estava truncado.

A medição do §23-bis do TREE.md derrubou SEIS tentativas de inferir a
estrutura do documento a partir do conteúdo — regex, limiares de recuo,
distância de cosseno, segmentação por MDL. O ganho nas fronteiras REAIS era
menor que numa posição arbitrária: não há sinal a extrair.

O que sobreviveu não infere nada: o `\f` que o extrator emite entre páginas é
um fato do arquivo. Este teste fixa essa única coisa, para que ninguém volte a
tentar adivinhar.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ingestao as ing  # noqa: E402


def test_paginas_separadas_por_form_feed():
    t = "pagina um\fpagina dois\fpagina tres"
    pgs = ing.paginas_do_texto(t)
    assert [p[0] for p in pgs] == [1, 2, 3]
    assert ing.pagina_do_offset(pgs, 0) == 1
    assert ing.pagina_do_offset(pgs, len(t) - 1) == 3


def test_documento_sem_paginacao_tem_uma_pagina():
    pgs = ing.paginas_do_texto("texto corrido sem paginacao")
    assert len(pgs) == 1
    assert pgs[0][0] == 1


def test_form_feed_duplicado_nao_cria_pagina_fantasma():
    # Um `\f` duplicado produziria uma página vazia e deslocaria TODA a
    # numeração seguinte — e o modelo citaria "página 88" com confiança.
    pgs = ing.paginas_do_texto("a\f\f\fb")
    assert len(pgs) == 2
    assert [p[0] for p in pgs] == [1, 2]


def test_offset_cai_na_pagina_certa():
    t = "AAA\fBBB\fCCC"
    pgs = ing.paginas_do_texto(t)
    # "BBB" começa logo depois do primeiro \f
    assert ing.pagina_do_offset(pgs, t.index("BBB")) == 2
    assert ing.pagina_do_offset(pgs, t.index("CCC")) == 3


def test_offset_e_monotonico():
    t = "".join(f"p{i}\f" for i in range(20))
    pgs = ing.paginas_do_texto(t)
    anterior = 0
    for off in range(len(t)):
        pg = ing.pagina_do_offset(pgs, off)
        assert pg >= anterior, f"offset {off}: {pg} < {anterior}"
        anterior = pg


def test_sem_paginas_devolve_zero():
    assert ing.pagina_do_offset([], 100) == 0
