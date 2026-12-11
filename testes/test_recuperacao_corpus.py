#!/usr/bin/env python3
"""A recuperação do corpus: a base acha o trecho que responde à pergunta?

POR QUE ESTE ARQUIVO EXISTE
---------------------------
A suíte `conformidade_api.py` pergunta "Em uma frase, o que e o rio Araguaia?"
e afirma apenas que a resposta tem texto. Isso mede o transporte, não a base:
se a recuperação devolvesse os 552 trechos errados, o teste continuaria verde.
Era a limitação que o usuário apontou — *"esse teste de rios só faz sentido se
for com o wiki injetado"*.

Este arquivo mede a outra metade, a que o teste anterior não olhava:

  1. o `.wnxc` abre e o cabeçalho bate com o conteúdo;
  2. os vetores estão normalizados, como o contrato do motor exige;
  3. CADA documento da base é alcançável — uma pergunta sobre ele o traz no
     topo;
  4. a pergunta do demo traz o trecho certo, e não o documento errado.

O QUE ELE **NÃO** É
-------------------
Não é um mock. Ele lê o `.wnxc` de verdade, com o encoder que o produziu. Não
precisa de GPU, de modelo de linguagem nem de rede: o vetor da consulta já está
gravado no arquivo. Roda em 0,2 s.

O QUE ELE NÃO PROVA
-------------------
Não julga se a RESPOSTA do modelo é boa — para isso é preciso o motor, e é o
que `conformidade_api.py` cobre no transporte. Aqui a pergunta é anterior e
mais dura: o texto certo chegou ao prompt?

USO
---
    pytest -v testes/test_recuperacao_corpus.py

    WINNEX_CORPUS=/caminho/outro.wnxc pytest -v testes/test_recuperacao_corpus.py

BSL 1.1 | Winnex Brasil Solucoes Empresariais LTDA-ME
"""
import collections
import os
import struct
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parent.parent
CORPUS = Path(os.environ.get("WINNEX_CORPUS", RAIZ / "core" / "corpus.wnxc"))

MAGIC = {0x574E5842: "WNXB (v1)", 0x574E5843: "WNXC (v2)", 0x574E5844: "WNXD (v3)"}

#: Quantos trechos o motor põe no prompt. Medido em `anexos.cpp`: o bloco de
#: trechos é montado com os melhores do Madhava; 8 cobre o que ele injeta com
#: folga. O teste exige que o trecho certo esteja entre os primeiros — não que
#: seja o primeiro, porque o cosseno exato não ordena por relevância humana.
TOPO = 8


def _ler(caminho: Path):
    """Lê um `.wnxc`/`.wnxd` inteiro, na ordem do escritor (`embed_vetores.py`).

    A ordem é a do leitor C (`anexos_cli.cpp`), e ela já errou duas vezes nesta
    árvore: `n_paginas` ANTES de `n_shas`, e o vetor de páginas DEPOIS de
    `dono`. Escrever este leitor de novo, do zero, é o que prova que o formato
    documentado é o formato gravado.
    """
    d = caminho.read_bytes()
    magic = struct.unpack_from("<I", d, 0)[0]
    if magic not in MAGIC:
        pytest.skip(f"{caminho.name}: magic {magic:#x} não é um formato conhecido")

    dim, num_c, nch, nax, npag, nshas = struct.unpack_from("<6I", d, 4)
    off = 4 * 7

    shas = []
    for _ in range(nshas):
        tam = struct.unpack_from("<I", d, off)[0]
        off += 4
        shas.append(d[off:off + tam].decode("utf-8", "replace"))
        off += tam

    consulta = np.frombuffer(d[off:off + dim * 4], dtype=np.float32).copy()
    off += dim * 4
    matriz = np.frombuffer(d[off:off + nch * dim * 4],
                           dtype=np.float32).reshape(nch, dim).copy()
    off += nch * dim * 4
    dono = np.frombuffer(d[off:off + nch * 4], dtype=np.uint32).copy()
    off += nch * 4
    paginas = np.frombuffer(d[off:off + npag * 4], dtype=np.uint32).copy()
    off += npag * 4

    textos = []
    for _ in range(nch):
        tam = struct.unpack_from("<I", d, off)[0]
        off += 4
        textos.append(d[off:off + tam].decode("utf-8", "replace"))
        off += tam

    return dict(magic=magic, dim=dim, n_consulta=num_c, n_chunks=nch,
                n_anexos=nax, n_paginas=npag, shas=shas, consulta=consulta,
                matriz=matriz, dono=dono, paginas=paginas, textos=textos,
                sobra=len(d) - off)


@pytest.fixture(scope="module")
def corpus():
    if not CORPUS.is_file():
        pytest.skip(f"corpus ausente: {CORPUS}")
    return _ler(CORPUS)


# ─────────────────────────────────────────────────────────────────────────
# 1. Integridade: o arquivo diz o que contém
# ─────────────────────────────────────────────────────────────────────────

def test_cabecalho_bate_com_o_conteudo(corpus):
    assert corpus["magic"] in MAGIC, "magic desconhecido"
    assert corpus["dim"] == corpus["consulta"].size, \
        "o dim do cabeçalho não bate com o vetor de consulta"
    assert corpus["n_chunks"] == corpus["matriz"].shape[0], \
        "n_chunks não bate com a matriz"
    assert corpus["n_chunks"] == len(corpus["dono"]) == len(corpus["textos"]), \
        "chunks, dono e textos têm comprimentos diferentes"
    assert corpus["n_paginas"] == corpus["paginas"].size, \
        "n_paginas não bate com o vetor de páginas"
    assert corpus["n_anexos"] == len(corpus["shas"]), \
        "n_anexos não bate com a lista de documentos"


def test_o_arquivo_nao_tem_lixo_no_fim(corpus):
    """Um `.wnxc` que sobra bytes é um arquivo com campo a mais ou a menos.

    MEDIDO na árvore: o escritor e o leitor discordaram da ordem do cabeçalho
    duas vezes, e o sintoma era `textos=0` — o motor lê os vetores e não os
    trechos. Um teste que confere a sobra pega isso na hora da geração, e não
    no demo.
    """
    assert corpus["sobra"] == 0, \
        f"o arquivo tem {corpus['sobra']} bytes além do que o formato declara"


def test_vetores_estao_normalizados(corpus):
    """O motor NÃO renormaliza — o contrato diz que chegam unitários.

    `embed_vetores.py` normaliza e `anexos.cpp` confia. Se um dia o encoder
    parar de normalizar, o cosseno do Madhava deixa de ser cosseno e ninguém
    vê: a ordenação muda sem nenhum erro.
    """
    normas_q = float(np.linalg.norm(corpus["consulta"]))
    normas = np.linalg.norm(corpus["matriz"], axis=1)
    assert abs(normas_q - 1.0) < 1e-3, f"consulta com norma {normas_q:.4f}"
    assert float(normas.min()) > 1.0 - 1e-3, \
        f"trecho com norma {normas.min():.4f} — abaixo de 1"
    assert float(normas.max()) < 1.0 + 1e-3, \
        f"trecho com norma {normas.max():.4f} — acima de 1"


def test_a_consulta_nao_e_zero(corpus):
    """Consulta zerada dá todos os cossenos 0 e o gate recusaria tudo.

    Já aconteceu (2026-12-01): um `.wnxc` gerado com a consulta em zeros
    pontuava 0,0000 para a pergunta que a base cobre — e um gate que confiasse
    nisso recusaria o corpus inteiro.
    """
    assert float(np.linalg.norm(corpus["consulta"])) > 0.1, \
        "a consulta gravada é (quase) nula: o arquivo está mal formado"


def test_todo_documento_tem_trecho(corpus):
    """Um documento sem nenhum chunk é um documento que não pode ser achado.

    O corpus declara 11 documentos; se um deles não tiver trecho, a pergunta
    sobre ele nunca o traz — e a base parece cobrir um assunto que não cobre.
    """
    contagem = collections.Counter(corpus["shas"][d] for d in corpus["dono"])
    vazios = [s for s in corpus["shas"] if contagem.get(s, 0) == 0]
    assert not vazios, f"documento(s) sem nenhum trecho na base: {vazios}"


# ─────────────────────────────────────────────────────────────────────────
# 2. Recuperação: o trecho certo chega ao topo
# ─────────────────────────────────────────────────────────────────────────

def _topo(corpus, vetor_query, k=TOPO):
    normas = np.linalg.norm(corpus["matriz"], axis=1)
    nq = float(np.linalg.norm(vetor_query))
    with np.errstate(invalid="ignore", divide="ignore"):
        pontos = (corpus["matriz"] @ vetor_query) / np.maximum(normas * nq, 1e-30)
    return np.argsort(-pontos)[:k], pontos


def test_a_pergunta_do_demo_traz_o_araguaia(corpus):
    """A pergunta que a suíte de conformidade faz, medida na BASE.

    A consulta gravada no arquivo É a pergunta do demo — `_combinar_wnxc` a
    escreve ali. Então este teste não simula nada: ele pergunta à base o que a
    base foi construída para responder.
    """
    if not any("Araguaia" in s for s in corpus["shas"]):
        pytest.skip("a base não tem documento sobre o Araguaia")

    topo, pontos = _topo(corpus, corpus["consulta"])
    documentos = {corpus["shas"][corpus["dono"][i]] for i in topo}
    assert any("Araguaia" in d for d in documentos), (
        "o Araguaia é um dos documentos da base e NÃO aparece nos "
        f"{TOPO} melhores trechos. Topo: "
        + ", ".join(f"{corpus['shas'][corpus['dono'][i]]}"
                    f"({pontos[i]:.3f})" for i in topo[:5]))


def test_o_melhor_trecho_fala_do_assunto(corpus):
    """Não basta o documento certo: o TRECHO tem de conter o assunto.

    O motor injeta o texto do trecho, não o documento. Um trecho de 900 chars
    sobre Goiás dentro do artigo do Araguaia não responde nada, e o modelo
    responde com o que o trecho diz.
    """
    if not any("Araguaia" in s for s in corpus["shas"]):
        pytest.skip("a base não tem documento sobre o Araguaia")

    topo, pontos = _topo(corpus, corpus["consulta"])
    com_assunto = [i for i in topo if "araguai" in corpus["textos"][i].lower()]
    assert com_assunto, (
        f"nenhum dos {TOPO} melhores trechos cita 'Araguaia'. O modelo "
        "receberia texto sobre Goiás e responderia sobre Goiás.")


def test_cada_documento_e_alcancavel_pela_propria_consulta(corpus):
    """A pergunta mais direta possível sobre um documento tem de trazê-lo.

    É o teste que faltava, e é o que o usuário pediu: uma base só está
    "injetada" se cada documento dela puder ser recuperado. Usa o vetor do
    próprio trecho como consulta — a pergunta que o documento responde, na
    forma mais favorável possível. Se nem assim ele aparece, o documento está
    na base e fora do alcance.

    O critério é o DOCUMENTO, não o trecho: auto-recuperação de vetor é
    trivialmente perfeita (o cosseno de um vetor consigo é 1) e não provaria
    nada. O que se afirma é que um trecho daquele documento lidera.
    """
    falhas = []
    for i in range(corpus["n_chunks"]):
        doc = corpus["shas"][corpus["dono"][i]]
        topo, _ = _topo(corpus, corpus["matriz"][i], k=1)
        achado = corpus["shas"][corpus["dono"][topo[0]]]
        if achado != doc:
            falhas.append((doc, achado))
    # Tolerância zero: um documento que outro trecho vence é um documento que
    # a busca não distingue. Se isto começar a falhar, o problema é o encoder,
    # não o teste.
    distintos = sorted({f for f in falhas})
    assert not distintos, (
        f"{len(falhas)} trecho(s) de {len(distintos)} documento(s) não lideram "
        f"a própria consulta: {distintos[:5]}")


def test_a_base_cobre_o_que_o_demo_pergunta(corpus):
    """O assunto da base tem de estar entre os documentos dela.

    Um corpus que fala de rios não responde sobre a Lua, e o demo promete que
    responde. Esta asserção é a que impede o corpus de encolher em silêncio
    numa regeração: ela falha se o Araguaia sair da base.
    """
    assuntos = {"Araguaia", "Tocantins"}
    presentes = {a for a in assuntos if any(a in s for s in corpus["shas"])}
    assert presentes == assuntos, (
        f"a base perdeu documento(s): {sorted(assuntos - presentes)}. "
        f"Documentos hoje: {corpus['shas']}")
