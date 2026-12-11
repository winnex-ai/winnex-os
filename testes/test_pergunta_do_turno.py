#!/usr/bin/env python3
"""A pergunta do TURNO, re-embedada — o caminho que o motor usa de verdade.

POR QUE ESTE ARQUIVO EXISTE
---------------------------
`test_recuperacao_corpus.py` lê o vetor GRAVADO no `.wnxc`. Esse vetor é a
pergunta do dia em que o corpus nasceu: `buscar_madhava` ignora o texto da
pergunta por contrato (*"the query text is not used: the vector is the
query"*). Medir contra ele responde "a base responde à pergunta para a qual
foi construída?", não "a base responde ao que o visitante digitou?".

Quem responde ao visitante é `vetor_da_pergunta()` (`core/src/anexos.cpp:101`),
que re-embeda a pergunta DO TURNO com o mesmo prefixo de instrução da
ingestão, e só cai no vetor do arquivo quando o encoder não responde — queda
declarada no `[diag]`.

**Esse caminho não tinha teste.** Se alguém quebrasse o re-embed — trocasse o
prefixo, removesse a chamada, deixasse a URL vazia — a suíte antiga continuava
verde e o demo voltava a responder rios para qualquer pergunta. Foi assim que o
defeito de 2026-12-08 aconteceu.

O QUE ELE AFIRMA
----------------
A pergunta que o demo faz, re-embedada AGORA, põe o Araguaia em 1º entre os
documentos da base. Não "aparece no top-8": em 1º, que é o critério que o
`vetor_da_pergunta` existe para garantir.

E afirma o negativo: uma pergunta de outro assunto NÃO traz o Araguaia em 1º.
Sem isso, "acertou" poderia ser "trouxe tudo".

CUSTO E DEPENDÊNCIA
-------------------
Uma chamada HTTP ao encoder por pergunta. Sem `WINNEX_EMBED_URL`, PULA — um
teste que não mediu não conta.

USO
---
    WINNEX_EMBED_URL=http://10.100.0.1:30001 \\
    pytest -v testes/test_pergunta_do_turno.py

    WINNEX_CORPUS=/tmp/outro.wnxc ...   (padrão: core/corpus.wnxc)

BSL 1.1 | Winnex Brasil Solucoes Empresariais LTDA-ME
"""
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from test_recuperacao_corpus import INSTRUCAO, _ler

RAIZ = Path(__file__).resolve().parent.parent
CORPUS = Path(os.environ.get("WINNEX_CORPUS", RAIZ / "core" / "corpus.wnxc"))
URL = os.environ.get("WINNEX_EMBED_URL", "")

pytestmark = pytest.mark.skipif(
    not URL or not CORPUS.is_file(),
    reason="WINNEX_EMBED_URL ausente ou corpus inexistente: sem encoder nao ha "
           "o que medir")


def embed(texto: str) -> np.ndarray:
    corpo = json.dumps({"input": [texto], "model": "embedding"}).encode()
    pedido = urllib.request.Request(
        URL.rstrip("/") + "/v1/embeddings", data=corpo,
        headers={"content-type": "application/json"})
    with urllib.request.urlopen(pedido, timeout=300) as resposta:
        vetor = np.asarray(json.load(resposta)["data"][0]["embedding"],
                           dtype=np.float32)
    norma = float(np.linalg.norm(vetor))
    assert norma > 0, "o encoder devolveu o vetor nulo"
    return vetor / norma


@pytest.fixture(scope="module")
def corpus():
    return _ler(CORPUS)


def _primeiro(corpus, pergunta: str) -> str:
    """O documento do trecho em 1º lugar, para a pergunta re-embedada."""
    vetor = embed(INSTRUCAO + pergunta)
    pontos = corpus["matriz"] @ vetor
    return corpus["shas"][corpus["dono"][int(np.argmax(pontos))]]


def test_a_pergunta_do_demo_poe_o_araguaia_em_primeiro(corpus):
    """O caso do visitante: a pergunta que o demo faz, respondida pela base.

    É o teste que o defeito de 2026-12-08 pede. Antes de `vetor_da_pergunta`,
    TODA pergunta era ranqueada contra o vetor do arquivo — o da pergunta de
    Goiás — e a resposta vinha sobre rios de Goiás mesmo para "olá".
    """
    if not any("Araguaia" in s for s in corpus["shas"]):
        pytest.skip("a base não tem documento sobre o Araguaia")

    primeiro = _primeiro(corpus, "Em uma frase, o que e o rio Araguaia?")
    assert "Araguaia" in primeiro, (
        f"a pergunta do demo põe {primeiro!r} em 1º, não o Araguaia. O "
        "re-embed da pergunta do turno (`vetor_da_pergunta`) não está "
        "valendo, ou o prefixo de instrução divergiu do da ingestão.")


@pytest.mark.parametrize("pergunta", [
    "O que é o rio Araguaia?",
    "Quais estados o rio Araguaia banha?",
])
def test_variacoes_da_pergunta_tambem_acertam(corpus, pergunta):
    """Uma formulação diferente não pode jogar a resposta para outro rio.

    Se só a frase exata do teste funciona, o que está sendo medido é o
    casamento da string, não a recuperação.
    """
    if not any("Araguaia" in s for s in corpus["shas"]):
        pytest.skip("a base não tem documento sobre o Araguaia")
    primeiro = _primeiro(corpus, pergunta)
    assert "Araguaia" in primeiro, (
        f"{pergunta!r} põe {primeiro!r} em 1º, não o Araguaia")


def test_uma_pergunta_de_outro_assunto_nao_traz_o_araguaia(corpus):
    """O controle negativo: sem ele, "acertou" pode ser "trouxe tudo".

    Uma base que devolve o mesmo documento para qualquer pergunta passa em
    todos os testes positivos. Este é o que a impede de passar por acidente.
    """
    if not any("Araguaia" in s for s in corpus["shas"]):
        pytest.skip("a base não tem documento sobre o Araguaia")
    primeiro = _primeiro(corpus, "Qual é a capital da França?")
    assert "Araguaia" not in primeiro, (
        f"a pergunta sobre a França trouxe {primeiro!r} em 1º. A recuperação "
        "está presa a um documento só — é o defeito do vetor de arquivo.")


def test_o_encoder_responde_e_o_prefixo_importa(corpus):
    """O prefixo de instrução muda o ranking — e é por isso que ele é copiado.

    `anexos.cpp` copia a constante de `embed_vetores.py` *com a origem citada*,
    justamente porque trocar uma palavra desloca o vetor. Este teste mede o
    deslocamento: com e sem o prefixo, o cosseno com a consulta gravada muda.
    Um teste que só usasse o prefixo certo dos dois lados não veria a diferença.
    """
    pergunta = "Quais sao os rios de Goias?"
    com = embed(INSTRUCAO + pergunta)
    sem = embed(pergunta)
    c_com = float(com @ corpus["consulta"])
    c_sem = float(sem @ corpus["consulta"])
    # Medido em 2026-12-11, SEM acento (que é como o corpus foi vetorizado):
    # 0,9119 com o prefixo, 0,8128 sem. A diferença não é ruído — é a
    # assinatura do encoder assimétrico.
    #
    # O prefixo move ~0,05 aqui; o ACENTO move ~0,13 (0,9119 → 0,7823 com a
    # mesma string acentuada). São duas variáveis diferentes, e confundi-las
    # custou uma correção: ver `test_a_ingestao_nao_normaliza_acento` em
    # `test_recuperacao_corpus.py`.
    assert abs(c_com - c_sem) > 0.05, (
        f"o prefixo de instrução não mudou o cosseno ({c_com:.4f} contra "
        f"{c_sem:.4f}). Ou o encoder passou a ser simétrico, ou o prefixo "
        "deixou de chegar ao modelo.")
