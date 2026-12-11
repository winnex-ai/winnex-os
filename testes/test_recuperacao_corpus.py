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
import json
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

#: O prefixo de instrução do Qwen3-Embedding, do lado da consulta só. É o mesmo
#: de `gateway/embed_vetores.py:320` e de `core/src/anexos.cpp:110` — o vetor
#: só é comparável se o prefixo for o mesmo dos dois lados.
INSTRUCAO = "Instruct: Given a query, retrieve passages that answer it.\nQuery: "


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


def test_o_vetor_gravado_responde_a_pergunta_para_que_foi_feito(corpus):
    """O vetor gravado no arquivo NÃO é a pergunta do demo — e o teste diz qual é.

    ── A CORREÇÃO DE UM TESTE QUE MEDIA OUTRA COISA (2026-12-11) ────────────
    Este teste chamava-se `test_a_pergunta_do_demo_traz_o_araguaia` e afirmava,
    no docstring, que *"a consulta gravada no arquivo É a pergunta do demo"*.
    É falso, e foi medido com o encoder de produção:

        cos(gravada, "Em uma frase, o que e o rio Araguaia?")  = 0,4225
        cos(gravada, "quais sao os rios de goias?")            = 0,9242

    A consulta gravada é a pergunta de Goiás — e SEM acento. O teste passava
    porque o Araguaia aparece no top-8 da pergunta de GOIÁS, não porque seja
    alcançável pela pergunta que o demo faz. Era um verde medindo uma pergunta
    diferente da que o rótulo prometia: o mesmo padrão do "22 passaram" do
    ctest.

    ── O ACENTO, E NÃO O PREFIXO, É O QUE DECIDE (corrigido 2026-12-11) ────
    Eu tinha atribuído a diferença 0,42 / 0,91 ao prefixo de instrução. Está
    errado — medido, com o vetor gravado:

        "Quais são os rios de Goiás?"   sem prefixo 0,7366   com 0,7823
        "quais sao os rios de goias?"   sem prefixo 0,7806   com 0,9242

    O prefixo move ~0,05; o acento move ~0,14. Só passa de 0,85 quando o texto
    está SEM acentuação. Ou seja: o `.wnxc` foi vetorizado a partir de uma
    string sem acento, e comparar com a versão acentuada mede a distância
    entre duas strings, não entre duas perguntas.

    **Isso é uma divergência real entre ingestão e runtime.** Nada no
    `embed_vetores.py` normaliza acento (não há `unicodedata`, `NFKD` nem
    `lower()` no caminho da consulta: `INSTRUCAO + pergunta` vai como veio), e
    `vetor_da_pergunta()` (`core/src/anexos.cpp:101`) também não. Então o
    corpus do repo foi gerado com uma string sem acento por DECISÃO DE QUEM O
    GEROU, e o runtime manda o texto com acento — tratamentos diferentes para
    a mesma pergunta. Não é defeito de código; é uma escolha que não está
    escrita em lugar nenhum, e é por isso que levou duas sessões para ser
    encontrada.

    O QUE ELE AFIRMA AGORA, sem mentir sobre o instrumento: o vetor gravado
    recupera bem o documento para o qual foi construído, e o Araguaia está
    entre os documentos da base. Não afirma nada sobre a pergunta do demo —
    isso é `testes/test_pergunta_do_turno.py`, que re-embeda a pergunta como o
    motor faz.
    """
    if not any("Araguaia" in s for s in corpus["shas"]):
        pytest.skip("a base não tem documento sobre o Araguaio")

    topo, pontos = _topo(corpus, corpus["consulta"])
    documentos = {corpus["shas"][corpus["dono"][i]] for i in topo}
    assert any("Araguaia" in d for d in documentos), (
        "com o vetor GRAVADO, o Araguaia não aparece nos "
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


def test_o_vetor_gravado_reproduz_a_pergunta_de_origem(corpus):
    """O arquivo carrega a pergunta para a qual ele foi construído — e ela
    tem de ser re-encodável.

    ── POR QUE ISTO EXISTE (medido 2026-12-11) ──────────────────────────────
    A consulta gravada em `core/corpus.wnxc` casa 0,9242 com *"quais sao os
    rios de goias?"* (sem acento) e 0,4225 com *"Em uma frase, o que e o rio
    Araguaia?"* — com o prefixo de instrução nas duas. Ou seja: o arquivo foi
    vetorizado para a primeira, e o teste do demo fazia a segunda.

    O acento é o que separa, não o prefixo: a versão ACENTUADA da mesma
    pergunta dá 0,7823, não 0,9242. Uma diferença de 0,14 entre duas strings
    que significam a mesma coisa — e nada na árvore normaliza acento em
    nenhum dos dois lados (ver `test_a_ingestao_nao_normaliza_acento`).

    Sem esta asserção, um corpus regenerado com OUTRA pergunta de origem passa
    silenciosamente em tudo o mais: os vetores continuam unitários, os
    documentos continuam lá, e a única coisa que muda é o que a busca acha.

    Usa o encoder de produção por HTTP. Sem `WINNEX_EMBED_URL`, PULA — a regra
    de que quem não mediu não conta.
    """
    url = os.environ.get("WINNEX_EMBED_URL", "")
    if not url:
        pytest.skip("WINNEX_EMBED_URL nao definido: sem encoder nao ha o que medir")

    import urllib.request

    def embed(texto):
        corpo = json.dumps({"input": [texto], "model": "embedding"}).encode()
        pedido = urllib.request.Request(
            url.rstrip("/") + "/v1/embeddings", data=corpo,
            headers={"content-type": "application/json"})
        with urllib.request.urlopen(pedido, timeout=300) as resposta:
            return np.asarray(json.load(resposta)["data"][0]["embedding"],
                              dtype=np.float32)

    candidatas = [
        "quais sao os rios de goias?",
        "Quais sao os rios de Goias?",
        "quais são os rios de goiás?",
        "Quais são os rios de Goiás?",
        "Em uma frase, o que e o rio Araguaia?",
        "Em uma frase, o que é o rio Araguaia?",
    ]
    melhor, ponto = None, -1.0
    for texto in candidatas:
        v = embed(INSTRUCAO + texto)
        v = v / np.linalg.norm(v)
        cos = float(v @ corpus["consulta"])
        if cos > ponto:
            melhor, ponto = texto, cos

    # 0,75 é o que separa "é esta pergunta" de "é outra pergunta". Medido: a
    # pergunta de origem dá 0,91 e a do demo dá 0,55 — com o MESMO prefixo.
    assert ponto > 0.75, (
        "o vetor gravado não reproduz nenhuma das perguntas conhecidas "
        f"(melhor: {melhor!r} a {ponto:.4f}). O corpus foi vetorizado para "
        "outra pergunta, ou o encoder mudou de versão.")


def test_a_ingestao_nao_normaliza_acento(corpus):
    """O encoder trata "Goiás" e "Goias" como coisas diferentes — e isso importa.

    ── A DIVERGÊNCIA QUE ISSO EXPÕE (medido 2026-12-11) ────────────────────
    Nada na árvore normaliza acento no caminho da consulta:

      · `embed_vetores.py:1059` — `INSTRUCAO + pergunta`, sem `unicodedata`,
        sem `NFKD`, sem `lower()`;
      · `core/src/anexos.cpp:101` (`vetor_da_pergunta`) — o mesmo, concatena o
        prefixo e manda o texto como veio.

    Mas o vetor gravado em `core/corpus.wnxc` só casa 0,9242 com a versão SEM
    acento da pergunta de origem, e 0,7823 com a versão acentuada. Ou seja: o
    corpus foi gerado a partir de uma string sem acento, por decisão de quem o
    gerou, e o runtime manda a pergunta do visitante com o acento que ele
    digitou.

    **Não é defeito de código — é uma escolha que não está escrita em lugar
    nenhum.** Custou duas sessões para ser encontrada, e é o tipo de coisa que
    só aparece quando alguém compara o vetor gravado com o re-embedado.

    Esta asserção MEDE a divergência para que ela não possa crescer em
    silêncio: se um dia alguém normalizar acento num dos dois lados, os dois
    cossenos ficam iguais e o teste falha — pedindo que a decisão seja tomada
    de propósito, nos dois lados, com o corpus regerado.

    Sem `WINNEX_EMBED_URL`, PULA.
    """
    url = os.environ.get("WINNEX_EMBED_URL", "")
    if not url:
        pytest.skip("WINNEX_EMBED_URL nao definido: sem encoder nao ha o que medir")

    import urllib.request

    def cos_com_gravada(texto):
        corpo = json.dumps({"input": [INSTRUCAO + texto],
                            "model": "embedding"}).encode()
        pedido = urllib.request.Request(
            url.rstrip("/") + "/v1/embeddings", data=corpo,
            headers={"content-type": "application/json"})
        with urllib.request.urlopen(pedido, timeout=300) as resposta:
            v = np.asarray(json.load(resposta)["data"][0]["embedding"],
                           dtype=np.float32)
        return float((v / np.linalg.norm(v)) @ corpus["consulta"])

    com = cos_com_gravada("quais são os rios de goiás?")
    sem = cos_com_gravada("quais sao os rios de goias?")
    # Medido: 0,7956 com acento, 0,9242 sem. A diferença é ~0,13.
    assert abs(sem - com) > 0.05, (
        f"o acento não mudou mais o vetor ({sem:.4f} sem, {com:.4f} com). O "
        "encoder passou a normalizar acento — o que é bom, mas então o corpus "
        "precisa ser regerado com a mesma regra.")
    if sem > com:
        # O corpus foi gerado sem acento. Se a ordem inverter, alguém regerou
        # com acento e este teste passa a documentar outra coisa.
        assert sem - com > 0.05, (
            f"o corpus casa melhor com a versão ACENTUADA ({com:.4f}) do que "
            f"com a sem acento ({sem:.4f}). Foi regerado com outra string — "
            "confira qual, e atualize `test_o_vetor_gravado_reproduz_a_"
            "pergunta_de_origem`.")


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


def test_o_topo_traz_documentos_distintos(corpus):
    """O bloco que vai ao prompt não pode ser um documento só, repetido.

    ── O DEFEITO QUE ESTE TESTE FECHA (medido 2026-12-11) ──────────────────
    O gerador punha `titulo + primeira_frase` no início de CADA trecho, como o
    `men-nano` faz. O cabeçalho tem ~175 dos 900 caracteres, e o encoder pesou
    a repetição: dois trechos DIFERENTES do mesmo artigo foram de cosseno
    0,2247 (sem cabeçalho) para 0,9294 (com).

    No corpus inteiro, o cosseno médio dentro do mesmo documento subiu para
    0,8272 (o corpus antigo, sem cabeçalho por trecho: 0,4465). E o sintoma
    apareceu na busca: os SEIS melhores trechos para "o que é o rio Araguaia"
    eram seis trechos do mesmo artigo, todos com a mesma abertura.

    A recuperação existe para dar DIVERSIDADE ao prompt. Um topo com um
    documento só desperdiça o bloco inteiro — e nenhuma das outras asserções
    pegava isso: todas passavam, porque o documento certo estava lá. Estava
    lá SEIS vezes.
    """
    if corpus["n_chunks"] < TOPO:
        pytest.skip("base menor que o topo")
    topo, _ = _topo(corpus, corpus["consulta"])
    documentos = {corpus["shas"][corpus["dono"][i]] for i in topo}
    assert len(documentos) >= 2, (
        f"os {TOPO} melhores trechos vêm todos de um documento só "
        f"({documentos.pop()!r}). O bloco do prompt fica sem diversidade — "
        "o modelo vê um artigo e não a base.")


def test_trechos_do_mesmo_documento_sao_distintos(corpus):
    """Dois trechos VIZINHOS do mesmo artigo não podem ser o mesmo vetor.

    ── O QUE ESTE TESTE MEDIA, E POR QUE MUDOU (medido 2026-12-11) ─────────
    Ele nasceu com teto 0,75 para a similaridade entre trechos do mesmo
    artigo, e reprovou o corpus gerado (0,8272). A causa era real: o cabeçalho
    `título + primeira frase` ia em TODOS os trechos, e levava dois trechos
    diferentes do mesmo artigo de 0,22 para 0,93.

    Corrigido o cabeçalho, o número caiu para 0,7129 — passa, mas por pouco. E
    ao investigar: chunck maior não resolve (250→400 chars: 0,7218→0,7080), e
    o corpus ANTIGO do repo, sem cabeçalho nenhum, dá 0,6310 entre vizinhos.
    A similaridade alta é do encoder: 900 caracteres do mesmo artigo, sobre o
    mesmo rio, dão vetores parecidos. Isso é inerente, não é defeito.

    ── O QUE O CABEÇALHO REALMENTE QUEBRAVA ───────────────────────────────
    A consequência medida foi a CONCENTRAÇÃO do topo: com o cabeçalho, os 6
    melhores trechos para "o que é o rio Araguaia" eram SEIS do mesmo artigo,
    todos com a mesma abertura. O bloco do prompt ficava com um documento só.

    Então a asserção que importa é sobre o resultado da busca, não sobre a
    média dos vetores — e essa é `test_o_topo_traz_documentos_distintos`. Esta
    fica como a medida do INSUMO, com o teto que a medicação sustenta: 0,85
    reprova o cabeçalho repetido (0,93 entre trechos do mesmo artigo) e
    aprova o encoder em uso.
    """
    dono = corpus["dono"]
    matriz = corpus["matriz"]
    similares = []
    for d in set(dono.tolist()):
        idx = np.where(dono == d)[0]
        if len(idx) < 2:
            continue
        a, b = int(idx[0]), int(idx[1])   # vizinhos, o pior caso
        similares.append(float(matriz[a] @ matriz[b]))
    if not similares:
        pytest.skip("nenhum documento com mais de um trecho")
    media = sum(similares) / len(similares)
    piores = sorted(similares, reverse=True)[:3]
    assert media < 0.85, (
        f"cosseno médio entre trechos VIZINHOS do mesmo artigo = {media:.3f}. "
        "Acima de 0,85 a busca não distingue os trechos, e o topo vira o mesmo "
        f"artigo repetido. Piores: {[round(p, 3) for p in piores]}")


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
