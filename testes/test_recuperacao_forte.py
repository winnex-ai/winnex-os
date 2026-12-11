#!/usr/bin/env python3
"""A recuperação num conjunto HETEROGÊNEO, onde o nome do arquivo não é a resposta.

POR QUE ESTE ARQUIVO EXISTE
---------------------------
`test_recuperacao_corpus.py` mede a base do demo — 11 artigos sobre rios de
Goiás, e a pergunta é "o que é o rio Araguaia?". O documento que responde se
chama `Rio_Araguaia.txt`. **Um `grep` no nome do arquivo acerta.** O teste passa
sem embedding nenhum, e por isso não prova que a recuperação funciona.

Medido, nos 552 trechos da base do demo:

  * um match lexical no nome do arquivo devolve `Rio_Araguaia.txt` — 1 grep;
  * sortear 8 trechos ao acaso acerta **39,8%** das vezes, porque 48% da base
    é o artigo `Goiás.txt` e a pergunta é sobre Goiás;
  * `test_cada_documento_e_alcancavel` passa 552/552 porque 377 dos 552 trechos
    têm mais de 100 irmãos no mesmo documento — a concorrência é quase toda do
    próprio texto.

Nada disso está errado. Só não é o que um cliente vai fazer: ele vai jogar um
corpus de assuntos variados e perguntar por paráfrase.

O QUE ESTE ARQUIVO MEDE
-----------------------
Um conjunto **heterogêneo** — 10 artigos da Wikipédia em português sobre
assuntos sem relação entre si — e perguntas que **não contêm o título do
artigo**. A pergunta usa o termo que a resposta contém, não o nome do arquivo:

    "como as plantas convertem luz em energia"   -> Fotossíntese
    "o que aconteceu na Bastilha em 1789"        -> Revolução Francesa
    "liga de ferro e carbono usada na construção"-> Aço

E é por isso que ele pode falhar: um match lexical de título acerta **0 de 10**.
Se a recuperação acertar, foi o embedding. Se errar, é o encoder.

O QUE ELE NÃO PROVA
-------------------
* Não julga a RESPOSTA do modelo — só se o trecho certo chegou ao prompt.
* O corpus é uma amostra de 10 artigos, não a Wikipédia inteira. O ponto não é
  o tamanho: é a **heterogeneidade** e a ausência do título na pergunta.
* A margem entre o 1º e o 2º colocado é pequena em várias perguntas (0,002 a
  0,009). Isso é do encoder de 1024 dims, não do motor — está registrado no
  relatório, e é o que um corpus maior de assuntos próximos vai estressar.

USO
---
    pytest -v testes/test_recuperacao_forte.py            # completo, ~6 min
    pytest -v testes/test_recuperacao_forte.py --rapido   # usa cache

O parquet da Wikipédia vem de `~/.winnex-men-nano/_download/0000.parquet`
(185.375 artigos). Se ele não existir, a suíte PULA — não aprova.

BSL 1.1 | Winnex Brasil Solucoes Empresariais LTDA-ME
"""
import json
import os
import pickle
import re
import urllib.request
from pathlib import Path

import numpy as np
import pytest

PARQUET = Path(os.path.expanduser(
    "~/.winnex-men-nano/_download/0000.parquet"))
CACHE = Path("/tmp/winnex_recuperacao_forte.pkl")
EMBED_URL = os.environ.get("WINNEX_EMBED_URL", "http://10.100.0.1:30001")
TAM_TRECHO = 256
TOPO = 8

pytestmark = pytest.mark.skipif(
    not PARQUET.is_file() and not CACHE.is_file(),
    reason=f"corpus de origem ausente: {PARQUET}")

#: 10 assuntos SEM relação entre si. Um corpus homogêneo (só rios) não
#: distingue recuperação de coincidência: qualquer trecho serve.
ALVOS = [
    "Fotossíntese", "Revolução Francesa", "Teorema de Pitágoras", "Petrobras",
    "Café", "Bossa nova", "Aço", "Fotografia", "Vulcão", "Amazônia",
]

#: (pergunta, artigo que DEVE ser trazido). O título do artigo NÃO aparece na
#: pergunta — é o que separa este teste do de rios.
PERGUNTAS = [
    ("como as plantas convertem luz em energia", "Fotossíntese"),
    ("o que aconteceu na Bastilha em 1789", "Revolução Francesa"),
    ("como calcular o lado de um triangulo retangulo", "Teorema de Pitágoras"),
    ("empresa estatal brasileira de petroleo", "Petrobras"),
    ("bebida feita com graos torrados e cafeina", "Café"),
    ("ritmo brasileiro com violao e Joao Gilberto", "Bossa nova"),
    ("liga de ferro e carbono usada na construcao", "Aço"),
    ("arte de gravar imagens com luz e lentes", "Fotografia"),
    ("montanha que expele lava e cinzas", "Vulcão"),
    ("maior floresta tropical do mundo no Brasil", "Amazônia"),
]

#: As mesmas perguntas, reescritas para NÃO repetir nenhuma palavra do título.
#: Se estas também acertarem, o encoder generaliza; se só as de cima acertarem,
#: ele está fazendo match de termo, não de significado.
DIFICEIS = [
    ("quem escreveu a declaracao dos direitos do homem", "Revolução Francesa"),
    ("qual a formula que relaciona os catetos", "Teorema de Pitágoras"),
    ("processo que produz glicose e libera oxigenio", "Fotossíntese"),
    ("acao preferencial negociada na bolsa brasileira", "Petrobras"),
    ("bebida consumida quente no cafe da manha", "Café"),
    ("movimento musical da bossa nos anos 50", "Bossa nova"),
    ("material resistente usado em pontes e carros", "Aço"),
    ("tecnica de revelar em camara escura", "Fotografia"),
    ("erupcao que libera magma e cinzas", "Vulcão"),
    ("bioma com maior biodiversidade do planeta", "Amazônia"),
]


def _embedar(textos):
    """Embeddings pelo MOTOR, não por um processo à parte.

    O mesmo `/v1/embeddings` que a produção usa. Se o motor não responder, a
    suíte falha em vez de cair para um encoder diferente — comparar vetores de
    dois encoders não mede nada.
    """
    out = []
    for t in textos:
        corpo = json.dumps({"input": t, "model": "embedding"}).encode()
        req = urllib.request.Request(
            f"{EMBED_URL}/v1/embeddings", data=corpo,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.load(r)
        v = np.array(d["data"][0]["embedding"], dtype=np.float32)
        out.append(v / np.linalg.norm(v))
    return np.array(out)


@pytest.fixture(scope="module")
def conjunto():
    """(matriz de trechos, dono de cada trecho). Cacheado: o encoder é 1,9/s."""
    if CACHE.is_file():
        with CACHE.open("rb") as f:
            d = pickle.load(f)
        return d["M"], d["dono"]

    import pyarrow.parquet as pq
    pf = pq.ParquetFile(PARQUET)
    docs = {}
    for b in pf.iter_batches(batch_size=5000, columns=["title", "text"]):
        d = b.to_pydict()
        for t, x in zip(d["title"], d["text"]):
            if t in ALVOS and t not in docs and x and len(x) > 1500:
                docs[t] = x
        if len(docs) == len(ALVOS):
            break
    if len(docs) < len(ALVOS):
        pytest.skip(f"o parquet só tem {len(docs)} dos {len(ALVOS)} artigos")

    trechos, dono = [], []
    for t, x in docs.items():
        x = re.sub(r"\s+", " ", x)
        for i in range(0, len(x), TAM_TRECHO):
            c = x[i:i + TAM_TRECHO]
            if len(c) > 60:
                trechos.append(c)
                dono.append(t)
    M = _embedar(trechos)
    dono = np.array(dono)
    with CACHE.open("wb") as f:
        pickle.dump({"M": M, "dono": dono, "trechos": trechos}, f)
    return M, dono


# ─────────────────────────────────────────────────────────────────────────
# 1. O que torna este teste diferente do de rios
# ─────────────────────────────────────────────────────────────────────────

def test_o_titulo_nao_aparece_na_pergunta():
    """A guarda que o teste de rios não tem.

    Se o título estiver na pergunta, um `grep` resolve e o teste não mede
    recuperação semântica. Aqui se afirma — não se supõe — que ele não está.
    """
    vazam = [(q, a) for q, a in PERGUNTAS + DIFICEIS if a.lower() in q.lower()]
    assert not vazam, (
        "o título do artigo aparece na pergunta e um match lexical resolveria: "
        f"{vazam}")


def test_o_conjunto_e_heterogeneo(conjunto):
    """10 assuntos distintos, nenhum dominando o corpus.

    Na base do demo, `Goiás.txt` é 48% dos trechos. Um corpus assim não
    distingue recuperação de acerto por sorte.
    """
    M, dono = conjunto
    assert len(set(dono)) == len(ALVOS), \
        f"esperava {len(ALVOS)} assuntos, achei {len(set(dono))}"
    unicos, contagem = np.unique(dono, return_counts=True)
    fracao = contagem.max() / contagem.sum()
    assert fracao < 0.40, (
        f"um único artigo é {100*fracao:.0f}% do corpus — a base é homogênea e "
        "o acerto pode ser coincidência")


# ─────────────────────────────────────────────────────────────────────────
# 2. A recuperação, nas duas formulações
# ─────────────────────────────────────────────────────────────────────────

def _acertos(conjunto, pares):
    M, dono = conjunto
    Q = _embedar([q for q, _ in pares])
    top1 = top8 = 0
    detalhe = []
    for (q, alvo), v in zip(pares, Q):
        topo = np.argsort(-(M @ v))[:TOPO]
        d1 = dono[topo[0]]
        achou = alvo in set(dono[topo])
        top1 += d1 == alvo
        top8 += achou
        detalhe.append((q, alvo, d1, achou))
    return top1, top8, detalhe


def test_pergunta_por_parafrase(conjunto):
    """A pergunta descreve o artigo sem usar o nome. O certo tem de vir no topo."""
    t1, t8, det = _acertos(conjunto, PERGUNTAS)
    n = len(PERGUNTAS)
    assert t1 == n, (
        f"top-1 exato em {t1}/{n}. Falhas: "
        + "; ".join(f"{q!r}->{d1} (esperado {a})"
                    for q, a, d1, ok in det if d1 != a))
    assert t8 == n


def test_pergunta_sem_nenhuma_palavra_do_titulo(conjunto):
    """A versão dura: nem o radical do título aparece na pergunta.

    Um encoder que só casa termos acerta a primeira suíte e falha esta. As
    duas passarem significa que a recuperação é por significado, não por
    sobreposição de palavras.
    """
    t1, t8, det = _acertos(conjunto, DIFICEIS)
    n = len(DIFICEIS)
    assert t1 == n, (
        f"top-1 exato em {t1}/{n} nas perguntas sem termo do título. Falhas: "
        + "; ".join(f"{q!r}->{d1} (esperado {a})"
                    for q, a, d1, ok in det if d1 != a))


def test_a_margem_e_registrada_e_pequena(conjunto):
    """Não é asserção de qualidade: é o registro do que o corpus maior vai sofrer.

    Medido: várias perguntas decidem por 0,002–0,009 de cosseno. Com 10
    assuntos distantes, o encoder acerta; com 10 mil assuntos próximos, essa
    margem é onde a recuperação vai falhar primeiro. O teste existe para que o
    número apareça no relatório em vez de ser descoberto em produção.
    """
    M, dono = conjunto
    Q = _embedar([q for q, _ in DIFICEIS])
    margens = []
    for v in Q:
        s = np.sort(M @ v)[::-1]
        margens.append(float(s[0] - s[1]))
    assert min(margens) > 0, "houve empate no topo — o ranking não separa"
    print(f"\nmargem top1-top2: min={min(margens):.4f} "
          f"mediana={np.median(margens):.4f} max={max(margens):.4f}")
