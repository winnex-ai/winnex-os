"""End-to-end tests on a synthetic corpus — no claude-mem install required."""

from __future__ import annotations

import json

import numpy as np
import pytest

from winnex_claude_men.sources import Doc
from winnex_claude_men.store import Store


class FakeEmbedder:
    """Deterministic bag-of-words embedder so tests never touch a GPU."""

    model_id = "fake"
    dim = 64

    _VOCAB = ("alpha", "beta", "gamma", "delta", "tracer", "madhava", "bench", "recall")

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        words = text.lower().replace(",", " ").split()
        for w in words:
            if w in self._VOCAB:
                v[self._VOCAB.index(w)] += 1.0
            else:
                v[hash(w) % self.dim] += 0.5
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_documents(self, texts, batch_size=None):
        return np.stack([self._vec(t) for t in texts])

    def encode_query(self, text):
        return self._vec(text)


@pytest.fixture()
def store(tmp_path):
    docs = [
        Doc(id=f"d{i}", text=t, source="t", meta={"date": f"2026-01-{i + 1:02d}"})
        for i, t in enumerate(
            [
                "alpha beta gamma",
                "delta tracer audit",
                "madhava bench recall",
                "alpha delta tracer",
                "gamma beta madhava",
            ]
        )
    ]
    s = Store(tmp_path / "index")
    s.build(docs, embedder=FakeEmbedder(), verbose=False)
    return s


def test_roundtrip_persistence(store):
    """A rebuilt Store off disk gives the same answers as the one in memory."""
    reloaded = Store(store.dir, vault=store.vault)
    reloaded.manifest = store.manifest
    reloaded.docs = reloaded._read_docs()
    reloaded.engine = reloaded._make_engine(reloaded._vectors())
    reloaded.embedder = FakeEmbedder()

    before = store.search("alpha beta", k=2, prove=False)
    after = reloaded.search("alpha beta", k=2, prove=False)
    assert [h["id"] for h in before["hits"]] == [h["id"] for h in after["hits"]]
    assert after["hits"][0]["text"] == "alpha beta gamma"


def test_search_returns_k_and_is_ordered(store):
    out = store.search("alpha beta gamma", k=3, prove=False)
    assert len(out["hits"]) == 3
    scores = [h["score"] for h in out["hits"]]
    assert scores == sorted(scores, reverse=True)
    assert out["hits"][0]["text"] == "alpha beta gamma"


def test_proof_is_reported_and_honest(store):
    out = store.search("tracer audit", k=2, prove=True)
    scope = out["scope"]
    assert scope["bound_violations"] == 0
    assert scope["topk_proven"] is True
    assert scope["topk_id_overlap"] == 1.0
    assert "score >=" in scope["claim"]


def test_hits_are_json_safe(store):
    import json

    out = store.search("madhava", k=2)
    assert json.loads(json.dumps(out))  # would raise on a dataclass


def test_empty_build_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        Store(tmp_path / "x").build([], embedder=FakeEmbedder(), verbose=False)


def test_load_without_index_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        Store(tmp_path / "missing").load()


# ---------------------------------------------------------------------------
# A PROVA MENTIA ACIMA DO TETO DO MOTOR (MEDIDO 2026-12-02)
# ---------------------------------------------------------------------------
def test_k_acima_do_teto_do_motor_e_recusado(tmp_path):
    """k=20 num motor que entrega 16 devolvia 16 hits e `topk_proven: true`.

    MEDIDO no índice real de 02/12:

        k=16  hits=16  topk_proven=True   (correto)
        k=20  hits=16  topk_proven=True   (mentira: faltaram 4)
        k=40  hits=16  topk_proven=True   (mentira: faltaram 24)

    A causa era `_prove` indexar `scores[order[k-1]]` com o k PEDIDO: com 16
    candidatos e k=20, o "k-ésimo" passava a ser o 20º melhor do corpus, e a
    comparação virava trivialmente verdadeira. Um campo chamado `topk_proven`
    com `true` num resultado incompleto é a pior classe deste arquivo — quem
    lê o campo não tem como saber que faltou um terço.
    """
    from winnex_claude_men.store import Store

    n = 40
    docs = [
        Doc(id=f"d{i}", text=t, source="t", meta={})
        for i, t in enumerate(
            [f"alpha beta gamma {j}" for j in range(n // 2)]
            + [f"delta tracer {j}" for j in range(n // 2)]
        )
    ]
    s = Store(tmp_path / "index")
    s.build(docs, embedder=FakeEmbedder(), verbose=False)

    # 1) A BUSCA RECUSA. k=40 num motor que entrega 16 não pode virar sucesso.
    with pytest.raises(RuntimeError, match="não consegue provar"):
        s.search("alpha beta gamma", k=40, prove=True)

    # 2) E A PROVA, SOZINHA, NÃO CERTIFICA O QUE NÃO RECEBEU.
    #
    # Este é o defeito de verdade, e ele é independente do (1): quem chama
    # `_prove` com o k errado recebia `true`. Aqui `cand` é o top-16 REAL — o
    # que o motor devolve —, e a prova tem de certificar 16, não o k pedido.
    qv = np.asarray(s._query_vector("alpha beta gamma"), dtype=np.float32)
    scores = s._exact_scores(qv)
    cand = [int(i) for i in np.argsort(-scores)[:16]]

    ok = s._prove(qv, cand, 16)
    assert ok["topk_proven"] is True, "o top-16 exato tem de provar"
    assert ok["k_entregue"] == 16

    pedido_maior = s._prove(qv, cand, 30)
    assert pedido_maior["k_pedido"] == 30
    assert pedido_maior["k_entregue"] <= 16, (
        "a prova não pode dizer que certificou 30 entregando 16 — era exatamente "
        "essa a mentira: com k=30 o 'k-ésimo' virava o 30º do corpus, abaixo do "
        "16º devolvido, e a comparação ficava trivialmente verdadeira"
    )
    # NOTA: não se afirma aqui que `kth_score` do pedido maior é MENOR que o do
    # 16 — no corpus sintético há dezenas de documentos com score idêntico, e a
    # asserção falhava por empate, não por defeito. O que separa os dois casos é
    # `k_entregue`, que é o campo que faltava.


def test_prova_declara_o_k_pedido_e_o_entregue(store):
    """Sem os dois campos, `proven: true` sobre 16 de 20 era indistinguível."""
    scope = store.search("alpha beta", k=2, prove=True)["scope"]
    assert scope["k_pedido"] == 2
    assert scope["k_entregue"] == 2
    # e nunca menor que o pedido quando a busca é aceita
    assert scope["k_entregue"] == scope["k_pedido"]


def test_warmup_deixa_o_motor_pronto_para_a_primeira_busca(tmp_path):
    """A PRIMEIRA busca de um motor recém-criado erra o top-K.

    MEDIDO 2026-12-02 no índice real (5.641 docs), comparando por SCORE — que
    é a definição que a própria prova usa, "todo devolvido pontua >= o k-ésimo
    exato", e não por id, porque o corpus tem duplicatas exatas:

        motor novo, 1a busca, k=10   16/32 corretas
        depois de UMA busca          sempre correta (medido até 8 warmups)

    O padrão depende do estado do kernel JIT do SpeedEngine, não da consulta.
    `load()` sempre chamou `warmup()` antes da primeira pergunta real, e é por
    isso que isto nunca apareceu em produção — aparece para quem usa o motor
    sem passar por `load()`, como fez o diagnóstico de 02/12, que criou o
    motor à mão, pediu k=60 contra 5.641 documentos, recebeu 16 índices do
    topo do corpus e leu o resultado como "a memória colapsou".

    ── E O TESTE JÁ ERROU UMA VEZ, AQUI, ANTES DE PASSAR ────────────────────
    A primeira versão comparava CONJUNTOS DE ID. Ela falhava sempre, até com
    o motor quente, porque o corpus sintético tem quatro documentos com score
    idêntico (0,9607) — conjunto de id é um critério mais forte que a garantia
    que o código promete, e o teste cobrava do `warmup` algo que nem a prova
    afirma. Comparar por score é o critério certo, e é o da prova.
    """
    import numpy as np

    from winnex_claude_men.store import Store

    docs = [
        Doc(id=f"d{i}", text=t, source="t", meta={})
        for i, t in enumerate(
            [f"alpha beta gamma {i}" for i in range(30)]
            + [f"delta tracer {i}" for i in range(30)]
        )
    ]
    s = Store(tmp_path / "index")
    s.build(docs, embedder=FakeEmbedder(), verbose=False)

    qv = np.asarray(s._query_vector("alpha beta gamma"), dtype=np.float32)
    cos = s._vectors() @ qv
    kth = float(np.sort(cos)[-3])  # o 3º melhor score do corpus

    def pior_devolvido() -> float:
        r = s.engine.search(qv, k=3)
        idx = [int(i) for i in np.asarray(r.indices).ravel()]
        return min(float(cos[i]) for i in idx)

    s.warmup()  # é o que o `load()` faz
    for _ in range(5):
        assert pior_devolvido() >= kth - 1e-5, (
            "depois do warmup nenhum devolvido pode pontuar abaixo do k-ésimo exato"
        )


# ---------------------------------------------------------------------------
# A RECUSA MORA EM QUEM ESCREVE, NÃO EM QUEM CHAMA (MEDIDO 2026-12-02)
# ---------------------------------------------------------------------------
def test_build_recusa_um_corpus_menor_que_o_indice(tmp_path):
    """O caso real: 5.641 documentos trocados por 337, com código de saída 0.

    A guarda que o CLI ganhou em 02/12 não bastava — ela mora em QUEM CHAMA
    (`cmd_build`) e a destruição mora em QUEM ESCREVE (`Store.build`). Às 14:08
    daquele dia um `python -` qualquer reconstruía o índice lendo documentos
    de um pipe: não chamava `cmd_build`, não passava pela guarda, e teria
    escrito por cima do índice do mesmo jeito.

    Este teste chama `Store.build` DIRETO, sem CLI nenhum. É essa a diferença
    entre um teste de intenção e um teste de comportamento.
    """
    from winnex_claude_men.store import MANIFEST_FILE, Store

    index = tmp_path / "index"
    index.mkdir(parents=True)
    (index / MANIFEST_FILE).write_text(json.dumps({"count": 5641, "dim": 64}))
    docs = [Doc(id=f"d{i}", text=f"alpha {i}", source="t", meta={}) for i in range(337)]

    with pytest.raises(RuntimeError, match="APAGA 5304 documentos"):
        Store(index).build(docs, embedder=FakeEmbedder(), verbose=False)

    # e o índice antigo continua lá, intocado
    assert json.loads((index / MANIFEST_FILE).read_text())["count"] == 5641
    assert not (index / "docs.enc").exists(), "nada pode ter sido escrito antes da recusa"


def test_a_recusa_acontece_antes_de_embeddar(tmp_path):
    """Recusar depois de pagar o embed seria descobrir no fim que ia destruir.

    Em 02/12 o processo gastou mais de uma hora re-embedando 5.641 documentos
    antes de trocá-los por 337. Uma recusa que chega depois do custo é metade
    de uma recusa: o usuário perde o tempo E a memória.
    """
    from winnex_claude_men.store import MANIFEST_FILE, Store

    index = tmp_path / "index"
    index.mkdir(parents=True)
    (index / MANIFEST_FILE).write_text(json.dumps({"count": 5641, "dim": 64}))

    class _Contado(FakeEmbedder):
        chamadas = 0

        def encode_documents(self, texts, batch_size=None):
            _Contado.chamadas += len(texts)
            return super().encode_documents(texts, batch_size=batch_size)

    docs = [Doc(id=f"d{i}", text=f"alpha {i}", source="t", meta={}) for i in range(10)]
    with pytest.raises(RuntimeError):
        Store(index).build(docs, embedder=_Contado(), verbose=False)
    assert _Contado.chamadas == 0, "a guarda tem de custar zero quando o corpus está errado"


def test_force_permite_encolher_de_proposito(tmp_path):
    """Quem sabe o que está fazendo precisa de uma saída — e só ela."""
    from winnex_claude_men.store import MANIFEST_FILE, Store

    index = tmp_path / "index"
    index.mkdir(parents=True)
    (index / MANIFEST_FILE).write_text(json.dumps({"count": 100, "dim": 64}))
    docs = [Doc(id=f"d{i}", text=f"alpha {i}", source="t", meta={}) for i in range(10)]

    s = Store(index)
    s.build(docs, embedder=FakeEmbedder(), verbose=False, force=True)
    assert json.loads((index / MANIFEST_FILE).read_text())["count"] == 10


def test_build_from_vectors_tambem_e_guardado(tmp_path):
    """O outro caminho que escreve o índice não pode ter a guarda esquecida."""
    import numpy as np

    from winnex_claude_men.store import MANIFEST_FILE, Store

    index = tmp_path / "index"
    index.mkdir(parents=True)
    (index / MANIFEST_FILE).write_text(json.dumps({"count": 5641, "dim": 64}))
    docs = [Doc(id=f"d{i}", text=f"alpha {i}", source="t", meta={}) for i in range(10)]
    vecs = np.zeros((10, 64), dtype=np.float32)

    with pytest.raises(RuntimeError, match="APAGA 5631 documentos"):
        Store(index).build_from_vectors(docs, vecs, verbose=False)


def test_a_recusa_vai_para_o_ledger_de_recibos(tmp_path):
    """Recusar sem registrar deixa de fora o caso em que o registro importa.

    Em 02/12 alguém tentou reconstruir o índice, viu um erro, e não havia onde
    perguntar depois "quantas vezes isto já foi tentado, e com quantos
    documentos?". O recibo responde isso — e ele NÃO vai para
    `aar/receipts.jsonl`, que é a cadeia encadeada por hash das BUSCAS: um
    evento de índice ali faria `verify()` tropeçar num registro que não é uma
    busca.
    """
    from winnex_claude_men.store import MANIFEST_FILE, Store

    index = tmp_path / "index"
    index.mkdir(parents=True)
    (index / MANIFEST_FILE).write_text(json.dumps({"count": 5641, "dim": 64}))
    docs = [Doc(id=f"d{i}", text=f"alpha {i}", source="t", meta={}) for i in range(337)]

    with pytest.raises(RuntimeError):
        Store(index).build(docs, embedder=FakeEmbedder(), verbose=False)

    ledger = tmp_path / "aar" / "recibos.index.jsonl"
    assert ledger.exists(), "a recusa precisa deixar rastro consultável"
    linhas = [json.loads(l) for l in ledger.read_text().splitlines() if l.strip()]
    assert len(linhas) == 1
    r = linhas[0]
    assert r["evento"] == "recusa-encolhimento"
    assert r["documentos_pedidos"] == 337
    assert r["documentos_atuais"] == 5641
    assert r["perderia"] == 5304
    # o caminho que NÃO pode ser usado
    assert not (tmp_path / "aar" / "receipts.jsonl").exists(), (
        "a cadeia de auditoria das buscas não é o lugar de um evento de índice"
    )


def test_ledger_indisponivel_nao_vira_permissao_de_destruir(tmp_path):
    """Um problema de log não pode desligar o impedimento.

    O `try/except OSError` em volta da escrita do ledger existe para que um
    disco cheio não transforme "não consegui registrar" em "então apaga". Este
    teste força exatamente essa falha — e só ela: um `monkeypatch` em
    `Path.open` quebraria também a leitura do manifest, e o teste passaria a
    provar outra coisa.
    """
    import builtins
    import io

    from winnex_claude_men.store import MANIFEST_FILE, Store

    index = tmp_path / "index"
    index.mkdir(parents=True)
    (index / MANIFEST_FILE).write_text(json.dumps({"count": 5641, "dim": 64}))
    docs = [Doc(id=f"d{i}", text=f"alpha {i}", source="t", meta={}) for i in range(337)]

    real_open = io.open

    def _falha_no_ledger(arquivo, *a, **k):
        if "recibos.index" in str(arquivo):
            raise OSError("disco cheio")
        return real_open(arquivo, *a, **k)

    import pathlib

    s = Store(index)
    original = pathlib.Path.open
    pathlib.Path.open = lambda self, *a, **k: (
        _falha_no_ledger(self, *a, **k) if "recibos.index" in str(self)
        else original(self, *a, **k)
    )
    try:
        with pytest.raises(RuntimeError, match="APAGA 5304"):
            s.build(docs, embedder=FakeEmbedder(), verbose=False)
    finally:
        pathlib.Path.open = original
    assert builtins  # mantém o import explícito de que nada do builtins foi trocado
