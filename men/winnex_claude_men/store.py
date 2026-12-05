"""The index: embed once, search with Madhava, answer with a scope certificate."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import redact as redaction
from . import relevance
from .crypto import Vault, harden_dir
from .embedder import Embedder
from .sources import Doc

INDEX_VERSION = 2
VECTORS_FILE = "vectors.enc"
DOCS_FILE = "docs.enc"
MANIFEST_FILE = "manifest.json"


@dataclass
class Hit:
    id: str
    text: str
    source: str
    score: float
    meta: dict
    weight: float = 1.0
    cosine: float = 0.0


def default_index_dir() -> Path:
    import os

    return Path(os.environ.get("WNNX_MEN_HOME", "~/.winnex-men")).expanduser() / "index"


class Store:
    def __init__(
        self,
        index_dir: Path | str | None = None,
        vault: Vault | None = None,
        policy: str = "neutral",
    ):
        self.dir = Path(index_dir) if index_dir else default_index_dir()
        self.docs: list[Doc] = []
        self.engine = None
        self.embedder: Embedder | None = None
        self.manifest: dict = {}
        self.vault = vault or Vault()
        self._vec_cache = None
        self._qv_cache: tuple | None = None
        self._proof_vecs = None
        self._scores_cache = None
        self.policy_name = policy
        self.policy = relevance.get_policy(policy)

    # ---------------------------------------------------------------- build
    def merge_documents(
        self,
        docs: list[Doc],
        *,
        embedder: Embedder | None = None,
        verbose: bool = True,
    ) -> dict:
        """Add documents to the existing index without re-embedding the corpus.

        De-duplicates by *text*, not by id. That distinction mattered: measured
        2026-11-10, the transcripts yielded 1.025 human prompts, but 804 of them
        were already indexed from the claude-mem database under a different id
        scheme (`prompt:NNN` vs `prompt:tx:SESSION:HASH`). De-duplicating by id
        would have added 1.025 near-copies; de-duplicating by content added the
        221 that were genuinely absent.

        The 200-character prefix is the identity, because two memories that
        agree for 200 characters are the same memory for retrieval purposes,
        and a resumed session re-emits its prompt with a different suffix.

        Existing documents keep their positions, so the stored matrix stays
        aligned; only the new rows are appended.
        """
        if not docs:
            return self.manifest

        seen = {d.text.strip()[:200] for d in self.docs}
        fresh: list[Doc] = []
        for d in docs:
            key = d.text.strip()[:200]
            if not key or key in seen:
                continue
            seen.add(key)
            fresh.append(d)

        if not fresh:
            if verbose:
                print("nothing new — every document is already indexed")
            return self.manifest

        if verbose:
            print(f"merging {len(fresh)} new documents into {len(self.docs)} existing")

        emb = embedder or self.embedder or Embedder(model=self.manifest.get("model"))
        new_vecs = emb.encode_documents([d.text for d in fresh])
        old = np.asarray(self._vectors(), dtype=np.float32)
        merged = np.vstack([old, np.asarray(new_vecs, dtype=np.float32)])

        self.embedder = emb
        manifest = self.build_from_vectors(self.docs + fresh, merged, verbose=verbose)
        manifest["merged_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        manifest["merged_added"] = len(fresh)
        (self.dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2))
        os.chmod(self.dir / MANIFEST_FILE, 0o600)
        return manifest

    def _backup_index(self) -> Path | None:
        """Copy the current index aside before it is overwritten.

        Written after a real data loss (2026-11-10): calling `memory_build`
        against a corpus of 4.842 documents replaced them with the 377 that
        were recoverable, and the previous index was gone. The index is not
        reconstructible when its source database has been deleted, so
        "overwrite" here means "destroy".

        One generation is kept (`index.bak-<timestamp>`), rotated. Cheap: the
        corpus is a few tens of MB, and a rebuild is minutes of GPU. Not
        Restic, not a snapshot — the point is that a mistake is recoverable
        without having to remember.
        """
        import shutil
        import time as _time

        if not (self.dir / MANIFEST_FILE).exists():
            return None
        target = self.dir.with_name(f"index.bak-{_time.strftime('%Y%m%d-%H%M%S')}")
        try:
            shutil.copytree(self.dir, target)
            return target
        except OSError:
            return None

    def _guarda_de_encolhimento(self, novo: int, origem: str, *,
                            force: bool = False) -> None:
        """Recusa reescrever o índice por um corpus menor que o atual.

        ── O COMENTÁRIO DO `_backup_index` NÃO IMPEDE NADA; ESTA RECUSA IMPEDE ─

        MEDIDO 2026-12-02: `men build --transcripts` nesta máquina produziu 337
        documentos e APAGOU um índice de 5.641. O código de saída foi 0 e a
        mensagem de sucesso foi impressa — o pior tipo de falha, porque o
        índice anterior já tinha sido sobrescrito quando alguém foi conferir.

        O `cmd_build` ganhou uma guarda equivalente hoje, no CLI. Ela não basta,
        e o motivo é estrutural: a guarda mora em QUEM CHAMA, e a destruição
        mora em QUEM ESCREVE. Qualquer outro caminho — `add()`, um script, uma
        sessão que constrói o `Store` à mão, um processo reparado à mão, como o
        que rodava em 02/12 às 14:08 lendo de um pipe — passa por aqui e não
        passa pelo CLI. Guarda no chamador protege contra um chamador.

        `_backup_index` já copia a geração anterior, e isso é a rede de
        segurança. Isto aqui é o impedimento: um corpus menor que o atual é
        quase sempre uma FONTE que sumiu, e a perda é permanente porque a fonte
        não é reconstruível (`claude-mem.db` não existe mais nesta máquina).

        `force=True` é a saída honesta para quem sabe o que está fazendo.
        """
        anterior = 0
        try:
            anterior = int((self.manifest or {}).get("count") or 0)
        except (TypeError, ValueError, AttributeError):
            anterior = 0
        if not anterior and (self.dir / MANIFEST_FILE).exists():
            try:
                anterior = int(json.loads((self.dir / MANIFEST_FILE).read_text()).get("count") or 0)
            except (OSError, ValueError, AttributeError):
                anterior = 0
        if not anterior or novo >= anterior or force:
            return

        # ── A RECUSA ENTRA NO MESMO LEDGER QUE OS RECIBOS DA BUSCA ─────────
        #
        # Recusar sem registrar deixa de fora justamente o caso em que o
        # registro importa: em 02/12 alguém tentou reconstruir o índice, viu
        # uma mensagem de erro, e não havia onde perguntar depois "quantas
        # vezes isto já foi tentado, e com quantos documentos?".
        #
        # Vai para `aar/recibos.index.jsonl` e não para `receipts.jsonl`: o
        # segundo é a CADEIA de auditoria das buscas, encadeada por hash, e
        # `verify()` a percorre inteira esperando recibos de busca. Enfiar um
        # evento de índice ali faria a verificação de cadeia tropeçar num
        # registro que não é uma busca — o tipo errado no arquivo errado, que
        # é a §"o dono de um número é um só".
        try:
            caminho = self.dir.parent / "aar" / "recibos.index.jsonl"
            caminho.parent.mkdir(parents=True, exist_ok=True)
            with caminho.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "evento": "recusa-encolhimento",
                    "origem": origem,
                    "indice": str(self.dir),
                    "documentos_pedidos": int(novo),
                    "documentos_atuais": int(anterior),
                    "perderia": int(anterior - novo),
                }, ensure_ascii=False) + "\n")
        except OSError:
            # Registrar é útil, não é condição para recusar. O impedimento
            # acontece mesmo que o disco do ledger esteja cheio — inverter
            # isto faria um problema de log virar permissão de destruir.
            pass

        raise RuntimeError(
            f"a reconstrução ({origem}) tem {novo} documentos e o índice atual "
            f"tem {anterior}.\n"
            f"Reconstruir assim APAGA {anterior - novo} documentos, e a fonte "
            f"pode não existir mais.\n"
            f"Confira as fontes e, se a redução for mesmo intencional, repita "
            f"com `--force`."
        )

    def build(
        self,
        docs: list[Doc],
        *,
        embedder: Embedder | None = None,
        model: str | None = None,
        policy: str | None = None,
        verbose: bool = True,
        force: bool = False,
    ) -> dict:
        if not docs:
            raise ValueError("no documents to index")
        # ANTES de carregar o embedder e ANTES de qualquer embed: a recusa tem
        # de custar zero quando o corpus está errado. Em 02/12 o processo
        # gastou >1 h re-embedando 5.641 documentos antes de descobrir que ia
        # trocá-los por 337 — se tivesse descoberto no fim, teria sido pior.
        self._guarda_de_encolhimento(len(docs), "build", force=force)
        self.embedder = embedder or Embedder(model=model)
        self.policy = relevance.get_policy(policy if policy is not None else self.policy_name)

        t0 = time.time()
        # The index is always built from unweighted, unit-norm vectors. Weighting
        # here was measured to break the engine's guarantee (the Cauchy-Schwarz
        # bound assumes unit norm), so relevance is applied at query time and
        # certified instead. See relevance.py for the experiment and the numbers.
        vecs = self.embedder.encode_documents([d.text for d in docs])
        embed_s = time.time() - t0

        # Keep the previous index before replacing it. A rebuild that finds a
        # smaller corpus is the dangerous case: `memory_build` against a source
        # database that has gone away happily writes 377 documents over 4.842
        # and reports success. Measured once, on this machine.
        backup = self._backup_index()
        if backup is not None and verbose:
            print(f"previous index backed up to {backup}")

        t0 = time.time()
        self.engine = self._make_engine(vecs)
        engine_s = time.time() - t0

        self.docs = docs
        harden_dir(self.dir)
        self._write_vectors(vecs)
        self._write_docs(docs)

        return self._write_manifest(docs, vecs, embed_s, engine_s, verbose=verbose)

    def build_from_vectors(
        self,
        docs: list[Doc],
        vecs: np.ndarray,
        *,
        verbose: bool = True,
        force: bool = False,
    ) -> dict:
        """Rebuild the index from vectors that are already computed.

        The daemon's incremental fold needs this: it embeds only the new
        documents and stacks them onto the stored matrix. Re-embedding 4.8k
        documents to add one cost ~46 s of GPU every five minutes, and the
        embedder loaded to do it was never released — the measured 4.6 GB the
        idle observer held.

        `docs` and `vecs` must be aligned (index i is document i). The
        manifest is rewritten with the same fingerprint rule, so a fold and a
        full rebuild are indistinguishable afterwards.
        """
        if len(docs) != len(vecs):
            raise ValueError(f"{len(docs)} docs but {len(vecs)} vectors — they must be aligned")
        if not docs:
            raise ValueError("no documents to index")
        # Mesma guarda do `build`: este caminho também sobrescreve o índice em
        # disco, e o corpus que ele substitui pode não ser regenerável.
        self._guarda_de_encolhimento(len(docs), "build_from_vectors", force=force)
        # Same guard as `build`: this path also overwrites the index on disk,
        # and the corpus it replaces may not be regenerable.
        backup = self._backup_index()
        if backup is not None and verbose:
            print(f"previous index backed up to {backup}")
        self.docs = docs
        harden_dir(self.dir)
        self.engine = self._make_engine(np.asarray(vecs, dtype=np.float32))
        self._write_vectors(np.asarray(vecs, dtype=np.float32))
        self._write_docs(docs)
        return self._write_manifest(docs, vecs, 0.0, 0.0, verbose=verbose)

    def _write_manifest(
        self,
        docs: list[Doc],
        vecs: np.ndarray,
        embed_s: float,
        engine_s: float,
        *,
        verbose: bool,
    ) -> dict:
        """Write manifest.json and return it. Shared by build and build_from_vectors."""

        # How many credentials live in the memory. Counted, never stored in
        # clear: this is what lets the user decide to rotate them.
        secret_count = sum(sum(redaction.scan(d.text).values()) for d in docs)
        docs_with_secrets = sum(1 for d in docs if redaction.scan(d.text))

        self.manifest = {
            "index_version": INDEX_VERSION,
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model": self.embedder.model_id if self.embedder else self.manifest.get("model", ""),
            "dim": int(vecs.shape[1]),
            "count": len(docs),
            "sources": _count_by(docs, "source"),
            "fingerprint": _fingerprint(docs),
            "embed_seconds": round(embed_s, 1),
            "engine_seconds": round(engine_s, 2),
            "encrypted_at_rest": True,
            "documents_containing_secrets": docs_with_secrets,
            "secret_occurrences": secret_count,
            "relevance": relevance.describe(self.policy, [d.source for d in docs]),
        }
        (self.dir / MANIFEST_FILE).write_text(json.dumps(self.manifest, indent=2))
        os.chmod(self.dir / MANIFEST_FILE, 0o600)
        if verbose:
            print(
                f"indexed {len(docs)} docs · dim {self.manifest['dim']} · "
                f"model {self.manifest['model']} · {embed_s:.1f}s embed + {engine_s:.2f}s engine"
            )
        return self.manifest

    def add(self, docs: list[Doc], *, verbose: bool = True) -> dict:
        """Incremental (re)build: merges, de-duplicates by id, and re-indexes."""
        known = {d.id for d in self.docs}
        fresh = [d for d in docs if d.id not in known]
        if not fresh:
            if verbose:
                print("nothing new")
            return self.manifest
        # A new id can still be a near-copy; Madhava's own dedup is done by id.
        return self.build(self.docs + fresh, embedder=self.embedder, verbose=verbose)

    def _make_engine(self, vectors: np.ndarray):
        import warnings

        import winnex_madhava as wm

        warnings.filterwarnings("ignore")
        # The QK^T speed engine with no anchors: a single exact matrix pass over
        # the vectors. Measured on this corpus it matches brute-force top-K at
        # ~0.06 ms/query, where the staged navigator (ANNS-style prune + rerank)
        # trades recall for a speed this corpus does not need.
        #
        # This choice becomes *required* once vectors are weighted: scaling
        # them breaks unit norm, and the Cauchy-Schwarz pruning bound is only
        # valid for unit vectors. The exhaustive pass has no bound to violate,
        # so it stays exact under any scalar weighting. Do not switch this to
        # a staged/anchored engine while RELEVANCE weights are non-neutral.
        return wm.build_engine(
            vectors,
            dim=vectors.shape[1],
            metric="cosine",
            k=10,
            normalize_input=False,  # already L2-normalised by the embedder
            speed=True,
            speed_nprobe=8,
            seed=42,
        )

    # ----------------------------------------------------------------- load
    def load(self, model: str | None = None) -> "Store":
        manifest_path = self.dir / MANIFEST_FILE
        if not manifest_path.exists():
            raise FileNotFoundError(f"no index at {self.dir} — run `men build` first")
        self.manifest = json.loads(manifest_path.read_text())
        if self.manifest.get("index_version") != INDEX_VERSION:
            raise RuntimeError(
                "index was built by an older, unencrypted version — rebuild with `men build`"
            )
        # The policy is a *query-time* choice. The manifest records what the
        # index was built with only for diagnostics; it must never override an
        # explicit policy passed by the caller, or comparing policies on one
        # index (men relevance) silently compares the same policy twice.
        vecs = self._vectors_loaded()
        self.docs = self._read_docs()
        self.engine = self._make_engine(vecs)
        self.embedder = Embedder(model=model or self.manifest["model"])
        if self.embedder.dim != vecs.shape[1]:
            raise RuntimeError(
                f"embedder dim {self.embedder.dim} != index dim {vecs.shape[1]} — rebuild"
            )
        self.warmup()
        return self

    def warmup(self) -> None:
        """Pay the first-call cost (thread pool spin-up, kernel JIT) up front.

        Without this the first user query measures ~30 ms instead of ~0.5 ms,
        which makes any latency report dishonest.

        ── E ELE TAMBÉM PRECISA AQUECER A CORREÇÃO, NÃO SÓ O RELÓGIO ────────
        MEDIDO 2026-12-02: a PRIMEIRA busca de um motor recém-criado devolve
        um top-K que pode pontuar abaixo do k-ésimo exato — comparando por
        SCORE, que é a definição que a própria prova usa (por id não serve: o
        corpus tem duplicatas exatas):

            motor novo, 1a busca, k=10   16/32 corretas
            depois de UMA busca          sempre correta (medido até 8)

        O padrão depende do estado do kernel JIT do SpeedEngine, não da
        consulta. Um `search` a mais consome esse estado — e é por isso que
        este defeito nunca apareceu em produção: o `load()` chama `warmup()`
        antes de qualquer pergunta real.

        Ele APARECE quando alguém usa o motor sem passar por `load()` — foi o
        que aconteceu em 02/12, num diagnóstico que criou o motor à mão e
        pediu k=60 contra um corpus de 5.641: recebeu 16 índices, e os
        primeiros eram do topo do corpus (`obs:1`, `obs:2`, `obs:4`), não da
        consulta. O resultado foi lido como "a memória colapsou".

        O warmup passa a fazer a busca de verificação em vez de uma consulta
        qualquer, para que a garantia e o relógio sejam pagos na mesma linha.
        """
        if self.engine is None or self.embedder is None or not self.docs:
            return
        qv = self.embedder.encode_query(self.docs[0].text[:120])
        self.engine.search(qv)
        # Segunda chamada: consome o estado de primeira-chamada do kernel.
        self.engine.search(qv)

    # --------------------------------------------------------------- search
    def search(
        self, query: str, k: int = 10, *, prove: bool = True, redact: bool = False
    ) -> dict:
        if self.engine is None or self.embedder is None:
            raise RuntimeError("store not loaded")
        t0 = time.time()
        qv = self._query_vector(query)
        embed_ms = (time.time() - t0) * 1000

        # Compute the exact scores FIRST, before touching either engine.
        # Measured 2026-11-10: this matmul walks the 19,8 MB vector matrix from
        # numpy, which invalidates the page mapping behind the OpenCL corpus
        # buffer. Run *after* a retrieval it left the next search_with_commitment
        # at 115 ms instead of 0,74 ms — a 155x penalty landing on a component
        # that had done nothing wrong. Run before, the matmul costs ~12 ms and
        # both engines stay warm for their actual work.
        if prove:
            self._exact_scores(qv)
            # Rewarm the OpenCL commitment engine *inside* the search, right
            # after the matmul that disturbed it.
            #
            # The reload is unavoidable: walking the vector matrix from numpy
            # invalidates the page mapping behind the engine's corpus buffer,
            # and the next device call pays ~115 ms to fault it back in. What
            # is avoidable is *which* call pays it. Measured 2026-11-10:
            #
            #   sem reaquecimento: search 19 ms, commitment 120 ms
            #   com reaquecimento: search 140 ms, commitment 0,7 ms
            #
            # Same total, but the user-facing search stays the cheap half and
            # the receipt — which exists for audit, not for latency — absorbs
            # the fault. The query vector is already cached, so this costs
            # exactly one device call and no extra embedding.
            if getattr(self, "_commitment_engine", None) is not None:
                try:
                    self._commitment_engine.search_with_commitment(qv, k=k)
                except Exception:  # noqa: BLE001 - rewarming is opportunistic
                    pass

        # Retrieve deeper than k so re-weighting has room to change the order,
        # then prove the smaller window was enough (see relevance.py).
        depth = relevance.retrieval_depth(k, self.policy)
        vecs = self._vectors()
        t0 = time.time()

        def _run(d):
            r = self.engine.search(qv, k=d)
            return r, [int(i) for i in np.asarray(r.indices).ravel()[:d]]

        result, cand = _run(depth)
        # The engine caps how many neighbours it returns (16 on this build).
        # When the policy asked for more than it got, the extra frames are a
        # guess, not a retrieval. Re-ask at exactly k — that path is proven —
        # so a truncated depth can never quietly lower recall.
        if len(cand) < depth and depth != k:
            result, cand = _run(k)
        search_ms = (time.time() - t0) * 1000

        # ── A PROVA DIZIA `true` PARA UM RESULTADO CURTO (MEDIDO 2026-12-02) ─
        #
        # MEDIDO, no índice real, com k acima do teto de 16 do motor:
        #
        #   k=15  hits=15  topk_proven=True
        #   k=16  hits=16  topk_proven=True
        #   k=20  hits=16  topk_proven=True   <- pediu 20, entregou 16, e PROVOU
        #   k=40  hits=16  topk_proven=True   <- idem
        #
        # A causa é a linha abaixo em `_prove`: ela indexa `scores[order[k-1]]`
        # com o k PEDIDO, não com o número DEVOLVIDO. Com k=20 e 16 candidatos,
        # `kth` é o 20º melhor do corpus — muito abaixo do 16º devolvido —, e
        # "nenhum devolvido abaixo do k-ésimo" vira trivialmente verdadeiro.
        # A prova certificava uma janela que não foi entregue.
        #
        # É a pior classe deste arquivo: um campo chamado `topk_proven` com o
        # valor `true` num resultado incompleto. Quem lê `proven` não tem como
        # saber que faltaram quatro. O produto a consulta e a repassa ao prompt.
        #
        # A entrega passa a ser RECUSADA, não truncada: um `search(k=20)` num
        # motor que só entrega 16 não pode devolver 16 com ar de sucesso.
        #
        # ── MAS "POUCOS" NÃO É "POUCOS DEMAIS" (§196) ──────────────────────
        #
        # MEDIDO 2026-12-02: esta guarda derrubou 8 testes de `memoria/` que
        # buscavam `k=2` num corpus de UM documento. Não havia truncamento
        # nenhum — o corpus tinha 1 documento, e pedir 2 de 1 é uma pergunta
        # legítima cuja resposta certa é 1.
        #
        # A guarda existe para o TRUNCAMENTO do motor, e o comentário acima o
        # descreve com precisão: `k=20` entregando 16 com `topk_proven=True`.
        # Ela não distingue esse caso de um corpus pequeno, e os dois têm
        # remédios opostos — um pede recusa, o outro pede exatamente a
        # resposta que veio.
        #
        # O QUE SEPARA OS DOIS: o tamanho do corpus. Se o motor devolveu
        # `n` candidatos com `k > n` e o corpus tem `n` documentos, não há
        # nada faltando. Se o corpus tem MAIS que `n`, o motor truncou — e aí
        # a recusa vale, e o caminho correto é `_exact_scores`, que varre o
        # corpus inteiro e não depende do teto de vizinhos do engine.
        #
        # (Era o único defeito da suíte: `men/tests` passava porque nunca pede
        # k maior que o corpus.)
        if len(cand) < k and len(vecs) > len(cand):
            raise RuntimeError(
                f"a busca pediu k={k} e o motor devolveu {len(cand)}. "
                f"Este índice não consegue provar um top-{k}: o teto de "
                f"vizinhos do engine é {len(cand)} e o corpus tem {len(vecs)}. "
                f"Peça k <= {len(cand)}, ou faça a prova por `_exact_scores`, "
                f"que varre o corpus inteiro."
            )

        cosines = np.array([float(np.dot(np.asarray(vecs[i]), qv)) for i in cand], dtype=np.float32)

        if self.policy.weights and cand:
            order, cert = relevance.rerank(
                cosines, [self.docs[i].source for i in cand], self.policy,
                k, vecs=np.asarray([vecs[i] for i in cand]),
            )
            idx = [cand[p] for p in order]
        else:
            idx = cand[:k]
            cert = {"proven": True, "policy": self.policy.name,
                    "reason": "neutral policy: ranking is the engine's own"}

        hits, masked = [], 0
        cos_by_index = dict(zip(cand, cosines.tolist()))
        for i in idx:
            doc = self.docs[i]
            text = doc.text
            if redact:
                text, n = redaction.redact(text)
                masked += n
            hits.append(
                Hit(
                    id=doc.id,
                    text=text,
                    source=doc.source,
                    # The weighted score, i.e. the number the ordering is
                    # actually based on. Reporting raw cosine here would show
                    # a value that disagrees with the ranking.
                    score=round(cos_by_index[i] * self.policy.weight_for(doc.source), 6),
                    cosine=round(cos_by_index[i], 6),
                    weight=self.policy.weight_for(doc.source),
                    meta=doc.meta,
                )
            )

        scope = {
            "indexed": len(self.docs),
            "returned": len(hits),
            "bound_violations": int(getattr(result, "bound_violations", 0)),
            "pruned_by_bound": int(getattr(result, "pruned_by_bound", 0) or 0),
            "exact_evals": int(getattr(result, "exact_evals", 0) or 0),
            "latency_ms": round(search_ms, 3),
            "embed_ms": round(embed_ms, 2),
            "redacted": redact,
            "secrets_masked": masked,
            "relevance_policy": self.policy.name,
            "rerank": cert,
        }
        if prove:
            scope.update(self._prove(qv, idx, k))
        return {"query": query, "hits": [asdict(h) for h in hits], "scope": scope}

    def _query_vector(self, query: str) -> np.ndarray:
        """Embed the query once per (query, k) pair.

        `search()` and `commitment()` both need the query vector, and the
        embedding is the single most expensive step (measured: 10,7-15,7 ms,
        versus 0,35 ms for the engine). Without this cache the same string was
        embedded twice per search — once for the retrieval and once to build
        the AAR commitment — which made the receipt ~70% of the wall time.
        """
        key = (query, self.manifest.get("fingerprint"))
        cached = self._qv_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        qv = self.embedder.encode_query(query)
        self._qv_cache = (key, qv)
        return qv

    @property
    def commitment_engine_built(self) -> bool:
        """True when the on-demand L2 engine exists. Cheap; no build.

        The middleware uses this to decide whether releasing is worth it —
        dropping an engine that was never built just forces a rebuild.
        """
        return getattr(self, "_commitment_engine", None) is not None

    def release_commitment_engine(self) -> None:
        """Drop the on-demand L2 engine and return its OpenCL buffers.

        Measured 2026-11-10: one engine context costs ~150 MB of GPU memory
        (a bare OpenCL context is 128 MB on this driver). The commit engine
        exists only to produce the receipt for one search, so there is no
        reason to keep it in a process that may never search again — the MCP
        server holds the Store for a whole session.

        Note the Madhava side: `SpeedEngine::~SpeedEngine()` is empty and
        `free_gpu_impl()` is never called, so dropping the reference does not
        by itself release the OpenCL buffers. Setting it to None is still
        correct from this package's side (the process exits eventually), and
        the leak is written up in the README as a Madhava debt.
        """
        self._commitment_engine = None

    def commitment(self, query: str, k: int = 10) -> dict | None:
        """Madhava's AuditCommitment for this query — the retrieval evidence.

        Requires the L2 engine: the QK^T speed engine has no commitment API.
        Built on demand and cached, because it is only needed when a receipt is
        being written, not on every search.
        """
        if not hasattr(self, "_commitment_engine") or self._commitment_engine is None:
            import warnings

            import winnex_madhava as wm

            warnings.filterwarnings("ignore")
            self._commitment_engine = wm.build_engine(
                self._vectors_loaded(),
                dim=self.manifest.get("dim", 1024),
                metric="cosine",
                k=max(k, 10),
                normalize_input=False,
            )
        qv = self._query_vector(query)
        c = self._commitment_engine.search_with_commitment(qv, k=k)
        if not isinstance(c, dict):
            return None
        # numpy scalars are not JSON-serialisable and would break the receipt
        return {
            kk: (vv.item() if hasattr(vv, "item") else vv)
            for kk, vv in c.items()
            if kk in ("bound_pairs", "bound_violations", "latency_ms",
                      "total_excluded_count", "global_threshold",
                      "recall_guarantee", "sampled_records")
        }

    def _exact_scores(self, qv: np.ndarray) -> np.ndarray:
        """Exact float32 dot products of every indexed vector against the query.

        Split out of `_prove` so the expensive matmul can run *before* the
        engines (see the comment in `search`). Cached per query because
        `_prove` needs it again after the retrieval and recomputing would pay
        the OpenCL-invalidating cost a second time.
        """
        key = (id(qv), self.manifest.get("fingerprint"))
        cached = self._scores_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        scores = self._proof_matrix() @ np.asarray(qv, dtype=np.float32).ravel()
        self._scores_cache = (key, scores)
        return scores

    def _proof_matrix(self) -> np.ndarray:
        """A separate host copy of the vectors, used only by `_prove`.

        Measured 2026-11-10, and this one cost hours to find because the cost
        lands on a *different* component than the one being measured:

            engine L2 alone ................. 0,75 ms
            after `vectors @ qv` on the CPU . 95-126 ms
            engine again .................... 0,52 ms

        Touching the 19,8 MB vector matrix from numpy invalidates whatever
        page mapping the OpenCL driver relies on for its corpus buffer, and the
        next `search_with_commitment` pays a full reload. The retrieval engine
        itself is innocent — the proof was the vandal.

        The fix keeps the audit honest and the GPU undisturbed: the proof gets
        its own read-only copy, so the matrix the engine's buffer was built from
        is never walked by numpy. Cost is ~20 MB of RAM, allocated once, and it
        also makes `_prove` a genuinely independent artefact instead of
        re-reading the same array the retrieval used.
        """
        if self._proof_vecs is None:
            self._proof_vecs = np.array(self._vectors(), dtype=np.float32, copy=True)
            self._proof_vecs.flags.writeable = False
        return self._proof_vecs

    def _prove(self, qv: np.ndarray, returned: list[int], k: int) -> dict:
        """The part Chroma cannot give: is this really the exact top-K?

        The engine's Cauchy-Schwarz bound already guarantees no relevant
        vector was pruned. This recomputes the exact top-K independently
        (float32 dot product over the normalised vectors) and compares —
        a self-check that the guarantee actually holds on this corpus.

        **Run this on the CPU, not the GPU.** Measured 2026-11-10: when
        `vectors` and the query vector are torch CUDA tensors, `vecs @ qv` is a
        4.842x1024 matmul on the card that leaves it in a state where the
        *next* OpenCL call costs 115 ms instead of 0,74 ms — a 155x penalty
        that lands on the Madhava commitment, not on the matmul itself. The
        same operation on host memory costs ~2 ms and leaves the GPU alone.
        It also keeps the proof honest: the check is supposed to be an
        independent recomputation, and running it on the same device with the
        same allocator as the thing it audits is weaker than doing it apart.
        """
        t0 = time.time()
        scores = self._exact_scores(qv)
        order = np.argsort(-scores)
        # ── O K-ÉSIMO É O K-ÉSIMO DO QUE FOI PEDIDO, NÃO DO QUE FOI ENTREGUE ─
        #
        # MEDIDO 2026-12-02: `scores[order[min(k, len(order)) - 1]]` usa o k
        # PEDIDO. Pedindo 20 a um motor que entrega 16, `kth` passa a ser o 20º
        # melhor do corpus — abaixo do 16º devolvido —, e a comparação
        # "nenhum devolvido abaixo do k-ésimo" fica trivialmente verdadeira:
        #
        #   k=16  hits=16  topk_proven=True   (correto)
        #   k=20  hits=16  topk_proven=True   (mentira: faltaram 4)
        #   k=40  hits=16  topk_proven=True   (mentira: faltaram 24)
        #
        # `search()` agora recusa a entrega curta antes de chegar aqui, mas a
        # prova também não pode depender de quem a chama: `_prove` é pública
        # dentro da classe e o número que ela certifica é o que vai ao prompt.
        # Ela passa a certificar o k que foi REALMENTE entregue, e a dizer
        # quantos foram pedidos — `k_pedido` e `k_entregue` separados.
        k_entregue = min(k, len(returned), len(order))
        kth = scores[order[max(k_entregue - 1, 0)]]

        # Score-level, not id-level: the corpus contains exact duplicates, so
        # two different ids can be physically indistinguishable. What matters
        # is that no document *scoring higher* than the K-th was left out.
        got_scores = scores[returned]
        tol = 1e-5
        below = int(np.sum(got_scores < kth - tol))
        exact_set = set(int(i) for i in order[:k_entregue])
        return {
            "topk_proven": below == 0,
            # O k que a prova certifica, e o que foi pedido. Sem os dois, um
            # `proven: true` sobre 16 de 20 era indistinguível de um sobre 20
            # de 20 — e o leitor não tinha como perguntar.
            "k_pedido": int(k),
            "k_entregue": int(k_entregue),
            "kth_score": round(float(kth), 6),
            "topk_id_overlap": round(len(set(returned) & exact_set) / max(len(returned), 1), 4),
            "proof_ms": round((time.time() - t0) * 1000, 2),
            "claim": (
                "all returned documents score >= the exact K-th score"
                if below == 0
                else f"{below} returned document(s) score below the exact K-th"
            ),
        }

    # --------------------------------------------------------------- helpers
    def _write_vectors(self, vecs: np.ndarray) -> None:
        """Write the matrix through the framed, chunked file encryptor.

        Not a single encrypt() call: a 1024-d corpus clears 8 MB quickly, and
        a one-shot token would need the whole ciphertext in memory twice.
        """
        import io
        import tempfile

        buf = io.BytesIO()
        np.save(buf, vecs)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".npy") as tmp:
            tmp.write(buf.getvalue())
            tmp_path = Path(tmp.name)
        try:
            self.vault.encrypt_file(tmp_path, self.dir / VECTORS_FILE)
        finally:
            tmp_path.unlink(missing_ok=True)
        self._vec_cache = None

    def _vectors_loaded(self) -> np.ndarray:
        """Decrypt on first use. Nothing plaintext touches the disk."""
        if self._vec_cache is None:
            blob = self.vault.decrypt_file(self.dir / VECTORS_FILE)
            self._vec_cache = np.load(__import__("io").BytesIO(blob))
        return self._vec_cache

    def _vectors(self) -> np.ndarray:
        return self._vectors_loaded()

    def engine_vec(self, i: int) -> np.ndarray:
        return np.asarray(self._vectors()[i])

    def _write_docs(self, docs: list[Doc]) -> None:
        """Serialise the documents, encrypt them, and write only ciphertext."""
        payload: list[dict] = [
            {"id": d.id, "source": d.source, "text": d.text, "meta": d.meta}
            for d in docs
        ]
        blob = self.vault.encrypt_json(payload)
        target = self.dir / DOCS_FILE
        Vault._write_private(target, blob)

    def _read_docs(self) -> list[Doc]:
        target = self.dir / DOCS_FILE
        if not target.exists():
            return []
        payload = self.vault.decrypt_json(target.read_bytes())
        return [
            Doc(id=r["id"], source=r["source"], text=r["text"], meta=r.get("meta", {}))
            for r in payload
        ]


def _count_by(docs: list[Doc], key: str) -> dict:
    out: dict[str, int] = {}
    for d in docs:
        v = getattr(d, key)
        out[v] = out.get(v, 0) + 1
    return out


def _fingerprint(docs: list[Doc]) -> str:
    h = hashlib.sha256()
    for d in docs:
        h.update(d.id.encode())
        h.update(b"\0")
        h.update(d.text.encode("utf-8", "replace")[:2000])
    return h.hexdigest()[:16]
