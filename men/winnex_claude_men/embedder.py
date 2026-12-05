"""Local embedding with an explicit, offline-first model resolution.

No API calls: the whole point of winnex-claude-men is that memory search
works when the Claude subscription is out of credit.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np

# Preference order: instruction-tuned, multilingual (pt-BR + en), already cached.
DEFAULT_MODELS = [
    "Qwen/Qwen3-Embedding-0.6B",
    "intfloat/multilingual-e5-base",
    "BAAI/bge-m3",
]

# Qwen3-Embedding needs the instruction prefix on the *query* side only.
_QUERY_INSTRUCTION = (
    "Instruct: Given a query, retrieve passages from the user's past coding "
    "sessions that answer it.\nQuery: "
)

# The 0.6B embedder needs ~2.4 GB of VRAM for weights plus activations. Asking
# CUDA for it unconditionally is what made every memory_search fail with
# "CUDA error: out of memory" once the observer daemon had the card loaded —
# the MCP server connected fine and then died on the first real call. Demand
# headroom instead of assuming the GPU is ours.
_MIN_CUDA_FREE_GB = 2.5


def cuda_free_gb() -> float | None:
    """Free VRAM in GB, or None when there is no usable GPU.

    No exception escapes: a broken driver must degrade to CPU, not crash.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        free, _total = torch.cuda.mem_get_info()
        return free / 1e9
    except Exception:  # noqa: BLE001 - fall through to nvidia-smi
        pass
    try:
        import subprocess

        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        return int(out.stdout.strip().splitlines()[0]) / 1024
    except Exception:  # noqa: BLE001 - no driver, no GPU, no problem
        return None


def release_cuda() -> None:
    """Return cached VRAM to the driver. Never raises.

    Measured 2026-11-10 on this machine, and the ordering matters:

        carregar Qwen3-Embedding-0.6B ....... 1.225 MB alocados
        del + gc.collect() .................. alocado=0, reservado=1.225 MB
        torch.cuda.empty_cache() ............ reservado=0 (devolvido ao driver)

    So `empty_cache()` is not enough by itself: the allocator only returns
    blocks it has nothing pointing at. The Python object has to be dropped and
    collected *first*, otherwise the cache still considers the memory live and
    the driver keeps reporting the process as using it. That is the "classic
    PyTorch behaviour" behind a process sitting on 1.5 GB while idle.

    Callers must therefore drop their own references before calling this —
    `model = None` and `del model` — and this function does the rest.
    """
    try:
        import gc

        import torch

        gc.collect()
        gc.collect()  # a second pass frees cycles collected by the first
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:  # noqa: BLE001 - best effort by definition
        pass


def resolve_device(preferred: str | None = None, min_free_gb: float = _MIN_CUDA_FREE_GB) -> str:
    """Pick cuda only when there is room for it; otherwise cpu.

    `WNNX_MEN_DEVICE=cpu|cuda|auto` overrides the probe for both the MCP server
    and the daemon, so a user can pin the whole package to one device.
    """
    choice = (preferred or os.environ.get("WNNX_MEN_DEVICE") or "auto").lower()
    if choice in ("cpu", "cuda"):
        return choice
    free = cuda_free_gb()
    if free is None:
        return "cpu"
    return "cuda" if free >= min_free_gb else "cpu"


def _hf_snapshot_path(model_id: str) -> str | None:
    """Return a local snapshot dir for model_id if it is already cached."""
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    d = hub / ("models--" + model_id.replace("/", "--"))
    snaps = d / "snapshots"
    if not snaps.is_dir():
        return None
    for s in sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        # a snapshot is usable only if the weights landed
        if (s / "config.json").exists():
            return str(s)
    return None


class Embedder:
    # A memory's first ~1k tokens carry essentially all of its retrieval signal;
    # the rest is usually tool output. Capping this is what keeps a 0.6B model
    # inside 16 GB of VRAM instead of asking for 13 GB of attention masks.
    MAX_SEQ_LENGTH = 1024
    MAX_CHARS = 4000

    def __init__(self, model: str | None = None, device: str | None = None):
        # ── O CAMINHO NATIVO VEM ANTES DO IMPORT ─────────────────────────
        #
        # MEDIDO 2026-11-23: esta classe pagava 17,3 s de custo fixo por
        # processo — `import torch` 1,1 s + `sentence_transformers` 2,9 s +
        # carga do modelo 13,3 s — para chegar ao MESMO Qwen3-Embedding que o
        # `llama-server` da árvore já serve em `/v1/embeddings` (cosseno
        # 0,99987 contra o torch, medido em `embed_vetores.py`).
        #
        # O `import` estava na PRIMEIRA linha do `__init__`, então mesmo o
        # caminho nativo pagaria o torch só para ser descartado. Agora ele é
        # condicional, e a escolha é do operador:
        #
        #   WNNEX_MEN_EMBED_URL=http://127.0.0.1:30002  -> nativo (C++)
        #   ausente                                      -> torch (o de antes)
        #
        # O formato do vetor é o mesmo (1024 dims, unit-norm) e o índice não
        # muda: `np.vstack` de um índice gravado por um com o outro não é
        # permitido, e o manifest guarda qual deles o escreveu.
        self._url = os.environ.get("WNNEX_MEN_EMBED_URL", "").strip()
        if self._url:
            self.model_id = model or "Qwen3-Embedding-0.6B"
            self.model = self.model_id
            self.device = "native"
            self.needs_instruction = "Qwen3-Embedding" in self.model_id
            self.dim = 0
            sonda = self._nativo(["winnex embedding probe"]) or []
            if not sonda:
                raise RuntimeError(
                    f"WNNEX_MEN_EMBED_URL={self._url} nao respondeu; "
                    f"desmarque a variavel para usar o SentenceTransformer")
            self.dim = len(sonda[0])
            return

        # ── A ÁRVORE NÃO USA CUDA: SEM A URL, ELA RECUSA (TREE §56) ───────
        #
        # MEDIDO 2026-12-02: este pacote é `men/winnex_claude_men`, DENTRO da
        # árvore, e o `winnex-men-observer` o importa. Ele tinha um caminho
        # vivo até CUDA:
        #
        #     WNNEX_MEN_EMBED_URL ausente  ->  sentence_transformers  ->  torch
        #                                  ->  resolve_device() escolhe `cuda`
        #
        # O TREE §56 diz "a stack não usa CUDA em lugar nenhum", e o §68 já
        # havia achado três violações vivas depois de a regra estar escrita.
        # Esta é a quarta, e ela sobreviveu porque o guarda `sem_cuda.py` do
        # `gateway/` não era importado por este pacote: quem importava era o
        # `observar.py` e os módulos do `gateway`, nunca o `men` sozinho.
        #
        # ── POR QUE RECUSAR, E NÃO CAIR EM CPU ────────────────────────────
        #
        # `WNNX_MEN_DEVICE=cpu` ("se o caminho torch for alcançado por
        # qualquer motivo, ele roda sem CUDA") é a segunda barreira, e ela
        # depende de alguém definir a variável. O §36.8 desta árvore é
        # explícito: "uma afirmação sem gate não é uma afirmação". Rodar em
        # CPU pelo torch custa 17,3 s de carga (import 1,1 + sentence_
        # transformers 2,9 + pesos 13,3) para chegar ao MESMO embedding que a
        # rota `/v1/embeddings` do sg-core serve em C++, com cosseno 0,99987
        # medido. Um plano B que é mais lento E esconde a causa não é um
        # plano B.
        #
        # O comportamento é o mesmo do `gateway/embed_vetores.py` desde o
        # §56.2: sem a URL, o processo RECUSA subir e diz o que fazer.
        raise RuntimeError(
            "WNNEX_MEN_EMBED_URL nao configurada. Este processo e' a PONTE "
            "para o encoder; sem ele nao ha caminho.\n"
            "O plano B que existia aqui carregava torch e escolhia CUDA — o "
            "TREE §56 proibe as duas coisas nesta arvore.\n"
            "Aponte para o sg-core: "
            "WNNEX_MEN_EMBED_URL=http://10.100.0.1:30001\n"
            "(O `men-nano/memory.py` define este padrao antes de importar "
            "qualquer coisa; se esta mensagem aparece, o import veio de um "
            "caminho que pulou aquele modulo.)"
        )

        from sentence_transformers import SentenceTransformer  # noqa: F401  (documenta o caminho removido)

        warnings.filterwarnings("ignore")
        # Decide the device *before* loading weights. The previous code passed
        # device=None straight to SentenceTransformer, which happily allocated
        # on CUDA and then died with "CUDA error: out of memory" whenever the
        # observer daemon already owned the card. A memory server that cannot
        # answer is worse than a slow one, so a full GPU means CPU, not failure.
        target = resolve_device(device)
        candidates = [model] if model else DEFAULT_MODELS
        last_err: Exception | None = None
        self.model_id = ""
        for attempt_device in ([target, "cpu"] if target != "cpu" else ["cpu"]):
            for mid in candidates:
                if mid is None:
                    continue
                local = _hf_snapshot_path(mid)
                try:
                    self.model = SentenceTransformer(local or mid, device=attempt_device)
                    self.model_id = mid
                    target = attempt_device
                    break
                except Exception as exc:  # noqa: BLE001 - try the next candidate
                    last_err = exc
                    release_cuda()
            else:
                continue
            break
        else:
            raise RuntimeError(
                f"no embedding model available (tried {candidates}); "
                f"last error: {last_err}"
            )
        self.device = target

        try:
            self.model.max_seq_length = self.MAX_SEQ_LENGTH
        except Exception:  # noqa: BLE001 - older ST builds expose it read-only
            pass

        self.dim = int(self.model.get_sentence_embedding_dimension())
        self.needs_instruction = "Qwen3-Embedding" in self.model_id

    def _nativo(self, texts: list[str]) -> list[list[float]] | None:
        """/v1/embeddings do llama-server (C++), no formato do `llama.cpp`.

        Devolve None quando não há URL configurada — o caminho torch fica
        intocado para quem não pediu o nativo.
        """
        if not getattr(self, "_url", ""):
            return None
        import json
        import urllib.request

        corpo = json.dumps({"input": list(texts), "model": "e"}).encode()
        pedido = urllib.request.Request(
            self._url.rstrip("/") + "/v1/embeddings", data=corpo,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(pedido, timeout=300) as resposta:
            dados = json.loads(resposta.read().decode("utf-8"))
        # A ordem vem explícita no `index`: um vetor trocado ligaria o trecho A
        # ao documento B, e nada no resultado denunciaria isso.
        itens = sorted(dados["data"], key=lambda d: d.get("index", 0))
        return [d["embedding"] for d in itens]

    def _nativo_normalizado(self, texts: list[str]) -> np.ndarray:
        v = np.asarray(self._nativo(texts), dtype=np.float32)
        # O CONTRATO DO STORE EXIGE LINHA UNIT-NORM: o cosseno vira produto
        # interno e a cota de Cauchy-Schwarz do Madhava assume norma 1.
        normas = np.linalg.norm(v, axis=1, keepdims=True)
        normas[normas == 0] = 1.0
        return v / normas

    def encode_documents(self, texts: list[str], batch_size: int | None = None) -> np.ndarray:
        texts = [t[: self.MAX_CHARS] for t in texts]
        nativo = self._nativo(texts) if getattr(self, "_url", "") else None
        if nativo is not None:
            return self._nativo_normalizado(texts)
        return self._encode(texts, batch_size=batch_size or self._auto_batch(), query=False)

    def encode_query(self, text: str) -> np.ndarray:
        recorte = text[: self.MAX_CHARS]
        nativo = self._nativo([recorte]) if getattr(self, "_url", "") else None
        if nativo is not None:
            return self._nativo_normalizado([recorte])[0]
        return self._encode([recorte], batch_size=1, query=True)[0]

    def _auto_batch(self) -> int:
        return 8 if self.device.startswith("cuda") else 32

    def _encode(self, texts: list[str], *, batch_size: int, query: bool) -> np.ndarray:
        if self.needs_instruction and query:
            texts = [_QUERY_INSTRUCTION + t for t in texts]
        kwargs = dict(
            normalize_embeddings=True,  # cosine == dot product; keeps int8 sane
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        try:
            vecs = self.model.encode(texts, batch_size=batch_size, **kwargs)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            # Long tail of very long memories: shrink the batch, then give up
            # on the GPU entirely rather than failing the build.
            import torch

            torch.cuda.empty_cache()
            try:
                vecs = self.model.encode(texts, batch_size=2, **kwargs)
            except RuntimeError:
                self.model = self.model.to("cpu")
                self.device = "cpu"
                # The weights just moved off the card; the allocator still holds
                # their blocks until we say otherwise.
                release_cuda()
                vecs = self.model.encode(texts, batch_size=8, **kwargs)
        # sentence-transformers normalises in float32 but the transport through
        # float64 can leave ||v|| = 1 +/- 4e-3, which is enough to reorder two
        # near-tied top-K candidates. Renormalise explicitly; cosine ranking is
        # only meaningful on unit vectors.
        vecs = np.ascontiguousarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return np.ascontiguousarray(vecs / norms, dtype=np.float32)
