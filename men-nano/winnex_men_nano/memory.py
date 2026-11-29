"""Memória do site — construída sobre o Store REAL do winnex-claude-men.

POR QUE ESTE ARQUIVO MUDOU (2026-11-11)
---------------------------------------
A primeira versão desta camada reimplementava um Store: `vectors.npy` puro,
manifesto próprio, busca com `k` fixo e nenhuma prova. Isso duplicou código que
o winnex-claude-men já resolve — e jogou fora justamente o que a stack tem de
diferente.

O Store do men já entrega, e agora usamos:

  · cifra em repouso (vetores e docs cifrados; `index_version` = 2)
  · PROVA verificável: recomputa o top-K exato de forma independente e compara
    (`topk_proven`, `kth_score`, `topk_id_overlap`, `claim`)
  · política de relevância POR FONTE, aplicada na consulta, sem re-embedar
    (`relevance.py`) — é o que faz a documentação oficial vencer a Wikipedia
  · certificado de escopo e AAR (recibo encadeado) via middleware
  · `retrieval_depth` adaptativo, com re-consulta quando o engine devolve menos
  · contagem de segredos no manifesto (`documents_containing_secrets`)

O que continua sendo nosso: a origem dos documentos (docs.winnex.ai,
Wikipedia PT, conversação PT) e a política de pesos do site.
"""

from __future__ import annotations

import os
from pathlib import Path

# ── A ÁRVORE DIRIGE O EMBEDDER PARA O CAMINHO NATIVO, SEMPRE ────────────
#
# `winnex_claude_men.Embedder` tem DOIS caminhos:
#
#   1. nativo — quando `WNNEX_MEN_EMBED_URL` existe: quem embeda é o
#      `llama-server` em C++, por HTTP. Não importa torch.
#   2. torch — quando a URL falta: `from sentence_transformers import …`
#      e `resolve_device()` devolve `cuda` sempre que há VRAM livre.
#
# MEDIDO 2026-11-27: sem a URL, `Embedder()` escolhe `device: cuda` e carrega
# torch — 6,7 s de carga, e CUDA viva num processo da árvore. O caminho 2
# existe para OUTROS consumidores do pacote (o MCP, o daemon do operador);
# dentro do Winnex AI OS ele não pode ser alcançado.
#
# Estas duas linhas fecham o caminho 2 ANTES do import de qualquer coisa:
#
#   · `WNNEX_MEN_EMBED_URL` — se o operador não definiu, aponta para o
#     llama-server desta máquina. O `_pedir_ao_servidor` já sabe falar com ele,
#     e um servidor fora do ar FALHA na largada com o motivo — em vez de cair
#     calado no torch, que é o fallback que o TREE §55.5 proíbe;
#
#   · `WNNX_MEN_DEVICE=cpu` — se o caminho torch for alcançado por qualquer
#     motivo, `resolve_device` devolve `cpu` e o torch roda sem CUDA. É a
#     segunda barreira; a primeira é o guarda `gateway/sem_cuda.py`.
#
# NENHUMA das duas é nova invenção: `WNNEX_MEN_EMBED_URL` é a variável que o
# `embedder.py` já lê, e `WNNX_MEN_DEVICE` é a que o `resolve_device` já
# documenta. A árvore só declara os valores que a política exige.
# O ENCODER MUDOU DE CASA (§85): era o llama-server em :30002, que foi
# desabilitado. Agora é a rota `/v1/embeddings` do `sg-core`, que serve o
# MESMO modelo com cosseno 0,99999988 medido.
os.environ.setdefault("WNNEX_MEN_EMBED_URL", "http://10.100.0.1:30001")
os.environ.setdefault("WNNX_MEN_DEVICE", "cpu")

from winnex_claude_men.relevance import WeightPolicy, get_policy
from winnex_claude_men.store import Doc, Store

# ── O ENCODER É O DA ÁRVORE, NÃO O DO PACOTE (2026-11-27) ───────────────
#
# `winnex_claude_men.embedder.Embedder` tem dois caminhos: nativo (HTTP ao
# llama-server) e torch (SentenceTransformer, com `resolve_device()` que
# escolhe CUDA). O §70 fechou o segundo com variáveis de ambiente — e uma
# barreira de ambiente muda quando o ambiente muda.
#
# Este import SUBSTITUI o caminho torch por uma implementação da própria
# árvore, sobre o mesmo `llama-server` que já serve o gateway. A interface é
# a mesma (`encode`, `dim`, `model_id`, `device`, `needs_instruction`),
# então o `Store` do pacote a aceita sem saber da troca.
#
# O que muda de verdade: não existe mais UMA linha de torch no caminho. Não
# é um bloqueio — é a ausência da dependência.
from .embedder_nativo import EmbedderNativo

__all__ = ["Doc", "Store", "build_store", "load_store", "get_policy",
           "SITE_POLICY", "EmbedderNativo"]

# Raiz das bases do site. Separada de ~/.winnex-men (memória das sessões).
HOME = Path("~/.winnex-men-nano").expanduser()

BASES = {
    "docs": HOME / "docs",      # docs.winnex.ai + READMEs públicos do stack
    "geral": HOME / "geral",    # Wikipedia PT + conversação PT
}

# Política de relevância do site.
#
# Os números são julgamento, não medição — o próprio relevance.py diz isso das
# suas. Aqui a prioridade é de negócio: numa pergunta sobre o produto, a
# documentação oficial da Winnex tem de vencer o verbete enciclopédico.
# Medido em 2026-11-11: sem pesos, "o que é o madhava" retornava o FILÓSOFO
# hindu (rerank 0.705) em vez do motor. A ponderação por fonte resolve isso na
# consulta, sem re-embedar e sem mock.
SITE_POLICY = WeightPolicy(
    "site",
    {
        "docs.winnex.ai": 1.40,     # fonte oficial do produto
        "github": 1.35,             # READMEs do stack (madhava, nano, xfactor)
        "dataset:conversa": 1.15,   # abertura de conversa resolve rápido
        "wikipedia": 1.00,          # referência neutra
        "dataset:conhecimento-geral": 0.95,
    },
)


def build_store(base: str, docs: list[Doc], *, policy: str | WeightPolicy = None,
                verbose: bool = True) -> Store:
    """Cria/reconstrói uma base no formato v2 do men."""
    if base not in BASES:
        raise ValueError(f"base desconhecida: {base} (use {sorted(BASES)})")

    if not docs:
        raise ValueError("build_store sem documentos")

    store = Store(index_dir=BASES[base], policy=_resolve_policy_name(policy))
    # ── O ENCODER DA ÁRVORE, E NÃO O DO PACOTE ───────────────────────────
    #
    # Aqui havia `from winnex_claude_men.embedder import Embedder` seguido de
    # `Embedder(device="cuda")`, e depois `Embedder(device=None)`.
    #
    # As duas versões dependiam do pacote escolher o caminho certo. A
    # primeira pedia CUDA explicitamente (violação direta). A segunda confiava
    # que `WNNEX_MEN_EMBED_URL` estivesse definida — e quando não estava,
    # `resolve_device()` devolvia `cuda` e o torch carregava.
    #
    # `EmbedderNativo` não tem essa escolha a fazer: ele fala HTTP com o
    # `llama-server` da árvore e não conhece outro caminho. A dependência de
    # torch não é bloqueada aqui — ela não existe.
    #
    # ── `embedder=` É ARGUMENTO, NÃO ATRIBUTO (2026-11-27) ───────────────
    #
    # MEDIDO: `store.embedder = …` e depois `store.build(...)` NÃO usa o que
    # foi atribuído. `store.py:157` faz
    #
    #     self.embedder = embedder or Embedder(model=model)
    #
    # — o `build` cria o dele quando o parâmetro vem `None`, e sobrescreve o
    # atributo. O resultado medido: com o `EmbedderNativo` atribuído e a
    # variável de ambiente removida, o processo carregava torch e o embedder
    # era `device: cpu`. A atribuição era decoração.
    #
    # A interface tem o parâmetro, e é ele que vale. O `store.embedder` fica
    # setado TAMBÉM, para o `search` de uma instância recém-construída usar o
    # mesmo encoder sem passar pelo `build` de novo.
    _encoder = EmbedderNativo()
    store.embedder = _encoder
    manifest = store.build(docs, embedder=_encoder, verbose=verbose)
    return store, manifest


def load_store(base: str, *, policy: str | WeightPolicy = None, model: str | None = None) -> Store:
    """Carrega uma base existente. Levanta erro claro se o formato for antigo."""
    if base not in BASES:
        raise ValueError(f"base desconhecida: {base} (use {sorted(BASES)})")

    store = Store(index_dir=BASES[base], policy=_resolve_policy_name(policy))
    store.load(model=model)
    return store


def _resolve_policy_name(policy) -> str:
    """O Store guarda a política por NOME e resolve no registro do relevance.py.

    Descoberto na prática em 2026-11-11: `Store(policy=<WeightPolicy>)` estoura
    `'WeightPolicy' object has no attribute 'lower'` porque `get_policy()` faz
    `.lower()` no argumento. Então registramos SITE_POLICY no registro global
    uma vez e passamos o nome.
    """
    from winnex_claude_men import relevance as _r

    _r.POLICIES.setdefault(SITE_POLICY.name, SITE_POLICY)

    if policy is None:
        return SITE_POLICY.name
    if isinstance(policy, WeightPolicy):
        _r.POLICIES.setdefault(policy.name, policy)
        return policy.name
    return policy


# ---------------------------------------------------------------------------
# Re-export dos conectores de fonte (vivem em sources.py)
# ---------------------------------------------------------------------------
def __getattr__(nome):
    from . import sources as _s
    if hasattr(_s, nome):
        return getattr(_s, nome)
    raise AttributeError(nome)
