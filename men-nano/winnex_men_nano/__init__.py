"""winnex-men-nano — memória isolada para a inferência nativa da Winnex.

Construído sobre o Store REAL do winnex-claude-men (cifra, prova, AAR,
política por fonte). O que é nosso: as fontes (docs.winnex.ai, Wikipedia PT,
conversação PT) e a política de pesos do site.
"""

from .memory import BASES, SITE_POLICY, Doc, Store, build_store, load_store
from .sources import (collect_conversation, collect_dataset, collect_docs,
                      collect_wikipedia)

__all__ = [
    "Doc", "Store", "build_store", "load_store", "BASES", "SITE_POLICY",
    "collect_docs", "collect_wikipedia", "collect_conversation",
    "collect_dataset",
]
__version__ = "0.2.0"
