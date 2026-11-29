#!/usr/bin/env python3
"""observar.py — o `men observe` do pacote, com o motor da árvore.

═══════════════════════════════════════════════════════════════════════════
O QUE ELE SUBSTITUI
═══════════════════════════════════════════════════════════════════════════

`men observe` (o comando do `winnex_claude_men`) instancia, dentro de
`daemon.run_once`:

    from .observer import LocalObserver
    observer = LocalObserver(verbose=...).load()

e o `LocalObserver` carrega um Qwen3-4B em `torch` + `transformers`, com
`device_map="cuda"` quando há VRAM.

MEDIDO 2026-11-27 no serviço `winnex-men-observer`:

    35 mapeamentos de libtorch · 43 de libcuda (computação)
    2 dias e 9 horas de CPU acumulada
    morto por TimeoutStartSec (31 min) a cada ciclo
    3 sessões processadas de 1.150 pendentes

**Ele era o único processo da máquina com CUDA viva, e não entregava.**

═══════════════════════════════════════════════════════════════════════════
COMO A TROCA ACONTECE — SEM FORK DO PACOTE
═══════════════════════════════════════════════════════════════════════════

O `daemon.py` faz `from .observer import LocalObserver` no topo do módulo. Se
eu copiasse o `daemon.py` para a árvore, passaria a manter um fork de um
arquivo que muda com o pacote — e o §7 desta árvore já registrou o custo:
*"duas cópias de um contrato divergem sempre"*.

A troca é feita **no `sys.modules`**, antes de o `daemon` ser importado:

    observer.LocalObserver = ObservadorNativo

O `daemon` importa o nome do módulo, e recebe o substituto. O resto do pacote
— `pending_sessions`, `run_once`, o estado, o fold no índice — continua sendo o
dele, sem uma linha copiada.

Não é elegante. É a intervenção mínima num pacote externo que a árvore não
deve forkar, e ela está declarada aqui em vez de escondida num `sitecustomize`.

═══════════════════════════════════════════════════════════════════════════
O QUE ELE NÃO FAZ
═══════════════════════════════════════════════════════════════════════════

Sem `sg-core` no ar, isto **falha na largada** com o endereço no erro. Não há
caminho alternativo por torch: o `observador_nativo` não conhece outro, e o
guarda `sem_cuda` recusaria o import de qualquer forma.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

#: A árvore, para o `sem_cuda` e o `observador_nativo`.
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "gateway"))
sys.path.insert(0, str(RAIZ / "men-nano"))

# O GUARDA PRIMEIRO: se algum caminho ainda puxar torch, a falha vem aqui,
# com o motivo, em vez de num `import` tardio no meio de uma sessão.
import sem_cuda  # noqa: E402,F401  (o import é o efeito)

from winnex_men_nano.observador_nativo import ObservadorNativo  # noqa: E402


def instalar_substituto() -> None:
    """Troca o `LocalObserver` do pacote pelo da árvore, antes do `daemon`."""
    import winnex_claude_men.observer as pacote

    pacote.LocalObserver = ObservadorNativo

    # O `daemon` pode já ter sido importado por outro módulo do pacote (o
    # `cli.py` importa `.store` cedo). Se ele estiver em `sys.modules` com o
    # nome antigo, o `from .observer import LocalObserver` já aconteceu — e a
    # troca precisa alcançar o nome que ele guardou.
    daemon = sys.modules.get("winnex_claude_men.daemon")
    if daemon is not None and hasattr(daemon, "LocalObserver"):
        daemon.LocalObserver = ObservadorNativo


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Observador de sessões sobre o motor OpenCL da árvore "
                    "(sem torch, sem CUDA)")
    ap.add_argument("--watch", action="store_true",
                    help="fica rodando, verificando a cada --interval")
    ap.add_argument("--interval", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0,
                    help="máximo de sessões nesta execução (0 = todas)")
    ap.add_argument("--min-turns", type=int, default=8)
    args = ap.parse_args(argv)

    instalar_substituto()

    from winnex_claude_men.daemon import (load_state, pending_sessions,
                                          run_once, state_path, watch)

    if args.watch:
        # `watch` do pacote chama `run_once` em laço. Ele instancia o
        # `LocalObserver` de dentro do `daemon`, que já aponta para o
        # substituto pelo `instalar_substituto` acima.
        watch(interval=args.interval, min_turns=args.min_turns)
        return 0

    pendentes = pending_sessions(load_state(state_path()),
                                 min_turns=args.min_turns)
    if not pendentes:
        print("nada novo para resumir")
        return 0
    print(f"{len(pendentes)} sessão(ões) sem memória")
    resultado = run_once(limit=args.limit or None)
    import json
    print(json.dumps(resultado, indent=2, ensure_ascii=False))
    return 0 if not resultado["failed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
