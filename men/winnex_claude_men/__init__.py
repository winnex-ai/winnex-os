"""winnex-claude-men — local, proven memory for Claude Code, on the Madhava engine."""

import os as _os

__version__ = "0.1.0"

# --- Cap the BLAS thread pool before numpy is imported anywhere. -----------
#
# Measured 2026-11-10, and it took a while to find because every component
# looked fine in isolation:
#
#   OMP/MKL threads = auto   -> matmul 0,07 ms, OpenCL engine 14,9-15,5 ms
#   OMP/MKL threads = 4      -> matmul 0,28 ms, OpenCL engine  1,2 ms
#   OMP/MKL threads = 1      -> matmul 0,54 ms, OpenCL engine  3,9 ms
#
# This box lets BLAS spawn one thread per core (100+). The matmul itself is
# fine, but the thread pool saturates the CPU and the OpenCL driver — which
# also needs host threads to enqueue — ends up serialised behind it. The
# result was a *155x* slowdown of the Madhava commitment (0,74 ms -> 117 ms)
# that looked like a GPU or allocator bug and was neither.
#
# 4 threads is the sweet spot here: the matmul stays cheap and the driver
# gets its CPU back. The cap is applied only when the user has not expressed
# a preference, so `OMP_NUM_THREADS=16 men ...` still wins.
#
# This must run before numpy is imported — hence it lives in `__init__`, which
# every entry point (CLI, MCP server, daemon, tests) imports first. NumPy reads
# these variables when it initialises its BLAS backend, not per call.
_BLAS_THREAD_DEFAULT = "4"
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_var, _BLAS_THREAD_DEFAULT)

# Imports preguiçosos via PEP 562. `from .store import Store` no topo puxava
# numpy + embedder + torch em QUALQUER import do pacote. A API pública continua
# igual: `from winnex_claude_men import Store, Doc, collect` funciona.
#
# Medido em 2026-11-09: sozinho isto NÃO baixou o custo do `men statusline`
# (~890 ms), porque o gargalo real está antes — o próprio `site` do venv
# importa torch (718 ms) ao inicializar o interpretador. O ganho aqui é não
# somar dependências no caminho de quem só quer o pacote leve.

__all__ = ["Store", "Doc", "collect", "__version__"]


def __getattr__(name: str):
    if name == "Store":
        from .store import Store

        return Store
    if name in ("Doc", "collect"):
        from . import sources

        return getattr(sources, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + __all__)
