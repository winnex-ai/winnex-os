"""winnex-claude-men — local, proven memory for Claude Code, on the Madhava engine."""

import os as _os

__version__ = "0.1.0"

# --- A REGRA DO §56, INSTALADA ANTES DE QUALQUER IMPORTAÇÃO ----------------
#
# Este pacote mora DENTRO da árvore e é importado pelo `winnex-men-observer`.
# O TREE §56 diz: "a stack não usa CUDA em lugar nenhum". O §68 achou três
# violações vivas depois de a regra estar escrita, e o §189 achou a quarta:
# o caminho `sentence_transformers -> torch -> torch.cuda` do `embedder.py`,
# alcançável sempre que `WNNEX_MEN_EMBED_URL` não estava definida.
#
# O guarda `gateway/sem_cuda.py` existia desde 2026-11-27, mas `gateway/` não
# está no `sys.path` deste pacote — então ele protegia os processos do gateway
# e deixava este de fora. Uma regra que vale para alguns processos não é uma
# regra; é um hábito.
#
# Aqui ele é instalado na PRIMEIRA linha, no mesmo lugar e pelo mesmo motivo
# que o teto de threads do BLAS logo abaixo: `__init__` é o único ponto que
# todo entry point (CLI, servidor MCP, daemon, testes) importa antes de tudo.
# Se o guarda falhar ao instalar, o processo segue — perder a proteção não
# pode impedir a memória de funcionar —, mas o motivo vai para stderr.
try:  # noqa: SIM105 - o try existe para nunca quebrar o import do pacote
    import sys as _sys
    from pathlib import Path as _Path

    _raiz = _Path(__file__).resolve().parent.parent.parent
    if str(_raiz / "gateway") not in _sys.path:
        _sys.path.insert(0, str(_raiz / "gateway"))
    import sem_cuda as _sem_cuda  # noqa: F401  (o import é o efeito)
except Exception as _exc:  # noqa: BLE001 - degradar é melhor que não subir
    _sys.stderr.write(
        f"[winnex-men] AVISO: o guarda sem_cuda nao foi instalado ({_exc}). "
        "A stack nao usa CUDA (TREE §56); este processo nao esta protegido "
        "por gate.\n"
    )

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
