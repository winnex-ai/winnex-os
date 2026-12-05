"""Background memory generation — the loop that keeps memory current.

Runs in the user's session (systemd --user or a plain background process),
watches the Claude Code transcript directory, and summarises any session it
has not seen yet. State is a small JSON file so restarts never redo work.
"""

from __future__ import annotations

import json
import os
import signal
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .embedder import release_cuda
from .observer import LocalObserver, Observation
from .store import Store, default_index_dir
from .transcripts import Session, iter_sessions, load_session


def state_path(home: Path | None = None) -> Path:
    base = home or Path(os.environ.get("WNNX_MEN_HOME", "~/.winnex-men")).expanduser()
    return base / "observer-state.json"


def load_state(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            return {}
    return {}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _signature(session: Session) -> str:
    """A session is 'done' once summarised at this size; growth re-queues it."""
    return f"{session.bytes_read}:{session.n_turns}"


def pending_sessions(state: dict, min_turns: int = 2) -> list[Session]:
    done = state.get("sessions", {})
    out = []
    for session in iter_sessions(newest_first=False, min_turns=min_turns):
        if done.get(session.id) == _signature(session):
            continue
        out.append(session)
    return out


def run_once(
    observer: LocalObserver | None = None,
    *,
    limit: int | None = None,
    verbose: bool = True,
    rebuild_index: bool = True,
) -> dict:
    """Summarise every new session, then fold the results into the index."""
    path = state_path()
    state = load_state(path)
    todo = pending_sessions(state)
    if limit:
        todo = todo[:limit]
    if not todo:
        return {"new_sessions": 0, "observations": 0, "failed": []}

    own_observer = observer is None
    if own_observer:
        observer = LocalObserver(verbose=verbose).load()
    observations, failed = observer.summarise_many(todo, progress=verbose)

    state.setdefault("sessions", {})
    for session in todo:
        if session.id in failed:
            continue
        state["sessions"][session.id] = _signature(session)
    state.setdefault("observations", {})
    for obs in observations:
        state["observations"][obs.session_id] = asdict(obs)
    state["last_run"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    save_state(path, state)

    # Fold AFTER releasing the summariser: Qwen3-4B holds ~7.8 GB of VRAM and
    # the embedder needs ~0.3 GB, so on a 16 GB card the two would fit, but
    # only one is needed at a time. Releasing first keeps the peak low and
    # costs nothing — the fold reloads the embedder either way.
    # An observer loaded here is ours to release; watch() reloads it on the
    # net poll, so keeping it resident would pin the card for the idle gap.
    if own_observer:
        release_observer(observer, verbose=verbose)

    if rebuild_index and observations:
        _fold_into_index(observations, verbose=verbose)

    return {
        "new_sessions": len(todo),
        "observations": len(observations),
        "failed": failed,
        "last_run": state["last_run"],
    }


def release_observer(observer: LocalObserver | None, verbose: bool = True) -> None:
    """Drop the summariser's weights so the GPU goes back to whoever needs it.

    The 4B observer holds ~11 GB of a 16 GB card. Keeping it resident between
    polls is why every other consumer — the MCP server's embedder, a benchmark,
    a training run — saw a full GPU and either fell back to CPU or died with
    "CUDA error: out of memory". Re-loading costs ~6 s every five minutes and
    saves 11 GB of idle VRAM, which is not a close call.
    """
    if observer is None:
        return
    # Drop the references *and* collect before emptying the cache. Measured
    # 2026-11-10: with the references only nulled, the process kept reporting
    # ~1.5 GB to the driver while the log said "released" — the allocator still
    # saw live blocks and did not hand them back. See embedder.release_cuda.
    model = observer.model
    observer.model = None
    observer.tokenizer = None
    if model is not None:
        try:
            model.to("cpu")  # move the weights off the card before freeing
        except Exception:  # noqa: BLE001 - a broken move must not block the free
            pass
    del model
    if verbose:
        print("observer: released model (VRAM returned to the system)")
    release_cuda()


def _fold_into_index(observations: list[Observation], verbose: bool = True) -> None:
    """Add new observations to the index.

    Only the new documents are embedded; the stored vectors are reused for
    everything already indexed. The previous version re-embedded the whole
    corpus on every fold — ~46 s of GPU to add a single observation, every
    five minutes — and, worse, it **never released the embedder afterwards**.
    Measured 2026-11-10: that leftover embedder was the 4.6 GB the idle
    ``men observe --watch`` held on a 16 GB card, which is why the README's
    claim of "0 MiB at rest" did not match the machine.

    Correctness is preserved because the merged matrix is written in the same
    order as the merged document list: `docs` and `vectors` are extended
    together, so index i still means document i. A crash mid-fold leaves the
    old index untouched (build writes both files via atomic replace).
    """
    store = Store(default_index_dir())
    try:
        store.load()
    except (FileNotFoundError, RuntimeError):
        return  # nothing to fold into yet

    # Everything from here on must release the embedder on *every* exit path.
    # `load()` already built it (~1.2 GB of VRAM), so an early `return` used
    # to leave it behind — and that path is the common one, since most polls
    # add nothing. Measured 2026-11-10: the idle watcher sat on 1.5 GB for
    # exactly this reason while printing "released model" every round.
    try:
        known = {d.id for d in store.docs}
        fresh = [o.to_doc() for o in observations if o.to_doc().id not in known]
        if not fresh:
            return
        if verbose:
            print(f"index: adding {len(fresh)} new observations")

        new_vecs = store.embedder.encode_documents([d.text for d in fresh])
        old = np.asarray(store._vectors(), dtype=np.float32)
        merged_vecs = np.vstack([old, np.asarray(new_vecs, dtype=np.float32)])
        store.build_from_vectors(store.docs + fresh, merged_vecs, verbose=verbose)
    finally:
        store.embedder = None
        store.engine = None
        release_cuda()


def wait_for_gpu(min_free_gb: float = 7.0, timeout_s: int = 1800, verbose: bool = True) -> bool:
    """Block until the GPU has room for the observer model.

    Two observers can legitimately want the GPU at once (a manual batch run
    and the systemd service). Failing with an OutOfMemoryError there is a
    self-inflicted error: the work is not urgent, so waiting is correct.
    """
    import shutil
    import subprocess

    if not shutil.which("nvidia-smi"):
        return True
    deadline = time.time() + timeout_s
    warned = False
    while time.time() < deadline:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10,
            )
            free_mb = int(out.stdout.strip().splitlines()[0])
        except Exception:  # noqa: BLE001 - no driver, no GPU, no problem
            return True
        if free_mb / 1024 >= min_free_gb:
            if warned and verbose:
                print(f"observer: GPU free again ({free_mb/1024:.1f} GB)")
            return True
        if verbose and not warned:
            print(f"observer: waiting for GPU ({free_mb/1024:.1f} GB free, need {min_free_gb:.1f})")
            warned = True
        time.sleep(30)
    return False


def watch(
    interval: int = 300,
    min_turns: int = 2,
    verbose: bool = True,
    on_run=None,
) -> None:
    """Poll forever. Ctrl-C or SIGTERM exits cleanly.

    The model is loaded *inside* each run and released at the end of it. That
    is the whole point: this process must not sit on 11 GB of a 16 GB card
    while it is idle, or every other GPU consumer on the machine fails.
    """
    running = True

    # ── O HANDLER PRECISA ACORDAR O `join`, NÃO SÓ MARCAR UM FLAG ─────────
    #
    # MEDIDO 2026-12-02: `systemctl --user restart winnex-men-observer`
    # terminava sempre em `status=9/KILL` / "Failed with result 'timeout'".
    #
    # A causa não era o prazo: `signal.signal()` só roda no thread PRINCIPAL,
    # e o principal estava dentro de um `join(TETO_S)` com `TETO_S = 900`.
    # O handler era postergado até o `join` voltar — quinze minutos depois.
    # Um `running = False` que só é escrito depois do trabalho terminar não
    # para nada; ele registra que já parou.
    #
    # Agora o handler levanta `PararAgora` no ponto onde o Python o executa
    # (as fatias de `join`/`sleep` devolvem o controle ao interpretador), e o
    # laço sai sem completar o resumo em curso. O `release_cuda()` do `finally`
    # devolve a placa — que é o que o `TimeoutStopSec` estava esperando.
    class _Parar(Exception):
        pass

    def stop(*_):
        nonlocal running
        running = False
        raise _Parar

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    if verbose:
        print(f"observer: watching every {interval}s — Ctrl-C to stop")
    try:
        while running:
            try:
                if not wait_for_gpu(verbose=verbose):
                    if verbose:
                        print("observer: GPU stayed busy; idling until the next poll")
                    release_cuda()
                else:
                    result = run_once(None, verbose=verbose)
                    if verbose and result["new_sessions"]:
                        print(
                            f"observer: {result['observations']}/{result['new_sessions']} "
                            f"summarised at {result.get('last_run')}"
                        )
                    if on_run:
                        on_run(result)
            except _Parar:
                raise
            except Exception as exc:  # noqa: BLE001 - a daemon must survive its own errors
                if verbose:
                    print(f"observer: run failed ({type(exc).__name__}: {exc})")
                release_cuda()
            for _ in range(interval):
                if not running:
                    break
                time.sleep(1)
    except _Parar:
        if verbose:
            print("observer: parado por sinal; devolvendo a GPU")
    finally:
        release_cuda()
    if verbose:
        print("observer: stopped")
