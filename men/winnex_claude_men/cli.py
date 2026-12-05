"""`men` — command line for winnex-claude-men."""

from __future__ import annotations

import argparse
import json
import os
import sys

from .crypto import VaultError, default_home, key_file_path, load_or_create_key
from .redact import scan


def default_index_dir():
    """Mesmo contrato de ``store.default_index_dir``, sem importar ``store``.

    ``store`` importa numpy + embedder. A statusline do Claude Code roda a cada
    atualização de tela, então quanto menos dependência no caminho, melhor.
    (O custo dominante medido continua sendo o ``site`` do venv importando
    torch — ~718 ms — que este ajuste não alcança.)
    """
    from pathlib import Path

    return Path(os.environ.get("WNNX_MEN_HOME", "~/.winnex-men")).expanduser() / "index"

# `Store` só é importado dentro das funções que o usam. Ele puxa numpy +
# embedder (e o torch, ~650 ms), e `men statusline` roda a cada atualização da
# tela do Claude Code — não pode pagar esse custo para ler um manifest JSON.
if False:  # pragma: no cover - apenas para type checkers
    from .store import Store  # noqa: F401


def cmd_build(args) -> int:
    from .sources import collect
    from .store import Store  # tarde: puxa numpy/embedder/torch
    dirs = list(getattr(args, "path", None) or [])
    docs = collect(
        include_observations=not args.no_observations,
        include_prompts=not args.no_prompts,
        include_transcripts=args.transcripts,
        # ── A FONTE QUE SUBSTITUI O `claude-mem.db` NÃO ERA CHAMADA ────────
        #
        # MEDIDO 2026-12-02: `men build --transcripts` nesta máquina deu 337
        # documentos e APAGOU um índice de 5.641. A causa não é o `--transcripts`:
        # é esta chamada não pedir `include_human_prompts`.
        #
        # `include_prompts` lê `~/.claude-mem/claude-mem.db`, que NÃO existe
        # aqui (o plugin nunca foi instalado; `find /` não o acha). Já
        # `read_human_prompts` lê os NOSSOS transcripts — é ele que o próprio
        # módulo documenta como "a substituição dos 4.550 prompts": 1.615
        # documentos nesta máquina, medidos hoje.
        #
        # O resultado era o pior tipo de falha: uma reconstrução que "dá certo",
        # devolve código 0, e entrega 17% do corpus — com a memória antiga já
        # sobrescrita. Ligado por padrão porque é o default são: quem quiser o
        # comportamento antigo passa `--no-human-prompts`.
        include_human_prompts=not args.no_human_prompts,
        directories=dirs,
    )
    if not docs:
        if dirs:
            print(
                f"no text documents found under: {', '.join(dirs)}\n"
                "supported: .md .txt .py .json .yml and other text formats "
                "(binary files need extraction first, e.g. pdftotext)",
                file=sys.stderr,
            )
        else:
            print(
                "no memories found.\n"
                "With no claude-mem database on this machine, point the build at "
                "your own files:\n"
                "    men build --path ~/projetos --path ~/documentos",
                file=sys.stderr,
            )
        return 1
    # ── A RECONSTRUÇÃO PODE ENCOLHER O CORPUS, E NÃO AVISAVA ───────────────
    #
    # MEDIDO 2026-12-02: `mem build` trocou 5.641 documentos por 337 e
    # devolveu SUCESSO. O servidor até imprime um aviso no resultado — mas
    # depois de já ter sobrescrito o índice, e um aviso que chega depois do
    # dano não é um aviso.
    #
    # O que tornava isto perigoso era a combinação: a fonte que sumiu
    # (`claude-mem.db`) não é reconstruível — foi embora do disco —, então a
    # perda é PERMANENTE, e o índice antigo era a única cópia. Quem roda uma
    # reconstrução "para atualizar" perde a memória que não volta.
    #
    # A guarda é a mesma do `os.replace` que o gateway usa para o histórico:
    # a troca é atômica ou não acontece. Reconstruir para MENOS é quase sempre
    # um erro de fonte, não uma decisão.
    #
    # ── E ELA MUDOU DE LUGAR NO MESMO DIA ─────────────────────────────────
    #
    # A primeira versão disto ficava AQUI, imprimindo na saída de erro. Estava
    # no lugar errado, e o erro foi medido: às 14:08 de 02/12 um `python -`
    # qualquer estava reconstruindo o índice lendo documentos de um pipe. Ele
    # não chamava `cmd_build`, não passava por esta função, e teria escrito por
    # cima do índice do mesmo jeito — enquanto o CLI, que tem a guarda, dormia.
    #
    # A guarda que protege um arquivo pertence a quem ESCREVE o arquivo, não a
    # quem costuma chamá-lo. Ela vive agora em `Store._guarda_de_encolhimento`,
    # e vale para `build`, `build_from_vectors` e para qualquer caminho futuro.
    # Esta função só repassa a decisão do usuário (`--force`).
    store = Store(args.index, policy=args.policy or "balanced")
    try:
        store.build(docs, model=args.model, policy=args.policy,
                    force=getattr(args, "force", False))
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def cmd_vault(args) -> int:
    from .store import Store  # tarde: puxa numpy/embedder/torch
    """Show or create the encryption key and report index file permissions."""
    import os

    try:
        key = load_or_create_key(create=not args.check_only)
    except VaultError as exc:
        print(f"vault: {exc}", file=sys.stderr)
        return 1
    path = key_file_path()
    in_env = bool(os.environ.get("WNNX_MEN_KEY"))
    print(f"key source : {'$WNNX_MEN_KEY (not on disk)' if in_env else path}")
    if not in_env:
        print(f"key perms  : {oct(path.stat().st_mode)[-3:]}")
    home = default_home()
    print(f"data dir   : {home}  ({oct(home.stat().st_mode)[-3:]} )" if home.exists() else f"data dir   : {home} (not created)")
    idx = default_index_dir()
    if idx.exists():
        print(f"index dir  : {idx}  ({oct(idx.stat().st_mode)[-3:]})")
        for f in sorted(idx.iterdir()):
            if f.is_file():
                print(f"  {oct(f.stat().st_mode)[-3:]}  {f.name:16} {f.stat().st_size/1e6:8.2f} MB")
    print("\nback this file up separately from the index — without it the index is")
    print("unreadable, and with it the index is readable. That is the point.")
    return 0


def cmd_lock(args) -> int:
    from .store import Store  # tarde: puxa numpy/embedder/torch
    """Rebuild the index with encryption (and shred the old plaintext files)."""
    from .crypto import shred

    idx = default_index_dir() if args.index is None else Store(args.index).dir
    stale = [idx / n for n in ("vectors.npy", "docs.sqlite3", "manifest.json")]
    present = [p for p in stale if p.exists()]
    if present:
        print(f"removing {len(present)} plaintext artefact(s) from the previous index:")
        for p in present:
            print(f"  shredding {p.name} ({p.stat().st_size/1e6:.1f} MB)")
            shred(p)
    print("now run `men build` to write the encrypted index")
    return 0


def cmd_secrets(args) -> int:
    from .store import Store  # tarde: puxa numpy/embedder/torch
    """Count credentials sitting in memory (never prints the values)."""
    store = Store(args.index).load(model=args.model)
    totals: dict[str, int] = {}
    per_doc = []
    for d in store.docs:
        found = scan(d.text)
        if found:
            per_doc.append((d.id, d.meta.get("date", ""), found))
            for k, v in found.items():
                totals[k] = totals.get(k, 0) + v
    print(json.dumps(
        {
            "documents": len(store.docs),
            "documents_with_secrets": len(per_doc),
            "occurrences_by_type": totals,
            "total_occurrences": sum(totals.values()),
            "sample": [{"id": i, "date": t, "types": sorted(f)} for i, t, f in per_doc[:5]],
            "note": "values are never printed; use `men search --full` to read your own memory",
        },
        indent=2, ensure_ascii=False,
    ))
    return 0


def cmd_observe(args) -> int:
    from .store import Store  # tarde: puxa numpy/embedder/torch
    """Generate memories from transcripts with a local model (no API)."""
    from .daemon import pending_sessions, run_once, state_path, load_state, watch

    if args.watch:
        watch(interval=args.interval, min_turns=args.min_turns)
        return 0

    todo = pending_sessions(load_state(state_path()), min_turns=args.min_turns)
    if not todo:
        print("nothing new to summarise")
        return 0
    print(f"{len(todo)} session(s) without memory")
    for s in todo[:10]:
        print(f"  {s.id[:8]}  {s.started}  {s.n_turns:>3} turns  {s.bytes_read/1024:>7.0f} KB  {s.project[:40]}")
    if len(todo) > 10:
        print(f"  ... and {len(todo)-10} more")

    result = run_once(limit=args.limit)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if not result["failed"] else 2


def cmd_observations(args) -> int:
    from .store import Store  # tarde: puxa numpy/embedder/torch
    """List the memories the local observer has produced."""
    from .daemon import load_state, state_path

    obs = load_state(state_path()).get("observations", {})
    if not obs:
        print("no observations yet — run `men observe`")
        return 0
    rows = sorted(obs.values(), key=lambda o: o.get("date", ""), reverse=True)
    print(f"{len(rows)} observation(s)\n")
    for o in rows[: args.limit]:
        print(f"{o.get('date','')}  [{o.get('area','?'):9}] {o.get('title','')[:80]}")
        if o.get("completed"):
            print(f"           feito: {o['completed'][:100]}")
        if o.get("next_steps"):
            print(f"           pendente: {o['next_steps'][:100]}")
    return 0


def cmd_relevance(args) -> int:
    from .store import Store  # tarde: puxa numpy/embedder/torch
    """Compare relevance policies on real queries, end to end."""
    from . import relevance as R

    pol_name = args.policy
    out_rows = {}
    qs = None
    for name in R.POLICIES:
        store = Store(args.index, policy=name).load(model=args.model)
        if qs is None:
            qs = [d.text[:300] for d in store.docs if d.source == "user-prompt"][: args.queries]
        n_obs = n_prompt = proven = 0
        for q in qs:
            out = store.search(q, k=args.k, prove=False, redact=False)
            for h in out["hits"]:
                if h["source"] in ("observer", "claude-mem"):
                    n_obs += 1
                elif h["source"] == "user-prompt":
                    n_prompt += 1
            if out["scope"]["rerank"].get("proven"):
                proven += 1
        out_rows[name] = (n_obs, n_prompt, proven, len(qs))

    print(f"corpus: {len(store.docs)} memórias | {len(qs)} consultas reais | k={args.k}\n")
    head = f"{'política':10} {'destiladas no top-k':>20} {'prompts no top-k':>18} {'provado':>10}"
    print(head); print("-" * len(head))
    for name, (o, p, pr, nq) in out_rows.items():
        print(f"{name:10} {o:>20} {p:>18} {pr}/{nq:>3}")

    if "neutral" in out_rows and "balanced" in out_rows:
        d = out_rows["balanced"][0] - out_rows["neutral"][0]
        print(f"\nbalanço vs neutro: {d:+d} memórias destiladas no top-k")
        print("(mesmas consultas; o índice é idêntico — muda só a reponderação na consulta)")
    return 0


def cmd_receipts(args) -> int:
    from .store import Store  # tarde: puxa numpy/embedder/torch
    """Inspect and verify the AAR receipt chain."""
    from .aar import ReceiptLedger

    ledger = ReceiptLedger()
    if args.verify:
        print(json.dumps(ledger.verify(), indent=2, ensure_ascii=False))
        return 0 if ledger.verify()["ok"] else 2

    items = ledger.receipts()
    if not items:
        print("no receipts yet — every memory_search writes one")
        return 0
    print(f"{len(items)} recibo(s) | cadeia: {ledger.verify()['ok']}\n")
    for r in items[-args.limit:]:
        a, e, o = r["action"], r["evidence"], r["outcome"]
        print(f"[{r['seq']:>4}] {r['timestamp']}  {a['action']}  agente={a['agent_id']}")
        print(f"       cobertura={e['coverage']['mode']}  examinados={e.get('candidates_examined')} "
              f"excluídos={e.get('candidates_excluded_by_bound')} retornou={o.get('returned')}")
        if a.get("purpose"):
            print(f"       propósito: {a['purpose'][:70]}")
        print(f"       hash={r['chain_hash'][:24]}...  prev={r['prev_hash'][:16]}...")
    return 0


def _native_status(verbose: bool = False) -> str | None:
    """Delegate to the compiled statusline when it exists.

    Measured 2026-11-10: the Python path costs ~0,83 s per call, of which
    ~0,80 s is the interpreter importing torch through a `torchvision_fix.pth`
    in site-packages. The native binary reads the same three files (manifest,
    log, nvidia-smi) in ~0,025 s and prints the identical line. The Claude Code
    statusline is re-run on every screen update, so this is the one place where
    dropping Python is worth a compiled artifact.

    Returns None when the binary is absent or fails, so the Python path stays
    the reference implementation and a missing build never breaks the bar.
    """
    import subprocess
    from pathlib import Path

    candidates = []
    env = os.environ.get("WNNX_MEN_STATUS_BIN")
    if env:
        candidates.append(Path(env))
    # Beside the package (editable install), and the documented build output.
    here = Path(__file__).resolve().parent
    candidates.append(here.parent / "native" / "men_status")
    candidates.append(Path.home() / ".winnex-men" / "bin" / "men_status")

    for path in candidates:
        if not (path.is_file() and os.access(path, os.X_OK)):
            continue
        try:
            out = subprocess.run(
                [str(path), *(["--verbose"] if verbose else [])],
                capture_output=True, text=True, timeout=2,
            )
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.rstrip("\n")
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def cmd_statusline(args) -> int:
    """Uma linha para a statusline do Claude Code.

    Precisa ser barata: o Claude Code chama isto a cada atualização da tela.
    Por isso NÃO importa torch nem carrega o índice — lê o manifest (JSON), o
    log (últimas linhas) e o nvidia-smi. Qualquer falha degrada para um texto
    curto, nunca para um traceback na sua tela.

    Quando o binário nativo está compilado (`native/men_status`), esta função
    delega a ele e não executa nada em Python — ver `_native_status`. O caminho
    Python abaixo continua sendo a referência e o fallback.
    """
    native = _native_status(getattr(args, "verbose", False))
    if native is not None:
        print(native)
        return 0

    import subprocess
    from pathlib import Path

    home = Path(os.environ.get("WNNX_MEN_HOME", "~/.winnex-men")).expanduser()
    index_dir = Path(args.index) if args.index else home / "index"

    # --- índice ---
    count = dim = None
    try:
        m = json.loads((index_dir / "manifest.json").read_text())
        count, dim = m.get("count"), m.get("dim")
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        pass

    # --- dispositivo: mesma regra do embedder, sem importar torch ---
    device, free_gb = "cpu", None
    forced = (os.environ.get("WNNX_MEN_DEVICE") or "auto").lower()
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        free_gb = int(out.stdout.strip().splitlines()[0]) / 1024
    except Exception:  # noqa: BLE001 - sem driver, sem GPU, sem problema
        free_gb = None
    if forced in ("cpu", "cuda"):
        device = forced
    elif free_gb is not None:
        device = "cuda" if free_gb >= 2.5 else "cpu"  # _MIN_CUDA_FREE_GB

    # --- atividade recente (últimas linhas do log) ---
    searches = startups = 0
    try:
        with (home / "men.log").open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh.readlines()[-200:]:
                if '"event": "search"' in line:
                    searches += 1
                elif '"event": "startup"' in line:
                    startups += 1
    except FileNotFoundError:
        pass

    if count is None:
        print("🧠 men: sem índice")
        return 0

    gpu = "gpu" if device == "cuda" else "cpu"
    extra = f" · {free_gb:.1f}GB livre" if free_gb is not None else ""
    print(f"🧠 men {count} · {gpu}{extra} · {searches} busca(s)")
    if args.verbose:
        print(f"   índice: {index_dir} · dim={dim} · {startups} inicialização(ões) no log")
    return 0


def cmd_log(args) -> int:
    from .store import Store  # tarde: puxa numpy/embedder/torch
    """Mostra o log de atividade do MCP: inicializações e recuperações."""
    from .server import LOG_PATH

    if not LOG_PATH.exists():
        print(f"sem log ainda em {LOG_PATH}")
        print("o log é escrito quando o MCP winnex-men inicia e a cada memory_search")
        return 0

    rows = []
    with LOG_PATH.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if args.event:
        rows = [r for r in rows if r.get("event") == args.event]
    rows = rows[-args.limit:]

    if not rows:
        print("nenhum evento no filtro")
        return 0

    for r in rows:
        ts = r.get("ts", "")[:19].replace("T", " ")
        ev = r.get("event")
        if ev == "startup":
            dev = r.get("device") or "?"
            free = r.get("vram_free_gb")
            where = f"{dev}" + (f" ({free}GB livre)" if free is not None else "")
            if r.get("built"):
                src = ", ".join(f"{k}={v}" for k, v in (r.get("sources") or {}).items())
                print(f"{ts}  STARTUP  {r.get('count')} memórias · dim={r.get('dim')} · {src} · {where}")
                print(f"{'':21s} modelo={r.get('model')} · construído={r.get('built_at')}")
            else:
                print(f"{ts}  STARTUP  sem índice ({r.get('index_dir') or r.get('error')}) · {where}")
        elif ev == "search":
            hits = r.get("returned")
            viol = r.get("bound_violations")
            flag = "✔" if viol == 0 else "✘"
            proven = " · top-K provado" if r.get("topk_proven") else ""
            print(
                f"{ts}  BUSCA    {r.get('ms')}ms · {hits} resultado(s) · "
                f"{flag} violações={viol} · índice={r.get('indexed')}{proven}"
            )
            ids = r.get("ids") or []
            print(
                f"{'':21s} top={r.get('top_score')} · "
                f"{','.join(r.get('sources') or []) or '-'}"
                + (f" · {', '.join(ids[:3])}" if ids else "")
                + f" · q#{r.get('query_digest')}"
            )
        else:
            print(f"{ts}  {ev}  {json.dumps({k: v for k, v in r.items() if k not in ('ts', 'event')}, ensure_ascii=False)}")
    print(f"\n{LOG_PATH}  ({len(rows)} evento(s) exibido(s))")
    return 0


def cmd_merge(args) -> int:
    """Add new memories from the transcripts, keeping everything already indexed.

    Written because the obvious command is the dangerous one. `build` replaces
    the corpus, and when the claude-mem database is gone a "rebuild from
    transcripts" silently drops from 4.842 documents to 1.025 — most of which
    are duplicates of what is already there. `merge` is additive: existing
    documents keep their position and vectors, only genuinely new text is
    embedded and appended.
    """
    from .sources import read_human_prompts, read_transcripts
    from .store import Store, default_index_dir

    store = Store(args.index or default_index_dir()).load()
    before = len(store.docs)
    sources = read_human_prompts() + (read_transcripts() if args.transcripts else [])
    if not sources:
        print("nenhuma fonte disponível nos transcripts")
        return 1

    manifest = store.merge_documents(sources, verbose=True)
    after = manifest.get("count", len(store.docs))
    print(f"{before} → {after} documentos (+{after - before})")
    if after > before:
        from .embedder import release_cuda

        store.embedder = None
        release_cuda()
    return 0


def cmd_doctor(args) -> int:
    """Check that what is *running* matches what is on disk.

    Written after a measured failure (2026-11-10): every layer was configured
    correctly, the MCP said "Connected", and the agent still ran code from
    hours earlier because the server process predated the edits. Configuration
    checks cannot catch that — only comparing process start time against file
    mtime can.

    Reports, in order of how often it bites:
      1. MCP servers running older code than the package on disk;
      2. the statusline binary (present? newer than the Python fallback?);
      3. the encryption key and index permissions;
      4. whether an index exists at all, and whether it can be rebuilt.
    """
    import subprocess
    from pathlib import Path

    pkg_dir = Path(__file__).resolve().parent
    ok = True
    brief = getattr(args, "brief", False)

    def mark(state: str, label: str, detail: str = "") -> None:
        nonlocal ok
        if state == "fail":
            ok = False
        if brief:
            return  # silent when healthy; the caller prints one line if not
        icon = {"ok": "✔", "warn": "!", "fail": "✘"}[state]
        print(f"  {icon} {label}" + (f"  — {detail}" if detail else ""))

    # --- 1. code on disk vs code in the running processes -----------------
    newest = max(p.stat().st_mtime for p in pkg_dir.glob("*.py"))
    newest_name = max(pkg_dir.glob("*.py"), key=lambda p: p.stat().st_mtime).name
    if not brief:
        print("código e processos")

    try:
        out = subprocess.run(
            ["pgrep", "-af", "winnex_claude_men.server"],
            capture_output=True, text=True, timeout=5,
        )
        pids = [ln.split()[0] for ln in out.stdout.splitlines() if ln.strip()]
    except (OSError, subprocess.SubprocessError):
        pids = []

    if not pids:
        mark("ok", "nenhum servidor MCP ocioso em execução")
    for pid in pids:
        try:
            # /proc/<pid> is the only honest source for "when did this start".
            started = Path(f"/proc/{pid}").stat().st_mtime
        except OSError:
            continue
        if started < newest:
            lag = (newest - started) / 60.0
            mark(
                "fail",
                f"servidor MCP pid {pid} roda código {lag:.0f} min mais velho",
                f"{newest_name} mudou depois que ele subiu; reinicie a sessão",
            )
        else:
            mark("ok", f"servidor MCP pid {pid} está atualizado")

    # --- 2. statusline ----------------------------------------------------
    native = Path.home() / ".winnex-men" / "bin" / "men_status"
    src = pkg_dir.parent / "native" / "men_status"
    if native.is_file() and os.access(native, os.X_OK):
        if src.is_file() and native.stat().st_mtime < src.stat().st_mtime:
            mark("warn", "statusline nativo mais velho que o fonte", "rode: make -C native install")
        else:
            mark("ok", "statusline nativo presente e atualizado")
    else:
        mark("warn", "statusline nativo ausente", "cai no Python (~0,83 s/refresh)")

    # --- 3. vault ---------------------------------------------------------
    if not brief:
        print("criptografia")
    try:
        from .crypto import key_file_path, load_or_create_key

        load_or_create_key(create=False)
        kp = key_file_path()
        mode = kp.stat().st_mode & 0o777
        if mode & 0o077:
            mark("fail", f"chave com permissão {oct(mode)[-3:]}", f"chmod 600 {kp}")
        else:
            mark("ok", f"chave presente, permissão {oct(mode)[-3:]}")
    except Exception as exc:  # noqa: BLE001 - doctor must never raise
        mark("fail", "chave não utilizável", f"{type(exc).__name__}: {exc}")

    # --- 4. index ---------------------------------------------------------
    if not brief:
        print("índice")
    from .store import MANIFEST_FILE, Store, default_index_dir

    d = default_index_dir()
    mf = d / MANIFEST_FILE
    if not mf.exists():
        mark("fail", "sem índice", f"esperado em {mf}")
    else:
        m = json.loads(mf.read_text())
        mode = d.stat().st_mode & 0o777
        mark("ok" if not (mode & 0o077) else "fail", f"índice com {m.get('count')} docs",
             f"dir {oct(mode)[-3:]} · dim {m.get('dim')}")
        # Can it be rebuilt? The claude-mem database is the usual source and it
        # disappears whenever the plugin is disabled.
        from .sources import collect

        try:
            recoverable = len(collect(include_transcripts=True))
        except Exception:  # noqa: BLE001
            recoverable = -1
        if recoverable == 0:
            mark("fail", "índice não reconstruível", "nenhuma fonte disponível (veja README)")
        elif recoverable > 0:
            mark("ok", f"reconstruível a partir de transcripts ({recoverable} docs)")

    if getattr(args, "brief", False):
        # SessionStart hook path: stay silent when healthy, one line when not.
        # A hook that prints on every session start becomes noise and gets
        # ignored — which is how the stale-server problem survived unnoticed.
        if not ok:
            print("⚠ winnex-men: rode `men doctor` — há problema de integração")
        return 0 if ok else 1

    print()
    print("tudo certo" if ok else "há problemas acima que precisam de ação")
    return 0 if ok else 1


def cmd_status(args) -> int:
    from .store import Store  # tarde: puxa numpy/embedder/torch
    store = Store(args.index)
    try:
        store.load()
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"not built: {exc}")
        return 1
    print(json.dumps({"index_dir": str(store.dir), **store.manifest}, indent=2, ensure_ascii=False))
    return 0


def cmd_search(args) -> int:
    from .store import Store  # tarde: puxa numpy/embedder/torch
    store = Store(args.index).load(model=args.model)
    out = store.search(args.query, k=args.k, prove=not args.no_prove)
    sc = out["scope"]
    print(
        f"\n{sc['indexed']} memories · {sc['latency_ms']:.2f} ms search "
        f"+ {sc['embed_ms']:.0f} ms embed · {sc['bound_violations']} bound violations"
    )
    if "topk_exact_match" in sc:
        mark = "exact" if sc["topk_exact_match"] else f"overlap {sc['topk_overlap']:.0%}"
        print(f"top-K proven {mark} · pruned by bound: {sc['pruned_by_bound']}")
    for n, hit in enumerate(out["hits"], 1):
        head = hit["text"].splitlines()[0][:160]
        when = hit["meta"].get("date", "")
        print(f"\n{n:2}. [{hit['score']:.3f}] {hit['id']} {when} · {hit['source']}")
        print(f"    {head}")
        rest = hit["text"][len(head):].strip()
        if rest and args.full:
            print("    " + rest[:1200].replace("\n", "\n    "))
    if args.full:
        print("(texto cru: impresso localmente, nunca enviado a um agente)\n")
    print()
    return 0


def cmd_mcp_config(args) -> int:
    from .store import Store  # tarde: puxa numpy/embedder/torch
    """Print the JSON block to paste into a Claude Code MCP config."""
    from . import __version__

    entry = {
        "mcpServers": {
            "winnex-men": {
                "command": sys.executable,
                "args": ["-m", "winnex_claude_men.server"],
                "env": {
                    "WNNX_MEN_HOME": str(default_index_dir().parent),
                    "WNNX_MEN_VERSION": __version__,
                },
            }
        }
    }
    print(json.dumps(entry, indent=2))
    return 0


def cmd_serve(args) -> int:
    from .store import Store  # tarde: puxa numpy/embedder/torch
    from .server import main as serve

    serve()
    return 0


def cmd_verify(args) -> int:
    from .store import Store  # tarde: puxa numpy/embedder/torch
    """Honest self-check: Madhava vs brute force, on real queries."""
    store = Store(args.index).load(model=args.model)
    rep = verify(store)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["recall_at_k"] >= args.min_recall else 2


def verify(store: Store, n_queries: int = 40, k: int = 10) -> dict:
    from .store import Store  # tarde: puxa numpy/embedder/torch
    """Measure recall against exhaustive search, using real past prompts."""
    import numpy as np

    vecs = np.asarray(store._vectors())
    queries = [d.text for d in store.docs if d.source == "user-prompt"][:n_queries]
    if not queries:
        queries = [d.text[:200] for d in store.docs[:n_queries]]

    score_recall, id_recall, latencies = [], [], []
    violations = 0
    for q in queries:
        # Mesma truncagem do caminho real: `Store.search` -> `encode_query`,
        # que corta em `Embedder.MAX_CHARS` (4.000). Antes o verify cortava em
        # 500 e o embedding mudava para 24 das 40 queries — comparava dois
        # caminhos diferentes e reportava recall 0,80 em vez de ~1,0.
        qv = store.embedder.encode_query(q)
        r = store.engine.search(qv)
        got = np.asarray(r.indices).ravel()[:k].astype(int)
        scores = vecs @ qv
        order = np.argsort(-scores)
        kth = float(scores[order[k - 1]])

        # Score-level recall is the honest metric here: the corpus holds exact
        # duplicates, so id-level recall can report < 1 while being perfectly
        # correct (two distinct ids, identical vector, tie broken arbitrarily).
        score_recall.append(float(np.mean(scores[got] >= kth - 1e-5)))
        id_recall.append(len(set(got.tolist()) & set(order[:k].tolist())) / k)
        latencies.append(float(getattr(r, "latency_ms", 0.0) or 0.0))
        violations += int(getattr(r, "bound_violations", 0))

    dup_groups = {}
    for d in store.docs:
        dup_groups.setdefault(d.text, []).append(d.id)
    dup_docs = sum(len(v) for v in dup_groups.values() if len(v) > 1)

    return {
        "indexed": len(store.docs),
        "dim": store.manifest.get("dim"),
        "model": store.manifest.get("model"),
        "queries": len(queries),
        "k": k,
        "recall_at_k": round(float(np.mean(score_recall)), 4),
        "recall_min": round(float(np.min(score_recall)), 4),
        "recall_id_at_k": round(float(np.mean(id_recall)), 4),
        "duplicate_docs": dup_docs,
        "latency_ms_p50": round(float(np.percentile(latencies, 50)), 3),
        "bound_violations": violations,
        "method": (
            "Madhava top-K vs exhaustive float32 dot product on the same vectors; "
            "recall_at_k is score-level (tie-tolerant), recall_id_at_k is not"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("men", description="Local, proven memory for Claude Code (Madhava).")
    p.add_argument("--index", default=None, help="index directory (default ~/.winnex-men/index)")
    p.add_argument("--model", default=None, help="embedding model id override")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build/rebuild the index")
    b.add_argument("--policy", default=None, help="relevance policy: neutral | balanced")
    b.add_argument("--transcripts", action="store_true", help="also index raw JSONL transcripts")
    b.add_argument("--no-prompts", action="store_true")
    b.add_argument("--no-observations", action="store_true")
    b.add_argument(
        "--no-human-prompts",
        action="store_true",
        help="skip the user's own turns in the Claude Code transcripts "
        "(the source that REPLACES claude-mem.db on machines that never ran it)",
    )
    b.add_argument(
        "--path",
        action="append",
        metavar="DIR",
        help="index a directory of your own files (repeatable). This is what "
        "makes the tool work without the claude-mem plugin: any folder of "
        "notes, docs or source becomes a corpus.",
    )
    b.add_argument(
        "--force",
        action="store_true",
        help="rebuild even when the new corpus is SMALLER than the current "
        "index (otherwise the build refuses: shrinking usually means a source "
        "disappeared, and the loss is permanent)",
    )
    b.set_defaults(func=cmd_build)

    s = sub.add_parser("search", help="search memory")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=8)
    s.add_argument("--full", action="store_true", help="print full memory text")
    s.add_argument("--no-prove", action="store_true", help="skip the exact top-K check")
    s.set_defaults(func=cmd_search)

    ob = sub.add_parser("observe", help="generate new memories from transcripts, locally")
    ob.add_argument("--watch", action="store_true", help="keep running in the background")
    ob.add_argument("--interval", type=int, default=300, help="seconds between checks (with --watch)")
    ob.add_argument("--limit", type=int, default=None, help="max sessions this run")
    ob.add_argument("--min-turns", type=int, default=2)
    ob.set_defaults(func=cmd_observe)

    ol = sub.add_parser("observations", help="list memories produced locally")
    ol.add_argument("--limit", type=int, default=30)
    ol.set_defaults(func=cmd_observations)

    rl = sub.add_parser("relevance", help="compare relevance policies on real queries")
    rl.add_argument("--policy", default="balanced", help="policy used to load the store")
    rl.add_argument("--k", type=int, default=10)
    rl.add_argument("--queries", type=int, default=60)
    rl.set_defaults(func=cmd_relevance)

    sl = sub.add_parser("statusline", help="one-line status for the Claude Code statusline")
    sl.add_argument("--verbose", action="store_true", help="add a second detail line")
    sl.set_defaults(func=cmd_statusline)

    lg = sub.add_parser("log", help="activity log: MCP startups and memory recalls")
    lg.add_argument("--limit", type=int, default=30, help="how many events to show")
    lg.add_argument("--event", choices=["startup", "search"], help="filter by event type")
    lg.set_defaults(func=cmd_log)

    rc = sub.add_parser("receipts", help="AAR receipts: agent actions + retrieval evidence")
    rc.add_argument("--verify", action="store_true", help="verify the hash chain")
    rc.add_argument("--limit", type=int, default=10)
    rc.set_defaults(func=cmd_receipts)

    mg = sub.add_parser("merge",
                        help="add new memories from transcripts, keeping what is indexed")
    mg.add_argument("--transcripts", action="store_true",
                    help="also merge the assistant/user chunks (bigger, diluted)")
    mg.add_argument("--index", help="index directory (default: the production one)")
    mg.set_defaults(func=cmd_merge)

    dr = sub.add_parser("doctor", help="check that what is RUNNING matches what is on disk")
    dr.add_argument("--brief", action="store_true",
                    help="silent when healthy; one line when not (for the SessionStart hook)")
    dr.set_defaults(func=cmd_doctor)

    st = sub.add_parser("status", help="show index manifest")
    st.set_defaults(func=cmd_status)

    vlt = sub.add_parser("vault", help="encryption key + index permissions")
    vlt.add_argument("--check-only", action="store_true", help="do not create a key")
    vlt.set_defaults(func=cmd_vault)

    lk = sub.add_parser("lock", help="shred plaintext index files from older versions")
    lk.set_defaults(func=cmd_lock)

    sc = sub.add_parser("secrets", help="count credentials stored in memory (values hidden)")
    sc.set_defaults(func=cmd_secrets)

    v = sub.add_parser("verify", help="recall vs brute force on real prompts")
    v.add_argument("--min-recall", type=float, default=0.99)
    v.set_defaults(func=cmd_verify)

    m = sub.add_parser("mcp-config", help="print the MCP config block")
    m.set_defaults(func=cmd_mcp_config)

    sv = sub.add_parser("serve", help="run the MCP server (stdio)")
    sv.set_defaults(func=cmd_serve)

    args = p.parse_args(argv)
    return args.func(args)
