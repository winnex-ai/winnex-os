"""CLI de construção e consulta das bases do site (formato v2 do men).

Uso:
    python -m winnex_men_nano.cli build --base docs --root /caminho/docs
    python -m winnex_men_nano.cli build --base geral --wiki x.parquet --chat y.parquet
    python -m winnex_men_nano.cli search --base geral --query "capital da Franca"
    python -m winnex_men_nano.cli info --base geral
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .memory import BASES, SITE_POLICY, build_store, load_store
from .sources import (collect_conversation, collect_dataset, collect_docs,
                      collect_wikipedia)


def cmd_build(args) -> int:
    partes = []
    if args.root:
        d = collect_docs(args.root)
        print(f"docs.winnex.ai: {len(d)} trechos")
        partes.append(d)
    if args.wiki:
        g = collect_wikipedia(args.wiki, limit=args.limit)
        print(f"wikipedia pt: {len(g)} trechos")
        partes.append(g)
    if args.chat:
        c = collect_conversation(args.chat, limit=args.limit)
        print(f"conversação pt: {len(c)} pares")
        partes.append(c)
    if args.parquet:
        g = collect_dataset(args.parquet, limit=args.limit)
        print(f"dataset: {len(g)} itens")
        partes.append(g)

    if not partes:
        print("nada a indexar: informe --root, --wiki, --chat ou --parquet", file=sys.stderr)
        return 2

    vistos, docs = set(), []
    for p in partes:
        for d in p:
            if d.id not in vistos:
                vistos.add(d.id)
                docs.append(d)
    print(f"total após dedup: {len(docs)}")

    store, mf = build_store(args.base, docs, verbose=True)
    print(json.dumps({k: mf[k] for k in
                      ("count", "dim", "model", "index_version", "encrypted_at_rest",
                       "documents_containing_secrets") if k in mf}, indent=2))
    return 0


def cmd_search(args) -> int:
    store = load_store(args.base)
    r = store.search(args.query, k=args.k, prove=True, redact=False)

    if not r["hits"]:
        print("SEM RESULTADO")
        return 0

    for h in r["hits"]:
        print(f"[{h['score']:.4f} cos={h['cosine']:.4f} w={h['weight']:.2f}] "
              f"{h['source']}")
        print("   " + h["text"][:200].replace("\n", " "))

    sc = r["scope"]
    print()
    print(f"prova: topk_proven={sc.get('topk_proven')} "
          f"violacoes={sc.get('bound_violations')} "
          f"overlap={sc.get('topk_id_overlap')}")
    print(f"claim: {sc.get('claim')}")
    return 0


def cmd_info(args) -> int:
    mf = BASES[args.base] / "manifest.json"
    if not mf.exists():
        print(f"sem índice em {BASES[args.base]}", file=sys.stderr)
        return 1
    print(mf.read_text())
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="winnex-men-nano")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--base", choices=sorted(BASES), required=True)
    b.add_argument("--root"); b.add_argument("--wiki"); b.add_argument("--chat")
    b.add_argument("--parquet"); b.add_argument("--limit", type=int, default=None)
    b.set_defaults(func=cmd_build)

    s = sub.add_parser("search")
    s.add_argument("--base", choices=sorted(BASES), required=True)
    s.add_argument("--query", required=True)
    s.add_argument("-k", type=int, default=4)
    s.set_defaults(func=cmd_search)

    i = sub.add_parser("info")
    i.add_argument("--base", choices=sorted(BASES), required=True)
    i.set_defaults(func=cmd_info)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
