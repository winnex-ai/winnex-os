#!/usr/bin/env python3
"""Envia o deposito 'Algoritmos e Bound' ao Zenodo quando a rede liberar.

Uso:  python3 enviar.py [--sandbox]

Le o token de ~/.zenodo_token. Cria o deposito, sobe os arquivos e publica.
Nao e' idempotente: cada execucao cria um deposito novo, a menos que se passe
--deposit <id> para reaproveitar um rascunho existente.
"""
import argparse, json, os, sys, urllib.request, urllib.error, mimetypes
from pathlib import Path

AQUI = Path(__file__).resolve().parent
TOKEN = Path.home() / ".zenodo_token"

def base(sandbox: bool) -> str:
    return "https://sandbox.zenodo.org/api" if sandbox else "https://zenodo.org/api"

def call(url, tok, method="GET", data=None, ctype="application/json"):
    req = urllib.request.Request(url, method=method,
        data=json.dumps(data).encode() if data is not None and ctype == "application/json" else data,
        headers={"Authorization": f"Bearer {tok}", "Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as e:
        body = e.read()[:400].decode("utf-8", "replace")
        return e.code, {"erro": body}

def upload(bucket, tok, caminho: Path):
    ctype = mimetypes.guess_type(caminho.name)[0] or "application/octet-stream"
    req = urllib.request.Request(f"{bucket}/{caminho.name}", method="PUT",
        data=caminho.read_bytes(),
        headers={"Authorization": f"Bearer {tok}", "Content-Type": ctype})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.status

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sandbox", action="store_true")
    ap.add_argument("--deposit", help="id de rascunho existente")
    a = ap.parse_args()

    if not TOKEN.exists():
        sys.exit(f"token ausente: {TOKEN}")
    tok = TOKEN.read_text().strip()
    api = base(a.sandbox)

    meta = json.loads((AQUI / "metadata.json").read_text(encoding="utf-8"))

    if a.deposit:
        dep_id = a.deposit
        st, dep = call(f"{api}/deposit/depositions/{dep_id}", tok, "PUT", meta)
        print(f"rascunho {dep_id} atualizado: HTTP {st}")
        if st >= 400:
            sys.exit(dep)
    else:
        st, dep = call(f"{api}/deposit/depositions", tok, "POST",
                       {"metadata": {}}, "application/json")
        print(f"deposito criado: HTTP {st}")
        if st >= 400:
            sys.exit(dep)
        dep_id = dep["id"]
        st, dep = call(f"{api}/deposit/depositions/{dep_id}", tok, "PUT", meta)
        print(f"metadados aplicados: HTTP {st}")
        if st >= 400:
            sys.exit(dep)

    bucket = dep["links"]["bucket"]
    for nome in ("ALGORITMOS_E_BOUND_20261121.html", "metadata.json"):
        st = upload(bucket, tok, AQUI / nome)
        print(f"enviado {nome}: HTTP {st}")

    st, out = call(f"{api}/deposit/depositions/{dep_id}/actions/publish", tok, "POST")
    print(f"publicado: HTTP {st}")
    print(json.dumps(out.get("links", {}), indent=2) if st < 400 else out)

if __name__ == "__main__":
    main()
