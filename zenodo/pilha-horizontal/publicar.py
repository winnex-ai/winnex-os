#!/usr/bin/env python3
"""Publica o deposito da pilha horizontal no Zenodo.

POR QUE ESTE ARQUIVO EXISTE
---------------------------
MEDIDO 2026-12-11: o Zenodo bloqueia este IP no nivel da rede para TODO
trafego, autenticado ou nao:

    HTTP 403  "Access to this resource has been restricted due to unusual
               traffic from your network."
    Reference: 4d9ac9dd4985279044de0aec9eb66265

O token de producao autentica (respondeu 200 antes do bloqueio), entao o que
falta NAO e' credencial: e' o ticket. Enquanto ele nao abre, o deposito fica
pronto e validado aqui, para que a publicacao seja um comando.

O QUE ELE NAO FAZ
-----------------
Nao inventa campo. Os metadados foram validados contra o vocabulario do
Zenodo (licenca, upload_type, publication_type) por `validar.py`, offline.

USO
---
    python3 publicar.py --sandbox      # ensaia no sandbox (precisa de token
                                       # de sandbox: e' outra instancia)
    python3 publicar.py                # publica em producao

O TOKEN
-------
Lido de `~/.zenodo_token`, modo 0600. Nunca vai para argv, URL ou log —
`Authorization: Bearer` em cabecalho, que e' o unico lugar em que ele precisa
existir.
"""
import argparse
import json
import mimetypes
import sys
import urllib.error
import urllib.request
from pathlib import Path

AQUI = Path(__file__).resolve().parent
TOKEN = Path.home() / ".zenodo_token"

#: Tudo o que vai no deposito. `metadata.json` NAO sobe: e' instrucao, nao
#: conteudo.
ARQUIVOS = [
    "README.md",
    "ANATOMIA_DO_TOKEN_20261211.md",
    "INT8_GPU_DOIS_BUGS_20261211.md",
    "DOCKER.md",
    "docker-compose.horizontal.yml",
]


def base(sandbox: bool) -> str:
    return "https://sandbox.zenodo.org/api" if sandbox else "https://zenodo.org/api"


def chamar(url, tok, method="GET", dados=None, ctype="application/json"):
    corpo = None
    if dados is not None:
        corpo = (json.dumps(dados).encode() if ctype == "application/json" else dados)
    req = urllib.request.Request(
        url, method=method, data=corpo,
        headers={"Authorization": f"Bearer {tok}",
                 "Content-Type": ctype,
                 # Nome generico de cliente: o plugin de privacidade bloqueia
                 # um User-Agent que carregue e-mail de conta.
                 "User-Agent": "winnex-ai-os-client/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            bruto = r.read()
            return r.status, (json.loads(bruto) if bruto else {})
    except urllib.error.HTTPError as e:
        return e.code, {"erro": e.read()[:400].decode("utf-8", "replace")}
    except urllib.error.URLError as e:
        return 0, {"erro": f"rede: {e.reason}"}


def enviar_arquivo(bucket, tok, caminho: Path):
    ctype = mimetypes.guess_type(caminho.name)[0] or "application/octet-stream"
    req = urllib.request.Request(
        f"{bucket}/{caminho.name}", method="PUT", data=caminho.read_bytes(),
        headers={"Authorization": f"Bearer {tok}", "Content-Type": ctype,
                 "User-Agent": "winnex-ai-os-client/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sandbox", action="store_true")
    ap.add_argument("--deposito", help="id de rascunho existente, para reaproveitar")
    a = ap.parse_args()

    if not TOKEN.exists():
        sys.exit(f"token ausente: {TOKEN} (chmod 600)")

    # ── O BLOQUEIO E' DE REDE, E ELE VEM ANTES DE QUALQUER COISA ─────────
    #
    # Sem esta checagem, o sintoma seria um "erro de token" (403), e a
    # conclusao natural — "a credencial expirou" — estaria errada. A
    # mensagem aqui diz o que e'.
    api = base(a.sandbox)
    st, _ = chamar(f"{api}/deposit/depositions?size=1", TOKEN.read_text().strip())
    if st == 403:
        sys.exit(
            "HTTP 403. Antes de culpar o token: o Zenodo bloqueia este IP no\n"
            "nivel da rede (\"unusual traffic from your network\"). Abra o\n"
            "ticket com a referencia que a pagina de erro devolve, ou use\n"
            "--sandbox se tiver um token de sandbox (e' outra instancia,\n"
            "outra conta, outro token).")
    if st != 200:
        sys.exit(f"o Zenodo respondeu {st}, e o esperado era 200.")

    tok = TOKEN.read_text().strip()
    meta = json.loads((AQUI / "metadata.json").read_text(encoding="utf-8"))

    if a.deposito:
        st, dep = chamar(f"{api}/deposit/depositions/{a.deposito}", tok, "PUT", meta)
        print(f"rascunho {a.deposito} atualizado: HTTP {st}")
    else:
        st, dep = chamar(f"{api}/deposit/depositions", tok, "POST",
                         {"metadata": {}}, "application/json")
        print(f"deposito criado: HTTP {st}")
    if st >= 400:
        sys.exit(dep)

    dep_id = dep["id"]
    st, dep = chamar(f"{api}/deposit/depositions/{dep_id}", tok, "PUT", meta)
    if st >= 400:
        sys.exit(f"metadados recusados: {dep}")

    bucket = dep["links"]["bucket"]
    for nome in ARQUIVOS:
        caminho = AQUI / nome
        if not caminho.exists():
            sys.exit(f"arquivo ausente: {nome}")
        st = enviar_arquivo(bucket, tok, caminho)
        print(f"  {nome:42s} HTTP {st}")

    st, out = chamar(f"{api}/deposit/depositions/{dep_id}/actions/publish", tok, "POST")
    if st >= 400:
        sys.exit(f"publicacao recusada: {out}")
    doi = out.get("doi", "?")
    print(f"\nPUBLICADO\n  DOI:  {doi}\n  URL:  {out.get('links', {}).get('html', '?')}")


if __name__ == "__main__":
    main()
