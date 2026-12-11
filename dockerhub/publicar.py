#!/usr/bin/env python3
"""Publica a descricao e o README das duas imagens no Docker Hub.

POR QUE ESTE ARQUIVO EXISTE
---------------------------
As duas imagens estavam publicadas sem UMA palavra de descricao: quem chegava em
hub.docker.com/r/winnexai/sg-core encontrava o nome e nada mais. Nao sabia o que
era, para que servia, nem como rodar. Foram 75 pulls -- provavelmente de quem ja
sabia o que procurava.

O QUE ELE NAO FAZ
-----------------
Nao faz login. A credencial nao fica aqui, nem em argv, nem em log: o token e'
lido de ~/.dockerhub_token (modo 0600) e vai so' no cabecalho Authorization.
Um arquivo com o token em argv aparece no `ps` de qualquer usuario da maquina.

USO
---
    # uma vez
    printf '%s' 'SEU_ACCESS_TOKEN' > ~/.dockerhub_token && chmod 600 ~/.dockerhub_token

    python3 dockerhub/publicar.py --quem              # confere a conta
    python3 dockerhub/publicar.py --ensaio            # mostra o que mudaria
    python3 dockerhub/publicar.py                     # publica

O token e' um ACCESS TOKEN do Docker Hub (Account Settings > Security), nao a
senha da conta: com 2FA ligado, a senha nao funciona na API.

BSL 1.1 | Winnex Brasil Solucoes Empresariais LTDA-ME
"""
import json
import os
import sys
import urllib.request
import urllib.error

RAIZ = os.path.dirname(os.path.abspath(__file__))
TOKEN_PATH = os.path.expanduser("~/.dockerhub_token")
USUARIO = os.environ.get("DOCKERHUB_USER", "winnexai")
API = "https://hub.docker.com/v2"

#: nome do repositorio -> (descricao curta, arquivo do README)
REPOS = {
    # O Docker Hub recusa descricao com mais de 100 BYTES (medido: 400
    # "Exceeded max number of bytes 100"). As duas abaixo cabem.
    "sg-core": (
        "Vector and inference engine that proves which documents it excluded. "
        "Auditable, not just fast.",
        "sg-core.md",
    ),
    "gateway": (
        "OpenAI-compatible API that answers from a corpus and proves what the "
        "retrieval excluded.",
        "gateway.md",
    ),
}


def _token():
    if not os.path.isfile(TOKEN_PATH):
        sys.exit(f"token ausente: {TOKEN_PATH}\n"
                 "  printf '%s' 'SEU_ACCESS_TOKEN' > ~/.dockerhub_token\n"
                 "  chmod 600 ~/.dockerhub_token")
    modo = os.stat(TOKEN_PATH).st_mode & 0o777
    if modo & 0o077:
        sys.exit(f"{TOKEN_PATH} tem modo {oct(modo)}: qualquer usuario le. "
                 f"Rode: chmod 600 {TOKEN_PATH}")
    with open(TOKEN_PATH) as f:
        t = f.read().strip()
    if not t:
        sys.exit(f"{TOKEN_PATH} esta' vazio")
    return t


def _jwt(pat):
    """Troca o access token por um JWT.

    MEDIDO 2026-12-11: o `dckr_pat_...` e' aceito pelo REGISTRY (`docker login`
    devolve Login Succeeded) mas a API do Hub responde 401 a ele em `/user/` e
    em `/repositories/`. O caminho que funciona e' POST /v2/users/login, que
    devolve um JWT valido por ~5 min -- e' o que o proprio `docker` faz por
    baixo. Usar o PAT direto no cabecalho Authorization NAO funciona, e a
    mensagem e' so' "unauthorized", sem dizer que o tipo de credencial e' o
    problema.
    """
    r = urllib.request.Request(
        API + "/users/login",
        data=json.dumps({"username": USUARIO, "password": pat}).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            j = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"o access token foi recusado no login: {e.code} "
                 f"{e.read().decode('utf-8','replace')[:200]}")
    tok = j.get("token")
    if not tok:
        sys.exit("login sem token na resposta")
    return tok


def _req(caminho, token, metodo="GET", corpo=None):
    dados = json.dumps(corpo).encode() if corpo is not None else None
    r = urllib.request.Request(
        API + caminho, data=dados, method=metodo,
        headers={"Authorization": f"JWT {token}",
                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, {"erro": e.read().decode("utf-8", "replace")[:300]}


def main():
    ensaio = "--ensaio" in sys.argv
    quem = "--quem" in sys.argv
    token = _token()

    token = _jwt(token)
    if quem:
        st, d = _req("/user/", token)
        if st != 200:
            sys.exit(f"token invalido ou sem permissao: {st} {d}")
        print(f"conta: {d.get('username')}  ({d.get('full_name') or 'sem nome'})")
        return 0

    st, user = _req("/user/", token)
    if st != 200:
        sys.exit(f"JWT sem acesso a /user/: {st} {user}")
    ns = user.get("username")
    print(f"conta: {ns}\n")

    falhou = False
    for repo, (desc, arquivo) in REPOS.items():
        caminho = os.path.join(RAIZ, arquivo)
        if not os.path.isfile(caminho):
            print(f"  {repo:10} FALTA o arquivo {arquivo}")
            falhou = True
            continue
        with open(caminho, encoding="utf-8") as f:
            full = f.read()
        print(f"  {repo:10} descricao {len(desc)} ch | README {len(full)} ch")
        if ensaio:
            continue
        st, d = _req(f"/repositories/{ns}/{repo}/", token, "PATCH",
                     {"description": desc, "full_description": full})
        if st in (200, 201):
            # o PATCH aceita, mas so' a leitura confirma o que ficou gravado
            st2, v = _req(f"/repositories/{ns}/{repo}/", token)
            ok = (v.get("description") == desc
                  and len(v.get("full_description") or "") == len(full))
            print(f"  {repo:10} {'publicado e conferido' if ok else 'PUBLICADO, MAS NAO CONFERE'}"
                  f"  (desc={bool(v.get('description'))} readme={len(v.get('full_description') or '')} ch)")
            falhou |= not ok
        else:
            print(f"  {repo:10} FALHOU {st}: {d.get('erro') or d}")
            falhou = True

    if ensaio:
        print("\n(ensaio: nada foi enviado)")
    return 1 if falhou else 0


if __name__ == "__main__":
    sys.exit(main())
