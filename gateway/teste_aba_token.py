#!/usr/bin/env python3
"""O endereço de cada seção (aba): token no slug, nome = assunto.

Verifica o caminho INTEIRO no gateway que está rodando:
  · cada aba ganha um UUID e a URL passa a ser /demo/<uuid>
  · o link /demo/<uuid> abre no navegador que nunca viu a conversa
  · o nome da aba é o assunto da primeira pergunta
  · a SEGUNDA aba do mesmo dono não leva 403 (o defeito medido hoje)
  · outra conta levando 403 no id alheio
"""
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = os.getenv("WNNEX_BASE", "http://10.100.0.1:8084")
SESSOES = Path(os.getenv("WNNEX_SESSOES",
                         os.path.join(os.path.expanduser("~"), ".local/state/winnex-chat/sessoes")))

falhas = 0


def conferir(ok, o_que):
    global falhas
    if not ok:
        falhas += 1
        print(f"FALHOU: {o_que}")
    else:
        print(f"  ok  {o_que}")


def post(path, corpo, token=None):
    req = urllib.request.Request(BASE + path, data=json.dumps(corpo).encode(),
                                 headers={"Content-Type": "application/json"})
    if token:
        req.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def get(path, token):
    req = urllib.request.Request(BASE + path)
    req.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def conta(sufixo):
    email = f"aba{sufixo}{int(time.time())}@exemplo.com"
    d = post("/demo/auth", {"action": "signup", "email": email,
                            "password": "sonda-Senha-123"})
    return email, d["token"]


def pasta_de(email, cliente):
    chave = hashlib.sha256((email + "\x00" + cliente).encode()).hexdigest()[:16]
    return SESSOES / ("conv-" + chave)


def main():
    email, tok = conta("a")
    cliente = "aabbccddeeff001122334455"     # 24 hex, como o idNovo() gera
    print(f"conta: {email}  aba: {cliente}\n")

    # ── 1. A LEITURA CRIA A SESSÃO, O UUID E A PONTE ────────────────────
    print("1. /demo/historico cria sessão, UUID e a ponte para a aba")
    s, b = get(f"/demo/historico?conversa={cliente}", tok)
    conferir(s == 200, "historico responde 200")
    d = json.loads(b)
    cid = d.get("id")
    conferir(bool(cid) and len(cid) == 36, f"UUID emitido ({cid})")
    conferir(d.get("url") == f"/demo/{cid}", f"url aponta para o slug ({d.get('url')})")
    conferir(d.get("secoes") == [], "conversa nova não tem seções")

    pasta = pasta_de(email, cliente)
    conferir(pasta.is_dir(), "pasta da sessão existe")
    ponte = (pasta / "conversa.txt")
    conferir(ponte.is_file() and ponte.read_text().strip() == cliente,
             "conversa.txt gravado com o id da aba")

    # ── 2. O LINK INJETA AS DUAS COISAS QUE A PÁGINA PRECISA ────────────
    print("\n2. /demo/<uuid> injeta WNNEX_CONVERSA_ID e WNNEX_CONVERSA_CLIENTE")
    s, b = get(f"/demo/{cid}", tok)
    conferir(s == 200, "/demo/<uuid> responde 200")
    html = b.decode("utf-8", "replace")
    conferir(f'window.WNNEX_CONVERSA_ID = "{cid}"' in html,
             "UUID injetado na página")
    conferir(f'window.WNNEX_CONVERSA_CLIENTE = "{cliente}"' in html,
             "id de cliente injetado (é o que abre a aba certa)")

    # ── 3. A ROTA DA CONVERSA DEVOLVE O ID DE CLIENTE ───────────────────
    print("\n3. /demo/conversa/<uuid> devolve a conversa e o id de cliente")
    s, b = get(f"/demo/conversa/{cid}", tok)
    conferir(s == 200, "conversa por slug responde 200")
    d = json.loads(b)
    conferir(d.get("conversa") == cliente,
             f"id de cliente devolvido ({d.get('conversa')})")

    # ── 4. O NOME DA ABA É O ASSUNTO ────────────────────────────────────
    #
    # Grava um turno no formato que `ler_historico` lê e confere o título.
    print("\n4. o nome da seção é o assunto da primeira pergunta")
    with open(pasta / "historico.jsonl", "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"q": "O que é o Gmail? Explique com tópicos.",
                             "a": "É um serviço de e-mail."},
                            ensure_ascii=False) + "\n")
        fh.write(json.dumps({"q": "Como anexar um arquivo?",
                             "a": "Pelo botão de anexo."},
                            ensure_ascii=False) + "\n")
    s, b = get(f"/demo/historico?conversa={cliente}", tok)
    d = json.loads(b)
    secoes = d.get("secoes") or []
    conferir(len(secoes) == 2, f"duas seções na resposta ({len(secoes)})")
    conferir(secoes[0]["titulo"] == "O que é o Gmail",
             f"título da 1ª seção = assunto ({secoes[0]['titulo']!r})")
    conferir(secoes[0]["secao"].startswith("s1-"),
             f"slug da seção ({secoes[0]['secao']})")
    conferir(secoes[0]["secao"] != secoes[1]["secao"], "slugs distintos")

    # ── 5. A SEGUNDA ABA DO MESMO DONO NÃO PODE LEVAR 403 ───────────────
    #
    # Este era o defeito: a checagem de dono comparava com a conversa
    # "padrao", então qualquer segunda aba dava 403 na própria conversa.
    print("\n5. segunda aba do MESMO dono abre normalmente")
    cliente2 = "112233445566778899aabbcc"
    s, b = get(f"/demo/historico?conversa={cliente2}", tok)
    cid2 = json.loads(b).get("id")
    conferir(s == 200 and bool(cid2), f"segunda aba ganha UUID próprio ({cid2})")
    conferir(cid2 != cid, "UUIDs distintos por aba")
    s, b = get(f"/demo/conversa/{cid2}", tok)
    conferir(s == 200, "segunda aba abre por slug sem 403")

    # ── 6. OUTRA CONTA NÃO ABRE O ID ALHEIO ─────────────────────────────
    print("\n6. outra conta recebe 403 no id desta")
    _, tok2 = conta("b")
    s, _ = get(f"/demo/conversa/{cid}", tok2)
    conferir(s == 403, f"conta estranha leva 403 (veio {s})")
    s, _ = get(f"/demo/{cid}", tok2)
    conferir(s == 403, f"página por slug também 403 (veio {s})")

    # ── 7. ID INVENTADO NÃO VIRA TELA VAZIA ─────────────────────────────
    print("\n7. id inexistente dá 404, não uma conversa vazia")
    s, _ = get("/demo/00000000-0000-4000-8000-000000000000", tok)
    conferir(s == 404, f"uuid desconhecido -> 404 (veio {s})")

    print("\n" + ("OK" if falhas == 0 else f"DIVERGE ({falhas} falhas)"))
    return 0 if falhas == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
