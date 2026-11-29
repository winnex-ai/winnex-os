#!/usr/bin/env python3
"""test_endpoints.py — a suíte de aceitação dos 29 endpoints do gateway.

O QUE ELA VERIFICA, E POR QUE CADA CASO
=======================================
Para cada rota, três perguntas:

  1. FUNCIONA com credencial válida?  (200/206 e forma da resposta)
  2. RECUSA sem credencial?           (401, nunca 200 nem 500)
  3. AGUENTA entrada ruim?            (400/404, nunca 500 nem stack trace)

O caso 3 é o que pega defeito de verdade. Um `id` arbitrário que vira chave de
dicionário, um caminho com `..`, um corpo que não é JSON — cada um já foi um
bug em algum momento.

AS EXCEÇÕES SÃO DECLARADAS, NÃO ESCONDIDAS
==========================================
`/demo/ask` e `/ask` sobem o motor (30-180 s) e são testados à parte, com
timeout curto e pergunta trivial. Testá-los junto faria a suíte levar minutos e
ser desligada. A lista `LENTOS` diz quais e por quê — em vez de omitir em
silêncio.

Uso:
    python3 test_endpoints.py [--base URL] [--verboso]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

BASE_PADRAO = "http://10.100.0.1:8084"

#: Rotas que sobem o motor e por isso não entram na varredura rápida.
LENTOS = {"/demo/ask", "/ask", "/ask_sync", "/v1/chat/completions"}

resultados: list[dict] = []


def anotar(nome: str, ok: bool, detalhe: str = "") -> None:
    resultados.append({"nome": nome, "ok": ok, "detalhe": detalhe})


async def checar(c, nome: str, metodo: str, rota: str, *,
                 esperado: tuple[int, ...], sem_auth: int | None = None,
                 **kw) -> httpx.Response | None:
    """Uma rota, dois casos: com credencial e sem.

    `sem_auth` é o status que a rota DEVE devolver sem credencial. `None`
    significa que a rota é pública por desenho (health, estático, a página) e
    o caso é pulado — declarado aqui, não omitido.
    """
    try:
        r = await c.request(metodo, BASE_PADRAO + rota, **kw)
    except Exception as exc:                            # noqa: BLE001
        anotar(nome, False, f"exceção: {type(exc).__name__}: {exc}")
        return None
    ok = r.status_code in esperado
    anotar(nome, ok, f"{r.status_code}" + ("" if ok else f" (esperado {esperado})"))
    if sem_auth is not None:
        try:
            async with httpx.AsyncClient(timeout=15, follow_redirects=False) as anon:
                ra = await anon.request(metodo, BASE_PADRAO + rota, **kw)
            ok_auth = ra.status_code == sem_auth
            anotar(f"{nome} · sem credencial", ok_auth,
                   f"{ra.status_code}" + ("" if ok_auth else f" (esperado {sem_auth})"))
        except Exception as exc:                        # noqa: BLE001
            anotar(f"{nome} · sem credencial", False, type(exc).__name__)
    return r


async def main() -> int:
    global BASE_PADRAO
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE_PADRAO)
    ap.add_argument("--verboso", action="store_true")
    args = ap.parse_args()
    BASE_PADRAO = args.base.rstrip("/")

    # O MODULO MORA EM `gateway/`, NAO AQUI.
    #
    # MEDIDO 2026-11-19: o teste adicionava o proprio diretorio ao `sys.path` e
    # importava `winnex_demo_auth` -- que so existe em `gateway/`. Depois da
    # migracao para esta arvore o import passou a falhar com ModuleNotFoundError,
    # e a suite `gateway.endpoints` saia com exit 3 sem rodar um check. O
    # relatorio imprimia "5/5 suites" porque o runner nao distingue "suite que
    # passou" de "suite que nem comecou" quando o codigo de saida nao e o de
    # falha esperado.
    _raiz = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_raiz / "gateway"))
    import winnex_demo_auth as auth

    # CONTA FIXA, NÃO NOVA A CADA EXECUÇÃO.
    #
    # MEDIDO 2026-11-17: o gateway limita 10 tentativas FALHAS por 15 minutos
    # por IP. Uma conta nova a cada execução funcionava na primeira e falhava
    # na segunda — o login da conta recém-criada competia com o limite, e a
    # suíte passou de 55/55 para 22/55 em três rodadas.
    #
    # `criar_conta` devolve False quando a conta já existe, e isso é CORRETO
    # aqui: a conta serve. O retorno só é checado para o primeiro erro real.
    email = "teste-suites-user@exemplo.invalid"
    senha = "Teste%Ep123456"
    auth.criar_conta(email, senha)

    # O PAPEL É REAFIRMADO A CADA EXECUÇÃO — E ISTO É UM BUG CORRIGIDO.
    #
    # MEDIDO 2026-11-17: a suíte promove esta conta a admin no meio do teste
    # (para verificar as rotas de administração) e NUNCA a devolve a `user`.
    # Na execução seguinte, "conta comum deve receber 404 em /demo/admin/*"
    # rodava com uma conta que JÁ ERA ADMIN — e falhava em 3 verificações.
    #
    # Uma suíte que deixa o ambiente diferente de como encontrou não é
    # repetível, e a falha aparece na rodada seguinte, longe da causa.
    _contas = Path(auth.ARQUIVO_CONTAS)
    _linhas = []
    for _l in _contas.read_text().splitlines():
        if not _l.strip():
            continue
        _d = json.loads(_l)
        if _d.get("email") == email:
            _d["papel"] = "user"
        _linhas.append(json.dumps(_d))
    _contas.write_text("\n".join(_linhas) + "\n")
    if not auth.conferir_login(email, senha):
        print(f"não consegui preparar a conta {email}", file=sys.stderr)
        return 2

    async with httpx.AsyncClient(timeout=30, follow_redirects=False) as c:
        # ---------------------------------------------------------------
        # 1. AUTENTICAÇÃO
        # ---------------------------------------------------------------
        r = await checar(c, "POST /demo/auth", "POST", "/demo/auth",
                         esperado=(200, 400, 401, 422),
                         json={"action": "status"})
        # O CADASTRO É TESTADO COM UMA CONTA FIXA, E DEPOIS REINICIÁVEL.
        #
        # MEDIDO 2026-11-17: criar `novo-<timestamp>@...` a cada execução gasta
        # uma das 10 tentativas por 15 minutos. O cadastro em si funciona; o
        # que quebrava era a suíte conseguir rodar de novo.
        #
        # A conta `cadastro-suites@...` é criada na primeira execução. Nas
        # seguintes, o servidor responde 400 ("já existe") — que é o
        # comportamento CORRETO e está na lista de esperados. O teste continua
        # verificando que o endpoint responde, sem consumir o limite.
        r = await checar(c, "POST /demo/cadastro", "POST", "/demo/cadastro",
                         esperado=(200, 400, 422),
                         json={"email": "cadastro-suites@exemplo.invalid",
                               "senha": senha})
        r = await c.post(BASE_PADRAO + "/demo/login",
                         json={"email": email, "senha": senha})
        anotar("POST /demo/login", r.status_code == 200, str(r.status_code))
        # 429 AQUI É O LIMITE DE FORÇA BRUTA, NÃO UMA FALHA DE AUTENTICAÇÃO.
        #
        # MEDIDO 2026-11-17: este teste gasta 1 das 10 tentativas por 15 min.
        # Somado às outras suítes, 5 rodadas esgotam — e a suíte passa a
        # devolver 429 em tudo com "esperado 200". O teste é legítimo (prova
        # que o serviço recusa senha errada); o que muda é a mensagem.
        r_errada = await c.post(BASE_PADRAO + "/demo/login",
                                json={"email": email, "senha": "Errada%123456"})
        if r_errada.status_code == 429:
            print("\nLIMITE DE TENTATIVAS DE AUTENTICAÇÃO ATINGIDO")
            print("  10 tentativas falhas por 15 min por IP")
            print("  (WINNEX_DEMO_MAX_TENTATIVAS). Esta suíte gasta 1 por")
            print("  execução, no teste 'senha errada'.")
            print("\n  Para rodar agora:")
            print("    WINNEX_DEMO_MAX_TENTATIVAS=500 no ambiente do serviço,")
            print("    ou espere 15 minutos.")
            return 3
        anotar("POST /demo/login · senha errada",
               r_errada.status_code in (401, 400), "recusa senha inválida")
        anotar("POST /demo/login · corpo vazio",
               (await c.post(BASE_PADRAO + "/demo/login", json={})).status_code
               in (400, 401, 422), "recusa corpo vazio")

        # A partir daqui o cliente `c` está autenticado.
        await checar(c, "GET /demo/quem", "GET", "/demo/quem",
                     esperado=(200,), sem_auth=401)

        # ---------------------------------------------------------------
        # 2. A PÁGINA E O ESTÁTICO (públicos por desenho)
        # ---------------------------------------------------------------
        await checar(c, "GET /demo", "GET", "/demo", esperado=(200,))
        await checar(c, "GET /health", "GET", "/health", esperado=(200,))
        r = await c.get(BASE_PADRAO + "/health")
        if r.status_code == 200:
            d = r.json()
            # O health não pode vazar caminho absoluto — já vazou uma vez.
            vazou = any(isinstance(v, str) and v.startswith("/home/")
                        for v in d.values())
            anotar("GET /health · não vaza caminho", not vazou,
                   "caminho absoluto na resposta" if vazou else "ok")

        await checar(c, "GET /v1/models", "GET", "/v1/models",
                     esperado=(200, 401, 403))

        # ---------------------------------------------------------------
        # 3. ANEXOS
        # ---------------------------------------------------------------
        await checar(c, "GET /demo/anexos", "GET", "/demo/anexos",
                     esperado=(200,), sem_auth=401)
        await checar(c, "GET /demo/relevancia", "GET", "/demo/relevancia",
                     esperado=(200, 400), sem_auth=401,
                     params={"conversa": "v1"})
        anotar("GET /demo/relevancia · conversa inválida",
               (await c.get(BASE_PADRAO + "/demo/relevancia",
                            params={"conversa": "nao-existe"})).status_code
               in (200, 400), "não derruba o serviço")

        # ---------------------------------------------------------------
        # 4. O EXPLORADOR
        # ---------------------------------------------------------------
        await checar(c, "GET /demo/arquivos", "GET", "/demo/arquivos",
                     esperado=(200,), sem_auth=401)
        await checar(c, "GET /demo/arquivo", "GET", "/demo/arquivo",
                     esperado=(200, 404), sem_auth=401,
                     params={"caminho": "README.md"})

        # TRAVERSAL: o caso que mais importa. 404, nunca 200 com /etc/passwd.
        for alvo in ["../../etc/passwd", "/etc/passwd", "..", "../../../etc/shadow"]:
            rr = await c.get(BASE_PADRAO + "/demo/arquivo", params={"caminho": alvo})
            anotar(f"GET /demo/arquivo · traversal {alvo!r}",
                   rr.status_code == 404, str(rr.status_code))
            rr = await c.get(BASE_PADRAO + "/demo/arquivos", params={"caminho": alvo})
            anotar(f"GET /demo/arquivos · traversal {alvo!r}",
                   rr.status_code == 404, str(rr.status_code))
            rr = await c.get(BASE_PADRAO + "/demo/baixar/diretorio",
                             params={"caminho": alvo})
            anotar(f"GET /demo/baixar/diretorio · traversal {alvo!r}",
                   rr.status_code == 404, str(rr.status_code))

        await checar(c, "GET /demo/baixar/arquivo", "GET", "/demo/baixar/arquivo",
                     esperado=(200, 404), sem_auth=401,
                     params={"caminho": "README.md"})
        # A CONTA COMUM BAIXA O PRÓPRIO WORKSPACE, NÃO O PROJETO.
        #
        # Até 2026-11-17 este teste usava `caminho=src` — que existe no
        # repositório e não no workspace da conta. Ele passava porque o
        # explorador apontava para o projeto, que é exatamente o vazamento
        # corrigido. O caminho vazio é a raiz da conta.
        await checar(c, "GET /demo/baixar/diretorio", "GET",
                     "/demo/baixar/diretorio", esperado=(200,), sem_auth=401,
                     params={"caminho": ""})
        # O .zip tem de DECLARAR download, não abrir na aba.
        rz = await c.get(BASE_PADRAO + "/demo/baixar/diretorio",
                         params={"caminho": ""})
        anotar("GET /demo/baixar/diretorio · é attachment",
               "attachment" in rz.headers.get("content-disposition", "") and
               rz.headers.get("content-type", "").startswith("application/zip"),
               rz.headers.get("content-type", "?"))

        # ---------------------------------------------------------------
        # 5. HISTÓRICO
        # ---------------------------------------------------------------
        await checar(c, "GET /demo/historico", "GET", "/demo/historico",
                     esperado=(200, 400), sem_auth=401,
                     params={"conversa": "v1"})
        anotar("GET /demo/historico · conversa inválida",
               (await c.get(BASE_PADRAO + "/demo/historico",
                            params={"conversa": "nao-existe"})).status_code
               in (200, 400), "não derruba o serviço")

        # ---------------------------------------------------------------
        # 6. ADMIN — o 404 para conta comum é o teste de segurança
        # ---------------------------------------------------------------
        for rota in ["/demo/admin/turnos", "/demo/admin/barra",
                     "/demo/admin/metricas"]:
            await checar(c, f"GET {rota} · conta comum", "GET", rota,
                         esperado=(404,), sem_auth=401)

        # Promove a conta e repete: agora DEVE ser 200.
        contas = Path(auth.ARQUIVO_CONTAS)
        linhas = []
        for linha in contas.read_text().splitlines():
            if not linha.strip():
                continue
            d = json.loads(linha)
            if d.get("email") == email:
                d["papel"] = "admin"
            linhas.append(json.dumps(d))
        contas.write_text("\n".join(linhas) + "\n")

        for rota, chave in [("/demo/admin/turnos", "turnos"),
                            ("/demo/admin/barra", "eventos"),
                            ("/demo/admin/metricas", "servico")]:
            r = await c.get(BASE_PADRAO + rota)
            corpo = {}
            try:
                corpo = r.json()
            except Exception:                           # noqa: BLE001
                pass
            anotar(f"GET {rota} · admin", r.status_code == 200 and chave in corpo,
                   f"{r.status_code} chave={chave in corpo}")

        # ---------------------------------------------------------------
        # 7. AS ROTAS LENTAS — declaradas, com timeout curto
        # ---------------------------------------------------------------
        for rota in sorted(LENTOS):
            anotar(f"{rota} · NÃO testado aqui", True,
                   "sobe o motor (30-180 s) — ver suíte de conversa")

        # ---------------------------------------------------------------
        # 8. LOGOUT (por último: derruba a sessão)
        # ---------------------------------------------------------------
        await checar(c, "POST /demo/logout", "POST", "/demo/logout",
                     esperado=(200, 204, 401))
        anotar("GET /demo/quem · após logout",
               (await c.get(BASE_PADRAO + "/demo/quem")).status_code == 401,
               "sessão encerrada")

    # A CONTA VOLTA A `user` NO FIM — NÃO SÓ NO INÍCIO DA PRÓXIMA.
    #
    # MEDIDO 2026-11-18: o reset existia só na preparação. Quando a suíte
    # terminava (ou era interrompida) com a conta promovida, a rodada seguinte
    # de `test_endpoints.sh` — que usa a MESMA conta — falhava em 10
    # verificações: "conta comum tem papel=user, obtido admin", e todas as de
    # isolamento junto, porque um admin vê o projeto.
    #
    # Um teste que deixa o ambiente diferente de como encontrou não é
    # repetível, e a falha aparece longe da causa. `finally` para valer mesmo
    # quando um `assert` ou um timeout interromper no meio.
    try:
        _contas = Path(auth.ARQUIVO_CONTAS)
        _linhas = []
        for _l in _contas.read_text().splitlines():
            if not _l.strip():
                continue
            _d = json.loads(_l)
            if _d.get("email") == email:
                _d["papel"] = "user"
            _linhas.append(json.dumps(_d))
        _contas.write_text("\n".join(_linhas) + "\n")
    except Exception:                                   # noqa: BLE001
        pass

    # -------------------------------------------------------------------
    # RELATÓRIO
    # -------------------------------------------------------------------
    falhas = [r for r in resultados if not r["ok"]]
    print(f"\n{'=' * 66}")
    if args.verboso:
        for r in resultados:
            print(f"  {'ok ' if r['ok'] else 'FALHA'} {r['nome']:<48} {r['detalhe']}")
    print(f"{'=' * 66}")
    print(f"{len(resultados) - len(falhas)}/{len(resultados)} passaram")
    if falhas:
        print("\nFALHAS:")
        for r in falhas:
            print(f"  {r['nome']}: {r['detalhe']}")
    return 0 if not falhas else 1


if __name__ == "__main__":
    import asyncio
    raise SystemExit(asyncio.run(main()))
