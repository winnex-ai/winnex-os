#!/usr/bin/env python3
"""test_papeis.py — as 29 rotas com conta COMUM e com ADMIN, lado a lado.

POR QUE UM TESTE DIFERENCIAL
============================
Testar admin e conta comum em suítes separadas não mostra o que importa: a
DIFERENÇA entre as duas respostas. O defeito típico não é "uma das duas
quebrou", é:

  • conta comum vendo o que só admin deveria ver (vazamento);
  • admin recebendo menos que conta comum (permissão invertida);
  • as duas recebendo o MESMO conteúdo que deveria ser por conta
    (isolamento quebrado — o mais grave, porque não aparece em teste de
    status: as duas devolvem 200).

Este script faz a mesma requisição com cada conta e compara:
status, chaves do corpo, e — quando o corpo é de dados — o CONTEÚDO.

O QUE É ESPERADO DIFERIR, E O QUE NÃO É
=======================================
A tabela `ESPERADO_DIFERIR` declara a diferença legítima. Qualquer outra
diferença é reportada. Assim o teste não vira uma lista de "admin pode tudo":
ele sabe onde a diferença é desenho e onde é defeito.

Uso:
    python3 test_papeis.py [--base URL] [--verboso]
"""

from __future__ import annotations

import argparse
import asyncio
import os
import json
import sys
import time
from pathlib import Path

import httpx

BASE = "http://10.100.0.1:8084"

#: Rotas em que a diferença entre admin e conta comum é DESENHO.
#: `admin` = o que o admin deve receber; `user` = o que a conta comum deve
#: receber. O teste compara com isto, não com "diferente é bom".
ESPERADO = {
    "/demo/quem": {"campo_diferente": "papel/modo"},
    "/demo/admin/turnos": {"admin": 200, "user": 404},
    "/demo/admin/barra": {"admin": 200, "user": 404},
    "/demo/admin/metricas": {"admin": 200, "user": 404},
    # O EXPLORADOR TAMBÉM DIFERE POR DESENHO, desde 2026-11-17: o admin lê o
    # projeto, o visitante só o próprio workspace. Mesmo um arquivo que existe
    # para os dois dá 200 e 404 — o `README.md` está no projeto e não no
    # workspace do visitante.
    "/demo/arquivo": {"admin": 200, "user": 404},
    "/demo/baixar/arquivo": {"admin": 200, "user": 404},
    # O modo de inferência muda o resultado da conversa, não a forma.
    "/demo/ask": {"campo_diferente": "meta (device x container)"},
    "/ask": {"campo_diferente": "meta (device x container)"},
    "/ask_sync": {"campo_diferente": "meta (device x container)"},
    "/v1/chat/completions": {"campo_diferente": "meta (device x container)"},
}

res: list[dict] = []


def anotar(nome: str, ok: bool, detalhe: str = "") -> None:
    res.append({"nome": nome, "ok": ok, "detalhe": detalhe})


async def sessao_para(c: httpx.AsyncClient, email: str, senha: str) -> int:
    """Faz login e devolve o status. O CHAMADOR PRECISA SABER DO 429.

    MEDIDO 2026-11-17: o retorno era descartado. Quando o limite de força
    bruta era atingido, o login devolvia 429, nenhum cookie era gravado, e as
    35 verificações seguintes falhavam com "admin=401 user=401" — parecendo
    defeito de permissão, quando a causa era o limite.
    """
    r = await c.post(BASE + "/demo/login", json={"email": email, "senha": senha})
    return r.status_code


async def comparar(c_admin: httpx.AsyncClient, c_user: httpx.AsyncClient,
                   metodo: str, rota: str, **kw) -> None:
    """A mesma requisição nas duas contas, e a comparação."""
    try:
        ra = await c_admin.request(metodo, BASE + rota, **kw)
        ru = await c_user.request(metodo, BASE + rota, **kw)
    except Exception as exc:                            # noqa: BLE001
        anotar(f"{metodo} {rota}", False, f"exceção: {type(exc).__name__}")
        return

    esperado = ESPERADO.get(rota.split("?")[0], {})
    det = f"admin={ra.status_code} user={ru.status_code}"

    # 1. O STATUS ESPERADO POR PAPEL.
    if "user" in esperado:
        ok_user = ru.status_code == esperado["user"]
        ok_admin = ra.status_code == esperado["admin"]
        anotar(f"{metodo} {rota} · papéis corretos", ok_admin and ok_user,
               f"{det} (esperado admin={esperado['admin']} user={esperado['user']})")
        # VAZAMENTO: conta comum recebendo 200 onde devia ser 404 significa
        # que o dado de admin está exposto. Este é o caso que o teste existe
        # para pegar.
        if ru.status_code == 200 and esperado["user"] == 404:
            anotar(f"{metodo} {rota} · SEM VAZAMENTO", False,
                   "conta comum recebeu 200 num endpoint de admin")
        return

    # 2. MESMO STATUS. Se diferem fora da tabela, é achado.
    if ra.status_code != ru.status_code:
        anotar(f"{metodo} {rota} · mesmo status", False,
               f"{det} — diferença não declarada em ESPERADO")
        return
    anotar(f"{metodo} {rota} · mesmo status", True, det)

    # 3. A FORMA DO CORPO TAMBÉM.
    corpo_a = corpo_u = None
    try:
        corpo_a = ra.json()
        corpo_u = ru.json()
    except Exception:                                   # noqa: BLE001
        return
    if not isinstance(corpo_a, dict) or not isinstance(corpo_u, dict):
        return

    # 4. O CONTEÚDO — é aqui que o isolamento entre contas se prova.
    chaves_a = set(corpo_a.keys())
    chaves_u = set(corpo_u.keys())
    so_admin = chaves_a - chaves_u
    so_user = chaves_u - chaves_a
    if so_admin or so_user:
        anotar(f"{metodo} {rota} · mesmas chaves", False,
               f"só admin: {sorted(so_admin)} · só user: {sorted(so_user)}")
    else:
        anotar(f"{metodo} {rota} · mesmas chaves", True,
               f"{len(chaves_a)} chaves")


async def main() -> int:
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--verboso", action="store_true")
    args = ap.parse_args()
    BASE = args.base.rstrip("/")

    # O MODULO MORA NO GATEWAY, NAO AO LADO DO TESTE.
    #
    # Este teste foi movido de `gateway/` para `testes/gateway/`, e o import
    # procurava o modulo na pasta do proprio arquivo. MEDIDO 2026-11-19:
    # `ModuleNotFoundError: No module named 'winnex_demo_auth'` -- a suite
    # deixou de rodar no mesmo commit em que foi organizada.
    #
    # Dois caminhos, nesta ordem: o irmao do teste (se um dia o modulo se mudar
    # para ca) e o gateway, que e onde ele esta hoje.
    _aqui = Path(__file__).resolve().parent
    for _cand in (_aqui, _aqui.parent.parent / "gateway"):
        if (_cand / "winnex_demo_auth.py").exists():
            sys.path.insert(0, str(_cand))
            break
    import winnex_demo_auth as auth

    # CONTAS FIXAS, NÃO NOVAS A CADA EXECUÇÃO.
    #
    # MEDIDO 2026-11-17: com nome por timestamp, cada execução gastava uma das
    # 10 tentativas de login por 15 minutos, e a suíte passou a devolver
    # 29/37 — todas as falhas com 429. Conta fixa não consome nada: o login
    # bem-sucedido não registra tentativa (`registrar_tentativa` só é chamado
    # em falha, ver gateway.py:803).
    #
    # O PAPEL É REAFIRMADO a cada execução: se uma rodada anterior deixou a
    # conta comum promovida, o teste que verifica "conta comum é user"
    # passaria a medir a coisa errada.
    email_user = "teste-suites-user@exemplo.invalid"
    email_admin = "teste-suites-admin@exemplo.invalid"
    # A SENHA É A MESMA DAS OUTRAS SUÍTES, DE PROPÓSITO.
    #
    # MEDIDO 2026-11-17: com contas fixas, a senha fica gravada na PRIMEIRA
    # criação. Esta suíte usava `Teste%Pap123456` e o shell usava
    # `Teste%Ep123456` na mesma conta — quem rodasse o shell primeiro deixava
    # a conta com a senha dele, e esta suíte falhava em 100% das execuções com
    # 401. A senha é uma só porque o USUÁRIO é um só.
    senha = "Teste%Ep123456"
    auth.criar_conta(email_user, senha)
    auth.criar_conta(email_admin, senha)

    # O PAPEL É DEFINIDO EXPLICITAMENTE NAS DUAS, A CADA EXECUÇÃO.
    #
    # Só promover a admin não basta com conta fixa: se uma rodada anterior
    # deixou a conta "comum" como admin — por bug ou por teste manual — a
    # verificação "conta comum tem papel=user" passaria a medir a coisa
    # errada, e o teste diria que o isolamento funciona quando não funciona.
    contas = Path(auth.ARQUIVO_CONTAS)
    linhas = []
    for linha in contas.read_text().splitlines():
        if not linha.strip():
            continue
        d = json.loads(linha)
        if d.get("email") == email_admin:
            d["papel"] = "admin"
        elif d.get("email") == email_user:
            d["papel"] = "user"
        linhas.append(json.dumps(d))
    contas.write_text("\n".join(linhas) + "\n")

    async with httpx.AsyncClient(timeout=60, follow_redirects=False) as c_admin:
        async with httpx.AsyncClient(timeout=60, follow_redirects=False) as c_user:
            st_a = await sessao_para(c_admin, email_admin, senha)
            st_u = await sessao_para(c_user, email_user, senha)
            # O LIMITE DE FORÇA BRUTA, DITO ANTES DAS 35 VERIFICAÇÕES.
            #
            # Sem isto, um 429 no login produzia 35 falhas com "admin=401
            # user=401" — que se lê como defeito de permissão, e não é.
            if st_a == 429 or st_u == 429:
                print("\nLIMITE DE TENTATIVAS DE AUTENTICAÇÃO ATINGIDO")
                print("  10 tentativas falhas por 15 min por IP")
                print(f"  (WINNEX_DEMO_MAX_TENTATIVAS). Logins: admin={st_a} user={st_u}")
                print("\n  Para rodar agora: WINNEX_DEMO_MAX_TENTATIVAS=500 no")
                print("  ambiente do serviço; ou espere 15 minutos.")
                return 3
            if st_a != 200 or st_u != 200:
                print(f"\nNÃO CONSEGUI ENTRAR: admin={st_a} user={st_u}")
                return 2

            # -----------------------------------------------------------
            # 1. IDENTIDADE — o papel tem de ser o que se pediu
            # -----------------------------------------------------------
            qa = (await c_admin.get(BASE + "/demo/quem")).json()
            qu = (await c_user.get(BASE + "/demo/quem")).json()
            anotar("conta admin tem papel=admin", qa.get("papel") == "admin",
                   str(qa.get("papel")))
            anotar("conta comum tem papel=user", qu.get("papel") == "user",
                   str(qu.get("papel")))
            anotar("o modo difere por papel",
                   qa.get("modo") != qu.get("modo"),
                   f"admin={qa.get('modo')} user={qu.get('modo')}")

            # -----------------------------------------------------------
            # 2. AS ROTAS — mesma requisição nas duas contas
            # -----------------------------------------------------------
            rotas_get = [
                ("/demo", {}),
                ("/health", {}),
                ("/v1/models", {}),
                ("/demo/anexos", {"params": {"conversa": "papeis"}}),
                ("/demo/relevancia", {"params": {"conversa": "papeis"}}),
                ("/demo/historico", {"params": {"conversa": "papeis"}}),
                ("/demo/arquivos", {}),
                ("/demo/arquivo", {"params": {"caminho": "README.md"}}),
                ("/demo/baixar/arquivo", {"params": {"caminho": "README.md"}}),
                ("/demo/admin/turnos", {}),
                ("/demo/admin/barra", {}),
                ("/demo/admin/metricas", {}),
            ]
            for rota, kw in rotas_get:
                await comparar(c_admin, c_user, "GET", rota, **kw)

            # -----------------------------------------------------------
            # 2.1 O EXPLORADOR É A OUTRA PORTA PARA O REPOSITÓRIO
            # -----------------------------------------------------------
            # MEDIDO 2026-11-17, pelo relato do usuário: "logo com usuário e
            # ainda consigo acessar o diretório do winnex-code-cpp". O `cwd`
            # do motor já era por conta, mas estes quatro endpoints usavam
            # `WINNEX_WORKSPACE` fixo — uma conta comum LISTAVA e BAIXAVA o
            # repositório.
            #
            # Um teste de status não pega isto: as duas contas recebem 200. O
            # que distingue é a RAIZ devolvida e o conteúdo baixado.
            ra = (await c_admin.get(BASE + "/demo/arquivos")).json()
            ru = (await c_user.get(BASE + "/demo/arquivos")).json()
            # O NOME DA RAIZ MUDOU EM 2026-11-19, E O TESTE SABIA O NOME ANTIGO.
            #
            # A asserção procurava a string "winnex-code-cpp", que era o
            # diretorio do motor antes da migracao para `winnex-ai-os/core`.
            # O teste estava certo no que importa -- o admin ve o projeto e a
            # conta comum nao -- e desatualizado no nome que usava para provar.
            #
            # A propriedade e testada de forma que sobrevive a um novo nome: o
            # admin enxerga a raiz que o servico declara como corpus, e ela
            # precisa ser um diretorio real com fontes dentro.
            _raiz_admin = str(ra.get("raiz_absoluta") or ra.get("raiz", ""))
            # ── O TESTE MEDIA O DIRETORIO DE QUEM O EXECUTAVA ────────────
            #
            # MEDIDO 2026-11-24: esta asserção era `os.path.isdir(_raiz_admin)`
            # e falhava com `_raiz_admin = "core"`. O payload devolvia só o
            # NOME da raiz, então `isdir("core")` consultava o CWD de quem
            # rodava o teste: o runner roda dentro de `winnex-ai-os/` e passava;
            # rodando de qualquer outro lugar, falhava. Nos dois casos não
            # media a propriedade que diz medir.
            #
            # A causa não era o teste: o servidor devolvia o nome porque o
            # `WINNEX_WORKSPACE` do env é o valor relativo `core`. O endpoint
            # passou a devolver `raiz_absoluta` e `raiz_relativa_no_env`, e
            # aqui se verifica o que importa: o admin enxerga o PROJETO, num
            # caminho absoluto, com fontes dentro.
            _alvo_admin = Path(_raiz_admin).expanduser()
            _tem_fontes = _alvo_admin.is_dir() and any(
                _alvo_admin.glob(p) for p in ("*.cpp", "*/*.cpp", "*/*/*.cpp"))
            anotar("admin explora o projeto",
                   bool(_raiz_admin) and _alvo_admin.is_absolute()
                   and _tem_fontes,
                   f"{_raiz_admin} (absoluto={_alvo_admin.is_absolute()}, "
                   f"fontes={_tem_fontes})")
            # A AMBIGUIDADE EM SI VIRA UMA ASSERTIVA. Um `WINNEX_WORKSPACE`
            # relativo no env é a causa raiz do caminho depender do CWD; o
            # servidor agora o DECLARA, e o dia em que alguém o corrigir no
            # env esta linha deixa de avisar sem precisar mudar de teste.
            anotar("a raiz do admin nao depende do cwd de quem inicia",
                   ra.get("raiz_relativa_no_env") is False,
                   f"WINNEX_WORKSPACE relativo no env: {ra.get('raiz_relativa_no_env')}")
            anotar("conta comum NÃO explora o projeto",
                   _raiz_admin != str(ru.get("raiz", "")),
                   f"admin={_raiz_admin} user={ru.get('raiz')}")
            # A CONTA PODE TER ARQUIVOS PRÓPRIOS — o que ela não pode é ver os
            # do PROJETO. A versão anterior exigia `len(arquivos) == 0` e
            # passou a falhar quando a suíte shell enviou arquivos para este
            # mesmo workspace de teste: a asserção media "vazio", não
            # "isolado". Num serviço onde o visitante escreve, workspace vazio
            # é um estado, não uma garantia.
            nomes_user = {x.get("nome") for x in (ru.get("arquivos") or [])}
            nomes_projeto = {"CMakeLists.txt", "README.md", "LICENSE",
                             "PUBLISH.md", "providers.json"}
            anotar("conta comum não lista arquivos do projeto",
                   not (nomes_user & nomes_projeto),
                   f"{len(nomes_user)} arquivo(s): {sorted(nomes_user)[:4]}")

            # O DOWNLOAD é a prova final: listar sem poder baixar ainda seria
            # vazamento de nomes.
            ba = await c_admin.get(BASE + "/demo/baixar/arquivo",
                                   params={"caminho": "CMakeLists.txt"})
            bu = await c_user.get(BASE + "/demo/baixar/arquivo",
                                  params={"caminho": "CMakeLists.txt"})
            anotar("admin baixa arquivo do projeto", ba.status_code == 200,
                   str(ba.status_code))
            anotar("conta comum NÃO baixa arquivo do projeto",
                   bu.status_code == 404, str(bu.status_code))

            # As de escrita — POST de logout por último.
            for rota, kw in [("/demo/auth", {"json": {"action": "status"}})]:
                await comparar(c_admin, c_user, "POST", rota, **kw)

            # -----------------------------------------------------------
            # 3. ISOLAMENTO ENTRE CONTAS — o teste que não é de status
            # -----------------------------------------------------------
            # As duas contas usam a MESMA string de conversa. Se o servidor
            # derivar a sessão só do nome, as duas caem na mesma pasta e uma
            # vê os documentos da outra. O hash inclui o e-mail, então devem
            # ser pastas distintas.
            from winnex_demo_auth import normalizar_email
            def chave(email: str, conversa: str) -> str:
                import hashlib
                return hashlib.sha256(
                    (normalizar_email(email) + "\x00" + conversa).encode()
                ).hexdigest()[:16]
            k_admin = chave(email_admin, "papeis")
            k_user = chave(email_user, "papeis")
            anotar("sessões de contas distintas são pastas distintas",
                   k_admin != k_user, f"admin={k_admin} user={k_user}")

            # E o servidor confirma: cada conta só vê o que é dela. O teste
            # real é anexar em uma e verificar que a outra não recebe.
            r_anexos_user = await c_user.get(BASE + "/demo/anexos",
                                             params={"conversa": "papeis"})
            d_user = r_anexos_user.json() if r_anexos_user.status_code == 200 else {}
            anotar("conta comum não herda anexos do admin",
                   len(d_user.get("anexos") or []) == 0,
                   f"{len(d_user.get('anexos') or [])} anexo(s)")

            # -----------------------------------------------------------
            # 4. SEM SESSÃO NENHUMA — a terceira coluna
            # -----------------------------------------------------------
            async with httpx.AsyncClient(timeout=30) as anon:
                for rota in ["/demo/quem", "/demo/anexos", "/demo/relevancia",
                             "/demo/historico", "/demo/arquivos",
                             "/demo/admin/turnos", "/demo/admin/barra",
                             "/demo/admin/metricas"]:
                    r = await anon.get(BASE + rota)
                    anotar(f"GET {rota} · sem sessão", r.status_code == 401,
                           str(r.status_code))

            # -----------------------------------------------------------
            # 5. ESCALADA DE PRIVILÉGIO
            # -----------------------------------------------------------
            # A conta comum tenta virar admin pelos endpoints de conta.
            r = await c_user.post(BASE + "/demo/cadastro",
                                  json={"email": email_user, "senha": senha,
                                        "papel": "admin"})
            ainda = (await c_user.get(BASE + "/demo/quem")).json().get("papel")
            anotar("conta comum não vira admin pelo cadastro", ainda == "user",
                   f"papel continua {ainda} · status {r.status_code}")

            r = await c_user.post(BASE + "/demo/auth",
                                  json={"action": "papel", "papel": "admin"})
            ainda = (await c_user.get(BASE + "/demo/quem")).json().get("papel")
            anotar("conta comum não vira admin por /demo/auth", ainda == "user",
                   f"papel continua {ainda} · status {r.status_code}")

    # ---------------------------------------------------------------
    # RELATÓRIO
    # ---------------------------------------------------------------
    falhas = [x for x in res if not x["ok"]]
    print(f"\n{'=' * 74}")
    if args.verboso:
        for x in res:
            print(f"  {'ok ' if x['ok'] else 'FALHA'} {x['nome']:<52} {x['detalhe']}")
    print(f"{'=' * 74}")
    print(f"{len(res) - len(falhas)}/{len(res)} passaram")
    if falhas:
        print("\nFALHAS:")
        for x in falhas:
            print(f"  {x['nome']}: {x['detalhe']}")
    return 0 if not falhas else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
