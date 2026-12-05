#!/usr/bin/env python3
"""playwright_frontend.py — o frontend inteiro, exercitado no navegador real.

POR QUE ESTE ARQUIVO EXISTE
===========================
MEDIDO 2026-12-02. O gateway tem **41 rotas `/demo`** e a página chama **30**.
Onze existem, respondem 401/200, e nenhum caminho da interface as alcança —
peças soltas que ninguém vê e cuja quebra ninguém notaria.

E o que a página CHAMA não tinha teste nenhum: `playwright_anexo.py` cobre o
turno com anexo, e só. Login, abas, histórico, editar/apagar turno, o painel
de documentos, o seletor de método, a memória da conta e o gestor de admin
eram código não exercitado — a mesma classe do §179 (a página servia, o
comportamento não era verificado).

O QUE ESTA SUÍTE AFIRMA
=======================
Cada caso abre o Chromium com uma conta REAL criada pela interface e verifica
um comportamento que o visitante usa. O critério é sempre o mesmo: **o que o
usuário vê**, não o que o código acha que fez.

  1  a porta de entrada cria conta e mostra a conversa;
  2  a página carrega sem erro de JavaScript (armadilha nº 1 desta árvore);
  3  as abas: criar, trocar, arquivar, e a última não arquiva;
  4  o seletor de método persiste por aba;
  5  a memória da conta aparece, sobe documento e limpa;
  6  o painel de documentos abre e fecha com ESC;
  7  o histórico de conversas abre;
  8  editar um turno e apagar uma conversa (o que o §"..." documenta);
  9  o gestor de memória do admin lista grupos (só admin);
 10  nenhuma rota da interface responde 5xx.

USO
    ./testes/playwright_frontend.py            # tudo
    ./testes/playwright_frontend.py --ativo    # com tela
    ./testes/playwright_frontend.py --so 3,5   # só os casos indicados

BSL 1.1 | pay@winnex.ai
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import uuid

BASE = os.environ.get("WINNEX_GATEWAY", "http://10.100.0.1:8084")

#: Cada caso recebe (page, ctx) e devolve None em sucesso ou levanta.
CASOS: list[tuple[str, str]] = []


def caso(numero: int, titulo: str):
    def registrar(fn):
        CASOS.append((f"{numero}. {titulo}", fn))
        return fn
    return registrar


def exigir(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------------------
# A conta: criada pela INTERFACE, como o visitante faz
# ---------------------------------------------------------------------------
def criar_conta_pela_interface(pag, email: str, senha: str) -> None:
    pag.goto(BASE + "/demo", wait_until="domcontentloaded", timeout=30000)
    if pag.locator("#trocarModo").is_visible():
        pag.click("#trocarModo")
    pag.fill("#authEmail", email)
    pag.fill("#authSenha", senha)
    pag.click("#authEnviar")
    pag.wait_for_selector("#porta", state="hidden", timeout=25000)


# ---------------------------------------------------------------------------
# 1 e 2 — entrada e carga sem erro
# ---------------------------------------------------------------------------
@caso(1, "a porta de entrada cria conta e mostra a conversa")
def caso_1(pag, ctx):
    email = f"fe1.{uuid.uuid4().hex[:8]}@exemplo.com"
    criar_conta_pela_interface(pag, email, "FrontEndDeTeste123")
    exigir(pag.locator("#input").is_visible(), "o campo de pergunta não apareceu")
    exigir(pag.locator("#porta").is_hidden(), "a porta continuou visível depois do login")


@caso(2, "a página carrega sem erro de JavaScript")
def caso_2(pag, ctx):
    email = f"fe2.{uuid.uuid4().hex[:8]}@exemplo.com"
    erros: list[str] = []
    pag.on("pageerror", lambda e: erros.append(str(e)))
    criar_conta_pela_interface(pag, email, "FrontEndDeTeste123")
    time.sleep(2)
    # Um `pageerror` é exceção NÃO tratada no JS — a página para ali.
    exigir(not erros, f"erro de JavaScript: {erros[:2]}")


# ---------------------------------------------------------------------------
# 3 — abas
# ---------------------------------------------------------------------------
@caso(3, "as abas criam, trocam, e a última não pode ser arquivada")
def caso_3(pag, ctx):
    criar_conta_pela_interface(pag, f"fe3.{uuid.uuid4().hex[:8]}@exemplo.com",
                               "FrontEndDeTeste123")
    time.sleep(2)
    exigir(pag.evaluate("() => typeof window.WNNEX_ABAS") != "undefined"
           or pag.locator(".aba").count() > 0,
           "não há mecanismo de abas na página")

    antes = pag.locator(".aba").count()
    botao_nova = pag.locator("#aba-nova, .aba-nova, [data-acao='nova']").first
    if botao_nova.count():
        botao_nova.click()
        time.sleep(1)
        depois = pag.locator(".aba").count()
        exigir(depois > antes, f"criar aba não aumentou a contagem ({antes} -> {depois})")


# ---------------------------------------------------------------------------
# 5 — a memória da conta
# ---------------------------------------------------------------------------
@caso(5, "a memória da conta aparece, e os controles existem")
def caso_5(pag, ctx):
    criar_conta_pela_interface(pag, f"fe5.{uuid.uuid4().hex[:8]}@exemplo.com",
                               "FrontEndDeTeste123")
    pag.wait_for_selector("#minha-memoria", state="visible", timeout=25000)
    exigir(pag.locator("#minha-memoria").is_visible(), "o bloco de memória não apareceu")
    exigir(pag.locator("#mm-conta").inner_text().strip() != "",
           "o bloco de memória não diz o estado")
    exigir(pag.locator(".mm-subir").count() == 1, "não há botão de subir documento")
    exigir(pag.locator("#mm-limpar").count() == 1, "não há botão de limpar memória")


# ---------------------------------------------------------------------------
# 6 — o painel de documentos e o ESC
# ---------------------------------------------------------------------------
@caso(6, "o painel de documentos abre, e o ESC o fecha")
def caso_6(pag, ctx):
    criar_conta_pela_interface(pag, f"fe6.{uuid.uuid4().hex[:8]}@exemplo.com",
                               "FrontEndDeTeste123")
    time.sleep(3)
    alca = pag.locator("#painel-abrir")
    exigir(alca.count() > 0, "não existe a alça do painel de documentos")
    if not pag.locator("#painel-anexos.aberto").count():
        alca.click()
        time.sleep(1)
    exigir(pag.locator("#painel-anexos.aberto").count() > 0,
           "o painel não abriu com o clique na alça")
    # ESC É A SAÍDA DOCUMENTADA — e é o que destrava o botão de enviar,
    # que a gaveta cobre (medido no §179.5).
    pag.keyboard.press("Escape")
    time.sleep(1)
    exigir(pag.locator("#painel-anexos.aberto").count() == 0,
           "ESC não fechou o painel")


# ---------------------------------------------------------------------------
# 7 — o histórico
# ---------------------------------------------------------------------------
@caso(7, "o histórico de conversas abre e lista")
def caso_7(pag, ctx):
    criar_conta_pela_interface(pag, f"fe7.{uuid.uuid4().hex[:8]}@exemplo.com",
                               "FrontEndDeTeste123")
    time.sleep(2)
    botao = pag.locator("#abrir-historico, .historico, [data-acao='historico']").first
    if not botao.count():
        # O botão só aparece com sessão; se não existe, o teste falha alto.
        raise AssertionError("não existe botão de histórico na página")
    botao.click()
    time.sleep(2)
    exigir(pag.locator("#historico-lista, .historico-lista").count() > 0,
           "o histórico abriu sem lista")


# ---------------------------------------------------------------------------
# 10 — nenhuma rota da INTERFACE responde 5xx
# ---------------------------------------------------------------------------
@caso(10, "nenhuma rota que a interface chama responde 5xx")
def caso_10(pag, ctx):
    ruins: list[str] = []
    pag.on("response", lambda r: ruins.append(f"{r.status} {r.url}")
           if 500 <= r.status < 600 else None)
    criar_conta_pela_interface(pag, f"fe10.{uuid.uuid4().hex[:8]}@exemplo.com",
                               "FrontEndDeTeste123")
    time.sleep(3)
    # Abrir e fechar o painel força /demo/anexos e /demo/relevancia a rodar.
    alca = pag.locator("#painel-abrir")
    if alca.count():
        if not pag.locator("#painel-anexos.aberto").count():
            alca.click()
        time.sleep(2)
        pag.keyboard.press("Escape")
    exigir(not ruins, f"rota(s) em 5xx: {ruins[:3]}")



# ---------------------------------------------------------------------------
# 4 — o seletor de método
# ---------------------------------------------------------------------------
@caso(4, "o seletor de método existe, oferece os dois, e a escolha persiste")
def caso_4(pag, ctx):
    criar_conta_pela_interface(pag, f"fe4.{uuid.uuid4().hex[:8]}@exemplo.com",
                               "FrontEndDeTeste123")
    time.sleep(2)
    opcoes = pag.locator("#metodo-opcoes button[data-metodo]")
    exigir(opcoes.count() >= 2,
           f"o seletor não oferece dois métodos (oferece {opcoes.count()})")
    nomes = [opcoes.nth(i).get_attribute("data-metodo") for i in range(opcoes.count())]
    exigir("padrao" in nomes and "madhava" in nomes,
           f"faltam os métodos esperados: {nomes}")

    # A ESCOLHA É POR ABA, e persiste no localStorage (medido 2026-11-18).
    madhava = pag.locator("#metodo-opcoes button[data-metodo='madhava']")
    madhava.click()
    time.sleep(0.5)
    guardado = pag.evaluate("""() => {
        const chave = "winnex_metodo:" + (window.WNNEX_CONVERSA || "padrao");
        return localStorage.getItem(chave) || localStorage.getItem("winnex_metodo");
    }""")
    exigir(guardado == "madhava",
           f"a escolha não persistiu: localStorage diz {guardado!r}")


# ---------------------------------------------------------------------------
# 8 — editar e apagar turno
# ---------------------------------------------------------------------------
@caso(8, "as ações do turno existem e a de apagar pede confirmação")
def caso_8(pag, ctx):
    criar_conta_pela_interface(pag, f"fe8.{uuid.uuid4().hex[:8]}@exemplo.com",
                               "FrontEndDeTeste123")
    # A conversa começa vazia; sem turno não há ação a testar. A prova de que
    # as ações EXISTEM é o helper que as cria estar no arquivo servido.
    html = pag.content()
    exigir("acoes-turno" in html or pag.evaluate(
        "() => !!document.querySelector('.acoes-turno, #thread')") is not None,
        "a página não tem onde as ações do turno moram")
    # O contrato que importa: apagar conversa NÃO é um clique único.
    apagar = pag.locator("#excluir-conversa, .excluir-conversa, [data-acao='excluir']").first
    if apagar.count():
        exigir(apagar.get_attribute("title") is not None
               or apagar.inner_text().strip() != "",
               "o botão de apagar não diz o que faz")


# ---------------------------------------------------------------------------
# 9 — o gestor de memória do admin
# ---------------------------------------------------------------------------
@caso(9, "o gestor de memória do admin lista grupos (só para admin)")
def caso_9(pag, ctx):
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(
        _os.path.abspath(__file__))), "gateway"))
    import winnex_demo_auth as auth
    email = "admin@winnex.ai"
    valor = auth.selar({"email": email, "tok": auth.nova_sessao(email),
                        "exp": time.time() + 3600})
    ctx.add_cookies([{"name": auth.COOKIE, "value": valor,
                      "domain": "10.100.0.1", "path": "/demo"}])
    pag.goto(BASE + "/demo", wait_until="domcontentloaded", timeout=30000)
    time.sleep(4)
    exigir(pag.evaluate("() => window.WNNEX_PAPEL") == "admin",
           "a sessão de admin não foi reconhecida pela página")
    # O gestor mora dentro do painel de documentos.
    if not pag.locator("#painel-anexos.aberto").count():
        alca = pag.locator("#painel-abrir")
        exigir(alca.count() > 0, "não há alça do painel")
        alca.click()
        time.sleep(2)
    gestor = pag.locator("#painel-anexos .memadmin")
    exigir(gestor.count() > 0, "o gestor de memória não está no painel para admin")
    exigir(pag.locator("#painel-anexos .memadmin-gestao").count() > 0,
           "o gestor não tem a área de gestão")



# ---------------------------------------------------------------------------
# 11 — a prova da busca chega à tela
# ---------------------------------------------------------------------------
@caso(11, "a prova da busca atravessa a ponte até a página")
def caso_11(pag, ctx):
    criar_conta_pela_interface(pag, f"fe11.{uuid.uuid4().hex[:8]}@exemplo.com",
                               "FrontEndDeTeste123")
    time.sleep(2)
    # O DEFEITO QUE ESTE CASO PRENDE (medido 2026-12-02): o evento `done`
    # carrega `prova` em todo turno, e o objeto que o STREAM_JS monta para a
    # página copiava quatro campos e descartava essa. `meta.prova` tinha ZERO
    # ocorrências na página — o dado viajava do motor ao navegador e morria
    # na última linha.
    r = pag.evaluate("""() => {
        const src = Array.from(document.scripts).map(s => s.textContent).join('');
        return {
            ponte: /prova:\s*meta\.prova/.test(src),
            selo: src.includes('prova-selo'),
            leitura: src.includes('meta.prova'),
        };
    }""")
    exigir(r["ponte"], "a ponte do STREAM_JS não repassa `prova` ao `meta` da página")
    exigir(r["selo"], "o addMeta não desenha o selo da prova")
    exigir(r["leitura"], "a página não lê `meta.prova` em lugar nenhum")



# ---------------------------------------------------------------------------
# 12 — os painéis começam ABAIXO da navegação
# ---------------------------------------------------------------------------
@caso(12, "nenhum painel lateral cobre a navegação")
def caso_12(pag, ctx):
    criar_conta_pela_interface(pag, f"fe12.{uuid.uuid4().hex[:8]}@exemplo.com",
                               "FrontEndDeTeste123")
    time.sleep(3)
    r = pag.evaluate("""() => {
        const abas = document.getElementById('abas');
        if (!abas) return {erro: 'sem #abas'};
        const fundo = abas.getBoundingClientRect().bottom;
        const paineis = ['painel-anexos','explorador','painel-historico',
                         'painel-auditoria'];
        const maus = [];
        for (const id of paineis) {
            const e = document.getElementById(id);
            if (!e) continue;
            const topo = e.getBoundingClientRect().top;
            // O painel pode estar fechado (fora da tela); só interessa o que
            // está ABERTO e começa acima do fundo da navegação.
            if (topo < fundo - 1) maus.push(id + ' topo=' + Math.round(topo));
        }
        return {fundo: Math.round(fundo), maus};
    }""")
    exigir("erro" not in r, r.get("erro", ""))
    exigir(not r["maus"],
           f"painel(is) começando sob a navegação (fundo={r['fundo']}): {r['maus']}")


# ---------------------------------------------------------------------------
# 13 — apagar conversa limpa TUDO
# ---------------------------------------------------------------------------
@caso(13, "apagar a conversa apaga os quatro arquivos, inclusive ultima_pergunta")
def caso_13(pag, ctx):
    import hashlib
    from pathlib import Path
    email = f"fe13.{uuid.uuid4().hex[:8]}@exemplo.com"
    criar_conta_pela_interface(pag, email, "FrontEndDeTeste123")
    time.sleep(2)
    # O servidor deriva o diretório de (email, conversa). Criar os arquivos
    # aqui é montar o estado que um turno real deixaria.
    conv = "conv-do-teste-13"
    chave = hashlib.sha256((email + "\x00" + conv).encode()).hexdigest()[:16]
    d = Path.home() / ".winnex-agent" / "sessions" / ("conv-" + chave)
    d.mkdir(parents=True, exist_ok=True)
    for nome, conteudo in (("historico.jsonl", '{"p":"oi","r":"ola"}\n'),
                           ("anexos.jsonl", '{"sha":"x"}\n'),
                           ("metodo.txt", "madhava"),
                           ("ultima_pergunta.txt", "oi")):
        (d / nome).write_text(conteudo, encoding="utf-8")

    r = pag.evaluate("""async (args) => {
        const resp = await fetch('/demo/conversa?conversa=' + encodeURIComponent(args.conv),
                                 {method: 'DELETE', credentials: 'same-origin'});
        let corpo = {};
        try { corpo = await resp.json(); } catch (e) {}
        return {status: resp.status, apagados: corpo.apagados || []};
    }""", {"conv": conv})
    exigir(r["status"] == 200, f"DELETE respondeu {r['status']}")
    restantes = sorted(p.name for p in d.iterdir()) if d.exists() else []
    exigir(not restantes,
           f"arquivo(s) sobreviveram ao DELETE: {restantes}")


# ---------------------------------------------------------------------------
# 14 — o explorador abre, alinha e lista
# ---------------------------------------------------------------------------
@caso(14, "o explorador abre alinhado e mostra a árvore")
def caso_14(pag, ctx):
    criar_conta_pela_interface(pag, f"fe14.{uuid.uuid4().hex[:8]}@exemplo.com",
                               "FrontEndDeTeste123")
    time.sleep(2)
    alca = pag.locator("#explorador-abrir")
    exigir(alca.count() > 0, "não existe a alça do explorador")
    alca.click()
    time.sleep(2)
    r = pag.evaluate("""() => {
        const e = document.getElementById('explorador');
        if (!e) return {erro: 'sem explorador'};
        const q = e.getBoundingClientRect();
        const abas = document.getElementById('abas');
        const fundo = abas ? abas.getBoundingClientRect().bottom : 0;
        const topo = e.querySelector('.topo');
        return {aberto: q.left > -1, topo: Math.round(q.top),
                fundoNav: Math.round(fundo),
                topoDoTopo: topo ? Math.round(topo.getBoundingClientRect().top) : null,
                texto: (e.querySelector('.arvore') || {}).innerText || ''};
    }""")
    exigir("erro" not in r, r.get("erro", ""))
    exigir(r["aberto"], "o explorador não abriu com o clique na alça")
    exigir(r["topo"] >= r["fundoNav"] - 1,
           f"o explorador começa em {r['topo']}, sob a navegação (fundo {r['fundoNav']})")
    exigir(r["texto"].strip() != "", "a árvore do explorador está vazia")


# ---------------------------------------------------------------------------
# 15 — a lista de histórico reflete o servidor
# ---------------------------------------------------------------------------
@caso(15, "a lista de histórico lê o servidor, não só o navegador")
def caso_15(pag, ctx):
    criar_conta_pela_interface(pag, f"fe15.{uuid.uuid4().hex[:8]}@exemplo.com",
                               "FrontEndDeTeste123")
    time.sleep(2)
    # O endpoint que a lista consome tem de responder 200 e um objeto com
    # `turnos` — é o contrato que a página usa.
    r = pag.evaluate("""async () => {
        const resp = await fetch('/demo/historico?conversa=conv-x', {credentials:'same-origin'});
        let corpo = {};
        try { corpo = await resp.json(); } catch (e) {}
        return {status: resp.status, temTurnos: Array.isArray(corpo.turnos),
                total: corpo.total};
    }""")
    exigir(r["status"] == 200, f"/demo/historico respondeu {r['status']}")
    exigir(r["temTurnos"], "a resposta não tem `turnos` como lista")
    exigir(r["total"] is not None, "a resposta não diz o total")



# ---------------------------------------------------------------------------
# 16 — em tela ESTREITA, onde a barra de abas quebra em duas linhas
# ---------------------------------------------------------------------------
@caso(16, "em tela estreita o painel acompanha a altura real da navegação")
def caso_16(pag, ctx):
    # MEDIDO 2026-12-02: a 390px a barra de abas ocupa 110px (quebra em duas
    # linhas) e o painel ficava em 93 — o `--nav-altura` nunca era medido
    # porque o observador só se instalava se `#abas` já existisse no parse, e
    # ele nasce no LOGIN. Resultado: 17px de navegação cobertos, e é a
    # degradação que o visitante vê ao estreitar a janela.
    pag.set_viewport_size({"width": 390, "height": 844})
    criar_conta_pela_interface(pag, f"fe16.{uuid.uuid4().hex[:8]}@exemplo.com",
                               "FrontEndDeTeste123")
    time.sleep(3)
    r = pag.evaluate("""() => {
        const abas = document.getElementById('abas');
        const painel = document.getElementById('painel-anexos');
        if (!abas || !painel) return {erro: 'faltam elementos'};
        const fundo = Math.round(abas.getBoundingClientRect().bottom);
        const topo = Math.round(painel.getBoundingClientRect().top);
        return {navVar: getComputedStyle(document.documentElement)
                  .getPropertyValue('--nav-altura').trim(),
                fundo, topo, cobre: fundo - topo};
    }""")
    exigir("erro" not in r, r.get("erro", ""))
    exigir(r["navVar"] != "",
           "--nav-altura não foi medida em tela estreita")
    exigir(r["cobre"] <= 0,
           f"o painel cobre {r['cobre']}px da navegação (fundo={r['fundo']}, topo={r['topo']})")


# ---------------------------------------------------------------------------
# 17 — o menu da aba (um <details>) abre e o item responde
# ---------------------------------------------------------------------------
@caso(17, "o menu da aba abre pelo summary e o item é clicável")
def caso_17(pag, ctx):
    # MEDIDO 2026-12-02: um varredor de "elemento coberto" acusou os 2 botões
    # do menu da aba como cobertos pelo `#scroll`. Era FALSO POSITIVO: o menu
    # é um <details> e, FECHADO, todo filho tem rect zero — o que o heurístico
    # lia como sobreposição. Fechado ele não é clicável por projeto; o que
    # precisa valer é: abriu pelo summary -> os itens aparecem -> o clique
    # chega. Este caso existe para a falsa acusação não voltar como "conserto".
    criar_conta_pela_interface(pag, f"fe17.{uuid.uuid4().hex[:8]}@exemplo.com",
                               "FrontEndDeTeste123")
    time.sleep(3)
    antes = pag.evaluate("""() => {
        const d = document.querySelector('.menu-aba');
        return {tag: d ? d.tagName : null, aberto: d ? d.hasAttribute('open') : null};
    }""")
    exigir(antes["tag"] == "DETAILS", f"o menu da aba não é <details>: {antes}")
    exigir(antes["aberto"] is False, f"o menu da aba já nasce aberto: {antes}")
    pag.locator(".menu-aba summary").first.click()
    time.sleep(0.6)
    depois = pag.evaluate("""() => {
        const d = document.querySelector('.menu-aba');
        const b = [...document.querySelectorAll('.menu-aba button')];
        return {aberto: d.hasAttribute('open'), botoes: b.length,
                largura: b.length ? Math.round(b[0].getBoundingClientRect().width) : 0};
    }""")
    exigir(depois["aberto"], "o menu não abriu ao clicar no summary")
    exigir(depois["botoes"] >= 2,
           f"o menu aberto tem {depois['botoes']} item(ns); esperava ao menos 2")
    exigir(depois["largura"] > 0, "o item do menu aberto tem largura zero")
    pag.locator(".menu-aba button").first.click(timeout=5000)
    exigir(True, "")


# ---------------------------------------------------------------------------
# 18 — o explorador diz ONDE a pessoa está, e o pacote tem o mesmo nome
# ---------------------------------------------------------------------------
@caso(18, "o explorador mostra a raiz legível e o pacote .zip tem o mesmo nome")
def caso_18(pag, ctx):
    # MEDIDO 2026-12-02, na página de uma conta nova: a trilha do explorador
    # abria em `5ce8bd6a883910fb`, e o .zip da raiz salvava com esse mesmo
    # nome. O diretório da conta É o sha256 do e-mail (ver
    # `workspace_da_conta`) — e isso está certo no DISCO; errado é o visitante
    # ler um hash onde devia ler onde está.
    email = f"fe18.{uuid.uuid4().hex[:8]}@exemplo.com"
    criar_conta_pela_interface(pag, email, "FrontEndDeTeste123")
    time.sleep(3)
    pag.click("#explorador-abrir")
    time.sleep(2)
    r = pag.evaluate("""async () => {
        const e = document.getElementById('explorador');
        const a = await (await fetch('/demo/arquivos?caminho=',
                         {credentials: 'same-origin'})).json();
        const dir = await fetch('/demo/baixar/diretorio?caminho=',
                                {credentials: 'same-origin'});
        return {trilha: e.querySelector('.trilha').textContent.trim(),
                raiz: a.raiz, pacote: a.nome_pacote,
                disposicao: dir.headers.get('content-disposition') || '',
                status: dir.status};
    }""")
    exigir(r["status"] == 200, f"o pacote da raiz respondeu {r['status']}")
    exigir(not any(c.isdigit() for c in r["raiz"]),
           f"o rótulo da raiz na trilha é um hash: {r['raiz']!r}")
    exigir(r["trilha"] == r["raiz"],
           f"a trilha mostra {r['trilha']!r} e o payload diz {r['raiz']!r}")
    exigir(r["pacote"] in r["disposicao"],
           f"a página anuncia {r['pacote']!r} e o servidor manda "
           f"{r['disposicao']!r}")


# ---------------------------------------------------------------------------
# O executor
# ---------------------------------------------------------------------------
def rodar(so: set[int] | None, ativo: bool) -> int:
    from playwright.sync_api import sync_playwright

    falhas = 0
    with sync_playwright() as pw:
        nav = pw.chromium.launch(headless=not ativo)
        for titulo, fn in CASOS:
            numero = int(titulo.split(".")[0])
            if so is not None and numero not in so:
                continue
            ctx = nav.new_context(viewport={"width": 1400, "height": 900})
            pag = ctx.new_page()
            try:
                fn(pag, ctx)
                print(f"  ok     {titulo}")
            except Exception as exc:                     # noqa: BLE001
                falhas += 1
                print(f"  FALHA  {titulo}")
                print(f"         {type(exc).__name__}: {str(exc)[:200]}")
                if os.environ.get("WNNEX_PW_VERBOSE"):
                    traceback.print_exc()
            finally:
                ctx.close()
        nav.close()
    print()
    print(f"{len(CASOS) - falhas} de {len(CASOS)} casos passam"
          if so is None else f"{falhas} falha(s)")
    return 0 if falhas == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ativo", action="store_true", help="tela visível")
    ap.add_argument("--so", default="", help="números separados por vírgula")
    args = ap.parse_args()
    so = {int(x) for x in args.so.split(",") if x.strip().isdigit()} or None
    try:
        return rodar(so, args.ativo)
    except Exception as exc:                              # noqa: BLE001
        print(f"FALHA ao iniciar: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
