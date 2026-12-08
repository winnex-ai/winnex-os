#!/usr/bin/env python3
"""consulta.py — o visitante recebe a memória do grupo dele, e só a dele.

POR QUE ESTE ARQUIVO EXISTE
---------------------------
O corpo da memória já funcionava (`ingestao.py` vetoriza, `registro.py` guarda o
escopo), mas ninguém ligava o índice ao prompt. O que entrava no prompt era a
memória do MOTOR (`memory.cpp`), que lê o arquivo do operador — o vazamento do
§4 de `COSTURA_DA_INFERENCIA_20261121.md`.

Este arquivo é a boca: dada a pergunta e a conta que perguntou, devolve o bloco
de memória que ela pode ler.

AS DUAS PROVAS QUE ELE TEM DE DAR
---------------------------------
Eles são opostos, e um teste de um só lado é o que deixa passar vazamento:

  1. quem está em `para` de um documento vetorizado RECEBE o conteúdo;
  2. quem não está NÃO recebe — nem o texto, nem uma pista de que existe.

O segundo é mais difícil, porque "não achou" e "não tinha permissão" produzem o
mesmo resultado para quem perguntou. A implementação não decide depois de
buscar: ela escolhe ANTES quais índices pode abrir, e busca só neles. Assim um
grupo do qual a conta está fora não é consultado — não há o que filtrar depois.

DUAS CAMADAS, E O QUE CADA UMA RESOLVE
--------------------------------------
- **Seleção do índice** (`grupos_da_conta`): resolve o grupo. Barato, exato,
  conferido pelo `registro`. É o que impede o vazamento.
- **Ranking no índice** (`Store.search` com `prove=True`): resolve o documento
  dentro do grupo, e traz a garantia Cauchy-Schwarz de graça.

Se a segunda falhar, o erro dela não pode abrir a primeira: uma exceção na busca
devolve vazio, nunca "todos os grupos".

BSL 1.1 | pay@winnex.ai
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import registro  # noqa: E402

#: Quantos trechos entram no prompt. Três equilibram cobertura e contexto: o
#: prompt de sistema do motor já é ~1.900 tokens, e o teto de contexto da placa
#: é 19.565 (§52 do relatório de gargalos). Cada trecho aqui é ~800 caracteres.
TRECHOS = int(os.getenv("WINNEX_MEMORIA_TRECHOS", "3"))

#: Acima disto, um trecho é cortado. Um chunk de 800 chars cabe; o corte existe
#: para o caso de um índice antigo com chunks maiores.
LIMITE_TRECHO = int(os.getenv("WINNEX_MEMORIA_TRECHO_CHARS", "1200"))

#: O piso de similaridade. Abaixo disto o trecho não entra, mesmo sendo o
#: melhor. Um trecho de 0,09 no prompt custa contexto e não responde nada.
#:
#: ── O NÚMERO TEM DE SEGUIR O ENCODER, E ELE MUDOU (2026-11-23) ───────────
#:
#: 0,30 foi medido para o `Qwen3-Embedding-0.6B`, cujo cosseno entre uma
#: pergunta e o trecho que a responde fica em 0,4–0,7. Desde 2026-11-23 a
#: ingestão indexa com `hrr_encode` (256 dims, o encoder da stack), e a MESMA
#: pergunta sobre o MESMO contrato dá **0,2647** — medido: a busca do Store
#: devolvia o trecho certo com essa pontuação, e este piso o descartava. O
#: efeito era o pior possível: o índice funcionava e o visitante do grupo
#: recebia vazio, em silêncio.
#:
#: A escala do HRR é comprimida por construção (256 dims e vetores binados);
#: o piso 0,22 vence o ruído medido sem cortar o acerto. O `WINNEX_MEMORIA_PISO`
#: continua mandando quando posto, para a próxima troca de encoder ser medida
#: em vez de herdada.
#:
#: ── MEDIDO 2026-11-30, COM UM DATASET DE VERDADE (§173) ──────────────────
#:
#: Com 11 artigos da Wikipedia em português (Goiás + rios) indexados, o piso
#: 0,22 **não discrimina nada** — ele deixa passar tudo:
#:
#:   pergunta                                   classe   top-1
#:   "quais os principais rios de goias"        DENTRO   0,616
#:   "qual e a capital de goias"                DENTRO   0,651
#:   "o rio araguaia passa por quais estados"   DENTRO   0,681
#:   "qual e a capital da franca"               FORA     0,387
#:   "quem descobriu o brasil"                  FORA     0,481
#:   "quais os maiores monumentos do mundo"     FORA     0,353
#:
#: A 0,22, as três perguntas FORA devolviam três trechos cada — o modelo
#: receberia material irrelevante e teria de ignorá-lo sozinho, que é
#: exatamente o que ele não faz (§172).
#:
#: A 0,50, o conjunto separa por completo: 3/3 dentro com trecho, 3/3 fora
#: recusado. A faixa do "fora" vai até 0,481 (a mais próxima, medida perto do
#: limite "descobriu o brasil", porque o artigo de Goiás menciona Brasília), e
#: abaixo de 0,50 ela começa a passar.
#:
#: ── MAS O PISO ÚNICO É FRÁGIL, E ISSO FOI MEDIDO ────────────────────────
#:
#: O mesmo teste, com outro assunto (um contrato de fornecimento de 3 linhas e
#: a pergunta "qual a multa por atraso?"), dá **0,4947 no trecho CERTO**. A
#: 0,50 ele seria descartado — um falso negativo que a memória de um cliente
#: pagaria.
#:
#: Ou seja: 0,4947 (acerto) e 0,481 (erro) são indistinguíveis por um número
#: só. Escolher 0,48 deixa o erro passar; escolher 0,50 descarta o acerto.
#:
#: O piso continua em 0,50 por ser o melhor valor para ESTE dataset, e a nota
#: fica porque ela é o argumento contra confiar nele: **o discriminador de
#: verdade é relativo ao conjunto** — max(top-1) contra a distribuição DOS
#: OUTROS trechos do mesmo grupo —, e isso é o que o §173.4 deixa medido e o
#: gate (B) tem de usar, não o cosseno absoluto.
#:
#: O 0,22 continua correto para o encoder HRR (a nota acima). O encoder "nativo"
#: expandiu a escala, e este piso estava herdado de quando era o outro.
#:
#: ── E O PADRÃO VOLTOU A 0,22: EU TINHA QUEBRADO DOIS TESTES (2026-11-30) ──
#:
#: Eu subi este padrão para 0,50 com base no dataset da Wikipédia. Medido
#: depois: os dois testes que exercitam o escopo (`test_quem_esta_na_lista_
#: recebe` e o do índice corrompido) FALHAM a 0,50, porque o fixture deles —
#: um contrato de três linhas e "qual a multa por atraso?" — pontua **0,4947**
#: no trecho CERTO.
#:
#: Um número que separa um dataset e corta o acerto de outro não é um piso: é
#: um ajuste ao dataset do momento, feito escondido no código, quebrando o que
#: já funcionava. Revertido para 0,22 e a separação fica DISPONÍVEL por
#: operador, que é o lugar dela enquanto o discriminador relativo não existir:
#:
#:     WINNEX_MEMORIA_PISO=0.50    (para o dataset da Wikipédia)
#:
#: ── O PADRÃO SOBE PARA 0,40, E AGORA É MEDIDO NOS DOIS CONJUNTOS (2026-12-08) ─
#:
#: O relato que abriu isto: *"o sistema está sempre capturando memória do rio
#: sendo que isso era uma seção e não conhecimento"*. O sintoma é o piso — e a
#: causa é mais grave que o número.
#:
#: MEDIDO com o índice de produção (`wiki-goias`, 193 chunks), por cosseno do
#: top-1:
#:
#:   pergunta                                   classe   top-1
#:   "quais são os principais rios de Goiás?"   DENTRO   0,586
#:   "o rio Araguaia passa por quais estados?"  DENTRO   0,644
#:   "qual é a capital de Goiás?"               DENTRO   0,552
#:   "o que é um recurso administrativo?"       FORA     0,238
#:   "como peço aposentadoria por idade?"       FORA     0,266
#:   "quais os maiores monumentos do mundo?"    FORA     0,266
#:
#: E com o fixture do contrato (o outro dataset, o que motivou o 0,4947):
#:
#:   "qual a multa por atraso?"                 DENTRO   0,4947
#:   "quanto custa uma passagem para Paris?"    FORA     0,2718
#:
#: A separação é limpa e vale nos DOIS conjuntos: 0,35–0,45 preserva todo
#: acerto medido e recusa todo erro medido. O padrão fica em 0,40.
#:
#: Por que não o z-score, que a nota acima sugeria: MEDIDO, ele NÃO separa
#: neste corpus — "os maiores monumentos do mundo" dá z = 9,19 e o rio
#: Araguaia, que é acerto, dá 9,31. Com 193 chunks do mesmo artigo, a
#: distribuição dos OUTROS trechos é curta e ruidosa, e a razão top-1/média
#: mede o corpus, não a relevância. O cosseno absoluto separa porque a
#: pergunta fora de assunto não tem vizinho próximo de nenhum chunk.
#:
#: O QUE ISSO AINDA NÃO RESOLVE, e fica dito: uma pergunta DENTRO do assunto
#: que peça algo que o corpus não tem ("qual a vazão do rio Araguaia?")
#: devolve trechos que falam de rio sem responder. O piso decide "assunto",
#: não "responde" — e a frase de cobertura que vai no prompt continua sendo a
#: única defesa contra isso.
PISO = float(os.getenv("WINNEX_MEMORIA_PISO", "0.40"))


def grupos_da_conta(email: str) -> list[str]:
    """Os grupos cuja memória ESTA conta pode receber.

    A FONTE É O REGISTRO, não um cadastro — não existe cadastro de grupo no
    sistema (410 contas, 2 papéis). `pode_receber` já exige `para` E documento
    vetorizado; aqui só se percorre os grupos que têm algum documento.

    Uma conta sem e-mail não recebe nada. Isso não é um caso de borda: o caminho
    de serviço a serviço (`/ask` por token) chega sem conta, e a memória de um
    cliente não pode depender de o chamador ter mandado um cabeçalho.
    """
    if not (email or "").strip():
        return []
    return [g for g in registro.grupos() if registro.pode_receber(g, email)]


#: Os índices carregados, por grupo. O `Store.load()` custa segundos (decifra
#: docs e vetores, monta o motor Madhava) e NÃO pode ser pago por pergunta — o
#: mesmo motivo de o encoder do gateway ter um processo vivo (§`_EncoderVivo`).
#:
#: A CHAVE CARREGA O `manifest.json` MODIFICADO: um upload novo reescreve o
#: manifest, e um cache que só olhasse o nome do grupo serviria um índice velho
#: para sempre. É o mesmo papel do `fingerprint` no cache do motor.
_CACHE: dict[str, tuple[float, object]] = {}

#: Os `AuditedSearcher` por grupo — um por `Store`, vivo enquanto ele viver.
#:
#: POR QUE UM POR GRUPO, E NÃO UM SÓ: o `ReceiptLedger` é um arquivo com uma
#: cadeia SHA-256 encadeada, e `append` faz `_tail()` (lê a última linha) e
#: depois escreve. Dois processos do gateway — o serviço sobe com `concurrency`
#: > 1 — apontando para o MESMO arquivo leriam a mesma cauda e escreveriam dois
#: recibos com o mesmo `seq` e o mesmo `prev_hash`. A cadeia passaria a ter um
#: garfo, que é justamente o que ela existe para tornar impossível.
#:
#: Então a cadeia é POR GRUPO: `~/.winnex-memoria/grupos/<sha>/aar/`. O grupo
#: já é o diretório do índice (`_abrir`), e o recibo passa a ficar ao lado do
#: que ele audita — a mesma decisão do §5 do README do `memoria/`: "um grupo
#: não vê o outro porque não há o que filtrar".
#:
#: CUSTO MEDIDO: nenhum além do `_tail` que o `append` já faz. O ledger é
#: aberto no primeiro `append`, não no construtor (`ReceiptLedger.__init__` só
#: cria o diretório).
_AUDITADO: dict[str, object] = {}


def _marca_do_indice(grupo: str) -> float:
    """A idade do manifesto do grupo, em segundos. 0 quando não existe."""
    try:
        return (registro.dir_do_grupo(grupo) / "manifest.json").stat().st_mtime
    except OSError:
        return 0.0


def _abrir(grupo: str):
    """O `Store` de um grupo, carregado e mantido enquanto o manifesto não mudar.

    Importa `winnex_claude_men` aqui, e não no topo: o gateway roda no python do
    SISTEMA, onde esse pacote não existe — quem carrega este módulo é o modo
    `--servidor`, no venv do men. Um import no topo faria o gateway falhar ao
    importar um módulo de que ele só usa a CLI.
    """
    marca = _marca_do_indice(grupo)
    guardado = _CACHE.get(grupo)
    if guardado is not None and guardado[0] == marca:
        return guardado[1]

    # A PORTA ÚNICA É `ingestao.abrir_grupo`, E NÃO `Store.load()`.
    #
    # O índice é construído pelo encoder da stack (256 dims, `hrr_encode` do
    # motor). O `load` do Store reconstrói o embedder a partir do
    # `manifest["model"]` e passa esse nome ao `SentenceTransformer`, que tenta
    # BAIXAR um modelo chamado "winnex-hrr-256". MEDIDO 2026-11-23: cinco
    # testes desta suíte falharam assim — a consulta devolvia vazio, e o
    # visitante do grupo recebia nada em silêncio.
    #
    # `abrir_grupo` carrega o mesmo índice com o MESMO encoder que o escreveu.
    # A importação é tardia porque `ingestao` importa `registro`, que importa
    # este módulo.
    from ingestao import abrir_grupo     # noqa: PLC0415

    store = abrir_grupo(grupo)
    _CACHE[grupo] = (marca, store)
    # O cache do índice mudou: os buscadores auditados que o envolvem também.
    # A chave é (grupo, dono), então a limpeza varre o grupo inteiro — pop por
    # grupo deixaria as contas antigas apontando para um `Store` já trocado.
    for chave in [k for k in _AUDITADO if k[0] == grupo]:
        _AUDITADO.pop(chave, None)
    return store


def _buscador(grupo: str, store, dono: str = ""):
    """O `AuditedSearcher` deste grupo — o mesmo `Store`, agora com recibo.

    ── O QUE ESTAVA ROMPIDO (MEDIDO 2026-12-01) ────────────────────────────
    Esta função não existia, e `buscar` chamava `store.search` direto. O
    resultado, medido com `grep`:

        AuditedSearcher em memoria/consulta.py      0 ocorrências
        recibos AAR emitidos pelo turno do visitante 0
        recibos AAR emitidos pela sessão do operador 207

    O AAR provava que **a busca do agente de código foi completa**. Não provava
    nada sobre a busca que o visitante recebe — que é a que o produto vende.

    ── POR QUE `AgentAction` E NÃO O `search` DO MIDDLEWARE ───────────────
    O `AuditedSearcher.search` embrulha a busca; aqui a busca já foi feita
    logo acima, no mesmo `try` que trata a falha por grupo. Chamá-lo criaria
    uma SEGUNDA busca por pergunta, e o §173.17 registra por que duas
    implementações de "onde está o dado" divergem no primeiro caso de borda.

    O que se usa é o `ledger` dele: a peça que garante a cadeia. A evidência é
    montada por `retrieval_evidence`, a MESMA função que o MCP usa — assim as
    duas rotas emitem recibos comparáveis em vez de dois formatos.

    ── O RECIBO É OPCIONAL, E A BUSCA NÃO DEPENDE DELE ────────────────────
    Um `ReceiptLedger` que falha (disco cheio, permissão, índice de outro
    dono) não pode derrubar a memória do visitante. A exceção é engolida aqui
    e o motivo vai para a `prova`, que sobe ao prompt: o modelo passa a saber
    que aquele grupo não tem recibo, em vez de o sistema fingir que tem.
    """
    guardado = _AUDITADO.get((grupo, dono))
    if guardado is not None:
        return guardado
    from winnex_claude_men.middleware import AuditedSearcher   # noqa: PLC0415

    # A CADEIA É POR (GRUPO, CONTA). O índice é do grupo e é COMPARTILHADO:
    # pendurar o ledger nele faria duas contas escreverem na mesma sequência,
    # e a cadeia deixaria de significar "as buscas desta conta".
    raiz = getattr(store, "dir", None)
    ledger = None
    if raiz is not None:
        from winnex_claude_men.aar import ReceiptLedger        # noqa: PLC0415

        ledger = ReceiptLedger(Path(raiz) / "aar" / f"{dono or 'sem-conta'}.jsonl")
    # `enabled=False` porque o `search` do middleware é que o respeita; aqui o
    # recibo é emitido explicitamente e o construtor só empresta o ledger.
    buscador = AuditedSearcher(store, ledger=ledger, session=dono,
                               enabled=False)
    _AUDITADO[(grupo, dono)] = buscador
    return buscador


def _dono_da_conta(email: str) -> str:
    """O digest curto da conta — nunca o e-mail em claro num caminho.

    O grupo já é sha256 e não texto pelo motivo escrito no README do
    `memoria/`: "o caminho aparece em `ls`, em log e em suporte". Um e-mail num
    nome de arquivo é dado pessoal num lugar onde ninguém espera.
    """
    import hashlib

    return hashlib.sha256(
        (email or "").strip().lower().encode("utf-8")).hexdigest()[:16]


def _recibo(store, grupo: str, pergunta: str, resultado: dict,
             trechos: int, email: str = "") -> dict:
    """O recibo de UMA busca de grupo. Devolve o que o painel mostra, não o log.

    O `query` NÃO é gravado: o `AgentAction` guarda o digest e o comprimento.
    É a mesma decisão do `middleware.py`: "um recibo é auditável, não um
    keylogger".

    ── DOIS DONOS, DUAS CADEIAS (MEDIDO 2026-12-01) ────────────────────────
    A primeira versão usava `store.dir`, o diretório do ÍNDICE. Está errado:
    o índice é por GRUPO e é COMPARTILHADO — `abrir_grupo` e o `_CACHE` de
    `_abrir` devolvem o mesmo `Store` para o grupo inteiro. As contas que
    recebem o grupo escrevem então na mesma cadeia, e um recibo da conta A
    fica na mesma sequência de um recibo da conta B.

    A cadeia do AAR não prova só "a busca foi completa" — ela prova **quem**
    fez a busca, e é encadeada justamente para que um recibo não possa ser
    trocado depois. Misturar dois donos numa cadeia apaga as duas
    propriedades: a sequência deixa de significar "as buscas desta conta" e
    quem lê o ledger não sabe de quem é a linha.

    Então a cadeia é por (grupo, conta). A conta vai como digest — o mesmo
    motivo pelo qual o grupo já é sha256 e não texto: o diretório aparece em
    `ls` e em suporte, e um e-mail num caminho é dado pessoal em claro.
    """
    from winnex_claude_men.aar import AgentAction, sha256, retrieval_evidence

    dono = _dono_da_conta(email)
    buscador = _buscador(grupo, store, dono)
    escopo = resultado.get("scope") or {}
    commitment = None
    if hasattr(store, "commitment"):
        try:
            commitment = store.commitment(pergunta, k=trechos)
        except Exception:                                        # noqa: BLE001
            commitment = None
    evidence = retrieval_evidence(escopo, resultado.get("hits") or [],
                                  commitment)
    action = AgentAction(
        agent_id="claude-code",
        action="memory_search",
        params={
            "k": trechos,
            "prove": True,
            "redact": False,
            "query_digest": sha256(pergunta),
            "query_length": len(pergunta),
            # O QUE DISTINGUE ESTE RECIBO DOS OUTROS: a rota. Um recibo de
            # `turno` foi emitido pela pergunta de um visitante; um de `mcp`,
            # pela sessão do operador. Sem este campo, os dois ficam iguais na
            # cadeia e a pergunta "o visitante teve busca provada?" não tem
            # resposta.
            "rota": "turno",
            "grupo": grupo,
        },
        session="",
        purpose="the visitor's turn retrieved memory; the receipt says the "
                "search was complete",
    )
    receipt = buscador.ledger.append(
        action, evidence,
        {"returned": len(resultado.get("hits") or []),
         "answered": bool(resultado.get("hits"))})
    return {
        "receipt_id": receipt.receipt_id,
        "seq": receipt.seq,
        "chain_hash": receipt.chain_hash,
        "ledger": str(buscador.ledger.path),
    }


def buscar(pergunta: str, email: str, *, trechos: int = TRECHOS,
           piso: float = PISO) -> dict:
    """Os trechos de memória que esta conta pode receber para esta pergunta.

    Devolve `{"grupos": [...], "trechos": [{texto, grupo, doc, cosine, ...}],
    "prova": {...}}`.

    O `grupos` vazio é o resultado normal para a maioria das contas — e é o
    caso que tem de ser barato: sem grupo, não se carrega índice nenhum.
    """
    permitidos = grupos_da_conta(email)
    if not permitidos:
        return {"grupos": [], "trechos": [], "prova": {}, "ms": 0.0}

    saida: list[dict] = []
    prova: dict = {}
    inicio = time.time()
    for grupo in permitidos:
        try:
            store = _abrir(grupo)
            resultado = store.search(pergunta, k=trechos, prove=True)
        except Exception as exc:                                    # noqa: BLE001
            # UMA FALHA NUMA BUSCA NÃO PODE VIRAR "TODOS OS GRUPOS" NEM DERRUBAR
            # A RESPOSTA. O visitante perde a memória deste grupo neste turno e
            # continua tendo a resposta — a alternativa é o turno inteiro
            # falhar por um índice corrompido.
            prova[grupo] = {"erro": f"{type(exc).__name__}: {str(exc)[:120]}"}
            continue
        escopo = resultado.get("scope") or {}
        # ── A PROVA INTEIRA, NÃO QUATRO CAMPOS DELA (§171) ──────────────
        #
        # MEDIDO 2026-11-30: o `store.search` devolve `topk_proven`,
        # `kth_score`, `topk_id_overlap` e `claim` (store.py:594), e este dicionário
        # copiava QUATRO campos e descartava esses — `proven` vinha de
        # `rerank.proven`, um campo DIFERENTE de `topk_proven`.
        #
        # O resultado: a prova que o Madhava calcula chegava ao painel como
        # "proven: true" e ao MODELO como nada. O bloco do prompt (§ abaixo)
        # só usava `resultado["trechos"]`, e um modelo que não sabe quantos
        # trechos existem nem se a busca foi exaustiva não pode dizer o que
        # falta no material.
        re_rank = escopo.get("rerank") or {}
        prova[grupo] = {
            "indexed": escopo.get("indexed"),
            "returned": escopo.get("returned"),
            "bound_violations": escopo.get("bound_violations"),
            "pruned_by_bound": escopo.get("pruned_by_bound"),
            "exact_evals": escopo.get("exact_evals"),
            "proven": re_rank.get("proven"),
            # ── ELES NÃO ESTÃO EM `rerank`, E EU PUS EM `rerank` (§173.17) ──
            #
            # MEDIDO 2026-11-30, depois de escrever o §171: `scope.rerank`
            # tem SÓ três chaves — `policy`, `proven`, `reason`. As quatro que
            # eu procurava ali (`topk_proven`, `kth_score`, `topk_id_overlap`,
            # `claim`) estão em `scope`, no nível de cima
            # (`store.py:431-445`).
            #
            # O efeito era silencioso e grave: o §171 ligou o bloco a
            # `topk_proven`, ele chegou `None`, e o bloco passou a escrever a
            # frase SEM prova ("Estes são 3 trechos de 193") em vez da frase
            # COM prova. A correção funcionava pela metade e o teste não via.
            #
            # A lição é a do §167: ler a chave no lugar errado não dá erro,
            # dá `None` — e `None` vira "sem prova" em toda comparação.
            "topk_proven": escopo.get("topk_proven"),
            "kth_score": escopo.get("kth_score"),
            "topk_id_overlap": escopo.get("topk_id_overlap"),
            "claim": escopo.get("claim"),
        }
        # ── O RECIBO DA BUSCA QUE O VISITANTE RECEBE (2026-12-01) ────────
        #
        # O AAR existia e cobria só a sessão do operador. A busca do TURNO —
        # a que responde ao visitante — não deixava recibo nenhum, então
        # "esta resposta veio de uma busca completa?" não tinha registro.
        #
        # Emitir aqui, e não no `gateway`, mantém a regra do §120.10: quem
        # sabe o que foi buscado é esta função; o gateway só repassa.
        try:
            prova[grupo]["recibo"] = _recibo(store, grupo, pergunta,
                                             resultado, trechos, email)
        except Exception as exc:                                 # noqa: BLE001
            # SEM RECIBO NÃO É SEM BUSCA. A memória continua entregue; o que
            # se perde é a prova de que ela foi completa, e isso tem de
            # aparecer — no painel e no prompt — em vez de sumir.
            prova[grupo]["recibo_erro"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        for hit in resultado.get("hits") or []:
            cosine = float(hit.get("cosine") or 0.0)
            if cosine < piso:
                continue
            texto = str(hit.get("text") or "").strip()
            if not texto:
                continue
            meta = hit.get("meta") or {}
            saida.append({
                "texto": texto[:LIMITE_TRECHO],
                "grupo": grupo,
                "doc": meta.get("doc", hit.get("id", "")),
                "nome": meta.get("nome", ""),
                # ── A PÁGINA ATRAVESSA (2026-11-27) ──────────────────────
                #
                # A ingestão grava `pagina` e `total_paginas` no meta de cada
                # chunk desde 24/nov (`ingestao.py:752`), com a nota: "é o que
                # transforma o resultado de uma busca em algo que o leitor pode
                # citar e o `Read` pode abrir".
                #
                # E ESTA LINHA NÃO OS COPIAVA. O dado era gravado, lido do
                # `hit`, e descartado aqui — só `doc` e `nome` passavam.
                #
                # MEDIDO 2026-11-27: o efeito é que o bloco do prompt dizia
                #
                #     - [Odisseia.pdf] <800 chars do trecho>
                #
                # sem dizer de QUE PÁGINA. O modelo recebia 0,4% do livro e
                # nenhum endereço para o resto; quando a pergunta nomeava a
                # página 101, ele não tinha como saber onde o trecho estava nem
                # como pedir o resto. É a diferença entre "achei um parágrafo
                # deste livro" e "achei o parágrafo da página 87 deste livro, e
                # o `Read` pode abrir as páginas 86 a 88".
                #
                # `0` significa "página desconhecida" — é o que a ingestão
                # grava para um texto sem `\f` (um .md, um .csv). O chamador
                # trata 0 como ausência, nunca como a página zero.
                "pagina": int(meta.get("pagina") or 0),
                "total_paginas": int(meta.get("total_paginas") or 0),
                "cosine": round(cosine, 4),
            })

    saida.sort(key=lambda t: t["cosine"], reverse=True)
    return {
        "grupos": permitidos,
        "trechos": saida[:trechos],
        "prova": prova,
        "ms": round((time.time() - inicio) * 1000, 1),
    }


def bloco(pergunta: str, email: str, *, trechos: int = TRECHOS,
          piso: float = PISO) -> tuple[str, dict]:
    """O bloco de memória para o prompt, e a meta que o painel vai mostrar.

    O BLOCO É VAZIO QUANDO NÃO HÁ MEMÓRIA, e não um título sem conteúdo. Um
    cabeçalho "Memória da organização" seguido de nada ensina o modelo a
    inventar o que viria depois — o mesmo motivo de o motor não renderizar um
    bloco de memória vazio (`main.cpp:722`).

    O TEXTO DO BLOCO DIZ DE ONDE VEM. Sem isso o modelo cita "a memória" como se
    fosse o corpus, e o visitante não consegue distinguir o que é documento
    público do que é documento do grupo dele.
    """
    resultado = buscar(pergunta, email, trechos=trechos, piso=piso)
    if not resultado["trechos"]:
        return "", resultado

    linhas = [
        "",
        "# Memória da organização (documentos enviados pelo administrador)",
        "",
        "Estes trechos vêm de documentos que o administrador enviou para você.",
        "Eles NÃO são parte do corpus público e não devem ser citados como se",
        "fossem — cite pelo nome do arquivo quando usar um fato deles.",
        "",
    ]
    # ── O ESCOPO VAI AO MODELO, E É O QUE FALTAVA (§171) ────────────────
    #
    # MEDIDO 2026-11-30: o bloco dizia "aqui estão 6 trechos" e nada mais. O
    # modelo não sabia se havia 60 ou 60.000, nem se a busca cobriu tudo.
    #
    # Isso não é enfeite: é a diferença entre "encontrei isto" e "encontrei
    # isto E NADA MAIS ALCANÇA ESTE CORTE". A segunda frase é a que o Madhava
    # sabe provar, e sem ela o modelo responde sobre o conjunto como se ele
    # fosse só o que viu — que é exatamente o defeito que a árvore existe para
    # não ter.
    #
    # A frase só é escrita quando a prova EXISTE. `topk_proven` falso ou
    # ausente não vira "provavelmente" — vira silêncio, porque uma cobertura
    # que o sistema não pode afirmar não pode ser sugerida.
    # ── A PROVA CERTIFICA COBERTURA, NÃO RELEVÂNCIA (§173.19) ───────────
    #
    # MEDIDO 2026-11-30, com o dataset da Wikipédia: para a pergunta "qual é a
    # capital da França" — fora do acervo — o `topk_proven` é **True** e o
    # `kth_score` é 0,379. A prova está correta: entre os 193 trechos, estes 3
    # são de fato os melhores. O que ela NÃO diz, e não pode dizer, é que os 3
    # melhores sirvam para alguma coisa.
    #
    # A frase "com prova, os mais relevantes de 193" funde as duas perguntas —
    # e é o próprio `busca.cpp` desta árvore que separa: *"the proof answers
    # 'was anything omitted?', not 'was the right thing found?'"*.
    #
    # Por isso a frase de prova tem uma condição a mais: o material tem de
    # ser RELEVANTE, não só ótimo dentro do conjunto. O corte é o `piso` — o
    # mesmo número que já decidiu o que entra. Abaixo dele, "com prova" seria
    # verdade e enganosa ao mesmo tempo.
    _escopo = next(iter((resultado.get("prova") or {}).values()), None) or {}
    _indexados = _escopo.get("indexed")
    _devolvidos = _escopo.get("returned")
    _provado = _escopo.get("topk_proven")
    _corte = _escopo.get("kth_score")
    #: O melhor trecho devolvido já passou do piso (o `buscar` não devolve
    #: abaixo dele), então "o corte é relevante" é a mesma afirmação que "o
    #: top-1 está acima do piso". Os trechos existirem é a prova disso.
    _relevante = bool(resultado["trechos"]) and (
        isinstance(_corte, (int, float)) and _corte >= piso)
    if _indexados and _devolvidos:
        if _provado is True and _relevante:
            # A PROVA É SOBRE A BUSCA, NÃO SOBRE O ACERVO. "Os mais
            # relevantes de 193" é verdade e induz ao erro: 193 conta chunks
            # de TODOS os assuntos, e o modelo lia isso como "o conjunto tem
            # 193 pedaços e eu recebi os 3 que importam" — inclusive quando os
            # 3 eram de um assunto só e a pergunta era de outro (§2026-12-08).
            linhas.append(
                f"Estes {_devolvidos} trechos são, com prova, os mais relevantes "
                f"que este conjunto tem para ESTA pergunta: nenhum outro dos "
                f"{_indexados} pedaços indexados (de todos os assuntos) alcança a "
                f"pontuação do último trecho incluído.")
        else:
            # Sem prova: diz o que É verdade, sem afirmar cobertura. O
            # `kth_score` existe mesmo aqui, e é o número que deixa o modelo
            # perceber que o corte é um corte.
            # ── "DE N INDEXADOS" NÃO DIZ O QUE PARECE (2026-12-08) ───────
            #
            # O `indexed` conta CHUNKS, não documentos, e conta o índice
            # INTEIRO — inclusive os que são de outro assunto. A frase "3
            # trechos de 193 indexados" fez o modelo concluir que tinha o
            # conjunto completo e que um pedaço avulso (uma seção sobre rios)
            # era tudo o que existia sobre qualquer assunto. Ele respondeu ao
            # visitante que "o documento fornecido é fragmentado", quando o
            # fragmento era a escolha da busca, não o acervo.
            #
            # A frase agora diz as duas coisas que importam e são verdade: de
            # onde os trechos vêm, e que o acervo é de OUTROS assuntos.
            _corte = _escopo.get("kth_score")
            linhas.append(
                f"Estes são os {_devolvidos} trechos mais próximos desta pergunta "
                f"no conjunto indexado."
                + (f" O último deles pontua {_corte:.3f} de similaridade com a "
                   f"pergunta." if isinstance(_corte, (int, float)) else ""))
            linhas.append(
                f"O conjunto tem {_indexados} pedaços no total, e eles são de "
                f"OUTROS assuntos também — o que está acima é só a parte que "
                f"casou com esta pergunta.")
        linhas.append(
            "Se a resposta exigir material que não está acima, diga o que "
            "procuraria — não presuma que o conjunto diz mais do que isto.")
        linhas.append("")
    elif _escopo.get("erro"):
        # A busca falhou num grupo: o modelo TEM de saber que olhou para um
        # conjunto incompleto, senão responde como se tivesse visto tudo.
        linhas.append(
            "Atenção: a busca na memória falhou em pelo menos um conjunto. "
            "O que está acima pode não cobrir o material disponível.")
        linhas.append("")

    # ── A BUSCA FOI COMPLETA? O RECIBO DIZ (2026-12-01) ─────────────────
    #
    # O `topk_proven` acima responde "o top-K devolvido É o top-K global". O
    # recibo responde uma pergunta diferente e complementar: "esta busca foi
    # registrada, e é auditável depois?" — é o que o AAR assina, com a cadeia
    # de hash que impede trocar o resultado após o fato.
    #
    # A frase vai ao modelo porque ela É O PRODUTO: um chat "com respaldo"
    # que não sabe dizer se a busca foi completa está pedindo confiança, não
    # entregando prova. E a ausência dela também vai — um grupo sem recibo é
    # uma informação, não um silêncio.
    _recibos = [v.get("recibo") for v in (resultado.get("prova") or {}).values()
                if isinstance(v, dict) and v.get("recibo")]
    _sem_recibo = [g for g, v in (resultado.get("prova") or {}).items()
                   if isinstance(v, dict) and v.get("recibo_erro")]
    if _recibos:
        _ultimo = _recibos[0]
        linhas.append(
            f"A busca que trouxe estes trechos foi registrada e é auditável "
            f"(recibo {_ultimo.get('receipt_id')}, cadeia "
            f"{str(_ultimo.get('chain_hash') or '')[:16]}…).")
        linhas.append("")
    if _sem_recibo:
        linhas.append(
            "Atenção: a busca não pôde ser registrada em "
            + ", ".join(_sem_recibo)
            + " — o material acima existe, mas não há prova de que a busca "
              "foi completa.")
        linhas.append("")

    for t in resultado["trechos"]:
        origem = t["nome"] or t["doc"]
        pagina = t.get("pagina") or 0
        total = t.get("total_paginas") or 0
        # ── O ENDEREÇO VAI JUNTO COM O TRECHO ────────────────────────────
        #
        # MEDIDO 2026-11-27: o bloco dizia só `- [Odisseia.pdf] <texto>`. O
        # modelo recebia 2.400 chars de um livro de 643.862 — 0,4% — e nenhuma
        # indicação de onde aquele trecho estava nem de que havia o resto.
        #
        # Com a página, o texto passa a ser um ENDEREÇO além de conteúdo: o
        # agente pode ler o entorno (`Read page` lê a página inteira em 20 ms)
        # e o visitante pode conferir a citação. É a diferença entre um trecho
        # solto e uma referência.
        #
        # `pagina == 0` é "desconhecida" (texto sem `\f`: .md, .csv, .txt) e
        # não vira "página 0" no prompt — um número inventado seria pior que a
        # ausência dele.
        #
        # ── E "página 1 de 1" TAMBÉM É INVENTADO ─────────────────────────
        #
        # MEDIDO 2026-11-27, pelo teste: um `.md` sem `\f` ganha `pagina: 1` e
        # `total_paginas: 1` da ingestão, e o bloco escrevia
        #
        #     - [nota.md, pagina 1 de 1] # Nota ...
        #
        # O número é verdadeiro (o documento É uma página) e a LEITURA é falsa:
        # sugere paginação a um documento que não pagina, e o `Read page=1`
        # sobre um `.md` é recusado pela própria ferramenta (`tools.cpp:317`,
        # "`page` only applies to a PDF"). Um endereço que não abre é pior que
        # a ausência de endereço.
        if pagina > 0 and total > 1:
            rotulo = f"[{origem}, pagina {pagina} de {total}]"
        elif pagina > 0 and total == 0:
            rotulo = f"[{origem}, pagina {pagina}]"
        else:
            rotulo = f"[{origem}]"
        linhas.append(f"- {rotulo} {t['texto']}")
        linhas.append("")
    # A INSTRUÇÃO QUE FAZ O ENDEREÇO SERVIR PARA ALGO.
    #
    # Não é prompt engineering no sentido que o TREE §23 proíbe: ela não pede
    # ao modelo um trabalho que o código deveria fazer. Ela diz o que o
    # sistema PODE fazer — e sem dizer, a ferramenta existe e não é usada, que
    # é o defeito medido em `main.cpp:1610` ("a ferramenta sem o aviso não
    # serve").
    if any((t.get("pagina") or 0) > 0 for t in resultado["trechos"]):
        linhas.append(
            "Se a pergunta exigir o que está além destes trechos, leia a "
            "página indicada com a ferramenta Read (file_path e page).")
        linhas.append("")
    return "\n".join(linhas), resultado


def servidor() -> int:
    """Uma requisição por linha em stdin, uma resposta JSON por linha em stdout.

    POR QUE UM PROCESSO VIVO, E NÃO UM `subprocess.run` POR PERGUNTA: medido, o
    `Store.load()` decifra `docs.enc` e `vectors.enc` e monta o motor Madhava —
    segundos, não milissegundos. O gateway já resolveu esse mesmo problema para
    o encoder com um processo vivo (§`_EncoderVivo`, 5,9 s → 2,4 s por turno).
    Recarregar por pergunta faria a memória custar mais que a resposta.

    O PROTOCOLO É O MÍNIMO: `{"pergunta": ..., "email": ...}` entra,
    `{"bloco": ..., "meta": ...}` sai. Cada requisição é independente, e uma que
    falha devolve `{"erro": ...}` sem derrubar o processo — um índice corrompido
    não pode calar a memória dos outros grupos.

    stdin fechado (EOF) encerra. É o que o gateway usa para derrubar o processo
    no shutdown, e o que um `echo | consulta.py --servidor` faz no teste.
    """
    import json
    import traceback

    for linha in sys.stdin:
        linha = linha.strip()
        if not linha:
            continue
        try:
            pedido = json.loads(linha)
            texto, meta = bloco(str(pedido.get("pergunta") or ""),
                                str(pedido.get("email") or ""),
                                trechos=int(pedido.get("trechos") or TRECHOS),
                                piso=float(pedido.get("piso") or PISO))
            resposta = {"bloco": texto, "meta": meta}
        except Exception as exc:                                    # noqa: BLE001
            # O ERRO VAI NA RESPOSTA, e o processo continua. Um `raise` aqui
            # derrubaria o servidor inteiro por causa de uma pergunta.
            resposta = {"erro": f"{type(exc).__name__}: {str(exc)[:200]}",
                        "traceback": traceback.format_exc()[-400:]}
        sys.stdout.write(json.dumps(resposta, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":                                          # pragma: no cover
    import argparse
    import json

    ap = argparse.ArgumentParser(prog="consulta", description="memória que a conta recebe")
    ap.add_argument("pergunta", nargs="?", default="")
    ap.add_argument("--email", default="")
    ap.add_argument("--servidor", action="store_true",
                    help="uma requisição JSON por linha em stdin")
    ap.add_argument("--json", action="store_true", help="JSON em vez de texto")
    args = ap.parse_args()

    if args.servidor:
        raise SystemExit(servidor())
    if not args.pergunta:
        ap.error("falta a pergunta (ou use --servidor)")

    texto, meta = bloco(args.pergunta, args.email)
    if args.json:
        print(json.dumps({"bloco": texto, "meta": meta}, ensure_ascii=False, indent=2))
    else:
        print(texto or "(sem memória para esta conta)")
