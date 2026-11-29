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
PISO = float(os.getenv("WINNEX_MEMORIA_PISO", "0.22"))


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
    return store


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
        prova[grupo] = {
            "indexed": escopo.get("indexed"),
            "returned": escopo.get("returned"),
            "bound_violations": escopo.get("bound_violations"),
            "proven": (escopo.get("rerank") or {}).get("proven"),
        }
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
