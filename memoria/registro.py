#!/usr/bin/env python3
"""registro.py — o diário da memória permanente: quem subiu o quê, para quem.

POR QUE ESTE ARQUIVO EXISTE
---------------------------
O `Store` do `winnex-claude-men` sabe vetorizar e provar, mas não tem onde
guardar ESCOPO: o `manifest.json` tem contagem por fonte, não a relação entre um
documento e os usuários que podem recebê-lo. Medido em 2026-11-21 — e é por isso
que este diário existe fora do índice, ao lado dele.

O QUE ELE GARANTE
-----------------
1. UMA LINHA POR EVENTO, NUNCA UMA EDIÇÃO. O estado de um documento é a última
   linha que o menciona. Um evento que sobrescreve apaga a evidência de que ele
   aconteceu, e a pergunta "por que este documento não entrou" só a história
   responde. É o mesmo desenho do `worm` do motor.

2. O NÚMERO SAI DE QUEM FEZ O TRABALHO. `%` vetorizado é
   `vetorizados / total` contado AQUI, das linhas, e não do painel. Um painel
   que calcula o próprio número pode estar bonito e errado.

3. A LINHA É ATÔMICA. `fsync` antes de `close`, porque o processo que grava pode
   ser morto (a fila roda fora do gateway) e um `recebido` sem o arquivo no
   disco é um documento que o painel jura existir.

O FORMATO está em `analises/MEMORIA_PERMANENTE_ADMIN_20261121.md` §13.

BSL 1.1 | pay@winnex.ai
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

#: Raiz de tudo o que é memória permanente. Fora do repositório e fora do
#: workspace de qualquer conta: é dado de cliente, não código (ver `config.json`).
RAIZ = Path(os.getenv("WINNEX_MEMORIA", "~/.winnex-memoria")).expanduser()

REGISTRO = RAIZ / "registro.jsonl"
ENTRADA = RAIZ / "entrada"
GRUPOS = RAIZ / "grupos"

#: Os estados, em ordem. `falhou:<motivo>` é o único com sufixo.
#: Os estados, em ordem. `falhou:<motivo>` é o único com sufixo.
#: 
#: `escopo` NÃO MUDA O ESTADO DA INGESTÃO — ele registra que alguém
#: mudou QUEM RECEBE. Um documento `vetorizado` que muda de grupo
#: continua vetorizado; o painel lê o último evento de escopo para a
#: lista e o último de estado para o progresso.
ESTADOS = ("recebido", "vetorizando", "vetorizado", "falhou", "escopo", "removido")


# ---------------------------------------------------------------------------
# Identidade
# ---------------------------------------------------------------------------
def normalizar_grupo(nome: str) -> str:
    """A forma canônica de um nome de grupo.

    MEDIDO 2026-11-21: dois textos que normalizam para o mesmo hash são o MESMO
    grupo, e deixar isso para o `hashlib` significa que `Contratos`, `contratos`
    e ` contrato s ` seriam três índices ou um, dependendo do espaço. A regra é
    escrita aqui, uma vez: minúsculas, espaços colapsados em `-`, e só
    `[a-z0-9._-]`.
    """
    texto = (nome or "").strip().lower()
    texto = re.sub(r"\s+", "-", texto)
    texto = re.sub(r"[^a-z0-9._-]", "", texto)
    return texto.strip("-.")


def dir_do_grupo(nome: str) -> Path:
    """O diretório do índice de um grupo.

    O NOME É HASH, NÃO TEXTO. O caminho aparece em `ls`, em log de erro e em
    suporte; `contratos-2026` num nome de diretório é informação em texto claro
    sobre o cliente. O hash é determinístico e não precisa ser reversível —
    mesmo motivo do diretório de conta e de sessão.
    """
    canonico = normalizar_grupo(nome)
    if not canonico:
        raise ValueError("grupo vazio")
    marca = hashlib.sha256(canonico.encode()).hexdigest()[:16]
    return GRUPOS / marca


def sha256_de(caminho: Path) -> str:
    h = hashlib.sha256()
    with caminho.open("rb") as fh:
        for bloco in iter(lambda: fh.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# O registro
# ---------------------------------------------------------------------------
def _agora() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _garantir(raiz: Path = RAIZ) -> None:
    """Cria a raiz e as filhas com 0700.

    O pai também é 0700: um filho protegido dentro de um pai listável revela
    QUAIS grupos existem — o mesmo defeito que `workspace_da_conta` já corrigiu
    para as contas.
    """
    for pasta in (raiz, raiz / "entrada", raiz / "grupos"):
        pasta.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(pasta, 0o700)
        except OSError:
            pass


def anexar(*, doc: str, grupo: str, de: str, para: list[str], estado: str,
           nome: str = "", arquivo: str = "", sha256: str = "",
           bytes_: int = 0, extra: dict | None = None) -> dict:
    """Acrescenta UM evento ao diário. Devolve a linha gravada.

    A linha é escrita com `fsync`: quem grava pode ser morto no meio, e um
    `recebido` que some no page cache é um documento que o painel jura existir
    e a fila não vai processar.
    """
    canonico = normalizar_grupo(grupo)
    if not canonico:
        raise ValueError("grupo vazio")
    if not doc:
        raise ValueError("doc vazio")
    if estado not in ESTADOS and not estado.startswith("falhou:"):
        raise ValueError(f"estado inválido: {estado}")

    _garantir()
    linha = {
        "doc": doc,
        "grupo": canonico,
        "de": (de or "").strip().lower(),
        # `para` é a ÚNICA fonte de escopo até existir cadastro de grupo.
        "para": sorted({e.strip().lower() for e in (para or []) if e and e.strip()}),
        "estado": estado,
        "quando": _agora(),
        "nome": nome,
        "arquivo": arquivo,
        "sha256": sha256,
        "bytes": int(bytes_ or 0),
    }
    if extra:
        linha["extra"] = extra

    with REGISTRO.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(linha, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    try:
        os.chmod(REGISTRO, 0o600)
    except OSError:
        pass
    return linha


def ler() -> list[dict]:
    """Todas as linhas, na ordem em que foram gravadas. Corrompida é ignorada."""
    if not REGISTRO.is_file():
        return []
    linhas: list[dict] = []
    with REGISTRO.open("r", encoding="utf-8") as fh:
        for bruta in fh:
            bruta = bruta.strip()
            if not bruta:
                continue
            try:
                linhas.append(json.loads(bruta))
            except json.JSONDecodeError:
                # Um processo morto no meio de uma escrita deixa a última linha
                # truncada. Perder ESSA linha é correto; perder as anteriores é
                # o defeito que o `continue` evita.
                continue
    return linhas


# ---------------------------------------------------------------------------
# A visão por documento e por grupo
# ---------------------------------------------------------------------------
@dataclass
class Documento:
    """O estado ATUAL de um documento: a última linha que o mencionou."""
    doc: str
    grupo: str
    de: str
    para: list[str]
    estado: str
    quando: str
    nome: str = ""
    arquivo: str = ""
    sha256: str = ""
    bytes: int = 0
    historico: list[str] = field(default_factory=list)

    @property
    def vetorizado(self) -> bool:
        return self.estado == "vetorizado"

    @property
    def falhou(self) -> bool:
        return self.estado.startswith("falhou")

    def motivo(self) -> str:
        return self.estado.split(":", 1)[1] if self.falhou else ""


def documentos(grupo: str | None = None) -> dict[str, Documento]:
    """O estado atual de cada documento, opcionalmente só de um grupo.

    A ÚLTIMA linha com o mesmo `doc` ganha. A ordem do arquivo é a ordem dos
    eventos, então percorrer do começo ao fim e sobrescrever é exatamente
    "o último vence" — e é o que faz um `falhou` posterior corrigir um
    `vetorizando` anterior sem editar nada.
    """
    canonico = normalizar_grupo(grupo) if grupo else None
    atual: dict[str, Documento] = {}
    for linha in ler():
        d = linha.get("doc")
        if not d:
            continue
        if canonico is not None and linha.get("grupo") != canonico:
            continue
        anterior = atual.get(d)
        # O ESTADO DE UM DOCUMENTO É O ÚLTIMO EVENTO DE ESTADO — e não o último
        # evento. `escopo` muda a lista; `removido` tira da memória.
        if anterior is not None and linha.get("estado") == "escopo":
            anterior.para = list(linha.get("para") or [])
            anterior.historico = anterior.historico + ["escopo"]
            continue
        registro = Documento(
            doc=d,
            grupo=linha.get("grupo", ""),
            de=linha.get("de", ""),
            para=list(linha.get("para") or []),
            estado=linha.get("estado", ""),
            quando=linha.get("quando", ""),
            nome=linha.get("nome", ""),
            arquivo=linha.get("arquivo", ""),
            sha256=linha.get("sha256", ""),
            bytes=int(linha.get("bytes") or 0),
            historico=(anterior.historico if anterior else []) + [linha.get("estado", "")],
        )
        if linha.get("estado") == "escopo" and anterior is not None:
            registro.estado = anterior.estado
        # Campos imutáveis que vieram na linha original e não se repetem nos
        # eventos de estado: sem herdar, um `vetorizado` apagaria o nome e o
        # caminho que o `recebido` trouxe.
        if anterior is not None:
            registro.nome = registro.nome or anterior.nome
            registro.arquivo = registro.arquivo or anterior.arquivo
            registro.sha256 = registro.sha256 or anterior.sha256
            registro.bytes = registro.bytes or anterior.bytes
            # `escopo` e `removido` trazem a lista DELIBERADAMENTE (a nova ou
            # vazia), e é ela que vale — herdar aqui desfaria a remoção.
            if linha.get("estado") not in ("escopo", "removido"):
                registro.para = registro.para or anterior.para
            registro.de = registro.de or anterior.de
        atual[d] = registro
    return atual


def progresso(grupo: str | None = None) -> dict:
    """O `%` vetorizado — e os números que o compõem, sempre juntos.

    UM PERCENTUAL SOZINHO É UM NÚMERO QUE NINGUÉM PODE CONFERIR. A resposta traz
    `total`, `vetorizados`, `recebidos`, `falharam` e `percentual`; se a soma não
    fecha, o painel pode mostrar o que falta em vez de um 80% que parece bom.
    """
    docs = documentos(grupo)
    total = len(docs)
    vetorizados = sum(1 for d in docs.values() if d.vetorizado)
    falharam = sum(1 for d in docs.values() if d.falhou)
    recebidos = sum(1 for d in docs.values() if d.estado == "recebido")
    vetorizando = sum(1 for d in docs.values() if d.estado == "vetorizando")
    return {
        "grupo": normalizar_grupo(grupo) if grupo else "",
        "total": total,
        "vetorizados": vetorizados,
        "recebidos": recebidos,
        "vetorizando": vetorizando,
        "falharam": falharam,
        # `None`, e não 0, quando não há documento: "nada enviado" e "0% de algo"
        # são afirmações diferentes, e o painel mostra "—" para a primeira.
        "percentual": (round(100.0 * vetorizados / total, 1) if total else None),
        "documentos": sorted(
            (d.__dict__ for d in docs.values()),
            key=lambda x: (x["grupo"], x["nome"] or x["doc"]),
        ),
    }


def grupos() -> list[str]:
    """Os grupos que têm ao menos um documento no diário."""
    return sorted({linha.get("grupo", "") for linha in ler() if linha.get("grupo")})


# ---------------------------------------------------------------------------
# MUDAR O ESCOPO DE UM DOCUMENTO QUE JÁ ESTÁ NA MEMÓRIA
# ---------------------------------------------------------------------------
# O ALCANCE É A DECISÃO MAIS DELICADA DO PRODUTO, e ela não pode exigir reenviar
# o arquivo: quem subiu um contrato para o grupo errado precisa corrigir o
# acesso, não gastar o encoder de novo.
#
# POR QUE UM EVENTO E NÃO UMA EDIÇÃO: o diário é append-only (§14), e o estado
# de um documento é a última linha. Mudar `para` é uma linha nova com
# `estado="escopo"` e a lista nova — a lista anterior continua legível no
# histórico, que é o que responde "quem tinha acesso em 14/03".
#
# A LISTA NOVA SUBSTITUI, não soma. "Dar acesso" e "tirar acesso" seriam duas
# operações com duas telas; a tela do admin mostra as caixas marcadas e a lista
# resultante, e um clique desmarcando remove. Somar seria uma API que não sabe
# como negar — e negar é o caso que importa.
def definir_para(doc: str, para: list[str], *, de: str = "") -> dict:
    """Define QUEM RECEBE um documento que já está na memória.

    Devolve a linha gravada. Recusa documento que não existe: criar um `para`
    sem documento produziria uma permissão que não libera nada e que ninguém
    encontraria para apagar.
    """
    atual = documentos().get(doc)
    if atual is None:
        raise ValueError(f"documento desconhecido: {doc}")
    destinos = sorted({e.strip().lower() for e in (para or []) if e and e.strip()})
    return anexar(doc=doc, grupo=atual.grupo, de=de or atual.de, para=destinos,
                  estado="escopo", nome=atual.nome)


def remover(doc: str, *, de: str = "") -> dict:
    """Tira um documento da memória.

    O ESTADO VIRA `removido`, e a lista `para` fica VAZIA — as duas coisas, e
    nessa ordem de importância: o estado é o que o painel lê para não listá-lo
    como memória viva, e a lista vazia é o que faz `pode_receber` negar mesmo se
    algum caminho esquecer de conferir o estado.

    O ÍNDICE NÃO É TOCADO AQUI. O `Store` não tem `remove`; o documento continua
    entre os vetores até o grupo ser reconstruído (ver `compactar`). O que muda
    imediatamente é o ESCOPO: `pode_receber` deixa de responder sim, e o
    `consulta.bloco` não abre mais o grupo por causa dele. É a garantia que
    importa — a memória deixa de ser entregue no instante em que o admin manda.
    """
    atual = documentos().get(doc)
    if atual is None:
        raise ValueError(f"documento desconhecido: {doc}")
    return anexar(doc=doc, grupo=atual.grupo, de=de or atual.de, para=[],
                  estado="removido", nome=atual.nome)


def zerar(*, de: str = "", grupo: str | None = "") -> dict:
    """Tira TODOS os documentos da memória. Devolve o que aconteceu, contado.

    ── POR QUE ISTO NÃO É `rm -rf` ───────────────────────────────────────────
    O registro é um DIÁRIO append-only: cada linha é um evento datado, e a
    linha nunca é reescrita. `documentos()` lê o último evento de cada `doc`.
    Zerar, então, é ACRESCENTAR um `removido` para cada documento vivo — não
    apagar o arquivo. O histórico continua lá, com quem mandou, quando e o que
    foi removido; o que muda é o estado atual. Apagar o diário destruiria a
    única prova de que a memória teve aquele conteúdo.

    ── O QUE SAI DO ÍNDICE, E O QUE NÃO SAI ────────────────────────────────
    Esta função mexe no REGISTRO, não no índice. O vetor continua em
    `grupos/<hash>/vectors.enc` até alguém reconstruir o grupo (`compactar`).
    A separação é de propósito: o registro é texto e pode ser corrigido sob
    concorrência; o índice é uma matriz e reconstruí-lo é caro. Quem chama as
    duas sabe que a primeira é o que garante o ESCOPO (nada é entregue) e a
    segunda é o que devolve o ESPAÇO.

    ── O `grupo` VAZIO ZERA TUDO, E ISSO É A DIFERENÇA QUE IMPORTA ──────────
    `zerar(de="x")` sem grupo é a operação de "limpar a memória inteira"; com
    grupo, é "limpar este grupo". As duas existem porque a tela oferece as
    duas, e uma função com um parâmetro opcional que muda o alcance precisa
    DIZER o alcance no que devolve.
    """
    alvo = normalizar_grupo(grupo) if grupo else None
    vivos = {d.doc: d for d in documentos(alvo).values()
             if d.estado != "removido"}
    if not vivos:
        return {"ok": True, "removidos": 0, "grupos": [], "escopo": alvo or "",
                "nota": "não havia documento vivo para remover"}

    grupos_tocados: set[str] = set()
    for doc, atual in vivos.items():
        anexar(doc=doc, grupo=atual.grupo, de=de or atual.de, para=[],
               estado="removido", nome=atual.nome)
        grupos_tocados.add(atual.grupo)

    return {
        "ok": True,
        "removidos": len(vivos),
        "grupos": sorted(grupos_tocados),
        "escopo": alvo or "(todos)",
        # O estado do ÍNDICE vai dito, em vez de prometido: quem zera precisa
        # saber que o espaço ainda não voltou e que `compactar` é o passo
        # seguinte — não descobrir depois que o disco não mudou.
        "nota": ("os documentos não são mais entregues; os vetores seguem no "
                 "índice até `compactar` reconstruir o grupo"),
    }


def escopo_por_grupo() -> dict:
    """Quem recebe cada grupo, para a tela de gestão.

    UMA PESSOA PODE ESTAR EM VÁRIOS DOCUMENTOS DE UM GRUPO E EM NENHUM DE
    OUTRO. A tela precisa das duas direções: os grupos com os seus destinatários,
    e os documentos com o seu. Aqui as duas vêm prontas, para o painel não
    derivar uma segunda definição de "quem tem acesso".

    `para` do grupo é a UNIÃO dos documentos dele — o que o painel mostra como
    sugestão ao adicionar alguém novo ("quem já recebe este grupo").
    """
    por_grupo: dict[str, dict] = {}
    for d in documentos().values():
        if d.estado == "removido":
            continue
        g = por_grupo.setdefault(d.grupo, {"documentos": 0, "para": set(),
                                           "vetorizados": 0})
        g["documentos"] += 1
        if d.vetorizado:
            g["vetorizados"] += 1
            g["para"].update(d.para)
    return {
        grupo: {"documentos": v["documentos"], "vetorizados": v["vetorizados"],
                "para": sorted(v["para"])}
        for grupo, v in sorted(por_grupo.items())
    }


def pode_receber(grupo: str, email: str) -> bool:
    """Esta conta recebe a memória deste grupo?

    A REGRA É A LISTA `para`, AINDA. Não há cadastro de grupo no sistema — há
    410 contas e dois papéis —, então a relação nasce no ato do upload e é a
    única fonte de escopo. Quando existir cadastro, ele lê este diário; não o
    substitui.

    Um documento sem `para` não é público: ele não chegou a ninguém. A assimetria
    é deliberada — o erro de negar é recuperável (o admin reenvia), o de
    entregar não é.
    """
    alvo = (email or "").strip().lower()
    if not alvo:
        return False
    canonico = normalizar_grupo(grupo)
    for d in documentos(canonico).values():
        if not d.vetorizado:
            continue   # ainda não está na memória: não há o que receber
        if alvo in d.para:
            return True
    return False


if __name__ == "__main__":                                       # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(prog="registro", description="memória permanente")
    ap.add_argument("acao", choices=["progresso", "grupos", "documentos"])
    ap.add_argument("--grupo", default="")
    args = ap.parse_args()

    if args.acao == "progresso":
        print(json.dumps(progresso(args.grupo or None), ensure_ascii=False, indent=2))
    elif args.acao == "grupos":
        print(json.dumps(grupos(), ensure_ascii=False, indent=2))
    else:
        print(json.dumps({k: v.__dict__ for k, v in documentos(args.grupo or None).items()},
                         ensure_ascii=False, indent=2))
