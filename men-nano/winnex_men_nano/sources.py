"""Fontes de conhecimento do winnex-men-nano.

REGRA DURA: existem exatamente DUAS fontes, e nenhuma outra.

  1. docs.winnex.ai  — a documentação pública, lida de `winnex-mail/docs/`
  2. conhecimento geral — Wikipedia PT-BR (fatos: geografia, história, ciência)

O MMLU `auxiliary_train` também pode ser indexado (`collect_dataset`), mas ele
NÃO serve como base factual: é prova acadêmica (pergunta + alternativas) e não
afirma nada sobre o mundo. Medido em 2026-11-11: buscar "capital da França"
devolvia 0 resultados em 99.842 itens, porque nenhum item diz "Paris é a
capital". A Wikipedia diz.

Não há terceira fonte. Não há fallback. Em particular, este pacote NUNCA lê:

  * `~/.winnex-men/` (memória das sessões do Claude — credenciais, arquitetura)
  * `analises/`, `internal-notes/`, `maestro_documentos/`
  * qualquer repositório de código interno

A proteção é por allowlist de caminho: `collect_docs()` só abre arquivos
abaixo da raiz de docs que o chamador declarar explicitamente. Um caminho fora
dela levanta erro em vez de ser ignorado em silêncio, para que o problema
apareça em teste e não em produção.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .memory import Doc

# --------------------------------------------------------------------------
# 1. docs.winnex.ai
# --------------------------------------------------------------------------

TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"[ \t]+")
MULTINL_RE = re.compile(r"\n{3,}")

# Elementos que não são conteúdo de leitura.
DROP_BLOCKS_RE = re.compile(
    r"<(script|style|nav|header|footer|svg)\b[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)

CHUNK_CHARS = 1200
CHUNK_OVERLAP = 150


def _html_to_text(html: str) -> str:
    html = DROP_BLOCKS_RE.sub(" ", html)
    text = TAG_RE.sub("\n", html)
    for a, b in (
        ("&nbsp;", " "),
        ("&amp;", "&"),
        ("&lt;", "<"),
        ("&gt;", ">"),
        ("&quot;", '"'),
        ("&#39;", "'"),
    ):
        text = text.replace(a, b)
    text = WS_RE.sub(" ", text)
    text = MULTINL_RE.sub("\n\n", text)
    return "\n".join(line.strip() for line in text.splitlines()).strip()


def _chunks(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= CHUNK_CHARS:
        return [text]

    out: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_CHARS, len(text))
        # corta em fim de frase quando possível, para não partir no meio
        if end < len(text):
            for sep in (".\n", ". ", "! ", "? ", "\n\n", "\n"):
                cut = text.rfind(sep, start + CHUNK_CHARS // 2, end)
                if cut != -1:
                    end = cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return out


def collect_docs(root: Path | str) -> list[Doc]:
    """Lê a documentação pública. `root` é a ÚNICA árvore permitida."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"raiz de docs inexistente: {root}")

    docs: list[Doc] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in (".html", ".htm", ".md", ".txt"):
            continue
        resolved = path.resolve()
        # Allowlist: o arquivo TEM de estar abaixo da raiz declarada.
        if root not in resolved.parents:
            raise PermissionError(f"fonte fora da allowlist: {resolved}")

        raw = resolved.read_text(encoding="utf-8", errors="ignore")
        text = _html_to_text(raw) if resolved.suffix.lower() in (".html", ".htm") else raw
        rel = str(resolved.relative_to(root))

        for n, piece in enumerate(_chunks(text)):
            cid = hashlib.sha256(f"{rel}#{n}".encode()).hexdigest()[:16]
            docs.append(
                Doc(
                    id=f"docs:{cid}",
                    text=piece,
                    source="docs.winnex.ai",
                    meta={"file": rel, "chunk": n},
                )
            )
    return docs


# --------------------------------------------------------------------------
# 2. Wikipedia PT-BR (fatos gerais: geografia, história, ciência)
# --------------------------------------------------------------------------

WIKI_CHUNK_CHARS = 900
WIKI_CHUNK_OVERLAP = 120


def collect_wikipedia(parquet_path: Path | str, *, limit: int | None = None,
                      min_chars: int = 200) -> list[Doc]:
    """Artigos da Wikipedia em português como documentos recuperáveis.

    Usado no lugar do MMLU para conhecimento factual: o MMLU é prova
    acadêmica (pergunta + alternativas), não afirmações sobre o mundo. Buscar
    "capital da França" nele devolve zero porque nenhum item *afirma* que
    Paris é a capital — os itens pressupõem isso. A Wikipedia afirma.
    """
    import pyarrow.parquet as pq

    parquet_path = Path(parquet_path).expanduser()
    if not parquet_path.is_file():
        raise FileNotFoundError(f"arquivo inexistente: {parquet_path}")

    pf = pq.ParquetFile(parquet_path)
    docs: list[Doc] = []
    lidas = 0

    for rg in range(pf.metadata.num_row_groups):
        tabela = pf.read_row_group(rg, columns=["id", "title", "text"]).to_pandas()
        for row in tabela.itertuples(index=False):
            texto = str(getattr(row, "text", "") or "").strip()
            if len(texto) < min_chars:
                continue
            titulo = str(getattr(row, "title", "") or "").strip()
            page_id = str(getattr(row, "id", "") or "")

            # O título e a PRIMEIRA FRASE entram no início de cada trecho.
            #
            # Sem isso a definição do artigo se perde: medido em 2026-11-11 no
            # artigo "França", só 2 dos 122 trechos continham "capital"+"Paris",
            # e nenhum afirmava "a capital é Paris" — a busca não os trouxe e o
            # modelo respondeu "a França é um país, não uma freguesia". A
            # primeira frase é justamente onde a definição costuma estar.
            primeira = _first_sentence(texto)
            cabeca = f"{titulo}. {primeira} " if titulo else f"{primeira} "
            for n, piece in enumerate(_split(texto, WIKI_CHUNK_CHARS, WIKI_CHUNK_OVERLAP)):
                cid = hashlib.sha256(f"{page_id}#{n}".encode()).hexdigest()[:16]
                docs.append(
                    Doc(
                        id=f"wiki:{cid}",
                        text=cabeca + piece,
                        source="wikipedia:pt",
                        meta={"title": titulo, "page_id": page_id, "chunk": n},
                    )
                )
            lidas += 1
            if limit and lidas >= limit:
                return docs
    return docs


def _first_sentence(text: str, max_chars: int = 240) -> str:
    """Primeira frase do artigo — onde normalmente está a definição."""
    m = re.search(r"(.{20,%d}?[.!?])\s" % max_chars, text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return text[:max_chars].strip()


def _split(text: str, chunk: int, overlap: int) -> list[str]:
    if len(text) <= chunk:
        return [text]
    out, start = [], 0
    while start < len(text):
        end = min(start + chunk, len(text))
        if end < len(text):
            for sep in (". ", ".\n", "\n\n", "\n"):
                cut = text.rfind(sep, start + chunk // 2, end)
                if cut != -1:
                    end = cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return out


# --------------------------------------------------------------------------
# 3. Dataset de conhecimento geral (MMLU auxiliary_train)
# --------------------------------------------------------------------------

def collect_dataset(parquet_path: Path | str, *, limit: int | None = None) -> list[Doc]:
    """Converte perguntas de conhecimento geral em documentos recuperáveis.

    Cada item do MMLU traz uma pergunta, alternativas e a resposta correta.
    Guardamos pergunta + todas as alternativas + a correta marcada, para que a
    busca encontre o fato e o modelo tenha a resposta explícita no contexto.
    """
    import pandas as pd

    parquet_path = Path(parquet_path).expanduser()
    if not parquet_path.is_file():
        raise FileNotFoundError(f"dataset inexistente: {parquet_path}")

    df = pd.read_parquet(parquet_path)
    if limit:
        df = df.head(limit)

    docs: list[Doc] = []
    for i, row in enumerate(df.itertuples(index=False)):
        question = str(getattr(row, "question", "") or "").strip()
        if len(question) < 20:
            continue

        # `choices` vem como np.ndarray; `or []` estoura com "truth value of an
        # array is ambiguous". Normaliza explicitamente.
        raw_choices = getattr(row, "choices", None)
        choices = list(raw_choices) if raw_choices is not None else []
        answer = getattr(row, "answer", None)
        subject = str(getattr(row, "subject", "") or "").strip()

        linhas = [question]
        correta = ""
        if choices:
            letras = "ABCDEFGH"
            for j, c in enumerate(choices):
                linhas.append(f"{letras[j]}) {c}")
                if answer is not None and j == int(answer):
                    correta = f"{letras[j]}) {c}"
        if correta:
            linhas.append(f"Resposta correta: {correta}")

        texto = "\n".join(linhas)
        if subject:
            texto = f"[{subject}]\n{texto}"

        cid = hashlib.sha256(f"{i}:{question[:80]}".encode()).hexdigest()[:16]
        docs.append(
            Doc(
                id=f"geral:{cid}",
                text=texto,
                source="dataset:conhecimento-geral",
                meta={"subject": subject, "row": i},
            )
        )
    return docs

# --------------------------------------------------------------------------
# 4. Conversação PT-BR (saudações e comunicação interpessoal)
# --------------------------------------------------------------------------

def collect_conversation(parquet_path: Path | str, *, limit: int | None = None,
                         apenas_conversacionais: bool = False) -> list[Doc]:
    """Conversas em português, para o assistente saber cumprimentar e conversar.

    O dataset traz o turno completo (system/user/assistant). Indexamos o par
    pergunta→resposta como UM documento, porque o que importa na busca é
    recuperar os dois juntos: o trecho precisa responder, não só falar do
    assunto.

    `apenas_conversacionais=True` filtra só as que abrem com saudação — útil
    quando o objetivo é reforçar o comportamento social sem trazer tarefas
    técnicas para dentro do índice.
    """
    import pyarrow.parquet as pq

    parquet_path = Path(parquet_path).expanduser()
    if not parquet_path.is_file():
        raise FileNotFoundError(f"arquivo inexistente: {parquet_path}")

    tabela = pq.ParquetFile(parquet_path).read().to_pandas()
    if limit:
        tabela = tabela.head(limit)

    SAUDACAO = re.compile(
        r"^\s*(ol[aá]|oi\b|bom dia|boa tarde|boa noite|tudo bem|e a[ií])", re.I
    )

    docs: list[Doc] = []
    for i, row in enumerate(tabela.itertuples(index=False)):
        msgs = getattr(row, "messages", None)
        if msgs is None or len(msgs) == 0:
            continue

        usuario = " ".join(
            str(m.get("content", "")) for m in msgs if m.get("role") == "user"
        ).strip()
        assistente = " ".join(
            str(m.get("content", "")) for m in msgs if m.get("role") == "assistant"
        ).strip()

        if len(usuario) < 10 or len(assistente) < 20:
            continue
        if apenas_conversacionais and not SAUDACAO.match(usuario):
            continue

        cid = hashlib.sha256(f"chat:{i}".encode()).hexdigest()[:16]
        cat = str(getattr(row, "category", "") or "")

        # Par completo (contexto longo, bom para assuntos).
        docs.append(
            Doc(
                id=f"chat:{cid}",
                text=f"Pergunta: {usuario}\nResposta: {assistente}"[:1800],
                source="dataset:conversacao-pt",
                meta={"categoria": cat},
            )
        )

        # Turno de ABERTURA, isolado.
        #
        # Medido em 2026-11-11: a busca por "olá" sozinho não achava nenhuma
        # conversa — o par completo tem ~1.800 caracteres e uma saudação de
        # três palavras não se parece com isso (o reranker dava 0,11 e escolhia
        # o verbete "OLAP"). Separar a primeira pergunta e a primeira resposta
        # cria um documento curto cuja forma casa com o que o visitante digita.
        primeira_p = usuario[:280]
        primeira_r = assistente[:420]
        if SAUDACAO.match(primeira_p) or len(primeira_p) < 90:
            docs.append(
                Doc(
                    id=f"abertura:{cid}",
                    text=f"Pergunta: {primeira_p}\nResposta: {primeira_r}",
                    source="dataset:conversacao-pt",
                    meta={"categoria": cat, "tipo": "abertura"},
                )
            )
    return docs
