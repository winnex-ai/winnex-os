"""embedder_nativo.py — o encoder da árvore, sem torch.

═══════════════════════════════════════════════════════════════════════════
O QUE ELE SUBSTITUI
═══════════════════════════════════════════════════════════════════════════

`winnex_claude_men.embedder.Embedder` tem dois caminhos:

  1. nativo — `WNNEX_MEN_EMBED_URL` definida: HTTP ao `sg-core`, em C++.
  2. torch  — a URL ausente: `from sentence_transformers import …`, e
     `resolve_device()` escolhe `cuda` sempre que há VRAM livre.

O caminho 2 é o que o TREE §70 proíbe. Ele existe porque o pacote é usado por
consumidores FORA desta árvore (o MCP do operador, o daemon). Dentro do
Winnex AI OS, o caminho 2 nunca deve ser alcançado — e até hoje isso era
garantido por `os.environ.setdefault` no `memory.py`, que é uma barreira de
ambiente: muda o ambiente, ela some.

**Este módulo é o substituto**: a mesma interface do `Embedder`, implementada
sobre o que a stack JÁ TEM, sem `torch` em nenhuma linha.

═══════════════════════════════════════════════════════════════════════════
O QUE A STACK JÁ TINHA, E NINGUÉM USAVA NESTE LUGAR
═══════════════════════════════════════════════════════════════════════════

O `sg-core` da árvore (porta 30001, rota `/v1/embeddings`) serve
`/v1/embeddings` com o MESMO Qwen3-Embedding-0.6B que o `SentenceTransformer`
carregava. MEDIDO no `embed_vetores.py`: **cosseno 0,99987** contra a
referência torch — a mesma função, sem o runtime.

E o `sg-core` é C++ próprio, com forward sobre OpenCL
(`sg-core`). Não há CUDA em nenhum ponto da cadeia.

═══════════════════════════════════════════════════════════════════════════
A INTERFACE, E POR QUE ELA É ESTA
═══════════════════════════════════════════════════════════════════════════

O `Store` do `winnex_claude_men` chama o embedder assim:

    store.embedder = <objeto>
    store.build(docs)         → usa .encode(list[str]) -> np.ndarray
    store.search(texto)       → idem

Então o contrato é `encode`. O `Embedder` do pacote expõe mais (`dim`,
`device`, `model_id`, `needs_instruction`), e o `manifest.json` do índice
guarda alguns deles — quem lê o índice espera encontrá-los. Este módulo os
expõe todos, para que um índice gravado por ele seja indistinguível de um
gravado pelo original.

═══════════════════════════════════════════════════════════════════════════
SEM FALLBACK (TREE §55.5)
═══════════════════════════════════════════════════════════════════════════

Se o servidor não responde, isto **levanta**. Não há caminho alternativo para
CPU-torch nem para um modelo local: um fallback que carrega um segundo runtime
de inferência é a causa da lentidão escondida, não a solução dela.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

import numpy as np

#: O servidor do encoder da árvore. Era `:30002` (o `llama-server` do
#: `winnex-embed`); desde 2026-11-27 é o `sg-core`, que serve o MESMO
#: modelo pela rota `/v1/embeddings` (cosseno 0,99999988 medido, §84).
#:
#: O default acompanha o serviço que existe. Um default apontando para
#: um serviço desligado é a §6 desta árvore: oito dias de retry silencioso.
URL_PADRAO = "http://10.100.0.1:30001"

#: O modelo que o servidor serve. Vai no `manifest.json` do índice, e um
#: índice gravado por este módulo declara o mesmo nome que o original — sem
#: isso, dois índices construídos com a MESMA função teriam fingerprints
#: diferentes e o `Store` recusaria misturá-los.
MODELO_PADRAO = "Qwen3-Embedding-0.6B"

#: O prefixo de instrução do Qwen3-Embedding, no lado da CONSULTA apenas.
#: É o mesmo que o `embed_vetores.py` usa, e o mesmo que o `Embedder` do
#: pacote aplica quando `needs_instruction` é verdadeiro.
INSTRUCAO = ("Instruct: Given a query, retrieve passages that answer it.\n"
             "Query: ")

#: Teto de espera de uma requisição. O servidor é local e o lote é limitado
#: pelo `Store`; um valor alto só esconderia um servidor travado.
TETO_S = float(os.getenv("WINNEX_EMBED_SOCKET_TIMEOUT", "3000"))


class EncoderIndisponivel(RuntimeError):
    """O servidor do encoder não respondeu. Diz onde e o que fazer."""


def _pedir(textos: list[str], url: str) -> list[list[float]]:
    corpo = json.dumps({"input": textos, "model": "embedding"}).encode()
    pedido = urllib.request.Request(
        url.rstrip("/") + "/v1/embeddings", data=corpo,
        headers={"content-type": "application/json"})
    with urllib.request.urlopen(pedido, timeout=TETO_S) as resposta:
        dados = json.loads(resposta.read())
    return [item["embedding"] for item in dados["data"]]


class EmbedderNativo:
    """A interface do `Embedder`, sobre o `/v1/embeddings` do `sg-core`.

    Os atributos (`model_id`, `model`, `device`, `dim`, `needs_instruction`)
    existem porque o `manifest.json` do índice e o `Store` os leem. `device`
    é `"native"` — o mesmo valor que o caminho nativo do pacote usa, para que
    um índice gravado aqui case com um gravado lá.
    """

    #: O `Store` lê isto ao montar o manifesto.
    MAX_SEQ_LENGTH = 1024
    MAX_CHARS = 4000

    def __init__(self, model: str | None = None, device: str | None = None):
        # `device` é aceito e IGNORADO — de propósito.
        #
        # O chamador que passar `device="cuda"` recebe o mesmo encoder nativo,
        # porque não há dispositivo a escolher: quem embeda é o servidor, em
        # CPU, e não há CUDA nesta cadeia. Aceitar o parâmetro e ignorá-lo é
        # melhor que recusar: o `Store` do pacote o passa, e uma recusa
        # quebraria o chamador por um argumento que ele não precisa entender.
        # O que NÃO se faz é obedecer — obedecer seria carregar torch.
        self.device = "native"
        self.model_id = model or MODELO_PADRAO
        self.model = self.model_id
        self.needs_instruction = "Qwen3-Embedding" in self.model_id
        self._url = (os.getenv("WNNEX_MEN_EMBED_URL")
                     or os.getenv("WINNEX_EMBED_URL")
                     or URL_PADRAO).strip()

        # A SONDA. Ela não é decoração: é o que transforma "o servidor não
        # está no ar" num erro na LARGADA, com o endereço, em vez de um
        # `URLError` no meio de uma ingestão de 900 chunks.
        try:
            sonda = _pedir(["winnex embedding probe"], self._url)
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            raise EncoderIndisponivel(
                f"o encoder da arvore nao respondeu em {self._url}: "
                f"{type(exc).__name__}: {exc}\n"
                f"\n"
                f"Suba o servico: systemctl --user start winnex-sg-core\n"
                f"NAO ha caminho alternativo por torch: a stack nao usa "
                f"CUDA nem torch (TREE §56).") from exc
        if not sonda or not sonda[0]:
            raise EncoderIndisponivel(
                f"{self._url} respondeu sem vetor para a sonda")
        self.dim = len(sonda[0])

    def encode(self, textos, normalize_embeddings: bool = True,
               convert_to_numpy: bool = True, batch_size: int = 32,
               **_: object):
        """A mesma assinatura do `SentenceTransformer.encode`.

        `normalize_embeddings` é honrado de verdade: o `Store` verifica a
        norma dos vetores, e um encoder que devolvesse vetor não-normalizado
        faria o cosseno do índice divergir dos gravados antes.

        `batch_size` limita o lote enviado ao servidor — a mesma razão do
        `embed_vetores.py`: sem ele, um pedido de 900 chunks vira o que o
        servidor decidir, e a memória deixa de ser previsível.
        """
        if isinstance(textos, str):
            textos = [textos]
        lista = list(textos)
        if not lista:
            return np.zeros((0, self.dim), dtype=np.float32)

        partes: list[np.ndarray] = []
        lote = max(1, min(int(batch_size), 32))
        for inicio in range(0, len(lista), lote):
            pedaco = lista[inicio:inicio + lote]
            vetores = np.asarray(_pedir(pedaco, self._url), dtype=np.float32)
            if normalize_embeddings:
                normas = np.linalg.norm(vetores, axis=1, keepdims=True)
                vetores = vetores / np.where(normas > 0, normas, 1.0)
            partes.append(vetores)
        matriz = np.vstack(partes)
        return matriz if convert_to_numpy else matriz.tolist()

    def encode_documents(self, textos, **kwargs: object):
        """O `Store` usa ESTE nome ao construir o índice (`store.py:165`).

        ── POR QUE MÉTODO SEPARADO, E NÃO ALIAS DE `encode` ────────────
        O pacote tem os dois porque o Qwen3-Embedding aplica o prefixo de
        instrução só na CONSULTA: o documento não o leva. Um `alias` faria os
        documentos entrarem com o prefixo da consulta, e o cosseno entre os
        dois lados do índice mudaria sem nenhum erro aparecer — os vetores
        continuariam unit-norm e a busca continuaria devolvendo algo.

        MEDIDO em 2026-11-27: `Store.build` chama `encode_documents`, e o
        `Embedder` do pacote o expõe. Sem ele aqui, o `build_store` levantava
        `AttributeError` — e a ingestão inteira falhava no primeiro lote.
        """
        return self.encode(textos, **kwargs)

    # O `Store` chama `get_sentence_embedding_dimension()` em algumas versões.
    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def __repr__(self) -> str:
        return (f"EmbedderNativo(model={self.model_id!r}, "
                f"dim={self.dim}, url={self._url!r})")


#: O mesmo formato de erro que o pacote levanta, para que um chamador que já
#: trata `RuntimeError` continue funcionando sem saber que trocou.
Embedder = EmbedderNativo
