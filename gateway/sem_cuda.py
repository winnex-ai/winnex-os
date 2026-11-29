"""sem_cuda.py — a stack não usa CUDA. Este módulo faz a regra valer.

═══════════════════════════════════════════════════════════════════════════
POR QUE UM GUARDA, E NÃO UMA REGRA ESCRITA NO TREE
═══════════════════════════════════════════════════════════════════════════

O TREE §56 declara: "a stack não usa CUDA em lugar nenhum". Até 2026-11-27
isso era uma frase num documento — e o §68 mostrou o que uma frase vale:

  · `men-nano/memory.py` pedia `Embedder(device="cuda")` explicitamente;
  · `treino/` usava `torch.cuda.*`;
  · o `winnex_claude_men` — pacote EXTERNO importado por esta árvore —
    tem `import torch` no `embedder.py`, e o caminho torch dele é
    selecionado quando `WNNEX_MEN_EMBED_URL` não está definida;
  · cinco comentários no `madhava` descreviam um backend CUDA inexistente.

Uma regra que depende de alguém lembrar dela é uma regra que já foi violada.
O §36.8 desta árvore diz: **"uma afirmação sem gate não é uma afirmação"**.

═══════════════════════════════════════════════════════════════════════════
COMO ESTE GUARDA FUNCIONA
═══════════════════════════════════════════════════════════════════════════

Ele é importado ANTES de qualquer outro módulo da árvore — a primeira linha
do serviço. Instala um `MetaPathFinder` que RECUSA `torch` e os pacotes que
o arrastam, com um erro que diz o que fazer.

Isso não é "desabilitar uma feature". É tornar impossível que a política seja
contrariada por um `import` que alguém esqueceu, num arquivo que ninguém
revisou. A falha é na largada, com o nome do módulo e o motivo — não num
turno do visitante, três meses depois, com sintoma de lentidão.

═══════════════════════════════════════════════════════════════════════════
O QUE ELE NÃO PROÍBE, E POR QUE A DISTINÇÃO IMPORTA
═══════════════════════════════════════════════════════════════════════════

`libcuda.so` aparece em `/proc/<pid>/maps` do `sg-core`, e NÃO é uso de CUDA
pelo código: vem do ICD do driver. A cadeia é

    libOpenCL.so  →  libnvidia-opencl.so (o ICD)  →  libcuda.so (o driver)

`ldd sg-core` tem zero referências a cuda. O guarda é sobre o RUNTIME PYTHON
e sobre o código da árvore; o driver por baixo do OpenCL é infraestrutura da
placa, e proibir OpenCL por causa dele seria proibir a aceleração que a
política escolheu.

`nvidia-smi` também é permitido: lê o driver para diagnóstico de hardware, do
mesmo jeito que `lspci`. Ler a placa não é usá-la para computar.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys

#: Os módulos que carregam CUDA. `torch` é o principal; os outros são a pilha
#: que só existe para servi-lo, e todos aparecem em `pip show torch` como
#: dependentes. Listar os que a árvore JÁ violou é o que dá nome ao erro.
PROIBIDOS = {
    "torch": "o runtime de inferência que o TREE §56 removeu",
    "torchvision": "extensão de torch",
    "torchaudio": "extensão de torch",
    "triton": "compilador de kernels de torch",
    "pytorch_triton": "compilador de kernels de torch",
    "sglang": "o serviço de inferência em Python/CUDA removido no §11",
    "flashinfer": "kernels CUDA de atenção",
    "vllm": "servidor de inferência CUDA",
    "bitsandbytes": "quantização CUDA",
    "deepspeed": "treino distribuído CUDA",
}


class CudaProibido(ImportError):
    """O erro que o operador lê. Nomeia o módulo e o que fazer."""


class _RecusadorDeCuda(importlib.abc.MetaPathFinder):
    """Recusa o import ANTES de o módulo ser localizado.

    A ordem importa: um `MetaPathFinder` roda antes dos `PathFinder` que leem
    o `site-packages`. Recusar aqui significa que o torch nunca é lido do
    disco, então nem o custo de 1,1 s do import acontece.
    """

    def find_spec(self, nome_completo, caminho, alvo=None):  # noqa: ANN001
        raiz = nome_completo.split(".")[0]
        if raiz not in PROIBIDOS:
            return None
        motivo = PROIBIDOS[raiz]
        raise CudaProibido(
            f"'{nome_completo}' nao pode ser importado: {motivo}.\n"
            f"\n"
            f"A stack nao usa CUDA em hipotese nenhuma (TREE §56). O caminho\n"
            f"correto e' o sg-core em /v1/embeddings (WINNEX_EMBED_URL),\n"
            f"que serve o MESMO Qwen3-Embedding em C++.\n"
            f"\n"
            f"Se este erro apareceu, algum codigo pediu o caminho torch — e o\n"
            f"caminho torch e' o que produzia 6,5 min por livro em vez de 12 s\n"
            f"no benchmark do §57, e 17,3 s de custo fixo por processo.\n"
            f"\n"
            f"Para desligar este guarda (NAO faca isso em producao):\n"
            f"  WINNEX_PERMITIR_CUDA=1")


def instalar() -> None:
    """Instala o guarda. Idempotente — chamar duas vezes não empilha finders."""
    if not sys.meta_path:
        sys.meta_path.append(_RecusadorDeCuda())
        return
    if not any(isinstance(f, _RecusadorDeCuda) for f in sys.meta_path):
        # NA FRENTE: o `PathFinder` que acharia o torch no site-packages vem
        # depois, e um finder que roda depois não impede a leitura do disco.
        sys.meta_path.insert(0, _RecusadorDeCuda())


def verificar() -> list[str]:
    """Confere que o guarda está ativo e que nada proibido já foi carregado.

    Devolve a lista de violações. Lista vazia é o estado correto.

    Uso: o `checklist.py` chama isto, e uma violação aparece como FALHA em vez
    de passar em silêncio.
    """
    violacoes: list[str] = []
    if not any(isinstance(f, _RecusadorDeCuda) for f in sys.meta_path):
        violacoes.append("o guarda de CUDA nao esta instalado neste processo")
    for nome in PROIBIDOS:
        if nome in sys.modules:
            violacoes.append(
                f"'{nome}' ja foi importado neste processo — a politica do "
                f"§56 foi contrariada antes do guarda entrar")
    return violacoes


# Instalar no import: quem importa este módulo já quer a regra valendo.
if not __import__("os").environ.get("WINNEX_PERMITIR_CUDA"):
    instalar()
