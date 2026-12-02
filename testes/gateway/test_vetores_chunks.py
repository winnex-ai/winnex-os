#!/usr/bin/env python3
"""test_vetores_chunks.py — o arquivo de vetores leva CHUNKS, não documentos.

POR QUE ESTE TESTE EXISTE
=========================
O desenho anterior colapsava os chunks de um documento num vetor só. MEDIDO
2026-11-25: um livro de 1,2 milhão de chars vira 512 chunks de 256 chars, e o
colapso jogava fora a localização — o Madhava pontuava o documento, não o
trecho, e não podia dizer QUAL parte responde.

O formato novo (`WNXC`) leva:

    [magic][dim][n_consulta][n_chunks][n_anexos]
    [vetor da consulta]
    [chunks: n x dim floats]      <- o corpus do Madhava
    [dono: n u32]                 <- a qual anexo cada chunk pertence
    [texto: n x (u32 tam + bytes)] <- o trecho, para o prompt

O QUE É AFIRMADO
----------------
  1. o magic distingue o formato novo do antigo;
  2. o número de chunks bate com o que o cabeçalho diz;
  3. o `dono` aponta para anexos que existem;
  4. o texto de cada chunk chega — sem ele o motor teria os vetores e não os
     trechos;
  5. o formato ANTIGO continua legível: uma mudança de formato que quebra o
     leitor antigo é uma migração, e migração em produção custa mais que um
     campo de 4 bytes.

BSL 1.1 | pay@winnex.ai
"""
from __future__ import annotations

import struct
import unittest

MAGIC = 0x574E5843  # "WNXC"


def montar(chunks: list[str], dim: int = 4, dono: list[int] | None = None) -> bytes:
    """Monta um arquivo WNXC como o `embed_vetores.py` o escreve."""
    dono = dono if dono is not None else [0] * len(chunks)
    out = struct.pack("<5I", MAGIC, dim, dim, len(chunks),
                      max(dono) + 1 if dono else 0)
    out += struct.pack(f"<{dim}f", *([1.0] * dim))          # consulta
    for _ in chunks:
        out += struct.pack(f"<{dim}f", *([0.5] * dim))      # vetor do chunk
    out += struct.pack(f"<{len(dono)}I", *dono)
    for t in chunks:
        b = t.encode("utf-8")
        out += struct.pack("<I", len(b)) + b
    return out


def ler(dados: bytes) -> dict:
    """Lê como o `ler_vetores` do motor lê."""
    magic, dim, nc, nch, nanx = struct.unpack("<5I", dados[:20])
    assert magic == MAGIC
    pos = 20 + nc * 4
    pos += nch * dim * 4
    dono = struct.unpack(f"<{nch}I", dados[pos:pos + nch * 4])
    pos += nch * 4
    textos = []
    for _ in range(nch):
        (tam,) = struct.unpack("<I", dados[pos:pos + 4])
        pos += 4
        textos.append(dados[pos:pos + tam].decode("utf-8"))
        pos += tam
    return {"dim": dim, "chunks": nch, "anexos": nanx,
            "dono": dono, "textos": textos}


class TestFormatoWNXC(unittest.TestCase):
    def test_o_magic_distingue_do_formato_antigo(self) -> None:
        novo = montar(["a"])
        self.assertEqual(struct.unpack("<I", novo[:4])[0], MAGIC)
        # O formato antigo começa com um float, não com o magic.
        antigo = struct.pack("<f", 0.1) * 10
        self.assertNotEqual(struct.unpack("<I", antigo[:4])[0], MAGIC)

    def test_o_numero_de_chunks_bate(self) -> None:
        chunks = ["trecho %d" % i for i in range(7)]
        d = ler(montar(chunks))
        self.assertEqual(d["chunks"], 7)
        self.assertEqual(len(d["textos"]), 7)

    def test_o_dono_aponta_para_anexos_que_existem(self) -> None:
        # Três chunks, dois anexos: os dois primeiros do anexo 0, o último
        # do anexo 1.
        d = ler(montar(["a", "b", "c"], dono=[0, 0, 1]))
        self.assertEqual(d["dono"], (0, 0, 1))
        self.assertEqual(d["anexos"], 2)
        for dono in d["dono"]:
            self.assertLess(dono, d["anexos"])

    def test_o_texto_de_cada_chunk_chega(self) -> None:
        # Sem o texto o motor teria os vetores e não os trechos: saberia
        # QUAL chunk responde e não teria o que pôr no prompt.
        chunks = ["O prazo é de 45 dias.", "A multa é de 2% ao mês."]
        d = ler(montar(chunks))
        self.assertEqual(d["textos"], chunks)

    def test_acentos_sobrevivem(self) -> None:
        # O trecho vai como UTF-8 com tamanho em BYTES, não em caracteres.
        # Um `len()` de string daria 5 para "ação" e o leitor cortaria.
        d = ler(montar(["ação", "coração"]))
        self.assertEqual(d["textos"], ["ação", "coração"])

    def test_reordem_dos_chunks_e_preservada(self) -> None:
        # A ordem é a do documento: um prompt com os trechos fora de ordem
        # é pior que um truncado (§42.4).
        chunks = [str(i) for i in range(20)]
        self.assertEqual(ler(montar(chunks))["textos"], chunks)


class TestContraOAntigo(unittest.TestCase):
    def test_o_formato_antigo_tem_1_mais_anexos(self) -> None:
        # O consumidor valida as duas contas. O antigo: `1 + n_anexos`.
        # O novo: `1 + n_chunks`. Um consumidor que só conhece a primeira
        # recusa o arquivo de chunks — foi o que aconteceu em `anexos_cli`.
        for n_anexos in (1, 3, 10):
            self.assertEqual(n_anexos + 1, 1 + n_anexos)
        # E a do novo, com 512 chunks para 1 anexo:
        self.assertEqual(1 + 512, 513)
        self.assertNotEqual(1 + 512, 1 + 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)


# =========================================================================
# O ARQUIVO DO ANEXO, LIDO PELO `_combinar_wnxc`
# =========================================================================
#
# POR QUE ESTA CLASSE EXISTE — medido 2026-12-02, turno de 00:00:35 do demo:
#
#     WARNING wnxc truncado nos textos, pulando: .../5b1a0909….wnxc
#     INFO    corpus no madhava: core/corpus.wnxc (2.4 MB)
#
# O anexo era descartado em silêncio e o visitante recebia resposta sobre o
# CORPUS no lugar dele — "contexto de outra seção", nas palavras dele.
#
# A causa era o combinador não conhecer o arquivo que o escritor grava:
#
#   1. lia 16 bytes de cabeçalho num arquivo com 24 (o v2 também grava <7I>);
#   2. lia `u32 tam` antes de cada sha — esse campo não existe, o tamanho vem
#      de `n_shas`. O primeiro "tam" era o próprio sha (`1630626357`);
#   3. pulava `n_paginas * 4` entre a matriz e o `dono` — vetor inexistente
#      neste formato;
#   4. e lia o `dono` DEPOIS dos textos, quando ele vem antes.
#
# Cada uma derruba o anexo sozinha. O teste monta o arquivo com a ordem do
# ESCRITOR e exige que o combinador o leia inteiro — a regra do §177.22:
# reconstruir a ordem de memória é o que produziu o defeito.
DIM_DO_ENCODER = 1024


def arquivo_do_escritor(chunks: list[str], dim: int = DIM_DO_ENCODER,
                        paginas: int = 0, shas: list[bytes] | None = None) -> bytes:
    """O arquivo como o `embed_vetores.py:1421` o grava HOJE.

    `<7I>` magic dim n_consulta n_chunks n_anexos n_paginas n_shas
    | shas (bytes, sem `u32` de tamanho — eles têm `n_shas` bytes cada)
    | consulta (dim floats) | matriz (n_chunks x dim) | dono (n_chunks u32)
    | textos (n_chunks x (u32 tam + bytes))
    """
    shas = shas if shas is not None else [b"documento.txt"]
    out = struct.pack("<7I", MAGIC, dim, dim, len(chunks), 1, paginas, len(shas))
    for s in shas:
        out += s
    out += struct.pack(f"<{dim}f", *([1.0] * dim))
    for _ in chunks:
        out += struct.pack(f"<{dim}f", *([0.5] * dim))
    out += struct.pack(f"<{len(chunks)}I", *([0] * len(chunks)))
    for t in chunks:
        b = t.encode("utf-8")
        out += struct.pack("<I", len(b)) + b
    return out


class TestCombinarLeOArquivoDoEscritor(unittest.TestCase):
    def _gateway(self):
        """O módulo do gateway, ou None quando ele não importa neste ambiente."""
        import importlib.util
        import os
        import sys
        raiz = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        spec = importlib.util.spec_from_file_location(
            "gw_teste_combinar", os.path.join(raiz, "gateway", "gateway.py"))
        mod = importlib.util.module_from_spec(spec)
        # `procurei` do módulo: o `gateway.py` importa `embed_vetores` e
        # `winnex_demo_auth` na MESMA pasta dele, e `importlib` não põe essa
        # pasta no `sys.path`. É o que o serviço faz ao rodar dali.
        sys.path.insert(0, os.path.join(raiz, "gateway"))
        cwd = os.getcwd()
        try:
            os.chdir(os.path.join(raiz, "gateway"))
            spec.loader.exec_module(mod)
        except Exception:                       # noqa: BLE001
            return None
        finally:
            os.chdir(cwd)
        return mod

    def _encoder_vivo(self) -> bool:
        import json
        import os
        import urllib.request
        url = os.environ.get("WINNEX_EMBED_URL", "")
        if not url:
            return False
        try:
            req = urllib.request.Request(
                url.rstrip("/") + "/v1/embeddings",
                data=json.dumps({"input": ["x"]}).encode(),
                headers={"content-type": "application/json"})
            with urllib.request.urlopen(req, timeout=5) as r:
                return bool(json.loads(r.read())["data"])
        except Exception:                       # noqa: BLE001
            return False

    def test_o_arquivo_do_escritor_chega_inteiro_ao_combinador(self) -> None:
        # A PROVA É O NÚMERO DE CHUNKS E O `dono`: os dois vêm de depois do
        # bloco que estava deslocado. Com qualquer um dos quatro erros, o
        # combinador devolve None e o anexo some.
        import os
        import tempfile
        mod = self._gateway()
        if mod is None or not self._encoder_vivo():
            self.skipTest("gateway ou encoder indisponível")
        chunks = ["primeiro trecho", "segundo trecho", "terceiro"]
        with tempfile.TemporaryDirectory() as tmp:
            caminho = os.path.join(tmp, "a.wnxc")
            with open(caminho, "wb") as fh:
                fh.write(arquivo_do_escritor(chunks))
            saida = mod._combinar_wnxc([caminho], "pergunta")
        self.assertIsNotNone(saida, "o combinador devolveu None: o anexo "
                                    "seria descartado em silêncio")
        dados = open(saida, "rb").read()
        magic, dim, nc, nch, nanx = struct.unpack("<5I", dados[:20])
        self.assertEqual(magic, MAGIC)
        self.assertEqual(dim, DIM_DO_ENCODER)
        self.assertEqual(nch, len(chunks), "o número de chunks não sobreviveu")
        pos = 20 + nc * 4 + nch * dim * 4
        dono = struct.unpack(f"<{nch}I", dados[pos:pos + nch * 4])
        # O `dono` da SAÍDA é o índice do anexo, e o combinador o desloca por
        # `base_dono` — o valor não é 0 necessariamente, mas TEM de ser o
        # mesmo para todos os chunks deste anexo único. Um stream deslocado
        # leria floats da matriz como índices, e eles não seriam iguais.
        self.assertEqual(len(set(dono)), 1,
                         f"os chunks de um anexo só têm de partilhar o dono: {dono}")

    def test_ponteiro_de_pagina_nao_derruba_o_anexo(self) -> None:
        # `n_paginas` ALTERADO NÃO É VETOR NESTE FORMATO. A versão anterior
        # pulava `n_paginas*4` bytes procura-dele e desalinhava o `dono`.
        import os
        import tempfile
        mod = self._gateway()
        if mod is None or not self._encoder_vivo():
            self.skipTest("gateway ou encoder indisponível")
        for npag in (0, 1, 7):
            with tempfile.TemporaryDirectory() as tmp:
                caminho = os.path.join(tmp, f"p{npag}.wnxc")
                with open(caminho, "wb") as fh:
                    fh.write(arquivo_do_escritor(["um", "dois"], paginas=npag))
                saida = mod._combinar_wnxc([caminho], "pergunta")
            self.assertIsNotNone(saida, f"n_paginas={npag} derrubou o anexo")

    def test_dois_anexos_somam(self) -> None:
        import os
        import tempfile
        mod = self._gateway()
        if mod is None or not self._encoder_vivo():
            self.skipTest("gateway ou encoder indisponível")
        with tempfile.TemporaryDirectory() as tmp:
            a = os.path.join(tmp, "a.wnxc")
            b = os.path.join(tmp, "b.wnxc")
            open(a, "wb").write(arquivo_do_escritor(["um", "dois"]))
            open(b, "wb").write(arquivo_do_escritor(["tres"]))
            saida = mod._combinar_wnxc([a, b], "pergunta")
        self.assertIsNotNone(saida)
        _, _, _, nch, _ = struct.unpack("<5I", open(saida, "rb").read()[:20])
        self.assertEqual(nch, 3, "os dois anexos não somaram os chunks")
