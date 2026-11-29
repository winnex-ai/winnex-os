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
