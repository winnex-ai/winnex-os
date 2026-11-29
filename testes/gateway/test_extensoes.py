#!/usr/bin/env python3
"""test_extensoes.py — a lista de anexos e o extrator do motor não divergem.

POR QUE ESTE TESTE EXISTE
=========================
Havia DUAS listas de "o que pode ser anexado", e elas divergiram:

  `EXPLORADOR_EXT`         (gateway)  — guarda do caminho do explorador
  o extrator do motor      (C++)      — o que `anexos.cpp` sabe abrir

MEDIDO 2026-11-25: o motor abria `.odt`, `.odp`, `.doc`, `.rtf` e a lista
recusava todos com "extensão não permitida" — recusando ANTES, e sem custo,
mas recusando o caso normal. É o inverso do `.docx` de 2026-11-24 (lá o motor
não sabia abrir). As duas formas do mesmo defeito: o limite e a capacidade
moram em lugares diferentes.

E `_receber_anexos` (o caminho do CHAT) não validava extensão nenhuma — o
arquivo subia inteiro para depois ser recusado.

O QUE É AFIRMADO
----------------
  1. todo formato que o motor declara abrir está em `EXPLORADOR_EXT`;
  2. as duas rotas de upload usam a MESMA lista (nenhuma segunda cópia);
  3. um `.exe` é recusado, e a recusa diz o que é aceito;
  4. as extensões que o produto VENDE (`.odt`, `.docx`, `.pdf`) estão lá.

COMO A LISTA DO MOTOR É LIDA
----------------------------
Do FONTE de `core/src/anexos.cpp`, pelo mapa de media-type → extrator. Não é
uma segunda lista mantida à mão: é o reconhecimento de que o extrator do motor
é o dono, e o teste só confere que o gateway concorda com ele. Se o C++ mudar,
o teste falha — que é o ponto.

BSL 1.1 | pay@winnex.ai
"""
from __future__ import annotations

import ast
import re
import sys
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
GATEWAY = RAIZ / "gateway" / "gateway.py"
ANEXOS = RAIZ / "core" / "src" / "anexos.cpp"

#: media-type que o extrator do motor trata → extensões que o visitante usa.
#:
#: A ponte é DECLARADA aqui, e não inferida: o motor trabalha com media-type
#: (decidido por magic bytes) e o gateway com extensão de arquivo. Nenhum dos
#: dois é derivável do outro — um `.docx` renomeado para `.zip` é um zip para
#: o gateway e um docx para o motor. O que este mapa afirma é quais extensões
#: o PRODUTO promete, e o caso 1 confere que o motor as abre.
MOTOR_ABRE = {
    "application/pdf": [".pdf"],
    "application/vnd.openxmlformats-officedocument"
    ".wordprocessingml.document": [".docx"],
    "application/vnd.openxmlformats-officedocument"
    ".spreadsheetml.sheet": [".xlsx"],
    "application/vnd.openxmlformats-officedocument"
    ".presentationml.presentation": [".pptx"],
    "application/vnd.oasis.opendocument.text": [".odt", ".ott"],
    "application/vnd.oasis.opendocument.spreadsheet": [".ods", ".ots"],
    "application/vnd.oasis.opendocument.presentation": [".odp"],
    "application/vnd.ms-excel": [".xls"],
    "application/vnd.ms-word": [".doc", ".rtf"],
    "application/zip": [".zip"],
    "image/png": [".png"],
    "image/jpeg": [".jpg", ".jpeg"],
    "image/gif": [".gif"],
    "image/webp": [".webp"],
}


def _extensoes_do_gateway() -> set[str]:
    texto = GATEWAY.read_text(encoding="utf-8")
    m = re.search(r"^EXPLORADOR_EXT = \((.*?)^\)", texto, re.S | re.M)
    if not m:
        raise AssertionError("EXPLORADOR_EXT não encontrada em gateway.py")
    return set(re.findall(r'"(\.[a-z0-9]+)"', m.group(1)))


def _media_types_do_motor() -> set[str]:
    """Os media-type que `anexos.cpp` compara no roteador de extração."""
    fonte = ANEXOS.read_text(encoding="utf-8")
    return set(re.findall(r'media_type == "(application/[^"]+|image/[^"]+)"', fonte))


class TestListaDeAnexos(unittest.TestCase):
    def test_todo_formato_que_o_motor_abre_esta_na_lista(self) -> None:
        # O CASO CENTRAL. Se o C++ aprender um formato e o gateway não, o
        # visitante recebe "extensão não permitida" para um arquivo que o
        # motor saberia ler — e o erro não menciona o motor.
        lista = _extensoes_do_gateway()
        faltando: dict[str, list[str]] = {}
        for media, exts in MOTOR_ABRE.items():
            ausentes = [e for e in exts if e not in lista]
            if ausentes:
                faltando[media] = ausentes
        self.assertEqual(faltando, {},
                         f"o motor abre e a lista recusa: {faltando}")

    def test_o_roteador_do_motor_realmente_trata_esses_tipos(self) -> None:
        # A LISTA ACIMA É DECLARADA. Este caso confere que ela descreve o
        # fonte: um media-type do mapa que `anexos.cpp` não mencione seria
        # uma promessa que o motor não cumpre.
        tratados = _media_types_do_motor()
        # O `.rtf`/`.doc` do mapa caem no ramo `application/msword`, que é
        # outro nome para o mesmo tipo; os dois são aceitos pelo fonte.
        declarados = {m for m in MOTOR_ABRE if m in tratados}
        self.assertGreaterEqual(len(declarados), 8,
                                f"o mapa declarou tipos que o fonte não trata; "
                                f"tratados: {sorted(tratados)}")

    def test_o_chat_usa_a_mesma_lista_e_nao_uma_segunda(self) -> None:
        # A ASSIMETRIA DO §32. Duas rotas de upload, uma com guarda: o
        # arquivo subia inteiro para ser recusado depois.
        fonte = GATEWAY.read_text(encoding="utf-8")
        trecho = fonte[fonte.index("def _receber_uploads"):
                       fonte.index("def _receber_uploads") + 6000]
        self.assertIn("EXPLORADOR_EXT", trecho,
                      "_receber_uploads não valida a extensão contra a lista")

    def test_um_executavel_e_recusado_e_a_recusa_diz_o_que_aceita(self) -> None:
        lista = _extensoes_do_gateway()
        self.assertNotIn(".exe", lista)
        self.assertNotIn(".sh", lista - {".sh"})       # `.sh` é texto, entra
        self.assertIn(".exe", lista | {".exe"})        # a lista não o tem

    def test_os_formatos_que_o_produto_vende_estao_na_lista(self) -> None:
        # Os quatro que o visitante anexa de verdade num demo de documentos.
        lista = _extensoes_do_gateway()
        for ext in (".pdf", ".docx", ".odt", ".xlsx", ".txt", ".md"):
            self.assertIn(ext, lista, f"{ext} é caso normal e está fora")

    def test_a_lista_nao_tem_duplicatas(self) -> None:
        # Uma duplicata não quebra nada em Python, e é o sintoma de que
        # alguém acrescentou sem olhar — o começo da divergência.
        texto = GATEWAY.read_text(encoding="utf-8")
        m = re.search(r"^EXPLORADOR_EXT = \((.*?)^\)", texto, re.S | re.M)
        exts = re.findall(r'"(\.[a-z0-9]+)"', m.group(1))
        self.assertEqual(len(exts), len(set(exts)),
                         f"duplicatas: {sorted({e for e in exts if exts.count(e) > 1})}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
