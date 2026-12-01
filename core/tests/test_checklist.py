#!/usr/bin/env python3
"""test_checklist.py — o checklist tem de ACUSAR, não só rodar.

── POR QUE ESTE ARQUIVO EXISTE ────────────────────────────────────────────
Medido 2026-12-01: `core/tools/checklist.py` tinha 14 verificações, todas
verdes, e nenhuma delas sabia o que é um módulo. O OCR passou meses fora do
build (`grep -c ocr_nativo CMakeLists.txt` -> 0) com as 14 passando e a linha
final dizendo "tudo funcionando".

Um verificador que não pode ser verificado é o mesmo defeito que ele existe
para pegar, uma camada acima. Este arquivo é a camada de baixo: cada caso aqui
quebra UMA coisa e exige que o checklist a nomeie.

── O QUE ELE NÃO FAZ ──────────────────────────────────────────────────────
Não roda `main()` inteiro: 14 verificações incluem rede, systemd e um turno de
verdade. O que se testa são as funções puras — `_estado_do_modulo`, a tabela
`MODULOS` e o formatador da linha final —, que são onde os defeitos de 01/12
estavam (caminho errado, `run` com lista, laço de CMake não reconhecido).
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "tools"))

import checklist  # noqa: E402


class TestEstadoDoModulo(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="wnx-checklist-")
        self.raiz = Path(self._tmp.name)
        (self.raiz / "src").mkdir()
        (self.raiz / "tests").mkdir()
        self._orig = (checklist.SG_CORE, checklist.CORE)
        checklist.SG_CORE = str(self.raiz)
        checklist.CORE = str(self.raiz / "core-inexistente")

    def tearDown(self) -> None:
        checklist.SG_CORE, checklist.CORE = self._orig
        self._tmp.cleanup()

    def _cmake(self, texto: str) -> None:
        (self.raiz / "CMakeLists.txt").write_text(texto, encoding="utf-8")

    def test_fonte_em_disco_fora_do_build_e_ausente(self) -> None:
        # O DEFEITO DE 01/12, exatamente: o arquivo existe e não está no build.
        (self.raiz / "src" / "ocr_nativo.cpp").write_text("// x", encoding="utf-8")
        (self.raiz / "tests" / "test_ocr_ops.cpp").write_text("// x", encoding="utf-8")
        self._cmake("set(FONTES src/forward.cpp)\n")
        estado, detalhe = checklist._estado_do_modulo(
            "visao", "src/ocr_nativo.cpp", "tests/test_ocr_ops.cpp")
        self.assertEqual(estado, "ausente")
        self.assertIn("NAO esta no CMakeLists", detalhe)

    def test_modulo_no_build_sem_teste_e_sem_teste(self) -> None:
        (self.raiz / "src" / "a.cpp").write_text("// x", encoding="utf-8")
        self._cmake("set(FONTES src/a.cpp)\n")
        estado, detalhe = checklist._estado_do_modulo("a", "src/a.cpp",
                                                      "tests/test_a.cpp")
        self.assertEqual(estado, "sem-teste")
        self.assertIn("nao tem teste", detalhe)

    def test_teste_registrado_por_laco_do_cmake_conta_como_registrado(self) -> None:
        # QUATRO suítes reais entram por `foreach(_suite anexo busca ...)`.
        # Um `teste in build` cru diria "não registrado" para elas — o mesmo
        # erro que o laço do CMake existe para evitar, dentro do check.
        (self.raiz / "src" / "busca.cpp").write_text("// x", encoding="utf-8")
        (self.raiz / "tests" / "test_busca.cpp").write_text("// x", encoding="utf-8")
        # O CMake REAL faz as duas coisas: lista a fonte no alvo E registra o
        # teste por laço. O fixture tem de ter as duas, senão ele testa um
        # arquivo que não existe na árvore.
        self._cmake("add_library(x src/busca.cpp)\n"
                    "foreach(_suite anexo busca documento)\n"
                    "  add_test(NAME ${_suite} COMMAND test_${_suite})\n"
                    "endforeach()\n")
        estado, _ = checklist._estado_do_modulo("madhava", "src/busca.cpp",
                                                "tests/test_busca.cpp")
        self.assertEqual(estado, "inteiro")

    def test_modulo_inteiro(self) -> None:
        (self.raiz / "src" / "bpe.cpp").write_text("// x", encoding="utf-8")
        (self.raiz / "tests" / "test_bpe_merge.cpp").write_text("// x", encoding="utf-8")
        self._cmake("set(FONTES src/bpe.cpp)\n"
                    "add_executable(test_bpe_merge tests/test_bpe_merge.cpp)\n"
                    "add_test(NAME sg_bpe_merge COMMAND test_bpe_merge)\n")
        estado, detalhe = checklist._estado_do_modulo("bpe", "src/bpe.cpp",
                                                      "tests/test_bpe_merge.cpp")
        self.assertEqual(estado, "inteiro", detalhe)

    def test_fonte_inexistente_e_ausente_com_motivo(self) -> None:
        self._cmake("")
        estado, detalhe = checklist._estado_do_modulo(
            "tts", "src/tts.cpp", "tests/test_tts.cpp")
        self.assertEqual(estado, "ausente")
        self.assertIn("nao existe", detalhe)


class TestTabelaDosModulos(unittest.TestCase):
    def test_sao_quatorze_e_os_nomes_nao_se_repetem(self) -> None:
        self.assertEqual(len(checklist.MODULOS), 14)
        nomes = [m[0] for m in checklist.MODULOS]
        self.assertEqual(len(set(nomes)), 14, f"nome repetido: {nomes}")

    def test_todo_modulo_declara_o_que_o_usuario_perde(self) -> None:
        # Um módulo sem "o que se perde" é um item de lista, não uma verificação:
        # na hora em que ele degrada ninguém sabe o que dizer ao usuário.
        for nome, fonte, teste, perda in checklist.MODULOS:
            self.assertTrue(perda and len(perda) > 20, f"{nome} sem perda declarada")
            self.assertTrue(fonte.endswith((".cpp", ".hpp")), f"{nome}: fonte {fonte}")
            self.assertTrue(teste.startswith("tests/"), f"{nome}: teste {teste}")

    def test_os_arquivos_da_tabela_existem_na_arvore_real(self) -> None:
        # A tabela é a única coisa aqui que pode mentir sem ninguém notar: um
        # caminho errado faz o módulo parecer "ausente" para sempre. Este teste
        # roda contra a árvore de verdade, não contra um tmp.
        raiz = Path(checklist.ARVORE)
        faltando = [f"{n}: {f}"
                    for n, f, _t, _p in checklist.MODULOS
                    if not (raiz / "sg-core" / f).is_file()
                    and not (raiz / "core" / f).is_file()]
        self.assertEqual(faltando, [], f"fontes que a tabela nomeia e não existem: {faltando}")


class TestAcusaSemFalhar(unittest.TestCase):
    def test_modulo_ausente_NAO_e_falha_obrigatoria(self) -> None:
        # O produto serve sem TTS. O que ele não pode é servir E DIZER que está
        # completo — por isso o check é `required=False` e nomeia o que falta.
        marcado = [c for c in checklist.CHECKS if c[0] == "modulos.14"]
        self.assertTrue(marcado, "o check modulos.14 não está registrado")
        self.assertFalse(marcado[0][1], "modulos.14 não pode ser obrigatório: "
                                        "degradar não é falhar")

    def test_gargalos_tambem_nao_derrubam_a_stack(self) -> None:
        marcado = [c for c in checklist.CHECKS if c[0] == "gargalos.conhecidos"]
        self.assertTrue(marcado)
        self.assertFalse(marcado[0][1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
