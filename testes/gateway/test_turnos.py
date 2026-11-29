#!/usr/bin/env python3
"""test_turnos.py — editar e apagar um turno do histórico.

POR QUE ESTE TESTE EXISTE
=========================
O frontend ganhou, em 2026-11-25, as ações de copiar/editar/excluir em cada
mensagem e regenerar em cada resposta. Copiar não toca no servidor; as outras
três sim, e elas **reescrevem a conversa**.

A diferença entre append e reescrita é onde mora o defeito: `gravar_turno` faz
append, e um processo morto no meio perde o último turno. Editar e excluir
precisam REMOVER uma linha do meio — e a troca tem de ser atômica, ou a
conversa fica truncada e o visitante perde o que não pediu para perder.

O QUE É AFIRMADO
----------------
  1. apagar remove o turno pedido e mantém os outros, na ordem;
  2. apagar o índice errado (fora da faixa) é recusado, não silencioso;
  3. editar troca a pergunta, esvazia a resposta e derruba o que vinha depois;
  4. editar com pergunta vazia é recusado;
  5. a reescrita é ATÔMICA: um histórico ilegível no meio não vira arquivo
     truncado;
  6. o arquivo continua 0600 — ele tem o que a pessoa perguntou.

O TESTE USA A FUNÇÃO DO GATEWAY, e não a rota HTTP: a rota é uma casca de
autenticação em volta destas três funções, e testá-la aqui exigiria subir o
servidor para exercitar `del` e `os.replace`.

BSL 1.1 | pay@winnex.ai
"""
from __future__ import annotations

import importlib.util
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]


def _carregar_gateway():
    """Importa `gateway.py` SEM rodar o servidor.

    O módulo sobe uvicorn no `if __name__ == "__main__"`, então importá-lo é
    seguro. O que ele faz no import: ler ambiente, criar o app. Nenhum socket.
    """
    caminho = RAIZ / "gateway" / "gateway.py"
    # O gateway importa `winnex_demo_auth` e `auditoria` do PRÓPRIO diretório.
    # Sem esta linha o import falha com ModuleNotFoundError — e o teste
    # mediria a configuração do `sys.path`, não as funções.
    if str(caminho.parent) not in sys.path:
        sys.path.insert(0, str(caminho.parent))
    espec = importlib.util.spec_from_file_location("gateway_mod", caminho)
    modulo = importlib.util.module_from_spec(espec)
    sys.modules["gateway_mod"] = modulo
    espec.loader.exec_module(modulo)
    return modulo


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gw = _carregar_gateway()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="wnx-turnos-")
        self.sessao = Path(self._tmp.name)
        self.arquivo = self.sessao / "historico.jsonl"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def gravar(self, quantos: int) -> None:
        with self.arquivo.open("w", encoding="utf-8") as fh:
            for i in range(1, quantos + 1):
                fh.write(json.dumps({"q": f"pergunta {i}",
                                     "a": f"resposta {i}", "ts": i}) + "\n")
        os.chmod(self.arquivo, 0o600)

    def ler(self) -> list[dict]:
        return self.gw.ler_historico(self.sessao)


class TestApagar(Base):
    def test_apaga_o_turno_pedido_e_mantem_os_outros(self) -> None:
        self.gravar(3)
        self.assertTrue(self.gw.apagar_turno(self.sessao, 1))
        restantes = [t["q"] for t in self.ler()]
        # O DO MEIO: apagar o primeiro ou o último esconderia um erro de
        # deslocamento, que é o defeito provável.
        self.assertEqual(restantes, ["pergunta 1", "pergunta 3"])

    def test_indice_fora_da_faixa_e_recusado(self) -> None:
        self.gravar(2)
        # Recusa em vez de silêncio: um `del lista[99]` levantaria IndexError
        # e derrubaria a rota com 500; devolver True sem apagar nada faria a
        # tela remover a mensagem e o servidor mantê-la.
        self.assertFalse(self.gw.apagar_turno(self.sessao, 99))
        self.assertFalse(self.gw.apagar_turno(self.sessao, -1))
        self.assertEqual(len(self.ler()), 2)

    def test_apagar_o_unico_turno_deixa_o_arquivo_vazio_nao_apagado(self) -> None:
        self.gravar(1)
        self.assertTrue(self.gw.apagar_turno(self.sessao, 0))
        self.assertTrue(self.arquivo.exists())
        self.assertEqual(self.ler(), [])


class TestEditar(Base):
    def test_editar_troca_a_pergunta_e_esvazia_a_resposta(self) -> None:
        self.gravar(2)
        self.assertTrue(self.gw.editar_pergunta(self.sessao, 0, "nova pergunta"))
        turnos = self.ler()
        self.assertEqual(turnos[0]["q"], "nova pergunta")
        # A RESPOSTA SAI: uma pergunta editada com a resposta antiga é uma
        # conversa que mente — o texto de baixo não responde ao de cima.
        self.assertEqual(turnos[0]["a"], "")

    def test_editar_derruba_o_que_vinha_depois(self) -> None:
        self.gravar(3)
        self.assertTrue(self.gw.editar_pergunta(self.sessao, 1, "reescrita"))
        turnos = self.ler()
        # O turno 3 respondia ao fio antigo. Reescrever o meio e manter o
        # resto deixa uma segunda metade respondendo a nada.
        self.assertEqual(len(turnos), 2)
        self.assertEqual(turnos[1]["q"], "reescrita")
        self.assertEqual(turnos[0]["q"], "pergunta 1")   # o anterior fica

    def test_pergunta_vazia_e_recusada(self) -> None:
        self.gravar(1)
        self.assertFalse(self.gw.editar_pergunta(self.sessao, 0, "   "))
        self.assertEqual(self.ler()[0]["q"], "pergunta 1")

    def test_indice_fora_da_faixa_e_recusado(self) -> None:
        self.gravar(1)
        self.assertFalse(self.gw.editar_pergunta(self.sessao, 5, "x"))


class TestIntegridadeDoArquivo(Base):
    def test_a_reescrita_preserva_o_modo_0600(self) -> None:
        # O histórico tem o que a pessoa perguntou. `os.replace` de um
        # temporário criado com o modo padrão do umask (0644) afrouxaria a
        # permissão do arquivo que substitui.
        self.gravar(2)
        self.gw.apagar_turno(self.sessao, 0)
        modo = stat.S_IMODE(os.stat(self.arquivo).st_mode)
        self.assertEqual(modo, 0o600, f"o histórico ficou em {oct(modo)}")

    def test_linha_ilegivel_no_meio_nao_derruba_a_leitura(self) -> None:
        self.gravar(2)
        with self.arquivo.open("a", encoding="utf-8") as fh:
            fh.write("{isto nao e json\n")
        # `ler_historico` PULA a linha ruim: um processo morto no meio do
        # append perde o último turno, não a conversa.
        self.assertEqual(len(self.ler()), 2)
        # E apagar depois disso funciona: a reescrita normaliza o arquivo.
        self.assertTrue(self.gw.apagar_turno(self.sessao, 0))
        self.assertEqual(len(self.ler()), 1)

    def test_nao_deixa_temporario_para_tras(self) -> None:
        self.gravar(2)
        self.gw.apagar_turno(self.sessao, 0)
        sobrando = list(self.sessao.glob("*.tmp"))
        self.assertEqual(sobrando, [], f"ficou {sobrando}")

    def test_sessao_inexistente_nao_levanta(self) -> None:
        # Uma conversa que nunca foi gravada não pode derrubar a rota com 500.
        fantasma = Path(self._tmp.name) / "nao-existe"
        self.assertFalse(self.gw.apagar_turno(fantasma, 0))
        self.assertEqual(self.gw.ler_historico(fantasma), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
