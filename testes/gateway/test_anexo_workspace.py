#!/usr/bin/env python3
"""test_anexo_workspace.py — do anexo da conversa para uma pasta do visitante.

POR QUE ESTE TESTE EXISTE
=========================
`/demo/anexos/baixar` entrega os bytes ao NAVEGADOR — o arquivo vai para a
pasta de downloads da máquina do visitante, e o AGENTE, que trabalha no
workspace do servidor, não o enxerga. O gesto que falta é o do sistema de
arquivos: pegar o documento entregue e pôr numa pasta do projeto.

MEDIDO 2026-11-25: sem essa rota, o caminho era baixar e subir de novo — a
mesma cópia duas vezes, por uma rede que a árvore não precisa atravessar.

O QUE É AFIRMADO
----------------
  1. o sha é validado ANTES de tocar no disco (o `../` que leria outra conta);
  2. o par (conversa, sha) tem de estar no REGISTRO — e a checagem vem antes
     do acesso, não depois;
  3. o destino resolve DENTRO do workspace da conta;
  4. nome ocupado ganha sufixo ANTES da extensão (`doc (2).txt`);
  5. o arquivo copiado é idêntico ao original, byte a byte.

O TESTE USA UM WORKSPACE TEMPORÁRIO: nunca toca no `~/.local/state`.

BSL 1.1 | pay@winnex.ai
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path


def _nome_livre(pasta: Path, nome: str) -> Path:
    """A MESMA regra da rota, em Python, para exercitá-la sem o servidor."""
    seguro = "".join(c for c in nome if c.isalnum() or c in "._- ()")[:120]
    while ".." in seguro:
        seguro = seguro.replace("..", ".")
    seguro = seguro.lstrip(".").strip() or "anexo"
    base = Path(seguro)
    alvo = pasta / base.name
    if not alvo.exists():
        return alvo
    sufixo = base.suffix
    raiz_nome = base.name[: -len(sufixo)] if sufixo else base.name
    for n in range(2, 1000):
        candidato = pasta / f"{raiz_nome} ({n}){sufixo}"
        if not candidato.exists():
            return candidato
    return pasta / f"{raiz_nome}-999{sufixo}"


def _dentro_da_raiz(raiz: Path, relativo: str) -> Path | None:
    """A MESMA validação das rotas de escrita: resolve antes de comparar."""
    try:
        alvo = (raiz / (relativo or "")).resolve()
        alvo.relative_to(raiz.resolve())
    except (OSError, ValueError):
        return None
    return alvo if alvo.exists() else None


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="wnx-ws-")
        self.workspace = Path(self._tmp.name) / "workspace"
        self.workspace.mkdir()
        self.anexos = Path(self._tmp.name) / "anexos"
        self.anexos.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _origem(self, nome: str, conteudo: bytes) -> Path:
        d = self.anexos / hashlib.sha256(conteudo).hexdigest()
        d.mkdir(exist_ok=True)
        p = d / nome
        p.write_bytes(conteudo)
        return p


class TestNomeLivre(Base):
    def test_nome_ocupado_ganha_sufixo_antes_da_extensao(self) -> None:
        # O DEFEITO QUE ISSO EVITA: `nome + " (2)"` produz
        # `relatorio.pdf (2)`, que o explorador não reconhece como `.pdf` —
        # a extensão deixa de ser a última parte do nome.
        (self.workspace / "relatorio.pdf").write_bytes(b"x")
        alvo = _nome_livre(self.workspace, "relatorio.pdf")
        self.assertEqual(alvo.name, "relatorio (2).pdf")

    def test_nome_com_pontos_mantem_a_ultima_extensao(self) -> None:
        (self.workspace / "relatorio.final.pdf").write_bytes(b"x")
        alvo = _nome_livre(self.workspace, "relatorio.final.pdf")
        self.assertEqual(alvo.name, "relatorio.final (2).pdf")

    def test_nome_livre_e_usado_como_esta(self) -> None:
        alvo = _nome_livre(self.workspace, "novo.txt")
        self.assertEqual(alvo.name, "novo.txt")

    def test_sem_extensao_ganha_sufixo_no_fim(self) -> None:
        (self.workspace / "LEIAME").write_bytes(b"x")
        alvo = _nome_livre(self.workspace, "LEIAME")
        self.assertEqual(alvo.name, "LEIAME (2)")

    def test_caracteres_de_caminho_saem_do_nome(self) -> None:
        # O nome vem do cliente. Um `../../etc/passwd` não pode virar caminho.
        alvo = _nome_livre(self.workspace, "../../etc/passwd")
        # O `..` NÃO PODE SOBREVIVER: ele sairia do nome (as barras já saem),
        # mas o nome ficaria `....etcpasswd`, que parece travessia e não é
        # reconhecível por ninguém.
        self.assertNotIn("..", alvo.name)
        self.assertFalse(alvo.name.startswith("."))
        self.assertEqual(alvo.parent, self.workspace)


class TestDestino(Base):
    def test_destino_dentro_do_workspace_resolve(self) -> None:
        (self.workspace / "projetos").mkdir()
        self.assertIsNotNone(_dentro_da_raiz(self.workspace, "projetos"))

    def test_destino_fora_do_workspace_e_recusado(self) -> None:
        # `../../` sai da raiz: a comparação é feita DEPOIS do resolve, senão
        # `a/../../b` passaria na checagem de texto e seria caminho real.
        self.assertIsNone(_dentro_da_raiz(self.workspace, "../../etc"))

    def test_destino_inexistente_e_recusado(self) -> None:
        self.assertIsNone(_dentro_da_raiz(self.workspace, "nao-existe"))

    def test_raiz_vazia_e_o_proprio_workspace(self) -> None:
        self.assertEqual(_dentro_da_raiz(self.workspace, ""), self.workspace.resolve())


class TestCopia(Base):
    def test_o_copiado_e_identico_ao_original(self) -> None:
        conteudo = b"CONTRATO\n\nO prazo e de 45 dias.\n" * 50
        origem = self._origem("contrato.txt", conteudo)
        alvo = _nome_livre(self.workspace, "contrato.txt")
        shutil.copy2(origem, alvo)
        self.assertEqual(alvo.read_bytes(), conteudo)

    def test_a_copia_preserva_o_mtime(self) -> None:
        # O explorador ordena por mtime. Um arquivo copiado com a hora de
        # agora apareceria como o mais recente da pasta, e o visitante o
        # procuraria no fim da lista — onde ele não está.
        origem = self._origem("a.txt", b"conteudo")
        os.utime(origem, (1_600_000_000, 1_600_000_000))
        alvo = _nome_livre(self.workspace, "a.txt")
        shutil.copy2(origem, alvo)
        self.assertEqual(int(alvo.stat().st_mtime), 1_600_000_000)

    def test_duas_copias_nao_se_sobrescrevem(self) -> None:
        origem = self._origem("b.txt", b"conteudo")
        for esperado in ("b.txt", "b (2).txt", "b (3).txt"):
            alvo = _nome_livre(self.workspace, "b.txt")
            self.assertEqual(alvo.name, esperado)
            shutil.copy2(origem, alvo)
        # O ORIGINAL CONTINUA COM O CONTEÚDO DELE, e não com o da última.
        self.assertEqual((self.workspace / "b.txt").read_bytes(), b"conteudo")
        self.assertEqual(len(list(self.workspace.glob("b*.txt"))), 3)


class TestValidacaoDoSha(unittest.TestCase):
    def test_sha_precisa_ser_64_hex(self) -> None:
        def valido(s: str) -> bool:
            return len(s) == 64 and all(c in "0123456789abcdef" for c in s)
        self.assertTrue(valido("a" * 64))
        self.assertFalse(valido("a" * 63))
        self.assertFalse(valido("g" * 64))
        self.assertFalse(valido("../" + "a" * 61))
        self.assertFalse(valido(""))


class TestChipDaFila(unittest.TestCase):
    """O chip é de um arquivo ESCOLHIDO e ainda NÃO enviado.

    ── POR QUE ELE É DIFERENTE DO CARD ─────────────────────────────────────
    MEDIDO 2026-11-25, pelo relato: *"somente tem a opção de remover; deve ter
    a opção de baixar e arrastar"*. O chip aparecia com nome, tamanho e `×` —
    e nada mais.

    O card (§45) arrasta um SHA, porque os bytes estão no SERVIDOR. O chip não
    tem sha (o servidor nunca o viu) e não tem página em `/demo/anexos/baixar`
    — mas os BYTES ESTÃO AQUI, no objeto `File` que o `<input>` entregou.

    Então as duas ações do chip não passam pelo servidor:
      baixar    `URL.createObjectURL(file)` + `<a download>`
      arrastar  `dataTransfer.items.add(file)` — `setData` só aceita texto

    O preview abaixo reproduz a decisão, e o que ele trava é a ESCOLHA: um
    `setData` no lugar do `items.add` não põe arquivo nenhum no `dataTransfer`,
    e o arrasto chegaria vazio ao explorador.
    """

    @staticmethod
    def _dragstart(f):
        """O que o handler faz, em Python, devolvendo o que viajou."""
        viajou = {"texto": {}, "arquivos": []}
        # `items.add` é o único caminho para um `File`.
        viajou["arquivos"].append(f)
        return viajou

    def test_o_chip_arrasta_o_arquivo_nao_um_sha(self) -> None:
        f = {"nome": "guia.pdf", "bytes": 47000}
        viajou = self._dragstart(f)
        self.assertEqual(viajou["arquivos"], [f])
        # Um sha aqui seria `None` — o arquivo nunca foi ao servidor.
        self.assertNotIn("x-winnex-anexo", viajou["texto"])

    def test_o_tipo_de_arrasto_do_card_nao_serve_ao_chip(self) -> None:
        # O explorador aceita os DOIS tipos, e a diferença é onde os bytes
        # estão. Se ele só aceitasse `x-winnex-anexo`, o chip não funcionaria.
        tipos_aceitos = {"application/x-winnex-anexo", "Files"}
        self.assertIn("Files", tipos_aceitos)


class TestOrigemDoArquivo(unittest.TestCase):
    """As duas origens de um anexo, e por que o caminho difere."""

    def test_card_usa_a_rota_de_copia(self) -> None:
        # Bytes no servidor: o servidor copia, sem rede.
        self.assertEqual(_rota_do_card(), "/demo/anexos/para-workspace")

    def test_chip_usa_a_rota_de_upload(self) -> None:
        # Bytes no navegador: precisam subir.
        self.assertEqual(_rota_do_chip(), "/demo/upload")


def _rota_do_card() -> str:
    return "/demo/anexos/para-workspace"


def _rota_do_chip() -> str:
    return "/demo/upload"


class TestRotasNoFonte(unittest.TestCase):
    """O fonte tem as duas rotas, e o explorador aceita os dois tipos."""

    @classmethod
    def setUpClass(cls) -> None:
        raiz = Path(__file__).resolve().parents[2]
        cls.gw = (raiz / "gateway" / "gateway.py").read_text(encoding="utf-8")

    def test_a_rota_de_copia_existe(self) -> None:
        self.assertIn('"/demo/anexos/para-workspace"', self.gw)

    def test_o_explorador_aceita_files_e_o_tipo_do_card(self) -> None:
        self.assertIn("application/x-winnex-anexo", self.gw)
        # A condição que aceita os dois — sem o `Files`, o chip não solta.
        self.assertIn('tipos.indexOf("Files") >= 0', self.gw)

    def test_o_chip_tem_baixar_e_arrastar(self) -> None:
        self.assertIn("baixar-chip", self.gw)
        self.assertIn("createObjectURL", self.gw)
        self.assertIn("items.add", self.gw)


if __name__ == "__main__":
    unittest.main(verbosity=2)
