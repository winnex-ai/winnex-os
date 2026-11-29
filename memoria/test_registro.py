#!/usr/bin/env python3
"""test_registro.py — o diário da memória: escopo, estado e o `%`.

POR QUE ESTE ARQUIVO EXISTE
---------------------------
O `%` vetorizado e o "quem recebe" são os dois números que o painel do admin
mostra. Os dois saem daqui. Um teste que só exercitasse o caminho feliz deixaria
passar exatamente o defeito que importa: um documento entregue a quem não devia,
ou um painel dizendo 100% com documentos na fila.

O QUE É AFIRMADO
----------------
  1. o registro é APPEND-ONLY: o estado é a última linha, não uma edição;
  2. sem documento, `percentual` é `None` — "não enviado" não é "0%";
  3. `vetorizados / total` conta só o que terminou, e o `falhou` aparece;
  4. as partes somam o total (se não somam, o painel arrepia — o teste também);
  5. o grupo é normalizado, e dois nomes iguais normalizados são um grupo;
  6. `pode_receber` exige `para` E documento vetorizado:
       - a conta da lista recebe;
       - a conta de fora NÃO recebe;
       - o documento ainda não vetorizado NÃO chega a ninguém;
       - ninguém fora da lista recebe por adivinhar o grupo;
  7. uma linha truncada (processo morto no meio) não perde as anteriores.

O TESTE USA UM DIRETÓRIO TEMPORÁRIO: nunca toca em `~/.winnex-memoria`.

BSL 1.1 | pay@winnex.ai
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import registro  # noqa: E402


class Base(unittest.TestCase):
    """Cada teste tem o seu diário. Um diário compartilhado esconde o defeito."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="wnx-registro-")
        raiz = Path(self._tmp.name)
        self._originais = (registro.RAIZ, registro.REGISTRO, registro.ENTRADA,
                           registro.GRUPOS)
        registro.RAIZ = raiz
        registro.REGISTRO = raiz / "registro.jsonl"
        registro.ENTRADA = raiz / "entrada"
        registro.GRUPOS = raiz / "grupos"

    def tearDown(self) -> None:
        (registro.RAIZ, registro.REGISTRO, registro.ENTRADA,
         registro.GRUPOS) = self._originais
        self._tmp.cleanup()


class TestNormalizacao(Base):
    def test_grupo_vira_um_nome_canonico(self) -> None:
        self.assertEqual(registro.normalizar_grupo("  Contratos 2026 "), "contratos-2026")
        self.assertEqual(registro.normalizar_grupo("Contratos 2026"),
                         registro.normalizar_grupo("contratos   2026"))

    def test_dois_textos_que_normalizam_igual_sao_o_mesmo_grupo(self) -> None:
        # O DEFEITO QUE ESTA REGRA EVITA: três índices (ou um, ao acaso) para
        # o mesmo grupo, dependendo de um espaço.
        self.assertEqual(registro.dir_do_grupo("Contratos 2026"),
                         registro.dir_do_grupo("contratos-2026"))

    def test_grupo_vazio_e_recusado(self) -> None:
        with self.assertRaises(ValueError):
            registro.dir_do_grupo("   ")

    def test_o_diretorio_nao_carrega_o_nome_do_grupo(self) -> None:
        # O caminho aparece em `ls` e em log: `contratos-2026` ali é dado do
        # cliente em texto claro.
        caminho = registro.dir_do_grupo("contratos-confidencial")
        self.assertNotIn("contratos", caminho.name)
        self.assertEqual(len(caminho.name), 16)


class TestAppendOnly(Base):
    def test_o_estado_e_a_ultima_linha_e_nao_uma_edicao(self) -> None:
        registro.anexar(doc="mem:1", grupo="g", de="a@x.com", para=["b@x.com"],
                        estado="recebido", nome="a.pdf")
        registro.anexar(doc="mem:1", grupo="g", de="a@x.com", para=[],
                        estado="vetorizando")
        registro.anexar(doc="mem:1", grupo="g", de="a@x.com", para=[],
                        estado="vetorizado")

        linhas = registro.ler()
        self.assertEqual(len(linhas), 3, "três eventos, três linhas")
        docs = registro.documentos()
        self.assertEqual(docs["mem:1"].estado, "vetorizado")
        self.assertEqual(docs["mem:1"].historico,
                         ["recebido", "vetorizando", "vetorizado"])

    def test_o_estado_posterior_herda_os_campos_do_recebido(self) -> None:
        # Sem herdar, um `vetorizado` apagaria o nome e o caminho que o
        # `recebido` trouxe — e o painel mostraria um documento sem nome.
        registro.anexar(doc="mem:1", grupo="g", de="a@x.com", para=["b@x.com"],
                        estado="recebido", nome="contrato.pdf",
                        arquivo="entrada/aa/contrato.pdf", sha256="aa", bytes_=42)
        registro.anexar(doc="mem:1", grupo="g", de="", para=[], estado="vetorizado")

        d = registro.documentos()["mem:1"]
        self.assertEqual(d.nome, "contrato.pdf")
        self.assertEqual(d.sha256, "aa")
        self.assertEqual(d.bytes, 42)
        self.assertEqual(d.para, ["b@x.com"])

    def test_uma_linha_truncada_nao_perde_as_anteriores(self) -> None:
        registro.anexar(doc="mem:1", grupo="g", de="a@x.com", para=[], estado="recebido")
        registro.anexar(doc="mem:2", grupo="g", de="a@x.com", para=[], estado="recebido")
        # um processo morto no meio da escrita
        with registro.REGISTRO.open("a", encoding="utf-8") as fh:
            fh.write('{"doc": "mem:3", "grupo": "g", "est')

        docs = registro.documentos()
        self.assertIn("mem:1", docs)
        self.assertIn("mem:2", docs)
        self.assertNotIn("mem:3", docs, "a linha truncada não vira documento")


class TestProgresso(Base):
    def test_sem_documento_percentual_e_none_e_nao_zero(self) -> None:
        p = registro.progresso()
        self.assertEqual(p["total"], 0)
        self.assertIsNone(p["percentual"], "nada enviado não é 0%")

    def test_o_percentual_conta_so_o_que_terminou(self) -> None:
        for i, estado in enumerate(["vetorizado", "vetorizado", "recebido",
                                    "vetorizando", "falhou:sem texto"]):
            registro.anexar(doc=f"mem:{i}", grupo="g", de="a@x.com", para=[],
                            estado=estado)
        p = registro.progresso("g")
        self.assertEqual(p["total"], 5)
        self.assertEqual(p["vetorizados"], 2)
        self.assertEqual(p["recebidos"], 1)
        self.assertEqual(p["vetorizando"], 1)
        self.assertEqual(p["falharam"], 1)
        self.assertEqual(p["percentual"], 40.0)

    def test_as_partes_somam_o_total(self) -> None:
        # Se não somam, o painel mostra um 80% que não fecha com o que está na
        # fila — e o leitor não sabe se falta documento ou se falta número.
        for i, estado in enumerate(["vetorizado", "recebido", "falhou:x"]):
            registro.anexar(doc=f"mem:{i}", grupo="g", de="a@x.com", para=[],
                            estado=estado)
        p = registro.progresso("g")
        self.assertEqual(p["vetorizados"] + p["recebidos"] + p["vetorizando"]
                         + p["falharam"], p["total"])

    def test_o_progresso_de_um_grupo_nao_conta_o_outro(self) -> None:
        registro.anexar(doc="a", grupo="um", de="x@x.com", para=[], estado="vetorizado")
        registro.anexar(doc="b", grupo="dois", de="x@x.com", para=[], estado="recebido")
        self.assertEqual(registro.progresso("um")["total"], 1)
        self.assertEqual(registro.progresso("dois")["percentual"], 0.0)
        self.assertEqual(registro.grupos(), ["dois", "um"])


class TestEscopo(Base):
    def _subir(self, para: list[str], estado: str = "vetorizado") -> None:
        registro.anexar(doc="mem:1", grupo="contratos", de="admin@winnex.ai",
                        para=para, estado="recebido", nome="c.pdf")
        registro.anexar(doc="mem:1", grupo="contratos", de="", para=[],
                        estado=estado)

    def test_a_conta_da_lista_recebe(self) -> None:
        self._subir(["maria@cliente.com"])
        self.assertTrue(registro.pode_receber("contratos", "maria@cliente.com"))

    def test_a_conta_de_fora_nao_recebe(self) -> None:
        # O DEFEITO QUE ESTA ASSERÇÃO EXISTE PARA PEGAR: o visitante de fora
        # recebendo a memória do cliente por adivinhar o nome do grupo.
        self._subir(["maria@cliente.com"])
        self.assertFalse(registro.pode_receber("contratos", "intruso@outro.com"))

    def test_o_documento_nao_vetorizado_nao_chega_a_ninguem(self) -> None:
        # Está recebido, ainda não está na memória: entregar seria prometer o
        # que ainda não foi vetorizado.
        self._subir(["maria@cliente.com"], estado="recebido")
        self.assertFalse(registro.pode_receber("contratos", "maria@cliente.com"))

    def test_documento_sem_para_nao_e_publico(self) -> None:
        # A assimetria é deliberada: negar é recuperável, entregar não.
        self._subir([])
        self.assertFalse(registro.pode_receber("contratos", "qualquer@um.com"))
        self.assertFalse(registro.pode_receber("contratos", "admin@winnex.ai"))

    def test_o_email_e_comparado_sem_caixa(self) -> None:
        self._subir(["maria@cliente.com"])
        self.assertTrue(registro.pode_receber("contratos", "  MARIA@Cliente.COM "))


class TestEscopoEditavel(Base):
    """Mudar QUEM RECEBE sem reenviar o arquivo — e tirar da memória."""

    def _subir(self, para: list[str]) -> str:
        registro.anexar(doc="mem:1", grupo="contratos", de="admin@winnex.ai",
                        para=para, estado="recebido", nome="c.pdf")
        registro.anexar(doc="mem:1", grupo="contratos", de="", para=[],
                        estado="vetorizado")
        return "mem:1"

    def test_muda_o_escopo_sem_reprocessar(self) -> None:
        d = self._subir(["maria@x.com"])
        registro.definir_para(d, ["joao@x.com"])
        doc = registro.documentos()["mem:1"]
        # O ESTADO DE INGESTÃO NÃO PODE MUDAR: o arquivo continua vetorizado.
        self.assertTrue(doc.vetorizado, doc.estado)
        self.assertEqual(doc.para, ["joao@x.com"], "a lista nova substitui")
        self.assertFalse(registro.pode_receber("contratos", "maria@x.com"),
                         "quem saiu da lista deixa de receber")
        self.assertTrue(registro.pode_receber("contratos", "joao@x.com"))

    def test_o_escopo_antigo_fica_no_historico(self) -> None:
        d = self._subir(["maria@x.com"])
        registro.definir_para(d, ["joao@x.com"])
        self.assertIn("escopo", registro.documentos()["mem:1"].historico)

    def test_remover_tira_do_acesso_na_hora(self) -> None:
        d = self._subir(["maria@x.com"])
        registro.remover(d)
        doc = registro.documentos()["mem:1"]
        self.assertEqual(doc.estado, "removido")
        self.assertEqual(doc.para, [], "a lista vazia nega mesmo se o estado for ignorado")
        self.assertFalse(registro.pode_receber("contratos", "maria@x.com"))

    def test_o_removido_sai_do_escopo_por_grupo(self) -> None:
        d = self._subir(["maria@x.com"])
        registro.remover(d)
        self.assertEqual(registro.escopo_por_grupo(), {})

    def test_escopo_por_grupo_une_os_destinatarios(self) -> None:
        registro.anexar(doc="a", grupo="g", de="x@x.com", para=["m@x.com"],
                        estado="vetorizado")
        registro.anexar(doc="b", grupo="g", de="x@x.com", para=["j@x.com", "m@x.com"],
                        estado="vetorizado")
        esc = registro.escopo_por_grupo()["g"]
        self.assertEqual(esc["documentos"], 2)
        self.assertEqual(esc["vetorizados"], 2)
        self.assertEqual(esc["para"], ["j@x.com", "m@x.com"], "união, sem repetição")

    def test_editar_documento_desconhecido_e_recusado(self) -> None:
        with self.assertRaises(ValueError):
            registro.definir_para("mem:nao-existe", ["a@b.com"])
        with self.assertRaises(ValueError):
            registro.remover("mem:nao-existe")

    def test_o_evento_de_escopo_nao_apaga_nome_nem_grupo(self) -> None:
        d = self._subir(["maria@x.com"])
        registro.definir_para(d, ["joao@x.com"])
        doc = registro.documentos()["mem:1"]
        self.assertEqual(doc.nome, "c.pdf")
        self.assertEqual(doc.grupo, "contratos")

    def test_o_removido_sai_do_listar_e_do_percentual(self) -> None:
        d = self._subir(["maria@x.com"])
        registro.remover(d)
        # `removido` NÃO é `vetorizado`: o % deixa de contar com ele.
        p = registro.progresso("contratos")
        self.assertEqual(p["vetorizados"], 0, "o removido não conta como vetorizado")


class TestSecaoDeGestao(Base):
    """O que a tela de gestão precisa: por grupo, por documento, por pessoa."""

    def test_um_documento_removido_some_da_secao(self) -> None:
        registro.anexar(doc="a", grupo="g", de="x@x.com", para=["m@x.com"],
                        estado="vetorizado")
        registro.anexar(doc="b", grupo="g", de="x@x.com", para=["j@x.com"],
                        estado="vetorizado")
        registro.remover("b")
        esc = registro.escopo_por_grupo()["g"]
        self.assertEqual(esc["documentos"], 1, "o removido não conta na seção")
        self.assertEqual(esc["para"], ["m@x.com"], "nem empresta os e-mails dele")

    def test_o_percentual_da_secao_nao_conta_removido(self) -> None:
        registro.anexar(doc="a", grupo="g", de="x@x.com", para=[], estado="vetorizado")
        registro.anexar(doc="b", grupo="g", de="x@x.com", para=[], estado="vetorizado")
        registro.remover("b")
        p = registro.progresso("g")
        self.assertEqual(p["vetorizados"], 1)
        self.assertEqual(p["total"], 2, "o total inclui para o painel poder mostrar o removido")


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestZerar(Base):
    """Zerar tira da ENTREGA; o diário continua provando o que houve.

    ── O QUE ESTES CASOS EXISTEM PARA IMPEDIR ──────────────────────────────
    O `zerar` nasceu junto com o painel (2026-11-25). Duas formas de escrevê-lo
    estariam erradas e as duas passariam num teste de caminho feliz:

      1. apagar `registro.jsonl` — rápido, e destrói a única prova de que a
         memória teve aquele conteúdo, com quem mandou e quando;
      2. marcar `removido` sem esvaziar `para` — o documento some da lista e
         `pode_receber` continua respondendo sim para quem tinha acesso.

    Os casos abaixo afirmam as duas coisas ao contrário: o diário CRESCE, e o
    escopo FECHA.
    """

    def _um(self, grupo: str = "g", para: list[str] | None = None) -> str:
        return registro.anexar(doc="mem:" + "a" * 16, grupo=grupo,
                               de="admin@x.com", para=para or ["b@x.com"],
                               estado="vetorizado", nome="a.md")["doc"]

    def test_zerar_marca_removido_e_fecha_o_escopo(self) -> None:
        doc = self._um()
        self.assertTrue(registro.pode_receber("g", "b@x.com"))
        r = registro.zerar(de="admin@x.com")
        self.assertEqual(r["removidos"], 1)
        self.assertEqual(registro.documentos()[doc].estado, "removido")
        self.assertEqual(registro.documentos()[doc].para, [])
        self.assertFalse(registro.pode_receber("g", "b@x.com"))

    def test_zerar_acrescenta_e_nao_apaga_o_diario(self) -> None:
        # O DIÁRIO É A PROVA. Apagá-lo deixaria o painel mais rápido e a
        # auditoria sem nada para conferir.
        doc = self._um()
        antes = len(registro.ler())
        registro.zerar(de="admin@x.com")
        depois = registro.ler()
        self.assertEqual(len(depois), antes + 1)
        self.assertEqual(depois[0]["doc"], doc)          # a origem segue lá
        self.assertEqual(depois[-1]["estado"], "removido")

    def test_zerar_um_grupo_nao_toca_no_outro(self) -> None:
        # O DEFEITO: um `zerar` que varre todos os grupos porque o filtro não
        # foi aplicado. A tela oferece os dois alcances, e eles diferem.
        registro.anexar(doc="mem:" + "a" * 16, grupo="um", de="a@x.com",
                        para=["b@x.com"], estado="vetorizado", nome="a.md")
        registro.anexar(doc="mem:" + "b" * 16, grupo="dois", de="a@x.com",
                        para=["b@x.com"], estado="vetorizado", nome="b.md")
        r = registro.zerar(de="a@x.com", grupo="um")
        self.assertEqual(r["grupos"], ["um"])
        vivos = {d.nome: d.estado for d in registro.documentos().values()}
        self.assertEqual(vivos["a.md"], "removido")
        self.assertEqual(vivos["b.md"], "vetorizado")

    def test_zerar_sem_documento_vivo_nao_grava_nada(self) -> None:
        # Um `zerar` repetido não deve encher o diário de linhas `removido`
        # idênticas: o segundo clique não fez nada, e o registro diz isso.
        self._um()
        registro.zerar(de="a@x.com")
        n = len(registro.ler())
        r = registro.zerar(de="a@x.com")
        self.assertEqual(r["removidos"], 0)
        self.assertEqual(len(registro.ler()), n)

    def test_zerar_devolve_o_alcance(self) -> None:
        # Um parâmetro opcional que muda o ALCANCE precisa dizer qual foi.
        self._um()
        self.assertEqual(registro.zerar(de="a@x.com")["escopo"], "(todos)")
        self._um()
        self.assertEqual(registro.zerar(de="a@x.com", grupo="g")["escopo"], "g")
