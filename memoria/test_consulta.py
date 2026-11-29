#!/usr/bin/env python3
"""test_consulta.py — as duas provas do escopo, uma de cada lado.

POR QUE ESTE ARQUIVO EXISTE
---------------------------
`consulta.py` é o único lugar onde o texto de um cliente entra no prompt de um
visitante. Errar para um lado é uma resposta pobre; errar para o outro é o
vazamento que o produto inteiro existe para não ter.

Um teste que só afirmasse "o visitante do grupo recebe" ficaria verde mesmo se
TODOS recebessem. É por isso que cada caso de recebimento tem o seu caso de
recusa, no mesmo teste, com o mesmo índice.

O QUE É AFIRMADO
----------------
  1. quem está em `para` de um documento vetorizado recebe o conteúdo;
  2. **quem não está não recebe** — com o mesmo índice montado na mesma sessão;
  3. uma conta sem e-mail (o caminho serviço-a-serviço) não recebe nada;
  4. documento ainda NÃO vetorizado não chega a ninguém;
  5. o bloco é vazio, e não um título vazio, quando não há memória;
  6. o bloco DIZ de onde vem (nome do arquivo), para o modelo não citar a
     memória como se fosse o corpus;
  7. a prova Cauchy-Schwarz acompanha o resultado (`bound_violations: 0`);
  8. um índice corrompido num grupo não derruba a resposta — e não vira
     "todos os grupos".

O TESTE USA UM DIRETÓRIO TEMPORÁRIO e o `Store` de verdade.

BSL 1.1 | pay@winnex.ai
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import consulta  # noqa: E402
import ingestao  # noqa: E402
import registro  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="wnx-consulta-")
        raiz = Path(self._tmp.name)
        self._orig = (registro.RAIZ, registro.REGISTRO, registro.ENTRADA, registro.GRUPOS)
        registro.RAIZ = raiz
        registro.REGISTRO = raiz / "registro.jsonl"
        registro.ENTRADA = raiz / "entrada"
        registro.GRUPOS = raiz / "grupos"
        self.raiz = raiz

    def tearDown(self) -> None:
        (registro.RAIZ, registro.REGISTRO, registro.ENTRADA,
         registro.GRUPOS) = self._orig
        self._tmp.cleanup()

    def subir(self, grupo: str, nome: str, conteudo: str, para: list[str]) -> dict:
        p = self.raiz / nome
        p.write_text(conteudo, encoding="utf-8")
        return ingestao.ingerir(caminho=p, grupo=grupo, de="admin@winnex.ai",
                                para=para)


CONTRATO = (
    "CONTRATO DE FORNECIMENTO\n\n"
    "O prazo de entrega e de 45 dias corridos.\n"
    "O valor total do contrato e de 128.400 euros.\n"
    "A multa por atraso e de 2% ao mes sobre o valor em aberto.\n"
)


class TestEscopoNosDoisLados(Base):
    def test_quem_esta_na_lista_recebe_e_quem_nao_esta_nao_recebe(self) -> None:
        # O MESMO ÍNDICE, DUAS CONTAS, RESULTADOS OPOSTOS.
        #
        # Se a segunda asserção falhasse com a primeira passando, o produto
        # estaria entregando o contrato de um cliente a qualquer visitante.
        self.subir("Contratos 2026", "contrato.md", CONTRATO, ["maria@cliente.com"])

        dentro, meta_dentro = consulta.bloco("qual a multa por atraso?",
                                             "maria@cliente.com")
        fora, meta_fora = consulta.bloco("qual a multa por atraso?",
                                         "intruso@outro.com")

        self.assertIn("2% ao mes", dentro, "quem estava na lista não recebeu")
        self.assertTrue(meta_dentro["grupos"])
        self.assertEqual(fora, "", "VAZOU: quem não está na lista recebeu")
        self.assertEqual(meta_fora["grupos"], [], "o intruso viu o grupo")

    def test_conta_sem_email_nao_recebe_nada(self) -> None:
        # O caminho serviço-a-serviço (`/ask` por token) chega sem conta.
        self.subir("g", "a.md", CONTRATO, ["maria@cliente.com"])
        for sem_conta in ("", "   ", None):
            texto, meta = consulta.bloco("multa", sem_conta)   # type: ignore[arg-type]
            self.assertEqual(texto, "", f"recebeu sem conta: {sem_conta!r}")
            self.assertEqual(meta["grupos"], [])

    def test_documento_nao_vetorizado_nao_chega_a_ninguem(self) -> None:
        registro.anexar(doc="mem:pendente", grupo="g", de="admin@winnex.ai",
                        para=["maria@cliente.com"], estado="recebido",
                        nome="pendente.pdf")
        texto, meta = consulta.bloco("qualquer coisa", "maria@cliente.com")
        self.assertEqual(texto, "")
        self.assertEqual(meta["grupos"], [])

    def test_dois_grupos_cada_conta_so_o_seu(self) -> None:
        self.subir("um", "um.md", "documento do grupo um: prazo de 45 dias", ["a@x.com"])
        self.subir("dois", "dois.md", "documento do grupo dois: prazo de 90 dias", ["b@x.com"])

        t_a, m_a = consulta.bloco("prazo", "a@x.com")
        t_b, m_b = consulta.bloco("prazo", "b@x.com")

        self.assertIn("45 dias", t_a)
        self.assertNotIn("90 dias", t_a, "a conta A viu o grupo B")
        self.assertIn("90 dias", t_b)
        self.assertNotIn("45 dias", t_b, "a conta B viu o grupo A")
        self.assertEqual(m_a["grupos"], ["um"])
        self.assertEqual(m_b["grupos"], ["dois"])


class TestBloco(Base):
    def test_sem_memoria_o_bloco_e_vazio_e_nao_um_titulo(self) -> None:
        # Um título "Memória da organização" seguido de nada ensina o modelo a
        # inventar o que viria depois.
        texto, meta = consulta.bloco("qualquer coisa", "ninguem@x.com")
        self.assertEqual(texto, "")
        self.assertNotIn("Memória", texto)

    def test_o_bloco_diz_de_onde_vem(self) -> None:
        self.subir("g", "contrato.md", CONTRATO, ["maria@cliente.com"])
        texto, _ = consulta.bloco("prazo de entrega", "maria@cliente.com")
        self.assertIn("Memória da organização", texto)
        self.assertIn("contrato.md", texto, "o bloco não nomeia o arquivo")
        self.assertIn("NÃO são parte do corpus público", texto)

    def test_a_prova_acompanha_o_resultado(self) -> None:
        self.subir("g", "contrato.md", CONTRATO, ["maria@cliente.com"])
        _, meta = consulta.bloco("prazo de entrega", "maria@cliente.com")
        prova = meta["prova"]["g"]
        self.assertEqual(prova["bound_violations"], 0, "a garantia não se sustenta")
        self.assertTrue(prova["proven"])

    def test_o_piso_de_similaridade_exclui_trecho_fora_do_assunto(self) -> None:
        # Um trecho de 0,0x no prompt custa contexto e não responde nada; pior,
        # o modelo passa a citar um documento que não é sobre a pergunta.
        self.subir("g", "contrato.md", CONTRATO, ["maria@cliente.com"])
        texto, meta = consulta.bloco("receita de bolo de cenoura com chocolate",
                                     "maria@cliente.com", piso=0.95)
        self.assertEqual(texto, "")
        self.assertEqual(meta["trechos"], [])


class TestFalhaNaoAbreOEscopo(Base):
    def test_indice_corrompido_nao_vira_todos_os_grupos(self) -> None:
        self.subir("bom", "bom.md", CONTRATO, ["a@x.com"])
        # um grupo permitido cujo índice não carrega
        registro.anexar(doc="mem:x", grupo="quebrado", de="admin@winnex.ai",
                        para=["a@x.com"], estado="vetorizado", nome="x.md")
        destino = registro.dir_do_grupo("quebrado")
        destino.mkdir(parents=True, exist_ok=True)
        (destino / "manifest.json").write_text('{"index_version": 999}', encoding="utf-8")

        texto, meta = consulta.bloco("prazo", "a@x.com")
        # o grupo bom continua entregando
        self.assertIn("45 dias", texto)
        # e o quebrado aparece como erro, não como ausência silenciosa
        self.assertIn("erro", meta["prova"]["quebrado"])
        # e NADA do grupo quebrado entrou
        self.assertNotIn("x.md", texto)


class TestAPaginaAtravessa(Base):
    """A página gravada na ingestão chega ao bloco do prompt.

    ── O DEFEITO QUE ESTE TESTE EXISTE PARA PEGAR ──────────────────────────
    MEDIDO 2026-11-27: `ingestao.py:752` grava `pagina` e `total_paginas` no
    meta de cada chunk desde 24/nov, com a nota "é o que transforma o
    resultado de uma busca em algo que o leitor pode citar e o `Read` pode
    abrir". E `consulta.py` lia o `meta` do hit e copiava só `doc` e `nome`.

    O bloco do prompt dizia `- [livro.pdf] <trecho>` — sem página. O modelo
    recebia 0,4% do livro e nenhum endereço para o resto.

    O TESTE USA UM TEXTO PAGINADO de verdade (`\\f` do extrator), e não um
    dublê: o dublê testaria o dublê.
    """

    PAGINADO = (
        "PAGINA UM\nO prazo de entrega e de 45 dias corridos.\n"
        "\f"
        "PAGINA DOIS\nA multa por atraso e de 2% ao mes.\n"
        "\f"
        "PAGINA TRES\nO foro e o da comarca de Sao Paulo.\n"
    )

    def test_o_bloco_nomeia_a_pagina_do_trecho(self) -> None:
        self.subir("g1", "livro.txt", self.PAGINADO, ["a@x.com"])
        texto, meta = consulta.bloco("prazo de entrega", "a@x.com")
        self.assertTrue(meta["trechos"], "nenhum trecho voltou")
        # o trecho traz a página no próprio dicionário
        com_pagina = [t for t in meta["trechos"] if t.get("pagina")]
        self.assertTrue(com_pagina,
                        f"nenhum trecho com pagina: {meta['trechos']}")
        # e o TEXTO do bloco a mostra ao modelo — o que ele lê é o que importa
        self.assertIn("pagina ", texto,
                      f"o bloco nao nomeia a pagina: {texto[:200]}")

    def test_o_bloco_avisa_que_o_resto_se_le_com_Read(self) -> None:
        self.subir("g1", "livro.txt", self.PAGINADO, ["a@x.com"])
        texto, _ = consulta.bloco("prazo de entrega", "a@x.com")
        # A FERRAMENTA SEM O AVISO NÃO SERVE (§23): a página sozinha não diz
        # ao modelo que ele PODE ir lá.
        self.assertIn("Read", texto,
                      "o bloco nao diz que a pagina pode ser lida")

    def test_texto_sem_paginacao_nao_inventa_pagina(self) -> None:
        # Um .md não tem `\f`: a ingestão grava pagina 1 (o documento inteiro
        # é uma página). O bloco NÃO pode dizer "pagina 1 de 1" como se
        # houvesse paginação — o número seria verdadeiro e a leitura errada.
        self.subir("g2", "nota.md", "# Nota\n\nO prazo e de 30 dias.\n",
                   ["b@x.com"])
        texto, meta = consulta.bloco("prazo", "b@x.com")
        self.assertIn("30 dias", texto)
        # sem paginação real, nenhum rótulo de página no texto
        self.assertNotIn("pagina 1 de 1", texto)


if __name__ == "__main__":
    unittest.main(verbosity=2)
