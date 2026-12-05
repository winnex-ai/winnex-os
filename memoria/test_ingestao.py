#!/usr/bin/env python3
"""test_ingestao.py — do arquivo do admin até o índice consultável.

POR QUE ESTE ARQUIVO EXISTE
---------------------------
`ingestao.py` é o único ponto onde o texto de um cliente vira vetor num
diretório. Todo defeito aqui é de dados: um chunk a menos, um documento no grupo
errado, um "vetorizado" que não está no índice. Nenhum deles dá erro visível —
o painel mostra 100% e a busca não acha.

O QUE É AFIRMADO
----------------
  1. o chunker não perde texto: a soma dos chunks cobre o original;
  2. ele corta em separador quando há, e corta onde está quando não há;
  3. sobreposição >= tamanho é recusada (produziria loop infinito);
  4. a extração distingue "tem texto", "não tem texto" e "não é documento";
  5. um documento SEM texto é registrado como `falhou:<motivo>` e NÃO chega ao
     índice — o admin vê o motivo em vez de uma barra travada;
  6. o caminho feliz põe o documento no diretório do GRUPO, e a busca o acha;
  7. o mesmo conteúdo reenviado não duplica (identidade por sha256);
  8. dois grupos não se misturam: a busca de um não vê o documento do outro.

O `Store` de verdade é usado — é ele que grava e lê. O que é falso é só o
`--extrair-texto` (um arquivo de texto, cujo texto é o próprio conteúdo).

BSL 1.1 | pay@winnex.ai
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# ── O ENCODER É O DO MOTOR, E A SUÍTE NÃO PODE DEPENDER DO TORCH (§56) ───
#
# MEDIDO 2026-12-02: o `Embedder` passou a RECUSAR subir sem
# `WNNEX_MEN_EMBED_URL`, porque o plano B que existia aqui carregava torch e
# escolhia CUDA — as duas coisas que o TREE §56 proíbe nesta árvore.
#
# A recusa está certa; o que estava errado era esta suíte rodar sem a
# variável. `men-nano/winnex_men_nano/memory.py` já define o MESMO padrão
# antes de importar qualquer coisa, e é o que roda em produção. O teste usa o
# mesmo valor, e não um dublê: assim ele exercita o caminho nativo de verdade,
# em vez de fingir que o encoder existe.
#
# O `setdefault` respeita quem exportou outra URL (uma porta de teste, outro
# host).
os.environ.setdefault("WNNEX_MEN_EMBED_URL", "http://10.100.0.1:30001")

import ingestao  # noqa: E402
import registro  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="wnx-ingestao-")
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

    def arquivo(self, nome: str, conteudo: str) -> Path:
        p = self.raiz / nome
        p.write_text(conteudo, encoding="utf-8")
        return p


class TestChunker(unittest.TestCase):
    def test_nao_perde_texto(self) -> None:
        # A PROPRIEDADE, EM CARACTERES E NÃO EM PALAVRAS.
        #
        # Duas tentativas anteriores erraram o alvo, e as duas coisas que
        # aprenderam ficam aqui:
        #
        #   a) remontar por `p[SOBREPOSICAO:]` só fecha quando o corte é
        #      exato; este chunker corte em separador, então o recorte por
        #      índice come pedaço;
        #   b) conferir por PALAVRA era frouxo: injetei "pula 3 caracteres a
        #      cada corte" e o teste passou — os 3 caracteres caíram dentro de
        #      um espaço, e as palavras continuaram inteiras nos chunks
        #      vizinhos por causa da sobreposição.
        #
        # O que importa é que nenhum CARACTERE do texto fique fora de todo
        # chunk. A conferência é por conjunto de caracteres, que é imune ao
        # lugar onde o corte caiu.
        import string
        texto = "".join(f"palavra{i} " for i in range(600))
        pedacos = ingestao.chunkear(texto, tam=300, sobre=60)
        self.assertGreater(len(pedacos), 1)

        def sem_espaco(t: str) -> str:
            return "".join(c for c in t if not c.isspace())

        juntos = "".join(sem_espaco(p) for p in pedacos)
        original = sem_espaco(texto)
        # cada caractere do original tem de aparecer no conjunto; e o
        # conjunto não pode ter caracteres que o original não tem
        self.assertEqual(set(juntos) - set(original), set(),
                         "o chunker inventou caracteres")
        faltando = [c for c in set(original) if c not in set(juntos)]
        self.assertEqual(faltando, [], f"caracteres que sumiram: {faltando}")
        # e a CONTAGEM: nenhum caractere do original pode estar ausente.
        # `Counter` pega a perda de uma ocorrência que o `set` esconde.
        from collections import Counter
        perdidas = Counter(original) - Counter(juntos)
        self.assertEqual(dict(perdidas), {},
                         f"caracteres perdidos: {dict(perdidas)}")

    def test_corta_em_separador_quando_ha(self) -> None:
        texto = ("frase curta. " * 50)
        pedacos = ingestao.chunkear(texto, tam=100, sobre=10)
        # cada chunk deve terminar num limite de frase, não no meio de palavra
        for p in pedacos[:-1]:
            self.assertTrue(p.rstrip().endswith("."), f"cortou no meio: ...{p[-20:]!r}")

    def test_corta_onde_esta_quando_nao_ha_separador(self) -> None:
        texto = "x" * 1000
        pedacos = ingestao.chunkear(texto, tam=100, sobre=10)
        self.assertGreater(len(pedacos), 1)
        self.assertTrue(all(p for p in pedacos))

    def test_texto_curto_vira_um_chunk(self) -> None:
        self.assertEqual(ingestao.chunkear("uma frase"), ["uma frase"])

    def test_texto_vazio_nao_gera_chunk(self) -> None:
        self.assertEqual(ingestao.chunkear("   \n\n  "), [])

    def test_sobreposicao_invalida_e_recusada(self) -> None:
        with self.assertRaises(ValueError):
            ingestao.chunkear("x" * 500, tam=100, sobre=100)


class TestExtracao(Base):
    def test_arquivo_de_texto_extrai(self) -> None:
        p = self.arquivo("nota.md", "# Nota\n\nO metodo Madhava usa cosseno exato.")
        t = ingestao.extrair(p)
        self.assertTrue(t.ok, t.erro)
        self.assertIn("Madhava", t.texto)

    def test_arquivo_vazio_nao_vira_memoria(self) -> None:
        p = self.arquivo("vazio.txt", "   ")
        t = ingestao.extrair(p)
        self.assertFalse(t.ok)

    def test_arquivo_inexistente_nao_estoura(self) -> None:
        t = ingestao.extrair(self.raiz / "nao-existe.pdf")
        self.assertFalse(t.ok)
        self.assertTrue(t.erro)


class TestIngestao(Base):
    def test_o_caminho_feliz_põe_no_indice_e_a_busca_acha(self) -> None:
        p = self.arquivo("contrato.md",
                         "CONTRATO DE SERVICOS\n\nO metodo Madhava prova a "
                         "exclusao com Cauchy-Schwarz. O premio e de 1.284 euros.")
        r = ingestao.ingerir(caminho=p, grupo="Contratos 2026",
                             de="admin@winnex.ai", para=["maria@cliente.com"])
        self.assertTrue(r["ok"], r.get("motivo"))
        self.assertEqual(r["chunks"], 1)

        # no diário
        d = registro.documentos("contratos-2026")
        self.assertEqual(len(d), 1)
        doc = next(iter(d.values()))
        self.assertTrue(doc.vetorizado)
        self.assertIn("maria@cliente.com", doc.para)

        # e NO ÍNDICE — a busca de verdade, que é o que o visitante usará.
        #
        # `ingestao.abrir_grupo`, e não `Store.load()` cru: o índice é
        # construído pelo encoder da stack (256 dims, `hrr_encode`), e o
        # `load` do Store tentaria BAIXAR um modelo chamado
        # "winnex-hrr-256". Medido 2026-11-23 — o teste falhava assim, e
        # qualquer leitor do grupo (consulta, painel, `--escada`) bateria no
        # mesmo erro. A porta única é a que sabe qual encoder gravou os
        # vetores.
        store = ingestao.abrir_grupo("contratos-2026")
        achado = store.search("qual o premio do contrato", k=2, prove=True)
        self.assertTrue(achado["hits"], "a busca não achou o documento ingerido")
        self.assertIn("1.284", achado["hits"][0]["text"])
        self.assertEqual(achado["scope"]["bound_violations"], 0,
                         "a garantia tem de valer para a memória do admin")

    def test_reenviar_o_mesmo_conteudo_nao_duplica(self) -> None:
        p = self.arquivo("a.md", "o mesmo conteudo de sempre sobre Madhava")
        r1 = ingestao.ingerir(caminho=p, grupo="g", de="a@x.com", para=["b@x.com"])
        r2 = ingestao.ingerir(caminho=p, grupo="g", de="a@x.com", para=["b@x.com"])
        self.assertTrue(r1["ok"] and r2["ok"])
        self.assertEqual(r2["motivo"], "já vetorizado")
        self.assertEqual(len(registro.documentos("g")), 1, "duplicou")

    def test_dois_grupos_nao_se_misturam(self) -> None:
        p = self.arquivo("x.md", "documento secreto do grupo um sobre contratos")
        q = self.arquivo("y.md", "documento do grupo dois sobre outra coisa")
        ingestao.ingerir(caminho=p, grupo="um", de="a@x.com", para=["m@x.com"])
        ingestao.ingerir(caminho=q, grupo="dois", de="a@x.com", para=["n@x.com"])

        um = ingestao.abrir_grupo("um")
        texto_um = " ".join(h["text"] for h in um.search("contratos", k=5)["hits"])
        self.assertNotIn("outra coisa", texto_um, "o grupo um viu o documento do dois")

    def test_arquivo_sem_texto_vira_falhou_e_nao_entra_no_indice(self) -> None:
        p = self.raiz / "scan.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
        r = ingestao.ingerir(caminho=p, grupo="g", de="a@x.com", para=[])
        # OU o motor achou metadados (texto) OU disse que não tem — os dois
        # são honestos. O que NÃO pode acontecer é "vetorizado" sem índice.
        doc = next(iter(registro.documentos("g").values()))
        if r["ok"]:
            self.assertTrue(doc.vetorizado)
            self.assertTrue(registro.dir_do_grupo("g").joinpath("manifest.json").is_file())
        else:
            self.assertTrue(doc.falhou, doc.estado)
            self.assertIn("falhou", doc.estado)
            # e o progresso NÃO conta como vetorizado
            self.assertEqual(registro.progresso("g")["vetorizados"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestCompactar(Base):
    """Compactar devolve espaço E mantém os vetores de quem fica.

    ── O QUE ESTES CASOS EXISTEM PARA IMPEDIR ──────────────────────────────
    `compactar` foi escrito em 2026-11-25 porque `remover` e `zerar` mudavam o
    ESCOPO e não o DISCO: medido, um livro de 384 chunks removido seguia
    ocupando 1,1 MB no índice, e nenhuma rota o tirava de lá.

    Três formas de errar, e as três passariam num teste que só contasse bytes:

      1. re-encodar os sobreviventes — paga o encoder de novo e pode devolver
         um vetor LIGEIRAMENTE diferente para o mesmo texto, que é a pior
         forma de "limpar";
      2. reconstruir com `(vecs, docs)` em vez de `(docs, vecs)` — o numpy
         aceita a comparação e o erro aparece três quadros abaixo, sem dizer
         qual argumento está trocado (medido nesta sessão);
      3. deixar um grupo de zero documentos como índice vazio, que não abre:
         `abrir_grupo` devolve um `Store` com `embedder=None`.
    """

    def _ingerir(self, nome: str, texto: str) -> str:
        p = self.raiz / nome
        p.write_text(texto, encoding="utf-8")
        r = ingestao.ingerir(caminho=p, grupo="g", de="a@x.com", para=["b@x.com"])
        self.assertTrue(r.get("ok"), r.get("motivo"))
        return r["doc"]

    def test_compactar_preserva_o_vetor_de_quem_fica(self) -> None:
        # O VETOR DE QUEM SOBREVIVE É O MESMO, BIT A BIT — não um recalculado.
        a = self._ingerir("a.md", "O prazo e de 45 dias corridos.\n")
        self._ingerir("b.md", "O valor total e de 128.400 euros.\n")
        antes = ingestao.abrir_grupo("g")
        docs_antes = {d.meta["doc"]: d.text for d in antes._read_docs()}

        registro.remover(a, de="a@x.com")
        self.assertEqual(ingestao.compactar("g")["depois"], 1)

        depois = ingestao.abrir_grupo("g")
        docs_depois = depois._read_docs()
        self.assertEqual(len(docs_depois), 1)
        # O TEXTO DO SOBREVIVENTE NÃO MUDOU — a compactação não re-encoda.
        self.assertEqual(docs_depois[0].text, docs_antes[docs_depois[0].meta["doc"]])
        # E ELE AINDA É ACHÁVEL: um índice que não busca não é um índice.
        r = depois.search("valor total do contrato", k=3)
        self.assertTrue(r.get("hits"), "o sobrevivente sumiu da busca")

    def test_compactar_grupo_vazio_remove_o_indice(self) -> None:
        # Um grupo de zero documentos é um grupo que NÃO EXISTE. Deixar um
        # `.enc` de zero linhas cria um diretório que `abrir_grupo` não abre.
        doc = self._ingerir("a.md", "conteudo qualquer\n")
        registro.remover(doc, de="a@x.com")
        d = registro.dir_do_grupo("g")
        self.assertTrue(d.exists())
        r = ingestao.compactar("g")
        self.assertEqual(r["depois"], 0)
        self.assertGreater(r["bytes_liberados"], 0)
        self.assertFalse(d.exists(), "o diretório do grupo vazio devia ter saido")

    def test_compactar_sem_removidos_nao_mexe_no_indice(self) -> None:
        # O `compactar` é idempotente e barato quando não há o que tirar:
        # reconstruir um índice sem motivo é trabalho que pode falhar.
        self._ingerir("a.md", "conteudo\n")
        r = ingestao.compactar("g")
        self.assertEqual(r["antes"], r["depois"])
        self.assertEqual(r["bytes_liberados"], 0)

    def test_compactar_grupo_sem_indice_nao_falha(self) -> None:
        # Um grupo que só existe no diário (ingestão que morreu antes de
        # gravar) não pode derrubar a rota.
        r = ingestao.compactar("nunca-existiu")
        self.assertTrue(r["ok"])
        self.assertEqual(r["antes"], 0)


class TestIdentidadeDoEncoder(Base):
    """O nome do encoder no manifest é a CHAVE que escolhe o encoder ao abrir.

    ── O DEFEITO QUE ESTE CASO TRAVA (medido 2026-11-25) ───────────────────
    `_EncoderNativo.IDENTIDADE` era `"Qwen3-Embedding-0.6B"` e o manifest
    gravava `"Qwen/Qwen3-Embedding-0.6B"` — o nome do modelo no HuggingFace,
    que é o que o `Store` escreve. As duas strings nunca casavam, então
    `abrir_grupo` caía no ramo `else` e chamava `store.load()`, que constrói o
    `Embedder` do torch.

    O custo: 3.350 ms por PRIMEIRA consulta de cada grupo, e o encoder nativo
    — que existe justamente para não pagar isso — nunca era usado. Nenhuma
    exceção, nenhum log: só lentidão. É a classe do §32, duas camadas com
    nomes diferentes para a mesma coisa.

    O TESTE NÃO MEDE TEMPO. Tempo de máquina é o teste mais frágil que existe;
    o que ele afirma é a CAUSA — que o identificador gravado no manifest é o
    mesmo que a constante do encoder. Se um dia alguém mudar um dos dois, este
    caso falha antes de a lentidão voltar.
    """

    def _ingerir_um(self, nome: str, texto: str) -> str:
        p = self.raiz / nome
        p.write_text(texto, encoding="utf-8")
        r = ingestao.ingerir(caminho=p, grupo="g", de="a@x.com", para=["b@x.com"])
        self.assertTrue(r.get("ok"), r.get("motivo"))
        return r["doc"]

    def test_o_identificador_e_o_nome_do_modelo_no_huggingface(self) -> None:
        # ── ESTE CASO AFIRMA O VALOR ABSOLUTO, E É DE PROPÓSITO ──────────
        #
        # A primeira versão comparava `manifest["model"]` com
        # `_EncoderNativo.IDENTIDADE` — e passava com o defeito E sem ele,
        # porque o manifest é GRAVADO a partir da constante. Mudar a constante
        # mudava os dois lados da igualdade; o teste media a consistência de
        # um erro consigo mesmo.
        #
        # O que importa não é "as duas strings são iguais", é que ela seja o
        # NOME QUE O `Store` GRAVA. O `Store` recebe o nome do modelo para o
        # `SentenceTransformer`, e esse nome tem dono: o repositório no
        # HuggingFace. O `Qwen/` faz parte dele.
        self.assertEqual(ingestao._EncoderNativo.IDENTIDADE,
                         "Qwen/Qwen3-Embedding-0.6B")

    def test_o_manifest_gravado_casa_com_a_constante(self) -> None:
        # A outra metade: o que o `Store` escreveu no disco tem de ser a
        # mesma string que `abrir_grupo` compara. As duas juntas fecham o
        # caminho — o valor é o certo, e o que está no disco é ele.
        self._ingerir_um("a.md", "O prazo e de 45 dias corridos.\n")
        d = registro.dir_do_grupo("g")
        man = json.loads((d / "manifest.json").read_text())
        self.assertEqual(man["model"], ingestao._EncoderNativo.IDENTIDADE)

    def test_abrir_grupo_usa_o_encoder_nativo_e_nao_o_do_torch(self) -> None:
        # A CONSEQUÊNCIA, afirmada directamente: quem abre o grupo é o
        # `_EncoderNativo`. Se `abrir_grupo` cair em `store.load()`, o
        # embedder é um `SentenceTransformer` — e é aí que os 3,3 s voltam.
        self._ingerir_um("a.md", "O prazo e de 45 dias corridos.\n")
        store = ingestao.abrir_grupo("g")
        self.assertIsInstance(store.embedder, ingestao._EncoderNativo)
