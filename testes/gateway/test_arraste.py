#!/usr/bin/env python3
"""test_arraste.py — o arraste de arquivo chega ao `drop`, e o scroll respeita.

POR QUE ESTE TESTE EXISTE
=========================
Dois defeitos relatados em 2026-11-25, e os dois eram SILENCIOSOS:

1. "o frontend não está anexando arquivos por arraste". O `drop` chamava
   `aceitarArquivos` — o que falhava era o `preventDefault` do `dragover`,
   cuja condição comparava `ev === "dragleave"`, onde `ev` é a STRING do
   laço `forEach` e não o evento do DOM. A comparação nunca era verdadeira
   para o `drop`, o navegador seguia o comportamento padrão e ABRIA o
   arquivo numa aba nova.

2. "o frontend arrasta para baixo quando está fazendo stream". O
   `scrollToEnd` era `main.scrollTop = scrollHeight` chamado a cada bloco de
   texto, e o stream chega a cada poucas centenas de milissegundos. Quem
   rolava para cima para reler era puxado de volta no bloco seguinte.

Nenhum dos dois quebra build, teste ou serviço. Os dois só aparecem com um
navegador e um dedo.

O QUE É AFIRMADO
----------------
  1. o `dragover` do formulário chama `preventDefault` — sem isso o `drop`
     não é autorizado pelo navegador;
  2. nenhuma condição de `drag*` compara a STRING do laço com o tipo do
     evento (`ev === "dragleave"` foi o defeito);
  3. o `drop` entrega os arquivos a `aceitarArquivos`;
  4. o `scrollToEnd` consulta a posição antes de arrastar;
  5. há um caminho que FORÇA o fim, para o envio e a abertura de conversa.

COMO ELE OLHA O CÓDIGO
----------------------
Lê o HTML SERVIDO (as duas fontes: `demo.html` e o `STREAM_JS` embutido), e
não o fonte — é a §36.8 aplicada: medir o artefato, não a receita.

BSL 1.1 | pay@winnex.ai
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
GATEWAY = RAIZ / "gateway" / "gateway.py"
PAGINA = RAIZ / "gateway" / "static" / "demo.html"


def _ui() -> str:
    """O que o navegador recebe: a página + o `STREAM_JS` injetado."""
    base = PAGINA.read_text(encoding="utf-8")
    fonte = GATEWAY.read_text(encoding="utf-8")
    m = re.search(r'^STREAM_JS\s*=\s*r"""(.*?)^"""', fonte, re.S | re.M)
    return base + ("\n" + m.group(1) if m else "")


class TestArraste(unittest.TestCase):
    def test_o_dragover_do_formulario_chama_preventDefault(self) -> None:
        # SEM ISTO O DROP NÃO EXISTE. O navegador só entrega o arquivo se o
        # `dragover` disser que o alvo o aceita; sem o `preventDefault` ele
        # abre o arquivo numa aba nova.
        ui = _ui()
        marca = 'form.addEventListener("dragover", function (e) {'
        self.assertIn(marca, ui, "o formulário não escuta dragover")
        # O CORPO VAI ATÉ O `});` QUE FECHA ESTE LISTENER — pegar até o
        # próximo `function` cortava na primeira função aninhada e o teste
        # lia uma assinatura sem corpo.
        bloco = ui[ui.index(marca) + len(marca):]
        fim = bloco.index("\n      });")
        self.assertIn("preventDefault", bloco[:fim],
                      "o dragover do formulário não autoriza o drop")

    def test_nenhuma_condicao_compara_a_string_do_laco(self) -> None:
        # O DEFEITO EXATO: `if (ev === "dragleave" && ...)`, onde `ev` é o
        # nome do evento no `forEach` e `e` é o evento do DOM. Casava por
        # acidente com a string, nunca com o evento.
        #
        # O TESTE IGNORA COMENTÁRIO, e isso foi medido: a primeira versão
        # acusou duas ocorrências que eram o COMENTÁRIO que explica o
        # defeito. Um teste que proíbe citar o defeito impede documentá-lo.
        ui = _ui()
        codigo = "\n".join(
            linha for linha in ui.splitlines()
            if not linha.lstrip().startswith(("//", "*", "/*"))
        )
        ruim = re.findall(r'\bev\s*===\s*"(drag\w+|drop)"', codigo)
        self.assertEqual(ruim, [],
                         f"condição comparando a string do laço: {ruim}")

    def test_o_drop_entrega_os_arquivos(self) -> None:
        ui = _ui()
        self.assertIn("aceitarArquivos(e.dataTransfer.files)", ui,
                      "o drop não entrega os arquivos ao compositor")

    def test_dragenter_e_dragleave_sao_contados(self) -> None:
        # `dragenter`/`dragleave` disparam ao passar por CADA filho. Sem
        # contador, sair do campo de texto para o botão apaga a classe.
        ui = _ui()
        self.assertIn("profundidade", ui,
                      "sem contador de profundidade, a classe pisca nos filhos")


class TestScroll(unittest.TestCase):
    def test_scrollToEnd_consulta_a_posicao(self) -> None:
        ui = _ui()
        m = re.search(r"function scrollToEnd\([^)]*\)\s*\{(.*?)\n\}", ui, re.S)
        self.assertIsNotNone(m, "scrollToEnd não encontrada")
        corpo = m.group(1)
        # A GUARDA: sair cedo quando o visitante não está no fim.
        self.assertIn("estaNoFim", corpo,
                      "scrollToEnd arrasta sem olhar onde o visitante está")

    def test_ha_um_caminho_que_forca_o_fim(self) -> None:
        # Enviar uma pergunta e abrir uma conversa são gestos deliberados: o
        # visitante QUER o fim. Um `scrollToEnd` que nunca arrasta deixaria a
        # pergunta nova fora da tela.
        ui = _ui()
        self.assertGreaterEqual(ui.count("scrollToEnd(true)"), 2,
                                "faltou forçar o fim no envio e ao abrir a conversa")

    def test_a_folga_existe_e_e_pequena(self) -> None:
        ui = _ui()
        m = re.search(r"FOLGA_DO_FIM\s*=\s*(\d+)", ui)
        self.assertIsNotNone(m, "FOLGA_DO_FIM não definida")
        folga = int(m.group(1))
        # Grande demais arrastaria quem está lendo; zero brigaria com o
        # arredondamento de `scrollHeight`.
        self.assertGreater(folga, 0)
        self.assertLessEqual(folga, 300)


class TestIndicadorDeAba(unittest.TestCase):
    def test_a_aba_marca_quando_trabalha(self) -> None:
        ui = _ui()
        self.assertIn("WNNEX_ABA_TRABALHANDO", ui)
        self.assertIn("trabalhando", ui, "falta a classe que pinta a aba")
        # E o desenho: um pulso, declarado no CSS.
        self.assertIn("aba-pulso", ui, "falta a animação do indicador")

    def test_o_indicador_respeita_menos_movimento(self) -> None:
        # Quem pediu `prefers-reduced-motion` recebe um anel fixo: o sinal
        # continua, a animação não.
        ui = _ui()
        self.assertIn("prefers-reduced-motion", ui)


class TestIcones(unittest.TestCase):
    def test_as_acoes_sao_icones_com_rotulo_acessivel(self) -> None:
        ui = _ui()
        # SVG no botão, e `aria-label` porque um ícone sozinho não é
        # anunciável por leitor de tela.
        self.assertIn("ICONES", ui)
        self.assertIn("aria-label", ui)
        for chave in ("copiar", "regenerar", "editar", "excluir"):
            self.assertIn(chave + ":", ui, f"falta o ícone de {chave}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
