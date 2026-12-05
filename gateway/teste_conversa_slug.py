#!/usr/bin/env python3
"""O endereço de uma seção da conversa: o slug e o nome.

O QUE ESTE TESTE PROTEGE
------------------------
O visitante pediu dois nomes por seção do chat:

  · um TOKEN no caminho, para a seção ter endereço próprio
    (`/demo/9d32ca3d-1a21-408e-851d-17446de9ce87`);
  · um NOME que diga o assunto daquela seção.

As duas coisas são fáceis de escrever e fáceis de escrever erradas:

  · um id que muda a cada leitura não é endereço, é sorteio;
  · um id que colide entre contas é vazamento;
  · um título cortado no meio da palavra é o mesmo defeito das palavras
    embaralhadas (§191), em escala menor — `Integração` -> `Integr`.

Por isso o teste cobre o id (estabilidade, unicidade, não-colisão entre
contas) e o título (primeira frase, fronteira de palavra, marcas removidas).

Uso: python3 gateway/teste_conversa_slug.py
"""

import json
import sys
import tempfile
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gateway  # noqa: E402

falhas = 0


def conferir(ok, o_que):
    global falhas
    if not ok:
        falhas += 1
        print(f"FALHOU: {o_que}")


# ── O TÍTULO ─────────────────────────────────────────────────────────────
def teste_titulos():
    casos = [
        # (pergunta, esperado)
        ("O que é o Gmail? Explique com tópicos.",
         "O que é o Gmail"),
        # Markdown e chat template não são assunto.
        ("### resuma isso", "resuma isso"),
        ("<|im_start|>resuma isso", "resuma isso"),
        # Vazio tem de dizer algo, não devolver string vazia.
        ("", "seção sem pergunta"),
        ("   ", "seção sem pergunta"),
        # Ponto em decimal NÃO encerra a frase.
        ("Compare 2.5 com 3.5 na prática", "Compare 2.5 com 3.5 na prática"),
    ]
    for pergunta, esperado in casos:
        obtido = gateway.titulo_da_secao(pergunta)
        conferir(obtido == esperado,
                 f"titulo({pergunta!r}) = {obtido!r}, esperado {esperado!r}")

    # ── O CORTE TEM DE SER EM FRONTEIRA DE PALAVRA ───────────────────────
    #
    # A pergunta é maior que TITULO_MAX_CHARS; o título não pode terminar no
    # meio de uma palavra. O teste não fixa QUAL palavra é a última — fixa a
    # propriedade: o texto antes do "…" é prefixo da pergunta e termina numa
    # fronteira de palavra.
    longa = ("Explique detalhadamente como funciona a integração contínua "
             "com os servidores de produção e os bancos de dados")
    titulo = gateway.titulo_da_secao(longa)
    conferir(len(titulo) <= gateway.TITULO_MAX_CHARS + 1,
             f"titulo longo cabe no teto ({len(titulo)} chars)")
    conferir(titulo.endswith("…"), "titulo longo e' marcado com reticencias")
    corpo = titulo.rstrip("…").rstrip()
    conferir(longa.startswith(corpo),
             "o corpo do titulo e' prefixo da pergunta (nao inventou texto)")
    # A última palavra do corpo tem de estar inteira: se o corte tivesse
    # partido uma palavra, `longa` teria mais letras logo depois do corpo.
    depois = longa[len(corpo):len(corpo) + 1]
    conferir(depois == "" or depois == " ",
             f"o corte nao partiu palavra (proximo char = {depois!r})")


# ── O ID ─────────────────────────────────────────────────────────────────
def teste_id_estavel(tmp: Path):
    original = gateway.WINNEX_SESSOES_DIR
    gateway.WINNEX_SESSOES_DIR = tmp
    try:
        sessao = tmp / "conv-aaaa"
        sessao.mkdir(parents=True)

        a = gateway.conversa_id(sessao)
        b = gateway.conversa_id(sessao)
        conferir(a is not None, "conversa_id devolve id")
        conferir(a == b, f"o id e' ESTAVEL entre leituras ({a} vs {b})")
        conferir(len(a) <= 64, "o id cabe no limite de 64 do resolvedor")
        # Forma de UUID: 8-4-4-4-12. O visitante pediu exatamente este formato.
        partes = a.split("-")
        conferir([len(p) for p in partes] == [8, 4, 4, 4, 12],
                 f"o id tem forma de UUID ({a})")

        # ── DUAS PASTAS, DOIS IDs ────────────────────────────────────────
        outra = tmp / "conv-bbbb"
        outra.mkdir(parents=True)
        c = gateway.conversa_id(outra)
        conferir(c != a, "conversas diferentes tem ids diferentes")

        # ── RESOLVE DE VOLTA ─────────────────────────────────────────────
        conferir(gateway.sessao_por_conversa_id(a) == sessao,
                 "sessao_por_conversa_id encontra a pasta do id")
        conferir(gateway.sessao_por_conversa_id("nao-existe") is None,
                 "id desconhecido devolve None")
        conferir(gateway.sessao_por_conversa_id("") is None,
                 "id vazio devolve None")
        conferir(gateway.sessao_por_conversa_id("x" * 200) is None,
                 "id absurdamente longo e' recusado sem varrer o disco")

        # ── SEM SESSÃO NÃO HÁ LINK ───────────────────────────────────────
        conferir(gateway.conversa_id(None) is None,
                 "sessao None devolve None (nunca link vazio)")

        # ── O ID NÃO CARREGA A CONTA ─────────────────────────────────────
        #
        # A pasta é `conv-<sha256(email + \x00 + conversa)>`. O id público não
        # pode conter esse hash: se contivesse, um id vazado identificaria a
        # conta sem precisar de mais nada.
        h = sessao.name[len("conv-"):]
        conferir(h not in a, "o id publico nao embute o hash da sessao")
    finally:
        gateway.WINNEX_SESSOES_DIR = original


# ── AS SEÇÕES ────────────────────────────────────────────────────────────
def teste_secoes(tmp: Path):
    original = gateway.WINNEX_SESSOES_DIR
    gateway.WINNEX_SESSOES_DIR = tmp
    try:
        sessao = tmp / "conv-cccc"
        sessao.mkdir(parents=True)
        # `ler_historico` lê `historico.jsonl`; gravamos no formato que ele
        # espera (um JSON por linha, com `q` e `a`).
        linhas = [
            {"q": "O que é o Gmail?", "a": "É um serviço de e-mail."},
            {"q": "Como anexar um arquivo?", "a": "Pelo botão de anexo."},
            {"q": "O que é o Gmail?", "a": "Pergunta repetida."},
        ]
        with open(sessao / "historico.jsonl", "w", encoding="utf-8") as fh:
            for l in linhas:
                fh.write(json.dumps(l, ensure_ascii=False) + "\n")

        secoes = gateway.secoes_da_conversa(sessao)
        conferir(len(secoes) == 3, f"tres turnos viram tres secoes ({len(secoes)})")
        for i, s in enumerate(secoes):
            conferir(s["indice"] == i + 1, "o indice e' 1-based e ordenado")
            conferir(s["titulo"], f"a secao {i+1} tem nome")
            conferir(s["pergunta"] == linhas[i]["q"], "a pergunta vai junto")
            conferir(s["resposta"] == linhas[i]["a"], "a resposta vai junto")
            conferir(s["secao"].startswith(f"s{i+1}-"),
                     f"o slug da secao {i+1} comeca com o indice")

        # ── O SLUG É ÚNICO MESMO COM PERGUNTA REPETIDA ───────────────────
        #
        # O índice sozinho bastaria aqui, mas ele muda se um turno for
        # apagado. O digest sozinho colidiria: as seções 1 e 3 têm a MESMA
        # pergunta. Os dois juntos têm de dar slugs distintos.
        slugs = [s["secao"] for s in secoes]
        conferir(len(set(slugs)) == len(slugs),
                 f"slugs unicos mesmo com pergunta repetida: {slugs}")
        conferir(secoes[0]["secao"].split("-", 1)[1] ==
                 secoes[2]["secao"].split("-", 1)[1],
                 "pergunta identica produz o mesmo digest (o indice diferencia)")

        # ── O MESMO DIGEST PARA A MESMA PERGUNTA, SEMPRE ─────────────────
        #
        # Estabilidade: reler a conversa não pode mudar os endereços.
        denovo = gateway.secoes_da_conversa(sessao)
        conferir([s["secao"] for s in denovo] == slugs,
                 "os slugs nao mudam entre leituras")

        # ── CONVERSA VAZIA NÃO É ERRO ────────────────────────────────────
        conferir(gateway.secoes_da_conversa(None) == [],
                 "sessao None devolve lista vazia")
        vazia = tmp / "conv-dddd"
        vazia.mkdir(parents=True)
        conferir(gateway.secoes_da_conversa(vazia) == [],
                 "conversa sem historico devolve lista vazia")
    finally:
        gateway.WINNEX_SESSOES_DIR = original


def main():
    print("=== titulos ===")
    teste_titulos()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        print("=== ids ===")
        teste_id_estavel(tmp)
        print("=== secoes ===")
        teste_secoes(tmp)
    print("OK" if falhas == 0 else f"DIVERGE ({falhas} falhas)")
    return 0 if falhas == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
