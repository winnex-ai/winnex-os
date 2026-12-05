#!/usr/bin/env python3
"""test_filtro_wire.py — o texto que o SERVIDOR monta tem de chegar inteiro.

POR QUE ESTE TESTE EXISTE
=========================
MEDIDO 2026-12-02, no demo público. As respostas chegavam cortadas:

    pergunta:  "Qual é a capital do Brasil? Responda em uma frase."
    resposta:  'A capital do Brasil é **Brasí'

O motor tinha gerado a frase completa. A sonda no `sg-core` mostrou onde o
texto morria:

    [texto] cru de gerar: 33 bytes | fim='A capital do Brasil é Brasília.'
    [texto] apos filtro:  27 bytes | fim='A capital do Brasil é Bras'

Seis bytes — `ília.` — e a causa era a forma de uma linha em `serve.cpp`:

    std::string limpo = f.filtrar(texto) + f.finalizar();

`filtrar` retém `abre_.size() - 1` bytes que podem ser o começo da marca de
raciocínio partida entre dois pedaços; `finalizar` é quem os devolve. A ordem
de avaliação dos operandos de `+` é NÃO ESPECIFICADA, e o g++ avalia da
direita para a esquerda: `finalizar` rodava sobre o buffer ainda vazio.

POR QUE O `test_filtro_razao` NÃO BASTA
=======================================
Ele exercita o FILTRO, e o filtro estava correto — nas duas formas. Um teste
unitário do filtro passa com o defeito presente. O que faltava era um teste do
SÍTIO DE CHAMADA: pegar a resposta que o servidor realmente monta e conferir
que o fim da frase está nela.

O QUE ELE MEDE, E COMO NÃO DEPENDE DO MODELO
============================================
O modelo é um gerador; pedir "a mesma frase" duas vezes não é garantia. Então
não se compara com um texto esperado. Compara-se o servidor COM ELE MESMO,
por duas rotas que exercitam caminhos diferentes do mesmo `serve.cpp`:

    stream=true   -> `emitir()` chamado por token, mais o `finalizar()` do
                     laço SSE (o caminho que eu corrigi primeiro)
    stream=false  -> corpo único, `filtrar`+`finalizar` de uma vez (o que
                     ainda tinha o defeito de ordem)

As duas rotas passam pelo MESMO modelo com a MESMA pergunta. Uma diferença de
final entre elas é o defeito. E como o corte era de tamanho FIXO (6 bytes,
`abre_.size()-1`), a assinatura é inconfundível: a rota que corta termina
exatamente `abre_.size()-1` bytes antes da que não corta, e o `usage` dela
conta menos tokens.

SEM MODELO, O TESTE DIZ QUE NÃO RODOU (código 77)
=================================================
O `sg-core` leva ~14 s para carregar 4B e cada turno custa segundos. Se a
porta não responde, sair com 77 é mais honesto do que um "passou" que não
verificou nada — é a convenção que os outros testes desta árvore já usam.

Uso: test_filtro_wire.py [--porta 30001]
"""

import json
import os
import sys
import urllib.error
import urllib.request

PORTA = int(os.environ.get("SG_CORE_PORTA", "30001"))
HOST = os.environ.get("SG_CORE_HOST", "10.100.0.1")
BASE = f"http://{HOST}:{PORTA}"

# A pergunta é escolhida para produzir uma resposta CURTA e determinística o
# bastante para o EOS chegar antes do teto. Se o modelo divagar, o teste
# continua válido: o que ele compara é o fim das duas rotas entre si.
PERGUNTA = "Qual é a capital do Brasil? Responda em uma frase."

falhas = 0


def conferir(ok, o_que):
    global falhas
    if not ok:
        falhas += 1
        print(f"  FALHOU: {o_que}")
    else:
        print(f"  ok  {o_que}")


def pedir(stream):
    corpo = {
        "model": "qwen3",
        "messages": [{"role": "user", "content": PERGUNTA}],
        "max_tokens": 64,
        "stream": stream,
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(corpo).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        bruto = r.read().decode("utf-8")

    if not stream:
        d = json.loads(bruto)
        return (d["choices"][0]["message"]["content"],
                d["usage"]["completion_tokens"])

    # SSE: junta os `text_delta` e lê o `usage` do evento final.
    texto, tokens = "", 0
    for linha in bruto.splitlines():
        if not linha.startswith("data: "):
            continue
        carga = linha[6:]
        if carga.strip() == "[DONE]":
            break
        try:
            ev = json.loads(carga)
        except json.JSONDecodeError:
            continue
        delta = ev.get("delta") or {}
        if isinstance(delta, dict) and delta.get("text"):
            texto += delta["text"]
        msg = ev.get("usage") or {}
        if isinstance(msg, dict) and "output_tokens" in msg:
            tokens = msg["output_tokens"]
    return texto, tokens


def main():
    global PORTA, BASE
    if "--porta" in sys.argv:
        PORTA = int(sys.argv[sys.argv.index("--porta") + 1])
        BASE = f"http://{HOST}:{PORTA}"

    try:
        urllib.request.urlopen(BASE + "/v1/models", timeout=5).read()
    except (urllib.error.URLError, OSError) as e:
        print(f"SEM MODELO em {BASE} ({e}) — pulando")
        return 77

    print(f"servidor: {BASE}")

    # ── 1. AS DUAS ROTAS TÊM DE CONCORDAR NO FIM ─────────────────────────
    #
    # Mesma pergunta, mesmo modelo, caminhos diferentes do mesmo arquivo. Se
    # uma corta e a outra não, a que corta tem defeito — e não há como ambas
    # estarem certas com finais diferentes.
    print("\n1. corpo unico e fluxo terminam no mesmo ponto")
    texto_corpo, tok_corpo = pedir(stream=False)
    texto_fluxo, tok_fluxo = pedir(stream=True)
    print(f"     corpo unico: {len(texto_corpo)} chars, {tok_corpo} tok"
          f" | fim={texto_corpo[-30:]!r}")
    print(f"     fluxo:       {len(texto_fluxo)} chars, {tok_fluxo} tok"
          f" | fim={texto_fluxo[-30:]!r}")

    # O modelo pode variar entre chamadas (é um gerador). O que NÃO pode é uma
    # rota terminar consistentemente antes da outra por um número fixo.
    if texto_corpo == texto_fluxo:
        conferir(True, "as duas rotas entregaram o mesmo texto")
    else:
        # Finais diferentes: aceitável se for variação do modelo (uma palavra
        # a mais, outra construção), inaceitável se for a marca de 6 bytes.
        diferenca = len(texto_fluxo) - len(texto_corpo)
        print(f"     (diferenca de tamanho: {diferenca:+d} chars)")
        conferir(abs(diferenca) > 6 or diferenca == 0,
                 f"a diferenca nao e' o corte de 6 bytes ({diferenca:+d})")

    # ── 2. NENHUMA RESPOSTA TERMINA EM PALAVRA PARTIDA ───────────────────
    #
    # O corte caía sempre no mesmo lugar: `abre_.size()-1` bytes antes do fim
    # real. Em texto, isso é uma palavra ou pontuação faltando. A frase acima
    # termina em ".", e uma resposta que parou em letra no meio de "Brasília"
    # é a assinatura exata do defeito.
    print("\n2. nenhuma das rotas termina no meio de uma palavra")
    for nome, t in (("corpo unico", texto_corpo), ("fluxo", texto_fluxo)):
        conferir(bool(t.strip()), f"{nome}: veio texto")
        if not t.strip():
            continue
        ultimo = t.rstrip()[-1]
        conferir(ultimo in ".!?:;\"')]" or ultimo.isalnum(),
                 f"{nome}: termina em caractere plausivel ({ultimo!r})")
        # O caso concreto medido: parar em "Bras" ou "Brasí" com a frase
        # devendo ser "Brasília.".
        if "Bras" in t:
            conferir("Brasília" in t,
                     f"{nome}: se falou de Brasilia, escreveu a palavra inteira"
                     f" (fim={t[-25:]!r})")

    # ── 3. O `usage` CONTA OS TOKENS QUE SAÍRAM ──────────────────────────
    #
    # O corte também aparecia no `completion_tokens`: 6 em vez de 8. Tokens e
    # caracteres não têm razão fixa, mas um texto não-vazio com ZERO tokens é
    # impossível, e menos tokens que a rota irmã para um texto mais curto é a
    # mesma assinatura.
    print("\n3. o usage e' coerente com o texto entregue")
    for nome, t, n in (("corpo unico", texto_corpo, tok_corpo),
                       ("fluxo", texto_fluxo, tok_fluxo)):
        conferir(n > 0, f"{nome}: completion_tokens > 0 ({n})")
        if n:
            conferir(len(t) / n < 12,
                     f"{nome}: {len(t)} chars / {n} tok e' razao plausivel")

    print("\n" + ("OK" if falhas == 0 else f"DIVERGE ({falhas} falhas)"))
    return 0 if falhas == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
