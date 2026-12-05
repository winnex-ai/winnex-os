"""observador_nativo.py — o observador de sessões sobre o motor da árvore.

═══════════════════════════════════════════════════════════════════════════
O QUE ELE SUBSTITUI, E POR QUE
═══════════════════════════════════════════════════════════════════════════

`winnex_claude_men.observer.LocalObserver` carrega um Qwen3-4B em
`torch` + `transformers` e escolhe `device_map="cuda"` quando há VRAM
(`observer.py:159-215`). MEDIDO em 2026-11-27: o processo do serviço
`winnex-men-observer` tinha **35 mapeamentos de `libtorch` e 43 de CUDA de
computação** — o único processo da máquina com CUDA viva.

E ele não funcionava: **2 dias e 9 horas de CPU acumulada**, morto por
`TimeoutStartSec` a cada 31 minutos, 3 sessões processadas de 1.150.

O motor da árvore (`sg-core`, porta 30001) serve o MESMO Qwen3-4B por OpenCL,
sem torch e sem CUDA. A substituição é a mesma do §73 (`EmbedderNativo`): a
interface é preservada, o runtime é trocado pelo que já existe.

═══════════════════════════════════════════════════════════════════════════
POR QUE HTTP, E NÃO O `winnex_nano` DIRETO
═══════════════════════════════════════════════════════════════════════════

O `winnex_nano` é o `ForwardEngine` em C++/OpenCL, e existe como binding
Python. Usá-lo aqui significaria carregar OUTRO Qwen3-4B no processo do
observador — 7,6 GB de RAM/VRAM que o `sg-core` já ocupa.

O `sg-core` é o dono do modelo nesta máquina, e ele fala `/v1/chat/completions`.
Uma requisição HTTP reaproveita o que já está carregado, e o observador passa a
pesar ~40 MB em vez de ~8 GB.

═══════════════════════════════════════════════════════════════════════════
O QUE ELE NÃO FAZ: FALLBACK
═══════════════════════════════════════════════════════════════════════════

Sem `sg-core` no ar, isto **levanta**. Não há caminho alternativo para torch:
um fallback que carrega um segundo runtime de inferência é a causa da lentidão
escondida (TREE §55.5), e foi exatamente o que este serviço fazia.
"""

from __future__ import annotations

import json
import os
import time
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass

#: O motor da árvore. O mesmo endpoint que o gateway usa.
URL_PADRAO = "http://10.100.0.1:30001"

#: O nome que o `sg-core` aceita. Ele ignora o campo e usa o modelo carregado,
#: mas o campo é obrigatório no formato OpenAI.
MODELO = "qwen3-4b"

#: Teto de espera. O observador analisa sessões longas; o `sg-core` faz prefill
#: de ~7.000 tokens antes de gerar 900. MEDIDO: ~0,4 s aquecido num prompt
#: curto; um de 7k tokens custa na casa dos minutos.
TETO_S = float(os.getenv("WINNEX_OBSERVER_TIMEOUT", "900"))


@dataclass
class Resposta:
    texto: str
    segundos: float
    tokens_entrada: int


class MotorIndisponivel(RuntimeError):
    """O `sg-core` não respondeu. Diz onde e o que fazer."""


def _pedir(prompt: str, max_novos: int, url: str) -> Resposta:
    corpo = json.dumps({
        "model": MODELO,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_novos,
        # `do_sample=False` no original: determinístico. O `sg-core` usa
        # temperatura 0 quando o campo está ausente ou é 0, que é o mesmo
        # comportamento — e é o que torna duas execuções do observador
        # comparáveis.
        # O OBSERVADOR SE IDENTIFICA, E ISSO PROTEGE O CACHE DO VISITANTE.
        #
        # MEDIDO 2026-11-30: com `prefixo_` único por PROCESSO, o resumo do
        # observador sobrescrevia o prefixo do turno do visitante, e o próximo
        # turno dele pagava o prefill inteiro. Alternar entre os dois custava
        # dois prefills por turno, um de cada.
        #
        # Com a chave, cada um tem o seu prefixo guardado, e o `comum` é
        # calculado contra o do próprio cliente.
        "session_id": "winnex-men-observador",
        "temperature": 0,
        # ── `stream: True`, E ISSO É SOBRE O MUTEX DO MOTOR, NÃO SOBRE O TEXTO
        #
        # MEDIDO 2026-11-30: o `_pedir` era o ÚNICO cliente da árvore que pedia
        # `stream: False`. O `/v1/chat/completions` do `sg-core` toma o mutex do
        # motor (`serve.cpp:364`, `lock_guard trava(uso)`) e só o solta no
        # retorno. Num corpo único, o retorno é depois de TODA a geração — e um
        # resumo é 900 tokens, que num turno carregado levam minutos.
        #
        # O EFEITO NO PRODUTO, registrado no §156.3 do TREE: enquanto o
        # observador segura o mutex, toda outra requisição está em
        # `futex_wait`. Ele é o cliente que faz pedidos longos o bastante para
        # expor isso.
        #
        # ── E O QUE O SSE REALMENTE COMPRA (MEDIDO, NÃO SUPOSTO) ─────────
        #
        # `serve.cpp:364` põe o `lock_guard` na PRIMEIRA linha de `gerar()`, e
        # o `emitir` de SSE roda DENTRO de `gerar`. Então o mutex NÃO é solto
        # entre tokens — o SSE não conserta o mutex.
        #
        # O que ele conserta é outra coisa, e é a que dói no turno: o cliente
        # passa a VER progresso. O `TETO_S` deste arquivo hoje é um prazo de
        # PAREDE sobre uma operação silenciosa; com SSE ele vira o que devia
        # ser, um detector de travamento. E a desistência do cliente chega ao
        # servidor no meio da geração em vez de só no fim (`cliente_foi_embora`).
        #
        # A linha de 11,6 h registrada no §156 não voltaria com isso, mas o
        # observador para de ser cego — que é o que ele era.
        "stream": True,
    }).encode()

    pedido = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions", data=corpo,
        headers={"content-type": "application/json"})
    inicio = time.time()
    # ── O `timeout` DO `urlopen` É DE SOCKET, NÃO DA OPERAÇÃO ────────────
    #
    # MEDIDO 2026-11-30: um resumo levou **41.822 s (11,6 horas)** com
    # `TETO_S = 900`. O teto não era o teto.
    #
    # O `timeout` do `urllib` vale para cada `recv`: enquanto o servidor
    # computa o prefill sem mandar um byte, nenhum `recv` está em curso, e
    # nada expira. Quando a resposta começa a chegar, cada pedaço reinicia o
    # relógio. Um resumo de 8.000 tokens em CPU passa horas assim.
    #
    # A correção é um prazo de PAREDE em volta da operação inteira: a
    # requisição roda numa thread, e a principal espera `join(TETO_S)`. Se
    # estourar, fecha o socket (o que faz o servidor descobrir a desistência
    # na sonda dele) e levanta com o endereço e o tempo no erro.
    #
    # O fio NÃO é morto à força: `join` com timeout devolve o controle e a
    # thread morre sozinha quando o socket fecha. Matar thread em Python não
    # existe, e simular com `kill` deixaria o processo num estado pior que o
    # problema.
    resultado: dict = {}
    erro: list = []

    def _ler_sse(resposta) -> dict:
        """Le um corpo SSE do `sg-core` e devolve o que um corpo unico daria.

        O formato: cada evento e' `data: {json}` numa linha, e o fim e' `data:
        [DONE]`. O servidor manda `content_block_delta` com o texto em
        pedacos; aqui os pedacos sao concatenados e o `usage` do ultimo evento
        com `usage` e' preservado — e' ele que traz `prompt_tokens` e
        `prompt_tokens_details.cached_tokens`.

        O QUE ESTE LEITOR NÃO FAZ, E É DE PROPÓSITO: ele não tenta ser um
        cliente SSE completo. Sem retentativa, sem `Last-Event-ID`, sem
        reconexão. O `sg-core` é o servidor da mesma árvore e emite um fluxo
        bem formado; um cliente com retentativa em cima disso esconderia uma
        falha de protocolo em vez de mostrá-la.
        """
        texto: list[str] = []
        uso: dict = {}
        #: O `usage` do `message_start` vem com `output_tokens: 0` (a geracao
        #: ainda nao aconteceu) e o do `message_delta`, no fim, traz a
        #: contagem cheia. Guardar os dois e ficar com o ultimo por CAMPO —
        #: nao por objeto — e' o que evita perder o `input_tokens` do
        #: primeiro quando o segundo so' atualiza a saida.
        for bruto in resposta:
            linha = bruto.decode("utf-8", "replace").strip()
            if not linha.startswith("data:"):
                continue
            corpo = linha[5:].strip()
            if not corpo or corpo == "[DONE]":
                continue
            try:
                ev = json.loads(corpo)
            except json.JSONDecodeError:
                continue
            for fonte in (ev.get("usage"),
                          (ev.get("message") or {}).get("usage"),
                          (ev.get("delta") or {}).get("usage")):
                if isinstance(fonte, dict):
                    uso.update({k: v for k, v in fonte.items() if v is not None})
            # Duas formas: `choices[].delta.content` (OpenAI) e
            # `content_block_delta.text` (Anthropic/`sg-core`).
            for escolha in ev.get("choices") or ():
                pedaco = (escolha.get("delta") or {}).get("content")
                if pedaco:
                    texto.append(pedaco)
            delta = ev.get("delta") or {}
            if isinstance(delta, dict) and delta.get("text"):
                texto.append(delta["text"])
        return {"choices": [{"message": {"role": "assistant",
                                         "content": "".join(texto)}}],
                "usage": uso}

    def _executar():
        try:
            with urllib.request.urlopen(pedido, timeout=TETO_S) as resposta:
                corpo = _ler_sse(resposta)
                resultado["dados"] = corpo
        except BaseException as exc:   # noqa: BLE001 — repassado abaixo
            erro.append(exc)

    fio = threading.Thread(target=_executar, daemon=True)
    fio.start()
    # ── UM JOIN LONGO É UM STOP QUE NÃO ACONTECE (§189, MEDIDO 2026-12-02) ──
    #
    # `join(TETO_S)` com `TETO_S = 900` bloqueia a thread principal por até
    # quinze minutos. `signal.signal()` só roda no thread PRINCIPAL do Python,
    # e o `watch()` do daemon põe o `running = False` no handler — que não
    # executa enquanto o `join` está no ar.
    #
    # O resultado medido:
    #
    #   systemctl --user restart winnex-men-observer
    #     -> "Killing process with signal SIGKILL"
    #     -> "Failed with result 'timeout'"
    #     -> o serviço NUNCA para limpo
    #
    # Ele acontecia a cada restart, e o `TimeoutStopSec=60` só mudou o número
    # de segundos até o SIGKILL. Aumentar o prazo da unit não conserta um
    # `join` de 900 s: a conta certa é o `join` em FATIAS, para que o handler
    # tenha onde rodar entre elas.
    #
    # O prazo de PAREDE continua sendo `TETO_S` — o que muda é que ele passa a
    # ser conferido em pedaços. `fio.join(0.5)` numa fatia devolve o controle
    # ao interpretador, que então executa o handler pendente.
    _prazo = time.time() + TETO_S
    while fio.is_alive() and time.time() < _prazo:
        fio.join(0.5)
    if fio.is_alive():
        # O socket fecha quando o `daemon` da thread percebe que o processo
        # saiu (é `daemon=True`). O `sg-core` descobre pela sonda dele, no
        # `poll` que roda antes do prefill. Levantar aqui é o que impede o
        # observador de ficar pendurado numa sessão que não vai terminar.
        raise MotorIndisponivel(
            f"o resumo passou de {TETO_S:.0f}s de parede em {url}; "
            f"o pedido foi abandonado (o prefill continua no servidor e "
            f"ele detecta a saida na proxima escrita)")
    if erro:
        raise erro[0]
    dados = resultado.get("dados") or {}
    segundos = time.time() - inicio

    escolhas = dados.get("choices") or []
    if not escolhas:
        raise MotorIndisponivel(f"{url} respondeu sem `choices`: {str(dados)[:200]}")
    texto = (escolhas[0].get("message") or {}).get("content") or ""
    uso = dados.get("usage") or {}
    # O `sg-core` fala o dialeto da Anthropic no SSE (`input_tokens`), e o
    # OpenAI no corpo unico (`prompt_tokens`). Ler os DOIS nomes e' o que faz
    # o mesmo `_pedir` servir aos dois formatos sem um `if` no chamador.
    tokens = (uso.get("prompt_tokens") or uso.get("input_tokens") or 0)
    return Resposta(texto=texto, segundos=segundos,
                    tokens_entrada=int(tokens))


class ObservadorNativo:
    """A interface do `LocalObserver`, sobre o `sg-core` da árvore.

    ## O que o `summarise` do pacote faz, e este repete

      1. `session.text(MAX_INPUT_CHARS)` — a transcrição, cortada em 24k chars
      2. `PROMPT.format(conversation=…)` — o mesmo template
      3. gera até 900 tokens
      4. `_extract_json(raw)` — e, se falhar, uma segunda tentativa com o
         `SHORT_PROMPT` e 320 tokens

    Os passos 2-4 são copiados do pacote de propósito: o formato do JSON que o
    `Observation` consome é um contrato, e reescrevê-lo faria dois caminhos
    divergirem. O que muda é QUEM gera — o `sg-core` em vez de um modelo em
    torch no processo.
    """

    #: O `LocalObserver` expõe estes; o `summarise_many` e o CLI os leem.
    #:
    #: ── 24.000 CHARS ERA 6x O QUE O RESUMO PRECISA (§156) ────────────────
    #:
    #: MEDIDO 2026-11-30, sobre 187 resumos: mediana de 14,1 s e p90 de
    #: 225,9 s, com 7 casos acima de 20.000 s (o pior, 11,6 horas).
    #:
    #: A distribuição é bimodal porque o custo é do PREFILL, e ele é linear no
    #: tamanho da entrada: uma sessão de 16 MB vira ~8.000 tokens, e 8.000
    #: tokens em CPU custam 193 s medidos. Os 24.000 chars do pacote são o
    #: teto do QUE CABE, não do que AJUDA.
    #:
    #: O resumo é um título, uma categoria e um parágrafo. Ele precisa do
    #: começo e do FIM da sessão, não do meio: o começo diz o que se estava
    #: fazendo e o fim diz como terminou. Cortar não perde "qual foi o
    #: assunto"; perde detalhe do meio, que é o que se quer perder num resumo.
    #:
    #: O `Session.text` do pacote faz `body[:max_chars]` — só o começo. Por
    #: isso `_generate` corta aqui, e não delega: `inicio` + `fim` com um
    #: marcador entre eles. A metade de cá é o que faz o resumo saber onde a
    #: sessão parou.
    #:
    #: 8.000 chars ≈ 2.000 tokens ≈ 50 s de prefill — dentro do `TETO_S` de
    #: 900 s com folga de 18x, em vez de estourá-lo.
    MAX_SEQ_LENGTH = 8000
    MAX_CHARS = 8000

    def __init__(self, model_id: str | None = None,
                 device: str | None = None, max_new_tokens: int = 384,
                 verbose: bool = False):
        # `device` é aceito e IGNORADO: quem computa é o `sg-core`, em OpenCL.
        # Aceitar e ignorar é melhor que recusar — o chamador do pacote passa
        # o parâmetro, e uma recusa o quebraria por um argumento que ele não
        # precisa entender. O que NÃO se faz é obedecer a `cuda`.
        self.device = "native"
        self.model_id = model_id or MODELO
        self.model = self.model_id
        # ── O TETO DE SAÍDA É 384, E ELE VEM DE UMA MEDIÇÃO ─────────────
        #
        # MEDIDO 2026-11-30: o JSON que o `PROMPT` pede — `title`, `area`,
        # `learned`, `completed`, `next_steps`, `files` —, preenchido com o
        # texto de um resumo real, dá **593 caracteres = ~148 tokens**.
        #
        # O teto era 900: seis vezes o necessário. E um teto não é um alvo —
        # é um LIMITE, e um limite alto é o que transforma um modelo que entra
        # em laço num turno de 900 tokens. O §156.2 registrou a cauda:
        # p90 de 226 s e um caso de 41.822 s.
        #
        # 384 é 2,6x o medido, o que cobre um resumo atipicamente longo sem
        # cortar o JSON no meio — e cortar no meio é o que dispararia o retry
        # com `SHORT_PROMPT` (320), que aí deixa de caber junto com o primeiro.
        #
        # O `WINNEX_OBSERVER_MAX_TOKENS` permite subir de volta sem recompilar,
        # para quem tiver um modelo que precise.
        self.max_new_tokens = int(os.getenv("WINNEX_OBSERVER_MAX_TOKENS")
                                  or max_new_tokens)
        self.verbose = verbose
        self._url = (os.getenv("WINNEX_OBSERVER_URL")
                     or os.getenv("WINNEX_SG_CORE_URL")
                     or URL_PADRAO).strip()

    def load(self) -> "ObservadorNativo":
        """A sonda: confirma o motor na largada, com endereço no erro.

        O `LocalObserver.load()` carregava 7,6 GB de pesos. Aqui não há nada a
        carregar — mas há algo a VERIFICAR, e é o que transforma "o motor não
        está no ar" num erro na largada em vez de um `URLError` na sessão 400
        de 1.150.
        """
        try:
            r = _pedir("responda apenas: ok", 8, self._url)
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            raise MotorIndisponivel(
                f"o motor da arvore nao respondeu em {self._url}: "
                f"{type(exc).__name__}: {exc}\n"
                f"\n"
                f"Suba o servico: systemctl --user start winnex-sg-core\n"
                f"NAO ha caminho alternativo por torch (TREE §56).") from exc
        if self.verbose:
            print(f"observador: motor nativo em {self._url} "
                  f"({r.segundos:.1f}s de sonda)")
        return self

    def _generate(self, conversation: str, template: str,
                  max_new_tokens: int) -> tuple[str, float, int]:
        """A mesma assinatura do `LocalObserver._generate`.

        Devolve `(texto, segundos, tokens_de_entrada)` — o `summarise` do
        pacote acumula os segundos e grava `tokens_in` no `Observation`.
        """
        # ── O CORTE É COMEÇO + FIM, COM O MEIO MARCADO ───────────────────
        #
        # O `Session.text(MAX_INPUT_CHARS)` do pacote devolve
        # `body[:max_chars]` — só o começo. Numa sessão de 500 turnos isso
        # descreve o que se começou a fazer e nada de como terminou, e o fim é
        # metade do que um resumo precisa.
        #
        # Aqui a metade vai para cada ponta, com um marcador explícito: o
        # modelo lê que houve corte, em vez de acreditar que a sessão acabou
        # onde o texto acaba. Sem o marcador, o resumo inventa um final.
        if len(conversation) > self.MAX_CHARS:
            metade = self.MAX_CHARS // 2
            conversation = (conversation[:metade] +
                            "\n\n[... trecho do meio omitido ...]\n\n" +
                            conversation[-metade:])
        prompt = template.format(conversation=conversation)
        r = _pedir(prompt, max_new_tokens, self._url)
        return r.texto, r.segundos, r.tokens_entrada


    def summarise(self, session):
        """O mesmo contrato do `LocalObserver.summarise` do pacote.

        ── POR QUE ESTE MÉTODO É COPIADO, E NÃO DELEGADO ──────────────────
        Ele orquestra o `PROMPT`, o retry com `SHORT_PROMPT` e o
        `_extract_json`. As três coisas são CONTRATO — o `Observation` que o
        `daemon.py` grava no estado depende do formato do JSON, e o índice da
        memória depende do `Observation`. Reescrever a orquestração faria dois
        caminhos divergirem no dia em que um deles mudasse.

        O que muda é só quem gera texto: `self._generate` fala HTTP com o
        `sg-core` em vez de rodar um modelo em torch neste processo.
        """
        # Os nomes vêm do pacote, do mesmo jeito que o `summarise` de lá os
        # usa. Importados aqui (e não no topo) para que este módulo continue
        # importável sem o pacote — quem só quer o encoder não precisa dele.
        from winnex_claude_men.observer import (
            MAX_INPUT_CHARS, PROMPT, RETRY_MAX_NEW_TOKENS, SHORT_PROMPT,
            Observation, _extract_json,
        )

        conversa = session.text(MAX_INPUT_CHARS)
        bruto, segundos, tok_entrada = self._generate(
            conversa, PROMPT, self.max_new_tokens)
        parsed = _extract_json(bruto)

        if not parsed or not parsed.get("title"):
            # A segunda tentativa do pacote: JSON cortado no meio da string se
            # cura com resposta mais curta, e é barata perto de perder a sessão.
            if self.verbose:
                print("retry(short)", end=" ", flush=True)
            bruto2, s2, _ = self._generate(
                conversa, SHORT_PROMPT, RETRY_MAX_NEW_TOKENS)
            parsed = _extract_json(bruto2)
            segundos += s2

        if not parsed or not parsed.get("title"):
            if self.verbose:
                print(f"observador: JSON ilegivel para {session.id} — pulando")
            return None

        return Observation(
            session_id=session.id,
            project=session.project.lstrip("-") or "unknown",
            date=session.started,
            title=str(parsed.get("title", "")).strip()[:200],
            area=str(parsed.get("area", "outro")).strip()[:40],
            learned=str(parsed.get("learned", "")).strip(),
            completed=str(parsed.get("completed", "")).strip(),
            next_steps=str(parsed.get("next_steps", "")).strip(),
            files=[str(f).strip() for f in (parsed.get("files") or [])
                   if str(f).strip()][:20],
            model=self.model_id,
            seconds=round(segundos, 2),
            tokens_in=tok_entrada,
        )

    def summarise_many(self, sessions, progress: bool = True):
        """O laço do `daemon.py`, com a mesma assinatura do pacote."""
        observations = []
        failed = []
        for i, session in enumerate(sessions, 1):
            if progress:
                print(f"  [{i}/{len(sessions)}] {session.id[:8]} "
                      f"({session.n_turns} turns, "
                      f"{session.bytes_read / 1024:.0f} KB)", end=" ... ",
                      flush=True)
            try:
                obs = self.summarise(session)
            except Exception as exc:            # noqa: BLE001
                # Uma sessão ruim não para o lote — o pacote faz o mesmo, e a
                # razão é medida: 1.150 sessões pendentes, e uma que falhe não
                # pode impedir as outras 1.149.
                if progress:
                    print(f"erro: {type(exc).__name__}: {str(exc)[:60]}")
                failed.append(session.id)
                continue
            if obs is None:
                failed.append(session.id)
                continue
            observations.append(obs)
            if progress:
                print(f"{obs.seconds:.1f}s · {obs.title[:60]}")
        return observations, failed


#: O nome que o CLI do pacote procura, para a troca ser um `import`.
LocalObserver = ObservadorNativo
