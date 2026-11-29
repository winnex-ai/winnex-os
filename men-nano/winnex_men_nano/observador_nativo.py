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
        "temperature": 0,
        "stream": False,
    }).encode()

    pedido = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions", data=corpo,
        headers={"content-type": "application/json"})
    inicio = time.time()
    with urllib.request.urlopen(pedido, timeout=TETO_S) as resposta:
        dados = json.loads(resposta.read())
    segundos = time.time() - inicio

    escolhas = dados.get("choices") or []
    if not escolhas:
        raise MotorIndisponivel(f"{url} respondeu sem `choices`: {str(dados)[:200]}")
    texto = (escolhas[0].get("message") or {}).get("content") or ""
    uso = dados.get("usage") or {}
    return Resposta(texto=texto, segundos=segundos,
                    tokens_entrada=int(uso.get("prompt_tokens") or 0))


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
    MAX_SEQ_LENGTH = 24000
    MAX_CHARS = 24000

    def __init__(self, model_id: str | None = None,
                 device: str | None = None, max_new_tokens: int = 900,
                 verbose: bool = False):
        # `device` é aceito e IGNORADO: quem computa é o `sg-core`, em OpenCL.
        # Aceitar e ignorar é melhor que recusar — o chamador do pacote passa
        # o parâmetro, e uma recusa o quebraria por um argumento que ele não
        # precisa entender. O que NÃO se faz é obedecer a `cuda`.
        self.device = "native"
        self.model_id = model_id or MODELO
        self.model = self.model_id
        self.max_new_tokens = max_new_tokens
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
