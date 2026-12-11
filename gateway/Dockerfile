# winnex-gateway — o gateway HTTP, a única porta que o cliente vê.
#
# ── O QUE ELE É, E O QUE ELE NÃO É ─────────────────────────────────────────
#
# Ele recebe `/v1/chat/completions`, aplica token, cota e rate limit, e chama
# o agente (`winnex-code`) num subprocesso. O agente monta o prompt e fala com
# o motor (`sg-core`) por HTTP. Três camadas, três imagens, e nenhuma delas
# sabe como as outras funcionam por dentro — é o que permite trocar o motor
# sem tocar no gateway.
#
# ── POR QUE ELE CARREGA O `winnex-code` JUNTO ─────────────────────────────
#
# Porque o gateway o executa com `asyncio.create_subprocess_exec`, não por
# rede. Um componente que só existe como processo filho não tem como ser
# outro container sem mudar o código; o que É outro container é o `sg-core`,
# que fala HTTP.
#
# O `core/` é construído aqui do zero. Ele depende de `ocr/llama.cpp` para o
# OCR, e essa é a razão de este contexto ser a raiz da árvore: o
# `.dockerignore` remove o que não é lido, mas o que é lido tem de estar lá.
#
# BSL 1.1 | pay@winnex.ai

# ---- estágio 1: compilar o agente -------------------------------------------
FROM ubuntu:24.04 AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ca-certificates \
      libssl-dev zlib1g-dev libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── O AGENTE É CONSTRUÍDO SEM O LLAMA.CPP, E ISSO É UMA DECISÃO DITA ───────
#
# `WINNEX_SEM_LLAMA=ON` existe no `core/CMakeLists.txt` desde 2026-11-29 e é a
# chave explícita: ela vence a autodetecção de `../ocr/llama.cpp`, não linka
# nenhuma das cinco `.so`, e o `ocr.cpp` compila o ramo de recusa.
#
# O QUE SE PERDE, na palavra de quem escreveu a chave: um PDF cuja página é
# imagem passa a sair como `extracao = "ilegivel"`. O produto continua
# inteiro — ele deixa de ler PDF ESCANEADO. Texto, código, e PDF com camada de
# texto seguem funcionando.
#
# O QUE SE GANHA: 282 MB de terceiro e um build de ~6 min a menos. E o
# `.dockerignore` remove `ocr/llama.cpp/` do contexto (é o maior item depois
# dos builds), então ele nem chegaria aqui.
#
# Quem precisar de OCR escaneado constrói a imagem com `--build-arg
# SEM_LLAMA=OFF` e um `.dockerignore` que não exclua o terceiro. Fica dito, em
# vez de a imagem fingir que a capacidade existe.
ARG SEM_LLAMA=ON

COPY core /arvore/core
RUN cmake -B /arvore/core/build -S /arvore/core \
      -DCMAKE_BUILD_TYPE=Release \
      -DWINNEX_SEM_LLAMA=${SEM_LLAMA} \
    && cmake --build /arvore/core/build -j"$(nproc)" --target winnex

# ---- estágio 2: execução ----------------------------------------------------
FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
      libssl3 zlib1g libgomp1 libstdc++6 \
      python3 python3-pip ca-certificates poppler-utils unzip file \
    && rm -rf /var/lib/apt/lists/*

# As dependências do gateway, e SÓ as dele. A lista saiu de ler os imports do
# arquivo, não de supor: um `pip install -r` genérico arrastaria o que outro
# componente usa.
#
# `numpy` e `sentence_transformers` NÃO estão aqui de propósito: só
# `embed_vetores.py` os usa, ele roda como processo separado, e arrastar o
# sentence-transformers custa ~2 GB de torch por um encoder que o sg-core já
# serve por socket.
RUN pip3 install --no-cache-dir --break-system-packages \
      "fastapi==0.115.*" "uvicorn[standard]==0.32.*" "pydantic==2.*" \
      "python-multipart==0.0.*" "bcrypt==4.*"

WORKDIR /opt/winnex-ai-os
COPY gateway /opt/winnex-ai-os/gateway
# ── `demo/` E `men-nano/` SAÍRAM DA IMAGEM, E A RAZÃO É DIFERENTE EM CADA UM ─
#
# MEDIDO 2026-12-11, antes de publicar: nada neste arquivo nem no gateway lê
# `/opt/winnex-ai-os/demo` (`grep -rn "winnex-ai-os/demo" gateway/` → 0) nem
# importa `men_nano` (→ 0). Os dois eram peso morto na imagem.
#
# No caso do `demo/` o peso era também um VAZAMENTO: `demo/site/state/` tem o
# `daemon.log` com 7.202 perguntas de visitantes reais do demo público, e o
# `COPY demo` levava isso para dentro da imagem — o histórico de uma máquina
# publicado em todas as seguintes. O `.dockerignore` agora exclui `demo/`, e
# esta linha deixou de copiá-lo de qualquer forma.
#
# A página do demo continua na imagem: ela mora em `gateway/static/demo.html`,
# que vem junto do `COPY gateway` acima. É de lá que `/demo` a serve
# (`DEMO_HTML` em gateway.py:794).
#
# `men-nano` é a memória. Ela não é vertical e não é o problema de escopo; é
# que esta imagem não a executa — quem a quiser sobe o serviço dela.

# ── `config.json` NÃO EXISTE NA ÁRVORE, E O DOCKERFILE ANTIGO SUPUNHA QUE SIM ─
#
# MEDIDO 2026-12-11: a raiz tem `config.example.json` e `winnex_foundation.json`,
# e o `Dockerfile` da raiz fazia `COPY config.json` — um arquivo que não está
# em commit nenhum. O build da imagem inteira falhava no COPY, e ninguém sabia
# porque ninguém a construía desde 2026-11-19.
#
# O exemplo é o que existe, e ele é o certo aqui: os caminhos dele são
# `$HOME/winnex-models/...`, que é exatamente o que não entra na imagem. Quem
# roda monta os modelos e aponta as variáveis; o exemplo fica como referência
# do que existe para apontar.
COPY config.example.json /opt/winnex-ai-os/config.example.json

COPY --from=build /arvore/core/build/winnex-code /opt/winnex-ai-os/core/winnex-code
COPY --from=build /arvore/core/VERSIONS.json /opt/winnex-ai-os/core/VERSIONS.json

# ── O WORKSPACE, QUE SEM ELE DERRUBA TODA RESPOSTA ────────────────────────
#
# MEDIDO 2026-12-11, no primeiro pedido autenticado desta imagem:
#
#   ERROR winnex.gateway motor indisponível ip=... erro=FileNotFoundError
#
# O gateway roda o agente com `cwd=workspace_da_conta(...)`, e sem
# `WINNEX_WORKSPACE`/`WINNEX_WORKSPACE_PUBLICO` essa função devolve string
# vazia. `asyncio.create_subprocess_exec(cwd="")` levanta `FileNotFoundError`,
# que o `except` da rota traduz em 503 "Serviço de IA indisponível" — a mesma
# resposta de "o modelo caiu", para um problema que é um diretório ausente.
#
# O diretório é DENTRO da imagem e por CONTA (o gateway cria
# `<base>/<sha256(email)[:16]>` por requisição). Não é dado do cliente: é onde
# o agente pode escrever. Quem quiser o corpus montado monta um volume em
# `/var/lib/winnex/workspace`, que é o caminho abaixo.
#
# (O `mkdir` está junto do `credentials`, abaixo: uma camada em vez de duas.)

# ── O AGENTE SABE ONDE O MOTOR ESTÁ POR UM ARQUIVO, NÃO POR UMA VARIÁVEL ──
#
# MEDIDO 2026-12-11, e custou quatro tentativas erradas:
#
#   tentativa 1  `WNNEX_LOCAL_MODEL_URL`  -> ainda falava com a Anthropic
#   tentativa 2  `providers.json`         -> ainda falava com a Anthropic
#   tentativa 3  `WNNEX_BASE_URL`         -> idem (o gateway só o define se
#                                            `WINNEX_ALIAS_URL` existir)
#   resposta     `~/.config/winnex-code/credentials`
#
# `main.cpp:368` lê `base_url` do ARQUIVO DE CREDENCIAIS, e o default é
# `https://api.anthropic.com`. `WNNEX_LOCAL_MODEL_URL` só governa os trabalhos
# auxiliares (`client.cpp:158`, `summarise_locally`); `providers.json` só é
# consultado para PREÇO e capacidades (`main.cpp:427`). Nenhum dos dois move o
# `base_url` do laço principal.
#
# É assim que a produção funciona: o `credentials` desta máquina tem
# `base_url=http://10.100.0.1:30001`. O arquivo é o mecanismo.
#
# O `api_key` é um placeholder DECLARADO: o `sg-core` não pede token. Mas
# `main.cpp:310` recusa subir sem uma, então ela existe e diz o que é.
RUN mkdir -p /var/lib/winnex/workspace/publico /var/lib/winnex/workspace/admin \
             /root/.config/winnex-code && \
    chmod 700 /root/.config/winnex-code && \
    printf '# winnex-code credentials\n# Gerado no build da imagem: o provedor e o\n# sg-core da rede de compose, nao a Anthropic.\nbase_url=http://127.0.0.1:30001\nmodel=qwen3-4b\napi_key=local-sg-core-sem-chave\n' \
      > /root/.config/winnex-code/credentials && \
    chmod 600 /root/.config/winnex-code/credentials

# ── `WNNEX_FORCE_MODE=device`, E O QUE ISSO SIGNIFICA ───────────────────────
#
# A imagem não consegue oferecer todos os modos do agente, e vale dizer por quê:
#
#   container    precisa de um daemon Docker dentro do container.
#   environment  idem (cria containers).
#   remote       precisa de outro host por SSH, que a imagem não tem.
#   plan         funciona, mas NÃO É ESTE O PRODUTO: medido, ele devolve um
#                PLANO ("1. Research... 2. Identify...") em vez de uma
#                resposta. É o contrato do modo — investigação que termina em
#                plano, nada executa — e para um endpoint de chat isso é a
#                resposta errada com o formato certo.
#   device       é o que sobra, e o que serve.
#
# ── SOBRE O BUBBLEWRAP, QUE NÃO FUNCIONA AQUI ─────────────────────────────
#
# Medido: dentro de um container, `bwrap --ro-bind / / --dev /dev` falha com
# "Creating new namespace failed: Operation not permitted" — o Docker bloqueia
# user namespaces para processos não privilegiados. Mesmo assim o modo `device`
# RODA: medido nesta imagem, ele devolveu a resposta correta em PT-BR, em
# 6,99 s, `is_error: false`, `stop_reason: end_turn`.
#
# Ou seja: o que se perde não é a funcionalidade, é a SEGUNDA camada de
# isolamento que o bwrap daria dentro do container. A primeira camada — o
# próprio container, com filesystem, /tmp e rede próprios, e o modelo montado
# somente-leitura — continua sendo o que separa o agente do host. O
# `allowed_root` do agente (`main.cpp:966`) ainda o prende ao diretório da
# conta dentro dessa camada.
#
# Fica escrito porque é uma escolha de segurança com uma perda declarada, não
# um contorno silencioso.
#
# `WNNEX_FORCE_MODE` é o override do CONTROLADOR (`main.cpp:574`), e existe
# exatamente para isto: um controlador impõe o modo sem editar arquivo em cada
# instância, e ele só NARROWa liberdade. O agente escreve um
# `winnex_foundation.json` com `container` no diretório da conta; o override o
# reescreve para `device` e diz que fez isso.
#
# Quem quiser o modo `container` de verdade roda esta pilha no HOST (systemd),
# não dentro de outra camada.
#
# ── TODOS OS ENDEREÇOS SÃO `127.0.0.1`, E ISSO NÃO É UM ERRO ──────────────
#
# A imagem supõe o arranjo do `docker-compose.horizontal.yml`: o gateway
# compartilha o namespace de rede do motor (`network_mode: service:sg-core`),
# e ali `127.0.0.1:30001` É o motor. Foi a única forma de satisfazer o
# `http.cpp:586`, que recusa http sem TLS para um nome que não seja loopback
# nem rede privada.
#
# MEDIDO 2026-12-11: antes desta correção o ENV dizia `http://sg-core:30001`
# e o arquivo de credenciais dizia `127.0.0.1` — os dois caminhos discordavam,
# e só funcionava porque o compose sobrescrevia um deles. Duas fontes para o
# mesmo endereço é a mesma classe de defeito que a árvore já corrigiu noutros
# lugares: a segunda diverge da primeira.
#
# Quem rodar o container FORA deste compose precisa sobrescrever as quatro:
#   WINNEX_SG_CORE_URL, WNNEX_LOCAL_MODEL_URL, o `base_url` do credentials,
#   e o `anthropic_base_url` do providers-container.json.
#
# ── O ORÇAMENTO DO TURNO É DECLARADO, NÃO HERDADO (MEDIDO 2026-12-11) ──────
#
# `gateway.py:13372` lê `WINNEX_TIMEOUT_S` e cai em **120** quando ninguém a
# define. Esta imagem não a definia, então herdava 120 — enquanto a produção
# define 600 no `~/.config/winnex-demo/env`.
#
# A diferença foi medida na primeira requisição autenticada da imagem: o motor
# está em `cpu` (a placa estava ocupada), o prefill de um prompt de 3.210
# tokens levou **509 s**, e o gateway cortou o turno em 120 s com
# `503 Serviço de IA indisponível`. Nada estava quebrado: o orçamento é que
# era de outro arranjo.
#
# 600 é o valor da produção, e é o teto que o operador já conhece. Com a placa
# livre o mesmo pedido leva segundos; o número existe para o caminho de CPU não
# mentir sobre ser inviável.
ENV WINNEX_AI_OS_ROOT=/opt/winnex-ai-os \
    WINNEX_ENGINE=/opt/winnex-ai-os/core/winnex-code \
    WINNEX_BIND=0.0.0.0 \
    WINNEX_PORT=8084 \
    WINNEX_SG_CORE_URL=http://127.0.0.1:30001 \
    WNNEX_LOCAL_MODEL_URL=http://127.0.0.1:30001 \
    WNNEX_LOCAL_MODEL_NAME=qwen3-4b \
    WNNEX_LOCAL_MODEL_TIMEOUT=120 \
    WNNEX_API_KEY=local-sg-core-sem-chave \
    WINNEX_TIMEOUT_S=600 \
    WINNEX_PERMISSION_MODE=default \
    WNNEX_FORCE_MODE=device \
    WNNEX_PROVIDERS=/opt/winnex-ai-os/gateway/providers-container.json \
    WINNEX_WORKSPACE_PUBLICO=/var/lib/winnex/workspace/publico \
    WINNEX_WORKSPACE_ADMIN=/var/lib/winnex/workspace/admin \
    PYTHONUNBUFFERED=1

EXPOSE 8084

# O healthcheck pergunta ao gateway, não ao processo: `/health` responde sem
# token e diz se o motor está alcançável.
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD python3 -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8084/health', timeout=5)" || exit 1

CMD ["python3", "/opt/winnex-ai-os/gateway/gateway.py"]
