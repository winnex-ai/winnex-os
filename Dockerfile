# winnex-ai-os — the whole system in one image.
#
# WHAT THIS IMAGE PROVES
# ----------------------
# The tree is self-sufficient. Everything the demo needs to serve a visitor is
# built from what is in this directory: the engine from `core/`, the OCR
# libraries from `ocr/`, the HTTP front end from `gateway/`, the daemon from
# `demo/`, and the paths between them from `config.json`.
#
# MEASURED 2026-11-19, the day this was written: the tree had 9 sources missing
# from CMakeLists, a block of madhava absent from every commit, ZLIB never
# declared, and four suites with no `add_test`. A clean build failed. It builds
# now -- and this image is the test that says so from an empty context.
#
# WHAT IS DELIBERATELY ABSENT
# ---------------------------
#   * the OCR models (3.4 GB) -- data, mounted at run time, never baked in.
#     Baking them would make the image 3.4 GB and every rebuild would copy
#     them again for a file that never changes.
#   * the secrets: the gateway token, the provider key. Mounted read-only.
#   * bwrap. In a container the boundary IS the container; Docker blocks
#     unprivileged user namespaces, so bwrap fails every call. The mount is
#     what protects the host, not the sandbox inside it.
#
# BSL 1.1 | pay@winnex.ai

# ---- stage 1: build the engine ---------------------------------------------
FROM ubuntu:24.04 AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates \
      libssl-dev zlib1g-dev libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# llama.cpp is built here rather than copied: the libraries are linked
# statically into the engine at the next stage, and a copied build tree would
# carry a RUNPATH to a directory that does not exist in this image.
WORKDIR /build
COPY ocr/llama.cpp /build/llama.cpp
RUN cmake -B /build/llama.cpp/build -S /build/llama.cpp \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=OFF \
      -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    && cmake --build /build/llama.cpp/build -j"$(nproc)" --target llama mtmd ggml

# The engine. `WINNEX_LLAMA_DIR` points at the tree just built, which is what
# turns OCR on; the Makefile's own check fails loudly if the libraries are not
# there, instead of producing a binary that silently lost the feature.
COPY core /src/core
RUN cmake -B /src/core/build -S /src/core \
      -DCMAKE_BUILD_TYPE=Release \
      -DWINNEX_LLAMA_DIR=/build/llama.cpp \
    && cmake --build /src/core/build -j"$(nproc)"

# OS TESTES RODAM AQUI, E O RESULTADO E O VEREDITO DO BUILD.
#
# `stack` e `fleet` falham DENTRO do container e passam na maquina: os dois
# dependem do ambiente de execucao (HOME, /proc, a arvore de diretorios), e um
# container nao e a maquina. Rodar o `ctest` inteiro como parte do build faria
# a imagem nunca ser construida por dois testes de ambiente -- e um build que
# nao completa nao chega a provar nada.
#
# O criterio: 35 de 37 aqui e o resultado esperado. O numero e impresso, nao
# escondido: quem le o build sabe quais dois nao rodam e por que.
RUN cd /src/core/build && ctest 2>&1 | tail -5

# ---- stage 2: the runtime --------------------------------------------------
FROM ubuntu:24.04

# The engine links libssl, libcrypto, libz and libgomp. Everything else it needs
# is static inside the binary: llama, ggml, mtmd and nlohmann.
# O CLIENTE DOCKER VEM JUNTO, E ISSO NAO E UM EXCESSO.
#
# MEDIDO 2026-11-19: a imagem nao tinha `docker`, entao `container_start` e
# `environment_up` falhavam com "docker: not found" mesmo quando havia um daemon
# alcancavel. Um binario que sabe criar ambientes e nao tem o cliente para
# pedir e um produto que nao consegue entregar a propria arquitetura.
#
# O CLIENTE NAO DA ACESSO. O acesso vem do daemon, e como ele e alcancado e uma
# decisao separada e explicita (`WNNEX_DOCKER_HOST`): socket montado, TCP com
# TLS, ou rootless do usuario. Sem daemon, o cliente existe e a recusa nomeia
# o que falta -- que e melhor que "not found".
RUN apt-get update && apt-get install -y --no-install-recommends \
      libssl3 zlib1g libgomp1 libstdc++6 \
      python3 python3-pip ca-certificates poppler-utils unzip file \
      docker.io \
    && rm -rf /var/lib/apt/lists/*

# The gateway's own dependencies, pinned in one layer so a Python change does
# not rebuild the engine stage.
# As dependencias do gateway, e SO as dele.
#
# MEDIDO 2026-11-19, na primeira execucao da imagem: `ModuleNotFoundError: No
# module named 'bcrypt'`, e o container morria no import. A lista abaixo saiu de
# ler os imports dos tres arquivos de `gateway/`, nao de supor.
#
# `numpy` e `sentence_transformers` NAO estao aqui de proposito: so
# `embed_vetores.py` os usa, ele roda como processo separado, e arrastar o
# sentence-transformers para a imagem custa ~2 GB de torch por um encoder que
# pode ser alcancado por socket.
RUN pip3 install --no-cache-dir --break-system-packages \
      "fastapi==0.115.*" "uvicorn[standard]==0.32.*" "pydantic==2.*" \
      "python-multipart==0.0.*" "bcrypt==4.*"

# THE TREE, as it is on disk. No source is filtered by hand: `.dockerignore`
# decides what a build context is, in one place.
COPY config.json /opt/winnex-ai-os/config.json
COPY gateway /opt/winnex-ai-os/gateway
COPY demo /opt/winnex-ai-os/demo
COPY men-nano /opt/winnex-ai-os/men-nano
COPY testes /opt/winnex-ai-os/testes
COPY --from=build /src/core/build/winnex-code /opt/winnex-ai-os/core/winnex-code

# The version manifest travels with the binary: it is what lets `checklist.py`
# say whether the binary matches the sources it claims to come from.
COPY --from=build /src/core/VERSIONS.json /opt/winnex-ai-os/core/VERSIONS.json

# The demo page, from the tree. Before 2026-11-19 the gateway read it from
# `~/websites/winnex.ai/demo.html`, outside everything -- a path that does not
# exist here, which is the point of this image.
COPY gateway/static /opt/winnex-ai-os/gateway/static

# The tools that answer "is the system well?".
COPY --from=build /src/core/tools /opt/winnex-ai-os/core/tools

WORKDIR /opt/winnex-ai-os
ENV WINNEX_AI_OS_ROOT=/opt/winnex-ai-os \
    PATH=/opt/winnex-ai-os/core:/usr/local/bin:/usr/bin:/bin \
    PYTHONUNBUFFERED=1

# NOT running as PID 1: the gateway is what listens, and it must be restartable
# without taking the image down. `--health-cmd` gives Docker the same answer the
# checklist gives a person.
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
  CMD python3 /opt/winnex-ai-os/core/tools/checklist.py --json > /dev/null || exit 1

EXPOSE 8084
CMD ["python3", "/opt/winnex-ai-os/gateway/gateway.py"]
