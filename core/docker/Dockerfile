# winnex-code-cpp — the C++ agent, in a container.
#
# WHY THIS IMAGE IS SMALL
# -----------------------
# The binary is 608 KB and links against libssl, libcrypto, libstdc++ and libc.
# There is no interpreter, no package manager at runtime, no Node, no Python.
# The only additions are the CA bundle (TLS verification needs it) and a
# non-root user.
#
# WHY BUBBLEWRAP IS ABSENT
# ------------------------
# On a host, the agent confines Bash with bubblewrap so a command cannot read
# ~/.ssh or /etc/shadow. In a container that layer is redundant and does not
# work: Docker blocks unprivileged user namespaces, so bwrap fails every call.
#
# The container IS the boundary. What Bash can reach is what was mounted, and
# that is only the working directory. Adding bwrap here would fail, and
# removing the mount is what actually protects the host.
#
# BSL 1.1 | pay@winnex.ai

# ---- build stage -----------------------------------------------------------
FROM ubuntu:22.04 AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build libssl-dev zlib1g-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY CMakeLists.txt ./
COPY include ./include
COPY src ./src
COPY tests ./tests
COPY third_party ./third_party
COPY tools ./tools
# plugins/ is in the same CMakeLists as the agent: without it the configure
# step fails with "Cannot find source file: plugins/winnex_stack.c" and the
# image never builds.
COPY plugins ./plugins
# The provider list travels with the build stage so the runtime stage can
# install it without a second context.
COPY providers.json ./

# Release build: the agent spends its time waiting on the network, so
# optimisation level matters far less than startup time — but a smaller binary
# also means a smaller image.
RUN cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
 && cmake --build build --target winnex \
 && strip build/winnex-code

# ---- runtime stage ---------------------------------------------------------
FROM ubuntu:22.04

# libgomp1 is for the MEMORY SERVER, not for this binary.
#
# The agent itself has no use for OpenMP, but the `winnex-men` MCP server mounts
# a venv whose `_winnex_madhava` extension links `libgomp.so.1`. Without it the
# import fails with "winnex_madhava native extension not found" — a message that
# says the wrong thing: the extension IS there, the library it needs is not.
#
# MEASURED MISTAKE, corrected: the first version of this image omitted it, and
# the X-vs-F experiment reported "9/9 with memory" while the memory server was
# dying on import every time. The tasks passed because they are operational and
# the agent used Grep — exactly the failure the F experiment had already
# recorded once (2026-11-15) under a different cause. A memory server that
# cannot start must not look like a memory server that was not needed.
RUN apt-get update && apt-get install -y --no-install-recommends \
      libssl3 ca-certificates python3 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ZLIB NO RUNTIME, PORQUE O BINÁRIO A LINKА EM TEMPO DE CARGA.
#
# Medido 2026-11-18: `ldd build/winnex-code` lista `libz.so.1`. O estágio de
# build sempre teve `zlib1g-dev`; o de runtime nunca teve — e o container
# subia porque o build falhava antes de chegar aqui. Corrigir só o build
# teria dado uma imagem que constrói e não executa.
RUN apt-get update && apt-get install -y --no-install-recommends \
      zlib1g \
    && rm -rf /var/lib/apt/lists/*

# A PLANILHA QUE O VISITANTE PEDE TEM DE PODER SER GERADA.
#
# MEDIDO 2026-11-18: o visitante pediu "gere um arquivo excel" de um
# levantamento de aço. O agente tinha o conteúdo, tinha onde escrever — e não
# tinha com que: `python3 -c "import openpyxl"` dentro deste container dá
# `ModuleNotFoundError`, e `pandas` também. O container não tem rede por
# desenho (`--network` é a do endpoint), então `pip install` em tempo de
# execução também não resolveria.
#
# `python3-openpyxl` gera .xlsx sem pandas — que é uma dependência de ~80 MB e
# não vale o que custa para escrever uma planilha. `python3-csvkit` fica de
# fora pelo mesmo motivo.
#
# O QUE ISTO CUSTA: ~2 MB e nenhuma superfície nova (é uma biblioteca de
# arquivo, sem servidor, sem eval). O QUE ISTO ENTREGA: o artefato que o
# visitante pede, em vez de uma tabela markdown que ele teria de copiar.
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3-openpyxl \
    && rm -rf /var/lib/apt/lists/*

# Non-root. The agent runs shell commands, so it must not be able to write
# outside its own directory or to escalate.
RUN useradd --create-home --uid 1000 --shell /bin/bash agent

COPY --from=build /src/build/winnex-code /usr/local/bin/winnex-code

# The shipped provider list and its PRICES.
#
# MEASURED MISTAKE, corrected: the image copied only the binary, so `winnex-code
# provider` offered ONE entry (the built-in Anthropic fallback) while the
# repository shipped eight with per-model prices. Measured in this image:
# `providers (/home/agent/.config/winnex-code/providers.json)` — a file that did
# not exist — and the entire cost path fell back to the compiled-in rates.
#
# Installed at the path `providers_path()` searches relative to the binary, so
# no environment variable is needed to find it.
COPY --from=build /src/providers.json /usr/local/share/winnex-code/providers.json
ENV WNNEX_PROVIDERS=/usr/local/share/winnex-code/providers.json

USER agent
WORKDIR /work

# No ENTRYPOINT: the caller decides whether to run a task or open a shell, and
# both are legitimate. Documented in the run instructions.
CMD ["/bin/bash"]
