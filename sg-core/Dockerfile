# sg-core — o motor de inferência nativo, numa imagem própria.
#
# ── O CONTEXTO É A RAIZ DA ÁRVORE, E ISSO NÃO É PREGUIÇA ───────────────────
#
# O `sg-core` compila a matemática da memória de `core/src/hrr.cpp`, e o
# `CMakeLists.txt` dele FALHA ALTO se não achar:
#
#   core/src/hrr.cpp not found at /src/../core. The memory encoder is the
#   engine's own math; it is compiled from there, never copied.
#
# É deliberado: duas compilações do mesmo arquivo seriam o defeito que esta
# árvore já corrigiu noutros lugares — uma segunda implementação da mesma
# conta, que diverge em silêncio. Então o contexto é a raiz, e o
# `.dockerignore` decide o que NÃO entra (build/, pesos, as verticais).
#
# ── O QUE ESTA IMAGEM NÃO TEM, DE PROPÓSITO ────────────────────────────────
#
#   * os pesos (7,6 GB do Qwen3-4B). Modelo é dado, não código: montado em
#     `/modelo`, nunca copiado. Uma imagem que embute o peso tem 8 GB, e
#     trocar de modelo exigiria um rebuild inteiro.
#   * CUDA. O motor fala OpenCL por `dlopen` — não linka contra nada. Numa
#     máquina com driver, o ICD do driver basta; sem driver, ele cai para CPU
#     e diz por quê (é o `[gpu]` de `forward.cpp`).
#
# BSL 1.1 | pay@winnex.ai

# ---- estágio 1: compilar ----------------------------------------------------
FROM ubuntu:24.04 AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# A raiz da árvore, como ela é. O `.dockerignore` é quem filtra.
WORKDIR /arvore

# `core/` e `sg-core/` são as duas únicas coisas que o build lê. Copiar o
# resto seria copiar 6 GB para usar 2 MB — e o `.dockerignore` já removeu o
# que era grande; isto aqui remove o que é pequeno e não é lido.
COPY core /arvore/core
COPY sg-core /arvore/sg-core

RUN cmake -B /arvore/sg-core/build -S /arvore/sg-core -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /arvore/sg-core/build -j"$(nproc)"

# ── OS TESTES RODAM AQUI, E O NÚMERO FICA IMPRESSO ────────────────────────
#
# Um build que atravessa a árvore sem rodar nada prova que compila, não que
# funciona.
#
# `cmake --build` SEM `--target` é deliberado: com `--target sg-core` só o
# binário é construído, os executáveis de teste não existem, e o `ctest`
# responde "Not Run" para todos — um verde que não rodou nada. Foi medido aqui,
# no primeiro build desta imagem.
#
# O `-E` exclui o que NÃO PODE rodar aqui, e cada exclusão tem motivo medido:
#   gpu, prova_int8      pedem placa; o build não tem nenhuma.
#   prefill_continue     pede um modelo montado; o modelo não entra na imagem.
#   wnxf, weight_quant, onnx, ocr  pedem payload que o `.dockerignore` removeu.
#   vram_*, kv_residente, recusa   leem /proc, NVML ou o driver. Medido neste
#                        build: os três ABORTAM com o OpenCL do build ausente,
#                        e um deles ("a recusa da GPU") depende justamente de
#                        a GPU existir para ter o que recusar.
#
# O que sobra é o código puro — tokenizador, Golay, protocolo, cache, álgebra.
# É ele que responde, e o número fica impresso em vez de escondido atrás de
# um ✓ sem lastro.
RUN cd /arvore/sg-core/build && \
    ctest -E "gpu|prova_int8|prefill_continue|wnxf|weight_quant|onnx|forward_check|vram|kv_residente|recusa|ocr_pipeline" \
      2>&1 | tail -10

# ---- estágio 2: execução ----------------------------------------------------
FROM ubuntu:24.04

# `ocl-icd-libopencl1` é o loader. O ICD da placa vem do driver do HOST,
# montado em `/etc/OpenCL/vendors` — o mesmo arranjo que o sg-core usa na
# máquina: `dlopen("libOpenCL.so.1")` e depois a placa que o loader listar.
# `libgomp1` é o OpenMP do `rms_norm`; o resto é estático no binário.
RUN apt-get update && apt-get install -y --no-install-recommends \
      libgomp1 libstdc++6 ocl-icd-libopencl1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /arvore/sg-core/build/sg-core /usr/local/bin/sg-core

# O MODELO É MONTADO, NUNCA COPIADO. `/modelo` é o ponto de montagem.
VOLUME ["/modelo"]

# O motor escuta no IP que o gateway alcança. Numa rede de compose isso é
# `0.0.0.0`: o `127.0.0.1` do gateway é o gateway, não o motor.
ENV SG_CORE_BIND=0.0.0.0
EXPOSE 30001

# O healthcheck pergunta ao motor, não ao arquivo: um container que sobe com
# o diretório vazio diz "modelo não carregou" em vez de "ok".
HEALTHCHECK --interval=20s --timeout=5s --start-period=180s --retries=3 \
  CMD bash -c 'exec 3<>/dev/tcp/127.0.0.1/30001 && printf "GET /health HTTP/1.0\r\n\r\n" >&3 && head -1 <&3 | grep -q 200'

ENTRYPOINT ["sg-core"]
CMD ["/modelo", "--bind", "0.0.0.0", "--port", "30001"]
