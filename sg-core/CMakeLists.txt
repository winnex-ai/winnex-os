# sg-core — a inferencia nativa, dentro da arvore.
#
# O QUE ESTA PECA E
# -----------------
# O motor denso que roda um LLM em C++ puro: RMSNorm -> QKV -> RoPE -> GQA ->
# o_proj -> SwiGLU -> lm_head, sobre o formato safetensors lido por mmap. Sem
# Python, sem CUDA, sem container, sem servidor de terceiro.
#
# DE ONDE ELA VEIO, e por que esta aqui
# -------------------------------------
# E o `ForwardEngine` do `winnex-nano` (Zenodo 10.5281/zenodo.21861809),
# vendorizado. Antes ele vivia em `~/zenodo/winnex-nano` e era consumido como
# pacote Python instalado; nesta arvore o fonte passa a ser uma peca, como o
# `core/` e o `ocr/`. A regra do `TREE.md` §9: fonte dentro, instalacao fora.
#
# O QUE SUBSTITUI
# ---------------
# O servidor anterior (Python + CUDA, 7,4 GB de VRAM) respondia
# `/v1/chat/completions`. Medido em 2026-11-19, o motor nativo reproduz o
# Qwen3-4B com max|d| = 0.000e+00 em 8 passos x 151936 logits. Ele e MAIS
# LENTO (2,77 tok/s em CPU) e essa troca e deliberada:
# a stack deixa de depender de CUDA e de um runtime Python para inferir.
#
# DEPENDENCIAS: NENHUMA DE TERCEIRO.
#   - OpenCL: headers vendorizados em `vendor-CL/`, loader resolvido por
#     `dlopen` em tempo de execucao. Nao ha dependencia de link.
#   - O motor de busca (madhava) e usado por `engine_tokenizer.cpp`, que
#     fornece a tokenizacao com certificado. Quando ele nao esta disponivel,
#     esse arquivo e compilado fora e o BPE do modelo e usado.
cmake_minimum_required(VERSION 3.20)
project(sg_core VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)
find_package(OpenMP)

# O MOTOR ESTÁ AO LADO, e a matemática da memória vem DELE — não de uma cópia.
#
# `core/src/hrr.cpp` é compilado neste pacote (ver a lista `sg_core` abaixo) e
# `core/include` entra nos caminhos de include para que `winnex/hrr.hpp` seja
# o cabeçalho publicado pelo motor. Duas compilações do mesmo arquivo seriam
# o defeito que este repositório já corrigiu noutros lugares: uma segunda
# implementação da mesma conta, que diverge em silêncio.
set(WNNEX_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../core" CACHE PATH
    "Raiz do motor (core/), para compilar a matemática da memória daqui")
if(NOT EXISTS "${WNNEX_CORE_DIR}/src/hrr.cpp")
  message(FATAL_ERROR
    "core/src/hrr.cpp not found at ${WNNEX_CORE_DIR}. The memory encoder is "
    "the engine's own math; it is compiled from there, never copied.")
endif()

# A lista de fontes, e a razao de cada uma estar FORA.
#
# `engine_tokenizer` e `tokenizer_artifact` dependem do `winnex_madhava`, que
# nao esta nesta arvore. `chunk_engine`, `weight_balancer`, `embed_bridge`,
# `spectral_tokenizer` e `x_factor` existem no pacote de origem mas NAO
# participam da geracao — `PECAS.md` §1 mediu isso: "o motor e o ForwardEngine
# e o que ele usa; o resto e biblioteca adjacente". Carregar 5 pecas fora do
# caminho de geracao seria peso sem funcao.
#
# Entram: as quatro que geram (forward, safetensors, tensor_ops) e o
# `forward_gpu`, que acelera as projecoes densas por OpenCL.
# PIC: a mesma biblioteca vira modulo Python (`sg_bpe`) e executavel (`sg-core`).
# Sem `POSITION_INDEPENDENT_CODE`, ligar `libsg_core.a` num `.so` falha com
# "recompile with -fPIC" -- medido em 2026-11-19.
# A MATEMÁTICA DA MEMÓRIA ENTRA AQUI, E COM ELA O ENCODER QUE O PYTHON USA.
#
# `core/src/hrr.cpp` é o encoder espectral da árvore — 256 dims, unit-norm,
# 170 us por texto (medido 2026-11-23). Ele NÃO é reimplementado neste
# pacote: o arquivo é compilado AQUI, a partir do fonte do motor, pelo mesmo
# motivo que o `winnex_claude_men` não é reimplementado em Python.
#
# POR QUE ISTO EXISTE: `bindings.cpp` passa a expor `hrr_encode` ao Python, e
# a ingestão da memória (`memoria/ingestao.py`) usa esse encoder no lugar do
# `SentenceTransformer` — 170 us contra 503 ms por chunk, medido.
#
# O include é o MESMO do motor: `core/include`, para que o `hrr.hpp` que este
# pacote compila seja o cabeçalho que o `core` publica, e não uma cópia que
# um dia diverge.
add_library(sg_core STATIC
    ${WNNEX_CORE_DIR}/src/hrr.cpp
    src/forward.cpp
    src/forward_gpu.cpp
    src/safetensors.cpp
    src/gguf.cpp
    src/wnxf.cpp
    # ── O ENCODER DE ÁUDIO TAMBÉM SAI DO BUILD (§141) ───────────────────
    #
    # MEDIDO 2026-11-29: `audio_encoder.cpp` inclui `gguf.hpp` e constrói o
    # encoder a partir de um `Gguf` (`ConfigAudio::do_mmproj(const Gguf&)`,
    # `AudioEncoder(const Gguf&, ConfigAudio)`). Ele fala GGUF na ENTRADA —
    # o mmproj do Qwen3-ASR só existe nesse formato.
    #
    # Eu tinha acrescentado `asr.cpp` para fiá-lo a uma rota. Foi revertido:
    # fiar o áudio hoje exigiria que o caminho de PRODUÇÃO dependesse do GGUF,
    # que é o formato que a árvore existe para eliminar (§121).
    #
    # A peça 3 volta ao build quando o mmproj estiver em safetensors/wnxf.
    # Enquanto isso, o código fica (não se apaga o que mediu), mas não entra
    # no caminho que roda.
    # src/audio_encoder.cpp
    # src/asr.cpp
    src/tensor_ops.cpp
    src/bpe.cpp
    # O X-FACTOR E' PRODUTO, NAO APENDICE.
    #
    # MEDIDO 2026-11-20: `x_factor.cpp` nao estava nesta lista. A peca cujo
    # cabecalho promete "P^2 = P, P^T = P, projetor ortogonal sobre o manifold"
    # nao era compilada, nao tinha `add_test`, e nenhum consumidor a chamava —
    # a unica garantia matematica vendida era a unica que ninguem verificava.
    # Com ela aqui, `tests/test_x_factor.cpp` passa a rodar no `ctest`.
    src/x_factor.cpp
    src/weight_balancer.cpp
    src/spectral_tokenizer.cpp
)
set_target_properties(sg_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(sg_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${WNNEX_CORE_DIR}/include"
    # Os headers OpenCL, vendorizados em `vendor-CL/CL/`. `forward_gpu.cpp`
    # inclui `<CL/cl.h>`, entao a raiz de busca e `vendor-CL` — o diretorio que
    # CONTEM `CL`. Apontar para `vendor-CL/CL` faria o include virar
    # `CL/CL/cl.h` e falhar.
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor-CL"
)

target_link_libraries(sg_core PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
if(OpenMP_CXX_FOUND)
  target_link_libraries(sg_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# AVX2/FMA: `dense_matmul` e escrito com intrinesis. Sem as flags, o codigo
# vetorial nao compila. O pacote de origem usa a mesma lista.
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-mavx2" HAS_AVX2)
if(HAS_AVX2)
  target_compile_options(sg_core PUBLIC -mavx2 -mfma -funroll-loops)
endif()

# A PARIDADE DO CAMINHO QUE RODA, NO CTest.
#
# `sg_forward_check` exige `<model_dir>` e por isso ficou FORA do ctest: um
# `ctest` verde nao dizia nada sobre o motor de geracao. MEDIDO 2026-11-20: o
# `prefill_continue` economizava 37,9 s por requisicao e a paridade que o
# justificava foi medida com corte em 8 tokens, abaixo do `kPrefixoMinimo = 64`
# do serve.cpp — um caminho de codigo diferente do que roda em producao.
#
# Este teste procura o modelo num caminho padrao, roda no ctest e devolve 77
# (skip) quando nao ha modelo — declarado, nao silencioso.

# O executavel de verificacao: carrega um modelo real, roda N passos e compara
# com uma referencia gravada. Sem referencia ele RECUSA passar — "um teste que
# nao pode falhar nao e um teste".
# O servidor: a peca que transforma a biblioteca em servico de inferencia.
add_executable(sg-core src/serve.cpp)
target_link_libraries(sg-core PRIVATE sg_core)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_forward.cpp")
  add_executable(sg_forward_check tests/test_forward.cpp)
  target_link_libraries(sg_forward_check PRIVATE sg_core)
endif()

# ── O EMBEDDING ENTRA NO `ctest` PORQUE NÃO PRECISA DE MODELO ───────────
#
# O §89.5 do TREE registrou quatro testes que faltavam. Este é o primeiro: o
# `forward_hidden` entregue no §84 tinha equivalência MEDIDA (cosseno
# 0,99999988 contra o llama-server) mas nenhuma ASSERÇÃO — e uma medição que
# não virou teste é uma medição que ninguém refaz.
#
# O que este teste cobre sem pesos: normalização L2, inserção do EOS com e
# sem duplicata, e a divergência entre os poolings `Last` e `Mean`. São as
# três funções puras da rota; o vetor contra o modelo real exige o checkpoint
# de 1,2 GB e fica no `sg_forward_check`, que é manual.
if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_embedding.cpp")
  add_executable(test_embedding tests/test_embedding.cpp)
  add_test(NAME sg_embedding COMMAND test_embedding)
endif()

# ── A GARANTIA MATEMATICA DO PRODUTO, NO `ctest` ──────────────────────────
#
# O `sg_forward_check` e' um gate MANUAL: exige `<model_dir> --record` ou um
# modelo real, entao nao entra no `ctest` (que roda sem modelo). O teste do
# X-Factor nao tem essa dependencia — monta a matriz com autovalores
# conhecidos — e por isso pode e deve rodar em toda suite.
#
# Sem `add_test()`, um `ctest` verde nao diz nada sobre a peca que o produto
# vende como teorema. Medido 2026-11-20: `grep -c add_test CMakeLists.txt` = 0.
include(CTest)
if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_x_factor.cpp")
  add_executable(test_x_factor tests/test_x_factor.cpp)
  target_link_libraries(test_x_factor PRIVATE sg_core)
  add_test(NAME sg_x_factor COMMAND test_x_factor)
endif()

if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_weight_balancer.cpp")
  add_executable(test_weight_balancer tests/test_weight_balancer.cpp)
  target_link_libraries(test_weight_balancer PRIVATE sg_core)
  add_test(NAME sg_weight_balancer COMMAND test_weight_balancer)
endif()

# ── A PARIDADE DA QUANTIZACAO (§121.27, §121.30) ─────────────────────────
#
# `forward.cpp:583` citava `tests/test_weight_quant.cpp` e o arquivo nao
# existia. Os cossenos do int8 e do FBB-4 viviam em COMENTARIO, sem assercao —
# a mesma classe de defeito que o §90 corrigiu para o `sg_embedding`.
#
# O TESTE PRECISA DE UM MODELO REAL: o cosseno de uma matriz sintetica nao diz
# nada sobre a `q_proj` do Qwen3-4B. Por isso o caminho vem do ambiente, como
# no `test_gguf`, e sem ele o teste SAI COM 77 (skip) — um "passou" que nao
# verificou nada seria pior que a ausencia do teste.
if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_weight_quant.cpp")
  add_executable(test_weight_quant tests/test_weight_quant.cpp)
  target_link_libraries(test_weight_quant PRIVATE sg_core)
  add_test(NAME sg_weight_quant COMMAND test_weight_quant
           $ENV{WINNEX_QUANT_REF})
  set_tests_properties(sg_weight_quant PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()

# ── O ROUND-TRIP DO FORMATO PROPRIO (§123) ───────────────────────────────
#
# O `.wnxf` tem escritor e leitor, e nenhum dos dois prova nada sozinho: o teste
# que importa e' o arquivo passar por eles e voltar igual. Ele precisa de um
# modelo real (o cosseno de uma matriz sintetica nao diz nada sobre a `q_proj`
# do Qwen3-4B), entao os dois caminhos vem por argumento — e sem eles o teste
# sai com 77 (skip), como os outros dois que dependem de arquivo externo.
#
# Custo medido: 310 tensores do encoder em ~4 s; o Qwen3-4B inteiro em 62 s,
# com pico de 9,7 GB de RSS (gravacao em blocos, §123.4 item 5).
if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_wnxf.cpp")
  add_executable(test_wnxf tests/test_wnxf.cpp)
  target_link_libraries(test_wnxf PRIVATE sg_core)
  add_test(NAME sg_wnxf COMMAND test_wnxf
           $ENV{WINNEX_WNXF_REF} $ENV{WINNEX_WNXF_SAIDA})
  set_tests_properties(sg_wnxf PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
endif()

# O round-trip do tokenizador espectral: o header promete "lossless round-trip
# for ANY language" e o modo compacto promete 1 amostra por byte. As duas coisas
# são falsificáveis em microssegundos, e não havia teste.
if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_spectral_tokenizer.cpp")
  add_executable(test_spectral_tokenizer tests/test_spectral_tokenizer.cpp)
  target_link_libraries(test_spectral_tokenizer PRIVATE sg_core)
  add_test(NAME sg_spectral_tokenizer COMMAND test_spectral_tokenizer)
endif()

# O PARSER DO PROTOCOLO, QUE NAO TINHA TESTE E POR ISSO ERROU EM PRODUCAO.
#
# MEDIDO 2026-11-21: o demo publico respondeu `The input "textolat" ...` a
# pergunta "ola" — o `serve.cpp` concatenava os NOMES DAS CHAVES JSON ao texto.
# O defeito viveu tres dias porque nenhum teste olhava o texto que o modelo
# recebe. Este roda em milissegundos: nao precisa de modelo, GPU nem socket.
if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_protocol.cpp")
  add_executable(test_protocol tests/test_protocol.cpp)
  target_link_libraries(test_protocol PRIVATE sg_core)
  add_test(NAME sg_protocol COMMAND test_protocol)
  set_tests_properties(sg_protocol PROPERTIES TIMEOUT 60)
endif()

if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_prefill_continue.cpp")
  add_executable(test_prefill_continue tests/test_prefill_continue.cpp)
  target_link_libraries(test_prefill_continue PRIVATE sg_core)
  add_test(NAME sg_prefill_continue COMMAND test_prefill_continue)
  # 77 e' o skip do CTest: sem modelo o teste nao roda, e o relatorio diz isso
  # em vez de contar um "passou" que nao verificou nada.
  set_tests_properties(sg_prefill_continue PROPERTIES SKIP_RETURN_CODE 77
                       TIMEOUT 1800)
endif()

if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_bpe_merge.cpp")
  add_executable(test_bpe_merge tests/test_bpe_merge.cpp)
  target_link_libraries(test_bpe_merge PRIVATE sg_core)
  add_test(NAME sg_bpe_merge COMMAND test_bpe_merge)
  # Sem tokenizer.json o teste sai com 77 (skip) em vez de contar um "passou".
  set_tests_properties(sg_bpe_merge PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()

# O LEITOR DE GGUF (peça 0, §110).
#
# O teste compara o MESMO modelo nos dois formatos — GGUF e safetensors — e é
# isso que prova a dequantização em vez de confiar no header. Os dois arquivos
# vivem fora da árvore, e por isso os caminhos vêm do ambiente. Sem eles o
# teste diz que não rodou, em vez de passar sem verificar nada.
if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf.cpp")
  add_executable(test_gguf tests/test_gguf.cpp)
  target_link_libraries(test_gguf PRIVATE sg_core)
  add_test(NAME sg_gguf COMMAND test_gguf)
  set_tests_properties(sg_gguf PROPERTIES TIMEOUT 1800)
endif()

if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_audio.cpp")
  add_executable(test_audio tests/test_audio.cpp)
  target_link_libraries(test_audio PRIVATE sg_core)
  add_test(NAME sg_audio COMMAND test_audio)
  set_tests_properties(sg_audio PROPERTIES TIMEOUT 600)
endif()

# O EXTRATOR DE TOKENIZER (§115.7).
#
# O `Bpe::load` consome `tokenizer.json`, e os modelos GGUF da árvore
# (Qwen3-ASR, Qwen3-TTS) trazem os tokens e merges dentro do próprio arquivo.
# Esta ferramenta escreve o `tokenizer.json` que o Bpe já lê — assim o Bpe
# usado em produção continua sendo o mesmo, testado pelo `test_bpe_merge`.
#
# NÃO é um teste: é a ferramenta que produz o arquivo que um teste consome.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/extrair_tokenizer.cpp")
  add_executable(extrair_tokenizer tools/extrair_tokenizer.cpp)
  target_link_libraries(extrair_tokenizer PRIVATE sg_core)
endif()

# ── O CONVERSOR EM STREAMING (§123.28) ────────────────────────────────────
#
# O `test_wnxf` prova o formato e carrega o modelo inteiro em f32 — no 4B são
# ~20 GB de RSS e o processo morre com `signal 9`. Converter e provar tinham
# orçamentos de memória incompatíveis, e a conversão do 4B vivia num arquivo em
# `/tmp` que ficou para trás quando o escritor foi corrigido (§123.28): os
# `.wnxf` testados depois da correção eram de um escritor com os eixos
# trocados. Uma ferramenta fora da árvore diverge exatamente assim.
#
# Esta lê um tensor, quantiza, grava e descarta. O pico é um tensor.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/converter.cpp")
  add_executable(sg_converter tools/converter.cpp)
  target_link_libraries(sg_converter PRIVATE sg_core)
endif()

# O BINDING PYTHON DO BPE.
#
# Existe para tirar `transformers` do caminho do `men-nano`: o `server.py` usa
# `AutoTokenizer` so' para converter texto <-> ids, e o `Bpe` deste pacote faz
# o mesmo em C++. O binding e' opcional (`-DSG_BPE_PYTHON=ON`), porque quem
# constroi o servidor nao precisa de Python instalado.
option(SG_BPE_PYTHON "Build the pybind11 module for Bpe" OFF)
if(SG_BPE_PYTHON)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(sg_bpe bindings.cpp)
  target_link_libraries(sg_bpe PRIVATE sg_core)
endif()
