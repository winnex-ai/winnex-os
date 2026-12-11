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
    # ── O OCR NATIVO ENTRA NO BUILD (§177: G2) ──────────────────────────
    #
    # MEDIDO 2026-12-01: `ocr_nativo.cpp` existe há uma sessão (27 KB, 11
    # tensores, 9/9 linhas no §150), os modelos estão em ~/winnex-models/ocria
    # (det.onnx + rec_*.onnx), e o arquivo NÃO ESTAVA NESTA LISTA:
    #
    #     grep -c ocr_nativo CMakeLists.txt   -> 0
    #     nm libsg_core.a | grep ocr_nativo    -> 0
    #
    # O efeito no produto: um PDF escaneado entrada como "sem texto", e a
    # página não existe para vetorizar — o chat não pode responder "o que tem
    # na página 87" sobre uma imagem. É o gargalo que separa "livro com texto
    # embutido" de "livro".
    #
    # Sem CUDA e sem llama.cpp: o pipeline é ONNX por op de tensor, e a
    # dependência é o `onnx.cpp` ao lado.
    # ── O OCR NÃO ENTRA AINDA: O EXECUTOR ONNX QUE ELE USA NÃO COMPILA ──
    #
    # MEDIDO 2026-12-01: o `ocr_nativo.cpp` compila e entra na lib (9
    # símbolos), mas o LINK falha porque ele chama
    # `OnnxGrafo::executar` — e o `onnx.cpp` que a define **não compila**:
    #
    #   onnx.cpp:845  'resize' was not declared
    #   onnx.cpp:1222 'conv2d_eixos' was not declared
    #
    # As duas funções não existem em lugar nenhum desta árvore (grep em
    # todos os .cpp/.hpp). O `onnx.cpp` é trabalho de uma sessão anterior que
    # NUNCA foi compilado — ele passa 11/11 nas comparações contra o
    # onnxruntime quando executado por outro caminho, mas o arquivo entregue
    # aqui está incompleto.
    #
    # Fica FORA do build, e o `ocr_nativo.cpp` fica sem o link completo. A
    # rota `/v1/ocr` existe e responde 503 com o motivo, que é honesto: o
    # RELIGADO junto com o `ocr_nativo.cpp` (§177.51).
    src/onnx.cpp
    # RELIGADO (§177.51): as duas funções que faltavam — `conv2d_eixos` e
    # `resize` — foram escritas em `tensor_ops.cpp` e `onnx.cpp`.
    src/ocr_nativo.cpp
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

# ── O OCR NATIVO ESTÁ COMPILADO E LINKADO (§177.51) ─────────────────────
#
# A rota `/v1/ocr` em `serve.cpp` fica atrás desta macro porque, quando o
# `onnx.cpp` não compilava, o servidor INTEIRO deixava de linkar por causa de
# uma rota. Com o `conv2d_eixos` e o `resize` escritos, ela liga.
target_compile_definitions(sg_core PUBLIC WINNEX_COM_OCR_NATIVO)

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
#
# O `add_executable` daqui saiu em 2026-12-08: ele aparecia DUAS vezes no
# arquivo, e nenhuma das duas registrava `add_test`. O registro agora mora no
# bloco do `SG_MODELO_DIR`, abaixo, junto dos outros que precisam de modelo —
# um lugar so' para a mesma variavel de ambiente.
#
# O servidor: a peca que transforma a biblioteca em servico de inferencia.
add_executable(sg-core src/serve.cpp)
target_link_libraries(sg-core PRIVATE sg_core)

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

# ── O GOLAY PROVADO POR EXAUSTAO, E NAO POR AUSENCIA DE CORRUPCAO ────────
#
# O unico teste de integridade era `test_wnxf` lendo um arquivo INTEGRO e
# reportando `ruins=0`. Isso nao prova o detector: num arquivo sem corrupcao,
# um detector que responde "ok" sempre passa igual. O §6.3 do proprio
# documento chama isto pelo nome — "an invariant that passes by vacuity is not
# checked, it is memorised". Este teste introduz o erro e verifica que o codigo
# o encontra, e que ele NAO inventa quando nao pode corrigir.
if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_golay.cpp")
  add_executable(test_golay tests/test_golay.cpp)
  target_link_libraries(test_golay PRIVATE sg_core)
  add_test(NAME sg_golay COMMAND test_golay)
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

# A NORMA E O BIAS QUE NAO CHEGAVAM NOS CAMINHOS QUANTIZADOS.
#
# MEDIDO 2026-12-08: o Qwen3-4B servido de `.wnxf` respondia "\n do\n do" com o
# arquivo provadamente correto (cosseno 0,99989 tensor a tensor). A causa era o
# `q_norm`/`k_norm` — o RMSNorm por cabeca do Qwen3 — carregado DENTRO do ramo
# f32 do `load_layer`, e portanto ausente em todo caminho quantizado. O mesmo
# bloco levava os biases do Qwen2/2.5.
#
# Este teste NAO le o fonte: ele constroi um modelo falso em memoria e pergunta
# a funcao real, pelo caminho real, nos quatro ramos. Roda em milissegundos.
# A primeira versao lia o fonte e PASSAVA com o defeito reintroduzido — um
# teste que nao reprova o defeito que o motivou nao protege nada.
if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ramos_de_carga.cpp")
  add_executable(test_ramos_de_carga tests/test_ramos_de_carga.cpp)
  target_link_libraries(test_ramos_de_carga PRIVATE sg_core)
  add_test(NAME sg_ramos_de_carga COMMAND test_ramos_de_carga)
  set_tests_properties(sg_ramos_de_carga PROPERTIES TIMEOUT 120)
endif()

# ── O CACHE INT8: A TRANSPOSICAO E POR CAMADA, NAO POR TOKEN (2026-12-11) ──
#
# MEDIDO: `load=71,5 ms` por camada, 84,6% do token de decode, e nao era I/O —
# era `int8_transposto` refeito para as 7 projecoes das 36 camadas a cada
# token. Com o cache, `load` caiu a 0,015 ms/camada e o token de 4.470 para
# 1.511 ms.
#
# O teste conta as chamadas de `int8_transposto` num `Pesos` falso: depois de
# aquecido, o segundo token nao pode transpor NADA. E a forma silenciosa de a
# correcao se desfazer — `pronto` nao ligado, cache cheio e ninguem lendo —
# que ja' aconteceu uma vez na primeira versao, com o log dizendo "ligado".
if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cache_int8.cpp")
  add_executable(test_cache_int8 tests/test_cache_int8.cpp)
  target_link_libraries(test_cache_int8 PRIVATE sg_core)
  add_test(NAME sg_cache_int8 COMMAND test_cache_int8)
  set_tests_properties(sg_cache_int8 PROPERTIES TIMEOUT 120)
endif()

if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_prefill_continue.cpp")
  add_executable(test_prefill_continue tests/test_prefill_continue.cpp)
  target_link_libraries(test_prefill_continue PRIVATE sg_core)
  add_test(NAME sg_prefill_continue COMMAND test_prefill_continue)
  # 77 e' o skip do CTest: sem modelo o teste nao roda, e o relatorio diz isso
  # em vez de contar um "passou" que nao verificou nada.
  #
  # ── `RESOURCE_LOCK modelo_8gb`: UM TESTE DE MODELO POR VEZ (§203) ───────
  #
  # MEDIDO 2026-12-08, e o estrago foi nao so' na suite: rodar o `ctest`
  # inteiro derrubou o `sg-core` DE PRODUCAO.
  #
  #   Out of memory: Killed process 3639568 (test_prefill_co) anon-rss 8,1 GB
  #   Out of memory: Killed process 3639718 (sg-core)         anon-rss 7,7 GB
  #   Out of memory: Killed process 3639746 (sg_kv_residente) anon-rss 7,9 GB
  #
  # A maquina tem 31 GB. Cada teste que carrega o Qwen3-4B mapeia 8,04 GB de
  # `model.safetensors` e, sem GPU, materializa uma copia f32 das matrizes —
  # porque o caminho de CPU sem cast reconverte por camada. Sete entradas do
  # `ctest` fazem isso. O `ctest` roda `-j` em paralelo por padrao, entao tres
  # delas subiram juntas: 24 GB de testes sobre 31 GB de maquina que ja' tinha
  # producao, gateway e observador. O OOM killer escolheu as maiores, e uma
  # delas era o servico.
  #
  # A propriedade e' a resposta certa e nao um paliativo: estes testes
  # DISPUTAM um recurso unico (a RAM para um modelo de 8 GB), e um lock e' como
  # o CTest serializa disputa por recurso. Efeito colateral: a suite fica um
  # pouco mais lenta, e nunca mais derruba o que esta' no ar.
  set_tests_properties(sg_prefill_continue PROPERTIES SKIP_RETURN_CODE 77
                       TIMEOUT 1800
                       RESOURCE_LOCK modelo_8gb
                       ENVIRONMENT "SG_MODELO_DIR=${SG_MODELO_DIR}")
endif()

if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_bpe_merge.cpp")
  add_executable(test_bpe_merge tests/test_bpe_merge.cpp)
  target_link_libraries(test_bpe_merge PRIVATE sg_core)
  add_test(NAME sg_bpe_merge COMMAND test_bpe_merge)
  # Sem tokenizer.json o teste sai com 77 (skip) em vez de contar um "passou".
  #
  # SEM `RESOURCE_LOCK`, e a distincao importa: ele le `tokenizer.json` (11 MB),
  # nao o `model.safetensors` de 8 GB. Trancar aqui serializaria um teste de
  # 11 MB contra os de 8 GB e pagaria tempo de suite por uma protecao que nao
  # existe — o lock e' para quem disputa a RAM do checkpoint, e ele nao disputa.
  set_tests_properties(sg_bpe_merge PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300
                       ENVIRONMENT "SG_MODELO_DIR=${SG_MODELO_DIR}")
endif()

# O FILTRO DE RACIOCÍNIO NÃO PODE PARTIR CARACTERE.
#
# MEDIDO 2026-12-02, no demo público: as respostas saíam com palavras que não
# existem em português ("mensagens ecas", "recursos avanos", "O Gmais"). A
# causa era este filtro: ele retém `abre_.size()-1` BYTES e emitia até
# `bruto_.size()-guardar`, um offset de byte que caía no meio de um caractere
# UTF-8. Cada metade virava um evento SSE inválido.
#
# O teste NÃO se contenta com "a concatenação bate": `"t\xC3"` + `"\xB3pi"`
# soma `"tópi"` e as duas metades são inválidas. Ele confere que cada peça
# emitida é UTF-8 válida por si só — que é a propriedade que o cliente
# precisa. Não usa modelo nem GPU: o filtro é header-only.
if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_filtro_razao.cpp")
  add_executable(test_filtro_razao tests/test_filtro_razao.cpp)
  target_link_libraries(test_filtro_razao PRIVATE sg_core)
  add_test(NAME sg_filtro_razao COMMAND test_filtro_razao)
  set_tests_properties(sg_filtro_razao PROPERTIES TIMEOUT 60)
endif()

# O FIM DA RESPOSTA NÃO PODE SUMIR (§194).
#
# O `sg_filtro_razao` acima exercita o FILTRO, e o filtro estava correto: um
# teste unitário dele passa com o defeito presente, porque o defeito estava no
# SÍTIO DE CHAMADA (`serve.cpp`). MEDIDO 2026-12-02: a resposta inteira chegava
# cortada nos últimos 6 bytes (`'...é Brasí'`), o `completion_tokens` contava 6
# em vez de 8, e `stop_reason` dizia `end_turn` — nada no registro acusava um
# corte.
#
# Este teste fala HTTP com o servidor que está rodando e compara o corpo único
# com o fluxo: mesma pergunta, mesmo modelo, dois caminhos do mesmo arquivo.
# Se um corta e o outro não, o que corta tem defeito. Sem servidor ele sai com
# 77 (skip) em vez de contar um "passou" que não verificou nada.
find_package(Python3 COMPONENTS Interpreter Development QUIET)
if(BUILD_TESTING AND Python3_Interpreter_FOUND
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_filtro_wire.py")
  add_test(NAME sg_filtro_wire
           COMMAND ${Python3_EXECUTABLE}
                   "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_filtro_wire.py")
  # Um turno custa ~2 s com o modelo quente; a folga cobre o prefill.
  set_tests_properties(sg_filtro_wire PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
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
  # `SKIP_RETURN_CODE` FALTAVA AQUI, e o parágrafo acima já prometia o
  # contrário. Medido 2026-12-11: sem esta linha o `return 77` do teste é
  # lido como código comum, o ctest imprime `Passed`, e o alvo entra na
  # conta dos verdes sem ter medido nada. Os outros quatro testes que pulam
  # por falta de insumo (`sg_weight_quant`, `sg_wnxf`, `sg_onnx`,
  # `sg_ocr_pipeline`) já tinham a propriedade; só este ficou de fora.
  set_tests_properties(sg_gguf PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800
    RESOURCE_LOCK modelo_8gb)
endif()

if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_audio.cpp")
  add_executable(test_audio tests/test_audio.cpp)
  target_link_libraries(test_audio PRIVATE sg_core)
  add_test(NAME sg_audio COMMAND test_audio)
  set_tests_properties(sg_audio PROPERTIES TIMEOUT 600)
endif()

# AS DUAS OPERAÇÕES DO OCR NATIVO (§150).
#
# O gabarito vem do ONNX Runtime, não de uma derivação minha: o primeiro erro
# deste trabalho foi escrever resize bilinear para um grafo que pede nearest.
# O teste compara os dois modos com os valores que o onnxruntime 1.23.2
# devolveu, para que a operação errada falhe em vez de suavizar o mapa.
#
# CONTINUA DESLIGADO — E O `FALSE` NÃO É O DEFEITO (conferido 2026-12-08).
#
# O comentário de cima está certo sobre `resize`, e ficou CURTO sobre a
# segunda: `winnex_nano::desquantizar_int8_por_eixo` não existe em lugar
# nenhum do `src/`. Não é função `static` que falta exportar — é função que
# nunca foi escrita. `tensor_ops.cpp` tem `quantize_int8` (f32 -> int8 com
# escala por linha) e `dense_matmul_int8`; não tem o caminho de volta com
# zero-point por eixo que o teste chama com `escala`, `zp` e `forma`.
#
# Ou seja: o teste descreve uma API que ninguém decidiu construir. Religar
# exige DUAS decisões — exportar `resize` (mudança de header) e ESCREVER
# `desquantizar_int8_por_eixo` (mudança de produto, não de teste). Enquanto
# nenhuma das duas for tomada, o teste fica fora e o `FALSE` fica dito aqui em
# vez de escondido. O gabarito do onnxruntime 1.23.2 que ele carrega continua
# válido para o dia em que alguém fizer isso.
if(FALSE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ocr_ops.cpp")
  add_executable(test_ocr_ops tests/test_ocr_ops.cpp)
  target_link_libraries(test_ocr_ops PRIVATE sg_core)
  add_test(NAME sg_ocr_ops COMMAND test_ocr_ops)
  set_tests_properties(sg_ocr_ops PROPERTIES TIMEOUT 120)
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

  # ── O `.wnxf` CONTRA A ORIGEM (2026-12-02) ────────────────────────────
  #
  # O `test_wnxf` converte e lê DE VOLTA: ele prova o round-trip do escritor
  # contra si mesmo, e por construção não vê um arquivo gerado por outro
  # caminho. Medido hoje: o `qwen3-4b-formato-wnxf` responde "!!!!" com o
  # MESMO config e o MESMO tokenizer (md5 igual) do checkpoint que responde
  # "Brasília", e nenhum teste apontava para o arquivo.
  #
  # Esta ferramenta compara o `.wnxf` EXISTENTE contra o safetensors, que é a
  # referência que o formato promete reproduzir.
  add_executable(comparar_wnxf tools/comparar_wnxf.cpp)
  target_link_libraries(comparar_wnxf PRIVATE sg_core)
endif()

# A JUNÇÃO DOS SHARDS (2026-12-02).
#
# O `sg_converter` lê UM safetensors. Os checkpoints grandes do hub vêm em N
# arquivos (`model-00001-of-0000N.safetensors`) mais um `.index.json` que diz
# qual tensor está em qual. Sem esta ferramenta, converter um 14B exigiria
# concatenar os arquivos à mão — e concatenar safetensors à mão NÃO funciona:
# cada um tem o próprio cabeçalho JSON, e o payload de cada um começa depois
# do seu.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/juntar_shards.cpp")
  add_executable(juntar_shards tools/juntar_shards.cpp)
  target_link_libraries(juntar_shards PRIVATE sg_core)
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

# O EXECUTOR ONNX CONTRA O ONNX RUNTIME, NOS GRAFOS REAIS (§150).
#
# RELIGADO EM 2026-12-08. Ele estava sob `if(FALSE, ...)`, e a razão escrita
# era "os modelos não estão no /tmp/ocria" — que é ausência de ENTRADA, não de
# código. O teste JÁ TRATA isso: sem gabarito ele devolve 77, e o CTest conta
# como pulado. Um teste correto desligado por causa do ambiente é a mesma
# classe do `add_executable` sem `add_test`.
#
# Não linka onnxruntime: ele lê o gabarito `.npy`-em-texto gravado ao lado dos
# modelos. O que falta é o diretório, e `SG_OCRIA_DIR` resolve — declarado
# AQUI e não no bloco do `ocr_pipeline`, porque este vem antes no arquivo e
# uma variável usada antes de existir vira caminho vazio em silêncio.
#
# O QUE ELE NÃO COBRE, e fica dito: sem os modelos ele PULA. Um `ctest` verde
# numa máquina sem `/tmp/ocria` não diz nada sobre o executor ONNX — e é por
# isso que o relatório tem de mostrar o pulado, não só o verde.
set(SG_OCRIA_DIR "/tmp/ocria" CACHE PATH "modelos do OCRia para o teste")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_onnx.cpp")
  add_executable(test_onnx tests/test_onnx.cpp)
  target_link_libraries(test_onnx PRIVATE sg_core)
  add_test(NAME sg_onnx COMMAND test_onnx "${SG_OCRIA_DIR}")
  set_tests_properties(sg_onnx PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()

# O PIPELINE DO OCR, DE PONTA A PONTA (§150).
#
# O `test_onnx` compara tensor a tensor e não vê segmentação, charset nem
# escolha de reconhecedor. Este lê uma página sintética e cobra o NÚMERO DE
# LINHAS — é o único que pega um charset deslocado em 1 ou uma caixa cortada.
#
# RELIGADO EM 2026-12-02. Ele estava sob `if(FALSE AND ...)`, e o efeito era o
# pior possível: a suíte do OCR era a única que cobra "quantas linhas esta
# página tem", e ficou fora justamente enquanto o OCR mudou (§194.8 — limiar de
# fallback e paralelismo das linhas). MEDIDO hoje: compila e passa.
#
# O diretório dos modelos vem do ambiente e cai em /tmp/ocria, que era o
# caminho fixo de antes: sem os modelos o teste sai com 77 (skip), e o CTest
# conta como pulado, não como passou.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ocr_pipeline.cpp")
  add_executable(test_ocr_pipeline tests/test_ocr_pipeline.cpp)
  target_link_libraries(test_ocr_pipeline PRIVATE sg_core)
  # O DIRETÓRIO É RESOLVIDO AGORA, NÃO NA CONFIGURAÇÃO. `$ENV{...}` do CMake é
  # avaliado no `cmake`, e quem exporta `WINNEX_OCRIA_DIR` no systemd o faz
  # depois — o teste recebia string vazia e saía com 77 sem nunca rodar.
  #
  # `SG_OCRIA_DIR` vem do bloco do `sg_onnx`, no alto do arquivo: uma
  # declaração só, para os dois testes que leem o mesmo diretório.
  add_test(NAME sg_ocr_pipeline COMMAND test_ocr_pipeline "${SG_OCRIA_DIR}")
  set_tests_properties(sg_ocr_pipeline PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()

# O TESTE DE DESEMPENHO (§161).
#
# MEDIDO 2026-11-30: um kernel de atencao passava no `sg_forward_check`
# (max|d| = 2,122e-05) e TRAVAVA o servidor. O `sg_forward_check` mede o VALOR
# dos logits; um kernel que gira nunca devolve logits, entao o teste nem chega
# a comparar.
#
# Este mede TERMINO (com prazo), VELOCIDADE e VRAM contabilizada. Nao falha por
# lentidao — a velocidade de uma maquina carregada nao e' defeito do codigo.
# Ele imprime e grava uma linha MEDICAO para o log.
#
# Precisa de um modelo real, entao nao entra no `ctest` padrao: sem o argumento
# ele sai com 2. Roda-se a mao, com o diretorio do modelo.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_desempenho.cpp")
  add_executable(sg_desempenho tests/test_desempenho.cpp)
  target_link_libraries(sg_desempenho PRIVATE sg_core)
endif()

# O GEMM DO MOTOR CONTRA O TETO DE BANDA (§162).
#
# MEDIDO 2026-11-30: uma copia D2D pelo OpenCL deu 387 GB/s de 448 (86%), e um
# matmul ingenuo deu 105 GFLOP/s (0,8% do pico de compute) porque era limitado
# por BANDA, nao por FLOPs. A pergunta que sobrou: o GEMM que o MOTOR usa esta'
# perto do teto?
#
# Se estiver, o gargalo da inferencia e' o volume de dados (§154: 42 TB por
# prefill) e nao o kernel. Se nao estiver, ha ganho gratis.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_gemm.cpp")
  add_executable(sg_bench_gemm tests/bench_gemm.cpp)
  target_link_libraries(sg_bench_gemm PRIVATE sg_core)
endif()

# A GPU CONTRA A CPU, NOS MESMOS IDS (§164).
#
# MEDIDO 2026-11-30: `TMR` de 8 para 4 fez o work-group cobrir 64 de 128
# linhas do tile. O `bench_gemm` deu 3% de ganho, o `sg_forward_check` ficou
# VERDE (ele mede a CPU), e a GPU divergia com `max|d| = 108,5`.
#
# Este teste e' o unico que compara os DOIS motores elemento a elemento.
# `seq=512` de proposito: `tile_m` e' 64 para seq<=128 e 128 acima, entao um
# teste curto nao exercita o tile grande — foi onde o bug se escondeu.
#
# Precisa do modelo real; sem ele devolve 2.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gpu_paridade.cpp")
  add_executable(sg_gpu_paridade tests/test_gpu_paridade.cpp)
  target_link_libraries(sg_gpu_paridade PRIVATE sg_core)
  add_test(NAME sg_gpu_paridade COMMAND sg_gpu_paridade "${SG_MODELO_DIR}")
  set_tests_properties(sg_gpu_paridade PROPERTIES SKIP_RETURN_CODE 2 TIMEOUT 900
                       RESOURCE_LOCK modelo_8gb)
endif()

# A PARIDADE DO DECODE, QUE A DE PREFILL NAO COBRE.
#
# MEDIDO 2026-12-02, no demo publico: as respostas saem com palavras que nao
# existem no portugues ("mensagens ecas", "recursos avanos", "principais os",
# "O Gmais"). Nao e' texto truncado nem caractere perdido no transporte — e'
# o modelo escolhendo outro token, e o token escolhido muda por corrupcao
# numerica no caminho da GPU.
#
# `sg_gpu_paridade` compara logits de PREFILL (M=512, kernel GEMM tileado).
# O decode usa GEMV (M=1) e `attention_device_kv` com `cache_pos` — kernels
# diferentes. Um teste de prefill e' cego para o defeito do decode por
# construcao.
#
# Este teste compara logits de CADA PASSO do decode, e falha se o ARGMAX
# divergir — que e' o que reescreve a palavra. Ele tambem recusa rodar se
# `weight_mode() != "device"`: comparar CPU com CPU da max|d| = 0, um verde
# que nao mede nada.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gpu_decode.cpp")
  add_executable(sg_gpu_decode tests/test_gpu_decode.cpp)
  target_link_libraries(sg_gpu_decode PRIVATE sg_core)
  add_test(NAME sg_gpu_decode COMMAND sg_gpu_decode "${SG_MODELO_DIR}")
  # ── ESTE TESTE EXIGE A GPU INTEIRA, E POR ISSO NÃO PODE SER VERDE SEM ELA ─
  #
  # MEDIDO 2026-12-08 nesta máquina, com a produção no ar: a placa tem 15,9 GB
  # e o `sg-core` de produção segura 11,0 GB — sobram 4,8 GB, e o
  # `clEnqueueWriteBuffer` devolve -4 no L24 (o bf16 do 4B precisa de ~6,8 GB).
  # `weight_mode` cai para `cpu`, e o teste FALHA de propósito em vez de
  # comparar CPU com CPU.
  #
  # ESSA É A DECISÃO CERTA DELE, e o `FAIL` é o resultado honesto: um teste que
  # se declara incapaz de medir não deve passar. Quem quiser o verde para a
  # GPU precisa de uma janela sem produção — e a suíte inteira, pra rodar
  # sozinha, precisa de `systemctl --user stop winnex-sg-core`.
  #
  # ── `SKIP_RETURN_CODE`: AS DUAS DECISÕES ESTAVAM EM CONFLITO (§204) ─────
  #
  # O parágrafo acima diz "não se pode é o SKIP". A linha abaixo diz
  # `SKIP_RETURN_CODE 2` desde que o teste foi escrito, e o teste devolve 2
  # quando falta o modelo. As duas coisas nunca se encontraram porque o caso
  # "faltou VRAM" saía com 1 e o skip era inalcançável na prática.
  #
  # Encontradas em 2026-12-08, e a resolução é a do parágrafo de cima, que é a
  # mais recente e a mais forte: a placa ocupada NÃO vira skip. O código 2 fica
  # para o que ele já significava — sem modelo, não há o que medir — e nada
  # mais. A consequência aceita: numa máquina com produção no ar, a suíte
  # completa tem UM vermelho, e ele se explica sozinho na saída.
  #
  # `sg_lm_head_gpu` e `sg_kv_residente` TÊM A DECISÃO OPOSTA, e é de propósito:
  # eles devolvem 2 quando a placa não comporta, porque o que eles medem não é
  # um número que precisa de janela exclusiva — é "o caminho de device está
  # ligado?". Sem VRAM a resposta honesta é "não deu para ver", e o relatório
  # diz `Skipped`, que é diferente de `Failed`. `sg_gpu_decode` mede a paridade
  # do decode, e uma paridade não medida não pode sair da rodada como se
  # tivesse passado nem como se tivesse sido dispensada.
  set_tests_properties(sg_gpu_decode PROPERTIES SKIP_RETURN_CODE 2 TIMEOUT 900
                       RESOURCE_LOCK modelo_8gb)
  # A ETIQUETA É O QUE TORNA ISSO OPERÁVEL. Com ela, a suíte tem DOIS comandos
  # corretos, e nenhum dos dois mente:
  #
  #   ctest -LE gpu            # tudo que roda com a produção no ar
  #   ctest                    # tudo, e o de GPU falha se a placa está ocupada
  #
  # É o que o `testes/run.py` deve chamar para a suíte barata.
  set_tests_properties(sg_gpu_decode PROPERTIES LABELS "gpu;exige-placa-livre")
endif()

# ── O MOTOR SABE QUANTO A PLACA TEM LIVRE? (§202, 2026-12-08) ───────────────
#
# O `sg_gpu_decode` reprovava porque a placa estava ocupada, e a investigação
# levou ao defeito de verdade: `weights_fit()` respondia pelo TOTAL da placa
# quando o driver não informava o livre, e o total descreve uma placa VAZIA.
# Numa placa compartilhada ele prometia 8,05 GB que outro processo já tinha, e
# a falha saía no `clEnqueueWriteBuffer` do `lm_head` — longe da decisão.
#
# Este teste é a guarda desse conserto, e ele cabe na suíte barata: não carrega
# modelo nem sobe pesos, só abre o dispositivo e lê dois números. A etiqueta
# `gpu` o tira de `ctest -LE gpu` porque ele exige falar com a placa.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vram_livre.cpp")
  add_executable(sg_vram_livre tests/test_vram_livre.cpp)
  target_link_libraries(sg_vram_livre PRIVATE sg_core)
  add_test(NAME sg_vram_livre COMMAND sg_vram_livre)
  # 77 e' o skip do CTest: placa vazia nao permite distinguir "leu o livre" de
  # "leu o total", e um verde ali afirmaria mais do que se mediu.
  set_tests_properties(sg_vram_livre PROPERTIES SKIP_RETURN_CODE 77
                       TIMEOUT 120 LABELS "gpu")

  # O MESMO BINARIO, SEM O NVML. E' o ramo de toda placa que nao e' NVIDIA (e
  # de todo container sem o driver montado): ele tem de degradar para "nao sei"
  # sem abortar e sem inventar numero. Sem esta entrada, o ramo so' seria
  # exercitado na maquina de outra pessoa.
  add_test(NAME sg_vram_sem_nvml COMMAND sg_vram_livre)
  set_tests_properties(sg_vram_sem_nvml PROPERTIES SKIP_RETURN_CODE 77
                       TIMEOUT 120 LABELS "gpu"
                       ENVIRONMENT "WINNEX_SEM_NVML=1")
endif()

# A MENSAGEM DE RECUSA DA GPU NÃO PODE MENTIR (§205).
#
# MEDIDO 2026-12-09: com o `sg-core` de produção segurando 10,7 GB dos 15,5 GB
# da placa, o `men-nano` recusou o device com
#
#     "needs 6.8 GB at bf16, device has 15.5 GB"
#
# — uma frase em que 6,8 < 15,5, ou seja, um erro que se refuta na leitura. A
# causa era `weights_fit() && device_mode_viable()` colapsados num booleano (o
# texto não sabia QUAL das duas reprovou, e palpitava "memória") somada a um
# `device_memory_free()` que devolvia 0 naquele processo e era impresso como
# "0.0 GB FREE" — indistinguível de um zero medido.
#
# O teste exige que a mensagem seja verificável: número citado tem de ter sido
# medido, necessidade tem de ser maior que o disponível, e a saída oferecida
# (`WINNEX_WEIGHT_MODE=stream`) só pode aparecer quando ela existe de fato.
#
# Ele PULA (77) quando a placa aceita o modelo, porque aí a mensagem não é
# gerada — e um verde sobre um texto que não existe não afirma nada.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_recusa.cpp")
  add_executable(sg_recusa tests/test_recusa.cpp)
  target_link_libraries(sg_recusa PRIVATE sg_core)
  add_test(NAME sg_recusa COMMAND sg_recusa "${SG_MODELO_DIR}")
  set_tests_properties(sg_recusa PROPERTIES SKIP_RETURN_CODE 77
                       TIMEOUT 300 LABELS "gpu")
endif()

# O `lm_head` ESTA' NO DISPOSITIVO? (§165)
#
# MEDIDO 2026-11-30, em producao: 629 de 634 ms de um token de decode eram a
# projecao final, na CPU. O motor estava CORRETO — gerava texto normalmente —
# e nenhum teste perguntava "onde este trabalho esta' rodando".
#
# A causa: o KV levava 7/8 dos 6,01 GB livres (5,26 GB, 17.832 posicoes) e
# deixava 0,75 GB; o lm_head precisa de 0,78. Faltavam 30 MB, o
# `clCreateBuffer` devolvia -4 uma vez, e o `catch` marcava a CPU para sempre.
#
# Este teste afirma tres coisas, e a ORDEM importa: medir antes do prefill nao
# ve o defeito, porque e' o prefill que dimensiona o KV e toma o espaco.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_lm_head_gpu.cpp")
  add_executable(sg_lm_head_gpu tests/test_lm_head_gpu.cpp)
  target_link_libraries(sg_lm_head_gpu PRIVATE sg_core)
  add_test(NAME sg_lm_head_gpu COMMAND sg_lm_head_gpu "${SG_MODELO_DIR}")
  set_tests_properties(sg_lm_head_gpu PROPERTIES SKIP_RETURN_CODE 2 TIMEOUT 900
                       RESOURCE_LOCK modelo_8gb)
endif()

# INSTRUMENTO (nao e' teste): separa "placa cheia" de "host apertado".
#
# As duas causas devolvem o MESMO -4 e o MESMO texto do OpenCL. Ver o
# cabecalho de tests/diag_aloc.cpp.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/diag_aloc.cpp")
  add_executable(sg_diag_aloc tests/diag_aloc.cpp)
  target_link_libraries(sg_diag_aloc PRIVATE sg_core)
endif()

# A ATENCAO MEDIDA NOS CONTEXTOS DO PRODUTO (§167).
#
# Depois de o `lm_head` voltar ao dispositivo, `attn` virou 50% da camada
# (2,00 de 4,00 ms) e o token custa 138,8 ms. Este banco mede o kernel como
# ele esta, e a banda efetiva, para a decisao de reescrever ser por numero.
# O BANCO DO ENCODER (§185): responde "onde vao os 6,81 s de 24 textos".
# O encoder nao passa por `prefill()`, entao o relatorio de fases que o
# `[prefill]` imprime nunca o cobriu — este banco chama `forward_hidden`
# direto e mede o que a rota `/v1/embeddings` faz por dentro.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_encoder.cpp")
  add_executable(sg_bench_encoder tests/bench_encoder.cpp)
  target_link_libraries(sg_bench_encoder PRIVATE sg_core ${CMAKE_DL_LIBS})
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_attn.cpp")
  add_executable(sg_bench_attn tests/bench_attn.cpp)
  # O loader do OpenCL e' dependencia DIRETA deste banco: ele chama a API crua,
  # sem passar pelo `dlopen` do `sg_core`. Ligar so' contra `sg_core` deixa o
  # link sem os simbolos `clReleaseContext`/`clGetProgramBuildInfo`.
  target_link_libraries(sg_bench_attn PRIVATE sg_core ${CMAKE_DL_LIBS})
endif()

# O BYTE INT8 ATRAVESSA A PCIe COMO BYTE? (§266)
#
# MEDIDO 2026-12-10: o `.wnxf` int8 tem 4,03 GB e o safetensors bf16 tem 8,04 GB,
# e o decode custa o MESMO nos dois — 4,40 contra 4,42 s/token. Os pesos int8
# eram lidos do arquivo e DESQUANTIZADOS NO HOST: a economia toda ficava no
# disco, nenhuma na banda. Nenhum teste perguntava em que formato o peso
# atravessava o barramento.
#
# `matmul_device_int8` e' o caminho que sobe o byte. Este teste tem de rodar
# porque um kernel rapido e errado e' pior que nenhum: o erro nao aparece como
# falha, aparece como resposta. Ele compara contra o `dense_matmul_int8` do
# host no MESMO dado e afere a banda contra o teto declarado da placa.
#
# Devolve 77 sem OpenCL (`SKIP`), 1 com qualquer checagem reprovada.
#
# O TERCEIRO ARGUMENTO E' OPCIONAL E O PADRAO NAO E' O ARQUIVO DA ARVORE.
# MEDIDO 2026-12-10: o `qwen3-4b-formato-wnxf/model.wnxf` (28/nov) e' anterior
# a correcao do escritor e tem 109 dos 253 tensores INT8 com escala NaN ou
# negativa — o teste o reprova, e deve reprovar. Apontar o teste para ele por
# padrao faria o `ctest` ficar vermelho por um artefato que nao e' o produto.
# Sem o argumento, as secoes 1-6 medem o kernel na matriz sintetica e a 7 nao
# roda; com `-DSG_WNXF_INT8=...` a 7 mede o byte de um arquivo de verdade.
set(SG_WNXF_INT8 "" CACHE FILEPATH
    "model.wnxf INT8 saudavel para a secao 7 do sg_prova_int8_gpu (opcional)")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/prova_int8_gpu.cpp")
  add_executable(sg_prova_int8_gpu tests/prova_int8_gpu.cpp)
  # O loader do OpenCL e' dependencia DIRETA, como no `sg_bench_attn`: o teste
  # constroi o `ForwardGpu` e le a API crua.
  target_link_libraries(sg_prova_int8_gpu PRIVATE sg_core ${CMAKE_DL_LIBS})
  if(SG_WNXF_INT8)
    add_test(NAME sg_prova_int8_gpu
             COMMAND sg_prova_int8_gpu 9728 2560 "${SG_WNXF_INT8}")
  else()
    add_test(NAME sg_prova_int8_gpu COMMAND sg_prova_int8_gpu)
  endif()
  set_tests_properties(sg_prova_int8_gpu PROPERTIES SKIP_RETURN_CODE 77
                       TIMEOUT 300 LABELS "gpu")
endif()

# ── O DIRETORIO DO MODELO PARA OS TESTES QUE PRECISAM DE PESOS ──────────
#
# Cinco testes abaixo (forward, kv_residente, gpu_decode, lm_head_gpu,
# desempenho) recebem o diretorio de um modelo de verdade como primeiro
# argumento. Todos eles ja devolvem 2 quando o argumento falta — o contrato
# "sem entrada nao e' sucesso" ja estava escrito dentro de cada um, e o que
# faltava era alguem LER esse 2.
#
# O valor padrao e' o da producao desta arvore (o `config.json` da raiz aponta
# para o mesmo). Sem o modelo no lugar, o ctest marca SKIP, nunca PASS:
# `SKIP_RETURN_CODE 77` cobriria o 77, mas estes testes sairam com 2 desde que
# foram escritos, entao a propriedade usa o codigo real.
#
# MEDIDO 2026-12-08: sete testes compilavam e nenhum estava registrado —
# `grep -c add_test` contava 14, e o disco tinha 27 arquivos. O caminho que
# esta' EM PRODUCAO (o KV residente) era um deles.
set(SG_MODELO_DIR "$ENV{HOME}/winnex-models/qwen3-4b"
    CACHE PATH "diretorio de um modelo (safetensors) para os testes de forward")

# A GERACAO SEM HTTP (2026-12-02). Precisa de modelo real; sem ele, SKIP.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_forward.cpp")
  add_executable(sg_forward_check tests/test_forward.cpp)
  target_link_libraries(sg_forward_check PRIVATE sg_core)
  add_test(NAME sg_forward_check COMMAND sg_forward_check "${SG_MODELO_DIR}")
  set_tests_properties(sg_forward_check PROPERTIES SKIP_RETURN_CODE 2 TIMEOUT 900
                       RESOURCE_LOCK modelo_8gb)
endif()

# O CAMINHO DE KV RESIDENTE AINDA DERRUBA? (§167)
#
# `forward.cpp` o desliga por padrao com a nota "double free or corruption
# (out) no PRIMEIRO request". Com o `lm_head` de volta ao dispositivo, a
# atencao virou 52% do token, e o custo dela e' o REENVIO do KV pelo
# barramento. Este teste responde se o caminho que evita esse reenvio ainda
# derruba o processo — em processo proprio, para nao derrubar quem o chamou.
#
# ELE NAO ESTAVA NO `ctest`, E O CAMINHO QUE ELE MEDE ESTA' LIGADO EM
# PRODUCAO desde 2026-12-05 (`WINNEX_KV_RESIDENT=1` na unit do systemd). Um
# teste que guarda o caminho no ar e' o ultimo que se pode deixar fora da
# suite. O §212 fechou o defeito; este e' o teste que impede a volta.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_kv_residente.cpp")
  add_executable(sg_kv_residente tests/test_kv_residente.cpp)
  target_link_libraries(sg_kv_residente PRIVATE sg_core)
  add_test(NAME sg_kv_residente COMMAND sg_kv_residente "${SG_MODELO_DIR}")
  set_tests_properties(sg_kv_residente PROPERTIES SKIP_RETURN_CODE 2 TIMEOUT 900
                       RESOURCE_LOCK modelo_8gb)
endif()

# O CACHE DE PREFIXO SOBREVIVE A DOIS CLIENTES? (§168)
#
# MEDIDO 2026-11-30: `prefixo_` era uma variavel do PROCESSO. O observador e o
# agente do visitante se alternam, e cada troca custava o prefill inteiro dos
# dois. A regra foi extraida para `winnex_nano/cache_prefixo.hpp` justamente
# para ser testavel sem subir o servidor — que era a razao de o defeito passar.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cache_sessao.cpp")
  add_executable(sg_cache_sessao tests/test_cache_sessao.cpp)
  target_link_libraries(sg_cache_sessao PRIVATE sg_core)
  # ESTE NAO PRECISA DE MODELO: ele exercita a regra de prefixo, extraida
  # para `winnex_nano/cache_prefixo.hpp` justamente para ser testavel sem
  # subir servidor. Quem devolve 2 aqui e' um defeito, nao uma ausencia.
  add_test(NAME sg_cache_sessao COMMAND sg_cache_sessao)
endif()

# ── A GERAÇÃO SEM HTTP (2026-12-02) ──────────────────────────────────────
#
# O WebWorld-14B servido por `serve.cpp` responde `::::::`. Para saber se o
# defeito está no FORWARD ou na camada HTTP, o caminho precisa ser exercitado
# com um prompt de verdade e sem socket no meio. `sg_forward_check` usa IDs
# sintéticos: com eles todo modelo gera lixo, e o teste não distingue "motor
# errado" de "entrada sem sentido".
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/gerar.cpp")
  add_executable(sg_gerar tools/gerar.cpp)
  target_link_libraries(sg_gerar PRIVATE sg_core)
endif()
