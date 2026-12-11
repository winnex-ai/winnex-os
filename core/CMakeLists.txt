cmake_minimum_required(VERSION 3.20)
project(winnex_code_cpp VERSION 0.1.0 LANGUAGES C CXX)

# Onde `cmake --install` poe o motor. Ver a explicacao junto do `install()`,
# no fim deste arquivo: o prefixo precisa ser um fato da arvore, porque ha dois
# caminhos para o mesmo binario e o de producao e `~/.local/bin`.
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
  set(CMAKE_INSTALL_PREFIX "$ENV{HOME}/.local" CACHE PATH
      "onde `cmake --install` poe o motor; e o mesmo de config.json:engine.binary" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -Wpedantic)

# The version the binary reports. Set here rather than in a header so there is
# one place to change it.
add_compile_definitions(WINNEX_VERSION="${PROJECT_VERSION}")

# OpenSSL: the system ships libssl.so.3 without the unversioned symlink that
# -lssl needs, so the library is located by name rather than by find_package.
find_package(Threads REQUIRED)

# ZLIB — `src/documento.cpp` infla os fluxos comprimidos de um PDF.
#
# Nao estava declarado, em nenhum commit, e o link de um build limpo falhava com
# `undefined reference to inflateInit2_`. O binario em producao funcionava porque
# o objeto antigo de `documento.cpp` ja estava em `build/` -- o mesmo padrao dos
# seis fontes fora da lista: um build que so existe enquanto o cache existir.
find_package(ZLIB REQUIRED)

# OPENMP — o llama.cpp vendorizado o usa, e sem ele o link falha.
#
# MEDIDO 2026-11-19, ao construir a imagem a partir de um contexto limpo:
# `ggml-quants.c: undefined reference to GOMP_parallel`. O llama.cpp foi
# compilado com `-fopenmp`, e as estaticas dele carregam as chamadas; quem as
# liga e o alvo final.
#
# O bloco de deteccao existia neste CMake e nao linkava nada -- `QUIET` sem
# `target_link_libraries`. O build local funcionava porque o binario anterior ja
# tinha libgomp resolvida; um build limpo nao tem como herdar isso.
find_package(OpenMP QUIET)

# A wheel must run on a machine that is not this one. OpenSSL 1.1 and 3.0 are
# not interchangeable at link time, so a dynamically linked engine binds to the
# build machine's version and fails on the next distribution. Static linking is
# the only way to ship one binary that works on both.
option(WINNEX_STATIC_OPENSSL "Link OpenSSL statically, for a portable binary" OFF)

find_library(SSL_LIB NAMES ssl libssl.so.3)
find_library(CRYPTO_LIB NAMES crypto libcrypto.so.3)
if(NOT SSL_LIB OR NOT CRYPTO_LIB)
  message(FATAL_ERROR "OpenSSL not found (needed for HTTPS)")
endif()

# Headers may live in the system prefix or in a vendored copy; both are tried.
find_path(OPENSSL_INCLUDE openssl/ssl.h
          HINTS /usr/include
                $ENV{HOME}/.cache/node-gyp/22.22.0/include/node)
if(NOT OPENSSL_INCLUDE)
  message(FATAL_ERROR "openssl/ssl.h not found")
endif()

add_library(winnex_code_cpp_core STATIC
  src/http.cpp
  src/message.cpp
  src/tools.cpp
  src/roteador.cpp
  src/search_tool.cpp
  src/scan.cpp
  src/foundation.cpp
  src/checkpoint.cpp
  src/media.cpp
  src/web_tool.cpp
  src/plugin.cpp
  src/subagent.cpp
  src/tui.cpp
  src/client.cpp
  src/openai_wire.cpp
  src/hrr.cpp
  src/memory_index.cpp
  src/session.cpp
  src/retry.cpp
  src/context.cpp
  src/local_model.cpp
  src/stream.cpp
  src/mcp.cpp
  src/worm.cpp
  src/memory.cpp
  src/environment.cpp
  src/stack.cpp
  src/init.cpp
  src/credentials.cpp
  src/fleet.cpp
  src/license.cpp
  src/fat32.cpp
  src/providers.cpp
  src/prompts.cpp
  src/cli_options.cpp
  src/cli_dispatch.cpp
  src/app_boot.cpp
  src/app_report.cpp
  # O RAMO DOS ANEXOS E DO OCR NUNCA ENTROU NESTA LISTA.
  #
  # Medido em 2026-11-19: seis fontes existiam em `src/`, eram usados por
  # `tools.cpp` e `main.cpp`, e nao constavam aqui. O build de producao
  # funcionava porque `build/` tinha objetos antigos deles; um clone novo
  # falhava na linkagem com `undefined reference to
  # winnex::texto_extraido_cacheado`, e a causa (um arquivo fora da lista) nao
  # se parece com o sintoma (um simbolo ausente).
  #
  # A regra que isto ensina: o CMakeLists e a unica lista. Um arquivo que
  # compila por acidente de cache e um arquivo que desaparece no proximo build
  # limpo, e a documentacao de dependencias ja o descrevia como se existisse.
  src/anexo.cpp
  src/anexos.cpp
  src/anexos_cli.cpp
  src/documento.cpp
  src/ocr.cpp
  src/busca.cpp
  src/busca_madhava.cpp
  # A BASE VETORIAL EM CAMADAS (§54): a estrutura do ZVEC com a matematica
  # do Madhava. Ver `include/winnex/madhava_bd.hpp`.
  src/madhava_bd.cpp
  # O MADHAVA VENDORIZADO — a peça que `busca_madhava.cpp` inclui.
  #
  # Medido em 2026-11-19: nem estes tres fontes nem `busca_madhava.cpp` estavam
  # nesta lista, em NENHUM commit. `busca_madhava.cpp` e o unico arquivo que
  # inclui `winnex_madhava.hpp`, entao um clone do repositorio falhava com
  # "winnex_madhava/winnex_madhava.hpp: No such file or directory" — e o binario
  # em producao funcionava porque `build/` ja tinha os objetos de uma sessao
  # anterior em que alguem os compilou a mao.
  #
  # OpenCL NAO e dependencia de link: `speed_opencl.cpp` alcanca a biblioteca
  # por `dlopen` em tempo de execucao, e sem ela o motor cai para CPU. E por
  # isso que o bloco nao precisa de find_package.
  third_party/madhava/src/winnex_madhava.cpp
  third_party/madhava/src/speed_cpu.cpp
  third_party/madhava/src/speed_opencl.cpp
  # `src/ccr.cpp` listed here after the file was deleted on 2026-11-16.
  #
  # The existing build kept working because CMake had already generated its
  # makefiles; the reference only surfaced when the cache was regenerated, and
  # then it blocked EVERY build from a clean tree with "Cannot find source
  # file". A file list that names a missing file is a build that cannot be
  # reproduced from the repository -- which is the one thing a build must do.
)
# O header do madhava vendorizado. PUBLIC porque `busca_madhava.hpp` expoe
# tipos que vem dele, e um chamador que inclua o header do motor precisa
# alcancar o mesmo include.
target_include_directories(winnex_code_cpp_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/madhava/include
  # Os headers OpenCL vendorizados: `speed_opencl.cpp` inclui <CL/cl.h>.
  # A biblioteca em si e alcancada por dlopen, entao so o header e necessario.
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/madhava/vendor
)

target_include_directories(winnex_code_cpp_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party
  ${OPENSSL_INCLUDE}
)

# WHERE THE SHIPPED DATA LIVES, compiled in.
#
# `providers_path()` walks up from /proc/self/exe to find providers.json, which
# works for an in-tree build (`build/winnex-code`) and for an install (share/),
# and fails for an out-of-tree build (`cmake -B /tmp/x`), where the binary's
# ancestors lead to /tmp and nothing else.
#
# MEASURED: a clean out-of-tree build fell back to the built-in Anthropic entry
# and offered ONE provider instead of nine; the test suite caught it only when
# run from that build, which is why the audit gate builds in-tree.
#
# The source directory is therefore compiled in as the last resort. It is not a
# runtime dependency: an installed binary never reaches this branch, because the
# share/ copy is found first.
target_compile_definitions(winnex_code_cpp_core PRIVATE
  WINNEX_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)
if(WINNEX_STATIC_OPENSSL)
  # The static archives, found by name because manylinux does not put them in
  # the default search path.
  find_library(SSL_STATIC NAMES libssl.a)
  find_library(CRYPTO_STATIC NAMES libcrypto.a)
  if(NOT SSL_STATIC OR NOT CRYPTO_STATIC)
    message(FATAL_ERROR "WINNEX_STATIC_OPENSSL=ON needs libssl.a and libcrypto.a")
  endif()
  target_link_libraries(winnex_code_cpp_core PUBLIC ${SSL_STATIC} ${CRYPTO_STATIC} Threads::Threads ${CMAKE_DL_LIBS})
  message(STATUS "OpenSSL: static (${SSL_STATIC})")
else()
  target_link_libraries(winnex_code_cpp_core PUBLIC ${SSL_LIB} ${CRYPTO_LIB} Threads::Threads ZLIB::ZLIB)
endif()

# O OCR E UM IRMAO NA ARVORE, NAO UM CAMINHO NA MAQUINA.
#
# `winnex-ai-os/ocr/llama.cpp` fica ao lado de `winnex-ai-os/core`. O padrao
# aponta para o irmao por caminho relativo, e `WINNEX_LLAMA_DIR` continua
# existindo para um build contra outra arvore.
#
# MEDIDO 2026-11-19: este bloco nao existia no CMakeLists, e o binario
# reconstruido saiu SEM OCR — `readelf -d` nao mostrava nenhuma libmtmd. O OCR
# funcionava em producao porque o binario instalado era de uma sessao anterior,
# com o bloco ainda presente. E o mesmo padrao dos nove fontes fora da lista:
# o artefato antigo escondia a configuracao ausente.
# ── A CHAVE PARA DESLIGAR O LLAMA.CPP POR COMPLETO (§138) ───────────────
#
# MEDIDO 2026-11-29: não havia COMO desligar. `WINNEX_LLAMA_DIR` vazio não
# bastava — o bloco abaixo auto-detecta `../ocr/llama.cpp` e reativa o OCR
# mesmo quando o chamador pede o contrário. Passar `-DWINNEX_LLAMA_DIR=""`
# resultava em "OCR: sibling tree found", ou seja, a intenção do chamador era
# sobreposta pela conveniência do build.
#
# `WINNEX_SEM_LLAMA=ON` é a chave explícita: ela vence a auto-detecção, não
# define `WINNEX_COM_OCR`, não inclui headers do llama, não linka nenhuma das
# cinco .so — e o `ocr.cpp` compila o ramo de recusa (ocr_disponivel()=false),
# que devolve "ilegivel" para PDF sem camada de texto em vez de falhar.
#
# O que se perde está declarado em `core/src/anexos.cpp:1277`: um PDF cuja
# página é imagem passa a sair como `extracao = "ilegivel"`. O produto continua
# inteiro; ele deixa de ler PDF escaneado.
option(WINNEX_SEM_LLAMA "Build without llama.cpp: no OCR for scanned PDFs" OFF)

set(WINNEX_LLAMA_DIR "" CACHE PATH
    "Path to a built llama.cpp tree (enables OCR when set)")
if(WINNEX_SEM_LLAMA)
  set(WINNEX_LLAMA_DIR "" CACHE PATH "" FORCE)
  message(STATUS "OCR: DESLIGADO por WINNEX_SEM_LLAMA — sem llama.cpp, "
                 "PDF escaneado sai como 'ilegivel'")
elseif(NOT WINNEX_LLAMA_DIR)
  set(_irmao "${CMAKE_CURRENT_SOURCE_DIR}/../ocr/llama.cpp")
  if(EXISTS "${_irmao}/build/bin")
    set(WINNEX_LLAMA_DIR "${_irmao}")
    message(STATUS "OCR: sibling tree found at ${_irmao}")
  endif()
endif()

set(WINNEX_PROJECT_VERSION "${PROJECT_VERSION}")
set(WINNEX_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
# O MANIFESTO DE VERSOES DE CADA PECA, gerado no configure.
#
# Medido em 2026-11-19: o motor reportava 0.1.0 (o VERSION do project(), parado
# ha semanas) e o gateway reportava 3.0.0 (um literal em gateway.py:6819).
# Nenhum dos dois descrevia o codigo em execucao -- os dois eram mantidos a mao,
# entao mediam diligencia, nao estado.
#
# Um numero derivado do codigo nao pode mentir: se o fonte muda, ele muda.
include(${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_manifest.cmake)

if(WINNEX_LLAMA_DIR)
  # ONDE AS BIBLIOTECAS CAEM DEPENDE DE COMO O LLAMA.CPP FOI CONSTRUIDO.
  #
  # MEDIDO 2026-11-19, ao construir a imagem: com BUILD_SHARED_LIBS=OFF as
  # estaticas ficam em `build/src/libllama.a` e `build/ggml/src/libggml.a`;
  # com ON, as .so ficam em `build/bin`. Procurar so em `build/bin` reprovava
  # um llama.cpp que tinha acabado de compilar corretamente, e a mensagem
  # ("Build llama.cpp first") mandava fazer o que ja havia sido feito.
  #
  # A lista cobre os dois layouts. Sem ela, o unico build que funciona e o que
  # ja existia -- que e exatamente o defeito que esta arvore tinha.
  set(_llama_bin "${WINNEX_LLAMA_DIR}/build/bin")
  set(_llama_busca
        "${_llama_bin}"
        "${WINNEX_LLAMA_DIR}/build/src"
        "${WINNEX_LLAMA_DIR}/build/ggml/src"
        "${WINNEX_LLAMA_DIR}/build/tools/mtmd")
  find_library(MTMD_LIB NAMES mtmd HINTS ${_llama_busca})
  find_library(LLAMA_LIB NAMES llama HINTS ${_llama_busca})
  find_library(GGML_LIB NAMES ggml HINTS ${_llama_busca})
  # As estaticas do ggml nao vem junto na ordem do link; cada uma precisa ser
  # nomeada, senao o link falha com "undefined reference to ggml_abort".
  find_library(GGML_BASE_LIB NAMES ggml-base HINTS ${_llama_busca})
  find_library(GGML_CPU_LIB NAMES ggml-cpu HINTS ${_llama_busca})
  # O mtmd usa SHA-256 do proprio llama.cpp para nomear o cache do vision
  # projector. A estatica mora em build/vendor/hash e, como todas as outras,
  # nao vem junto na ordem do link -- o simbolo aparece como
  # "undefined reference to hash_sha256_hex" e o nome nao sugere "llama.cpp".
  find_library(VENDOR_HASH_LIB NAMES vendor-hash
               HINTS ${_llama_busca} "${WINNEX_LLAMA_DIR}/build/vendor/hash")
  if(NOT MTMD_LIB OR NOT LLAMA_LIB OR NOT GGML_LIB)
    message(FATAL_ERROR
      "WINNEX_LLAMA_DIR is ${WINNEX_LLAMA_DIR} but the libraries are not under "
      "${_llama_bin}. Build llama.cpp first.")
  endif()
  target_include_directories(winnex_code_cpp_core PRIVATE
    "${WINNEX_LLAMA_DIR}/include"
    "${WINNEX_LLAMA_DIR}/tools/mtmd"
    "${WINNEX_LLAMA_DIR}/ggml/include")
  target_compile_definitions(winnex_code_cpp_core PRIVATE WINNEX_COM_OCR=1)
  target_link_libraries(winnex_code_cpp_core PUBLIC
    "${MTMD_LIB}" "${LLAMA_LIB}" "${GGML_LIB}")
  if(GGML_BASE_LIB)
    target_link_libraries(winnex_code_cpp_core PUBLIC "${GGML_BASE_LIB}")
  endif()
  if(VENDOR_HASH_LIB)
    target_link_libraries(winnex_code_cpp_core PUBLIC "${VENDOR_HASH_LIB}")
  endif()
  if(GGML_CPU_LIB)
    target_link_libraries(winnex_code_cpp_core PUBLIC "${GGML_CPU_LIB}")
  endif()
  message(STATUS "OCR: enabled (llama.cpp at ${WINNEX_LLAMA_DIR})")
else()
  message(STATUS "OCR: disabled (set WINNEX_LLAMA_DIR to enable)")
endif()

# O BINARIO CARREGA AS PROPIAS DEPENDENCIAS — E ISSO FECHA DOIS GARGALOS DE UMA VEZ.
#
# O QUE ESTAVA ERRADO. O RUNPATH do binario era um caminho ABSOLUTO escrito pela
# regra automatica do CMake para as bibliotecas estaticas do llama.cpp:
#
#     RUNPATH  <árvore>/ocr/llama.cpp/build/bin
#
# Duas consequencias, ambas medidas em 2026-11-19:
#
#   1. `TREE.md` §6 dizia "mover a arvore quebra o binario". Confirmado: o
#      caminho morre dentro do `Dockerfile`, onde a arvore e `/src/core` e o
#      OCR e `/build/llama.cpp`. O `readelf` do binario da imagem mostrava
#      `<$HOME>/...` — um diretorio que nao existe la.
#
#   2. `cmake --install` nao copiava `libllama.so.1` nem `libmtmd.so.1`. O
#      binario instalado morria em "error while loading shared libraries:
#      libmtmd.so.1: cannot open shared object file". Instalar exigia, alem do
#      comando, saber que faltava copiar duas `.so` a mao.
#
# A CORRECAO. `$ORIGIN` e o diretorio do proprio executavel, resolvido pelo
# carregador em tempo de execucao — nao em tempo de link. As dependencias do
# OCR passam a ser instaladas AO LADO do binario (`lib/winnex-code/`), e o
# RUNPATH aponta para `$ORIGIN/../lib/winnex-code`. Mover a arvore deixa de
# quebrar nada; a relacao vira relativa, como o resto da arvore ja e.
#
# DOIS CAMINHOS PARA `$ORIGIN`, PORQUE HA DOIS LUGARES ONDE O BINARIO VIVE.
#
# `$ORIGIN` e relativo ao executavel, entao o mesmo texto resolve para lugares
# diferentes conforme o binario esteja em `build/` ou instalado em `bin/`:
#
#     build/test_tools        -> $ORIGIN/../lib/winnex-code = core/lib/winnex-code
#     ~/.local/bin/winnex-code -> $ORIGIN/../lib/winnex-code = ~/.local/lib/winnex-code
#
# MEDIDO 2026-11-19 13:35: so com `$ORIGIN/../lib/winnex-code`, os 15 binarios
# de teste em `build/` passaram a falhar com "libmtmd.so.1: cannot open shared
# object file" — porque `core/lib/` nao existe. A instalacao estava certa e o
# BUILD estava quebrado, o que e pior: a suite inteira deixou de rodar e o
# motivo aparecia so em 22/37.
#
# Por isso a lista tem os dois: o diretorio do artefato instalado primeiro, o
# irmao do llama.cpp depois (que e onde o build resolve). O carregador tenta em
# ordem e usa o primeiro que existir.
#
# Sem `CMAKE_BUILD_WITH_INSTALL_RPATH`: o build e a instalacao resolvem por
# caminhos diferentes, e forcar o mesmo texto nos dois e o que produziu o erro
# acima. O que une os dois e o CONTEUDO do binario, e e isso que
# `checklist.py:versions_manifest` compara.
# RPATH: O COMPORTAMENTO PADRAO DO CMAKE, QUE E O DAS DISTRIBUICOES.
#
# Eu tinha inventado um symlink para forcar o mesmo RUNPATH no build e na
# instalacao. Isso era errado, e a razao esta no FHS e no proprio CMake:
#
#   No BUILD, o binario vive em `build/` e as bibliotecas em outro lugar. O
#   CMake poe o caminho ABSOLUTO no BUILD_RPATH — este e o unico momento em que
#   um caminho absoluto e correto, porque descreve esta maquina, nesta
#   configuracao. Nada e instalado ainda; nao ha o que ser relativo a.
#
#   Na INSTALACAO, `$ORIGIN/../lib/winnex-code` — relativo ao executavel, que e
#   o que torna o pacote movel. As `.so` vao junto (ver `install(DIRECTORY)` no
#   fim do arquivo).
#
# Este e exatamente o par que o CMake produz por padrao quando
# `CMAKE_BUILD_WITH_INSTALL_RPATH` esta OFF. O systemd faz o mesmo: `/usr/lib/
# systemd/systemd` tem `RUNPATH=/lib/systemd`, e o binario daquele build teve
# outro. Build e artefato instalado NAO sao o mesmo arquivo, e nao devem ser.
#
# O QUE ISSO QUEBRAVA NO `checklist.py` — e a correcao de la, nao aqui.
# `versions.manifest` comparava os dois binarios BYTE A BYTE, o que exigia que
# fossem identicos — ou seja, exigia justamente o que a engenharia proibe. A
# comparacao correta e a que a distro usa para dizer "este binario veio daquele
# build": o hash do codigo, nao do arquivo linkado. Ver `checklist.py`.
if(NOT DEFINED CMAKE_BUILD_WITH_INSTALL_RPATH)
  set(CMAKE_BUILD_WITH_INSTALL_RPATH OFF)
endif()
if(WINNEX_LLAMA_DIR)
  set(CMAKE_INSTALL_RPATH "$ORIGIN/../lib/winnex-code")
endif()

add_executable(winnex src/main.cpp)
target_link_libraries(winnex PRIVATE winnex_code_cpp_core)


# Plugins are shared objects with a C ABI, built separately from the host so
# they can be rebuilt without relinking the agent.
add_library(winnex_stack_plugin MODULE plugins/winnex_stack.c)
set_target_properties(winnex_stack_plugin PROPERTIES
  PREFIX "" OUTPUT_NAME "winnex_stack" LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins")
target_link_libraries(winnex_code_cpp_core PUBLIC ${CMAKE_DL_LIBS})

# OPENMP: exigido pelas estaticas do llama.cpp (`GOMP_parallel` em
# ggml-quants.c). Ligado aqui, depois que o alvo existe e depois do ZLIB,
# porque a ordem do link importa para arquivos estaticos.
if(OpenMP_CXX_FOUND)
  target_link_libraries(winnex_code_cpp_core PUBLIC OpenMP::OpenMP_CXX)
  message(STATUS "OpenMP: linked (required by the vendored llama.cpp)")
endif()

# The container runner. Same C ABI as the stack plugin, for the same reason:
# shelling out to Docker needs no dependency and no shared type.
add_library(winnex_container_plugin MODULE plugins/winnex_container.c)
set_target_properties(winnex_container_plugin PROPERTIES
  PREFIX "" OUTPUT_NAME "winnex_container" LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins")

enable_testing()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_http.cpp")
  add_executable(test_http tests/test_http.cpp)
  target_link_libraries(test_http PRIVATE winnex_code_cpp_core)
  add_test(NAME http COMMAND test_http)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_message.cpp")
  add_executable(test_message tests/test_message.cpp)
  target_link_libraries(test_message PRIVATE winnex_code_cpp_core)
  add_test(NAME message COMMAND test_message)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tools.cpp")
  add_executable(test_tools tests/test_tools.cpp)
  target_link_libraries(test_tools PRIVATE winnex_code_cpp_core)
  add_test(NAME tools COMMAND test_tools)
endif()

# O CLI, que ficou sem teste quando saiu do `main.cpp`.
#
# MEDIDO 2026-11-19: 973 linhas novas (`cli_options`, `cli_dispatch`,
# `app_boot`, `app_report`) e `testes/run.py` dizia "5/5 suites passam". A suite
# estava verde e nao dizia nada sobre o codigo recem-escrito — o mesmo defeito
# que `TREE.md` §4 descreve sobre as linhas "SEM SUITE".
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli_options.cpp")
  add_executable(test_cli_options tests/test_cli_options.cpp)
  target_link_libraries(test_cli_options PRIVATE winnex_code_cpp_core)
  add_test(NAME cli_options COMMAND test_cli_options)
endif()

# AS ROTAS DE DIAGNOSTICO QUE O GATEWAY CHAMAVA E O BINARIO NAO TINHA.
#
# MEDIDO 2026-11-21: o gateway chamava `--listar-anexos`, `--resumo-anexos`,
# `--medir-atribuicao` e `--escada` a cada turno; nenhuma existia. O subprocesso
# voltava `exit=2` e o gateway engolia em estrutura vazia COM STATUS 200 — o
# `/demo/relevancia` registrou 43.566 respostas 200 dessa falha. Nao havia teste
# porque a rota nao existia, e um teste que nao compila nao falha.
#
# ESTE TESTE RODA O BINARIO DE VERDADE, num diretorio temporario: o consumidor
# fala com o executavel, e era a linha de comando que estava quebrada.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_anexos_cli.cpp")
  add_executable(test_anexos_cli tests/test_anexos_cli.cpp)
  target_link_libraries(test_anexos_cli PRIVATE winnex_code_cpp_core)
  add_test(NAME anexos_cli COMMAND test_anexos_cli
           WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  # 77 e' o skip do CTest: sem o binario nao ha o que testar, e o relatorio diz
  # isso em vez de contar um "passou" que nao verificou nada.
  set_tests_properties(anexos_cli PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_app_report.cpp")
  add_executable(test_app_report tests/test_app_report.cpp)
  target_link_libraries(test_app_report PRIVATE winnex_code_cpp_core)
  add_test(NAME app_report COMMAND test_app_report)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_client.cpp")
  add_executable(test_client tests/test_client.cpp)
  target_link_libraries(test_client PRIVATE winnex_code_cpp_core)
  add_test(NAME client COMMAND test_client)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_local_classify.cpp")
  add_executable(test_local_classify tests/test_local_classify.cpp)
  target_link_libraries(test_local_classify PRIVATE winnex_code_cpp_core)
  add_test(NAME local_classify COMMAND test_local_classify)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_client_wire.cpp")
  add_executable(test_client_wire tests/test_client_wire.cpp)
  target_link_libraries(test_client_wire PRIVATE winnex_code_cpp_core)
  add_test(NAME client_wire COMMAND test_client_wire)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_openai_wire.cpp")
  add_executable(test_openai_wire tests/test_openai_wire.cpp)
  target_link_libraries(test_openai_wire PRIVATE winnex_code_cpp_core)
  add_test(NAME openai_wire COMMAND test_openai_wire)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_memory_scope.cpp")
  add_executable(test_memory_scope tests/test_memory_scope.cpp)
  target_link_libraries(test_memory_scope PRIVATE winnex_code_cpp_core)
  add_test(NAME memory_scope COMMAND test_memory_scope)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_memory_index.cpp")
  add_executable(test_memory_index tests/test_memory_index.cpp)
  target_link_libraries(test_memory_index PRIVATE winnex_code_cpp_core)
  add_test(NAME memory_index COMMAND test_memory_index)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hrr.cpp")
  add_executable(test_hrr tests/test_hrr.cpp)
  target_link_libraries(test_hrr PRIVATE winnex_code_cpp_core)
  add_test(NAME hrr COMMAND test_hrr)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cost.cpp")
  add_executable(test_cost tests/test_cost.cpp)
  target_link_libraries(test_cost PRIVATE winnex_code_cpp_core)
  add_test(NAME cost COMMAND test_cost)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_session.cpp")
  add_executable(test_session tests/test_session.cpp)
  target_link_libraries(test_session PRIVATE winnex_code_cpp_core)
  add_test(NAME session COMMAND test_session)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_retry.cpp")
  add_executable(test_retry tests/test_retry.cpp)
  target_link_libraries(test_retry PRIVATE winnex_code_cpp_core)
  add_test(NAME retry COMMAND test_retry)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_context.cpp")
  add_executable(test_context tests/test_context.cpp)
  target_link_libraries(test_context PRIVATE winnex_code_cpp_core)
  add_test(NAME context COMMAND test_context)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_local_model.cpp")
  add_executable(test_local_model tests/test_local_model.cpp)
  target_link_libraries(test_local_model PRIVATE winnex_code_cpp_core)
  add_test(NAME local_model COMMAND test_local_model)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_stream.cpp")
  add_executable(test_stream tests/test_stream.cpp)
  target_link_libraries(test_stream PRIVATE winnex_code_cpp_core)
  add_test(NAME stream COMMAND test_stream)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mcp.cpp")
  add_executable(test_mcp tests/test_mcp.cpp)
  target_link_libraries(test_mcp PRIVATE winnex_code_cpp_core)
  add_test(NAME mcp COMMAND test_mcp)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_checkpoint.cpp")
  add_executable(test_checkpoint tests/test_checkpoint.cpp)
  target_link_libraries(test_checkpoint PRIVATE winnex_code_cpp_core)
  add_test(NAME checkpoint COMMAND test_checkpoint)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_foundation.cpp")
  add_executable(test_foundation tests/test_foundation.cpp)
  target_link_libraries(test_foundation PRIVATE winnex_code_cpp_core)
  add_test(NAME foundation COMMAND test_foundation)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_scan.cpp")
  add_executable(test_scan tests/test_scan.cpp)
  target_link_libraries(test_scan PRIVATE winnex_code_cpp_core)
  add_test(NAME scan COMMAND test_scan)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_subagent.cpp")
  add_executable(test_subagent tests/test_subagent.cpp)
  target_link_libraries(test_subagent PRIVATE winnex_code_cpp_core)
  add_test(NAME subagent COMMAND test_subagent)
endif()

add_executable(test_plugin tests/test_plugin.cpp)
target_link_libraries(test_plugin PRIVATE winnex_code_cpp_core ${CMAKE_DL_LIBS})
add_test(NAME plugin COMMAND test_plugin)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_media.cpp")
  add_executable(test_media tests/test_media.cpp)
  target_link_libraries(test_media PRIVATE winnex_code_cpp_core)
  add_test(NAME media COMMAND test_media)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_worm.cpp")
  add_executable(test_worm tests/test_worm.cpp)
  target_link_libraries(test_worm PRIVATE winnex_code_cpp_core)
  add_test(NAME worm COMMAND test_worm)
endif()

# ── O CORPO DO PROMPT ESCOLHIDO POR NOME (2026-12-11) ────────────────────
#
# O teste compara o conjunto "agente" do prompts.json com o corpo que estava
# compilado, BYTE A BYTE. Uma refatoração que muda um caractere muda o
# comportamento do agente sem o produto parar de funcionar — e é essa a classe
# de defeito que ele fecha.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_prompts.cpp")
  add_executable(test_prompts tests/test_prompts.cpp)
  target_link_libraries(test_prompts PRIVATE winnex_code_cpp_core)
  # `WINNEX_SOURCE_DIR` VAI POR AMBIENTE: o teste compara o prompts.json DO
  # REPOSITORIO com o corpo embutido, e o caminho tem de vir de fora — subir
  # do build/ por conta propria seria adivinhar. Sem essa variavel o teste
  # pula, e o ctest conta o pulo.
  add_test(NAME prompts COMMAND test_prompts)
  set_tests_properties(prompts PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60
    ENVIRONMENT "WINNEX_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}")
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_memory.cpp")
  add_executable(test_memory tests/test_memory.cpp)
  target_link_libraries(test_memory PRIVATE winnex_code_cpp_core)
  add_test(NAME memory COMMAND test_memory)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_environment.cpp")
  add_executable(test_environment tests/test_environment.cpp)
  target_link_libraries(test_environment PRIVATE winnex_code_cpp_core)
  add_test(NAME environment COMMAND test_environment)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_stack.cpp")
  add_executable(test_stack tests/test_stack.cpp)
  target_link_libraries(test_stack PRIVATE winnex_code_cpp_core)
  add_test(NAME stack COMMAND test_stack)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_init.cpp")
  add_executable(test_init tests/test_init.cpp)
  target_link_libraries(test_init PRIVATE winnex_code_cpp_core)
  add_test(NAME init COMMAND test_init)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_credentials.cpp")
  add_executable(test_credentials tests/test_credentials.cpp)
  target_link_libraries(test_credentials PRIVATE winnex_code_cpp_core)
  add_test(NAME credentials COMMAND test_credentials)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fleet.cpp")
  add_executable(test_fleet tests/test_fleet.cpp)
  target_link_libraries(test_fleet PRIVATE winnex_code_cpp_core)
  add_test(NAME fleet COMMAND test_fleet)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fat32.cpp")
  add_executable(test_fat32 tests/test_fat32.cpp)
  target_link_libraries(test_fat32 PRIVATE winnex_code_cpp_core)
  add_test(NAME fat32 COMMAND test_fat32)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ccr.cpp")
  add_executable(test_ccr tests/test_ccr.cpp)
  target_link_libraries(test_ccr PRIVATE winnex_code_cpp_core)
  add_test(NAME ccr COMMAND test_ccr)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_license.cpp")
  add_executable(test_license tests/test_license.cpp)
  target_link_libraries(test_license PRIVATE winnex_code_cpp_core)
  add_test(NAME license COMMAND test_license)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_providers.cpp")
  add_executable(test_providers tests/test_providers.cpp)
  target_link_libraries(test_providers PRIVATE winnex_code_cpp_core)
  add_test(NAME providers COMMAND test_providers)
endif()

# The stick builder. A separate binary on purpose: it is run once, on a machine
# that has docker and cpio, and the agent must not carry it. It also has to be
# able to refuse a device, which means it has to be the thing the user runs.
#
# Guarded by existence: the boot image does not copy tools/, and an unguarded
# add_executable turned that into a configure error that stopped the whole
# build — measured while adding the graphical configurator.
# The stick builder is part of the agent binary now: `winnex-code stick ...`.
# It stays a separate compilation unit, so a change to the image layout does not
# force a rebuild of the agent loop, but it links into the same executable.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/winnex_stick.cpp")
  target_sources(winnex_code_cpp_core PRIVATE tools/winnex_stick.cpp)
else()
  # A stub, not an omission. `main` calls winnex_stick_main unconditionally, so
  # leaving the source out produced "undefined reference to
  # winnex::winnex_stick_main" and stopped the whole link — measured while
  # fixing the boot image, which copies the source tree selectively. The stub
  # makes the subcommand exist and say it is unavailable, which is a runtime
  # answer instead of a build failure.
  target_sources(winnex_code_cpp_core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tools/stick_stub.cpp")
endif()

# O PREFIXO DE INSTALACAO E UM FATO DA ARVORE, NAO UM ARGUMENTO.
#
# MEDIDO 2026-11-19 13:00: `checklist.py` reprovava `versions.manifest` com
#
#     FALHA the installed engine (<$HOME>/.local/bin/winnex-code)
#     differs from the one this tree builds (core/build/winnex-code)
#
# e o binario em producao estava 13 horas atras da arvore — sem a correcao do
# modo `environment`, sem o ramo que ele adiciona. A causa nao foi alguem
# esquecer de instalar: foi que instalar exigia lembrar de um caminho. O
# `install(TARGETS ...)` abaixo nao declara destino absoluto, entao o DEFAULT
# era /usr/local, e o binario que os servicos usam mora em ~/.local/bin. Dois
# caminhos para uma coisa so, e nenhum deles escrito em lugar nenhum.
#
# Agora o destino tem UM dono: este `set` e o `install`, ao lado. Quem tem a
# arvore roda `cmake --install build --prefix ~/.local` e o resultado e o que os
# servicos executam. `config.json` continua declarando o MESMO caminho em
# `engine.binary` — e `checklist.py:versions_manifest` compara os dois bytes a
# bytes, entao uma divergencia futura falha em vez de passar em silencio.
#
# O prefixo e fixado no topo deste arquivo (`CMAKE_INSTALL_PREFIX`, quando o
# usuario nao passou um). Aqui fica so o `install` que o usa.

# One command. The binary carries the agent, the stick builder and the
# installer, so `install` puts exactly one file in PATH.
set_target_properties(winnex PROPERTIES OUTPUT_NAME "winnex-code")

# A ORDEM DESTAS QUATRO REGRAS E DELIBERADA: AS BIBLIOTECAS VEM PRIMEIRO.
#
# MEDIDO 2026-11-19 13:24, nesta ordem (binario, plugins, libs): o `install`
# copiou o executavel, falhou nos plugins e PAROU. As `.so` do OCR ficaram por
# copiar, e o binario que os servicos acionam passou a morrer com
#
#     error while loading shared libraries: libmtmd.so.1
#
# Ou seja: a instalacao quebrou o sistema de producao por alguns minutos, e por
# uma razao que nao tem a ver com o conteudo de nenhuma peca — so com a ordem em
# que as linhas foram escritas. Com o binario por ULTIMO, uma falha nos plugins
# interrompe antes de trocar o executavel, e o que esta em producao continua o
# que estava. Instalar deve ser tudo-ou-nada na pratica, ja que nao ha transacao.
if(WINNEX_LLAMA_DIR)
  # As `.so` do OCR viajam com o binario. Sao duas (`libmtmd.so.1`,
  # `libllama.so.1`) e as que elas mesmas pedem; o glob pega as versoes reais
  # (`libX.so.1.0.0`) e os symlinks de SONAME (`libX.so.1`), que e o nome que o
  # carregador procura no `NEEDED`.
  install(DIRECTORY "${_llama_bin}/"
          DESTINATION lib/winnex-code
          FILES_MATCHING PATTERN "lib*.so*")
endif()
install(TARGETS winnex_container_plugin winnex_stack_plugin
        LIBRARY DESTINATION lib/winnex-code)
install(FILES winnex_foundation.json providers.json DESTINATION share/winnex-code)
# O executavel, por ultimo: trocar o binario e o unico passo que muda o que
# esta rodando agora.
install(TARGETS winnex RUNTIME DESTINATION bin)

# The signing tool. NEVER installed: it holds the private key, and the engine
# holds only the public half. Built here so a release can be signed on this
# machine, and left out of every install rule on purpose.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/winnex_license_keygen.cpp")
  add_executable(winnex-license-keygen tools/winnex_license_keygen.cpp)
  target_link_libraries(winnex-license-keygen PRIVATE winnex_code_cpp_core)
endif()

# QUATRO SUITES EXISTIAM EM tests/ E NUNCA FORAM REGISTRADAS.
#
# Medido em 2026-11-19: `tests/test_anexo.cpp`, `test_busca.cpp`,
# `test_documento.cpp` e `test_http_request.cpp` estavam no repositorio e nao
# tinham `add_test`. O `ctest` reportava "33 testes" e as quatro nao rodavam --
# um numero verde que nao incluia o que se acreditava estar coberto.
#
# `test_anexo` e `test_documento` cobrem justamente o ramo que ficou fora da
# lista de fontes por semanas: e o mesmo descuido visto de dois angulos.
# `madhava_bd` ENTRA NESTA LISTA, e nao numa add_executable avulsa.
#
# MEDIDO 2026-11-26: o teste existir em `tests/` e nao estar registrado e' o
# defeito que este laco existe para evitar — `ctest` reporta verde sem rodar.
# Uma suite a mais aqui e' uma linha; uma suite fora daqui e' cobertura falsa.
foreach(_suite anexo busca documento http_request madhava_bd roteador quota_trechos recusa_nomeia_a_base)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_${_suite}.cpp")
    add_executable(test_${_suite} tests/test_${_suite}.cpp)
    target_link_libraries(test_${_suite} PRIVATE winnex_code_cpp_core)
    add_test(NAME ${_suite} COMMAND test_${_suite})
  endif()
endforeach()
