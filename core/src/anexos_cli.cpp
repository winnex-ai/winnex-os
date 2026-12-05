// anexos_cli.cpp — as rotas de diagnóstico que o gateway já chamava.
//
// Ver `anexos_cli.hpp` para por que existem e qual é o contrato. Aqui ficam as
// decisões de implementação, que são três:
//
// 1. NENHUMA ROTA INVENTA UM NÚMERO. O que não foi medido sai `null`, e não
//    zero. O painel distingue "0%" de "—" (`medidas == 0`), e uma rota que
//    trocasse um pelo outro apagaria a diferença que o produto vende.
//
// 2. ERRO SAI EM STDERR E COM CÓDIGO. Uma rota que não pode rodar (sem sessão,
//    sem registro, `--medir-atribuicao` sem `--vetores`) diz isso e sai != 0.
//    O gateway captura o código e devolve `{}` — o que é honesto, porque o
//    painel mostra ausência. O que NÃO se pode repetir é devolver `{}` com
//    código 0 e chamar isso de sucesso, que foi o defeito de 2026-11-21.
//
// 3. A MEDIÇÃO É DO MOTOR. `--medir-atribuicao` chama `medir_analise` e
//    `medir_resposta` — as mesmas funções que o resto do motor usa — e
//    PERSISTE. Uma segunda implementação da fração em Python seria a mesma
//    divergência que já custou uma sessão.

#include "winnex/anexos_cli.hpp"

#include <cstdint>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include <nlohmann/json.hpp>

#include "winnex/anexo.hpp"
#include "winnex/anexos.hpp"
#include "winnex/media.hpp"
#include "winnex/memory.hpp"
#include "winnex/session.hpp"
#include "winnex/worm.hpp"

using nlohmann::json;

namespace winnex {
namespace {

namespace fs = std::filesystem;

}  // namespace

//: O diretório da sessão, resolvido UMA vez.
//:
//: `$WNNEX_SESSION_DIR` é o que o gateway passa e o que o daemon usa para o
//: isolamento por conta. Sem ela, cai no padrão do usuário — o mesmo
//: `default_session_dir()` que o laço usa, para que a rota e o trabalho não
//: resolvam "sessão" para diretórios diferentes.
//:
//: ── ERA `static` DENTRO DO ANÔNIMO, E POR ISSO O `main.cpp` NÃO A ALCANÇAVA ──
//:
//: MEDIDO 2026-12-01: a função existia aqui desde sempre, correta, e o
//: `main.cpp` derivava o diretório da trilha WORM por conta própria — com
//: `default_session_dir()`, que NÃO olha `$WNNEX_SESSION_DIR`. O motor gravava
//: em `~/.winnex-agent/worm/` e o gateway procurava em `<sessão>/worm/`.
//:
//: A correção não é escrever a mesma lógica no `main`: é esta função deixar de
//: ser privada. "Onde fica a sessão" é um fato só, e a segunda implementação
//: dele diverge no primeiro caso em que a variável importa — que foi este.
std::string diretorio_da_sessao() {
    if (const char* s = std::getenv("WNNEX_SESSION_DIR"); s != nullptr && *s != '\0') {
        return s;
    }
    return default_session_dir();
}

namespace {

//: Grava uma linha JSON em stdout. É todo o protocolo destas rotas.
void emitir(const json& valor) {
    std::printf("%s\n", valor.dump(-1, ' ', false, json::error_handler_t::replace).c_str());
    std::fflush(stdout);
}

//: Falha de rota: uma linha legível em stderr e um código != 0.
//:
//: O gateway trata código != 0 como "sem dados" e devolve estrutura vazia com
//: 200 — o que é o comportamento certo para o painel. O que muda em relação ao
//: defeito anterior é que agora a mensagem existe em algum lugar, em vez de o
//: motor recusar a flag e o gateway engolir.
int falhar(const std::string& motivo) {
    std::fprintf(stderr, "error: %s\n", motivo.c_str());
    return 2;
}

//: Lê um arquivo de vetores float32 na forma que `embed_vetores.py` escreve:
//: `[consulta][anexo 1][anexo 2]...`, cada um com `dim` floats.
//:
//: Devolve falso e explica quando o tamanho não fecha. Um arquivo truncado
//: produziria um vetor de consulta lido de bytes que não são dele — e o cosseno
//: sairia de números inventados, que é pior que uma recusa.
bool ler_vetores(const std::string& caminho, int dim, std::vector<std::vector<float>>* out,
                 std::string* erro, std::vector<std::uint32_t>* dono = nullptr,
                 std::vector<std::string>* shas = nullptr,
                 std::vector<std::uint32_t>* paginas = nullptr) {
    if (dim <= 0) {
        *erro = "--dim-vetor precisa ser positivo";
        return false;
    }
    std::ifstream entrada(caminho, std::ios::binary);
    if (!entrada) {
        *erro = "não consegui abrir o arquivo de vetores: " + caminho;
        return false;
    }
    // ── DOIS FORMATOS, E O `magic` DISTINGUE ────────────────────────────
    //
    // O formato NOVO (`WNXC`) leva TODOS os chunks, o dono de cada um e o
    // trecho — é o que permite ao Madhava pontuar trechos em vez de
    // documentos. O ANTIGO é uma sequência plana de floats: consulta + um
    // vetor por anexo.
    //
    // Os dois continuam aceitos. Uma mudança de formato que quebra o leitor
    // antigo é uma migração, e migração no caminho de produção custa mais que
    // um campo de 4 bytes no começo do arquivo.
    std::uint32_t magic = 0;
    if (entrada.read(reinterpret_cast<char*>(&magic), sizeof(magic)) &&
        // ── O MAGIC CARREGA A VERSÃO, E ANTES NÃO CARREGAVA ──────────────
        //
        // MEDIDO 2026-11-26: subi o formato de 5 para 6 campos (a lista de
        // shas) e mantive o MESMO magic. Num arquivo V1, o leitor lia o
        // primeiro float do vetor de consulta como `n_shas` — 3.166.013.880 —
        // e o salto errava por gigabytes. Resultado: `textos=0`, o bloco de
        // trechos vazio, e o turno caía no caminho de 14.668 tokens.
        //
        // A regra do §54.9 já dizia que índice de outra versão se RECUSA, não
        // se lê torto. Eu apliquei no `madhava-bd` e não no `WNXC`.
        //
        // Dois magics, e o leitor decide por eles:
        //   0x574E5842 "WNXB"  v1 — 5 campos, sem shas
        //   0x574E5843 "WNXC"  v2 — 6 campos, com shas
        //   0x574E5844 "WNXD"  v3 — 7 campos, com shas E n_paginas (§177)
        (magic == 0x574E5844u || magic == 0x574E5843u || magic == 0x574E5842u)) {
        const bool tem_shas = (magic == 0x574E5844u || magic == 0x574E5843u);
        const bool tem_paginas = (magic == 0x574E5844u);
        std::uint32_t dim_arq = 0, n_consulta = 0, n_chunks = 0, n_anexos = 0;
        if (!entrada.read(reinterpret_cast<char*>(&dim_arq), sizeof(dim_arq)) ||
            !entrada.read(reinterpret_cast<char*>(&n_consulta), sizeof(n_consulta)) ||
            !entrada.read(reinterpret_cast<char*>(&n_chunks), sizeof(n_chunks)) ||
            !entrada.read(reinterpret_cast<char*>(&n_anexos), sizeof(n_anexos))) {
            *erro = "cabeçalho de vetores incompleto";
            return false;
        }
        // ── A LISTA DE SHAs, QUE DÁ ENDEREÇO AO `dono` ──────────────────
        //
        // MEDIDO 2026-11-26: o `dono` era a posição no CONJUNTO CODADO, e o
        // registro numera por outra ordem. O filtro por turno comparava os
        // dois, `docs` saía vazio, e o turno caía no caminho de 13.372 tok.
        //
        // Campo novo, e a ausência dele é LIDA: arquivo da versão 1 não tem a
        // lista, e o `dono` continua sendo posição — o chamador sabe qual dos
        // dois está lendo pelo `shas` vazio.
        // ── O `n_paginas` VEM ANTES DOS SHAS (§177: G1) ────────────────
        //
        // A ORDEM É A DO ESCRITOR, e ela é o que já errou duas vezes nesta
        // árvore. O `embed_vetores.py` grava, depois dos quatro contadores:
        //   n_shas + a lista, DEPOIS consulta, matriz, dono, PAGINAS, textos.
        //
        // O `n_paginas` fica no CABEÇALHO (junto de `n_shas`), e o VETOR fica
        // depois de `dono` — a página anda junto com o chunk, e é ali que o
        // leitor de textos começa a contar.
        std::uint32_t n_paginas = 0;
        if (tem_paginas &&
            !entrada.read(reinterpret_cast<char*>(&n_paginas), sizeof(n_paginas))) {
            *erro = "cabecalho WNXD sem n_paginas";
            return false;
        }
        std::uint32_t n_shas = 0;
        if (tem_shas &&
            entrada.read(reinterpret_cast<char*>(&n_shas), sizeof(n_shas)) &&
            n_shas > 0 && n_shas < 100000) {
            std::vector<std::string> lista;
            lista.reserve(n_shas);
            for (std::uint32_t i = 0; i < n_shas; i++) {
                std::uint32_t tam = 0;
                if (!entrada.read(reinterpret_cast<char*>(&tam), 4)) break;
                if (tam > 128) break;
                std::string h(tam, '\0');
                if (tam > 0 && !entrada.read(h.data(), tam)) break;
                lista.push_back(std::move(h));
            }
            if (shas != nullptr) *shas = std::move(lista);
        } else if (tem_shas) {
            // V2 SEM LISTA VÁLIDA: são 4 bytes que não são shas. Rebobina.
            entrada.seekg(-static_cast<std::streamoff>(sizeof(n_shas)), std::ios::cur);
        }
        // V1 não tem o campo: nada a rebobinar.
        if (static_cast<int>(dim_arq) != dim) {
            *erro = "o arquivo diz dim=" + std::to_string(dim_arq) +
                    " e --dim-vetor diz " + std::to_string(dim);
            return false;
        }
        // A CONSULTA VEM PRIMEIRO, e é ela que o chamador já espera em
        // `out->front()` — o contrato do formato antigo é preservado.
        out->clear();
        out->resize(1);
        (*out)[0].resize(dim);
        entrada.read(reinterpret_cast<char*>((*out)[0].data()),
                     static_cast<std::streamsize>(dim * sizeof(float)));
        // OS CHUNKS ENTRAM COMO "DOCUMENTOS" DO MADHAVA. É a mudança de
        // desenho: o ranking passa a pontuar o trecho, não o arquivo.
        std::vector<float> linha(dim);
        for (std::uint32_t c = 0; c < n_chunks; c++) {
            entrada.read(reinterpret_cast<char*>(linha.data()),
                         static_cast<std::streamsize>(dim * sizeof(float)));
            out->push_back(linha);
        }
        // O DONO VAI POR PARÂMETRO, e não dentro de `out`: os dois
        // chamadores de `ler_vetores` esperam `vector<vector<float>>`, e
        // mudar o tipo de retorno seria mudar o contrato por um campo.
        if (dono != nullptr) {
            dono->resize(n_chunks);
            entrada.read(reinterpret_cast<char*>(dono->data()),
                         static_cast<std::streamsize>(n_chunks * sizeof(std::uint32_t)));
        }
        // ── O VETOR DE PÁGINAS, DEPOIS DO `dono` E ANTES DOS TEXTOS ──────
        //
        // A ORDEM É A DO ESCRITOR (§177: G1). Ele grava, nesta sequência:
        //   ... consulta, matriz, dono, PAGINAS, textos ...
        //
        // O `n_paginas` do cabeçalho diz quantas. Um arquivo WNXC (v2) não
        // tem o campo nem o vetor: `paginas` fica vazia, e o chamador cita o
        // nome do arquivo como antes — a compatibilidade é declarada.
        if (paginas != nullptr) {
            paginas->clear();
            if (tem_paginas && n_paginas > 0 && n_paginas < 1000000u) {
                paginas->resize(n_paginas);
                entrada.read(reinterpret_cast<char*>(paginas->data()),
                             static_cast<std::streamsize>(n_paginas * sizeof(std::uint32_t)));
            }
        } else if (tem_paginas && n_paginas > 0 && n_paginas < 1000000u) {
            // O chamador não pediu as páginas, mas o arquivo as tem: pular o
            // vetor é obrigatório, senão o leitor de textos começa no lugar
            // errado — o desalinhamento que "não estoura, produz texto torto".
            entrada.seekg(static_cast<std::streamoff>(n_paginas * sizeof(std::uint32_t)),
                          std::ios::cur);
        }
        return true;
    }
    // Formato antigo: rebobina e lê tudo como floats.
    entrada.clear();
    entrada.seekg(0, std::ios::beg);
    std::vector<float> bruto;
    float valor = 0.0f;
    while (entrada.read(reinterpret_cast<char*>(&valor), sizeof(valor))) {
        bruto.push_back(valor);
    }
    if (bruto.empty() || bruto.size() % static_cast<std::size_t>(dim) != 0) {
        *erro = "o arquivo de vetores tem " + std::to_string(bruto.size())
              + " floats, que não é múltiplo de --dim-vetor " + std::to_string(dim);
        return false;
    }
    out->clear();
    for (std::size_t i = 0; i < bruto.size(); i += static_cast<std::size_t>(dim)) {
        out->emplace_back(bruto.begin() + static_cast<std::ptrdiff_t>(i),
                          bruto.begin() + static_cast<std::ptrdiff_t>(i + static_cast<std::size_t>(dim)));
    }
    return true;
}

}  // namespace (anônimo: só o que este arquivo usa)

//: Lê o arquivo de vetores COM os trechos — o formato `WNXC` completo.
//:
//: ── ESTA É A ÚNICA DESTE ARQUIVO COM LIGAÇÃO EXTERNA ───────────────────
//: Todo o resto vive num `namespace` anônimo: são rotas que só o `main`
//: despacha, e o linker não precisa vê-las. Esta precisa, porque o `main`
//: também usa os trechos para montar o bloco do prompt.
//:
//: MEDIDO 2026-11-25: a primeira versão ficou DENTRO do anônimo e o link
//: falhou com `undefined reference`. O `nm` explicou: nenhum símbolo `T` no
//: arquivo — tudo era `t`, interno.
//:
//: Delega ao `ler_vetores` para os vetores e o dono (uma implementação do
//: formato, não duas), e lê os textos aqui porque só este chamador os quer.
bool ler_vetores_com_textos(const std::string& caminho, int dim,
                           std::vector<std::vector<float>>* vetores,
                           std::string* erro,
                           std::vector<std::uint32_t>* dono,
                           std::vector<std::string>* textos,
                           std::vector<std::string>* shas,
                           std::vector<std::uint32_t>* paginas) {
    if (!ler_vetores(caminho, dim, vetores, erro, dono, shas, paginas)) return false;
    if (dono == nullptr || dono->empty()) {
        // Formato antigo: não há trechos. O chamador cai no ranking padrão.
        if (textos != nullptr) textos->clear();
        return true;
    }
    std::ifstream entrada(caminho, std::ios::binary);
    if (!entrada) {
        *erro = "não consegui reabrir o arquivo de vetores";
        return false;
    }
    // PULA O QUE O `ler_vetores` JÁ CONSUMIU: cabeçalho + consulta + chunks
    // + dono. O `texto` vem logo depois, e o deslocamento é a soma exata.
    std::uint32_t magic = 0, dim_arq = 0, n_consulta = 0, n_chunks = 0, n_anexos = 0;
    entrada.read(reinterpret_cast<char*>(&magic), 4);
    entrada.read(reinterpret_cast<char*>(&dim_arq), 4);
    entrada.read(reinterpret_cast<char*>(&n_consulta), 4);
    entrada.read(reinterpret_cast<char*>(&n_chunks), 4);
    entrada.read(reinterpret_cast<char*>(&n_anexos), 4);
    // O CAMPO `n_shas` E A LISTA ENTRAM NO DESLOCAMENTO.
    //
    // MEDIDO 2026-11-26: acrescentar a lista ao cabeçalho sem somá-la aqui
    // faria o leitor de textos começar 4 bytes + a lista ANTES do primeiro
    // `tam` — e o primeiro trecho sairia com lixo no começo. O erro não
    // estoura: produz texto errado, que é o pior tipo.
    // ── O `n_paginas` DO WNXD ENTRA NO DESLOCAMENTO (§177: G1) ───────────
    //
    // MEDIDO 2026-12-01, e é o mesmo defeito do comentário abaixo por outro
    // campo: eu acrescentei `n_paginas` ao cabeçalho no escritor e NÃO o
    // descontei aqui. O leitor leu os 4 bytes de `n_paginas` como `n_shas`,
    // a lista de shas saiu deslocada, e `textos` veio com UM elemento em vez
    // de 95 — `tem_trechos=0`, e o turno caiu na listagem de nomes.
    //
    // O erro não estoura: ele devolve menos texto. É a terceira vez na sessão
    // que este deslocamento morde, e as três custaram uma medição.
    const bool tem_paginas_aqui = (magic == 0x574E5844u);
    // ── O `n_paginas` É LIDO DIRETO DO CABEÇALHO, ANTES DE QUALQUER SEEK ──
    //
    // MEDIDO 2026-12-01, quinta mordida do mesmo deslocamento e a causa mais
    // boba das cinco: eu li o campo do stream e DEPOIS o `seekg(pos_shas)`
    // voltou para antes dele. O valor chegava zerado, o vetor de páginas não
    // entrava no `pular`, e o leitor começava os textos 380 bytes antes —
    // `textos=7` com 95 no arquivo.
    //
    // O valor está nos 4 bytes seguintes aos cinco contadores. Lê-lo por
    // `pread`-de-ifstream (um stream próprio) tira a dependência da posição
    // do stream que o resto da função manipula.
    std::uint32_t n_paginas_vetor = 0;
    if (tem_paginas_aqui) {
        std::ifstream cab(caminho, std::ios::binary);
        if (cab) {
            cab.seekg(20, std::ios::beg);
            if (!cab.read(reinterpret_cast<char*>(&n_paginas_vetor), 4))
                n_paginas_vetor = 0;
        }
    }
    std::size_t extra_shas = tem_paginas_aqui ? 4 : 0;
    // ── A LEITURA DO `n_shas` PARTE DE `pos_shas`, NÃO DE ONDE O STREAM ESTÁ
    //
    // `tellg()` sobre um stream que já leu até o fim devolve -1, e `-1 + 8`
    // num `streamoff` é 7 — o `seekg` foi para o byte 7 e tudo depois saiu
    // deslocado. É a QUARTA vez que este arquivo erra por deslocamento, e a
    // causa raiz é sempre a mesma: a posição vem de um `tellg()`, não de uma
    // conta.
    //
    // A ORDEM DO CABEÇALHO, DO ESCRITOR E NÃO DA MINHA CABEÇA — outra vez.
    //
    // `embed_vetores.py:1406` grava `<7I`:
    //   magic, DIM, n_consulta, n_chunks, n_arquivos, n_paginas, n_shas
    // ou seja, `n_shas` está em 24..28, e a lista começa em 28.
    //
    // MEDIDO 2026-12-01, contra o arquivo REAL que o escritor produziu:
    //   byte 20 = 95  (n_paginas)
    //   byte 24 = 1   (n_shas)
    //   byte 28 = 64  (o TAM do primeiro sha, que eu lia como n_shas)
    //
    // Eu tinha escrito `24 + 4 = 28` supondo `n_paginas` depois de `n_shas`.
    // Lido em 28, o `n_shas` virava 64, o laço consumia o arquivo e o
    // `textos` saía com 1 ou 8 elementos.
    //
    // No WNXC (v2) o `n_shas` está em 20..24 e a lista começa em 24.
    const std::streamoff pos_shas =
        static_cast<std::streamoff>(tem_paginas_aqui ? 24 : 20);
    entrada.seekg(pos_shas, std::ios::beg);
    std::uint32_t n_shas = 0;
    if (entrada.read(reinterpret_cast<char*>(&n_shas), 4) && n_shas > 0 && n_shas < 100000) {
        extra_shas += 4;
        for (std::uint32_t i = 0; i < n_shas; i++) {
            std::uint32_t tam = 0;
            if (!entrada.read(reinterpret_cast<char*>(&tam), 4)) break;
            if (tam > 128) break;
            entrada.seekg(tam, std::ios::cur);
            extra_shas += 4 + tam;
        }
    } else {
        // Sem lista válida: rebobina para depois do campo `n_shas`, que é onde
        // a consulta começa — a v2 sem lista é tratada assim desde sempre.
        entrada.seekg(pos_shas + 4, std::ios::beg);
    }
    // ── DAQUI EM DIANTE A POSIÇÃO VEM DO STREAM, NÃO DE UMA CONTA (§177.24)
    //
    // MEDIDO 2026-12-01, e é a diferença de 7 bytes que fazia o leitor achar
    // 7 textos em 95: o `pular` é relativo ao FIM DOS SHAS (posição 35 neste
    // arquivo), e não ao fim do cabeçalho (28). Somar a 28 começava 7 bytes
    // antes e lia lixo como tamanho de trecho.
    //
    // A correção não é ajustar a constante: é parar de refazer a conta. O
    // stream já está no lugar certo — depois dos shas —, e `seekg(cur)` a
    // partir dele é a única posição que não pode divergir do `ler_vetores`,
    // que caminhou pelo arquivo com as mesmas leituras.
    const auto pos_textos_antes = entrada.tellg();
    if (pos_textos_antes < 0) {
        *erro = "posicao dos textos ilegivel";
        return false;
    }
    // ── O DESLOCAMENTO ATÉ OS TEXTOS (§177: G1) ──────────────────────────
    //
    // `extra_shas` já carrega o `n_paginas` do WNXD (acima). O que falta é o
    // VETOR de páginas, que o escritor põe DEPOIS do `dono` e ANTES dos
    // textos — um segundo deslocamento, do mesmo tipo e no mesmo lugar onde
    // este arquivo já errou duas vezes.
    // O VETOR DE PÁGINAS ENTRA NO `pular`. Ele NÃO estava: eu o acrescentei
    // ao escritor e ao cabeçalho, e esqueci a conta — o leitor começou os
    // textos 95*4 = 380 bytes antes, e leu 7 elementos em vez de 95.
    //
    // É a quarta vez na sessão que este deslocamento morde. A regra que fica:
    // todo campo novo no escritor tem de aparecer AQUI, e o teste é um
    // round-trip com contagem — não a leitura de um trecho, que pode parecer
    // certa com o offset errado.
    const std::size_t pular =
        static_cast<std::size_t>(n_consulta) * sizeof(float) +
        static_cast<std::size_t>(n_chunks) * static_cast<std::size_t>(dim_arq) * sizeof(float) +
        static_cast<std::size_t>(n_chunks) * sizeof(std::uint32_t) +
        static_cast<std::size_t>(n_paginas_vetor) * sizeof(std::uint32_t);
    // ── A POSIÇÃO DOS TEXTOS VEM DO STREAM, NÃO DE UMA CONTA (§177.24) ───
    //
    // MEDIDO 2026-12-01: eram `seekg(28)` + `pular` — e a posição real depois
    // dos shas é 35, não 28. A diferença de 7 bytes fazia o leitor ler o
    // tamanho do primeiro trecho no meio de outro inteiro (167772160) e
    // devolver 7 textos em 95, sem estourar.
    //
    // O stream JÁ ESTÁ no fim dos shas: `ler_vetores` o levou até o fim do
    // vetor de páginas, e é exatamente ali que os textos começam. Somar
    // `pular` a esta posição é a única conta que não pode divergir do que o
    // `ler_vetores` caminhou.
    //
    // A segunda conta do mesmo layout já divergiu cinco vezes nesta sessão;
    // esta linha é a que deixa de existir.
    entrada.seekg(static_cast<std::streamoff>(pular), std::ios::cur);
    if (entrada.tellg() < 0 || entrada.tellg() > std::streamoff(1) << 31) {
        *erro = "deslocamento dos textos fora do arquivo";
        return false;
    }
    if (textos != nullptr) {
        textos->clear();
        textos->reserve(n_chunks);
        for (std::uint32_t i = 0; i < n_chunks; i++) {
            std::uint32_t tam = 0;
            if (!entrada.read(reinterpret_cast<char*>(&tam), 4)) break;
            // O TAMANHO É O QUE O ARQUIVO DIZ, e ele é limitado: um arquivo
            // corrompido com `tam = 4 GB` faria `std::string` tentar alocar
            // isso. 16 MB por trecho é folga sobre os 256 chars do chunker.
            if (tam > (16u << 20)) {
                *erro = "trecho " + std::to_string(i) + " com tamanho absurdo: "
                      + std::to_string(tam);
                return false;
            }
            std::string t(tam, '\0');
            if (tam > 0 && !entrada.read(t.data(), tam)) break;
            textos->push_back(std::move(t));
        }
        if (textos->size() != n_chunks) {
            *erro = "o arquivo diz " + std::to_string(n_chunks)
                  + " trechos e trouxe " + std::to_string(textos->size());
            return false;
        }
    }
    return true;
}

namespace {   // o resto do arquivo volta a ser interno

//: O registro da conversa, carregado do disco.
RegistroAnexos abrir_registro() {
    return RegistroAnexos(registro_de_anexos_da_sessao());
}

//: Um anexo como o painel o recebe. O `caminho` vai junto porque
//: `--medir-atribuicao` precisa dele; o gateway o remove antes de entregar ao
//: navegador (`demo_anexos` faz `a.pop("caminho")`).
json anexo_para_json(const AnexoRegistro& a) {
    json j = {
        {"nome", a.nome},
        {"caminho", a.caminho},
        {"media_type", a.media_type},
        {"sha256", a.sha256},
        {"bytes", a.bytes},
        {"eh_texto", a.eh_texto},
        {"turno", a.turno},
        {"peso", a.peso},
        {"citacoes", a.citacoes},
        {"lido", a.lido},
        {"turno_lido", a.turno_lido},
        {"extracao", a.extracao},
        // ── O TEXTO, QUE O RESUMO NÃO DEVOLVIA ───────────────────────────
        //
        // MEDIDO 2026-12-01: `--resumo-anexos` devolvia tudo MENOS o texto —
        // `extracao` dizia "ocr-nativo" e o campo ao lado vinha vazio. O
        // painel não precisava dele, então ninguém notou; mas o turno
        // SEGUINTE reconstrói o bloco do prompt a partir do que o motor tem
        // em memória, e quem repovoa essa memória é este JSON.
        //
        // O efeito medido: `--resumo-anexos` de uma sessão com o mapa lido
        // devolvia `texto_extraido: 0 chars` e o turno seguinte não alcançava
        // o que o anterior tinha lido. O anexo existia, tinha sido lido, e
        // deixava de existir na pergunta seguinte — a queixa exata do
        // visitante ("esse anexo deve fazer parte da memória da seção").
        //
        // O teto é o MESMO da extração (32 KiB, `adicionar`): o texto já foi
        // truncado lá, e um segundo teto aqui seria uma segunda verdade sobre
        // quanto do documento o motor conhece.
        {"texto_extraido", a.texto_extraido},
        // `null`, e não `0.0`, quando não houve medição: a página mostra "—"
        // para `null` e "0%" para zero, e as duas coisas são diferentes.
        {"contribuicao_analise", a.medidas_analise ? json(a.contribuicao_analise) : json(nullptr)},
        {"contribuicao_resposta", a.medidas_resposta ? json(a.contribuicao_resposta) : json(nullptr)},
        {"forca_analise", a.medidas_analise ? json(a.forca_analise) : json(nullptr)},
        {"forca_resposta", a.medidas_resposta ? json(a.forca_resposta) : json(nullptr)},
        {"medidas_analise", a.medidas_analise},
        {"medidas_resposta", a.medidas_resposta},
    };
    return j;
}

//: `--listar-anexos`: o registro inteiro, na ordem em que o motor o tem.
//:
//: A ordem importa e é a do registro: `medir_analise` exige um número por
//: anexo, nessa mesma ordem. Reordenar aqui desalinharia a medição.
int rota_listar_anexos() {
    const auto registro = abrir_registro();
    json saida = json::array();
    for (const auto& a : registro.todos()) saida.push_back(anexo_para_json(a));
    emitir(saida);
    return 0;
}

//: `--resumo-anexos`: a atribuição pronta, com a aritmética do motor.
int rota_resumo_anexos() {
    const auto registro = abrir_registro();
    const auto resumo = registro.resumo();
    const auto& todos = registro.todos();

    json documentos = json::array();
    for (const std::size_t indice : resumo.ordem) {
        if (indice >= todos.size()) continue;
        documentos.push_back(anexo_para_json(todos[indice]));
    }

    // OS NOMES SÃO OS QUE O GATEWAY LÊ. O consumidor define o contrato.
    emitir(json{
        {"documentos", documentos},
        {"total", todos.size()},
        {"medidos", resumo.medidos},
        {"max_analise", resumo.max_analise},
        {"max_resposta", resumo.max_resposta},
        {"soma_analise", resumo.soma_analise},
        {"soma_resposta", resumo.soma_resposta},
        {"maior_forca", resumo.maior_forca},
        {"piso_assunto", kPisoDeAssunto},
        {"nenhum_no_assunto", resumo.nenhum_no_assunto},
    });
    return 0;
}

//: `--medir-atribuicao --vetores <arq> --dim-vetor <n>`: mede e PERSISTE.
//:
//: O insumo é o arquivo que o encoder do gateway escreve, na ordem do registro.
//: A consulta é o primeiro vetor; os anexos vêm depois. A conferência de
//: contagem existe porque medir com um vetor a menos produziria frações
//: calculadas sobre pares errados — números com cara de medida.
int rota_medir_atribuicao(const Options& options) {
    if (options.vetores.empty()) {
        return falhar("--medir-atribuicao needs --vetores and --dim-vetor");
    }
    if (options.dim_vetor <= 0) {
        return falhar("--medir-atribuicao needs --vetores and --dim-vetor");
    }
    std::vector<std::vector<float>> vetores;
    std::string erro;
    std::vector<std::uint32_t> dono_do_chunk;
    if (!ler_vetores(options.vetores, options.dim_vetor, &vetores, &erro,
                     &dono_do_chunk)) {
        return falhar(erro);
    }

    RegistroAnexos registro(registro_de_anexos_da_sessao());
    const std::size_t n_anexos = registro.tamanho();
    if (n_anexos == 0) {
        // Sem anexo não há o que medir. Um zero aqui seria lido como "medi e
        // deu zero", que é outra afirmação.
        emitir(json{{"medidos", 0}, {"motivo", "nenhum anexo no registro"}});
        return 0;
    }
    // ── DOIS FORMATOS, DUAS CONTAS ──────────────────────────────────────
    //
    // O formato ANTIGO traz `1 + n_anexos` vetores. O NOVO (`WNXC`) traz
    // `1 + n_chunks`, e o `ler_vetores` já devolveu o dono de cada chunk.
    //
    // A versão anterior exigia `n_anexos + 1` e RECUSAVA o arquivo de
    // chunks — a medição de atribuição deixava de funcionar no dia em que o
    // formato melhorasse. É a mesma forma do §45: um consumidor que valida o
    // formato antigo e barra o novo, sem que ninguém tenha decidido isso.
    if (dono_do_chunk.empty()) {
        // Formato antigo: um vetor por anexo.
        if (vetores.size() != n_anexos + 1) {
            return falhar("o arquivo traz " + std::to_string(vetores.size())
                          + " vetores e o registro tem " + std::to_string(n_anexos)
                          + " anexos; esperado " + std::to_string(n_anexos + 1)
                          + " (consulta + um por anexo)");
        }
    } else {
        // Formato novo: um vetor por CHUNK. A conta é outra, e o que se
        // valida é que todo chunk aponta para um anexo que existe.
        if (vetores.size() != dono_do_chunk.size() + 1) {
            return falhar("o arquivo diz " + std::to_string(dono_do_chunk.size())
                          + " chunks e trouxe " + std::to_string(vetores.size() - 1));
        }
        for (const std::uint32_t d : dono_do_chunk) {
            if (d >= n_anexos) {
                return falhar("um chunk aponta para o anexo "
                              + std::to_string(d) + " e o registro tem "
                              + std::to_string(n_anexos));
            }
        }
    }

    // A ANÁLISE: um cosseno por anexo, na ordem do registro.
    //
    // O motor não renormaliza — o contrato diz norma unitária, e renormalizar
    // esconderia um vetor que chegou errado. É a mesma regra do `busca_madhava`.
    const std::vector<float>& consulta = vetores.front();
    std::vector<double> relevancias;
    relevancias.reserve(n_anexos);
    for (std::size_t i = 0; i < n_anexos; ++i) {
        const std::vector<float>& v = vetores[i + 1];
        if (v.size() != consulta.size()) {
            return falhar("vetor do anexo " + std::to_string(i)
                          + " tem dimensão diferente da consulta");
        }
        double ponto = 0.0;
        for (std::size_t k = 0; k < v.size(); ++k) {
            ponto += static_cast<double>(v[k]) * static_cast<double>(consulta[k]);
        }
        relevancias.push_back(ponto);
    }
    registro.medir_analise(relevancias);

    // A RESPOSTA: o cosseno entre o que foi escrito e cada anexo.
    //
    // Só faz sentido com um vetor de resposta, que vem DEPOIS da resposta
    // existir. Quando o gateway não o manda, esta metade não é medida — e o
    // registro fica com `medidas_resposta == 0`, que é a verdade.
    const auto resumo = registro.resumo();
    emitir(json{
        {"medidos", resumo.medidos},
        {"total", registro.tamanho()},
        {"soma_analise", resumo.soma_analise},
        {"max_analise", resumo.max_analise},
        {"nenhum_no_assunto", resumo.nenhum_no_assunto},
        {"maior_forca", resumo.maior_forca},
    });
    return 0;
}

//: `--escada`: a memória em %, por degrau, para a pergunta da sessão.
//:
//: A pergunta vem de `$WNNEX_ESCADA_QUERY`. Sem ela, o resultado é tudo zero —
//: não há consulta para ranquear, e inventar uma (a última pergunta, por
//: exemplo) faria o painel atribuir a memória a uma pergunta que o visitante
//: não fez neste turno.
int rota_escada() {
    const std::string consulta = [] {
        const char* q = std::getenv("WNNEX_ESCADA_QUERY");
        return q == nullptr ? std::string() : std::string(q);
    }();

    const MemoryScope escopo = memory_scope_from_environment();
    const MemoryPaths caminhos = memory_paths_for(diretorio_da_sessao(),
                                                  diretorio_da_sessao(), escopo);
    const MemoryRecall recall(caminhos, escopo);

    json notas = json::array();
    double soma_project = 0.0;
    double soma_session = 0.0;
    double soma_source = 0.0;
    std::size_t total = 0;

    if (!consulta.empty()) {
        // `relevant_pontuado` é a MESMA seleção que o prompt usa, com os
        // escores que a produziram. Expor não muda o ranqueamento — só impede
        // que o número seja jogado fora depois da ordenação.
        const auto escolhidas = recall.relevant_pontuado(consulta, 9);
        total = escolhidas.size();
        double soma_combinado = 0.0;
        for (const auto& e : escolhidas) {
            if (e.combinado > 0.0) soma_combinado += e.combinado;
        }
        for (const auto& e : escolhidas) {
            const double fracao = soma_combinado > 0.0 ? e.combinado / soma_combinado : 0.0;
            const std::string& tier = e.entrada.tier;
            if (tier == "project") soma_project += fracao;
            else if (tier == "session") soma_session += fracao;
            else soma_source += fracao;
            notas.push_back(json{
                {"tier", tier},
                {"texto", e.entrada.text},
                {"lexical", e.lexical},
                {"espectral", e.spectral},
                {"combinado", e.combinado},
                {"fracao", fracao},
            });
        }
    }

    // `degraus` soma 1.0 quando há nota com escore. Sem consulta, tudo zero e
    // `notas` vazia — ausência, não zero medido.
    emitir(json{
        {"degraus", json{{"project", soma_project}, {"session", soma_session},
                         {"source", soma_source}}},
        {"notas", notas},
        {"total_notas", total},
    });
    return 0;
}

//: `--extrair-texto <arquivo>`: o texto do documento em stdout, sem modelo.
//:
//: O QUE ELE NÃO FAZ: não registra, não mede, não entra na conversa. É uma
//: função pura de (arquivo) → (texto), para quem precisa do texto como dado —
//: a fila de vetorização da memória permanente é o primeiro consumidor.
//:
//: O `media_type` vem do CONTEÚDO (magic bytes), e não do nome: um `.pdf` que
//: na verdade é HTML extrai como HTML, e a memória não guarda um rótulo errado.
//:
//: O texto vai para stdout como está, com os bytes validados em UTF-8. A
//: extração de PDF tem bytes inválidos em documentos escaneados, e um `dump`
//: com byte inválido aborta o JSON do consumidor — o mesmo defeito que o
//: `anexos.cpp:790` já documenta para o registro.
int rota_extrair_texto(const Options& options) {
    const std::string& caminho = options.extrair_texto;
    if (!fs::is_regular_file(caminho)) {
        return falhar("não é um arquivo: " + caminho);
    }
    // O TIPO VEM DO CONTEÚDO, E TEXTO É UM TIPO.
    //
    // MEDIDO 2026-11-21: `sniff_media_type` devolve "" para tudo que não é
    // imagem, PDF ou ZIP — `.md`, `.txt`, `.csv`, código-fonte. Recusar ali
    // faria a rota rejeitar justamente os documentos que a memória vai receber
    // com mais frequência.
    //
    // O sniff decide entre os FORMATOS BINÁRIOS, onde a decisão é binária e a
    // extensão mente. Texto não precisa dele: se não é nenhum daqueles, e os
    // bytes são legíveis, é `text/plain` — a mesma regra de `parece_texto`
    // que a recepção de anexo já usa (`anexo.cpp:160`).
    std::string media_type = sniff_media_type(caminho);
    if (media_type.empty()) {
        std::ifstream amostra(caminho, std::ios::binary);
        std::string bytes(4096, '\0');
        amostra.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        bytes.resize(static_cast<std::size_t>(amostra.gcount()));
        if (!bytes.empty() && parece_texto(bytes)) {
            media_type = "text/plain";
        } else {
            return falhar("não consegui identificar o tipo de " + caminho);
        }
    }
    std::string extracao;
    // ── ESTA ROTA NAO TEM ORCAMENTO, E ISSO E' DELIBERADO ────────────────
    //
    // `--extrair-texto` e' o passo da INGESTAO (`memoria/ingestao.py`), cujo
    // destino e' o indice vetorial, nao o contexto de um modelo. Cortar aqui
    // guardaria no indice so' o inicio de cada documento -- e o visitante
    // perguntaria sobre a pagina 200 e a busca nao teria o que devolver.
    //
    // O orcamento existe para o prompt (ver `orcamento_texto_anexo`), e volta
    // a valer no caminho do anexo de conversa, que e' o que o sg-core paga.
    //
    // E O TETO DE EXTRACAO NAO VALE AQUI — foi o defeito de 2026-11-23.
    // `texto_extraido_cacheado` para em 64 KiB, e isso NAO era "sem orcamento":
    // era o teto da extracao cortando o documento em 28% (65.537 de 260.552
    // chars num livro de 140 paginas). A funcao abaixo pede o documento
    // inteiro, com o limite de 32 MB como sanidade, nao como corte.
    const std::string texto =
        texto_extraido_integral(caminho, media_type, &extracao);
    if (texto.empty()) {
        // Vazio e "não consegui" são diferentes. O código 3 diz ao consumidor
        // que o arquivo foi lido e não tem texto (uma imagem sem OCR), e não
        // que a extração falhou.
        std::fprintf(stderr, "%s\n", extracao.c_str());
        return 3;
    }
    std::fwrite(texto.data(), 1, texto.size(), stdout);
    if (!texto.empty() && texto.back() != '\n') std::fputc('\n', stdout);
    std::fflush(stdout);
    // A ORIGEM DO TEXTO VAI EM STDERR, para o consumidor poder registrar se
    // veio da camada do PDF, de OCR ou de `strings` — a diferença que decide
    // o quanto confiar no que foi vetorizado.
    std::fprintf(stderr, "%s\n", extracao.empty() ? "texto" : extracao.c_str());
    return 0;
}

//: `--extrair-texto-json <arquivo>`: o texto E a origem, num corpo só.
//:
//: ── POR QUE ESTA ROTA EXISTE, E O QUE A DISTINGUE DA DE CIMA ────────────
//:
//: `--extrair-texto` devolve o texto cru em stdout e a origem em STDERR. Isso
//: serve à fila de vetorização, que quer os bytes do documento e descarta o
//: resto. Não serve a quem vai MOSTRAR ao usuário de onde o texto veio — e é
//: esse o caso do escritório, que precisa dizer "lido por OCR" em vez de
//: "lido", porque os dois têm modos de falha diferentes.
//:
//: Ler stderr seria adivinhação: pelo mesmo cano viajam aviso, nota e erro do
//: motor, e o consumidor teria de saber a ordem em que aparecem. Um contrato
//: que se apoia na ordem de linhas de log não é contrato.
//:
//: ── O QUE O CORPO DIZ ───────────────────────────────────────────────────
//:
//:   ok        a leitura produziu texto (não é "o arquivo existe")
//:   texto     o texto, já validado em UTF-8
//:   extracao  DE ONDE ele veio: texto | pdf_nativo | ocr | ocr-nativo |
//:             ilegivel | binario
//:   media_type  o tipo decidido pelo CONTEÚDO, não pela extensão
//:   chars / bytes / ms / limite
//:
//: ── O CÓDIGO DE SAÍDA ───────────────────────────────────────────────────
//:
//: 0 há texto; 3 o arquivo foi lido e não tem texto (uma foto sem OCR lida
//: com a biblioteca ausente); 2 falha de leitura. O 3 é o mesmo de
//: `rota_extrair_texto`, e a distinção importa: "não tem texto" e "não
//: consegui ler" levam a decisões diferentes de quem consome.
//:
//: O JSON SAI SEMPRE, inclusive nos códigos != 0. Um consumidor que recebe
//: vazio com 3 não sabe se o OCR não estava lá ou se a página estava em
//: branco; o corpo responde, e o código de saída continua servindo a scripts.
int rota_extrair_texto_json(const Options& options) {
    const std::string& caminho = options.extrair_texto_json;
    const auto inicio = std::chrono::steady_clock::now();
    auto ms = [&inicio]() {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - inicio).count();
    };

    json saida{
        {"ok", false}, {"texto", ""}, {"extracao", ""}, {"media_type", ""},
        {"chars", 0}, {"bytes", 0}, {"paginas", 0}, {"ms", 0.0},
        {"limite", static_cast<double>(options.extrair_texto_json_limite)},
    };

    std::error_code ec;
    if (!fs::is_regular_file(caminho, ec)) {
        saida["erro"] = "não é um arquivo: " + caminho;
        saida["ms"] = ms();
        emitir(saida);
        return 2;
    }
    saida["bytes"] = static_cast<double>(fs::file_size(caminho, ec));

    // O TIPO VEM DO CONTEÚDO — a mesma regra de `rota_extrair_texto`, e pelo
    // mesmo motivo: um `.pdf` que é HTML extrai como HTML. Um rótulo errado
    // aqui vira um "isto é PDF" mentiroso na tela do advogado.
    std::string media_type = sniff_media_type(caminho);
    if (media_type.empty()) {
        std::ifstream amostra(caminho, std::ios::binary);
        std::string bytes(4096, '\0');
        amostra.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        bytes.resize(static_cast<std::size_t>(amostra.gcount()));
        if (!bytes.empty() && parece_texto(bytes)) {
            media_type = "text/plain";
        } else {
            saida["erro"] = "não consegui identificar o tipo de " + caminho;
            saida["ms"] = ms();
            emitir(saida);
            return 2;
        }
    }
    saida["media_type"] = media_type;

    // O CAMINHO É O DO REGISTRO DE ANEXOS, E NÃO O DO `--extrair-texto`.
    //
    // `texto_extraido_cacheado`/`texto_extraido` cobrem PDF, Office, ZIP e
    // texto — e NÃO a imagem, que naquela função vai para um endpoint HTTP do
    // sg-core. A imagem é justamente o caso que esta rota existe para servir.
    //
    // `receber_anexo` é a porta única que decide o que o arquivo É (por magic
    // bytes) e já aplica a cadeia de leitura inteira: PDF nativo, `pdftotext`,
    // OCR em processo, e o rótulo honesto quando nenhum funciona.
    winnex::AnexoPedido pedido;
    pedido.nome = fs::path(caminho).filename().string();
    pedido.base_anexos = fs::path(caminho).parent_path().string();
    {
        std::ifstream entrada(caminho, std::ios::binary);
        std::ostringstream buffer;
        buffer << entrada.rdbuf();
        pedido.bytes = buffer.str();
    }
    if (pedido.bytes.empty()) {
        saida["erro"] = "arquivo vazio: " + caminho;
        saida["ms"] = ms();
        emitir(saida);
        return 2;
    }

    // O LIMITE É DO CHAMADOR, E É APLICADO AQUI — NÃO NA EXTRAÇÃO.
    //
    // Cortar durante a extração pouparia trabalho e custaria a resposta certa:
    // quem pediu 200 caracteres e recebeu o começo de um CNIS não sabe se o
    // documento tem uma página ou quarenta. O documento é lido inteiro e o
    // corte é explícito, com o tamanho original no corpo.
    const auto recebido = winnex::receber_anexo(pedido);
    if (!recebido.ok) {
        saida["erro"] = recebido.erro.empty() ? "não consegui ler o arquivo" : recebido.erro;
        saida["extracao"] = "ilegivel";
        saida["ms"] = ms();
        emitir(saida);
        return 3;
    }

    // ── O TEXTO VEM DO REGISTRO, E O REGISTRO JÁ O LEU ─────────────────
    //
    // `receber_anexo` NÃO extrai: ele identifica e copia. A extração mora em
    // `RegistroAnexos::adicionar`, que é quem aplica a cadeia de leitura. Usar
    // a mesma porta garante que esta rota e a conversa leiam o documento do
    // MESMO jeito — duas cadeias de leitura divergiriam no primeiro conserto
    // aplicado a uma só.
    const std::string registro_tmp =
        (fs::temp_directory_path(ec) / ("winnex-extrair-" + std::to_string(::getpid()) +
                                        ".jsonl")).string();
    std::string texto;
    std::string extracao;
    {
        RegistroAnexos registro(registro_tmp);
        // `adicionar` devolve false quando o sha256 já estava no registro. Num
        // registro temporário isso não acontece; se acontecer, o texto vem de
        // `todos()` logo abaixo de qualquer forma.
        registro.adicionar(recebido, 1, options.extrair_pagina_de,
                           options.extrair_pagina_ate);
        const auto& todos = registro.todos();
        if (!todos.empty()) {
            texto = todos.back().texto_extraido;
            extracao = todos.back().extracao;
        }
    }
    std::error_code remover_ec;
    fs::remove(registro_tmp, remover_ec);

    // O REGISTRO É TEMPORÁRIO, E O ARQUIVO NÃO É APAGADO.
    //
    // `receber_anexo` grava os bytes embaixo de `base_anexos`, que aqui é o
    // diretório do arquivo original. Quem chamou entregou o caminho e continua
    // dono dele: apagar o que o motor copiou para um diretório alheio seria
    // surpresa. O registro jsonl sai; os bytes ficam.
    if (!recebido.caminho.empty() && recebido.caminho != caminho) {
        std::error_code apagar_ec;
        fs::remove(recebido.caminho, apagar_ec);
    }

    saida["extracao"] = extracao.empty() ? "ilegivel" : extracao;
    saida["paginas"] = 0;
    saida["pagina_de"] = options.extrair_pagina_de;
    saida["pagina_ate"] = options.extrair_pagina_ate;
    if (media_type == "application/pdf") {
        // A contagem de páginas pela rota que já existe. `pdfinfo` responde
        // sem extrair byte, e um PDF de 400 páginas custa o mesmo que um de 1.
        // Fora do bloco de erro: não ter `pdfinfo` não impede ler o texto.
        saida["paginas"] = paginas_do_pdf(caminho);
    }

    const std::size_t limite = options.extrair_texto_json_limite;
    const std::size_t total = texto.size();
    if (limite > 0 && total > limite) texto.resize(limite);

    saida["ok"] = !texto.empty();
    saida["texto"] = utf8_validado_publico(texto);
    saida["chars"] = static_cast<double>(texto.size());
    saida["chars_total"] = static_cast<double>(total);
    saida["truncado"] = limite > 0 && total > limite;
    saida["ms"] = ms();
    emitir(saida);
    // 3 = "li e não tem texto": a mesma distinção de `rota_extrair_texto`,
    // e a que evita o consumidor tratar uma página em branco como falha de
    // infraestrutura.
    return texto.empty() ? 3 : 0;
}

//: `--orcamento-anexo`: quantos caracteres de anexo entram no prompt.
//:
//: ── O NÚMERO TEM UM DONO, E ESTA ROTA É COMO OS OUTROS O PERGUNTAM ─────
//:
//: MEDIDO 2026-11-25: `12000` existia em `src/anexos.cpp` (o dono) e em
//: `gateway/gateway.py:10108`, onde uma constante `WINNEX_ANEXO_ORCAMENTO` era
//: definida e **nunca lida**. Os dois valores coincidiam, então nada quebrava —
//: e era exatamente por isso que o defeito sobrevivia. Um operador que
//: exportasse a variável no gateway acreditava ter mudado algo.
//:
//: Devolve o valor JÁ RESOLVIDO: com a variável de ambiente aplicada, que é o
//: que `orcamento_texto_anexo` vai usar de fato. Um gateway que lesse
//: `std::getenv` por conta própria teria a mesma cópia, um nível acima.
//:
//: O `padrao` da consulta é o teto da extração (64 KiB), como em `main.cpp`:
//: a função devolve `min(quer, padrao)`, e passar 0 devolveria 0 — "sem
//: orçamento" tem um significado diferente, e é o `n == 0` da variável.
int rota_orcamento_anexo() {
    constexpr std::size_t kTetoDaExtracao = 64u << 10;
    const std::size_t efetivo = winnex::orcamento_texto_anexo(kTetoDaExtracao);
    const char* bruto = std::getenv("WINNEX_ANEXO_ORCAMENTO");
    json saida{
        {"ok", true},
        // O número que o motor vai usar. É ESTE que o gateway reporta.
        {"chars", efetivo},
        // `null` = a variável não está posta; o valor é o padrão do produto.
        // A distinção importa: "padrão" e "configurado para o mesmo valor"
        // são estados diferentes para quem depura.
        {"variavel", bruto != nullptr ? json(bruto) : json(nullptr)},
        // O teto da extração, para o chamador saber que `chars` já é
        // `min(pedido, teto)` e não prometer mais texto do que existe.
        {"teto_extracao", kTetoDaExtracao},
    };
    emitir(saida);
    return 0;
}

//: `--auditar`: revalida a cadeia WORM e devolve o veredito em JSON.
//:
//: ── O DEFEITO QUE ESTA ROTA FECHA ──────────────────────────────────────
//:
//: MEDIDO 2026-11-24: `Worm::verify()` estava implementado, testado contra
//: adulteração, remoção e escrita concorrente — e NENHUMA rota do produto o
//: chamava. A auditoria era uma capacidade implementada e inacessível, a mesma
//: forma dos hooks que rodavam mas nunca eram instalados.
//:
//: O sintoma visível era o `checklist.py`, que reimplementava a regra de
//: verificação em Python (`core/tools/checklist.py:359`) justamente porque não
//: havia comando, com a nota de que "o dia em que elas divergirem é o dia em
//: que uma das duas está errada". Duas implementações de uma regra de
//: integridade é uma dívida com vencimento.
//:
//: ── O CONTRATO ─────────────────────────────────────────────────────────
//:
//: Sempre emite JSON, e SEMPRE com `ok`:
//:
//:   {"ok":true,  "base":"...", "blocos":2409, "detalhe":"chain intact: 2409 blocks"}
//:   {"ok":false, "base":"...", "blocos":2419, "detalhe":"block 1032 does not link: ..."}
//:
//: O código de saída acompanha `ok`: 0 íntegra, 1 quebrada. Um consumidor que
//: só olha o exit code e um que lê o JSON concordam, que é o que permite ao
//: gateway RECUSAR provar sobre uma cadeia que ele não verificou.
//:
//: ── O QUE ELE NÃO FAZ ──────────────────────────────────────────────────
//:
//: Não repara, não rotaciona, não apaga. Auditoria que conserta não é
//: auditoria — e a rotação deste projeto é um ato explícito, com bloco
//: `genesis-v2` commitando o estado antigo (ver `tools/rotacionar_cadeia.py`).
int rota_auditar(const Options& options) {
    std::string base = options.auditar_base;
    if (base.empty()) {
        const char* home = std::getenv("HOME");
        base = (fs::path(home != nullptr ? home : ".") /
                ".winnex-agent" / "worm").string();
    }
    winnex::Worm worm(base);
    std::string detalhe;
    const bool ok = worm.verify(&detalhe);
    json saida{
        {"ok", ok},
        {"base", base},
        {"blocos", worm.size()},
        {"detalhe", detalhe},
        // O gateway precisa saber se a base EXISTE para distinguir "cadeia
        // íntegra de zero blocos" de "não há cadeia". `verify()` devolve true
        // para uma base vazia, e as duas coisas não são a mesma.
        {"existe", fs::exists(base)},
    };
    emitir(saida);
    return ok ? 0 : 1;
}

//: `--prova-consulta <pergunta>`: a busca com o certificado do Madhava.
//:
//: ── O QUE FALTAVA, E O QUE ESTA ROTA FECHA ─────────────────────────────
//:
//: MEDIDO 2026-11-24: o motor do Madhava calcula `AuditCommitment` desde
//: sempre — ~400 bytes com `total_excluded_count`, `global_threshold`,
//: `recall_guarantee` (`pool_only` | `exact_global`) e a amostra da borda. O
//: certificado existia e NÃO SAÍA do motor: `buscar_madhava` chamava
//: `engine.search()` (sem prova) e devolvia dois inteiros, e `relevantes()`
//: usava o método PADRÃO por omissão — então o caminho do painel nunca chegava
//: ao Madhava.
//:
//: A frase que o produto quer poder dizer é "recall é garantia provável por
//: consulta, não média de benchmark". Ela exige três coisas, e esta rota as
//: emite juntas:
//:
//:   1. o RANKING com a pontuação de cada anexo;
//:   2. o COMMITMENT — quantos documentos a cota provou fora do top-K, contra
//:      que placar, e por qual rota a garantia vale;
//:   3. a INVARIANTE verificável: `excluidos <= N - K` (o motor garante 0
//:      violações por construção, e o número é conferido aqui em vez de
//:      afirmado).
//:
//: Sem (2), o único fato verificável seria "bound_violations == 0" — que é
//: verdade para um índice que não poda nada. A prova é o que distingue "não
//: achei nada errado" de "provei que o que ficou de fora não podia estar".
int rota_prova_consulta(const Options& options) {
    const auto registro = abrir_registro();
    if (registro.vazio()) {
        emitir(json{{"erro", "não há anexos nesta conversa"},
                    {"tem_commitment", false}});
        return 2;
    }
    const std::string& pergunta = options.prova_consulta;
    RegistroAnexos::ProvaDaConsulta prova;
    // ── O K DA PROVA NÃO É N ─────────────────────────────────────────────
    //
    // MEDIDO 2026-11-24: a primeira versão passava `limite = todos().size()`,
    // ou seja K = N. Com K = N a cota não tem como excluir nada — o top-K É
    // o corpus —, então `pruned_by_bound` sai 0 e a "prova" só diz que
    // ninguém ficou de fora de uma lista que contém todos. É verdadeiro e não
    // mede nada.
    //
    // A prova tem conteúdo quando K é o que o produto usa para responder. O
    // painel mostra `kPadraoDeAnexos` documentos, e a pergunta que o
    // certificado responde é "os N-K restantes foram PROVADOS fora do top-K
    // que o visitante vê". É essa a frase que se pode vender.
    //
    // `WINNEX_PROVA_K` permite medir com outro K sem recompilar — o número
    // fica no relatório em `k_da_prova`, para o leitor saber contra o que a
    // exclusão foi provada.
    static const std::size_t kProvaDeK = [] {
        const char* v = std::getenv("WINNEX_PROVA_K");
        const long n = v != nullptr ? std::atol(v) : 0;
        return n > 0 ? static_cast<std::size_t>(n) : std::size_t{6};
    }();
    const std::size_t k_da_prova =
        std::min(kProvaDeK, registro.todos().size());
    const auto linhas = registro.relevantes(pergunta, k_da_prova,
                                            MetodoBusca::Madhava, &prova);

    json ranking = json::array();
    for (const auto& linha : linhas) {
        if (linha.anexo == nullptr) continue;
        ranking.push_back(json{
            {"nome", linha.anexo->nome},
            {"relevancia", linha.relevancia},
            {"combinado", linha.combinado},
        });
    }

    json c = json::object();
    bool ok_json = false;
    if (!prova.commitment_json.empty()) {
        try {
            c = json::parse(prova.commitment_json);
            ok_json = true;
        } catch (const std::exception&) {
            ok_json = false;
        }
    }

    // A INVARIANTE, CONFERIDA SOBRE O QUE O MOTOR DISSE.
    //
    // `total_excluded_count <= n_corpus - K` é o que o próprio header do
    // motor declara como "a invariante que vale checar" — os campos NÃO são
    // uma partição (`pruned_by_bound` e `exact_scored` se sobrepõem), e somá-los
    // parece razoável e está errado.
    //
    // ── UMA INVARIANTE QUE PASSA POR VACUIDADE NÃO É CHECADA ────────────
    //
    // MEDIDO 2026-11-24: a primeira versão desta conta lia `returned`, que o
    // motor deixava em ZERO no caminho de sucesso. Com `K = 0`, `excluidos <=
    // N - 0` é verdadeiro para qualquer exclusão — a checagem passava sempre,
    // e o registro assinado afirmava uma verificação que nunca aconteceu.
    //
    // A correção tem dois lados, e os dois estão aqui: o motor passou a
    // preencher `returned` nos dois ramos, e esta conta RECUSA um K que não
    // dá para checar. `K >= 1` e `K <= n_corpus` são pré-condições da
    // invariante, não detalhes.
    bool invariante = false;
    long long excluidos = 0, n_corpus = 0, k = 0;
    if (ok_json) {
        excluidos = c.value("total_excluded_count", 0LL);
        n_corpus = c.value("n_corpus", 0LL);
        // `returned` é o K devolvido; se o motor (ou um vendor antigo) não o
        // preencheu, o tamanho da lista de índices é a mesma grandeza.
        k = c.value("returned", 0LL);
        if (k <= 0) k = static_cast<long long>(c.value("indices", json::array()).size());
        invariante = (n_corpus > 0 && k > 0 && k <= n_corpus && excluidos <= n_corpus - k);
    }

    emitir(json{
        {"pergunta", pergunta},
        {"metodo", "madhava"},
        // Contra QUE K a exclusão foi provada. Sem este número, `excluidos`
        // é uma grandeza sem denominador — e um denominador ausente é o que
        // permite ler "provei 0" como "não há nada a provar".
        {"k_da_prova", k_da_prova},
        {"tem_commitment", prova.tem_commitment},
        {"excluidos_com_prova", prova.excluidos_com_prova},
        {"bound_violations", prova.bound_violations},
        {"latencia_ms", prova.latencia_ms},
        {"ranking", ranking},
        {"commitment", ok_json ? c : json::object()},
        // A frase do produto só é honesta quando a base é `exact_global`.
        // `pool_only` significa "provado contra o top-K do pool", que é mais
        // fraco, e o campo vai junto para o cliente não superinterpretar.
        {"garantia_de_recall", ok_json
            ? c.value("recall_guarantee", std::string("desconhecida"))
            : std::string("sem_prova")},
        {"invariante_excluidos_le_n_menos_k", invariante},
    });
    // Exit 1 quando não há prova: um script que checa integridade não deve
    // receber 0 de uma consulta que não provou nada.
    return (prova.tem_commitment && invariante) ? 0 : 1;
}

}  // namespace

std::string registro_de_anexos_da_sessao() {
    return (fs::path(diretorio_da_sessao()) / "anexos.jsonl").string();
}

int run_anexos_diagnostics(const Options& options) {
    // A AUDITORIA VEM PRIMEIRO: é a única destas rotas que responde sobre
    // integridade, e um `--auditar` combinado com outra flag não deve ser
    // silenciosamente ignorado.
    if (options.orcamento_anexo) return rota_orcamento_anexo();
    if (options.auditar) return rota_auditar(options);
    // A PROVA DA CONSULTA: o ranking com o commitment do Madhava. Não toca
    // modelo nem container — é a matemática da busca, e é o passo 3 do §17.
    if (!options.prova_consulta.empty()) return rota_prova_consulta(options);
    // `--extrair-texto` PRIMEIRO: é a rota que a ingestão da memória usa, e ela
    // não depende de sessão nem de registro — só do arquivo.
    if (!options.extrair_texto.empty()) return rota_extrair_texto(options);
    if (!options.extrair_texto_json.empty()) return rota_extrair_texto_json(options);
    if (options.listar_anexos) return rota_listar_anexos();
    if (options.resumo_anexos) return rota_resumo_anexos();
    if (options.medir_atribuicao) return rota_medir_atribuicao(options);
    if (options.escada) return rota_escada();
    return -1;
}

}  // namespace winnex
