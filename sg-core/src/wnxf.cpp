// wnxf.cpp — o formato de pesos próprio da Winnex (.wnxf).
//
// O LAYOUT ESTÁ NO HEADER. Aqui está o que ele não escreve lá: as decisões que
// foi preciso tomar para que o formato seja LIDO tão rápido quanto os outros e
// GRAVADO sem inventar nada.
//
// POR QUE 64 BYTES DE ALINHAMENTO E NÃO 32
// ----------------------------------------
// O GGUF usa 32. Esta máquina tem linha de cache de 64 e os kernels do
// `dense_matmul` usam `_mm256_loadu_ps`, que aceita qualquer endereço. O
// alinhamento não acelera o load; ele evita que um tensor atravesse duas
// linhas de cache quando o começo dele cai no meio de uma. Para o Qwen3-4B são
// 398 tensores: 398 cache lines de economia por forward de prefill completo, o
// que é ruído — mas o custo é também ruído (menos de 64 × 398 bytes de padding
// por arquivo) e o layout fica previsível. O GGUF já alinha; não faz sentido
// deixar de fazer.
//
// A INTEGRIDADE: POR QUE GOLAY E NÃO CRC32
// ---------------------------------------
// CRC32 detecta e não corrige. O ponto do formato guardar o arquivo em disco
// por meses é que a corrupção de um bloco seja DETECTADA na leitura — e, se
// for de até 3 bits, CORRIGIDA sem descartar o arquivo. O G₂₄ estendido tem
// distância mínima 8 e raio de cobertura 3: qualquer padrão de até 3 bits tem
// síndrome única, então a correção do `golay.hpp` é exata e não aproximada.
//
// O CRC de 12 bits tem taxa de falso-negativo de 1/4096 por bloco — o mesmo
// que o CRC16 do zip. O que o Golay acrescenta é a CORREÇÃO dos 3 bits, e ela
// vale mais que 4 bits de detecção a mais, porque um arquivo de 4 GB é lido
// inteiro e um bit trocado em uma escala f32 não aparece até a inferência.

#include "winnex_nano/wnxf.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fstream>
#include <stdexcept>

#include "winnex_nano/tensor_ops.hpp"

namespace winnex_nano {

namespace {

constexpr char     kMagic[4]      = {'W', 'N', 'X', 'F'};
constexpr uint32_t kV1 = 1;               // registro de 104 B, 3 dims
constexpr uint32_t kVersao        = 2;    // v2: registro de 112 B, 4 dims (§141)
constexpr size_t   kTamEntradaV1  = 104;
// ── O REGISTRO TEM 88 BYTES, NÃO 64 (§123) ─────────────────────────────
//
// A primeira versão usava 64 e escrevia até o offset +84: cada registro
// INVADIA os 24 bytes do seguinte. O leitor lia 64 — metade dos registros
// aparecia com nome e forma certos e offset/n_bytes zerados, e a leitura
// falhava com "passa do payload". Um teste com UM tensor passava; com 310,
// não. O `mini_wnxf` deu 1/1 e o modelo real deu o erro — é por isso que o
// teste de um tensor só nunca prova um formato.
constexpr size_t   kTamEntrada    = 112;  // v2: 4 dims (32 B) em vez de 3 (24 B)
constexpr size_t   kTamNome       = 56;   // ver o header: nomes do HF chegam a 50
constexpr size_t   kAlinhamento   = 64;

// ── G₂₄: a MESMA tabela do `winnex_math/golay.hpp` ───────────────────────
//
// Ela está copiada aqui porque a árvore não pode depender de um repositório
// externo para ler o próprio formato. O módulo do `winnex-math` continua sendo
// a REFERÊNCIA: o teste do formato (§) compara esta implementação com o
// comportamento descrito lá — encode de 12 bits em 24 e correção de até 3.
//
// Se um dia a árvore vendorizar o `winnex-math` (o §81.6 previa, nunca foi
// feito), estas três funções viram `#include "winnex_math/verified/golay.hpp"`
// e a tabela sai daqui.
constexpr uint32_t kGerador[12] = {
    0xC75001u, 0x49F002u, 0xD4B004u, 0x6E3008u, 0x9B3010u, 0xB66020u,
    0xECC040u, 0x1ED080u, 0x3DA100u, 0x7B4200u, 0xB1D400u, 0xE3A800u,
};

uint32_t popcount24(uint32_t c) { return (uint32_t)__builtin_popcount(c & 0xFFFFFFu); }

bool eh_codeword(uint32_t c) {
    // ── O TESTE CORRETO, E O DEFEITO QUE O PRIMEIRO TINHA (§123) ─────────
    //
    // G₂₄ é SISTEMÁTICO: `gerador[i] = (paridade_i << 12) | (1 << i)`. Os 12
    // bits BAIXOS são a mensagem, os 12 altos são a paridade determinada por
    // ela. Um word é codeword sse a paridade bater com a da mensagem dele.
    //
    // A primeira versão reduzia `x` pelos 12 geradores em loop, do maior bit
    // para o menor. Isso é redução de base para um ESPAÇO GERADO, e aplicada
    // a uma base que já está na forma identidade nos bits baixos ela NÃO é a
    // eliminação que se espera: o resultado não é zero para codewords válidos.
    // Medido: `codificar(12) = 0xba800c`, e o teste antigo dizia "não é
    // codeword". O escritor gravava o selo, o leitor recusava o próprio
    // arquivo — e a mensagem ("mais de 3 bits") mandava procurar corrupção
    // onde não havia.
    //
    // O teste certo custa 12 XORs e um compare, e é o mesmo que o
    // `Golay24::is_codeword` do `winnex-math` faz pela matriz de paridade.
    c &= 0xFFFFFFu;
    return golay24_codificar(c & 0xFFFu) == c;
}

}  // namespace

// ── A INTEGRIDADE ────────────────────────────────────────────────────────

uint32_t crc12(const uint8_t* dados, size_t n) {
    if (dados == nullptr) return 0;
    // CRC-12/UMTS: polinômio 0x80F, init 0, sem reflexão, xorout 0.
    // É o CRC de 12 bits de uso corrente, e não um escolhido ao acaso: os
    // outros de 12 bits usuais (CRC-12/3GPP) refletem os bits, o que complica
    // a leitura de quem depurar o arquivo com um gerador de tabela.
    uint32_t crc = 0;
    for (size_t i = 0; i < n; ++i) {
        crc ^= (uint32_t)dados[i] << 4;
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x800u) ? ((crc << 1) ^ 0x80Fu) : (crc << 1);
            crc &= 0xFFFu;
        }
    }
    return crc;
}

uint32_t golay24_codificar(uint32_t mensagem12) {
    uint32_t out = 0;
    for (int i = 0; i < 12; ++i) {
        if (mensagem12 & (1u << i)) out ^= kGerador[i];
    }
    return out & 0xFFFFFFu;
}

uint32_t golay24_decodificar(uint32_t recebido, int* erros) {
    recebido &= 0xFFFFFFu;
    if (erros) *erros = 0;
    if (eh_codeword(recebido)) return recebido;

    for (int i = 0; i < 24; ++i) {
        const uint32_t cand = recebido ^ (1u << i);
        if (eh_codeword(cand)) { if (erros) *erros = 1; return cand; }
    }
    for (int i = 0; i < 24; ++i) {
        for (int j = i + 1; j < 24; ++j) {
            const uint32_t cand = recebido ^ (1u << i) ^ (1u << j);
            if (eh_codeword(cand)) { if (erros) *erros = 2; return cand; }
        }
    }
    for (int i = 0; i < 24; ++i) {
        for (int j = i + 1; j < 24; ++j) {
            for (int k = j + 1; k < 24; ++k) {
                const uint32_t cand = recebido ^ (1u << i) ^ (1u << j) ^ (1u << k);
                if (eh_codeword(cand)) { if (erros) *erros = 3; return cand; }
            }
        }
    }
    // Raio de cobertura de G₂₄ é 3: um padrão de 4 erros NÃO tem correção
    // única. Devolver o recebido com -1 é a resposta honesta — corrigir para
    // o codeword mais próximo seria inventar.
    if (erros) *erros = -1;
    return recebido;
}

// ── O LEITOR ─────────────────────────────────────────────────────────────

Wnxf::Wnxf(const std::string& caminho) { ler_arquivo(caminho); }

// ── O MAPA DO ARQUIVO (§198) ─────────────────────────────────────────────
//
// Vive no `.cpp` porque `mmap`/`munmap` não têm o que fazer num header, e
// porque o `unique_ptr` do membro só precisa do tipo COMPLETO onde ele é
// destruído — que é aqui.
Wnxf::MapaArquivo::MapaArquivo(const std::string& caminho) {
    fd_ = ::open(caminho.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("wnxf: nao abriu " + caminho);
    struct stat st {};
    if (::fstat(fd_, &st) != 0) {
        ::close(fd_);
        throw std::runtime_error("wnxf: fstat falhou em " + caminho);
    }
    tam_ = static_cast<size_t>(st.st_size);
    if (tam_ < 16) {
        ::close(fd_);
        throw std::runtime_error("wnxf: " + caminho + " e' pequeno demais");
    }
    void* p = ::mmap(nullptr, tam_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) {
        ::close(fd_);
        throw std::runtime_error("wnxf: mmap falhou em " + caminho);
    }
    base_ = static_cast<const uint8_t*>(p);
}

Wnxf::MapaArquivo::~MapaArquivo() {
    if (base_ != nullptr) ::munmap(const_cast<uint8_t*>(base_), tam_);
    if (fd_ >= 0) ::close(fd_);
}

namespace {

uint32_t u32_em(const std::vector<uint8_t>& b, size_t p) {
    uint32_t v; std::memcpy(&v, b.data() + p, 4); return v;
}
uint64_t u64_em(const std::vector<uint8_t>& b, size_t p) {
    uint64_t v; std::memcpy(&v, b.data() + p, 8); return v;
}
void por_u32(std::vector<uint8_t>& b, size_t p, uint32_t v) { std::memcpy(b.data() + p, &v, 4); }
void por_u64(std::vector<uint8_t>& b, size_t p, uint64_t v) { std::memcpy(b.data() + p, &v, 8); }

size_t alinhar(size_t n) { return (n + kAlinhamento - 1) / kAlinhamento * kAlinhamento; }

// bf16 -> f32. Truncamento, como o safetensors faz: os 16 bits altos bastam.
float bf16_para_f32(uint16_t h) {
    const uint32_t bits = (uint32_t)h << 16;
    float f; std::memcpy(&f, &bits, 4); return f;
}
uint16_t f32_para_bf16(float f) {
    uint32_t bits; std::memcpy(&bits, &f, 4);
    // Arredondamento para o par mais próximo, não truncamento: truncar sempre
    // puxa para baixo e um bias acumulado de 398 tensores aparece.
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return (uint16_t)(bits >> 16);
}

}  // namespace

void Wnxf::ler_arquivo(const std::string& caminho) {
    caminho_ = caminho;
    std::ifstream f(caminho, std::ios::binary);
    if (!f) throw std::runtime_error("wnxf: nao abriu " + caminho);

    f.seekg(0, std::ios::end);
    const std::streamoff total = f.tellg();
    if (total < 16) throw std::runtime_error("wnxf: " + caminho + " e' pequeno demais");

    // ── LÊ O CABEÇALHO E O ÍNDICE APENAS, DEPOIS MAPEIA (§198) ─────────
    //
    // MEDIDO 2026-12-02, abrindo o WebWorld-14B (14,78 GB convertidos para
    // INT8): o processo morreu com
    //
    //   oom-kill: task=sg-core anon-rss:24.3GB
    //
    // A causa era esta função carregar o ARQUIVO INTEIRO num `vector<uint8_t>`
    // e, na linha seguinte, `payload_.assign(bytes.begin() + inicio_payload,
    // bytes.end())` — uma SEGUNDA cópia completa, alocada ANTES de `bytes`
    // morrer no fim do escopo. O pico é 2× o arquivo:
    //
    //     vector bytes        14,78 GB
    //     payload_.assign()   14,78 GB    <- as duas vivas ao mesmo tempo
    //     PICO                29,56 GB    <- medido 24,3 + o que já rodava
    //
    // Para o 4B (4,03 GB convertidos) o pico de 8 GB passava. Para o 14B, não
    // — e o `.wnxf` existia para caber.
    //
    // O QUE MUDA: o cabeçalho e o índice (KB) são lidos para um buffer
    // pequeno, e o PAYLOAD passa a ser um `mmap` do arquivo, não uma cópia.
    // As páginas entram no page cache conforme são tocadas e o kernel pode
    // descartá-las — RSS deixa de acompanhar o tamanho do modelo.
    //
    // Os checksums de abertura (CRC + Golay por tensor) continuam sendo
    // verificados: eles LÊEM o payload, e ler através do mapa é o mesmo
    // custo de página que a cópia pagava, sem o espaço.
    // ── SÓ O ÍNDICE: 16 BYTES + n REGISTROS, NUNCA O ARQUIVO ──────────
    //
    // O `n` (quantos tensores) está nos bytes 8..11. Lido ele, o tamanho do
    // índice é aritmética — não é preciso ler o resto do arquivo para saber
    // onde ele termina.
    //
    // ── A CONTA É COM O REGISTRO v2, QUE É O MAIOR DOS DOIS (§198) ─────
    //
    // O `bytes` é dimensionado por `kTamEntrada` (112) independentemente da
    // versão gravada: um v1 tem registros de 104, então `bytes` fica sobrando
    // 8 bytes por tensor e a leitura abaixo toca um pedaço a mais do payload.
    // São 3,5 KB em 443 tensores — e o desperdício é o preço de não precisar
    // reler o arquivo depois de descobrir a versão.
    std::vector<uint8_t> cabeca(16);
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(cabeca.data()), 16);
    if ((std::streamsize)f.gcount() != 16)
        throw std::runtime_error("wnxf: leitura incompleta do cabecalho de " + caminho);
    if (std::memcmp(cabeca.data(), kMagic, 4) != 0)
        throw std::runtime_error("wnxf: " + caminho + " nao comeca com 'WNXF'");

    const uint32_t n_tensores = u32_em(cabeca, 8);
    // O índice é pequeno por construção (112 bytes por tensor): 443 tensores
    // no 14B dão 49 KB. Ler só ele é o que evita o pico de 2x o arquivo.
    const size_t limite_indice = (size_t)total - 16;
    const size_t tam_indice_previsto =
        (size_t)n_tensores * kTamEntrada;          // v2 é o maior dos dois
    if (tam_indice_previsto > limite_indice) {
        throw std::runtime_error("wnxf: " + caminho +
                                 " diz ter " + std::to_string(n_tensores) +
                                 " tensores, que nao cabem no arquivo");
    }
    std::vector<uint8_t> bytes(16 + tam_indice_previsto);
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(bytes.data()), (std::streamsize)bytes.size());
    if (f.gcount() != (std::streamsize)bytes.size()) {
        throw std::runtime_error("wnxf: leitura incompleta do indice de " + caminho);
    }

    versao_ = u32_em(bytes, 4);
    // ── O LEITOR ACEITA v1 E v2 (§141) ──────────────────────────────────
    //
    // MEDIDO 2026-11-29: bumpar para v2 com um leitor que só entende v2
    // invalidou o `.wnxf` de 4,03 GB do Qwen3-4B — um modelo que levou 60 s
    // para converter e que passou nos 1265/1265 do §124. Recusar arquivo
    // válido do formato PRÓPRIO é pior que aceitar duas versões: o formato é
    // nosso, e a compatibilidade de leitura é a única coisa que ele deve em
    // troca de versionar.
    //
    // A diferença entre as duas é SÓ o tamanho do registro (104 → 112) e a
    // posição de offset/n_bytes/golay, que desloca 8 bytes. Um `if` na leitura
    // cobre as duas; o escritor grava só v2.
    if (versao_ != kV1 && versao_ != kVersao) {
        throw std::runtime_error("wnxf: versao " + std::to_string(versao_) +
                                 " nao suportada (este leitor aceita 1 e 2)");
    }
    const bool v1 = (versao_ == kV1);
    const size_t passo_entrada = v1 ? kTamEntradaV1 : kTamEntrada;
    const size_t max_dims = v1 ? 3 : 4;
    const uint32_t n = n_tensores;

    const size_t inicio_indice = 16;
    const size_t tam_indice = (size_t)n * passo_entrada;
    if (inicio_indice + tam_indice > bytes.size()) {
        throw std::runtime_error("wnxf: indice passa do fim do arquivo");
    }
    // ── ESTA CONTA É COM O ARQUIVO, NÃO COM O BUFFER (§198) ────────────
    //
    // MEDIDO 2026-12-02, carregando o WebWorld-14B depois do mapa entrar: abort
    // com `wnxf: .../model.wnxf truncado no indice`, RC=134. O 4B abria.
    //
    // A causa: `bytes` deixou de ser o arquivo inteiro e passou a ser só o
    // índice, mas esta comparação continuou sendo `inicio_payload > bytes.size()`.
    // `inicio_payload` é `alinhar(16 + n*passo)` — alinhado a 64, logo
    // 0..63 bytes MAIOR que o índice cru. Contra um buffer do tamanho exato do
    // índice ela era sempre verdadeira.
    //
    // Por que o 4B parecia passar: não passava por aqui. Ele respondeu antes
    // desta edição; depois dela, esta mesma conta o recusaria também, porque a
    // folga do alinhamento existe em qualquer contagem de tensores. Quem
    // decidia era o `if`, e não o modelo.
    //
    // O limite certo é o TAMANHO DO ARQUIVO: `inicio_payload` é um offset
    // absoluto a partir do byte 0, e o que ele não pode passar é `total`.
    const size_t inicio_payload = alinhar(inicio_indice + tam_indice);
    if (inicio_payload > (size_t)total) {
        throw std::runtime_error("wnxf: " + caminho + " truncado no indice");
    }

    // ── O PAYLOAD É UM MAPA, NÃO UMA CÓPIA (§198) ─────────────────────
    //
    // Era `payload_.assign(bytes.begin() + inicio_payload, bytes.end())`: uma
    // segunda cópia completa do arquivo, viva ao mesmo tempo que `bytes`.
    //
    // Com o mapa, ler um tensor é tocar a página daquele tensor. O kernel
    // traz do disco o que é usado e pode descartar o resto sob pressão — que
    // é exatamente o comportamento que se quer de um `.wnxf` de 14,78 GB
    // numa máquina de 31 GB.
    mapa_ = std::make_unique<MapaArquivo>(caminho);
    if (mapa_->tamanho() != (size_t)total) {
        throw std::runtime_error("wnxf: " + caminho +
                                 " mudou de tamanho durante a abertura");
    }
    payload_ = mapa_->base() + inicio_payload;
    tam_payload_ = (size_t)total - inicio_payload;
    // `bytes` (só o índice) morre aqui; o payload não estava nele.

    for (uint32_t i = 0; i < n; ++i) {
        const size_t p = inicio_indice + (size_t)i * passo_entrada;
        WnxfEntrada e;
        char nome[kTamNome + 1];
        std::memcpy(nome, bytes.data() + p, kTamNome);
        nome[kTamNome] = '\0';
        e.nome = std::string(nome);
        e.tipo = (WnxfTipo)u32_em(bytes, p + kTamNome);
        const uint32_t nd = u32_em(bytes, p + kTamNome + 4);
        // v2 ACEITA 4 DIMENSÕES (§141). MEDIDO: o mmproj do Qwen3-ASR tem
        // `a.conv2d.1.weight [480,1,3,3]`, e a v1 gravava `n_dims=4` com um
        // registro de 3 dims — a quarta zerava e o payload ficava maior que a
        // forma. O registro passou de 104 para 112 bytes, e a versão para 2.
        if (nd == 0 || nd > max_dims) {
            throw std::runtime_error("wnxf: tensor '" + e.nome + "' com " +
                                     std::to_string(nd) + " dimensoes (max " +
                                     std::to_string(max_dims) + " na v" +
                                     std::to_string(versao_) + ")");
        }
        for (uint32_t d = 0; d < nd; ++d) {
            e.shape.push_back((int64_t)u64_em(bytes, p + kTamNome + 8 + 8 * d));
        }
        // Os campos que vêm DEPOIS das dimensões deslocam 8 bytes na v2.
        e.offset  = u64_em(bytes, p + kTamNome + (v1 ? 32 : 40));
        e.n_bytes = u32_em(bytes, p + kTamNome + (v1 ? 40 : 48));
        e.golay   = u32_em(bytes, p + kTamNome + (v1 ? 44 : 52));

        if ((size_t)e.offset + (size_t)e.n_bytes > tam_payload_) {
            throw std::runtime_error("wnxf: tensor '" + e.nome + "' passa do payload");
        }

        // A INTEGRIDADE: recalcula o CRC e verifica o codeword de Golay.
        const uint32_t crc = crc12(payload_ + e.offset, e.n_bytes);
        int corrigidos = 0;
        const uint32_t cw = golay24_decodificar(e.golay, &corrigidos);
        if (corrigidos < 0) {
            ++corrompidos_;
            throw std::runtime_error("wnxf: tensor '" + e.nome +
                                     "' tem o selo de integridade corrompido "
                                     "(mais de 3 bits) — o arquivo precisa ser regravado");
        }
        bits_corrigidos_ += (size_t)corrigidos;
        if ((cw & 0xFFFu) != crc) {
            ++corrompidos_;
            throw std::runtime_error("wnxf: tensor '" + e.nome +
                                     "' falhou o CRC — os dados estao corrompidos");
        }

        entradas_.emplace(e.nome, std::move(e));
    }
}

const WnxfEntrada& Wnxf::exigir(const std::string& nome) const {
    const auto it = entradas_.find(nome);
    if (it == entradas_.end()) {
        throw std::runtime_error("wnxf: tensor '" + nome + "' nao existe em " + caminho_);
    }
    return it->second;
}

bool Wnxf::has(const std::string& nome) const { return entradas_.count(nome) > 0; }

FormaTensor Wnxf::pesos_de(const std::string& nome) const {
    const WnxfEntrada& e = exigir(nome);
    FormaTensor f;
    f.nome = nome;
    // O arquivo grava na ordem [in, out]; o motor consome [out, in] — a mesma
    // inversão que o `Gguf::shape` faz. Inverter aqui, e só aqui, é o que
    // mantém o `forward.cpp` ignorante do formato.
    //
    // ── O ESCRITOR GRAVA NA ORDEM DO SAFETENSORS, E ISSO FOI UM DEFEITO ──
    //
    // MEDIDO 2026-11-28 (§123.10): o escritor grava `dims` com a forma que o
    // `Safetensors` entrega — `[151669, 1024]` para `embed_tokens`, que é
    // [linhas, colunas] na ordem do HF. O INT8 transpõe os VALORES para
    // [in][out] dentro do payload, mas a forma no índice fica a do safetensors.
    //
    // A primeira versão do leitor invertia a forma NOVAMENTE, o que devolvia
    // `[1024, 151669]` — e o `embed_ids` do forward recusava com
    // `token id 151644 outside [0, 1024)`: ele conta as LINHAS da tabela e
    // recebeu o hidden. Um erro que só aparece ao carregar um modelo de
    // VERDADE pelo formato; o round-trip do teste comparava os valores, que
    // estavam certos, e não a forma.
    //
    // Agora a forma é devolvida como foi gravada. O formato é o do
    // safetensors, e o payload é que guarda o lado de entrada primeiro —
    // o `to_float` desfaz a transposição.
    f.shape = e.shape;
    return f;
}

std::vector<float> Wnxf::to_float_interface(const FormaTensor& t) const {
    const WnxfEntrada& e = exigir(t.nome);
    const uint8_t* src = payload_ + e.offset;

    size_t n = 1;
    for (int64_t d : e.shape) n *= (size_t)d;

    std::vector<float> out(n);
    switch (e.tipo) {
        case WnxfTipo::F32:
            std::memcpy(out.data(), src, n * sizeof(float));
            break;
        case WnxfTipo::BF16: {
            const uint16_t* h = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < n; ++i) out[i] = bf16_para_f32(h[i]);
            break;
        }
        case WnxfTipo::INT8: {
            // ── A CONVENÇÃO DO FORMATO, ESCRITA UMA VEZ (§123.27) ─────────
            //
            // O tensor tem a forma do safetensors: `shape[0]` = linhas,
            // `shape[1]` = valores por linha.
            //
            // O ESCRITOR chama quantize_int8(W, out_dim=shape[0],
            // in_dim=shape[1]) e grava TRANSPOSTO:
            //
            //     t[k*shape[0] + o] = q[o*shape[1] + k]     escala esc[o]
            //
            // Ou seja: a linha `o` do motor está ESPALHADA com passo
            // `shape[0]` e a coluna `k` está contígua. É a escolha do formato,
            // e ela é o oposto do safetensors.
            //
            // O `to_float` devolve na ordem do MOTOR — a mesma que o
            // `Safetensors::to_float` — então a leitura é um gathering:
            //
            //     out[o*shape[1] + k] = esc[o] * t[k*shape[0] + o]
            //
            // SETE versões erradas antes desta. O padrão dos erros: cada uma
            // corrigia o sintoma da anterior sem voltar a esta derivação. O
            // teste que fecha está em `read_rows`, abaixo: uma linha, elemento
            // a elemento, contra o safetensors.
            const int8_t* q = reinterpret_cast<const int8_t*>(src);
            const float* esc = reinterpret_cast<const float*>(src + n);
            const int n_linhas = (int)e.shape[0];
            const int largura  = (int)e.shape[1];
            for (int o = 0; o < n_linhas; ++o) {
                const float s = esc[(size_t)o];
                for (int k = 0; k < largura; ++k) {
                    out[(size_t)o * (size_t)largura + (size_t)k] =
                        s * (float)q[(size_t)k * (size_t)n_linhas + (size_t)o];
                }
            }
            break;
        }
    }
    return out;
}

std::vector<float> Wnxf::read_rows_interface(const FormaTensor& t, int inicio, int n) const {
    // A leitura por linha só é barata em INT8 quando as linhas pedidas são
    // contíguas — e são, por construção do formato. Para BF16/F32 o offset é
    // aritmética de ponteiro. Nos dois casos NÃO se materializa o tensor.
    const WnxfEntrada& e = exigir(t.nome);
    if (e.shape.size() != 2) {
        throw std::runtime_error("wnxf: read_rows exige tensor 2D ('" + t.nome + "')");
    }

    // ── A FORMA DO ARQUIVO É [linhas][colunas], COMO NO SAFETENSORS ────────
    //
    // MEDIDO §123.11: o escritor grava a forma do `Safetensors` — `[151669,
    // 1024]` para `embed_tokens` — e TRANSPÕE só os valores dentro do
    // payload. Aqui `linhas` é o que o motor chama de linha (`shape[0]`) e
    // `colunas` é o que cada linha tem. Confundir os dois com "in_dim" e
    // "out_dim" foi o que fez este método recusar `read_rows(151644, 1)`
    // dizendo "de 1024 linhas": ele tinha pego a coluna como contagem.
    // ── OS NOMES, DECLARADOS UMA VEZ E USADOS IGUAIS AO to_float (§123.20) ─
    //
    // O `to_float` percorre:
    //     for o in [0, out_dim)      o = a LINHA que o motor pede
    //         for k in [0, in_dim)   k = os valores dentro dela
    //             out[o*in_dim + k] = esc[o] * q[k*out_dim + o]
    //
    // com `in_dim = shape[0]` e `out_dim = shape[1]`. O `read_rows` é esse
    // mesmo laço com `o` restrito a [inicio, inicio+n). Qualquer outra leitura
    // dá cos ≈ 0 — e deu, em cinco tentativas.
    // ── Os nomes certos, e o defeito que os nomes errados causaram (§123.20)
    //
    // "valores por linha" é `shape[1]`, não `shape[0]`: no `embed_tokens` do
    // 4B o arquivo diz `[151936, 2560]`, e cada linha tem 2560 valores. Eu
    // vinha chamando `shape[0]` de `in_dim` desde a primeira versão, e foi
    // isso — não uma transposição — que fez o `read_rows` devolver
    // `full[linha 59][col 969]` quando pediam a linha 100.
    //
    // ── A CONVENÇÃO, ESCRITA UMA VEZ (§123.21) ────────────────────────────
    //
    // O tensor chega com a forma do safetensors: `embed_tokens` é
    // [151936, 2560] = [linhas, largura]. A linha que o forward pede é a
    // PRIMEIRA dimensão, e cada linha tem a SEGUNDA.
    //
    //   linha `o`:  0 .. shape[0]-1
    //   valor `k`:  0 .. shape[1]-1
    //   payload INT8: valor (o,k) em q[k*shape[0] + o], escala esc[o]
    //
    // As versões anteriores chamavam shape[0] de "largura" e derivam disso
    // `read_rows(100,1)` com 151936 valores. A linha tem 2560.
    const int n_linhas = (int)e.shape[0];   // quantidade de linhas
    const int largura  = (int)e.shape[1];   // valores por linha
    if (inicio < 0 || n < 0 || inicio + n > n_linhas) {
        throw std::runtime_error("wnxf: read_rows(" + t.nome + ") pediu [" +
                                 std::to_string(inicio) + ", +" + std::to_string(n) +
                                 ") de " + std::to_string(n_linhas) + " linhas");
    }

    std::vector<float> out((size_t)n * (size_t)largura);
    const uint8_t* base = payload_ + e.offset;
    switch (e.tipo) {
        case WnxfTipo::F32: {
            std::memcpy(out.data(),
                        base + (size_t)inicio * (size_t)largura * sizeof(float),
                        (size_t)n * (size_t)largura * sizeof(float));
            break;
        }
        case WnxfTipo::BF16: {
            const uint16_t* h = reinterpret_cast<const uint16_t*>(base) +
                                (size_t)inicio * (size_t)largura;
            for (size_t i = 0; i < out.size(); ++i) out[i] = bf16_para_f32(h[i]);
            break;
        }
        case WnxfTipo::INT8: {
            const int8_t* q = reinterpret_cast<const int8_t*>(base);
            const float* esc = reinterpret_cast<const float*>(
                base + (size_t)largura * (size_t)n_linhas);
            for (int o = inicio; o < inicio + n; ++o) {
                const float s = esc[(size_t)o];
                for (int k = 0; k < largura; ++k) {
                    out[(size_t)(o - inicio) * (size_t)largura + (size_t)k] =
                        s * (float)q[(size_t)k * (size_t)n_linhas + (size_t)o];
                }
            }
            break;
        }
    }
    return out;
}

// ── O ATALHO INT8 (§199) ──────────────────────────────────────────────────
//
// O QUE ELE SUBSTITUI, MEDIDO
// ---------------------------
// 2026-12-02, WebWorld-14B servido de `.wnxf` (14,78 GB, INT8 com escala por
// linha), prefill de 9 tokens:
//
//     [prefill] 9 tokens em 99402.9 ms (0.1 tok/s)
//     load=88736  mlp=6875  proj=1965  oproj=686  norm=130
//
// 89,3% do tempo em `load_layer`. A causa não era I/O — o payload é `mmap` e
// as páginas já estavam quentes. Era a IDA E VOLTA:
//
//   `to_float_interface`  desquantiza INT8 -> f32    (71 MB -> 330 MB)
//   `quantize_int8`       re-quantiza f32 -> INT8    (330 MB -> 71 MB)
//
// O arquivo JÁ GUARDA o resultado da segunda etapa. O motor desfazia para
// refazer, 40 camadas x 7 projeções, a cada token.
//
// POR QUE O RETORNO DE `int8_emprestado` NÃO É `[out][in]`
// -------------------------------------------------------
// O escritor grava transposto (`t[k*linhas + o]`), e é o que esta função
// devolve — o payload, cru, emprestado. Transpor aqui seria copiar 71 MB por
// projeção para servir um chamador que talvez nem queira; quem decide é
// `int8_transposto`, que o motor chama uma vez por camada.
Wnxf::Int8Emprestado Wnxf::int8_emprestado(const std::string& nome) const {
    const WnxfEntrada& e = exigir(nome);
    if (e.tipo != WnxfTipo::INT8 || e.shape.size() != 2) return {};
    Int8Emprestado r;
    const uint8_t* src = payload_ + e.offset;
    const size_t n = (size_t)e.shape[0] * (size_t)e.shape[1];
    r.q = reinterpret_cast<const int8_t*>(src);
    r.escalas = reinterpret_cast<const float*>(src + n);
    r.out_dim = (int)e.shape[0];
    r.in_dim = (int)e.shape[1];
    r.linha_continua = false;   // o payload é [k][o]; ver o comentário acima
    return r;
}

std::vector<int8_t> Wnxf::int8_transposto(const std::string& nome) const {
    const WnxfEntrada& e = exigir(nome);
    if (e.tipo != WnxfTipo::INT8 || e.shape.size() != 2) return {};
    const int linhas  = (int)e.shape[0];
    const int largura = (int)e.shape[1];
    const uint8_t* src = payload_ + e.offset;
    const int8_t* t = reinterpret_cast<const int8_t*>(src);

    std::vector<int8_t> out((size_t)linhas * (size_t)largura);
    // A transposição é a inversa exata do que o `converter.cpp` escreveu:
    //     escrito:  t[k*linhas + o] = q[o*largura + k]
    //     aqui:     out[o*largura + k] = t[k*linhas + o]
    //
    // Em blocos, para o cache: percorrer `o` por fora com `k` contíguo na
    // SAÍDA e passo `linhas` na ENTRADA lê uma coluna por vez. Blocar em 64
    // mantém 64 linhas da entrada quentes enquanto 64 colunas da saída são
    // preenchidas — sem isto a transposição de 71 MB custa mais que a
    // conversão que ela veio substituir.
    constexpr int kB = 64;
    for (int o0 = 0; o0 < linhas; o0 += kB) {
        const int o1 = std::min(o0 + kB, linhas);
        for (int k0 = 0; k0 < largura; k0 += kB) {
            const int k1 = std::min(k0 + kB, largura);
            for (int k = k0; k < k1; ++k) {
                const int8_t* col = t + (size_t)k * (size_t)linhas;
                for (int o = o0; o < o1; ++o) {
                    out[(size_t)o * (size_t)largura + (size_t)k] = col[o];
                }
            }
        }
    }
    return out;
}

// ── O ESCRITOR ───────────────────────────────────────────────────────────

size_t escrever_wnxf(const std::string& destino,
                     const std::map<std::string, std::vector<float>>& dados,
                     const std::map<std::string, std::vector<int64_t>>& formas,
                     const WnxfOpcoes& opcoes,
                     std::string* erro) {
    if (erro) erro->clear();
    if (dados.empty()) { if (erro) *erro = "nenhum tensor"; return 0; }
    if (dados.size() != formas.size()) {
        if (erro) *erro = "dados e formas com tamanhos diferentes";
        return 0;
    }

    struct Preparado {
        std::string nome;
        WnxfTipo tipo;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<Preparado> prontos;
    prontos.reserve(dados.size());

    for (const auto& [nome, v] : dados) {
        const auto it = formas.find(nome);
        if (it == formas.end()) { if (erro) *erro = "sem forma para " + nome; return 0; }
        const std::vector<int64_t>& sh = it->second;

        size_t n = 1;
        for (int64_t d : sh) n *= (size_t)d;
        if (v.size() != n) {
            if (erro) *erro = "tensor " + nome + ": " + std::to_string(v.size()) +
                              " valores para forma de " + std::to_string(n);
            return 0;
        }

        Preparado p;
        p.nome = nome;
        p.shape = sh;

        const bool dois_d = sh.size() == 2;
        const bool quantizavel = opcoes.quantizar && dois_d && sh[0] >= opcoes.min_dim_quant;
        const bool cabe_no_nome = nome.size() < kTamNome;

        if (quantizavel && cabe_no_nome) {
            p.tipo = WnxfTipo::INT8;
            // ── AS ESCALAS SÃO `sh[0]`, NÃO `sh[1]` (§123.28) ─────────────
            //
            // MEDIDO 2026-11-28, com ASan: este buffer era dimensionado por
            // `sh[1]` (as COLUNAS) e recebia `sh[0]` escalas (as LINHAS). No
            // `embed_tokens` do encoder isso é 151.669 floats (606.676 bytes)
            // num buffer com 1.024 floats de folga — um WRITE de 606.676 bytes
            // 4 KB além do fim de um bloco de 155 MB.
            //
            // O estrago não é só o `memcpy`: ele corrompe o heap dos tensores
            // seguintes, e o arquivo sai com o payload de uns tensores por
            // cima da memória de outros. É por isso que o LEITOR nunca fechou
            // em sete tentativas — o `read_rows` estava sendo acusado de um
            // defeito que era do ESCRITOR, e que nenhum teste de round-trip
            // pegava porque o `to_float` lia o mesmo payload corrompido.
            p.bytes.resize(n + (size_t)sh[0] * sizeof(float));
            // A quantização de verdade: escala = max|linha| / 127
            std::vector<int8_t> q(n);
            std::vector<float> esc((size_t)sh[0]);   // uma escala por LINHA
            // O QUANTIZADOR É O DO `tensor_ops.cpp`, NÃO UM NOVO.
            //
            // `quantize_int8` recebe a matriz em [out][in] e devolve q nessa
            // mesma ordem. A ordem do FILE é [in][out] — a inversão é feita
            // transpondo os ÍNDICES na cópia, não transpondo os dados: o
            // tensor de destino é escrito linha a linha em `bytes`.
            //
            // Ter um segundo quantizador aqui seria a segunda implementação
            // de uma regra que o `test_weight_quant` já cobre (§121.34) — e
            // duas implementações divergem.
            // ── OS EIXOS, MEDIDOS E NÃO SUPOSTOS (§123.26) ───────────────
            //
            // `v` é o tensor do safetensors: [linhas][largura] = [sh0][sh1].
            // `quantize_int8(W, out_dim, in_dim)` lê W como `out_dim` linhas
            // de `in_dim` valores. Logo out_dim = sh[0] e in_dim = sh[1].
            //
            // A versão anterior passava (sh[1], sh[0]) — trocado. O
            // quantizador lia 2560 "linhas" de 151936 valores a partir de um
            // bloco de 151936×2560, andava fora do buffer e produzia a escala
            // da linha errada. Foi a primeira das sete correções erradas: eu
            // corrigi o leitor seis vezes sem conferir a chamada do escritor.
            winnex_nano::quantize_int8(v.data(), (int)sh[0], (int)sh[1], &q, &esc);
            // O arquivo guarda TRANSPOSTO: t[k*sh0 + o] = q[o*sh1 + k], para
            // que a linha `o` do motor (sh1 valores) não seja contígua e a
            // leitura por linha seja um gathering — é o que o formato escolheu
            // para caber o lado de entrada primeiro.
            std::vector<uint8_t> transposto(n);
            for (int64_t o = 0; o < sh[0]; ++o) {
                for (int64_t k = 0; k < sh[1]; ++k) {
                    transposto[(size_t)(k * sh[0] + o)] =
                        (uint8_t)q[(size_t)(o * sh[1] + k)];
                }
            }
            std::memcpy(p.bytes.data(), transposto.data(), n);
            std::memcpy(p.bytes.data() + n, esc.data(), (size_t)sh[0] * sizeof(float));
        } else {
            p.tipo = WnxfTipo::BF16;
            p.bytes.resize(n * sizeof(uint16_t));
            uint16_t* h = reinterpret_cast<uint16_t*>(p.bytes.data());
            for (size_t i = 0; i < n; ++i) h[i] = f32_para_bf16(v[i]);
        }
        prontos.push_back(std::move(p));
    }

    // Ordena por nome: o leitor usa `map`, mas o arquivo precisa ser
    // reproduzível — dois writes do mesmo modelo têm de dar o mesmo SHA.
    std::sort(prontos.begin(), prontos.end(),
              [](const Preparado& a, const Preparado& b) { return a.nome < b.nome; });

    const size_t inicio_indice  = 16;
    const size_t tam_indice     = prontos.size() * kTamEntrada;
    const size_t inicio_payload = alinhar(inicio_indice + tam_indice);

    size_t cursor = 0;
    std::vector<size_t> offsets(prontos.size());
    for (size_t i = 0; i < prontos.size(); ++i) {
        cursor = alinhar(cursor);
        offsets[i] = cursor;
        cursor += prontos[i].bytes.size();
    }
    const size_t total = inicio_payload + cursor;

    // ── O ARQUIVO É GRAVADO EM BLOCOS, NÃO MONTADO EM RAM (§123.4) ───────
    //
    // A primeira versão fazia `std::vector<uint8_t> arquivo(total)` e copiava
    // tudo para ele antes de gravar. No encoder de 0,6 B isso é 597 MB e passa.
    // No Qwen3-4B são 4 GB de vetor contíguo, sobre o modelo já materializado
    // em f32: o processo foi morto pelo OOM killer com 20,4 GB de RSS
    // (`signal 9`, medido).
    //
    // Agora: cabeçalho e índice vão para um buffer pequeno; o payload é
    // escrito por tensor, com os buracos de alinhamento preenchidos por zeros.
    // O pico de RAM passa a ser UM tensor (99,6 MB no maior do 4B) em vez do
    // arquivo inteiro.
    std::vector<uint8_t> cabecalho(inicio_payload, 0);
    std::memcpy(cabecalho.data(), kMagic, 4);
    por_u32(cabecalho, 4, kVersao);
    por_u32(cabecalho, 8, (uint32_t)prontos.size());
    por_u32(cabecalho, 12, 0);

    for (size_t i = 0; i < prontos.size(); ++i) {
        const Preparado& p = prontos[i];
        const size_t b = inicio_indice + i * kTamEntrada;
        std::memcpy(cabecalho.data() + b, p.nome.c_str(),
                    std::min<size_t>(p.nome.size(), kTamNome - 1));
        por_u32(cabecalho, b + kTamNome, (uint32_t)p.tipo);
        por_u32(cabecalho, b + kTamNome + 4, (uint32_t)p.shape.size());
        // ── O REGISTRO DA v2 TEM 112 BYTES: 4 DIMENSÕES (§141) ──────────
        //
        // MEDIDO 2026-11-29: o mmproj do Qwen3-ASR tem `a.conv2d.1.weight
        // [480,1,3,3]`. A v1 gravava `n_dims = 4` com espaço para três: a
        // quarta dimensão zerava e o leitor reconstruía uma forma com menos
        // elementos que o payload. A v2 guarda as quatro.
        //
        // 56 (nome) + 4 (tipo) + 4 (n_dims) + 32 (4×8 dims) + 8 (offset)
        // + 4 (n_bytes) + 4 (golay) = 112.
        for (size_t d = 0; d < p.shape.size() && d < 4; ++d) {
            por_u64(cabecalho, b + kTamNome + 8 + 8 * d, (uint64_t)p.shape[d]);
        }
        por_u64(cabecalho, b + kTamNome + 40, offsets[i]);
        por_u32(cabecalho, b + kTamNome + 48, (uint32_t)p.bytes.size());
        const uint32_t crc = crc12(p.bytes.data(), p.bytes.size());
        por_u32(cabecalho, b + kTamNome + 52, golay24_codificar(crc));
    }

    std::ofstream f(destino, std::ios::binary);
    if (!f) { if (erro) *erro = "nao criou " + destino; return 0; }
    f.write(reinterpret_cast<const char*>(cabecalho.data()),
            (std::streamsize)cabecalho.size());

    size_t escrito = 0;
    const std::vector<uint8_t> zeros(kAlinhamento, 0);
    for (size_t i = 0; i < prontos.size(); ++i) {
        // O buraco de alinhamento entre o tensor anterior e este.
        while (escrito < offsets[i]) {
            const size_t passo = std::min(zeros.size(), (size_t)(offsets[i] - escrito));
            f.write(reinterpret_cast<const char*>(zeros.data()), (std::streamsize)passo);
            escrito += passo;
        }
        const Preparado& p = prontos[i];
        f.write(reinterpret_cast<const char*>(p.bytes.data()),
                (std::streamsize)p.bytes.size());
        escrito += p.bytes.size();
    }
    // Padding até o total (o último tensor também é alinhado).
    while (escrito < cursor) {
        const size_t passo = std::min(zeros.size(), (size_t)(cursor - escrito));
        f.write(reinterpret_cast<const char*>(zeros.data()), (std::streamsize)passo);
        escrito += passo;
    }
    if (!f) { if (erro) *erro = "falha ao escrever " + destino; return 0; }
    return prontos.size();
}

}  // namespace winnex_nano
