/**
 * wnxf.hpp — o formato de pesos próprio da Winnex (.wnxf).
 *
 * POR QUE ELE EXISTE, MEDIDO (§122)
 * ---------------------------------
 * O `sg-core` lê dois formatos que não são dele: safetensors (o checkpoint HF,
 * em bf16) e GGUF (do llama.cpp, de 13 tipos dos quais usa 3). Nenhum dos dois
 * guarda o que o motor sabe produzir: o `quantize_int8` medido em cos 0,9987 e
 * testado no §121.34.
 *
 * A CONTA QUE JUSTIFICA (§121.21, §122.23)
 *     safetensors do Qwen3-4B em bf16     8,04 GB
 *     Q8_0 do GGUF (escala f16 a cada 32)  4,27 GB
 *     INT8 próprio (escala f32 por linha)  4,03 GB   -5,7%
 *     Q4 (não implementado)                2,26 GB   -71%
 *
 * O GANHO DE 8 BITS É PEQUENO, E ESTÁ DITO. O que o formato compra além do
 * tamanho:
 *
 *   - TRÊS tipos, não treze. O leitor de GGUF tem os nomes de Q4_0..Q6_K e
 *     recusa todos com "só F32, F16, Q8_0" (gguf.cpp:120). Um formato que só
 *     declara o que o motor executa não tem tipo recusável.
 *
 *   - ALINHAMENTO DE 64 BYTES POR TENSOR. É o tamanho de linha de cache desta
 *     máquina; o payload começa alinhado e cada tensor começa alinhado, então
 *     o `_mm256_loadu_ps` trabalha sobre endereços alinhados na prática.
 *
 *   - INTEGRIDADE POR TENSOR COM CÓDIGO DE GOLAY. O `golay.hpp` do
 *     `winnex-math` implementa o G₂₄ estendido (`[24,12,8]`, corrige até 3
 *     bits). Aqui ele guarda um CRC de 12 bits por tensor codificado em 24: um
 *     bloco corrompido é DETECTADO e, por construção, até 3 bits dele são
 *     corrigidos. É a primeira peça do `winnex-math` a entrar em produção, e
 *     entra porque resolve um problema que o formato tem.
 *
 * O QUE ELE NÃO FAZ
 *   não escreve GGUF, não lê safetensors — é um terceiro formato, com o seu
 *   próprio leitor. O `Gguf` e o `Safetensors` continuam existindo: o objetivo
 *   é poder deixar de depender deles, não apagá-los.
 *
 * LAYOUT (little-endian, como o GGUF)
 *
 *     offset 0    magic "WNXF"          4 bytes
 *     offset 4    versao  uint32        4 bytes     (= 1)
 *     offset 8    n_tensores uint32     4 bytes
 *     offset 12   reservado  uint32     4 bytes     (= 0, alinha a 64)
 *     offset 16   indice dos tensores              n_tensores × 64 bytes
 *     ...         padding até múltiplo de 64
 *     offset P    payload, cada tensor alinhado a 64
 *
 *     entrada de índice (88 bytes):
 *       char     nome[56]         NUL-terminado (cabe `model.layers.NN.post_attention_layernorm.weight`)
 *       uint32   tipo
 *       uint32   n_dims           (1, 2 ou 3)
 *       uint64   dims[3]          na ordem do ARQUIVO: [in, out, ...]
 *       uint64   offset           relativo ao payload
 *       uint32   n_bytes
 *       uint32   golay            CRC codificado em G₂₄
 *
 * TIPOS
 *   INT8 = 0   1 byte por valor  + escala f32 por LINHA (só tensores 2D)
 *   BF16 = 1   2 bytes por valor
 *   F32  = 2   4 bytes por valor
 *
 * A escala por linha é o que o §121.21 mediu: 4 bytes por linha inteira contra
 * 2 bytes por bloco de 32 do Q8_0. Com in_dim=2560, 0,0016 B/valor contra
 * 0,0625 — é daí que vêm os 5,7%.
 *
 * BSL 1.1 | pay@winnex.ai | (c) Winnex Brasil Soluções Empresariais LTDA-ME
 */
#ifndef WINNEX_NANO_WNXF_HPP
#define WINNEX_NANO_WNXF_HPP

#include <cstdint>
#include <memory>
#include <map>
#include <string>
#include <vector>

#include "winnex_nano/pesos.hpp"

namespace winnex_nano {

// O tipo de uma entrada do .wnxf.
enum class WnxfTipo : uint32_t {
    INT8 = 0,
    BF16 = 1,
    F32  = 2,
};

// A entrada de índice, já decodificada.
struct WnxfEntrada {
    std::string nome;
    WnxfTipo tipo = WnxfTipo::F32;
    std::vector<int64_t> shape;   // na ordem do ARQUIVO ([in, out]); `Pesos` inverte
    uint64_t offset = 0;          // relativo ao payload
    uint32_t n_bytes = 0;
    uint32_t golay = 0;           // CRC-12 codificado em G₂₄
};

// ── O LEITOR ──────────────────────────────────────────────────────────────
//
// Implementa `Pesos`, então o `ForwardEngine` o aceita como aceita o
// `Safetensors` e o `PesosGguf`. É o terceiro implementador da mesma interface
// — e o §115.1 mostrou que ela são quatro métodos e um campo.
class Wnxf : public Pesos {
public:
    explicit Wnxf(const std::string& caminho);
    // ── MOVE-ONLY DESDE O §198 ────────────────────────────────────────
    //
    // O payload passou a ser um `mmap` guardado por `unique_ptr`. Copiar um
    // `Wnxf` copiaria o mapa — e o mapa é dono de um `fd` e de um intervalo
    // de endereços. Um dos dois fecharia o que o outro ainda usa. Quem
    // precisa de dois, abre o arquivo duas vezes; o custo é um `open`.
    Wnxf(const Wnxf&) = delete;
    Wnxf& operator=(const Wnxf&) = delete;
    Wnxf(Wnxf&&) = default;
    Wnxf& operator=(Wnxf&&) = default;

    bool has(const std::string& nome) const override;
    FormaTensor pesos_de(const std::string& nome) const override;
    std::vector<float> to_float_interface(const FormaTensor& t) const override;
    std::vector<float> read_rows_interface(const FormaTensor& t, int inicio, int n) const override;
    // Devolve os bytes INT8 do próprio payload, sem copiar (§199).
    Int8Emprestado int8_emprestado(const std::string& nome) const override;
    // Copia um tensor INT8 para o layout [out][in] que `dense_matmul_int8`
    // consome. Existe porque o escritor grava TRANSPOSTO (o comentário do
    // `converter.cpp` explica por quê) e o kernel quer linha contínua: um dos
    // dois tem de transpor, e o kernel é o que roda 280 vezes por token.
    //
    // MEDIDO 2026-12-02, no 14B: uma camada são 71 MB de bytes INT8; a
    // transposição custa ~10 ms e a conversão para f32 que ela substitui
    // custava 2,2 s por camada.
    std::vector<int8_t> int8_transposto(const std::string& nome) const override;

    uint32_t versao() const { return versao_; }
    const std::string& caminho() const { return caminho_; }
    size_t count() const { return entradas_.size(); }
    const std::map<std::string, WnxfEntrada>& entradas() const { return entradas_; }
    size_t tamanho_payload() const { return tam_payload_; }

    // Diagnóstico: quantos tensores passaram na verificação Golay.
    size_t tensores_corrompidos() const { return corrompidos_; }
    size_t bits_corrigidos() const { return bits_corrigidos_; }

private:
    void ler_arquivo(const std::string& caminho);
    const WnxfEntrada& exigir(const std::string& nome) const;

    //: O arquivo mapeado. O payload é lido DELE; não há cópia.
    //:
    //: MEDIDO 2026-12-02 (§198): a primeira versão guardava o payload num
    //: `vector<uint8_t>` alimentado por uma leitura do arquivo inteiro. Para
    //: o 4B (4,03 GB) o pico de 8 GB cabia; para o 14B (14,78 GB) o processo
    //: morria com `anon-rss:24.3GB`. O mapa deixa o kernel paginar.
    class MapaArquivo {
    public:
        explicit MapaArquivo(const std::string& caminho);
        ~MapaArquivo();
        MapaArquivo(const MapaArquivo&) = delete;
        MapaArquivo& operator=(const MapaArquivo&) = delete;
        const uint8_t* base() const { return base_; }
        size_t tamanho() const { return tam_; }

    private:
        int fd_ = -1;
        const uint8_t* base_ = nullptr;
        size_t tam_ = 0;
    };

    std::string caminho_;
    uint32_t versao_ = 0;
    std::map<std::string, WnxfEntrada> entradas_;
    std::unique_ptr<MapaArquivo> mapa_;
    //: Ponteiro para dentro do mapa, já deslocado do índice.
    const uint8_t* payload_ = nullptr;
    size_t tam_payload_ = 0;
    size_t corrompidos_ = 0;
    size_t bits_corrigidos_ = 0;
};

// ── O ESCRITOR ────────────────────────────────────────────────────────────
//
// Recebe o que o `Safetensors` já produz (`tensors()` + `to_float`) e grava o
// .wnxf. A regra de tipo, medida no §121.34:
//
//   tensor 2D e in_dim >= 256   ->  INT8   (escala por linha, cos 0,9987)
//   qualquer outro              ->  BF16   (normas, vieses, embeddings)
//
// Os tensores 1D NÃO são quantizados: são 0,39 B de 4,02 B (embedding) e o
// resto é norma e viés, onde um erro de quantização não tem onde se diluir.
struct WnxfOpcoes {
    bool quantizar = true;      // desligar grava tudo em bf16
    int  min_dim_quant = 256;   // abaixo disto, o custo da escala não paga
};

// Grava o arquivo. Devolve o número de tensores escritos, ou 0 em erro (e o
// motivo em `erro`).
size_t escrever_wnxf(const std::string& destino,
                     const std::map<std::string, std::vector<float>>& dados,
                     const std::map<std::string, std::vector<int64_t>>& formas,
                     const WnxfOpcoes& opcoes,
                     std::string* erro);

// ── INTEGRIDADE: o CRC-12 e o Golay ───────────────────────────────────────
//
// Estas três funções são a primeira peça do `winnex-math` em produção. Elas
// reproduzem o G₂₄ estendido porque a árvore não pode depender de um repo
// externo para ler o próprio formato — mas a TABELA GERADORA e o algoritmo são
// os do `golay.hpp`, que o teste do módulo verifica com 14 asserts.
uint32_t crc12(const uint8_t* dados, size_t n);
uint32_t golay24_codificar(uint32_t mensagem12);
// Devolve o codeword corrigido e, em `erros`, quantos bits foram corrigidos
// (-1 quando o padrão não é corrigível — raio de cobertura de G₂₄ é 3).
uint32_t golay24_decodificar(uint32_t recebido, int* erros);

}  // namespace winnex_nano

#endif  // WINNEX_NANO_WNXF_HPP
