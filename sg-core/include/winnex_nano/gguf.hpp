/**
 * gguf.hpp — native GGUF reader (peça 0, §110).
 *
 * Reads a .gguf file: the binary header + typed metadata + the tensor index,
 * and serves each tensor as f32 — the SAME shape as Safetensors::to_float(), so
 * the forward pass does not know which format the weights came from.
 *
 * ESCOPO, MEDIDO NOS MODELOS QUE A ÁRVORE PRECISA (§110.1):
 *
 *   Qwen3-Embedding f16     F16 + F32
 *   Qwen3-ASR / TTS         Q8_0 + F32
 *   mmproj de ambos         F32 + F16 + Q8_0
 *
 * Três tipos, nenhum Q4_K/Q6_K. Um leitor que implementa a família K antes de
 * ter um consumidor dela seria código sem gabarito — e a dequantização de K é
 * exatamente onde este tipo de leitor erra calado.
 *
 * O QUE ELE NÃO FAZ, E POR QUÊ (§110.4):
 *   - não escreve GGUF            nenhum chamador escreve
 *   - não quantiza                só desquantiza no load
 *   - não interpreta mmproj       o mmproj É um GGUF; quem sabe que é visão
 *                                 ou áudio é o consumidor, não o leitor
 *   - não usa mmap                o safetensors também lê para RAM hoje; a
 *                                 otimização fica para depois de funcionar
 *
 * BSL 1.1 | pay@winnex.ai | (c) Winnex Brasil Soluções Empresariais LTDA-ME
 */
#ifndef WINNEX_NANO_GGUF_HPP
#define WINNEX_NANO_GGUF_HPP

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "winnex_nano/pesos.hpp"

namespace winnex_nano {

// Os 13 tipos de valor de metadado do GGUF (versão 3).
enum class GgufTipo : uint32_t {
    UINT8    = 0,  INT8    = 1,  UINT16  = 2,  INT16  = 3,
    UINT32   = 4,  INT32   = 5,  FLOAT32 = 6,  BOOL   = 7,
    STRING   = 8,  ARRAY   = 9,  UINT64  = 10, INT64  = 11,
    FLOAT64  = 12,
};

// Os tipos de tensor do GGUF. Só os três primeiros são lidos; os outros ficam
// nomeados para que o erro diga QUAL tipo não foi implementado, em vez de
// "tipo 12".
enum class GgufDtype : uint32_t {
    F32   = 0,   F16    = 1,   Q4_0  = 2,   Q4_1  = 3,
    Q5_0  = 6,   Q5_1   = 7,   Q8_0  = 8,   Q8_1  = 9,
    Q2_K  = 10,  Q3_K   = 11,  Q4_K  = 12,  Q5_K  = 13,
    Q6_K  = 14,  Q8_K   = 15,  BF16  = 30,
};

// Um valor de metadado, já decodificado. O GGUF tem treze tipos e o leitor
// precisa dos treze: `general.tags` é lista de string, mas
// `qwen3.attention.head_count_kv` vem como lista de int32 quando o modelo tem
// mais de um tipo de cabeça por camada — o caso real que quebrou o protótipo
// do §110.7.
struct GgufValor {
    GgufTipo tipo = GgufTipo::UINT32;
    bool	 b     = false;
    int64_t  i     = 0;      // cobre UINT8..INT64 sem perder sinal
    double   f     = 0.0;    // FLOAT32 / FLOAT64
    std::string s;           // STRING
    std::vector<GgufValor> arr;  // ARRAY

    // Acessores que levantam com o nome da chave quando o tipo não é o pedido.
    // Sem isso, um `general.architecture` lido como int32 devolve 0 e o erro
    // aparece muito depois, no forward.
    int64_t     como_int(const std::string& chave) const;
    double      como_float(const std::string& chave) const;
    std::string como_string(const std::string& chave) const;
};

// Um tensor do índice. `offset` é relativo ao INÍCIO DO PAYLOAD (o índice já
// inclui o alinhamento), não ao começo do arquivo — é a diferença que faz a
// primeira leitura devolver lixo silencioso se for confundida.
struct GgufTensor {
    std::string name;
    std::vector<uint64_t> dims;   // ordem do GGUF: [colunas, linhas]
    GgufDtype   dtype  = GgufDtype::F32;
    uint64_t    offset = 0;       // bytes, a partir de data_base_
};

// Leitor imutável de um arquivo GGUF.
//
// A CONVENÇÃO DE DIMENSÕES É INVERTIDA em relação ao safetensors: o GGUF grava
// `token_embd.weight` como [1024, 151669] (colunas primeiro) e o safetensors
// grava [151669, 1024]. Um consumidor que troca as duas não recebe erro — ele
// multiplica pela matriz transposta. Por isso `shape()` já devolve na ordem do
// safetensors, e o campo `dims` guarda a ordem CRUA do arquivo para quem
// precisar conferir.
class Gguf {
public:
    explicit Gguf(const std::string& path);

    // Metadados. `tem()`/`valor()` não levantam; `como_*` levantam com a chave.
    bool tem(const std::string& chave) const { return meta_.count(chave) > 0; }
    const GgufValor* valor(const std::string& chave) const;
    const std::map<std::string, GgufValor>& meta() const { return meta_; }

    // Índice de tensores.
    bool has(const std::string& name) const { return tensores_.count(name) > 0; }
    const GgufTensor& get(const std::string& name) const;
    const std::map<std::string, GgufTensor>& tensores() const { return tensores_; }
    size_t count() const { return tensores_.size(); }

    // Shape na ordem do SAFETENSORS (a inversa da do arquivo).
    std::vector<int64_t> shape(const std::string& name) const;

    // O tensor em f32 — a mesma saída que Safetensors::to_float().
    // Desquantiza Q8_0 e converte F16/F32. Levanta para os tipos não lidos,
    // nomeando o tipo.
    std::vector<float> to_float(const GgufTensor& t) const;
    std::vector<float> to_float(const std::string& name) const;

    // Leitura por linhas: converte só [row_start, row_start+n_rows) de um
    // tensor 2D. É o que o safetensors chama de read_rows, e o que impede o
    // `lm_head` de 2,18 GB de ser materializado para pegar uma linha.
    //
    // A granularidade é a LINHA da matriz tal como o consumidor a vê (ordem do
    // safetensors = linhas x colunas). Em Q8_0 os blocos de 32 são contíguos
    // por linha, então um subconjunto de linhas é sempre um conjunto inteiro
    // de blocos — não há bloco partido entre duas linhas chamadas.
    std::vector<float> read_rows(const std::string& name, int row_start, int n_rows) const;

    // Diagnóstico.
    uint32_t versao() const { return versao_; }
    const std::string& caminho() const { return caminho_; }
    size_t tamanho_payload() const { return payload_.size(); }

private:
    void ler_arquivo(const std::string& path);
    GgufValor ler_valor(GgufTipo tipo);
    void ler_valor_no_array(GgufValor& destino, GgufTipo tipo);
    template <typename T> T ler_escalar();
    std::string ler_string();

    std::string caminho_;
    uint32_t versao_ = 0;
    std::map<std::string, GgufValor> meta_;
    std::map<std::string, GgufTensor> tensores_;

    // O payload inteiro em RAM. O safetensors faz o mesmo no modo que copia,
    // e a decisão de mmap fica para depois de funcionar (§110.4).
    std::vector<uint8_t> payload_;
    const uint8_t* f_ = nullptr;   // cursor durante o parse
    size_t pos_ = 0;
    size_t len_ = 0;
};

// ── A PONTE DE NOMES: GGUF -> HF ────────────────────────────────────────────
//
// MEDIDO (§110.8): o mesmo modelo tem 310 tensores nos dois formatos, mas os
// nomes são de mundos diferentes — `blk.0.attn_q.weight` contra
// `model.layers.0.self_attn.q_proj.weight`. O `forward.cpp` pede os do HF.
//
// A tabela fecha a conta: 1 (token_embd) + 1 (output_norm) + N camadas × 11 = 310
// para N=28. O `q_norm`/`k_norm` são exclusivos do Qwen3 e ENTRAM nas 11; um
// leitor escrito para Llama esquece os dois e perde 56 tensores em silêncio.
//
// Devolve o nome equivalente do HF, ou o nome original quando não reconhece —
// e o `to_float` seguinte levanta com o nome do GGUF, que é o erro que se quer
// ler.
std::string nome_hf_de(const std::string& nome_gguf);

// ── A PONTE DE INTERFACE: Gguf ATRAVÉS DA INTERFACE QUE O ENGINE USA ───────
//
// MEDIDO (§114.10): dos 310 nomes que o `ForwardEngine` pede, o GGUF responde
// **zero**. Ele guarda `blk.0.attn_q.weight` e o engine pede
// `model.layers.0.self_attn.q_proj.weight`; `has()` recebe o nome do HF, não o
// do arquivo.
//
// A ponte é o INVERSO do `nome_hf_de`: uma tabela de 13 pares aplicada a cada
// nome consultado, mais a tradução das dimensões (o GGUF grava [colunas,
// linhas] e o safetensors [linhas, colunas]).
//
// Ela é uma CLASSE SEPARADA e não um método do `Gguf` porque o `Gguf` é o
// leitor do formato e o `Safetensors` é a interface do consumidor: juntar os
// dois faria o leitor carregar a convenção de nomes de um consumidor
// específico, e um segundo consumidor (o encoder de áudio) usa os nomes CRUS
// do arquivo.
class PesosGguf : public Pesos {
public:
    explicit PesosGguf(const Gguf& g) : g_(&g) {}

    // `nome` no vocabulário do HF (o do ForwardEngine).
    bool has(const std::string& nome_hf) const override;

    // A interface, satisfeita com a tradução de nomes e a inversão de dims.
    FormaTensor pesos_de(const std::string& nome_hf) const override;
    std::vector<float> to_float_interface(const FormaTensor& t) const override;
    std::vector<float> read_rows_interface(const FormaTensor& t, int inicio, int n) const override;

    // O tensor, com `shape` já na ordem do safetensors.
    GgufTensor get(const std::string& nome_hf) const;

    // Para quem precisa da forma. Vazia quando o nome não existe.
    std::vector<int64_t> shape(const std::string& nome_hf) const;

    // f32, desquantizando; mesma saída que Safetensors::to_float.
    std::vector<float> to_float(const GgufTensor& t) const;
    std::vector<float> to_float(const std::string& nome_hf) const;

    // Linhas [row_start, +n_rows) de um tensor 2D, sem materializar o resto.
    std::vector<float> read_rows(const std::string& nome_hf, int row_start,
                                 int n_rows) const;

private:
    const Gguf* g_;
};

}  // namespace winnex_nano

#endif  // WINNEX_NANO_GGUF_HPP
