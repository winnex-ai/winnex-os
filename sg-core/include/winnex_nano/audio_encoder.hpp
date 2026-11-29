// audio_encoder.hpp — o encoder de áudio do Qwen3-ASR (peça 3, §113).
//
// O QUE ELE É, MEDIDO NO mmproj (§113.8): 302 tensores, 18 blocos, 896 dims.
// Não é reuso do `forward.cpp` de texto: é outro módulo. Quatro diferenças o
// separam do transformer de texto da árvore, e cada uma falha em silêncio:
//
//   1. BIAS EM TODA PROJEÇÃO. O Qwen3 de texto não usa bias em nenhuma; este
//      usa em oito lugares por camada. Esquecer um dá um modelo que carrega,
//      responde, e responde pior.
//   2. FFN GELU-ERF, NÃO SILU. `silu_inplace` existe e é a função errada.
//   3. POSIÇÃO ADITIVA de 1500×896, não RoPE. Somar `a.position_embd` na
//      sequência é a única posição que este encoder conhece.
//   4. POOLING 4×4 ANTES de `a.conv_out`: 480 canais em 1 mapa viram 480×16.
//
// A ENTRADA É O MEL, NÃO PCM. O caminho completo é:
//
//   PCM 16 kHz -> stft_magnitude -> mel_filterbank -> mel_log
//              -> [1, 128, 1500]  -> conv2d.1/2/3 -> ViT 18 blocos
//              -> mm.a -> [N, 1024]   (a dimensão do LLM)
//
// A primeira metade já existe e está provada (§113, 18/18 e 4/4). Este cabeçalho
// declara a segunda.
//
// BSL 1.1 | pay@winnex.ai | (c) Winnex Brasil Soluções Empresariais LTDA-ME
#ifndef WINNEX_NANO_AUDIO_ENCODER_HPP
#define WINNEX_NANO_AUDIO_ENCODER_HPP

#include <cstdint>
#include <vector>

#include "winnex_nano/gguf.hpp"

namespace winnex_nano {

// A configuração do encoder, lida dos metadados do mmproj (não do GGUF
// principal — o `clip.audio.*` vive no mmproj).
struct ConfigAudio {
    int n_mel_bins       = 128;
    int hidden           = 896;    // clip.audio.embedding_length
    int n_camadas         = 18;     // clip.audio.block_count
    int n_cabecas         = 14;     // clip.audio.attention.head_count
    int ffn              = 3584;   // clip.audio.feed_forward_length
    int dim_projecao     = 1024;   // clip.audio.projection_dim
    int n_conv_canais     = 480;    // a.conv2d.*.weight
    int max_posicoes      = 1500;   // a.position_embd.weight
    float eps_norm       = 1e-5f;  // clip.audio.attention.layer_norm_epsilon

    // Lê do mmproj. Levanta com mensagem clara se algum campo faltar — um
    // default silencioso aqui muda a arquitetura e não falha.
    static ConfigAudio do_mmproj(const Gguf& g);
};

// Encoder carregado e pronto para usar.
//
// A ORDEM DOS FATORES É A DO PESO. O GGUF grava `[896, 896]`, e o safetensors
// grava `[out, in]`; `Gguf::to_float` já entrega na ordem do safetensors, então
// `Y[o] = Σ_i W[o][i] · x[i]` é a conta certa com o que sai do leitor.
class AudioEncoder {
public:
    AudioEncoder(const Gguf& mmproj, ConfigAudio cfg);

    // Entrada: mel `[n_mel_bins × quadros]`, linha = banda mel, coluna = tempo.
    // (É o que `mel_log` devolve, com `quadros` = n_mel e n_mel = n_mel_bins —
    // cuidado com os dois nomes que trocam de papel entre a função e o tensor.)
    //
    // Saída: `quadros_parche × dim_projecao`, a sequência que vai ao LLM.
    std::vector<float> codificar(const std::vector<float>& mel, int quadros) const;

    const ConfigAudio& config() const { return cfg_; }
    size_t tensores_carregados() const { return pesos_.size(); }

private:
    struct Bloco {
        std::vector<float> ln1_w, ln1_b;
        std::vector<float> q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b;
        std::vector<float> ln2_w, ln2_b;
        std::vector<float> up_w, up_b, down_w, down_b;
    };

    void carregar(const Gguf& g, int camada, Bloco& b);

    ConfigAudio cfg_;
    std::vector<Bloco> pesos_;

    // A fronteira entre o sinal e o transformer.
    std::vector<float> conv1_w, conv1_b;
    std::vector<float> conv2_w, conv2_b;
    std::vector<float> conv3_w, conv3_b;
    std::vector<float> conv_out_w;
    std::vector<float> posicao;      // [max_posicoes × hidden]
    std::vector<float> post_ln_w, post_ln_b;
    // mm.a.mlp.1 (896→896, COM bias) e mm.a.mlp.2 (896→1024, COM bias).
    // O bias do .2 existe no arquivo (`mm.a.mlp.2.bias [1024]`, §113.8) e o
    // `build_ffn` do grafo o passa como `mm_2_b`. Esquecê-lo não falha:
    // desloca os 1024 valores por uma constante.
    std::vector<float> proj_w, proj_b;     // mlp.1
    std::vector<float> proj_w2, proj_b2;   // mlp.2
};

}  // namespace winnex_nano

#endif  // WINNEX_NANO_AUDIO_ENCODER_HPP
