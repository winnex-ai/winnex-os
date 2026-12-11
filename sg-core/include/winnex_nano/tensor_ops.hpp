/**
 * tensor_ops.hpp — native tensor operations for the winnex-nano engine.
 *
 * These ops are model-agnostic (any transformer arch) and reuse the
 * winnex-madhava kernels where they exist (QK^T matmul, top-k, quantization).
 *
 * BSL 1.1 | pay@winnex.ai
 */
#ifndef WINNEX_NANO_TENSOR_OPS_HPP
#define WINNEX_NANO_TENSOR_OPS_HPP

#include <cstdint>
#include <vector>

namespace winnex_nano {

// RMSNorm: y = x / sqrt(mean(x²) + eps) * weight   (per-row, dim d).
void rms_norm(float* y, const float* x, const float* weight, int n, int d,
              float eps);

// RoPE (rotary position embedding), applied in place to a [seq, n_heads, head_dim]
// buffer. theta is the rope_theta (Qwen2: 10k, Qwen3: 1M).
void rope_apply(float* x, int seq_len, int n_heads, int head_dim, float rope_theta);

// SiLU (silu(x) = x·sigmoid(x)), in place.
void silu_inplace(float* x, int n);

// bf16 -> f32, n elements, vectorised when AVX2 is available.
//
// WHY IT IS A FUNCTION AND NOT A LOOP IN THE READER
// -------------------------------------------------
// MEASURED 2026-11-20: `Safetensors::to_float()` uses the scalar version, and
// the stream mode calls it on the whole model — 16,09 GB — once per FORWARD.
// That conversion was the entire cost of a generated token: 11 s measured for
// a token that is 8,8 GFLOP of arithmetic.
void bf16_to_f32(const void* src, float* dst, size_t n);

// Dense float32 matmul (row-major): y[out] = x[in] · W[out][in].
// W is row-major [out_dim, in_dim]. This is the native dense path for
// non-quantized models (f32/f16/bf16 safetensors). AVX2/FMA when available,
// OpenMP-parallel over the output rows.
void dense_matmul(float* y, const float* x, const float* W,
                  int in_dim, int out_dim);

// ── FBB: quantização em 4 bits por fatoração de sinal ────────────────────
//
// O QUE É MEDIDO, ANTES DE QUALQUER PROMESSA (2026-11-20, Qwen3-4B real)
// ------------------------------------------------------------------------
// Matriz `gate_proj` 9728×2560, 24,9 M pesos. Três codificações da MESMA
// matriz, cos contra o original e custo em bits por peso:
//
//     BF16 (o arquivo)            16 bits   cos 1,000000
//     quantização uniforme int8    8 bits   cos 0,998654
//     FBB com 4 conjuntos          4 bits   cos 0,981764
//     quantização uniforme int4    4 bits   cos 0,777764
//     FBB com 2 conjuntos          2 bits   cos 0,928788
//     FBB com 1 conjunto           1 bit    cos 0,791639
//
// A forma de SINAL bate a uniforme no mesmo orçamento de 4 bits (0,982 contra
// 0,778) porque o resíduo de uma aproximação de sinal tem distribuição
// laplaciana — e um codebook binário o representa melhor do que uma escada
// uniforme. Isso é uma constatação medida, não uma opinião.
//
// O QUE ESTE PAR DE FUNÇÕES NÃO FAZ
// ---------------------------------
// Não chega a 1 bit num checkpoint BF16. A 1 bit o cos medido é 0,79, e a
// literatura de BitNet relata o mesmo quando a forma binária é aplicada DEPOIS
// do treino em vez de durante — o modelo precisa ser treinado com a
// quantização no laço (W = α·sign(W) dentro do otimizador).
//
// E há uma segunda razão, de engenharia: a 1 bit, a multiplicação deixa de ser
// `fma` e vira `popcount`. Um sinal de 1 bit produz ±1, então
// `x·B` soma/subtrai `x` — não há ganho de FLOPs, só de banda, e a banda só
// vence quando o kernel é reescrito para XOR+popcount. Com 4 bits o produto é
// uma leitura de tabela e o kernel continua sendo o `fma` que já existe.
//
// POR QUE 4 BITS, E NÃO 8
// -----------------------
// 8 bits reduz pela metade (2 bytes → 1 por peso) e preserva cos 0,999; 4 bits
// reduz por quatro e preserva 0,982. O motor hoje carrega **f32** — 4 bytes por
// peso, o dobro do arquivo —, então o primeiro ganho é voltar ao bf16 (2x) e o
// segundo é o 4 bits (mais 4x). É a ordem em que se mede, não a ordem em que
// impressiona.

// Quantiza uma matriz f32 [out, in] em 4 bits por peso.
//
// `pack` recebe dois pesos por byte (nibble baixo = coluna par), `scales`
// recebe uma escala por linha de saída. A reconstrução é
//     W[i][j] ≈ scales[i] * code(pack, i, j),   code ∈ {0..15} → {-8..+7}
// — os 16 níveis do codebook são centrados, porque a dequantização de um
// nibble com offset 8 é o que preserva o sinal do peso e não só a magnitude.
void quantize_fbb4(const float* W, int out_dim, int in_dim,
                   std::vector<uint8_t>* pack, std::vector<float>* scales);

// y[out] = x[in] · W[out][in], com W vindo do formato acima.
//
// A reconstrução é feita DENTRO do laço, um nibble por vez: materializar a
// matriz em f32 antes de multiplicar traria de volta exatamente os 4 bytes por
// peso que o formato existe para não ter. O custo é o teste de paridade por
// coluna, que o compilador transforma em máscara.
void dense_matmul_fbb4(float* y, const float* x,
                       const std::vector<uint8_t>& pack,
                       const std::vector<float>& scales,
                       int in_dim, int out_dim);

// ── int8: O DEGRAU QUE SOBREVIVE À COMPOSIÇÃO ───────────────────────────
//
// POR QUE int8 DEPOIS DE MEDIR O 4 BITS
// -------------------------------------
// A FBB-4 deste arquivo preserva cos 0,9866 por matriz e é 8x menor que f32.
// Mesmo assim o modelo gera lixo com ela, e o motivo foi medido:
//
//   erro relativo por camada, FBB-4       0,015
//   erro acumulado no resíduo (36 camadas) 0,092   <- o argmax muda
//
// Simulação do resíduo, 36 camadas, ruído por camada:
//   0,001 -> 0,006     0,005 -> 0,031
//   0,015 -> 0,092     0,050 -> 0,313
//
// O limiar de sobrevivência fica abaixo de ~0,3% por camada. O int8 medido
// nesta mesma matriz dá cos 0,9987, que é erro ~0,1% — dentro do limiar.
// A ordem certa, portanto, é 8 bits primeiro (ganho 4x, seguro) e só depois
// tentar 4 bits com correção de grupo.
//
// ESTE FORMATO
// ------------
// Simétrico por linha: `W[i][j] ≈ escala[i] * q[i][j]`, `q ∈ [-127, 127]`.
// Uma escala por linha (int8) em vez de por bloco: bloqueia em 32 só ganha
// contra valores com cauda longa, e a medição por linha já fica em 0,9987.
void quantize_int8(const float* W, int out_dim, int in_dim,
                   std::vector<int8_t>* q, std::vector<float>* scales);

void dense_matmul_int8(float* y, const float* x,
                       const std::vector<int8_t>& q,
                       const std::vector<float>& scales,
                       int in_dim, int out_dim);

// ── A MESMA CONTA, SEM EXIGIR UM `vector` (2026-12-11) ───────────────────
//
// A assinatura acima força TODO chamador a ter a matriz transposta dentro de
// um `std::vector`. Para o cache de pesos int8 isso é proibitivo: o cache já
// guarda os bytes, e copiá-los para um vetor temporário a cada token move
// 4,03 GB por token — trocar um gargalo por outro.
//
// MEDIDO 2026-12-11: tentar assim derrubou o processo (`dumped core`) no
// Qwen3-4B, porque 4,03 GB de cache MAIS 4,03 GB de cópia não cabem ao lado
// dos 16 GB do modelo mapeado.
//
// Esta versão recebe o ponteiro e o passo. `passo_linha == in_dim` significa
// `[out][in]` contíguo (o mesmo layout que a versão acima assume). Um
// `passo_linha` NEGATIVO significa o layout `[in][out]` do payload cru do
// `.wnxf`: a linha de saída `o` é a COLUNA `o` de uma matriz `[k][out]`, e
// `passo_linha = -out_dim` diz isso sem ambiguidade.
//
// O sinal não é elegância: sem ele, um chamador que passasse o payload cru
// com um passo positivo leria `q[o*passo + j]` onde os bytes estão em
// `q[j*out + o]` — o índice sai do mapa e o processo trava. MEDIDO
// 2026-12-11, no `lm_head`: exatamente isso, e o motor parou no primeiro
// token sem escrever uma linha de erro.
void dense_matmul_int8_ptr(float* y, const float* x,
                           const int8_t* q, const float* scales,
                           int in_dim, int out_dim, long passo_linha);

// ── ÁUDIO: STFT E MEL (peça 3, §112) ────────────────────────────────────────
//
// O QUE ISSO SUBSTITUI, MEDIDO (§112.8): 49 símbolos de mel/stft dentro de
// `libmtmd.so.1`, incluindo `mtmd_audio_preprocessor_qwen3a::process` — a
// etapa que transforma PCM em 128 bandas mel para o Qwen3-ASR.
//
// A CONFIGURAÇÃO NÃO É ADIVINHADA (§112.10-§112.14). Ela está no fonte do
// llama.cpp vendorizado, e são sete números:
//
//     sample_rate 16000 · n_fft 400 · janela Hann 400 · hop 160
//     mel 128 · fmin 0 · fmax 8000 · Slaney com área normalizada · log10
//
// O GABARITO DO TESTE NÃO É TEÓRICO. Um sawtooth tem harmônicos em 1/n e um
// harmonic_stack tem frequências conhecidas por construção — um STFT com
// janela, hop ou normalização errada perde a razão 1/n. É o único uso
// legítimo do `audio.hpp` do `winnex-math` que o §81.5 apontou: ele não é o
// motor, é o gabarito.

// Janela de Hann periódica (denominador N, não N−1). É a forma que o
// WhisperFeatureExtractor usa; a simétrica (N−1) só difere nos dois extremos,
// e essa diferença aparece no primeiro e no último quadro.
std::vector<float> janela_hann(int n);

// STFT de um sinal real com janela e hop.
//
// `amostras` é PCM mono em f32. Devolve `n_quadros × (n_fft/2 + 1)` valores de
// MAGNITUDE (não potência) — é a convenção do WhisperFeatureExtractor, e a
// diferença entre magnitude e potência sobrevive ao log como um fator 2, que
// muda o mel e não falha visivelmente.
//
// O padding é `n_fft/2` em cada ponta, por REFLEXÃO (center = true). Reflexão,
// não zero: zero-padding cria um degrau que vira energia em todas as bandas,
// e o primeiro e o último quadro ficam com um espectro que o áudio não tem.
//
// `quadros` recebe o número de quadros escritos. Uma alocação só — o chamador
// não monta vetor por quadro (a primeira versão do mel do llama.cpp fazia, e
// o comentário de lá registra o custo).
std::vector<float> stft_magnitude(const float* amostras, int n_amostras,
                                  int n_fft, int hop, int* quadros);

// Banco de filtros mel triangular.
//
// Escala SLANEY, não HTK — medido em §112.13: o `qwen3a` chama
// `fill_mel_filterbank_matrix` sem os cinco últimos parâmetros, e os defaults
// são `slaney_area_norm = true`, `use_htk = false`.
//
// Devolve `n_mel × n_bins` em ordem linha-maior (linha = filtro mel), com a
// área de cada triângulo normalizada por `2 / (f_right − f_left)`.
std::vector<float> mel_filterbank(int n_mel, int n_fft, int sample_rate,
                                  float fmin, float fmax);

// Aplica o banco ao espectro e leva a log10.
//
// A normalização NÃO é por quadro: é `log10(max(x, 1e-10))` e depois o
// deslocamento global descrito no §112.10 (o llama.cpp usa
// `(x - max)/4 + ...` sobre o áudio inteiro). Deixar o deslocamento para o
// chamador é deliberado — ele precisa do máximo de TODOS os quadros, e um
// `mel_log` por quadro daria um resultado que "funciona" e corta o sinal.
std::vector<float> mel_log(const std::vector<float>& stft_mag, int quadros,
                           const std::vector<float>& banco, int n_mel, int n_bins);

// ── CONVOLUÇÃO 2D (peça 3, §113) ────────────────────────────────────────────
//
// O encoder de áudio do Qwen3-ASR começa com três conv 3×3 — medido no mmproj:
// `a.conv2d.1.weight [480,1,3,3]`, `.2` e `.3` `[480,480,3,3]`, e
// `a.conv_out.weight [896,7680]` (480×16 achatado).
//
// É a peça que a árvore não tinha em lugar nenhum, e a que impede a peça 3 de
// ser só reuso do forward.
//
// Layout de ENTRADA e SAÍDA: canais primeiro, `[C, H, W]` e `[C_out, H_out,
// W_out]` — a convenção do PyTorch, que é a do checkpoint. Layout de PESO:
// `[C_out, C_in, kH, kW]`. Trocar qualquer uma das duas não falha: dá uma
// convolução com os pesos ou as posições embaralhadas, e o sintoma é um modelo
// que carrega e responde mal.
std::vector<float> conv2d(const float* entrada, int C_in, int H, int W,
                          const std::vector<float>& peso, int C_out,
                          int kH, int kW, int stride, int pad,
                          const std::vector<float>* bias = nullptr);

//: CONVOLUÇÃO COM PASSO E PADDING POR EIXO.
//:
//: O `conv2d` acima tem UM `stride` e UM `pad` para os dois eixos, porque foi
//: escrito para o encoder de áudio, que usa 2/1 e 1/1 simétricos. O ONNX não
//: tem essa restrição: o `Conv` carrega `strides = [s_h, s_w]` e
//: `pads = [top, left, bottom, right]`, e um grafo pode perfeitamente pedir
//: 2×1 com padding diferente em cada lado.
//:
//: MEDIDO 2026-12-01: o `onnx.cpp` chama esta função (linhas 1222 e 1250) e ela
//: não existia em lugar nenhum da árvore — o arquivo nunca compilou, e o
//: `ocr_nativo.cpp`, que depende dele, também não.
//:
//: O `conv2d` acima NÃO é reimplementado aqui: esta é a forma geral, e a
//: simétrica continua sendo a porta que o áudio usa.
//:
//: LAYOUT: entrada `[C_in, H, W]`, peso `[C_out, C_in, kH, kW]`, saída
//: `[C_out, H_out, W_out]` — a convenção do PyTorch. Trocar qualquer uma não
//: falha: dá uma convolução embaralhada, e o sintoma é um modelo que carrega e
//: responde mal.
std::vector<float> conv2d_eixos(const float* entrada, int C_in, int H, int W,
                                const std::vector<float>& peso, int C_out,
                                int kH, int kW, int stride_h, int stride_w,
                                int pad_h, int pad_w,
                                const std::vector<float>* bias = nullptr);

// ── AS TRÊS QUE O ViT DE ÁUDIO PEDE E O TEXTO NÃO TINHA (peça 3, §113.13) ───
//
// Cada uma corrige uma diferença que falha em silêncio: o modelo carrega,
// responde, e responde pior. Nenhuma delas dá erro.

// LAYERNORM (média E variância), não RMSNorm.
//
// O transformer de texto do Qwen3 usa `rms_norm`: normaliza pela raiz da média
// dos quadrados, sem subtrair a média. O ViT de áudio usa `ln1`/`ln2`, que é
// LayerNorm de verdade — com média, variância e DOIS vetores aprendidos.
//
// `y = (x - mean) / sqrt(var + eps) * gama + beta`
//
// A variância é a POPULACIONAL (divide por d), que é a que o PyTorch usa.
// Dividir por (d-1) para d=896 muda o resultado em 0,06% — invisível no
// teste e presente no produto.
void layer_norm(float* y, const float* x, const float* gama, const float* beta,
                int n, int d, float eps);

// GELU na forma ERF (a "exact"), não a tanh nem a sigmoide.
//
// `gelu(x) = 0.5·x·(1 + erf(x/√2))`
//
// O ViT usa GELU-ERF; o texto usa SiLU. As três formas de GELU concordam a 1e-3
// e discordam quanto basta para uma camada não ser a outra.
void gelu_erf_inplace(float* x, int n);

// SOFTMAX por linha, com subtração do máximo.
//
// Existe isolada porque a atenção do `forward.cpp` faz o softmax dentro do laço
// causal e não é reutilizável — ela assume máscara causal, cache de K/V e um
// layout de cabeça do texto. A atenção do ViT de áudio NÃO tem máscara e não
// tem cache: é atenção total sobre a sequência de parches.
void softmax_linhas(float* x, int linhas, int n);

} // namespace winnex_nano

#endif // WINNEX_NANO_TENSOR_OPS_HPP
