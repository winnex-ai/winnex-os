// Includes que este cabeçalho USA, não os que ele herda por acaso.
//
// Usa std::vector, std::string e std::pair. O `<vector>` foi adicionado na
// 0.1.35 e o `<utility>` (que define std::pair) ficou de fora: compilava no
// Linux porque a libstdc++ puxa `<utility>` por transitividade via `<vector>`,
// e a libc++ do macOS não garante isso. O sintoma foi o build do macos-14
// falhar enquanto Linux e Windows passavam — a assinatura de um include
// herdado que nunca foi declarado.
#include <string>
#include <utility>
#include <vector>
// forward_gpu.hpp — OpenCL dense projections for the native forward pass.
//
// Moves the DENSE MATRIX WORK of the transformer layers to the GPU while the
// control flow (RMSNorm, RoPE, causal mask, softmax, residuals, KV cache)
// stays on the CPU. The projections are ~95% of the FLOPs and are
// embarrassingly parallel; the attention path is the part whose numerical
// correctness was verified most carefully and is deliberately left untouched
// so that perplexity parity survives the move.
//
// Runtime-loaded OpenCL (dlopen / LoadLibrary) — no CUDA, no link-time
// dependency, portable across Linux/macOS/Windows. Same pattern as
// winnex-xfactor-c's attention_forward.cpp.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_NANO_FORWARD_GPU_HPP
#define WINNEX_NANO_FORWARD_GPU_HPP

#include <string>

namespace winnex_nano {

/**
 * ForwardGpu — the four attention projections of one layer, on the device.
 *
 *   Q = hn · Wqᵀ + bq        [seq, heads*head_dim]
 *   K = hn · Wkᵀ + bk        [seq, kv_heads*head_dim]
 *   V = hn · Wvᵀ + bv        [seq, kv_heads*head_dim]
 *   O = attn · Woᵀ           [seq, hidden]
 *
 * Each call uploads its weight matrix. Weights are constant per layer, so a
 * caller that runs the same layer repeatedly can keep them resident — see
 * `upload_weights` / `matmul_cached`. The simple `matmul` path re-uploads,
 * which is correct but pays the transfer per call.
 */
class ForwardGpu {
public:
    explicit ForwardGpu(const std::string& opencl_lib = "");
    ~ForwardGpu();
    ForwardGpu(const ForwardGpu&) = delete;
    ForwardGpu& operator=(const ForwardGpu&) = delete;

    /** True when a device was found and the kernel compiled. */
    bool ready() const;
    /** Device name reported by the driver. */
    std::string device_name() const;

    /** Human-readable reason for ready() == false (loader tried, build log). */
    static std::string reason();

    /**
     * C[seq, out_dim] = A[seq, in_dim] · W[out_dim, in_dim]ᵀ + bias[out_dim]
     * W is row-major [out, in] — the safetensors layout. `bias` may be null.
     *
     * `tag` names the weight for the device cache. Weights are immutable, so a
     * stable name (e.g. "model.layers.3.mlp.gate_proj.weight") lets the device
     * keep them across forwards even when the host copy is reloaded per layer
     * and its address is reused — which is exactly what streaming does.
     */
    void matmul(const float* A, int seq,
                const float* W, int out_dim, int in_dim,
                const float* bias, float* C,
                const char* tag = nullptr);

    /**
     * Device-only projection. `tag` must already be resident (uploaded by a
     * previous tagged matmul); the host pointer is never read. This is the
     * path used once ForwardEngine has moved every weight to the device — the
     * host no longer holds a copy of any projection matrix.
     */
    void matmul_device(const char* tag, const float* A, int seq,
                       int out_dim, int in_dim, const float* bias, float* C);

    // ── PROJECAO INT8: O PESO QUANTIZADO FICA QUANTIZADO NA PLACA ─────────
    //
    // MEDIDO 2026-12-10: o `.wnxf` tem 4,03 GB em int8 e o safetensors 8,04 GB
    // em bf16, e o decode custa o mesmo nos dois (4,40 contra 4,42 s/token).
    // O motivo nao era o kernel: os pesos int8 eram DESQUANTIZADOS NO HOST e
    // subiam como f32/bf16, entao o trafego na VRAM era identico.
    //
    // Esta chamada e' o que muda isso. `q8` e' `out_dim*in_dim` bytes e
    // `escala` uma por linha; os dois sobem uma vez e ficam residentes sob
    // `tag` mais o sufixo `#q8`, que nao colide com o buffer f32/bf16 da
    // mesma projeção.
    //
    // Devolve `false` quando o kernel int8 nao existe nesta placa ou quando
    // `seq != 1` (o kernel e' GEMV, de decode) — o chamador cai no caminho
    // que ja' tinha. Nao lanca: uma otimizacao ausente nao pode derrubar o
    // servico.
    // `linha_continua` diz o layout de `q8`: `true` = `[out][in]` (o que o
    // `dense_matmul_int8` do host quer), `false` = `[in][out]` (o payload cru
    // do `.wnxf`). O padrao e' o historico.
    //
    // O segundo layout existe porque TRANSPOR NO HOST CUSTA MAIS QUE O FORMATO
    // ECONOMIZA: medido no WebWorld-14B, 2.608 ms por camada — 104 s para subir
    // o modelo. O kernel `gemv_bias_int8_t` le o payload como ele veio.
    bool matmul_device_int8(const char* tag, const float* A,
                            int out_dim, int in_dim, const float* bias,
                            float* C, const int8_t* q8, const float* escala,
                            bool linha_continua = true);

    /**
     * Tell the device how many bytes of f32 weights the engine intends to
     * upload IN TOTAL. The bf16-vs-f32 decision is made once from this number;
     * deciding per matrix mixes formats on the device and corrupts every
     * launch after the first switch.
     */
    void declare_weight_bytes(size_t total_f32_bytes);

    /** True when `tag` is resident on the device. */
    bool has_weight(const char* tag) const;

    // Device-side timing. Requires CL_QUEUE_PROFILING_ENABLE on the queue (set
    // unconditionally above) and the clGetEventProfilingInfo entry point.
    void profiling_enable(bool on);
    double profiling_kernel_ms() const;
    double profiling_wall_ms() const;
    double profiling_attn_ms() const;
    int    profiling_attn_calls() const;
    int    profiling_kernels() const;
    double profiling_elems() const;
    std::vector<std::pair<std::string, std::pair<int, double>>> profiling_by_tag() const;

    /**
     * Self-attention causal completa no device.
     *
     *   O[t,h,:] = Σ_{u≤cache_pos+t} softmax(u; Q[t,h]·K[u,kvh]) · V[u,kvh,:]
     *
     * Q [seq, nh, hd], K/V [ctx, nkv, hd], O [seq, nh, hd]. Faz o softmax
     * exato — não top-k — porque é a função com que os pesos foram treinados.
     */
    void attention(const float* Q, const float* K, const float* V, float* O,
                   int seq, int ctx, int nh, int nkv, int hd, int cache_pos);

    /** True quando o kernel de atenção compilou. */
    bool has_attention() const;

    /**
     * KV cache persistente no device.
     *
     * prepare_kv() aloca um par de buffers por camada, dimensionado para
     * `ctx_max` posições, e é chamado a cada prefill/reset (os buffers são
     * reaproveitados). Devolve false quando a alocação falha; nesse caso o
     * chamador continua usando attention(), que reenvia o cache por chamada —
     * mais lento, mas correto. Nunca deixa estado parcial.
     *
     * Attention_resident() escreve SÓ as posições novas a partir de
     * `cache_pos` e faz o kernel ler K/V do device. É a diferença entre mover
     * seq*nkv*hd*4 bytes e mover nkv*hd*4 bytes por camada por token.
     */
    bool prepare_kv(int ctx_max, int nkv, int hd, int n_layers);
    void release_kv();
    bool has_kv(int layer) const;

    /**
     * Quantas posições o cache residente comporta (0 quando não há cache).
     *
     * Existe porque `attention_resident` lança `out_of_range` quando o contexto
     * passa da capacidade reservada, e o decode cresce um token por passo. Sem
     * consultar isto, o chamador só descobre que precisa crescer quando a
     * exceção já estourou no meio da geração — foi assim que o kernel do Kaggle
     * morreu em "context 512 exceeds reserved 306".
     */
    int kv_capacity() const;

    /**
     * Diz ao cálculo do KV que `bytes` da placa estão prometidos a outra coisa
     * e não podem entrar na conta do cache.
     *
     * ── POR QUE ISTO EXISTE: O KV FAMINTAVA O `lm_head` POR 30 MB ──────────
     *
     * MEDIDO 2026-11-30, com os números desta instalação:
     *
     *   total da placa                15,48 GB
     *   - reserva da unit (2700 MB)    2,70
     *   - pesos bf16                   6,77
     *   = livre                        6,01 GB
     *   x 7/8 (o que `kv_capacity` destina ao cache)  5,26 GB  = 17.832 posições
     *   = sobra                        0,75 GB
     *   e o `lm_head` precisa          0,78 GB
     *
     * **Faltavam 30 MB.** O `clCreateBuffer` do `lm_head` devolvia -4, o
     * `catch` marcava `lm_head_on_cpu_ = true`, e a tabela de 151.936 × 2560
     * — que é 77% do custo de um token de decode — passava o resto da vida do
     * processo na CPU, a 605 ms por token em vez de 2,5 ms.
     *
     * O KV reservava 17.832 posições de contexto que o produto nunca usa (o
     * demo trabalha na casa dos milhares, e 4096 já dá 1,21 GB) enquanto a
     * matriz mais quente do motor ficava sem 30 MB.
     *
     * A reserva tem de ser declarada ANTES de o KV ser dimensionado: quando o
     * `lm_head` é pedido, o KV já tomou o espaço e não há como voltar atrás —
     * `release_kv()` com comandos na fila destrói o heap do driver (§ doc do
     * `prepare_kv`).
     */
    void reservar_para_lm_head(size_t bytes);

    /** Quantos bytes foram reservados por `reservar_para_lm_head`. */
    size_t reserva_lm_head_bytes() const;

    bool attention_resident(int layer, const float* Q,
                            const float* K, const float* V, float* O,
                            int seq, int nh, int nkv, int hd, int cache_pos);

    /** Device memory total and free, in bytes (0 when the driver will not say). */
    /**
     * Bytes que ESTE processo alocou no dispositivo.
     *
     * Contabilizado em cada `clCreateBuffer` e descontado em cada release —
     * não perguntado ao driver. `CL_DEVICE_GLOBAL_MEM_FREE_MEMORY` é extensão
     * da AMD e a NVIDIA responde 0, então perguntar daria "desconhecido" na
     * placa que o produto usa.
     *
     * É a VRAM DESTE PROCESSO, não a da placa: outro programa ocupando memória
     * não entra aqui. É a distinção que o painel precisa — "quanto o sg-core
     * usa" é a pergunta de quem opera o sg-core.
     */
    size_t device_bytes_in_use() const;

    size_t device_memory_total() const;
    size_t device_memory_free() const;

    /**
     * How many KV positions the FREE device memory can hold, today.
     *
     * WHY THIS IS A METHOD AND NOT A CONSTANT: measured twice on 2026-11-21
     * with different answers. With the weights in f32 (13.54 GB resident) the
     * card had 0.5 GB free and 2,048 positions was the ceiling. With the same
     * model in bf16 (6.77 GB) the card has 7.2 GB free and the same constant
     * would refuse documents it can now hold.
     *
     * A fixed number is a correct answer to one of those measurements and a
     * wrong one for the other. This asks the device instead.
     *
     * The arithmetic is the KV cost per position — `2 × layers × kv_heads ×
     * head_dim × 4` bytes, read from the config — against 7/8 of what is free
     * (the remaining 1/8 is for activations and allocator fragmentation).
     *
     * Returns 0 when the device will not report a number; the caller then
     * falls back to its own measured floor rather than guessing.
     */
    int kv_positions_that_fit(int layers, int kv_heads, int head_dim) const;

    /**
     * Decide, before a single byte moves, whether the whole model fits.
     * Any byte the device will hand out (95% of what it reports free) is
     * available; a model that does not fit must NOT be uploaded, because a
     * half-uploaded model cannot be run and the driver may not fail cleanly.
     */
    bool weights_fit(size_t total_f32_bytes) const;

    /**
     * True when the weights MUST be uploaded as bf16: the f32 form exceeds the
     * 85% fit budget but the bf16 form fits inside it.
     *
     * This exists so weights_fit() and should_use_bf16() cannot disagree. They
     * use different budgets (85% and 90%), and with a model whose f32 form sits
     * between them the pair would answer "only bf16 fits" and "use f32" at the
     * same time — and the upload would fail.
     */
    bool should_force_bf16(size_t total_f32_bytes) const;

    /** Drop every weight from the device and return to the streaming path. */
    void release_weights();

    /**
     * Drop the weights of ONE LAYER from the device.
     *
     * THIS IS WHAT MAKES "stream" MEAN WHAT THE README SAYS IT MEANS.
     *
     * The nano documents three weight modes (`README` — "Python API"): the
     * whole model on the device, ONE LAYER AT A TIME on the device, or nothing
     * on the device. The sg-core only implemented the first and the third:
     * `enable_gpu()` sets `device_weights_` for the whole-model path, and the
     * branch that names "stream" never touches the device at all — so a model
     * that does not fit in VRAM fell back to the CPU, at 11 s per token.
     *
     * Uploading per layer is already possible — `run_layer()` asks for
     * `L<layer>.q_proj` and friends by tag — but `weight_buffer()` NEVER
     * evicts a tagged buffer, so "one layer at a time" accumulated all 36 and
     * ended at the same 13,54 GB as the whole-model path. With this call the
     * engine can drop layer N-1 before loading layer N and hold a single layer
     * (403,7 MB in f32, 201,9 MB in bf16) instead of the model.
     */
    void release_layer(int layer);

    /** Byte size of the weights currently resident on the device. */
    size_t device_weight_bytes() const;
    /** True when the device copy is bf16 (weights did not fit f32). */
    bool weights_are_bf16() const;

    /**
     * The device compiled the int8 GEMV? Answers "can the byte stay a byte on
     * this card", which is what decides between 1 and 2 bytes per weight when
     * sizing a layer for `stream` mode. False on a device whose driver refused
     * the kernel — the caller then sizes for bf16.
     */
    bool has_int8_kernel() const;

private:
    struct Impl;

    // ── O GEMV INT8 COM O PESO JA' RESIDENTE (2026-12-10) ───────────────
    //
    // `matmul_device_int8` faz duas coisas que aqui ja' estao feitas: sobe o
    // byte (aqui ele veio no warmup) e calcula as dimensoes. Esta separacao
    // existe porque `matmul_device` — o caminho que o `run_layer` usa — nao
    // recebe ponteiro de host e nao pode re-subir o peso por token.
    //
    // `bw` e `bes` sao os cl_mem INT8 e da escala, residentes sob a tag.
    //
    // `void*` e nao `cl_mem` porque este cabecalho NAO inclui `<CL/cl.h>`: o
    // motor carrega o OpenCL por `dlopen`, e um tipo do OpenCL aqui obrigaria
    // todo consumidor a ter os headers. O `static_cast` esta' no .cpp, que e'
    // o unico lugar onde o tipo existe de verdade.
    void lanca_gemv_int8_tag(void* bw, void* bes, const float* A, int out_dim,
                             int in_dim, const float* bias, float* C,
                             size_t a_bytes, size_t c_bytes);

    // ── O GEMM INT8, PARA O PREFILL (2026-12-11) ────────────────────────
    //
    // O par de `lanca_gemv_int8_tag` para `seq > 1`. Existe porque o peso
    // int8 fica em `tagged_q8` e o despacho de `matmul_device` so' olhava
    // ali quando `seq == 1` — entao o prefill, que vem ANTES de todo token,
    // procurava a tag em `tagged`, nao achava e recusava a requisicao
    // inteira com "weight not resident". Medido e reproduzido.
    //
    // Mesma convencao de `void*` do irmao acima, e pelo mesmo motivo.
    void lanca_gemm_int8_tag(void* bw, void* bes, const float* A, int seq,
                             int out_dim, int in_dim, const float* bias,
                             float* C, size_t a_bytes, size_t c_bytes);
    Impl* impl_;
};

} // namespace winnex_nano

#endif // WINNEX_NANO_FORWARD_GPU_HPP
