/**
 * forward.hpp — native forward pass for transformer LLMs (dense f32 + OpenCL).
 *
 * Processes hidden states through the model layers, driven by a config that
 * is READ from the model's config.json (arch-detected):
 *
 *   per layer i:
 *     h = RMSNorm(h, input_layernorm)                (rms_norm)
 *     q = DENSE(h, q_proj); k = DENSE(h, k_proj); v = DENSE(h, v_proj)
 *     q,k = RoPE(q,k, position)
 *     attn = GQA_attention(q, k, v)                  (softmax causal EXATA)
 *     h = h + DENSE(attn, o_proj)
 *     h = h + MLP(RMSNorm(h), gate/up/down)          (SiLU gating)
 *   logits = DENSE(RMSNorm(h), lm_head)              (tied to embed_tokens if tied)
 *
 * ── O QUE ESTA CLASSE FAZ, E O QUE ELA NÃO FAZ ─────────────────────────────
 *
 * A versão anterior deste cabeçalho descrevia um motor que o código não é.
 * Corrigido aqui, porque a documentação de topo é o que um usuário lê primeiro:
 *
 *   ATENÇÃO. É softmax causal EXATA — a função que os pesos pré-treinados
 *   codificam. NÃO é top-k "Madhava-style" por padrão. Existe um caminho
 *   seletivo opcional (MADHAVA_TOPK_ATTN=1) com garantia de massa descartada
 *   controlada, mas ele: (a) está DESLIGADO por padrão; (b) só existe no ramo
 *   CPU da atenção — com a atenção na GPU ele não tem efeito; (c) medido, não
 *   acelera, porque todos os scores são computados de qualquer forma. Trocar a
 *   atenção por top-k sem renormalizar já foi tentado neste código e o custo
 *   está registrado em run_layer: perplexidade 2.0e7 contra 37.4 e correlação
 *   ≈ 0 com a referência.
 *
 *   ENTRADA. O caminho de geração (prefill/step) recebe **token ids do
 *   tokenizer do checkpoint** e lê as linhas do embed_tokens por mmap. O
 *   X-factor embedding NÃO participa desse caminho. Ele existe em
 *   compute_xfactor() e era a entrada de generate(), que é legado.
 *
 *   ARQUITETURAS. Densa apenas: qwen2, qwen3, llama, mistral. MoE
 *   (qwen2_moe/qwen3_moe/mixtral), DeepSeek (MLA) e Gemma (GeGLU +
 *   softcapping) são RECUSADAS em load_config — ver o gate lá.
 *
 * BSL 1.1 | pay@winnex.ai | (c) Winnex Brasil Soluções Empresariais LTDA-ME
 */
#ifndef WINNEX_NANO_FORWARD_HPP
#define WINNEX_NANO_FORWARD_HPP

#include <cstdint>
#include <memory>
#include <string>
#include <utility>   // std::pair — usado em profiling_by_tag(); não herdar de <vector>
#include <vector>

#include "winnex_nano/safetensors.hpp"

namespace winnex_nano {

// Model config (read from config.json — arch-detected).
struct ModelConfig {
    std::string arch = "qwen2";      // qwen2, qwen3, etc.
    int vocab_size = 0;
    int hidden_size = 0;
    int intermediate_size = 0;
    int num_hidden_layers = 0;
    int num_attention_heads = 0;
    int num_key_value_heads = 0;
    int head_dim = 0;
    int max_position_embeddings = 0;  // required — no default, see load_config
    float rope_theta = 0.0f;          // required — 0 means "absent in config"
    float rms_norm_eps = -1.0f;       // required — negative means "absent"
    bool tie_word_embeddings = true;
    int group_size = 128;            // GPTQ (legacy; the dense path ignores it)
    bool gptq = false;               // true when .qweight/.qzeros present
    // True when config.json declares a sliding_window. This engine has no
    // windowed attention, so load_config refuses it rather than attending to
    // history the model was trained to ignore.
    bool has_sliding_window = false;  // sliding_window present in config
    int sliding_window = 0;           // its value; inert when >= max_position

    // ── MARCAS DE RACIOCÍNIO, DECLARADAS PELO MODELO ─────────────────────
    //
    // Alguns modelos emitem o raciocínio antes da resposta, entre marcas. O
    // caso medido nesta árvore (§168.6): o Qwen/WebWorld-8B gasta **70% dos
    // tokens gerados** em raciocínio (169 de 220 numa amostra).
    //
    // O motor não pode saber a marca: ela é ARQUITETURA, e o §134.5 já provou
    // que número de arquitetura não entra no código. Cada modelo declara a sua
    // no `chat_template` do `tokenizer_config.json`:
    //
    //     qwen3-4b          sem a marca          -> não há o que filtrar
    //     qwen-webworld-8b  <think> ... </think> -> filtra
    //
    // Vazio = passagem direta. É o caso do 4B, e é o certo: um filtro sem
    // marca não deve tocar no texto.
    std::string marca_razao_abre;    // ex.: "<think>"
    std::string marca_razao_fecha;   // ex.: "</think>"

    // ── rope_scaling ──────────────────────────────────────────────────────
    // AUSENTE ATÉ AQUI, E ISSO ERA UM DEFEITO SILENCIOSO. O motor lia só
    // `rope_theta` e ignorava `rope_scaling`. Para Qwen2.5 (sem scaling) isso
    // não custa nada. Para Llama-3.2 — que declara
    //
    //   "rope_scaling": {"rope_type":"llama3","factor":32.0,
    //                    "low_freq_factor":1.0,"high_freq_factor":4.0,
    //                    "original_max_position_embeddings":8192}
    //
    // — as invariantes de frequência BAIXA (wavelen > 8192, 15 das 32
    // dimensões) são divididas por 32, e as de frequência alta ficam intactas.
    // Ignorar o scaling fazia o motor rodar um modelo DIFERENTE, com erro de
    // fase que cresce com a posição: 0,13 rad em pos=128, 1,0 rad em 1024,
    // 8,1 rad em 8192. Medido contra o transformers no Llama-3.2-1B: cos dos
    // logits cai para 0,9979 em 1024 tokens, contra 0,99985 no Qwen sem scaling.
    //
    // rope_type vazio = sem scaling (o caso Qwen). Um rope_type PRESENTE e não
    // suportado é recusado em load_config, pelo mesmo contrato do gate de
    // arquitetura: recusar em vez de rodar errado.
    std::string rope_type;                 // "" | "llama3"
    float rope_factor = 1.0f;
    float rope_low_freq_factor = 1.0f;
    float rope_high_freq_factor = 4.0f;
    int rope_original_max_pos = 0;         // 0 -> usa max_position_embeddings
};

// Loads a ModelConfig from a config.json (minimal parser).
ModelConfig load_config(const std::string& config_path);

/**
 * ForwardEngine — runs the native forward pass.
 *
 * Owns the dequantized weight tensors it needs (lazily loaded from the
 * Safetensors). The input is a sequence of hidden states (from the X-factor
 * embedding); the output is logits over the vocab for the last position.
 *
 * For autoregressive generation the engine keeps a persistent KV cache
 * between calls (reset with reset_cache / cleared implicitly when generating
 * from a fresh prompt). The generation loop:
 *   1. prompt text → X-factor → hidden (the first "token")
 *   2. forward(hidden, 1) → logits → token_id (argmax)
 *   3. next hidden = embed_tokens[token_id]  (tied lm_head path)
 *   4. forward_next(hidden) → logits → next token_id  (uses the cache)
 *   5. repeat until EOS / max_new_tokens.
 */
class ForwardEngine {
public:
    // ── O MOTOR CONSOME UMA INTERFACE DE PESOS, NÃO UM FORMATO (§114.11) ────
    //
    // Era `const Safetensors&`, e isso amarrava o motor ao FORMATO DE ARQUIVO
    // quando a dependência real é menor: dos 36 usos de `st_` em forward.cpp,
    // são quatro métodos (`has`, `get` p/ shape, `to_float`, `read_rows`) e
    // nenhum campo específico de safetensors.
    //
    // Com `const Pesos&` o mesmo motor roda o checkpoint HF do :30001 e o GGUF
    // do Qwen3-ASR — que é o que a peça 3 precisa.
    //
    // O construtor antigo continua: um `Safetensors` É um `Pesos` desde
    // §114.11, e manter a sobrecarga evita tocar nos chamadores que já
    // existem (o servidor, os testes, o binding Python).
    ForwardEngine(const ModelConfig& cfg, const Pesos& st);
    // `Safetensors` herda de `Pesos`, então esta sobrecarga só existe para
    // preservar a resolução que os chamadores antigos esperam.
    ForwardEngine(const ModelConfig& cfg, const Safetensors& st)
        : ForwardEngine(cfg, static_cast<const Pesos&>(st)) {}
    ~ForwardEngine();

    // Runs the forward pass on a batch of hidden states [seq, hidden_size]
    // with a FRESH (local) KV cache. Returns logits [vocab_size] for the LAST
    // position (or [seq, vocab_size] if all_positions). This does not touch
    // the persistent cache — use it for single-shot prefill.
    std::vector<float> forward(const std::vector<float>& hidden, int seq_len,
                               bool all_positions = false);

    // ── EMBEDDING DE SEQUÊNCIA: O `hnorm` QUE O `forward` DESCARTA ────────
    //
    // MEDIDO 2026-11-27: `forward(..., all_positions=true)` devolve LOGITS por
    // posição (seq × 151.936), não hidden states. O hidden state existe — é o
    // `hnorm` de `forward.cpp`, que sai depois das camadas e do RMSNorm final
    // e é usado só para projetar os logits.
    //
    // Para um embedding de FRASE é exatamente o `hnorm` que se quer, e
    // projetá-lo pelo `lm_head` e jogá-lo fora é trabalho perdido: 1,06 GB de
    // logits para uma sequência de 400 tokens, contra 1,6 MB do hidden.
    //
    // O pooling é o do modelo de embedding:
    //
    //   Last  — último token NÃO-padding. É o que o Qwen3-Embedding usa, e é
    //           o que o `llama-server --pooling last` faz hoje (cosseno
    //           0,99987 contra o `sentence_transformers`, medido no §11).
    //   Mean  — média sobre as posições. O §11 mediu: derruba o cosseno a
    //           0,8160 neste modelo. Existe para comparar, não para usar.
    //
    // A saída é L2-normalizada, porque é o contrato que o `embed_vetores.py`
    // e o `Store` esperam: o bound de Cauchy-Schwarz do Madhava assume norma 1.
    enum class Pooling { Last, Mean };
    std::vector<float> forward_hidden(const std::vector<int>& ids,
                                      Pooling pooling = Pooling::Last);

    // ── O LOTE DO ENCODER: PROJETADO, NAO IMPLEMENTADO (2026-12-10) ───────
    //
    // `forward_hidden` custa ~48 ms FIXOS por texto antes do primeiro token:
    // sao 28 lancamentos de kernel, e o lancamento domina quando a sequencia
    // e' curta. Enviar 32 textos numa chamada HTTP nao ajuda hoje porque a
    // rota `/v1/embeddings` itera um a um — o custo fixo e' pago 32 vezes.
    //
    // O lote exige MASCARA DE SEGMENTO na atencao: os textos concatenados
    // precisam que cada token so' veja a propria faixa. Ha' TRES caminhos de
    // atencao (device residente, device por reenvio, CPU) e os tres precisam
    // da mascara — por isso isto nao entra como mudanca de um arquivo so'.
    //
    // O CONTRATO, escrito antes do codigo: o vetor de um texto em lote tem de
    // ser BYTE-IDENTICO ao vetor do mesmo texto sozinho. Nao "proximo":
    // identico. Se a mascara tiver um furo, o resultado nao e' um erro — e' um
    // vetor plausivel, normalizado, que devolve vizinhos errados em silencio.
    //
    // Medido que motiva: 868 ms/trecho na T4 (20 min para 1.333 chunks, 0,22%
    // do dump). Ver `bench_encoder` para a decomposicao por kernel.

    // ── Token-id interface ─────────────────────────────────────────────────
    //
    // A caller holding token ids (a tokenizer, an HTTP request, a benchmark)
    // should never have to reach into the safetensors file to build hidden
    // states. These three calls are the whole contract:

    //   reset_cache()                    start a conversation
    //   prefill(token_ids) -> logits     process the prompt, fill the KV cache
    //   step(next_id)      -> logits     one token, using the cache
    //
    // embed_ids reads ONLY the rows it needs, through the offset table, so a
    // 152k-row table costs H floats per token instead of 2.18 GB.

    // Embedding row for each id: [n_ids, hidden_size], row-major.
    std::vector<float> embed_ids(const std::vector<int>& ids) const;

    // Prefill: embeds the ids, runs them through every layer with the
    // persistent KV cache, and returns logits [vocab_size] for the LAST id.
    // The cache is reset first, so this is the start of a sequence.
    //
    // `posicoes_totais` (0 = "não sei") é o tamanho FINAL que a sequência vai
    // atingir — prompt mais a resposta que o chamador já sabe que vai pedir.
    //
    // ── POR QUE O TAMANHO FINAL É PARÂMETRO, E NÃO UM CHUTE ───────────────
    //
    // MEDIDO 2026-11-24: o espelho do KV no host crescia dobrando
    // (`forward_next`), e cada dobrada copia o cache inteiro enquanto o
    // antigo e o novo estão vivos. O pico medido de um pedido que chegou a
    // 40.904 posições foi 16,85 GiB — 1,5× o destino de 11,23 GiB — sobre um
    // processo que já tinha 7,76 GiB do checkpoint. O kernel matou o serviço:
    //
    //   Killed process (sg-core) anon-rss:20.460.356 kB
    //
    // O destino era CONHECIDO antes do prefill começar: `serve.cpp` calcula
    // `espaco_no_contexto = limite_contexto - prompt` e passa isso como teto
    // de geração. Reservar o destino UMA vez troca N dobradas (e o pico de
    // 1,5×) por uma alocação, e o pico passa a ser o destino — sem mudar um
    // bit do resultado.
    std::vector<float> prefill(const std::vector<int>& ids, int posicoes_totais = 0);

    // ── PREFILL POR EMBEDDINGS: A PEÇA QUE A PEÇA 3 PRECISAVA (§115.14) ────
    //
    // MEDIDO: `prefill()` aceita IDs e preenche o KV cache PERSISTENTE;
    // `forward(hidden)` aceita embeddings mas usa KV LOCAL ("use it for
    // single-shot prefill"). Não havia como preencher o cache persistente a
    // partir de embeddings — e é exatamente isso que o ASR precisa, porque o
    // encoder de áudio devolve vetores de 1024, não tokens.
    //
    // A IMPLEMENTAÇÃO É O PRÓPRIO `prefill`. No corpo dele, `embed_ids(ids)` é
    // a única linha que depende de IDs; todas as outras trabalham sobre `h`.
    // `prefill(ids)` agora chama `prefill_hidden(embed_ids(ids), ...)`, e as
    // duas rotas compartilham o mesmo código — não há uma segunda cópia do
    // prefill para envelhecer em paralelo.
    //
    // `h0` é [n, hidden_size] em linha-maior. O contrato do KV cache, da
    // atenção e da posição é idêntico ao de `prefill(ids)`: o que muda é só
    // a origem dos vetores.
    std::vector<float> prefill_hidden(const std::vector<float>& h0, int n,
                                      int posicoes_totais = 0);

    // Prefill that CONTINUES the cache instead of restarting it.
    //
    // O QUE ISTO RESOLVE, MEDIDO (2026-11-20)
    // ---------------------------------------
    // Todo pedido ao sg-core carrega ~1.800 tokens que não mudam: o prompt de
    // sistema do motor mais a lista de ferramentas. `prefill()` reinicia o
    // cache, então esses 1.800 tokens são reprocessados em cada pedido — 40 s
    // dos 41 s de latência de um pedido de chat.
    //
    // Com `prefill_continue`, o chamador que já tem o prefixo no cache manda
    // só a parte que muda. O ganho medido da oportunidade: prefill de 1.900
    // → 120 tokens é 41 s → 2,6 s a 21,6 ms/token desta máquina.
    //
    // O CONTRATO
    // ----------
    // Se `prefixo` é igual ao começo do cache atual (o chamador confere; esta
    // função não guarda tokens), o cache tem `n_prefixo` posições e `ids` são
    // os tokens seguintes. Se o cache estiver vazio ou menor que `n_prefixo`,
    // esta chamada é equivalente a `prefill(ids)` — ela faz o caminho completo
    // em vez de confiar num prefixo que não existe.
    //
    // `run_layer` já aceita `cache_pos > 0` (`forward.cpp:1028`,
    // `ctx_len = cache_pos + seq_len`), então a conta de atenção continua
    // correta: a posição nova atende 0..cache_pos+n-1, não 0..n-1.
    std::vector<float> prefill_continue(const std::vector<int>& ids, int n_prefixo,
                                        int posicoes_totais = 0);

    /**
     * Quantas posições de KV cabem na RAM do HOST, para ESTE modelo.
     *
     * ── POR QUE O TETO DO DEVICE NÃO BASTA ────────────────────────────────
     *
     * O espelho do K/V no host (`k_caches_`, `forward.cpp:2451`) é alocado para
     * TODA posição do contexto, em f32: 288 KB por posição neste modelo. Com o
     * caminho residente desligado (`WINNEX_KV_RESIDENT=0`, que é o padrão da
     * unit), a atenção roda contra esse espelho — então o host é uma segunda
     * fronteira, e `kv_positions_que_cabem()` só conhecia a primeira.
     *
     * MEDIDO 2026-11-24: o teto do device nesta instalação é ~19.946 posições
     * (5,48 GiB de espelho), e o caso que matou o serviço chegou a 40.904
     * (11,23 GiB de destino, 16,85 GiB de pico). O kernel registrou:
     *
     *   Killed process (sg-core) anon-rss:20.460.356 kB
     *
     * Devolve 0 quando `MemAvailable` não pôde ser lido; o chamador então usa
     * só o teto do device, que é o comportamento anterior a esta função.
     */
    int kv_positions_que_cabem_no_host() const;

    // Quantas posições o cache persistente já contém.
    int cache_len() const { return ctx_len_; }

    // Decode one token: embeds `token_id`, appends its K/V to the persistent
    // cache, returns logits [vocab_size]. Use after prefill().
    std::vector<float> step(int token_id);

    // Runs a SINGLE hidden state through all layers, attending to the
    // PERSISTENT KV cache (appends this token's K/V to the cache). Returns
    // logits [vocab_size] for this token. Use for autoregressive decode.
    std::vector<float> forward_next(const std::vector<float>& hidden);

    // Resets the persistent KV cache (start a new generation).
    void reset_cache();

    // Autoregressive generation: prefill with the given prompt hidden state,
    // then decode token-by-token using the persistent cache.
    //   h_prompt:  [hidden_size] the X-factor embedding of the prompt.
    //   max_new_tokens: max tokens to generate.
    //   eos_id:   stop token id (-1 = no EOS, runs max_new_tokens).
    // Returns the generated token ids (does NOT include the prompt).
    std::vector<int> generate(const std::vector<float>& h_prompt,
                              int max_new_tokens, int eos_id = -1);

    // Greedy argmax of logits -> token id.
    static int argmax(const std::vector<float>& logits);

    // Number of parameters (approx, from loaded tensors).
    size_t param_count() const { return param_count_; }

    // Shape accessors — a server needs these to validate a request against the
    // model it actually loaded, rather than against a hardcoded guess.
    int hidden_size() const { return cfg_.hidden_size; }
    int vocab_size() const { return cfg_.vocab_size; }
    int max_context() const { return cfg_.max_position_embeddings; }
    const ModelConfig& config() const { return cfg_; }

    /**
     * Quantas posições de KV cabem na VRAM livre AGORA, para ESTE modelo.
     *
     * Existe para que o teto de contexto do servidor e a reserva do cache KV
     * não possam divergir: os dois perguntam a mesma coisa à mesma fonte. Um
     * devolve 0 quando não há GPU ou quando o device não informa memória — e
     * aí quem chama usa o seu piso medido.
     */
    int kv_positions_que_cabem() const;

    // ── GPU projections (OpenCL) ──────────────────────────────────────────
    // When enabled, the four attention projections of every layer (Q, K, V, O)
    // run on the device instead of `dense_matmul`. RoPE, the causal mask,
    // softmax, residuals and the KV cache stay on the CPU — see the note at
    // the top of forward_gpu.cpp for why the split is drawn there.
    //
    // `opencl_lib` is the loader to dlopen; empty resolves via
    // $WINNEX_OPENCL_LIB then the vendor ICD names. There is NO silent CPU
    // fallback: if the device cannot be brought up this throws, so a benchmark
    // can never mistake CPU work for GPU work.
    void enable_gpu(const std::string& opencl_lib = "");
    bool gpu_enabled() const;

    // ── O DISPOSITIVO, PARA O PAINEL DE ADMIN ───────────────────────────
    //
    // Lidos por OpenCL, não por driver. `/*_total` é 0 quando não há
    // dispositivo; `/*_free` é 0 quando o driver não informa o livre (a
    // NVIDIA devolve 0 em `CL_DEVICE_GLOBAL_MEM_FREE_MEMORY`, e o código
    // trata isso como "desconhecido", nunca como "vazio").
    //
    // Por que aqui e não num `nvidia-smi`: o `sg-core` roda em qualquer
    // placa que fale OpenCL — AMD, Intel, NVIDIA, ou `pocl` em CPU. Um
    // painel que só lê NVIDIA mostraria "0 de VRAM" em todo o resto.
    std::string device_name() const;
    size_t device_total_bytes() const;
    size_t device_free_bytes() const;
    //: VRAM que ESTE processo alocou, contabilizada — não perguntada ao driver.
    size_t device_bytes_in_use() const;
    // "cpu" | "resident" | "stream" — which weight strategy is active.
    // Residency needs the whole model in float32 RAM; when it does not fit,
    // enable_gpu() streams one layer at a time instead of failing.
    std::string weight_mode() const;

    // ── O QUE A CAMADA 0 REALMENTE CARREGOU (§200) ───────────────────────
    //
    // Existe porque o defeito de 2026-12-08 não era visível por nenhuma
    // pergunta que o motor sabia responder. O `.wnxf` degenerava
    // (`"\n do\n do \n \n do\n"`) com o arquivo provadamente correto, e a
    // causa era o `q_norm`/`k_norm` do Qwen3 — carregado DENTRO do ramo f32,
    // portanto ausente em todo caminho quantizado.
    //
    // Uma tabela de diagnóstico é mais barata que a próxima sessão de sete
    // tentativas: ela responde, por camada, "o que veio do checkpoint e o que
    // ficou vazio". Um campo em zero num modelo que deveria tê-lo é a
    // assinatura do defeito, e ela aparece ANTES da primeira inferência.
    //
    // O QUE ELE NÃO FAZ: não diz que os NÚMEROS estão certos. Um tensor lido
    // do payload errado teria o tamanho certo aqui. Para o conteúdo existe o
    // `comparar_wnxf`, que é outra pergunta.
    struct DiagnosticoCamada {
        int camada = 0;
        bool servida_do_arquivo = false;   // o payload int8 foi usado direto
        bool quantizada = false;           // alguma forma de quantização ativa
        // Contagens (não booleanos: um QK-norm pela metade é pior que nenhum).
        int in_norm = 0, post_norm = 0;
        int q_norm = 0, k_norm = 0;        // 0 num Qwen3 = atenção sem norma
        int q_bias = 0, k_bias = 0, v_bias = 0;
        // Tamanho da matriz que será de fato usada, por projeção (elementos).
        int q_proj = 0, k_proj = 0, v_proj = 0, o_proj = 0;
        int gate_proj = 0, up_proj = 0, down_proj = 0;
    };
    DiagnosticoCamada diagnostico_da_camada(int camada) const;

    /**
     * Metade do modelo precisa caber no device para o modo `device` valer a
     * pena. `stream` reenvia TUDO a cada forward, então um modelo grande em
     * stream não é lento — é impossível: as ativações e a camada corrente
     * competem com o que já subiu.
     *
     * Medido no Qwen2.5-14B (pesos f32 = 49,2 GB, placa 15,48 GB): o modo
     * `stream` encheu a VRAM até 15.618 MB e falhou com
     * CL_MEM_OBJECT_ALLOCATION_FAILURE (-4) no prefill. Um modelo que não cabe
     * no device precisa rodar na CPU, não no device com streaming.
     */
    bool device_mode_viable() const;

    /** Por que o device foi recusado (vazio quando não houve recusa). */
    std::string gpu_refusal() const { return gpu_refusal_; }

    /**
     * QUAL foi a causa da recusa — a mesma informação de `gpu_refusal()`, mas
     * em forma que se pode testar (§205).
     *
     * `gpu_refusal()` é texto para gente ler, e texto não se verifica: quem
     * quisesse garantir que a mensagem não mente teria de procurar
     * subcadeias, e duas causas diferentes produzem frases parecidas. Foi
     * exatamente o que aconteceu em 2026-12-09 — "não cabe" e "o upload
     * falhou" saíram com a MESMA abertura, e a diferença (que é a informação
     * toda) ficava no fim da frase.
     *
     * Este enum é a causa antes da redação. `gpu_refusal()` é derivado dele.
     */
    enum class RecusaGpu {
        Nenhuma,        ///< o device foi aceito (ou ainda não se tentou)
        NaoCabe,        ///< a conta de memória reprovou: o modelo é grande demais
        NaoViavel,      ///< cabe, mas `device_mode_viable()` recusou
        UploadFalhou,   ///< cabe e é viável, e mesmo assim não subiu
        SemDispositivo  ///< não há GPU/OpenCL nesta máquina
    };
    RecusaGpu recusa_gpu() const { return recusa_gpu_; }

    /**
     * Quanto o device tinha LIVRE quando a recusa foi decidida, em bytes.
     *
     * Devolve 0 quando a fonte não respondeu — e essa é a distinção que o
     * texto não conseguia fazer: 0 aqui significa "não medido", não "cheio".
     * Quem imprime um número deve consultar `livre_medido()` antes.
     */
    size_t recusa_livre_bytes() const { return recusa_livre_bytes_; }

    /** O `recusa_livre_bytes()` veio de uma medição de verdade? */
    bool recusa_livre_medido() const { return recusa_livre_bytes_ > 0; }

    size_t recusa_total_bytes() const { return recusa_total_bytes_; }

    /** O kernel de atenção compilou e está sendo usado. */
    bool gpu_attention() const;

    /** Chamada direta ao kernel de atenção (teste de paridade). */
    void attention_raw(const float* Q, const float* K, const float* V, float* O,
                       int seq, int ctx, int nh, int nkv, int hd, int cache_pos);

    /** Bytes of projection weights resident on the device (0 when unused). */
    size_t device_weight_bytes() const;
    // Byte cost of holding every layer resident (float32), and the RAM the
    // process can still allocate. Public so a caller can decide before calling
    // enable_gpu().
    double estimate_resident_bytes() const;
    static double available_ram_bytes();
    std::string gpu_reason() const;
    std::string gpu_device() const;

private:
    ModelConfig cfg_;
    const Pesos* st_;
    size_t param_count_ = 0;
    class ForwardGpu* gpu_ = nullptr;    // owned; null when not enabled

    // Precomputed model-wide tensors (loaded once in the constructor).
    std::vector<float> final_norm_;      // model.norm.weight [hidden]
    // NOT the full [vocab, hidden] table. For the 7B that is 2.18 GB in f32 and
    // the forward only needs one row at a time, so lm_head is read through
    // st_->read_rows() instead. Empty here on purpose — see lm_head_row().
    std::vector<float> embed_tokens_;
    int embed_tokens_shape_h_ = 0;

    // Invariante de frequência de RoPE para a dimensão par `j` (j em [0, hd/2)).
    //
    // Sem scaling: theta^(-2j/hd), a fórmula clássica.
    //
    // Com rope_type == "llama3": a mesma base, depois
    //   - wavelen > original_max/low_freq  -> divide por `factor`
    //   - wavelen < original_max/high_freq -> fica
    //   - entre os dois                    -> interpolação suave
    // Verificado contra `m.model.rotary_emb.inv_freq` do transformers no
    // Llama-3.2-1B: erro relativo máximo 2,1e-7 em todas as 32 dimensões.
    //
    // Fica como membro (e não como lambda no laço) porque o laço chama isto
    // seq_len·hd/2 vezes e o valor depende só de j — sem estado por posição.
    float RoPEInvFreq(int j) const;

    // One row of lm_head (the tied embedding). Returns H floats. Uses the
    // offset table and converts only the requested row, so decoding a token
    // touches 14 KB instead of 2.18 GB.
    FormaTensor lm_head_tensor() const;
    void lm_head_row(int token_id, float* out) const;
    // logits[v] = dot(hnorm, lm_head[v]) for every v, streamed in blocks so the
    // table is never resident. `hnorm` is H floats.
    void lm_head_logits(const float* hnorm, float* logits, int n_positions, int stride) const;
    bool has_separate_lm_head_ = false;  // true when lm_head.weight exists
    // Vira true quando o upload da tabela do lm_head para o device falha
    // `lm_head_tentativas_` vezes seguidas.
    //
    // A política anterior era "a primeira falha é definitiva". MEDIDO
    // 2026-11-30: a falha que acontece de verdade é uma alocação de 0,78 GB
    // disputando 0,75 GB disponíveis — transitória, e que custou 240x por
    // token pelo resto da vida do processo. Ver `reservar_para_lm_head`.
    //
    // `mutable` porque lm_head_logits() é const e o caminho GPU é um cache.
    mutable bool lm_head_on_cpu_ = false;
    //: Quantas tentativas de GPU ainda restam depois de uma falha. Uma falha
    //: permanente (driver sem memória de verdade) não pode custar um upload
    //: falho a cada token; uma transitória merece nova chance.
    mutable int lm_head_tentativas_ = 3;
    //: Falhas acumuladas, para o relatório. Não é tentativa: conta todas.
    mutable int lm_head_falhas_ = 0;
    // Tabela do lm_head em host, carregada uma vez quando o device a recebe.
    // Fica vazia quando o motor fica na CPU (o caminho por blocos le do mmap
    // e nunca materializa a tabela inteira). mutable: preenchida no primeiro
    // lm_head_logits() const.
    mutable std::vector<float> lm_head_host_;

    // Persistent KV cache: per-layer [ctx_len, kv_out].
    std::vector<std::vector<float>> k_caches_, v_caches_;
    int ctx_len_ = 0;

    // ── O KV DO `forward_hidden`, REUSADO ENTRE CHAMADAS (2026-12-02) ────
    //
    // Um embedding é uma sequência INDEPENDENTE: cada texto tem o seu KV e
    // nada é compartilhado com o próximo. O que NÃO precisa ser independente
    // é a MEMÓRIA: o código alocava 28 camadas × 2 × seq × kv_out por texto e
    // as liberava no fim.
    //
    // MEDIDO com o encoder real (Qwen3-Embedding-0.6B: 28 camadas,
    // nkv=8, hd=128, kv_out=1024):
    //
    //     seq=132  ->  28 × 2 × 132 × 1024 × 4 = 30,3 MB por texto
    //     um documento de 512 chunks = 15,5 GB de alocar + zerar + liberar
    //
    // A alocação não é grátis: `std::vector<float>(n)` ZERA os n elementos, e
    // a atenção sobrescreve posição por posição logo em seguida. Para 512
    // chunks são 15,5 GB de escrita que ninguém lê.
    //
    // Aqui os buffers vivem enquanto o encoder viver e crescem até o maior
    // `seq` já visto. O `resize` só acontece quando o texto é maior que todos
    // os anteriores — o caso comum é zero alocação.
    //
    // A CORREÇÃO É DO HOST, NÃO DO CÁLCULO: nenhuma linha da matemática muda,
    // e é isso que a torna segura de medir. O teste `test_quota_trechos` do
    // core já fixa a regra que vale aqui também — o vetor de um texto tem de
    // ser byte a byte o mesmo, com ou sem reuso.
    std::vector<std::vector<float>> hidden_k_, hidden_v_;
    int hidden_seq_cap_ = 0;

    // ── OS SCRATCH DO `run_layer`, REUSADOS ENTRE CAMADAS E ENTRE TEXTOS ──
    //
    // MEDIDO 2026-12-02 com `sg_bench_encoder`: metade do tempo da vetorização
    // NÃO está no device — 689,6 ms de 1.376 ms. O que sobra é host, e boa
    // parte dele é alocação: cada chamada de `run_layer` cria hn, q, k, v,
    // attn_out, proj, hn2, mlp_out, gate, up e gu.
    //
    // Com seq=130, H=1024 e inter=2816 isso é ~6,6 MB POR CAMADA POR TEXTO:
    // 28 camadas × 512 chunks = **95 GB de alocar e zerar** por documento.
    // `std::vector<float>(n)` ZERA, e cada um desses buffers é sobrescrito
    // logo em seguida pelo matmul.
    //
    // Os buffers vivem enquanto o motor viver e só CRESCEM. Cada um é
    // consumido dentro da própria camada (q/k/v vão para a atenção, proj para
    // o residual), então reusar entre camadas é seguro por construção.
    //
    // Nenhuma linha de matemática muda: os consumidores indexam por
    // `seq_len`, e o excedente do buffer nunca é lido.
    std::vector<float> m_hn_, m_q_, m_k_, m_v_, m_attn_, m_proj_,
                       m_hn2_, m_mlp_, m_gate_, m_up_, m_gu_;

    /// Devolve `v` dimensionado para `n`, crescendo só quando precisa.
    ///
    /// `resize` para baixo não acontece de propósito: encolher a cada texto
    /// curto faria a alocação voltar na próxima camada, que é exatamente o
    /// desperdício que este cache existe para evitar.
    static std::vector<float>& scratch(std::vector<float>& v, std::size_t n) {
        if (v.size() < n) v.resize(n);
        return v;
    }

    // Lazy-loaded weight views (kept for the duration of a forward).
    struct LayerWeights;

    // Resident layer weights, used only on the GPU path.
    //
    // run_layer() builds a fresh LayerWeights per call, which gives every
    // weight tensor a NEW host address on every forward. The device-side weight
    // cache is keyed by host pointer, so with per-call weights it never hits and
    // all 168 weight uploads happen per forward — measured, that made the GPU
    // path 0.80x the CPU speed. Loading the layers once and keeping them alive
    // gives stable addresses, so each weight uploads exactly once.
    std::vector<std::unique_ptr<LayerWeights>> resident_;
    bool layers_resident_ = false;
    std::string weight_mode_;   // "cpu" | "resident" | "stream" | "device"
    bool device_weights_ = false;

    //: "stream" com a PLACA: true quando o modo é o de uma camada por vez no
    //: device. Nesse modo `run_layer` precisa saber que pode despejar a camada
    //: anterior — e só nesse modo, porque no `device` inteiro toda matriz é
    //: residente de propósito (o cache por tag existe para isso).
    bool stream_device_ = false;

    //: O CAMINHO INT8 ESTA' DISPONIVEL? (2026-12-10)
    //:
    //: Responde "o arquivo guarda INT8 E o kernel int8 compilou nesta placa".
    //: Nao responde "vai usar": quem decide e' `warm_stream_layer_int8`, que
    //: tenta subir e devolve false sem drama quando nao da'.
    //:
    //: MEDIDO 2026-12-10: `WINNEX_WEIGHT_QUANT=0` e' a unica forma de desligar
    //: o caminho, e existe para o A/B — medir o mesmo modelo em int8 e em
    //: float no mesmo binario. Sem essa porta, comparar os dois exigiria duas
    //: compilacoes.
    bool int8_weights_ = false;
    std::string gpu_refusal_;
    RecusaGpu recusa_gpu_ = RecusaGpu::Nenhuma;
    size_t recusa_livre_bytes_ = 0;   // 0 = não medido (ver `recusa_livre_medido`)
    size_t recusa_total_bytes_ = 0;

    // THE f32 COPY OF THE CHECKPOINT, BUILT ONCE AND REUSED.
    //
    // THE MEASUREMENT (2026-11-20, this server): a generated token took 11,0 s
    // and a 1.659-token prompt took 435,6 s. The token is 8,8 GFLOP of
    // arithmetic — 0,55 s at the 16 GFLOP/s `dense_matmul` reaches on this
    // hardware. Everything else was `st_->to_float()`: `load_layer()` converts
    // the 7 matrices of every layer, from bf16 to f32, into a fresh vector, on
    // EVERY forward. 16,09 GB of conversion per token generated, for 14,53 GB
    // of weights. The checkpoint is already bf16 — f32 was never stored, it was
    // re-derived, and thrown away one layer later.
    //
    // MEASURED CONTRIBUTION: vectorising that conversion (AVX2, 8 elements at a
    // time) changed 11,0 s to 11,0 s. Not the conversion instructions, then:
    // the cost is `vector<float>` construction — page faults and zeroing of
    // 16 GB per forward — which no kernel change can remove. It has to be
    // allocated once.
    //
    // WHAT THIS IS: the same matrices `resident_` holds, in the same f32 form,
    // materialised once instead of streamed. Not a new representation and not
    // a new code path for the maths — `run_layer` reads `w.*_w.data()` either
    // way. Empty when there is no room for it; `weight_mode()` says which case
    // applies.
    std::vector<std::unique_ptr<LayerWeights>> cast_layers_;
    bool cast_ready_ = false;

    // Disk half of the same idea: `<checkpoint>.f32cache` holds the model
    // already converted, so a restart does not pay for the conversion again.
    // Empty when the checkpoint is not a single shard or the directory is not
    // writable.
    std::string cast_file_;

public:
    // ── O PESO INT8 EM `[out][in]`, MATERIALIZADO UMA VEZ (2026-12-11) ────
    //
    // `load_layer` obtém cada projeção INT8 com `int8_transposto`, que ALOCA
    // uma matriz nova e a transpunha inteira. Isso rodava a cada token, para
    // as 7 projeções das 36 camadas — 252 alocações e 252 transposições por
    // token.
    //
    // MEDIDO 2026-12-11, com as dimensões reais do Qwen3-4B: uma camada custa
    // 74,4 ms só de transposição; 36 camadas, 2.679 ms por token. O `[decode]`
    // ligado naquele dia reportou `load=71,5 ms` e `84,6% da camada` — o mesmo
    // número, por outro caminho. A leitura de disco NÃO era o gargalo: o
    // arquivo inteiro lê a 6,40 GB/s nesta máquina e o mmap é preguiçoso.
    //
    // O cache segue o padrão que `materialise_cast` já usa, com uma diferença
    // que decide se ele cabe: a forma f32 do modelo é 16,09 GB e não entra em
    // 13 GB de RAM; a forma INT8 `[out][in]` é 4,03 GB. Um quarto. Cabe.
    //
    // Chaveado pelo NÚMERO DA CAMADA e não pelo endereço de `LayerWeights`:
    // `run_layer` constrói um `LayerWeights` novo por chamada, então o
    // endereço muda a cada token — a mesma armadilha que o cache de pesos do
    // device encontrou e resolveu com tag por nome.
    struct PesosInt8DaCamada;
    std::vector<std::unique_ptr<PesosInt8DaCamada>> int8_prontos_;
    bool int8_prontos_prontos_ = false;
    void materialise_int8();
    // O ponteiro para a projeção já transposta, ou nullptr se o cache não
    // existe (aí `load_layer` transporá como antes, e `weight_mode()` dirá).
    const std::vector<int8_t>* int8_cache(int camada, int qual) const;

    // ── A CHAVE DOS CRONÔMETROS POR CAMADA, EM RUNTIME ────────────────────
    //
    // `g_phase.on` nasce de `getenv("WINNEX_PHASE_TIMERS")` na inicialização
    // ESTÁTICA de `forward.cpp`, que roda antes de `main`. Um `setenv` feito
    // no `main` — que é onde o parser de CLI do `sg-core` vive — chega tarde
    // demais e não liga nada. Foi por isso que `--medir-fases` nunca produziu
    // a quebra por fase: a flag era parseada e o único consumidor da decisão
    // já tinha lido o ambiente horas antes.
    //
    // Esta função é o elo que faltava: escreve direto no `g_phase.on`, sem
    // depender de quando o ambiente foi mexido. Estática porque o objeto é
    // único por processo — `g_phase` é uma global em `forward.cpp`.
    static void fases_ligar(bool on);
    static bool fases_ligadas();

    // Device-side timing, forwarded to the OpenCL backend. No-ops on the CPU
    // path, where there are no kernels to time.
    void profiling_enable(bool on);
    double profiling_kernel_ms() const;
    double profiling_wall_ms() const;
    double profiling_attn_ms() const;
    int profiling_attn_calls() const;
    int profiling_kernels() const;
    std::vector<std::pair<std::string, std::pair<int, double>>> profiling_by_tag() const;

    /**
     * Imprime, em UMA linha, se o motor está inteiro no dispositivo.
     *
     * Existe porque o defeito que ele expõe é invisível de outro jeito: quando
     * o `lm_head` cai para a CPU, o motor continua correto e continua gerando
     * texto — só 240x mais devagar numa fase que é 77% do token de decode. O
     * sintoma que chega é "está lento", e disso há meia dúzia de causas.
     *
     * Chame uma vez por turno, não por token: o custo é um `fprintf`.
     */
    void relatar_fallback() const;

    /**
     * O `lm_head` está na CPU?
     *
     * É a única testemunha DIRETA do fallback. Sem ela o sintoma é o tempo do
     * turno, que tem meia dúzia de causas — e foi assim que o defeito passou
     * (629 de 634 ms por token, sem nenhuma linha dizendo "isto está na CPU").
     */
    bool lm_head_na_cpu() const { return lm_head_on_cpu_; }

    /** Quantos bytes o cálculo do KV reservou para a tabela do `lm_head`. */
    size_t gpu_reserva_lm_head_bytes() const;

    /** Os pesos residentes estão em bf16? Falso quando não há GPU. */
    bool gpu_weights_bf16() const;

    /** VRAM que ESTE processo alocou, e o total da placa. */
    size_t gpu_device_bytes_in_use() const;
    size_t gpu_device_total_bytes() const;

    /**
     * VRAM LIVRE AGORA — de todos os processos, não só deste.
     *
     * `gpu_device_bytes_in_use()` responde "quanto o sg-core ocupa", que é a
     * pergunta do painel. Esta responde outra: "quanto ainda cabe", que é a
     * pergunta de quem vai alocar. As duas juntas é que descrevem a placa;
     * `total - em_uso` sozinho descreve uma placa onde só existe este processo,
     * e é essa conta que fazia o motor prometer memória que outro processo já
     * tinha.
     *
     * Zero significa "não sei" (nenhum dispositivo, ou driver que não
     * responde), nunca "nada livre" — quem chama tem de distinguir.
     */
    size_t gpu_device_free_bytes() const;

    /**
     * As marcas de raciocínio que o MODELO declara (vazio quando não declara).
     *
     * Vêm do `chat_template` do `tokenizer_config.json`, lidas em
     * `load_config`. O servidor as usa para separar o raciocínio da resposta;
     * um modelo sem marcas (o 4B) devolve vazio e o filtro é passagem direta.
     */
    const std::string& marca_razao_abre() const { return cfg_.marca_razao_abre; }
    const std::string& marca_razao_fecha() const { return cfg_.marca_razao_fecha; }

    /** Posições que o KV residente comporta (0 quando não há cache). */
    int gpu_kv_capacity() const;

    /** Pede ao motor para reservar `posicoes` de KV no dispositivo. */
    bool gpu_prepare_kv(int posicoes);

    /** Contexto já processado, em tokens. */
    int current_context() const { return ctx_len_; }
private:

    void load_layer(int layer, LayerWeights& w);

    // Device-resident mode: every projection is uploaded once and the host
    // copy is released. After warm_device_weights(), run_layer loads only the
    // norms and biases (a few MB) per layer instead of the 14 GB of matrices.
    bool warm_device_weights();

    // Uploads ONE layer's projections to the device, on demand.
    //
    // `warm_device_weights()` uploads the WHOLE model — that is the `device`
    // mode. `stream` has no such warmup on purpose: its contract (nano README)
    // is "one layer at a time through a scratch buffer", so the layer goes up
    // when `run_layer` reaches it, and `release_layer(layer-1)` drops the
    // previous one. The result is one layer of VRAM (403,7 MB in f32, 201,9 MB
    // in bf16) instead of 13,54 GB.
    //
    // Returns false when the card cannot take the layer; the caller then falls
    // back to the host matmul for that layer instead of dying.
    bool warm_stream_layer(int layer);
    void load_layer_shallow(int layer, LayerWeights& w);

    // ── O BYTE INT8 DA CAMADA, QUANDO O ARQUIVO O TEM (2026-12-10) ──────
    //
    // MEDIDO: o `.wnxf` do Qwen3-4B tem 4,03 GB em int8 e o safetensors 8,04
    // GB em bf16, e o decode custa o MESMO nos dois (4,40 contra 4,42
    // s/token). O peso era desquantizado no host e subia como f32/bf16 —
    // `grep -rn quantizada src/forward_gpu.cpp` devolvia zero linhas.
    //
    // Esta funcao sobe as sete projecoes da camada COMO BYTES, pelo
    // `matmul_device_int8`. O peso vai de 4 bytes por elemento para 1 na
    // travessia, e a transposicao que o `dense_matmul_int8` exige nao
    // acontece: `int8_emprestado` devolve o payload como veio.
    //
    // Devolve false — e a camada segue o caminho de sempre — quando:
    //   * o store nao guarda INT8 (safetensors, gguf);
    //   * o kernel int8 nao compilou nesta placa;
    //   * o `seq` nao e' 1 (o kernel e' GEMV, de decode);
    //   * uma das sete projecoes deixou de ser INT8 no arquivo.
    // Nunca lanca: ausencia de otimizacao nao pode derrubar o servico.
    bool warm_stream_layer_int8(int layer);

    //: No modo `stream`, a pergunta e' "UMA camada cabe?" — nao "o modelo
    //: inteiro cabe". Ver a nota longa em `forward.cpp`: a segunda pergunta
    //: recusava o `stream` no caso exato para o qual ele existe (o WebWorld-14B
    //: de 26,1 GB numa placa de 15,5 GB caia na CPU a 28,7 s/token).
    //:
    //: Considera o formato: int8 quando o arquivo guarda byte E o kernel do
    //: device existe, senao bf16/f32. E' a diferenca entre um 14B caber e nao
    //: caber.
    bool stream_uma_camada_cabe() const;

    // Decides — once, at construction — whether the CPU path holds every layer
    // resident. Called from the constructor; enable_gpu() re-runs it only to
    // report, never to decide.
    //
    // This used to live inside enable_gpu(), which meant a caller that never
    // enabled a GPU never evaluated it: resident_ stayed empty and run_layer()
    // reloaded all seven matrices of every layer from the safetensors on every
    // layer of every token. Measured on the published 0.1.34 wheel, CPU only,
    // Qwen2.5-0.5B: 118.9 s for a 32-token prefill (0.27 tok/s), against
    // 339 tok/s of prefill with the GPU. The residency condition itself was
    // TRUE (1.43 GB estimated against a 16.8 GB budget) — it was simply never
    // reached, because it sat behind `if (gpu_ == nullptr)` inside a function
    // the CPU-only caller has no reason to call.
    void decide_cpu_residency();

    // Builds `cast_layers_`: the whole model converted bf16 → f32, once.
    //
    // The alternative — converting inside `load_layer()` on every forward — is
    // what the engine was doing, and it is where a generated token went from
    // 0,55 s of arithmetic to 11,0 s of allocation. Fails soft: if the
    // allocation does not fit, `cast_ready_` stays false and the caller keeps
    // the per-forward scratch, with `weight_mode()` saying which one ran.
    void materialise_cast();

    // Core ops.
    void run_layer(int layer, std::vector<float>& h, int seq_len,
                   std::vector<float>& k_cache, std::vector<float>& v_cache,
                   int cache_pos);
};

} // namespace winnex_nano

#endif // WINNEX_NANO_FORWARD_HPP
