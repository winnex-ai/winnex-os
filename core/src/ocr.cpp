// ocr.cpp — DeepSeek-OCR, linked into the engine.
//
// WHAT THIS FILE ACTUALLY DOES
// ----------------------------
// It is the only file in the engine that includes llama.h. Everything else
// talks to `Ocr` (ocr.hpp), so a build without the library loses OCR and keeps
// working — which is the contract the header promises.
//
// THE SHAPE OF ONE RECOGNITION
// ----------------------------
//   1. tokenize   text + image become one chunk list (libmtmd)
//   2. encode     the vision encoder runs over the image
//   3. prefill    the chunks go through the decoder
//   4. generate   greedy sampling, one token at a time
//   5. measure    the probability of each chosen token
//
// STEP 5 IS THE POINT
// -------------------
// Every other OCR in the world returns a string. This one returns a string AND
// the mean probability of its characters, so the caller can tell a page read at
// 0.98 from one read at 0.55. That number becomes the radius of the document's
// uncertainty ball, and the retrieval bound uses it to exclude a noisy document
// with a proof instead of hoping it does not win.
//
// A pipe to a subprocess could carry the string. It could not carry this.
//
// THE PROMPT
// ----------
// Measured 2026-11-16 on a payment slip:
//   "Free OCR."                      -> flat text, the table dissolved into
//                                       a column of orphan numbers
//   "Convert the document to markdown." -> `| N.º DOCUMENTO | ID. FISCAL |`
//                                       with the payable value in its row
// The second is the default for that reason. `Free OCR.` stays available for
// prose, where the markers are noise.
//
// BSL 1.1 | pay@winnex.ai

#include "winnex/ocr.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(WINNEX_COM_OCR)
#include <llama.h>
#include <mtmd.h>
#include <mtmd-helper.h>
#endif

namespace winnex {
namespace {

using Relogio = std::chrono::steady_clock;

double em_ms(Relogio::time_point inicio) {
    return std::chrono::duration<double, std::milli>(Relogio::now() - inicio).count();
}

#if defined(WINNEX_COM_OCR)

//: The softmax probability of the token that was chosen.
//:
//: Sampling returns an id; the probability behind it is what makes the result
//: measurable. Reading the logits is the ONLY way to get it, and it is the
//: reason this is a linked library and not a subprocess.
double probabilidade_do_token(const float* logits, int n_vocab, llama_token escolhido) {
    if (logits == nullptr || n_vocab <= 0) return 0.0;
    // Numerically stable softmax: subtract the maximum before exponentiating.
    // Without it a logit of 90 overflows float and every probability becomes
    // NaN, which would silently poison the document's confidence.
    float maximo = logits[0];
    for (int i = 1; i < n_vocab; i++) {
        if (logits[i] > maximo) maximo = logits[i];
    }
    double soma = 0.0;
    for (int i = 0; i < n_vocab; i++) soma += std::exp(static_cast<double>(logits[i] - maximo));
    if (soma <= 0.0) return 0.0;
    const double alvo = std::exp(static_cast<double>(logits[escolhido] - maximo));
    return alvo / soma;
}

#endif  // WINNEX_COM_OCR

}  // namespace

// -------------------------------------------------------------------------
// Impl
// -------------------------------------------------------------------------
struct Ocr::Impl {
    ConfigOcr config;
    //: Why loading failed, when it did. Kept here so the caller can report the
    //: real cause instead of a generic "OCR unavailable".
    std::string erro;
    bool carregado = false;
#if defined(WINNEX_COM_OCR)
    llama_model* modelo = nullptr;
    llama_context* contexto = nullptr;
    const llama_vocab* vocab = nullptr;
    mtmd_context* mtmd = nullptr;
    llama_sampler* amostrador = nullptr;

    ~Impl() { liberar(); }

    void liberar() {
        if (amostrador) { llama_sampler_free(amostrador); amostrador = nullptr; }
        if (mtmd) { mtmd_free(mtmd); mtmd = nullptr; }
        if (contexto) { llama_free(contexto); contexto = nullptr; }
        if (modelo) { llama_model_free(modelo); modelo = nullptr; }
        vocab = nullptr;
        carregado = false;
    }
#endif
};

Ocr::Ocr() : impl_(std::make_unique<Impl>()) {}
Ocr::~Ocr() = default;

const ConfigOcr& Ocr::config() const { return impl_->config; }

//: Why `carregar()` last failed. Empty when it succeeded.
const std::string& Ocr::erro() const { return impl_->erro; }

bool Ocr::pronto() const { return impl_->carregado; }

bool Ocr::carregar(const ConfigOcr& config) {
    impl_->config = config;

#if !defined(WINNEX_COM_OCR)
    impl_->erro =
        "this build has no OCR: libmtmd was not found when the engine was "
        "compiled. Set WINNEX_LLAMA_DIR to a llama.cpp build and rebuild.";
    return false;
#else
    impl_->liberar();
    if (config.modelo.empty() || config.mmproj.empty()) {
        impl_->erro = "WINNEX_OCR_MODELO and WINNEX_OCR_MMPROJ must both be set "
                      "for OCR to load";
        return false;
    }

    // ── O LLAMA.CPP ESCREVE EM STDOUT, E ISSO CORROMPE TODA ROTA DE JSON ──
    //
    // MEDIDO 2026-12-04, no primeiro dia em que a extração virou rota de
    // gateway: `--extrair-texto-json` devolveu 3,4 KB de `llama_model_loader:
    // loaded meta data with 38 key-value pairs…` ANTES do JSON, e o consumidor
    // recebeu "resposta inválida". O JSON estava certo; o canal é que estava
    // compartilhado.
    //
    // O motor já tem rotas que escrevem JSON em stdout (`--listar-anexos`,
    // `--resumo-anexos`, `--extrair-texto-json`), e nenhuma delas podia ser
    // usada com OCR ligado — um defeito que só aparece quando as duas coisas
    // se encontram, que é a razão de ele ter sobrevivido à compilação do OCR.
    //
    // A correção é no lugar certo: quem liga a biblioteca cala a biblioteca.
    // Silenciar só durante `carregar()` não bastaria, porque a geração também
    // loga por token. O callback descarta tudo que for INFO; erro e aviso
    // continuam indo para stderr, onde não quebram contrato nenhum.
    llama_log_set([](ggml_log_level nivel, const char* texto, void*) {
        if (nivel == GGML_LOG_LEVEL_ERROR || nivel == GGML_LOG_LEVEL_WARN) {
            std::fputs(texto != nullptr ? texto : "", stderr);
        }
    }, nullptr);

    llama_backend_init();

    auto params_modelo = llama_model_default_params();
    // The vision encoder can be huge; offloading it is the caller's decision
    // and defaults to none, because this machine's GPU is already carrying the
    // inference server.
    params_modelo.n_gpu_layers = config.camadas_gpu;

    impl_->modelo = llama_model_load_from_file(config.modelo.c_str(), params_modelo);
    if (impl_->modelo == nullptr) {
        impl_->erro = "could not load the OCR model at " + config.modelo;
        return false;
    }

    auto params_ctx = llama_context_default_params();
    params_ctx.n_ctx = static_cast<uint32_t>(config.contexto);
    params_ctx.n_batch = 2048;
    params_ctx.n_ubatch = 2048;
    // THREADS: half the PHYSICAL cores, not the logical CPUs.
    //
    // MEASURED 2026-11-16 on this machine (i7-14700F, 28 logical CPUs across 20
    // physical cores — 8 P-cores + 12 E-cores), OCR of one page:
    //
    //   threads=8   15.3 s
    //   threads=14  14.0 s
    //   threads=28  400 s  (timed out; and the gateway runs up to 4 in parallel)
    //
    // `hardware_concurrency()/2` gave 14, which is reasonable — but the number
    // bears no relation to physical cores on a hybrid CPU with SMT, and passing
    // it through as 28 (the case that produced the 400 s) makes llama.cpp spawn
    // more threads than cores, which with slow E-cores becomes thrashing.
    //
    // The ceiling of 8 is deliberate: above it the measured gain is nil and the
    // contention cost is real, especially because the gateway keeps
    // concurrency>1. An operator who wants a different value sets
    // WINNEX_OCR_THREADS.
    const int n_threads = config.threads > 0
                              ? config.threads
                              : std::max(1, std::min(8, static_cast<int>(
                                       std::thread::hardware_concurrency()) / 2));
    params_ctx.n_threads = n_threads;
    params_ctx.n_threads_batch = n_threads;

    impl_->contexto = llama_init_from_model(impl_->modelo, params_ctx);
    if (impl_->contexto == nullptr) {
        impl_->erro = "could not create the OCR context";
        impl_->liberar();
        return false;
    }
    impl_->vocab = llama_model_get_vocab(impl_->modelo);

    auto params_mtmd = mtmd_context_params_default();
    // use_gpu is FALSE by default and that is a measured decision: the whole
    // point of this path is to read documents without spending the GPU the
    // inference server is already using. A caller with a free card sets it.
    params_mtmd.use_gpu = config.camadas_gpu > 0;
    params_mtmd.n_threads = n_threads;
    params_mtmd.print_timings = false;

    impl_->mtmd = mtmd_init_from_file(config.mmproj.c_str(), impl_->modelo, params_mtmd);
    if (impl_->mtmd == nullptr) {
        impl_->erro = "could not load the vision projector at " + config.mmproj;
        impl_->liberar();
        return false;
    }

    // Greedy: the same page must produce the same text twice. A temperature
    // would make the document's identity depend on sampling luck, and the
    // whole engine is built on the idea that a reading is reproducible.
    //
    // GREEDY ALONE IS NOT ENOUGH. Measured 2026-11-16 on a payment slip: pure
    // greedy produced "IMPOSTO" for four hundred consecutive tokens, because an
    // OCR decoder can find a stable attractor — each repetition raises the
    // probability of the next, and with no penalty the loop is the *most*
    // likely continuation. The llama.cpp test suite hits the same wall and
    // enables DRY for it; the reason travels with the code so it is not
    // removed later as "unnecessary".
    //
    // DRY penalises repetition by n-gram without touching the sampling order,
    // so the output stays deterministic — which is what this engine needs.
    impl_->amostrador = llama_sampler_chain_init(llama_sampler_chain_default_params());
    {
        const char* quebradores[] = {"\n", ".", "!", "?", "\n\n", nullptr};
        llama_sampler_chain_add(
            impl_->amostrador,
            llama_sampler_init_dry(impl_->vocab,
                                   0.8f,   // multiplier: the llama.cpp default
                                   1.75f,  // base
                                   2,      // allowed length before penalising
                                   256,    // window
                                   quebradores,
                                   5));    // how many breakers
    }
    llama_sampler_chain_add(impl_->amostrador, llama_sampler_init_greedy());

    impl_->carregado = true;
    return true;
#endif
}

ResultadoOcr Ocr::reconhecer(const std::string& imagem) {
    ResultadoOcr r;

#if !defined(WINNEX_COM_OCR)
    r.erro = "this build has no OCR (libmtmd absent at compile time)";
    return r;
#else
    if (!impl_->carregado) {
        r.erro = "the OCR model is not loaded";
        return r;
    }
    const auto inicio = Relogio::now();

    // Decode the file into a bitmap. libmtmd carries the image decoder
    // (stb_image), so the engine needs no PNG or JPEG dependency of its own.
    auto wrapper = mtmd_helper_bitmap_init_from_file(
        impl_->mtmd, imagem.c_str(), false, mtmd_helper_init_opt_default());
    if (wrapper.bitmap == nullptr) {
        r.erro = "could not decode the image at " + imagem;
        return r;
    }

    // ------------------------------------------------------------------
    // tokenize: text + image -> chunks
    // ------------------------------------------------------------------
    const std::string prompt = impl_->config.prompt;
    const std::string marcador = mtmd_get_marker(impl_->mtmd);
    std::string entrada = prompt + "\n" + marcador;

    mtmd_input_text texto;
    texto.text = entrada.c_str();
    texto.text_len = entrada.size();
    texto.add_special = true;
    texto.parse_special = true;

    auto* chunks = mtmd_input_chunks_init();
    const mtmd_bitmap* bitmaps[1] = { wrapper.bitmap };
    const int rc = mtmd_tokenize(impl_->mtmd, chunks, &texto, bitmaps, 1);
    if (rc != 0) {
        r.erro = rc == 1 ? "the prompt's media marker count does not match the image count"
                         : "the image could not be preprocessed";
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(wrapper.bitmap);
        return r;
    }

    // ------------------------------------------------------------------
    // prefill: the image is encoded, the chunks go through the decoder
    // ------------------------------------------------------------------
    llama_pos n_past = 0;
    const int n_batch = 2048;
    if (mtmd_helper_eval_chunks(impl_->mtmd, impl_->contexto, chunks, 0, 0, n_batch,
                                true, &n_past) != 0) {
        r.erro = "the model failed to evaluate the image";
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(wrapper.bitmap);
        return r;
    }
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(wrapper.bitmap);
    wrapper.bitmap = nullptr;

    // ------------------------------------------------------------------
    // generate: greedy, measuring each token's probability
    // ------------------------------------------------------------------
    const int n_vocab = llama_vocab_n_tokens(impl_->vocab);
    const llama_token eos = llama_vocab_eos(impl_->vocab);
    const llama_token eot = llama_vocab_eot(impl_->vocab);

    std::string saida;
    double soma_prob = 0.0;
    int produzidos = 0;
    int incertos = 0;

    auto* lote = llama_batch_ext_init(impl_->contexto);
    for (int i = 0; i < impl_->config.max_tokens && n_past < impl_->config.contexto; i++) {
        const llama_token escolhido = llama_sampler_sample(impl_->amostrador, impl_->contexto, -1);
        if (escolhido == eos || (eot != LLAMA_TOKEN_NULL && escolhido == eot)) break;

        // The probability of what was chosen — read BEFORE the next decode,
        // because the next decode overwrites the logits.
        const float* logits = llama_get_logits_ith(impl_->contexto, -1);
        const double p = probabilidade_do_token(logits, n_vocab, escolhido);
        soma_prob += p;
        produzidos++;
        if (p < 0.5) incertos++;

        char peca[256];
        const int n = llama_token_to_piece(impl_->vocab, escolhido, peca, sizeof(peca), 0, true);
        if (n > 0) saida.append(peca, static_cast<std::size_t>(n));

        llama_sampler_accept(impl_->amostrador, escolhido);

        llama_batch_ext_clear(lote);
        const int32_t idx = llama_batch_ext_add_token(lote, 0, escolhido);
        if (idx < 0) break;
        // The position travels as an array: a multimodal model tracks one
        // position per axis (M-RoPE), and a text token needs exactly one.
        const llama_pos posicao[1] = { n_past };
        llama_batch_ext_set_pos(lote, idx, posicao);
        // Logits must be REQUESTED for the sampled position.
        //
        // Measured 2026-11-16: without this the batch produced
        // `n_outputs=0`, the next `llama_sampler_sample` found a null logits
        // pointer and the process ABORTED inside
        // `llama-sampler.cpp: GGML_ASSERT(logits != nullptr)`. The vision
        // prefill had already consumed 7 seconds of encoding by then, so the
        // failure looked like a crash in the encoder rather than a missing
        // flag here.
        llama_batch_ext_set_output_logits(lote, idx, true);
        if (llama_process(impl_->contexto, LLAMA_PROCESS_TYPE_DECODE, lote) != 0) break;
        n_past++;
    }
    llama_batch_ext_free(lote);

    r.ok = true;
    r.texto = std::move(saida);
    r.confianca = produzidos > 0 ? soma_prob / static_cast<double>(produzidos) : 0.0;
    r.tokens = produzidos;
    r.tokens_incertos = incertos;
    r.latencia_ms = em_ms(inicio);

    // Free the KV cache between pages: a scanned document is read page by page,
    // and carrying the previous page's keys would both slow the next read and
    // let one page's image influence another's text.
    llama_memory_clear(llama_get_memory(impl_->contexto), true);
    return r;
#endif
}

ResultadoOcr Ocr::reconhecer_pixels(const unsigned char* dados, int largura, int altura,
                                    int canais) {
    ResultadoOcr r;

#if !defined(WINNEX_COM_OCR)
    r.erro = "this build has no OCR (libmtmd absent at compile time)";
    return r;
#else
    if (!impl_->carregado) {
        r.erro = "the OCR model is not loaded";
        return r;
    }
    if (dados == nullptr || largura <= 0 || altura <= 0 || (canais != 3 && canais != 4)) {
        r.erro = "invalid pixel buffer";
        return r;
    }
    const auto inicio = Relogio::now();

    // mtmd_bitmap_init expects RGB with 3 bytes per pixel. An RGBA buffer is
    // repacked here rather than refused: a rasteriser produces what it
    // produces, and the alpha channel of a document page is meaningless.
    std::string rgb;
    const unsigned char* origem = dados;
    if (canais == 4) {
        rgb.resize(static_cast<std::size_t>(largura) * altura * 3);
        for (std::size_t i = 0, o = 0; i < static_cast<std::size_t>(largura) * altura; i++, o += 3) {
            rgb[o] = static_cast<char>(dados[i * 4 + 0]);
            rgb[o + 1] = static_cast<char>(dados[i * 4 + 1]);
            rgb[o + 2] = static_cast<char>(dados[i * 4 + 2]);
        }
        origem = reinterpret_cast<const unsigned char*>(rgb.data());
    }

    auto* bitmap = mtmd_bitmap_init(static_cast<uint32_t>(largura),
                                    static_cast<uint32_t>(altura), origem);
    if (bitmap == nullptr) {
        r.erro = "could not build a bitmap from the pixel buffer";
        return r;
    }

    const std::string prompt = impl_->config.prompt;
    const std::string marcador = mtmd_get_marker(impl_->mtmd);
    std::string entrada = prompt + "\n" + marcador;

    mtmd_input_text texto;
    texto.text = entrada.c_str();
    texto.text_len = entrada.size();
    texto.add_special = true;
    texto.parse_special = true;

    auto* chunks = mtmd_input_chunks_init();
    const mtmd_bitmap* bitmaps[1] = { bitmap };
    const int rc = mtmd_tokenize(impl_->mtmd, chunks, &texto, bitmaps, 1);
    if (rc != 0) {
        r.erro = "the image could not be preprocessed";
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bitmap);
        return r;
    }

    llama_pos n_past = 0;
    if (mtmd_helper_eval_chunks(impl_->mtmd, impl_->contexto, chunks, 0, 0, 2048,
                                true, &n_past) != 0) {
        r.erro = "the model failed to evaluate the image";
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bitmap);
        return r;
    }
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bitmap);

    const int n_vocab = llama_vocab_n_tokens(impl_->vocab);
    const llama_token eos = llama_vocab_eos(impl_->vocab);
    const llama_token eot = llama_vocab_eot(impl_->vocab);

    std::string saida;
    double soma_prob = 0.0;
    int produzidos = 0;
    int incertos = 0;

    auto* lote = llama_batch_ext_init(impl_->contexto);
    for (int i = 0; i < impl_->config.max_tokens && n_past < impl_->config.contexto; i++) {
        const llama_token escolhido = llama_sampler_sample(impl_->amostrador, impl_->contexto, -1);
        if (escolhido == eos || (eot != LLAMA_TOKEN_NULL && escolhido == eot)) break;
        const float* logits = llama_get_logits_ith(impl_->contexto, -1);
        const double p = probabilidade_do_token(logits, n_vocab, escolhido);
        soma_prob += p;
        produzidos++;
        if (p < 0.5) incertos++;
        char peca[256];
        const int n = llama_token_to_piece(impl_->vocab, escolhido, peca, sizeof(peca), 0, true);
        if (n > 0) saida.append(peca, static_cast<std::size_t>(n));
        llama_sampler_accept(impl_->amostrador, escolhido);
        llama_batch_ext_clear(lote);
        const int32_t idx = llama_batch_ext_add_token(lote, 0, escolhido);
        if (idx < 0) break;
        // The position travels as an array: a multimodal model tracks one
        // position per axis (M-RoPE), and a text token needs exactly one.
        const llama_pos posicao[1] = { n_past };
        llama_batch_ext_set_pos(lote, idx, posicao);
        // Logits must be REQUESTED for the sampled position.
        //
        // Measured 2026-11-16: without this the batch produced
        // `n_outputs=0`, the next `llama_sampler_sample` found a null logits
        // pointer and the process ABORTED inside
        // `llama-sampler.cpp: GGML_ASSERT(logits != nullptr)`. The vision
        // prefill had already consumed 7 seconds of encoding by then, so the
        // failure looked like a crash in the encoder rather than a missing
        // flag here.
        llama_batch_ext_set_output_logits(lote, idx, true);
        if (llama_process(impl_->contexto, LLAMA_PROCESS_TYPE_DECODE, lote) != 0) break;
        n_past++;
    }
    llama_batch_ext_free(lote);

    r.ok = true;
    r.texto = std::move(saida);
    r.confianca = produzidos > 0 ? soma_prob / static_cast<double>(produzidos) : 0.0;
    r.tokens = produzidos;
    r.tokens_incertos = incertos;
    r.latencia_ms = em_ms(inicio);
    llama_memory_clear(llama_get_memory(impl_->contexto), true);
    return r;
#endif
}

bool ocr_disponivel() {
#if defined(WINNEX_COM_OCR)
    return true;
#else
    return false;
#endif
}

ConfigOcr config_ocr_do_ambiente() {
    ConfigOcr c;
    auto ler = [](const char* nome) -> std::string {
        const char* v = std::getenv(nome);
        return v ? std::string(v) : std::string();
    };
    const std::string modelo = ler("WINNEX_OCR_MODELO");
    const std::string mmproj = ler("WINNEX_OCR_MMPROJ");
    if (!modelo.empty()) c.modelo = modelo;
    if (!mmproj.empty()) c.mmproj = mmproj;
    const std::string prompt = ler("WINNEX_OCR_PROMPT");
    if (!prompt.empty()) c.prompt = prompt;
    const std::string camadas = ler("WINNEX_OCR_GPU_LAYERS");
    if (!camadas.empty()) c.camadas_gpu = std::atoi(camadas.c_str());
    const std::string threads = ler("WINNEX_OCR_THREADS");
    if (!threads.empty()) c.threads = std::atoi(threads.c_str());
    return c;
}

}  // namespace winnex
