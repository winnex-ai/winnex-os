// ocr.hpp — reading pixels, using an embedded model, inside the engine.
//
// WHY THIS IS IN THE ENGINE AND NOT A SUBPROCESS
// ----------------------------------------------
// shelling out to a binary costs a process, a 3.5 GB model load, and a
// serialisation boundary that can only carry text. The engine needs what the
// recogniser KNOWS, not only what it says: the per-token probability that
// becomes a confidence, which becomes the radius of the document's uncertainty
// ball, which is what lets the retrieval bound exclude a noisy document WITH
// PROOF (see documento.hpp).
//
// A pipe cannot carry a probability. A library call can.
//
// WHY llama.cpp AND NOT A PYTHON STACK
// ------------------------------------
// Measured 2026-11-16 on this machine: 11921 of 16311 MiB of VRAM were already
// taken by the inference server and the embedder. A second `transformers`
// pipeline does not fit. llama.cpp loads the same checkpoint in 3.58 GB
// (Q8_0 + mmproj), runs on CPU with zero VRAM, and is C++ — the same language
// as the engine, linked, not spawned.
//
// WHAT IT IS, EXACTLY
// -------------------
// DeepSeek-OCR, served by libmtmd. Its leitor is not a classical OCR pipeline:
// no character segmentation, no language model bolted on afterwards. Pixels and
// text travel through one model, so a table's cells arrive as a table rather
// than as a column of orphan numbers. Measured on a payment slip whose embedded
// font had no Unicode map for 82% of its glyphs: the native reader produced
// `[corrupted bytes]` and the recogniser produced
// `# DEMONSTRATION OF IRS SETTLEMENT`, with the payable amount, the reference
// and both tax numbers.
//
// (The recognised line above is quoted as evidence, translated for
// readability; the original was Portuguese because the scanned document was.
// The unreadable gibberish is deliberately summarised — reproducing the
// corrupted bytes verbatim adds nothing and trips character-encoding checks.)
//
// FAILURE POLICY
// --------------
// OCR is an OPTIMISATION over a document the engine could not read. When the
// model is absent, the page stays `sem_texto` and the caller knows it never got
// an answer — which is honest. A fabricated transcription would be worse than
// no transcription, because the agent would cite it with full confidence.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_OCR_HPP
#define WINNEX_OCR_HPP

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace winnex {

//: What one recognition produced.
struct ResultadoOcr {
    bool ok = false;
    std::string erro;
    std::string texto;

    //: Mean per-token probability of the produced text.
    //:
    //: This is not a decoration. It is the radius of the uncertainty ball the
    //: retrieval bound needs: a document read at 0.98 and one read at 0.55 are
    //: not the same evidence, and the second must be able to lose to a
    //: competitor before it is ever shown to the agent.
    double confianca = 0.0;
    //: Tokens produced, and how many of them were below 0.5 probability. The
    //: count is what turns "the mean is 0.7" into "twelve characters are
    //: guesses", which a reviewer can act on.
    int tokens = 0;
    int tokens_incertos = 0;
    double latencia_ms = 0.0;
};

//: Settings for the recogniser. Defaults are the measured-good ones.
struct ConfigOcr {
    //: Path to the text model (GGUF). Empty disables OCR entirely.
    std::string modelo;
    //: Path to the vision projector (mmproj GGUF).
    std::string mmproj;
    //: The instruction. "Free OCR." is what the model's own test suite uses;
    //: "Convert the document to markdown." keeps the table structure, which is
    //: what a payment slip needs. See ocr.cpp for the measured difference.
    std::string prompt = "Convert the document to markdown.";
    //: Ceiling on generated tokens. A dense page needs more; a crop needs less.
    int max_tokens = 4096;
    //: CPU threads. 0 means "let llama decide from the machine".
    int threads = 0;
    //: Layers to offload to the GPU. 0 keeps the whole model on the CPU, which
    //: is the default because the GPU is already carrying the inference server
    //: and the embedder on this machine.
    int camadas_gpu = 0;
    //: Context window. The image consumes tokens before a single word is
    //: produced; 8k is the figure the model's own tests use.
    int contexto = 8192;
};

//: The recogniser. One instance holds a loaded model; loading costs seconds, so
//: the caller keeps it alive across pages rather than paying per call.
//:
//: Not thread-safe: mtmd encodes into its own context. A session that needs
//: concurrency uses one instance per thread, or serialises through a mutex —
//: and that choice belongs to the caller, not here.
class Ocr {
public:
    Ocr();
    ~Ocr();
    Ocr(const Ocr&) = delete;
    Ocr& operator=(const Ocr&) = delete;

    //: Loads the model and the projector. Returns false with `erro` set when
    //: either file is missing or unreadable — a caller that proceeds without
    //: OCR is making a statement about the document, and should know it.
    bool carregar(const ConfigOcr& config);

    //: True when a model is loaded and ready.
    bool pronto() const;

    //: Recognises the text in one image.
    //:
    //: `imagem` is the encoded file (PNG, JPEG, BMP) — the decoder lives in
    //: libmtmd, so a caller that already has pixels as a buffer is served by
    //: `reconhecer_pixels` instead.
    ResultadoOcr reconhecer(const std::string& imagem);

    //: Recognises a raw RGB buffer. `canais` is 3 for RGB, 4 for RGBA.
    //:
    //: This is the entry the PDF rasteriser will use: a page decompressed from
    //: the file never becomes a PNG on disk.
    ResultadoOcr reconhecer_pixels(const unsigned char* dados, int largura,
                                   int altura, int canais);

    //: The configuration in use, for logging.
    const ConfigOcr& config() const;

    //: Why `carregar()` last failed. Empty after a success. Reported instead
    //: of a generic "OCR unavailable", because "the mmproj is missing" and
    //: "this build has no libmtmd" call for different fixes.
    const std::string& erro() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

//: Whether libmtmd was compiled into this binary.
//:
//: The engine must build and run without it — OCR is an optimisation, and a
//: build without the library is a supported configuration, not a broken one.
//: Code that calls the recogniser without checking this gets a clear `erro`
//: rather than a link surprise.
bool ocr_disponivel();

//: The settings the environment asks for: WINNEX_OCR_MODELO, WINNEX_OCR_MMPROJ,
//: WINNEX_OCR_PROMPT, WINNEX_OCR_GPU_LAYERS.
//:
//: Read from the environment rather than hard-coded because the model path is a
//: deployment decision, and a demo box and a VPS do not share it.
ConfigOcr config_ocr_do_ambiente();

}  // namespace winnex

#endif  // WINNEX_OCR_HPP
