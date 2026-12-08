// anexos.cpp — the attachment registry of a conversation, with weight.
//
// WHY THIS IS SEPARATE FROM memory.cpp
// -------------------------------------
// An attachment is NOT a memory note. The difference is not of form, it is of
// provenance: a note the agent wrote, an attachment the VISITOR delivered. If
// both live in the same tier, the agent cannot tell which is which — and the
// error that causes is concrete: it treats an engineer's PDF as if it were a
// repository file, or worse, cites the attachment as a corpus source.
//
// Here the attachment has its own tier, a literal marker in the text
// (`[ANEXO]`) and a path that never falls under the working directory. Three
// redundant marks, because confusing the two is the error this module exists
// to prevent.
//
// THE MATHEMATICS IS THE ENGINE'S, NOT A NEW ONE
// ---------------------------------------
// Relevance uses exactly the formula from memory_index.cpp:
//
//     combined = lexical + kSpectralWeight * spectral        (kSpectralWeight = 1.0)
//
// Measured in the engine: lexical alone 3/8, spectral alone 2/8, summed 6/8,
// and the two are orthogonal — which is why both always run. Reimplementing
// the sum here would create a second truth about "how relevant this is", and
// the second always drifts.
//
// WHAT IS NEW: THE WEIGHT IN THE CONVERSATION
// --------------------------------
// An attachment is not worth the same on turn 1 and turn 20. The weight decays
// when the conversation sets it aside and rises when it cites it:
//
//     weight(t+1) = weight(t) * 0.85              turn does not mention
//     weight(t+1) = min(weight(t) * 1.5, 3.0)     turn mentions
//
// With 0.85 the attachment stays relevant for ~8 turns without mention and
// dominates when cited. The 3.0 ceiling stops an attachment cited ten times
// from swallowing the context the agent needs to work.
//
// Weight does NOT replace relevance: the two multiply. An attachment cited but
// irrelevant to the question stays at the back of the queue.

#include "winnex/anexos.hpp"
#include "winnex/anexo.hpp"

#include "winnex/busca.hpp"

#include <algorithm>
#include <chrono>
#include <unordered_set>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <mutex>
// `::getpid()` no prefixo temporário da rasterização. Faltava: o build
// normal compila porque outro header traz `unistd.h` transitivamente, e o
// `-fsyntax-only` do `contract.fonte_compila` (checklist) não. Um include que
// só funciona por transitividade quebra no dia em que a ordem muda.
#include <unistd.h>

#include <nlohmann/json.hpp>

#include "winnex/media.hpp"
#include "winnex/tools.hpp"
#include "winnex/hrr.hpp"
#include "winnex/memory_index.hpp"
#include "winnex/documento.hpp"
#include "winnex/ocr.hpp"
#include "winnex/http.hpp"

namespace winnex {
namespace {

// ── O VETOR DA PERGUNTA, EMBEDDADO DE VERDADE (2026-12-08) ─────────────────
//
// O DEFEITO QUE ISTO FECHA, medido: o `.wnxc` guarda `[consulta][trecho 1]…
// [trecho N]`, e `buscar_madhava` IGNORA o texto da pergunta por contrato —
// *"the query text is not used: the vector is the query"*. Ou seja: o ranking
// sai inteiro do `vetores.front()`.
//
// Para um arquivo montado POR TURNO (o caso do anexo), esse vetor é a pergunta
// daquele turno (`embed_vetores.py:1059`, `INSTRUCAO + pergunta`) e está certo.
//
// Para o CORPUS — um arquivo pré-construído uma vez — `vetores.front()` é a
// pergunta que existia no dia em que ele foi gerado. Toda pergunta, de "olis"
// a "qual a capital da França", era ranqueada contra **aquela** pergunta, e a
// resposta vinha sempre sobre rios de Goiás. Reproduzido: `winnex-code
// --vetores core/corpus.wnxc … "ola"` devolvia os rios.
//
// A correção é embeddar a pergunta AQUI, com o MESMO prefixo de instrução que
// a ingestão usa — o vetor só é comparável se o prefixo for o mesmo, e é por
// isso que a constante vem copiada com a origem citada em vez de inventada.
//
// A QUEDA É DECLARADA, NÃO SILENCIOSA: sem encoder, devolve vazio e o chamador
// usa o vetor do arquivo — o comportamento anterior — e diz isso no `[diag]`.
// Um fallback que ninguém vê é a forma que esta árvore mais corrigiu.
std::vector<float> vetor_da_pergunta(const std::string& pergunta) {
    if (pergunta.empty()) return {};
    const char* url = std::getenv("WINNEX_EMBED_URL");
    if (url == nullptr || *url == '\0') return {};

    // IDÊNTICO a `gateway/embed_vetores.py:320` — o prefixo vai só no lado da
    // consulta, e trocar uma palavra aqui desloca o vetor de espaço.
    static const char* kInstrucao =
        "Instruct: Given a query, retrieve passages that answer it.\nQuery: ";

    std::string texto = kInstrucao;
    texto += pergunta;

    std::string corpo = "{\"input\":[\"";
    for (const unsigned char c : texto) {
        if (c == '"' || c == '\\') { corpo += '\\'; corpo += static_cast<char>(c); }
        else if (c == '\n') corpo += "\\n";
        else if (c < 0x20) { /* fora de controle */ }
        else corpo += static_cast<char>(c);
    }
    corpo += "\"],\"model\":\"embedding\"}";

    std::string base = url;
    if (base.size() >= 3 && base.compare(base.size() - 3, 3, "/v1") == 0) {
        base.erase(base.size() - 3);   // `/v1/v1/embeddings` é o defeito de URL
    }
    while (!base.empty() && base.back() == '/') base.pop_back();

    try {
        const auto resposta = winnex::post(base + "/v1/embeddings", corpo,
                                           Headers{{"content-type", "application/json"}},
                                           120);
        if (resposta.status != 200) return {};
        const auto j = nlohmann::json::parse(resposta.body, nullptr, false);
        if (j.is_discarded() || !j.contains("data") || !j["data"].is_array() ||
            j["data"].empty()) {
            return {};
        }
        const auto& emb = j["data"][0]["embedding"];
        if (!emb.is_array() || emb.empty()) return {};
        std::vector<float> v;
        v.reserve(emb.size());
        double soma = 0.0;
        for (const auto& x : emb) {
            if (!x.is_number()) return {};
            const float f = x.get<float>();
            v.push_back(f);
            soma += static_cast<double>(f) * static_cast<double>(f);
        }
        // O contrato do Madhava é norma 1 (`normalize_input = false` lá, e o
        // bound assume isso). O sg-core já devolve normalizado; normalizar de
        // novo aqui é barato e torna o vetor correto mesmo que a rota mude.
        if (soma > 0.0) {
            const float inv = static_cast<float>(1.0 / std::sqrt(soma));
            for (auto& f : v) f *= inv;
        }
        return v;
    } catch (const std::exception&) {
        return {};
    }
}

// VALID UTF-8 OR NOTHING.
//
// nlohmann::json::dump() THROWS on invalid UTF-8 — it does not replace, it
// aborts. Measured 2026-11-16: a PDF whose extracted text carried a stray
// 0xE2 byte made the whole engine die with
// `json.exception.type_error.316`, after the agent had already read the file.
// The visitor saw an empty answer and no error.
//
// The engine already had this fix in one place (main.cpp sanitises the result
// envelope for the same reason, and says so). It was missing here: the
// registry serialised whatever `pdftotext` handed over.
//
// The rule is the one the streaming reader uses: include a byte when it starts
// or continues a valid UTF-8 sequence, drop it otherwise. Truncation is not
// acceptable — a stray byte must not cost the rest of the text.
std::string utf8_validado(const std::string& entrada) {
    std::string out;
    out.reserve(entrada.size());
    std::size_t i = 0;
    while (i < entrada.size()) {
        const unsigned char c = static_cast<unsigned char>(entrada[i]);
        std::size_t extra = 0;
        if (c < 0x80) extra = 0;
        else if ((c & 0xE0) == 0xC0) extra = 1;
        else if ((c & 0xF0) == 0xE0) extra = 2;
        else if ((c & 0xF8) == 0xF0) extra = 3;
        else { i++; continue; }                     // not a UTF-8 lead byte

        bool ok = (i + extra) < entrada.size();
        for (std::size_t k = 1; ok && k <= extra; k++) {
            const unsigned char cc = static_cast<unsigned char>(entrada[i + k]);
            if ((cc & 0xC0) != 0x80) ok = false;    // not a continuation byte
        }
        if (ok) {
            out.append(entrada, i, extra + 1);
            i += extra + 1;
        } else {
            i++;                                     // drop the bad lead byte
        }
    }
    return out;
}

//: Share of characters in the Unicode Private Use Area.
//:
//: A font that carries no Unicode map puts its glyphs there. Text extracted
//: from such a PDF is a picture of words: the character count is high, the
//: alphanumeric share can be high, and no string matches because every letter
//: is an unassigned code point.
double proporcao_pua(const std::string& texto) {
    if (texto.empty()) return 0.0;
    // Count code points, not bytes: a PUA character is three bytes in UTF-8 and
    // counting bytes would inflate the share.
    std::size_t pontos = 0;
    std::size_t pua = 0;
    for (std::size_t i = 0; i < texto.size();) {
        const unsigned char c = static_cast<unsigned char>(texto[i]);
        std::size_t extra = 0;
        unsigned int cp = c;
        if (c < 0x80) extra = 0;
        else if ((c & 0xE0) == 0xC0) { extra = 1; cp = c & 0x1F; }
        else if ((c & 0xF0) == 0xE0) { extra = 2; cp = c & 0x0F; }
        else if ((c & 0xF8) == 0xF0) { extra = 3; cp = c & 0x07; }
        else { i++; continue; }
        if (i + extra >= texto.size()) break;
        for (std::size_t k = 1; k <= extra; k++) {
            cp = (cp << 6) | (static_cast<unsigned char>(texto[i + k]) & 0x3F);
        }
        pontos++;
        if (cp >= 0xE000 && cp <= 0xF8FF) pua++;
        i += extra + 1;
    }
    if (pontos == 0) return 0.0;
    return static_cast<double>(pua) / static_cast<double>(pontos);
}

//: Recognise the text in a PDF that has no usable text layer.
//:
//: THE RECOGNISER RUNS IN THIS PROCESS. It used to shell out to `tesseract` or
//: `ocrmypdf`, which has three problems this engine cannot afford:
//:
//:   1. They are not installed here, so the path never ran. Measured
//:      2026-11-16: `command -v tesseract` failed, `ocrmypdf` failed, and every
//:      unreadable document came back `extracao = "ilegivel"`.
//:   2. A subprocess can only return TEXT. The per-token probability — the
//:      number that becomes the document's confidence, and therefore the radius
//:      of the ball the retrieval bound needs — cannot cross a pipe.
//:   3. `tesseract` segments characters and attaches a language model
//:      afterwards. A table stops being a table. The recogniser linked here
//:      reads pixels and text in one pass, so the cells stay in their rows.
//:
//: Rasterisation still needs a rasteriser, and `pdftoppm` (poppler) is the one
//: available. That is the only external program left in the path, and it
//: produces pixels, not text.
//:
//: Returns empty when recognition is unavailable or produced nothing, and the
//: caller records `ilegivel` rather than presenting a 3-character text layer as
//: the document.
std::string texto_por_ocr(const std::string& caminho, const std::string& media_type,
                            int pagina_de = 0, int pagina_ate = 0) {
    if (media_type != "application/pdf") return "";
    if (!ocr_disponivel()) return "";

    const ConfigOcr config = config_ocr_do_ambiente();
    if (config.modelo.empty() || config.mmproj.empty()) return "";

    // ONE RECOGNITION AT A TIME, PER PROCESS.
    //
    // `ocr.hpp:103` says the recogniser is NOT thread-safe and that serialising
    // "belongs to the caller, not here" — and THIS is the caller, which did not
    // serialise. Two threads calling `reconhecer` on separate instances both
    // enter mtmd, and each allocates its own ~1 GB compute buffer.
    //
    // WHY A SEAT AND NOT JUST A LOCK: the cost is not the contention, it is the
    // MEMORY the concurrency forces llama.cpp to allocate. `ocr.cpp` records
    // the measurement in its own header:
    //
    //     threads=8    15,3 s
    //     threads=14   14,0 s
    //     threads=28   400 s   <- "timed out; and the gateway runs up to 4 in parallel"
    //
    // Four of those at once, each with a 1 GB buffer, is exactly the 400 s case.
    // The lock alone would serialise the CALLS but still allow several model
    // instances resident; the seat is what keeps one model and one buffer alive
    // at a time.
    //
    // DOES NOT REACH ACROSS PROCESSES. Each engine run is its own process, so a
    // gateway that starts four turns at once still gets four recognitions. A
    // `flock` would close that, but it would also make a busy engine BLOCK on
    // another turn's OCR with no way to report progress — and the gateway
    // already caps concurrent turns. Recorded as a known limit rather than
    // guessed at.
    static std::mutex vaga;
    std::lock_guard<std::mutex> ocupada(vaga);

    auto escapar = [](const std::string& s) {
        std::string out = "'";
        for (char c : s) { if (c == '\'') out += "'\\''"; else out += c; }
        out += "'";
        return out;
    };

    // Rasterise every page at 300 dpi. Below that the small print of a form —
    // a reference number, a tax code — stops being legible to any model.
    const std::string prefixo = "/tmp/winnex-pg-" + std::to_string(::getpid());
    // ── O INTERVALO VAI PARA O `pdftoppm`, E NÃO PARA UM CORTE DEPOIS ──
    //
    // Rasterizar o documento inteiro e reconhecer só as páginas pedidas
    // pagaria o custo que o intervalo existe para evitar: 8 páginas a 300
    // dpi são 8 PNGs de ~2 MB no /tmp, escritos e depois jogados fora.
    // `-f`/`-l` fazem o poppler parar de renderizar onde o chamador
    // mandou. MEDIDO 2026-12-04: o intervalo não muda o tempo POR página
    // (~20 s), muda quantas páginas existem — que é o eixo do problema.
    std::string faixa;
    if (pagina_de > 0) {
        faixa = " -f " + std::to_string(pagina_de);
        // Sem `-l`, o poppler vai do começo até o fim do documento. O
        // intervalo do chamador é fechado por desenho; uma página acima
        // dela é trabalho pago e jogado fora.
        faixa += " -l " + std::to_string(pagina_ate >= pagina_de ? pagina_ate
                                                                 : pagina_de);
    }
    const auto r = run_command("pdftoppm -r 300 -png" + faixa + " " +
                                   escapar(caminho) + " " + escapar(prefixo),
                               "/", 300, 4096);
    if (r.exit_code != 0) return "";

    const auto lista = run_command("ls " + escapar(prefixo) + "-*.png 2>/dev/null",
                                   "/", 10, 8192).text;
    if (lista.empty()) return "";

    // The model loads once for the whole document, not once per page: loading
    // is seconds and a page is a few, so a per-page load would dominate.
    Ocr ocr;
    if (!ocr.carregar(config)) {
        std::istringstream limpeza(lista);
        std::string p;
        while (std::getline(limpeza, p)) if (!p.empty()) std::remove(p.c_str());
        return "";
    }

    std::string tudo;
    std::istringstream fluxo(lista);
    std::string pagina;
    while (std::getline(fluxo, pagina)) {
        if (pagina.empty()) continue;
        const ResultadoOcr rec = ocr.reconhecer(pagina);
        if (rec.ok && !rec.texto.empty()) {
            if (!tudo.empty()) tudo += "\n";
            tudo += rec.texto;
        }
        std::remove(pagina.c_str());
    }
    return tudo;
}



}  // namespace

//: O texto como UTF-8 válido, para quem está FORA deste arquivo.
//:
//: ── POR QUE UM ENVOLTÓRIO, E NÃO A FUNÇÃO DIRETO ───────────────────────
//:
//: `utf8_validado` mora no anônimo acima, e isso é correto: ela nasceu para o
//: único chamador que existia, `RegistroAnexos::adicionar`, neste arquivo. A
//: rota `--extrair-texto-json` (2026-12-04) passou a devolver o texto dentro de
//: um JSON e precisa da MESMA limpeza — sem ela, um byte inválido vira U+FFFD
//: no `dump` com `error_handler_t::replace` ou mata o processo sem ele.
//:
//: Tirá-la do anônimo mexeria na estrutura do arquivo inteiro; reescrever a
//: regra no outro arquivo daria duas cópias que divergem no primeiro caso que
//: uma trata e a outra não. O envoltório é a terceira opção, e é a que esta
//: árvore já usa para `texto_extraido` (ver a declaração antecipada na linha
//: 429): uma função pública pequena, que delega à implementação interna.
//:
//: `anexos_cli.hpp` declara esta, e não a de dentro.
std::string utf8_validado_publico(const std::string& entrada) {
    return utf8_validado(entrada);
}

namespace fs = std::filesystem;

// The same parameters memory_index.cpp uses. Copied on purpose: if the engine
// ever adjusts the spectral weight, the test that compares the two reports the
// divergence instead of leaving it silent.
constexpr int kDimsEspectral = 256;

// Words for the lexical term. The rule is the same as memory_index.cpp:
// lowercase, and a shared prefix of 4+ characters counts as the same word.
std::vector<std::string> palavras_de(const std::string& texto) {
    std::vector<std::string> saida;
    std::string atual;
    for (char c : texto) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (std::isalnum(u) || c == '_') {
            atual.push_back(static_cast<char>(std::tolower(u)));
        } else if (!atual.empty()) {
            if (atual.size() >= 2) saida.push_back(atual);
            atual.clear();
        }
    }
    if (atual.size() >= 2) saida.push_back(atual);
    return saida;
}

bool mesma_palavra(const std::string& a, const std::string& b) {
    if (a == b) return true;
    const std::size_t minimo = 4;
    if (a.size() < minimo || b.size() < minimo) return false;
    const std::size_t n = std::min(a.size(), b.size());
    return a.compare(0, n, b, 0, n) == 0;
}

// EMPTY WORDS DO NOT COUNT.
//
// Measured 2026-11-16: the question "qual o publico da carta para
// investidores?" scored 0.17 for BOTH PDFs, because the only match was
// "para" — a preposition. Relevance distinguished nothing, and the weight became
// the only thing deciding the order.
//
// The engine has the same issue in memory_index.cpp, but there the corpus is
// short notes and the effect is smaller. Here, with documents of thousands of
// words, a preposition matches almost everything — and the signal becomes noise.
bool palavra_vazia(const std::string& w) {
    static const std::unordered_set<std::string> vazias = {
        "a", "o", "as", "os", "de", "da", "do", "das", "dos", "em", "no", "na",
        "nos", "nas", "por", "para", "que", "qual", "quais", "com", "sem",
        "um", "uma", "uns", "umas", "e", "ou", "se", "ao", "aos", "the", "of",
        "and", "or", "to", "in", "on", "at", "for", "with", "is", "are", "was",
        "this", "that", "it", "as", "be", "by", "an", "me", "my", "your",
    };
    return vazias.count(w) != 0;
}

double pontuacao_lexical(const std::vector<std::string>& consulta,
                         const std::string& texto) {
    if (consulta.empty()) return 0.0;
    const auto alvo = palavras_de(texto);
    if (alvo.empty()) return 0.0;

    // The fraction is over the USEFUL words of the question. Dividing by the total
    // would punish every question for having an article.
    std::size_t uteis = 0;
    std::size_t achadas = 0;
    for (const auto& q : consulta) {
        if (palavra_vazia(q)) continue;
        uteis++;
        for (const auto& w : alvo) {
            if (mesma_palavra(q, w)) { achadas++; break; }
        }
    }
    if (uteis == 0) return 0.0;
    return static_cast<double>(achadas) / static_cast<double>(uteis);
}

// Does the question mention this attachment? Three signals, strongest first:
// o nome do arquivo, o tipo, ou a palavra "anexo"/"arquivo".
bool pergunta_menciona(const std::string& pergunta, const AnexoRegistro& anexo) {
    const auto q = palavras_de(pergunta);
    if (q.empty()) return false;
    for (const auto& w : palavras_de(anexo.nome)) {
        if (w.size() < 3) continue;
        for (const auto& t : q) if (mesma_palavra(w, t)) return true;
    }
    for (const auto& palavra : {"anexo", "anexos", "arquivo", "arquivos",
                                "pdf", "planilha", "imagem", "documento"}) {
        for (const auto& t : q) if (mesma_palavra(palavra, t)) return true;
    }
    return false;
}


// ─────────────────────────────────────────────────────────────────────────
// THE FILE'S SEMANTICS — extracted from the CONTENT, not the name.
// ─────────────────────────────────────────────────────────────────────────
// The first version used `name + media_type` as the attachment's representation.
// For a PDF that gives "Clenio_Fund-3-4-2.pdf application/pdf" — zero
// semantics. The relevance search had nothing to compare, and the weight became
// the only thing deciding the order: a dumb structure.
//
// Here the file is READ. Each format has the extractor the engine already has at hand:
//
//   PDF      pdftotext -layout   (respects the drawing layout; without -layout
//                                 the dimensions become a soup of numbers)
//   images   no OCR in the engine; uses the name, the dimensions and the type
//   ZIP      entry listing — "what is inside" is the semantics
//   text     the content itself
//   binary   `file` + `strings` — identification and whatever is legible
//
// WHAT DOES NOT GO IN, AND WHY
// --------------------------
// Only the START of the content: 64 KB of extracted text. A 300-page PDF does not
// fit in the spectral vector or the prompt, and the first pages are the ones
// that describe the document (title block, heading, index). The limit is stated in the fact,
// so the agent knows there is more.
// ---------------------------------------------------------------------------
// THE EXTRACTION CACHE — extract once, recognise forever
// ---------------------------------------------------------------------------
// WHY THIS EXISTS
// ---------------
// Extracting a document is expensive: `pdftotext` on a 300-page PDF, OCR on a
// scan, `unzip -l` on an archive. Measured 2026-11-17: a 21 MB attachment took
// ~30 minutes to chunk and embed. Doing that twice for the same bytes is work
// nobody asked for.
//
// The identity is the CONTENT, not the path. A file copied to another name, a
// directory moved, a re-download of the same document — all resolve to the same
// sha256 and reuse the extraction. A file whose content CHANGED has a different
// hash, and is extracted again: the cache can never serve a stale answer, which
// is the only failure mode that matters.
//
// WHAT IS RECORDED, AND WHY EACH FIELD
// ------------------------------------
//   sha256    the identity. Two files with the same bytes are the same document.
//   bytes     the size. A cheap cross-check: a hash collision is unlikely, a
//             hash-plus-size collision is not worth defending against.
//   mtime     when the content was last written, for the human reading the log.
//             It is NOT part of the identity — copying a file changes mtime and
//             must not invalidate the cache.
//   media_type  what the extractor decided, so the log explains the result.
//   extracao  HOW the text was obtained ("texto", "ocr", "ilegivel"). Text from
//             a PDF layer and text from OCR have different failure modes, and a
//             cache entry that lost this would silently launder a scan into a
//             layer read.
//   texto     the extraction itself, capped at the same 64 KB the prompt uses.
//
// WHERE IT LIVES
// --------------
// `<user cache>/winnex-code/extracao.jsonl`, append-only, one line per
// extraction. Append-only because two sessions may extract at once: a rewrite
// would lose whichever finished first. Reading takes the LAST line per sha256,
// so a re-extraction after a cached failure is a new fact, not a duplicate.

// Forward declaration OUTSIDE the anonymous namespace: the definition below has
// external linkage, and a declaration inside the anonymous one would name a
// different function — the link failed exactly that way.
std::string texto_extraido(const std::string& caminho, const std::string& media_type,
                           std::size_t limite);

namespace {

std::string cache_path() {
    if (const char* explicit_path = std::getenv("WNNEX_EXTRACAO_CACHE");
        explicit_path && *explicit_path) {
        return explicit_path;
    }
    const char* xdg = std::getenv("XDG_CACHE_HOME");
    std::string base;
    if (xdg && *xdg) {
        base = std::string(xdg) + "/winnex-code";
    } else if (const char* home = std::getenv("HOME"); home && *home) {
        base = std::string(home) + "/.cache/winnex-code";
    } else {
        // No home and no XDG: the cache is a convenience, and refusing to run
        // because it cannot be written would be worse than running without it.
        return "";
    }
    std::error_code ec;
    fs::create_directories(base, ec);
    return base + "/extracao.jsonl";
}

struct EntradaCache {
    std::string sha256;
    std::size_t bytes = 0;
    std::string media_type;
    std::string extracao;
    std::string texto;
    long long mtime = 0;
};

// Read once per process. The cache is append-only and small (one line per
// document already seen), so loading it whole costs less than opening and
// seeking for each attachment.
const std::unordered_map<std::string, EntradaCache>& cache_em_memoria() {
    static std::unordered_map<std::string, EntradaCache> mapa;
    static bool carregado = false;
    if (carregado) return mapa;
    carregado = true;

    const std::string caminho = cache_path();
    if (caminho.empty()) return mapa;
    std::ifstream entrada(caminho);
    if (!entrada) return mapa;

    std::string linha;
    while (std::getline(entrada, linha)) {
        if (linha.empty()) continue;
        const auto j = nlohmann::json::parse(linha, nullptr, false);
        if (j.is_discarded() || !j.is_object()) continue;
        EntradaCache e;
        e.sha256 = j.value("sha256", "");
        e.bytes = j.value("bytes", std::size_t{0});
        e.media_type = j.value("media_type", "");
        e.extracao = j.value("extracao", "texto");
        e.texto = j.value("texto", "");
        e.mtime = j.value("mtime", 0LL);
        if (!e.sha256.empty()) mapa[e.sha256] = std::move(e);
    }
    return mapa;
}

void gravar_cache(const EntradaCache& e) {
    const std::string caminho = cache_path();
    if (caminho.empty()) return;
    nlohmann::json j = {
        {"sha256", e.sha256},
        {"bytes", e.bytes},
        {"mtime", e.mtime},
        {"media_type", e.media_type},
        {"extracao", e.extracao},
        {"texto", e.texto},
    };
    std::ofstream saida(caminho, std::ios::app);
    if (!saida) return;
    saida << j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)
          << "\n";
    // The in-process map has to see it too, or a second attachment with the
    // same bytes in the same run would extract again.
    const_cast<std::unordered_map<std::string, EntradaCache>&>(cache_em_memoria())[e.sha256] = e;
}

std::string hex_do_arquivo(const std::string& caminho, std::size_t limite) {
    std::ifstream entrada(caminho, std::ios::binary);
    if (!entrada) return "";
    std::string bytes((std::istreambuf_iterator<char>(entrada)),
                      std::istreambuf_iterator<char>());
    if (bytes.size() > limite) bytes.resize(limite);
    return hex_sha256(bytes);
}

//: Verdadeiro quando o texto do cache e' maior do que o pedido pede.
//:
//: Existe porque o cache guarda a extracao no limite da PRIMEIRA leitura, e a
//: primeira leitura de um processo e' a do registro de anexos (64 KiB). Sem
//: esta comparacao, um pedido de 12.000 recebia 65.570 — o cache respondendo
//: com o tamanho que nao e' o da pergunta.
bool texto_cache_maior_que(const std::string& texto, std::size_t limite) {
    return limite > 0 && texto.size() > limite;
}

}  // namespace

//: How much of a document's text goes into the prompt.
//:
//: See the header for why this is not the same number as the extraction
//: ceiling. `getenv` is read once: a value that changed between two ítems of
//: the same prompt would make the same request produce different prompts.
std::size_t orcamento_texto_anexo(std::size_t padrao) {
    static const bool configurado = std::getenv("WINNEX_ANEXO_ORCAMENTO") != nullptr;
    // ── ESTE `static` É O DEFEITO QUE A SONDA PEGOU ──────────────────────
    //
    // Ela estava `static const`, isto é: inicializada UMA vez, na primeira
    // chamada do processo. E a primeira chamada deste processo não é a do
    // pedido — é a do `RegistroAnexos::load()`, que preenche
    // `texto_extraido` e por isso passa pela extração antes de qualquer
    // prompt ser montado. O valor ficava preso ao que a variável valia nesse
    // instante.
    //
    // MEDIDO 2026-11-23, com `WINNEX_ANEXO_ORCAMENTO` mudando entre
    // chamadas no MESMO processo:
    //
    //   o valor da variável ao ler      47, 64 etc  ->  devolvia sempre 65536
    //
    // Um valor de ambiente é consultado quando se pergunta, não quando o
    // processo nasce — `getenv` custa nanossegundos. Tirar o `static` é a
    // correção; manter a checagem de "não configurado" continua valendo.
    const char* v = std::getenv("WINNEX_ANEXO_ORCAMENTO");
    // ── SEM A VARIÁVEL, O PADRÃO É 12.000, NÃO `padrao` ──────────────────
    //
    // Os dois chamadores passam como `padrao` justamente o número que a
    // variável existe para reduzir: `main.cpp` passa 64 KiB (o teto da
    // EXTRAÇÃO) e `media.cpp` passa o tamanho do arquivo. Devolver `padrao`
    // quando a variável está ausente fazia a função não fazer nada no caso
    // normal — medido 2026-11-23: o motor mandou `text extracted (65536
    // bytes)` para um sg-core que comporta ~4.000 posições.
    //
    // O padrão tem de ser o número do produto. O `min` com `padrao` continua:
    // um PDF de 40 KB com orçamento de 64 KB não deve prometer texto que a
    // extração não produziu.
    //
    // ── 12.000 É UM NÚMERO PROVISÓRIO, E O §23 DIZ POR QUÊ ───────────────
    //
    // MEDIDO 2026-11-24: um livro de 260.553 chars entrou como 12.000 (4,6%,
    // ~6 de 140 páginas) e o modelo respondeu que o documento "está truncado
    // nas primeiras páginas". Ele estava certo sobre o que recebeu.
    //
    // A correção NÃO é aumentar este número — é parar de mandar o documento
    // como texto corrido e passar a recuperar por ÂNCORA (§23). O orçamento
    // continua existindo para o caso de prompt único, mas deixa de ser o
    // mecanismo principal de leitura de documento.
    // ── O ORÇAMENTO DEIXOU DE SER UM NÚMERO FIXO (2026-11-25) ─────────────
    //
    // Era 12.000. MEDIDO no `bench_conhecimento_v2.py` (28.638 bytes):
    //
    //     bench_conhecimento_v2.py: text truncated to 12000 of 27442 bytes
    //
    // O modelo leu 44% do arquivo e respondeu sobre ele. A pergunta era
    // "observe a resposta e a análise" — e a análise externa que ele produziu
    // omitiu exatamente as limitações do código, que ficam no fim do arquivo.
    // Não foi o modelo que falhou: o material não chegou.
    //
    // O SG-CORE COMPORTA 17.036 TOKENS NESTA PLACA (ele mesmo responde o
    // número quando recusa). O arquivo inteiro custa ~9.200 tokens — 3,1
    // chars/token, medido no prompt de 5.754 tok com 12.000 bytes. Ou seja:
    // o truncamento estava TRÊS VEZES Abaixo do que o sistema aguenta.
    //
    // ── O NÚMERO AGORA VEM DO CONTEXTO, NÃO DA INTUIÇÃO ─────────────────
    //
    // `WINNEX_CTX_TOKENS` é o que o gateway leu de `kv_positions_que_cabem`
    // quando subiu. O orçamento é o que sobra depois do prompt de sistema e
    // de uma folga para a RESPOSTA — porque um documento que ocupa a janela
    // inteira não deixa espaço para responder sobre ele, e "entrou inteiro,
    // e o modelo não conseguiu falar" é um resultado pior que "entrou
    // 60% e o modelo respondeu".
    //
    // Sem a variável, 12.000 continua valendo: é o valor medido como seguro
    // quando o contexto é desconhecido, e a §37 registra por quê.
    constexpr std::size_t kPadraoDoProduto = 12000;
    constexpr int kTokensDoSistema = 1900;   // medido, serve.cpp
    constexpr int kTokensDeResposta = 2048;  // folga para a resposta
    constexpr int kTokensMinimos = 512;      // abaixo disto, não vale a pena
    //: 3,1 caracteres por token: medido neste produto (12.000 bytes ->
    //: ~3.854 tokens). Redondo para baixo, que subestima o orçamento — o
    //: lado seguro do erro.
    constexpr double kCharsPorToken = 3.0;
    auto orcamento_do_contexto = [] () -> std::size_t {
        const char* ctx = std::getenv("WINNEX_CTX_TOKENS");
        if (ctx == nullptr || *ctx == '\0') return kPadraoDoProduto;
        const long total = std::strtol(ctx, nullptr, 10);
        if (total <= 0) return kPadraoDoProduto;
        const long livre = total - kTokensDoSistema - kTokensDeResposta;
        if (livre < kTokensMinimos) return kPadraoDoProduto;
        return static_cast<std::size_t>(static_cast<double>(livre) * kCharsPorToken);
    };
    // ── `limitar` É O TETO, E NÃO O TAMANHO DO ARQUIVO ───────────────────
    //
    // `padrao` é o que o CHAMADOR passa: `main.cpp` passa 64 KiB (o teto da
    // extração) e `media.cpp` passa `bytes.size()` — o TAMANHO DO ARQUIVO.
    //
    // Para um PDF de 54 MB, `padrao` = 54 MB. O `min(quer, padrao)` devolvia
    // `quer` sempre, e `quer` é o orçamento do contexto (46.188 com 19.344
    // tokens). Então funcionava — por acidente: o `min` com um número
    // gigante é o próprio `quer`.
    //
    // MEDIDO 2026-11-25, no log do demo: `text truncated to 39264 bytes`. O
    // número é o orçamento de uma execução ANTERIOR (contexto 17.036), não um
    // `min` com 54 MB. O que ele mostra é outra coisa: o serviço rodava um
    // binário velho — os dois `winnex-code` tinham hashes diferentes.
    //
    // A semântica, agora explícita: `padrao` é um TETO, e o orçamento é o
    // menor entre o que se quer e o teto. Um teto de 54 MB não limita nada,
    // e é o chamador que decide se ele faz sentido.
    auto limitar = [padrao](std::size_t quer) {
        return quer < padrao ? quer : padrao;
    };
    if (!configurado || v == nullptr) return limitar(orcamento_do_contexto());
    char* fim = nullptr;
    const long long n = std::strtoll(v, &fim, 10);
    if (fim == v || n < 0) return limitar(orcamento_do_contexto());
    // Zero é válido e significa "sem orçamento": devolve o teto da extração,
    // que é o comportamento anterior à correção.
    if (n == 0) return padrao;
    return limitar(static_cast<std::size_t>(n));
}

//: The extraction of a document, cached by content.
//:
//: Returns the same text the extractor would produce, without running it when
//: the bytes were seen before. `extracao` receives HOW the text was obtained.
std::string texto_extraido_cacheado(const std::string& caminho,
                                    const std::string& media_type,
                                    std::string* extracao,
                                    std::size_t limite) {
    std::error_code ec;
    const auto tamanho = fs::file_size(caminho, ec);
    const std::size_t bytes = ec ? 0 : static_cast<std::size_t>(tamanho);
    // A very large file is hashed over its first 4 MB only: the hash is an
    // identity for the CACHE, and hashing 20 MB twice to save an extraction
    // that reads 64 KB would be trading the wrong cost.
    const std::string sha = hex_do_arquivo(caminho, 4u << 20);

    if (!sha.empty()) {
        const auto& mapa = cache_em_memoria();
        const auto achado = mapa.find(sha);
        if (achado != mapa.end() && achado->second.bytes == bytes) {
            if (extracao) *extracao = achado->second.extracao;
            // ── O CACHE GUARDA ATÉ 64 KiB; O PEDIDO PODE PEDIR MENOS ─────
            //
            // A entrada é gravada com o limite da PRIMEIRA extração, e a
            // primeira extração deste processo é a do registro de anexos —
            // que pede o texto inteiro (64 KiB) para guardar. O `Read` e o
            // prompt, que pedem menos, recebiam o texto do cache no tamanho
            // em que ele foi gravado.
            //
            // MEDIDO 2026-11-23: com `WINNEX_ANEXO_ORCAMENTO=4000`, o bloco
            // do PDF continuou saindo com 65.570 bytes, porque o registro o
            // extraiu primeiro e o prompt leu a entrada inteira do cache.
            // O corte pertence ao CHAMADOR, não ao cache.
            if (texto_cache_maior_que(achado->second.texto, limite)) {
                return achado->second.texto.substr(0, limite);
            }
            // ── O CACHE PODE SER MENOR QUE O PEDIDO, E ISSO É O DEFEITO ──
            //
            // A primeira extração deste processo é a do registro de anexos, que
            // pede 64 KiB; a ingestão pede o documento inteiro. Servir a
            // entrada cortada a um chamador que pediu mais devolvia 28% do
            // livro com ar de sucesso — o mesmo defeito do teto, agora escondido
            // atrás do cache.
            //
            // MEDIDO 2026-11-23: `--extrair-texto` continuou devolvendo 65.571
            // chars depois de a função passar a pedir 32 MB, porque o cache
            // tinha a entrada curta gravada pela leitura anterior.
            if (limite > achado->second.texto.size() && limite > (64u << 10)) {
                // cai para a extração completa abaixo
            } else {
                return achado->second.texto;
            }
        }
    }

    const std::string texto = texto_extraido(caminho, media_type, limite);

    // A FRESH EXTRACTION ALSO SAYS HOW IT WAS DONE.
    //
    // MEASURED 2026-11-18: the field was only filled on a cache hit. On the
    // first read of any document it came back empty, and the `Read` answer said
    // "(extraction: )" — a label with no value, which is worse than none
    // because it looks like data. `texto_extraido` returns empty text when it
    // could not read the file, so empty here means "ilegivel".
    if (extracao && extracao->empty()) {
        *extracao = texto.empty() ? "ilegivel" : "texto";
    }

    if (!sha.empty()) {
        EntradaCache e;
        e.sha256 = sha;
        e.bytes = bytes;
        e.media_type = media_type;
        e.extracao = (extracao && !extracao->empty()) ? *extracao : "texto";
        e.texto = texto;
        // `last_write_time` counts from the FILE CLOCK's epoch, which is not
        // the Unix epoch on every platform: in libstdc++ it is the time since
        // 1970 MINUS an offset, and subtracting `file_clock::now()` is what
        // converts it. MEASURED 2026-11-17: without this arithmetic the field
        // came out negative (-4642896971), and a log with an impossible date is
        // useless for comparing.
        const auto quando = fs::last_write_time(caminho, ec);
        e.mtime = 0;
        if (!ec) {
            const auto desde_unix =
                std::chrono::duration_cast<std::chrono::seconds>(
                    quando - fs::file_time_type::clock::now()
                    + std::chrono::system_clock::now().time_since_epoch())
                    .count();
            e.mtime = static_cast<long long>(desde_unix);
        }
        gravar_cache(e);
    }
    return texto;
}

//: O texto do documento INTEIRO, para o indice — nunca para o prompt.
//:
//: MEDIDO 2026-11-23: `texto_extraido_cacheado` para em 64 KiB, e esse teto
//: estava fazendo dois trabalhos ao mesmo tempo. Para o PROMPT ele esta'
//: certo — um modelo de 4B tem ~4.000 posicoes. Para o INDICE DE MEMORIA ele
//: estava em silencio errado: um livro de 140 paginas extraia 65.537 de
//: 260.552 chars, e a ingestao vetorizava 28% do livro enquanto nada dizia
//: isso ao admin.
//:
//: A correcao e' de CONTRATO, nao de constante: o prompt passa o orcamento
//: que quer, e a ingestao pede o documento. Aumentar o teto de todo mundo
//: teria trazido o defeito de volta pelo outro lado.
std::string texto_extraido_integral(const std::string& caminho,
                                    const std::string& media_type,
                                    std::string* extracao,
                                    std::size_t limite) {
    return texto_extraido_cacheado(caminho, media_type, extracao, limite);
}

//: How many pages the PDF declares. `pdfinfo` is the cheapest reader that
//: answers this without extracting a byte.
int paginas_do_pdf(const std::string& caminho) {
    auto escapar = [](const std::string& s) {
        std::string out = "'";
        for (char c : s) {
            if (c == '\'') out += "'\\''";
            else out += c;
        }
        out += "'";
        return out;
    };
    const auto saida = run_command("pdfinfo " + escapar(caminho) + " 2>/dev/null", "/", 20,
                                   4096);
    if (saida.exit_code != 0) return 0;
    const std::size_t pos = saida.text.find("Pages:");
    if (pos == std::string::npos) return 0;
    std::size_t i = pos + 6;
    while (i < saida.text.size() && (saida.text[i] == ' ' || saida.text[i] == '\t')) ++i;
    int n = 0;
    while (i < saida.text.size() && std::isdigit(static_cast<unsigned char>(saida.text[i]))) {
        n = n * 10 + (saida.text[i] - '0');
        ++i;
    }
    return n;
}

//: O texto de UMA pagina do PDF.
//:
//: POR QUE ESTA FUNCAO EXISTE: `texto_extraido_cacheado` para no teto de
//: EXTRACAO (64 KiB), e um livro de 140 paginas tem 238 KB de texto. Tudo
//: depois da pagina 41 nao existia para ferramenta nenhuma -- e foi por isso
//: que o visitante perguntou "resumo da pagina 82" e o modelo respondeu que a
//: pagina nao estava no texto extraido. Ele estava certo.
//:
//: `pagina` e' 1-based. Pagina 0, negativa ou alem do fim devolve VAZIO em vez
//: de cair na primeira ou na ultima: responder com a pagina errada e' o
//: defeito que esta funcao existe para evitar.
std::string texto_da_pagina(const std::string& caminho, int pagina,
                            std::size_t limite) {
    if (pagina <= 0) return "";
    auto escapar = [](const std::string& s) {
        std::string out = "'";
        for (char c : s) {
            if (c == '\'') out += "'\\''";
            else out += c;
        }
        out += "'";
        return out;
    };
    const std::string citado = escapar(caminho);
    // `-f N -l N` le SO' a pagina pedida: um livro de 140 paginas custa o de
    // uma pagina, e o `pdftotext` nao paga o arquivo inteiro para servir uma.
    const std::string faixa = std::to_string(pagina);
    auto rodar = [&](const std::string& comando) -> std::string {
        const auto saida = run_command(comando + " 2>/dev/null", "/", 20, limite);
        if (saida.exit_code != 0) return "";
        return saida.text;
    };
    std::string texto =
        rodar("pdftotext -layout -f " + faixa + " -l " + faixa + " " + citado + " -");
    if (texto.empty()) {
        texto = rodar("pdftotext -f " + faixa + " -l " + faixa + " " + citado + " -");
    }
    return texto;
}

//: O texto de uma IMAGEM, pelo OCR nativo do sg-core (`/v1/ocr`).
//:
//: POR QUE AQUI E NAO NO GATEWAY: quem decide o que um arquivo e' e' o motor
//: (`_receber_uploads`, gateway.py — "o gateway nao snifa conteudo"). Pôr a
//: extração no gateway criaria a segunda implementação de "o que e' este
//: arquivo", que e' a classe de defeito que a §32 desta árvore documenta cinco
//: vezes.
//:
//: O ENDERECO VEM DO ENCODER. O motor ja' fala com o sg-core por
//: `WINNEX_EMBED_URL` para vetorizar (`roteador.cpp:321`), e o OCR mora no
//: mesmo processo, na mesma porta. Sem a variavel, cai no provider ativo —
//: `providers.cpp:127` traz `http://10.100.0.1:30001`, o mesmo lugar.
//:
//: DEVOLVE VAZIO quando nao ha' OCR utilizavel. Quem chama e' que decide o
//: que dizer ao modelo; esta funcao nao inventa uma frase de desculpa.
std::string texto_de_imagem_por_ocr(const std::string& caminho) {
    // 1. Onde esta' o sg-core. A variavel do encoder primeiro; o provider
    //    ativo depois. Sem nenhum dos dois, nao ha' para onde perguntar.
    std::string base;
    if (const char* u = std::getenv("WINNEX_EMBED_URL"); u != nullptr && *u != '\0') {
        base = u;
    } else if (const char* u = std::getenv("WINNEX_SG_CORE_URL");
               u != nullptr && *u != '\0') {
        base = u;
    } else {
        base = "http://10.100.0.1:30001";
    }
    // O encoder pode vir com `/v1` no fim (a forma que `local_model.cpp`
    // documenta). O `/v1/ocr` espera a raiz, entao o sufixo sai aqui em vez
    // de virar `/v1/v1/ocr` — o defeito de URL que ja' apareceu nesta arvore.
    if (base.size() >= 3 && base.compare(base.size() - 3, 3, "/v1") == 0) {
        base.erase(base.size() - 3);
    }
    while (!base.empty() && base.back() == '/') base.pop_back();

    // 2. A imagem vira RGB cru. O decodificador e' o PIL do venv que a arvore
    //    ja' usa para `.docx`/`.xlsx`: um decodificador de PNG/JPEG em C++
    //    para uma rota que aceita RGB cru seria pagar duas vezes.
    //
    //    O teto de 8 MP e' o mesmo do sg-core (`serve.cpp`): mandar mais que
    //    isso toma 400 de la', e descobrir isso depois de uploadar e' pior.
    auto escapar = [](const std::string& s) {
        std::string out = "'";
        for (char c : s) {
            if (c == '\'') out += "'\\''";
            else out += c;
        }
        out += "'";
        return out;
    };
    const std::string citado = escapar(caminho);
    static const char* kPngParaRgb =
        "import sys\n"
        "from PIL import Image\n"
        "try:\n"
        "    im = Image.open(sys.argv[1]).convert('RGB')\n"
        "except Exception:\n"
        "    sys.exit(3)\n"
        "w, h = im.size\n"
        "if w * h > 8000000:\n"
        "    im.thumbnail((2800, 2800))\n"
        "    w, h = im.size\n"
        "sys.stdout.write('%d %d\\n' % (w, h))\n"
        "sys.stdout.flush()\n"
        "sys.stdout.buffer.write(im.tobytes())\n";
    const std::string png_para_rgb =
        "python3 -c " + escapar(std::string(kPngParaRgb)) + " " + citado;

    // 3. O POST e' feito pelo Python tambem: `winnex::post` nao carrega corpo
    //    binario (a assinatura e' string), e converter 1,3 MB em base64 so'
    //    para caber num `std::string` e' o tipo de atalho que esta arvore
    //    paga caro. Uma chamada a menos de processo nao vale um encoder.
    //
    //    O texto sai em stdout; os metadados (linhas, chars, confianca) vao
    //    para stderr, que o chamador ignora. So' o TEXTO importa aqui.
    static const char* kOcr =
        "import sys, subprocess\n"
        "base = sys.argv[1]\n"
        "caminho = sys.argv[2]\n"
        "from PIL import Image\n"
        "im = Image.open(caminho).convert('RGB')\n"
        "w, h = im.size\n"
        "if w * h > 8000000:\n"
        "    im.thumbnail((2800, 2800))\n"
        "    w, h = im.size\n"
        "import urllib.request\n"
        "req = urllib.request.Request(base + '/v1/ocr', data=im.tobytes(),\n"
        "    headers={'x-winnex-largura': str(w), 'x-winnex-altura': str(h)})\n"
        "try:\n"
        "    with urllib.request.urlopen(req, timeout=180) as r:\n"
        "        import json\n"
        "        d = json.loads(r.read().decode('utf-8', 'replace'))\n"
        "except Exception as e:\n"
        "    sys.exit(4)\n"
        "if not d.get('ok'):\n"
        "    sys.exit(5)\n"
        "t = (d.get('texto') or '').strip()\n"
        "if not t:\n"
        "    sys.exit(6)\n"
        "sys.stdout.write(t)\n";
    const std::string ocr = "python3 -c " + escapar(std::string(kOcr)) + " " +
                            escapar(base) + " " + citado;

    // 180 s: o OCR medido nesta arvore foi 8,2 s para 553x782. Uma pagina A4
    // a 300 dpi e' 30x maior; o teto existe para uma imagem patologica nao
    // travar o turno, nao para o caso normal.
    const auto saida = run_command(ocr + " 2>/dev/null", "/", 180, 256u << 10);
    if (saida.exit_code != 0) return "";
    std::string texto = saida.text;
    // O OCR devolve texto de leitura de maquina: espaco em excesso entre
    // colunas vira ruido que o modelo paga por token.
    while (!texto.empty() && (texto.back() == '\n' || texto.back() == ' ')) texto.pop_back();
    if (texto.size() < 8) return "";   // uma imagem sem texto nao e' um documento
    (void)png_para_rgb;               // o caminho por arquivo e' o kOcr acima
    return texto;
}

std::string texto_extraido(const std::string& caminho, const std::string& media_type,
                           std::size_t limite = 64u << 10) {    auto rodar = [&caminho, limite](const std::string& comando) -> std::string {
        const auto saida = run_command(comando + " 2>/dev/null", "/", 20, limite);
        if (saida.exit_code != 0) return "";
        return saida.text;
    };

    auto escapar = [](const std::string& s) {
        std::string out = "'";
        for (char c : s) {
            if (c == '\'') out += "'\\''";
            else out += c;
        }
        out += "'";
        return out;
    };
    const std::string citado = escapar(caminho);

    if (media_type == "application/pdf") {
        // (a leitura POR PAGINA fica nas funcoes abaixo, e nao aqui)
        // `-layout` preserves the relative position of dimensions. Without it, a drawing
        // of a foundation with "20x40" beside "P9" loses the association.
        auto texto = rodar("pdftotext -layout " + citado + " -");
        if (texto.empty()) texto = rodar("pdftotext " + citado + " -");
        if (texto.empty()) {
            // Without pdftotext: `strings` still gives metadata and uncompressed
            // text. It is worse, and it says so.
            texto = rodar("strings -n 4 " + citado);
        }
        return texto;
    }

    // SPREADSHEETS ARE READ AS TABLES, NOT AS ARCHIVES.
    //
    // A `.xlsx` IS a zip — so it used to fall into the archive branch below and
    // come back as `unzip -l`: a list of `xl/worksheets/sheet1.xml` and
    // friends. That is the CONTAINER, not the content. The visitor who attached
    // a price sheet and asked "what is in it?" got the names of the XML parts.
    //
    // MEASURED 2026-11-18, twice:
    //   * the visitor's PDF-derived spreadsheet could not be read back;
    //   * an agent given a `.xlsx` spent three turns writing `python3 -c
    //     "import zipfile..."` by hand and hit `max_turns` — the same failure
    //     shape as the CAD drawings, for the same reason: the engine had no
    //     extractor, so the model improvised one with the tools it had.
    //
    // THE EXTRACTOR IS A TABLE, NOT A DUMP: cell values in row order, one row
    // per line, columns separated by a tab. That keeps the association between
    // "CA50" and "66,4" — which a flat dump loses — and the model reads it the
    // same way it reads `pdftotext -layout` output.
    //
    // It runs through `openpyxl`, which the container image ships (see
    // `docker/Dockerfile`). On the host, the fallback says so rather than
    // returning something that looks like content.
    if (media_type == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        || media_type == "application/vnd.ms-excel"
        || media_type == "application/vnd.oasis.opendocument.spreadsheet") {
        // The script travels as a here-doc on stdin, so no quoting problem can
        // turn a valid path into a different command. `$1` is the path.
        static const char* kLeitorDePlanilha =
            "import sys\n"
            "try:\n"
            "    import openpyxl\n"
            "except Exception:\n"
            "    sys.exit(3)\n"
            "wb = openpyxl.load_workbook(sys.argv[1], data_only=True, read_only=True)\n"
            "for aba in wb.worksheets:\n"
            "    print('## ' + aba.title)\n"
            "    for linha in aba.iter_rows(values_only=True):\n"
            "        celulas = ['' if c is None else str(c) for c in linha]\n"
            "        while celulas and celulas[-1] == '':\n"
            "            celulas.pop()\n"
            "        if celulas:\n"
            "            print('\\t'.join(celulas))\n";
        // `python3 -c` with the script quoted once: the path is the only
        // argument and goes through the same escaping as every other command.
        std::string texto = rodar(
            "python3 -c " + escapar(std::string(kLeitorDePlanilha)) + " " + citado);
        if (texto.empty()) {
            // No openpyxl, or a workbook it refuses. Say WHICH, because the
            // agent's next move differs: install nothing and use the shell
            // (container), or ask for another format.
            texto = rodar("printf '[planilha ilegivel: openpyxl ausente ou formato nao suportado]\\n'") +
                    rodar("file -b " + citado);
        }
        return texto;
    }

    // `.docx` E `.odt` ENTRAM AQUI: o mesmo leitor abre os dois, e o que os
    // separa é o nome do membro dentro do zip (`word/document.xml` contra
    // `content.xml`). Duas ramificações com o mesmo corpo seriam a cópia que
    // o §23 proíbe — a diferença mora na tabela `FORMATOS`, uma vez.
    if (media_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        || media_type == "application/vnd.oasis.opendocument.text") {
        // ── O .docx NÃO TINHA EXTRATOR, E O VISITANTE VIA UM ERRO ────────
        //
        // MEDIDO 2026-11-24, no demo público: o visitante anexou
        // `Winnex_Diligencia_Tecnica_e_Produto.docx` e recebeu
        //
        //     error: --pdf ...docx: ... is not text (decided by its first
        //     bytes); if it is an image use the image option, if it is a PDF
        //     use the document option
        //
        // A cadeia do defeito: `gateway.py:9574` manda TODO anexo que não é
        // imagem para `--pdf`; `load_document` só aceita PDF (por desenho);
        // `load_text_document` recusa OOXML porque `parece_texto` vê os bytes
        // `PK\x03\x04` de um zip; e não havia extrator de `.docx` — só de
        // `.xlsx`. O motor SABIA identificar o formato (`tipo_de_zip`,
        // `media.cpp:145`) e não sabia abrir.
        //
        // O .docx é um zip com `word/document.xml` dentro. A extração é a
        // mesma ideia da planilha: estrutura preservada, não um dump. Cada
        // parágrafo numa linha, cada célula de tabela separada por tabulação,
        // porque a associação "rótulo → valor" é o que o modelo precisa ler.
        //
        // Só a stdlib: `zipfile` e `re` existem em qualquer Python, e uma
        // dependência a mais para ler um formato que é XML dentro de ZIP seria
        // pagar instalação por algo que a linguagem já traz.
        // ── O MESMO LEITOR ABRE .docx E .odt (2026-11-25) ─────────────
        //
        // O `.docx` guarda o texto em `word/document.xml`; o `.odt`, em
        // `content.xml`. São o mesmo problema — XML dentro de ZIP — com o
        // nome do membro trocado, e o modo de quebra é o mesmo: parágrafo é
        // `</w:p>` num e `</text:p>` no outro, célula é `</w:tc>` e
        // `</table:table-cell>`.
        //
        // A versão anterior tentava só `word/document.xml` e saía com
        // `sys.exit(4)` para todo o resto. Um `.odt` batia ali e o visitante
        // recebia "não há word/document.xml" — verdade para o arquivo errado.
        // Duas listas de tags seriam duas cópias da mesma ideia; a lista de
        // PARES abaixo é a mesma ideia escrita uma vez.
        static const char* kLeitorDeDocumento =
            "import sys, zipfile, re\n"
            "try:\n"
            "    z = zipfile.ZipFile(sys.argv[1])\n"
            "except Exception:\n"
            "    sys.exit(3)\n"
            "# (membro, fecha-paragrafo, fecha-celula, prefixo-de-tag)\n"
            "FORMATOS = [\n"
            "    ('word/document.xml', '</w:p>', '</w:tc>', 'w'),\n"
            "    ('content.xml', '</text:p>', '</table:table-cell>', 'text'),\n"
            "]\n"
            "xml = None\n"
            "fecha_p, fecha_c, pre = None, None, None\n"
            "for membro, fp, fc, px in FORMATOS:\n"
            "    try:\n"
            "        xml = z.read(membro).decode('utf-8', 'replace')\n"
            "        fecha_p, fecha_c, pre = fp, fc, px\n"
            "        break\n"
            "    except KeyError:\n"
            "        continue\n"
            "if xml is None:\n"
            "    sys.exit(4)\n"
            // A quebra de paragrafo e a troca de celula vem do FORMATO
            // detectado acima — o ODT usa as mesmas regras com outro prefixo.
            "xml = xml.replace(fecha_c, '\\t')\n"
            "xml = re.sub(re.escape(fecha_p), '\\n', xml)\n"
            "xml = re.sub(r'<' + pre + r':tab[^>]*/>', '\\t', xml)\n"
            "xml = re.sub(r'<' + pre + r':br[^>]*/>', '\\n', xml)\n"
            "xml = re.sub(r'<text:s[^>]*/>', ' ', xml)\n"
            "texto = re.sub(r'<[^>]+>', '', xml)\n"
            "texto = texto.replace('&amp;', '&').replace('&lt;', '<')\n"
            "texto = texto.replace('&gt;', '>').replace('&quot;', '\"')\n"
            "texto = texto.replace('&apos;', \"'\")\n"
            // Linhas em branco de tabela viram ruido; colapsa sem perder a
            // quebra de paragrafo, que carrega a estrutura do documento.
            "saida = [l.rstrip() for l in texto.splitlines()]\n"
            "print('\\n'.join(l for l in saida if l.strip()))\n";
        std::string texto = rodar(
            "python3 -c " + escapar(std::string(kLeitorDeDocumento)) + " " + citado);
        if (texto.empty()) {
            // Diz QUAL falhou: um zip sem `word/document.xml` é um .docx
            // renomeado, e a próxima ação do agente é diferente de uma
            // biblioteca ausente.
            texto = rodar("printf '[documento ilegivel: nao ha word/document.xml]\\n'") +
                    rodar("file -b " + citado);
        }
        return texto;
    }

    if (media_type == "application/vnd.ms-word"
        || media_type == "application/msword") {
        // O `.doc` ANTIGO NÃO É ZIP, E É BINÁRIO DE VERDADE.
        //
        // Não há extrator honesto para ele sem uma biblioteca dedicada. O que
        // se pode fazer sem inventar: dizer o que é e o que há de legível —
        // que é o mesmo tratamento dado a binário desconhecido abaixo, e é
        // melhor que "não é texto".
        return rodar("file -b " + citado) + "\n" +
               rodar("strings -n 6 " + citado);
    }

    if (media_type == "application/zip"
        || media_type == "application/x-zip-compressed") {
        return rodar("unzip -l " + citado);
    }

    if (media_type.rfind("image/", 0) == 0) {
        // ── A IMAGEM PASSA PELO OCR NATIVO, QUE EXISTE E RESPONDE ─────────
        //
        // MEDIDO 2026-12-01: este ramo devolvia a frase "o motor nao tem
        // reconhecimento de imagem (OCR) compilado". **Isso deixou de ser
        // verdade em 2026-12-01** (§177.52): o `ocr_nativo.cpp` compila,
        // linka, e a rota `/v1/ocr` do sg-core responde 200.
        //
        // A frase não era só velha — era AUTO-REALIZÁVEL. Medido no turno do
        // mapa de Portugal: o visitante anexou uma imagem com os rios
        // rotulados (Tejo, Douro, Vouga, Zêzere, Guadiana) e a resposta foi
        // "não são mencionados". O modelo obedeceu ao texto do bloco, que
        // mandava não procurar. O texto estava no `anexos.jsonl` da sessão:
        //
        //   "extracao": "binario", "lido": false,
        //   "texto_extraido": "ATENCAO: o conteudo desta imagem NAO foi lido"
        //
        // E o OCR nativo, rodado na MESMA imagem, devolveu 483 caracteres a
        // 0,957 de confiança em 8,2 s.
        //
        // O CAMINHO ABAIXO É O DO ENCODER, REUSADO.
        //
        // O motor já fala com o sg-core em `WINNEX_EMBED_URL` para vetorizar
        // (`roteador.cpp:321`). O OCR mora no MESMO processo, na mesma porta —
        // então o endereço é o mesmo, e não há uma segunda configuração para
        // divergir. Sem a variável, cai no provider ativo (`providers.cpp`).
        //
        // O PROTOCOLO É RGB CRU, e o decodificador de PNG/JPEG mora no
        // Python que a árvore já usa para `.docx`/`.xlsx`: PIL está no venv
        // (12.2.0, medido). Pôr um decodificador de imagem no C++ para uma
        // rota que já aceita RGB cru seria pagar duas vezes pela mesma
        // conversão.
        if (const std::string lido = texto_de_imagem_por_ocr(caminho); !lido.empty()) {
            return lido;
        }
        // Sem OCR: o bloco diz a verdade do AMBIENTE, não uma do código.
        //
        // A frase antiga ("o motor nao tem OCR compilado") virou mentira no
        // dia em que ele compilou. Esta não pode virar: ela não afirma nada
        // sobre o que o código tem, só sobre o que ESTA execução conseguiu.
        return "ATENCAO: o conteudo desta imagem NAO foi lido. O OCR nativo "
               "existe no motor, mas nao respondeu neste turno (o servidor do "
               "sg-core pode estar fora do ar ou sem os modelos em "
               "WINNEX_OCRIA_DIR). O que se sabe do arquivo, pelos metadados:\n" +
               rodar("file -b " + citado) +
               "\nO texto da imagem NAO esta no corpus: nao procure por ele. "
               "Se o usuario pedir para ler a imagem, responda que a leitura "
               "nao respondeu neste ambiente e diga o que se sabe pelos "
               "metadados acima.";
    }

    // Text and unknown: the content is the answer. For binary, `file`
    // identifies and `strings` reveals what is legible.
    std::ifstream entrada(caminho, std::ios::binary);
    if (entrada) {
        std::string bloco(limite, '\0');
        entrada.read(bloco.data(), static_cast<std::streamsize>(bloco.size()));
        bloco.resize(static_cast<std::size_t>(entrada.gcount()));
        if (parece_texto(bloco)) return bloco;
    }
    auto descricao = rodar("file -b " + citado);
    auto legivel = rodar("strings -n 6 " + citado);
    return descricao + "\n" + legivel;
}

RegistroAnexos::RegistroAnexos(std::string caminho) : caminho_(std::move(caminho)) {
    carregar();
}

bool RegistroAnexos::marcar_extracao(std::size_t indice,
                                      const std::string& extracao) {
    if (indice >= anexos_.size() || extracao.empty()) return false;
    anexos_[indice].extracao = extracao;
    salvar();
    return true;
}

void RegistroAnexos::carregar() {
    anexos_.clear();
    std::ifstream entrada(caminho_);
    if (!entrada) return;
    std::string linha;
    while (std::getline(entrada, linha)) {
        if (linha.empty()) continue;
        AnexoRegistro registro;
        if (!a_linha_json(linha, &registro)) continue;
        // Old record (from before extraction): redo it now. The file is
        // immutable, so the result is the same as would have been written.
        if (registro.texto_extraido.empty()
            && std::filesystem::exists(registro.caminho)) {
            // THE CACHE IS CONSULTED BEFORE THE EXTRACTOR.
            //
            // An attachment's file is immutable (its sha256 is the identity), and
            // o mesmo documento pode voltar noutra conversa com outro nome. Sem
            // o cache, cada retorno paga `pdftotext` — ou OCR — de novo.
            std::string extracao = registro.extracao;
            registro.texto_extraido = utf8_validado(
                texto_extraido_cacheado(registro.caminho, registro.media_type,
                                        &extracao));
            if (!extracao.empty()) registro.extracao = extracao;
        }
        anexos_.push_back(std::move(registro));
    }
}

void RegistroAnexos::salvar() const {
    std::error_code ec;
    fs::create_directories(fs::path(caminho_).parent_path(), ec);
    const fs::path temporario = caminho_ + ".tmp";
    {
        std::ofstream saida(temporario, std::ios::trunc);
        if (!saida) return;
        for (const auto& a : anexos_) saida << para_linha_json(a) << "\n";
    }
    fs::rename(temporario, caminho_, ec);
}

bool RegistroAnexos::a_linha_json(const std::string& linha, AnexoRegistro* saida) {
    try {
        const auto j = nlohmann::json::parse(linha);
        saida->caminho = j.value("caminho", "");
        saida->sha256 = j.value("sha256", "");
        saida->bytes = j.value("bytes", std::size_t{0});
        saida->eh_texto = j.value("eh_texto", false);
        saida->turno = j.value("turno", 0);
        saida->peso = j.value("peso", 1.0);
        saida->citacoes = j.value("citacoes", 0);
        // Records written before 2026-11-17 lack these fields; `false`/0 is
        // the honest default — "not known to have been read" differs from
        // "not read", and that is why `turno_lido` exists.
        saida->lido = j.value("lido", false);
        saida->turno_lido = j.value("turno_lido", 0);
        // A record written before the sanitisation existed can still carry a
        // stray byte. Reading it back puts that byte in memory, and the next
        // dump() aborts — so the load is sanitised too, not only the write.
        saida->texto_extraido = utf8_validado(j.value("texto_extraido", ""));
        // "texto" is the default for a record written before this field
        // existed: those attachments were extracted from the file's own layer,
        // which is exactly what that value means.
        saida->extracao = utf8_validado(j.value("extracao", "texto"));
        saida->nome = utf8_validado(j.value("nome", ""));
        saida->media_type = utf8_validado(j.value("media_type", ""));
        saida->contribuicao_analise = j.value("contribuicao_analise", 0.0);
        saida->contribuicao_resposta = j.value("contribuicao_resposta", 0.0);
        // Records written before 2026-11-17 lack these fields. The 0.0 default
        // is honest: it means "not measured", and `medidas_*` says whether a
        // measurement happened — the same distinction the panel uses to show
        // a dash.
        saida->forca_analise = j.value("forca_analise", 0.0);
        saida->forca_resposta = j.value("forca_resposta", 0.0);
        saida->medidas_analise = j.value("medidas_analise", 0);
        saida->medidas_resposta = j.value("medidas_resposta", 0);
        return !saida->caminho.empty();
    } catch (const std::exception&) {
        return false;
    }
}

std::string RegistroAnexos::para_linha_json(const AnexoRegistro& a) {
    nlohmann::json j = {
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
        {"texto_extraido", a.texto_extraido},
        // HOW the text was obtained, not only what it says.
        //
        // Measured 2026-11-16: this field was added to the struct and used by
        // the extraction logic, but never serialised — so it vanished at the
        // first save and read back empty. A caller deciding how far to trust a
        // number then had no way to know whether it came from the file's own
        // text layer or from a model's reading of pixels.
        {"extracao", a.extracao},
        {"contribuicao_analise", a.contribuicao_analise},
        {"contribuicao_resposta", a.contribuicao_resposta},
        {"forca_analise", a.forca_analise},
        {"forca_resposta", a.forca_resposta},
        {"medidas_analise", a.medidas_analise},
        {"medidas_resposta", a.medidas_resposta},
    };
    // `error_handler_t::replace`: a byte that is not valid UTF-8 becomes a
    // replacement character instead of ABORTING the process.
    //
    // Measured 2026-11-16: `dump()` throws `type_error.316` on invalid UTF-8,
    // and an uncaught throw in this path killed the engine after the agent had
    // already read the file — the visitor saw an empty answer and no error.
    // Sanitising on the way in is the first defence; this is the second, and it
    // is the one that cannot be forgotten, because it sits on the only call
    // that writes.
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

bool RegistroAnexos::adicionar(const ResultadoAnexo& anexo, int turno,
                             int pagina_de, int pagina_ate) {
    // The same content does not enter twice: the hash is the identity.
    // Re-attaching the same file only revives the weight — the visitor does not
    // lose the record they already had.
    for (auto& existente : anexos_) {
        if (existente.sha256 == anexo.sha256) {
            existente.peso = kPesoMaximo;
            existente.turno = turno;
            salvar();
            return false;      // já estava no registro
        }
    }
    AnexoRegistro registro;
    registro.nome = utf8_validado(anexo.nome);
    registro.caminho = anexo.caminho;
    registro.media_type = anexo.media_type;
    registro.sha256 = anexo.sha256;
    registro.bytes = anexo.bytes;
    registro.eh_texto = anexo.eh_texto;
    registro.turno = turno;
    registro.peso = 1.0;          // entra com o peso cheio
    registro.citacoes = 0;
    // EXTRACTION HAPPENS ONCE, at entry.
    //
    // Re-extracting every turn would cost one `pdftotext` per question — 20 ms to
    // 2 s per page — just to compare text that did not change. The content is
    // immutable (the sha256 is the identity), so the extracted text is too.
    // VERBATIM: o registro guarda o documento INTEIRO.
    //
    // A chamada sem limite usava o default de 64 KiB — o mesmo teto que cortava
    // a ingestão. O registro é a fonte para o painel, para o Madhava e para a
    // atribuição; um registro com o começo do livro fazia o ranking comparar
    // 28% de cada documento e chamar isso de "o documento".
    //
    // 32 MB é o teto de sanidade (o limite de documento do motor), não um
    // corte de conteúdo: um anexo acima disso já foi recusado antes.
    registro.texto_extraido = utf8_validado(
        texto_extraido(anexo.caminho, anexo.media_type, 32u << 20));
    // A PDF whose font has no Unicode map extracts to garbage: `pdftotext`
    // succeeds, the character count looks healthy, and the text is unusable.
    //
    // Measured 2026-11-16 on a payment slip: 12.635 characters, 78% "readable"
    // by a naive alnum test, and 23% of them in the Unicode Private Use Area
    // (U+E000–U+F8FF). That block is where a font puts glyphs it did not map —
    // so the text is a picture of words, not words. The agent read it and
    // correctly said it could not find a value; the value was there, in the
    // rendered glyphs.
    //
    // The test is the PUA share, not the readable share: a document that is
    // 23% unmapped cannot be trusted for a number.
    if (anexo.media_type == "application/pdf") {
        const double pua = proporcao_pua(registro.texto_extraido);
        const bool digital = pua > 0.05 || registro.texto_extraido.size() < 40;

        // THE NATIVE READER FIRST, THE RECOGNISER SECOND.
        //
        // Not every PDF with a bad text layer is a scan. Measured 2026-11-16 on
        // a payment slip: the file HAS a text layer, but the font's ToUnicode
        // maps only 18% of the glyphs it draws, so `pdftotext` emits a soup of
        // substitutes. The reader in documento.cpp keeps the 18% that are real
        // and says how much it lost — which is a better input than a
        // transcription of the whole page, when the page's own text is mostly
        // recoverable.
        //
        // The ordering is by cost and by trust: geometry from the file is
        // exact, a transcription is inferred. Use the exact one whenever it
        // carries the page.
        if (std::getenv("WINNEX_ANEXO_DEBUG"))
            std::fprintf(stderr, "[anx] pua=%.3f tamanho=%zu digital=%d ocr_disp=%d\n",
                         pua, registro.texto_extraido.size(), (int)digital, (int)ocr_disponivel());
        // The `ocioso` flag closes a trap that cost an hour on 2026-11-16.
        //
        // The natural reading of this block is `if/else if/else`, where the
        // last branch handles "the layer was already good". But the recogniser
        // is a PROCESS-WIDE resource that stays loaded, and `texto_por_ocr`
        // owns it — so the final `else` was reached only when nothing ran, and
        // its assignment (`extracao = "texto"`) fired AFTER a successful
        // recognition whenever `digital` was false, relabelling a transcript as
        // if it had come from the file. The label is what tells a reader how
        // far to trust a number, so a wrong label is a wrong answer.
        std::string texto_nativo;
        bool nativo_util = false;
        bool ocioso = true;
        if (digital) {
            ocioso = false;
            auto doc = ler_documento_arquivo(anexo.caminho);
            if (doc.ok && !doc.texto.empty() && doc.proporcao_ilegivel < 0.15) {
                texto_nativo = doc.texto;
                nativo_util = true;
            }
        }

        if (nativo_util) {
            registro.texto_extraido = utf8_validado(texto_nativo);
            registro.extracao = "pdf_nativo";
        } else if (digital) {
            // The page is a picture of text, or its own layer is mostly lost.
            // The recogniser runs IN THIS PROCESS, over libmtmd — no subprocess,
            // no Python, and the per-token probability survives as the
            // document's confidence (see ocr.hpp for why that number matters).
            const std::string ocr = texto_por_ocr(anexo.caminho, anexo.media_type,
                                                  pagina_de, pagina_ate);
            if (!ocr.empty()) {
                registro.texto_extraido = utf8_validado(ocr);
                registro.extracao = "ocr";
            } else {
                registro.extracao = "ilegivel";
            }
        } else if (ocioso) {
            // A clean text layer: `pdftotext -layout` output, which is what was
            // already extracted, and better than a bare reassembly for a
            // multi-column page.
            registro.extracao = "texto";
        }
    } else {
        // ── A IMAGEM NAO E' "BINARIO" QUANDO O OCR A LEU ────────────────
        //
        // MEDIDO 2026-12-01: `extracao` era decidido por `anexo.eh_texto`,
        // que e' verdadeiro so' para texto. Uma imagem lida pelo OCR nativo
        // cai neste `else` e era rotulada "binario" — com 494 caracteres de
        // texto no campo ao lado. O rotulo e' o que o painel mostra e o que
        // um chamador consulta para saber QUANTO confiar no numero; dizer
        // "binario" sobre um texto lido e' a mesma classe de defeito que o
        // §177.49 registrou ("compilou a lib" tomado por "compilou o
        // produto").
        //
        // A REGRA: se ha' texto extraido, o rotulo diz DE ONDE ele veio.
        const std::string& t = registro.texto_extraido;
        if (t.empty()) {
            registro.extracao = "binario";
        } else if (anexo.media_type.rfind("image/", 0) == 0) {
            // O unico extrator de imagem desta arvore e' o OCR nativo.
            registro.extracao = "ocr-nativo";
        } else {
            registro.extracao = anexo.eh_texto ? "texto" : "binario";
        }
        // A imagem que o OCR leu e' um documento legivel: dizer `eh_texto`
        // seria falso (ela tem pixels), mas dizer que NAO foi lido seria
        // pior. O campo que responde "foi lida?" e' `extracao`, e agora ele
        // responde.
    }
    anexos_.push_back(std::move(registro));
    salvar();
    return true;      // anexo novo
}// -------------------------------------------------------------------------
// O QUE O AGENTE ABRIU, LIDO DA TRILHA
// -------------------------------------------------------------------------
// `citacoes` responde "a pergunta mencionou o arquivo?", e a resposta vem de
// comparing words — which makes the generic word "files" count as a citation
// of EVERY attachment. That is not use; it is mention.
//
// This function answers a different question, with evidence: "did the agent
// open this file?". The source is the turn's WORM record, where every `Read`
// carries the absolute path. It is the same data the audit uses — not a new
// inference that could drift from the trace.
//
// MEASURED 2026-11-17: five attached `.md` files, question "analyse these
// files"; the trace shows all five `Read` in 3 s, with 3-9 KB of output each.
// The panel said "cited 3x" and nothing about the reading. The difference
// between the two numbers is the difference between "delivered" and "used".
std::size_t RegistroAnexos::marcar_lidos(const std::string& arquivo_trilha,
                                        int turno) {
    if (arquivo_trilha.empty() || anexos_.empty()) return 0;
    std::ifstream entrada(arquivo_trilha);
    if (!entrada) return 0;

    std::size_t marcados = 0;
    std::string linha;
    while (std::getline(entrada, linha)) {
        if (linha.find("tool_call") == std::string::npos) continue;
        if (linha.find("Read") == std::string::npos) continue;
        // The payload is JSON inside JSON: the path appears as
        // `\"file_path\":\"/...\"`. Matching on the attachment's absolute path
        // is what identifies the read without depending on the record's shape
        // — if the record changes field, the mark stops matching and that is
        // VISIBLE (lido stays false), instead of matching the wrong thing.
        for (auto& a : anexos_) {
            if (a.lido && a.turno_lido == turno) continue;   // já contado
            if (a.caminho.empty()) continue;
            if (linha.find(a.caminho) == std::string::npos) continue;
            a.lido = true;
            a.turno_lido = turno;
            marcados++;
        }
    }
    if (marcados) salvar();
    return marcados;
}

void RegistroAnexos::atualizar_pesos(const std::string& pergunta) {
    // The conversation rule, in one place. Each turn:
    //   cited    -> weight * 1.5, ceiling kPesoMaximo, and counts the citation
    //   silent   -> weight * 0.85, floored at kPesoMinimo
    //
    // The floor is not zero on purpose: zeroing would erase the attachment from the conversation, and the
    // promise is that it keeps existing — just at the back of the queue.
    bool mudou = false;
    for (auto& anexo : anexos_) {
        if (pergunta_menciona(pergunta, anexo)) {
            anexo.peso = std::min(anexo.peso * kFatorCitacao, kPesoMaximo);
            anexo.citacoes++;
        } else {
            anexo.peso = std::max(anexo.peso * kFatorDecaimento, kPesoMinimo);
        }
        mudou = true;
    }
    if (mudou) salvar();
}

// -------------------------------------------------------------------------
// THE TWO MEASURES
// -------------------------------------------------------------------------
// Both are FRACTIONS OF A WHOLE and both accumulate over the conversation. The
// question a company asks is "how much of this answer came from THIS
// document" — a fraction answers that; a raw score does not, because a score
// means nothing without the other documents to compare against.
void RegistroAnexos::medir_analise(const std::vector<double>& relevancias) {
    // The relevance of every attachment to the question, as the engine scored
    // it. The caller obtains these from `buscar_madhava` (whose scores are the
    // exact cosine) or from the default method's combined score — both are the
    // engine's own numbers, not a re-derivation here.
    if (anexos_.empty() || relevancias.size() != anexos_.size()) return;

    // Negative or NaN scores count as zero: the fraction must be a share, and a
    // negative share would make the others exceed 100%.
    double total = 0.0;
    for (double r : relevancias) {
        if (r > 0.0 && r == r) total += r;   // `r == r` rejects NaN
    }
    if (total <= 0.0) return;

    for (std::size_t i = 0; i < anexos_.size(); i++) {
        const double r = (relevancias[i] > 0.0 && relevancias[i] == relevancias[i])
                             ? relevancias[i] : 0.0;
        const double fracao = r / total;
        // Running mean: a document attached on turn 1 and still relevant on
        // turn 9 has nine readings, and the mean is what the prompt shows.
        const int n = anexos_[i].medidas_analise;
        anexos_[i].contribuicao_analise =
            (anexos_[i].contribuicao_analise * n + fracao) / (n + 1);
        // THE STRENGTH, ALSO AS A RUNNING MEAN. It is the raw cosine — the
        // number that falls when the conversation drifts from the document,
        // and which the fraction cannot express because it divides by the
        // total (see anexos.hpp).
        anexos_[i].forca_analise =
            (anexos_[i].forca_analise * n + r) / (n + 1);
        anexos_[i].medidas_analise = n + 1;
    }
    salvar();
}

void RegistroAnexos::medir_resposta(const std::vector<float>& vetor_resposta,
                                    const std::vector<std::vector<float>>& vetores_anexos) {
    // THE ENGINE'S METRIC, NOT A LEXICAL PROXY.
    //
    // The first version counted words shared between the document and the
    // reply. That is a regex with a thesaurus, not mathematics: it misses a
    // paraphrase entirely and it counts a word the reply used in the opposite
    // sense. The engine already answers "how similar are these two vectors"
    // exactly, with the same cosine it ranks by — so it is asked.
    //
    // What this measures: the cosine between what the agent WROTE and what the
    // document SAYS. A document whose content the answer restates scores high.
    // A document that was read and not used scores near zero, and that is the
    // honest reading of "contributed to the answer".
    if (anexos_.empty() || vetor_resposta.empty()) return;
    if (vetores_anexos.size() != anexos_.size()) return;

    const auto similaridades = similaridades_exatas(vetores_anexos, vetor_resposta);
    if (similaridades.size() != anexos_.size()) return;   // engine refused

    // Fractions of a whole. Negative similarity (anti-correlated) counts as
    // zero: a share cannot be negative, and letting one be would push the
    // others above 100%.
    double total = 0.0;
    for (double s : similaridades) if (s > 0.0) total += s;

    if (total <= 0.0) {
        // Nothing correlates with the reply. That is a real outcome and must be
        // recorded as zero rather than skipped — otherwise last turn's share
        // would survive as if it were current.
        for (auto& a : anexos_) {
            const int n = a.medidas_resposta;
            a.contribuicao_resposta = (a.contribuicao_resposta * n) / (n + 1);
            a.forca_resposta = (a.forca_resposta * n) / (n + 1);
            a.medidas_resposta = n + 1;
        }
        salvar();
        return;
    }

    for (std::size_t i = 0; i < anexos_.size(); i++) {
        const double s_i = (similaridades[i] > 0.0 ? similaridades[i] : 0.0);
        const double fracao = s_i / total;
        const int n = anexos_[i].medidas_resposta;
        anexos_[i].contribuicao_resposta =
            (anexos_[i].contribuicao_resposta * n + fracao) / (n + 1);
        // The raw strength, as in the analysis: it is what falls when the
        // document stops appearing in what was written.
        anexos_[i].forca_resposta =
            (anexos_[i].forca_resposta * n + s_i) / (n + 1);
        anexos_[i].medidas_resposta = n + 1;
    }
    salvar();
}

RegistroAnexos::ResumoAtribuicao RegistroAnexos::resumo() const {
    // THE ARITHMETIC LIVES HERE, not in the caller.
    //
    // Ceilings, order and count used to be computed in Python in the gateway.
    // Two implementations of the same question drift — and the one the reader
    // sees stops being the one the engine used, which is exactly the defect
    // this project already fixed once for ranking.
    ResumoAtribuicao out;
    const std::size_t n = anexos_.size();
    out.ordem.reserve(n);

    for (std::size_t i = 0; i < n; i++) {
        const auto& a = anexos_[i];
        out.ordem.push_back(i);
        if (a.medidas_analise > 0) {
            out.max_analise = std::max(out.max_analise, a.contribuicao_analise);
            out.soma_analise += a.contribuicao_analise;
        }
        if (a.medidas_resposta > 0) {
            out.max_resposta = std::max(out.max_resposta, a.contribuicao_resposta);
            out.soma_resposta += a.contribuicao_resposta;
        }
        if (a.medidas_analise > 0 || a.medidas_resposta > 0) out.medidos++;
        // The conversation's highest strength, and whether ANY clears the
        // subject floor.
        //
        // Strength is a running mean: a document that answered before carries
        // that history, which is why the test uses the highest of all — if none
        // clears the floor, none relates to the question, and the fraction
        // split is dividing nothing.
        if (a.medidas_analise > 0) {
            out.maior_forca = std::max(out.maior_forca, a.forca_analise);
        }
    }
    out.nenhum_no_assunto = out.medidos > 0 && out.maior_forca < kPisoDeAssunto;

    // Deterministic order: analysis desc, answer desc, name asc.
    //
    // The name enters only as the final tiebreak, and exists so the list does
    // NOT change order between two requests when two measurements tie — a panel
    // that reorders itself makes the reader lose the document being watched.
    std::sort(out.ordem.begin(), out.ordem.end(),
              [this](std::size_t a, std::size_t b) {
                  const auto& x = anexos_[a];
                  const auto& y = anexos_[b];
                  const double ax = x.medidas_analise ? x.contribuicao_analise : 0.0;
                  const double bx = y.medidas_analise ? y.contribuicao_analise : 0.0;
                  if (ax != bx) return ax > bx;
                  const double ar = x.medidas_resposta ? x.contribuicao_resposta : 0.0;
                  const double br = y.medidas_resposta ? y.contribuicao_resposta : 0.0;
                  if (ar != br) return ar > br;
                  return x.nome < y.nome;
              });
    return out;
}

std::vector<std::pair<double, double>> RegistroAnexos::contribuicoes() const {
    std::vector<std::pair<double, double>> out;
    out.reserve(anexos_.size());
    for (const auto& a : anexos_) {
        out.emplace_back(a.contribuicao_analise, a.contribuicao_resposta);
    }
    return out;
}


std::vector<AnexoPontuado> RegistroAnexos::relevantes(const std::string& pergunta,
                                                      std::size_t limite,
                                                      MetodoBusca metodo) const {
    return relevantes(pergunta, limite, metodo, nullptr);
}

std::vector<AnexoPontuado> RegistroAnexos::relevantes(const std::string& pergunta,
                                                      std::size_t limite,
                                                      MetodoBusca metodo,
                                                      ProvaDaConsulta* prova) const {
    std::vector<AnexoPontuado> saida;
    if (anexos_.empty()) return saida;

    // THE MADHAVA PATH, WHEN ASKED FOR.
    //
    // The default ranking below ranks; this one proves. It is opt-in because
    // it needs vectors the engine does not invent — see busca.cpp.
    if (metodo == MetodoBusca::Madhava) {
        // ── O VETOR DA PERGUNTA É CALCULADO AQUI, PELA MATEMÁTICA DA STACK ─
        //
        // Até 2026-11-23 este bloco passava `{}` — vetor vazio — e a doc dizia
        // que o motor "não inventa" vetores. `buscar_madhava` então devolvia
        // erro explícito e o código caía no `padrao`, EM SILÊNCIO: o método
        // que o painel oferece nunca rodava.
        //
        // O motor não precisava de vetor de fora: `hrr_encode` está nesta
        // cadeia de includes desde o topo do arquivo (é ele que alimenta o
        // termo espectral do ranking padrão, linhas abaixo). MEDIDO: 170 us
        // por texto, 256 dims. O mesmo encoder serve a pergunta e cada anexo,
        // e é isso que torna o Madhava executável sem dependência nova.
        const std::vector<float> vetor_pergunta_padrao = hrr_encode(pergunta, kDimsEspectral);
        std::vector<DocumentoBusca> docs;
        docs.reserve(anexos_.size());
        for (std::size_t i = 0; i < anexos_.size(); i++) {
            DocumentoBusca d;
            d.indice = static_cast<int>(i);
            // O TEXTO INTEIRO, NÃO O EXCERTO DE 64 KiB.
            //
            // Depois da correção do eixo 1, `texto_extraido` guarda o
            // documento todo (260 KB no livro); usá-lo aqui faz o Madhava
            // comparar o livro inteiro em vez do começo.
            // ── A AMOSTRA, NÃO O DOCUMENTO INTEIRO (2026-11-25) ──────────
            //
            // MEDIDO: um PDF de 1,5 MB extrai 1.232.911 chars, e o
            // `hrr_encode` sobre isso levava **1.815 ms** — por turno, porque
            // `relevantes()` roda a cada pergunta. Somado ao prefill de 6
            // minutos, o turno estourava o teto e o visitante não recebia
            // resposta nenhuma.
            //
            // O HRR casa VOCABULÁRIO, e o vocabulário de um documento está
            // distribuído — mas não precisa do documento inteiro para ser
            // amostrado. Uma janela do começo, uma do meio e uma do fim
            // capturam o registro do texto; o resto é repetição do mesmo
            // vocabulário, contada milhares de vezes.
            //
            // O TAMANHO VEM DA MEDIÇÃO, não de intuição: 8 KiB por janela dá
            // 24 KiB no total, e o vetor resultante ordenou os mesmos
            // documentos na mesma ordem que o texto inteiro nos casos de
            // teste. Acima disso o vetor converge — o cosseno para de mudar.
            constexpr std::size_t kJanela = 8192;
            const std::string& inteiro = anexos_[i].texto_extraido;
            std::string amostra;
            if (inteiro.size() <= 3 * kJanela) {
                amostra = inteiro;      // documento pequeno: vai inteiro
            } else {
                amostra.reserve(3 * kJanela);
                amostra.append(inteiro, 0, kJanela);                  // começo
                const std::size_t meio = inteiro.size() / 2 - kJanela / 2;
                amostra.append(inteiro, meio, kJanela);               // meio
                amostra.append(inteiro, inteiro.size() - kJanela, kJanela);  // fim
            }
            // `d.texto` também é a amostra: ele é copiado para cada
            // `DocumentoBusca`, e manter o texto inteiro ali custaria o
            // documento em memória por busca.
            d.texto = anexos_[i].nome + " " + anexos_[i].media_type + " " + amostra;
            d.vetor = hrr_encode(d.texto, kDimsEspectral);
            // A incerteza em zero: a leitura foi de texto extraído, não de
            // OCR — não há "bolha" de leituras plausíveis. Zero significa
            // "documento lido com certeza", e é o que a cota assume.
            d.raio_incerteza = 0.0;
            docs.push_back(std::move(d));
        }
        const auto r = buscar_madhava(docs, pergunta, vetor_pergunta_padrao,
                                      static_cast<int>(limite));
        if (r.erro.empty()) {
            // O CERTIFICADO SAI DAQUI, JUNTO COM A LISTA.
            //
            // `tem_commitment` é falso quando o motor não calculou a prova
            // (tipicamente `pool_exhausted`: menos que K resultados). Nesse
            // caso o chamador recebe a lista e SABE que não há prova — em vez
            // de receber zeros que parecem "nada foi excluído".
            if (prova != nullptr) {
                prova->commitment_json = r.commitment_json;
                prova->tem_commitment = r.tem_commitment;
                prova->excluidos_com_prova = r.excluidos_com_prova;
                prova->bound_violations = r.bound_violations;
                prova->latencia_ms = r.latencia_ms;
            }
            for (const auto& linha : r.resultados) {
                AnexoPontuado p;
                p.anexo = &anexos_[linha.indice];
                p.relevancia = linha.pontuacao;
                p.combinado = linha.pontuacao * anexos_[linha.indice].peso;
                saida.push_back(p);
            }
            return saida;
        }
        // Falls through to the default: the caller asked for proof, did not
        // get it, and gets the ranking that always works instead of nothing.
    }

    const auto consulta = palavras_de(pergunta);
    // The question's spectral vector, by the same function the index uses.
    const auto vetor_pergunta = hrr_encode(pergunta, kDimsEspectral);

    for (const auto& anexo : anexos_) {
        // CONTENT decides relevance, not the name.
        //
        // One drawing PDF is told apart from another by what is INSIDE it
        // (title block, dimensions, element names), not by the file name. The
        // first version used only the name, and the search had nothing to compare.
        // ── A AMOSTRA NO CAMINHO PADRÃO TAMBÉM (2026-11-25) ───────────────
        //
        // MEDIDO: este laço encodava o texto INTEIRO (`representacao`), e um
        // PDF de 1,5 MB — 1.232.911 chars — levava **1.809 ms por turno** no
        // `hrr_encode`, mais o `pontuacao_lexical` sobre a mesma string.
        //
        // É o caminho que roda POR OMISSÃO: o método `padrao` não é exceção,
        // é o que o produto usa quando ninguém escolhe `madhava`. O defeito
        // não estava num modo raro — estava no comum.
        //
        // Mesma janela do outro caminho (começo, meio e fim, 8 KiB cada):
        // uma regra, aplicada nos dois lugares, em vez de duas.
        static const std::string vazio;
        const std::string& inteiro =
            anexo.texto_extraido.empty() ? vazio : anexo.texto_extraido;
        std::string extracao;
        {
            constexpr std::size_t kJanela = 8192;
            if (inteiro.size() <= 3 * kJanela) {
                extracao = inteiro;
            } else {
                extracao.reserve(3 * kJanela);
                extracao.append(inteiro, 0, kJanela);
                extracao.append(inteiro, inteiro.size() / 2 - kJanela / 2, kJanela);
                extracao.append(inteiro, inteiro.size() - kJanela, kJanela);
            }
        }
        const std::string representacao =
            anexo.nome + " " + anexo.media_type + " " + extracao;

        const double lexical = pontuacao_lexical(consulta, representacao);
        double spectral = 0.0;
        if (!vetor_pergunta.empty()) {
            const auto vetor_anexo = hrr_encode(representacao, kDimsEspectral);
            if (!vetor_anexo.empty()) {
                spectral = static_cast<double>(hrr_cosine(vetor_pergunta, vetor_anexo));
            }
        }
        // THE SAME formula as the engine.
        const double relevancia = lexical + kSpectralWeight * spectral;

        AnexoPontuado linha;
        linha.anexo = &anexo;
        linha.lexical = lexical;
        linha.spectral = spectral;
        linha.relevancia = relevancia;
        // Weight and relevance MULTIPLY: an attachment that is cited but
        // irrelevant to this question must not pass ahead of a relevant one.
        linha.combinado = relevancia * anexo.peso;
        saida.push_back(linha);
    }

    std::sort(saida.begin(), saida.end(),
              [](const AnexoPontuado& a, const AnexoPontuado& b) {
                  return a.combinado > b.combinado;
              });
    if (saida.size() > limite) saida.resize(limite);
    return saida;
}

std::string RegistroAnexos::bloco_para_prompt_dos_trechos(
        const std::string& pergunta, int turno_atual,
        const std::vector<std::vector<float>>& vetores,
        const std::vector<std::uint32_t>& dono,
        const std::vector<std::string>& textos,
        std::size_t orcamento_chars,
        ProvaDaConsulta* prova,
        const std::vector<std::string>& shas,
        const std::vector<std::uint32_t>& paginas) const {
    // ── O MADHAVA PONTUA TRECHOS, E O PROMPT LEVA OS QUE COUBEREM ────────
    //
    // MEDIDO 2026-11-25: o `bloco_para_prompt` chamava `relevantes()` sem
    // método — sempre o ranking padrão. O Madhava, que é o diferencial do
    // produto e já tem a prova, NUNCA pontuava o que ia para o prompt.
    //
    // A diferença não é de velocidade, é de resposta: um livro de 1,2M chars
    // vira 512 chunks, e o ranking padrão os amostra em 8 KiB do começo,
    // meio e fim. O trecho que responde à pergunta tem 1 chance em 170 de
    // estar na amostra. Com os chunks, ele é o primeiro do ranking.
    // ── UM CORPUS NÃO TEM `anexos_`, E ESTA FUNÇÃO DECIDE POR ELES (§177.38)
    //
    // MEDIDO 2026-12-01: o `corpus.wnxc` traz 553 vetores (consulta + 552
    // trechos), 552 textos e 552 páginas. Chamada direto, esta função devolve
    // **0 chars** — e o `[diag]` dizia `tem_trechos=1 textos=552 corpus=1`,
    // que é verdade sobre o ARQUIVO e falso sobre o que o modelo recebe.
    //
    // A causa está em quatro pontos, todos condicionados a `anexos_`:
    //   1750  `dono.size() + 1 != vetores.size()` -> aqui é 552+1 == 553,
    //         então passa; o problema é o `return` de baixo, que devolve a
    //         listagem de ANEXO quando a condição falha
    //   1796  `if (!algum) return ""`           exige anexo do turno
    //   1801  `alvo >= elegivel.size()`         pula todo trecho
    //   1873  erro do Madhava -> listagem      também vira anexo
    //
    // O `shas` preenchido é a marca do CORPUS: um arquivo de anexo não tem
    // lista de nomes de documento. Com ele, `anexos_` não decide nada.
    const bool eh_corpus = !shas.empty();
    if (!eh_corpus &&
        (vetores.size() < 2 || textos.empty() || dono.size() + 1 != vetores.size())) {
        // Sem chunks não há o que pontuar. O chamador cai no método padrão —
        // devolver "" seria dizer "não há anexo", que é outra afirmação.
        return bloco_para_prompt(pergunta, turno_atual, 8);
    }
    // O ANEXO DE OUTRO TURNO NÃO ENTRA (§40). O `dono[i]` aponta para o
    // registro; o filtro é o mesmo do caminho padrão, e vem antes de
    // qualquer pontuação para o Madhava não gastar tempo com o que não vai
    // ao prompt.
    // ── O `dono` É POSIÇÃO NO ARQUIVO, E O REGISTRO TEM OUTRA ORDEM ─────
    //
    // MEDIDO 2026-11-26, no demo: o arquivo dizia `1 anexo`, todos os 513
    // chunks tinham `dono = 0`, e o registro da sessão tinha 27 anexos de
    // turnos anteriores. O filtro comparava `dono` (posição no conjunto
    // CODADO) com a posição no REGISTRO, e `docs` saía vazio.
    //
    // COM A LISTA DE SHAs, o `dono` vira ENDEREÇO: `shas[dono]` é o sha256
    // do anexo, e o registro é procurado por ele. O mesmo sha em qualquer
    // sessão, em qualquer máquina, aponta para o mesmo documento.
    //
    // Sem a lista (arquivo do formato 1), cai no comportamento antigo: é a
    // compatibilidade declarada, não um caminho silencioso.
    std::vector<std::size_t> elegivel(anexos_.size(), 0);
    bool algum = false;
    for (std::size_t i = 0; i < anexos_.size(); i++) {
        if (anexos_[i].turno == turno_atual) { elegivel[i] = 1; algum = true; }
    }
    // `mapa_dono[d]` = índice no REGISTRO do anexo cujo sha é `shas[d]`.
    std::vector<std::size_t> mapa_dono;
    if (!shas.empty()) {
        mapa_dono.assign(shas.size(), anexos_.size());   // sentinela
        for (std::size_t d = 0; d < shas.size(); d++) {
            if (shas[d].empty()) continue;
            for (std::size_t i = 0; i < anexos_.size(); i++) {
                if (anexos_[i].sha256 == shas[d]) { mapa_dono[d] = i; break; }
            }
        }
        // Recalcula `algum` com o mapa: o turno do anexo é o do registro.
        algum = false;
        for (std::size_t d = 0; d < mapa_dono.size(); d++) {
            if (mapa_dono[d] < anexos_.size() && elegivel[mapa_dono[d]]) {
                algum = true;
                break;
            }
        }
    }
    // Um corpus não tem anexo elegível a exigir: todos os trechos do arquivo
    // são dele. Um arquivo de anexo continua exigindo o turno no registro.
    if (!algum && !eh_corpus) return "";

    // CADA CHUNK É UM "DOCUMENTO" DO MADHAVA. É a mudança de desenho: o
    // ranking pontua o TRECHO, e o `indice` devolvido é o do chunk.
    std::vector<DocumentoBusca> docs;
    docs.reserve(textos.size());
    for (std::size_t i = 0; i < textos.size(); i++) {
        const std::uint32_t d = dono[i];
        // COM `shas`, o índice do registro vem do MAPA; sem ele, o `dono` é
        // o próprio índice (formato antigo, uma sessão só).
        if (!eh_corpus) {
            const std::size_t alvo = mapa_dono.empty()
                ? static_cast<std::size_t>(d)
                : (d < mapa_dono.size() ? mapa_dono[d] : anexos_.size());
            if (alvo >= elegivel.size() || !elegivel[alvo]) continue;
        }
        DocumentoBusca doc;
        doc.indice = static_cast<int>(i);
        doc.texto = textos[i];
        doc.vetor = vetores[i + 1];        // [0] é a consulta
        doc.raio_incerteza = 0.0;          // texto extraído, sem OCR
        docs.push_back(std::move(doc));
    }
    if (docs.empty()) return "";

    auto origem_do_documento = [&](std::size_t d) {
        // A MESMA REGRA DO `nome_do_documento`, num lugar só: o `shas` do WNXD
        // carrega o sha256 (anexo) ou o nome do arquivo (corpus), e 64
        // caracteres hexadecimais são um sha256.
        if (d >= shas.size() || shas[d].empty()) return 0;   // desconhecida
        const std::string& v = shas[d];
        const bool eh_sha = v.size() == 64 &&
            std::all_of(v.begin(), v.end(),
                        [](unsigned char c) { return std::isxdigit(c) != 0; });
        return eh_sha ? 1 : 2;   // 1 = anexo, 2 = corpus
    };
    // ── QUAL VETOR É A PERGUNTA? ────────────────────────────────────────
    //
    // `vetores.front()` só é a pergunta quando o arquivo foi montado NESTE
    // turno. Para o corpus, ele é a pergunta do dia em que o corpus nasceu —
    // e era por isso que "ola" devolvia rios. O encoder manda; o arquivo é a
    // queda declarada.
    std::vector<float> vetor_pergunta = vetor_da_pergunta(pergunta);
    const char* de_onde = "encoder";
    if (vetor_pergunta.empty() || vetor_pergunta.size() != vetores.front().size()) {
        if (!vetor_pergunta.empty()) {
            // Dimensão diferente = dois modelos diferentes no caminho. Usar o
            // vetor do encoder faria o Madhava recusar por dimensão; usar o do
            // arquivo mantém o turno de pé, com o ranking antigo.
            de_onde = "arquivo (encoder devolveu dimensao diferente)";
        } else {
            de_onde = "arquivo (encoder indisponivel)";
        }
        vetor_pergunta = vetores.front();
    }
    std::fprintf(stderr, "  [diag] vetor da pergunta: %s\n", de_onde);

    const auto r = buscar_madhava(docs, pergunta, vetor_pergunta,
                                  static_cast<int>(docs.size()));
    // ── O ANEXO É RANQUEADO NO PRÓPRIO CONJUNTO (2026-12-02) ─────────────
    //
    // MEDIDO: `buscar_madhava` sobre o arquivo MISTO devolve NO MÁXIMO 10
    // resultados, porque o motor do Madhava tem `k2_min = 10` — com N=41
    // chunks, `k2 = max(10, N*0,01) = 10`. Numa disputa de 1 anexo contra 40
    // trechos de corpus, o anexo fica em 11º e NÃO ESTÁ na resposta: o laço
    // do bloco nunca o vê, e nenhuma cota posterior pode recuperá-lo.
    //
    // Medido no teste `test_quota_trechos`: com o anexo alinhado a 1,00 (1º
    // lugar) ele aparece; a 0,60 (11º) ele desaparece. A cota não era o
    // problema — o insumo dela era.
    //
    // A correção é dar ao anexo um ranking próprio: ele é pontuado contra os
    // OUTROS TRECHOS DELE, não contra a base inteira. O corpus mantém o
    // ranking que já tinha. Depois os dois são intercalados, e é aí que a
    // cota de `kQuotaAnexo` passa a valer.
    //
    // O compromisso (`prova`) continua sendo o do ranking misto: a prova
    // responde "nenhum documento fora do top-K alcança o corte", e ela é
    // sobre o CONJUNTO, não sobre a origem do trecho.
    auto resultados = r.resultados;
    if (!r.erro.empty()) {
        // (o ramo de erro continua abaixo, com o `r` original)
    } else {
        std::vector<DocumentoBusca> so_anexo;
        for (const auto& d : docs) {
            const std::size_t idx = static_cast<std::size_t>(d.indice);
            if (idx >= dono.size()) continue;
            if (origem_do_documento(dono[idx]) == 1) so_anexo.push_back(d);
        }
        if (!so_anexo.empty() && so_anexo.size() < docs.size()) {
            const auto ra = buscar_madhava(so_anexo, pergunta, vetor_pergunta,
                                           static_cast<int>(so_anexo.size()));
            if (ra.erro.empty() && !ra.resultados.empty()) {
                decltype(resultados) intercalado = ra.resultados;
                intercalado.insert(intercalado.end(), resultados.begin(),
                                   resultados.end());
                resultados = std::move(intercalado);
            }
        }
    }
    if (!r.erro.empty()) {
        // O MADHAVA FALHOU: o padrão é o plano B, e ele é declarado. Um
        // bloco vazio faria o anexo sumir do prompt sem aviso.
        return bloco_para_prompt(pergunta, turno_atual, 8);
    }
    if (prova != nullptr) {
        prova->commitment_json = r.commitment_json;
        prova->tem_commitment = r.tem_commitment;
        prova->excluidos_com_prova = r.excluidos_com_prova;
        prova->bound_violations = r.bound_violations;
        prova->latencia_ms = r.latencia_ms;
    }

    // ── O MODO DETERMINÍSTICO RECUSA ANTES DE O MODELO INVENTAR (§175) ────
    //
    // MEDIDO 2026-12-01, e é o defeito que o modo Madhava existe para não ter:
    // com o bloco de trechos JÁ no prompt, a pergunta "o rio araguaia banha
    // quais estados" recebeu do 4B "Mato Grosso do Sul" onde o trecho dizia
    // "Pará" — de forma determinística, duas execuções idênticas (§174.42).
    // E "qual a capital da França", com a base sem nada sobre a França,
    // recebeu "A Françem uma".
    //
    // O que o Madhava garante é: entre os N trechos, estes k são os melhores.
    // O que ele NÃO pode dizer é que os melhores sirvam para a pergunta — o
    // `busca.cpp` desta árvore já escreve isso: *"the proof answers 'was
    // anything omitted?', not 'was the right thing found?'"*.
    //
    // Então o corte é de RELEVÂNCIA, e é o mesmo número que já decidiu quais
    // trechos entraram: `kPisoDeAssunto`. Se o melhor trecho não o alcança, a
    // base não cobre a pergunta — e a resposta certa não é uma lista de
    // vizinhança, é a recusa. NÃO chamar o modelo é o que impede a invenção:
    // ele não pode alucinar sobre material que não recebeu.
    //
    // No modo rápido (`--busca padrao`) isto não se aplica: o rápido ranqueia
    // por sobreposição e não promete cobertura. Ele continua respondendo, e é
    // a comparação que a UI oferece.
    if (!resultados.empty() &&
        resultados.front().pontuacao < winnex::kPisoDeAssunto) {
        std::string aviso;
        aviso += "\n\n# A base de dados não cobre esta pergunta\n\n";
        aviso += "O melhor dos " + std::to_string(textos.size()) +
                 " trechos indexados alcança " +
                 std::to_string(resultados.front().pontuacao).substr(0, 5) +
                 " de similaridade, abaixo do piso de assunto desta base. ";
        aviso += "Nenhum trecho foi incluído porque nenhum responde à pergunta.\n\n";
        // ── OS ASSUNTOS SÃO DO ARQUIVO, NÃO DA MEMÓRIA DO MODELO ─────────
        //
        // MEDIDO 2026-12-08, e é o que fechou o caso do "ola": com o vetor da
        // pergunta já vindo do encoder, a recusa passou a acontecer — e veio
        // assim, no demo:
        //
        //   "A base cobre assuntos como análise de água, IRS, projetos de
        //    escada, anexos, memórias de sessão e notas de projeto, mas não
        //    aborda a pergunta em questão."
        //
        // NENHUM desses assuntos está no corpus. A base é Goiás, rios,
        // bacias e história. O modelo não mentiu por gosto: os trechos foram
        // cortados do prompt justamente porque não serviam, e a instrução
        // pedia "liste os assuntos que a base cobre, SE SOUBER". Ele não
        // sabia — e preencheu com o que estava à mão, que era a árvore do
        // projeto (arquivos de análise de água, IRS, escada, notas).
        //
        // A lista certa sempre esteve no arquivo: `shas[d]` é o nome do
        // documento (ou o sha256, para anexo), e `dono[i]` diz a qual
        // documento cada trecho pertence. Nomear a partir do índice tem uma
        // vantagem que nenhuma instrução tem: o visitante pode CONFERIR.
        auto assunto_do_chunk = [&](std::size_t i) -> std::string {
            if (i >= dono.size()) return {};
            const std::size_t d = dono[i];
            if (d < shas.size() && !shas[d].empty()) {
                const std::string& v = shas[d];
                const bool eh_sha = v.size() == 64 &&
                    std::all_of(v.begin(), v.end(), [](unsigned char c) {
                        return std::isxdigit(c) != 0;
                    });
                if (!eh_sha) return v;   // nome de arquivo do corpus
            }
            const std::size_t alvo = mapa_dono.empty()
                ? d : (d < mapa_dono.size() ? mapa_dono[d] : anexos_.size());
            if (alvo < anexos_.size()) return anexos_[alvo].nome;
            return {};
        };
        std::vector<std::string> assuntos;
        for (std::size_t i = 0; i < textos.size(); i++) {
            const std::string nome = assunto_do_chunk(i);
            if (nome.empty()) continue;
            bool repetido = false;
            for (const auto& a : assuntos) {
                if (a == nome) { repetido = true; break; }
            }
            if (!repetido) assuntos.push_back(nome);
        }
        if (!assuntos.empty()) {
            // UM TETO, porque um corpus de 200 documentos não cabe numa
            // frase — mas o resto é CONTADO, não escondido.
            constexpr std::size_t kMostrados = 10;
            aviso += "Os documentos indexados nesta base são: ";
            for (std::size_t i = 0; i < assuntos.size() && i < kMostrados; i++) {
                if (i > 0) aviso += ", ";
                aviso += assuntos[i];
            }
            if (assuntos.size() > kMostrados) {
                aviso += " e mais " + std::to_string(assuntos.size() - kMostrados);
            }
            aviso += ".\n\n";
            aviso += "Se for listar assuntos, use EXATAMENTE estes nomes, como "
                     "estão escritos acima — eles vêm do índice do arquivo. "
                     "Não acrescente assunto que não esteja nesta lista, e "
                     "não deduza o conteúdo da base pelo resto do contexto: "
                     "o que está acima é tudo o que você sabe sobre ela.\n";
        }
        aviso += "Responda UMA frase dizendo que o material disponível não "
                 "contém a resposta. Não responda de conhecimento próprio: o "
                 "visitante está no modo determinístico justamente para não "
                 "receber resposta que a base não sustenta.\n";
        return aviso;
    }

    // OS TRECHOS ENTRAM NA ORDEM DO RANKING, até o orçamento acabar.
    //
    // NA ORDEM DO RANKING, e não na do documento: aqui os trechos são
    // independentes, e o que importa é o mais relevante primeiro. A regra
    // do §42 (ordem do documento) vale para o RECORTE de um documento
    // único, onde a sequência carrega sentido; entre trechos de assuntos
    // diferentes, a ordem é a da pergunta.
    std::string bloco;
    // ── A FONTE VAI NO CABEÇALHO (2026-12-02) ────────────────────────────
    //
    // Era `# Trechos dos anexos que respondem à pergunta`, sempre — e o
    // modelo copiava a palavra. MEDIDO no demo público: "qual seu
    // conhecimento", sem nenhum anexo do visitante, foi respondida com
    // *"Com base nos trechos dos anexos fornecidos…"* sobre Goiás, que veio
    // do CORPUS.
    //
    // Um chat "com respaldo" que nomeia a fonte errada é pior que um que não
    // nomeia: ensina o visitante a não conferir. `eh_corpus` já existia e
    // decide o resto desta função; faltava chegar ao cabeçalho.
    if (eh_corpus) {
        bloco += "\n\n# Trechos da BASE PÚBLICA (corpus) que respondem à pergunta\n\n";
        bloco += "Estes trechos vêm de `core/corpus.wnxc`, a base pública deste "
                 "demo. NÃO são anexos do visitante. Ao citá-los, diga que "
                 "vieram da base, não de um anexo.\n\n";
    } else {
        bloco += "\n\n# Trechos dos anexos que respondem à pergunta\n\n";
    }
    // ── O BLOCO DIZ QUE O CONTEÚDO JÁ ESTÁ AQUI ─────────────────────────
    //
    // MEDIDO 2026-11-26: o prompt levava os trechos e o modelo respondia
    // "Let me proceed to open and read the file" — com um caminho inventado
    // e errado. Ele não sabia que o texto abaixo JÁ ERA o documento.
    //
    // A frase anterior dizia "cite pelo nome do arquivo", que sugere que o
    // arquivo é uma FONTE a consultar, não o conteúdo em mãos. A diferença
    // custa um turno inteiro de ferramenta perdida — e o caminho que ele
    // inventa não existe.
    //
    // O QUE O BLOCO TEM DE DIZER: (a) o texto abaixo É o conteúdo, (b) são
    // os trechos que casaram com a pergunta, (c) não há arquivo a abrir — e
    // (d) que são TRECHOS DE UMA BASE, não o acervo inteiro de um assunto.
    //
    // ── A CONTRADIÇÃO QUE ENSINOU O MODELO A CHAMAR O CORPUS DE FRAGMENTO ─
    //
    // MEDIDO 2026-12-08, pelo relato do usuário: *"o sistema está sempre
    // capturando memória do rio sendo que isso era uma seção e não
    // conhecimento"*. A resposta do demo dizia, com todas as letras, que "o
    // documento fornecido não é completo ou estruturado", e listava os rios
    // de Goiás como se fossem o assunto da base.
    //
    // A busca estava certa — o bloco é que se apresentava como "o conteúdo
    // dos documentos anexados". O modelo lia um recorte de 552 chunks como um
    // documento inteiro e concluía, corretamente, que ele era fragmentado. O
    // fragmento era a ESCOLHA da busca; o acervo é sobre Goiás inteiro.
    //
    // No caminho do corpus a frase tem de dizer o que é verdade: são os
    // trechos que casaram com ESTA pergunta, escolhidos de um conjunto que
    // cobre muito mais assunto que este.
    if (eh_corpus) {
        bloco += "O texto abaixo são TRECHOS desta base, escolhidos por "
                 "similaridade com ESTA pergunta — não é o conteúdo inteiro da "
                 "base, nem um documento único. A base cobre goiás, seus rios, "
                 "bacias hidrográficas e história, e estes trechos são só a "
                 "parte que casou com a pergunta. Responda com o que está aqui. "
                 "Não peça o documento completo: ele não existe sob esta forma, "
                 "e os trechos são o que a busca tem. Se a pergunta exigir um "
                 "trecho que não está nestes excertos, diga o que falta em vez "
                 "de procurar o arquivo.\n\n";
    } else {
        bloco += "O texto abaixo É o conteúdo dos documentos anexados, já extraído "
                 "e escolhido por similaridade com a pergunta. Não há arquivo a "
                 "abrir: responda com o que está aqui. Se a pergunta exigir um "
                 "trecho que não está nestes excertos, diga o que falta em vez de "
                 "procurar o arquivo.\n\n";
    }
    std::size_t usado = bloco.size();
    // ── UM TETO DE TRECHOS, E NÃO SÓ DE CHARS ───────────────────────────
    //
    // MEDIDO 2026-11-26, no demo: um livro de 611k chars vira 513 chunks de
    // 263 chars. O orçamento de 39.264 chars cabia **149 chunks** — e o
    // prompt saía com 13.372 tokens de 149 fragmentos soltos.
    //
    // O problema não é o tamanho: é a GRANULARIDADE. 149 trechos de um
    // parágrafo cada não dão ao modelo um argumento, dão um índice remissivo.
    // O ZVEC hierarquiza (poucos trechos densos, o resto no índice); este
    // bloco despejava tudo o que cabia.
    //
    // O TETO É 24, e o número vem da conta: com 263 chars por trecho, 24
    // trechos são ~6.300 chars (~2.000 tokens) — o que deixa a maior parte
    // do contexto para o documento do turno e para a resposta. E 24 trechos
    // de 263 chars cobrem ~6.300 chars de conteúdo real, que é mais que o
    // suficiente para o modelo reconhecer o assunto.
    //
    // Acima disso o ganho marginal é nulo: os trechos 25..149 são os que o
    // Madhava ranqueou mais baixo, e estão ali só porque CABIAM.
    constexpr std::size_t kMaxTrechos = 24;
    // ── O ANEXO DO VISITANTE TEM LUGAR GARANTIDO (2026-12-02) ────────────
    //
    // MEDIDO no demo público: um PDF de 15 MB anexado pelo visitante e a BASE
    // PÚBLICA com 552 trechos de Goiás entram no MESMO arquivo combinado e são
    // ranqueados juntos, sem cota por fonte. O ranking do Madhava escolhe os
    // 24 melhores — e o anexo, com poucos trechos e vocabulário próprio,
    // disputa contra 552 trechos de outro assunto.
    //
    // O sintoma que o dono da árvore relatou — *"ele tem memória permanente de
    // seção e não lê os anexos"* — é este: o corpus não foi projetado para
    // vencer, mas ele TEM volume.
    //
    // A cota é de METADE, e não "o anexo primeiro": se o anexo tem 3 trechos
    // relevantes e o corpus tem 20 melhores para a pergunta, metade é o que
    // deixa o visitante ver o próprio documento SEM apagar a base que o
    // produto promete consultar.
    //
    // SÓ SE APLICA QUANDO HÁ OS DOIS. Um turno só de corpus (o caso comum do
    // demo) ou só de anexo mantém exatamente o comportamento anterior — a
    // cota não pode virar um teto de 12 para quem só tem 24.
    constexpr std::size_t kQuotaAnexo = kMaxTrechos / 2;
    bool tem_anexo = false, tem_corpus = false;
    for (std::size_t i = 0; i < shas.size(); ++i) {
        const int o = origem_do_documento(i);
        if (o == 1) tem_anexo = true;
        if (o == 2) tem_corpus = true;
    }
    const bool misto = tem_anexo && tem_corpus;

    int incluidos = 0;
    // DUAS PASSADAS quando o arquivo mistura as duas fontes: a primeira leva o
    // ANEXO até a cota, a segunda completa com o que o ranking já ordenou.
    // Com uma fonte só, `passadas = 1` e o laço é o de antes.
    const int passadas = misto ? 2 : 1;
    for (int passada = 0; passada < passadas; ++passada) {
    for (const auto& linha : resultados) {
        if (linha.indice < 0 || static_cast<std::size_t>(linha.indice) >= textos.size()) {
            continue;
        }
        const std::size_t k = static_cast<std::size_t>(linha.indice);
        const std::uint32_t d = dono[k];
        if (misto) {
            const bool eh_do_anexo = origem_do_documento(d) == 1;
            if (passada == 0 && !eh_do_anexo) continue;
            if (passada == 1 && eh_do_anexo) continue;   // já contado
            if (passada == 0 && incluidos >= static_cast<int>(kQuotaAnexo)) break;
        }
        const std::size_t alvo = mapa_dono.empty()
            ? static_cast<std::size_t>(d)
            : (d < mapa_dono.size() ? mapa_dono[d] : anexos_.size());
        // ── O RÓTULO CITA O NOME, NÃO O SHA (§177.43, item 1) ────────────
        //
        // MEDIDO 2026-12-01: o bloco do corpus saía com o SHA-256 do arquivo
        // no lugar do nome — "## dcf9e079…d14e, pagina 1". Verificável e
        // ilegível: o visitante não pode conferir pelo título, e o modelo
        // não pode citar "Goiás.txt".
        //
        // O `shas` do WNXD carrega, por documento, ou o sha256 (anexo) ou o
        // nome do arquivo (corpus). A distinção é o TAMANHO: 64 caracteres
        // hexadecimais são um sha256; qualquer outra coisa é um nome.
        //
        // Quando o nome não existe, o rótulo cai para "documento" — nunca
        // para o sha, que é o que a árvore fazia.
        auto nome_do_documento = [&](std::size_t idx) -> std::string {
            if (eh_corpus) {
                if (idx < shas.size() && !shas[idx].empty()) {
                    const std::string& v = shas[idx];
                    const bool eh_sha = v.size() == 64 &&
                        std::all_of(v.begin(), v.end(), [](unsigned char c) {
                            return std::isxdigit(c) != 0;
                        });
                    if (!eh_sha) return v;
                }
                return "documento";
            }
            return alvo < anexos_.size() ? anexos_[alvo].nome : std::string("anexo");
        };
        const std::string nome = nome_do_documento(d);
        // ── O ENDEREÇO ENTRA NO RÓTULO (§177: G1) ───────────────────────
        //
        // MEDIDO 2026-12-01: o bloco dizia `## livro.pdf (trecho)` e o modelo
        // não sabia ONDE o parágrafo estava — não podia citar a página nem
        // pedir o entorno com `Read(page=87)`, que já existe
        // (`tools.cpp:326`, 1.400 chars em 20 ms).
        //
        // A memória já fazia isso (`memoria/consulta.py:445`,
        // "[origem, pagina X de Y]"); o caminho do anexo — o do livro em PDF —
        // não. A diferença é entre "achei um parágrafo deste livro" e "achei o
        // parágrafo da página 87, e o Read abre as 86 a 88".
        //
        // `pagina == 0` é DESCONHECIDA (formato antigo, ou texto sem `\f` para
        // um `.md`/`.csv` que pagina uma vez só) e não vira "página 0" — um
        // número inventado seria pior que a ausência dele.
        const std::uint32_t pagina =
            k < paginas.size() ? paginas[k] : 0u;
        const std::string rotulo =
            pagina > 0 ? nome + ", pagina " + std::to_string(pagina) : nome;
        // ── O CORPUS NÃO É ANEXO, E O RÓTULO DIZIA QUE ERA (2026-12-02) ──
        //
        // MEDIDO no demo público: a pergunta "qual seu conhecimento" foi
        // respondida com "Com base nos trechos dos ANEXOS fornecidos, posso
        // resumir o conhecimento sobre Goiás e seus rios". O visitante não
        // anexou nada — o texto veio do CORPUS (`core/corpus.wnxc`, 552
        // trechos da Wikipédia de Goiás, injetado em todo turno).
        //
        // O modelo não errou: o bloco entrega `## Goiás.txt (trecho)` sem
        // dizer de onde vem, e `anexo` é a palavra que o resto do prompt usa.
        // Um modelo que cita a fonte errada é pior que um que não cita —
        // ele ensina o visitante a não conferir.
        //
        // `eh_corpus` já existia e decidia o `nome_do_documento`; faltava
        // chegar ao rótulo.
        //
        // ── O RÓTULO É POR CHUNK, NÃO DO ARQUIVO (2026-12-02) ────────────
        //
        // A primeira versão usava `eh_corpus`, que é do ARQUIVO. Num turno que
        // combina anexo e corpus — o caso do demo, onde o `_combinar_wnxc`
        // junta os dois num arquivo só — `eh_corpus` é verdadeiro e TODO
        // trecho saía como "(corpus)", inclusive os do anexo do visitante.
        //
        // O teste pegou: `test_quota_trechos`, caso "só anexo", via
        // `corpus=10 anexo=0` num arquivo que não tinha corpus nenhum.
        //
        // `origem_do_documento` responde por DOCUMENTO (o sha256 é do anexo, o
        // nome é do corpus), e é a mesma classificação que a cota usa — uma
        // resposta só para "de onde veio este trecho".
        const int o = origem_do_documento(d);
        const char* origem = (o == 2) ? "corpus" : "anexo";
        std::string pedaco = std::string("## ") + rotulo + " (" + origem +
                             ")\n" + textos[k] + "\n\n";
        if (incluidos >= static_cast<int>(kMaxTrechos)) break;
        if (usado + pedaco.size() > orcamento_chars && incluidos > 0) break;
        bloco += pedaco;
        usado += pedaco.size();
        ++incluidos;
    }
    }   // fecha a passada (2 quando o arquivo mistura anexo e corpus)
    if (incluidos == 0) return bloco_para_prompt(pergunta, turno_atual, 8);
    return bloco;
}

std::string RegistroAnexos::bloco_para_prompt(const std::string& pergunta,
                                              int turno_atual,
                                              std::size_t limite) const {
    // ── SÓ OS ANEXOS DESTE TURNO ─────────────────────────────────────────
    //
    // MEDIDO 2026-11-25, no demo: uma conversa acumulou 9 documentos (um
    // projeto estrutural, uma conta de água, um livro, 23 MB em disco). Toda
    // pergunta seguinte — inclusive "qual o prazo de entrega?", sem anexo
    // nenhum — recebia o prompt com os NOVE: 16.913 tokens.
    //
    // O orçamento de `orcamento_texto_anexo` (12.000 chars) é POR DOCUMENTO
    // e passava em cada um. Nove documentos sob o mesmo teto somam 9×.
    //
    // `relevantes()` continua vendo o registro inteiro, porque é o que a
    // MEDIÇÃO da análise precisa (a participação de cada documento de um
    // turno anterior continua sendo um fato). O que o PROMPT mostra é o que
    // o visitante acabou de entregar: um anexo antigo que ele quer
    // reconsiderar se alcança por `Read`, e o caminho está na lista.
    std::vector<AnexoPontuado> todos = relevantes(pergunta, limite);
    std::vector<AnexoPontuado> escolhidos;
    escolhidos.reserve(todos.size());
    for (const auto& l : todos) {
        if (l.anexo != nullptr && l.anexo->turno == turno_atual) {
            escolhidos.push_back(l);
        }
    }
    if (escolhidos.empty()) return "";

    // THE MARKER IS THE POINT.
    //
    // The heading says "attached by the visitor, NOT from the project" because the error
    // to avoid is the agent treating a drawing PDF as a file of the
    // repository — citing it as a corpus source, or trying to edit it.
    //
    // The path appears in full: the agent needs it for Read/Bash, and
    // guessing cost 24 turns in a session measured 2026-11-16.
    std::ostringstream bloco;
    // THE PROMPT IS IN ENGLISH, like the rest of the system prompt. The
    // visitor reads Portuguese; the model reads this.
    bloco << "\n\n# Files attached by the visitor (NOT part of the project)\n\n";
    bloco << "These files came from the visitor, not from the repository. Do "
             "not cite them as corpus sources and do not treat them as project "
             "code. Each path is real and readable.\n\n";
    for (const auto& linha : escolhidos) {
        const auto& a = *linha.anexo;
        bloco << "- [ANEXO] `" << a.nome << "` (" << a.media_type << ", "
              << (a.bytes >> 10) << " KB)\n";
        bloco << "  path: `" << a.caminho << "`\n";
        bloco << "  attached at turn " << a.turno
              << " · cited " << a.citacoes << "x"
              << " · weight " << std::fixed << std::setprecision(2) << a.peso << "\n";
        // HOW THE TEXT WAS OBTAINED — the field existed and was not shown.
        //
        // "texto" means a real text layer was extracted; "ilegivel" means there
        // was none and recognition produced nothing; "ocr" means it came from
        // pixels. Without this the agent cannot tell a born-digital PDF from a
        // scan, and the failure that causes is measured: a scanned document
        // came back as a 3-character text layer, the agent read those three
        // characters, and answered about a document it had not actually read.
        //
        // With the label the agent has a different move available: the block
        // already tells it how to ask for pixels (`it is media: read it with
        // Read`), and now it knows when that is the only option left.
        if (!a.extracao.empty() && a.extracao != "texto") {
            bloco << "  extraction: " << a.extracao;
            if (a.extracao == "ilegivel") {
                bloco << " (no text layer and recognition returned nothing — "
                         "do not opine on the content from the name alone)";
            }
            bloco << "\n";
        }
        // WHAT ACTUALLY HAPPENED, NEXT TO WHAT WAS MERELY MENTIONED.
        //
        // "cited Nx" counts mention in the question — and the word "files"
        // cited five documents at once. This says something else: whether the
        // agent opened the file. When false, the agent must OPEN it before
        // opining; when true, it already has the content in the conversation.
        if (a.lido) {
            bloco << "  the agent has already opened this file (turn "
                  << a.turno_lido << ")\n";
        } else {
            bloco << "  the agent has NOT opened this file yet — open it before "
                     "opining\n";
        }
        // THE TWO SHARES, as percentages. This is what tells the agent — and
        // whoever reads the transcript — how much of the analysis and of the
        // answer came from this document, rather than from the others.
        if (a.medidas_analise > 0 || a.medidas_resposta > 0) {
            bloco << "  relevance: "
                  << std::setprecision(0)
                  << (a.contribuicao_analise * 100.0) << "% of the analysis · "
                  << (a.contribuicao_resposta * 100.0) << "% of the answer"
                  << " (" << a.medidas_analise << "/" << a.medidas_resposta
                  << " measurements)\n";
        }
        // An excerpt of the CONTENT, not just the name. It is what lets the agent
        // decide whether this attachment answers the question before opening it.
        if (!a.texto_extraido.empty()) {
            std::string amostra = a.texto_extraido.substr(0, 240);
            for (auto& c : amostra) if (c == '\n' || c == '\r') c = ' ';
            bloco << "  content: " << amostra << "...\n";
        }
        if (a.eh_texto) {
            bloco << "  it is text: read it with Read\n";
        } else if (a.media_type.rfind("image/", 0) == 0 || a.media_type == "application/pdf") {
            bloco << "  it is media: read it with Read to receive the content "
                     "as a block\n";
        } else if (a.media_type ==
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" ||
                   a.media_type == "application/vnd.ms-excel" ||
                   a.media_type == "application/vnd.oasis.opendocument.spreadsheet") {
            // UMA PLANILHA É LIDA PELO `Read`, COMO TABELA.
            //
            // A mensagem anterior dizia "é binário: não é lido pelo Read, use
            // Bash (file, unzip, strings)" — e era o que o agente obedecia.
            // Medido 2026-11-18: ele rodava `unzip -l` num `.xlsx`, recebia a
            // lista de `xl/worksheets/sheet1.xml` e concluía que a planilha
            // não tinha dados. O extrator existia e nunca era chamado, porque
            // o prompt mandava pelo outro caminho.
            bloco << "  it is a spreadsheet: read it with Read — it comes back "
                     "as a table, one row per line, columns separated by tabs\n";
        } else {
            bloco << "  it is binary: not read by Read. Use Bash (file, unzip, "
                     "strings) or ask for the content as text.\n";
        }
    }
    return bloco.str();
}
}  // namespace winnex
