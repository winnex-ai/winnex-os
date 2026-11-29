// tools.cpp — Read, Write, Edit, Bash.

#include "winnex/tools.hpp"

#include "winnex/context.hpp"   // elide_stable: the cut applied at dispatch
#include "winnex/checkpoint.hpp"
#include "winnex/anexo.hpp"   // texto_extraido_cacheado: o texto que substitui o bloco
#include "winnex/anexos.hpp"  // RegistroAnexos: o texto que ja' foi extraido no recebimento
#include "winnex/media.hpp"
#include "winnex/worm.hpp"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>   // std::uint64_t: explicito, nao herdado de outro header
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstdlib>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <map>

namespace fs = std::filesystem;

namespace winnex {
namespace {


// O texto que o REGISTRO já tem para um arquivo, por sha256 do conteúdo.
//
// POR QUE O SHA256 E NÃO O CAMINHO: o mesmo documento chega com outro nome
// (copiado, baixado de novo) e o `receber_anexo` grava uma cópia própria em
// `anexos/<sha>/`. O caminho do `Read` pode ser o do gateway, o do motor, ou o
// que o modelo escreveu a partir da lista — o conteúdo é o que identifica.
//
// Devolve vazio quando o registro não conhece o arquivo, e o chamador extrai.
std::string texto_do_registro(const std::string& caminho_registro,
                              const std::string& arquivo) {
    // Mesma janela do hash que o registro usa (4 MB iniciais — o chamador de
    // `receber_anexo` grava `sha256` sobre esse prefixo). Uma janela diferente
    // daria um sha que nunca casa, e o registro pareceria vazio sem dizer por
    // quê.
    std::ifstream entrada(arquivo, std::ios::binary);
    if (!entrada) return "";
    std::string bytes((std::istreambuf_iterator<char>(entrada)),
                      std::istreambuf_iterator<char>());
    const std::size_t limite = 4u << 20;
    if (bytes.size() > limite) bytes.resize(limite);
    const std::string sha = winnex::hex_sha256(bytes);
    if (sha.empty()) return "";
    winnex::RegistroAnexos registro(caminho_registro);
    for (const auto& anexo : registro.todos()) {
        if (anexo.sha256 == sha && !anexo.texto_extraido.empty()) {
            return anexo.texto_extraido;
        }
    }
    return "";
}


// Rejects a write that would escape the allowed root through a symlink or
// "..". Checked on the resolved path, not the textual one.
bool within_root(const ToolContext& context, const fs::path& resolved, std::string* error) {
    if (context.allowed_root.empty()) return true;

    const std::string path_text = resolved.string();
    std::error_code ec;

    auto inside = [&](const std::string& candidate) {
        const fs::path root = fs::weakly_canonical(candidate, ec);
        if (ec) return false;
        const std::string root_text = root.string();
        return path_text == root_text || path_text.rfind(root_text + "/", 0) == 0;
    };

    if (inside(context.allowed_root)) return true;
    for (const auto& extra : context.extra_roots) {
        if (inside(extra)) return true;
    }

    std::string roots = context.allowed_root;
    for (const auto& extra : context.extra_roots) roots += ", " + extra;
    *error = "path is outside the allowed roots (" + roots + "): " + path_text;
    return false;
}

// bubblewrap is the confinement tool on Linux; without it a shell cannot be
// bounded by path, only by user permissions.
// Checks that bubblewrap can actually create a sandbox, not merely that the
// binary exists. Inside a container the binary is often installed while the
// kernel forbids unprivileged user namespaces, so `bwrap` is present and
// fails every call. Probing once at startup turns a per-command failure into
// a single decision, and lets the caller say plainly whether the shell is
// confined.
bool bwrap_available() {
    static const bool usable = [] {
        if (::access("/usr/bin/bwrap", X_OK) != 0) return false;
        const int rc = std::system(
            "/usr/bin/bwrap --ro-bind / / --dev /dev --unshare-all /bin/true "
            ">/dev/null 2>&1");
        return rc == 0;
    }();
    return usable;
}

// Records a file before it is changed, so the turn can be undone.
//
// Returns false only when a checkpoint was requested and could not be taken.
// A write that cannot be undone is refused rather than performed: "the undo
// does not cover this change" is a worse surprise than a refused write.
bool record_before_write(const ToolContext& context, const std::string& path,
                         std::string* error) {
    if (context.checkpoints == nullptr) return true;
    const int turn = context.current_turn ? *context.current_turn : 0;
    return context.checkpoints->record(turn, context.turn_label, path, error);
}

std::string shell_quote(const std::string& text) {
    std::string quoted = "'";
    for (char c : text) {
        if (c == '\'') quoted += "'\\''";
        else quoted += c;
    }
    quoted += "'";
    return quoted;
}

}  // namespace

// --- ToolResult ------------------------------------------------------------

// Replaces invalid UTF-8 with U+FFFD. Tool output is arbitrary bytes — a
// binary file read by mistake, a command emitting Latin-1, a truncated
// multibyte sequence from a killed process. nlohmann throws on invalid UTF-8
// when serialising, and that exception killed a measured run outright: the
// whole task returned zero turns because one tool result held 0xE2 at an
// unexpected offset.
std::string sanitise_utf8(const std::string& input) {
    std::string out;
    out.reserve(input.size());
    const auto* bytes = reinterpret_cast<const unsigned char*>(input.data());
    const std::size_t n = input.size();

    for (std::size_t i = 0; i < n;) {
        const unsigned char c = bytes[i];
        std::size_t length = 0;
        if (c < 0x80) length = 1;
        else if ((c & 0xE0) == 0xC0) length = 2;
        else if ((c & 0xF0) == 0xE0) length = 3;
        else if ((c & 0xF8) == 0xF0) length = 4;

        bool valid = length > 0 && i + length <= n;
        if (valid) {
            for (std::size_t k = 1; k < length; ++k) {
                if ((bytes[i + k] & 0xC0) != 0x80) { valid = false; break; }
            }
        }
        if (valid && length == 3) {
            // Reject overlong encodings and surrogates, which are invalid
            // even though their byte shape looks right.
            const unsigned cp = ((c & 0x0Fu) << 12) | ((bytes[i + 1] & 0x3Fu) << 6) |
                                (bytes[i + 2] & 0x3Fu);
            if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) valid = false;
        }

        if (valid) {
            out.append(input, i, length);
            i += length;
        } else {
            out += "\xEF\xBF\xBD";   // U+FFFD replacement character
            ++i;
        }
    }
    return out;
}


ToolResult ToolResult::ok(std::string output) {
    ToolResult result;
    result.output = std::move(output);
    result.is_error = false;
    return result;
}

ToolResult ToolResult::error(std::string message) {
    ToolResult result;
    result.output = std::move(message);
    result.is_error = true;
    return result;
}

ToolResult ToolResult::from_plugin_json(const std::string& json_text) {
    if (json_text.empty()) {
        return error("the plugin answered with nothing");
    }
    const json parsed = json::parse(json_text, nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded() || !parsed.is_object()) {
        // Show the first part of what came back: a plugin returning a bare
        // string is a plugin to fix, and the output is the only clue.
        return error("the plugin answered with something that is not a "
                     "{\"output\":...} object: " +
                     json_text.substr(0, 200));
    }
    ToolResult result;
    if (parsed.contains("output") && parsed["output"].is_string()) {
        result.output = parsed["output"].get<std::string>();
    } else {
        // An object shaped wrong is still wrong. Echoing the raw JSON into
        // `output` would hand the model `{}` as if it were a tool result.
        result.output = "the plugin's answer has no \"output\" string: " +
                        json_text.substr(0, 200);
        result.is_error = true;
        return result;
    }
    result.is_error = parsed.value("is_error", false);
    return result;
}

// --- Path resolution -------------------------------------------------------

std::string resolve_path(const ToolContext& context, const std::string& path, std::string* error) {
    if (path.empty()) {
        *error = "path is empty";
        return "";
    }

    fs::path candidate(path);
    if (!candidate.is_absolute()) candidate = fs::path(context.working_dir) / candidate;

    std::error_code ec;
    // weakly_canonical resolves symlinks and ".." for the part that exists,
    // and normalises the rest. That is what makes the root check meaningful.
    const fs::path resolved = fs::weakly_canonical(candidate, ec);
    if (ec) {
        *error = "cannot resolve path: " + ec.message();
        return "";
    }
    if (!within_root(context, resolved, error)) return "";
    return resolved.string();
}

bool is_writable(const ToolContext& context, const std::string& path, std::string* error) {
    if (context.writable_paths.empty()) return true;

    std::error_code ec;
    const fs::path resolved = fs::weakly_canonical(path, ec);
    if (ec) {
        if (error) *error = "cannot resolve " + path + ": " + ec.message();
        return false;
    }
    const std::string resolved_text = resolved.string();

    // The declared paths may be absolute, or relative to the working
    // directory; both forms appear in real foundation files. A trailing slash
    // is normalised away so "src/" and "src" behave the same.
    std::string list;
    for (const auto& declared : context.writable_paths) {
        if (declared.empty()) continue;
        fs::path candidate(declared);
        if (!candidate.is_absolute()) candidate = fs::path(context.working_dir) / candidate;

        std::error_code inner;
        fs::path root = fs::weakly_canonical(candidate, inner);
        if (inner) root = candidate.lexically_normal();

        std::string root_text = root.string();
        while (root_text.size() > 1 && root_text.back() == '/') root_text.pop_back();

        if (resolved_text == root_text ||
            resolved_text.compare(0, root_text.size() + 1, root_text + "/") == 0) {
            return true;
        }
        if (!list.empty()) list += ", ";
        list += root_text;
    }

    if (error) {
        *error = "winnex_foundation.json restricts writes to " + list +
                 ", and " + resolved_text +
                 " is outside them. Read it if you need the contents; ask the "
                 "user to add the path if the change is intended.";
    }
    return false;
}

// --- Read ------------------------------------------------------------------

ToolResult tool_read(const ToolContext& context, const std::string& file_path,
                     int offset, int limit, int page) {
    std::string error;
    const std::string path = resolve_path(context, file_path, &error);
    if (path.empty()) return ToolResult::error(error);

    // ── A PAGINA PEDIDA, ANTES DE QUALQUER EXTRACAO ──────────────────────
    //
    // MEDIDO 2026-11-23: o visitante perguntou o resumo da pagina 82 de um
    // livro de 140 paginas. O modelo respondeu que a pagina nao estava no
    // texto extraido -- e estaba certo. `texto_extraido_cacheado` para em
    // 64 KiB (pagina 41 deste livro), e o orcamento do prompt em 12.000
    // chars (pagina 13). Nao existia caminho nenhum ate' a pagina 82.
    //
    // Com `page`, o motor le UMA pagina do PDF: 1.400 chars, 20 ms. E' o
    // que torna "resumo da pagina N" uma pergunta respondivel.
    if (page > 0) {
        const std::string type = winnex::sniff_media_type(path);
        if (type != "application/pdf") {
            return ToolResult::error(
                "`page` only applies to a PDF; this file is " +
                (type.empty() ? std::string("not a recognised document") : type));
        }
        const int total = winnex::paginas_do_pdf(path);
        if (total > 0 && page > total) {
            return ToolResult::error(
                fs::path(path).filename().string() + " has " + std::to_string(total) +
                " pages; there is no page " + std::to_string(page));
        }
        const std::string texto = winnex::texto_da_pagina(path, page);
        if (texto.empty()) {
            return ToolResult::error(
                "page " + std::to_string(page) + " of " +
                fs::path(path).filename().string() +
                " has no extractable text (it may be a scanned image without a text layer)");
        }
        return ToolResult::ok(
            "(page " + std::to_string(page) +
            (total > 0 ? " of " + std::to_string(total) : std::string()) +
            " of " + fs::path(path).filename().string() + ")\n\n" + texto);
    }

    // A picture or a PDF is READ, not transcribed.
    //
    // Before this, Read opened a PNG as bytes and returned mojibake cut at the
    // result limit — the model was told the file existed and never shown it,
    // which for "what is wrong with this screenshot" is the difference between
    // an answer and a guess.
    {
        const std::string media_type = winnex::sniff_media_type(path);
        if (!media_type.empty()) {
            if (media_type == "application/pdf") {
                // THE TEXT COMES FIRST. THE BINARY BLOCK IS THE FALLBACK.
                //
                // MEASURED 2026-11-18, in a real conversation: a 96 KB PDF was
                // attached, the engine extracted 7,217 bytes of text from it,
                // and `Read` sent the PDF as base64 anyway. The provider
                // answered `[Unsupported document type: application/pdf]` — the
                // model was told the file existed and never saw its content,
                // and the agent told the visitor it could not open a document
                // that had already been extracted.
                //
                // WHY THE TEXT IS THE DEFAULT, NOT THE CONSOLATION
                // ------------------------------------------------
                // The same document, both ways, measured:
                //
                //   PDF as base64      ~128,609 chars  ~32,152 tokens
                //   extracted text       7,217 chars    ~1,804 tokens
                //
                // 17.8x cheaper, and it is what the model actually reasons
                // over — a scanned page and a text layer both arrive as words.
                // The block preserves layout a text layer does not, so it is
                // kept for the case where the text is empty (a scan without a
                // layer) or where the caller explicitly wants the pages.
                //
                // SAVING TOKENS IS THE OBJECTIVE, NOT A SIDE EFFECT: sending
                // base64 of a PDF is paying 32k tokens for bytes the model
                // cannot read directly when 1.8k of text says the same thing.
                std::string extracao;
                // ── O REGISTRO ANTES DO EXTRATOR ────────────────────────
                //
                // O texto deste arquivo JA' FOI EXTRAIDO quando ele foi
                // recebido: `AnexoRegistro::texto_extraido` guarda o mesmo
                // `pdftotext` que este `Read` ia rodar de novo. MEDIDO
                // 2026-11-23: um PDF de 10,9 MB leva ~1,45 s por extracao, e
                // o agente o le mais de uma vez por conversa.
                //
                // O registro e' a FONTE PARA O TEXTO INTEIRO, nao para uma
                // fatia: e' o que o recebimento guardou, sem o orcamento do
                // prompt (`orcamento_texto_anexo` e' do contexto de ENVIO, e
                // o `Read` e' justamente o caminho do modelo para o RESTO).
                // Se o registro nao tiver o arquivo — sessao sem registro,
                // arquivo novo no disco — cai no extrator, que e' o
                // comportamento de antes.
                if (!context.caminho_registro_anexos.empty()) {
                    const std::string do_registro =
                        texto_do_registro(context.caminho_registro_anexos, path);
                    if (!do_registro.empty()) {
                        return ToolResult::ok(
                            "(the document " + fs::path(path).filename().string() +
                            " was read as text from the attachment registry; "
                            "no extraction was run)\n\n" + do_registro);
                    }
                }
                const std::string texto = texto_extraido_cacheado(
                    path, media_type, &extracao);
                if (!texto.empty() && extracao != "ilegivel") {
                    return ToolResult::ok(
                        "(the document " + fs::path(path).filename().string() +
                        " was read as text; extraction: " + extracao + ")\n\n" +
                        texto);
                }
                // No usable text: the block is the only way to show the pages.
                if (!context.aceita_documento) {
                    return ToolResult::error(
                        "no text could be extracted from " +
                        fs::path(path).filename().string() +
                        " (it may be a scan without a text layer), and this "
                        "provider does not accept PDF blocks — the pages cannot "
                        "be shown");
                }
                const winnex::MediaLoad loaded = winnex::load_document(path);
                if (!loaded.ok) return ToolResult::error(loaded.error);
                ToolResult result = ToolResult::ok(
                    "(attached a PDF: " + fs::path(path).filename().string() + ", " +
                    media_type + "; no text layer, so the pages travel as images)");
                result.extra_blocks.push_back(loaded.block);
                return result;
            }
            // A PLANILHA É LIDA COMO TABELA, E SEMPRE COMO TEXTO.
            //
            // Ela não tem "bloco" alternativo: não existe forma de mandar um
            // `.xlsx` ao modelo que ele leia melhor que as células em texto.
            // Então aqui não há fallback — ou sai a tabela, ou o erro diz por
            // quê.
            //
            // MEDIDO 2026-11-18: sem este ramo, o `Read` de um `.xlsx` caía no
            // caminho de arquivo binário (`file` + `strings`), e o agente
            // gastava os turnos escrevendo `python3 -c "import zipfile..."` à
            // mão até `max_turns`.
            if (media_type ==
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" ||
                media_type == "application/vnd.ms-excel" ||
                media_type == "application/vnd.oasis.opendocument.spreadsheet") {
                std::string extracao;
                const std::string texto = texto_extraido_cacheado(
                    path, media_type, &extracao);
                if (!texto.empty() && extracao != "ilegivel") {
                    return ToolResult::ok(
                        "(the spreadsheet " + fs::path(path).filename().string() +
                        " was read as a table; extraction: " + extracao +
                        ". Lines are rows, columns are separated by tabs, "
                        "each sheet starts with '## name')\n\n" + texto);
                }
                return ToolResult::error(
                    "the spreadsheet " + fs::path(path).filename().string() +
                    " could not be read: no table extractor produced output. "
                    "The file may be encrypted, or the format is not the OOXML "
                    "one this engine reads.");
            }
            const winnex::MediaLoad loaded = winnex::load_image(path);
            if (!loaded.ok) return ToolResult::error(loaded.error);
            ToolResult result = ToolResult::ok(
                "(attached an image: " + fs::path(path).filename().string() + ", " +
                media_type + ")");
            result.extra_blocks.push_back(loaded.block);
            return result;
        }
    }

    std::error_code ec;
    const auto size = fs::file_size(path, ec);
    if (ec) return ToolResult::error("cannot read " + path + ": " + ec.message());
    if (size == 0) return ToolResult::ok("(file is empty)");
    if (static_cast<std::size_t>(size) > context.max_read_bytes) {
        return ToolResult::error(
            "file is " + std::to_string(size) + " bytes, above the " +
            std::to_string(context.max_read_bytes) +
            " byte limit; read a range with offset/limit or use Bash");
    }

    std::ifstream input(path);
    if (!input) return ToolResult::error("cannot open " + path);

    std::vector<std::string> lines;
    std::string line;
    while (std::getline(input, line)) lines.push_back(line);

    const int start = offset > 0 ? offset - 1 : 0;   // 1-based, as the model expects
    if (start >= static_cast<int>(lines.size())) {
        return ToolResult::error("offset " + std::to_string(offset) + " is past the end (" +
                                 std::to_string(lines.size()) + " lines)");
    }

    // 2000 lines by default, which is what the tool spec promises and what a
    // caller switching agents expects.
    //
    // MEASURED MISTAKE, corrected: there was no default limit at all, so a
    // 20,000-line file was read whole and then cut to 8,000 characters by the
    // dispatcher — the model paid for 8,000 characters of a file it had asked
    // to see and got 2% of it, with no indication that 98% existed.
    constexpr int default_line_limit = 2000;
    const int effective_limit = limit > 0 ? limit : default_line_limit;
    const size_t end = std::min(lines.size(),
                                static_cast<size_t>(start) + static_cast<size_t>(effective_limit));

    // `cat -n` format: the model references `file:line` and needs the numbers.
    std::ostringstream out;
    for (size_t i = start; i < end; ++i) {
        out << (i + 1) << '\t' << lines[i];
        if (i + 1 < end) out << '\n';
    }

    // Say so when there is more. A read that silently stops looks complete,
    // and the model concludes the file ends there — which is how an agent
    // reports "there are 40 functions" for a file that has 900.
    if (end < lines.size()) {
        out << "\n[showing lines " << (start + 1) << "-" << end << " of "
            << lines.size() << "; call again with offset " << (end + 1)
            << " for the rest]";
    }

    // A single very long line (minified code, a one-line JSON) is a Read that
    // "succeeded" and returned nothing useful. Name the case instead of
    // letting the dispatcher cut it silently.
    int long_lines = 0;
    for (size_t i = start; i < end; ++i) {
        if (lines[i].size() > 2000) ++long_lines;
    }
    if (long_lines > 0) {
        out << "\n[" << long_lines << " line(s) over 2,000 characters; this file "
               "may be generated or minified — search it with Grep instead]";
    }

    return ToolResult::ok(out.str());
}

// --- Write -----------------------------------------------------------------

ToolResult tool_write(const ToolContext& context, const std::string& file_path,
                      const std::string& content) {
    // Container mode: the file is written from inside the box, as root, and
    // the host's root restriction does not apply — the box is the boundary.
    // Path resolution against the host is skipped on purpose: it is what made
    // `Write /usr/local/bin/x` fail while `Bash > /usr/local/bin/x` worked, and
    // a mode whose rule differs by which tool you pick is not a rule.
    if (!context.container_name.empty() && !context.dry_run) {
        if (context.dry_run) return ToolResult::ok("(dry run) would write to " + file_path);
        return container_write(context, file_path, content);
    }

    std::string error;
    const std::string path = resolve_path(context, file_path, &error);
    if (path.empty()) return ToolResult::error(error);

    // Checked before the dry-run branch: a preview that shows a write the
    // project forbids should say so, not pretend it would work.
    {
        std::string writable_error;
        if (!is_writable(context, path, &writable_error)) {
            return ToolResult::error(writable_error);
        }
    }

    if (context.dry_run) {
        return ToolResult::ok("(dry run) would write " + std::to_string(content.size()) +
                              " bytes to " + path);
    }

    // Replace is the documented behaviour, but doing it in silence is not:
    // a Write that discards 400 lines because the model misread a path looks
    // exactly like a Write that created a file. The caller is told which it
    // was, and how much it replaced.
    std::error_code ec;
    const auto previous_size = fs::exists(path, ec) ? fs::file_size(path, ec) : 0;
    const bool replaced = fs::exists(path, ec);

    {
        std::string checkpoint_error;
        if (!record_before_write(context, path, &checkpoint_error)) {
            return ToolResult::error("refusing to write " + path + ": " +
                                     checkpoint_error +
                                     " — the change could not be undone");
        }
    }

    const fs::path parent = fs::path(path).parent_path();
    if (!parent.empty()) fs::create_directories(parent, ec);

    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) return ToolResult::error("cannot open " + path + " for writing");
    output.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!output) return ToolResult::error("write failed for " + path);

    std::string message = replaced
        ? "replaced " + path + " (" + std::to_string(previous_size) + " bytes) with " +
              std::to_string(content.size()) + " bytes"
        : "created " + path + " (" + std::to_string(content.size()) + " bytes)";
    return ToolResult::ok(message);
}

// --- Edit ------------------------------------------------------------------

ToolResult tool_edit(const ToolContext& context, const std::string& file_path,
                     const std::string& old_string, const std::string& new_string,
                     bool replace_all) {
    if (old_string.empty()) return ToolResult::error("old_string is empty");
    // A no-op edit reports success and writes the file back unchanged. The
    // model reads "replaced 1 occurrence" and believes a change happened.
    // Refusing names the mistake instead of hiding it.
    if (old_string == new_string) {
        return ToolResult::error(
            "old_string and new_string are identical, so this edit would change "
            "nothing; supply the replacement text you actually want");
    }

    // Container mode: read, replace, write back — all inside the box, so the
    // host's path rules never come into it.
    if (!context.container_name.empty()) {
        std::string existing;
        std::string read_error;
        if (!container_read(context, file_path, &existing, &read_error)) {
            return ToolResult::error("cannot read " + file_path + " inside the container: " +
                                     read_error);
        }
        const std::size_t at = existing.find(old_string);
        if (at == std::string::npos) {
            return ToolResult::error("old_string does not appear in " + file_path);
        }
        const std::size_t second = existing.find(old_string, at + old_string.size());
        if (second != std::string::npos && !replace_all) {
            return ToolResult::error("old_string appears more than once in " + file_path +
                                     "; supply more context or set replace_all");
        }
        std::string updated;
        if (replace_all) {
            std::size_t from = 0;
            while ((from = existing.find(old_string, from)) != std::string::npos) {
                updated += existing.substr(0, from);
                updated += new_string;
                existing.erase(0, from + old_string.size());
                from = 0;
            }
            updated += existing;
        } else {
            updated = existing.substr(0, at) + new_string + existing.substr(at + old_string.size());
        }
        if (context.dry_run) return ToolResult::ok("(dry run) would edit " + file_path);
        return container_write(context, file_path, updated);
    }

    std::string error;
    const std::string path = resolve_path(context, file_path, &error);
    if (path.empty()) return ToolResult::error(error);

    // Edit writes the file back, so it obeys the same restriction as Write.
    // Enforcing only on Write would leave the lock open through the other door.
    {
        std::string writable_error;
        if (!is_writable(context, path, &writable_error)) {
            return ToolResult::error(writable_error);
        }
    }

    std::ifstream input(path, std::ios::binary);
    if (!input) return ToolResult::error("cannot open " + path + " — read it first");
    std::string content((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    input.close();

    // Count every occurrence even when only one is needed: the refusal
    // message quotes the count, and "2 times" for a string that occurs three
    // times is a small lie the model may act on.
    std::vector<size_t> hits;
    for (size_t at = content.find(old_string); at != std::string::npos;
         at = content.find(old_string, at + 1)) {
        hits.push_back(at);
    }

    if (hits.empty()) {
        return ToolResult::error(
            "old_string not found in " + path +
            "; read the file and copy the exact text, including indentation");
    }
    if (hits.size() > 1 && !replace_all) {
        return ToolResult::error(
            "old_string occurs " + std::to_string(hits.size()) +
            " times in " + path + "; include more context to make it unique, "
            "or pass replace_all");
    }

    std::string updated;
    if (replace_all) {
        updated.reserve(content.size());
        size_t cursor = 0;
        for (size_t at : hits) {
            updated.append(content, cursor, at - cursor);
            updated += new_string;
            cursor = at + old_string.size();
        }
        updated.append(content, cursor, std::string::npos);
    } else {
        updated = content;
        updated.replace(hits[0], old_string.size(), new_string);
    }

    if (context.dry_run) {
        return ToolResult::ok("(dry run) would replace " + std::to_string(hits.size()) +
                              " occurrence(s) in " + path);
    }

    {
        std::string checkpoint_error;
        if (!record_before_write(context, path, &checkpoint_error)) {
            return ToolResult::error("refusing to edit " + path + ": " +
                                     checkpoint_error +
                                     " — the change could not be undone");
        }
    }

    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) return ToolResult::error("cannot write " + path);
    output.write(updated.data(), static_cast<std::streamsize>(updated.size()));
    if (!output) return ToolResult::error("write failed for " + path);

    return ToolResult::ok("replaced " + std::to_string(hits.size()) + " occurrence(s) in " + path);
}

// --- Bash ------------------------------------------------------------------

CommandOutput run_command(const std::string& command, const std::string& working_dir,
                          int timeout_seconds, std::size_t max_output_bytes) {
    CommandOutput result;

    int pipe_fds[2];
    if (::pipe(pipe_fds) != 0) {
        result.text = std::string("cannot create pipe: ") + std::strerror(errno);
        return result;
    }

    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipe_fds[0]);
        ::close(pipe_fds[1]);
        result.text = std::string("cannot fork: ") + std::strerror(errno);
        return result;
    }

    if (pid == 0) {
        // Child: own process group so the timeout can kill the whole tree,
        // not just the shell (a shell that spawned `sleep 1000` would survive
        // a kill of the shell alone).
        ::setpgid(0, 0);
        ::close(pipe_fds[0]);
        ::dup2(pipe_fds[1], STDOUT_FILENO);
        ::dup2(pipe_fds[1], STDERR_FILENO);
        ::close(pipe_fds[1]);
        if (!working_dir.empty() && ::chdir(working_dir.c_str()) != 0) {
            std::fprintf(stderr, "cannot enter %s: %s\n", working_dir.c_str(), std::strerror(errno));
            ::_exit(126);
        }
        ::execl("/bin/sh", "sh", "-c", command.c_str(), static_cast<char*>(nullptr));
        std::fprintf(stderr, "cannot exec /bin/sh: %s\n", std::strerror(errno));
        ::_exit(127);
    }

    ::close(pipe_fds[1]);

    // Non-blocking read with a deadline, so a command that never exits is cut
    // off rather than hanging the session.
    const int flags = ::fcntl(pipe_fds[0], F_GETFL, 0);
    ::fcntl(pipe_fds[0], F_SETFL, flags | O_NONBLOCK);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_seconds);
    std::string output;
    char buffer[8192];

    while (true) {
        const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();

        if (remaining <= 0) {
            result.timed_out = true;
            ::kill(-pid, SIGKILL);
            break;
        }

        pollfd entry{pipe_fds[0], POLLIN, 0};
        const int ready = ::poll(&entry, 1, 100);
        if (ready < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (ready == 0) continue;   // nothing yet; the deadline above still applies

        const ssize_t got = ::read(pipe_fds[0], buffer, sizeof(buffer));
        if (got > 0) {
            if (output.size() < max_output_bytes) {
                const size_t room = max_output_bytes - output.size();
                output.append(buffer, std::min(static_cast<size_t>(got), room));
                if (static_cast<size_t>(got) > room) result.truncated = true;
            } else {
                result.truncated = true;
            }
            continue;
        }
        if (got == 0) break;                       // EOF
        if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
    }

    ::close(pipe_fds[0]);

    int status = 0;
    // Reap. WNOHANG in a loop so a hung grandchild cannot block this call.
    for (int attempt = 0; attempt < 50; ++attempt) {
        const pid_t done = ::waitpid(pid, &status, WNOHANG);
        if (done == pid) break;
        if (done < 0 && errno == ECHILD) break;
        struct timespec pause{0, 10 * 1000 * 1000};
        ::nanosleep(&pause, nullptr);
    }

    if (result.timed_out) {
        result.exit_code = -1;
    } else if (WIFEXITED(status)) {
        result.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        result.exit_code = 128 + WTERMSIG(status);
    }

    if (result.truncated) {
        output += "\n[output truncated at " + std::to_string(max_output_bytes) + " bytes]";
    }
    result.text = output;
    return result;
}

// Defined with the shell helpers further down, next to the run_command they
// depend on; declared here because tool_bash calls them.
std::string shell_output(const std::string& command, const std::string& cwd);
void record_shell_changes(const ToolContext& context, const std::string& before_text,
                          std::vector<std::string>* criados = nullptr);

// Splits a shell command into the segments that could each run on their own.
//
// WHY NOT A PREFIX MATCH
// ----------------------
// The previous check tested whether the whole command STARTED with the
// forbidden string. Measured on this machine, with deny_commands ["rm -rf"]:
//
//     rm -rf build          -> blocked
//     cd . && rm -rf build  -> RAN, and the directory was gone
//     /bin/rm -rf build     -> RAN, and the directory was gone
//     x=1; rm -rf build     -> RAN, and the directory was gone
//
// Anything before the command defeated the rule. A control that any prefix
// disables is a convention, not a control.
//
// WHY NOT A SUBSTRING SEARCH
// --------------------------
// The opposite mistake: `echo "rm -rf is dangerous"` and
// `grep -r "rm -rf" docs/` both contain the string and delete nothing. Refusing
// them would make the rule lie in the other direction — it would block work
// that is safe, and a rule that blocks safe work gets removed by the user.
//
// WHAT THIS DOES INSTEAD
// ----------------------
// Splits on the separators that start a new command (; & | newline && ||), on
// command substitution ($( and backtick), and strips a leading assignment or
// `sudo`/`command`/`exec` wrapper. Each resulting segment is then matched by
// prefix. `cd . && rm -rf build` becomes two segments, and the second one is
// caught. `echo "rm -rf"` stays one segment that starts with `echo`, so it is
// not.
//
// HONEST LIMIT: this is a heuristic over shell text, and shell text is Turing
// complete. It defeats every prefix the model actually reaches for — measured
// above — and it does not try to defeat deliberate obfuscation (a base64 blob
// piped to sh). The sandbox (bwrap) and the allowed root are the real
// boundary; this is the project's stated policy, enforced where it can be.
std::vector<std::string> shell_segments(const std::string& command) {
    std::vector<std::string> segments;
    std::string current;
    auto flush = [&] {
        std::size_t first = current.find_first_not_of(" \t\n");
        if (first != std::string::npos) {
            std::string piece = current.substr(first);
            std::size_t last = piece.find_last_not_of(" \t\n");
            if (last != std::string::npos) piece = piece.substr(0, last + 1);
            if (!piece.empty()) segments.push_back(piece);
        }
        current.clear();
    };

    char quote = 0;
    for (std::size_t i = 0; i < command.size(); ++i) {
        const char c = command[i];

        if (quote) {
            current += c;
            if (c == quote) quote = 0;
            else if (c == '\\' && i + 1 < command.size()) current += command[++i];
            continue;
        }
        if (c == '\'' || c == '"') {
            quote = c;
            current += c;
            continue;
        }
        if (c == '\\' && i + 1 < command.size()) {
            current += c;
            current += command[++i];
            continue;
        }
        // Command substitution starts a new command inside this one.
        if (c == '$' && i + 1 < command.size() && command[i + 1] == '(') {
            flush();
            current += c;
            continue;
        }
        if (c == '`') {
            flush();
            current += c;
            continue;
        }
        // Separators. `a && b`, `a || b`, `a; b`, `a | b`, `a & b`, newline.
        if (c == ';' || c == '\n' || c == '&' || c == '|') {
            flush();
            // Skip the second character of && and ||.
            if (i + 1 < command.size() && command[i + 1] == c) ++i;
            continue;
        }
        current += c;
    }
    flush();
    return segments;
}

// Removes the wrappers and assignments that sit before the real command name,
// so `sudo rm -rf x`, `command rm -rf x` and `VAR=1 rm -rf x` are all seen as
// starting with `rm`.
std::string strip_prefix_wrappers(const std::string& segment) {
    static const char* wrappers[] = {"sudo", "command", "exec", "env", "nohup",
                                     "builtin", "time"};
    std::string text = segment;
    std::size_t first = text.find_first_not_of(" \t");
    if (first != std::string::npos) text = text.substr(first);

    bool changed = true;
    while (changed) {
        changed = false;
        // An absolute or relative path to the binary: /bin/rm and ./rm are the
        // same command as rm. Measured: `/bin/rm -rf build` ran while
        // "rm -rf build" was blocked, purely because the rule is a name and
        // the command was a path.
        if (!text.empty() && (text[0] == '/' || text.compare(0, 2, "./") == 0)) {
            const std::size_t slash = text.find_last_of('/');
            if (slash != std::string::npos && slash + 1 < text.size()) {
                text = text.substr(slash + 1);
                changed = true;
                continue;
            }
        }
        // Leading environment assignments: NAME=value
        std::size_t eq = text.find('=');
        std::size_t space = text.find_first_of(" \t");
        if (eq != std::string::npos && space != std::string::npos && eq < space) {
            bool name_ok = eq > 0;
            for (std::size_t i = 0; i < eq && name_ok; ++i) {
                const char c = text[i];
                const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                                (c >= '0' && c <= '9') || c == '_';
                if (!ok) name_ok = false;
            }
            if (name_ok) {
                text = text.substr(space);
                std::size_t next = text.find_first_not_of(" \t");
                text = next == std::string::npos ? "" : text.substr(next);
                changed = true;
                continue;
            }
        }
        for (const char* wrapper : wrappers) {
            const std::string word(wrapper);
            if (text.compare(0, word.size(), word) == 0 &&
                (text.size() == word.size() ||
                 text[word.size()] == ' ' || text[word.size()] == '\t')) {
                text = text.substr(word.size());
                std::size_t next = text.find_first_not_of(" \t");
                text = next == std::string::npos ? "" : text.substr(next);
                changed = true;
                break;
            }
        }
    }
    return text;
}

// Normalises a forbidden command the same way, so a rule written as
// "rm  -rf" or "sudo rm -rf" still matches what the segment becomes.
std::string normalise_forbidden(const std::string& forbidden) {
    std::string out;
    bool last_space = false;
    for (char c : forbidden) {
        const bool is_space = c == ' ' || c == '\t';
        if (is_space) {
            if (!last_space && !out.empty()) out += ' ';
            last_space = true;
        } else {
            out += c;
            last_space = false;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

// True when any segment of the command starts with a forbidden rule.
// On a hit, `which` names the segment that matched.
bool command_is_forbidden(const std::vector<std::string>& deny_commands,
                          const std::string& command, std::string* which) {
    const std::vector<std::string> segments = shell_segments(command);
    for (const auto& raw : segments) {
        const std::string text = strip_prefix_wrappers(raw);
        if (text.empty()) continue;
        for (const auto& forbidden : deny_commands) {
            const std::string rule = normalise_forbidden(forbidden);
            if (rule.empty()) continue;
            if (text.compare(0, rule.size(), rule) == 0) {
                // The rule must cover a whole word: "rm -rf" matches
                // "rm -rf build" but not "rm -rfx".
                if (text.size() == rule.size() || text[rule.size()] == ' ' ||
                    text[rule.size()] == '\t' || text[rule.size()] == ';') {
                    if (which) *which = raw;
                    return true;
                }
            }
        }
    }
    return false;
}

// --- container mode --------------------------------------------------------

namespace {

// Quotes a string for a POSIX shell, for the mount path and the container
// name. A path with a space in it is ordinary; a path with a quote in it is
// refused by the caller rather than guessed at.
std::string shell_arg(const std::string& text) {
    std::string out = "'";
    for (char c : text) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

}  // namespace

std::string container_start(const std::string& image, const std::string& working_dir,
                            std::string* error,
                            const std::vector<std::string>& extra_roots) {
    std::error_code ec;
    const fs::path root = fs::weakly_canonical(working_dir, ec);
    if (ec || root.string() == "/") {
        if (error) *error = "the container refuses to mount " + working_dir +
                            ": it is / or cannot be resolved";
        return "";
    }

    const std::string chosen = image.empty() ? "winnex-code-cpp:xy" : image;

    // The image has to exist before docker runs, or the error is a registry
    // pull attempt that hangs and then fails with a network message.
    char name_template[] = "/tmp/winnex-container-XXXXXX";
    const int fd = ::mkstemp(name_template);
    if (fd < 0) {
        if (error) *error = "cannot create a temporary name";
        return "";
    }
    ::close(fd);
    ::unlink(name_template);
    const std::string name = std::string("winnex-") + std::to_string(::getpid()) + "-" +
                             fs::path(name_template).filename().string();

    // --network host so the model endpoint is reachable exactly as it is from
    // the host; the container is a work environment, not a network jail.
    // The command sleeps so the container stays alive between tool calls —
    // this is what makes `apt-get install` mean anything.
    // --user root is the point of the mode. The image ships an `agent` user
    // (uid 1000) because on a host that is the safe default; inside a
    // throwaway container the safe default is backwards — the user asked for a
    // place where the agent can install a package, and apt-get does not run as
    // uid 1000. Measured: without this flag `touch /usr/x` failed with
    // Permission denied, which is exactly the host behaviour the mode exists
    // to replace.
    //
    // EXTRA ROOTS: OS ANEXOS DO VISITANTE VÃO MONTADOS SÓ-LEITURA.
    //
    // O anexo mora fora do workspace de propósito — é dado do visitante, não
    // corpus. Sem este mount, o `Read` de um `.xlsx` ou `.pdf` anexado
    // responde "o caminho não existe" de dentro da caixa, e o agente gasta os
    // turnos procurando um arquivo que existe no host.
    //
    // MEDIDO 2026-11-18: três turnos perdidos num `.xlsx` anexado, com a
    // conclusão de que o arquivo tinha sido "limpo".
    //
    // Mesmo caminho dos dois lados: é o que mantém o caminho absoluto que o
    // `Read` devolve válido dentro do container.
    std::string montagens;
    {
        // DEDUPLICADO: `extra_roots` acumula uma entrada por anexo, e dois
        // anexos da MESMA pasta apontam para o mesmo caminho. O Docker recusa
        // o container inteiro com "Duplicate mount point" — medido 2026-11-18,
        // com dois `.xlsx` da mesma sessão.
        std::vector<std::string> vistas;
        for (const auto& raiz : extra_roots) {
            if (raiz.empty()) continue;
            if (std::find(vistas.begin(), vistas.end(), raiz) != vistas.end()) continue;
            // Uma raiz que contém outra já cobre a outra; montar as duas é
            // legal no Docker, mas a de baixo fica inalcançável na primeira.
            bool contida = false;
            for (const auto& outra : vistas) {
                if (raiz.rfind(outra + "/", 0) == 0) { contida = true; break; }
            }
            if (contida) continue;
            vistas.push_back(raiz);
            montagens += " --mount type=bind,source=" + shell_arg(raiz) +
                         ",target=" + shell_arg(raiz) + ",readonly";
        }
    }
    const std::string run =
        "docker run -d --name " + shell_arg(name) + " --network host --user root" +
        " -v " + shell_arg(root.string() + ":/work") + " -w /work" + montagens +
        " --entrypoint /bin/sh " + shell_arg(chosen) + " -c 'while :; do sleep 3600; done'";

    const CommandOutput started = run_command(run, "/", 120);
    if (started.exit_code != 0) {
        if (error) {
            *error = "could not start the container " + chosen + ": " +
                     started.text.substr(0, 400) +
                     "\nBuild it with: docker build -f docker/Dockerfile -t " + chosen + " .";
        }
        return "";
    }
    return name;
}

void container_stop(const std::string& name) {
    if (name.empty()) return;
    run_command("docker rm -f " + shell_arg(name), "/", 60);
}

// Translates a host path into the path the container sees it at.
//
// The project directory is mounted at /work. A path built from
// context.working_dir therefore names something inside the mount, but the
// string still carries the host prefix — measured: the agent asked to write
// /tmp/proj/rel.txt, the container had no /tmp/proj, and the write silently
// landed nowhere while the tool reported success. Absolute paths outside the
// mount are left alone: those are the container's own filesystem and are a
// legitimate target in this mode.
std::string to_container_path(const ToolContext& context, const std::string& path) {
    std::error_code ec;
    const std::string root = fs::weakly_canonical(context.working_dir, ec).string();
    if (ec || root.empty() || root == "/") return path;

    if (path == root) return "/work";
    if (path.rfind(root + "/", 0) == 0) return "/work" + path.substr(root.size());
    return path;
}

ToolResult container_write(const ToolContext& context, const std::string& path,
                           const std::string& content) {
    // The content travels on stdin, not in the command line: a here-doc would
    // break on a line containing the delimiter, and a shell argument has a
    // length limit that a source file reaches.
    //
    // THE FILE BELONGS TO THE PERSON WHO OWNS THE WORKSPACE, NOT TO ROOT.
    //
    // The container runs as root and `/work` is the visitor's workspace bind-
    // mounted. Without this, every file the agent writes lands as
    // `root:root 0644` and the visitor cannot open, edit or delete their own
    // file from the host — measured 2026-11-18 (`Permission denied` on a file
    // the agent had just created for them).
    //
    // `chown --reference=/work` — A RAIZ DO WORKSPACE, NÃO A PASTA DO ARQUIVO.
    //
    // MEDIDO 2026-11-18, primeira tentativa: referenciar a pasta do arquivo
    // NÃO conserta quando essa pasta também foi criada pelo root. O agente
    // criou `app/` num turno e `app/prova_dono.py` no seguinte — os dois
    // saíram root, porque `--reference` copiou o dono do root para o arquivo.
    //
    // `/work` é o ponto de montagem do workspace e é criado por
    // `workspace_da_conta` com o dono do cliente; ele é o único nó da árvore
    // que nunca é escrito pelo container. Referenciá-lo é o que devolve o
    // arquivo (e a pasta que o contém) a quem é dono do espaço.
    const std::string inner =
        "docker exec -i -w /work " + shell_arg(context.container_name) +
        " /bin/sh -c " +
        shell_arg("mkdir -p \"$(dirname \"$1\")\" && cat > \"$1\" && "
                  "{ chown --reference=/work \"$(dirname \"$1\")\" 2>/dev/null || true; } && "
                  "chown --reference=/work \"$1\" 2>/dev/null || true") +
        " _ " + shell_arg(to_container_path(context, path));

    const std::string temporary = "/tmp/winnex-write-" + std::to_string(::getpid()) + ".tmp";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) return ToolResult::error("cannot stage the content to write");
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
        if (!out) return ToolResult::error("cannot stage the content to write");
    }
    const auto result = run_command(inner + " < " + shell_arg(temporary), "/", 120);
    std::error_code ec;
    fs::remove(temporary, ec);

    if (result.exit_code != 0) {
        return ToolResult::error("container write failed: " + result.text.substr(0, 400));
    }
    return ToolResult::ok("wrote " + std::to_string(content.size()) + " bytes to " + path +
                          " inside " + context.container_name);
}

bool container_read(const ToolContext& context, const std::string& path,
                    std::string* content, std::string* error) {
    const std::string inner =
        "docker exec -w /work " + shell_arg(context.container_name) +
        " /bin/sh -c " + shell_arg("cat \"$1\"") + " _ " +
        shell_arg(to_container_path(context, path));
    const auto result = run_command(inner, "/", 120);
    if (result.exit_code != 0) {
        if (error) *error = result.text.substr(0, 400);
        return false;
    }
    *content = result.text;
    return true;
}

ToolResult tool_bash(const ToolContext& context, const std::string& command) {
    if (command.empty()) return ToolResult::error("command is empty");

    // O RETRATO DA ÁRVORE, ANTES DE QUALQUER COISA RODAR.
    //
    // Vale para os TRÊS modos: o container monta o workspace em `/work` (o
    // mesmo diretório do host), o bubblewrap monta a mesma árvore, e o modo
    // device é o próprio host. Em todos eles, "o que apareceu em
    // `context.working_dir`" é a pergunta certa — e ela só pode ser
    // respondida comparando com o estado ANTERIOR.
    //
    // MEDIDO 2026-11-18: sem isto, um `.xlsx` gerado por `python3` através do
    // `Bash` não aparecia em lugar nenhum da página — o evento existia só para
    // `Write`/`Edit`, e o artefato que o visitante pediu era justamente o que
    // o script produzia.
    using Retrato = std::map<std::string,
                             std::pair<std::uintmax_t, std::filesystem::file_time_type>>;
    auto retratar = [](const std::string& raiz) {
        Retrato m;
        std::error_code ec;
        for (auto it = fs::recursive_directory_iterator(
                 raiz, fs::directory_options::skip_permission_denied, ec);
             it != fs::recursive_directory_iterator(); it.increment(ec)) {
            if (ec) break;
            const fs::path p = it->path();
            const std::string nome = p.filename().string();
            if (nome == ".git" || nome == "__pycache__" ||
                nome == ".winnex-tmp" || nome == ".work" ||
                nome == ".tmp" || nome == "node_modules") {
                if (it->is_directory(ec)) it.disable_recursion_pending();
                continue;
            }
            if (!it->is_regular_file(ec)) continue;
            std::error_code e1, e2;
            const auto tam = fs::file_size(p, e1);
            const auto quando = fs::last_write_time(p, e2);
            if (e1 || e2) continue;
            std::error_code e3;
            const auto rel = fs::relative(p, raiz, e3);
            if (e3) continue;
            m[rel.string()] = {tam, quando};
        }
        return m;
    };
    const Retrato arvore_antes =
        (context.remote_host.empty() && !context.dry_run)
            ? retratar(context.working_dir) : Retrato{};

    // O QUE MUDOU DESDE O RETRATO. Uma função só, usada pelos três modos —
    // três cópias da mesma comparação divergiriam na primeira correção.
    auto o_que_mudou = [&retratar, &arvore_antes, &context]() {
        std::vector<std::string> mudou;
        if (arvore_antes.empty()) return mudou;
        const Retrato depois = retratar(context.working_dir);
        for (const auto& [rel, info] : depois) {
            const auto achado = arvore_antes.find(rel);
            const bool novo = achado == arvore_antes.end();
            const bool alterou = !novo &&
                (achado->second.first != info.first ||
                 achado->second.second != info.second);
            if (novo || alterou) mudou.push_back(rel);
        }
        return mudou;
    };

    // In remote mode the shell runs on another machine. It goes through ssh
    // with the project directory as the working directory there, so a task that
    // builds something does it where the user pointed, not here.
    //
    // The command travels as an argument, not interpolated into a shell string:
    // a command with a quote in it would otherwise become a different command
    // on the other side.
    if (!context.remote_host.empty() && !context.dry_run) {
        std::string inner = "ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new ";
        if (!context.remote_ssh_args.empty()) inner += context.remote_ssh_args + " ";
        inner += shell_arg(context.remote_host) + " ";
        if (!context.remote_dir.empty()) {
            inner += shell_arg("cd " + context.remote_dir + " && " + command);
        } else {
            inner += shell_arg(command);
        }
        const auto output = run_command(inner, "/", context.command_timeout_seconds);
        std::string text = output.text;
        if (text.empty()) text = "(no output)";
        if (output.timed_out) {
            return ToolResult::error("remote command timed out after " +
                                     std::to_string(context.command_timeout_seconds) + "s");
        }
        if (output.exit_code != 0) {
            text += "\n[exit code " + std::to_string(output.exit_code) + "]";
        }
        return ToolResult::ok(text);
    }

    // In container mode the shell runs inside the box, as root, with no
    // host-side restriction. The deny_commands list is not applied here on
    // purpose: it exists to protect THIS machine, and inside the container
    // there is nothing of this machine to protect. Applying it would make the
    // mode pointless — the first `rm -rf` the agent legitimately needs in a
    // throwaway environment would be refused, and the user who asked for a
    // container would be back to the host's rules.
    //
    // Dry-run still reports instead of running, so a preview can never start a
    // container by accident.
    if (!context.container_name.empty() && !context.dry_run) {
        // O QUE O SHELL ESCREVE TAMBÉM VOLTA PARA O DONO DO WORKSPACE.
        //
        // MEDIDO 2026-11-18, com o `.xlsx` do levantamento de aço: o agente
        // gerou a planilha chamando `python3` pelo `Bash` (é o único jeito de
        // rodar `openpyxl`), e não pelo `Write`. A correção de propriedade
        // mora em `container_write`, então este caminho a contornava — o
        // arquivo saiu `root:root 0644` e o visitante não conseguiria abri-lo
        // nem apagá-lo do próprio computador.
        //
        // O `chown` é aplicado ao WORKSPACE INTEIRO depois do comando, e roda
        // como root dentro do container (é o usuário do processo). Custa um
        // `find` por chamada de Bash; para um diretório de projeto é
        // microssegundos, e o caminho alternativo — um `chown` só nos arquivos
        // que o comando "declarou" — não existe: um shell não declara nada.
        //
        // `|| true` porque o `chown` não pode transformar um comando que deu
        // certo num erro: o resultado do comando é o que o agente precisa ver.
        const std::string inner =
            "docker exec -w /work " + shell_arg(context.container_name) +
            " /bin/sh -c " + shell_arg(command + "; "
                "_wnnex_rc=$?; "
                "chown -R --reference=/work /work 2>/dev/null || true; "
                "exit $_wnnex_rc");
        const auto output = run_command(inner, "/", context.command_timeout_seconds);
        std::string text = output.text;
        if (text.empty()) text = "(no output)";
        if (output.timed_out) {
            return ToolResult::error("command timed out after " +
                                     std::to_string(context.command_timeout_seconds) + "s");
        }
        if (output.exit_code != 0) {
            text += "\n[exit code " + std::to_string(output.exit_code) + "]";
        }
        // OS ARQUIVOS QUE O COMANDO CRIOU — a varredura do HOST SERVE.
        //
        // O comando roda em `/work`, e `/work` É `context.working_dir` (bind
        // mount). Então a árvore do host e a do container são o mesmo
        // diretório, e o retrato tirado antes do `run_command` vale para os
        // dois. É por isso que a lista sai daqui e não de dentro do container.
        //
        // LIMITE DECLARADO: se o agente fizer `cd` para um caminho do host que
        // não existe no container (medido 2026-11-18, `cd /tmp/pt3`), o
        // comando falha antes de escrever e a lista sai vazia — corretamente,
        // porque nada foi escrito. O `Write` traduz o caminho com
        // `to_container_path`; o `Bash` não traduz, e traduzir texto de shell
        // por regex seria adivinhar.
        ToolResult resultado = ToolResult::ok(text);
        resultado.changed_paths = o_que_mudou();
        return resultado;
    }

    // The project's forbidden commands, checked before anything runs.
    //
    // Checked even in dry-run mode: a preview that shows a command the project
    // forbids should say so, not pretend it would run.
    {
        std::string matched;
        if (command_is_forbidden(context.deny_commands, command, &matched)) {
            return ToolResult::error(
                "the project forbids this command: the segment \"" + matched +
                "\" starts with a rule from winnex_foundation.json deny_commands. "
                "This is checked on every segment of the command, so a prefix "
                "does not bypass it. Use a different approach, or ask the user "
                "to change the rule.");
        }
    }

    if (context.dry_run) {
        return ToolResult::ok("(dry run) would run: " + command);
    }

    // A shell can read anything the user can, so the working directory alone
    // is not a boundary. When a root is set, the command runs under bubblewrap
    // with the rest of the filesystem read-only and the root writable. Without
    // bubblewrap the command still runs, but `sandboxed` is false and the
    // caller can decide whether that is acceptable.
    std::string effective = command;
    if (!context.allowed_root.empty() && bwrap_available()) {
        // Uma linha de bind por raiz extra, montada somente-leitura.
        std::string extra_binds;
        for (const auto& raiz : context.extra_roots) {
            if (raiz.empty() || raiz == context.allowed_root) continue;
            extra_binds += " --ro-bind-try " + raiz + " " + raiz;
        }
        // Only the runtime the command needs is bound, not the whole system:
        // `--ro-bind / /` would make /etc/passwd readable, which is exactly
        // what a sandbox exists to prevent. The allowed root is bound
        // read-write; /usr, /bin, /lib and /etc are read-only because a shell
        // cannot start without them.
        // `--chdir` NEEDS AN ABSOLUTE PATH.
        //
        // MEASURED 2026-11-17: `context.working_dir` is `"."` (main.cpp:1633),
        // and inside bubblewrap the `"."` resolves against the SANDBOX root —
        // which is `/`. An agent in `device` mode ran `pwd` and got `/`, not the
        // project. The symptom was an agent listing `/bin`, `/etc`, `/home` and
        // concluding that the working directory was the system root.
        //
        // The project's absolute path is `allowed_root`, already resolved with
        // `std::filesystem::current_path()`. When it exists, it is what the
        // sandbox must use as the starting directory.
        const std::string chdir_para =
            !context.allowed_root.empty() ? context.allowed_root
                                          : context.working_dir;
        effective =
            "bwrap"
            " --ro-bind /usr /usr"
            " --ro-bind /bin /bin"
            " --ro-bind /lib /lib"
            " --ro-bind-try /lib64 /lib64"
            " --ro-bind-try /etc/ld.so.cache /etc/ld.so.cache"
            " --ro-bind-try /etc/alternatives /etc/alternatives"
            " --bind " + context.allowed_root + " " + context.allowed_root +
            // EXTRA ROOTS ARE MOUNTED TOO.
            //
            // Measured 2026-11-16: an attachment lived under
            // ~/.winnex-agent/sessions/<exec>/anexos/. `check_path` allowed it
            // (it was in extra_roots), but bubblewrap mounted only the
            // allowed_root — so, INSIDE the sandbox, the path did not exist.
            // The agent reported "no longer exists" for a file that was there.
            //
            // Read-only on purpose: an attachment is the visitor's data, not a
            // write surface.
            extra_binds +
            " --chdir " + chdir_para +
            // No --tmpfs /tmp: when the project itself lives under /tmp,
            // mounting an empty tmpfs there hides the working directory and
            // bwrap fails with "Can't chdir". /tmp stays read-only outside the
            // allowed root, which is the property that matters.
            " --dev /dev --proc /proc"
            " --unshare-all --share-net"
            " /bin/sh -c " + shell_quote(command);
    }

    // WHAT THE COMMAND CHANGED, SO UNDO CAN REACH IT
    // ----------------------------------------------
    // Write and Edit call record_before_write on the file they are about to
    // touch. A shell command does not name its targets in advance: `sed -i`,
    // a build script, or `echo > f` all change files the tool never sees.
    // Measured before this existed: `echo DESTRUIDO > dados.txt` through Bash
    // recorded 0 checkpoints, and --undo restored 0 files — the contract the
    // flag advertises was false for the tool the model uses most.
    //
    // Git answers "which files differ from the index" exactly, so it is used
    // when the working directory is a repository. Outside one there is no
    // cheap answer, and rather than snapshot the whole tree (unbounded in
    // cost and in what it would copy) the change is reported as outside the
    // undo — the user is told, which is the difference between a limit and a
    // silent lie.
    const std::string unknown_before =
        context.checkpoints ? shell_output("git ls-files -m -o --exclude-standard",
                                            context.working_dir)
                            : std::string();

    // O RETRATO DA ÁRVORE ANTES DO COMANDO.
    //
    // Capturado aqui, antes do `run_command`: depois já é tarde. A comparação
    // usa (caminho, tamanho, mtime) e não depende de git — o workspace do
    // visitante não é repositório, e era por isso que a lista saía vazia.

    const auto output = run_command(effective, context.working_dir,
                                    context.command_timeout_seconds);

    // O UNDO CONTINUA SENDO GRAVADO — e é uma lista SEPARADA da de exibição.
    //
    // As duas existem por motivos diferentes: o undo precisa do estado anterior
    // de cada arquivo (git), e a página precisa do nome do que apareceu
    // (varredura de árvore, que funciona sem git). Unificar as duas foi o erro
    // que quebrou este teste em 2026-11-18 — a chamada sumiu e o `--undo`
    // parou de restaurar arquivos mudados por shell.
    if (context.checkpoints) {
        record_shell_changes(context, unknown_before, nullptr);
    }

    // A LISTA SAI MESMO SEM CHECKPOINTS LIGADOS, E SEM GIT.
    //
    // `record_shell_changes` compara o que o `git ls-files` mostra antes e
    // depois — e devolve vazio quando o diretório NÃO é um repositório. Isso
    // foi medido 2026-11-18: o workspace do visitante não tem `.git`, o agente
    // gerou `app/final.xlsx` por script, e a página continuou mostrando
    // "nenhum arquivo escrito".
    //
    // Aqui a comparação é da ÁRVORE DE ARQUIVOS, com (caminho, tamanho, mtime).
    // Custa um `stat` por entrada do workspace — microssegundos num diretório
    // de projeto — e funciona em qualquer diretório, com git ou sem.
    //
    // O filtro exclui o que o motor mesmo cria (`.winnex-tmp`, `.work`,
    // `__pycache__`, `.git`) e o `winnex_foundation.json`: anunciar o andaime
    // como "arquivo do cliente" seria ruído em toda resposta.
    std::vector<std::string> criados_pelo_shell;
    {
        const Retrato depois = retratar(context.working_dir);
        for (const auto& [rel, info] : depois) {
            const auto achado = arvore_antes.find(rel);
            const bool novo = achado == arvore_antes.end();
            const bool mudou = !novo && (achado->second.first != info.first ||
                                         achado->second.second != info.second);
            if (novo || mudou) criados_pelo_shell.push_back(rel);
        }
    }

    if (output.timed_out) {
        return ToolResult::error("command timed out after " +
                                 std::to_string(context.command_timeout_seconds) + "s");
    }

    // A non-zero exit is returned as a normal result: the model needs to see
    // the output and decide, and marking it is_error would end the turn.
    std::string text = output.text;
    if (text.empty()) text = "(no output)";
    if (output.exit_code != 0) {
        text += "\n[exit code " + std::to_string(output.exit_code) + "]";
    }
    ToolResult resultado = ToolResult::ok(text);
    resultado.changed_paths = std::move(criados_pelo_shell);
    return resultado;
}

// --- changes made by a shell command ---------------------------------------

// Runs a command only to read its output, discarding failures.
//
// Used for git queries, where "not a repository" is an ordinary answer and not
// an error to report.
std::string shell_output(const std::string& command, const std::string& cwd) {
    const auto result = run_command(command, cwd, 10);
    if (result.timed_out || result.exit_code != 0) return "";
    return result.text;
}

// Files a shell command touched, recorded so the turn can be undone.
//
// The dirty set after the command is compared with the one before it, so the
// file is recorded at the state it had BEFORE this command — the whole point
// of a checkpoint. Recording after the command would store the destroyed
// content and "undo" would restore the damage.
//
// Honest limit: this covers tracked and untracked files inside a git
// repository, which is where the agent is actually pointed. Anything else is
// outside the undo and is not silently claimed as covered.
void record_shell_changes(const ToolContext& context, const std::string& before_text,
                          std::vector<std::string>* criados) {
    const std::string after_text =
        shell_output("git ls-files -m -o --exclude-standard", context.working_dir);
    // Empty before OR after means git is not usable here: either the directory
    // is not a repository, or the command never ran. Either way there is
    // nothing to compare and nothing to record.
    if (before_text.empty() && after_text.empty()) return;

    auto lines_of = [](const std::string& text) {
        std::vector<std::string> out;
        std::istringstream stream(text);
        std::string line;
        while (std::getline(stream, line)) {
            if (!line.empty()) out.push_back(line);
        }
        return out;
    };

    const auto before = lines_of(before_text);
    auto after = lines_of(after_text);

    const int turn = context.current_turn ? *context.current_turn : 0;

    for (const auto& relative : after) {
        if (std::find(before.begin(), before.end(), relative) != before.end()) {
            // Already dirty before the command: its pre-command state was
            // recorded by whatever made it dirty, or it predates the session.
            // Recording it now would store the state this command produced.
            continue;
        }
        std::error_code ec;
        const fs::path absolute = fs::path(context.working_dir) / relative;
        if (!fs::exists(absolute, ec) || !fs::is_regular_file(absolute, ec)) continue;

        // Ask git for what the file looked like BEFORE the command. The
        // working-tree copy is already the damaged one.
        const std::string quoted = shell_quote(relative);
        const std::string from_index = shell_output("git show HEAD:" + quoted,
                                                    context.working_dir);
        const bool in_index =
            !shell_output("git ls-files --error-unmatch -- " + quoted,
                          context.working_dir)
                 .empty();

        std::string ignore;
        context.checkpoints->record_prior(turn, context.turn_label, absolute.string(),
                                          in_index, from_index, &ignore);
        // O QUE O SHELL CRIOU VAI PARA O CHAMADOR, não só para o undo.
        //
        // É a mesma lista que `--undo` usaria, então não há uma segunda
        // verdade sobre "o que este comando escreveu". Sem isto o artefato
        // feito por um script — que é como um `.xlsx` é gerado — não aparecia
        // na página.
        if (criados != nullptr) criados->push_back(relative);
    }
}

// --- Screenshot ------------------------------------------------------------

// Captures the screen with whatever the system provides.
//
// WHY SHELL OUT AND NOT A LIBRARY
// -------------------------------
// X11, Wayland and the headless case each need a different call, and the
// capture tools are already installed on the machines that have a display.
// Linking libX11 would add a dependency that does nothing on a server.
//
// WHY IT REFUSES INSTEAD OF RETURNING A BLANK IMAGE
// -------------------------------------------------
// With no display, every capture tool exits non-zero and writes nothing. A
// tool that then returned an empty PNG would have the model "look" at nothing
// and describe it. The refusal names what is missing.
ToolResult tool_screenshot(const ToolContext& context, const std::string& target) {
    const std::string path = target.empty() ? "/tmp/winnex-screenshot.png" : target;

    // Ordered by what is actually present on Linux desktop sessions today.
    struct Candidate { const char* binary; std::string command; };
    const Candidate candidates[] = {
        {"/usr/bin/grim", "grim -t png " + shell_quote(path) + " 2>&1"},
        {"/usr/bin/scrot", "scrot -o " + shell_quote(path) + " 2>&1"},
        {"/usr/bin/gnome-screenshot", "gnome-screenshot -f " + shell_quote(path) + " 2>&1"},
        {"/usr/bin/import", "import -window root " + shell_quote(path) + " 2>&1"},
    };

    std::string tried;
    for (const auto& candidate : candidates) {
        if (::access(candidate.binary, X_OK) != 0) continue;
        tried += tried.empty() ? candidate.binary : std::string(", ") + candidate.binary;

        const auto output = run_command(candidate.command, context.working_dir,
                                        context.command_timeout_seconds);
        if (output.timed_out) continue;

        std::error_code ec;
        if (!fs::exists(path, ec) || fs::file_size(path, ec) == 0) continue;

        const winnex::MediaLoad loaded = winnex::load_image(path);
        if (!loaded.ok) return ToolResult::error(loaded.error);

        ToolResult result = ToolResult::ok("screenshot captured to " + path +
                                           " (" + loaded.block.media_type + ")");
        result.extra_blocks.push_back(loaded.block);
        return result;
    }

    if (tried.empty()) {
        return ToolResult::error(
            "no screen capture tool is installed (looked for grim, scrot, "
            "gnome-screenshot and import). Install one, or attach the image with "
            "--image if you already have it.");
    }
    return ToolResult::error(
        "the capture tools present (" + tried + ") produced no image. This "
        "happens when there is no display: DISPLAY and WAYLAND_DISPLAY are both "
        "unset. Attach the image with --image instead.");
}

// --- TodoWrite -------------------------------------------------------------

std::string render_todos(const std::vector<TodoItem>& items) {
    if (items.empty()) return "";
    std::ostringstream out;
    for (const auto& item : items) {
        const char* mark = item.status == "completed"   ? "[x]"
                           : item.status == "in_progress" ? "[~]"
                                                          : "[ ]";
        out << mark << ' ' << item.text << '\n';
    }
    return out.str();
}

ToolResult tool_todo_write(const ToolContext& context, const std::string& items_json) {
    if (!context.todos) {
        return ToolResult::error("this session has no task list");
    }

    const json parsed = json::parse(items_json, nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded() || !parsed.is_array()) {
        return ToolResult::error(
            "items must be a JSON array of {\"text\": ..., \"status\": ...}");
    }

    std::vector<TodoItem> items;
    for (const auto& entry : parsed) {
        if (!entry.is_object() || !entry.contains("text") || !entry["text"].is_string()) {
            return ToolResult::error("every item needs a \"text\" string");
        }
        TodoItem item;
        item.text = entry["text"].get<std::string>();
        if (entry.contains("status") && entry["status"].is_string()) {
            item.status = entry["status"].get<std::string>();
        }
        // Refuse an unknown status instead of storing it: a list where
        // "done" and "completed" both exist is a list whose marks are a lie.
        if (item.status != "pending" && item.status != "in_progress" &&
            item.status != "completed") {
            return ToolResult::error("status must be pending, in_progress or completed; got \"" +
                                     item.status + "\"");
        }
        if (item.text.size() > 500) {
            return ToolResult::error("an item's text is over 500 characters; "
                                     "a task list is a list, not a document");
        }
        items.push_back(std::move(item));
    }

    // At most one item is in progress. Two "in progress" marks is how a list
    // stops describing what is happening.
    int in_progress = 0;
    for (const auto& item : items) {
        if (item.status == "in_progress") ++in_progress;
    }
    if (in_progress > 1) {
        return ToolResult::error(
            "more than one item is in_progress; only one thing can be in progress "
            "at a time, so mark the others pending");
    }

    *context.todos = std::move(items);

    const std::string rendered = render_todos(*context.todos);
    if (rendered.empty()) return ToolResult::ok("the task list is now empty");
    return ToolResult::ok("task list updated:\n" + rendered);
}

// --- Registry --------------------------------------------------------------

std::vector<ToolSpec> default_tool_specs() {
    std::vector<ToolSpec> specs;

    specs.push_back({
        "Read",
        "Reads a file from the local filesystem. Returns the content with line "
        "numbers (cat -n format) so you can reference specific lines. Reads up "
        "to 2000 lines by default; use offset and limit for parts of a large file. "
        "For a PDF, pass `page` to read ONE page: the attachment's extracted text "
        "stops at 64 KiB, so a book's later pages are only reachable this way.",
        {{"type", "object"},
         {"properties",
          {{"file_path", {{"type", "string"}, {"description", "Absolute path to the file"}}},
           {"offset", {{"type", "integer"}, {"description", "1-based line to start from"}}},
           {"limit", {{"type", "integer"}, {"description", "Number of lines to read"}}},
           {"page", {{"type", "integer"},
                     {"description",
                      "For a PDF: the 1-based page number to read. Use it whenever "
                      "the question names a page, or when the document is longer "
                      "than the excerpt you were given."}}}}},
         {"required", {"file_path"}}}});

    specs.push_back({
        "Write",
        "Writes a file, overwriting it if it exists. Creates parent directories. "
        "Use for a new file or a full replacement; for a partial change use Edit.",
        {{"type", "object"},
         {"properties",
          {{"file_path", {{"type", "string"}, {"description", "Absolute path to write"}}},
           {"content", {{"type", "string"}, {"description", "Full file content"}}}}},
         {"required", {"file_path", "content"}}}});

    specs.push_back({
        "Edit",
        "Replaces an exact string in a file. old_string must match exactly, "
        "including indentation, and must be unique unless replace_all is set — "
        "an ambiguous edit is refused rather than applied to the wrong place.",
        {{"type", "object"},
         {"properties",
          {{"file_path", {{"type", "string"}, {"description", "Absolute path to edit"}}},
           {"old_string", {{"type", "string"}, {"description", "Exact text to replace"}}},
           {"new_string", {{"type", "string"}, {"description", "Replacement text"}}},
           {"replace_all", {{"type", "boolean"},
                            {"description", "Replace every occurrence (default false)"}}}}},
         {"required", {"file_path", "old_string", "new_string"}}}});

    specs.push_back({
        "Screenshot",
        "Captures the screen so you can look at it. Use it when the user "
        "describes something visual, or to check a rendered page or GUI. It "
        "fails with a clear message when there is no display.",
        {{"type", "object"},
         {"properties",
          {{"path", {{"type", "string"},
                     {"description",
                      "Where to save the PNG (default /tmp/winnex-screenshot.png)"}}}}},
         {"required", json::array()}}});

    specs.push_back({
        "TodoWrite",
        "Records and updates the task list. Use it for any task with more than "
        "two steps: write the steps first, mark one in_progress as you start it, "
        "and mark it completed as soon as it is done. The list is what survives "
        "when the conversation is compacted, and it is what the user sees while "
        "you work. Send the whole list every time; it is short.",
        {{"type", "object"},
         {"properties",
          {{"items",
            {{"type", "array"},
             {"description", "The complete list, in order"},
             {"items",
              {{"type", "object"},
               {"properties",
                {{"text", {{"type", "string"}, {"description", "What to do"}}},
                 {"status",
                  {{"type", "string"},
                   {"enum", {"pending", "in_progress", "completed"}}}}}},
               {"required", {"text"}}}}}}}},
         {"required", {"items"}}}});

    specs.push_back({
        "Glob",
        "Lists files whose name matches a pattern. Use this instead of `ls` to "
        "find files: it returns paths only, sorted, with a count. Patterns: "
        "*.md, test_*.cpp, **/*.hpp.",
        {{"type", "object"},
         {"properties",
          {{"pattern", {{"type", "string"}, {"description", "Glob pattern, e.g. *.md"}}},
           {"path", {{"type", "string"}, {"description", "Directory; defaults to the working directory"}}},
           {"limit", {{"type", "integer"}, {"description", "Maximum results (default 200)"}}}}},
         {"required", {"pattern"}}}});

    specs.push_back({
        "Grep",
        "Searches file contents or file names. Use this instead of listing a "
        "directory: it returns only what matches, with line numbers, so you can "
        "then Read a specific range. mode=files_with_matches returns paths only; "
        "mode=content returns matching lines as file:line:text.",
        {{"type", "object"},
         {"properties",
          {{"pattern", {{"type", "string"}, {"description", "Regular expression to search for"}}},
           {"path", {{"type", "string"}, {"description", "File or directory; defaults to the working directory"}}},
           {"mode", {{"type", "string"},
                     {"description", "files_with_matches (default) or content"}}},
           {"glob", {{"type", "string"}, {"description", "Filter by suffix, e.g. *.md"}}},
           {"head_limit", {{"type", "integer"}, {"description", "Maximum results"}}},
           {"ignore_case", {{"type", "boolean"},
                            {"description", "Match regardless of case (default false)"}}},
           {"context_lines", {{"type", "integer"},
                              {"description", "Lines of surrounding context to show "
                                              "(default 0)"}}}}},
         {"required", {"pattern"}}}});

    specs.push_back({
        "WebFetch",
        "Fetches a URL and returns its text content. Use it to read "
        "documentation or a page the user pointed at. Internal addresses are "
        "refused.",
        {{"type", "object"},
         {"properties",
          {{"url", {{"type", "string"}, {"description", "The https:// URL to fetch"}}},
           {"max_chars", {{"type", "integer"}, {"description", "Truncate the text at this size"}}}}},
         {"required", {"url"}}}});

    specs.push_back({
        "WebSearch",
        "Searches the web and returns result titles, URLs and snippets.",
        {{"type", "object"},
         {"properties", {{"query", {{"type", "string"}, {"description", "What to search for"}}}}},
         {"required", {"query"}}}});

    specs.push_back({
        "Bash",
        "Runs a shell command and returns its combined output. A non-zero exit "
        "code is reported in the output rather than raised. Prefer the dedicated "
        "file tools when one fits.",
        {{"type", "object"},
         {"properties",
          {{"command", {{"type", "string"}, {"description", "The command to run"}}},
           {"description", {{"type", "string"},
                            {"description", "Short description of what this does"}}}}},
         {"required", {"command"}}}});

    specs.push_back({
        "Remember",
        "Stores one durable fact so a later session can find it. Use it when the "
        "user states a preference, a decision, a convention, or a measured "
        "number that would otherwise be re-derived. Write ONE fact per call, in "
        "the words that would answer the question later — not a summary of the "
        "conversation. Default tier is 'source' (private to this user); use "
        "'project' only for facts about the repository itself, because that tier "
        "is shared by everyone working in the directory.",
        {{"type", "object"},
         {"properties",
          {{"text", {{"type", "string"},
                     {"description", "The fact, as a self-contained sentence"}}},
           {"tier", {{"type", "string"},
                     {"description", "source (default, private) | project (shared in "
                                     "this directory) | session (dies with the run)"}}}}},
         {"required", {"text"}}}});

    return specs;
}

ToolResult dispatch(const ToolContext& context, const ContentBlock& call) {
    if (call.kind != ContentBlock::Kind::ToolUse) {
        return ToolResult::error("dispatch called with a non-tool_use block");
    }

    // Arguments are read defensively: the model occasionally omits a field or
    // sends a number where a string was expected, and a thrown exception here
    // would end the turn instead of letting it correct itself.
    const json& input = call.tool_input;
    auto str = [&](const char* key) -> std::string {
        if (!input.contains(key)) return "";
        if (input[key].is_string()) return input[key].get<std::string>();
        return input[key].dump();
    };
    auto number = [&](const char* key, int fallback) -> int {
        if (!input.contains(key) || !input[key].is_number()) return fallback;
        return input[key].get<int>();
    };
    auto flag = [&](const char* key, bool fallback) -> bool {
        if (!input.contains(key) || !input[key].is_boolean()) return fallback;
        return input[key].get<bool>();
    };

    if (call.tool_name == "Read") {
        return tool_read(context, str("file_path"), number("offset", 0), number("limit", 0),
                         number("page", 0));
    }
    if (call.tool_name == "Write") {
        return tool_write(context, str("file_path"), str("content"));
    }
    if (call.tool_name == "Edit") {
        return tool_edit(context, str("file_path"), str("old_string"), str("new_string"),
                         flag("replace_all", false));
    }
    if (call.tool_name == "WebFetch") {
        return tool_web_fetch(context, str("url"), number("max_chars", 0));
    }
    if (call.tool_name == "WebSearch") {
        return tool_web_search(context, str("query"));
    }
    if (call.tool_name == "Glob") {
        return tool_glob(context, str("pattern"), str("path"), number("limit", 0));
    }
    if (call.tool_name == "Grep") {
        return tool_grep(context, str("pattern"), str("path"), str("mode"), str("glob"),
                         number("head_limit", 0), flag("ignore_case", false),
                         number("context_lines", 0));
    }
    if (call.tool_name == "Bash") {
        return tool_bash(context, str("command"));
    }
    if (call.tool_name == "Screenshot") {
        return tool_screenshot(context, str("path"));
    }
    if (call.tool_name == "TodoWrite") {
        // Accept either a JSON string or an array, because a model that has the
        // array in hand will send it as one.
        if (input.contains("items") && input["items"].is_array()) {
            return tool_todo_write(context, input["items"].dump());
        }
        return tool_todo_write(context, str("items"));
    }
    if (call.tool_name == "Remember") {
        // The write half of memory. Until this existed, `remember()` was called
        // only by the tests: every install started with an empty memory and the
        // search had nothing to find.
        if (context.memory == nullptr) {
            return ToolResult::error(
                "this session has no memory to write to; memory is disabled here");
        }
        if (!context.memory_writable) {
            // Read-only and plan sessions inject but do not record. An agent
            // told not to change the corpus must not change the memory either.
            return ToolResult::error(
                "this session is read-only; the fact was not stored. Say it in the "
                "answer instead of remembering it");
        }
        const std::string text = str("text");
        const std::string tier = str("tier");
        std::string why;
        // Default tier is the owner-scoped one. "project" is shared by everyone
        // who works in the directory, so a personal preference written there
        // reaches the next person's prompt — which is the leak the isolation
        // analysis measured.
        if (!context.memory->record(text, tier.empty() ? "source" : tier, "agent", &why)) {
            return ToolResult::error("not stored: " + why);
        }
        return ToolResult::ok("stored in the " +
                              (tier.empty() ? std::string("source") : tier) + " tier");
    }

    return ToolResult::error("unknown tool: " + call.tool_name);
}

bool ToolContext::permits(const std::string& tool_name) const {
    for (const auto& name : denied_tools) {
        if (name == tool_name) return false;
    }
    if (allowed_tools.empty()) return true;
    for (const auto& name : allowed_tools) {
        if (name == tool_name) return true;
    }
    return false;
}

//: Turns a tool's error message into a stable category.
//:
//: WHY A CATEGORY AND NOT THE MESSAGE. `failed: true` was the whole of what the
//: audit recorded, so "129 Read failures" could not be split into the ones that
//: were a missing file and the ones that were a path outside the allowed root --
//: two problems with different fixes, counted as one.
//:
//: MEASURED 2026-11-19, replaying 2.264 tool calls from the WORM: 129 Read
//: failures looked like one problem and were two. 120 came from a single test
//: fixture (`/tmp/wire_test/alvo.txt`) that the suite leaves behind, and 9 were
//: real. The only way to find out was to open every `input.file_path` by hand.
//:
//: The categories are taken from the messages this file actually produces. A
//: message that matches nothing is `other`, and that value is the signal that a
//: category is missing -- not a bucket to hide things in.
std::string classify_tool_error(const std::string& message) {
    struct Rule {
        const char* needle;
        const char* kind;
    };
    // Order matters: the more specific message wins.
    static const Rule rules[] = {
        {"is not permitted", "not_permitted"},
        {"refusing to", "refused_by_policy"},
        {"outside", "outside_allowed_root"},
        {"does not exist", "not_found"},
        {"no such file", "not_found"},
        {"is a directory", "is_directory"},
        {"permission denied", "permission_denied"},
        {"timed out", "timeout"},
        {"timeout", "timeout"},
        {"no match", "no_match"},
        {"not valid JSON", "invalid_input"},
        {"invalid", "invalid_input"},
        {"is empty", "empty_input"},
        {"not a directory", "not_a_directory"},
        {"HTTP ", "transport"},
        {"could not", "unavailable"},
        {"cannot", "unavailable"},
    };
    for (const auto& rule : rules) {
        if (message.find(rule.needle) != std::string::npos) return rule.kind;
    }
    return "other";
}

ToolResult dispatch_safe(const ToolContext& context, const ContentBlock& call) {
    // O CHAMADO QUE NÃO SE PÔDE LER VIRA UM ERRO QUE O MODELO PODE CORRIGIR.
    //
    // O `StreamAssembler` marca na entrada quando os argumentos não formavam
    // JSON (`stream.cpp`). Aqui a marca vira o resultado: o modelo recebe de
    // volta o motivo e a chance de reescrever os argumentos.
    //
    // SEM ISTO O TURNO MORRIA. Medido 2026-11-18: um heredoc Python dentro de
    // `Bash` quebrou o JSON, e uma resposta que já tinha dois parágrafos
    // prontos chegou ao visitante como zero caracteres.
    if (call.tool_input.is_object() &&
        call.tool_input.contains("_winnex_parse_error")) {
        return ToolResult::error(
            "your tool call could not be read: " +
            call.tool_input["_winnex_parse_error"].get<std::string>() +
            "\nThe arguments must be a single valid JSON object. If the "
            "content has quotes or newlines, escape them — or write the file "
            "with the Write tool and run it, instead of a heredoc inside a "
            "shell string.");
    }
    if (!context.permits(call.tool_name)) {
        return ToolResult::error("tool '" + call.tool_name +
                                 "' is not permitted in this session");
    }

    // BeforeTool: a hook may veto the call before it touches anything.
    //
    // This is the point the header has been advertising since the plugin
    // system was written, and it was never called — a plugin that installed a
    // hook blocked nothing. It runs after the permission check and before the
    // tool, so the cheapest refusal wins and the tool never runs.
    if (!context.hooks.empty()) {
        const HookVerdict verdict = run_hooks(context.hooks, HookPoint::BeforeTool, call);
        if (!verdict.allow) {
            return ToolResult::error(
                verdict.reason.empty()
                    ? "a hook refused this call: " + call.tool_name
                    : "a hook refused this call: " + verdict.reason);
        }
    }

    // HOW LONG THE TOOL ITSELF TOOK, IN MILLISECONDS.
    //
    // The audit block carried `output_bytes` and nothing about time, so a tool
    // that went from 10 ms to 4 s between two releases left no trace at all:
    // the only timestamp on a block is when it was written. That is the
    // difference between a log that can report a slowdown and one that cannot.
    //
    // Measured around `dispatch` only, deliberately. The model round-trip
    // dominates a turn by orders of magnitude, and including it would drown the
    // number this field exists to expose.
    const auto tool_started = std::chrono::steady_clock::now();
    ToolResult result = dispatch(context, call);
    const auto tool_duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                      std::chrono::steady_clock::now() - tool_started)
                                      .count();
    result.output = sanitise_utf8(result.output);

    // The audit record is written before the hooks and before the size cut:
    // what the tool DID is the fact worth keeping, and a hook that rewrites the
    // result must not rewrite the record of it. The output itself is not
    // stored — only its size — because the output is where a key or a token
    // would appear, and an audit log that leaks secrets is a liability.
    if (context.audit != nullptr) {
        // `actor` is the owner scope, empty on a single-user workstation — the
        // same value the memory tiers are keyed on, so the trail and the
        // memory cannot disagree about which person a record belongs to.
        nlohmann::json record = {{"tool", call.tool_name},
                                 {"input", call.tool_input},
                                 {"failed", result.is_error},
                                 {"output_bytes", result.output.size()},
                                 {"actor", context.actor},
                                 {"in_container", !context.container_name.empty()}};
        // THE CONTEXT THAT MAKES THE RECORD COMPARABLE WITH ANOTHER ONE.
        //
        // Without `engine_version` a record from before a fix and a record from
        // after it are the same shape, so no fix can be credited or blamed.
        // Without `duration_ms` a slowdown is invisible: the only time field on
        // a block is when it was written, not how long the tool took.
        //
        // The version is compiled in, so this costs a string reference. The
        // duration is measured at the call site and passed through the context.
        record["engine_version"] = WINNEX_VERSION;
        if (!context.run_settings.empty()) {
            // Parsed rather than embedded as a string: an audit reader should be
            // able to query `config.max_turns` without a second parse, and a
            // nested string is how a log becomes a haystack.
            const nlohmann::json settings =
                nlohmann::json::parse(context.run_settings, nullptr,
                                      /*allow_exceptions=*/false);
            record["config"] = settings.is_discarded() ? nlohmann::json(context.run_settings)
                                                       : settings;
        }
        // THE CAUSE, NOT ONLY THE FACT. `failed: true` says something went
        // wrong; it does not say whether the file was missing, the path was
        // outside the allowed root, or the tool refused a policy. Those call
        // for different fixes, and the record above could not separate them.
        if (result.is_error) {
            record["error_kind"] = classify_tool_error(result.output);
        }
        record["duration_ms"] = tool_duration_ms;
        // Only when there is one: an absent key says "this run had no
        // narrator", while an empty string would say "the narrator had
        // nothing to say" — different facts, and the trail should not
        // conflate them.
        if (!context.narracao_da_ferramenta.empty()) {
            record["narracao"] = context.narracao_da_ferramenta;
        }
        context.audit->append("tool_call", record.dump());
    }

    // AfterTool: a hook may rewrite what the model sees, or replace a failed
    // result with a better message. Runs on the raw result, before the size
    // cut below, so a rewritten result is measured and cut like any other.
    if (!context.hooks.empty()) {
        const HookVerdict verdict =
            run_hooks(context.hooks, HookPoint::AfterTool, call, result);
        if (!verdict.allow) {
            result = ToolResult::error(
                verdict.reason.empty()
                    ? "a hook discarded this result: " + call.tool_name
                    : "a hook discarded this result: " + verdict.reason);
        } else if (!verdict.replacement.empty()) {
            result.output = verdict.replacement;
        }
    }

    // Cut here, once, at the moment the result is born.
    //
    // MEASURED: this was done in the compactor instead, and cost 49.7% more
    // over five turns on a 19 KB result — $0.002365 against $0.001189. Two
    // reasons, and the larger one is not the instability:
    //
    //   * an oversized block travelled to the provider once at full size
    //     before being cut (5,680 input tokens against 2,416);
    //   * cutting it again on later turns produced a different string, and
    //     each rewrite invalidated the provider's prefix cache downstream.
    //
    // Doing it here means the block enters the history already at its final
    // size and never changes. `elide_stable` is idempotent, so a later pass
    // over it is a no-op even if one happens.
    if (context.max_tool_result_chars > 0) {
        // A FILE THE VISITOR ATTACHED IS NOT JUST ANY RESULT.
        //
        // MEASURED 2026-11-17: two attachments of 18.5 KB and 20.9 KB against
        // the 8 KB ceiling. Every `Read` returned the file ELIDED; the agent
        // read `[... N characters elided ...]`, asked for another range, got
        // an elided one again, and spent 12 turns without ever writing the
        // answer — `stop_reason: max_turns`, `result: ""`. The visitor's
        // question went unanswered because the ceiling was smaller than the
        // document.
        //
        // The 8 KB ceiling is right for tool output in general (provider
        // cache, measured above). It is wrong for the file the visitor
        // DELIVERED: there the size is known, the content is the subject of
        // the conversation, and eliding it produces an agent that reads
        // forever. The WINDOW ceiling still holds as the real budget.
        const std::size_t kTetoAnexo = context.max_anexo_result_chars;
        // `tool_input` is JSON; `dump()` serialises the path for the search.
        // A `Read` of an attachment comes from `--anexo` and lives under
        // `anexos/` — that path is how we recognise it, without depending on
        // the caller marking anything.
        const std::string entrada_do_read =
            call.tool_input.is_null() ? "" : call.tool_input.dump();
        const bool eh_anexo = call.tool_name == "Read"
                              && entrada_do_read.find("/anexos/") != std::string::npos
                              && result.output.size() <= kTetoAnexo;
        // Ask the local model first, when the caller opted in and the result is
        // big enough for the question to be worth a call.
        //
        // The rule this replaces is by size alone, which cannot tell a directory
        // listing from a source file — and the source file, whose numbers and
        // paths the task depends on, is what the size rule cuts first. The
        // classifier is asked exactly one thing: does this need to stay whole?
        //
        // FAILURE IS "KEEP". Every path that is not an explicit "no" leaves the
        // result untouched: a model that is down, slow, or answers something
        // unparseable must not be able to delete the model's context.
        bool keep = true;
        bool asked = false;
        if (context.classify_with_local_model && !eh_anexo) {
            asked = classify_tool_result(context.local_model, call.tool_name, result.output,
                                         &keep);
        }

        if (eh_anexo) {
            // The attachment travels whole up to `kTetoAnexo`. Above that,
            // elide — a 1 MB file is not meant to fit the window.
            if (result.output.size() > kTetoAnexo) {
                result.output = elide_stable(result.output, kTetoAnexo);
            }
            // THE MARK GOES ON THE BLOCK, and it is what the compactor reads
            // on the next turn. Without it the 8 KB cut returns and undoes
            // this — measured: the agent read the whole attachment and, on the
            // next call, saw the same file elided again.
            result.eh_anexo = true;
        } else if (asked && !keep) {
            result.output = elide_stable(result.output, context.max_tool_result_chars);
        } else if (!asked) {
            result.output = elide_stable(result.output, context.max_tool_result_chars);
        }
        // asked && keep: the result travels whole, above the size limit. That is
        // the point of asking — and it is why this needs a real budget on the
        // caller's side, not a silent one here.
    }
    return result;
}

}  // namespace winnex
