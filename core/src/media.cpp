// media.cpp — sniffing, measuring and encoding an image or a PDF.

#include "winnex/media.hpp"
#include "winnex/anexo.hpp"   // orcamento_texto_anexo: o teto do que entra no prompt

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace winnex {
namespace {

bool read_all(const std::string& path, std::string* bytes, std::string* error,
              std::size_t limit) {
    std::error_code ec;
    const auto size = fs::file_size(path, ec);
    if (ec) {
        *error = "cannot read " + path + ": " + ec.message();
        return false;
    }
    if (size == 0) {
        *error = path + " is empty";
        return false;
    }
    // Checked before reading: a 2 GB file should not be loaded to discover it
    // is too large.
    if (size > limit) {
        std::ostringstream message;
        message << path << " is " << (size >> 20) << " MB, above the "
                << (limit >> 20) << " MB limit for this media type; "
                   "resize or compress it first. It was NOT truncated, because "
                   "a partially sent image is answered confidently and wrongly.";
        *error = message.str();
        return false;
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        *error = "cannot open " + path;
        return false;
    }
    bytes->assign((std::istreambuf_iterator<char>(input)),
                  std::istreambuf_iterator<char>());
    if (bytes->size() > limit) {
        *error = path + " grew while being read; try again";
        return false;
    }
    return true;
}

bool starts_with(const std::string& bytes, const char* magic, std::size_t length) {
    return bytes.size() >= length && bytes.compare(0, length, magic, length) == 0;
}

// The extension the user gave, lowercased, for the note about disagreement.
std::string extension_of(const std::string& path) {
    std::string ext = fs::path(path).extension().string();
    for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext;
}

// The extension a media type usually carries, so the note can say what the
// file actually is rather than only that it is not what the name claims.
const char* expected_extension(const std::string& media_type) {
    if (media_type == "image/png") return ".png";
    if (media_type == "image/jpeg") return ".jpg";
    if (media_type == "image/gif") return ".gif";
    if (media_type == "image/webp") return ".webp";
    if (media_type == "application/pdf") return ".pdf";
    return "";
}

}  // namespace

std::string base64_encode(const std::string& bytes) {
    static const char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    std::string out;
    out.reserve(((bytes.size() + 2) / 3) * 4);

    std::size_t i = 0;
    const auto* data = reinterpret_cast<const unsigned char*>(bytes.data());
    for (; i + 2 < bytes.size(); i += 3) {
        const unsigned int chunk =
            (static_cast<unsigned int>(data[i]) << 16) |
            (static_cast<unsigned int>(data[i + 1]) << 8) |
            static_cast<unsigned int>(data[i + 2]);
        out.push_back(alphabet[(chunk >> 18) & 0x3F]);
        out.push_back(alphabet[(chunk >> 12) & 0x3F]);
        out.push_back(alphabet[(chunk >> 6) & 0x3F]);
        out.push_back(alphabet[chunk & 0x3F]);
    }
    // The tail is padded with '=' and the padding is part of the format: a
    // decoder rejects a base64 string whose length is not a multiple of four.
    if (i + 1 == bytes.size()) {
        const unsigned int chunk = static_cast<unsigned int>(data[i]) << 16;
        out.push_back(alphabet[(chunk >> 18) & 0x3F]);
        out.push_back(alphabet[(chunk >> 12) & 0x3F]);
        out.push_back('=');
        out.push_back('=');
    } else if (i + 2 == bytes.size()) {
        const unsigned int chunk = (static_cast<unsigned int>(data[i]) << 16) |
                                   (static_cast<unsigned int>(data[i + 1]) << 8);
        out.push_back(alphabet[(chunk >> 18) & 0x3F]);
        out.push_back(alphabet[(chunk >> 12) & 0x3F]);
        out.push_back(alphabet[(chunk >> 6) & 0x3F]);
        out.push_back('=');
    }
    return out;
}

// ZIP, AND THE OFFICE FORMATS THAT ARE ZIP INSIDE.
//
// Every OOXML file (`.xlsx`, `.docx`, `.pptx`) starts with the same four
// bytes: `PK\x03\x04`. Distinguishing them needs a look INSIDE, and the type is
// what decides which extractor runs — a spreadsheet read as an archive is a
// list of `xl/worksheets/sheet1.xml`, not the numbers in the cells.
//
// MEASURED 2026-11-18: without this, a `.xlsx` fell through to the text rule,
// failed the printable-ratio test, and was handled as generic binary (`file` +
// `strings`). An agent given one spent its turns writing
// `python3 -c "import zipfile..."` by hand until `max_turns` — the same shape
// as the CAD drawings.
//
// `cabeça` is the first bytes (enough for the `PK` signature). `tudo`, when
// given, is the whole content and lets the window be 4 KB; when empty the
// caller only has the header, and the answer stops at "it is a zip".
//
// It lives in one function because the two sniffers above MUST agree: two
// copies of a signature table diverge on the first format added.
std::string tipo_de_zip(const std::string& cabeca, const std::string& tudo) {
    if (!starts_with(cabeca, "PK\x03\x04", 4)) return "";
    const std::string janela = tudo.empty()
        ? cabeca
        : tudo.substr(0, std::min<std::size_t>(tudo.size(), 4096));
    // `[Content_Types].xml` is the first entry of every Office file and names
    // the application in its part paths: `xl/`, `word/`, `ppt/`.
    if (janela.find("xl/") != std::string::npos) {
        return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";
    }
    if (janela.find("word/") != std::string::npos) {
        return "application/vnd.openxmlformats-officedocument.wordprocessingml.document";
    }
    if (janela.find("ppt/") != std::string::npos) {
        return "application/vnd.openxmlformats-officedocument.presentationml.presentation";
    }
    if (janela.find("opendocument.spreadsheet") != std::string::npos) {
        return "application/vnd.oasis.opendocument.spreadsheet";
    }
    // ── ODT: O OPENOFFICE DE TEXTO CAÍA EM `application/zip` ─────────────
    //
    // MEDIDO 2026-11-25, no journal do gateway, DUAS vezes no mesmo dia:
    //
    //   error: --pdf ...Winnex_Questionario_Alinhamento_NOVO.odt: ... is not
    //   text (decided by its first bytes); if it is an image use the image
    //   option, if it is a PDF use the document option
    //
    // A cadeia: `_receber_anexos` (o caminho do CHAT) não valida extensão;
    // o repasse manda todo não-imagem para `--pdf`; este detector conhecia
    // ODS (`.ods`) e OOXML, mas não ODT — o `.odt` virava `application/zip`,
    // que não começa com `application/vnd.openxmlformats-` e portanto não
    // passava no `ooxml` de `load_text_document`; e a recusa sugeria "use a
    // opção de imagem ou a de PDF", nenhuma das quais serve.
    //
    // O ODS já era tratado, e o extrator de planilha já abria ODS. Faltava
    // só o NOME do tipo — a mesma classe do `.docx` que a §20 documenta:
    // o motor sabia identificar o container e não sabia nomeá-lo.
    if (janela.find("opendocument.text") != std::string::npos) {
        return "application/vnd.oasis.opendocument.text";
    }
    if (janela.find("opendocument.presentation") != std::string::npos) {
        return "application/vnd.oasis.opendocument.presentation";
    }
    return "application/zip";
}

std::string sniff_media_type(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) return "";

    // Twelve bytes is enough for every signature below, including WebP's
    // "RIFF....WEBP", which needs the bytes at offset 8.
    std::string head(12, '\0');
    input.read(head.data(), static_cast<std::streamsize>(head.size()));
    head.resize(static_cast<std::size_t>(input.gcount()));

    if (starts_with(head, "\x89PNG\r\n\x1a\n", 8)) return "image/png";
    if (starts_with(head, "\xFF\xD8\xFF", 3)) return "image/jpeg";
    if (starts_with(head, "GIF87a", 6) || starts_with(head, "GIF89a", 6)) return "image/gif";
    if (starts_with(head, "RIFF", 4) && head.size() >= 12 &&
        head.compare(8, 4, "WEBP") == 0) {
        return "image/webp";
    }
    if (starts_with(head, "%PDF-", 5)) return "application/pdf";
    // ZIP: 12 BYTES ARE NOT ENOUGH TO TELL A SPREADSHEET FROM AN ARCHIVE.
    //
    // The signature is `PK\x03\x04` for all of them; what distinguishes
    // `.xlsx` from `.zip` is the entry names inside, and those live past the
    // first local header. MEASURED 2026-11-18: with only 12 bytes the answer
    // was always `application/zip`, so `Read` treated the attachment as an
    // image, and the spreadsheet extractor was never reached.
    //
    // Reading 4 KB here is one extra read on the path that already opened the
    // file — and it is what makes the type decision correct.
    if (starts_with(head, "PK\x03\x04", 4)) {
        std::string janela(4096, '\0');
        input.clear();
        input.seekg(0);
        input.read(janela.data(), static_cast<std::streamsize>(janela.size()));
        janela.resize(static_cast<std::size_t>(input.gcount()));
        return tipo_de_zip(head, janela);
    }
    return "";
}
//
// `sniff_media_type` opens the file to read 12 bytes. A caller that receives
// the content over the network already has those bytes in hand, and writing
// them just to read them back would be a needless round-trip — and a window in
// which the file exists without having been identified. The type decision must
// happen BEFORE the write.
//
// The signatures are the same as `sniff_media_type`; if a new format goes in
// there, it goes in here. They sit together on purpose: separating them is how
// the two
// divergem.
std::string sniff_media_type_bytes(const std::string& bytes) {
    std::string head = bytes.substr(0, 12);
    if (starts_with(head, "\x89PNG\r\n\x1a\n", 8)) return "image/png";
    if (starts_with(head, "\xFF\xD8\xFF", 3)) return "image/jpeg";
    if (starts_with(head, "GIF87a", 6) || starts_with(head, "GIF89a", 6)) return "image/gif";
    if (starts_with(head, "RIFF", 4) && head.size() >= 12 &&
        head.compare(8, 4, "WEBP") == 0) {
        return "image/webp";
    }
    if (starts_with(head, "%PDF-", 5)) return "application/pdf";
    if (const std::string zip = tipo_de_zip(head, bytes); !zip.empty()) return zip;
    return "";
}

// Is it text? A file with no known magic bytes may still be useful — CSV, log,
// a code excerpt. The rule is conservative: no NUL in the first 8 KB, and most
// bytes printable or whitespace. A truncated JPEG passes the "no NUL" test and
// fails the ratio, which is what we want.
bool parece_texto(const std::string& bytes) {
    const std::size_t amostra = std::min<std::size_t>(bytes.size(), 8192);
    if (amostra == 0) return false;
    std::size_t imprimiveis = 0;
    for (std::size_t i = 0; i < amostra; i++) {
        const unsigned char c = static_cast<unsigned char>(bytes[i]);
        if (c == 0) return false;                    // NUL: binário, sem dúvida
        if (c == '\n' || c == '\r' || c == '\t') { imprimiveis++; continue; }
        if (c >= 0x20 && c != 0x7f) imprimiveis++;  // inclui UTF-8 multibyte
    }
    // 95% is loose enough for code and CSV, and tight enough to refuse binary
    // that happens to have no NUL.
    return imprimiveis * 100 >= amostra * 95;
}

MediaLoad load_image(const std::string& path) {
    MediaLoad result;

    const std::string media_type = sniff_media_type(path);
    if (media_type.empty()) {
        result.error = path + " is not a PNG, JPEG, GIF or WebP image "
                               "(decided by its first bytes, not its name)";
        return result;
    }
    if (media_type == "application/pdf") {
        result.error = path + " is a PDF, not an image; use the document "
                               "attachment instead of the image one";
        return result;
    }

    const std::string expected = expected_extension(media_type);
    if (!expected.empty() && extension_of(path) != expected &&
        !(media_type == "image/jpeg" && extension_of(path) == ".jpeg")) {
        result.note = "the file is named " + extension_of(path) +
                      " but its content is " + media_type;
    }

    std::string bytes;
    std::string error;
    if (!read_all(path, &bytes, &error, kMaxImageBytes)) {
        result.error = error;
        return result;
    }

    result.block = ContentBlock::make_image(base64_encode(bytes), media_type);
    result.block.media_note = result.note;
    result.ok = true;
    return result;
}

MediaLoad load_document(const std::string& path) {
    MediaLoad result;

    const std::string media_type = sniff_media_type(path);
    if (media_type != "application/pdf") {
        if (media_type.empty()) {
            result.error = path + " is not a PDF (decided by its first bytes); "
                                   "documents are PDFs, not Word files or text";
        } else {
            result.error = path + " is " + media_type +
                           ", which is an image, not a document; attach it with "
                           "the image option instead";
        }
        return result;
    }

    if (extension_of(path) != ".pdf") {
        result.note = "the file is named " + extension_of(path) +
                      " but its content is application/pdf";
    }

    std::string bytes;
    std::string error;
    if (!read_all(path, &bytes, &error, kMaxDocumentBytes)) {
        result.error = error;
        return result;
    }

    result.block = ContentBlock::make_document(
        base64_encode(bytes), media_type, fs::path(path).filename().string());
    result.block.media_note = result.note;
    result.ok = true;
    return result;
}

MediaLoad load_text_document(const std::string& path) {
    MediaLoad result;

    std::string bytes;
    std::string error;
    if (!read_all(path, &bytes, &error, kMaxDocumentBytes)) {
        result.error = error;
        return result;
    }
    if (bytes.empty()) {
        result.error = path + " is empty: there is nothing to read";
        return result;
    }
    // A DECISÃO É DO CONTEÚDO, como em toda esta árvore.
    //
    // Um `.md` que na verdade é um PNG chega aqui quando o chamador escolheu a
    // flag errada. Recusar é o certo: mandar bytes binários como texto produz
    // uma resposta confiante sobre lixo, que é o defeito que `parece_texto`
    // existe para evitar.
    //
    // ── OOXML É BINÁRIO E É DOCUMENTO, AO MESMO TEMPO ────────────────────
    //
    // MEDIDO 2026-11-24, no demo público: um `.docx` era recusado aqui com
    // "is not text (decided by its first bytes)". Verdade — `PK\x03\x04` não
    // é texto. Mas o `.docx` é um CONTAINER de texto, e recusá-lo manda o
    // visitante reenviar em outro formato por um defeito nosso.
    //
    // A distinção que faltava: "não é texto para inlinar" ≠ "não é legível".
    // O extrator (`texto_extraido_cacheado`) sabe abrir OOXML; o que este
    // `parece_texto` decidia era se os BYTES entram crus no prompt. Para um
    // zip de Office a resposta certa é "não entram crus, e não por isso
    // recuse".
    // OOXML (`.docx`/`.xlsx`) E OpenDocument (`.odt`/`.ods`) são a mesma
    // decisão: binário de container, conteúdo de texto. A primeira versão
    // testava só o prefixo OOXML, e por isso o `.odt` — que o detector agora
    // nomeia — cairia na recusa mesmo reconhecido.
    const std::string tipo = sniff_media_type(path);
    const bool ooxml =
        tipo.rfind("application/vnd.openxmlformats-officedocument.", 0) == 0 ||
        tipo.rfind("application/vnd.oasis.opendocument.", 0) == 0;
    if (!parece_texto(bytes) && !ooxml) {
        result.error = path + " is not text (decided by its first bytes); "
                               "if it is an image use the image option, if it "
                               "is a PDF use the document option";
        return result;
    }
    if (ooxml) {
        // O bloco leva o TEXTO extraído, não os bytes: um zip base64 no
        // prompt é ruído que nenhum elo da cadeia abre, e o extrator já
        // existe e já tem cache por sha256.
        std::string extracao;
        const std::string texto = texto_extraido_cacheado(
            path, tipo, &extracao, orcamento_texto_anexo(bytes.size()));
        if (texto.empty()) {
            result.error = path + ": o formato é reconhecido mas o texto não "
                                   "pôde ser extraído";
            return result;
        }
        result.block = ContentBlock::make_text(texto);
        result.note = extracao.empty() ? "ooxml" : extracao;
        result.ok = true;
        return result;
    }

    // ── O ORÇAMENTO DE TEXTO, PARA NAO REPETIR NO CAMINHO DO .TXT ────────
    //
    // MEDIDO 2026-11-23: a correção foi feita primeiro só no PDF, e o `.txt`
    // continuava indo INTEIRO para o prompt. Um `.md` de 60 KB tem o mesmo
    // efeito do PDF de 65 KB: ~15.000 tokens no sg-core, que comporta ~4.000.
    // É o defeito do "corrigir um caminho e esquecer o outro" que este arquivo
    // já registra em `gateway.py` (4000 vs 800 de `MAX_MESSAGE_CHARS`).
    //
    // O que NÃO se corta: os bytes lidos do disco. O arquivo inteiro está em
    // `Read`/`Grep` para o modelo quando precisar do resto — o orçamento é do
    // PROMPT, não do arquivo.
    const std::size_t orcamento = orcamento_texto_anexo(bytes.size());
    const bool cortado = orcamento < bytes.size();

    const std::string nome = fs::path(path).filename().string();
    // ── O CORTE TEM DE ESTAR NA LINHA QUE O GATEWAY LÊ ────────────────────
    //
    // A `note` anterior dizia `(65536 bytes, 12000 inlined)` — dois números que
    // o visitante não vê e o gateway não procura. O bloco abaixo sempre avisou
    // o MODELO (`; the first N bytes are below`); o VISITANTE não era avisado
    // de nada.
    //
    // MEDIDO 2026-11-24: `.txt` e `.md` saem por aqui, não pelo caminho do PDF,
    // e uma nota de 60 KB entrava como 12.000 chars com aparência de arquivo
    // inteiro. A palavra `truncated` é o que `gateway.py` procura para emitir
    // o `situacao` na tela — ela tem de estar nesta linha, e não só no bloco.
    result.note = cortado
        ? ("text truncated to " + std::to_string(orcamento) + " of "
           + std::to_string(bytes.size()) + " bytes (truncated; the rest is on disk)")
        : ("inlined as text (" + std::to_string(bytes.size()) + " bytes)");

    // O CONTEÚDO VAI INTEIRO, com um cabeçalho que diz de onde ele veio.
    //
    // O cabeçalho não é decoração: sem ele, o modelo recebe um bloco de texto
    // solto e não sabe se aquilo é a pergunta do visitante, uma instrução do
    // sistema ou um documento. A citação de `arquivo:linha` que o produto
    // promete só é possível se o modelo souber o nome do arquivo.
    std::string bloco;
    bloco.reserve((cortado ? orcamento : bytes.size()) + 512);
    bloco += "# Attached file: ";
    bloco += nome;
    bloco += " (";
    bloco += std::to_string(bytes.size());
    bloco += " bytes, plain text";
    // O AVISO VAI NO BLOCO, NÃO SÓ NO LOG. Um modelo que recebe o começo e não
    // sabe que há mais responde "o documento termina aqui" com confiança —
    // exatamente a resposta errada que a truncagem silenciosa produz.
    if (cortado) {
        bloco += "; the first ";
        bloco += std::to_string(orcamento);
        bloco += " bytes are below, the file continues beyond this point";
    }
    bloco += ")\n\n";
    bloco.append(bytes, 0, cortado ? orcamento : bytes.size());
    if (cortado) {
        bloco += "\n\n# (truncated here: use Read or Grep on the file for the rest)";
    }
    bloco += "\n\n# End of ";
    bloco += nome;

    result.block = ContentBlock::make_text(std::move(bloco));
    result.block.media_note = result.note;
    result.ok = true;
    return result;
}

}  // namespace winnex
