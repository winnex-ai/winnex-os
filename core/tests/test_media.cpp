// test_media.cpp — an image must reach the model as bytes, not as words.
//
// Every failure here is silent in production: the request still succeeds, the
// model answers anyway, and the answer is a guess about a picture it never
// saw. That is why the type is checked from the first bytes, the base64 is
// checked against known vectors, and the round trip is checked for exact
// reconstruction of the payload.

#include "winnex/media.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include "winnex/message.hpp"

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) {
        std::printf("  ok    %s\n", what);
    } else {
        std::printf("  FAIL  %s\n", what);
        ++failures;
    }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

namespace fs = std::filesystem;

// A real 1x1 PNG. Written from its construction rather than checked in as a
// binary fixture, so the test file stays text and the bytes are auditable.
std::string one_pixel_png() {
    return std::string(
        "\x89PNG\r\n\x1a\n"          // signature
        "\x00\x00\x00\x0dIHDR"       // IHDR, 13 bytes
        "\x00\x00\x00\x01"           // width 1
        "\x00\x00\x00\x01"           // height 1
        "\x08\x02\x00\x00\x00"       // 8-bit RGB
        "\x90\x77\x53\xde"           // IHDR CRC
        "\x00\x00\x00\x0cIDAT"       // IDAT, 12 bytes
        "\x08\xd7\x63\xf8\xcf\xc0\x00\x00"
        "\x03\x01\x01\x00"
        "\x18\xdd\x8d\xb0"           // IDAT CRC
        "\x00\x00\x00\x00IEND"       // IEND
        "\xae\x42\x60\x82",          // IEND CRC
        67);
}

std::string write_temp(const std::string& name, const std::string& bytes) {
    const fs::path path = fs::temp_directory_path() / name;
    std::ofstream out(path, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return path.string();
}

void test_base64_known_vectors() {
    section("base64 vectors");

    // A one-character error here corrupts every image and is invisible in the
    // request: the provider decodes garbage and says nothing useful.
    check(winnex::base64_encode("") == "", "empty stays empty");
    check(winnex::base64_encode("f") == "Zg==", "one byte pads with two =");
    check(winnex::base64_encode("fo") == "Zm8=", "two bytes pad with one =");
    check(winnex::base64_encode("foo") == "Zm9v", "three bytes need no padding");
    check(winnex::base64_encode("foob") == "Zm9vYg==", "four bytes pad again");
    check(winnex::base64_encode("fooba") == "Zm9vYmE=", "five bytes");
    check(winnex::base64_encode("foobar") == "Zm9vYmFy", "six bytes");

    // Bytes above 0x7f must not be treated as signed chars: a negative index
    // into the alphabet table reads before the array.
    const std::string high("\xff\xff\xff", 3);
    check(winnex::base64_encode(high) == "////", "high bytes are not sign-extended");
}

void test_sniff_decides_by_bytes() {
    section("sniffing by content, not by name");

    const std::string png = write_temp("winnex_test_real.png", one_pixel_png());
    check(winnex::sniff_media_type(png) == "image/png", "a real PNG is identified");

    // The important case: a .png that is not a PNG. Trusting the extension
    // sends the provider a mislabelled block and the error never names it.
    const std::string fake = write_temp("winnex_test_fake.png", "isto nao e uma imagem");
    check(winnex::sniff_media_type(fake).empty(), "text named .png is refused");

    const std::string jpeg = write_temp("winnex_test.jpg", std::string("\xff\xd8\xff\xe0", 4) + "rest");
    check(winnex::sniff_media_type(jpeg) == "image/jpeg", "JPEG identified by SOI marker");

    const std::string gif = write_temp("winnex_test.gif", "GIF89a" + std::string(10, '\0'));
    check(winnex::sniff_media_type(gif) == "image/gif", "GIF identified");

    const std::string pdf = write_temp("winnex_test.pdf", "%PDF-1.4\n" + std::string(10, '\0'));
    check(winnex::sniff_media_type(pdf) == "application/pdf", "PDF identified");

    const std::string missing = (fs::temp_directory_path() / "winnex_nao_existe.bin").string();
    check(winnex::sniff_media_type(missing).empty(), "a missing file sniffs as empty, not a crash");

    // ── ODT E ODP: O CASO QUE FALHOU EM PRODUÇÃO DUAS VEZES NUM DIA ──────
    //
    // MEDIDO 2026-11-25, no journal do gateway: um `.odt` do visitante
    // chegava como `application/zip` e era recusado com "if it is an image
    // use the image option, if it is a PDF use the document option" —
    // nenhuma das duas serve. O detector conhecia ODS e OOXML, e não ODT.
    //
    // O zip abaixo é montado à mão porque `zipfile` não existe em C++: o
    // sniff só olha os primeiros 4 KB, então o que importa é o `mimetype`
    // do começo, que é o que o formato exige que esteja descomprimido e em
    // primeiro lugar.
    const auto zip_com = [&](const std::string& nome, const std::string& membro,
                             const std::string& marca) {
        std::string z = "PK\x03\x04";         // assinatura local header
        z += std::string(26, '\0');           // resto do header (zeros bastam)
        z += membro + marca + std::string(64, '\0');
        return write_temp(nome, z);
    };
    const std::string odt = zip_com("winnex_test_real.odt", "mimetype",
                                    "application/vnd.oasis.opendocument.text");
    check(winnex::sniff_media_type(odt) ==
              "application/vnd.oasis.opendocument.text",
          "ODT is named, not left as application/zip");

    const std::string odp = zip_com("winnex_test_real.odp", "mimetype",
                                    "application/vnd.oasis.opendocument.presentation");
    check(winnex::sniff_media_type(odp) ==
              "application/vnd.oasis.opendocument.presentation",
          "ODP is named");

    // Um zip comum continua sendo zip: a marca não pode ser inventada.
    const std::string zip = zip_com("winnex_test_real.zip", "readme.txt", "texto qualquer");
    check(winnex::sniff_media_type(zip) == "application/zip",
          "a plain zip is still a zip");

    fs::remove(png);
    fs::remove(fake);
    fs::remove(jpeg);
    fs::remove(gif);
    fs::remove(pdf);
    fs::remove(odt);
    fs::remove(odp);
    fs::remove(zip);
}

void test_load_image_produces_a_block() {
    section("loading an image");

    const std::string path = write_temp("winnex_test_load.png", one_pixel_png());
    const auto loaded = winnex::load_image(path);

    check(loaded.ok, "a real PNG loads");
    check(loaded.block.kind == winnex::ContentBlock::Kind::Image, "block kind is Image");
    check(loaded.block.media_type == "image/png", "media type carried on the block");
    check(!loaded.block.media_data.empty(), "payload is not empty");

    // The protocol rejects a data: prefix with an error that does not mention
    // it, so the loader must hand over bare base64.
    check(loaded.block.media_data.rfind("data:", 0) != 0, "no data: prefix on the payload");

    const auto json = loaded.block.to_json();
    check(json["type"] == "image", "serialises as an image block");
    check(json["source"]["type"] == "base64", "source type is base64");
    check(json["source"]["data"] == loaded.block.media_data, "payload survives to_json");

    fs::remove(path);
}

void test_non_image_is_refused_with_a_reason() {
    section("refusals name the cause");

    const std::string text = write_temp("winnex_test_notimage.png", "apenas texto");
    const auto loaded = winnex::load_image(text);
    check(!loaded.ok, "text is not loaded as an image");
    check(!loaded.error.empty(), "the refusal carries a message");
    check(loaded.error.find("first bytes") != std::string::npos,
          "the message says the decision was made from the bytes");

    // A PDF is a document, not an image: sending it as image/png is the
    // mistake this branch exists to prevent.
    const std::string pdf = write_temp("winnex_test_doc.pdf", "%PDF-1.4\n" + std::string(10, '\0'));
    check(!winnex::load_image(pdf).ok, "a PDF is not accepted as an image");
    check(winnex::load_document(pdf).ok, "the same PDF loads as a document");

    fs::remove(text);
    fs::remove(pdf);
}

void test_text_document_is_inlined() {
    section("a text file is inlined, not refused");

    // O DEFEITO QUE ESTE TESTE PINOU, MEDIDO 2026-11-21.
    //
    // O gateway manda todo anexo que não é imagem para `--pdf`
    // (`gateway.py:7552`), e `load_document` recusa o que não começa com os
    // magic bytes de PDF. Um `.md`, um `.txt`, um `.csv` — os anexos mais
    // comuns de uma conversa — faziam o motor sair com erro ANTES de qualquer
    // chamada ao modelo. A pergunta "analise o documento em anexo" respondia
    // "não há um arquivo de anexo fornecido", com o arquivo gravado no disco.
    //
    // A CORREÇÃO: texto vira bloco `text`, com o conteúdo dentro. Não precisa
    // de `tool_use`, de `Read`, nem de o provedor ter function calling — três
    // coisas que o `sg-core` não faz.
    const std::string conteudo =
        "RELATORIO\n\nO metodo Madhava usa cosseno exato.\nQuarta linha aqui.\n";
    const std::string path = write_temp("winnex_test_nota.md", conteudo);

    // O caminho antigo continua recusando — é o certo, ele só aceita PDF.
    check(!winnex::load_document(path).ok, "load_document still refuses a .md (it is PDFs only)");

    const auto loaded = winnex::load_text_document(path);
    check(loaded.ok, "load_text_document accepts a .md");
    check(loaded.block.kind == winnex::ContentBlock::Kind::Text, "the block kind is Text");
    check(loaded.block.text.find("cosseno exato") != std::string::npos,
          "the content is in the block");
    check(loaded.block.text.find("Quarta linha") != std::string::npos,
          "the whole file is in the block, not a prefix");
    // O NOME É O QUE TORNA `arquivo:linha` POSSÍVEL. Sem ele o modelo recebe um
    // bloco de texto solto e não sabe de onde ele veio.
    check(loaded.block.text.find("winnex_test_nota.md") != std::string::npos,
          "the block names the file it came from");
    check(!loaded.note.empty(), "the loader reports how it inlined");

    // O bloco serializa como texto — sem `source`, sem base64.
    const auto json = loaded.block.to_json();
    check(json["type"] == "text", "serialises as a text block");
    check(!json.contains("source"), "no base64 source on a text block");

    // UM BINÁRIO NÃO VIRA TEXTO. Mandar bytes binários como texto produz uma
    // resposta confiante sobre lixo, que é o defeito que `parece_texto` evita.
    const std::string bin = write_temp("winnex_test_bin.dat", std::string(64, '\x00'));
    const auto recusado = winnex::load_text_document(bin);
    check(!recusado.ok, "a binary file is not inlined as text");
    check(recusado.error.find("not text") != std::string::npos, "the refusal says why");

    fs::remove(path);
    fs::remove(bin);
}

void test_document_block_shape() {
    section("document block");

    const auto block = winnex::ContentBlock::make_document("JVBERi0=", "application/pdf", "relatorio.pdf");
    const auto json = block.to_json();
    check(json["type"] == "document", "serialises as a document block");
    check(json["source"]["media_type"] == "application/pdf", "media type preserved");

    const auto back = winnex::ContentBlock::from_json(json);
    check(back.kind == winnex::ContentBlock::Kind::Document, "kind survives the round trip");
    check(back.media_data == "JVBERi0=", "payload survives the round trip");
}

void test_image_roundtrip_is_exact() {
    section("image round trip");

    // Base64 is not UTF-8 and not JSON-safe by accident: a payload that is
    // re-encoded or trimmed here changes the pixels the model sees.
    const auto block = winnex::ContentBlock::make_image("iVBORw0KGgoAAAANSUhEUg==", "image/png");
    const auto json = block.to_json();

    check(json["type"] == "image", "type is image");
    check(json["source"]["type"] == "base64", "source type is base64");
    check(json["source"]["media_type"] == "image/png", "media type preserved");

    const auto back = winnex::ContentBlock::from_json(json);
    check(back.kind == winnex::ContentBlock::Kind::Image, "kind preserved");
    check(back.media_data == block.media_data, "payload is byte-identical");
}

void test_media_is_counted_by_the_compactor() {
    section("compaction accounting");

    // Measured bug: block_chars did not count Image or Document, so a
    // conversation full of images looked empty — the compactor never fired and
    // the request blew past the context limit. The payload must weigh
    // something, or the budget that decides when to compact is wrong.
    const auto text = winnex::ContentBlock::make_text("x");
    const auto image = winnex::ContentBlock::make_image(std::string(4096, 'A'), "image/png");

    check(image.is_media(), "an image reports itself as media");
    check(!text.is_media(), "text does not report itself as media");
    check(image.media_data.size() == 4096, "the payload is held whole, not truncated");

    const winnex::Message message = winnex::Message::user({image});
    check(message.flat_text().empty(), "flat_text does not dump base64 as text");
}

void test_tool_result_carries_media() {
    section("tool result with media");

    // Read of a PNG has to return pixels. Before this, it returned mojibake cut
    // at the result limit and the model was told the file existed but never
    // shown it.
    auto block = winnex::ContentBlock::make_tool_result("tool-1", "(attached an image)", false);
    block.tool_blocks.push_back(winnex::ContentBlock::make_image("AAAA", "image/png"));

    check(block.kind == winnex::ContentBlock::Kind::ToolResult, "still a tool result");
    check(block.tool_blocks.size() == 1, "the image travels with the result");
    check(block.tool_blocks[0].kind == winnex::ContentBlock::Kind::Image, "as an image block");

    const auto json = block.to_json();
    // A result that is not pure text must send `content` as an array; the
    // provider rejects a block array inside a string.
    check(json["content"].is_array(), "content is an array when blocks are present");
}

}  // namespace

int main() {
    test_base64_known_vectors();
    test_sniff_decides_by_bytes();
    test_load_image_produces_a_block();
    test_non_image_is_refused_with_a_reason();
    test_text_document_is_inlined();
    test_document_block_shape();
    test_image_roundtrip_is_exact();
    test_media_is_counted_by_the_compactor();
    test_tool_result_carries_media();

    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
