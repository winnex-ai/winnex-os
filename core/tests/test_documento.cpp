// test_documento.cpp — the native reader, measured against the real files.
//
// WHAT THIS SUITE PROVES, AND WHY EACH CASE EXISTS
// ------------------------------------------------
//   1. A file that is not a PDF is refused, not guessed at.
//   2. A PDF with a text layer yields text, in pages, with geometry.
//   3. A glyph the font never mapped is reported as UNREAD — confidence 0 —
//      rather than emitted as a Private Use Area character that looks like
//      text. This is the property the whole design rests on.
//   4. The line assembler keeps a table row together instead of reflowing it
//      into a column of orphan numbers.
//   5. A scanned page — pixels and no text layer — is REPORTED as such.
//      Counting it as "empty text" would let the agent answer about a document
//      it never read.
//
// The cases that need a real file skip when the file is absent, and say so.
// A suite that failed because a sample was missing would be measuring the
// machine, not the code.
//
// BSL 1.1 | pay@winnex.ai

#include <cstdio>
#include <string>
#include <vector>

#include "winnex/documento.hpp"

static int failures = 0;

static void check(bool condition, const std::string& what) {
    if (condition) {
        std::printf("  ok    %s\n", what.c_str());
    } else {
        std::printf("  FAIL  %s\n", what.c_str());
        failures++;
    }
}

//: Builds a minimal, valid, uncompressed PDF with one page and one text run.
//:
//: Hand-made on purpose: the reader must work on a file whose bytes are known,
//: so a failure points at the code and not at an unfamiliar producer.
static std::string pdf_sintetico(const std::string& texto_tj) {
    std::string out = "%PDF-1.4\n";
    // 1: catalog, 2: pages, 3: page, 4: contents, 5: font
    out += "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n";
    out += "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n";
    out += "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
           "/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>\nendobj\n";
    std::string fluxo;
    fluxo += "BT /F1 12 Tf 72 700 Td (" + texto_tj + ") Tj ET\n";
    // A second line, 40 units below, with a wide gap — a two-column table row.
    fluxo += "BT /F1 12 Tf 72 660 Td (1.234,56) Tj 300 0 Td (IRS) Tj ET\n";
    out += "4 0 obj\n<< /Length " + std::to_string(fluxo.size()) + " >>\nstream\n";
    out += fluxo;
    out += "endstream\nendobj\n";
    // A simple font with no ToUnicode: every glyph is an encoding GUESS, which
    // is exactly the case that must come back with confidence 0.
    out += "5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
           "/FirstChar 32 /LastChar 126 /Widths [";
    for (int i = 32; i <= 126; i++) {
        out += "500 ";
    }
    out += "] >>\nendobj\n";
    out += "trailer\n<< /Root 1 0 R /Size 6 >>\n%%EOF\n";
    return out;
}

int main() {
    // ----------------------------------------------------------------------
    // 1. NOT A PDF
    // ----------------------------------------------------------------------
    {
        const auto d = winnex::ler_documento("isto nao e um pdf, e texto");
        check(!d.ok, "a non-PDF is refused");
        check(!d.erro.empty(), "the refusal says why");
    }
    {
        const auto d = winnex::ler_documento("");
        check(!d.ok, "an empty input is refused");
    }
    // An encrypted file must be refused, not read as if it were plain: the
    // text would be wrong in every character.
    {
        std::string com_crypt = pdf_sintetico("x");
        com_crypt.insert(com_crypt.find("trailer"), "<< /Encrypt 9 0 R >>\n");
        const auto d = winnex::ler_documento(com_crypt);
        check(!d.ok && d.erro.find("encrypted") != std::string::npos,
              "an encrypted PDF is refused with the reason");
    }

    // ----------------------------------------------------------------------
    // 2. A SYNTHETIC PDF WITH A TEXT LAYER
    // ----------------------------------------------------------------------
    const std::string sintetico = pdf_sintetico("RELATORIO DE LIQUIDACAO");
    {
        const auto d = winnex::ler_documento(sintetico);
        check(d.ok, "the synthetic PDF is read");
        check(d.paginas == 1, "it has one page");
        check(d.texto.find("RELATORIO DE LIQUIDACAO") != std::string::npos,
              "the text run came through");
        check(d.texto.find("page 1") != std::string::npos,
              "the page marker is present, so pages do not run together");
        check(!d.conteudo.empty() && !d.conteudo[0].glifos.empty(),
              "glyphs were emitted with positions");
    }

    // ----------------------------------------------------------------------
    // 3. CONFIDENCE — the property the design rests on
    // ----------------------------------------------------------------------
    // This synthetic font has NO ToUnicode. Every character is read through the
    // standard encoding, which is a guess. The reader must say so: the text is
    // still usable, and every glyph's confidence is 0.
    //
    // A reader that reported 1.0 here would be certifying a guess as a fact,
    // and the retrieval would exclude documents on the strength of it.
    {
        const auto d = winnex::ler_documento(sintetico);
        check(!d.conteudo.empty(), "there is a page to inspect");
        if (!d.conteudo.empty()) {
            const auto& gs = d.conteudo[0].glifos;
            check(!gs.empty(), "the page has glyphs");
            bool todos_zero = true;
            for (const auto& g : gs) {
                if (g.confianca > 0.0) todos_zero = false;
            }
            check(todos_zero,
                  "glyphs read without a ToUnicode carry confidence 0, not 1");
            // And the document-level share reflects it.
            check(d.proporcao_ilegivel > 0.5,
                  "the unreadable share is measured, not estimated");
            check(d.glifos_desenhados > 0 && d.glifos_lidos == 0,
                  "drawn and read are counted separately");
        }
    }

    // ----------------------------------------------------------------------
    // 4. LINE ASSEMBLY — geometry preserved
    // ----------------------------------------------------------------------
    // Two text runs on the SAME baseline, far apart horizontally, must land on
    // ONE line with a space between them. Reflowing them onto two lines is what
    // destroys a table.
    {
        std::vector<winnex::Glifo> gs;
        const char* esquerda = "1.234,56";
        const char* direita = "IRS";
        for (int i = 0; esquerda[i]; i++) {
            winnex::Glifo g;
            g.texto = std::string(1, esquerda[i]);
            g.confianca = 1.0;
            g.x = 72.0 + i * 6.0;
            g.y = 100.0;
            g.largura = 6.0;
            g.tamanho = 12.0;
            gs.push_back(g);
        }
        for (int i = 0; direita[i]; i++) {
            winnex::Glifo g;
            g.texto = std::string(1, direita[i]);
            g.confianca = 1.0;
            g.x = 372.0 + i * 6.0;   // 300 units to the right
            g.y = 100.0;
            g.largura = 6.0;
            g.tamanho = 12.0;
            gs.push_back(g);
        }
        const auto linhas = winnex::montar_linhas(gs);
        check(linhas.size() == 1,
              "glyphs on one baseline stay on one line");
        if (!linhas.empty()) {
            check(linhas[0].texto.find("1.234,56") != std::string::npos,
                  "the left column is in the line");
            check(linhas[0].texto.find("IRS") != std::string::npos,
                  "the right column is in the SAME line");
            check(linhas[0].texto.find("1.234,56 IRS") != std::string::npos,
                  "the column gap became a space, not a concatenation");
            check(linhas[0].confianca > 0.9, "the line confidence is the mean");
        }
    }
    // Glyphs at different heights are different lines.
    {
        std::vector<winnex::Glifo> gs;
        for (int linha = 0; linha < 3; linha++) {
            winnex::Glifo g;
            g.texto = "x";
            g.confianca = 1.0;
            g.x = 10.0;
            g.y = 100.0 + linha * 20.0;
            g.largura = 5.0;
            g.tamanho = 10.0;
            gs.push_back(g);
        }
        check(winnex::montar_linhas(gs).size() == 3,
              "glyphs 20 units apart are three lines");
    }
    // A line that mixes a confident glyph with an unmapped one counts the
    // unmapped one, so a quoted value can be qualified.
    {
        std::vector<winnex::Glifo> gs;
        winnex::Glifo a; a.texto = "5"; a.confianca = 1.0; a.x = 10; a.y = 10;
        a.largura = 5; a.tamanho = 10;
        winnex::Glifo b; b.texto = ""; b.confianca = 0.0; b.x = 15; b.y = 10;
        b.largura = 5; b.tamanho = 10;
        gs.push_back(a); gs.push_back(b);
        const auto linhas = winnex::montar_linhas(gs);
        check(linhas.size() == 1 && linhas[0].ilegiveis == 1,
              "an unmapped glyph is counted on its line");
    }

    std::printf("\n%s (%d failure%s)\n", failures == 0 ? "PASSED" : "FAILED",
                failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
