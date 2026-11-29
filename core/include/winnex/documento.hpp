// documento.hpp — native document reading, with the geometry kept.
//
// WHY THIS EXISTS
// ---------------
// The engine read PDFs by shelling out to `pdftotext`. That works, and it
// throws away the two things this project needs most:
//
//   GEOMETRY — `pdftotext` reflows text into reading order. A table of a
//     payment slip becomes a column of numbers with no row to belong to:
//     "1.234,56" and "IRS" land on separate lines and the association is gone.
//     The operator sees an invoice, the agent sees a list of orphan numbers,
//     and the answer is correctly uncertain about a file that was never
//     ambiguous.
//
//   CONFIDENCE — a glyph the font never mapped to Unicode is emitted as a
//     Private Use Area code point, and the caller has no way to tell it apart
//     from a real one. Measured 2026-11-16 on a payment slip: 23.1% of the
//     characters were PUA. That is not text; it is a picture of text, wearing
//     a string's clothes.
//
// The reader here keeps both: every glyph carries its position on the page and
// its own confidence, so a number that was read with certainty can be trusted
// and a word that was guessed can be qualified.
//
// WHY CONFIDENCE MATTERS BEYOND THE PROMPT
// ----------------------------------------
// This is the part that changes the retrieval, not just the answer. A document
// whose text has uncertain glyphs is not a point in vector space — it is a
// BALL: any reading consistent with the uncertainty is a possible vector. The
// Madhava bound is an upper bound on the cosine, so it can be evaluated over
// the whole ball, and a document whose BEST POSSIBLE cosine falls below the
// cut is excluded WITH PROOF even though its text is noisy.
//
// That is what turns OCR noise from a source of hallucination into a
// mathematical exclusion limit. The noise does not lower the ceiling on what
// can be proven; it widens the ball and the proof accounts for it.
//
// WHAT IT DOES NOT DO
// -------------------
// No rasterisation, no OCR of opaque pixels, no font program execution. Those
// live in their own layer (see texto_das_paginas) and this reader reports what
// it could not read rather than guessing. A glyph it cannot map is reported
// with its position, not silently replaced by '?'.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_DOCUMENTO_HPP
#define WINNEX_DOCUMENTO_HPP

#include <cstddef>
#include <string>
#include <vector>

namespace winnex {

//: One glyph, as it was drawn.
struct Glifo {
    //: The Unicode text this glyph maps to. Empty when the font's ToUnicode
    //: has no entry for it and the encoding gave nothing usable.
    std::string texto;
    //: 1.0 — the font's ToUnicode gave a real Unicode code point.
    //: 0.0 — the mapping is absent, or points into the Private Use Area, which
    //:       is where a font puts a glyph it did not name. The glyph is drawn
    //:       and its identity is a guess; nothing downstream may treat it as
    //:       text.
    //:
    //: There is no middle value on purpose. A confidence of 0.6 would invite
    //: averaging, and averaging a lie with a fact gives a plausible lie.
    double confianca = 0.0;
    //: Where the glyph sits, in page units with the origin at the top-left
    //: (PDF's own origin is bottom-left; it is flipped here because every
    //: consumer thinks of a page top-down).
    double x = 0.0;
    double y = 0.0;
    //: Advance width in page units, so a caller can tell a space from a gap.
    double largura = 0.0;
    //: Font size, for ordering and for detecting a heading.
    double tamanho = 0.0;
};

//: One line of text, reassembled from the glyphs that share a baseline.
struct Linha {
    std::string texto;
    double x = 0.0;
    double y = 0.0;
    double tamanho = 0.0;
    //: Mean confidence of the glyphs in the line.
    double confianca = 0.0;
    //: How many glyphs could not be mapped. A line with unmapped glyphs is
    //: quoted with a caveat, never as a fact.
    int ilegiveis = 0;
};

//: One page.
struct Pagina {
    int numero = 0;
    double largura = 0.0;
    double altura = 0.0;
    std::vector<Glifo> glifos;
    std::vector<Linha> linhas;
    //: True when the page has no text layer at all — a scan. The only page
    //: kind that genuinely needs pixels.
    bool sem_texto = false;
};

//: The result of reading a document.
struct Documento {
    bool ok = false;
    std::string erro;
    int paginas = 0;
    std::vector<Pagina> conteudo;

    //: The text, reassembled in reading order, with the table rows kept
    //: together. This is what goes into the prompt.
    std::string texto;

    //: Share of glyphs whose Unicode mapping was absent or Private Use.
    //: Measured, not estimated.
    double proporcao_ilegivel = 0.0;
    //: Glyphs read / glyphs drawn. The denominator is what makes the share
    //: above meaningful: 0.2 of a hundred glyphs is not the same document as
    //: 0.2 of fifty thousand.
    std::size_t glifos_lidos = 0;
    std::size_t glifos_desenhados = 0;
};

//: Reads a PDF from bytes, without a subprocess and without a dependency
//: beyond zlib. Returns `ok == false` with the reason when the file is not a
//: PDF, is encrypted, or is damaged in a way the reader cannot skip past.
Documento ler_documento(const std::string& bytes);

//: Reads a PDF from a path. Convenience over the bytes form.
Documento ler_documento_arquivo(const std::string& caminho);

//: Reassembles lines from glyphs. Exposed because the table reconstruction is
//: the part most likely to need its own test, and a private function cannot be
//: tested from outside.
std::vector<Linha> montar_linhas(const std::vector<Glifo>& glifos);

}  // namespace winnex

#endif  // WINNEX_DOCUMENTO_HPP
