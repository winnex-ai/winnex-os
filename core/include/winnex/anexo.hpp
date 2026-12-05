// anexo.hpp — the receiving vessel for files.
//
// The engine already reads images and PDFs, but only by file path on the
// command line. An HTTP client has no command line: it has bytes. This module
// receives the bytes, decides what they are from the CONTENT, and leaves them
// in an isolated directory the agent reaches through a path returned here.
//
// See src/anexo.cpp for the reasoning behind each decision.

#pragma once

#include <cstddef>
#include <string>

namespace winnex {

// A file arriving. What the client knows: a name, maybe a type, and the bytes.
struct AnexoPedido {
    std::string nome;         // from the client, NOT trusted — sanitised
    std::string bytes;        // the content, exactly as it arrived
    std::string base_anexos;  // receiving directory (outside the project)

    //: 1-based page range to recognise, for a PDF read by OCR.
    //:
    //: Zero means the whole document, which is what every caller wanted until
    //: 2026-12-04. The range exists because a scanned page costs ~20 s of
    //: vision prefill: an 8-page CNIS took 165 s, and the PHP that asks for it
    //: has a 180 s request limit. A larger document does not fit in any single
    //: request, so the caller reads it in slices — and the caller is the only
    //: one that knows how much time it has.
    //:
    //: It travels on the REQUEST and not on the result because it changes what
    //: work is done, not what was learned: the same bytes asked twice with
    //: different ranges are two different extractions, and the cache must not
    //: confuse them.
    int pagina_de = 0;
    int pagina_ate = 0;
};

// What the reception determined. `ok == false` means the file was NOT written
// and `erro` says why, in the operator's language.
struct ResultadoAnexo {
    bool ok = false;
    std::string erro;

    std::string caminho;    // where it landed, absolute
    std::string nome;       // sanitised
    std::string media_type; // detected from content, never from the name
    std::string sha256;     // identity of the content
    std::size_t bytes = 0;
    bool eh_texto = false;  // plain text: the agent reads it with Read
};

// The size ceiling for a type. Images and PDFs have their own limits in
// media.hpp; everything else uses the document limit.
std::size_t limite_para(const std::string& media_type);

//: The text of a document, extracted once per CONTENT.
//:
//: Extraction is expensive — `pdftotext` on a 300-page PDF, OCR on a scan,
//: `unzip -l` on an archive — and the same bytes come back: copied to another
//: name, moved with its directory, downloaded again. The identity is the
//: sha256 of the bytes, never the path, so a file whose content CHANGED is
//: extracted again and the cache cannot serve a stale answer.
//:
//: The record is appended to `<XDG_CACHE_HOME>/winnex-code/extracao.jsonl`
//: (override with `WNNEX_EXTRACAO_CACHE`) with size, mtime, media type and HOW
//: the text was obtained — a scan laundered into a "layer read" would hide the
//: failure mode that matters. `extracao` is updated in place.
std::string texto_extraido_cacheado(const std::string& caminho,
                                    const std::string& media_type,
                                    std::string* extracao,
                                    std::size_t limite = 64u << 10);

//: The text of the WHOLE document, for the index — never for the prompt.
//:
//: WHY A SECOND ENTRY POINT AND NOT A BIGGER DEFAULT: until 2026-11-23 the
//: extraction stopped at 64 KiB, and that ceiling was doing two jobs at once.
//: For the PROMPT it was right (a 4B model has ~4.000 positions). For the
//: MEMORY INDEX it was silently wrong: a 140-page book extracted to 28% of its
//: text, and the memory vectorised 28% of the book while the panel reported
//: "100% vectorised". MEASURED: 65.537 of 260.552 chars.
//:
//: The two callers want different things and now say so:
//:   * the prompt calls `texto_extraido_cacheado(..., orcamento)` and gets an
//:     excerpt;
//:   * the ingestion calls THIS and gets the document.
//:
//: `limite` here is a sanity ceiling (the document limit, 32 MB), not a cut.
std::string texto_extraido_integral(const std::string& caminho,
                                    const std::string& media_type,
                                    std::string* extracao,
                                    std::size_t limite = 32u << 20);

//: How much of a document's text goes INTO the prompt.
//:
//: The distinction the last default missed: `limite` above is how much text
//: the extraction is worth computing, while this is how much of it a 4B model
//: can be handed without eating the whole context window. They were the same
//: number (64 KiB) until 2026-11-23, and that cost a request 600 s of timeout
//: and a 38.422-token runaway generation.
//:
//: `padrao` is a CEILING, not the value: the budget returned is
//: `min(padrao, configured)`, and without `WINNEX_ANEXO_ORCAMENTO` it is
//: `min(padrao, 12.000)`. The callers pass the EXTRACTION ceiling there
//: (64 KiB), which is why returning `padrao` unchanged was wrong: it made the
//: function do nothing in the normal case, and the engine handed a 65 KiB
//: document to a server that holds ~4.000 positions.
//:
//: `WINNEX_ANEXO_ORCAMENTO=0` is a valid value and means "no budget": it
//: returns `padrao` whole. It exists for an A/B measurement and must not be
//: collapsed into the default.
std::size_t orcamento_texto_anexo(std::size_t padrao);

//: Os trechos de `texto` que cabem em `orcamento`, escolhidos pela pergunta.
//:
//: ── O PROBLEMA QUE ISTO RESOLVE (medido 2026-11-25) ───────────────────
//: `bench_conhecimento_v2.py`, 28.638 bytes. O orçamento era 12.000, e o
//: corte era `texto.substr(0, 12000)` — OS PRIMEIROS 12.000 BYTES. O modelo
//: leu 44% do arquivo e a análise que produziu omitiu exatamente as
//: limitações do código, que ficam no fim. Não foi falha do modelo: o
//: material não chegou, e o que chegou foi escolhido por POSIÇÃO.
//:
//: ── POR QUE NÃO É "O COMEÇO É O MAIS IMPORTANTE" ──────────────────────
//: Num código-fonte, é o contrário: as funções vêm no meio, o `main` e as
//: ressalvas no fim. Num contrato, o objeto e o prazo estão no começo e a
//: multa no fim. Não há posição privilegiada — há RELEVÂNCIA.
//:
//: ── A MATEMÁTICA É A DA ÁRVORE, NÃO UMA NOVA ──────────────────────────
//: 1. dividir por SEPARADORES (`\n\n`, `\n`, `. `, ` `) — nunca no meio de
//:    uma palavra, e nunca por regex: a divisão é de estrutura de texto, que
//:    é o que o §23 permite;
//: 2. `hrr_encode(pergunta)` e `hrr_encode(trecho)` — o mesmo HRR que o
//:    ranking padrão usa desde sempre;
//: 3. ordenar por cosseno e encher o orçamento.
//:
//: O trecho que NÃO couber na última vaga é cortado no separador mais próximo,
//: e a linha diz que cortou.
//:
//: ── O QUE ELA NÃO FAZ ─────────────────────────────────────────────────
//: Não inventa ordem que o documento não tem: os trechos escolhidos entram na
//: ORDEM DO ARQUIVO, e não na ordem da relevância. Um código lido fora de
//: ordem é pior que um código truncado — a leitura por score é para ESCOLHER,
//: não para reordenar.
std::string trechos_que_cabem(const std::string& texto,
                              const std::string& pergunta,
                              std::size_t orcamento);

//: The text of ONE page of a PDF, or empty when the page does not exist.
//:
//: WHY THIS EXISTS: `texto_extraido_cacheado` stops at the EXTRACTION ceiling
//: (64 KiB), and a 140-page book is 238 KB of text — so everything past page
//: 41 did not exist for any tool. MEASURED 2026-11-23: the visitor asked
//: "faça um resumo da pagina 82" and the model answered that the page was not
//: in the extracted text. It was right: the engine could not reach it, and no
//: amount of ranking fixes a page that was never read.
//:
//: `pagina` is 1-based. Page 0 and pages past the end return empty rather
//: than page 1 or the last page: answering with the wrong page is the failure
//: this function exists to prevent.
std::string texto_da_pagina(const std::string& caminho, int pagina,
                            std::size_t limite = 8u << 10);

//: How many pages the PDF declares, 0 when it cannot be read.
int paginas_do_pdf(const std::string& caminho);

// Receives, validates and writes. Does not call the model and decides nothing
// beyond "may this file come in".
ResultadoAnexo receber_anexo(const AnexoPedido& pedido);

//: SHA3-256 replacement: the hex SHA-256 of `bytes`.
//:
//: Exposed because two modules need the same identity for the same bytes: the
//: attachment registry (which names the stored copy after it) and the extraction
//: cache (which recognises a document it has already read). Two hashes of the
//: same content that disagreed would be a cache that misses forever.
std::string hex_sha256(const std::string& bytes);

// The attachment as a session fact, in the format the memory already reads.
// Returns a ready sentence: path, real type and size — what the agent needs in
// order to use the file without discovering it by trial.
std::string linha_de_memoria(const ResultadoAnexo& anexo,
                             const std::string& pergunta);

}  // namespace winnex
