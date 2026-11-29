// media.hpp — loading images and documents for the model to see.
//
// WHY THE TYPE IS SNIFFED AND NOT TRUSTED
// ---------------------------------------
// A file named `.png` is not a PNG: a screenshot tool writes one, a pipeline
// renames another, and a user renames a JPEG. The provider rejects a wrong
// media type with an error that does not name the file, so the failure
// surfaces as "the model cannot see the image" three layers away from the
// cause. Every load here reads the first bytes and decides from them, and the
// caller is told when the extension and the content disagree.
//
// WHY SIZE IS CHECKED BEFORE ENCODING
// -----------------------------------
// Base64 is 4/3 the input, so a 5 MB image becomes a 6.7 MB string in the
// request. The providers cap images at roughly 5 MB and PDFs at 32 MB, and
// exceeding it fails the whole request rather than the one block. Measuring
// first lets the answer be "this file is too large, resize it" instead of a
// rejected turn.
//
// WHAT THIS DOES NOT DO
// ---------------------
// It does not resize or transcode. Doing so means an image library, which is a
// dependency this build does not have. A file over the limit is refused with
// its size and the limit, which is honest; silently sending a truncated image
// would have the model answer confidently about the wrong picture.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_MEDIA_HPP
#define WINNEX_MEDIA_HPP

#include <cstddef>
#include <string>

#include "winnex/message.hpp"

namespace winnex {

// Limits, from the providers' documented caps.
constexpr std::size_t kMaxImageBytes = 5u << 20;      // 5 MB
constexpr std::size_t kMaxDocumentBytes = 32u << 20;  // 32 MB

struct MediaLoad {
    bool ok = false;
    ContentBlock block;
    //: What the loader had to change or noticed: "extension said .jpg, content
    //: is PNG". Reported to the caller and, when it matters, to the model.
    std::string note;
    std::string error;
};

// Loads a file as an image block.
//
// Accepts PNG, JPEG, GIF and WebP, which is what the providers accept. The
// decision is made from the magic bytes. A file over `kMaxImageBytes` is
// refused, not truncated.
MediaLoad load_image(const std::string& path);

// Loads a PDF as a document block. Any other file type is refused: the
// document block exists for PDFs, and sending a .docx as
// "application/pdf" produces a provider error that does not say so.
MediaLoad load_document(const std::string& path);

// Loads a TEXT file as a text block, with the content inlined.
//
// WHY THIS EXISTS
// ---------------
// `load_document` only accepts PDFs, decided by the magic bytes. Everything
// else — `.md`, `.txt`, `.csv`, `.json`, `.log`, source code — was refused, so
// a visitor attaching the most ordinary document of a conversation got an
// error before the model was ever called. Measured 2026-11-21: the answer to
// "analise o documento em anexo" was "there is no attached file", with the
// file sitting on disk next to it.
//
// Text does not need a protocol invention. An image or a PDF requires a block
// the server was taught to read; text goes as a `text` block, and the model
// reads it with no tool, no `tool_use`, and no dependence on the provider
// having function calling.
//
// THE CEILING IS kMaxDocumentBytes, and it is honest: a 40 MB CSV is not a
// question, it is cargo. A file over the ceiling is refused, not truncated —
// a truncated document produces a confident answer about text that is missing.
MediaLoad load_text_document(const std::string& path);

// Base64 encoder. Exposed because the tests check it against known vectors —
// a one-character error here corrupts every image and is invisible in the
// request.
std::string base64_encode(const std::string& bytes);

// Identifies the media type of `path` from its first bytes. Empty when the
// file is not a format the providers accept.
std::string sniff_media_type(const std::string& path);

//: The same detection over bytes, for a caller that receives the content over
//: the network and cannot (and should not) write it before knowing what it is.
std::string sniff_media_type_bytes(const std::string& bytes);

//: With no known magic bytes it may still be text (CSV, log, source code).
bool parece_texto(const std::string& bytes);

}  // namespace winnex

#endif  // WINNEX_MEDIA_HPP
