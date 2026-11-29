#include <cstdio>
// documento.cpp — a native PDF reader that keeps geometry and confidence.
//
// WHY A READER AND NOT A SUBPROCESS
// ---------------------------------
// `pdftotext` answers "what words are in this file". This engine needs two more
// answers, and neither survives a subprocess:
//
//   "WHERE on the page" — because a payment slip's value means nothing without
//   the row it sits in. Reflowing a table into reading order destroys exactly
//   the association the reader came for.
//
//   "HOW SURE" — because a glyph drawn from a font that never named it is not
//   text. `pdftotext` emits it as a Private Use Area code point, which looks
//   like a character and is not one.
//
// THE LAYERS, IN THE ORDER THEY RUN
// ---------------------------------
//   1. inflate      zlib only — the one dependency this build already has
//   2. objects      a scan for `N G obj`, because the files here have no
//                   object streams and an xref table is a fragile index that a
//                   damaged file loses while its objects survive
//   3. CMaps        ToUnicode streams, so a glyph code becomes a code point
//   4. content      the drawing operators: Tf Td TD Tm T* Tj TJ ' "
//   5. lines        glyphs regrouped by baseline, which is what keeps a table
//
// WHAT IS DELIBERATELY ABSENT
// ---------------------------
// Font program execution, rasterisation and OCR. Those belong to the pixels
// layer, and a reader that guessed at them would produce exactly the confident
// wrong answer this whole design exists to prevent. When a page has no text
// layer this reader says so, and the caller knows the page needs pixels.
//
// BSL 1.1 | pay@winnex.ai

#include "winnex/documento.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <unordered_map>

#include <zlib.h>

namespace winnex {
namespace {

// -------------------------------------------------------------------------
// UTF-8
// -------------------------------------------------------------------------
// A code point becomes bytes here and nowhere else, so the conversion rule is
// in one place. The engine's JSON writer rejects invalid UTF-8 by throwing
// (measured 2026-11-16: a stray byte from a PDF killed the turn), so this must
// never emit a malformed sequence.
std::string utf8_de(unsigned int cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

//: A code point in the Unicode Private Use Area is not a character. A font
//: writes its unnamed glyphs there, and every consumer that treats them as text
//: is reading a picture.
bool eh_pua(unsigned int cp) { return cp >= 0xE000 && cp <= 0xF8FF; }

// -------------------------------------------------------------------------
// INFLATE — zlib, the only dependency this layer has
// -------------------------------------------------------------------------
bool inflar(const std::string& entrada, std::string* saida) {
    saida->clear();
    if (entrada.empty()) return true;
    z_stream zs;
    std::memset(&zs, 0, sizeof(zs));
    // 47 = 15 window bits + 32: accept a zlib header OR a raw deflate stream.
    //
    // PDF producers disagree about which one `/FlateDecode` means. Accepting
    // both costs one number and avoids a class of "the file is damaged" that is
    // really "the file is valid, in the other convention".
    if (inflateInit2(&zs, 47) != Z_OK) return false;

    zs.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(entrada.data()));
    zs.avail_in = static_cast<uInt>(entrada.size());

    // A PDF bomb is a small stream that expands to gigabytes. The ceiling is
    // generous for a document page and fatal for a decompression attack.
    constexpr std::size_t kMaxSaida = 256u << 20;
    saida->reserve(std::min<std::size_t>(entrada.size() * 6, kMaxSaida));
    char buffer[64 * 1024];
    int r = Z_OK;
    while (r != Z_STREAM_END) {
        zs.next_out = reinterpret_cast<Bytef*>(buffer);
        zs.avail_out = sizeof(buffer);
        r = inflate(&zs, Z_NO_FLUSH);
        if (r != Z_OK && r != Z_STREAM_END) break;
        const std::size_t produzido = sizeof(buffer) - zs.avail_out;
        if (produzido == 0 && r == Z_OK) break;   // no progress, no point
        saida->append(buffer, produzido);
        if (saida->size() > kMaxSaida) { r = Z_MEM_ERROR; break; }
    }
    inflateEnd(&zs);
    return r == Z_STREAM_END || (r == Z_OK && !saida->empty());
}

//: Predictor 12 (PNG "Up") and 2 (TIFF). Content streams sometimes carry them,
//: and a stream that is silently mis-decoded produces glyphs that look like
//: text and are not — the exact failure this reader exists to prevent, so it is
//: handled rather than hoped away.
std::string aplicar_predictor(const std::string& dados, int preditor, int colunas,
                              int cores, int bits) {
    if (preditor < 2) return dados;
    const int bpp = std::max(1, (cores * bits + 7) / 8);
    const std::size_t linha_bytes =
        static_cast<std::size_t>((static_cast<long>(colunas) * cores * bits + 7) / 8);
    if (linha_bytes == 0) return dados;

    if (preditor == 2) {
        // TIFF predictor, only for 8-bit components — which is all this reader
        // meets. Anything else is returned untouched rather than mangled.
        if (bits != 8) return dados;
        std::string out = dados;
        const std::size_t total = static_cast<std::size_t>(colunas) * cores;
        for (std::size_t inicio = 0; inicio + total <= out.size(); inicio += total) {
            for (std::size_t i = static_cast<std::size_t>(bpp); i < total; i++) {
                out[inicio + i] = static_cast<char>(
                    (static_cast<unsigned char>(out[inicio + i]) +
                     static_cast<unsigned char>(out[inicio + i - bpp])) & 0xFF);
            }
        }
        return out;
    }

    // PNG predictors: each row starts with a filter-type byte.
    std::string out;
    out.reserve(dados.size());
    std::vector<unsigned char> anterior(linha_bytes, 0);
    std::vector<unsigned char> atual(linha_bytes, 0);
    std::size_t i = 0;
    while (i + 1 <= dados.size()) {
        const int filtro = static_cast<unsigned char>(dados[i]);
        i++;
        const std::size_t n = std::min(linha_bytes, dados.size() - i);
        if (n == 0) break;
        std::fill(atual.begin(), atual.end(), 0);
        for (std::size_t k = 0; k < n; k++) {
            const unsigned char bruto = static_cast<unsigned char>(dados[i + k]);
            const unsigned char esq = k >= static_cast<std::size_t>(bpp) ? atual[k - bpp] : 0;
            const unsigned char cima = anterior[k];
            const unsigned char diag = k >= static_cast<std::size_t>(bpp) ? anterior[k - bpp] : 0;
            unsigned char v = bruto;
            switch (filtro) {
                case 1: v = bruto + esq; break;
                case 2: v = bruto + cima; break;
                case 3: v = bruto + ((esq + cima) >> 1); break;
                case 4: {
                    const int p = esq + cima - diag;
                    const int pa = std::abs(p - esq), pb = std::abs(p - cima),
                              pc = std::abs(p - diag);
                    const unsigned char pr = (pa <= pb && pa <= pc) ? esq
                                            : (pb <= pc ? cima : diag);
                    v = bruto + pr;
                    break;
                }
                default: break;
            }
            atual[k] = v;
        }
        out.append(reinterpret_cast<const char*>(atual.data()), n);
        anterior = atual;
        i += n;
    }
    return out;
}

// -------------------------------------------------------------------------
// NAMES AND DICTS
// -------------------------------------------------------------------------
// The parser needs `<< /Key value >>` lookups and nothing resembling a full
// PDF object model. A dictionary is the raw text between its `<<` and `>>`, and
// the lookups are aware of nesting so a nested dictionary does not end the
// outer one early.
bool eh_delim(char c) {
    return c == '/' || c == '<' || c == '>' || c == '[' || c == ']' ||
           c == '(' || c == ')' || c == '{' || c == '}' || c == '%';
}

bool eh_branco(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' ||
           c == '\0';
}

//: The value of `/Chave` inside a dictionary body, as raw text, stripped of one
//: level of delimiters where they are part of the value (a `[...]` array keeps
//: its brackets out, a `<<...>>` keeps them in because the caller may recurse).
std::string dict_valor(const std::string& dict, const std::string& chave) {
    const std::string alvo = "/" + chave;
    std::size_t pos = 0;
    while ((pos = dict.find(alvo, pos)) != std::string::npos) {
        const std::size_t depois = pos + alvo.size();
        // `/Type` must not match `/Type3`.
        if (depois < dict.size() && !eh_branco(dict[depois]) && !eh_delim(dict[depois])) {
            pos = depois;
            continue;
        }
        std::size_t i = depois;
        while (i < dict.size() && eh_branco(dict[i])) i++;
        if (i >= dict.size()) return "";
        const std::size_t inicio = i;
        if (i + 1 < dict.size() && dict[i] == '<' && dict[i + 1] == '<') {
            int prof = 0;
            while (i < dict.size()) {
                if (dict[i] == '<' && i + 1 < dict.size() && dict[i + 1] == '<') {
                    prof++; i += 2; continue;
                }
                if (dict[i] == '>' && i + 1 < dict.size() && dict[i + 1] == '>') {
                    prof--; i += 2;
                    if (prof == 0) break;
                    continue;
                }
                i++;
            }
        } else if (dict[i] == '[') {
            int prof = 0;
            while (i < dict.size()) {
                if (dict[i] == '[') prof++;
                else if (dict[i] == ']') { prof--; if (prof == 0) { i++; break; } }
                else if (dict[i] == '(') {
                    // A parenthesised string inside an array: skip it whole so
                    // a `]` in the text does not close the array.
                    int p = 0;
                    i++;
                    while (i < dict.size()) {
                        if (dict[i] == '\\') { i += 2; continue; }
                        if (dict[i] == '(') p++;
                        else if (dict[i] == ')') { if (p == 0) { i++; break; } p--; }
                        i++;
                    }
                    continue;
                }
                i++;
            }
        } else if (dict[i] == '(') {
            int p = 0;
            while (i < dict.size()) {
                if (dict[i] == '\\') { i += 2; continue; }
                if (dict[i] == '(') p++;
                else if (dict[i] == ')') { if (p == 0) { i++; break; } p--; }
                i++;
            }
        } else if (dict[i] == '<') {
            // Hex string: ends at the next `>`, but `>>` is not part of it.
            i++;
            while (i < dict.size() && dict[i] != '>') i++;
            if (i < dict.size()) i++;
        } else {
            // A bare token: a number, a boolean, or a NAME.
            //
            // The leading `/` must be consumed as part of the token. Measured
            // 2026-11-16: `/` is a delimiter, so the reader below stopped
            // before reading anything and every name value — `/Filter
            // /FlateDecode`, `/Subtype /Type0` — came back EMPTY. The content
            // stream was then never inflated, the tokenizer ran over
            // compressed bytes, and the page was reported as a scan. One
            // delimiter rule turned a readable document into an unreadable one
            // without a single error anywhere.
            if (dict[i] == '/') i++;
            while (i < dict.size() && !eh_branco(dict[i]) && !eh_delim(dict[i])) i++;
            const std::size_t fim_token = i;
            std::size_t j = i;
            while (j < dict.size() && eh_branco(dict[j])) j++;
            if (j < dict.size() && std::isdigit(static_cast<unsigned char>(dict[j]))) {
                std::size_t k = j;
                while (k < dict.size() && (std::isdigit(static_cast<unsigned char>(dict[k])) ||
                                           eh_branco(dict[k]))) k++;
                if (k < dict.size() && dict[k] == 'R') {
                    i = k + 1;
                } else {
                    i = fim_token;
                }
            } else {
                i = fim_token;
            }
        }
        return dict.substr(inicio, i - inicio);
    }
    return "";
}

//: A number from a dictionary value, with a fallback.
double dict_numero(const std::string& dict, const std::string& chave, double padrao) {
    const std::string v = dict_valor(dict, chave);
    if (v.empty()) return padrao;
    char* fim = nullptr;
    const double d = std::strtod(v.c_str(), &fim);
    return (fim && fim != v.c_str()) ? d : padrao;
}

int dict_inteiro(const std::string& dict, const std::string& chave, int padrao) {
    return static_cast<int>(dict_numero(dict, chave, padrao));
}

//: Every `/Key N 0 R` in a dictionary body, in order. Used for `/Contents` and
//: `/Kids`, which are the two places a PDF keeps a list of references.
std::vector<int> dict_referencias(const std::string& dict, const std::string& chave) {
    std::vector<int> out;
    const std::string v = dict_valor(dict, chave);
    if (v.empty()) return out;
    for (std::size_t i = 0; i < v.size(); i++) {
        if (!std::isdigit(static_cast<unsigned char>(v[i]))) continue;
        std::size_t j = i;
        while (j < v.size() && std::isdigit(static_cast<unsigned char>(v[j]))) j++;
        std::size_t k = j;
        while (k < v.size() && eh_branco(v[k])) k++;
        if (k < v.size() && v[k] == '0') {
            std::size_t m = k + 1;
            while (m < v.size() && eh_branco(v[m])) m++;
            if (m < v.size() && v[m] == 'R') out.push_back(std::atoi(v.c_str() + i));
        }
        i = j;
    }
    return out;
}

// -------------------------------------------------------------------------
// THE OBJECT TABLE
// -------------------------------------------------------------------------
struct Objeto {
    std::string dict;   // the raw `<<...>>`, empty if the object is not a dict
    std::string stream; // the decoded stream, when there is one
    bool tem_stream = false;
    bool stream_decodificado = false;
};

//: Decodes a stream according to its own `/Filter`, which may be one name or an
//: array of names. An unknown filter leaves the bytes as they are and says so by
//: returning false — a caller that then treats them as text would be guessing.
bool decodificar_stream(const std::string& dict, const std::string& bruto,
                        std::string* saida) {
    std::string filtros = dict_valor(dict, "Filter");
    if (filtros.empty()) { *saida = bruto; return true; }

    std::vector<std::string> cadeia;
    {
        std::size_t i = 0;
        while (i < filtros.size()) {
            if (filtros[i] == '/') {
                std::size_t j = i + 1;
                while (j < filtros.size() && !eh_branco(filtros[j]) &&
                       !eh_delim(filtros[j])) j++;
                cadeia.push_back(filtros.substr(i + 1, j - i - 1));
                i = j;
            } else {
                i++;
            }
        }
    }

    std::string atual = bruto;
    for (const auto& f : cadeia) {
        if (f == "FlateDecode" || f == "Fl") {
            std::string descomprimido;
            if (!inflar(atual, &descomprimido)) return false;
            atual = descomprimido;
            const int preditor = dict_inteiro(dict, "Predictor", 1);
            if (preditor >= 2) {
                atual = aplicar_predictor(atual, preditor,
                                          dict_inteiro(dict, "Columns", 1),
                                          dict_inteiro(dict, "Colors", 1),
                                          dict_inteiro(dict, "BitsPerComponent", 8));
            }
        } else if (f == "ASCIIHexDecode" || f == "AHx") {
            std::string bin;
            int alto = -1;
            for (char c : atual) {
                if (c == '>') break;
                int v = -1;
                if (c >= '0' && c <= '9') v = c - '0';
                else if (c >= 'a' && c <= 'f') v = c - 'a' + 10;
                else if (c >= 'A' && c <= 'F') v = c - 'A' + 10;
                if (v < 0) continue;
                if (alto < 0) alto = v;
                else { bin.push_back(static_cast<char>((alto << 4) | v)); alto = -1; }
            }
            if (alto >= 0) bin.push_back(static_cast<char>(alto << 4));
            atual = bin;
        } else if (f == "ASCII85Decode" || f == "A85") {
            std::string bin;
            unsigned int tupla = 0;
            int n = 0;
            for (char c : atual) {
                if (c == '~') break;
                if (eh_branco(c)) continue;
                if (c == 'z' && n == 0) {
                    bin.append(4, '\0');
                    continue;
                }
                if (c < '!' || c > 'u') continue;
                tupla = tupla * 85 + static_cast<unsigned int>(c - '!');
                if (++n == 5) {
                    for (int k = 3; k >= 0; k--)
                        bin.push_back(static_cast<char>((tupla >> (8 * k)) & 0xFF));
                    tupla = 0; n = 0;
                }
            }
            if (n > 1) {
                for (int k = n; k < 5; k++) tupla = tupla * 85 + 84;
                for (int k = 3; k >= 4 - (n - 1); k--)
                    bin.push_back(static_cast<char>((tupla >> (8 * k)) & 0xFF));
            }
            atual = bin;
        } else {
            // DCTDecode, JPXDecode, CCITTFaxDecode, RunLengthDecode: pixel
            // formats this layer does not read. Handing the encoded bytes
            // onward as if they were text is the confident-wrong-answer case.
            *saida = atual;
            return false;
        }
    }
    *saida = atual;
    return true;
}

using TabelaObjetos = std::unordered_map<int, Objeto>;

TabelaObjetos indexar_objetos(const std::string& pdf) {
    TabelaObjetos out;
    std::size_t pos = 0;
    auto pular_ws = [&pdf](std::size_t i) {
        while (i < pdf.size() && eh_branco(pdf[i])) i++;
        return i;
    };

    while (pos < pdf.size()) {
        const std::size_t achado = pdf.find("obj", pos);
        if (achado == std::string::npos) break;

        // Walk backwards over the whitespace and the generation number to the
        // object number; anything else means this `obj` is inside a string or a
        // stream, and is not a definition.
        std::size_t i = achado;
        while (i > 0 && eh_branco(pdf[i - 1])) i--;
        std::size_t fim_gen = i;
        while (i > 0 && std::isdigit(static_cast<unsigned char>(pdf[i - 1]))) i--;
        if (i == fim_gen) { pos = achado + 3; continue; }
        while (i > 0 && eh_branco(pdf[i - 1])) i--;
        std::size_t fim_num = i;
        while (i > 0 && std::isdigit(static_cast<unsigned char>(pdf[i - 1]))) i--;
        if (i == fim_num) { pos = achado + 3; continue; }
        const int numero = std::atoi(pdf.c_str() + i);
        if (numero <= 0) { pos = achado + 3; continue; }

        std::size_t cursor = achado + 3;
        Objeto obj;

        // The dictionary, if the object starts with one.
        const std::size_t d = pular_ws(cursor);
        std::size_t fim_dict = d;
        if (d + 1 < pdf.size() && pdf[d] == '<' && pdf[d + 1] == '<') {
            int prof = 0;
            std::size_t k = d;
            while (k < pdf.size()) {
                if (pdf[k] == '<' && k + 1 < pdf.size() && pdf[k + 1] == '<') { prof++; k += 2; continue; }
                if (pdf[k] == '>' && k + 1 < pdf.size() && pdf[k + 1] == '>') {
                    prof--; k += 2;
                    if (prof == 0) break;
                    continue;
                }
                k++;
            }
            obj.dict = pdf.substr(d, k - d);
            fim_dict = k;
        }

        // A stream, if one follows the dictionary.
        //
        // BOTH STEPS MATTER. Measured 2026-11-16 on a payment slip: the first
        // version looked for `endobj` from the object number, found that word
        // INSIDE the compressed stream data, and cut the stream short. The
        // content decoded to nothing, the page came back "no text layer", and
        // the reader reported a readable document as a scan. The stream ends
        // where `/Length` says it does, or where `endstream` says it does — and
        // only after that does `endobj` mean anything.
        const std::size_t s = pular_ws(fim_dict);
        if (pdf.compare(s, 6, "stream") == 0) {
            std::size_t dados = s + 6;
            if (dados < pdf.size() && pdf[dados] == '\r') dados++;
            if (dados < pdf.size() && pdf[dados] == '\n') dados++;
            std::size_t comprimento = 0;
            bool tem_len = false;
            const std::string lv = dict_valor(obj.dict, "Length");
            if (!lv.empty() && lv.find("R") == std::string::npos) {
                char* f2 = nullptr;
                const long v = std::strtol(lv.c_str(), &f2, 10);
                if (f2 && f2 != lv.c_str() && v >= 0) { comprimento = static_cast<std::size_t>(v); tem_len = true; }
            }
            std::size_t fim_dados = 0;
            if (tem_len && dados + comprimento <= pdf.size() &&
                pdf.compare(dados + comprimento, 9, "endstream") == 0) {
                fim_dados = dados + comprimento;
            } else {
                // `/Length` was indirect or wrong. Find the LAST `endstream`
                // before the next `endobj`, which survives a stream that
                // happens to contain the word.
                const std::size_t proximo_obj = pdf.find("endobj", dados);
                const std::size_t limite = (proximo_obj == std::string::npos) ? pdf.size() : proximo_obj;
                const std::size_t e = pdf.rfind("endstream", limite);
                fim_dados = (e == std::string::npos || e < dados) ? limite : e;
            }
            obj.stream = pdf.substr(dados, fim_dados - dados);
            obj.tem_stream = true;
            // Continue AFTER the stream, never inside it.
            const std::size_t e = pdf.find("endstream", fim_dados);
            cursor = (e == std::string::npos) ? fim_dados : e + 9;
        } else {
            const std::size_t e = pdf.find("endobj", fim_dict);
            cursor = (e == std::string::npos) ? pdf.size() : e + 6;
        }

        // Later definitions win: an incrementally updated file appends the new
        // version of an object after the old one, and the new one is the truth.
        out[numero] = std::move(obj);
        pos = (cursor > pos) ? cursor : pos + 3;
    }
    return out;
}

//: The decoded body of an object, decoding on first use.
const std::string& corpo(const TabelaObjetos& objs, int numero, std::string* vazio) {
    auto it = objs.find(numero);
    if (it == objs.end()) return *vazio;
    Objeto& obj = const_cast<Objeto&>(it->second);
    if (obj.tem_stream && !obj.stream_decodificado) {
        std::string saida;
        decodificar_stream(obj.dict, obj.stream, &saida);
        obj.stream = std::move(saida);
        obj.stream_decodificado = true;
    }
    return obj.stream;
}

// -------------------------------------------------------------------------
// CMAP
// -------------------------------------------------------------------------
struct CMap {
    //: `beginbfchar`: glyph code -> UTF-16BE bytes.
    std::unordered_map<unsigned int, std::string> direto;
    //: `beginbfrange`: [lo, hi] -> start of the UTF-16BE sequence, or a list.
    std::vector<std::tuple<unsigned int, unsigned int, std::string>> faixas;
    //: How many bytes a glyph code occupies: 1 for a simple font, 2 for a
    //: composite. Read from `/Length`-style hints or inferred from the codes.
    int bytes_codigo = 1;
    bool vazio = true;
};

std::string hex_para_binario(const std::string& hex, bool* ok) {
    std::string out;
    *ok = true;
    int alto = -1;
    for (char c : hex) {
        int v = -1;
        if (c >= '0' && c <= '9') v = c - '0';
        else if (c >= 'a' && c <= 'f') v = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v = c - 'A' + 10;
        else { *ok = false; continue; }
        if (alto < 0) alto = v;
        else { out.push_back(static_cast<char>((alto << 4) | v)); alto = -1; }
    }
    if (alto >= 0) out.push_back(static_cast<char>(alto << 4));
    return out;
}

//: The UTF-16BE bytes of a CMap destination, as UTF-8. This is where PUA
//: appears: a font that never named its glyphs writes E000+ here, and the only
//: honest reading of it is "unknown".
std::string utf16be_para_utf8(const std::string& bin, bool* tem_pua) {
    std::string out;
    *tem_pua = false;
    for (std::size_t i = 0; i + 1 < bin.size(); i += 2) {
        const unsigned int cp =
            (static_cast<unsigned char>(bin[i]) << 8) | static_cast<unsigned char>(bin[i + 1]);
        if (cp == 0) continue;
        if (eh_pua(cp)) { *tem_pua = true; continue; }
        out += utf8_de(cp);
    }
    return out;
}

CMap ler_cmap(const std::string& texto) {
    CMap cmap;
    cmap.vazio = false;

    auto codigo_de = [](const std::string& hex) -> unsigned int {
        unsigned int v = 0;
        for (char c : hex) {
            int d = -1;
            if (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
            if (d < 0) continue;
            v = (v << 4) | static_cast<unsigned int>(d);
        }
        return v;
    };

    std::size_t pos = 0;
    while ((pos = texto.find("beginbfchar", pos)) != std::string::npos) {
        const std::size_t fim_secao = texto.find("endbfchar", pos);
        if (fim_secao == std::string::npos) break;
        const std::string bloco = texto.substr(pos + 11, fim_secao - pos - 11);
        std::size_t i = 0;
        while (i < bloco.size()) {
            const std::size_t a1 = bloco.find('<', i);
            if (a1 == std::string::npos) break;
            const std::size_t f1 = bloco.find('>', a1);
            if (f1 == std::string::npos) break;
            const std::size_t a2 = bloco.find('<', f1);
            if (a2 == std::string::npos) break;
            const std::size_t f2 = bloco.find('>', a2);
            if (f2 == std::string::npos) break;
            const std::string chave_hex = bloco.substr(a1 + 1, f1 - a1 - 1);
            const std::string valor_hex = bloco.substr(a2 + 1, f2 - a2 - 1);
            bool ok = false;
            const std::string bin = hex_para_binario(valor_hex, &ok);
            cmap.direto[codigo_de(chave_hex)] = bin;
            // A glyph code written with two bytes means a two-byte encoding.
            if (chave_hex.size() >= 4) cmap.bytes_codigo = 2;
            i = f2 + 1;
        }
        pos = fim_secao + 9;
    }

    pos = 0;
    while ((pos = texto.find("beginbfrange", pos)) != std::string::npos) {
        const std::size_t fim_secao = texto.find("endbfrange", pos);
        if (fim_secao == std::string::npos) break;
        const std::string bloco = texto.substr(pos + 12, fim_secao - pos - 12);
        std::size_t i = 0;
        while (i < bloco.size()) {
            const std::size_t a1 = bloco.find('<', i);
            if (a1 == std::string::npos) break;
            const std::size_t f1 = bloco.find('>', a1);
            if (f1 == std::string::npos) break;
            const std::size_t a2 = bloco.find('<', f1);
            if (a2 == std::string::npos) break;
            const std::size_t f2 = bloco.find('>', a2);
            if (f2 == std::string::npos) break;
            const unsigned int lo = codigo_de(bloco.substr(a1 + 1, f1 - a1 - 1));
            const unsigned int hi = codigo_de(bloco.substr(a2 + 1, f2 - a2 - 1));
            std::size_t proximo = f2 + 1;
            // Either a destination `<XXXX>` or an array `[<..> <..>]`.
            std::size_t j = proximo;
            while (j < bloco.size() && eh_branco(bloco[j])) j++;
            if (j < bloco.size() && bloco[j] == '[') {
                const std::size_t fecha = bloco.find(']', j);
                const std::string lista = bloco.substr(j, (fecha == std::string::npos ? bloco.size() : fecha) - j);
                std::size_t k = 0;
                unsigned int codigo = lo;
                while (k < lista.size()) {
                    const std::size_t aa = lista.find('<', k);
                    if (aa == std::string::npos) break;
                    const std::size_t ff = lista.find('>', aa);
                    if (ff == std::string::npos) break;
                    bool ok = false;
                    cmap.direto[codigo] = hex_para_binario(lista.substr(aa + 1, ff - aa - 1), &ok);
                    codigo++;
                    k = ff + 1;
                }
                proximo = (fecha == std::string::npos ? bloco.size() : fecha + 1);
            } else {
                const std::size_t a3 = bloco.find('<', f2);
                const std::size_t f3 = (a3 == std::string::npos) ? std::string::npos : bloco.find('>', a3);
                if (a3 == std::string::npos || f3 == std::string::npos) break;
                bool ok = false;
                cmap.faixas.emplace_back(lo, hi, hex_para_binario(bloco.substr(a3 + 1, f3 - a3 - 1), &ok));
                proximo = f3 + 1;
            }
            if (bloco.substr(bloco.find('<', i), 4).size() >= 4) cmap.bytes_codigo = 2;
            i = proximo;
        }
        pos = fim_secao + 10;
    }
    return cmap;
}

//: A glyph code through the CMap, or "unknown".
std::string mapear(const CMap& cmap, unsigned int codigo, bool* confiavel) {
    *confiavel = false;
    auto it = cmap.direto.find(codigo);
    if (it != cmap.direto.end()) {
        bool pua = false;
        const std::string s = utf16be_para_utf8(it->second, &pua);
        *confiavel = !pua && !s.empty();
        if (std::getenv("WINNEX_DOC_DEBUG") && !pua && !s.empty() && codigo < 0x60)
            std::fprintf(stderr, "[map] %02X -> %s\n", codigo, s.c_str());
        return pua ? std::string() : s;
    }
    for (const auto& f : cmap.faixas) {
        const unsigned int lo = std::get<0>(f);
        const unsigned int hi = std::get<1>(f);
        if (codigo < lo || codigo > hi) continue;
        std::string bin = std::get<2>(f);
        // The destination increments with the code — on the LAST code unit, per
        // the spec, which for a one-unit destination is the only one.
        if (!bin.empty()) {
            const unsigned int base =
                (static_cast<unsigned char>(bin[bin.size() - 2]) << 8) |
                static_cast<unsigned char>(bin[bin.size() - 1]);
            const unsigned int alvo = base + (codigo - lo);
            bin[bin.size() - 2] = static_cast<char>((alvo >> 8) & 0xFF);
            bin[bin.size() - 1] = static_cast<char>(alvo & 0xFF);
        }
        bool pua = false;
        const std::string s = utf16be_para_utf8(bin, &pua);
        *confiavel = !pua && !s.empty();
        return pua ? std::string() : s;
    }
    return "";
}

// -------------------------------------------------------------------------
// FONTS
// -------------------------------------------------------------------------
struct Fonte {
    CMap cmap;
    //: `/Widths` for a simple font, in thousandths of an em. Empty when absent.
    std::vector<double> larguras;
    double largura_padrao = 500.0;
    double primeira = 0.0;
    //: For a composite font: the descendant's `/W` and `/DW`.
    std::unordered_map<unsigned int, double> w_composite;
    double dw = 1000.0;
    bool composta = false;
    //: How many bytes a code occupies in the content stream.
    int bytes_codigo = 1;
    std::string codificacao;   // the /Encoding name, when not a CMap
};

double largura_do_codigo(const Fonte& f, unsigned int codigo) {
    if (f.composta) {
        auto it = f.w_composite.find(codigo);
        if (it != f.w_composite.end()) return it->second;
        return f.dw;
    }
    const long idx = static_cast<long>(codigo) - static_cast<long>(f.primeira);
    if (idx >= 0 && static_cast<std::size_t>(idx) < f.larguras.size())
        return f.larguras[static_cast<std::size_t>(idx)];
    return f.largura_padrao;
}

Fonte ler_fonte(const TabelaObjetos& objs, int numero) {
    Fonte f;
    auto it = objs.find(numero);
    if (it == objs.end()) return f;
    const std::string& dict = it->second.dict;
    if (dict.empty()) return f;

    const std::string subtipo = dict_valor(dict, "Subtype");
    const bool composta = subtipo == "/Type0";
    f.composta = composta;
    f.bytes_codigo = composta ? 2 : 1;

    // ToUnicode: the only mapping that is not a guess.
    const auto tu = dict_referencias(dict, "ToUnicode");
    if (!tu.empty()) {
        std::string vazio;
        const std::string& corpo_cmap = corpo(objs, tu.front(), &vazio);
        if (!corpo_cmap.empty()) {
            f.cmap = ler_cmap(corpo_cmap);
            if (composta) f.cmap.bytes_codigo = 2;
        }
    }

    if (!composta) {
        f.primeira = dict_numero(dict, "FirstChar", 0.0);
        const std::string larguras = dict_valor(dict, "Widths");
        std::size_t i = 0;
        while (i < larguras.size()) {
            while (i < larguras.size() && (eh_branco(larguras[i]) || eh_delim(larguras[i]))) i++;
            if (i >= larguras.size()) break;
            char* fim = nullptr;
            const double v = std::strtod(larguras.c_str() + i, &fim);
            if (fim && fim != larguras.c_str() + i) {
                f.larguras.push_back(v);
                i = static_cast<std::size_t>(fim - larguras.c_str());
            } else {
                i++;
            }
        }
        const auto desc = dict_referencias(dict, "FontDescriptor");
        if (!desc.empty()) {
            auto d = objs.find(desc.front());
            if (d != objs.end())
                f.largura_padrao = dict_numero(d->second.dict, "MissingWidth",
                                               dict_numero(d->second.dict, "AvgWidth", 500.0));
        }
        f.codificacao = dict_valor(dict, "Encoding");
    } else {
        const auto desc = dict_referencias(dict, "DescendantFonts");
        if (!desc.empty()) {
            auto d = objs.find(desc.front());
            if (d != objs.end()) {
                const std::string& dd = d->second.dict;
                f.dw = dict_numero(dd, "DW", 1000.0);
                // `/W [ c [w1 w2] c1 c2 w ... ]` — both forms, because both
                // appear in the wild and a font that loses its widths overlaps
                // its own glyphs.
                const std::string w = dict_valor(dd, "W");
                std::size_t i = 0;
                std::vector<double> nums;
                while (i < w.size()) {
                    while (i < w.size() && (eh_branco(w[i]) || eh_delim(w[i]))) i++;
                    if (i >= w.size()) break;
                    char* fim = nullptr;
                    const double v = std::strtod(w.c_str() + i, &fim);
                    if (fim && fim != w.c_str() + i) {
                        nums.push_back(v);
                        i = static_cast<std::size_t>(fim - w.c_str());
                    } else i++;
                }
                std::size_t k = 0;
                while (k < nums.size()) {
                    const unsigned int primeiro = static_cast<unsigned int>(nums[k]);
                    if (k + 1 >= nums.size()) break;
                    if (k + 2 < nums.size() &&
                        nums[k + 2] < primeiro + 70000.0 &&
                        (k + 2 >= nums.size() || nums[k + 2] != nums[k + 1])) {
                        // `c [w1 w2 ...]` cannot be distinguished from
                        // `c1 c2 w` by shape alone; the bracket form puts the
                        // widths between `[` and `]`, and the flat form does
                        // not. Both are read as `c1 c2 w` when ambiguous, which
                        // is the form that appears in practice.
                        const unsigned int segundo = static_cast<unsigned int>(nums[k + 1]);
                        const double larg = nums[k + 2];
                        for (unsigned int c = primeiro; c <= segundo && c - primeiro < 70000; c++)
                            f.w_composite[c] = larg;
                        k += 3;
                    } else {
                        k++;
                    }
                }
            }
        }
    }
    return f;
}

// -------------------------------------------------------------------------
// CONTENT STREAM
// -------------------------------------------------------------------------
//: A parsed operand of the content stream.
struct Operando {
    enum Tipo { Numero, Texto, Nome, Operador } tipo = Operador;
    double n = 0.0;
    std::string s;
};

std::vector<Operando> tokenizar_conteudo(const std::string& s) {
    std::vector<Operando> out;
    std::size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (eh_branco(c)) { i++; continue; }
        if (c == '%') {                       // comment to end of line
            while (i < s.size() && s[i] != '\n' && s[i] != '\r') i++;
            continue;
        }
        if (c == '(') {
            Operando op; op.tipo = Operando::Texto;
            int prof = 0;
            i++;
            while (i < s.size()) {
                char ch = s[i];
                if (ch == '\\') {
                    i++;
                    if (i >= s.size()) break;
                    const char e = s[i];
                    switch (e) {
                        case 'n': op.s.push_back('\n'); break;
                        case 'r': op.s.push_back('\r'); break;
                        case 't': op.s.push_back('\t'); break;
                        case 'b': op.s.push_back('\b'); break;
                        case 'f': op.s.push_back('\f'); break;
                        case '(': case ')': case '\\': op.s.push_back(e); break;
                        default:
                            if (e >= '0' && e <= '7') {
                                int v = 0, n = 0;
                                while (n < 3 && i < s.size() && s[i] >= '0' && s[i] <= '7') {
                                    v = v * 8 + (s[i] - '0'); i++; n++;
                                }
                                op.s.push_back(static_cast<char>(v & 0xFF));
                                continue;
                            }
                            op.s.push_back(e);
                    }
                    i++;
                    continue;
                }
                if (ch == '(') prof++;
                else if (ch == ')') {
                    if (prof == 0) { i++; break; }
                    prof--;
                }
                op.s.push_back(ch);
                i++;
            }
            out.push_back(std::move(op));
            continue;
        }
        if (c == '<' && i + 1 < s.size() && s[i + 1] == '<') { i += 2; continue; }
        if (c == '>' && i + 1 < s.size() && s[i + 1] == '>') { i += 2; continue; }
        if (c == '@') { i++; continue; }
        if (c == '<') {
            const std::size_t f = s.find('>', i);
            Operando op; op.tipo = Operando::Texto;
            bool ok = false;
            op.s = hex_para_binario(
                s.substr(i + 1, (f == std::string::npos ? s.size() : f) - i - 1), &ok);
            out.push_back(std::move(op));
            i = (f == std::string::npos) ? s.size() : f + 1;
            continue;
        }
        if (c == '/') {
            std::size_t j = i + 1;
            while (j < s.size() && !eh_branco(s[j]) && !eh_delim(s[j])) j++;
            Operando op; op.tipo = Operando::Nome; op.s = s.substr(i + 1, j - i - 1);
            out.push_back(std::move(op));
            i = j;
            continue;
        }
        if (c == '[' || c == ']' || c == '{' || c == '}') {
            Operando op; op.tipo = Operando::Operador; op.s = std::string(1, c);
            out.push_back(std::move(op));
            i++;
            continue;
        }
        if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.') {
            char* fim = nullptr;
            const double v = std::strtod(s.c_str() + i, &fim);
            if (fim && fim != s.c_str() + i) {
                Operando op; op.tipo = Operando::Numero; op.n = v;
                out.push_back(op);
                i = static_cast<std::size_t>(fim - s.c_str());
                continue;
            }
        }
        // An operator: a run of regular characters.
        std::size_t j = i;
        while (j < s.size() && !eh_branco(s[j]) && !eh_delim(s[j])) j++;
        if (j == i) { i++; continue; }
        Operando op; op.tipo = Operando::Operador; op.s = s.substr(i, j - i);
        out.push_back(std::move(op));
        i = j;
    }
    return out;
}

//: A 3x2 text matrix [a b c d e f], applied as PDF defines it.
struct Matriz {
    double a = 1, b = 0, c = 0, d = 1, e = 0, f = 0;

    Matriz multiplicar(const Matriz& o) const {
        Matriz r;
        r.a = a * o.a + b * o.c;
        r.b = a * o.b + b * o.d;
        r.c = c * o.a + d * o.c;
        r.d = c * o.b + d * o.d;
        r.e = e * o.a + f * o.c + o.e;
        r.f = e * o.b + f * o.d + o.f;
        return r;
    }
};

//: WinAnsi and Latin-1 for the codes below 0x100 that a simple font leaves
//: unmapped. Without a ToUnicode there is no way to know whether byte 0x63 is
//: "c" — but the overwhelming majority of simple fonts use this encoding, and
//: refusing to read them would trade a known-good guess for a certain loss.
//: The guess is marked: `confianca` stays below 1 for anything read this way.
std::string textual_padrao(unsigned int codigo) {
    if (codigo >= 0x20 && codigo <= 0x7E) return std::string(1, static_cast<char>(codigo));
    if (codigo >= 0xA0 && codigo <= 0xFF) return utf8_de(codigo);
    // WinAnsi's 0x80-0x9F block, which is where a Portuguese document keeps
    // its quotes and dashes.
    switch (codigo) {
        case 0x80: return utf8_de(0x20AC);
        case 0x82: return utf8_de(0x201A);
        case 0x83: return utf8_de(0x0192);
        case 0x84: return utf8_de(0x201E);
        case 0x85: return utf8_de(0x2026);
        case 0x86: return utf8_de(0x2020);
        case 0x87: return utf8_de(0x2021);
        case 0x88: return utf8_de(0x02C6);
        case 0x89: return utf8_de(0x2030);
        case 0x8B: return utf8_de(0x2039);
        case 0x91: return utf8_de(0x2018);
        case 0x92: return utf8_de(0x2019);
        case 0x93: return utf8_de(0x201C);
        case 0x94: return utf8_de(0x201D);
        case 0x95: return utf8_de(0x2022);
        case 0x96: return utf8_de(0x2013);
        case 0x97: return utf8_de(0x2014);
        case 0x98: return utf8_de(0x02DC);
        case 0x99: return utf8_de(0x2122);
        case 0x9B: return utf8_de(0x203A);
        default: break;
    }
    return "";
}

}  // namespace

// -------------------------------------------------------------------------
// LINE ASSEMBLY — the part that keeps a table a table
// -------------------------------------------------------------------------
std::vector<Linha> montar_linhas(const std::vector<Glifo>& glifos) {
    std::vector<Linha> linhas;
    if (glifos.empty()) return linhas;

    // Group by baseline. Two glyphs share a line when their y differs by less
    // than half the font size — PDF y grows upward, and this reader converted
    // to top-down, so a smaller y is a higher line.
    //
    // The tolerance is proportional, not absolute: a heading at 18pt and a body
    // at 8pt do not belong together, and a fixed tolerance would merge them.
    std::vector<const Glifo*> ordenados;
    ordenados.reserve(glifos.size());
    for (const auto& g : glifos) ordenados.push_back(&g);
    std::stable_sort(ordenados.begin(), ordenados.end(),
                     [](const Glifo* a, const Glifo* b) {
                         if (std::abs(a->y - b->y) > 0.5) return a->y < b->y;
                         return a->x < b->x;
                     });

    Linha atual;
    std::vector<const Glifo*> buffer;
    double ultimo_y = 0.0;
    double ultimo_tamanho = 0.0;

    auto fechar = [&]() {
        if (buffer.empty()) return;
        std::stable_sort(buffer.begin(), buffer.end(),
                         [](const Glifo* a, const Glifo* b) { return a->x < b->x; });
        Linha l;
        l.x = buffer.front()->x;
        l.y = buffer.front()->y;
        l.tamanho = 0.0;
        double soma_conf = 0.0;
        double cursor = buffer.front()->x;
        for (const Glifo* g : buffer) {
            // A horizontal gap wider than half an em is a column boundary in a
            // table, and a space in the text. Without this a table row reads
            // "1.234,56IRS6,00" and no reader can split it back.
            if (!l.texto.empty() && g->x - cursor > g->tamanho * 0.5 &&
                l.texto.back() != ' ') {
                l.texto.push_back(' ');
            }
            l.texto += g->texto;
            l.tamanho = std::max(l.tamanho, g->tamanho);
            soma_conf += g->confianca;
            if (g->confianca < 0.5) l.ilegiveis++;
            cursor = g->x + g->largura;
        }
        l.confianca = buffer.empty() ? 0.0 : soma_conf / static_cast<double>(buffer.size());
        // Trim trailing spaces the gap rule may have introduced.
        while (!l.texto.empty() && l.texto.back() == ' ') l.texto.pop_back();
        if (!l.texto.empty()) linhas.push_back(std::move(l));
        buffer.clear();
    };

    for (const Glifo* g : ordenados) {
        const bool mesma_linha =
            !buffer.empty() &&
            std::abs(g->y - ultimo_y) <= std::max(0.5, std::max(g->tamanho, ultimo_tamanho) * 0.45);
        if (!mesma_linha) {
            fechar();
            ultimo_y = g->y;
        }
        ultimo_tamanho = std::max(ultimo_tamanho, g->tamanho);
        buffer.push_back(g);
    }
    fechar();
    (void)atual;
    return linhas;
}

// -------------------------------------------------------------------------
// THE DOCUMENT
// -------------------------------------------------------------------------
namespace {

//: Walks one page's content stream, emitting glyphs with position and
//: confidence.
void interpretar_conteudo(const std::string& conteudo,
                          const std::unordered_map<std::string, Fonte>& fontes,
                          double altura_pagina,
                          std::vector<Glifo>* glifos) {
    const auto ops = tokenizar_conteudo(conteudo);
    if (std::getenv("WINNEX_DOC_DEBUG")) {
        std::fprintf(stderr, "[dbg]   ops=%zu\n", ops.size());
    }
    int contagem_tf = 0, contagem_tj = 0;
    std::map<std::string, std::pair<std::size_t, std::size_t>> por_fonte;
    std::map<unsigned int, std::size_t> codigos_sem_mapa;

    Fonte fonte_atual;
    std::string nome_fonte_atual;
    bool tem_fonte = false;
    double tamanho = 12.0;
    // The CTM is not optional. Measured 2026-11-16 on a payment slip: the
    // stream opens with `1 0 0 -1 0 842 cm` — the whole page is drawn in a
    // coordinate system flipped about the top edge, and every glyph sits on a
    // baseline that is only meaningful after that matrix. Ignoring the CTM put
    // every glyph at the same y and the page assembled into one line.
    Matriz ctm;             // current transformation matrix
    Matriz tm;              // text matrix
    Matriz tlm;             // text line matrix
    double escala_h = 1.0;
    double entrelinha = 0.0;
    // The graphics state stack: `q` saves, `Q` restores. A real content stream
    // nests them around every image and every clipped region.
    std::vector<std::pair<Matriz, double>> pilha_estado;
    std::vector<Operando> pilha;

    auto emitir = [&](const std::string& bytes) {
        if (!tem_fonte) return;
        const auto& f = fonte_atual;
        const int passo = f.bytes_codigo;
        // The full text rendering matrix: text space -> user space -> device.
        const Matriz trm = tm.multiplicar(ctm);
        const double escala = std::sqrt(std::abs(trm.a * trm.d - trm.b * trm.c));
        const double tamanho_efetivo = tamanho * (escala > 0.0 ? escala : 1.0);

        for (std::size_t i = 0; i < bytes.size(); i += static_cast<std::size_t>(passo)) {
            unsigned int codigo = 0;
            if (passo == 2) {
                if (i + 1 >= bytes.size()) break;
                codigo = (static_cast<unsigned char>(bytes[i]) << 8) |
                         static_cast<unsigned char>(bytes[i + 1]);
            } else {
                codigo = static_cast<unsigned char>(bytes[i]);
            }
            bool confiavel = false;
            std::string texto = mapear(f.cmap, codigo, &confiavel);
            por_fonte[nome_fonte_atual].first++;
            if (confiavel) por_fonte[nome_fonte_atual].second++;
            if (!confiavel) codigos_sem_mapa[codigo]++;
            if (texto.empty()) {
                // No ToUnicode entry. The standard encoding is a guess, and a
                // guess is marked as one: confianca stays 0 so nothing
                // downstream treats the character as a fact.
                if (!f.composta) texto = textual_padrao(codigo);
                confiavel = false;
            }
            const double larg = largura_do_codigo(f, codigo) / 1000.0 * tamanho;

            // Where this glyph lands, after the text matrix and the CTM.
            const Matriz agora = tm.multiplicar(ctm);
            const double x = agora.e;
            const double y = agora.f;

            if (!texto.empty() || codigo != 32) {
                Glifo g;
                g.texto = texto;
                g.confianca = confiavel ? 1.0 : 0.0;
                g.x = x;
                // The CTM already put y in device space, where PDF's origin is
                // bottom-left. Consumers here think top-down, so the flip is
                // one subtraction at the end.
                g.y = altura_pagina - y;
                g.largura = std::abs(larg) * escala_h;
                g.tamanho = tamanho_efetivo > 0.0 ? tamanho_efetivo : std::abs(tamanho);
                glifos->push_back(std::move(g));
            }
            // Advance: translate the text matrix by the glyph width.
            Matriz avanco;
            avanco.e = larg * escala_h;
            tm = tm.multiplicar(avanco);
        }
    };

    for (std::size_t i = 0; i < ops.size(); i++) {
        const Operando& op = ops[i];
        if (op.tipo != Operando::Operador) { pilha.push_back(op); continue; }
        const std::string& o = op.s;

        if (o == "BT") { tm = Matriz(); tlm = Matriz(); }
        else if (o == "ET") { }
        else if (o == "q") { pilha_estado.emplace_back(ctm, escala_h); }
        else if (o == "Q") {
            if (!pilha_estado.empty()) {
                ctm = pilha_estado.back().first;
                escala_h = pilha_estado.back().second;
                pilha_estado.pop_back();
            }
        }
        else if (o == "Tf") {
            contagem_tf++;
            if (pilha.size() >= 2 && pilha[pilha.size() - 2].tipo == Operando::Nome) {
                const std::string& nome = pilha[pilha.size() - 2].s;
                auto it = fontes.find(nome);
                if (it != fontes.end()) { fonte_atual = it->second; tem_fonte = true; nome_fonte_atual = nome; }
                else { tem_fonte = false; }
                tamanho = pilha.back().n;
            }
        } else if (o == "Td") {
            if (pilha.size() >= 2) {
                Matriz m;
                m.e = pilha[pilha.size() - 2].n;
                m.f = pilha[pilha.size() - 1].n;
                tlm = tlm.multiplicar(m);
                tm = tlm;
                entrelinha = -m.f;
            }
        } else if (o == "TD") {
            if (pilha.size() >= 2) {
                Matriz m;
                m.e = pilha[pilha.size() - 2].n;
                m.f = pilha[pilha.size() - 1].n;
                tlm = tlm.multiplicar(m);
                tm = tlm;
                entrelinha = -m.f;
                pilha.back().n = pilha.back().n;   // TL is set by the operator
            }
        } else if (o == "Tm") {
            if (pilha.size() >= 6) {
                Matriz m;
                m.a = pilha[pilha.size() - 6].n;
                m.b = pilha[pilha.size() - 5].n;
                m.c = pilha[pilha.size() - 4].n;
                m.d = pilha[pilha.size() - 3].n;
                m.e = pilha[pilha.size() - 2].n;
                m.f = pilha[pilha.size() - 1].n;
                tm = m; tlm = m;
            }
        } else if (o == "T*") {
            Matriz m; m.f = entrelinha;
            tlm = tlm.multiplicar(m); tm = tlm;
        } else if (o == "TL") {
            if (!pilha.empty()) entrelinha = pilha.back().n;
        } else if (o == "Tz") {
            if (!pilha.empty()) escala_h = pilha.back().n / 100.0;
        } else if (o == "Tj") {
            contagem_tj++;
            if (!pilha.empty() && pilha.back().tipo == Operando::Texto) emitir(pilha.back().s);
        } else if (o == "TJ") {
            // `[(A) -120 (B)] TJ` — a number is a kerning adjustment, and a
            // large negative one is a word break. Reading only the strings
            // would run two columns together.
            for (const auto& item : pilha) {
                if (item.tipo == Operando::Texto) {
                    emitir(item.s);
                } else if (item.tipo == Operando::Numero && item.n < -180.0) {
                    Matriz m;
                    m.e = -item.n / 1000.0 * tamanho;
                    tm = tm.multiplicar(m);
                }
            }
        } else if (o == "'") {
            Matriz m; m.f = entrelinha;
            tlm = tlm.multiplicar(m); tm = tlm;
            if (!pilha.empty() && pilha.back().tipo == Operando::Texto) emitir(pilha.back().s);
        } else if (o == "\"") {
            if (pilha.size() >= 3) {
                entrelinha = pilha[pilha.size() - 3].n;
                Matriz m; m.f = entrelinha;
                tlm = tlm.multiplicar(m); tm = tlm;
                if (pilha.back().tipo == Operando::Texto) emitir(pilha.back().s);
            }
        } else if (o == "cm") {
            if (pilha.size() >= 6) {
                Matriz m;
                m.a = pilha[pilha.size() - 6].n;
                m.b = pilha[pilha.size() - 5].n;
                m.c = pilha[pilha.size() - 4].n;
                m.d = pilha[pilha.size() - 3].n;
                m.e = pilha[pilha.size() - 2].n;
                m.f = pilha[pilha.size() - 1].n;
                ctm = ctm.multiplicar(m);
            }
        }
        pilha.clear();
    }
    if (std::getenv("WINNEX_DOC_DEBUG")) {
        std::fprintf(stderr, "[dbg]   Tf=%d Tj=%d glifos=%zu tem_fonte=%d\n",
                     contagem_tf, contagem_tj, glifos->size(), (int)tem_fonte);
        for (const auto& [nome, d] : por_fonte)
            std::fprintf(stderr, "[dbg]   fonte /%s: desenhou=%zu mapeou=%zu\n",
                         nome.c_str(), d.first, d.second);
        for (const auto& [cod, n] : codigos_sem_mapa)
            std::fprintf(stderr, "[dbg]   codigo 0x%02X sem mapa: %zu vezes\n", cod, n);
    }
}

//: The fonts of a page, read from its `/Resources` dictionary.
//:
//: `/Resources` is an INHERITABLE attribute: a page may omit it and take the
//: parent `/Pages` node's. Reading only the page's own dictionary left such a
//: page with no fonts at all, and every glyph it drew was dropped silently —
//: the page then looked like a scan.
std::unordered_map<std::string, Fonte> fontes_da_pagina(const TabelaObjetos& objs,
                                                        const std::string& dict_pagina,
                                                        int profundidade = 0) {
    std::unordered_map<std::string, Fonte> out;
    std::string recursos = dict_valor(dict_pagina, "Resources");
    if (recursos.empty() || recursos.find("<<") == std::string::npos) {
        const auto ref = dict_referencias(dict_pagina, "Resources");
        if (!ref.empty()) {
            auto it = objs.find(ref.front());
            if (it != objs.end()) recursos = it->second.dict;
        }
    }
    if ((recursos.empty() || recursos.find("<<") == std::string::npos) &&
        profundidade < 8) {
        // Inherit from the parent page tree.
        const auto pai = dict_referencias(dict_pagina, "Parent");
        if (!pai.empty()) {
            auto it = objs.find(pai.front());
            if (it != objs.end())
                return fontes_da_pagina(objs, it->second.dict, profundidade + 1);
        }
    }
    std::string fontes = dict_valor(recursos, "Font");
    if (fontes.empty() || fontes.find("<<") == std::string::npos) {
        const auto ref = dict_referencias(recursos, "Font");
        if (!ref.empty()) {
            auto it = objs.find(ref.front());
            if (it != objs.end()) fontes = it->second.dict;
        }
    }
    // `/F1 12 0 R /F2 14 0 R`
    std::size_t i = 0;
    while (i < fontes.size()) {
        if (fontes[i] != '/') { i++; continue; }
        std::size_t j = i + 1;
        while (j < fontes.size() && !eh_branco(fontes[j]) && !eh_delim(fontes[j])) j++;
        const std::string nome = fontes.substr(i + 1, j - i - 1);
        std::size_t k = j;
        while (k < fontes.size() && eh_branco(fontes[k])) k++;
        std::size_t num = k;
        while (num < fontes.size() && std::isdigit(static_cast<unsigned char>(fontes[num]))) num++;
        if (num > k) {
            const int numero = std::atoi(fontes.c_str() + k);
            std::size_t m = num;
            while (m < fontes.size() && eh_branco(fontes[m])) m++;
            if (m < fontes.size() && fontes[m] == '0') {
                std::size_t r = m + 1;
                while (r < fontes.size() && eh_branco(fontes[r])) r++;
                if (r < fontes.size() && fontes[r] == 'R') {
                    out[nome] = ler_fonte(objs, numero);
                }
            }
        }
        i = (j == i) ? i + 1 : j;
    }
    return out;
}

//: The page dictionaries, in order. Walks `/Pages` from the catalog when it can
//: and falls back to "every object that says /Type /Page" when it cannot —
//: which is what a damaged file leaves behind, and reading those pages is
//: better than reading none.
std::vector<std::pair<int, std::string>> paginas_do_documento(const TabelaObjetos& objs) {
    std::vector<std::pair<int, std::string>> out;
    std::vector<int> fila;
    for (const auto& [num, obj] : objs) {
        if (obj.dict.find("/Catalog") != std::string::npos) {
            const auto kids = dict_referencias(obj.dict, "Pages");
            if (!kids.empty()) fila.push_back(kids.front());
            break;
        }
    }
    std::vector<int> visitados;
    while (!fila.empty()) {
        const int num = fila.front();
        fila.erase(fila.begin());
        if (std::find(visitados.begin(), visitados.end(), num) != visitados.end()) continue;
        visitados.push_back(num);
        auto it = objs.find(num);
        if (it == objs.end()) continue;
        const std::string& d = it->second.dict;
        const auto kids = dict_referencias(d, "Kids");
        if (!kids.empty()) {
            for (int k : kids) fila.push_back(k);
        } else if (d.find("/Page") != std::string::npos) {
            out.emplace_back(num, d);
        }
    }
    if (out.empty()) {
        // No usable page tree. Take the pages in object order; a file whose
        // catalog was damaged still has the pages themselves.
        for (const auto& [num, obj] : objs) {
            if (obj.dict.find("/Type") != std::string::npos &&
                obj.dict.find("/Page") != std::string::npos &&
                obj.dict.find("/Pages") == std::string::npos) {
                out.emplace_back(num, obj.dict);
            }
        }
        std::sort(out.begin(), out.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    return out;
}

}  // namespace

Documento ler_documento(const std::string& bytes) {
    Documento doc;
    if (bytes.size() < 16 || bytes.compare(0, 5, "%PDF-") != 0) {
        doc.erro = "not a PDF: the file does not start with %PDF-";
        return doc;
    }
    if (bytes.find("/Encrypt") != std::string::npos) {
        // Refusing is the honest answer: an encrypted file read as if it were
        // plain produces text that is wrong in every character.
        doc.erro = "encrypted PDF: this reader does not decrypt";
        return doc;
    }

    const TabelaObjetos objs = indexar_objetos(bytes);
    if (std::getenv("WINNEX_DOC_DEBUG")) {
        std::fprintf(stderr, "[dbg] objs=%zu\n", objs.size());
        for (const auto& [n, o] : objs)
            std::fprintf(stderr, "[dbg]  obj %d: dict=%zu stream=%zu tem=%d\n",
                         n, o.dict.size(), o.stream.size(), (int)o.tem_stream);
    }
    if (objs.empty()) {
        doc.erro = "no objects found: the file is not a readable PDF";
        return doc;
    }
    const auto paginas = paginas_do_documento(objs);
    if (paginas.empty()) {
        doc.erro = "no pages found";
        return doc;
    }

    std::ostringstream texto;
    std::size_t desenhados = 0;
    std::size_t lidos = 0;

    int numero_pagina = 0;
    for (const auto& [num, dict] : paginas) {
        numero_pagina++;
        Pagina p;
        p.numero = numero_pagina;

        // The page box decides the origin flip.
        const std::string media = dict_valor(dict, "MediaBox");
        std::vector<double> caixa;
        {
            std::size_t i = 0;
            while (i < media.size()) {
                char* fim = nullptr;
                const double v = std::strtod(media.c_str() + i, &fim);
                if (fim && fim != media.c_str() + i) {
                    caixa.push_back(v);
                    i = static_cast<std::size_t>(fim - media.c_str());
                } else i++;
            }
        }
        p.altura = caixa.size() >= 4 ? caixa[3] : 842.0;
        p.largura = caixa.size() >= 4 ? caixa[2] : 595.0;

        const auto fontes = fontes_da_pagina(objs, dict);
        std::string conteudo;
        for (int ref : dict_referencias(dict, "Contents")) {
            std::string vazio;
            conteudo += corpo(objs, ref, &vazio);
            conteudo += "\n";
        }

        if (std::getenv("WINNEX_DOC_DEBUG")) {
            std::fprintf(stderr, "[dbg] pagina %d obj=%d fontes=%zu conteudo=%zu Tj=%d\n",
                         p.numero, num, fontes.size(), conteudo.size(),
                         (int)(conteudo.find("Tj") != std::string::npos));
            for (const auto& [nome, f] : fontes)
                std::fprintf(stderr, "[dbg]   fonte /%s composta=%d bytes=%d cmap=%zu faixas=%zu larguras=%zu\n",
                             nome.c_str(), (int)f.composta, f.bytes_codigo,
                             f.cmap.direto.size(), f.cmap.faixas.size(), f.larguras.size());
        }

        if (conteudo.find("Tj") == std::string::npos &&
            conteudo.find("TJ") == std::string::npos) {
            p.sem_texto = true;
        } else {
            interpretar_conteudo(conteudo, fontes, p.altura, &p.glifos);
            if (p.glifos.empty()) p.sem_texto = true;
        }

        for (const auto& g : p.glifos) {
            desenhados++;
            if (g.confianca >= 0.5) lidos++;
        }
        p.linhas = montar_linhas(p.glifos);

        if (!p.linhas.empty()) {
            texto << "\n--- page " << p.numero << " ---\n";
            for (const auto& l : p.linhas) texto << l.texto << "\n";
        }

        doc.conteudo.push_back(std::move(p));
    }

    doc.ok = true;
    doc.paginas = numero_pagina;
    doc.texto = texto.str();
    doc.glifos_desenhados = desenhados;
    doc.glifos_lidos = lidos;
    doc.proporcao_ilegivel = desenhados == 0
                                 ? 1.0
                                 : static_cast<double>(desenhados - lidos) /
                                       static_cast<double>(desenhados);
    return doc;
}

Documento ler_documento_arquivo(const std::string& caminho) {
    std::ifstream f(caminho, std::ios::binary);
    if (!f) {
        Documento d;
        d.erro = "could not open " + caminho;
        return d;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ler_documento(ss.str());
}

}  // namespace winnex
