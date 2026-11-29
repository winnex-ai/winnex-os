// Extrai tokenizer.json a partir dos metadados do GGUF (§115.5, decisao:
// "extrair tokenizer.json do GGUF" em vez de ensinar o Bpe a ler GGUF).
//
// O FORMATO: o `Bpe::load` le `model.vocab` (mapa token->id) e `model.merges`
// (lista "a b"). O GGUF guarda os tokens por ID e os merges como "a b" —
// as duas formas sao traduziveis sem ambiguidade.
#include "winnex_nano/gguf.hpp"
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

static std::string esc(const std::string& s) {
    std::string o;
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n";  break;
            case '\r': o += "\\r";  break;
            case '\t': o += "\\t";  break;
            case '\b': o += "\\b";  break;
            case '\f': o += "\\f";  break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += (char)c;
        }
    }
    return o;
}

int main(int argc, char** argv) {
    using namespace winnex_nano;
    if (argc < 3) { std::fprintf(stderr, "uso: %s <modelo.gguf> <saida.json>\n", argv[0]); return 2; }
    Gguf g(argv[1]);

    const GgufValor* tk = g.valor("tokenizer.ggml.tokens");
    const GgufValor* mg = g.valor("tokenizer.ggml.merges");
    if (!tk || !mg) { std::fprintf(stderr, "sem tokenizer.ggml.tokens/merges\n"); return 1; }

    // Tipos dos tokens especiais, se houver: o Bpe os usa para `added_tokens`.
    const GgufValor* tt = g.valor("tokenizer.ggml.token_type");

    FILE* f = std::fopen(argv[2], "w");
    std::fprintf(f, "{\n  \"model\": {\n    \"type\": \"BPE\",\n    \"vocab\": {");
    for (std::size_t i = 0; i < tk->arr.size(); ++i) {
        if (i) std::fputc(',', f);
        std::fprintf(f, "\n      \"%s\": %zu", esc(tk->arr[i].s).c_str(), i);
    }
    // MERGES COMO PARES: [["a","b"], ...]. O Bpe (bpe.cpp:242) procura o
    // colchete de abertura de cada par; uma string "a b" faria a busca falhar
    // e ele carregaria ZERO merges — codificando 1 token por byte, sem erro.
    std::fprintf(f, "\n    },\n    \"merges\": [");
    for (std::size_t i = 0; i < mg->arr.size(); ++i) {
        if (i) std::fputc(',', f);
        const std::string& par = mg->arr[i].s;
        const std::size_t esp = par.find(' ');
        if (esp == std::string::npos) {
            std::fprintf(f, "\n      [\"%s\", \"\"]", esc(par).c_str());
        } else {
            std::fprintf(f, "\n      [\"%s\", \"%s\"]",
                         esc(par.substr(0, esp)).c_str(), esc(par.substr(esp + 1)).c_str());
        }
    }
    std::fprintf(f, "\n    ]\n  }");

    // added_tokens: os tipos 3 (CONTROL) e 4 (USER_DEFINED) do llama.cpp.
    if (tt) {
        std::fprintf(f, ",\n  \"added_tokens\": [");
        bool primeiro = true;
        for (std::size_t i = 0; i < tt->arr.size() && i < tk->arr.size(); ++i) {
            const long tipo = tt->arr[i].i;
            if (tipo != 3 && tipo != 4) continue;
            if (!primeiro) std::fputc(',', f);
            primeiro = false;
            std::fprintf(f, "\n    {\"id\": %zu, \"content\": \"%s\", \"special\": %s}",
                         i, esc(tk->arr[i].s).c_str(), tipo == 3 ? "true" : "false");
        }
        std::fprintf(f, "\n  ]");
    }
    std::fprintf(f, "\n}\n");
    std::fclose(f);
    std::printf("escrito %s: %zu tokens, %zu merges\n", argv[2], tk->arr.size(), mg->arr.size());
    return 0;
}
