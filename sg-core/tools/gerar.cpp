// gerar.cpp — prefill + decode greedy com prompt REAL, sem HTTP.
//
// POR QUE ESTA FERRAMENTA EXISTE
// ==============================
// O WebWorld-14B servido por `serve.cpp` responde `::::::`. O caminho tem
// quatro camadas possíveis de defeito:
//
//     .wnxf -> ForwardEngine -> serve.cpp (amostragem, filtro) -> HTTP
//
// `sg_forward_check` cobre as duas primeiras mas com IDs SINTÉTICOS, e com
// eles todo modelo gera lixo — o teste não distingue "motor errado" de
// "entrada sem sentido". Esta ferramenta faz o mesmo de `sg_forward_check` com
// um PROMPT DE VERDADE, tokenizado pelo `Bpe` do próprio motor, e imprime o
// texto decodificado passo a passo. É a única forma de separar:
//
//   se aqui também sai `::::::`  -> o defeito está no forward, não no HTTP
//   se aqui sai texto legível    -> o defeito está em `serve.cpp`
//
// Uso: gerar <model_dir> "<prompt>" [n_tokens]
//
// BSL 1.1 | pay@winnex.ai

#include "winnex_nano/bpe.hpp"
#include "winnex_nano/forward.hpp"
#include "winnex_nano/safetensors.hpp"
#include "winnex_nano/wnxf.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <algorithm>
#include <memory>
#include <string>
#include <vector>

using namespace winnex_nano;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("uso: %s <dir-do-modelo> \"<prompt>\" [n_tokens]\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    const std::string prompt = argv[2];
    const int n_tokens = (argc > 3) ? std::atoi(argv[3]) : 8;

    try {
        auto bpe = std::make_unique<Bpe>();
        if (!bpe->load(dir + "/tokenizer.json")) {
            std::printf("[FAIL] tokenizer: %s\n", bpe->last_error().c_str());
            return 1;
        }
        ModelConfig cfg = load_config(dir + "/config.json");

        std::unique_ptr<Wnxf> pw;
        std::unique_ptr<Safetensors> ps;
        const Pesos* pesos = nullptr;
        {
            const std::string w = dir + "/model.wnxf";
            std::ifstream t(w);
            if (t.good()) { pw = std::make_unique<Wnxf>(w); pesos = pw.get();
                            std::printf("pesos: %s (wnxf, %zu tensores)\n", w.c_str(), pw->count()); }
            else          { ps = std::make_unique<Safetensors>(dir + "/model.safetensors");
                            pesos = ps.get(); std::printf("pesos: safetensors\n"); }
        }

        // The chat template the server uses: <|im_start|>user ... <|im_end|>
        const std::string chat = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
        // ── `encode_special`, NÃO `encode` (§200) ──────────────────────────
        //
        // MEDIDO 2026-12-02, primeira execução desta ferramenta: o prompt saía
        // como `27 91 318 4906 91 29 872 ...` — os BYTES de "<|im_start|>" um
        // a um. O `encode` é o BPE de texto e não conhece `added_tokens`; o
        // modelo não via o marcador de turno e respondia continuando o texto.
        //
        // O `serve.cpp:1400` usa `encode_special`, e o `bpe.cpp:202` registra
        // exatamente este defeito como o motivo de a função existir. A
        // ferramenta de diagnóstico tem de tokenizar IGUAL ao servidor, senão
        // ela mede um caminho que ninguém percorre — e foi o que aconteceu.
        std::vector<int> ids = bpe->encode_special(chat);
        std::printf("prompt: %zu tokens\n", ids.size());
        std::printf("ids: ");
        for (size_t i = 0; i < ids.size() && i < 24; ++i) std::printf("%d ", ids[i]);
        std::printf("%s\n", ids.size() > 24 ? "..." : "");

        ForwardEngine fe(cfg, *pesos);
        auto logits = fe.prefill(ids);
        const int V = cfg.vocab_size;

        std::string saida;
        for (int s = 0; s < n_tokens; ++s) {
            const int am = (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
            float top2 = -1e30f;
            for (int v = 0; v < V; ++v)
                if (v != am && logits[(size_t)v] > top2) top2 = logits[(size_t)v];
            const float margem = logits[(size_t)am] - top2;
            const std::string peca = bpe->decode({am});
            saida += peca;
            std::printf("  passo %d: token=%6d margem=%8.3f peca='%s'\n",
                        s, am, margem, peca.c_str());
            if (s + 1 < n_tokens) logits = fe.step(am);
        }
        std::printf("\nSAIDA: %s\n", saida.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::printf("[FAIL] %s\n", e.what());
        return 1;
    }
}
