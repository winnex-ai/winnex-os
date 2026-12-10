// dump_encoder.cpp — despeja os vetores do encoder para comparar variantes.
//
// POR QUE EXISTE (2026-12-10)
// ---------------------------
// A pergunta e': um encoder menor mantem a qualidade do vetor? Velocidade e'
// facil de medir (bench_encoder); qualidade nao. Este programa imprime um
// vetor por linha, com precisao suficiente para comparar cosseno, para que a
// comparacao seja feita em Python e o numero fique auditavel.
//
// O TEXTO E' FIXO E SAI DO PROPRIO ARQUIVO. Usar ids aleatorios (como o
// bench_encoder faz) mediria tempo bem, e qualidade mal: ids aleatorios nao
// tem estrutura linguistica, e dois encoders diferentes concordariam neles
// por acidente.
//
// Uso:
//   dump_encoder <dir-do-encoder> [ids_ou_texto]
//
// BSL 1.1 | Winnex Brasil Solucoes Empresariais LTDA-ME

#include "winnex_nano/forward.hpp"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "uso: %s <dir-do-encoder>\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];

    auto cfg = winnex_nano::load_config(dir + "/config.json");
    winnex_nano::Safetensors pesos(dir + "/model.safetensors");
    winnex_nano::ForwardEngine engine(cfg, pesos);
    try {
        engine.enable_gpu();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "GPU indisponivel (%s) — medindo na CPU\n", e.what());
    }

    // Os textos vem de stdin, um por linha, como ids separados por espaco.
    // Assim o chamador controla o conteudo e este programa nao inventa nada.
    std::string linha;
    int n = 0;
    while (std::getline(std::cin, linha)) {
        if (linha.empty()) continue;
        std::vector<int> ids;
        std::size_t i = 0;
        while (i < linha.size()) {
            while (i < linha.size() && linha[i] == ' ') ++i;
            if (i >= linha.size()) break;
            std::size_t j = i;
            while (j < linha.size() && linha[j] != ' ') ++j;
            ids.push_back(std::atoi(linha.substr(i, j - i).c_str()));
            i = j;
        }
        if (ids.empty()) continue;
        const auto v = engine.forward_hidden(ids);
        std::printf("%d", n++);
        for (float x : v) std::printf(" %.7g", x);
        std::printf("\n");
    }
    std::fprintf(stderr, "vetores: %d (dim %d)\n", n, cfg.hidden_size);
    return 0;
}
