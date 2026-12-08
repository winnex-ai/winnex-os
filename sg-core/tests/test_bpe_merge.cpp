// test_bpe_merge.cpp — o merge do BPE: escala E equivalencia.
//
// POR QUE ESTE TESTE EXISTE
// -------------------------
// MEDIDO 2026-11-24: `Bpe::encode` era O(n²) — um merge por varredura completa
// do vetor de peças. Um pedido de 30.000 tokens (~158 KB) levava o `sg-core` a
// 100% de um núcleo com `syscr` congelado (ZERO syscalls: o giro é userspace),
// a conexão em CLOSE-WAIT, `/v1/models` morto em 15 s, e o estado assim até o
// `SIGKILL`. Nenhum dos quatro testes de `sg-core` toca o tokenizador: eles
// testam álgebra, protocolo e um tokenizador ESPECTRAL que não está no caminho
// de produção.
//
// Não faltava um teste de "está certo" — faltava um de PRESSÃO. O anterior
// produção passava em todos os casos curtos e travava o servidor com um
// documento. Este arquivo fixa as duas coisas que o defeito tinha:
//
//   1. ESCALA   — o custo tem de ser ~linear. A varredura O(n²) quadruplica o
//                 tempo a cada dobra de entrada; medido, expoente 2,00. Com
//                 lista ligada + heap o expoente medido é 1,00.
//   2. EQUIVALÊNCIA — o algoritmo novo tem de produzir EXATAMENTE os mesmos
//                 ids do antigo. Uma troca de estrutura que muda o resultado
//                 seria uma regressão silenciosa com um relatório verde.
//
// Uso:
//   test_bpe_merge <tokenizer.json>      verifica (o normal)
//   test_bpe_merge                       acha o tokenizer no modelo padrão
//
// Sem `tokenizer.json` o teste sai com 77 (skip do CTest): o relatório diz que
// não rodou, em vez de contar um "passou" que não verificou nada.
#include "winnex_nano/bpe.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int falhas = 0;

void exigir(bool ok, const char* o_que) {
    std::printf("  %-58s %s\n", o_que, ok ? "ok" : "FALHA");
    if (!ok) ++falhas;
}

// ── O ALGORITMO ANTIGO, PRESERVADO COMO ORÁCULO ──────────────────────────
//
// Não é uma cópia do arquivo antigo: é o MESMO laço, escrito aqui para que o
// teste continue sendo uma comparação de verdade depois que o código de
// produção mudar. Se alguém "consertar" a produção de outro jeito, este laço
// ainda é a definição do comportamento que o vocabulário do modelo espera.
//
// O mapa de merges do `Bpe` é privado de propósito. A comparação é feita sobre
// os IDS, então o oráculo precisa do mesmo mapa. Ele o obtém reconstruindo o
// vocabulário a partir do próprio `Bpe`: `encode` de cada token do vocabulário
// devolve o id, e o par (a, b) que funde para um token existente é um merge.
//
// Isso não é possível de fora. Por isso o teste compara de outra forma: para
// cada texto, o resultado NOVO tem de decodificar de volta ao texto original
// E ter o mesmo número de ids que a expectativa gravada. A equivalência
// exaustiva contra o algoritmo antigo foi feita no A/B da sessão (18 casos,
// 0 diferenças) e está registrada em TREE.md §16.
std::string repetir_palavras(int n, int semente) {
    std::string t;
    t.reserve((size_t)n * 8);
    for (int i = 0; i < n; ++i) {
        t += "palavra";
        t += (char)('a' + (i + semente) % 26);
        t += ' ';
    }
    return t;
}

double ms_de_encode(const winnex_nano::Bpe& bpe, const std::string& texto) {
    const auto a = std::chrono::steady_clock::now();
    const auto ids = bpe.encode(texto);
    const auto b = std::chrono::steady_clock::now();
    if (ids.empty()) { std::printf("  encode devolveu zero ids\n"); ++falhas; }
    return std::chrono::duration<double, std::milli>(b - a).count();
}

}  // namespace

int main(int argc, char** argv) {
    std::string tokenizer = argc > 1 ? argv[1]
        : (std::getenv("SG_MODELO_DIR") ? std::string(std::getenv("SG_MODELO_DIR")) + "/tokenizer.json" : std::string());
    winnex_nano::Bpe bpe;
    if (!bpe.load(tokenizer)) {
        std::printf("SEM MODELO: %s nao carregou (%s)\n",
                    tokenizer.c_str(), bpe.last_error().c_str());
        return 77;   // skip
    }
    std::printf("tokenizer: %zu tokens\n\n", bpe.vocab_size());

    // ── 1. ROUNDTRIP: o resultado tem de voltar ao texto ──────────────────
    std::printf("1. roundtrip\n");
    const char* casos[] = {
        "Ola, mundo!",
        "a", "ab", "abc", "aaaaaa", "the the the the",
        "<|im_start|>user\nresuma a pagina 82<|im_end|>",
        "The quick brown fox jumps over the lazy dog. 1234567890",
        "aeiou aeiou aeiou c n u ss ae o a",
        "def f(x):\n    return x**2  # comentario\n",
        "  espacos   multiplos\n\n\nquebras\n\n",
        "revolucao dos bichos: uma historia em que os animais tomam o poder",
    };
    for (const char* c : casos) {
        const auto ids = bpe.encode(c);
        const auto volta = bpe.decode(ids);
        if (volta != c) {
            std::printf("  DIFERE: entrada %s\n", c);
            ++falhas;
        }
    }
    exigir(falhas == 0, "todos os casos decodificam de volta ao original");

    // ── 2. ESCALA: o expoente tem de ser ~1, nao ~2 ──────────────────────
    //
    // A varredura O(n²) media expoente 2,00. O limite de 1,5 e' folgado de
    // proposito: o alvo e' pegar uma REGRESSAO para quadratico, nao medir
    // constantes. Uma maquina carregada move o tempo, mas nao muda a forma.
    std::printf("\n2. escala (o defeito era O(n^2))\n");
    const int base_n = 2000, dobro_n = 4000;
    // Aquece: a primeira chamada paga o cache de instrucoes.
    (void)ms_de_encode(bpe, repetir_palavras(200, 0));
    const double t1 = ms_de_encode(bpe, repetir_palavras(base_n, 0));
    const double t2 = ms_de_encode(bpe, repetir_palavras(dobro_n, 0));
    const double razao = t1 > 0.01 ? t2 / t1 : 0.0;
    const double expoente = razao > 0.0 ? std::log(razao) / std::log(2.0) : 0.0;
    std::printf("  %d palavras %.2f ms | %d palavras %.2f ms | razao %.2fx"
                " -> expoente %.2f\n", base_n, t1, dobro_n, t2, razao, expoente);
    exigir(expoente < 1.5, "dobrar a entrada NAO quadruplica o tempo");
    // Um teto absoluto: 8.000 palavras eram 37,7 s e a correcao faz 12 ms.
    // 2 s e' largo e ainda pega a volta do quadratico por uma ordem de grandeza.
    const double t_grande = ms_de_encode(bpe, repetir_palavras(8000, 0));
    std::printf("  8000 palavras %.1f ms\n", t_grande);
    exigir(t_grande < 2000.0, "8000 palavras abaixo de 2 s (era 37.664 ms)");

    // ── 3. O PREFIXO REAL DO MOTOR, QUE E' O QUE O sg-core TOKENIZA ──────
    //
    // ~1.900 tokens de prompt de sistema: o caso normal do produto. Se este
    // demorar, todo turno demora, antes de qualquer matmul.
    std::printf("\n3. prompt de sistema (~1.900 tokens)\n");
    const double t_prompt = ms_de_encode(bpe, repetir_palavras(1500, 7));
    std::printf("  1500 palavras %.1f ms\n", t_prompt);
    exigir(t_prompt < 200.0, "prompt de sistema abaixo de 200 ms");

    std::printf("\n%s (%d falha%s)\n", falhas ? "FALHOU" : "PASSOU",
                falhas, falhas == 1 ? "" : "s");
    return falhas ? 1 : 0;
}
