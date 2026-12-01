// test_cache_sessao.cpp — dois clientes alternando não destroem o cache um do outro.
//
// O DEFEITO QUE ELE CAÇA
// ----------------------
// MEDIDO 2026-11-30: `prefixo_` no `serve.cpp` era UMA variável do PROCESSO.
// Todo cliente que fala com o `sg-core` a sobrescrevia. O observador de sessões
// (que fala direto com o motor para resumir) e o agente do visitante se
// alternam, e cada troca custava o prefill inteiro dos dois lados.
//
// O sintoma medido em produção: `cached_tokens` oscilando entre 1595 e 0 no
// mesmo minuto, e um turno de 65 caracteres custando 73 s (§143.4) enquanto um
// prompt idêntico em sequência custava 757 ms (§148.2).
//
// O QUE ELE TESTA, E POR QUE ISSO É SUFICIENTE
// --------------------------------------------
// A regra do cache é uma função pura: `prefixo_comum(prefixo, entrada)` em
// `winnex_nano/cache_prefixo.hpp`. Ela era um laço embutido dentro de
// `Motor::gerar` e **não era exercitável sem subir o servidor inteiro** — o que
// é a razão de o defeito ter passado.
//
// Aqui a regra é exercitada nas três ordens que um processo de produção vê, e
// depois a MESMA função, com o MESMO estado de mapa que o `serve.cpp` mantém,
// é chamada na ordem A, B, A.
//
// Uso:
//   test_cache_sessao
//
// BSL 1.1 | pay@winnex.ai

#include "winnex_nano/cache_prefixo.hpp"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace {

using winnex_nano::prefixo_comum;

int falhas = 0;

void ok(const char* n) { std::printf("  [PASS] %s\n", n); }
void falha(const char* n, const std::string& d) {
    ++falhas;
    std::printf("  [FAIL] %s — %s\n", n, d.c_str());
}

//: Um prompt de `n` tokens cujo COMEÇO identifica a conversa.
std::vector<int> prompt(const std::string& marca, int n) {
    std::vector<int> ids;
    for (char c : marca) ids.push_back(1000 + (int)(unsigned char)c * 7 % 20000);
    while ((int)ids.size() < n)
        ids.push_back(2000 + (int)(ids.size() * 37) % 20000);
    return ids;
}

//: O MESMO estado que o `serve.cpp` mantém: um prefixo por sessão, com a
//: sessão default fora do mapa. Copiado de propósito — se o servidor mudar o
//: armazenamento, este teste precisa mudar junto, e é a mudança que se quer ver.
struct CachesDoMotor {
    std::map<std::string, std::vector<int>> por_sessao;
    std::vector<int> default_;

    int comum(const std::string& sessao, const std::vector<int>& entrada) {
        std::vector<int>& p = sessao.empty() ? default_ : por_sessao[sessao];
        const int n = prefixo_comum(p, entrada);
        p = entrada;   // o que o servidor faz depois de gerar (serve.cpp:453)
        return n;
    }
};

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("test_cache_sessao — o cache de prefixo sobrevive a dois clientes\n\n");

    // ── 1. A REGRA, ISOLADA ─────────────────────────────────────────────
    std::printf("1. a regra de comparação\n");
    const auto a = prompt("conversa-do-visitante", 128);
    const auto b = prompt("resumo-do-observador", 96);

    if (prefixo_comum({}, a) == 0) ok("prefixo vazio não reaproveita nada");
    else falha("prefixo vazio não reaproveita nada", "devolveu != 0");

    if (prefixo_comum(a, a) == (int)a.size() - 1) {
        ok("o último token fica de fora (é o que produz o logits)");
    } else {
        falha("o último token fica de fora",
              std::to_string(prefixo_comum(a, a)) + " de " +
                  std::to_string(a.size()));
    }

    if (prefixo_comum(a, b) == 0) ok("prompts de conversas diferentes não se misturam");
    else falha("prompts de conversas diferentes não se misturam",
               std::to_string(prefixo_comum(a, b)) + " tokens em comum");

    // ── 2. A ALTERNÂNCIA, QUE É O DEFEITO ───────────────────────────────
    std::printf("\n2. a alternância A, B, A (a ordem da produção)\n");
    CachesDoMotor c;
    const int a1 = c.comum("sessao-a", a);
    const int b1 = c.comum("sessao-b", b);
    const int a2 = c.comum("sessao-a", a);

    char linha[256];
    std::snprintf(linha, sizeof(linha),
                  "A frio=%d, B frio=%d, A quente=%d (de %zu em A)",
                  a1, b1, a2, a.size() - 1);
    std::printf("  [medido] %s\n", linha);

    if (a1 == 0) ok("A começa frio (nada a reaproveitar na primeira chamada)");
    else falha("A começa frio", std::to_string(a1) + " tokens");

    if (b1 == 0) ok("B também começa frio (é outra sessão)");
    else falha("B começa frio", std::to_string(b1) + " tokens");

    // ── ESTA É A ASSERÇÃO QUE FALHA COM UMA VARIÁVEL DE PROCESSO ────────
    //
    // Com `prefixo_` único, a chamada de B sobrescreve o de A, e `a2` daria 0.
    if (a2 == (int)a.size() - 1) {
        ok("A reaproveita o prefixo inteiro DEPOIS de B ter passado");
    } else {
        falha("A reaproveita o prefixo inteiro DEPOIS de B ter passado",
              std::to_string(a2) + " de " + std::to_string(a.size() - 1) +
                  " tokens — o prefixo de A foi destruído pela passagem de B");
    }

    // ── 3. O CLIENTE SEM ID NÃO PODE TER REGREDIDO ──────────────────────
    std::printf("\n3. o cliente que não se identifica\n");
    CachesDoMotor d;
    const int d1 = d.comum(std::string(), a);
    const int d2 = d.comum(std::string(), a);
    std::snprintf(linha, sizeof(linha), "padrão: 1a=%d, 2a=%d", d1, d2);
    std::printf("  [medido] %s\n", linha);
    if (d1 == 0 && d2 == (int)a.size() - 1) {
        ok("a sessão default continua: fria na 1a, quente na 2a");
    } else {
        falha("a sessão default continua",
              "1a=" + std::to_string(d1) + " 2a=" + std::to_string(d2));
    }

    // ── 4. E AS SESSÕES NÃO SE MISTURAM DE VOLTA ────────────────────────
    std::printf("\n4. B também sobrevive à passagem de A\n");
    const int b2 = c.comum("sessao-b", b);
    std::snprintf(linha, sizeof(linha), "B quente=%d (de %zu)", b2, b.size() - 1);
    std::printf("  [medido] %s\n", linha);
    if (b2 == (int)b.size() - 1) ok("B reaproveita o próprio prefixo");
    else falha("B reaproveita o próprio prefixo",
               std::to_string(b2) + " de " + std::to_string(b.size() - 1));

    std::printf(falhas == 0 ? "\nPASSED\n" : "\nFAILED (%d)\n", falhas);
    return falhas == 0 ? 0 : 1;
}
