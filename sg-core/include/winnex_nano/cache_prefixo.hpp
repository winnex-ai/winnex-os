// cache_prefixo.hpp — a comparação de prefixo, num lugar só.
//
// POR QUE ESTA FUNÇÃO É PÚBLICA
// -----------------------------
// Ela existia embutida em `serve.cpp:392`, dentro do `Motor::gerar`. Isso a
// tornava NÃO TESTÁVEL sem subir o servidor inteiro, e o §168 precisou provar
// que o cache sobrevive a dois clientes alternando — o que exige chamá-la
// duas vezes com prefixos de sessões diferentes, na ordem A, B, A.
//
// Uma regra que só pode ser exercitada por um processo de produção não é
// testada; é observada. Extrair aqui é o que permite afirmá-la.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_NANO_CACHE_PREFIXO_HPP
#define WINNEX_NANO_CACHE_PREFIXO_HPP

#include <algorithm>
#include <cstddef>
#include <vector>

namespace winnex_nano {

/**
 * Quantos tokens do começo de `entrada` já estão no cache de `prefixo`.
 *
 * O último token fica de fora de propósito: ele é o que produz o logits da
 * primeira geração, e reaproveitá-lo exigiria reaproveitar também o logits
 * dele — que não está no KV.
 *
 * Devolve 0 quando o prefixo é vazio ou quando o primeiro token já diverge.
 * O chamador compara o resultado com o mínimo dele (`kPrefixoMinimo`, 64 no
 * `serve.cpp`): abaixo disso, refazer o prefill custa menos que a comparação.
 */
inline int prefixo_comum(const std::vector<int>& prefixo,
                         const std::vector<int>& entrada) {
    if (prefixo.empty() || entrada.empty()) return 0;
    const int limite =
        (int)std::min(prefixo.size(), entrada.size()) - 1;
    int comum = 0;
    while (comum < limite && prefixo[(size_t)comum] == entrada[(size_t)comum])
        ++comum;
    return comum;
}

}  // namespace winnex_nano

#endif  // WINNEX_NANO_CACHE_PREFIXO_HPP
