// test_filtro_razao.cpp — o filtro de raciocínio não pode partir caractere.
//
// POR QUE ESTE TESTE EXISTE
// -------------------------
// MEDIDO 2026-12-02, no demo público. As respostas chegavam com palavras que
// não existem em português:
//
//   "mensagens e anexos"  -> "mensagens ecas"
//   "recursos avançados"  -> "recursos avanos"
//   "principais pontos"   -> "principais os"
//   "O Gmail é mais"      -> "O Gmais"
//
// A causa NÃO era o modelo. Era o `FiltroRazao` deste diretório.
//
// `consumir()` retém os últimos `abre_.size() - 1` BYTES do buffer, porque um
// pedaço de texto pode terminar no meio da marca de abertura partida entre
// dois tokens. Mas ele emitia até `bruto_.size() - guardar`, que é um OFFSET
// DE BYTE — e um offset de byte pode cair no meio de um caractere UTF-8.
//
// A prova veio do fio, em hex, na mesma requisição:
//
//   peca entregue por gerar:  c3 b3        ("ó", 2 bytes, válido)
//   o que o filtro emitiu:    74 c3        ("t" + metade do "ó")
//   e no pedaço seguinte:     b3 70 69     (a outra metade + "pi")
//
// Cada metade virou um evento SSE com UTF-8 inválido. O cliente descarta o
// byte solto e a palavra sai outra — o mesmo token `ó`, corrompido no
// transporte.
//
// O QUE ESTE TESTE VERIFICA
// -------------------------
//   1. Toda peça devolvida por `filtrar()` é UTF-8 VÁLIDO por si só.
//   2. A concatenação das peças é igual ao texto sem as marcas de raciocínio.
//   3. O caso sem marcas (passagem direta) devolve o texto intacto, inclusive
//      quando cada pedaço é meio caractere.
//
// O PONTO (1) É O QUE MORDE. A soma fechar com o texto completo NÃO prova
// nada: `"t\xC3"` + `"\xB3pi"` soma `"tópi"` e as duas metades são inválidas.
// Um teste que só compara a concatenação passa com o defeito presente — foi
// exatamente o erro da primeira sonda que escrevi.
//
// Uso: test_filtro_razao
//
// BSL 1.1 | pay@winnex.ai

#include <cstdio>
#include <string>
#include <vector>
#include "winnex_nano/filtro_razao.hpp"

using winnex_nano::FiltroRazao;

namespace {

// Quantos bytes do prefixo são UTF-8 completo. Igual a `size()` quando a
// string inteira é válida.
std::size_t comprimento_utf8(const std::string& s) {
    std::size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        std::size_t largura = 0;
        if ((c & 0x80) == 0x00) largura = 1;
        else if ((c & 0xE0) == 0xC0) largura = 2;
        else if ((c & 0xF0) == 0xE0) largura = 3;
        else if ((c & 0xF8) == 0xF0) largura = 4;
        else return i;                      // continuação solta
        if (i + largura > s.size()) return i;   // incompleto no fim
        i += largura;
    }
    return i;
}

bool valido(const std::string& s) { return comprimento_utf8(s) == s.size(); }

void mostrar(const std::string& s) {
    for (unsigned char b : s) std::printf("%02x ", b);
}

// Conta as falhas para o desfecho do programa.
int falhas = 0;

void conferir(bool ok, const char* o_que) {
    if (!ok) {
        ++falhas;
        std::printf("FALHOU: %s\n", o_que);
    }
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    // ── 1. A PASSAGEM DIRETA TEM DE DEVOLVER TUDO, SEM CORTAR ────────────
    //
    // Sem marcas, `filtrar` devolve o pedaço como veio. Um pedaço pode ser
    // meio caractere (o token é uma sequência de bytes arbitrária); a guarda
    // que junta as metades é do chamador, não daqui. O importante é que o
    // filtro NÃO altere um único byte.
    {
        FiltroRazao f;
        const std::vector<std::string> pedacos = {
            "t\xC3", "\xB3", "picos", " ", "\xC3\xA9", " ", "bom",
        };
        std::string soma;
        for (const auto& p : pedacos) soma += f.filtrar(p);
        soma += f.finalizar();
        const std::string esperado = "t\xC3\xB3picos \xC3\xA9 bom";
        conferir(soma == esperado, "passagem direta: texto intacto");
        conferir(valido(soma), "passagem direta: resultado e' UTF-8 valido");
    }

    // ── 2. O DEFEITO MEDIDO: CORTE NO MEIO DE UM CARACTERE ───────────────
    //
    // O texto chega em pedaços pequenos, como chega do motor: um token por
    // vez. Com marcas de 8 caracteres (`<reason>`), o filtro retém 7 bytes.
    // O acento TEM de atravessar vários pedaços sem ser partido na saída.
    {
        FiltroRazao f("<reason>", "</reason>");
        // "informação" chega partida em pedaços que cortam o "ç" e o "ã".
        const std::vector<std::string> pedacos = {
            "a informa", "\xC3", "\xA7", "\xC3\xA3o est", "\xC3", "\xA1 aqui",
        };
        std::string soma;
        int pecas = 0;
        for (const auto& p : pedacos) {
            const std::string s = f.filtrar(p);
            if (!s.empty()) {
                ++pecas;
                if (!valido(s)) {
                    std::printf("  PECA INVALIDA (%zu bytes): ", s.size());
                    mostrar(s);
                    std::printf("\n");
                }
                conferir(valido(s), "peca emitida e' UTF-8 valido");
                soma += s;
            }
        }
        const std::string resto = f.finalizar();
        if (!resto.empty()) {
            conferir(valido(resto), "peca final e' UTF-8 valido");
            soma += resto;
        }
        conferir(soma == "a informação está aqui",
                 "texto reconstruido bate com o esperado");
        std::printf("  pecas emitidas no caso 2: %d\n", pecas);
    }

    // ── 3. A MARCA PARTIDA ENTRE PEDAÇOS AINDA É FILTRADA ────────────────
    //
    // A correção NÃO pode custar o que o filtro existe para fazer: uma marca
    // de abertura partida entre dois pedaços não pode escapar como texto.
    {
        FiltroRazao f("<reason>", "</reason>");
        const std::vector<std::string> pedacos = {
            "antes <rea", "son>segredo</rea", "son>depois",
        };
        std::string soma;
        for (const auto& p : pedacos) soma += f.filtrar(p);
        soma += f.finalizar();
        conferir(soma == "antes depois", "marca partida continua filtrada");
        conferir(f.viu_razao(), "o filtro viu razao");
    }

    // ── 4. TEXTO ACENTUADO EM VOLTA DA MARCA ─────────────────────────────
    //
    // O espaço vai ANTES da marca: o texto legítimo é "é " e "coração", e a
    // marca não pode deixar nem comer nenhum dos dois.
    {
        FiltroRazao f("<reason>", "</reason>");
        const std::vector<std::string> pedacos = {
            "\xC3\xA9 ", "<reason>", "pensando", "</reason>", "cora\xC3\xA7\xC3\xA3o",
        };
        std::string soma;
        for (const auto& p : pedacos) {
            const std::string s = f.filtrar(p);
            if (!s.empty()) conferir(valido(s), "peca com acento antes/depois da marca");
            soma += s;
        }
        soma += f.finalizar();
        conferir(valido(soma), "resultado com acento e' UTF-8 valido");
        conferir(soma == "\xC3\xA9 cora\xC3\xA7\xC3\xA3o",
                 "texto ao redor da marca preservado");
    }

    // ── 5. O FIM DA RESPOSTA NÃO PODE SUMIR (§194) ───────────────────────
    //
    // MEDIDO 2026-12-02, no demo público e depois no motor cru. A resposta
    // inteira chegava cortada nos últimos 6 bytes, e `stop_reason` dizia
    // `end_turn` — nada no registro acusava um corte:
    //
    //   [cru de gerar]  33 bytes | fim='A capital do Brasil é Brasília.'
    //   [apos filtro]   27 bytes | fim='A capital do Brasil é Bras'
    //
    // Os 6 bytes são `abre_.size() - 1` de `<think>`. `filtrar` os retém
    // porque podem ser o começo da marca partida entre dois pedaços, e
    // `finalizar` é quem os devolve — mas o servidor chamava os dois numa
    // expressão só:
    //
    //   std::string limpo = f.filtrar(texto) + f.finalizar();
    //
    // A ordem de avaliação dos operandos de `+` é NÃO ESPECIFICADA. O g++
    // desta máquina avalia da direita para a esquerda: `finalizar()` roda
    // sobre o buffer ainda VAZIO e devolve nada; `filtrar()` guarda os 6
    // bytes para um "próximo pedaço" que nunca vem.
    //
    // ── POR QUE ESTE CASO NÃO AFIRMA O TAMANHO DA FORMA ERRADA ─────────
    //
    // A primeira versão deste caso afirmava `errado.size() == 27`, "provando"
    // o defeito aqui dentro. Isso é um teste que depende do compilador: num
    // que avalie da esquerda para a direita ele acusaria um programa CORRETO.
    // Teste que falha em código certo é pior que teste nenhum.
    //
    // O que se afirma é o CONTRATO do filtro, que vale em qualquer ordem de
    // avaliação: `filtrar` seguido de `finalizar` devolve o texto inteiro.
    // Quem guarda o SÍTIO DE CHAMADA é o teste de fio (`test_filtro_wire`),
    // porque só ele vê a resposta que o servidor realmente monta.
    {
        const std::string t = "A capital do Brasil \xC3\xA9 Bras\xC3\xADlia.";
        FiltroRazao f("<think>", "</think>");
        std::string antes = f.filtrar(t);
        const std::string depois = antes + f.finalizar();
        std::printf("  filtrar=%zu finalizar=%zu total=%zu de %zu\n",
                    antes.size(), depois.size() - antes.size(), depois.size(), t.size());
        conferir(depois == t, "filtrar+finalizar devolve o texto inteiro");
        conferir(antes.size() == t.size() - 6,
                 "filtrar retem exatamente abre_.size()-1 bytes");
    }

    std::printf(falhas == 0 ? "OK\n" : "DIVERGE (%d falhas)\n", falhas);
    return falhas == 0 ? 0 : 1;
}
