/**
 * pesos.hpp — a interface de pesos que o motor consome (§114.11, caminho C).
 *
 * POR QUE ESTA INTERFACE EXISTE
 * -----------------------------
 * O `ForwardEngine` recebia `const Safetensors&` e nada mais. Isso amarrava o
 * motor ao FORMATO DE ARQUIVO, quando o que ele realmente precisa é de uma
 * pergunta só:
 *
 *     "dado um nome de tensor, me dê os números em f32"
 *
 * MEDIDO antes de escrever: dos 36 usos de `st_->` em `forward.cpp`, são
 * exatamente QUATRO métodos —
 *
 *     has(nome)                    11 usos
 *     get(nome)                    25 usos   e de `get` ele lê SÓ `.shape`
 *     to_float(tensor)             22 usos
 *     read_rows(tensor, inicio, n)  4 usos
 *
 * e um único CAMPO de tensor (`shape`, em `forward.cpp:415-416`). Não há nada
 * de safetensors nesta lista: nenhum `data_offsets`, nenhum `shard`, nenhum
 * `dtype` do formato HF. O acoplamento era maior do que a dependência real.
 *
 * DOIS IMPLEMENTADORES, E O TERCEIRO QUE ESTA INTERFACE PREVÊ
 * ----------------------------------------------------------
 *   Safetensors  — o formato do checkpoint HF (o que o :30001 carrega hoje)
 *   PesosGguf    — o GGUF, com a tradução de nomes por consulta (§114.10)
 *
 * O encoder de áudio usa os nomes CRUS do arquivo (`a.blk.N.ln1.weight`) e não
 * passa por aqui — ele fala com o `Gguf` direto. Esta interface é para o
 * transformer de TEXTO, que é quem pede nomes do HF.
 *
 * O QUE ELA NÃO FAZ
 * -----------------
 * Não quantiza, não escreve, não conhece arquivo. Uma implementação pode
 * materializar os pesos em RAM (Safetensors) ou desquantizar sob demanda
 * (PesosGguf); a interface não tem opinião, e é essa indiferença que permite
 * trocar uma pela outra.
 *
 * BSL 1.1 | pay@winnex.ai | (c) Winnex Brasil Soluções Empresariais LTDA-ME
 */
#ifndef WINNEX_NANO_PESOS_HPP
#define WINNEX_NANO_PESOS_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace winnex_nano {

// O que o motor precisa saber de um tensor: o nome e a forma.
//
// A FORMA, AQUI, JÁ ESTÁ NA ORDEM DO MOTOR — [linhas, colunas], que é a do
// safetensors e a que o `forward.cpp` assume ao ler `shape[0]` como número de
// linhas. O GGUF grava o inverso ([colunas, linhas]) e a implementação de lá
// converte; a interface não expõe a diferença, porque um consumidor que a
// visse teria de saber de onde o tensor veio — que é o acoplamento que esta
// classe existe para remover.
struct FormaTensor {
    std::string nome;
    std::vector<int64_t> shape;
};

// A interface. Quatro métodos, um membro.
//
// Não é virtual-by-SFINAE por virtude: são dois ou três implementadores, e uma
// vtable num caminho que roda 36 vezes por camada é ruído comparado ao
// `dense_matmul` de 896×896 que vem depois de cada chamada.
class Pesos {
public:
    virtual ~Pesos() = default;

    // Existe um tensor com este nome (no vocabulário do MOTOR — o do HF).
    virtual bool has(const std::string& nome) const = 0;

    // O tensor. Só `.shape` é consumido pelo motor hoje; o resto existe para
    // que a implementação não precise de um segundo tipo de retorno.
    //
    // NOME: `pesos_de`, e não `get`. A razão é prática e foi um erro de
    // compilação antes de ser uma decisão: o `Safetensors` já tem
    // `get(nome) -> const SafeTensor&`, e C++ não sobrecarrega por tipo de
    // retorno. Chamar a interface de `get` deixava a classe abstrata e quebrava
    // o `Safetensors::view()`. Um nome próprio resolve sem tocar no leitor que
    // está em produção.
    virtual FormaTensor pesos_de(const std::string& nome) const = 0;

    // Os números em f32, desquantizando se o formato guardado não for f32.
    virtual std::vector<float> to_float_interface(const FormaTensor& t) const = 0;

    // Linhas [inicio, inicio+n) de um tensor 2D, sem materializar o resto.
    // É o que impede o `lm_head` de 2,18 GB de ser carregado para pegar uma
    // linha (o comentário do `forward.cpp` registra a medição).
    virtual std::vector<float> read_rows_interface(const FormaTensor& t, int inicio, int n) const = 0;

    // ── O ATALHO INT8, QUANDO O ARQUIVO JÁ ESTÁ EM INT8 (§199) ─────────
    //
    // MEDIDO 2026-12-02, WebWorld-14B (14,78 GB .wnxf, tudo INT8 exceto normas
    // e o embedding): prefill de 9 tokens em 99,4 s, dos quais
    //
    //     load=88736 ms   mlp=6875 ms   proj=1965 ms   oproj=686 ms
    //
    // isto é, 89,3% do tempo era `load_layer` fazendo INT8 -> f32 -> INT8. O
    // `.wnxf` guarda exatamente o quantizado que o `dense_matmul_int8` quer, e
    // o motor desfazia e refazia a mesma conta a cada token, 40 camadas x 7
    // projeções.
    //
    // Este método é OPCIONAL e tem implementação padrão que devolve falso: um
    // `Pesos` que não guarda INT8 (`Safetensors`, `PesosGguf`) apenas não
    // responde, e o motor cai no caminho de sempre. A interface não ganha uma
    // obrigação nova; ganha a possibilidade de evitar a conversão quando o
    // formato já pagou por ela.
    //
    // O RETORNO É EMPRESTADO, e com razão: no `.wnxf` o payload é um `mmap`, e
    // copiar 71 MB por projeção por token seria trocar a conversão por uma
    // cópia. O ponteiro vale enquanto a implementação viver.
    struct Int8Emprestado {
        const int8_t* q = nullptr;       // out_dim linhas de in_dim valores
        const float* escalas = nullptr;  // uma por linha, out_dim
        int out_dim = 0;
        int in_dim = 0;
        bool linha_continua = true;      // `q` já está como [out][in]
        explicit operator bool() const { return q != nullptr; }
    };
    virtual Int8Emprestado int8_emprestado(const std::string& /*nome*/) const {
        return {};
    }

    // A versão copiada para [out][in], que é o layout do `dense_matmul_int8`.
    // Separada de `int8_emprestado` porque o custo é diferente da consulta: a
    // consulta é aritmética de ponteiro, esta aloca e move a matriz inteira.
    // Quem chama uma vez por camada não quer pagar pela outra.
    virtual std::vector<int8_t> int8_transposto(const std::string& /*nome*/) const {
        return {};
    }

    // Conveniências que toda implementação teria de repetir de qualquer forma.
    std::vector<float> to_float(const std::string& nome) const {
        return to_float_interface(pesos_de(nome));
    }
    std::vector<float> read_rows(const std::string& nome, int inicio, int n) const {
        return read_rows_interface(pesos_de(nome), inicio, n);
    }
};

}  // namespace winnex_nano

#endif  // WINNEX_NANO_PESOS_HPP
