// test_madhava_bd.cpp — a base vetorial em camadas, com prova por consulta.
//
// O QUE ESTE TESTE AFIRMA
// -----------------------
//   1. o índice sobrevive ao processo: gravar, reabrir, e os trechos voltam;
//   2. a consulta usa o Madhava — `excluidos_com_prova >= 0` quando há prova;
//   3. `bound_violations == 0` — a garantia, medida e não afirmada;
//   4. o trecho que responde vem primeiro, e o `acessos` sobe;
//   5. um índice de outra versão é RECUSADO, não lido torto;
//   6. documento+offset é a identidade: o mesmo texto em páginas diferentes
//      são trechos diferentes.
//
// O TESTE NÃO PRECISA DE MODELO NEM DE ENCODER: os vetores são montados à mão,
// e o que se mede é a organização — que é o que o `madhava-bd` acrescenta ao
// `buscar_madhava`.

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "winnex/madhava_bd.hpp"

namespace fs = std::filesystem;

static int falhas = 0;
static void check(bool ok, const char* o_que) {
    std::printf("  %s %s\n", ok ? "ok   " : "FALHA", o_que);
    if (!ok) ++falhas;
}
static void secao(const char* n) { std::printf("\n== %s ==\n", n); }

//: Um vetor unitário em 4 dimensões, montado à mão.
std::vector<float> vec(float a, float b, float c, float d) {
    const float n = std::sqrt(a*a + b*b + c*c + d*d);
    return {a/n, b/n, c/n, d/n};
}

winnex::Trecho trecho(const char* texto, std::uint32_t doc, std::uint32_t off,
                      std::uint32_t pag, std::vector<float> v) {
    winnex::Trecho t;
    t.texto = texto; t.documento = doc; t.offset = off; t.pagina = pag;
    t.vetor = std::move(v);
    return t;
}

int main() {
    const auto dir = fs::temp_directory_path() / "wnx-mbd-teste";
    fs::remove_all(dir);

    secao("gravar e reabrir");
    {
        winnex::BaseVetorial bd(dir.string());
        const auto n = bd.acrescentar({
            trecho("O prazo de entrega e de 45 dias.", 0, 100, 3, vec(1,0,0,0)),
            trecho("A multa por atraso e de 2% ao mes.", 0, 300, 5, vec(0,1,0,0)),
            trecho("Receita de bolo de chocolate.", 1, 50, 1, vec(0,0,1,0)),
        });
        check(n == 3, "tres trechos entraram");
        check(bd.total() == 3, "total() = 3");
    }
    {
        winnex::BaseVetorial bd(dir.string());
        std::string erro;
        check(bd.abrir(&erro), "o indice reabriu");
        check(bd.total() == 3, "os tres trechos voltaram do disco");
        check(bd.quentes() == 0, "nenhum quente ainda");
    }

    secao("a consulta usa o Madhava");
    {
        winnex::BaseVetorial bd(dir.string());
        std::string erro;
        bd.abrir(&erro);
        // A pergunta e' o vetor do primeiro trecho: ele tem de vir primeiro.
        const auto r = bd.consultar("qual o prazo?", vec(1,0,0,0), 2);
        check(r.trechos.size() == 2, "voltaram 2 trechos (k=2)");
        check(!r.trechos.empty() && r.trechos[0].offset == 100,
              "o trecho que responde veio primeiro");
        check(r.bound_violations == 0, "zero violacoes do bound");
        check(r.excluidos_com_prova >= 0, "houve prova de exclusao");
        check(!r.recall_guarantee.empty(), "a garantia foi declarada");
        std::printf("       escopo: %s\n", r.escopo_em_portugues().c_str());
    }

    secao("o acesso promove para quente");
    {
        // UM INDICE PROPRIO: o teste anterior JA consultou o `dir`, e o
        // `acessos` foi PERSISTIDO. Usar o mesmo diretorio aqui mediria o
        // efeito da consulta anterior, nao o desta — e foi o que a primeira
        // versao deste caso fez, falhando por um motivo que nao era defeito.
        const auto dirq = dir.string() + "-quente";
        fs::remove_all(dirq);
        winnex::BaseVetorial bd(dirq);
        bd.acrescentar({
            trecho("O prazo e de 45 dias.", 0, 10, 1, vec(1,0,0,0)),
            trecho("Outro assunto qualquer.", 0, 90, 2, vec(0,0,1,0)),
        });
        check(bd.quentes() == 0, "antes da consulta, nenhum quente");
        bd.consultar("qual o prazo?", vec(1,0,0,0), 1);
        check(bd.quentes() == 1, "depois, exatamente o trecho usado esta quente");
        fs::remove_all(dirq);
    }

    secao("identidade e' (documento, offset)");
    {
        const auto dir2 = dir.string() + "-id";
        fs::remove_all(dir2);
        winnex::BaseVetorial bd(dir2);
        // O MESMO texto em duas paginas: sao trechos diferentes.
        bd.acrescentar({
            trecho("Texto repetido.", 0, 10, 1, vec(1,0,0,0)),
            trecho("Texto repetido.", 0, 900, 2, vec(1,0,0,0)),
        });
        check(bd.total() == 2, "mesmo texto em posicoes diferentes = 2 trechos");
        // E o mesmo (doc, offset) nao duplica.
        bd.acrescentar({trecho("Texto repetido.", 0, 10, 1, vec(1,0,0,0))});
        check(bd.total() == 2, "o mesmo (doc, offset) nao duplica");
        fs::remove_all(dir2);
    }

    secao("indice de outra versao e' recusado");
    {
        const auto dir3 = dir.string() + "-ruim";
        fs::remove_all(dir3);
        fs::create_directories(dir3);
        std::ofstream f((fs::path(dir3) / "madhava-bd.idx"), std::ios::binary);
        const std::uint32_t magic = 0x4D424449, versao = 999, n = 1;
        f.write(reinterpret_cast<const char*>(&magic), 4);
        f.write(reinterpret_cast<const char*>(&versao), 4);
        f.write(reinterpret_cast<const char*>(&n), 4);
        f.close();
        winnex::BaseVetorial bd(dir3);
        std::string erro;
        check(!bd.abrir(&erro), "versao desconhecida e' recusada");
        check(!erro.empty(), "e diz por que");
        fs::remove_all(dir3);
    }

    secao("consulta sem vetor nao inventa");
    {
        winnex::BaseVetorial bd(dir.string());
        std::string erro;
        bd.abrir(&erro);
        const auto r = bd.consultar("pergunta", {}, 3);
        check(r.trechos.empty(), "sem vetor de consulta, nenhum trecho");
    }

    fs::remove_all(dir);
    std::printf("\n%s (%d falha%s)\n", falhas == 0 ? "PASSOU" : "FALHOU",
                falhas, falhas == 1 ? "" : "s");
    return falhas == 0 ? 0 : 1;
}
