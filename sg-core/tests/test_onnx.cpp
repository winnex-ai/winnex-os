// test_onnx.cpp — o leitor e o executor de ONNX, contra o ONNX Runtime, nos
// GRAFOS REAIS do OCRia (§150).
//
// O QUE ESTE TESTE PROVA, E POR QUE ELE É O QUE IMPORTA
// ----------------------------------------------------
// Não compara a minha implementação com ela mesma: compara a saída de um grafo
// EXECUTADO PELO `sg-core` com a saída do MESMO grafo executado pelo
// onnxruntime. Se um operador estiver errado, o números divergem e o teste diz
// qual camada.
//
// O gabarito é um arquivo `.npy` convertido para texto ao lado dos modelos, em
// `/tmp/ocria/gold/`. Quando ele não existe, o teste AVISA e não conta como
// sucesso — um teste que passa por falta de entrada é o §112.5 de novo.
//
// A ENTRADA É FIXA, gerada com `np.random.seed`, para que o gabarito seja
// reproduzível sem depender de numpy no runtime do sg-core.

#include "winnex_nano/onnx.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int falhas = 0;
int executados = 0;

void ok(const std::string& nome) { std::printf("  [PASS] %s\n", nome.c_str()); }
void falha(const std::string& nome, const std::string& detalhe) {
    ++falhas;
    std::printf("  [FAIL] %s — %s\n", nome.c_str(), detalhe.c_str());
}
void checa(const std::string& nome, bool cond, const std::string& detalhe = "") {
    if (cond) ok(nome); else falha(nome, detalhe);
}
void aviso(const std::string& nome) {
    std::printf("  [SKIP] %s\n", nome.c_str());
}

std::string ler_texto(const std::string& p) {
    std::ifstream in(p);
    if (!in) return "";
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// Lê um gabarito em texto: uma linha por tensor de entrada, seguida de linhas
// "saida_nome v0 v1 ..." para cada saída.
struct Gabarito {
    std::vector<float> entrada;
    std::vector<int> forma_entrada;
    std::vector<std::pair<std::string, std::vector<float>>> saidas;
    bool vazio() const { return entrada.empty() || saidas.empty(); }
};

// O FORMATO DO GABARITO, e a armadilha que ele já custou uma depuração:
//
//   forma 1 3 256 256        <-- INTEIROS, não floats
//   entrada <valores float>
//   <nome_saida> <valores float>
//
// Ler a linha "forma" com `stof` devolve 1, 3, 256, 256 — que PARECE certo — e
// funciona por acidente. O defeito aparece na linha "entrada": o parser pulava
// o primeiro token errado e a entrada ficava vazia, o grafo recebia um tensor
// de 0 elementos e o executor lia fora do vetor. Um `stof` que aceita a linha
// errada é o tipo de tolerância que esconde o problema em vez de nomeá-lo.
Gabarito ler_gabarito(const std::string& p) {
    Gabarito g;
    std::ifstream in(p);
    if (!in) return g;
    std::string linha;
    while (std::getline(in, linha)) {
        if (linha.empty() || linha[0] == '#') continue;
        std::istringstream s(linha);
        std::string cabeca;
        s >> cabeca;
        if (cabeca == "forma") {
            int d = 0;
            while (s >> d) g.forma_entrada.push_back(d);
        } else {
            std::vector<float> valores;
            float v = 0.0f;
            while (s >> v) valores.push_back(v);
            if (cabeca == "entrada") g.entrada = valores;
            else g.saidas.emplace_back(cabeca, valores);
        }
    }
    return g;
}

void testar_grafo(const std::string& nome, const std::string& caminho_onnx,
                  const std::string& caminho_gold) {
    if (caminho_onnx.empty() || !std::ifstream(caminho_onnx).good()) {
        aviso(nome + ": modelo ausente em " + caminho_onnx);
        return;
    }
    const Gabarito gold = ler_gabarito(caminho_gold);
    if (gold.vazio()) {
        aviso(nome + ": gabarito ausente em " + caminho_gold +
                          " — sem ele o teste nao mede nada, e nao conta como passa");
        return;
    }

    winnex_nano::OnnxGrafo grafo = [&]() {
        try {
            return winnex_nano::OnnxGrafo(caminho_onnx);
        } catch (const std::exception& e) {
            falha(nome + ": o LEITOR nao abriu o modelo", e.what());
            throw;
        }
    }();
    ++executados;
    std::printf("  %s: %zu nos, %zu tipos de operador\n", nome.c_str(), grafo.n_nos(),
                grafo.tipos_de_operador().size());
    {
        std::string tipos;
        for (const auto& t : grafo.tipos_de_operador()) tipos += t + " ";
        std::printf("       ops: %s\n", tipos.c_str());
    }

    winnex_nano::OnnxGrafo::Mapa entrada;
    if (!gold.forma_entrada.empty()) {
        winnex_nano::OnnxTensor t;
        for (int d : gold.forma_entrada) t.dims.push_back(d);
        t.f32 = gold.entrada;
        entrada[grafo.entradas().empty() ? "x" : grafo.entradas()[0]] = t;
    }

    winnex_nano::OnnxGrafo::Mapa saida;
    try {
        saida = grafo.executar(entrada);
    } catch (const std::exception& e) {
        falha(nome + ": execucao levantou", e.what());
        return;
    }

    for (const auto& [nome_saida, esperado] : gold.saidas) {
        auto it = saida.find(nome_saida);
        if (it == saida.end()) {
            falha(nome + "/" + nome_saida, "o grafo nao produziu essa saida");
            continue;
        }
        const auto& obtido = it->second.f32;
        if (obtido.size() != esperado.size()) {
            falha(nome + "/" + nome_saida,
                  "tamanho " + std::to_string(obtido.size()) + " != " + std::to_string(esperado.size()));
            continue;
        }
        // Tolerância 1e-3 RELATIVA e absoluta: o sg-core acumula em f32 na
        // mesma ordem do grafo, mas não na mesma microarquitetura.
        double pior = 0.0;
        std::size_t onde = 0;
        for (std::size_t i = 0; i < obtido.size(); ++i) {
            const double dif = std::fabs(static_cast<double>(obtido[i]) - static_cast<double>(esperado[i]));
            const double rel = dif / (1.0 + std::fabs(static_cast<double>(esperado[i])));
            if (rel > pior) { pior = rel; onde = i; }
        }
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "pior desvio relativo %.3e no indice %zu (obtido %.6f, esperado %.6f)",
                      pior, onde, static_cast<double>(obtido[onde]),
                      static_cast<double>(esperado[onde]));
        checa(nome + "/" + nome_saida + " == onnxruntime", pior < 1e-3, buf);
    }
}

}  // namespace

int main(int argc, char** argv) {
    // Cada grafo é isolado: um modelo que o leitor não abre não pode impedir a
    // comparação dos outros.

    const std::string dir = argc > 1 ? argv[1] : "/tmp/ocria";
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("test_onnx — executor nativo contra onnxruntime, nos grafos reais\n");
    std::printf("modelos em: %s\n\n", dir.c_str());

    const std::pair<const char*, const char*> casos[] = {
        {"det", "/det.onnx"}, {"router", "/router.onnx"},
        {"rec_latin", "/rec_latin.onnx"}, {"rec_world", "/rec_world.onnx"},
        {"rec_rtl", "/rec_rtl.onnx"}, {"rec_cjk", "/rec_cjk.onnx"}};
    for (const auto& [nome, arq] : casos) {
        try {
            testar_grafo(nome, dir + arq, dir + "/gold/" + nome + ".gold");
        } catch (const std::exception&) {
            // já reportado por `falha`; segue para o próximo modelo
        }
    }

    std::printf("\n%d grafo(s) comparado(s)\n", executados);
    if (executados == 0) {
        std::printf("NADA FOI COMPARADO — os modelos ou os gabaritos nao estao em %s\n", dir.c_str());
        return 77;   // SKIP do CTest: ausencia de entrada nao e sucesso
    }
    std::printf(falhas == 0 ? "PASSED\n" : "FAILED (%d)\n", falhas);
    return falhas == 0 ? 0 : 1;
}
