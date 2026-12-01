// test_ocr_ops.cpp — as duas operações que o OCR nativo pede, contra o ONNX
// Runtime (§150).
//
// O GABARITO NÃO É TEÓRICO E NÃO É DERIVADO DA MINHA IMPLEMENTAÇÃO. Os valores
// abaixo saíram de um grafo `Resize` mínimo executado pelo onnxruntime 1.23.2,
// com o mesmo atributo que o `det.onnx` real usa:
//
//   NEAREST  entrada [1,1,4,6], saída [1,1,8,12], mode=nearest,
//            nearest_mode=floor, coordinate_transformation_mode=asymmetric
//            -> cada amostra repetida 2x em H e em W
//
//   LINEAR   entrada [1,1,8,8], saída [1,1,4,4], mode=linear,
//            coordinate_transformation_mode=half_pixel
//            -> valores .5, que é a assinatura de (i+0.5)*2-0.5
//
// O caso NEAREST é o que importa de verdade: foi o meu PRIMEIRO erro neste
// trabalho escrever resize bilinear/half_pixel para um grafo que pede
// nearest/asymmetric. A operação errada não falha — devolve um mapa de calor
// suave onde o original é blocado. Este teste é o que impede a repetição.

#include "winnex_nano/tensor_ops.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int falhas = 0;

void ok(const std::string& nome) { std::printf("  [PASS] %s\n", nome.c_str()); }
void falha(const std::string& nome, const std::string& detalhe) {
    ++falhas;
    std::printf("  [FAIL] %s — %s\n", nome.c_str(), detalhe.c_str());
}
void checa(const std::string& nome, bool cond, const std::string& detalhe = "") {
    if (cond) ok(nome); else falha(nome, detalhe);
}

bool perto(const std::vector<float>& a, const std::vector<float>& b, double tol) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])) > tol) return false;
    return true;
}

std::string primeiro_desvio(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size())
        return "tamanho " + std::to_string(a.size()) + " != " + std::to_string(b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])) > 1e-5) {
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                          "indice %zu: obtido %.6f, esperado %.6f (ONNX Runtime)",
                          i, static_cast<double>(a[i]), static_cast<double>(b[i]));
            return buf;
        }
    }
    return "";
}

// ── RESIZE ────────────────────────────────────────────────────────────────

void testar_resize_nearest() {
    // O QUE O det.onnx FAZ: upsampling 2x, nearest/floor/asymmetric.
    std::vector<float> entrada(24);
    for (int i = 0; i < 24; ++i) entrada[i] = static_cast<float>(i);

    const std::vector<float> gabarito = {
        0,0,1,1,2,2,3,3,4,4,5,5,          0,0,1,1,2,2,3,3,4,4,5,5,
        6,6,7,7,8,8,9,9,10,10,11,11,      6,6,7,7,8,8,9,9,10,10,11,11,
        12,12,13,13,14,14,15,15,16,16,17,17,  12,12,13,13,14,14,15,15,16,16,17,17,
        18,18,19,19,20,20,21,21,22,22,23,23,  18,18,19,19,20,20,21,21,22,22,23,23};

    const auto saida = winnex_nano::resize(entrada.data(), 1, 4, 6, 8, 12, 0);
    checa("resize nearest 2x tem o tamanho certo", saida.size() == 96,
          "tamanho " + std::to_string(saida.size()));
    checa("resize nearest 2x == onnxruntime (floor/asymmetric)",
          perto(saida, gabarito, 1e-6), primeiro_desvio(saida, gabarito));

    // E o caso que separa floor de round: escala 1.5 (4 linhas -> 6 linhas).
    //   floor(i*4/6) -> i=0:0  i=1:0  i=2:1  i=3:2  i=4:2  i=5:3
    //   round(i*4/6) -> i=0:0  i=1:1  i=2:1  i=3:2  i=4:3  i=5:3
    // A linha 1 separa as duas: 0 com floor, 1 com round. A linha 0 é 0 nos
    // dois modos e por isso NAO serve de teste — foi o erro da primeira versão
    // deste caso, que falhou contra a implementação correta.
    const auto r15 = winnex_nano::resize(entrada.data(), 1, 4, 6, 6, 9, 0);
    checa("resize nearest escala 1.5 tem o tamanho certo", r15.size() == 54,
          "tamanho " + std::to_string(r15.size()));
    checa("resize nearest escala 1.5 usa floor e nao round",
          r15[0 * 9] == 0.0f && r15[1 * 9] == 0.0f && r15[2 * 9] == 6.0f,
          "linha0/linha1/linha2 = " + std::to_string(r15[0]) + "/" +
              std::to_string(r15[9]) + "/" + std::to_string(r15[18]) +
              " (floor espera 0/0/6, round daria 0/6/6)");
}

void testar_resize_linear() {
    std::vector<float> entrada(64);
    for (int i = 0; i < 64; ++i) entrada[i] = static_cast<float>(i);

    const std::vector<float> gabarito = {
        4.5f, 6.5f, 8.5f, 10.5f,   20.5f, 22.5f, 24.5f, 26.5f,
        36.5f, 38.5f, 40.5f, 42.5f, 52.5f, 54.5f, 56.5f, 58.5f};

    const auto saida = winnex_nano::resize(entrada.data(), 1, 8, 8, 4, 4, 1);
    checa("resize linear half_pixel == onnxruntime",
          perto(saida, gabarito, 1e-5), primeiro_desvio(saida, gabarito));
}

void testar_resize_bordas() {
    // Entrada degenerada: um canal, um pixel. Não pode ler fora do vetor.
    const float um = 7.0f;
    const auto s = winnex_nano::resize(&um, 1, 1, 1, 3, 3, 0);
    checa("resize de 1x1 para 3x3 nao le fora do vetor",
          s.size() == 9 && s[0] == 7.0f && s[8] == 7.0f, "esperado 9 valores iguais");

    // Argumentos invalidos devolvem vazio, nao lixo.
    const auto vazio = winnex_nano::resize(nullptr, 1, 4, 4, 2, 2, 0);
    checa("resize sem entrada devolve vazio", vazio.empty(), "devolveu " + std::to_string(vazio.size()));
    const auto zero = winnex_nano::resize(&um, 0, 4, 4, 2, 2, 0);
    checa("resize com C=0 devolve vazio", zero.empty(), "devolveu " + std::to_string(zero.size()));
}

// ── DESQUANTIZAÇÃO ────────────────────────────────────────────────────────

void testar_desquantizar() {
    // Forma [3, 2]: eixo 0, uma escala por canal de saida, passo 2.
    const int forma[2] = {3, 2};
    const int8_t x[6] = {0, 10, 0, -10, 0, 20};
    const float escala[3] = {0.5f, 2.0f, 0.25f};
    const int8_t zp[3] = {0, 0, 4};

    float y[6] = {0, 0, 0, 0, 0, 0};
    winnex_nano::desquantizar_int8_por_eixo(y, x, escala, zp, 6, forma, 2, 0);

    checa("desquantizar eixo 0, canal 0: (0,10)*0.5",
          y[0] == 0.0f && y[1] == 5.0f, "obtido " + std::to_string(y[0]) + "," + std::to_string(y[1]));
    checa("desquantizar eixo 0, canal 1: (0,-10)*2.0",
          y[2] == 0.0f && y[3] == -20.0f, "obtido " + std::to_string(y[2]) + "," + std::to_string(y[3]));
    checa("desquantizar eixo 0, canal 2 aplica o zero_point 4: (0-4,20-4)*0.25",
          y[4] == -1.0f && y[5] == 4.0f, "obtido " + std::to_string(y[4]) + "," + std::to_string(y[5]));

    // O eixo errado dá outro resultado: é o que este teste existe para impedir.
    float z[6] = {0, 0, 0, 0, 0, 0};
    winnex_nano::desquantizar_int8_por_eixo(z, x, escala, zp, 6, forma, 2, 1);
    bool difere = false;
    for (int i = 0; i < 6; ++i) if (z[i] != y[i]) difere = true;
    checa("o eixo 1 produz resultado diferente do eixo 0", difere,
          "eixo trocado deu o mesmo resultado, o teste nao distingue");

    // zero_point nulo = o caso simetrico.
    float w[6] = {0, 0, 0, 0, 0, 0};
    winnex_nano::desquantizar_int8_por_eixo(w, x, escala, nullptr, 6, forma, 2, 0);
    checa("zero_point nulo nao subtrai nada", w[1] == 5.0f && w[5] == 5.0f,
          "obtido " + std::to_string(w[5]));

    // Forma invalida devolve sem escrever.
    float m[3] = {1.0f, 1.0f, 1.0f};
    winnex_nano::desquantizar_int8_por_eixo(m, x, escala, zp, 3, nullptr, 2, 0);
    checa("forma nula nao escreve nada", m[0] == 1.0f && m[2] == 1.0f, "escreveu onde nao devia");
}

}  // namespace

int main() {
    std::printf("test_ocr_ops — operacoes do OCR nativo contra o ONNX Runtime\n");
    testar_resize_nearest();
    testar_resize_linear();
    testar_resize_bordas();
    testar_desquantizar();
    std::printf(falhas == 0 ? "\nPASSED\n" : "\nFAILED (%d)\n", falhas);
    return falhas == 0 ? 0 : 1;
}
