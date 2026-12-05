/**
 * onnx.hpp — leitor nativo de grafos ONNX e executor do subconjunto que o OCR
 * usa (§150).
 *
 * POR QUE ESTE ARQUIVO EXISTE
 * ---------------------------
 * O OCR nativo do `sg-core` não pode depender de ONNX Runtime: o `run.py` da
 * árvore já registra que o que não migra é dependência de terceiro no caminho
 * crítico, e o corte do llama.cpp foi feito exatamente por isso. Os modelos do
 * OCRia-nano-1 vêm em ONNX, então o `sg-core` precisa LER ONNX.
 *
 * O ESCOPO É MEDIDO, NÃO SUPOSTO
 * ------------------------------
 * `onnx.load(...).graph.node` nos três primeiros modelos do OCRia:
 *
 *   det.onnx      109 nós,  9 tipos: Conv Relu Sigmoid Resize ReduceSum
 *                                   Concat Add Mul Constant
 *   router.onnx    40 nós,  9 tipos: Conv Relu Gemm ReduceMax ReduceMean
 *                                   Concat Add Squeeze Constant
 *   rec_latin.onnx 189 nós, 12 tipos: Conv Add QuantizeLinear
 *                                   DequantizeLinear ReduceLogSumExp ReduceMax
 *                                   ArgMax Sub Exp Squeeze Constant + 1
 *
 * O `tablenet.onnx` (1.092 nós, MatMul/Softmax/GridSample) fica FORA: o pedido
 * disse "linha basta", e portar atenção de grafo seria outra peça.
 *
 * O QUE ELE NÃO FAZ, E POR QUÊ
 * ----------------------------
 *   - não é um runtime ONNX genérico    executa o grafo, não otimiza
 *   - não faz fusão de nós              a ordem do grafo já é a ordem certa
 *   - não carrega tablenet              fora do escopo declarado
 *   - não usa ONNX Runtime              é o ponto: sem dependência externa
 *
 * A ARMADILHA QUE O PRIMEIRO DIA ENCONTROU
 * ----------------------------------------
 * `Resize` no `det.onnx` é `nearest/floor/asymmetric`, não `linear/half_pixel`.
 * Escrevi a segunda primeiro por ser a que "linear" implica, e o modelo não
 * falhou — devolveu um mapa de calor suave onde o original é blocado. O tipo
 * de nó não basta: os ATRIBUTOS decidem, e eles estão no grafo.
 *
 * BSL 1.1 | pay@winnex.ai | (c) Winnex Brasil Soluções Empresariais LTDA-ME
 */
#ifndef WINNEX_NANO_ONNX_HPP
#define WINNEX_NANO_ONNX_HPP

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace winnex_nano {

// Um valor de atributo do ONNX. Só os tipos que os modelos usam.
struct OnnxAtributo {
    enum class Tipo { INT, FLOAT, STRING, INTS, FLOATS, TENSOR };
    Tipo tipo = Tipo::INT;
    int64_t i = 0;
    float f = 0.0f;
    std::string s;
    std::vector<int64_t> ints;
    std::vector<float> floats;
};

// Um tensor do grafo: ou uma constante (initializer), ou um valor intermediário
// calculado em tempo de execução.
struct OnnxTensor {
    std::vector<int64_t> dims;
    std::vector<float> f32;   // os dados, sempre em f32

    //: O tipo ORIGINAL do arquivo (1=FLOAT, 2=UINT8, 3=INT8, 6=INT32, 7=INT64).
    //
    // O `QuantizeLinear` precisa dele para saber em que intervalo saturar. Sem
    // este campo eu inferia `uint8` de `zero_point > 0` — e um `uint8` com
    // zero_point 0 (que existe no `rec_latin`) era tratado como `int8` com
    // intervalo [-128,127] em vez de [0,255]. O resultado saturado errado
    // atravessa o resto da rede, e a cada bloco o erro cresce até o
    // reconhecedor devolver texto diferente.
    int64_t tipo_origem = 1;

    bool vazio() const { return f32.empty(); }
    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : dims) n *= d;
        return n;
    }
};

struct OnnxNo {
    std::string op;                  // "Conv", "Relu", ...
    std::string nome;
    std::vector<std::string> entradas;
    std::vector<std::string> saidas;
    std::map<std::string, OnnxAtributo> attrs;

    bool tem(const std::string& k) const { return attrs.count(k) > 0; }
    int64_t inteiro(const std::string& k, int64_t padrao = 0) const;
    float flutuante(const std::string& k, float padrao = 0.0f) const;
    std::string texto(const std::string& k, const std::string& padrao = "") const;
    std::vector<int64_t> lista(const std::string& k) const;
};

// Leitor + executor de um grafo ONNX.
class OnnxGrafo {
public:
    explicit OnnxGrafo(const std::string& path);

    const std::string& caminho() const { return caminho_; }
    size_t n_nos() const { return nos_.size(); }
    const std::vector<OnnxNo>& nos() const { return nos_; }

    // Nomes das entradas e saídas declaradas pelo grafo.
    const std::vector<std::string>& entradas() const { return entradas_; }
    const std::vector<std::string>& saidas() const { return saidas_; }

    // O nome de um nó é o endereço: quem chama passa um mapa de tensores de
    // entrada e recebe um mapa de saídas.
    using Mapa = std::map<std::string, OnnxTensor>;

    // Executa o grafo inteiro. `entrada` precisa conter ao menos os nomes de
    // `entradas()`. As constantes (initializers) já estão dentro do grafo.
    //
    // Levanta `std::runtime_error` com o NOME do nó e o OP quando um operador
    // não é suportado — um erro que nomeia o que falta, em vez de um resultado
    // silenciosamente errado.
    Mapa executar(const Mapa& entrada) const;

    // Um tensor constante pelo nome (initializer). Vazio se não existe.
    const OnnxTensor* constante(const std::string& nome) const;

    // Diagnóstico: os tipos de operador usados, ordenados.
    std::vector<std::string> tipos_de_operador() const;

    // Executa UM nó sobre um mapa de tensores, mutando-o.
    //
    // Público porque é o que permite LOCALIZAR uma divergência: sem ele, um
    // erro no meio de 109 nós aparece como "a saída não bate", e descobrir qual
    // nó foi exige instrumentar o executor. Com ele, o teste executa até o nó
    // N e compara o tensor intermediário com o do onnxruntime.
    void executar_um(const size_t indice, Mapa& tensores) const;

private:
    void ler_arquivo(const std::string& path);
    void executar_no(const OnnxNo& no, Mapa& t) const;

    std::string caminho_;
    std::vector<std::string> entradas_;
    std::vector<std::string> saidas_;
    std::vector<OnnxNo> nos_;
    std::map<std::string, OnnxTensor> constantes_;

    // O arquivo inteiro em RAM. Os modelos do OCR são ≤ 17 MB, então o custo
    // de ler tudo é menor que o de um protocolo de mmap para este tamanho.
    std::vector<uint8_t> buf_;
    const uint8_t* f_ = nullptr;
    size_t pos_ = 0;
    size_t len_ = 0;
};

// ── O PIPELINE DO OCR ──────────────────────────────────────────────────────
//
// Monta detector + roteador + reconhecedor a partir dos arquivos `.onnx` e
// produz texto. Separado do `OnnxGrafo` porque a ORQUESTRAÇÃO é do OCR, não do
// formato: quem só quer executar um grafo usa `OnnxGrafo`.
struct ConfigOcrNativo {
    std::string det;        // det.onnx
    std::string router;     // router.onnx
    std::string rec_latin;  // rec_latin.onnx
    std::string rec_world;  // rec_world.onnx
    std::string rec_rtl;    // rec_rtl.onnx
    std::string rec_cjk;    // rec_cjk.onnx
    //: Os `.charset.json` do OCRia: uma LISTA JSON de símbolos, onde o índice
    //: de cada um é o `id` que o reconhecedor devolve. O id 0 é o branco do
    //: CTC; o símbolo em `charset[id]` é o que se escreve.
    std::string charset_latin;
    std::string charset_world;
    std::string charset_rtl;
    std::string charset_cjk;
    float limiar_det = 0.55f;   // det.meta.json
};

struct ResultadoOcrNativo {
    bool ok = false;
    std::string erro;
    std::string texto;
    double confianca = 0.0;   // media dos posteriores por caractere
    int linhas = 0;
    int caracteres = 0;
    double latencia_ms = 0.0;
    //: Quantas execuções de reconhecedor o laço fez, no total.
    //:
    //: O laço roda UM por linha e só cai no caminho de quatro quando a
    //: confiança fica abaixo de `kConfiancaMinima` (0,99). MEDIDO 2026-12-02:
    //: uma página real leva ~29 s, e este número é o que separa "a página tem
    //: muitas linhas" de "o fallback está disparando em todas".
    int reconhecedores = 0;
    //: Quantas linhas caíram no caminho caro dos quatro reconhecedores.
    int linhas_fallback = 0;
};

// Reconhece o texto de uma página em RGB (3 bytes por pixel).
//
// `largura` e `altura` são os da imagem de entrada; o detector cuida da
// resolução interna.
ResultadoOcrNativo ocr_nativo(const ConfigOcrNativo& config,
                              const unsigned char* rgb, int largura, int altura);

// Se os arquivos do modelo existem e o pipeline pode ser montado.
bool ocr_nativo_disponivel(const ConfigOcrNativo& config);

// Do ambiente: WINNEX_OCRIA_DIR (diretório com os .onnx e .charset.json).
ConfigOcrNativo config_ocr_nativo_do_ambiente();

}  // namespace winnex_nano

#endif  // WINNEX_NANO_ONNX_HPP
