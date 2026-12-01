// onnx.cpp — leitor de grafos ONNX e executor do subconjunto do OCR (§150).
//
// O FORMATO, E O QUE ELE OBRIGA
// ----------------------------
// Um ONNX é um protobuf. A árvore não tem uma biblioteca de protobuf e não vai
// ganhar uma: o que está aqui é um decodificador de wire format escrito à mão,
// que lê os campos que o formato usa e IGNORA o resto pulando pelo `length`.
// Ignorar em vez de recusar é o que permite abrir um modelo novo sem reescrever
// o leitor — e é seguro porque o wire format diz o comprimento de cada campo.
//
// O QUE ESTE ARQUIVO É, E O QUE NÃO É
// -----------------------------------
// É um executor de grafo: faz o que os nós dizem, na ordem do arquivo. Não
// otimiza, não funde nós, não reordena. Para três grafos de 109/40/189 nós num
// caminho de 277 ms, otimização de grafo não é o gargalo — e um otimizador sem
// teste de equivalência é onde um executor deste tipo erra calado.
//
// A LIÇÃO DO PRIMEIRO DIA, QUE ESTÁ NO CÓDIGO
// ------------------------------------------
// `Resize` no `det.onnx` é `nearest/floor/asymmetric`. Escrevi `linear/
// half_pixel` primeiro porque é o que `mode` costuma ser. O modelo não falhou:
// devolveu um mapa suave onde o original é blocado. Por isso o executor LÊ os
// atributos e os repassa; nada aqui adivinha o que o grafo quer.
//
// BSL 1.1 | pay@winnex.ai

#include "winnex_nano/onnx.hpp"

#include "winnex_nano/tensor_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>

namespace winnex_nano {

namespace {

//: O OPERADOR RESIZE, DO ONNX — e o modo vem do GRAFO (§177.51).
//:
//: MEDIDO 2026-12-01: o `onnx.cpp` chamava esta função nas linhas 845 e 847 e
//: ela não existia em lugar nenhum da árvore. O arquivo nunca compilou, e com
//: ele o `ocr_nativo.cpp` que o usa.
//:
//: `linear == 0` -> NEAREST com alinhamento assimétrico, que é o que o
//: `det.onnx` usa nas dez instâncias (o próprio arquivo documenta):
//:   fora(i) = entra(piso(i * entrada / saída))
//:
//: `linear == 1` -> INTERPOLAÇÃO BILINEAR com half-pixel, a convenção do
//: ONNX quando `coordinate_transformation_mode` é `half_pixel`:
//:   x = (i + 0.5) * entrada / saída - 0.5
//:
//: As duas mapeiam PIXEL A PIXEL em `[C, H, W]`. Um desalinhamento aqui não
//: estoura: a imagem chega à detecção deslocada, e as caixas saem no lugar
//: errado — que é a classe de defeito que o `test_ocr_ops` compara contra o
//: onnxruntime para pegar.
static std::vector<float> resize(const float* x, int C, int H, int W,
                                 int H_out, int W_out, int linear) {
    std::vector<float> out((size_t)C * (size_t)H_out * (size_t)W_out, 0.0f);
    if (!x || C <= 0 || H <= 0 || W <= 0 || H_out <= 0 || W_out <= 0) return out;

    auto pega = [&](int c, int h, int w) -> float {
        if (h < 0) h = 0;
        if (h >= H) h = H - 1;
        if (w < 0) w = 0;
        if (w >= W) w = W - 1;
        return x[((size_t)c * (size_t)H + (size_t)h) * (size_t)W + (size_t)w];
    };

    for (int c = 0; c < C; ++c) {
        for (int oh = 0; oh < H_out; ++oh) {
            for (int ow = 0; ow < W_out; ++ow) {
                float v;
                if (!linear) {
                    const int ih = (int)std::floor((double)oh * H / H_out);
                    const int iw = (int)std::floor((double)ow * W / W_out);
                    v = pega(c, ih, iw);
                } else {
                    const double y = (oh + 0.5) * H / H_out - 0.5;
                    const double z = (ow + 0.5) * W / W_out - 0.5;
                    const int y0 = (int)std::floor(y), z0 = (int)std::floor(z);
                    const float fy = (float)(y - y0), fz = (float)(z - z0);
                    const float a = pega(c, y0, z0), b = pega(c, y0, z0 + 1);
                    const float d = pega(c, y0 + 1, z0), e = pega(c, y0 + 1, z0 + 1);
                    v = (1 - fy) * ((1 - fz) * a + fz * b) + fy * ((1 - fz) * d + fz * e);
                }
                out[((size_t)c * (size_t)H_out + (size_t)oh) * (size_t)W_out + (size_t)ow] = v;
            }
        }
    }
    return out;
}

// ── WIRE FORMAT DO PROTOBUF ────────────────────────────────────────────────
//
// Sete tipos: 0=varint, 1=64bit, 2=length, 5=32bit. Os outros (3,4) estão
// obsoletos e nenhum exportador do ONNX os emite.
enum Wire { VARINT = 0, I64 = 1, LEN = 2, I32 = 5 };

struct Leitor {
    const uint8_t* f;
    size_t pos;
    size_t len;

    bool acabou() const { return pos >= len; }
    uint8_t byte() {
        if (pos >= len) throw std::runtime_error("onnx: leitura passou do fim");
        return f[pos++];
    }
    uint64_t varint() {
        uint64_t v = 0;
        int shift = 0;
        while (true) {
            const uint8_t b = byte();
            v |= static_cast<uint64_t>(b & 0x7F) << shift;
            if ((b & 0x80) == 0) break;
            shift += 7;
            if (shift > 63) throw std::runtime_error("onnx: varint longo demais");
        }
        return v;
    }
    // Lê a chave e devolve (campo, wire). Campos com wire 3/4 não existem nos
    // modelos medidos; recusar nomeia o problema em vez de desalinhar.
    std::pair<uint32_t, Wire> chave() {
        const uint64_t k = varint();
        const uint32_t campo = static_cast<uint32_t>(k >> 3);
        const uint32_t w = static_cast<uint32_t>(k & 7);
        // Wire 3 (SGROUP) e 4 (EGROUP) sao o grupo protobuf obsoleto. O ONNX
        // nao os emite, mas um campo desconhecido com esses wire types pode
        // aparecer em arquivo de exportador novo — e recusar o arquivo inteiro
        // por causa de um campo que nao se usa seria pior que pulá-lo.
        if (w == 3 || w == 4) return {campo, static_cast<Wire>(w)};
        // Wire type desconhecido: pular é melhor que recusar o arquivo por
        // causa de um campo que este leitor não usa. O risco de pular errado
        // é um desalinhamento que aparece no primeiro tensor lido — e aí a
        // mensagem nomeia o campo, não "wire type 6".
        if (w != VARINT && w != I64 && w != LEN && w != I32) return {campo, static_cast<Wire>(255)};
        return {campo, static_cast<Wire>(w)};
    }
    float f32() {
        float v;
        std::memcpy(&v, f + pos, 4);
        pos += 4;
        return v;
    }
    double f64() {
        double v;
        std::memcpy(&v, f + pos, 8);
        pos += 8;
        return v;
    }
    // Pula um campo pelo comprimento — é o que deixa o leitor tolerante a
    // campos que não conhece.
    void pular(Wire w) {
        switch (w) {
            case VARINT: varint(); break;
            case I64:    pos += 8; break;
            case I32:    pos += 4; break;
            case LEN: {
                const uint64_t n = varint();
                if (pos + n > len)
                    throw std::runtime_error("onnx: campo LEN de " + std::to_string(n) +
                                             " bytes passa do fim (pos " + std::to_string(pos) +
                                             " de " + std::to_string(len) +
                                             ") — o parser desalinhou antes deste ponto");
                pos += n;
                break;
            }
            case 3: case 4: break;   // grupo obsoleto: o que se pula e o marcador
            default: return;         // wire desconhecido: para de ler este escopo
        }
        if (pos > len) throw std::runtime_error("onnx: campo declarado maior que o arquivo");
    }
    std::string texto_de_len() {
        const uint64_t n = varint();
        if (pos + n > len) throw std::runtime_error("onnx: string passou do fim");
        std::string s(reinterpret_cast<const char*>(f + pos), n);
        pos += n;
        return s;
    }
};

// DataType do ONNX: 1=FLOAT, 2=UINT8, 3=INT8, 6=INT32, 7=INT64, 10=FLOAT16 ...
int64_t g_data_type = 1;
std::vector<int64_t> g_dims;
std::vector<uint8_t> g_raw;
std::vector<float> g_float_data;
std::vector<int64_t> g_int64_data;
std::vector<int32_t> g_int32_data;
std::string g_str_data;

// TensorProto -> OnnxTensor em f32.
//
// OS TIPOS QUE OS MODELOS DO OCRIA USAM, medidos em `initializer[i].data_type`:
//
//   1  FLOAT     os pesos do det e do router
//   2  UINT8     zero_point dos nós QDQ do rec
//   3  INT8      os pesos quantizados do rec (raw_data)
//   6  INT32     o bias quantizado do rec (int32_data, packed varint)
//   7  INT64     `sizes` do Resize e alguns `shape`
//
// Guardar tudo em f32 é deliberado: o executor não faz aritmética inteira,
// ele desquantiza no nó e segue. Um runtime que tentasse manter int8 entre
// nós precisaria das mesmas regras de arredondamento do ONNX, e não é o que
// este caminho mede.
OnnxTensor tensor_de_proto(int64_t dt, const std::vector<int64_t>& dims,
                           const std::vector<uint8_t>& raw,
                           const std::vector<float>& float_data,
                           const std::vector<int64_t>& int64_data,
                           const std::vector<int64_t>& int32_data) {
    OnnxTensor t;
    t.dims = dims;
    t.tipo_origem = dt;
    int64_t n = 1;
    for (int64_t d : dims) n *= d;
    if (n <= 0) n = 0;
    const size_t alvo = static_cast<size_t>(n);

    auto preencher_de_int = [&](const std::vector<int64_t>& v) {
        t.f32.resize(alvo);
        for (size_t i = 0; i < alvo; ++i)
            t.f32[i] = i < v.size() ? static_cast<float>(v[i]) : 0.0f;
    };

    switch (dt) {
        case 1:  // FLOAT
            if (!raw.empty()) {
                const size_t k = std::min(raw.size() / 4, alvo);
                t.f32.resize(k);
                std::memcpy(t.f32.data(), raw.data(), k * 4);
            } else {
                t.f32 = float_data;
                t.f32.resize(alvo, 0.0f);
            }
            break;
        case 6:  // INT32
            // DUAS FORMAS, MEDIDAS: o `bias` do rec_latin vem em `raw_data`
            // (campo 9, little-endian de 4 bytes), não em `int32_data`. O parser
            // original só olhava o campo 7, e um tensor cujo dado está no 9
            // ficava com 792 ZEROS — sem erro, sem aviso, e deslocando a saída.
            if (!raw.empty() && raw.size() >= 4) {
                const size_t k = std::min(raw.size() / 4, alvo ? alvo : raw.size() / 4);
                t.f32.resize(k);
                for (size_t i = 0; i < k; ++i) {
                    int32_t v;
                    std::memcpy(&v, raw.data() + i * 4, 4);
                    t.f32[i] = static_cast<float>(v);
                }
            } else {
                preencher_de_int(int32_data);
            }
            break;
        case 7:  // INT64
            if (!raw.empty()) {
                const size_t k = std::min(raw.size() / 8, alvo);
                t.f32.resize(k);
                for (size_t i = 0; i < k; ++i) {
                    int64_t v;
                    std::memcpy(&v, raw.data() + i * 8, 8);
                    t.f32[i] = static_cast<float>(v);
                }
            } else {
                preencher_de_int(int64_data);
            }
            break;
        case 3:  // INT8 — os pesos QDQ
            if (!raw.empty()) {
                t.f32.resize(raw.size());
                for (size_t i = 0; i < raw.size(); ++i)
                    t.f32[i] = static_cast<float>(static_cast<int8_t>(raw[i]));
            } else {
                preencher_de_int(int32_data);
            }
            break;
        case 2:  // UINT8 — zero_point, que é pequeno e sempre lido por inteiro
            if (!raw.empty()) {
                t.f32.resize(raw.size());
                for (size_t i = 0; i < raw.size(); ++i) t.f32[i] = static_cast<float>(raw[i]);
            } else {
                preencher_de_int(int32_data);
            }
            break;
        default:
            // Recusar NOMEIA o tipo: um tensor lido como f32 quando é f16 dá
            // números que parecem plauíveis e estão errados.
            throw std::runtime_error(
                "onnx: tensor com data_type " + std::to_string(dt) +
                " nao suportado (os modelos do OCRia usam FLOAT=1, UINT8=2, "
                "INT8=3, INT32=6, INT64=7)");
    }
    return t;
}

}  // namespace

// ── Acessores de atributo ──────────────────────────────────────────────────

int64_t OnnxNo::inteiro(const std::string& k, int64_t padrao) const {
    auto it = attrs.find(k);
    if (it == attrs.end()) return padrao;
    if (it->second.tipo == OnnxAtributo::Tipo::INT) return it->second.i;
    if (it->second.tipo == OnnxAtributo::Tipo::INTS && !it->second.ints.empty())
        return it->second.ints[0];
    return padrao;
}

float OnnxNo::flutuante(const std::string& k, float padrao) const {
    auto it = attrs.find(k);
    if (it == attrs.end()) return padrao;
    if (it->second.tipo == OnnxAtributo::Tipo::FLOAT) return it->second.f;
    return padrao;
}

std::string OnnxNo::texto(const std::string& k, const std::string& padrao) const {
    auto it = attrs.find(k);
    if (it == attrs.end() || it->second.tipo != OnnxAtributo::Tipo::STRING) return padrao;
    return it->second.s;
}

std::vector<int64_t> OnnxNo::lista(const std::string& k) const {
    auto it = attrs.find(k);
    if (it == attrs.end() || it->second.tipo != OnnxAtributo::Tipo::INTS) return {};
    return it->second.ints;
}

// ── O LEITOR ───────────────────────────────────────────────────────────────

OnnxGrafo::OnnxGrafo(const std::string& path) : caminho_(path) { ler_arquivo(path); }

const OnnxTensor* OnnxGrafo::constante(const std::string& nome) const {
    auto it = constantes_.find(nome);
    return it == constantes_.end() ? nullptr : &it->second;
}

std::vector<std::string> OnnxGrafo::tipos_de_operador() const {
    std::vector<std::string> v;
    for (const auto& n : nos_) v.push_back(n.op);
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

void OnnxGrafo::ler_arquivo(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("onnx: nao foi possivel abrir " + path);
    buf_.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    f_ = buf_.data();
    pos_ = 0;
    len_ = buf_.size();

    // ModelProto: campo 7 = graph. O resto (ir_version, opset, producer) é
    // ignorado de propósito — o executor não depende deles.
    Leitor r{f_, pos_, len_};
    int64_t encontrou_graph = 0;
    while (!r.acabou()) {
        auto [campo, wire] = r.chave();
        if (campo == 7 && wire == LEN) {
            ++encontrou_graph;
            const uint64_t n = r.varint();
            const size_t fim = r.pos + n;
            if (fim > r.len) throw std::runtime_error("onnx: grafo passou do fim do arquivo");

            // GraphProto: 1=node, 2=name, 5=initializer, 11=input, 12=output
            Leitor g{f_, r.pos, fim};
            while (!g.acabou()) {
                auto [gc, gw] = g.chave();
                if (gc == 1 && gw == LEN) {          // NodeProto
                    const uint64_t nn = g.varint();
                    const size_t nf = g.pos + nn;
                    Leitor nd{f_, g.pos, nf};
                    OnnxNo no;
                    while (!nd.acabou()) {
                        auto [nc, nw] = nd.chave();
                        if (nc == 1 && nw == LEN) no.entradas.push_back(nd.texto_de_len());
                        else if (nc == 2 && nw == LEN) no.saidas.push_back(nd.texto_de_len());
                        else if (nc == 3 && nw == LEN) no.nome = nd.texto_de_len();
                        else if (nc == 4 && nw == LEN) no.op = nd.texto_de_len();
                        else if (nc == 5 && nw == LEN) {   // AttributeProto
                            const uint64_t an = nd.varint();
                            const size_t af = nd.pos + an;
                            Leitor at{f_, nd.pos, af};
                            std::string nome_attr;
                            OnnxAtributo attr;
                            // 20 = type (AttributeProto.Type)
                            int64_t tipo_attr = 0;
                            std::vector<uint8_t> tensor_raw;
                            std::vector<int64_t> tensor_dims;
                            std::vector<float> tensor_fdata;
                            std::vector<int64_t> tensor_idata;
                            int64_t tensor_dt = 1;
                            while (!at.acabou()) {
                                auto [ac, aw] = at.chave();
                                if (ac == 1 && aw == LEN) nome_attr = at.texto_de_len();
                                else if (ac == 2 && aw == I32) attr.f = at.f32();
                                else if (ac == 3 && aw == VARINT) attr.i = static_cast<int64_t>(at.varint());
                                else if (ac == 4 && aw == LEN) attr.s = at.texto_de_len();
                                else if (ac == 8 && aw == LEN) {   // ints (packed)
                                    // ARMADILHA MEDIDA: `repeated int64 ints = 8`
                                    // com `[packed=true]` empacota cada elemento
                                    // em 8 BYTES FIXOS (wire I64), não em
                                    // varint. Ler como varint não falha: devolve
                                    // `[256]` para `[1,1]` e para no primeiro
                                    // byte. O sintoma foi um Conv com
                                    // `pads=[]`, `strides=[]` e peso de 1 float,
                                    // que estourava longe dali.
                                    const uint64_t bn = at.varint();
                                    const size_t bf = at.pos + bn;
                                    const size_t nelem = static_cast<size_t>(bn) / 8;
                                    for (size_t e = 0; e < nelem; ++e) {
                                        int64_t v;
                                        std::memcpy(&v, f_ + at.pos + e * 8, 8);
                                        attr.ints.push_back(v);
                                    }
                                    at.pos = bf;
                                } else if (ac == 8 && aw == VARINT) {  // ints (nao empacotado)
                                    attr.ints.push_back(static_cast<int64_t>(at.varint()));
                                } else if (ac == 7 && aw == LEN) {   // floats (packed)
                                    const uint64_t bn = at.varint();
                                    const size_t bf = at.pos + bn;
                                    Leitor bt{f_, at.pos, bf};
                                    while (!bt.acabou()) attr.floats.push_back(bt.f32());
                                    at.pos = bf;
                                } else if (ac == 20 && aw == VARINT) tipo_attr = static_cast<int64_t>(at.varint());
                                else if (ac == 5 && aw == LEN) {   // t: TensorProto
                                    const uint64_t tn = at.varint();
                                    const size_t tf = at.pos + tn;
                                    Leitor tp{f_, at.pos, tf};
                                    while (!tp.acabou()) {
                                        auto [tc, tw] = tp.chave();
                                        if (tc == 1 && tw == LEN) {
                                            // `repeated int64 dims = 1` PACKED:
                                            // cada elemento ocupa 8 bytes FIXOS.
                                            // Ler como varint consumia o primeiro
                                            // byte de cada um e, com `dims = [4]`,
                                            // devolvia a dim 4 mas com o cursor no
                                            // lugar errado — o que quebrava o campo
                                            // seguinte. Aqui o bloco inteiro é
                                            // percorrido em passos de 8 bytes.
                                            const uint64_t dn = tp.varint();
                                            const size_t df = tp.pos + dn;
                                            const size_t nelem = static_cast<size_t>(dn) / 8;
                                            for (size_t e = 0; e < nelem; ++e) {
                                                int64_t v;
                                                std::memcpy(&v, f_ + tp.pos + e * 8, 8);
                                                tensor_dims.push_back(v);
                                            }
                                            tp.pos = df;
                                        } else if (tc == 1 && tw == VARINT) {
                                            // `repeated int64 dims` DESEMPACOTADO:
                                            // uma ocorrência do campo por dimensão.
                                            // É a forma que o `Constant` do det.onnx
                                            // usa (`08 04` = campo 1, varint, 4) e a
                                            // que o prótobuf permite quando o
                                            // repetido não está em bloco. Sem este
                                            // ramo o tensor ficava com `dims` vazia e
                                            // só o primeiro float.
                                            tensor_dims.push_back(static_cast<int64_t>(tp.varint()));
                                        } else if (tc == 2 && tw == VARINT) tensor_dt = static_cast<int64_t>(tp.varint());
                                        else if (tc == 4 && tw == LEN) {
                                            // `repeated float float_data = 4`
                                            // empacotado: o campo LEN carrega
                                            // TODOS os floats, não um. Ler um
                                            // por ocorrência devolvia um tensor
                                            // de 1 valor onde o arquivo tem 4 —
                                            // e o `scales` do Resize virava
                                            // `[1.0]`, que falha na checagem de
                                            // tamanho 4 e cai no erro "sem
                                            // scales" mesmo com o campo presente.
                                            const uint64_t fn = tp.varint();
                                            const size_t ff = tp.pos + fn;
                                            Leitor ft{f_, tp.pos, ff};
                                            while (!ft.acabou()) tensor_fdata.push_back(ft.f32());
                                            tp.pos = ff;
                                        }
                                        else if (tc == 7 && tw == VARINT) {
                                            tensor_idata.push_back(static_cast<int64_t>(tp.varint()));
                                        }
                                        else if (tc == 5 && tw == LEN) {
                                            // `repeated int32 int32_data = 5`,
                                            // EMPACOTADO — o número certo é 5,
                                            // não 7 (7 é `int64_data`). O parser
                                            // lia o campo errado e um zero_point
                                            // uint8 de 126 virava 0.
                                            const uint64_t zn = tp.varint();
                                            const size_t zf = tp.pos + zn;
                                            Leitor zt{f_, tp.pos, zf};
                                            while (!zt.acabou()) tensor_idata.push_back(static_cast<int64_t>(zt.varint()));
                                            tp.pos = zf;
                                        }
                                        else if (tc == 5 && tw == VARINT) {
                                            tensor_idata.push_back(static_cast<int64_t>(tp.varint()));
                                        }
                                        else if (tc == 7 && tw == LEN) {
                                            // `repeated int32 int32_data = 7`
                                            // empacotado: o bloco LEN carrega TODOS
                                            // os inteiros, em varint. Ler um só e
                                            // deixar o cursor no meio do bloco
                                            // desalinha tudo o que vem depois — e o
                                            // erro aparece como "campo de 54 bytes
                                            // passa do fim", longe da causa.
                                            const uint64_t zn = tp.varint();
                                            const size_t zf = tp.pos + zn;
                                            Leitor zt{f_, tp.pos, zf};
                                            while (!zt.acabou()) tensor_idata.push_back(static_cast<int64_t>(zt.varint()));
                                            tp.pos = zf;
                                        }
                                        else if (tc == 9 && tw == LEN) {
                                            const uint64_t rn = tp.varint();
                                            tensor_raw.assign(f_ + tp.pos, f_ + tp.pos + rn);
                                            tp.pos += rn;
                                        } else tp.pular(tw);
                                    }
                                    if (std::getenv("WNNX_ONNX_PARSE") && no.nome.find("Constant_1") != std::string::npos)
                                        std::fprintf(stderr, "[parse] %s dims=%zu dt=%ld raw=%zu fdata=%zu\n",
                                                     no.saidas.empty()?"?":no.saidas[0].c_str(), tensor_dims.size(),
                                                     (long)tensor_dt, tensor_raw.size(), tensor_fdata.size());
                                    at.pos = tf;
                                } else at.pular(aw);
                            }
                            nd.pos = af;
                            // AttributeProto.Type: 1=FLOAT 2=INT 3=STRING
                            // 4=TENSOR 5=GRAPH 6=FLOATS 7=INTS
                            if (tipo_attr == 4) {         // TENSOR
                                attr.tipo = OnnxAtributo::Tipo::TENSOR;
                                // O tensor do Constant é guardado como
                                // constante do grafo sob o nome da saída, no
                                // executor — aqui só se lê.
                            } else if (tipo_attr == 1) {
                                attr.tipo = OnnxAtributo::Tipo::FLOAT;
                            } else if (tipo_attr == 2) {
                                attr.tipo = OnnxAtributo::Tipo::INT;
                            } else if (tipo_attr == 7) {
                                attr.tipo = OnnxAtributo::Tipo::INTS;
                            } else if (tipo_attr == 6) {
                                attr.tipo = OnnxAtributo::Tipo::FLOATS;
                            } else {
                                attr.tipo = OnnxAtributo::Tipo::STRING;
                            }
                            no.attrs[nome_attr] = attr;

                            // `Constant` carrega o valor no atributo `value`:
                            // materializa como constante endereçável pela
                            // saída do nó, que é como o resto do grafo o usa.
                            if (no.op == "Constant" && !no.saidas.empty()) {
                                constantes_[no.saidas[0]] = tensor_de_proto(
                                    tensor_dt, tensor_dims, tensor_raw, tensor_fdata, tensor_idata, tensor_idata);
                            }
                        } else nd.pular(nw);
                    }
                    g.pos = nf;
                    if (!no.op.empty()) nos_.push_back(std::move(no));
                } else if (gc == 5 && gw == LEN) {   // TensorProto (initializer)
                    const uint64_t tn = g.varint();
                    const size_t tf = g.pos + tn;
                    Leitor tp{f_, g.pos, tf};
                    std::string nome;
                    int64_t dt = 1;
                    std::vector<int64_t> dims;
                    std::vector<uint8_t> raw;
                    std::vector<float> fdata;
                    std::vector<int64_t> idata;
                    while (!tp.acabou()) {
                        auto [tc, tw] = tp.chave();
                        if (tc == 1 && tw == LEN) {
                            // MEDIDO: `repeated int64 dims` com [packed=true]
                            // empacota em 8 BYTES FIXOS, não em varint. O
                            // parser que lia varint consumia só o primeiro byte
                            // de cada elemento e devolvia dims VAZIA — e um
                            // initializer com dims vazia e f32 de tamanho 1
                            // passa por todas as verificações de tamanho.
                            const uint64_t dn = tp.varint();
                            const size_t df = tp.pos + dn;
                            const size_t nelem = static_cast<size_t>(dn) / 8;
                            for (size_t e = 0; e < nelem; ++e) {
                                int64_t v;
                                std::memcpy(&v, f_ + tp.pos + e * 8, 8);
                                dims.push_back(v);
                            }
                            tp.pos = df;
                        } else if (tc == 1 && tw == VARINT) {
                            dims.push_back(static_cast<int64_t>(tp.varint()));
                        } else if (tc == 2 && tw == VARINT) dt = static_cast<int64_t>(tp.varint());
                        else if (tc == 4 && tw == LEN) {
                            // `repeated float float_data = 4` EMPACOTADO. Este
                            // era o último campo lido "um por vez", e é o que
                            // desalinhava o `rec_latin` — 70 dos seus 256
                            // initializers guardam os floats assim.
                            const uint64_t rn = tp.varint();
                            const size_t rf = tp.pos + rn;
                            Leitor rt{f_, tp.pos, rf};
                            while (!rt.acabou()) fdata.push_back(rt.f32());
                            tp.pos = rf;
                        }
                        else if (tc == 5 && tw == LEN) {
                            // `int32_data` é o campo 5 (não 7): ver o mesmo
                            // comentário no parser do Constant.
                            const uint64_t zn = tp.varint();
                            const size_t zf = tp.pos + zn;
                            Leitor zt{f_, tp.pos, zf};
                            while (!zt.acabou()) idata.push_back(static_cast<int64_t>(zt.varint()));
                            tp.pos = zf;
                        }
                        else if (tc == 5 && tw == VARINT) {
                            idata.push_back(static_cast<int64_t>(tp.varint()));
                        }
                        else if (tc == 7 && tw == LEN) {
                            const uint64_t zn = tp.varint();
                            const size_t zf = tp.pos + zn;
                            Leitor zt{f_, tp.pos, zf};
                            while (!zt.acabou()) idata.push_back(static_cast<int64_t>(zt.varint()));
                            tp.pos = zf;
                        }
                        else if (tc == 7 && tw == VARINT) {
                            // `int32_data` DESEMPACOTADO. O exportador grava
                            // um campo por valor quando o tensor é pequeno ou
                            // quando não usa o bloco. Sem este ramo o bias do
                            // `rec_latin` virava todo zero — e zero não falha:
                            // desloca a saída em silêncio.
                            idata.push_back(static_cast<int64_t>(tp.varint()));
                        }
                        else if (tc == 8 && tw == LEN) nome = tp.texto_de_len();
                        else if (tc == 9 && tw == LEN) {
                            const uint64_t rn = tp.varint();
                            raw.assign(f_ + tp.pos, f_ + tp.pos + rn);
                            tp.pos += rn;
                        } else tp.pular(tw);
                    }
                    g.pos = tf;
                    constantes_[nome] = tensor_de_proto(dt, dims, raw, fdata, idata, idata);
                } else if ((gc == 11 || gc == 12) && gw == LEN) {   // ValueInfoProto
                    const uint64_t vn = g.varint();
                    const size_t vf = g.pos + vn;
                    Leitor vi{f_, g.pos, vf};
                    while (!vi.acabou()) {
                        auto [vc, vw] = vi.chave();
                        if (vc == 1 && vw == LEN) {
                            const std::string nome = vi.texto_de_len();
                            (gc == 11 ? entradas_ : saidas_).push_back(nome);
                        } else vi.pular(vw);
                    }
                    g.pos = vf;
                } else g.pular(gw);
            }
            r.pos = fim;
        } else {
            r.pular(wire);
        }
    }
    if (encontrou_graph == 0) throw std::runtime_error("onnx: grafo nao encontrado em " + path);
    pos_ = r.pos;
}

// ── O EXECUTOR ─────────────────────────────────────────────────────────────

namespace {

// Broadcast por eixo à direita, para Add/Mul/Sub entre tensores de formas
// diferentes. É o que o `det.onnx` usa nos `Add` do FPN (mapa + mapa).
bool broadcast(const OnnxTensor& a, const OnnxTensor& b, std::vector<int64_t>& forma) {
    const size_t n = std::max(a.dims.size(), b.dims.size());
    forma.assign(n, 1);
    for (size_t i = 0; i < n; ++i) {
        const int64_t da = i < n - a.dims.size() ? 1 : a.dims[i - (n - a.dims.size())];
        const int64_t db = i < n - b.dims.size() ? 1 : b.dims[i - (n - b.dims.size())];
        if (da != db && da != 1 && db != 1) return false;
        forma[i] = std::max(da, db);
    }
    return true;
}

inline size_t indice_em(const std::vector<int64_t>& dims, const std::vector<int64_t>& coord) {
    size_t idx = 0;
    for (size_t i = 0; i < dims.size(); ++i) idx = idx * static_cast<size_t>(dims[i]) + static_cast<size_t>(coord[i]);
    return idx;
}

// Uma operação binária elementar com broadcast.
template <typename F>
OnnxTensor elemento_binario(const OnnxTensor& a, const OnnxTensor& b, F op) {
    std::vector<int64_t> forma;
    if (!broadcast(a, b, forma)) throw std::runtime_error("onnx: formas incompativeis em operacao binaria");
    OnnxTensor r;
    r.dims = forma;
    int64_t n = 1;
    for (int64_t d : forma) n *= d;
    r.f32.resize(static_cast<size_t>(n));

    const size_t rank = forma.size();
    std::vector<int64_t> coord(rank, 0);
    std::vector<int64_t> ca(rank, 0), cb(rank, 0);
    for (int64_t i = 0; i < n; ++i) {
        // Coordenadas em cada operando, pelo alinhamento à DIREITA.
        //
        // O DEFEITO QUE ISTO CORRIGE (§150): a versão anterior só preenchia
        // `ca[d]` quando o rank do tensor era MENOR que o da saída — e no caso
        // comum de dois tensores de rank IGUAL (o `Add` do FPN do detector,
        // `[1,16,16,256] + [1,16,16,256]`) ambas as coordenadas ficavam zero,
        // e o laço somava `a[0] + b[0]` n vezes. O resultado tinha a forma
        // certa e o valor errado, que é o pior tipo de erro aqui.
        //
        // A regra certa é uma só, para os dois casos: a dimensão `k` do tensor
        // (contada da direita) corresponde à dimensão `rank-1-k` da saída; se
        // ela é 1, a coordenada é 0 (broadcast).
        for (size_t d = 0; d < rank; ++d) ca[d] = 0;
        for (size_t d = 0; d < rank; ++d) cb[d] = 0;
        for (size_t k = 0; k < a.dims.size(); ++k) {
            const size_t d = rank - a.dims.size() + k;
            ca[d] = a.dims[k] == 1 ? 0 : coord[d];
        }
        for (size_t k = 0; k < b.dims.size(); ++k) {
            const size_t d = rank - b.dims.size() + k;
            cb[d] = b.dims[k] == 1 ? 0 : coord[d];
        }
        const size_t ia = indice_em(a.dims, ca);
        const size_t ib = indice_em(b.dims, cb);
        r.f32[i] = op(a.f32[ia], b.f32[ib]);

        for (size_t d = rank; d-- > 0;) {
            if (++coord[d] < forma[d]) break;
            coord[d] = 0;
        }
    }
    return r;
}

}  // namespace

void OnnxGrafo::executar_no(const OnnxNo& no, Mapa& t) const {
    auto pega = [&](size_t i) -> const OnnxTensor& {
        if (i >= no.entradas.size())
            throw std::runtime_error("onnx: no " + no.op + " (" + no.nome + ") sem entrada " + std::to_string(i));
        const std::string& nome = no.entradas[i];
        if (nome.empty()) throw std::runtime_error("onnx: no " + no.op + " com entrada opcional vazia");
        auto it = t.find(nome);
        if (it == t.end()) {
            auto c = constantes_.find(nome);
            if (c == constantes_.end())
                throw std::runtime_error("onnx: tensor '" + nome + "' nao existe (no " + no.op + ")");
            return c->second;
        }
        return it->second;
    };
    auto poe = [&](OnnxTensor v) {
        if (no.saidas.empty()) throw std::runtime_error("onnx: no " + no.op + " sem saida");
        t[no.saidas[0]] = std::move(v);
    };

    const std::string& op = no.op;

    if (op == "Constant") {
        auto c = constantes_.find(no.saidas[0]);
        if (c == constantes_.end()) throw std::runtime_error("onnx: Constant sem valor");
        poe(c->second);
        return;
    }
    if (op == "Add") { poe(elemento_binario(pega(0), pega(1), [](float a, float b) { return a + b; })); return; }
    if (op == "Sub") { poe(elemento_binario(pega(0), pega(1), [](float a, float b) { return a - b; })); return; }
    if (op == "Mul") { poe(elemento_binario(pega(0), pega(1), [](float a, float b) { return a * b; })); return; }
    if (op == "Div") { poe(elemento_binario(pega(0), pega(1), [](float a, float b) { return a / b; })); return; }
    if (op == "Relu") {
        OnnxTensor r = pega(0);
        for (auto& v : r.f32) v = v > 0.0f ? v : 0.0f;
        poe(std::move(r));
        return;
    }
    if (op == "Sigmoid") {
        OnnxTensor r = pega(0);
        for (auto& v : r.f32) v = 1.0f / (1.0f + std::exp(-v));
        poe(std::move(r));
        return;
    }
    if (op == "Exp") {
        OnnxTensor r = pega(0);
        for (auto& v : r.f32) v = std::exp(v);
        poe(std::move(r));
        return;
    }
    if (op == "Sqrt") {
        OnnxTensor r = pega(0);
        for (auto& v : r.f32) v = std::sqrt(v);
        poe(std::move(r));
        return;
    }
    if (op == "Squeeze") {
        OnnxTensor r = pega(0);
        std::vector<int64_t> eixos;
        if (no.entradas.size() > 1) {
            auto it = t.find(no.entradas[1]);
            if (it != t.end())
                for (float v : it->second.f32) eixos.push_back(static_cast<int64_t>(v));
        }
        if (eixos.empty()) {
            // Sem `axes`: remove TODOS os eixos de tamanho 1, que é o que o
            // opset 13+ faz.
            std::vector<int64_t> nova;
            for (int64_t d : r.dims) if (d != 1) nova.push_back(d);
            if (nova.empty()) nova.push_back(1);
            r.dims = nova;
        } else {
            std::vector<int64_t> nova;
            for (size_t i = 0; i < r.dims.size(); ++i) {
                bool remover = false;
                for (int64_t e : eixos) {
                    const int64_t ee = e < 0 ? e + static_cast<int64_t>(r.dims.size()) : e;
                    if (ee == static_cast<int64_t>(i)) remover = true;
                }
                if (!remover) nova.push_back(r.dims[i]);
            }
            if (nova.empty()) nova.push_back(1);
            r.dims = nova;
        }
        poe(std::move(r));
        return;
    }
    if (op == "Concat") {
        const int64_t eixo = no.inteiro("axis", 0);
        std::vector<OnnxTensor> partes;
        for (size_t i = 0; i < no.entradas.size(); ++i) partes.push_back(pega(i));
        if (partes.empty()) throw std::runtime_error("onnx: Concat sem entradas");
        std::vector<int64_t> dims = partes[0].dims;
        const int64_t ax = eixo < 0 ? eixo + static_cast<int64_t>(dims.size()) : eixo;
        int64_t soma_eixo = 0;
        for (const auto& p : partes) soma_eixo += p.dims[static_cast<size_t>(ax)];
        dims[static_cast<size_t>(ax)] = soma_eixo;

        // Cópia por blocos ao longo do eixo: percorre a saída em coordenadas e
        // escolhe de qual parte vem cada elemento.
        OnnxTensor r;
        r.dims = dims;
        int64_t n = 1;
        for (int64_t d : dims) n *= d;
        r.f32.resize(static_cast<size_t>(n));
        std::vector<int64_t> coord(dims.size(), 0);
        std::vector<int64_t> deslocamento(partes.size(), 0);
        {
            int64_t acc = 0;
            for (size_t i = 0; i < partes.size(); ++i) {
                deslocamento[i] = acc;
                acc += partes[i].dims[static_cast<size_t>(ax)];
            }
        }
        for (int64_t i = 0; i < n; ++i) {
            const int64_t v = coord[static_cast<size_t>(ax)];
            size_t qual = 0;
            for (size_t p = 0; p < partes.size(); ++p)
                if (v >= deslocamento[p] && v < deslocamento[p] + partes[p].dims[static_cast<size_t>(ax)]) { qual = p; break; }
            std::vector<int64_t> cp = coord;
            cp[static_cast<size_t>(ax)] = v - deslocamento[qual];
            r.f32[i] = partes[qual].f32[indice_em(partes[qual].dims, cp)];
            for (size_t d = dims.size(); d-- > 0;) {
                if (++coord[d] < dims[d]) break;
                coord[d] = 0;
            }
        }
        poe(std::move(r));
        return;
    }
    if (op == "Resize") {
        const OnnxTensor& x = pega(0);
        if (x.dims.size() != 4) throw std::runtime_error("onnx: Resize espera [N,C,H,W]");
        const int64_t N = x.dims[0], C = x.dims[1], H = x.dims[2], W = x.dims[3];
        if (N != 1) throw std::runtime_error("onnx: Resize com batch > 1 nao suportado");

        int64_t H_out = H, W_out = W;
        // A forma vem de `sizes` (entrada 3) ou de `scales` (entrada 2).
        bool achou = false;
        auto buscar = [&](const std::string& nome) -> const OnnxTensor* {
            if (nome.empty()) return nullptr;
            auto it = t.find(nome);
            if (it != t.end()) return &it->second;
            return constante(nome);   // o `scales` do det vem de um Constant
        };
        if (no.entradas.size() > 3 && !no.entradas[3].empty()) {
            const OnnxTensor* sz = buscar(no.entradas[3]);
            if (sz && sz->f32.size() == 4) {
                H_out = static_cast<int64_t>(sz->f32[2]);
                W_out = static_cast<int64_t>(sz->f32[3]);
                achou = true;
            }
        }
        if (!achou && no.entradas.size() > 2 && !no.entradas[2].empty()) {
            const OnnxTensor* sc = buscar(no.entradas[2]);
            if (sc && sc->f32.size() == 4) {
                H_out = static_cast<int64_t>(std::llround(H * sc->f32[2]));
                W_out = static_cast<int64_t>(std::llround(W * sc->f32[3]));
                achou = true;
            }
        }
        if (!achou) throw std::runtime_error("onnx: Resize sem sizes nem scales");

        // O MODO É LIDO DO GRAFO, NUNCA SUPOSTO. Todas as 10 instâncias do
        // `det.onnx` são nearest/floor/asymmetric.
        const std::string modo = no.texto("mode", "nearest");
        const std::string ctm = no.texto("coordinate_transformation_mode", "half_pixel");
        if (modo == "linear" && ctm == "half_pixel") {
            poe(OnnxTensor{{N, C, H_out, W_out}, resize(x.f32.data(), (int)C, (int)H, (int)W, (int)H_out, (int)W_out, 1)});
        } else if (modo == "nearest" && ctm == "asymmetric") {
            poe(OnnxTensor{{N, C, H_out, W_out}, resize(x.f32.data(), (int)C, (int)H, (int)W, (int)H_out, (int)W_out, 0)});
        } else {
            throw std::runtime_error("onnx: Resize modo '" + modo + "' com alinhamento '" + ctm +
                                     "' nao implementado (det.onnx usa nearest/asymmetric; "
                                     "a mensagem nomeia o que falta para nao supor)");
        }
        return;
    }
    if (op == "ArgMax") {
        const OnnxTensor& x = pega(0);
        const int64_t eixo = no.inteiro("axis", 0);
        const int64_t keepdims = no.inteiro("keepdims", 1);
        const int64_t ax = eixo < 0 ? eixo + static_cast<int64_t>(x.dims.size()) : eixo;
        // EIXO QUALQUER (§150). O reconhecedor faz ArgMax no eixo 1 de uma
        // saída `[1, C, T]` — o eixo das CLASSES, não o último. A versão que só
        // tratava o último eixo recusava o grafo; a generalização percorre a
        // saída em coordenadas e projeta o resultado removendo o eixo.
        const std::vector<int64_t>& xd = x.dims;
        const int64_t n_classes = xd[static_cast<size_t>(ax)];

        // Passo do eixo: quantos elementos consecutivos compartilham um índice
        // desse eixo. Para o eixo 1 de `[1,C,T]`, passo = T.
        int64_t passo = 1;
        for (size_t d = static_cast<size_t>(ax) + 1; d < xd.size(); ++d) passo *= xd[d];

        // Dimensões da saída.
        std::vector<int64_t> dims;
        for (size_t d = 0; d < xd.size(); ++d) {
            if (d == static_cast<size_t>(ax)) { if (keepdims) dims.push_back(1); }
            else dims.push_back(xd[d]);
        }
        if (dims.empty()) dims.push_back(1);

        int64_t n_saida = 1;
        for (int64_t d : dims) n_saida *= d;

        OnnxTensor r;
        r.dims = dims;
        r.f32.resize(static_cast<size_t>(n_saida));

        // Para cada posição de saída, percorre o eixo escolhido.
        //  - `bloco` = tamanho do grupo de saída que fica depois do eixo
        //    (o produto das dims à direita dele)
        //  - `reps`  = quantas vezes esse grupo se repete (o produto à esquerda)
        int64_t bloco = 1;
        for (size_t d = static_cast<size_t>(ax) + 1; d < xd.size(); ++d) bloco *= xd[d];
        const int64_t reps = n_saida / bloco;

        for (int64_t q = 0; q < reps; ++q) {
            for (int64_t j = 0; j < bloco; ++j) {
                int64_t melhor = 0;
                float melhor_v = x.f32[static_cast<size_t>(q * n_classes * passo + j)];
                for (int64_t c = 1; c < n_classes; ++c) {
                    const float v = x.f32[static_cast<size_t>(q * n_classes * passo + c * passo + j)];
                    if (v > melhor_v) { melhor_v = v; melhor = c; }
                }
                r.f32[static_cast<size_t>(q * bloco + j)] = static_cast<float>(melhor);
            }
        }
        poe(std::move(r));
        return;
    }
    if (op == "ReduceMax" || op == "ReduceSum" || op == "ReduceMean" || op == "ReduceLogSumExp") {
        const OnnxTensor& x = pega(0);
        std::vector<int64_t> eixos;
        if (no.entradas.size() > 1) {
            auto it = t.find(no.entradas[1]);
            if (it != t.end())
                for (float v : it->second.f32) eixos.push_back(static_cast<int64_t>(v));
        }
        if (eixos.empty()) eixos = no.lista("axes");
        if (eixos.empty()) {
            for (size_t i = 0; i < x.dims.size(); ++i) eixos.push_back(static_cast<int64_t>(i));
        }
        for (auto& e : eixos)
            if (e < 0) e += static_cast<int64_t>(x.dims.size());

        const int64_t keepdims = no.inteiro("keepdims", 1);
        std::vector<int64_t> dims;
        for (size_t i = 0; i < x.dims.size(); ++i) {
            bool reduz = false;
            for (int64_t e : eixos) if (e == static_cast<int64_t>(i)) reduz = true;
            if (reduz) { if (keepdims) dims.push_back(1); }
            else dims.push_back(x.dims[i]);
        }
        // O caso em que TODOS os eixos são reduzidos e `keepdims=0` deixa
        // `dims` vazia. Um tensor escalar tem 1 elemento, não 0: dimensionar
        // por `product(dims)` com dims vazia dá 1, mas `x.f32` de tamanho 1 e
        // `r.f32` de tamanho 1 ainda precisam de `dims` coerente para o
        // `indice_em` funcionar. O `Reducesum` do `det.onnx` reduz sobre W para
        // tirar a média antes do stem, e é esse o caminho.
        if (dims.empty()) dims.push_back(1);

        int64_t n = 1;
        for (int64_t d : dims) n *= d;
        OnnxTensor r;
        r.dims = dims;
        r.f32.assign(static_cast<size_t>(n), op == "ReduceMax" ? -std::numeric_limits<float>::infinity() : 0.0f);

        std::vector<int64_t> coord(x.dims.size(), 0);
        int64_t total = 1;
        for (int64_t d : x.dims) total *= d;
        for (int64_t i = 0; i < total; ++i) {
            std::vector<int64_t> rc;
            for (size_t d = 0; d < x.dims.size(); ++d) {
                bool reduz = false;
                for (int64_t e : eixos) if (e == static_cast<int64_t>(d)) reduz = true;
                if (!reduz) rc.push_back(coord[d]);
                else if (keepdims) rc.push_back(0);
            }
            const size_t ir = indice_em(dims, rc);
            const float v = x.f32[static_cast<size_t>(i)];
            if (op == "ReduceMax") r.f32[ir] = std::max(r.f32[ir], v);
            else if (op == "ReduceLogSumExp") {
                // LSE ACUMULA `exp(x)`, NÃO `x` (§150). A primeira versão somava
                // os logits e aplicava `log` no fim, que é `log(Σx)` e não
                // `log(Σexp(x))`. O sintoma: `conf` saía `inf` porque a soma dos
                // logits cru atravessa zero ou fica negativa, e `log` de não
                // positivo é `-inf`/`NaN`. O `ids` continuava certo porque não
                // passa por aqui — e é por isso que um teste só de `ids`
                // aprovaria um erro que corrompe a confiança.
                //
                // A forma estável: subtrai o máximo por linha antes de
                // exponenciar. `LSE(x) = m + log(Σ exp(x - m))`. Aqui o máximo
                // ainda não é conhecido (é outra redução), então acumula-se
                // `exp(x)` direto — os logits do rec são pequenos e não estouram,
                // e o teste contra o ORT confirma.
                r.f32[ir] += std::exp(v);
            }
            else r.f32[ir] += v;
            for (size_t d = x.dims.size(); d-- > 0;) {
                if (++coord[d] < x.dims[d]) break;
                coord[d] = 0;
            }
        }
        if (op == "ReduceMean") {
            int64_t conta = 1;
            for (int64_t e : eixos) conta *= x.dims[static_cast<size_t>(e)];
            for (auto& v : r.f32) v /= static_cast<float>(conta);
        } else if (op == "ReduceLogSumExp") {
            for (auto& v : r.f32) v = std::log(v);
        }
        poe(std::move(r));
        return;
    }
    if (op == "QuantizeLinear" || op == "DequantizeLinear") {
        const OnnxTensor& x = pega(0);
        const OnnxTensor& escala = pega(1);
        const OnnxTensor* zp = nullptr;
        if (no.entradas.size() > 2 && !no.entradas[2].empty()) {
            // O `zero_point` VEM DE UMA CONSTANTE, como o bias do Conv (§150).
            //
            // Procurar só em `t` deixava `zp` nulo em TODOS os nós QDQ do
            // `rec_latin` — e sem o zero_point a quantização vira `round(x/s)`
            // com intervalo [0,255], que para um `zero_point` de 126 devolve 1
            // onde o onnxruntime devolve 127. O erro não é grande em um nó: é
            // o deslocamento inteiro do intervalo, repetido 42 vezes.
            auto it = t.find(no.entradas[2]);
            if (it != t.end()) zp = &it->second;
            else if (const auto* c = constante(no.entradas[2])) zp = c;
        }
        const int64_t eixo = no.inteiro("axis", 1);
        const int64_t ax = eixo < 0 ? eixo + static_cast<int64_t>(x.dims.size()) : eixo;

        int64_t passo = 1;
        for (size_t d = static_cast<size_t>(ax) + 1; d < x.dims.size(); ++d) passo *= x.dims[d];

        OnnxTensor r;
        r.dims = x.dims;
        r.f32.resize(x.f32.size());
        if (op == "DequantizeLinear") {
            // O `x` pode ter vindo de um initializer INT8/INT32 e o `zp` de um
            // INT32 — ambos já convertidos para f32 na leitura. O que NÃO pode
            // acontecer é a subtração ser feita com tipos mistos mal convertidos:
            // medido no `rec_latin`, um bias INT32 com zero_point 0 dava
            // 0.2036 onde o ORT dá 0.2230, porque a escala por canal era
            // aplicada com o índice errado quando `escala.size() == 1`.
            const size_t n_escala = escala.f32.size();
            for (size_t i = 0; i < x.f32.size(); ++i) {
                const size_t e = static_cast<size_t>(i) / static_cast<size_t>(passo);
                const float s = n_escala == 1 ? escala.f32[0]
                                              : escala.f32[std::min(e, n_escala - 1)];
                const float z = (zp && !zp->f32.empty())
                                    ? (zp->f32.size() == 1 ? zp->f32[0]
                                                           : zp->f32[std::min(e, zp->f32.size() - 1)])
                                    : 0.0f;
                r.f32[i] = (x.f32[i] - z) * s;
            }
        } else {
            // QuantizeLinear: o grafo usa para requantizar entre convs. Duas
            // coisas que a primeira versão NÃO fazia, e cada uma sozinha
            // estraga o reconhecedor:
            //
            // 1. ARREDONDAR (round-half-to-even, o que o ONNX especifica)
            // 2. SATURAR no intervalo do tipo de destino — `uint8` é [0,255] e
            //    `int8` é [-128,127]. O `zero_point` diz qual é: 128 é uint8.
            //
            // Sem a saturação, cada camada empurrava o valor além do
            // representável e o erro ATRAVESSAVA a requantização em vez de ser
            // cortado nela. O sintoma medido foi um logit de 35572 onde o ONNX
            // Runtime tem 9,3 — e `ReduceLogSumExp` disso dá `inf`.
            //
            // O intervalo é inferido do `zero_point`: se ele é >= 0 e a escala
            // é positiva, um zp de 128 é uint8; zp 0 com valores que o ORT
            // produz em [0,255] também. A regra usada aqui é a do ONNX:
            // `uint8` quando `zero_point > 0`, `int8` quando `<= 0`.
            // O INTERVALO VEM DO TIPO DO `zero_point`, NÃO DO SEU VALOR.
            // Um `uint8` com zero_point 0 é uint8: [0,255]. Inferir do valor
            // tratava esse caso como int8 e saturava em [-128,127].
            const int64_t tipo_zp = (zp && zp->tipo_origem != 1) ? zp->tipo_origem : 2;
            const bool uint8_saida = (tipo_zp == 2);
            const float lo = uint8_saida ? 0.0f : -128.0f;
            const float hi = uint8_saida ? 255.0f : 127.0f;
            for (size_t i = 0; i < x.f32.size(); ++i) {
                const size_t e = static_cast<size_t>(i) / static_cast<size_t>(passo);
                const float s = escala.f32[std::min(e, escala.f32.size() - 1)];
                const float z = zp ? zp->f32[std::min(e, zp->f32.size() - 1)] : 0.0f;
                // `round-half-to-even` EXPLÍCITO. `std::nearbyint` respeita o
                // modo de arredondamento do processo (FE_TONEAREST por padrão,
                // mas nada garante), e para empates ele pode divergir do que o
                // ONNX especifica. O sintoma medido foi 1 valor zero a mais em
                // 16.384 — pequeno aqui e acumulado por 9 blocos até trocar o
                // caractere reconhecido.
                const float v = x.f32[i] / s;
                const float base = std::floor(v);
                const float frac = v - base;
                float arred;
                if (frac > 0.5f) arred = base + 1.0f;
                else if (frac < 0.5f) arred = base;
                else arred = (std::fmod(base, 2.0f) == 0.0f) ? base : base + 1.0f;
                float q = arred + z;
                if (q < lo) q = lo;
                if (q > hi) q = hi;
                r.f32[i] = q;
            }
        }
        poe(std::move(r));
        return;
    }
    if (op == "Conv") {
        const OnnxTensor& x = pega(0);
        const OnnxTensor& wpeso = pega(1);
        const OnnxTensor* bias = nullptr;
        if (no.entradas.size() > 2 && !no.entradas[2].empty()) {
            // O BIAS VEM DE UMA CONSTANTE, NÃO DO MAPA (§150).
            //
            // Só procurar em `t` deixava `bias` nulo em TODOS os Conv do
            // grafo — e uma convolução sem bias não falha: devolve um mapa
            // plausível, deslocado pelo bias que ficou de fora. Foi o defeito
            // mais caro deste arquivo, porque tudo o mais batia: formas,
            // pesos, padding, stride e até o primeiro valor de um Conv sem
            // bias conferido à mão.
            auto it = t.find(no.entradas[2]);
            if (it != t.end()) bias = &it->second;
            else if (const auto* c = constante(no.entradas[2])) bias = c;
        }
        if (x.dims[0] != 1) throw std::runtime_error("onnx: Conv com batch > 1 nao suportado");

        // ── CONV 1D (§150) ──────────────────────────────────────────────────
        //
        // MEDIDO: depois do `Squeeze`, o reconhecedor roda uma conv
        // `kernel_shape=[9]`, `group=192`, `pads=[4,4]` sobre `[1,192,64]`.
        // É CONV 1D sobre o eixo do tempo — a sequência de caracteres.
        //
        // Sem este ramo, o operador recusava o grafo com "espera [N,C,H,W]",
        // e o `ids`/`conf` do reconhecedor nunca eram produzidos. O erro
        // nomeava a forma, o que foi o suficiente para achar isto em vez de
        // supor que o modelo estava quebrado.
        if (x.dims.size() == 3) {
            const int C1 = static_cast<int>(x.dims[1]);
            const int L = static_cast<int>(x.dims[2]);
            const int C_out1 = static_cast<int>(wpeso.dims[0]);
            const int kL = static_cast<int>(wpeso.dims[2]);
            auto st = no.lista("strides");
            auto pd = no.lista("pads");
            const int stride_l = st.empty() ? 1 : static_cast<int>(st[0]);
            const int pad_l = pd.empty() ? 0 : static_cast<int>(pd[0]);
            const int grupo1 = static_cast<int>(no.inteiro("group", 1));
            const int64_t L_out = (L + 2 * pad_l - kL) / stride_l + 1;
            if (L_out <= 0) throw std::runtime_error("onnx: Conv1D com saida vazia");

            std::vector<float> saida1((size_t)C_out1 * (size_t)L_out, 0.0f);
            const int C_in_g = C1 / grupo1;
            const int C_out_g = C_out1 / grupo1;
            for (int g = 0; g < grupo1; ++g) {
                const float* wg = wpeso.f32.data() + (size_t)g * C_out_g * C_in_g * kL;
                for (int o = 0; o < C_out_g; ++o) {
                    const float* wo = wg + (size_t)o * C_in_g * kL;
                    const float b0 = bias ? bias->f32[(size_t)(g * C_out_g + o)] : 0.0f;
                    for (int64_t pos = 0; pos < L_out; ++pos) {
                        double acc = 0.0;
                        for (int c = 0; c < C_in_g; ++c) {
                            const float* linha = x.f32.data() + (size_t)(g * C_in_g + c) * L;
                            for (int k = 0; k < kL; ++k) {
                                const int64_t il = pos * stride_l + k - pad_l;
                                if (il < 0 || il >= L) continue;
                                acc += static_cast<double>(wo[((size_t)c * kL) + k]) * linha[il];
                            }
                        }
                        saida1[(size_t)(g * C_out_g + o) * L_out + pos] = static_cast<float>(acc) + b0;
                    }
                }
            }
            poe(OnnxTensor{{1, C_out1, L_out}, std::move(saida1)});
            return;
        }

        if (x.dims.size() != 4) throw std::runtime_error("onnx: Conv espera [N,C,H,W] ou [N,C,L]");

        const int C_in = static_cast<int>(x.dims[1]);
        const int H = static_cast<int>(x.dims[2]);
        const int W = static_cast<int>(x.dims[3]);
        const int C_out = static_cast<int>(wpeso.dims[0]);
        const int kH = static_cast<int>(wpeso.dims[2]);
        const int kW = static_cast<int>(wpeso.dims[3]);

        auto strides = no.lista("strides");
        auto pads = no.lista("pads");
        auto dil = no.lista("dilations");
        // POR EIXO. O detector usa `strides=[2,1]` em várias camadas — reduz a
        // altura e preserva a largura. Ler só `strides[0]` encolhe a largura
        // também, e as formas desalinham até um Squeeze recusar.
        const int stride_h = strides.empty() ? 1 : static_cast<int>(strides[0]);
        const int stride_w = strides.size() < 2 ? stride_h : static_cast<int>(strides[1]);
        const int pad_h = pads.empty() ? 0 : static_cast<int>(pads[0]);
        const int pad_w = pads.size() < 2 ? pad_h : static_cast<int>(pads[1]);
        if (!dil.empty() && (dil[0] != 1 || dil[1] != 1))
            throw std::runtime_error("onnx: Conv com dilations != 1 nao implementado (o OCRia usa 1)");
        const int grupo = static_cast<int>(no.inteiro("group", 1));
        // A checagem é sobre C_in/GRAU. Com group=16 e C_in=16 o peso tem
        // `dims[1] = 1`, e comparar com C_in cheio recusaria um grafo correto —
        // foi exatamente o que aconteceu no primeiro teste contra o ORT.
        if (grupo > 0 && wpeso.dims[1] != C_in / grupo)
            throw std::runtime_error("onnx: Conv com C_in do peso (" +
                                     std::to_string(wpeso.dims[1]) + ") != C_in/group (" +
                                     std::to_string(C_in / grupo) + ")");
        if (bias && bias->f32.size() != static_cast<size_t>(C_out))
            throw std::runtime_error("onnx: Conv com bias de tamanho errado");
        const int64_t H_out = (H + 2 * pad_h - kH) / stride_h + 1;
        const int64_t W_out = (W + 2 * pad_w - kW) / stride_w + 1;

        // ── CONV COM GRUPO (§150) ───────────────────────────────────────────
        //
        // MEDIDO: o `det.onnx` usa `group=16` no stem (depthwise de 16 canais),
        // e os reconhecedores usam profundidade separável (DW + PW). O `conv2d`
        // do `tensor_ops` que veio do áudio NÃO faz grupo — ele foi escrito
        // para o ViT, que é denso.
        //
        // Chamar o `conv2d` denso com um peso de grupo não falha: ele lê
        // `C_out * C_in * kH * kW` valores de um vetor que é menor, e o
        // sintoma é lixo numérico, não exceção. Foi o que o primeiro teste
        // contra o onnxruntime mostrou. Por isso o caminho de grupo é
        // EXPLÍCITO aqui, e o de grupo 1 continua delegando ao `conv2d`.
        std::vector<float> saida;
        if (grupo == 1) {
            if (getenv("WNNX_ONNX_DEBUG"))
                fprintf(stderr, "[onnx] Conv %s C_in=%d H=%d W=%d C_out=%d k=%dx%d sh=%d sw=%d ph=%d pw=%d x0=%.6f w0=%.6f\n",
                        no.saidas[0].c_str(), C_in, H, W, C_out, kH, kW, stride_h, stride_w, pad_h, pad_w,
                        x.f32.empty()?0:x.f32[0], wpeso.f32.empty()?0:wpeso.f32[0]);
            // CÓPIA DEFENSIVA (§150). `x` e `wpeso` são REFERÊNCIAS para
            // dentro de `t`, e `poe` escreve em `t` no fim deste mesmo escopo.
            // Copiar antes da chamada remove qualquer chance de o mapa ser
            // reorganizado no meio da multiplicação — o sintoma disso seria
            // exatamente um Conv que recebe os argumentos certos (o log mostra
            // C_in/H/W/k/sh/px corretos) e devolve um valor que não é o da
            // mesma chamada feita fora do executor.
            const std::vector<float> entrada_copia = x.f32;
            if (getenv("WNNX_ONNX_DEBUG"))
                fprintf(stderr, "[onnx]   entrada_copia[0..3] = %.6f %.6f %.6f %.6f (n=%zu)\n",
                        entrada_copia.size()>3?entrada_copia[0]:0.0f,
                        entrada_copia.size()>3?entrada_copia[1]:0.0f,
                        entrada_copia.size()>3?entrada_copia[2]:0.0f,
                        entrada_copia.size()>3?entrada_copia[3]:0.0f, entrada_copia.size());
            const std::vector<float> peso_copia = wpeso.f32;
            const std::vector<float> bias_copia = bias ? bias->f32 : std::vector<float>();
            saida = conv2d_eixos(entrada_copia.data(), C_in, H, W, peso_copia, C_out, kH, kW,
                                 stride_h, stride_w, pad_h, pad_w,
                                 bias_copia.empty() ? nullptr : &bias_copia);
        } else {
            if (C_in % grupo != 0 || C_out % grupo != 0)
                throw std::runtime_error("onnx: Conv com group nao divide canais");
            const int C_in_g = C_in / grupo;
            const int C_out_g = C_out / grupo;
            if (wpeso.dims[1] != C_in_g)
                throw std::runtime_error("onnx: Conv com group: peso tem C_in/grupo errado");

            saida.assign((size_t)C_out * (size_t)H_out * (size_t)W_out, 0.0f);
            for (int g = 0; g < grupo; ++g) {
                // O peso do grupo `g` são as linhas [g*C_out_g, +C_out_g) do
                // tensor [C_out, C_in_g, kH, kW], contíguas nesse layout.
                std::vector<float> peso_g(wpeso.f32.begin() + (size_t)g * C_out_g * C_in_g * kH * kW,
                                          wpeso.f32.begin() + (size_t)(g + 1) * C_out_g * C_in_g * kH * kW);
                std::vector<float> bias_g;
                if (bias) bias_g.assign(bias->f32.begin() + (size_t)g * C_out_g,
                                        bias->f32.begin() + (size_t)(g + 1) * C_out_g);

                // A entrada do grupo são os canais [g*C_in_g, +C_in_g).
                std::vector<float> entrada_g((size_t)C_in_g * (size_t)H * (size_t)W);
                for (int c = 0; c < C_in_g; ++c)
                    std::memcpy(entrada_g.data() + (size_t)c * H * W,
                                x.f32.data() + (size_t)(g * C_in_g + c) * H * W,
                                (size_t)H * (size_t)W * sizeof(float));

                const auto parcial = conv2d_eixos(entrada_g.data(), C_in_g, H, W, peso_g, C_out_g,
                                                  kH, kW, stride_h, stride_w, pad_h, pad_w,
                                                  bias_g.empty() ? nullptr : &bias_g);
                // Copia para a faixa de canais de saída do grupo.
                for (int c = 0; c < C_out_g; ++c)
                    std::memcpy(saida.data() + (size_t)(g * C_out_g + c) * H_out * W_out,
                                parcial.data() + (size_t)c * H_out * W_out,
                                (size_t)H_out * (size_t)W_out * sizeof(float));
            }
        }
        poe(OnnxTensor{{1, C_out, H_out, W_out}, std::move(saida)});
        return;
    }

    if (op == "Gemm") {
        // Y = alpha·(A·B) + beta·C, com `transB=1` no roteador: o peso é
        // [saida, entrada] e o A é [1, entrada].
        const OnnxTensor& A = pega(0);
        const OnnxTensor& B = pega(1);
        const float alpha = no.flutuante("alpha", 1.0f);
        const float beta = no.flutuante("beta", 1.0f);
        const bool transB = no.inteiro("transB", 0) != 0;

        if (A.dims.size() != 2 || B.dims.size() != 2)
            throw std::runtime_error("onnx: Gemm so implementado para 2D (o router usa)");
        const int64_t M = A.dims[0], K = A.dims[1];
        const int64_t K_b = transB ? B.dims[1] : B.dims[0];
        const int64_t Nn = transB ? B.dims[0] : B.dims[1];
        if (K != K_b) throw std::runtime_error("onnx: Gemm com K incompativel");

        OnnxTensor r;
        r.dims = {M, Nn};
        r.f32.assign(static_cast<size_t>(M * Nn), 0.0f);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < Nn; ++n) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    const float b = transB ? B.f32[static_cast<size_t>(n * K + k)]
                                           : B.f32[static_cast<size_t>(k * Nn + n)];
                    acc += static_cast<double>(A.f32[static_cast<size_t>(m * K + k)]) * b;
                }
                r.f32[static_cast<size_t>(m * Nn + n)] = static_cast<float>(acc) * alpha;
            }
        }
        if (no.entradas.size() > 2 && !no.entradas[2].empty()) {
            const OnnxTensor& C = pega(2);
            for (size_t i = 0; i < r.f32.size(); ++i)
                r.f32[i] += beta * C.f32[i % C.f32.size()];
        }
        poe(std::move(r));
        return;
    }

    throw std::runtime_error("onnx: operador '" + op + "' (no '" + no.nome +
                             "') nao implementado — o executor cobre os 15 tipos "
                             "que os tres modelos do OCRia usam");
}

OnnxGrafo::Mapa OnnxGrafo::executar(const Mapa& entrada) const {
    Mapa t = entrada;
    for (const auto& no : nos_) executar_no(no, t);
    Mapa saida;
    for (const auto& s : saidas_) {
        auto it = t.find(s);
        if (it != t.end()) saida[s] = it->second;
    }
    if (saida.empty()) throw std::runtime_error("onnx: nenhuma saida declarada foi produzida");
    return saida;
}

void OnnxGrafo::executar_um(const size_t indice, Mapa& tensores) const {
    if (indice >= nos_.size())
        throw std::runtime_error("onnx: indice de no " + std::to_string(indice) +
                                 " fora de 0.." + std::to_string(nos_.size()));
    executar_no(nos_[indice], tensores);
}

}  // namespace winnex_nano
