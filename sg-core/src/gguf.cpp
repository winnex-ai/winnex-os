// gguf.cpp — leitor nativo de GGUF (peça 0, §110).
//
// A DIREÇÃO DA LEITURA, E O QUE ELA NÃO FAZ
// ----------------------------------------
// Este arquivo lê. Não escreve, não quantiza, não interpreta mmproj. O
// contrato que importa é um só: `to_float()` devolve o mesmo que
// `Safetensors::to_float()` para o mesmo tensor, e é isso que permite o
// `forward.cpp` receber pesos de GGUF sem uma linha de mudança.
//
// TRÊS ARMADILHAS QUE O PROTÓTIPO DO §110.7 ENCONTROU, E QUE ESTÃO TRATADAS
// -----------------------------------------------------------------------
//   1. Lista de metadado: o subtipo vem em u32 e precisa ser lido como TIPO,
//      não como valor. Ler pelo caminho de valor devolve 16777216 e quebra
//      muito depois.
//   2. Subtipo int32 dentro de lista: existe de verdade
//      (`qwen3.attention.head_count_kv` é lista quando as camadas divergem).
//      A tabela de tipos tem de cobrir os treze no caminho e no subtipo.
//   3. Ordem de dimensões INVERTIDA em relação ao safetensors: o GGUF grava
//      [colunas, linhas]. Trocar as duas não dá erro — multiplica pela
//      transposta. `shape()` já converte; `dims` guarda a ordem crua.

#include "winnex_nano/gguf.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace winnex_nano {

namespace {

// Bloco do Q8_0: 2 bytes de escala (f16) + 32 bytes de int8 = 34 bytes.
//
// A CONTA QUE VALIDA O FORMATO ANTES DE CONFiar nele (§110.7): o payload
// calculado a partir dos dims e do tipo bate com o tamanho do arquivo menos o
// header, nos dois modelos medidos —
//     embed-f16  1.191,7 MB calculado  contra 1.197,6 MB de arquivo
//     ASR          798,8 MB calculado  contra   804,7 MB de arquivo
// A diferença é o header (5,9 MB) nos dois. Se a conta não fechasse, o leitor
// estaria lendo o bloco com o tamanho errado.
constexpr std::size_t kBlocoQ8 = 32;
constexpr std::size_t kBytesQ8 = 34;
constexpr std::size_t kAlinhamento = 32;

// f16 -> f32. Feito à mão porque o leitor não pode depender de _cvtss_sh
// (F16C não está garantido) nem de std::bit_cast de compilador antigo.
float f16_para_f32(uint16_t h) {
    const uint32_t sinal = (uint32_t)(h >> 15) & 0x1u;
    const uint32_t expo  = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t mant  = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    if (expo == 0) {
        if (mant == 0) {
            bits = sinal << 31;                       // zero com sinal
        } else {
            // Subnormal: normaliza até o bit implícito aparecer.
            uint32_t e = 127 - 15 + 1;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            bits = (sinal << 31) | (e << 23) | (m << 13);
        }
    } else if (expo == 0x1Fu) {
        bits = (sinal << 31) | 0x7F800000u | (mant << 13);   // Inf / NaN
    } else {
        bits = (sinal << 31) | ((expo - 15 + 127) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof out);
    return out;
}

const char* nome_do_dtype(GgufDtype d) {
    switch (d) {
        case GgufDtype::F32:  return "F32";
        case GgufDtype::F16:  return "F16";
        case GgufDtype::Q8_0: return "Q8_0";
        case GgufDtype::Q4_0: return "Q4_0";
        case GgufDtype::Q4_1: return "Q4_1";
        case GgufDtype::Q5_0: return "Q5_0";
        case GgufDtype::Q5_1: return "Q5_1";
        case GgufDtype::Q8_1: return "Q8_1";
        case GgufDtype::Q2_K: return "Q2_K";
        case GgufDtype::Q3_K: return "Q3_K";
        case GgufDtype::Q4_K: return "Q4_K";
        case GgufDtype::Q5_K: return "Q5_K";
        case GgufDtype::Q6_K: return "Q6_K";
        case GgufDtype::Q8_K: return "Q8_K";
        case GgufDtype::BF16: return "BF16";
    }
    return "desconhecido";
}

// Bytes por valor, para dimensionar e para validar os offsets.
std::size_t bytes_por_valor(GgufDtype d) {
    switch (d) {
        case GgufDtype::F32:  return 4;
        case GgufDtype::F16:  return 2;
        case GgufDtype::BF16: return 2;
        case GgufDtype::Q8_0: return 0;   // por bloco: ver bytes_do_tensor
        default:              return 0;
    }
}

std::size_t bytes_do_tensor(const GgufTensor& t) {
    std::size_t n = 1;
    for (uint64_t d : t.dims) n *= (std::size_t)d;
    if (t.dtype == GgufDtype::Q8_0) {
        if (n % kBlocoQ8 != 0) {
            throw std::runtime_error("GGUF: tensor Q8_0 '" + t.name +
                                     "' tem " + std::to_string(n) +
                                     " valores, que nao e' multiplo de 32");
        }
        return (n / kBlocoQ8) * kBytesQ8;
    }
    const std::size_t b = bytes_por_valor(t.dtype);
    if (b == 0) {
        throw std::runtime_error("GGUF: tensor '" + t.name + "' usa o tipo " +
                                 nome_do_dtype(t.dtype) +
                                 ", que este leitor nao implementa (so' F32, F16, Q8_0)");
    }
    return n * b;
}

}  // namespace

// ── GgufValor: acessores que dizem QUAL chave falhou ──────────────────────
int64_t GgufValor::como_int(const std::string& chave) const {
    if (tipo == GgufTipo::BOOL) return b ? 1 : 0;
    switch (tipo) {
        case GgufTipo::UINT8: case GgufTipo::INT8:
        case GgufTipo::UINT16: case GgufTipo::INT16:
        case GgufTipo::UINT32: case GgufTipo::INT32:
        case GgufTipo::UINT64: case GgufTipo::INT64:
            return i;
        default:
            throw std::runtime_error("GGUF: metadado '" + chave +
                                     "' nao e' inteiro (tipo " +
                                     std::to_string((unsigned)tipo) + ")");
    }
}

double GgufValor::como_float(const std::string& chave) const {
    if (tipo == GgufTipo::FLOAT32 || tipo == GgufTipo::FLOAT64) return f;
    if (tipo == GgufTipo::UINT8 || tipo == GgufTipo::INT8 ||
        tipo == GgufTipo::UINT16 || tipo == GgufTipo::INT16 ||
        tipo == GgufTipo::UINT32 || tipo == GgufTipo::INT32 ||
        tipo == GgufTipo::UINT64 || tipo == GgufTipo::INT64) return (double)i;
    throw std::runtime_error("GGUF: metadado '" + chave + "' nao e' numero");
}

std::string GgufValor::como_string(const std::string& chave) const {
    if (tipo != GgufTipo::STRING) {
        throw std::runtime_error("GGUF: metadado '" + chave + "' nao e' string");
    }
    return s;
}

// ── Parse ─────────────────────────────────────────────────────────────────
template <typename T>
T Gguf::ler_escalar() {
    if (pos_ + sizeof(T) > len_) {
        throw std::runtime_error("GGUF: arquivo truncado (esperava " +
                                 std::to_string(sizeof(T)) + " bytes em " +
                                 std::to_string(pos_) + ")");
    }
    T v;
    std::memcpy(&v, f_ + pos_, sizeof(T));
    pos_ += sizeof(T);
    return v;
}

std::string Gguf::ler_string() {
    const uint64_t n = ler_escalar<uint64_t>();
    if (pos_ + n > len_) {
        throw std::runtime_error("GGUF: string de " + std::to_string(n) +
                                 " bytes passa do fim do arquivo");
    }
    std::string out(reinterpret_cast<const char*>(f_ + pos_), (std::size_t)n);
    pos_ += (std::size_t)n;
    return out;
}

GgufValor Gguf::ler_valor(GgufTipo tipo) {
    GgufValor v;
    v.tipo = tipo;
    switch (tipo) {
        case GgufTipo::UINT8:   v.i = ler_escalar<uint8_t>();   break;
        case GgufTipo::INT8:    v.i = ler_escalar<int8_t>();    break;
        case GgufTipo::UINT16:  v.i = ler_escalar<uint16_t>();  break;
        case GgufTipo::INT16:   v.i = ler_escalar<int16_t>();   break;
        case GgufTipo::UINT32:  v.i = ler_escalar<uint32_t>();  break;
        case GgufTipo::INT32:   v.i = ler_escalar<int32_t>();   break;
        case GgufTipo::UINT64:  v.i = (int64_t)ler_escalar<uint64_t>(); break;
        case GgufTipo::INT64:   v.i = ler_escalar<int64_t>();   break;
        case GgufTipo::FLOAT32: v.f = (double)ler_escalar<float>();  break;
        case GgufTipo::FLOAT64: v.f = ler_escalar<double>();    break;
        case GgufTipo::BOOL:    v.b = ler_escalar<uint8_t>() != 0; break;
        case GgufTipo::STRING:  v.s = ler_string();             break;
        case GgufTipo::ARRAY: {
            const uint32_t sub = ler_escalar<uint32_t>();
            const uint64_t n   = ler_escalar<uint64_t>();
            v.arr.reserve((std::size_t)n);
            for (uint64_t k = 0; k < n; ++k) {
                GgufValor item;
                ler_valor_no_array(item, (GgufTipo)sub);
                v.arr.push_back(std::move(item));
            }
            break;
        }
    }
    return v;
}

// O subtipo de um array JÁ VEM LIDO (veio como u32 no cabeçalho do array).
// Ler `tipo` outra vez aqui é o erro 1 do §110.7 — e ele é fácil de cometer
// porque o caminho de valor único é quase idêntico.
void Gguf::ler_valor_no_array(GgufValor& d, GgufTipo tipo) {
    d = GgufValor{};
    d.tipo = tipo;
    switch (tipo) {
        case GgufTipo::UINT8:   d.i = ler_escalar<uint8_t>();   break;
        case GgufTipo::INT8:    d.i = ler_escalar<int8_t>();    break;
        case GgufTipo::UINT16:  d.i = ler_escalar<uint16_t>();  break;
        case GgufTipo::INT16:   d.i = ler_escalar<int16_t>();   break;
        case GgufTipo::UINT32:  d.i = ler_escalar<uint32_t>();  break;
        case GgufTipo::INT32:   d.i = ler_escalar<int32_t>();   break;
        case GgufTipo::UINT64:  d.i = (int64_t)ler_escalar<uint64_t>(); break;
        case GgufTipo::INT64:   d.i = ler_escalar<int64_t>();   break;
        case GgufTipo::FLOAT32: d.f = (double)ler_escalar<float>();  break;
        case GgufTipo::FLOAT64: d.f = ler_escalar<double>();    break;
        case GgufTipo::BOOL:    d.b = ler_escalar<uint8_t>() != 0; break;
        case GgufTipo::STRING:  d.s = ler_string();             break;
        default:
            throw std::runtime_error("GGUF: array de subtipo " +
                                     std::to_string((unsigned)tipo) +
                                     " nao suportado (arrays aninhados nao existem em GGUF)");
    }
}

Gguf::Gguf(const std::string& path) { ler_arquivo(path); }

void Gguf::ler_arquivo(const std::string& path) {
    caminho_ = path;
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("GGUF: nao abriu " + path);

    f.seekg(0, std::ios::end);
    const std::streamoff total = f.tellg();
    if (total < 24) throw std::runtime_error("GGUF: " + path + " e' pequeno demais");
    f.seekg(0, std::ios::beg);

    // Lê o arquivo inteiro. O maior dos três modelos tem 1,85 GB, e o sg-core
    // já carrega o Qwen3-4B em 7,5 GB — a cópia não muda a ordem de grandeza.
    std::vector<uint8_t> bytes((std::size_t)total);
    f.read(reinterpret_cast<char*>(bytes.data()), total);
    if ((std::streamsize)f.gcount() != total) {
        throw std::runtime_error("GGUF: leitura incompleta de " + path);
    }
    f_ = bytes.data();
    len_ = bytes.size();
    pos_ = 0;

    char magic[4];
    std::memcpy(magic, f_ + pos_, 4);
    pos_ += 4;
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        throw std::runtime_error("GGUF: " + path + " nao comeca com 'GGUF'");
    }

    versao_ = ler_escalar<uint32_t>();
    if (versao_ != 2 && versao_ != 3) {
        throw std::runtime_error("GGUF: versao " + std::to_string(versao_) +
                                 " nao suportada (este leitor aceita 2 e 3)");
    }
    const uint64_t n_tensores = ler_escalar<uint64_t>();
    const uint64_t n_kv       = ler_escalar<uint64_t>();

    for (uint64_t k = 0; k < n_kv; ++k) {
        std::string chave = ler_string();
        const GgufTipo t = (GgufTipo)ler_escalar<uint32_t>();
        meta_.emplace(std::move(chave), ler_valor(t));
    }

    for (uint64_t k = 0; k < n_tensores; ++k) {
        GgufTensor t;
        t.name = ler_string();
        const uint32_t n_dims = ler_escalar<uint32_t>();
        if (n_dims > 8) {
            throw std::runtime_error("GGUF: tensor '" + t.name + "' com " +
                                     std::to_string(n_dims) + " dimensoes");
        }
        t.dims.reserve(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) t.dims.push_back(ler_escalar<uint64_t>());
        t.dtype  = (GgufDtype)ler_escalar<uint32_t>();
        t.offset = ler_escalar<uint64_t>();
        tensores_.emplace(t.name, std::move(t));
    }

    // O payload começa no primeiro múltiplo do alinhamento depois do índice.
    // CONFERIDO no arquivo de referência: índice em 5.945.660, dados em
    // 5.945.664, e dados_base + ultimo_offset + tamanho == tamanho do arquivo
    // exatamente. É a conta que diz que o leitor está lendo o bloco certo.
    const std::size_t base = (pos_ + kAlinhamento - 1) / kAlinhamento * kAlinhamento;
    if (base > len_) throw std::runtime_error("GGUF: " + path + " truncado no indice");
    payload_.assign(f_ + base, f_ + len_);
    f_ = payload_.data();
    len_ = payload_.size();
    pos_ = base;   // irrelevante daqui em diante; fica coerente

    // Valida os offsets contra o payload agora, e não na hora de ler o tensor:
    // um arquivo corrompido falha na abertura, com o nome do tensor culpado.
    for (const auto& [nome, t] : tensores_) {
        const std::size_t fim = (std::size_t)t.offset + bytes_do_tensor(t);
        if (fim > payload_.size()) {
            throw std::runtime_error("GGUF: tensor '" + nome + "' termina em " +
                                     std::to_string(fim) + " mas o payload tem " +
                                     std::to_string(payload_.size()) + " bytes");
        }
    }
}

const GgufValor* Gguf::valor(const std::string& chave) const {
    const auto it = meta_.find(chave);
    return it == meta_.end() ? nullptr : &it->second;
}

const GgufTensor& Gguf::get(const std::string& name) const {
    const auto it = tensores_.find(name);
    if (it == tensores_.end()) {
        throw std::runtime_error("GGUF: tensor '" + name + "' nao existe em " + caminho_);
    }
    return it->second;
}

std::vector<int64_t> Gguf::shape(const std::string& name) const {
    const GgufTensor& t = get(name);
    // INVERTE: o GGUF grava [colunas, linhas]; o safetensors grava
    // [linhas, colunas]. Para o vetor (1 dim) a inversão é a identidade.
    std::vector<int64_t> s;
    s.reserve(t.dims.size());
    for (auto it = t.dims.rbegin(); it != t.dims.rend(); ++it) s.push_back((int64_t)*it);
    return s;
}

std::vector<float> Gguf::to_float(const std::string& name) const {
    return to_float(get(name));
}

std::vector<float> Gguf::to_float(const GgufTensor& t) const {
    const std::size_t nbytes = bytes_do_tensor(t);
    const uint8_t* src = payload_.data() + t.offset;

    std::size_t n = 1;
    for (uint64_t d : t.dims) n *= (std::size_t)d;

    std::vector<float> out(n);
    switch (t.dtype) {
        case GgufDtype::F32:
            std::memcpy(out.data(), src, nbytes);
            break;
        case GgufDtype::F16: {
            const uint16_t* h = reinterpret_cast<const uint16_t*>(src);
            for (std::size_t i = 0; i < n; ++i) out[i] = f16_para_f32(h[i]);
            break;
        }
        case GgufDtype::Q8_0: {
            // 34 bytes por bloco: [f16 escala][32 int8]
            for (std::size_t b = 0; b < n / kBlocoQ8; ++b) {
                const uint8_t* bloco = src + b * kBytesQ8;
                uint16_t bits;
                std::memcpy(&bits, bloco, 2);
                const float escala = f16_para_f32(bits);
                for (std::size_t k = 0; k < kBlocoQ8; ++k) {
                    out[b * kBlocoQ8 + k] =
                        escala * (float)((const int8_t*)bloco)[2 + k];
                }
            }
            break;
        }
        default:
            throw std::runtime_error("GGUF: tensor '" + t.name + "' usa " +
                                     nome_do_dtype(t.dtype) + ", nao implementado");
    }
    return out;
}

std::vector<float> Gguf::read_rows(const std::string& name, int row_start,
                                   int n_rows) const {
    const GgufTensor& t = get(name);
    const std::vector<int64_t> s = shape(name);   // ordem do safetensors
    if (s.size() != 2) {
        throw std::runtime_error("GGUF: read_rows exige tensor 2D ('" + name + "')");
    }
    const int linhas = (int)s[0];
    const int colunas = (int)s[1];
    if (row_start < 0 || n_rows < 0 || row_start + n_rows > linhas) {
        throw std::runtime_error("GGUF: read_rows(" + name + ") pediu [" +
                                 std::to_string(row_start) + ", +" +
                                 std::to_string(n_rows) + ") de " +
                                 std::to_string(linhas) + " linhas");
    }

    // Em Q8_0 a matriz é contígua linha a linha (a linha de 1024 valores são
    // 32 blocos seguidos), então as linhas pedidas são um sub-intervalo
    // contíguo de bytes — nenhum bloco é partido ao meio.
    GgufTensor sub = t;
    std::vector<float> all;
    if (t.dtype == GgufDtype::Q8_0) {
        const std::size_t blocos_por_linha = (std::size_t)colunas / kBlocoQ8;
        const std::size_t bytes_por_linha = blocos_por_linha * kBytesQ8;
        sub.dims = {(uint64_t)colunas, (uint64_t)n_rows};
        sub.offset = t.offset + (std::size_t)row_start * bytes_por_linha;
        return to_float(sub);
    }
    // F32/F16: mesma ideia com bytes por valor.
    const std::size_t b = bytes_por_valor(t.dtype);
    sub.dims = {(uint64_t)colunas, (uint64_t)n_rows};
    sub.offset = t.offset + (std::size_t)row_start * (std::size_t)colunas * b;
    return to_float(sub);
}

// ── A PONTE DE NOMES ──────────────────────────────────────────────────────
std::string nome_hf_de(const std::string& nome) {
    // Camada: "blk.<n>.<resto>"
    if (nome.rfind("blk.", 0) == 0) {
        const std::size_t p = nome.find('.', 4);
        if (p == std::string::npos) return nome;
        const std::string n = nome.substr(4, p - 4);
        const std::string resto = nome.substr(p + 1);
        const std::string pre = "model.layers." + n + ".";

        if (resto == "attn_norm.weight")   return pre + "input_layernorm.weight";
        if (resto == "ffn_norm.weight")    return pre + "post_attention_layernorm.weight";
        if (resto == "attn_q.weight")      return pre + "self_attn.q_proj.weight";
        if (resto == "attn_k.weight")      return pre + "self_attn.k_proj.weight";
        if (resto == "attn_v.weight")      return pre + "self_attn.v_proj.weight";
        if (resto == "attn_output.weight") return pre + "self_attn.o_proj.weight";
        if (resto == "attn_q_norm.weight") return pre + "self_attn.q_norm.weight";
        if (resto == "attn_k_norm.weight") return pre + "self_attn.k_norm.weight";
        if (resto == "ffn_gate.weight")    return pre + "mlp.gate_proj.weight";
        if (resto == "ffn_up.weight")      return pre + "mlp.up_proj.weight";
        if (resto == "ffn_down.weight")    return pre + "mlp.down_proj.weight";
        return nome;   // desconhecido: devolve como veio, o get levanta com ele
    }
    if (nome == "token_embd.weight")  return "model.embed_tokens.weight";
    if (nome == "output_norm.weight") return "model.norm.weight";
    if (nome == "output.weight")      return "lm_head.weight";
    return nome;
}

// ── PesosGguf: a ponte de interface (§114.10) ─────────────────────────────
//
// O ENGINE PEDE NOMES DO HF, O ARQUIVO GUARDA NOMES DO GGUF. Sem esta ponte,
// dos 310 nomes que o `ForwardEngine` consulta, o arquivo responde ZERO — e
// isso não é uma hipótese: foi medido antes de escrever (§114.10).
//
// A tabela é a mesma do `nome_hf_de`, aplicada ao contrário. Em vez de montar
// um mapa dos 310 na abertura (que envelhece se o modelo tiver menos camadas
// que o esperado), a tradução é feita por consulta — 28×11 buscas em `mapa`,
// e a abertura do GGUF já custa segundos.

namespace {

// HF -> GGUF. O inverso exato do `nome_hf_de`.
std::string nome_gguf_de(const std::string& nome_hf) {
    // Camada: "model.layers.<n>.<resto>"
    constexpr const char* kPre = "model.layers.";
    constexpr std::size_t kLen = 13;
    if (nome_hf.rfind(kPre, 0) == 0) {
        const std::size_t p = nome_hf.find('.', kLen);
        if (p == std::string::npos) return nome_hf;
        const std::string n = nome_hf.substr(kLen, p - kLen);
        const std::string resto = nome_hf.substr(p + 1);
        const std::string pre = "blk." + n + ".";

        if (resto == "input_layernorm.weight")          return pre + "attn_norm.weight";
        if (resto == "post_attention_layernorm.weight") return pre + "ffn_norm.weight";
        if (resto == "self_attn.q_proj.weight")         return pre + "attn_q.weight";
        if (resto == "self_attn.k_proj.weight")         return pre + "attn_k.weight";
        if (resto == "self_attn.v_proj.weight")         return pre + "attn_v.weight";
        if (resto == "self_attn.o_proj.weight")         return pre + "attn_output.weight";
        if (resto == "self_attn.q_norm.weight")         return pre + "attn_q_norm.weight";
        if (resto == "self_attn.k_norm.weight")         return pre + "attn_k_norm.weight";
        if (resto == "mlp.gate_proj.weight")            return pre + "ffn_gate.weight";
        if (resto == "mlp.up_proj.weight")              return pre + "ffn_up.weight";
        if (resto == "mlp.down_proj.weight")            return pre + "ffn_down.weight";
        return nome_hf;
    }
    if (nome_hf == "model.embed_tokens.weight") return "token_embd.weight";
    if (nome_hf == "model.norm.weight")         return "output_norm.weight";
    if (nome_hf == "lm_head.weight")            return "output.weight";
    // O safetensors do sentence_transformers remove `model.` — o mesmo caso
    // que o `resolver_nome` do forward trata. A ponte aceita as duas formas.
    if (nome_hf.rfind("model.", 0) == 0) return nome_gguf_de(nome_hf.substr(6));
    return nome_hf;
}

}  // namespace

bool PesosGguf::has(const std::string& nome_hf) const {
    return g_->has(nome_gguf_de(nome_hf)) || g_->has(nome_hf);
}

GgufTensor PesosGguf::get(const std::string& nome_hf) const {
    const std::string gguf = nome_gguf_de(nome_hf);
    if (g_->has(gguf)) return g_->get(gguf);
    // Sem tradução: procura o nome cru. Se também não houver, `Gguf::get`
    // levanta com o nome do ARQUIVO (o que existe), não com o do HF.
    return g_->get(nome_hf);
}

std::vector<int64_t> PesosGguf::shape(const std::string& nome_hf) const {
    const std::string gguf = nome_gguf_de(nome_hf);
    if (g_->has(gguf)) return g_->shape(gguf);
    return g_->shape(nome_hf);
}

std::vector<float> PesosGguf::to_float(const GgufTensor& t) const {
    return g_->to_float(t);
}

std::vector<float> PesosGguf::to_float(const std::string& nome_hf) const {
    return to_float(get(nome_hf));
}

std::vector<float> PesosGguf::read_rows(const std::string& nome_hf, int row_start,
                                        int n_rows) const {
    const std::string gguf = nome_gguf_de(nome_hf);
    if (g_->has(gguf)) return g_->read_rows(gguf, row_start, n_rows);
    return g_->read_rows(nome_hf, row_start, n_rows);
}

// ── PesosGguf COMO `Pesos` (§114.11, caminho C) ───────────────────────────
//
// A interface pede um `FormaTensor` por valor; o arquivo guarda `GgufTensor`
// com `dims` na ordem do GGUF ([colunas, linhas]). A conversão INVERTE —
// é o mesmo cuidado do `Gguf::shape`, e esquecê-lo faz o motor multiplicar
// pela transposta sem dar erro.

FormaTensor PesosGguf::pesos_de(const std::string& nome_hf) const {
    const GgufTensor& t = get(nome_hf);
    FormaTensor f;
    f.nome = nome_hf;
    f.shape = shape(nome_hf);
    (void)t;
    return f;
}

std::vector<float> PesosGguf::to_float_interface(const FormaTensor& t) const {
    return to_float(get(t.nome));
}

std::vector<float> PesosGguf::read_rows_interface(const FormaTensor& t, int inicio,
                                                  int n) const {
    return read_rows(t.nome, inicio, n);
}

}  // namespace winnex_nano
