// converter.cpp — safetensors -> .wnxf em STREAMING.
//
// POR QUE ESTA FERRAMENTA EXISTE, E POR QUE ELA NÃO É O `test_wnxf`
// ------------------------------------------------------------------
// O `test_wnxf` carrega o modelo INTEIRO em f32 para provar o round-trip —
// 398 tensores do Qwen3-4B dão ~19,9 GB de RSS e o processo morre com
// `signal 9` (medido 2026-11-28). Provar o formato e CONVERTER o modelo são
// duas tarefas com orçamentos de memória diferentes, e misturá-las fez a
// conversão do 4B depender de uma máquina que não existe.
//
// Esta ferramenta lê um tensor, quantiza, grava e DESCARTA. O pico é um
// tensor (99,6 MB no maior do 4B).
//
// ── OS EIXOS, QUE ERRAVAM AQUI (§123.28) ────────────────────────────────
//
// A versão em /tmp desta ferramenta chamava
//     quantize_int8(vf, out_dim = shape[1], in_dim = shape[0])
// e o `quantize_int8` lê a matriz como `out_dim` LINHAS de `in_dim` valores.
// Trocar os dois faz o quantizador andar fora do buffer e produzir a escala da
// linha errada — foi o escritor errado durante as oito tentativas do §123.26,
// enquanto o leitor era acusado.
//
// A derivação certa, e a única que vale:
//     v é [linhas][largura] = [shape[0]][shape[1]]
//     quantize_int8(v, out_dim = shape[0], in_dim = shape[1])   -> q[o][k], esc[o]
//     grava transposto:  bytes[k*shape[0] + o] = q[o*shape[1] + k]
//     escalas depois dos `n` bytes de q
//
// O leitor está em `Wnxf::to_float_interface`; este escritor tem de produzir
// exatamente o que ele desfaz. A verificação é `/tmp/linha_check` — elemento a
// elemento numa linha — e não o cosseno do tensor inteiro.
#include "winnex_nano/gguf.hpp"
#include "winnex_nano/safetensors.hpp"
#include "winnex_nano/tensor_ops.hpp"
#include "winnex_nano/wnxf.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace winnex_nano;

namespace {

constexpr size_t kEnt = 112, kNome = 56, kAl = 64;   // v2: 4 dims (§141)
size_t alinhar(size_t x) { return (x + kAl - 1) / kAl * kAl; }

// A MESMA conversão do `wnxf.cpp` (gotcha do §123.4), e ela tem de ser a mesma:
// se as duas divergirem, o teste de round-trip compara o arquivo com uma
// conversão que ele não usou. Aqui é cópia declarada, porque `f32_para_bf16` é
// de um namespace anônimo daquele arquivo — e mover para o header seria editar
// o escritor em produção para servir uma ferramenta.
uint16_t f32_para_bf16(float f) {
    uint32_t bits; std::memcpy(&bits, &f, 4);
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return (uint16_t)(bits >> 16);
}

// ── A FONTE DE TENSORES, SEJA QUAL FOR O ARQUIVO DE ORIGEM (§141) ──────────
//
// O conversor só sabia ler `safetensors`. O mmproj do Qwen3-ASR existe SÓ em
// GGUF, e sem esta camada a peça 3 não tem como sair do GGUF — que é o formato
// que a árvore quer eliminar.
//
// O que muda entre as duas fontes é COMO se lê; o que o escritor precisa é
// sempre o mesmo: o nome, a forma na ordem do safetensors, e os valores em
// f32. `Gguf::shape()` já devolve na ordem do safetensors (o campo `dims` do
// arquivo é o inverso) — é a mesma garantia que o `Safetensors` dá.
class Fonte {
public:
    virtual ~Fonte() = default;
    virtual size_t count() const = 0;
    virtual std::vector<std::string> nomes() const = 0;
    virtual std::vector<int64_t> forma(const std::string& n) const = 0;
    virtual std::vector<float> valores(const std::string& n) const = 0;
};

class FonteSafetensors : public Fonte {
public:
    // ── `view()` E NÃO O CONSTRUTOR (§197) ─────────────────────────────
    //
    // MEDIDO 2026-12-02, convertendo o WebWorld-14B (29,5 GB num arquivo só):
    //
    //   oom-kill: task=sg_converter total-vm:28.8GB anon-rss:24.2GB
    //
    // O construtor `Safetensors(path)` COPIA o payload inteiro para `owned_`.
    // Para o 4B (8 GB) isso passava; para 29,5 GB o processo morre antes do
    // primeiro tensor ser convertido. O `view()` empresta o ponteiro — as
    // páginas entram no page cache e podem ser descartadas, então o RSS não
    // cresce com o tamanho do modelo.
    //
    // O mapa é membro e vive tanto quanto o `st_`: `view()` não é dono da
    // memória, e um mapa que fechasse antes do último `valores()` deixaria o
    // `Safetensors` apontando para endereço desmapeado.
    explicit FonteSafetensors(const std::string& p) : mapa_(p) {
        uint64_t off = 0;
        const std::string header = Safetensors::read_header(p, &off);
        st_ = Safetensors::view(mapa_.base() + off, mapa_.tamanho() - off, header);
    }
    size_t count() const override { return st_.count(); }
    std::vector<std::string> nomes() const override {
        std::vector<std::string> v;
        for (const auto& [n, t] : st_.tensors())
            if (n != "__metadata__") v.push_back(n);
        return v;
    }
    std::vector<int64_t> forma(const std::string& n) const override {
        return st_.get(n).shape;
    }
    std::vector<float> valores(const std::string& n) const override {
        return st_.to_float(st_.get(n));
    }

private:
    // Mapa lido: espelha o de `juntar_shards.cpp`. Não há um tipo comum
    // porque são ferramentas separadas e o mapa tem 20 linhas — criar um
    // header para ele seria mais código do que o que ele substitui.
    struct MapaArquivo {
        explicit MapaArquivo(const std::string& caminho) {
            fd_ = ::open(caminho.c_str(), O_RDONLY);
            if (fd_ < 0) throw std::runtime_error("nao abriu " + caminho);
            struct stat st {};
            if (::fstat(fd_, &st) != 0) { ::close(fd_); throw std::runtime_error("fstat"); }
            tam_ = static_cast<std::size_t>(st.st_size);
            void* p = ::mmap(nullptr, tam_, PROT_READ, MAP_PRIVATE, fd_, 0);
            if (p == MAP_FAILED) { ::close(fd_); throw std::runtime_error("mmap"); }
            base_ = static_cast<const uint8_t*>(p);
        }
        ~MapaArquivo() {
            if (base_ != nullptr) ::munmap(const_cast<uint8_t*>(base_), tam_);
            if (fd_ >= 0) ::close(fd_);
        }
        MapaArquivo(const MapaArquivo&) = delete;
        MapaArquivo& operator=(const MapaArquivo&) = delete;
        const uint8_t* base() const { return base_; }
        std::size_t tamanho() const { return tam_; }
        int fd_ = -1;
        const uint8_t* base_ = nullptr;
        std::size_t tam_ = 0;
    };

    MapaArquivo mapa_;
    Safetensors st_ = Safetensors();
};

class FonteGguf : public Fonte {
public:
    explicit FonteGguf(const std::string& p) : g_(p) {
        // ── OS NOMES SÃO TRADUZIDOS NA ENTRADA (§141.15) ────────────────
        //
        // MEDIDO 2026-11-29: o GGUF guarda `blk.0.attn_q.weight` e o
        // `ForwardEngine` pede `model.layers.0.self_attn.q_proj.weight`. A
        // tradução existe em `nome_hf_de` (`gguf.cpp:424`, declarada em
        // `gguf.hpp:169`) e o `PesosGguf` a usa — mas o CONVERSOR gravava os
        // nomes crus.
        //
        // O resultado foi um `.wnxf` com 311 tensores corretos e ZERO
        // utilizáveis pelo motor: o arquivo abria, o CRC passava, e o
        // `load_layer` levantava "tensor not found". Um formato que guarda os
        // números certos sob os nomes errados é o §123.20 outra vez — o
        // invariante que faltava verificar era o NOME, não o valor.
        for (const auto& [n, t] : g_.tensores()) {
            const std::string hf = nome_hf_de(n);
            de_hf_[hf] = n;
            ordem_.push_back(hf);
        }
    }
    size_t count() const override { return ordem_.size(); }
    std::vector<std::string> nomes() const override { return ordem_; }
    std::vector<int64_t> forma(const std::string& n) const override {
        return g_.shape(gguf_de(n));   // já na ordem do safetensors
    }
    std::vector<float> valores(const std::string& n) const override {
        return g_.to_float(gguf_de(n));
    }

private:
    const std::string& gguf_de(const std::string& hf) const { return de_hf_.at(hf); }

    Gguf g_;
    std::vector<std::string> ordem_;                     // nomes HF
    std::map<std::string, std::string> de_hf_;           // HF -> GGUF
};

bool termina_com(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("uso: %s <in.safetensors|in.gguf> <out.wnxf> [min_dim_quant]\n"
                    "  o formato de entrada vem da EXTENSAO: .gguf ou .safetensors\n",
                    argv[0]);
        return 2;
    }
    const int min_dim = (argc > 3) ? std::atoi(argv[3]) : 256;

    std::unique_ptr<Fonte> fonte;
    try {
        if (termina_com(argv[1], ".gguf"))
            fonte = std::make_unique<FonteGguf>(argv[1]);
        else
            fonte = std::make_unique<FonteSafetensors>(argv[1]);
    } catch (const std::exception& e) {
        std::printf("[FAIL] abrindo %s: %s\n", argv[1], e.what());
        return 1;
    }
    const auto& st = *fonte;
    std::printf("origem: %zu tensores (%s) -> %s\n", st.count(),
                termina_com(argv[1], ".gguf") ? "GGUF" : "safetensors", argv[2]);

    // DUAS PASSADAS: a primeira mede os tamanhos (o índice precisa dos offsets
    // antes de o primeiro byte ser escrito), a segunda lê, quantiza e grava.
    struct Info {
        std::string nome;
        std::vector<int64_t> shape;
        WnxfTipo tipo;
        size_t nb;
    };
    std::vector<Info> infos;
    const auto todos = st.nomes();
    infos.reserve(todos.size());
    for (const auto& nome : todos) {
        const auto shape = st.forma(nome);
        size_t n = 1;
        for (int64_t d : shape) n *= (size_t)d;
        const bool quant = shape.size() == 2 && shape[0] >= min_dim &&
                           nome.size() < kNome;
        Info i;
        i.nome = nome;
        i.shape = shape;
        i.tipo = quant ? WnxfTipo::INT8 : WnxfTipo::BF16;
        // Uma escala por LINHA = shape[0] floats. Dimensionar por shape[1] foi
        // o heap-buffer-overflow do §123.28.
        i.nb = quant ? (n + (size_t)shape[0] * sizeof(float)) : (n * sizeof(uint16_t));
        infos.push_back(std::move(i));
    }
    std::sort(infos.begin(), infos.end(),
              [](const Info& a, const Info& b) { return a.nome < b.nome; });

    const size_t inicio_indice = 16;
    const size_t inicio_payload = alinhar(inicio_indice + infos.size() * kEnt);
    size_t cursor = 0;
    std::vector<size_t> offs(infos.size());
    for (size_t i = 0; i < infos.size(); ++i) {
        cursor = alinhar(cursor);
        offs[i] = cursor;
        cursor += infos[i].nb;
    }

    std::ofstream f(argv[2], std::ios::binary);
    if (!f) { std::printf("[FAIL] nao criou %s\n", argv[2]); return 1; }

    std::vector<uint8_t> cab(inicio_payload, 0);
    std::memcpy(cab.data(), "WNXF", 4);
    // ── A VERSÃO É A DO REGISTRO QUE ESTE ARQUIVO GRAVA (§141) ──────────
    //
    // MEDIDO 2026-11-29: este conversor gravava `versao = 1` com um registro
    // de 112 bytes. O leitor via v1, usava o passo de 104, e lia o índice
    // deslocado — o erro aparecia como "tensor '' com 0 dimensoes", que
    // aponta para o sintoma (nome vazio) e não para a causa (versão errada).
    //
    // A constante tem de acompanhar `kEnt`. Duas constantes que descrevem o
    // mesmo layout, uma em cada arquivo, é a divergência que este repositório
    // registra desde o §1.
    const uint32_t versao = 2, n_tensores = (uint32_t)infos.size(), reservado = 0;
    std::memcpy(cab.data() + 4, &versao, 4);
    std::memcpy(cab.data() + 8, &n_tensores, 4);
    std::memcpy(cab.data() + 12, &reservado, 4);
    f.write(reinterpret_cast<const char*>(cab.data()), (std::streamsize)cab.size());

    // O índice é montado em RAM (398 × 104 = 41 KB) e reescrito no fim com
    // seekp; os PAYLOADS vão direto para o disco.
    std::vector<uint8_t> indice(infos.size() * kEnt, 0);
    std::vector<uint8_t> zeros(kAl, 0);
    size_t escrito = 0;

    for (size_t i = 0; i < infos.size(); ++i) {
        while (escrito < offs[i]) {
            const size_t passo = std::min(zeros.size(), offs[i] - escrito);
            f.write(reinterpret_cast<const char*>(zeros.data()), (std::streamsize)passo);
            escrito += passo;
        }
        const Info& in = infos[i];
        const auto vf = st.valores(in.nome);
        std::vector<uint8_t> bytes(in.nb);

        if (in.tipo == WnxfTipo::INT8) {
            const int linhas  = (int)in.shape[0];
            const int largura = (int)in.shape[1];
            const size_t n = vf.size();
            std::vector<int8_t> q(n);
            std::vector<float> esc((size_t)linhas);
            quantize_int8(vf.data(), linhas, largura, &q, &esc);
            for (int o = 0; o < linhas; ++o)
                for (int k = 0; k < largura; ++k)
                    bytes[(size_t)k * (size_t)linhas + (size_t)o] =
                        (uint8_t)q[(size_t)o * (size_t)largura + (size_t)k];
            std::memcpy(bytes.data() + n, esc.data(), (size_t)linhas * sizeof(float));
        } else {
            uint16_t* h = reinterpret_cast<uint16_t*>(bytes.data());
            for (size_t j = 0; j < vf.size(); ++j) h[j] = f32_para_bf16(vf[j]);
        }

        const uint32_t crc = crc12(bytes.data(), bytes.size());
        const size_t b = i * kEnt;
        std::memcpy(indice.data() + b, in.nome.c_str(),
                    std::min<size_t>(in.nome.size(), kNome - 1));
        const uint32_t tp = (uint32_t)in.tipo, nd = (uint32_t)in.shape.size();
        std::memcpy(indice.data() + b + kNome, &tp, 4);
        std::memcpy(indice.data() + b + kNome + 4, &nd, 4);
        for (uint32_t d = 0; d < nd && d < 4; ++d) {
            const uint64_t dv = (uint64_t)in.shape[d];
            std::memcpy(indice.data() + b + kNome + 8 + 8 * d, &dv, 8);
        }
        const uint64_t off = (uint64_t)offs[i];
        const uint32_t nb = (uint32_t)bytes.size();
        const uint32_t gl = golay24_codificar(crc);
        // Os campos depois das dims deslocam 8 bytes na v2 (§141).
        std::memcpy(indice.data() + b + kNome + 40, &off, 8);
        std::memcpy(indice.data() + b + kNome + 48, &nb, 4);
        std::memcpy(indice.data() + b + kNome + 52, &gl, 4);

        f.write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize)bytes.size());
        escrito += bytes.size();
        if (i % 50 == 0) std::printf("  %zu/%zu\n", i, infos.size());
    }
    while (escrito < cursor) {
        const size_t passo = std::min(zeros.size(), cursor - escrito);
        f.write(reinterpret_cast<const char*>(zeros.data()), (std::streamsize)passo);
        escrito += passo;
    }
    f.seekp((std::streamoff)inicio_indice);
    f.write(reinterpret_cast<const char*>(indice.data()), (std::streamsize)indice.size());
    f.close();

    std::printf("escrito: %zu tensores, payload %.1f MB\n", infos.size(), cursor / 1e6);
    return 0;
}
