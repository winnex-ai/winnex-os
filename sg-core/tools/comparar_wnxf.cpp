// comparar_wnxf.cpp — o .wnxf contra o safetensors de origem, tensor a tensor.
//
// POR QUE ESTA FERRAMENTA EXISTE
// ==============================
// MEDIDO 2026-12-02: o Qwen3-4B servido de `qwen3-4b-formato-wnxf` responde
//
//     "Qual é a capital do Brasil?"  ->  "!!!!!!!!!!!!!!!!!!!!"
//
// com o MESMO `config.json` e o MESMO `tokenizer.json` (md5 igual) do
// checkpoint safetensors, que responde "A capital do Brasil é **Brasília**.".
// A conclusão não é "o motor está quebrado" — é que o ARQUIVO `.wnxf` guarda
// números errados em algum tensor.
//
// O `test_wnxf` NÃO pega isto, e o motivo é estrutural: ele converte o
// safetensors para `.wnxf` e lê o `.wnxf` DE VOLTA, comparando os dois. Ele
// prova o round-trip do escritor contra si mesmo. Um arquivo gerado por outro
// caminho (ou por outra versão do escritor) passa por fora do teste inteiro.
//
// Esta ferramenta fecha essa porta: compara o `.wnxf` EXISTENTE contra o
// safetensors, que é a única referência que o formato promete reproduzir.
//
// Uso: comparar_wnxf <model.safetensors> <model.wnxf> [limiar]
//
// BSL 1.1 | pay@winnex.ai

#include "winnex_nano/safetensors.hpp"
#include "winnex_nano/wnxf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

// O safetensors mapeado: o construtor `Safetensors(path)` COPIA o payload
// inteiro (8,04 GB no 4B), e o motivo de esta ferramenta existir é poder rodar
// ao lado do servidor. `view()` empresta — ver o §197 do juntar_shards.
struct MapaArquivo {
    explicit MapaArquivo(const std::string& caminho) {
        fd_ = ::open(caminho.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("nao abriu " + caminho);
        struct stat st {};
        if (::fstat(fd_, &st) != 0) { ::close(fd_); throw std::runtime_error("fstat"); }
        tam_ = static_cast<size_t>(st.st_size);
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
    size_t tamanho() const { return tam_; }
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    size_t tam_ = 0;
};

// Cosseno e maior desvio absoluto entre dois vetores.
void medir(const std::vector<float>& a, const std::vector<float>& b,
           double* cos, double* maxd) {
    double ab = 0, aa = 0, bb = 0, md = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        ab += (double)a[i] * (double)b[i];
        aa += (double)a[i] * (double)a[i];
        bb += (double)b[i] * (double)b[i];
        md = std::max(md, std::fabs((double)a[i] - (double)b[i]));
    }
    *cos = (aa > 0 && bb > 0) ? ab / std::sqrt(aa * bb) : 1.0;
    *maxd = md;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace winnex_nano;
    if (argc < 3) {
        std::printf("uso: %s <model.safetensors> <model.wnxf> [limiar_maxd]\n", argv[0]);
        return 2;
    }
    // O limiar é de DESVIO ABSOLUTO, e o padrão vem do §121.34: uma entrada
    // INT8 com escala por linha erra no máximo meio passo, e meio passo de um
    // peso de magnitude ~0,05 é ~4e-4. Um limiar de 1e-2 separa "quantizado"
    // de "tensor errado" com três ordens de folga — e um tensor de outra
    // camada erra por ordem de grandeza, não por 10%.
    const double limiar = (argc > 3) ? std::atof(argv[3]) : 1e-2;

    MapaArquivo mapa(argv[1]);
    uint64_t off = 0;
    const std::string header = winnex_nano::Safetensors::read_header(argv[1], &off);
    const Safetensors st = winnex_nano::Safetensors::view(
        mapa.base() + off, mapa.tamanho() - off, header);
    Wnxf w(argv[2]);
    std::printf("safetensors: %zu tensores | wnxf: %zu tensores | limiar max|d| %.1e\n",
                st.count(), w.count(), limiar);

    size_t comparados = 0, ruins = 0, ausentes = 0;
    double pior_cos = 1.0;
    std::string pior_nome;
    for (const auto& [nome, t] : st.tensors()) {
        if (nome == "__metadata__") continue;
        if (!w.has(nome)) {
            std::printf("[FALTA] %s\n", nome.c_str());
            ++ausentes;
            continue;
        }
        const auto ref = st.to_float(t);
        const auto got = w.to_float_interface(w.pesos_de(nome));
        if (ref.size() != got.size()) {
            std::printf("[FORMA] %-48s %zu vs %zu\n", nome.c_str(), ref.size(), got.size());
            ++ruins;
            continue;
        }
        double cos = 0, md = 0;
        medir(ref, got, &cos, &md);
        ++comparados;
        if (cos < pior_cos) { pior_cos = cos; pior_nome = nome; }
        // O critério é o desvio absoluto: o cosseno de um tensor de norma
        // pequena (uma norma RMS, ~2560 valores perto de 1) fica alto mesmo
        // quando os valores estão trocados, porque há pouca variância para
        // correlacionar. Foi assim que o round-trip aprovou um arquivo que
        // gera "!!!!".
        if (md > limiar) {
            std::printf("[RUIM ] %-48s cos=%.6f max|d|=%.3e\n",
                        nome.c_str(), cos, md);
            ++ruins;
        }
    }
    std::printf("\ncomparados=%zu ruins=%zu ausentes=%zu | pior cos=%.8f em '%s'\n",
                comparados, ruins, ausentes, pior_cos, pior_nome.c_str());
    return (ruins == 0 && ausentes == 0) ? 0 : 1;
}
