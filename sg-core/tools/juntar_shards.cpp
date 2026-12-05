// juntar_shards.cpp — o `sg_converter` lê UM arquivo; o 14B vem em seis.
//
// POR QUE ESTA FERRAMENTA EXISTE
// ==============================
// `tools/converter.cpp` recebe `<in.safetensors> <out.wnxf>` e escreve o
// índice do `.wnxf` inteiro de uma vez. Ele nunca foi exercitado com um
// checkpoint em SHARDS, e o Qwen/WebWorld-14B vem em seis arquivos de ~4,9 GB
// mais o `embed_tokens` (que num vocabulário de 151.936 × 5120 é o maior
// tensor isolado do modelo).
//
// A opção óbvia — ensinar o conversor a ler todos os shards — funcionaria,
// mas o pico de RAM dele é o que decide: ele chama `st.valores(nome)`, que
// devolve o tensor inteiro em f32. Um `embed_tokens` de 151936×5120 em f32
// são 3,1 GB, e o conversor ainda aloca `bytes` e `q` do mesmo tamanho ao
// lado. Somando os quatro vetores, um único tensor passa de 9 GB.
//
// ESTA FERRAMENTA FAZ A OUTRA COISA: junta os shards em UM arquivo que o
// conversor já sabe ler, e usa `mmap` em vez de `read`. As páginas dos shards
// entram no page cache conforme são copiadas e podem ser descartadas, então o
// RSS não cresce com o tamanho do modelo — cresce com o buffer de cópia.
//
// O QUE ELA NÃO FAZ: não reordena, não quantiza, não interpreta. Ela copia
// cabeçalhos e bytes. Um tensor que apareça em dois shards é ERRO (o
// `Safetensors::parse_header` já documenta "primeiro shard que declarar um
// nome vence", e para uma junção silenciar isso seria escolher um dos dois
// sem dizer).
//
// Uso: juntar_shards <dir-do-modelo> <saida.safetensors>
//
// BSL 1.1 | pay@winnex.ai

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "winnex_nano/safetensors.hpp"

namespace {

// Um shard aberto por mmap. Fecha no destrutor mesmo se algo lançar.
class Mapa {
public:
    explicit Mapa(const std::string& caminho) {
        fd_ = ::open(caminho.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("nao abriu " + caminho);
        struct stat st {};
        if (::fstat(fd_, &st) != 0) { ::close(fd_); throw std::runtime_error("fstat " + caminho); }
        tam_ = static_cast<std::size_t>(st.st_size);
        if (tam_ == 0) { ::close(fd_); throw std::runtime_error("vazio: " + caminho); }
        void* p = ::mmap(nullptr, tam_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) { ::close(fd_); throw std::runtime_error("mmap " + caminho); }
        base_ = static_cast<const uint8_t*>(p);
    }
    ~Mapa() {
        if (base_ != nullptr) ::munmap(const_cast<uint8_t*>(base_), tam_);
        if (fd_ >= 0) ::close(fd_);
    }
    Mapa(const Mapa&) = delete;
    Mapa& operator=(const Mapa&) = delete;

    const uint8_t* base() const { return base_; }
    std::size_t tamanho() const { return tam_; }

private:
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    std::size_t tam_ = 0;
};

// O cabeçalho de um safetensors: uint64 de comprimento + JSON.
std::size_t comprimento_do_header(const Mapa& m) {
    if (m.tamanho() < 8) throw std::runtime_error("arquivo menor que 8 bytes");
    uint64_t n = 0;
    std::memcpy(&n, m.base(), 8);
    if (n == 0 || n > m.tamanho() - 8) throw std::runtime_error("header_len invalido");
    return static_cast<std::size_t>(n);
}

// Junta os cabeçalhos numa string JSON de UM nível, remapeando os
// `data_offsets` para o offset absoluto no arquivo de saída.
//
// A ORDEM DOS TENSORES É A DO ÍNDICE (alfabética), e não a dos shards: o
// `Safetensors::parse_header` de quem lê não depende de ordem, mas uma junção
// determinística faz o mesmo modelo produzir o mesmo arquivo duas vezes — o
// que é o que permite comparar duas conversões.
struct TensorNoHeader {
    std::string nome;
    std::string meta;          // cópia literal do objeto JSON do tensor
    uint64_t inicio_rel = 0;   // offset relativo ao payload do shard de origem
    uint64_t fim_rel = 0;
    std::size_t shard = 0;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("uso: %s <dir-do-modelo> <saida.safetensors>\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    const std::string saida = argv[2];

    try {
        // ── 1. QUAIS SHARDS EXISTEM ─────────────────────────────────────
        //
        // A lista vem do `.index.json` quando existe, e não de um `glob`: o
        // glob pegaria um shard parcial de um download interrompido, e o
        // resultado seria um modelo com tensores faltando que só falha na
        // hora de carregar.
        std::vector<std::string> shards;
        {
            const std::string idx = dir + "/model.safetensors.index.json";
            std::ifstream f(idx);
            if (!f) throw std::runtime_error("sem " + idx + " — nao sei quais shards compoem o modelo");
            const std::string txt((std::istreambuf_iterator<char>(f)),
                                  std::istreambuf_iterator<char>());
            std::size_t p = 0;
            while ((p = txt.find("model-", p)) != std::string::npos) {
                const std::size_t fim = txt.find('"', p);
                if (fim == std::string::npos) break;
                const std::string nome = txt.substr(p, fim - p);
                if (std::find(shards.begin(), shards.end(), nome) == shards.end())
                    shards.push_back(nome);
                p = fim + 1;
            }
        }
        if (shards.empty()) throw std::runtime_error("index sem shards");
        std::sort(shards.begin(), shards.end());
        std::printf("modelo: %zu shards\n", shards.size());

        std::vector<std::unique_ptr<Mapa>> mapas;
        std::map<std::string, TensorNoHeader> tensores;
        std::string meta_global;              // __metadata__, se houver

        for (std::size_t s = 0; s < shards.size(); ++s) {
            const std::string caminho = dir + "/" + shards[s];
            auto m = std::make_unique<Mapa>(caminho);
            const std::size_t hl = comprimento_do_header(*m);
            const std::string header(reinterpret_cast<const char*>(m->base() + 8), hl);
            std::printf("  [%zu/%zu] %s  header=%zu bytes\n", s + 1, shards.size(),
                        shards[s].c_str(), hl);

            // ── A LEITURA DO JSON É POSICIONAL, E NÃO UM PARSER ─────────
            //
            // Um safetensors é `{"nome":{"dtype":"BF16","shape":[..],
            // "data_offsets":[a,b]}, ...}`. Um parser de JSON completo é
            // ~300 linhas que ninguém vai testar; o que se precisa é achar
            // cada par `"nome":{...}` e os dois números de `data_offsets`.
            // Extrair isso do vencedor é a mesma escolha que o `onnx.cpp`
            // já faz (§150), pelo mesmo motivo.
            std::size_t p = 0;
            while ((p = header.find('"', p)) != std::string::npos) {
                const std::size_t fim_nome = header.find('"', p + 1);
                if (fim_nome == std::string::npos) break;
                const std::string nome = header.substr(p + 1, fim_nome - p - 1);
                p = fim_nome + 1;
                // Depois do nome vem `:` e `{`. Espaços são permitidos.
                std::size_t abre = header.find('{', p);
                if (abre == std::string::npos) break;
                // O objeto termina no primeiro `}` — os campos internos
                // (`shape` é um array, `data_offsets` também) não aninham
                // objetos. Por isso é seguro.
                const std::size_t fecha = header.find('}', abre);
                if (fecha == std::string::npos) break;
                const std::string corpo = header.substr(abre, fecha - abre + 1);
                p = fecha + 1;

                if (nome == "__metadata__") { meta_global = corpo; continue; }

                const std::size_t off = corpo.find("data_offsets");
                if (off == std::string::npos)
                    throw std::runtime_error("tensor '" + nome + "' sem data_offsets");
                const std::size_t col1 = corpo.find(':', off);
                const std::size_t virgula = corpo.find(',', col1);
                const std::size_t ini = corpo.find_first_of("0123456789", col1);
                const std::size_t virgula_fim = corpo.find(',', virgula + 1);
                const std::size_t ini2 = corpo.find_first_of("0123456789", virgula + 1);
                if (ini == std::string::npos || ini2 == std::string::npos)
                    throw std::runtime_error("data_offsets ilegivel em '" + nome + "'");
                (void)virgula_fim;
                TensorNoHeader t;
                t.nome = nome;
                t.meta = corpo;
                t.inicio_rel = std::stoull(corpo.substr(ini, virgula - ini));
                t.fim_rel = std::stoull(corpo.substr(ini2));
                t.shard = s;
                if (tensores.count(nome))
                    throw std::runtime_error(
                        "tensor '" + nome + "' aparece em dois shards — juntar "
                        "silenciosamente escolheria um dos dois");
                tensores.emplace(nome, std::move(t));
            }
            mapas.push_back(std::move(m));
        }

        // ── 2. O CABEÇALHO NOVO, COM OFFSETS ABSOLUTOS ──────────────────
        //
        // O payload de cada shard é copiado em sequência. O offset absoluto
        // de um tensor é: (bytes já copiados) + data_offsets[0] do shard.
        // Como os shards são copiados INTEIROS e na ordem, basta acumular.
        uint64_t cursor = 0;
        std::vector<uint64_t> inicio_do_shard(mapas.size(), 0);
        for (std::size_t s = 0; s < mapas.size(); ++s) {
            const std::size_t hl = comprimento_do_header(*mapas[s]);
            inicio_do_shard[s] = cursor;
            cursor += mapas[s]->tamanho() - 8 - hl;
        }
        std::printf("payload total: %.2f GB\n", cursor / 1e9);

        std::string cabeca = "{";
        if (!meta_global.empty()) cabeca += "\"__metadata__\":" + meta_global + ",";
        bool primeiro = true;
        for (auto& [nome, t] : tensores) {
            if (!primeiro) cabeca += ",";
            primeiro = false;
            // Reescreve os dois números de `data_offsets` com o offset novo.
            const uint64_t a = inicio_do_shard[t.shard] + t.inicio_rel;
            const uint64_t b = inicio_do_shard[t.shard] + t.fim_rel;
            std::size_t off = t.meta.find("data_offsets");
            std::size_t col1 = t.meta.find(':', off);
            std::size_t virgula = t.meta.find(',', col1);
            std::size_t fecha_arr = t.meta.find(']', virgula);
            const std::string antes = t.meta.substr(0, col1 + 1);
            const std::string depois = t.meta.substr(fecha_arr);
            char nums[96];
            std::snprintf(nums, sizeof nums, "[%llu,%llu", (unsigned long long)a,
                          (unsigned long long)b);
            cabeca += "\"" + nome + "\":" + antes + nums + depois;
        }
        cabeca += "}";

        // O JSON tem de caber em múltiplo de 8: o padrão do formato alinha o
        // payload em 8 bytes, e o leitor desta árvore assume isso.
        while ((8 + cabeca.size()) % 8 != 0) cabeca += " ";

        std::ofstream f(saida, std::ios::binary);
        if (!f) throw std::runtime_error("nao criou " + saida);
        const uint64_t hl = cabeca.size();
        f.write(reinterpret_cast<const char*>(&hl), 8);
        f.write(cabeca.data(), static_cast<std::streamsize>(cabeca.size()));

        // ── 3. OS BYTES, SHARD A SHARD ──────────────────────────────────
        const std::size_t BUF = 64u << 20;    // 64 MB: RSS não cresce com o modelo
        std::vector<char> buffer(BUF);
        for (std::size_t s = 0; s < mapas.size(); ++s) {
            const std::size_t h = comprimento_do_header(*mapas[s]);
            const uint8_t* p = mapas[s]->base() + 8 + h;
            std::size_t resta = mapas[s]->tamanho() - 8 - h;
            while (resta > 0) {
                const std::size_t passo = std::min(resta, BUF);
                std::memcpy(buffer.data(), p, passo);
                f.write(buffer.data(), static_cast<std::streamsize>(passo));
                p += passo;
                resta -= passo;
            }
            std::printf("  copiado %s (%.2f GB)\n", shards[s].c_str(),
                        (mapas[s]->tamanho() - 8 - h) / 1e9);
            // DERRUBA AS PAGINAS DESTE SHARD. Sem isto o page cache acumula
            // 29,5 GB e o kernel começa a descartar o que está em uso.
            ::madvise(const_cast<uint8_t*>(mapas[s]->base()), mapas[s]->tamanho(),
                      MADV_DONTNEED);
        }
        f.close();

        // ── 4. A PROVA: o arquivo juntado abre pelo LEITOR DA ÁRVORE ────
        //
        // Escrever 29 GB e dizer "pronto" sem reabrir é a classe de defeito
        // que esta árvore registra desde o §174.48 ("o binário corrigido não
        // era o servido"). Se o cabeçalho que eu montei estiver errado em um
        // byte, é aqui que aparece.
        //
        // ── COM `view()`, NÃO COM O CONSTRUTOR (§197) ──────────────────
        //
        // MEDIDO 2026-12-02: a primeira versão usava `Safetensors verif(saida)`,
        // que COPIA o payload inteiro para `owned_` (safetensors.cpp:97). Num
        // arquivo de 29,5 GB isso pede 29,5 GB de RSS — e o processo morreu
        // com SIGKILL (exit 137) DEPOIS de escrever tudo:
        //
        //   oom-kill: task=juntar_shards total-vm:57.7GB anon-rss:21.7GB
        //
        // O `read_header` lê só os KB do cabeçalho e devolve o offset do
        // payload; `view` empresta o ponteiro. RSS passa a ser o mapa, e não
        // o conteúdo — a diferença entre verificar 29 GB e não verificar.
        {
            uint64_t off_payload = 0;
            const std::string header_lido =
                winnex_nano::Safetensors::read_header(saida, &off_payload);
            Mapa verif_mapa(saida);
            const auto verif = winnex_nano::Safetensors::view(
                verif_mapa.base() + off_payload,
                verif_mapa.tamanho() - off_payload, header_lido);
            std::size_t faltando = 0;
            for (auto& [nome, t] : tensores) {
                if (verif.tensors().count(nome) == 0) {
                    std::printf("  FALTA: %s\n", nome.c_str());
                    ++faltando;
                }
            }
            std::printf("verificado: %zu tensores lidos de volta, %zu faltando\n",
                        verif.count(), faltando);
            return faltando == 0 ? 0 : 1;
        }

    } catch (const std::exception& e) {
        std::printf("[FAIL] %s\n", e.what());
        return 1;
    }
}
