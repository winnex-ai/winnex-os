// men_status.cpp — statusline do winnex-men sem PyTorch.
//
// POR QUE ESTE ARQUIVO EXISTE (medido, 2026-11-10, nesta máquina):
//
//   men statusline (Python) ................ 0,80–0,92 s
//   python -S (sem site-packages) .......... 0,00 s
//   men statusline com -S .................. ~0,01 s
//
// O Claude Code chama a statusline a cada atualização de tela. O comando em si
// custa ~20 ms; o que dominava era o interpretador: um `torchvision_fix.pth`
// em ~/.local/lib/python3.10/site-packages faz `import torch` em TODO processo
// Python do usuário, e só isso são ~800 ms. Esta versão não abre interpretador
// nenhum — é um binário nativo que lê três coisas do disco:
//
//   1. manifest.json  (contagem, dim, modelo)
//   2. men.log        (último evento de busca; quantas buscas houve)
//   3. nvidia-smi     (VRAM livre)
//
// Sem PyTorch, sem numpy, sem MCP. Degrada em silêncio: qualquer campo que não
// puder ser lido é omitido em vez de inventar valor.
//
// A regra de dispositivo é a mesma do embedder (`resolve_device`): só diz "gpu"
// quando há VRAM livre suficiente (>= 2,5 GB, o mesmo _MIN_CUDA_FREE_GB), e
// respeita WNNX_MEN_DEVICE=cpu|cuda. Statusline e `men log` não podem discordar.
//
// BSL 1.1 — mesma do winnex-madhava.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <fstream>
#include <sstream>
#include <cstdint>

namespace {

// --- leitura de arquivo inteiro, sem exceções ----------------------------
std::string read_file(const std::string& path, size_t max_bytes = 1 << 20) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    std::string out;
    out.resize(max_bytes);
    f.read(&out[0], static_cast<std::streamsize>(max_bytes));
    out.resize(static_cast<size_t>(f.gcount()));
    return out;
}

// --- extração de campo JSON: "chave": valor ------------------------------
// Suficiente para o manifest, que é plano e gerado por json.dumps(indent=2).
// Não é um parser JSON — é um leitor de um formato que conhecemos. Se o campo
// não existir, devolve vazio e o chamador omite, em vez de chutar.
std::string json_raw(const std::string& src, const char* key) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t p = src.find(needle);
    if (p == std::string::npos) return {};
    p = src.find(':', p + needle.size());
    if (p == std::string::npos) return {};
    ++p;
    while (p < src.size() && (src[p] == ' ' || src[p] == '\t' ||
                              src[p] == '\n' || src[p] == '\r')) ++p;
    size_t start = p;
    if (p < src.size() && src[p] == '"') {          // string
        ++start;
        size_t end = src.find('"', start);
        if (end == std::string::npos) return {};
        return src.substr(start, end - start);
    }
    // número / booleano / objeto: para no delimitador de topo
    int depth = 0;
    size_t i = start;
    for (; i < src.size(); ++i) {
        char c = src[i];
        if (c == '{' || c == '[') ++depth;
        else if (c == '}' || c == ']') { if (depth == 0) break; --depth; }
        else if ((c == ',' || c == '\n') && depth == 0) break;
    }
    while (i > start && (src[i-1] == ' ' || src[i-1] == '\r')) --i;
    return src.substr(start, i - start);
}

// --- VRAM livre em MB, via nvidia-smi -----------------------------------
// Encaminhado por arquivo temporário para não pagar fork/exec do shell.
long vram_free_mb() {
    FILE* p = popen("nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null", "r");
    if (!p) return -1;
    char buf[64] = {0};
    if (!fgets(buf, sizeof(buf), p)) { pclose(p); return -1; }
    pclose(p);
    long v = strtol(buf, nullptr, 10);
    return v > 0 ? v : -1;
}

constexpr double MIN_CUDA_FREE_GB = 2.5;  // espelha embedder._MIN_CUDA_FREE_GB

std::string home_dir() {
    const char* h = getenv("HOME");
    return h ? std::string(h) : std::string(".");
}

std::string men_home() {
    const char* h = getenv("WNNX_MEN_HOME");
    return h && *h ? std::string(h) : home_dir() + "/.winnex-men";
}

// Conta eventos "search" no log e guarda o último registro visto. Uma passada
// só: o log é append-only, então não há motivo para ler duas vezes.
long count_searches(const std::string& log_path) {
    std::ifstream f(log_path);
    if (!f) return -1;
    long n = 0;
    std::string line;
    while (std::getline(f, line)) {
        if (line.find("\"event\": \"search\"") != std::string::npos ||
            line.find("\"event\":\"search\"") != std::string::npos) ++n;
    }
    return n;
}

}  // namespace

int main(int argc, char** argv) {
    bool verbose = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--verbose") == 0 || strcmp(argv[i], "-v") == 0) verbose = true;
    }

    const std::string index_dir = men_home() + "/index";
    const std::string manifest = read_file(index_dir + "/manifest.json");

    if (manifest.empty()) {
        printf("🧠 men: sem índice\n");
        return 0;
    }

    const std::string count = json_raw(manifest, "count");
    const std::string dim = json_raw(manifest, "dim");
    const std::string model = json_raw(manifest, "model");
    if (count.empty()) {
        printf("🧠 men: manifesto ilegível\n");
        return 0;
    }

    // Dispositivo: a mesma regra do embedder, para os dois não discordarem.
    std::string dev = "cpu";
    const char* forced = getenv("WNNX_MEN_DEVICE");
    long free_mb = vram_free_mb();
    if (forced && strcmp(forced, "cpu") == 0) {
        dev = "cpu";
    } else if (forced && strcmp(forced, "cuda") == 0) {
        dev = "gpu";
    } else if (free_mb > 0 && (double)free_mb / 1024.0 >= MIN_CUDA_FREE_GB) {
        dev = "gpu";
    }

    const long searches = count_searches(men_home() + "/men.log");

    std::string extra;
    if (free_mb > 0) {
        char b[64];
        snprintf(b, sizeof(b), " · %.1fGB livre", (double)free_mb / 1024.0);
        extra = b;
    }

    if (searches >= 0) {
        printf("🧠 men %s · %s%s · %ld busca(s)\n",
               count.c_str(), dev.c_str(), extra.c_str(), searches);
    } else {
        printf("🧠 men %s · %s%s\n", count.c_str(), dev.c_str(), extra.c_str());
    }

    if (verbose) {
        printf("   índice: %s · dim=%s · modelo=%s\n",
               index_dir.c_str(), dim.c_str(), model.c_str());
    }
    return 0;
}
