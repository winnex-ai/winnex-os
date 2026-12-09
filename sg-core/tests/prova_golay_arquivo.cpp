// prova_golay_arquivo.cpp — o detector no ARQUIVO, e não só na função.
//
// O teste `test_golay` prova a primitiva. Este prova o caminho real: escreve um
// `.wnxf`, corrompe bits no SELO de um tensor, e lê de volta com o `Wnxf` — o
// mesmo leitor que abre o modelo de produção. A pergunta não é "a função
// decodifica", é "o arquivo avisa quando o selo foi mexido, e continua abrindo
// quando o dano está no raio de correção".
//
// Layout do cabeçalho (v2): 16 bytes de cabeçalho, entradas de 112 bytes; o
// selo de Golay fica em entrada + 56 (nome) + 52 = entrada + 108.

#include "winnex_nano/wnxf.hpp"

#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

int g_ok = 0, g_falhas = 0;
void check(bool c, const char* w) {
    if (c) { ++g_ok; std::printf("  ok    %s\n", w); }
    else   { ++g_falhas; std::printf("  FALHA %s\n", w); }
}

constexpr size_t kInicioIndice = 16;
constexpr size_t kTamEntrada   = 112;
constexpr size_t kOffGolay     = 56 + 52;   // nome (56) + tipo/n_dims/dims/off/n_bytes (52)

// Inverte `nbits` bits do selo de Golay do tensor `indice`, no arquivo `caminho`.
void corromper_selo(const std::string& caminho, size_t indice, int nbits) {
    const size_t pos = kInicioIndice + indice * kTamEntrada + kOffGolay;
    std::fstream f(caminho, std::ios::in | std::ios::out | std::ios::binary);
    uint32_t v = 0;
    f.seekg((std::streamoff)pos);
    f.read(reinterpret_cast<char*>(&v), 4);
    for (int b = 0; b < nbits; ++b) v ^= (1u << (b * 3));   // bits espalhados
    f.seekp((std::streamoff)pos);
    f.write(reinterpret_cast<const char*>(&v), 4);
}

// Inverte 1 bit do PAYLOAD do primeiro tensor: o selo não muda, então o CRC
// recalculado tem de divergir do selo.
//
// O `offset` gravado na entrada é relativo ao INÍCIO DO PAYLOAD, não ao
// arquivo. MEDIDO aqui: escrever em `offset` absoluto caiu no byte 0 — que é
// o cabeçalho — e o arquivo continuou íntegro. O começo do payload é
// `alinhar(16 + n * 112)`, com alinhamento de 64.
void corromper_payload(const std::string& caminho) {
    std::fstream f(caminho, std::ios::in | std::ios::out | std::ios::binary);
    uint32_t n = 0;
    f.seekg(8); f.read(reinterpret_cast<char*>(&n), 4);
    const size_t cru = kInicioIndice + (size_t)n * kTamEntrada;
    const size_t inicio_payload = (cru + 63) / 64 * 64;
    // lê offset (relativo ao payload) e n_bytes da entrada 0
    const size_t e = kInicioIndice;
    uint64_t off = 0;
    f.seekg((std::streamoff)(e + 56 + 40)); f.read(reinterpret_cast<char*>(&off), 8);
    char b = 0;
    const size_t alvo = inicio_payload + (size_t)off;
    f.seekg((std::streamoff)alvo); f.read(&b, 1);
    b ^= 0x01;
    f.seekp((std::streamoff)alvo); f.write(&b, 1);
    std::printf("      payload comeca em %zu; byte alterado em %zu\n",
                inicio_payload, alvo);
}

}  // namespace

int main() {
    using namespace winnex_nano;

    // Um arquivo pequeno, com 3 tensores de tipos diferentes.
    std::map<std::string, std::vector<float>> dados;
    std::map<std::string, std::vector<int64_t>> formas;
    dados["camada.0.weight"] = std::vector<float>(256 * 64, 0.5f);
    formas["camada.0.weight"] = {256, 64};
    dados["camada.0.bias"] = std::vector<float>(256, 0.25f);
    formas["camada.0.bias"] = {256};
    dados["norm.weight"] = std::vector<float>(2560, 1.0f);
    formas["norm.weight"] = {2560};

    const std::string base = "/tmp/prova_golay.wnxf";
    {
        WnxfOpcoes op;
        std::string erro;
        if (escrever_wnxf(base, dados, formas, op, &erro) == 0) {
            std::printf("[FAIL] escritor: %s\n", erro.c_str());
            return 1;
        }
    }
    std::printf("arquivo de prova escrito: %s\n", base.c_str());

    // O CAMINHO E' PARAMETRO. MEDIDO 2026-12-09: a primeira versao deste teste
    // capturava `base` dentro do lambda e abria SEMPRE o arquivo intacto — os
    // casos de 4 bits e de payload "passavam" abrindo um arquivo que ninguem
    // tinha tocado. Um teste que abre o arquivo errado reprova ou aprova por
    // engano, e aqui aprovava: e' o mesmo defeito do §6.3 por outra porta.
    auto abrir = [](const std::string& caminho, const std::string& rotulo) {
        std::printf("\n== %s ==\n", rotulo.c_str());
        try {
            Wnxf w(caminho);
            std::printf("      abriu: %zu tensores, corrompidos=%zu, bits_corrigidos=%zu\n",
                        w.count(), w.tensores_corrompidos(), w.bits_corrigidos());
            return std::make_pair(true, w.bits_corrigidos());
        } catch (const std::exception& e) {
            std::printf("      RECUSOU: %s\n", e.what());
            return std::make_pair(false, (size_t)0);
        }
    };

    // ── controle: intacto abre, 0 bits corrigidos ───────────────────────
    {
        auto [ok, bits] = abrir(base, "arquivo intacto (controle positivo)");
        check(ok, "arquivo intacto abre");
        check(bits == 0, "e reporta 0 bits corrigidos (nada a corrigir)");
    }

    // ── 1, 2 e 3 bits no selo: abre E conta a correção ──────────────────
    for (int nbits : {1, 2, 3}) {
        std::string copia = base + ".b" + std::to_string(nbits);
        std::system(("cp " + base + " " + copia).c_str());
        corromper_selo(copia, 0, nbits);
        const std::string rot = "selo com " + std::to_string(nbits) + " bit(s) invertido(s)";
        std::printf("\n== %s ==\n", rot.c_str());
        bool ok = false; size_t bits = 0;
        try {
            Wnxf w(copia);
            ok = true; bits = w.bits_corrigidos();
            std::printf("      abriu: corrompidos=%zu, bits_corrigidos=%zu\n",
                        w.tensores_corrompidos(), bits);
        } catch (const std::exception& e) {
            std::printf("      RECUSOU: %s\n", e.what());
        }
        check(ok, "abre (o dano esta' dentro do raio de correcao)");
        check(bits >= (size_t)nbits, "e reporta os bits corrigidos");
    }

    // ── 4 bits no selo: tem de RECUSAR ──────────────────────────────────
    {
        std::string copia = base + ".b4";
        std::system(("cp " + base + " " + copia).c_str());
        corromper_selo(copia, 0, 4);
        auto [ok, bits] = abrir(copia, "selo com 4 bits invertidos (fora do raio)");
        check(!ok, "RECUSA: 4 bits nao sao corrigiveis, e o leitor diz isso");
    }

    // ── dano no PAYLOAD: o selo confere, o CRC não ──────────────────────
    {
        std::string copia = base + ".dano";
        std::system(("cp " + base + " " + copia).c_str());
        corromper_payload(copia);
        auto [ok, bits] = abrir(copia, "payload com 1 byte alterado (selo intacto)");
        check(!ok, "RECUSA: o CRC recalculado nao bate com o selo");
    }

    std::printf("\n%d ok, %d falha(s)\n", g_ok, g_falhas);
    if (g_falhas) { std::printf("ALL TESTS FAILED\n"); return 1; }
    std::printf("ALL TESTS PASSED\n");
    return 0;
}
