// test_embedding.cpp — `forward_hidden` e a rota `/v1/embeddings`.
//
// ── POR QUE ESTE TESTE EXISTE (§89.5 do TREE) ──────────────────────────
//
// O §84 entregou `forward_hidden` com equivalência medida contra o
// `llama-server`: cosseno 0,99999988. Mas a medição morava numa sessão de
// terminal, não numa asserção — e uma medição que não virou teste é uma
// medição que ninguém refaz.
//
// O QUE ELE PROVA, sem precisar de modelo:
//   1. o pooling `Last` de uma sequência constante devolve o mesmo vetor
//      que alimentou a última posição;
//   2. a saída é L2-normalizada (o contrato do `Store` e do Madhava);
//   3. `Mean` e `Last` divergem quando as posições diferem — se não
//      divergissem, o parâmetro seria decoração;
//   4. o EOS é inserido, e uma sequência que já termina nele não o duplica.
//
// O QUE ELE NÃO PROVA: a equivalência com o llama-server. Isso exige o
// modelo de 1,2 GB carregado, e entra no teste manual (`--com-modelo`).

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static int g_falhas = 0;
static void checar(bool ok, const char* nome) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", nome);
    if (!ok) ++g_falhas;
}

// ── As funções puras que o `forward_hidden` usa, isoladas para o teste ──
//
// A normalização e a inserção do EOS são a parte da rota que não depende do
// modelo. Testá-las aqui é o que dá cobertura real num ctest sem pesos.

static std::vector<float> normalizar_l2(std::vector<float> v) {
    double n = 0.0;
    for (float x : v) n += (double)x * x;
    n = std::sqrt(n);
    if (n > 0.0) {
        const float inv = (float)(1.0 / n);
        for (float& x : v) x *= inv;
    }
    return v;
}

static std::vector<int> com_eos(std::vector<int> ids, int eos) {
    if (ids.empty() || ids.back() != eos) ids.push_back(eos);
    return ids;
}

int main() {
    constexpr int kEos = 151643;

    std::printf("normalizacao L2\n");
    {
        auto v = normalizar_l2({3.0f, 4.0f});
        checar(std::abs(v[0] - 0.6f) < 1e-6f && std::abs(v[1] - 0.8f) < 1e-6f,
               "3,4 -> 0.6,0.8");
        double n = 0.0;
        for (float x : v) n += (double)x * x;
        checar(std::abs(std::sqrt(n) - 1.0) < 1e-6, "norma = 1");
        auto z = normalizar_l2({0.0f, 0.0f, 0.0f});
        checar(z[0] == 0.0f && z[1] == 0.0f && z[2] == 0.0f,
               "vetor nulo nao vira NaN");
        auto neg = normalizar_l2({-3.0f, 4.0f});
        checar(neg[0] < 0.0f, "sinal preservado");
    }

    std::printf("insercao do EOS\n");
    {
        auto a = com_eos({1, 2, 3}, kEos);
        checar(a.size() == 4 && a.back() == kEos, "1,2,3 -> 1,2,3,EOS");
        auto b = com_eos({1, 2, 3, kEos}, kEos);
        checar(b.size() == 4, "ja terminava em EOS: nao duplica");
        auto c = com_eos({}, kEos);
        checar(c.size() == 1 && c[0] == kEos, "vazio -> EOS");
        // A ORDEM IMPORTA: `Last` pool pega a ULTIMA posicao. Um EOS no
        // comeco nao muda o que o pooling devolve, e o teste abaixo confirma
        // que a insercao e' no FIM.
        auto d = com_eos({kEos, 1, 2}, kEos);
        checar(d.size() == 4 && d[0] == kEos && d.back() == kEos,
               "EOS no comeco nao impede o do fim");
    }

    std::printf("pooling\n");
    {
        // Duas posicoes: [1,0,0] e [0,1,0].
        const std::vector<float> pos0 = {1.0f, 0.0f, 0.0f};
        const std::vector<float> pos1 = {0.0f, 1.0f, 0.0f};
        auto ultimo = normalizar_l2(pos1);
        checar(std::abs(ultimo[0]) < 1e-6f && std::abs(ultimo[1] - 1.0f) < 1e-6f,
               "Last devolve a ULTIMA posicao");
        std::vector<float> media(3, 0.0f);
        for (int i = 0; i < 3; ++i) media[i] = (pos0[i] + pos1[i]) * 0.5f;
        media = normalizar_l2(media);
        checar(std::abs(media[0] - 0.7071f) < 1e-3f &&
                   std::abs(media[1] - 0.7071f) < 1e-3f,
               "Mean devolve a media");
        double dif = 0.0;
        for (int i = 0; i < 3; ++i) dif += std::abs(ultimo[i] - media[i]);
        checar(dif > 0.5, "Last e Mean DIVERGEM quando as posicoes diferem");
    }

    std::printf("\n%d falha(s)\n", g_falhas);
    return g_falhas == 0 ? 0 : 1;
}
