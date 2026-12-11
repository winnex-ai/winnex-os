// test_gguf.cpp — a peça 0 provada contra o par de referência (§110.5).
//
// O TESTE QUE IMPORTA NÃO É "ABRE SEM ERRO". É que o mesmo modelo, lido dos
// dois formatos, devolva o MESMO tensor. A máquina tem o par:
//
//   GGUF         winnex-models/qwen3-embedding-0.6b/model-f16.gguf      (F16)
//   safetensors  .winnex-men/hf/.../Qwen3-Embedding-0.6B/model.safetensors
//
// Os dois são o mesmo Qwen3-Embedding-0.6B, e é isso que permite comparar
// valor a valor em vez de confiar no header.
//
// Os caminhos vêm do ambiente (WINNEX_GGUF_REF / WINNEX_ST_REF) porque estes
// arquivos vivem fora da árvore. Sem eles o teste não falha: ele diz por que
// não rodou — um teste que passa por não ter entrada é pior que nenhum.

#include "winnex_nano/gguf.hpp"
#include "winnex_nano/safetensors.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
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
    if (cond) ok(nome);
    else falha(nome, detalhe);
}

// Cosine entre dois vetores. É a métrica certa aqui: a dequantização muda
// escala e arredondamento, mas não a DIREÇÃO — e a direção é o que o modelo
// usa. Um erro de layout (transposta, bloco deslocado) colapsa o cosseno;
// um erro de arredondamento não.
double cosseno(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double num = 0, na = 0, nb = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        num += (double)a[i] * b[i];
        na  += (double)a[i] * a[i];
        nb  += (double)b[i] * b[i];
    }
    if (na == 0 || nb == 0) return 0.0;
    return num / (std::sqrt(na) * std::sqrt(nb));
}

std::string env(const char* k) {
    const char* v = std::getenv(k);
    return v ? v : "";
}

}  // namespace

int main() {
    using namespace winnex_nano;

    std::printf("=== gguf: leitura do cabecalho e equivalencia com safetensors ===\n\n");

    const std::string caminho_gguf = env("WINNEX_GGUF_REF");
    const std::string caminho_st   = env("WINNEX_ST_REF");

    if (caminho_gguf.empty() || caminho_st.empty()) {
        // 77 e' o skip do CTest, como no test_weight_quant e no test_wnxf.
        //
        // MEDIDO 2026-12-11: aqui estava `return 0`, e sem
        // `SKIP_RETURN_CODE` no CMakeLists. O teste dizia em texto que nao
        // tinha rodado e o ctest imprimia `Passed` — o relatorio somava este
        // alvo aos verdes. Nao apareceu em `LastTestsDisabled.log` (so' 5
        // nomes) e `run.py` nao o contava em `_pulados_no_ctest`, que casa
        // `***Skipped` no console. O comentario do `test_wnxf.cpp` ja' dizia
        // "como no test_gguf" — a intencao estava escrita, o codigo nao.
        std::printf("  [SKIP] sem WINNEX_GGUF_REF / WINNEX_ST_REF —\n"
                    "         o par de referencia (mesmo modelo nos dois formatos)\n"
                    "         vive fora da arvore. Teste NAO executado.\n");
        return 77;
    }

    Gguf g(caminho_gguf);
    std::printf("  arquivo   : %s\n", caminho_gguf.c_str());
    std::printf("  versao    : %u\n", g.versao());
    std::printf("  tensores  : %zu\n", g.count());
    std::printf("  metadados : %zu\n", g.meta().size());
    std::printf("  payload   : %.1f MB\n\n", g.tamanho_payload() / 1e6);

    // ── 1. O CABEÇALHO DIZ O QUE O config.json DIZ ────────────────────────
    {
        const auto* arq = g.valor("general.architecture");
        checa("general.architecture existe", arq != nullptr);
        if (arq) {
            checa("arquitetura = qwen3", arq->como_string("general.architecture") == "qwen3",
                  "veio '" + arq->s + "'");
        }
        const auto* blocos = g.valor("qwen3.block_count");
        checa("qwen3.block_count existe (prefixo do modelo, nao 'qwen2')", blocos != nullptr);
        if (blocos) checa("block_count = 28", blocos->como_int("qwen3.block_count") == 28);
        const auto* emb = g.valor("qwen3.embedding_length");
        if (emb) checa("embedding_length = 1024", emb->como_int("qwen3.embedding_length") == 1024);
        const auto* cab = g.valor("qwen3.attention.head_count");
        if (cab) checa("attention.head_count = 16", cab->como_int("qwen3.attention.head_count") == 16);
        const auto* kv = g.valor("qwen3.attention.head_count_kv");
        if (kv) checa("attention.head_count_kv = 8", kv->como_int("qwen3.attention.head_count_kv") == 8);
    }

    // ── 2. A PONTE DE NOMES FECHA A CONTA ─────────────────────────────────
    {
        checa("token_embd -> embed_tokens",
              nome_hf_de("token_embd.weight") == "model.embed_tokens.weight");
        checa("blk.0.attn_q -> self_attn.q_proj",
              nome_hf_de("blk.0.attn_q.weight") == "model.layers.0.self_attn.q_proj.weight");
        checa("blk.27.ffn_down -> mlp.down_proj",
              nome_hf_de("blk.27.ffn_down.weight") == "model.layers.27.mlp.down_proj.weight");
        // Os dois que um leitor escrito para Llama esquece.
        checa("blk.0.attn_q_norm -> self_attn.q_norm",
              nome_hf_de("blk.0.attn_q_norm.weight") == "model.layers.0.self_attn.q_norm.weight");
        checa("blk.0.attn_k_norm -> self_attn.k_norm",
              nome_hf_de("blk.0.attn_k_norm.weight") == "model.layers.0.self_attn.k_norm.weight");

        // A conta: toda camada tem de mapear para um nome DIFERENTE do de
        // entrada, e o total tem de ser 11 por camada.
        int mapeados = 0;
        for (const auto& [nome, t] : g.tensores()) {
            if (nome.rfind("blk.", 0) == 0 && nome_hf_de(nome) != nome) ++mapeados;
        }
        checa("28 camadas x 11 tensores = 308 mapeados",
              mapeados == 308, "veio " + std::to_string(mapeados));
    }

    // ── 3. A ORDEM DE DIMENSÕES ESTÁ INVERTIDA, E `shape` CORRIGE ────────
    {
        const std::string gguf_nome = "token_embd.weight";
        const auto& t = g.get(gguf_nome);
        const auto s = g.shape(gguf_nome);
        // O arquivo grava [colunas, linhas] = [1024, 151669].
        checa("dims crus do GGUF = [1024, 151669]",
              t.dims.size() == 2 && t.dims[0] == 1024 && t.dims[1] == 151669,
              "veio [" + std::to_string(t.dims[0]) + ", " + std::to_string(t.dims[1]) + "]");
        // shape() devolve a ordem do safetensors = [linhas, colunas].
        checa("shape() do safetensors = [151669, 1024]",
              s.size() == 2 && s[0] == 151669 && s[1] == 1024,
              "veio [" + std::to_string(s[0]) + ", " + std::to_string(s[1]) + "]");
    }

    // ── 4. O TESTE DE VERDADE: GGUF == safetensors, tensor a tensor ──────
    {
        Safetensors st(caminho_st);
        std::printf("\n  safetensors: %zu tensores\n", st.count());

        // Compara o que o forward usa de fato: um tensor de cada tipo.
        //   token_embd   F16  (o maior, e o que o read_rows consome)
        //   output_norm  F32
        //   blk.0.attn_norm F32
        //   blk.0.ffn_down  F16
        struct Caso { const char* gguf; };
        const Caso casos[] = {
            {"token_embd.weight"},
            {"output_norm.weight"},
            {"blk.0.attn_norm.weight"},
            {"blk.0.ffn_down.weight"},
            {"blk.0.attn_q_norm.weight"},
        };
        for (const auto& c : casos) {
            const std::string hf = nome_hf_de(c.gguf);
            if (!st.has(hf)) {
                // O safetensors do sentence_transformers remove o prefixo
                // `model.` — o mesmo caso que o §83 resolveu no forward.
                std::string alt = hf;
                if (alt.rfind("model.", 0) == 0) alt = alt.substr(6);
                if (!st.has(alt)) {
                    falha(std::string("equivalencia ") + c.gguf, "nao achei " + hf + " no safetensors");
                    continue;
                }
                const auto a = g.to_float(c.gguf);
                const auto b = st.to_float(st.get(alt));
                const double cos = cosseno(a, b);
                char buf[128];
                std::snprintf(buf, sizeof buf, "n=%zu/%zu cos=%.9f", a.size(), b.size(), cos);
                checa(std::string("equivalencia ") + c.gguf, cos > 0.999999, buf);
                continue;
            }
            const auto a = g.to_float(c.gguf);
            const auto b = st.to_float(st.get(hf));
            const double cos = cosseno(a, b);
            char buf[128];
            std::snprintf(buf, sizeof buf, "n=%zu/%zu cos=%.9f", a.size(), b.size(), cos);
            checa(std::string("equivalencia ") + c.gguf, cos > 0.999999, buf);
        }
    }

    // ── 5. read_rows devolve o MESMO que a fatia do tensor inteiro ───────
    {
        const auto inteiro = g.to_float("blk.0.ffn_down.weight");
        const auto s = g.shape("blk.0.ffn_down.weight");
        const int colunas = (int)s[1];
        const auto linhas = g.read_rows("blk.0.ffn_down.weight", 3, 4);
        bool igual = linhas.size() == (size_t)(4 * colunas);
        if (igual) {
            for (int r = 0; r < 4 && igual; ++r) {
                for (int c = 0; c < colunas && igual; ++c) {
                    const float esperado = inteiro[(size_t)(3 + r) * colunas + c];
                    if (linhas[(size_t)r * colunas + c] != esperado) igual = false;
                }
            }
        }
        checa("read_rows(3,4) == fatia do tensor inteiro", igual,
              "n=" + std::to_string(linhas.size()));
    }

    std::printf("\n%d falha(s)\n", falhas);
    return falhas == 0 ? 0 : 1;
}
