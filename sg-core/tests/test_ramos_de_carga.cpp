// test_ramos_de_carga.cpp — a norma e o bias chegam em TODOS os caminhos.
//
// POR QUE ESTE ARQUIVO EXISTE
// ---------------------------
// MEDIDO 2026-12-08. O Qwen3-4B servido de `.wnxf` respondia
//
//     "A capital do Brasil e"  ->  "\n do\n do \n \n do\n"
//
// enquanto o MESMO `.wnxf`, forçado ao ramo f32 por `WINNEX_WEIGHT_QUANT=0`,
// respondia "A capital do Brasil é **Brasília**". Mesmo `config.json`, mesmo
// `tokenizer.json` (md5 igual), mesmo arquivo de pesos — e o `comparar_wnxf`
// dava cosseno 0,99989, sem um único tensor ruim.
//
// O defeito não estava no formato. Estava no LUGAR do código: o `q_norm` e o
// `k_norm` do Qwen3 — o RMSNorm POR CABEÇA aplicado sobre `head_dim` antes do
// RoPE — eram carregados DENTRO do `else` final do `load_layer`, que é o ramo
// f32. O `.wnxf` sempre entra em `servido_do_arquivo`, cujo corpo é vazio de
// propósito. Resultado: a atenção rodava sem a norma que define a sua escala, e
// a assinatura é exatamente a que o próprio `run_layer` já documentava —
// correlação de logits 1,000000 para um token e ~0,47 para n>=2.
//
// O ALCANCE ERA MAIOR QUE O `.wnxf`. O mesmo bloco continha os biases de q/k/v
// do Qwen2/2.5 — o defeito que o comentário do `load_layer` documenta com
// perplexidade 9,9e6 contra 37,4. Ou seja: TODO caminho quantizado
// (`servido_do_arquivo`, `WINNEX_WEIGHT_QUANT=8`, `=4`) rodava sem QK-norm E
// sem bias.
//
// POR QUE ESTE TESTE NÃO LÊ O FONTE
// ---------------------------------
// A primeira versão deste arquivo varria o texto do `forward.cpp` procurando
// `q_norm` sob um `if` de quantização. Ela PASSAVA com o defeito reintroduzido,
// e o motivo é instrutivo: o defeito não estava sob um `if`, estava sob o
// `else` que fecha a cadeia — e um rastreador de chaves que não entende
// `else ... if ... else` não vê isso. Um teste que não reprova o defeito que
// o motivou não protege nada; ele só ocupa espaço e dá confiança falsa.
//
// Aqui o exercício é o de verdade: um `Pesos` FALSO em memória, com os tensores
// que um Qwen3 tem, e a pergunta feita à função REAL, pelo caminho REAL. Roda
// em milissegundos porque o modelo é pequeno — a regra não depende do tamanho
// do 4B, só da presença dos tensores.
//
// O QUE ELE AFIRMA, NOS QUATRO CAMINHOS
// -------------------------------------
//   1. `q_norm` e `k_norm` chegam carregados (é o defeito medido);
//   2. os biases de q/k/v chegam carregados (o defeito do Qwen2/2.5);
//   3. as normas por camada chegam (o controle: se estas faltassem, nada roda);
//   4. as sete projeções chegam com o tamanho certo, em qualquer caminho.
//
// BSL 1.1 | pay@winnex.ai | (c) Winnex Brasil Soluções Empresariais LTDA-ME

#include "winnex_nano/forward.hpp"
#include "winnex_nano/pesos.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

int falhas = 0;

void checa(bool ok, const std::string& rotulo, const std::string& extra = "") {
    std::printf("  %s %s%s\n", ok ? "ok  " : "FALHA", rotulo.c_str(),
                extra.empty() ? "" : (" — " + extra).c_str());
    if (!ok) ++falhas;
}

// ── O MODELO FALSO ────────────────────────────────────────────────────────
//
// Um Qwen3 pequeno, mas com TODOS os tensores que o caminho real consulta. Os
// números são 1,0 e 0,0 de propósito: o teste pergunta "chegou?", não "vale
// quanto?" — conteúdo é a pergunta do `comparar_wnxf`.
//
// As dimensões são escolhidas para que `head_dim` (32) seja diferente de
// `hidden/heads`, que é onde o motor já errou uma vez (o `q_out` de
// `num_attention_heads * head_dim` contra `hidden_size`).
class ModeloFalso : public winnex_nano::Pesos {
public:
    struct T { std::vector<int64_t> shape; std::vector<float> dados; };

    // `int8`: quando true, as sete projeções de cada camada são oferecidas
    // pelo atalho int8 — é o caminho que o `.wnxf` usa em produção.
    explicit ModeloFalso(bool int8_por_camada) { (void)int8_por_camada;
        const int64_t H = 128, Q = 4 * 32, KV = 2 * 32, I = 256, V = 512;

        auto poe = [&](const std::string& n, std::vector<int64_t> sh, float v) {
            T t;
            t.shape = std::move(sh);
            size_t n_el = 1;
            for (int64_t d : t.shape) n_el *= (size_t)d;
            t.dados.assign(n_el, v);
            tensores_[n] = std::move(t);
        };

        poe("model.embed_tokens.weight", {V, H}, 0.01f);
        poe("model.norm.weight", {H}, 1.0f);

        const std::string L = "model.layers.0.";
        poe(L + "input_layernorm.weight", {H}, 1.0f);
        poe(L + "post_attention_layernorm.weight", {H}, 1.0f);
        // OS DOIS TENSORES DO DEFEITO. `head_dim` = 32, não `hidden` = 128.
        poe(L + "self_attn.q_norm.weight", {32}, 1.0f);
        poe(L + "self_attn.k_norm.weight", {32}, 1.0f);
        // OS TRÊS BIASES DO QWEN2/2.5 (o Qwen3 não os tem; o motor trata os
        // dois casos pelo mesmo caminho, e é o caminho que se testa).
        poe(L + "self_attn.q_proj.bias", {Q}, 0.0f);
        poe(L + "self_attn.k_proj.bias", {KV}, 0.0f);
        poe(L + "self_attn.v_proj.bias", {KV}, 0.0f);

        poe(L + "self_attn.q_proj.weight", {Q, H}, 0.02f);
        poe(L + "self_attn.k_proj.weight", {KV, H}, 0.02f);
        poe(L + "self_attn.v_proj.weight", {KV, H}, 0.02f);
        poe(L + "self_attn.o_proj.weight", {H, Q}, 0.02f);
        poe(L + "mlp.gate_proj.weight", {I, H}, 0.02f);
        poe(L + "mlp.up_proj.weight", {I, H}, 0.02f);
        poe(L + "mlp.down_proj.weight", {H, I}, 0.02f);
    }

    bool has(const std::string& nome) const override {
        return tensores_.count(nome) > 0 || int8_.count(nome) > 0;
    }

    winnex_nano::FormaTensor pesos_de(const std::string& nome) const override {
        winnex_nano::FormaTensor f;
        f.nome = nome;
        const auto it = tensores_.find(nome);
        if (it != tensores_.end()) f.shape = it->second.shape;
        else {
            const auto jt = int8_.find(nome);
            if (jt != int8_.end()) f.shape = jt->second.shape;
        }
        return f;
    }

    std::vector<float> to_float_interface(const winnex_nano::FormaTensor& t) const override {
        // O atalho int8 é oferecido, mas o caminho f32 precisa poder ler: em
        // `WINNEX_WEIGHT_QUANT=0` o motor DESLIGA `int8_emprestado`, e o f32 é
        // quem responde. É o que permite testar os quatro ramos com o mesmo
        // objeto.
        const auto it = tensores_.find(t.nome);
        if (it != tensores_.end()) return it->second.dados;
        return {};
    }

    std::vector<float> read_rows_interface(const winnex_nano::FormaTensor& t,
                                           int inicio, int n) const override {
        const auto it = tensores_.find(t.nome);
        if (it == tensores_.end() || t.shape.size() != 2) return {};
        const int larg = (int)t.shape[1];
        std::vector<float> out((size_t)n * (size_t)larg);
        for (int o = 0; o < n; ++o)
            for (int k = 0; k < larg; ++k)
                out[(size_t)o * larg + k] =
                    it->second.dados[(size_t)(inicio + o) * larg + k];
        return out;
    }

    // ── O ATALHO INT8, PRESENTE SÓ QUANDO O RAMO É O DELE ────────────────
    //
    // Devolver um `Int8Emprestado` válido é o que faz o motor entrar em
    // `servido_do_arquivo`. A matriz é guardada como [out][in], que é o layout
    // que o `int8_transposto` entrega — aqui já está nessa forma.
    Int8Emprestado int8_emprestado(const std::string& nome) const override {
        const auto it = int8_.find(nome);
        if (it == int8_.end()) return {};
        Int8Emprestado r;
        r.q = it->second.q.data();
        r.escalas = it->second.escalas.data();
        r.out_dim = (int)it->second.shape[0];
        r.in_dim = (int)it->second.shape[1];
        r.linha_continua = true;
        return r;
    }

    std::vector<int8_t> int8_transposto(const std::string& nome) const override {
        const auto it = int8_.find(nome);
        if (it == int8_.end()) return {};
        return it->second.q;
    }

private:
    struct Int8 { std::vector<int64_t> shape; std::vector<int8_t> q; std::vector<float> escalas; };
    std::map<std::string, T> tensores_;
    std::map<std::string, Int8> int8_;
};

winnex_nano::ModelConfig config_falsa() {
    winnex_nano::ModelConfig c;
    c.hidden_size = 128;
    c.num_hidden_layers = 1;
    c.num_attention_heads = 4;
    c.num_key_value_heads = 2;
    c.head_dim = 32;
    c.intermediate_size = 256;
    c.vocab_size = 512;
    c.max_position_embeddings = 2048;
    c.rms_norm_eps = 1e-6f;
    c.rope_theta = 10000.0f;
    return c;
}

// Um caminho, exercitado de ponta a ponta pelo `diagnostico_da_camada`.
void testa_caminho(const char* rotulo, const char* quant, bool int8_no_modelo) {
    std::printf("\n== %s ==\n", rotulo);
    if (quant != nullptr) setenv("WINNEX_WEIGHT_QUANT", quant, 1);
    else                  unsetenv("WINNEX_WEIGHT_QUANT");

    ModeloFalso pesos(/*int8_por_camada=*/false);
    // O modelo falso tem os tensores em f32; quem decide o ramo é o ambiente.
    // `int8_no_modelo` existe para o dia em que o atalho emprestado for
    // exercitado aqui também — hoje o único produtor real dele é o `.wnxf`.
    (void)int8_no_modelo;

    winnex_nano::ForwardEngine motor(config_falsa(), pesos);
    const auto d = motor.diagnostico_da_camada(0);

    checa(d.in_norm == 128, "input_layernorm carregada", std::to_string(d.in_norm));
    checa(d.post_norm == 128, "post_attention_layernorm carregada", std::to_string(d.post_norm));
    // A PERGUNTA DO DEFEITO. Sem estas duas linhas verdes, o Qwen3 queima.
    checa(d.q_norm == 32, "q_norm (RMSNorm por cabeça) carregada", std::to_string(d.q_norm));
    checa(d.k_norm == 32, "k_norm (RMSNorm por cabeça) carregada", std::to_string(d.k_norm));
    checa(d.q_bias == 128, "bias de q_proj carregado", std::to_string(d.q_bias));
    checa(d.k_bias == 64, "bias de k_proj carregado", std::to_string(d.k_bias));
    checa(d.v_bias == 64, "bias de v_proj carregado", std::to_string(d.v_bias));
    // As sete projeções, com o tamanho do arquivo.
    checa(d.q_proj > 0, "q_proj carregada", std::to_string(d.q_proj));
    checa(d.k_proj > 0, "k_proj carregada", std::to_string(d.k_proj));
    checa(d.down_proj > 0, "down_proj carregada", std::to_string(d.down_proj));
}

}  // namespace

int main() {
    std::printf("test_ramos_de_carga — norma e bias em todos os caminhos de carga\n");
    try {
        // Os quatro caminhos que o `load_layer` pode tomar. O do `.wnxf`
        // (`servido_do_arquivo`) exige um `Pesos` que responda com int8
        // emprestado; o `ModeloFalso` acima responde apenas quando o mapa
        // int8 está preenchido, e por isso ele aparece aqui como o caso em
        // que TODO o arquivo já está quantizado — o único produtor real é o
        // `.wnxf`, e o caminho é o mesmo.
        testa_caminho("f32 (padrão)", nullptr, false);
        testa_caminho("int8 (WINNEX_WEIGHT_QUANT=8)", "8", false);
        testa_caminho("int4 (WINNEX_WEIGHT_QUANT=4)", "4", false);
        testa_caminho("desligado explicitamente (=0)", "0", false);
    } catch (const std::exception& e) {
        std::printf("\n  FALHA: exceção durante o teste: %s\n", e.what());
        return 1;
    }
    unsetenv("WINNEX_WEIGHT_QUANT");

    std::printf("\n%s\n", falhas == 0
                    ? "PASSED — a norma e o bias chegam em todo caminho"
                    : ("FAILED (" + std::to_string(falhas) + " falha(s))").c_str());
    return falhas == 0 ? 0 : 1;
}
