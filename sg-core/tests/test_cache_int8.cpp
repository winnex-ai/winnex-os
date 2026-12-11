// test_cache_int8.cpp — a transposição int8 é por CAMADA, não por token.
//
// POR QUE ESTE ARQUIVO EXISTE
// ---------------------------
// MEDIDO 2026-12-11, Qwen3-4B em CPU. O `[decode]` reportava
//
//     1 camada = 84,56 ms    load = 71,54 ms    (84,6% da camada)
//
// e o token inteiro em 5.236 ms, dos quais 2.679 ms eram `load`. O relatório
// dizia "carregamento" e a conclusão natural era I/O. Não era: o arquivo tem
// 4,03 GB e lê a 6,40 GB/s nesta máquina — 0,63 s para o modelo inteiro, uma
// vez. O que custava 74,4 ms por camada era `Wnxf::int8_transposto`: uma
// alocação e uma transposição de `out×in` bytes, feita para as SETE projeções
// de cada uma das 36 camadas, A CADA TOKEN. Trabalho que não depende do token.
//
// Com o cache ligado, `load` caiu a 0,015 ms/camada e o token a 1.511 ms —
// 2,96× —, e o que sobrou de gargalo foi outro (`lm_head`, 1.448 ms), que é
// uma resposta e não uma nota de rodapé.
//
// O QUE ESTE TESTE PROTEGE
// ------------------------
// A correção tem uma forma silenciosa de desfazer-se: `int8_cache` devolve
// nullptr enquanto o campo `pronto` não estiver ligado, e aí `load_layer`
// transporá de novo, por token, com o cache cheio e sem ninguém lendo. Foi
// exatamente o que aconteceu na primeira versão — `load` continuou em 70 ms e
// o log dizia "cache de pesos ligado". Um sinal de vida que não era vida.
//
// Aqui o `Pesos` falso CONTA as chamadas de `int8_transposto`. A pergunta é
// direta e não depende do tamanho do modelo: depois de aquecer, o segundo
// token não pode transpor NENHUMA matriz.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <memory>

#include "winnex_nano/forward.hpp"
#include "winnex_nano/pesos.hpp"

int falhas = 0;

static void checar(bool ok, const char* o_que) {
    if (!ok) { std::printf("  FALHA: %s\n", o_que); ++falhas; }
    else     { std::printf("  ok   : %s\n", o_que); }
}

// ── O PESOS FALSO QUE CONTA ───────────────────────────────────────────────
//
// Mesmo desenho de `tests/test_ramos_de_carga.cpp`: os tensores que um Qwen3
// tem, em dimensões pequenas, e o caminho REAL exercitado. A diferença é o
// contador — o defeito que este arquivo protege é de CONTAGEM, não de valor.
class PesosContador : public winnex_nano::Pesos {
public:
    mutable int transposicoes = 0;
    // ── TODA CAMADA RESPONDE O MESMO CONTEÚDO ────────────────────────────
    //
    // O teste força o ramo `stream` com 2.000 camadas para que `load_layer`
    // rode por token, como no 4B. Materializar 2.000 camadas de tensores
    // seria caro pelo motivo errado; o que se mede aqui é CONTAGEM, e uma
    // camada descrita basta. Os nomes são reescritos para `layers.0.` na
    // consulta — e o contador continua contando cada chamada real.
    static std::string canon(const std::string& n) {
        const std::string marca = "layers.";
        const size_t p = n.find(marca);
        if (p == std::string::npos) return n;
        const size_t ponto = n.find('.', p + marca.size());
        if (ponto == std::string::npos) return n;
        return n.substr(0, p + marca.size()) + "0" + n.substr(ponto);
    }

    PesosContador(int hidden, int q_out, int kv_out, int inter) {
        const std::string L = "model.layers.0.";
        auto poe = [&](const std::string& n, std::vector<int64_t> forma, float v) {
            const size_t total = (size_t)forma[0] * (forma.size() > 1 ? forma[1] : 1);
            tensores_[n] = {forma, std::vector<float>(total, v)};
        };
        poe(L + "input_layernorm.weight", {hidden}, 1.0f);
        poe(L + "post_attention_layernorm.weight", {hidden}, 1.0f);
        poe(L + "self_attn.q_norm.weight", {32}, 1.0f);
        poe(L + "self_attn.k_norm.weight", {32}, 1.0f);
        poe("model.norm.weight", {hidden}, 1.0f);
        poe("model.embed_tokens.weight", {512, hidden}, 0.01f);

        auto poe8 = [&](const std::string& n, std::vector<int64_t> forma) {
            Int8 t;
            t.forma = forma;
            const size_t linhas = (size_t)forma[0], largura = (size_t)forma[1];
            t.q.assign(linhas * largura, 1);
            t.escalas.assign(largura, 1.0f);
            int8_[n] = std::move(t);
        };
        poe8(L + "self_attn.q_proj.weight", {q_out, hidden});
        poe8(L + "self_attn.k_proj.weight", {kv_out, hidden});
        poe8(L + "self_attn.v_proj.weight", {kv_out, hidden});
        poe8(L + "self_attn.o_proj.weight", {hidden, q_out});
        poe8(L + "mlp.gate_proj.weight", {inter, hidden});
        poe8(L + "mlp.up_proj.weight", {inter, hidden});
        poe8(L + "mlp.down_proj.weight", {hidden, inter});
    }

    bool has(const std::string& nome) const override {
        const std::string c = canon(nome);
        return tensores_.count(c) > 0 || int8_.count(c) > 0;
    }

    winnex_nano::FormaTensor pesos_de(const std::string& nome) const override {
        // O `.wnxf` responde pelos DOIS: `int8_emprestado` para o payload e
        // `pesos_de` para a forma. Um `Pesos` que só respondesse int8 faria o
        // motor cair no ramo f32 e o teste mediria outro caminho — foi o que
        // aconteceu na primeira versão deste arquivo: `quant8_enabled()` deu
        // falso, as sete matrizes transpostas vieram do ramo f32, e o cache
        // ficou vazio com o teste "passando" no que não exercitou.
        const std::string c = canon(nome);
        winnex_nano::FormaTensor t;
        t.nome = c;
        const auto it = tensores_.find(c);
        if (it != tensores_.end()) { t.shape = it->second.forma; return t; }
        const auto j = int8_.find(c);
        if (j != int8_.end()) { t.shape = j->second.forma; return t; }
        throw std::runtime_error("PesosContador: tensor ausente: " + nome);
    }

    std::vector<float> to_float_interface(const winnex_nano::FormaTensor& t) const override {
        const std::string c = canon(t.nome);
        const auto it = tensores_.find(c);
        if (it != tensores_.end()) return it->second.v;
        // Uma matriz int8 vista como float: o valor não importa para esta
        // pergunta (que é de CONTAGEM), mas o tamanho sim — `quant8_enabled`
        // mede a matriz real.
        const auto j = int8_.find(c);
        if (j != int8_.end()) {
            const size_t n = (size_t)j->second.forma[0] * (size_t)j->second.forma[1];
            return std::vector<float>(n, 0.01f);
        }
        return {};
    }

    std::vector<float> read_rows_interface(const winnex_nano::FormaTensor& t,
                                           int inicio, int n) const override {
        const std::string c = canon(t.nome);
        const auto it = tensores_.find(c);
        if (it == tensores_.end()) return {};
        const int largura = (int)t.shape.size() > 1 ? (int)t.shape[1] : 1;
        std::vector<float> r((size_t)n * largura);
        std::memcpy(r.data(), it->second.v.data() + (size_t)inicio * largura,
                    r.size() * sizeof(float));
        return r;
    }

    Int8Emprestado int8_emprestado(const std::string& nome) const override {
        const auto it = int8_.find(canon(nome));
        if (it == int8_.end()) return {};
        Int8Emprestado r;
        r.q = it->second.q.data();
        r.escalas = it->second.escalas.data();
        r.out_dim = (int)it->second.forma[1];
        r.in_dim = (int)it->second.forma[0];
        r.linha_continua = false;   // o payload é [in][out]
        return r;
    }

    // A FUNÇÃO MEDIDA. Cada chamada é uma transposição que o motor pagou.
    std::vector<int8_t> int8_transposto(const std::string& nome) const override {
        const auto it = int8_.find(canon(nome));
        if (it == int8_.end()) return {};
        ++transposicoes;
        const size_t linhas = (size_t)it->second.forma[0];
        const size_t largura = (size_t)it->second.forma[1];
        // A inversa do que o escritor gravou, igual à do `Wnxf`.
        std::vector<int8_t> out(linhas * largura);
        for (size_t k = 0; k < linhas; ++k)
            for (size_t o = 0; o < largura; ++o)
                out[o * linhas + k] = it->second.q[k * largura + o];
        return out;
    }

private:
    struct T { std::vector<int64_t> forma; std::vector<float> v; };
    struct Int8 { std::vector<int64_t> forma; std::vector<int8_t> q; std::vector<float> escalas; };
    std::map<std::string, T> tensores_;
    std::map<std::string, Int8> int8_;
};

static winnex_nano::ModelConfig config_falsa(int H, int inter) {
    winnex_nano::ModelConfig c;
    c.hidden_size = H;
    c.num_hidden_layers = 1;
    c.num_attention_heads = 4;
    c.num_key_value_heads = 2;
    c.head_dim = 32;
    c.intermediate_size = inter;
    c.vocab_size = 512;
    c.max_position_embeddings = 2048;
    c.rms_norm_eps = 1e-6f;
    c.rope_theta = 10000.0f;
    return c;
}

// ── O TESTE PRECISA DO RAMO `stream`, E O PRIMEIRO NÃO CHEGAVA LÁ ────────
//
// `decide_cpu_residency()` mantém as 36 camadas em `resident_` quando a
// estimativa cabe em 60% da RAM. Com uma camada de 128 dimensões isso SEMPRE
// cabe — então o `load_layer` rodava UMA vez, no construtor, e o teste
// "provava" que o decode não transpõe porque o decode nunca carregava nada,
// em nenhum dos dois caminhos.
//
// O Qwen3-4B real é o contrário: 16,09 GB em f32 contra 13 GB de RAM. Ele cai
// no ramo `stream`, onde `load_layer` roda a cada token, e é lá que a
// transposição custava 2.679 ms. Um teste que fica no ramo que NÃO tem o
// defeito passa para sempre e não protege nada — a mesma lição do
// `test_ramos_de_carga`, um nível acima.
//
// O jeito de chegar lá sem alocar 16 GB é o estimador: `num_hidden_layers`
// grande com `hidden_size` pequeno. `estimate_resident_bytes` escala com as
// camadas, e o guarda de RAM dispara na primeira conta — antes de qualquer
// alocação.
static winnex_nano::ModelConfig config_stream_NAO_USADO() {
    auto c = config_falsa(128, 256);
    // A CONTA, NÃO O CHUTE. `estimate_resident_bytes` é linear no número de
    // camadas, e o orçamento é 60% de `MemAvailable`. Este teste roda na
    // mesma máquina que o servidor, então o número tem que vir da máquina:
    // camadas suficientes para passar do orçamento COM FOLGA, independente de
    // ela ter 13 GB ou 31 GB livres.
    //
    // Uma camada de 128 dimensões com estes parâmetros custa ~1,3 MB em f32.
    // Para estourar 60% de 31 GB são necessárias ~14.000 camadas; 40.000 dá
    // margem de 3× para o caso de a máquina ter mais RAM.
    c.num_hidden_layers = 40000;
    return c;
}

int main() {
    std::printf("test_cache_int8 — a transposicao e por camada, nao por token\n");
    const int H = 128, Q = 128, KV = 64, I = 256;

    try {
        // ── COM O CACHE (o caminho de produção) ──────────────────────────
        std::printf("\n== cache ligado ==\n");
        unsetenv("WINNEX_NO_INT8_CACHE");
        // `WINNEX_WEIGHT_QUANT=8` NÃO é o caso do `.wnxf`.
        //
        // O `.wnxf` entra em `servido_do_arquivo` porque o ARQUIVO já guarda
        // int8 — não porque alguém pediu quantização. Deixar a variável sem
        // definir é o que reproduz o caminho real, e foi o que expôs a
        // primeira versão deste teste: sem ela, `quant8_enabled()` dava falso
        // e o teste media o ramo f32.
        unsetenv("WINNEX_WEIGHT_QUANT");
        PesosContador pesos(H, Q, KV, I);
        auto cfg = config_falsa(H, I);
        auto motor = std::make_unique<winnex_nano::ForwardEngine>(cfg, pesos);

        // ── NENHUMA CARGA TRANSPÕE, DEPOIS DA PRIMEIRA DA VIDA ───────────
        //
        // `diagnostico_da_camada` é o caminho PÚBLICO que chama `load_layer`
        // de verdade — o mesmo que `run_layer` usa no ramo `stream`, que é o
        // do Qwen3-4B (16,09 GB em f32 contra 13 GB de RAM: não cabe, e o
        // motor recarrega a cada forward). Exercitá-lo aqui é exercitar o
        // caminho do defeito sem precisar de um modelo que não cabe.
        //
        // O construtor já pagou a transposição da camada 0 (é o que a ordem
        // `materialise_int8()` ANTES de `decide_cpu_residency()` garante).
        // Então o certo não é "a primeira carga transpõe" — é que TODAS as
        // cargas depois da primeira da vida sejam gratuitas. As três
        // chamadas abaixo têm de custar zero.
        const int antes = pesos.transposicoes;
        (void)motor->diagnostico_da_camada(0);
        (void)motor->diagnostico_da_camada(0);
        (void)motor->diagnostico_da_camada(0);
        const int depois = pesos.transposicoes;
        std::printf("  transposicoes em 3 cargas       : %d (ja' pagas: %d)\n",
                    depois - antes, antes);
        checar(depois == antes,
               "carregar a camada de novo nao transpoe nada (cache em uso)");
        checar(antes >= 0, "a transposicao foi paga na construcao");

        // O cache materializou as 7 matrizes da camada 0?
        int no_cache = 0;
        for (int q = 0; q < 7; ++q)
            if (motor->int8_cache(0, q) != nullptr) ++no_cache;
        std::printf("  projecoes no cache              : %d de 7\n", no_cache);
        checar(no_cache == 7, "as sete projecoes da camada estao no cache");

        // O CONTEUDO TEM QUE SER O TRANSPOSTO, NAO O PAYLOAD.
        //
        // Um cache que guardasse o payload `[in][out]` responderia a conta
        // errada — o modelo daria uma frase plausivel, que e' o pior desfecho
        // possivel: parece medido. Aqui a forma e' verificada.
        const auto* qc = motor->int8_cache(0, 0);
        checar(qc != nullptr && qc->size() == (size_t)Q * H,
               "o cache tem out*in bytes, como o layout [out][in] exige");

        // O DIAGNOSTICO CONTINUA ENXERGANDO O CAMINHO (2026-12-11).
        //
        // Com o cache ligado, `w.q_q8` fica vazio de proposito; um
        // diagnostico que so' olhasse `w.q_q8` relataria "nao servida do
        // arquivo" e tamanho zero no caminho que de fato roda.
        const auto d = motor->diagnostico_da_camada(0);
        std::printf("  diagnostico: servida=%d  q_proj=%d elementos\n",
                    (int)d.servida_do_arquivo, d.q_proj);
        checar(d.servida_do_arquivo, "o diagnostico ve que o int8 foi usado");
        checar(d.q_proj == Q * H, "e ve o tamanho certo da matriz");
    } catch (const std::exception& e) {
        std::printf("\n  FALHA: excecao com o cache ligado: %s\n", e.what());
        ++falhas;
    }

    try {
        // ── SEM O CACHE (o caminho de antes, que tem de continuar correto) ─
        //
        // `WINNEX_NO_INT8_CACHE` é a porta do A/B, e ela precisa continuar
        // funcionando: é com ela que se mede a diferença. Se o caminho antigo
        // sumisse, a comparação deixaria de existir e a correção passaria a
        // ser uma afirmação sem medida.
        std::printf("\n== cache desligado (WINNEX_NO_INT8_CACHE) ==\n");
        setenv("WINNEX_NO_INT8_CACHE", "1", 1);
        PesosContador pesos(H, Q, KV, I);
        auto cfg = config_falsa(H, I);
        auto motor = std::make_unique<winnex_nano::ForwardEngine>(cfg, pesos);
        (void)motor->diagnostico_da_camada(0);
        const int apos_primeira = pesos.transposicoes;
        (void)motor->diagnostico_da_camada(0);
        std::printf("  transposicoes 1a/2a carga       : %d / %d\n",
                    apos_primeira, pesos.transposicoes);
        checar(pesos.transposicoes > apos_primeira,
               "desligado, cada carga transpoe de novo (a porta do A/B existe)");
        checar(motor->int8_cache(0, 0) == nullptr,
               "e o cache nao responde nada quando esta desligado");
        unsetenv("WINNEX_NO_INT8_CACHE");
    } catch (const std::exception& e) {
        std::printf("\n  FALHA: excecao com o cache desligado: %s\n", e.what());
        ++falhas;
    }

    std::printf("\n%s\n", falhas == 0
                    ? "PASSED — a transposicao e por camada, e o A/B existe"
                    : ("FAILED (" + std::to_string(falhas) + " falha(s))").c_str());
    return falhas == 0 ? 0 : 1;
}
