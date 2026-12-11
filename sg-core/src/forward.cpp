// forward.cpp — native forward pass for transformer LLMs (dense f32 + OpenCL).
#include "winnex_nano/forward.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
// <omp.h> só existe quando OpenMP está disponível. O Apple Clang não traz
// libomp, o CMakeLists trata OpenMP como opcional, e este include não estava
// guardado — no macOS o header não existe e a COMPILAÇÃO falha, antes mesmo do
// link que a guarda de `omp_set_num_threads` já resolveu. weight_balancer.cpp
// fazia certo desde sempre; este arquivo não.
#ifdef _OPENMP
#include <omp.h>
#endif
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

#include "winnex_nano/tensor_ops.hpp"
#include "winnex_nano/forward_gpu.hpp"

namespace winnex_nano {

// ---------------------------------------------------------------------------
// Config loader (minimal config.json parser for the model hyper-parameters).
// ---------------------------------------------------------------------------
ModelConfig load_config(const std::string& config_path) {
    // Minimal JSON field extraction (values we need are top-level ints/floats).
    std::string s;
    {   std::ifstream f(config_path, std::ios::binary);
        if (!f) throw std::runtime_error("load_config: cannot open " + config_path);
        s.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    auto find_int = [&](const std::string& key, int def) -> int {
        std::string pat = "\"" + key + "\"";
        size_t p = s.find(pat);
        if (p == std::string::npos) return def;
        p = s.find(':', p); if (p == std::string::npos) return def;
        p++;
        while (p < s.size() && (s[p]==' '||s[p]=='\n'||s[p]=='\t')) p++;
        int v = 0; bool neg = false;
        if (p < s.size() && s[p]=='-') { neg=true; p++; }
        while (p < s.size() && s[p]>='0' && s[p]<='9') { v = v*10 + (s[p]-'0'); p++; }
        return neg ? -v : v;
    };
    auto find_float = [&](const std::string& key, float def) -> float {
        std::string pat = "\"" + key + "\"";
        size_t p = s.find(pat);
        if (p == std::string::npos) return def;
        p = s.find(':', p); if (p == std::string::npos) return def;
        p++;
        while (p < s.size() && (s[p]==' '||s[p]=='\n'||s[p]=='\t')) p++;
        return (float)std::atof(s.c_str() + p);
    };
    auto find_str = [&](const std::string& key, const std::string& def) -> std::string {
        std::string pat = "\"" + key + "\"";
        size_t p = s.find(pat);
        if (p == std::string::npos) return def;
        p = s.find(':', p); if (p == std::string::npos) return def;
        p++;
        while (p < s.size() && (s[p]==' '||s[p]=='\n'||s[p]=='\t')) p++;
        if (p < s.size() && s[p]=='"') { p++; }
        std::string v;
        while (p < s.size() && s[p] != '"') { v += s[p]; p++; }
        return v;
    };

    ModelConfig c;
    c.arch = find_str("model_type", "qwen2");
    //
    // ARCHITECTURE GATE. This engine implements one family: RMSNorm, RoPE,
    // SwiGLU, grouped-query attention — Qwen2/Qwen2.5/Qwen3, Llama, Mistral.
    //
    // Everything else must be REFUSED here, not loaded and run wrong. The
    // tensors of GPT-2/BERT are named differently and simply fail to load
    // (loud, fine). The dangerous case is a model whose tensors DO match but
    // whose maths differs:
    //
    //   gemma2  — GeGLU instead of SwiGLU (gelu(gate)*up), logit softcapping,
    //             alternating local/global attention with a sliding window.
    //   gemma3  — same, plus per-head QK-norm already folded differently.
    //
    // Those load cleanly and produce plausible-looking perplexity that is
    // simply wrong. An earlier version of the Kaggle benchmark listed "gemma"
    // and "gemma2" as supported and would have reported a number for them.
    //
    // A LISTA É O CONTRATO. Ela só pode conter o que o código de fato executa.
    //
    // Medido em 2026-10-23: a lista tinha nove entradas, e quatro delas eram
    // MoE (qwen2_moe, qwen3_moe, mixtral) ou atenção latente (deepseek_v2/v3).
    // O motor não tem uma linha de nenhuma das duas:
    //
    //     $ grep -niE "router|expert|moe|num_experts" src/forward.cpp
    //     82:            "qwen2_moe", "qwen3_moe",      <- só a linha da lista
    //
    // Um Qwen2-MoE guarda mlp.experts.{i}.* e mlp.gate; o loader pede
    // mlp.gate_proj/up_proj/down_proj, que não existem nesses checkpoints. A
    // carga falhava — mas falhava com "tensor não encontrado", não com
    // "arquitetura não suportada", enquanto a lista dizia ao usuário que o
    // modelo era suportado. Um checkpoint MoE densificado ou híbrido passaria e
    // rodaria errado.
    //
    // O gate existe para impedir exatamente isso. Uma lista que anuncia o que o
    // código não faz é pior que não ter lista: transfere ao usuário a tarefa de
    // descobrir que o anúncio era falso.
    {
        static const char* kSupported[] = {
            "qwen2", "qwen3", "llama", "mistral",
            // ── qwen3vl: VERIFICADO, NÃO SUPOSTO (§114.9) ──────────────────
            //
            // O `Qwen3-ASR-0.6B` declara `model_type = qwen3vl`, e a pergunta
            // óbvia é se ele é a mesma matemática do qwen3 de texto ou outra
            // arquitetura. MEDIDO, não suposto:
            //
            //   blk.0 tem 11 tensores: attn_q/k/v/output, attn_q_norm,
            //   attn_k_norm, attn_norm, ffn_gate/up/down, ffn_norm
            //
            // São exatamente os 11 do Qwen3 denso com QK-norm — e o
            // `nome_hf_de()` do leitor de GGUF os mapeia para os mesmos nomes
            // que o `load_layer` pede. Não há conv, não há patch embedding, não
            // há merge de visão: o "vl" está no nome da família, e o que este
            // arquivo roda é o transformer de texto dela.
            //
            // A VISÃO NÃO VEM JUNTO. Um checkpoint qwen3vl com tower de visão
            // tem tensores `v.blk.*` que este loader simplesmente não pede —
            // ele ignora o que não conhece, então o risco é rodar sem a visão,
            // não rodar com a matemática errada. Para o ASR é o que se quer.
            "qwen3vl",
        };
        bool ok = false;
        for (const char* a : kSupported) if (c.arch == a) { ok = true; break; }
        if (!ok) {
            throw std::runtime_error(
                "ForwardEngine: architecture '" + c.arch + "' is not implemented. "
                "Supported: qwen2, qwen3, qwen3vl, llama, mistral (dense: RMSNorm, RoPE, "
                "SwiGLU, GQA). Deliberately REFUSED rather than run wrong: MoE "
                "(qwen2_moe, qwen3_moe, mixtral) needs a top-k router over N "
                "experts, which this engine does not have; deepseek_v2/v3 need "
                "MLA; gemma needs GeGLU + logit softcapping + sliding window. "
                "All of them would load and produce a plausible-looking "
                "perplexity that is simply wrong.");
        }
    }
    c.vocab_size = find_int("vocab_size", 0);
    c.hidden_size = find_int("hidden_size", 0);
    c.intermediate_size = find_int("intermediate_size", 0);
    c.num_hidden_layers = find_int("num_hidden_layers", 0);
    c.num_attention_heads = find_int("num_attention_heads", 0);
    c.num_key_value_heads = find_int("num_key_value_heads", c.num_attention_heads);
    c.max_position_embeddings = find_int("max_position_embeddings", 0);
    c.rope_theta = find_float("rope_theta", 0.0f);
    c.rms_norm_eps = find_float("rms_norm_eps", -1.0f);
    c.tie_word_embeddings = find_int("tie_word_embeddings", 1) == 1;
    c.sliding_window = find_int("sliding_window", 0);
    // ── AS MARCAS DE RACIOCÍNIO VÊM DO `chat_template`, NÃO DAQUI ────────
    //
    // O §134.5 desta árvore já provou a regra: nenhum número de arquitetura no
    // código. Marca de raciocínio é arquitetura, e é o `chat_template` do
    // `tokenizer_config.json` — arquivo IRMÃO do `config.json` — que a declara.
    //
    // MEDIDO 2026-11-30: o `qwen3-4b` não tem a marca no template; o
    // `qwen-webworld-8b` tem `<think>`/`</think>` e gasta 70% dos tokens
    // gerados dentro dela. Um `<think>` fixo no código mentiria no 4B (filtro
    // que não acha nada e repassa o raciocínio inteiro) e mentiria de novo no
    // dia em que um modelo usasse outra marca.
    //
    // A leitura é por NOME CONHECIDO, e não por regex no template: as marcas
    // que este motor sabe extrair estão listadas abaixo, e um modelo com uma
    // marca fora da lista fica sem filtro — que é o comportamento seguro
    // (passagem direta) em vez de um palpite.
    {
        std::string dir;
        const std::size_t barra = config_path.find_last_of('/');
        dir = (barra == std::string::npos) ? std::string(".") : config_path.substr(0, barra);
        std::ifstream tf(dir + "/tokenizer_config.json", std::ios::binary);
        if (tf) {
            const std::string t{std::istreambuf_iterator<char>(tf),
                                std::istreambuf_iterator<char>()};
            // Os pares que os templates desta árvore usam. `reason` foi
            // observado na SAÍDA do 8B, mas NÃO está no template dele — a
            // marca declarada é `think`, e é ela que vale.
            static const std::pair<const char*, const char*> kPares[] = {
                {"<think>", "</think>"},
                {"<reason>", "</reason>"},
            };
            for (const auto& par : kPares) {
                // A marca de ABERTURA tem de aparecer como token do template,
                // não como substring de outra coisa: `<think>` casa em
                // `'<|im_start|>' + role + '\n<think>\n'`.
                if (t.find(par.first) == std::string::npos) continue;
                if (t.find(par.second) == std::string::npos) continue;
                c.marca_razao_abre = par.first;
                c.marca_razao_fecha = par.second;
                break;
            }
        }
    }


    c.has_sliding_window = c.sliding_window > 0;

    // rope_scaling: o parser é de chave plana e `rope_scaling` é um objeto
    // aninhado. Procura-se dentro DELE, não no arquivo inteiro -- procurar
    // "factor" no config todo casaria `rope_scaling.factor` e também qualquer
    // outro `factor` que o checkpoint traga (vision_config, quant config).
    c.rope_type = "";
    c.rope_factor = 1.0f;
    {
        size_t rs = s.find("\"rope_scaling\"");
        if (rs != std::string::npos) {
            size_t open = s.find('{', rs);
            size_t close = (open == std::string::npos) ? std::string::npos
                                                       : s.find('}', open);
            if (open != std::string::npos && close != std::string::npos) {
                std::string body = s.substr(open, close - open + 1);
                auto sub_float = [&](const char* key, float def) -> float {
                    std::string pat = std::string("\"") + key + "\"";
                    size_t p = body.find(pat);
                    if (p == std::string::npos) return def;
                    p = body.find(':', p);
                    if (p == std::string::npos) return def;
                    return (float)std::atof(body.c_str() + p + 1);
                };
                auto sub_str = [&](const char* key) -> std::string {
                    std::string pat = std::string("\"") + key + "\"";
                    size_t p = body.find(pat);
                    if (p == std::string::npos) return "";
                    p = body.find(':', p);
                    if (p == std::string::npos) return "";
                    size_t q = body.find('"', p);
                    if (q == std::string::npos) return "";
                    size_t e = body.find('"', q + 1);
                    if (e == std::string::npos) return "";
                    return body.substr(q + 1, e - q - 1);
                };
                // "type" é o nome antigo do campo em alguns checkpoints.
                c.rope_type = sub_str("rope_type");
                if (c.rope_type.empty()) c.rope_type = sub_str("type");
                c.rope_factor = sub_float("factor", 1.0f);
                c.rope_low_freq_factor = sub_float("low_freq_factor", 1.0f);
                c.rope_high_freq_factor = sub_float("high_freq_factor", 4.0f);
                c.rope_original_max_pos =
                    find_int("original_max_position_embeddings", 0);
            }
        }
    }

    // ── DEFAULTS QUE INVENTAM VALORES SÃO FALSOS NEGATIVOS ────────────────
    //
    // These fields used to have plausible defaults: max_position_embeddings
    // 2048, rope_theta 10000, rms_norm_eps 1e-6. A config that omitted them
    // loaded "fine" and ran with a WRONG RoPE base or a WRONG context ceiling —
    // the engine silently behaved like a different model. Found in practice: a
    // checkpoint with a 32k window and no max_position_embeddings was cut at
    // 2048 positions, and the only symptom was an "out of range" error twenty
    // thousand tokens later.
    //
    // The rule now: a REQUIRED value that is absent is an error, not a guess.
    // The legitimate derivations are num_key_value_heads = num_attention_heads
    // (that IS what MHA means when the key is absent) and head_dim =
    // hidden/heads (what Qwen2 and Llama actually use).
    {
        std::string missing;
        auto need = [&](double v, const char* name) {
            if (v <= 0.0) missing += std::string(" ") + name;
        };
        need(c.vocab_size, "vocab_size");
        need(c.hidden_size, "hidden_size");
        need(c.intermediate_size, "intermediate_size");
        need(c.num_hidden_layers, "num_hidden_layers");
        need(c.num_attention_heads, "num_attention_heads");
        need(c.max_position_embeddings, "max_position_embeddings");
        need(c.rope_theta, "rope_theta");
        need(c.rms_norm_eps, "rms_norm_eps");
        if (!missing.empty()) {
            throw std::runtime_error(
                "ForwardEngine: config.json is missing required field(s):" + missing +
                ". These have no safe default — guessing them (2048 positions, "
                "rope_theta 10000) makes the engine run a different model than "
                "the checkpoint describes. Fix the config instead of letting it "
                "load.");
        }
    }

    // A sliding window means the model attends to a truncated history — a
    // different function, and this engine has no windowed attention. Same
    // contract as the architecture gate: refuse rather than run wrong.
    //
    // BUT a window that is >= max_position_embeddings is INERT: it never binds,
    // so the model attends to the full causal history anyway and full attention
    // is exactly right. Qwen2.5-0.5B declares sliding_window=32768 with a 32768
    // context; Qwen2.5-7B declares 131072 with 32768. Neither truncates.
    //
    // This distinction is the whole point of "no false negatives": refusing on
    // the mere PRESENCE of the key would have refused every Qwen2.5 checkpoint —
    // the exact models this engine runs and was validated against. Caught by
    // running it: the first version of this guard rejected Qwen2.5-0.5B.
    if (c.has_sliding_window &&
        c.sliding_window < c.max_position_embeddings) {
        throw std::runtime_error(
            "ForwardEngine: config declares sliding_window=" +
            std::to_string(c.sliding_window) + " against " +
            std::to_string(c.max_position_embeddings) + " positions, so the "
            "window BINDS and this engine cannot honour it: it implements full "
            "causal attention. Running it would attend to history the model was "
            "trained to ignore. (A window >= max_position_embeddings is inert "
            "and is accepted.)");
    }

    // ── rope_scaling: implementado até onde é implementado ────────────────
    //
    // "llama3" é o caso real (Llama-3.1/3.2): as frequências BAIXAS são
    // divididas por `factor`, as altas ficam, e há uma transição suave entre
    // elas. É implementado abaixo em run_layer.
    //
    // Qualquer outro tipo ("linear", "dynamic", "yarn", "longrope", ...) muda
    // a função posicional de uma forma que este código não calcula. Ignorá-lo
    // é a mesma classe de defeito que o motor já corrigiu em `rope_theta` e em
    // `sliding_window`: rodar um modelo diferente sem avisar. Recusa.
    if (!c.rope_type.empty() && c.rope_type != "llama3") {
        throw std::runtime_error(
            "ForwardEngine: rope_scaling.rope_type='" + c.rope_type +
            "' is not implemented. Supported: llama3 (and no scaling at all). "
            "Other types change the positional function in a way this engine "
            "does not compute — running them would produce fluent, wrong text "
            "with no indication of the difference.");
    }
    // HEAD_DIM: prefer the explicit value from config.json, fall back to
    // hidden/heads only when it is absent.
    //
    // BUG FIX (2026-10-21): this used to ALWAYS derive hidden/heads. Qwen3
    // decouples the two — Qwen3-4B has hidden=2560, heads=32 (so 2560/32 = 80)
    // but an explicit head_dim=128, which means q_proj outputs 32*128 = 4096
    // rows, not 2560. Deriving 80 made every projection reshape wrong, the
    // attention garbage, and the forward produced perplexity 1.1e7 on a model
    // that works fine — the logit correlation against transformers was -0.216
    // on a single token, where attention is trivial and only the dimensions
    // matter.
    c.head_dim = find_int("head_dim", 0);
    if (c.head_dim <= 0) c.head_dim = c.hidden_size / c.num_attention_heads;
    // Legacy GPTQ group size (the dense path ignores it; kept for parity).
    c.group_size = find_int("group_size", 128);
    // The dense native engine is the default. GPTQ is detected at load_layer
    // time (when .qweight is present); the config flag records the declared
    // quantization type if the config.json carries it.
    if (s.find("quantization_config") != std::string::npos) c.gptq = true;
    return c;
}

// ---------------------------------------------------------------------------
// ForwardEngine
// ---------------------------------------------------------------------------
struct ForwardEngine::LayerWeights {
    std::vector<float> in_norm;    // [hidden]
    std::vector<float> post_norm;  // [hidden]
    // Dense f32 QKV projections: W is row-major [out, in].
    std::vector<float> q_w, k_w, v_w, o_w;
    // QKV BIASES (see the BUG FIX note in load_layer). Qwen2/Qwen2.5 carry
    // attention biases; Llama does not. Empty when the checkpoint has none.
    std::vector<float> q_b, k_b, v_b;
    // The three above concatenated [q_out | kv_out | kv_out] for the fused QKV
    // GEMM. Empty when the checkpoint has no biases at all, which is how the
    // fused path decides whether to pass one to the kernel.
    std::vector<float> qkv_b;
    // PER-HEAD Q/K RMSNorm (Qwen3). Applied over head_dim on each head of Q
    // and K BEFORE RoPE. Empty for architectures that do not use it.
    std::vector<float> q_norm, k_norm;
    // Dense f32 MLP.
    std::vector<float> g_w, u_w, d_w;
    // ── PESOS QUANTIZADOS (FBB) — 4 bits por peso ────────────────────────
    //
    // Quando `WINNEX_WEIGHT_QUANT=4` está no ambiente, as 7 projeções de cada
    // camada são guardadas EMPACOTADAS em vez de f32: `*_q` guarda dois pesos
    // por byte (nibble), `*_s` guarda a escala de 16 valores da matriz.
    //
    // MEDIDO 2026-11-20, na matriz real do Qwen3-4B (gate_proj 9728x2560):
    //   FBB com 4 conjuntos de sinal : cos 0,981764, 4 bits/peso
    //   quantização uniforme de 4 bits: cos 0,777764, 4 bits/peso
    // A forma de sinal venceu a uniforme por uma margem grande; é ela que este
    // formato guarda. (A 8 bits a uniforme volta a ganhar: 0,9987.)
    //
    // A memória cai de 4 bytes por peso (f32) para 0,5 — 8x. É o caminho que
    // torna um modelo que não cabe na perda de memória em algo que cabe.
    // int8: um byte por peso, simétrico por linha. É o degrau que SOBREVIVE à
    // composição (ver o cabeçalho de `quantize_int8` em tensor_ops.hpp).
    std::vector<int8_t> q_q8, k_q8, v_q8, o_q8, g_q8, u_q8, d_q8;
    std::vector<float> q_q8_scale, k_q8_scale, v_q8_scale, o_q8_scale;
    std::vector<float> g_q8_scale, u_q8_scale, d_q8_scale;
    // ── O BYTE COMO ELE VEIO DO ARQUIVO, SEM TRANSPOR (2026-12-10) ──────
    //
    // `q_q8` e amigos sao `[out][in]`, e chegar nesse layout custa uma
    // transposicao de `out*in` bytes por projecao por camada. Para o caminho
    // do DEVICE isso e' trabalho jogado fora: o kernel le a linha de W em
    // qualquer layout desde que o host saiba o passo, e o payload do `.wnxf`
    // ja' esta' em `[in][out]`.
    //
    // O ponteiro e' EMPRESTADO do `Pesos` (`int8_emprestado`), e vale enquanto
    // o store viver — que e' a vida do motor. Nao ha copia aqui: copiar 71 MB
    // por projecao e' o que o §199 mediu custando 2,2 s por camada.
    //
    // `q8_linha_continua` diz qual dos dois layouts e': `true` = `[out][in]`,
    // `false` = `[in][out]` (o payload como veio). O kernel `gemv_bias_int8`
    // em `forward_gpu.cpp` calcula o passo a partir disso.
    winnex_nano::Pesos::Int8Emprestado q_e, k_e, v_e, o_e, g_e, u_e, d_e;
    std::vector<uint8_t> q_q_pack, k_q_pack, v_q_pack, o_q_pack;
    std::vector<uint8_t> g_q_pack, u_q_pack, d_q_pack;
    // Escalas: uma por linha de saída (out), a mesma para as 16 colunas.
    // Guardar por linha é o mínimo que preserva a norma da linha: uma escala
    // só para a matriz inteira apaga as linhas de norma pequena.
    std::vector<float> q_scale, k_scale, v_scale, o_scale;
    std::vector<float> g_scale, u_scale, d_scale;
    bool quantized = false;
    // Dims.
    int hidden = 0, q_out = 0, kv_out = 0, inter = 0, gs = 0;
    bool loaded = false;
};

// ── O CACHE INT8 `[out][in]`, UMA VEZ POR CAMADA (2026-12-11) ─────────────
//
// Sete projeções, na ordem em que `int8_cache` as indexa. A ordem é o contrato
// entre `load_layer` e este cache: mudá-la em um lado e não no outro trocaria
// a matriz do gate pela do up_proj, e o modelo responderia lixo com todos os
// números ainda parecendo medidos.
struct ForwardEngine::PesosInt8DaCamada {
    std::vector<int8_t> q, k, v, o, g, u, d;
    std::vector<float> q_s, k_s, v_s, o_s, g_s, u_s, d_s;
    bool pronto = false;
};

const std::vector<int8_t>* ForwardEngine::int8_cache(int camada, int qual) const {
    if (!int8_prontos_prontos_ || camada < 0 ||
        camada >= (int)int8_prontos_.size()) return nullptr;
    const auto& c = int8_prontos_[(size_t)camada];
    if (!c || !c->pronto) return nullptr;
    switch (qual) {
        case 0: return &c->q; case 1: return &c->k; case 2: return &c->v;
        case 3: return &c->o; case 4: return &c->g; case 5: return &c->u;
        case 6: return &c->d; default: return nullptr;
    }
}

// ── A TRANSPOSIÇÃO QUE RODAVA A CADA TOKEN, AGORA UMA VEZ NA VIDA ────────
//
// `load_layer` chamava `int8_transposto` para cada uma das sete projeções. A
// função aloca um vetor novo e o preenche transpondo — trabalho O(out·in) que
// não depende do token, do contexto nem da entrada. Era refeito 252 vezes por
// token (7 projeções × 36 camadas).
//
// MEDIDO 2026-12-11 com as dimensões reais do Qwen3-4B:
//
//   q_proj    [4096][2560]  10,49 MB   23,2 ms
//   gate_proj [9728][2560]  24,90 MB   13,1 ms
//   ...                              --------
//   uma camada                       74,4 ms   × 36 = 2.679 ms por token
//
// E o número que o `[decode]` dava para a mesma coisa: `load=71,5 ms`, 84,6%
// da camada. Os dois caminhos concordam porque são o mesmo trabalho. A leitura
// de disco não era o gargalo: o arquivo tem 4,03 GB e lê a 6,40 GB/s nesta
// máquina, e o mmap é preguiçoso — 4,03 GB a 6,40 GB/s são 0,63 s para o
// modelo INTEIRO, uma vez.
//
// A materialização é preguiçosa e por camada: a primeira vez que uma camada é
// tocada paga a transposição dela (74 ms), o que mantém o custo de subida
// equivalente ao de antes — mas só uma vez. Um modelo de 36 camadas paga
// 2,7 s na primeira requisição e nada depois, em vez de 2,7 s por token.
//
// Onde NÃO cabe, não cabe: se a alocação estourar, `int8_prontos_prontos_`
// fica falso e `load_layer` volta ao caminho de antes. Mais lento e correto,
// e `weight_mode()` diz qual dos dois está em uso — em vez de o motor fingir
// que materializou.
//
// ── O RESULTADO, MEDIDO, E O QUE ELE DESCOBRIU DEPOIS (2026-12-11) ───────
//
// Mesmo pedido, mesma máquina, mesmo teto de 48 tokens:
//
//   sem cache   294,7 s   0,16 tok/s   load=70,1 ms/camada   TOTAL=4.470 ms/tok
//   com cache   100,0 s   0,48 tok/s   load= 0,015 ms/camada TOTAL=1.511 ms/tok
//
// `load` caiu 4.600× e o token 2,96×. A diferença entre as duas quedas é que
// `load` era 84% do token e deixou de ser; o que sobra é outra coisa.
//
// E o que sobra apareceu: `lm_head = 1.448 ms`, 96% do token. Ele lê a tabela
// `vocab × H` — 151.669 × 2.560, 1,55 GB em f32, 0,78 GB em bf16 — para
// produzir UM vetor de logits. A 0,54 GB/s efetivos, contra os 6,40 GB/s que
// o disco entrega: o mesmo defeito de acesso que a transposição tinha, num
// lugar que o `[decode]` nunca apontou porque `lm_head` era pequeno ao lado
// dos 2.679 ms da transposição.
//
// Três correções foram encontradas por este caminho, em ordem de tamanho:
//   1. a transposição por token (esta) — 2.679 ms por token;
//   2. o `lm_head` desquantizando 580 MB por token — 1.448 ms, CORRIGIDO no
//      mesmo dia: o payload int8 vai direto ao kernel, sem materializar f32.
//      `lm_head` caiu a 137 ms e o token a 238,8 ms (4,2 tok/s);
//   3. o MLP: `gate=4,8 ms` e `up_proj` construído e descartado, ABERTO.
//
// A cadeia inteira, no mesmo pedido de 192 tokens: 275,6 s antes, 47,1 s
// depois — 5,86×. E o teto de banda não foi quem limitou em nenhum passo:
// cada correção moveu o gargalo de lugar, que é o que se quer de uma
// correção e o que um número agregado nunca mostra.
//
// ── O MESMO INSTRUMENTO NA T4, E O QUE ELE DIZ DE DIFERENTE (2026-12-11) ─
//
// Medido no Kaggle, Qwen3-4B em modo `device`, `--medir-fases` ligado:
//
//   TOTAL = 83,9 ms/token              (11,9 tok/s)
//   NAO_MEDIDO = 13,3% da camada       (em CPU: 66%)
//   mlp   0,774 ms  39,7%              <- a maior fase
//   attn  0,568 ms  29,1%
//   qkv   0,188 ms   9,6%
//   oproj 0,146 ms   7,5%
//   load  0,011 ms   0,6%              <- o cache funciona na placa também
//   lm_head 10,7 ms no regime, 26% do token, medido em processo novo
//
// Duas leituras mudam na placa, e as duas importam:
//
//   1. `load` deixa de existir como problema NOS DOIS modos — 0,011 ms aqui
//      e 0,015 ms no CPU. A correção não é um artefato do caminho de CPU.
//   2. a fase dominante passa a ser o MLP, não a atenção. Otimizar `attn`
//      primeiro seria olhar para o segundo lugar.
//
// E um terceiro número que só a placa produz: `NAO_MEDIDO` cai de 66% para
// 13%. No CPU, dois terços da camada estavam fora do cronômetro; no device,
// o instrumento enxerga quase tudo. É a diferença entre um diagnóstico e um
// palpite — e é o motivo de a quebra por fase ter valido o trabalho.
//
// É o que um instrumento faz quando funciona: cada resposta é a próxima
// pergunta, e não uma nota de rodapé.
void ForwardEngine::materialise_int8() {
    if (int8_prontos_prontos_ || cfg_.num_hidden_layers <= 0) return;
    if (std::getenv("WINNEX_NO_INT8_CACHE") != nullptr) return;
    int8_prontos_.resize((size_t)cfg_.num_hidden_layers);
    int8_prontos_prontos_ = true;   // liga antes: `int8_cache` é o portão
    std::fprintf(stderr, "[int8] cache de pesos ligado: a transposicao de "
                         "[out][in] deixa de ser por token\n");
}

// ── O PREFIXO `model.` NÃO É UNIVERSAL ─────────────────────────────────
//
// MEDIDO 2026-11-27: o `Qwen3-Embedding-0.6B` em safetensors — que o
// `sentence_transformers` gravou — nomeia os tensores SEM o prefixo:
//
//     embed_tokens.weight          (não model.embed_tokens.weight)
//     norm.weight                  (não model.norm.weight)
//     layers.0.input_layernorm…    (não model.layers.0.…)
//
// O checkpoint original do Qwen3-4B usa o prefixo. São o MESMO modelo, com o
// mesmo número de tensores (310) e o mesmo grafo — muda só o nome, porque o
// `sentence_transformers` salva o módulo interno, não o wrapper.
//
// Sem este resolvedor, carregar o modelo de embedding falha em
// `Safetensors: tensor not found: model.norm.weight` antes de qualquer
// cálculo — e a mensagem aponta o sintoma, não a causa.
//
// A ordem é: com prefixo, depois sem. Um checkpoint que TEM o prefixo continua
// resolvendo na primeira tentativa, então nada do que já funcionava muda.
static std::string resolver_nome(const winnex_nano::Pesos& st,
                                 const std::string& nome) {
    if (st.has(nome)) return nome;
    constexpr const char* kPrefixo = "model.";
    constexpr std::size_t kLen = 6;
    if (nome.size() > kLen && nome.compare(0, kLen, kPrefixo) == 0) {
        const std::string sem = nome.substr(kLen);
        if (st.has(sem)) return sem;
    }
    // Nenhum dos dois: devolve o original, e o `get` seguinte levanta com o
    // nome que o chamador pediu — que é o erro que se quer ler.
    return nome;
}

ForwardEngine::ForwardEngine(const ModelConfig& cfg, const Pesos& st)
    : cfg_(cfg), st_(&st) {
    if (cfg_.head_dim <= 0 || cfg_.num_attention_heads <= 0) {
        throw std::runtime_error("ForwardEngine: invalid config (head_dim/heads)");
    }
    param_count_ = 0;

    // Precompute the model-wide tensors once (the forward path reuses them).
    final_norm_ = st_->to_float_interface(st_->pesos_de(resolver_nome(*st_, "model.norm.weight")));
    param_count_ += final_norm_.size();
    //
    // lm_head is NOT materialised. For the 7B it is 152064x3584 = 2.18 GB in
    // f32, and the forward only ever needs one row of it at a time (the
    // embedding for a token id) plus the final logits projection — both of
    // which read_rows() serves without a full copy. Materialising it put the
    // constructor 2.2 GB over budget and made the 7B fail before any
    // computation started. has_separate_lm_head_ records that the tensor
    // exists; embed_tokens_ stays empty and the callers use st_ directly.
    has_separate_lm_head_ = st_->has("lm_head.weight");
    {
        const std::string emb = resolver_nome(*st_, "model.embed_tokens.weight");
        if (st_->has(emb)) {
            embed_tokens_shape_h_ = (int)st_->pesos_de(emb).shape[1];
            param_count_ += (size_t)st_->pesos_de(emb).shape[0] * embed_tokens_shape_h_;
        }
    }

    // Parameter count: per-layer weights × layers (counted once, not per token).
    if (cfg_.num_hidden_layers > 0) {
        const int H = cfg_.hidden_size, kv = cfg_.head_dim * cfg_.num_key_value_heads;
        const int inter = cfg_.intermediate_size;
        size_t per_layer =
            2 * H +                              // in_norm + post_norm
            H * H * 3 + kv * H + H * H +         // q (H×H) + k (kv×H) + v (kv×H) + o (H×H)
            inter * H * 2 + H * inter;           // gate + up + down
        param_count_ += per_layer * (size_t)cfg_.num_hidden_layers;
    }

    // Decide the CPU weight strategy NOW, not when (or if) a GPU is enabled.
    // This is the fix for the 0.27 tok/s CPU path: the decision was correct and
    // lived in a function a CPU-only caller never calls.
    // ── O CACHE INT8 VEM ANTES DA RESIDÊNCIA (MEDIDO 2026-12-11) ──────────
    //
    // A primeira versão ligava o cache DEPOIS, e a consequência foi medida:
    // `decide_cpu_residency` chama `load_layer` para cada camada, e naquele
    // instante `int8_prontos_prontos_` ainda era falso — as sete transposições
    // aconteciam e NÃO entravam no cache. O cache nascia vazio com o log
    // dizendo "ligado".
    //
    // Depois da correção de ordem, cada camada transposta é transposta UMA
    // vez, inclusive no construtor. O ramo `stream` repete o `load_layer` a
    // cada token e é onde o custo estava; o ramo `resident` já o chamava uma
    // vez só, e passa a guardar o resultado.
    materialise_int8();
    decide_cpu_residency();
}

namespace {
// Opt-in switch for the Madhava selective top-k attention path. Default OFF:
// softmax is what the pretrained weights expect (see the BUG FIX note in
// run_layer). Set MADHAVA_TOPK_ATTN=1 to measure the delta on a real model.
bool MadhavaTopKAttn() {
    static const bool on = [] {
        const char* v = std::getenv("MADHAVA_TOPK_ATTN");
        return v != nullptr && v[0] != '0';
    }();
    return on;
}

// ── Selective attention with a CONTROLLED LOST-MASS guarantee ───────────────
//
// MADHAVA_TOPK_ATTN=1 enables pruning. Two knobs:
//
//   MADHAVA_EPSILON_MASS  (default 1e-4) — the fraction of softmax mass the
//        pruned keys may account for, at most. This is the quantity that
//        actually bounds the attention error:
//
//            ‖attn_full − attn_pruned‖₁ ≤ 2·(mass of pruned keys)
//
//        (each dropped weight is ≤ its own mass, and both weight vectors sum
//        to 1). So a value ε here is a rigorous bound on how far the layer's
//        output can move — NOT a heuristic score cut.
//
//   MADHAVA_MIN_KEEP      (default 64) — a floor on the number of keys kept,
//        so short sequences behave like the exact softmax.
//
// HOW THE STOPPING TEST WORKS (and an important correction):
//
// The natural first instinct is to bound the score with Cauchy-Schwarz —
// s_i = q·k_i ≤ ‖q‖‖k_i‖ — and stop when exp(‖q‖‖k_i‖ − max)/Z_lower < ε.
// That bound is SOUND but far too loose to prune anything: measured on
// Qwen2.5-0.5B layer 0, real scores sit at ~80 while the CS bound is ~1974,
// a gap of ~1895. The test never fires; every key is kept.
//
// It is also unnecessary. Softmax mass is EXACTLY known once the scores are
// computed, so the pruning decision is made on the true remaining mass rather
// than on a bound of it. The guarantee is therefore exact, not conservative:
// the keys we drop, dropped by construction, sum to < ε of the mass.
//
// Cost note: computing all scores is O(n·d) — the same work as the full
// softmax. What this saves is the VALUE accumulation and the weight writes
// over the selected set, which dominates only when n is large.
float EpsilonMass() {
    static const float e = [] {
        const char* v = std::getenv("MADHAVA_EPSILON_MASS");
        return (v != nullptr && v[0] != '\0') ? std::atof(v) : 1e-4f;
    }();
    return e;
}

int MinKeep() {
    static const int k = [] {
        const char* v = std::getenv("MADHAVA_MIN_KEEP");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 64;
    }();
    return k;
}

// Loads a dense f32 projection weight (row-major [out, in]).
// Prefers ".weight" (dense safetensors); falls back to the GPTQ path
// (".qweight"/".qzeros"/".scales") if the dense weight is absent.
//
// ── O GPTQ SE RECONHECE PELO QUE ELE TEM, NAO PELO QUE FALTA ────────────
//
// MEDIDO 2026-12-09: `is_gptq` era `true` sempre que `.weight` NAO existia —
// isto e', a ausencia de um tensor era lida como a presenca de outro. Com o
// `Vazio` do `test_recusa` (um `Pesos` que responde `has() == false` para
// tudo, para nao mapear 8 GB so' para ler uma frase), TODA projecao "não
// tinha denso", o construtor lancava "model uses GPTQ int4 weights" e o
// teste abortava com `terminate called after throwing`. Ele nunca chegou a
// testar nada — o `ctest` da arvore vinha marcando `sg_recusa` como FALHA, e
// a mensagem de recusa que ele existe para guardar nunca era lida.
//
// A causa nao e' do teste: e' a inferencia. Um checkpoint e' GPTQ quando
// TEM `.qweight`/`.qzeros`/`.scales`. Quando simplesmente nao responde, o
// honesto e' dizer que nao responde — `load_layer` ja' tem um caminho para
// "o tensor sumiu" quando o tamanho nao fecha.
//
// Duas fontes de pesos convivem aqui (`.wnxf` e o safetensors do HF), e a
// checagem vale para as duas: `has()` e' a pergunta certa, e agora e' feita
// sobre o tensor que se procura, nao sobre o que se esperava.
std::vector<float> load_dense_or_gptq_scales(const Pesos& st,
                                             const std::string& base,
                                             bool& is_gptq) {
    if (st.has(base + ".weight")) {
        is_gptq = false;
        return st.to_float(base + ".weight");
    }
    // A pergunta positiva: este tensor E' GPTQ?
    if (st.has(base + ".qweight") || st.has(base + ".qzeros")) {
        is_gptq = true;
        return {};
    }
    // Nenhuma das formas. Nao e' GPTQ, e nao e' denso: e' um tensor que esta
    // fonte nao tem. Deixa `is_gptq` como estava e devolve vazio — quem sabe
    // decidir o que fazer com a ausencia e' o `load_layer`.
    return {};
}
} // namespace

namespace {
// WINNEX_WEIGHT_QUANT=4 liga o formato FBB de 4 bits.
//
// Lido a cada camada de propósito: os testes alternam o modo no mesmo processo
// e uma variável estática faria a segunda leitura devolver a decisão da
// primeira — o defeito que o `kv_resident_ok` deste arquivo já documenta.
bool quant4_enabled() {
    const char* v = std::getenv("WINNEX_WEIGHT_QUANT");
    return v != nullptr && *v == '4';
}

// WINNEX_WEIGHT_QUANT=8 liga o int8. MEDIDO 2026-11-20 na gate_proj real do
// Qwen3-4B: cos 0,9987 (contra 0,9866 do 4 bits), 4x menos memória que f32.
// O erro por camada fica em ~0,1%, abaixo do limiar de ~0,3% que a simulação
// de 36 camadas mostrou ser o de sobrevivência.
bool quant8_enabled() {
    const char* v = std::getenv("WINNEX_WEIGHT_QUANT");
    return v != nullptr && *v == '8';
}

// DIAGNÓSTICO: WINNEX_QUANT_ONLY=<substring> quantiza só as projeções cujo
// nome contém o texto. Existe para separar "o erro de uma camada" de "o erro
// das sete". Sem ele, um resultado ruim é ambíguo entre o método e a
// integração — e as duas causas pedem correções opostas.
bool quant_only_matches(const char* base) {
    const char* only = std::getenv("WINNEX_QUANT_ONLY");
    if (only == nullptr || *only == '\0') return true;
    return std::string(base).find(only) != std::string::npos;
}
}  // namespace

void ForwardEngine::load_layer(int layer, LayerWeights& w) {
    // O prefixo da camada passa pelo mesmo resolvedor: um checkpoint do
    // `sentence_transformers` nomeia `layers.0.…`, sem `model.`.
    std::string L = st_->has("model.layers." + std::to_string(layer) + ".input_layernorm.weight")
                        ? "model.layers." + std::to_string(layer) + "."
                        : "layers." + std::to_string(layer) + ".";
    w.hidden = cfg_.hidden_size;
    // q_proj is [num_attention_heads * head_dim, hidden]. With Qwen3's
    // decoupled head_dim (32*128 = 4096) this is NOT hidden_size (2560):
    // using hidden_size here under-allocated q and the o_proj matmul read
    // past the buffer (measured: malloc(): invalid size, SIGABRT).
    w.q_out = cfg_.num_attention_heads * cfg_.head_dim;
    w.kv_out = cfg_.head_dim * cfg_.num_key_value_heads;
    w.inter = cfg_.intermediate_size;
    w.gs = cfg_.group_size;

    w.in_norm = st_->to_float_interface(st_->pesos_de(L + "input_layernorm.weight"));
    w.post_norm = st_->to_float_interface(st_->pesos_de(L + "post_attention_layernorm.weight"));

    // Dense f32 path (the native non-GPTQ engine). If a projection only has
    // GPTQ tensors, is_gptq is set and we throw a clear error.
    bool is_gptq = false;

    // ── O FORMATO FBB DE 4 BITS ──────────────────────────────────────────
    //
    // MEDIDO 2026-11-20 nas matrizes reais do Qwen3-4B, com o codebook que
    // este motor guarda (15 níveis simétricos, escala por linha):
    //
    //   gate_proj   cos 0,9866   4 bits/peso   (f32: 32 bits)
    //   down_proj   cos 0,9813
    //   q_proj      cos 0,9853
    //   o_proj      cos 0,9804
    //
    // A memória cai 8x contra f32 e 4x contra o bf16 do arquivo. A perda de
    // 1,4% no cosseno de cada matriz COMPÕE ao longo de 36 camadas — por isso
    // o caminho é opt-in e o número honesto é a perplexidade, não o cosseno.
    // Ver `tests/test_weight_quant.cpp` para a paridade por camada.
    // ── O ATALHO: O ARQUIVO JÁ ESTÁ EM INT8 (§199) ──────────────────────
    //
    // MEDIDO 2026-12-02, WebWorld-14B: `load=88736 ms` de um prefill de 99403
    // ms — 89,3% do tempo convertendo INT8 -> f32 -> INT8. O `.wnxf` guarda o
    // resultado da segunda etapa; o motor desfazia para refazer.
    //
    // A ORDEM DESTE BLOCO IMPORTA. Ele vem antes de `quant8_enabled()` porque
    // a pergunta é diferente: aquele responde "o operador PEDIU quantização?",
    // este responde "o arquivo JÁ TEM os bytes?". Um modelo `.wnxf` deve rodar
    // no formato em que foi gravado mesmo sem ninguém exportar variável — a
    // alternativa seria pagar 2,2 s por camada por token porque o padrão do
    // motor é f32, que é caro exatamente onde o formato foi feito para ser
    // barato.
    //
    // `WINNEX_WEIGHT_QUANT=0` continua podendo desligar tudo, para medir a
    // diferença contra o caminho f32.
    bool servido_do_arquivo = false;
    {
        const char* off = std::getenv("WINNEX_WEIGHT_QUANT");
        const bool desligado = off != nullptr && off[0] == '0';
        if (!desligado) {
            // ── A ORDEM DAS PROJEÇÕES É CONTRATO COM `int8_cache` ────────
            //
            // `qual` (0..6) indexa o cache, e `int8_cache` mapeia o mesmo
            // número para o mesmo campo. Duas listas em vez de uma seriam
            // duas chances de trocar gate por up_proj — o modelo responderia
            // lixo com todos os números ainda parecendo medidos.
            auto pegar = [&](const char* base, int qual,
                             std::vector<int8_t>& qv,
                             std::vector<float>& sc) {
                const std::string nome = std::string(base) + ".weight";
                const auto emp = st_->int8_emprestado(nome);
                if (!emp) return false;
                // ── O CACHE: A TRANSPOSIÇÃO É POR CAMADA, NÃO POR TOKEN ──
                //
                // `int8_cache` devolve o vetor já transposto se esta camada
                // já foi materializada. Sem cache (ou com ele desligado por
                // `WINNEX_NO_INT8_CACHE`), `qv` recebe a cópia de antes — o
                // comportamento não muda, o custo volta a ser por token.
                const std::vector<int8_t>* cache = int8_cache(layer, qual);
                if (cache != nullptr) {
                    // ── NADA É COPIADO AQUI ──────────────────────────────
                    //
                    // MEDIDO 2026-12-11: copiar o cache para `qv` move
                    // 4,03 GB por token, e os dois (cache + cópia) ao lado
                    // dos 16 GB do modelo mapeado não cabem — o processo
                    // morreu com `dumped core` em 21,2 s/token, o dobro do
                    // que sem cache nenhum. `qv` fica VAZIO e quem consome é
                    // `cache`, passado adiante por `projecao` como ponteiro.
                    qv.clear();
                } else {
                    qv = st_->int8_transposto(nome);
                    if (int8_prontos_prontos_ &&
                        layer >= 0 && layer < (int)int8_prontos_.size()) {
                        auto& slot = int8_prontos_[(size_t)layer];
                        if (!slot) slot = std::make_unique<PesosInt8DaCamada>();
                        // `pronto` é o que `int8_cache` checa. Sem ele o cache
                        // é escrito e nunca lido: `int8_cache` devolvia
                        // nullptr, `qv` caía no ramo da transposição, e o
                        // `load` continuava em 70 ms por camada — medido, e é
                        // a razão de este campo estar sendo escrito agora.
                        slot->pronto = true;
                        switch (qual) {
                            case 0: slot->q = std::move(qv); qv = slot->q; break;
                            case 1: slot->k = std::move(qv); qv = slot->k; break;
                            case 2: slot->v = std::move(qv); qv = slot->v; break;
                            case 3: slot->o = std::move(qv); qv = slot->o; break;
                            case 4: slot->g = std::move(qv); qv = slot->g; break;
                            case 5: slot->u = std::move(qv); qv = slot->u; break;
                            case 6: slot->d = std::move(qv); qv = slot->d; break;
                        }
                    }
                }
                sc.assign(emp.escalas, emp.escalas + emp.out_dim);
                return true;
            };
            servido_do_arquivo =
                pegar((L + "self_attn.q_proj").c_str(), 0, w.q_q8, w.q_q8_scale) &&
                pegar((L + "self_attn.k_proj").c_str(), 1, w.k_q8, w.k_q8_scale) &&
                pegar((L + "self_attn.v_proj").c_str(), 2, w.v_q8, w.v_q8_scale) &&
                pegar((L + "self_attn.o_proj").c_str(), 3, w.o_q8, w.o_q8_scale) &&
                pegar((L + "mlp.gate_proj").c_str(),    4, w.g_q8, w.g_q8_scale) &&
                pegar((L + "mlp.up_proj").c_str(),      5, w.u_q8, w.u_q8_scale) &&
                pegar((L + "mlp.down_proj").c_str(),    6, w.d_q8, w.d_q8_scale);
            if (servido_do_arquivo) w.quantized = true;
        }
    }
    // ── A CADEIA, E O RAMO VAZIO QUE A PROTEGE ──────────────────────────
    //
    // `servido_do_arquivo` PRECISA ser o primeiro elo. Se ele ficasse só como
    // uma condição a mais em `!servido && quant8_enabled()`, o `else if
    // (quant4_enabled())` e o `else` f32 continuariam alcançáveis — e um
    // modelo servido do arquivo teria as sete projeções INT8 SOBRESCRITAS
    // pelos caminhos de baixo. O `if` vazio é o que fecha a cadeia: quem já
    // tem os pesos não entra nela.
    if (servido_do_arquivo) {
        // nada: as sete projeções vieram do payload, sem conversão.
    } else if (quant8_enabled()) {
        // ── CADA PROJEÇÃO É f32 OU QUANTIZADA, NUNCA NENHUMA ─────────────
        //
        // MEDIDO 2026-11-20: com `WINNEX_QUANT_ONLY=gate` o processo fazia
        // SEGFAULT. O seletor de diagnóstico preenchia `w.g_q8` e deixava
        // `w.g_w` vazio — correto para o gate —, mas as OUTRAS seis também
        // ficavam vazias nas duas formas: o `q8f` só chamava o `q8` quando o
        // nome casava, e o f32 nunca era carregado no ramo quantizado.
        // `projecao()` via os dois buffers vazios e caía em
        // `dense_matmul(y, x, w_f32.data() /* nullptr */, ...)`.
        //
        // A regra agora: quem não é quantizado carrega o f32. Um estado
        // "vazio" não existe, e o seletor passa a ser um instrumento honesto
        // em vez de uma porta para comportamento indefinido.
        auto q8 = [&](const char* base, std::vector<int8_t>& qv,
                      std::vector<float>& scale, std::vector<float>& wf32,
                      int out_dim, int in_dim) {
            const std::vector<float> wf = st_->to_float_interface(st_->pesos_de(std::string(base) + ".weight"));
            if (quant_only_matches(base))
                winnex_nano::quantize_int8(wf.data(), out_dim, in_dim, &qv, &scale);
            else
                wf32 = wf;
        };
        const int Hd = w.hidden;
        q8((L + "self_attn.q_proj").c_str(), w.q_q8, w.q_q8_scale, w.q_w, w.q_out, Hd);
        q8((L + "self_attn.k_proj").c_str(), w.k_q8, w.k_q8_scale, w.k_w, w.kv_out, Hd);
        q8((L + "self_attn.v_proj").c_str(), w.v_q8, w.v_q8_scale, w.v_w, w.kv_out, Hd);
        q8((L + "self_attn.o_proj").c_str(), w.o_q8, w.o_q8_scale, w.o_w, Hd, w.q_out);
        q8((L + "mlp.gate_proj").c_str(),    w.g_q8, w.g_q8_scale, w.g_w, w.inter, Hd);
        q8((L + "mlp.up_proj").c_str(),      w.u_q8, w.u_q8_scale, w.u_w, w.inter, Hd);
        q8((L + "mlp.down_proj").c_str(),    w.d_q8, w.d_q8_scale, w.d_w, Hd, w.inter);
        w.quantized = true;
    } else if (quant4_enabled()) {
        auto q4 = [&](const char* base, std::vector<uint8_t>& pack,
                      std::vector<float>& scale, int out_dim, int in_dim) {
            const std::vector<float> wf = st_->to_float_interface(st_->pesos_de(std::string(base) + ".weight"));
            winnex_nano::quantize_fbb4(wf.data(), out_dim, in_dim, &pack, &scale);
        };
        const int Hd = w.hidden;
        q4((L + "self_attn.q_proj").c_str(), w.q_q_pack, w.q_scale, w.q_out, Hd);
        q4((L + "self_attn.k_proj").c_str(), w.k_q_pack, w.k_scale, w.kv_out, Hd);
        q4((L + "self_attn.v_proj").c_str(), w.v_q_pack, w.v_scale, w.kv_out, Hd);
        q4((L + "self_attn.o_proj").c_str(), w.o_q_pack, w.o_scale, Hd, w.q_out);
        q4((L + "mlp.gate_proj").c_str(),    w.g_q_pack, w.g_scale, w.inter, Hd);
        q4((L + "mlp.up_proj").c_str(),      w.u_q_pack, w.u_scale, w.inter, Hd);
        q4((L + "mlp.down_proj").c_str(),    w.d_q_pack, w.d_scale, Hd, w.inter);
        w.quantized = true;
    } else {
    // f32 (o padrão)
    w.q_w = load_dense_or_gptq_scales(*st_, L + "self_attn.q_proj", is_gptq);
    w.k_w = load_dense_or_gptq_scales(*st_, L + "self_attn.k_proj", is_gptq);
    w.v_w = load_dense_or_gptq_scales(*st_, L + "self_attn.v_proj", is_gptq);
    w.o_w = load_dense_or_gptq_scales(*st_, L + "self_attn.o_proj", is_gptq);
    w.g_w = load_dense_or_gptq_scales(*st_, L + "mlp.gate_proj", is_gptq);
    w.u_w = load_dense_or_gptq_scales(*st_, L + "mlp.up_proj",   is_gptq);
    w.d_w = load_dense_or_gptq_scales(*st_, L + "mlp.down_proj", is_gptq);
    if (is_gptq) {
        throw std::runtime_error(
            "ForwardEngine: model uses GPTQ int4 weights but the native dense "
            "engine requires f32 .weight tensors (dense safetensors)");
    }
    }  // fim do ramo f32 (o ramo FBB de 4 bits preencheu os _q_pack)

    // ── O QK-NORM E OS BIASES NÃO PERTENCEM A NENHUM RAMO (§200) ────────
    //
    // MEDIDO 2026-12-08. Este bloco estava DENTRO do `else` final — o ramo
    // f32 —, e por isso o Qwen3-4B servido de `.wnxf` respondia
    //
    //     "A capital do Brasil e"  ->  "\n do\n do \n \n do\n"
    //
    // com o MESMO arquivo que, forçado por `WINNEX_WEIGHT_QUANT=0` ao mesmo
    // ramo f32, respondia "A capital do Brasil é **Brasília**". Mesmo
    // `config.json`, mesmo `tokenizer.json` (md5 igual), mesmo `.wnxf`,
    // cosseno 0,99989 tensor a tensor.
    //
    // A causa não era o formato. Era o LUGAR do bloco. O `.wnxf` sempre entra
    // em `servido_do_arquivo`, cujo corpo é vazio de propósito ("quem já tem
    // os pesos não entra na cadeia") — e a cadeia era justamente onde o
    // `q_norm`/`k_norm` estava. O Qwen3 aplica um RMSNorm POR CABEÇA sobre
    // `head_dim`, antes do RoPE; sem ele a atenção inteira roda com outra
    // escala. O próprio comentário do `run_layer` mede a assinatura desse
    // defeito: correlação de logits 1,000000 para um token (atenção trivial,
    // norma irrelevante) e ~0,47 para n>=2.
    //
    // O ALCANCE É MAIOR QUE O `.wnxf`. Os três ramos quantizados (`servido_do
    // _arquivo`, `quant8`, `quant4`) pulavam o bloco inteiro, então:
    //   - Qwen3 perdia o QK-norm em TODO caminho quantizado;
    //   - Qwen2/2.5 perdia o bias de q/k/v — o mesmo defeito que o comentário
    //     abaixo documenta com perplexidade 9,9e6 contra 37,4 — em todo
    //     caminho que não fosse f32.
    //
    // Por isso o bloco sai da cadeia: norma e bias são O(H) por camada, não
    // competem com a escolha de quantização e não têm por que depender dela.
    {
        auto load_bias = [&](const std::string& base, std::vector<float>& dst) {
            if (st_->has(base + ".bias")) dst = st_->to_float_interface(st_->pesos_de(base + ".bias"));
            else dst.clear();
        };
        auto load_opt = [&](const std::string& base, std::vector<float>& dst) {
            if (st_->has(base + ".weight")) dst = st_->to_float_interface(st_->pesos_de(base + ".weight"));
            else dst.clear();
        };
        load_opt(L + "self_attn.q_norm", w.q_norm);
        load_opt(L + "self_attn.k_norm", w.k_norm);

        // Qwen2/Qwen2.5 guardam bias em q_proj, k_proj e v_proj. Lidos só
        // dentro do ramo f32, todo caminho quantizado rodava sem eles.
        load_bias(L + "self_attn.q_proj", w.q_b);
        load_bias(L + "self_attn.k_proj", w.k_b);
        load_bias(L + "self_attn.v_proj", w.v_b);
        // Fused QKV bias, same rule as load_layer_shallow: only when all three
        // are present and sized as expected; otherwise qkv_proj is simply not
        // pushed and run_layer takes the three-kernel path.
        w.qkv_b.clear();
        if (w.q_b.size() == (size_t)w.q_out && w.k_b.size() == (size_t)w.kv_out &&
            w.v_b.size() == (size_t)w.kv_out) {
            w.qkv_b.reserve(w.q_out + 2 * w.kv_out);
            w.qkv_b.insert(w.qkv_b.end(), w.q_b.begin(), w.q_b.end());
            w.qkv_b.insert(w.qkv_b.end(), w.k_b.begin(), w.k_b.end());
            w.qkv_b.insert(w.qkv_b.end(), w.v_b.begin(), w.v_b.end());
        }
    }
    w.loaded = true;
}

// Norms and biases only — everything the CPU still needs when the projections
// are resident on the device. Sizes: O(H) per layer, so 28 layers of the 7B
// cost a few MB, against 14 GB for the full layer.
void ForwardEngine::load_layer_shallow(int layer, LayerWeights& w) {
    // O prefixo da camada passa pelo mesmo resolvedor: um checkpoint do
    // `sentence_transformers` nomeia `layers.0.…`, sem `model.`.
    std::string L = st_->has("model.layers." + std::to_string(layer) + ".input_layernorm.weight")
                        ? "model.layers." + std::to_string(layer) + "."
                        : "layers." + std::to_string(layer) + ".";
    w.hidden = cfg_.hidden_size;
    w.q_out = cfg_.num_attention_heads * cfg_.head_dim;
    w.kv_out = cfg_.head_dim * cfg_.num_key_value_heads;
    w.inter = cfg_.intermediate_size;
    w.gs = cfg_.group_size;

    w.in_norm = st_->to_float_interface(st_->pesos_de(L + "input_layernorm.weight"));
    w.post_norm = st_->to_float_interface(st_->pesos_de(L + "post_attention_layernorm.weight"));
    auto load_bias = [&](const std::string& base, std::vector<float>& dst) {
        if (st_->has(base + ".bias")) dst = st_->to_float_interface(st_->pesos_de(base + ".bias"));
        else dst.clear();
    };
    auto load_opt = [&](const std::string& base, std::vector<float>& dst) {
        if (st_->has(base + ".weight")) dst = st_->to_float_interface(st_->pesos_de(base + ".weight"));
        else dst.clear();
    };
    load_opt(L + "self_attn.q_norm", w.q_norm);
    load_opt(L + "self_attn.k_norm", w.k_norm);
    load_bias(L + "self_attn.q_proj", w.q_b);
    load_bias(L + "self_attn.k_proj", w.k_b);
    load_bias(L + "self_attn.v_proj", w.v_b);
    // Fused QKV bias: only when all three are present and sized as expected.
    // A partial set cannot be folded into the single [out_dim] kernel arg, and
    // the run_layer fallback handles the three-kernel case.
    w.qkv_b.clear();
    if (w.q_b.size() == (size_t)w.q_out && w.k_b.size() == (size_t)w.kv_out &&
        w.v_b.size() == (size_t)w.kv_out) {
        w.qkv_b.reserve(w.q_out + 2 * w.kv_out);
        w.qkv_b.insert(w.qkv_b.end(), w.q_b.begin(), w.q_b.end());
        w.qkv_b.insert(w.qkv_b.end(), w.k_b.begin(), w.k_b.end());
        w.qkv_b.insert(w.qkv_b.end(), w.v_b.begin(), w.v_b.end());
    }

    // ── O BYTE INT8 QUE O DEVICE VAI LER (2026-12-10) ───────────────────
    //
    // Este e' o caminho `shallow`: as normas e vieses vieram, e as PROJECOES
    // estao na placa. Ate' agora a placa as tinha em f32/bf16, porque era o
    // que `warm_stream_layer`/`warm_device_weights` subiam. Com o
    // `gemv_bias_int8` existe uma forma menor de subir as mesmas matrizes —
    // e ela so' e' possivel se o byte chegar aqui.
    //
    // `int8_emprestado` NAO copia: devolve o ponteiro para dentro do mmap do
    // `.wnxf`. O `warm_stream_layer` le dali e sobe. Um `Pesos` que nao
    // guarda INT8 (safetensors) devolve ponteiro nulo, a estrutura fica falsa,
    // e a camada segue pelo caminho de sempre — a interface nao ganha uma
    // obrigacao nova.
    auto pegar_q8 = [&](const char* base) -> winnex_nano::Pesos::Int8Emprestado {
        return st_->int8_emprestado(L + base + ".weight");
    };
    w.q_e = pegar_q8("self_attn.q_proj");
    w.k_e = pegar_q8("self_attn.k_proj");
    w.v_e = pegar_q8("self_attn.v_proj");
    w.o_e = pegar_q8("self_attn.o_proj");
    w.g_e = pegar_q8("mlp.gate_proj");
    w.u_e = pegar_q8("mlp.up_proj");
    w.d_e = pegar_q8("mlp.down_proj");
    w.loaded = true;
}

// ── O DIAGNÓSTICO DA CAMADA (§200) ────────────────────────────────────────
//
// Carrega a camada pelo caminho REAL e devolve o que veio. Não é uma segunda
// implementação do carregamento — é o mesmo `load_layer`, observado. Duas
// implementações divergiriam, e a que o teste exercitasse não seria a que roda.
//
// CUSTO: uma camada. No Qwen3-4B são 7 matrizes (~400 MB em f32 no pior caso,
// o f32), o que cabe ao lado do modelo. Quem chama decide se paga.
ForwardEngine::DiagnosticoCamada
ForwardEngine::diagnostico_da_camada(int camada) const {
    LayerWeights w;
    // `load_layer` é o caminho de produção (o `shallow` só serve ao device).
    const_cast<ForwardEngine*>(this)->load_layer(camada, w);

    DiagnosticoCamada d;
    d.camada = camada;
    d.quantizada = w.quantized;
    // ── O DIAGNÓSTICO OLHA O CACHE TAMBÉM (2026-12-11) ────────────────────
    //
    // Com o cache ligado, `w.q_q8` fica VAZIO de propósito: os bytes vivem no
    // cache e são passados por ponteiro, sem cópia. Ler só `w.q_q8` faria
    // este diagnóstico relatar "não servida do arquivo" e tamanho zero no
    // caminho que de fato roda — um instrumento que mente sobre o caminho é
    // pior que nenhum, porque a próxima pessoa procura o defeito onde ele
    // não está. Mesma lição do comentário abaixo, um nível acima.
    const std::vector<int8_t>* cq = int8_cache(camada, 0);
    auto tam_q8 = [&](int qual, const std::vector<int8_t>& v) {
        const std::vector<int8_t>* c = int8_cache(camada, qual);
        return c != nullptr ? c->size() : v.size();
    };
    d.servida_do_arquivo = !w.q_q8.empty() || cq != nullptr;
    d.in_norm   = (int)w.in_norm.size();
    d.post_norm = (int)w.post_norm.size();
    d.q_norm    = (int)w.q_norm.size();
    d.k_norm    = (int)w.k_norm.size();
    d.q_bias    = (int)w.q_b.size();
    d.k_bias    = (int)w.k_b.size();
    d.v_bias    = (int)w.v_b.size();
    // O tamanho da matriz que SERÁ USADA, não o do arquivo: um caminho
    // quantizado que ficou vazio e caiu no f32 responderia o tamanho do f32.
    // As TRÊS representações contam: int8, 4 bits e f32. Olhar só duas fazia
    // o ramo int4 relatar zero — um diagnóstico que mente sobre um caminho é
    // pior do que não ter diagnóstico, porque a próxima pessoa a lê-lo procura
    // o defeito onde ele não está.
    auto maior = [](size_t q8, size_t q4, size_t f32) {
        return (int)std::max(q8, std::max(q4, f32));
    };
    d.q_proj    = maior(tam_q8(0, w.q_q8), w.q_q_pack.size(), w.q_w.size());
    d.k_proj    = maior(tam_q8(1, w.k_q8), w.k_q_pack.size(), w.k_w.size());
    d.v_proj    = maior(tam_q8(2, w.v_q8), w.v_q_pack.size(), w.v_w.size());
    d.o_proj    = maior(tam_q8(3, w.o_q8), w.o_q_pack.size(), w.o_w.size());
    d.gate_proj = maior(tam_q8(4, w.g_q8), w.g_q_pack.size(), w.g_w.size());
    d.up_proj   = maior(tam_q8(5, w.u_q8), w.u_q_pack.size(), w.u_w.size());
    d.down_proj = maior(tam_q8(6, w.d_q8), w.d_q_pack.size(), w.d_w.size());
    return d;
}


//
// dense_matmul opens an omp parallel region PER CALL, and the engine makes
// hundreds of calls per token (the lm_head alone used to make 297). On a host
// with other work, the default "use every core" turns into oversubscription and
// the engine collapses. Measured, Qwen2.5-0.5B, 32-token prefill, this build:
//
//     OMP=  1 :  1.40 s  ( 22.8 tok/s)
//     OMP=  2 :  0.86 s  ( 37.3 tok/s)
//     OMP=  4 :  0.61 s  ( 52.6 tok/s)   <- optimum
//     OMP=  8 :  0.83 s  ( 38.6 tok/s)
//     OMP= 16 :  0.79 s  ( 40.8 tok/s)
//     OMP= 28 : 90.35 s  (  0.4 tok/s)   <- 148x collapse
//
// Four threads beating twenty-eight is not a typo: each region launch costs a
// barrier, and with 28 threads the barriers dominate the 4864-wide rows.
//
// So: cap at the measured optimum unless the caller asks otherwise. An explicit
// OMP_NUM_THREADS is always honoured — the sweep above is reproducible that way,
// and a caller with a dedicated machine may legitimately want more.
namespace {
struct ThreadCap {
    ThreadCap() {
        if (std::getenv("OMP_NUM_THREADS") != nullptr) return;  // caller decides
#ifdef _OPENMP
        // `omp_set_num_threads` só existe quando OpenMP foi encontrado. O
        // CMakeLists trata OpenMP como OPCIONAL (o Apple Clang não traz
        // libomp, e exigi-lo quebrava o runner do macOS), mas esta chamada
        // não estava guardada: numa build sem OpenMP o símbolo não resolve e
        // o LINK falha — que é exatamente o que aconteceu no macos-14 da
        // 0.1.35, enquanto Windows e Linux passavam.
        //
        // Sem OpenMP a build é single-thread, então o teto não tem o que
        // limitar: não fazer nada é o comportamento correto, não uma perda.
        omp_set_num_threads(4);
#endif
    }
};
ThreadCap g_thread_cap;
}  // namespace

// ── Phase timers ───────────────────────────────────────────────────────────
// Decode was measured at 84 ms/token with only 22% of it in GPU kernels. The
// remaining 78% is host work, and guessing which part (idle hypotheses tested
// and refuted: KV-cache resize 0.08 ms, shallow reload 0.09 ms, dense_matmul
// 6.6 ms) is how a week disappears. Enabled by WINNEX_PHASE_TIMERS=1.
//
// ── A PRIMEIRA QUEBRA QUE ESTE INSTRUMENTO PRODUZIU (MEDIDO 2026-12-11) ───
//
// Qwen3-4B em modo CPU, `--medir-fases`, 1 camada = 84,56 ms:
//
//     load  = 71,54 ms   (84,6% da camada)   <- os pesos sendo lidos
//     qkv   =  6,40 ms
//     mlp   =  6,25 ms   (gate 4,19 + down 2,03)
//     oproj =  1,25 ms
//     attn  =  0,001 ms  <- ZERO: nao e' o kernel de atencao
//     kvmem =  0,001 ms
//     rope  =  0,000 ms
//
// O token inteiro reconstroi: 84,56*36 + lm_head 2191 = 5.236 ms, contra os
// 5.308 ms que o proprio relatorio totaliza. Os 72 ms de diferenca sao
// `NAO_MEDIDO` — 1% — e nao 71%: aqui o instrumento fecha.
//
// Ou seja, o gargalo NAO e' lancamento de kernel, NAO e' atencao e NAO e' o
// MLP. E' a LEITURA DOS PESOS. Dois numeros confirmam que e' leitura e nao
// computo: o arquivo tem 4,03 GB e um `read()` cru desta maquina entrega
// 6,40 GB/s, de modo que o piso fisico da camada e' ~2,3 ms contra os 71,5
// medidos — 39 GB/s efetivos, seis vezes abaixo do disco. E o `lm_head`
// (151.669 x 2.560, ~0,78 GB) leva 2.191 ms sozinho, ~0,36 GB/s, no caminho
// que le linha a linha.
//
// A pergunta que sobra — por que `load` e `lm_head` leem a 6-10% do que o
// disco entrega — tem exatamente dois candidatos, e eles se separam medindo
// em modo `device` (pesos na VRAM, nada lido do host por token): se `load`
// cair a ~0 e o tok/s subir, o custo era o HOST; se `load` continuar alto com
// os pesos na placa, o custo e' a SUBMISSAO por camada.

namespace {
struct PhaseTimers {
    bool on = std::getenv("WINNEX_PHASE_TIMERS") != nullptr;
    double rms = 0, rope = 0, attn = 0, attn_gpu = 0, resid = 0, mlp_epi = 0, lmh = 0;
    double p_pref = 0;   // PREFILL total em run_layer (seq > 1)
    // ── AS FASES DO PREFILL, MEDIDAS SEPARADAMENTE ─────────────────────
    //
    // §28: o kernel GEMM ficou 7x mais rapido isolado e o prefill ficou 7%
    // mais LENTO. Isso so' e' possivel se o matmul NAO for o termo dominante.
    // Estes slots existem para dizer QUAL e'.
    //
    // Ao contrario dos slots acima, estes contam com `seq_len > 1`: o prefill
    // e' o caminho que decide o turno, e era o unico sem numero.
    double p_proj = 0;   // QKV + O: as projecoes de atencao
    double p_attn = 0;   // a atencao em si (device ou host)
    double p_mlp = 0;    // gate/up/down + SiLU
    double p_norm = 0;   // RMSNorm (entrada e pos-atencao)
    double p_rope = 0;   // RoPE no prefill
    double p_kv   = 0;   // prepare_kv / reserva do KV por camada
    double p_load = 0;   // load_layer_shallow / load_layer por camada
    double p_res  = 0;   // residuo e epilogo
    double p_layer = 0;  // a CAMADA INTEIRA (soma das fases + o nao-medido)
    double p_kvmem = 0;  // o memcpy do K/V para o cache (O(seq))
    double p_cpy   = 0;  // copias de q/k/v e de saida
    double p_oproj = 0;  // projecao O (depois da atencao)
    double p_embed = 0;  // embed_ids
    double rms2 = 0;     // RMSNorm final (decode)
    double d_proj = 0;   // QKV + O no decode (seq==1)
    double d_mlp  = 0;   // gate/up/down no decode
    double d_layer = 0;  // a CAMADA INTEIRA no decode (36 por token)
    // ── AS FASES DO DECODE, SEPARADAS (G7, 2026-11-25) ──────────────────
    //
    // MEDIDO: o `d_proj` somava QKV e O, e a projeção O não tinha cronômetro
    // nenhum no decode. O `NAO_MEDIDO` de 14,39 ms/token da §30 vinha daqui:
    // a soma dos instrumentos não cobria a camada, e "o resto" era um número
    // só, sem nome.
    //
    // A regra que estes slots seguem é a do §29: **cada fase tem o seu**.
    // Um cronômetro que cobre duas coisas responde "as duas juntas", que é a
    // resposta que não permite decidir nada.
    double d_qkv    = 0;  // só as projeções Q/K/V
    double d_oproj  = 0;  // só a projeção O
    double d_attn   = 0;  // só a atenção (não a montagem do Q/K/V)
    //: A CAMADA, medindo UMA camada só.
    //:
    //: `d_layer` soma as 36 camadas; dividir por `n` (chamadas de forward)
    //: dá o token inteiro, e comparar com a soma dos estágios dava um
    //: `NAO_MEDIDO` de 412 ms que era erro de conta, não de instrumentação.
    //: `d_uma_camada` é o tempo de UMA camada, e é ele que se compara com a
    //: soma das fases — que também são por camada, acumuladas 36×.
    double d_uma_camada = 0;
    //: Quantas camadas o modelo tem. O `PhaseTimers` não conhece a config —
    //: ele é uma struct de contadores — então quem mede informa.
    int camadas_do_modelo = 1;
    double d_norm   = 0;  // RMSNorm de entrada e a pós-atenção
    double d_kvmem  = 0;  // o memcpy do K/V para o cache
    double d_rope   = 0;  // RoPE no decode
    double d_load   = 0;  // load_layer / warm_stream_layer (36x por token)
    double d_gate   = 0;  // só o gate+up (antes do SiLU)
    double d_down   = 0;  // só o down
    double d_silu   = 0;  // só a multiplicação do SiLU
    int n = 0;
    ~PhaseTimers() {
        if (!on || n == 0) return;
        std::fprintf(stderr,
            "[phase] n=%d  rms=%.2f rope=%.2f attn=%.2f (gpu=%.2f) resid=%.2f "
            "mlp_epi=%.2f lm_head=%.2f  (total=%.2f ms/token)  PREFILL=%.1f ms\n",
            n, rms / n, rope / n, attn / n, attn_gpu / n, resid / n, mlp_epi / n, lmh / n,
            (rms + rope + attn + resid + mlp_epi + lmh) / n, p_pref);
        // ── O DECODE, ESTÁGIO POR ESTÁGIO ────────────────────────────────
        //
        // `NAO_MEDIDO` deixou de ser um monte: com as fases separadas ele
        // mede o que NÃO tem cronômetro, e um número pequeno ali significa
        // que a instrumentação está fechada — não que o tempo desapareceu.
        // ── A CONTA É POR CAMADA, DOS DOIS LADOS ─────────────────────────
        //
        // `d_layer` soma as 36; `d_qkv` & cia. também (uma vez por camada,
        // 36 por token). Dividir as duas por `n` e subtrair compara 36
        // camadas com 36 camadas — o que dava `NAO_MEDIDO=412` era comparar
        // UMA camada (`d_uma_camada`) com a soma das 36.
        const double soma_fases = d_qkv + d_oproj + d_attn + d_norm +
                                  d_kvmem + d_rope + d_load + d_mlp;
        const double camadas = static_cast<double>(std::max(1, camadas_do_modelo));
        std::fprintf(stderr,
            "          DECODE/token: 36 camadas=%.2f  (1 camada=%.2f)  "
            "lm_head=%.2f rms2=%.2f  TOTAL=%.2f ms/token\n",
            d_layer / n, d_uma_camada / n, lmh / n, rms2 / n,
            (d_layer + lmh + rms2) / n);
        std::fprintf(stderr,
            "          DECODE/camada: medido=%.3f  fases=%.3f  NAO_MEDIDO=%.3f\n"
            "            qkv=%.3f oproj=%.3f attn=%.3f norm=%.3f kvmem=%.3f "
            "rope=%.3f load=%.3f\n"
            "            mlp=%.3f (gate=%.3f silu=%.3f down=%.3f)\n",
            d_uma_camada / n,
            soma_fases / (n * camadas),
            d_uma_camada / n - soma_fases / (n * camadas),
            d_qkv / (n * camadas), d_oproj / (n * camadas),
            d_attn / (n * camadas), d_norm / (n * camadas),
            d_kvmem / (n * camadas), d_rope / (n * camadas),
            d_load / (n * camadas),
            d_mlp / (n * camadas), d_gate / (n * camadas),
            d_silu / (n * camadas), d_down / (n * camadas));
    }
};
PhaseTimers g_phase;
struct ScopedTimer {
    PhaseTimers& t; double& slot; bool on; std::chrono::steady_clock::time_point a;
    ScopedTimer(PhaseTimers& tt, double& s, bool o)
      : t(tt), slot(s), on(o), a(std::chrono::steady_clock::now()) {}
    ~ScopedTimer() {
        if (on) slot += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - a).count();
    }
};
}  // namespace

float ForwardEngine::RoPEInvFreq(int j) const {
    const int hd = cfg_.head_dim;
    const float base = std::pow(cfg_.rope_theta, -2.0f * j / (float)hd);
    if (cfg_.rope_type != "llama3") return base;

    // llama3 RoPE. Porta fiel de modeling_rope_utils._compute_llama3_parameters:
    // as duas metades (frequência alta e baixa) usam `inv_freq` DIFERENTES, e a
    // transição é uma interpolação, não um corte. A versão anterior deste
    // código não existia — `rope_scaling` era ignorado — e no Llama-3.2 isso
    // deixava 15 das 32 dimensões com a invariante errada por um fator de 32.
    const double theta = (double)cfg_.rope_theta;
    const double inv = std::pow(theta, -2.0 * j / (double)hd);
    const double factor = (double)cfg_.rope_factor;
    const double lo_f = (double)cfg_.rope_low_freq_factor;
    const double hi_f = (double)cfg_.rope_high_freq_factor;
    const double old_ctx = (double)(cfg_.rope_original_max_pos > 0
                                    ? cfg_.rope_original_max_pos
                                    : cfg_.max_position_embeddings);
    const double low_wavelen = old_ctx / lo_f;
    const double high_wavelen = old_ctx / hi_f;
    // pi como literal, não M_PI: `M_PI` não existe no MSVC sem
    // `_USE_MATH_DEFINES`, e o padrão C++ não a exige em <cmath>. O build
    // quebrou no runner do Windows por causa desta linha — o Linux passou e
    // o macOS/Windows não, que é a assinatura de uma macro POSIX usada como
    // se fosse padrão.
    constexpr double kPi = 3.14159265358979323846;
    const double wavelen = 2.0 * kPi / inv;

    double inv_llama = (wavelen > low_wavelen) ? inv / factor : inv;
    if (!(wavelen < high_wavelen) && !(wavelen > low_wavelen)) {
        // Faixa de transição. O sinal do smooth_factor é o do código oficial:
        // (old_ctx/wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor).
        const double smooth = (old_ctx / wavelen - lo_f) / (hi_f - lo_f);
        inv_llama = (1.0 - smooth) * (inv_llama / factor) + smooth * inv_llama;
    }
    return (float)inv_llama;
}

namespace {
// Despacha uma projeção para o kernel certo.
//
// O MESMO PONTO DE DECISÃO PARA AS SETE PROJEÇÕES. Se cada chamada decidisse
// sozinha, uma delas esqueceria o ramo quantizado e o modelo responderia com
// uma camada em f32 e outra em 4 bits — o tipo de erro que não dá exceção e
// aparece só como qualidade pior.
inline void projecao(float* y, const float* x,
                     const std::vector<float>& w_f32,
                     const std::vector<uint8_t>& w_q4,
                     const std::vector<float>& w_scale,
                     int in_dim, int out_dim,
                     const std::vector<int8_t>& w_q8 = {},
                     const std::vector<float>& w_q8_scale = {},
                     const std::vector<int8_t>* cache_q8 = nullptr) {
    if (cache_q8 != nullptr && !w_q8_scale.empty()) {
        // O CAMINHO QUE NÃO COPIA — o cache já é `[out][in]`, que é o layout
        // que esta conta espera. Passar o ponteiro evita mover 4,03 GB por
        // token, que é o que derrubava o processo (ver `projecao_q8`).
        winnex_nano::dense_matmul_int8_ptr(y, x, cache_q8->data(),
                                           w_q8_scale.data(),
                                           in_dim, out_dim, in_dim);
    } else if (!w_q8.empty()) {
        winnex_nano::dense_matmul_int8(y, x, w_q8, w_q8_scale, in_dim, out_dim);
    } else if (!w_q4.empty()) {
        // dense_matmul_fbb4 toma (in_dim, out_dim) nessa ordem — ver a
        // assinatura em tensor_ops.hpp. A ordem aqui segue a mesma.
        winnex_nano::dense_matmul_fbb4(y, x, w_q4, w_scale, in_dim, out_dim);
    } else {
        winnex_nano::dense_matmul(y, x, w_f32.data(), in_dim, out_dim);
    }
}

// ── A PORTA QUE NÃO COPIA O CACHE (2026-12-11) ───────────────────────────
//
// `projecao` acima exige um `vector<int8_t>`, e o cache de pesos é um vetor
// de 4,03 GB. Copiá-lo por token para um temporário era o que derrubava o
// processo: os dois juntos não cabem ao lado dos 16 GB do modelo mapeado.
//
// Esta versão recebe o ponteiro do cache e um `precisa_transpor`, e só cai no
// caminho de cópia quando não há cache — que é o comportamento antigo, não
// uma segunda implementação.
inline void projecao_q8(float* y, const float* x,
                        const std::vector<int8_t>& w_q8,
                        const std::vector<float>& w_q8_scale,
                        const std::vector<int8_t>* cache,
                        int in_dim, int out_dim) {
    if (cache != nullptr) {
        // O cache guarda o layout `[out][in]` que esta conta espera, então o
        // passo da linha é `in_dim` — e nada é copiado.
        winnex_nano::dense_matmul_int8_ptr(y, x, cache->data(),
                                           w_q8_scale.data(),
                                           in_dim, out_dim, in_dim);
    } else {
        winnex_nano::dense_matmul_int8(y, x, w_q8, w_q8_scale, in_dim, out_dim);
    }
}
}  // namespace

void ForwardEngine::run_layer(int layer, std::vector<float>& h, int seq_len,
                              std::vector<float>& k_cache, std::vector<float>& v_cache,
                              int cache_pos) {
    // Both paths prefer the RESIDENT copy when there is one.
    //
    // The comment here used to say the CPU path "keeps the historical per-call
    // load (it costs nothing measurable)". That was wrong, and it was the whole
    // CPU bottleneck: load_layer() re-reads seven matrices from the checkpoint
    // per layer, per token. Measured on the published 0.1.34 wheel: 0.25 tok/s
    // on a 32-token prefill.
    // THREE COPIES CAN ANSWER, and they are the same matrices in the same f32
    // form: the device-resident one, the one-time f32 materialisation, and the
    // per-forward scratch. `cast_layers_` comes first because it is the only
    // one that exists when the model did not fit the RAM budget — and reading
    // it costs nothing, where the scratch re-converts 16 GB every forward.
    LayerWeights w_scratch;
    const bool can_cast = layer < (int)cast_layers_.size() &&
                          cast_layers_[(size_t)layer] != nullptr;
    const bool can_resident = layer < (int)resident_.size() &&
                              resident_[(size_t)layer] != nullptr;
    LayerWeights& w = can_cast      ? *cast_layers_[(size_t)layer]
                    : can_resident  ? *resident_[(size_t)layer]
                                    : w_scratch;
    // ── O DESPEJO QUE FAZ "stream" USAR POUCA GPU ─────────────────────────
    //
    // `device_weights_` faz `run_layer` pedir cada projeção ao device pelo
    // nome (`L<n>.q_proj`). Só que `weight_buffer()` NUNCA despeja uma tag: sem
    // o despejo, subir camada a camada acumula as 36 e o "uma camada por vez"
    // termina nos mesmos 13,54 GB do modelo inteiro.
    //
    // Aqui a camada anterior sai antes de a próxima subir. Uma camada do
    // Qwen3-4B são 403,7 MB em f32 (201,9 MB em bf16) — contra 13,54 GB do
    // modelo. É o modo `stream` que o README do nano descreve e que o sg-core
    // não implementava: ele batizava o modo e voltava para a CPU.
    if (stream_device_ && gpu_ != nullptr) {
        // Despeja a camada anterior e sobe esta. `warm_stream_layer` precisa
        // rodar ANTES do primeiro `matmul_device`, que exige a tag residente —
        // sem ela a geração morria com "weight not resident: L0.q_proj".
        //
        // Se a placa não aceitar a camada, `device_weights_` volta a falso e
        // esta camada roda no host: mais lenta, e o modo diz qual caminho está
        // em uso (`weight_mode()`). Falhar alto por não caber UMA camada de
        // 403 MB seria pior que o modelo responder.
        if (layer > 0) gpu_->release_layer(layer - 1);
        // ── O BYTE PRIMEIRO, O FLOAT SE ELE NAO VIER (2026-12-10) ───────
        //
        // `warm_stream_layer_int8` sobe as sete projecoes pelo kernel int8,
        // que move 1 byte por peso em vez de 4. Ele responde `false` quando o
        // store nao guarda INT8 ou quando o kernel nao compilou nesta placa —
        // e ai' a camada sobe pelo caminho de sempre, sem que nada quebre.
        //
        // A ordem importa nos dois sentidos: tentar o byte primeiro e' o que
        // torna a economia real; e mante-lo ANTES do caminho float e' o que
        // deixa um arquivo `.wnxf` servido no formato em que foi gravado, em
        // vez de pagar a desquantizacao que o formato existe para evitar.
        bool subiu = false;
        if (seq_len == 1 && int8_weights_)
            subiu = warm_stream_layer_int8(layer);
        if (!subiu && !warm_stream_layer(layer)) {
            stream_device_ = false;
            device_weights_ = false;
            weight_mode_ = "stream-host";
        }
    }
    if (&w == &w_scratch) {
        ScopedTimer _ld(g_phase, g_phase.p_load, g_phase.on && seq_len > 1);
        // O DECODE TAMBÉM PAGA ESTE CARREGAMENTO, 36x POR TOKEN. Sem medir,
        // ele cai no `NAO_MEDIDO` e o número que sobra não diz se o custo é
        // de I/O, de conversão de peso, ou de kernel.
        ScopedTimer _dl(g_phase, g_phase.d_load, g_phase.on && seq_len == 1);
        if (device_weights_) load_layer_shallow(layer, w);
        else                 load_layer(layer, w);
    }
    const int H = w.hidden, nh = cfg_.num_attention_heads, nkv = cfg_.num_key_value_heads;
    const int hd = cfg_.head_dim;

    // 1. Input layernorm (RMSNorm).
    std::vector<float>& hn = scratch(m_hn_, (std::size_t)H * seq_len);
    { ScopedTimer _t(g_phase, g_phase.rms, g_phase.on && seq_len == 1);
      ScopedTimer _dn(g_phase, g_phase.d_norm, g_phase.on && seq_len == 1);
      ScopedTimer _p(g_phase, g_phase.p_norm, g_phase.on && seq_len > 1);
      rms_norm(hn.data(), h.data(), w.in_norm.data(), seq_len, H, cfg_.rms_norm_eps); }

    // 2. QKV projections (dense f32) — batched as (seq*H).
    std::vector<float>& q = scratch(m_q_, (std::size_t)seq_len * w.q_out);
    std::vector<float>& k = scratch(m_k_, (std::size_t)seq_len * w.kv_out);
    std::vector<float>& v = scratch(m_v_, (std::size_t)seq_len * w.kv_out);
    { ScopedTimer _p(g_phase, g_phase.p_proj, g_phase.on && seq_len > 1);
      // `d_qkv`, E NÃO `d_proj`: o `d_proj` somava esta projeção e a de saída,
      // e as duas juntas não respondem "qual das duas pesa".
      ScopedTimer _d(g_phase, g_phase.d_qkv, g_phase.on && seq_len == 1);
    if (gpu_ != nullptr) {
        // GPU path: one batched call per projection instead of seq_len calls.
        // The bias is fused into the kernel, so the CPU-side add loops below
        // are not executed here.
        //
        // Q/K/V have different output widths (q_out = heads*head_dim,
        // kv_out = kv_heads*head_dim) so they cannot be a single GEMM without
        // padding buffers to the larger width and slicing after — the padding
        // costs more bandwidth than the three separate launches.
        //
        // The `tag` is the safetensors tensor name. The device cache keys on
        // it, so the weights stay resident on the GPU even when the host copy
        // is streamed in per layer through a reused scratch buffer — which is
        // the only way the 7B gets GPU speed at all (13.1 GB bf16 of device
        // weights, host RAM stays at ~2.3 GB anonymous).
        if (device_weights_) {
        // Q/K/V FUSED — same shape of win as the gate+up fusion below, and the
        // previous comment here ("they cannot be a single GEMM without padding
        // buffers") was true only for a PADDED concat. With a ragged one it is
        // exact: the three output widths are just stacked, [q_out | kv_out |
        // kv_out], and the kernel is a plain row-major [sum_out, H] GEMM. No
        // padding, no slicing, no extra kernel.
        //
        // This is the lever the repo's own measurement pointed at: "the cost is
        // not the transfer lock, it is one clFinish per projection (7 x 28 =
        // 196 round-trips per token)" (29e784c). Fusing QKV takes the layer
        // from 7 round-trips to 5. The weights are concatenated ONCE, at
        // upload, by warm_device_weights(), and cached under one tag.
        //
        // The fused path needs a single bias vector folded into the kernel. The
        // three biases have different lengths, so they are concatenated the same
        // way; when the checkpoint has none (Qwen3, Llama) we pass no bias and
        // the three separate kernels below keep handling the all-zero case.
        if (gpu_->has_weight(("L" + std::to_string(layer) + ".qkv_proj").c_str())) {
            const int qkv_out = w.q_out + 2 * w.kv_out;
            std::vector<float> qkv((size_t)seq_len * qkv_out);
            gpu_->matmul_device(("L" + std::to_string(layer) + ".qkv_proj").c_str(),
                                hn.data(), seq_len, qkv_out, H,
                                (w.q_b.size() + w.k_b.size() + w.v_b.size())
                                    ? w.qkv_b.data() : nullptr,
                                qkv.data());
            ScopedTimer _pq(g_phase, g_phase.p_cpy, g_phase.on && seq_len > 1);
            for (int t = 0; t < seq_len; ++t) {
                const float* row = qkv.data() + (size_t)t * qkv_out;
                std::memcpy(q.data() + (size_t)t * w.q_out, row,
                            (size_t)w.q_out * sizeof(float));
                std::memcpy(k.data() + (size_t)t * w.kv_out, row + w.q_out,
                            (size_t)w.kv_out * sizeof(float));
                std::memcpy(v.data() + (size_t)t * w.kv_out, row + w.q_out + w.kv_out,
                            (size_t)w.kv_out * sizeof(float));
            }
        } else {
            gpu_->matmul_device(("L" + std::to_string(layer) + ".q_proj").c_str(),
                                hn.data(), seq_len, w.q_out, H,
                                w.q_b.empty() ? nullptr : w.q_b.data(), q.data());
            gpu_->matmul_device(("L" + std::to_string(layer) + ".k_proj").c_str(),
                                hn.data(), seq_len, w.kv_out, H,
                                w.k_b.empty() ? nullptr : w.k_b.data(), k.data());
            gpu_->matmul_device(("L" + std::to_string(layer) + ".v_proj").c_str(),
                                hn.data(), seq_len, w.kv_out, H,
                                w.v_b.empty() ? nullptr : w.v_b.data(), v.data());
        }
        }  // fim do ramo device_weights_
    } else {
        for (int t = 0; t < seq_len; ++t) {
            const float* xt = hn.data() + (size_t)t * H;
            float* qt = q.data() + (size_t)t * w.q_out;
            float* kt = k.data() + (size_t)t * w.kv_out;
            float* vt = v.data() + (size_t)t * w.kv_out;
            projecao(qt, xt, w.q_w, w.q_q_pack, w.q_scale, H, w.q_out, w.q_q8, w.q_q8_scale, int8_cache(layer, 0));
            projecao(kt, xt, w.k_w, w.k_q_pack, w.k_scale, H, w.kv_out, w.k_q8, w.k_q8_scale, int8_cache(layer, 1));
            projecao(vt, xt, w.v_w, w.v_q_pack, w.v_scale, H, w.kv_out, w.v_q8, w.v_q8_scale, int8_cache(layer, 2));
            // Attention biases (Qwen2/Qwen2.5). No-op when the checkpoint has
            // none. O caminho da GPU funde isto no kernel.
            if (!w.q_b.empty()) for (int o = 0; o < w.q_out; ++o) qt[o] += w.q_b[o];
            if (!w.k_b.empty()) for (int o = 0; o < w.kv_out; ++o) kt[o] += w.k_b[o];
            if (!w.v_b.empty()) for (int o = 0; o < w.kv_out; ++o) vt[o] += w.v_b[o];
        }
    }

    }  // fim do cronometro das projecoes QKV

    // 3. RoPE on Q (all heads) and K (kv heads) at their absolute positions.
    //    Q layout: [t, nh*hd]; K layout: [t, nkv*hd].
    //
    //    CONVENTION (Qwen2 / Llama / HF "rotate_half"), which is NOT the naive
    //    interleaved-pair rotation:
    //
    //      inv_freq[j] = theta^(-2j/hd)        for j = 0 .. hd/2-1
    //      out[j]         = x[j]   *cos(p·inv_freq[j]) - x[j+hd/2]*sin(...)
    //      out[j + hd/2]  = x[j+hd/2]*cos(...)         + x[j]       *sin(...)
    //
    //    Two errors this replaces (measured: perplexity 2.5e7 vs 37.4 against
    //    transformers on Qwen2.5-0.5B — correlation of logits ≈ 0 at every
    //    position, i.e. the forward did not reproduce the model at all):
    //
    //      (a) the exponent used -2j/hd with j stepping by 2 over [0, hd),
    //          which yields 34 distinct frequencies instead of hd/2 = 32, and
    //          shifts every frequency by a factor of two (j=2 gave 0.4217
    //          where the model uses 0.6494);
    //      (b) the pairs were rotated as (j, j+1) — INTERLEAVED — whereas the
    //          model pairs element j with element j+hd/2 ("rotate_half").
    //          Interleaved and rotate_half are different bases of the same
    //          dimension, so mixing them scrambles the rotation entirely.
    //
    //    The precomputed table below is theta-independent per position and is
    //    cached for the sequence, so the pow()/cos()/sin() are evaluated once
    //    per (position, frequency) instead of once per (position, head, freq).
    // PER-HEAD Q/K RMSNorm (Qwen3) — applied over head_dim, per head, BEFORE
    // RoPE. Without it the attention scores are scaled differently from the
    // reference: measured on Qwen3-4B, logit correlation was 1.000000 for a
    // single token (attention trivial, norms irrelevant) and ~0.47 for n>=2 —
    // exactly the signature of a missing attention-time normalisation.
    if (!w.q_norm.empty() || !w.k_norm.empty()) {
        for (int t = 0; t < seq_len; ++t) {
            for (int hh = 0; hh < nh; ++hh) {
                float* hq = q.data() + ((size_t)t * nh + hh) * hd;
                float ss = 0.0f;
                for (int j = 0; j < hd; ++j) ss += hq[j] * hq[j];
                const float inv = 1.0f / std::sqrt(ss / hd + cfg_.rms_norm_eps);
                if (!w.q_norm.empty()) for (int j = 0; j < hd; ++j) hq[j] = hq[j] * inv * w.q_norm[j];
                else                   for (int j = 0; j < hd; ++j) hq[j] = hq[j] * inv;
            }
            for (int hh = 0; hh < nkv; ++hh) {
                float* hk = k.data() + ((size_t)t * nkv + hh) * hd;
                float ss = 0.0f;
                for (int j = 0; j < hd; ++j) ss += hk[j] * hk[j];
                const float inv = 1.0f / std::sqrt(ss / hd + cfg_.rms_norm_eps);
                if (!w.k_norm.empty()) for (int j = 0; j < hd; ++j) hk[j] = hk[j] * inv * w.k_norm[j];
                else                   for (int j = 0; j < hd; ++j) hk[j] = hk[j] * inv;
            }
        }
    }

    { ScopedTimer _t(g_phase, g_phase.rope, g_phase.on && seq_len == 1);
        ScopedTimer _p(g_phase, g_phase.p_rope, g_phase.on && seq_len > 1);
        const int half = hd / 2;
        std::vector<float> cosT((size_t)seq_len * half), sinT((size_t)seq_len * half);
        for (int t = 0; t < seq_len; ++t) {
            const int abs_pos = cache_pos + t;
            for (int j = 0; j < half; ++j) {
                const float inv = RoPEInvFreq(j);
                const float ang = (float)abs_pos * inv;
                cosT[(size_t)t * half + j] = std::cos(ang);
                sinT[(size_t)t * half + j] = std::sin(ang);
            }
        }
        auto rope_apply = [&](float* row, int t) {
            const float* c = cosT.data() + (size_t)t * half;
            const float* s = sinT.data() + (size_t)t * half;
            for (int j = 0; j < half; ++j) {
                const float x1 = row[j], x2 = row[j + half];
                row[j]        = x1 * c[j] - x2 * s[j];
                row[j + half] = x2 * c[j] + x1 * s[j];
            }
        };
        for (int t = 0; t < seq_len; ++t) {
            for (int hh = 0; hh < nh; ++hh)
                rope_apply(q.data() + ((size_t)t * nh + hh) * hd, t);
            for (int hh = 0; hh < nkv; ++hh)
                rope_apply(k.data() + ((size_t)t * nkv + hh) * hd, t);
        }
    }

    // 4. Cache K/V and attend (GQA: each KV head serves nh/nkv query heads).
    // O MEMCPY PARA O CACHE E' O(seq) E NAO TINHA CRONOMETRO (§28).
    { ScopedTimer _pkv(g_phase, g_phase.p_kvmem, g_phase.on && seq_len > 1);
      ScopedTimer _dkv(g_phase, g_phase.d_kvmem, g_phase.on && seq_len == 1);
    for (int t = 0; t < seq_len; ++t) {
        std::memcpy(k_cache.data() + (size_t)(cache_pos + t) * w.kv_out,
                    k.data() + (size_t)t * w.kv_out, (size_t)w.kv_out * sizeof(float));
        std::memcpy(v_cache.data() + (size_t)(cache_pos + t) * w.kv_out,
                    v.data() + (size_t)t * w.kv_out, (size_t)w.kv_out * sizeof(float));
    }
    }

    int ctx_len = cache_pos + seq_len;

    // 5. Attention output: for each query head, attend to all cached keys.
    std::vector<float>& attn_out = scratch(m_attn_, (std::size_t)seq_len * w.q_out);

    // ── ATENÇÃO NA GPU ───────────────────────────────────────────────────
    //
    // O caminho CPU abaixo foi, medido, a causa de 29x de desvantagem no
    // prefill: para cada (token, cabeça) um laço serial de hd sobre todas as
    // chaves. Aqui o mesmo cálculo — softmax causal exato, não top-k — vai
    // para o device num único launch por camada.
    //
    // Paridade verificada nos buffers reais: 1,9e-06 contra a referência em
    // numpy, e o estado escondido das camadas 0..2 difere em menos de 6e-06
    // entre os dois caminhos.
    { ScopedTimer _t(g_phase, g_phase.attn, g_phase.on && seq_len == 1);
    // `d_attn` é o MESMO intervalo do `attn` acima, e existe separado porque
    // o relatório do decode precisa dele na soma da camada. Manter os dois é
    // mais barato que reescrever o relatório do prefill, que usa `attn`.
    ScopedTimer _da(g_phase, g_phase.d_attn, g_phase.on && seq_len == 1);
    ScopedTimer _p(g_phase, g_phase.p_attn, g_phase.on && seq_len > 1);
    const bool attn_gpu = gpu_ != nullptr && gpu_->has_attention();
    // The resident path is preferred whenever the buffers exist: it ships only
    // the new rows instead of the whole cache. Both paths produce the same
    // numbers (parity verified against transformers), so this is a pure
    // bandwidth decision.
    // ── KV cache residente no device: implementado, exato, e MAIS LENTO ───
    //
    // A hipótese era que os 48 reenvios bloqueantes do cache por token fossem o
    // gargalo. Medido A/B no MESMO binário, ctx=512, 24 tokens por braço:
    //
    //   residente  192 ms/token   (157 -> 192, +22%)
    //   reenvio    157 ms/token   (baseline)
    //
    // Paridade exata nos dois (cos=1.0 contra transformers, PPL 48,0367 vs
    // 48,0341 em ambos). Ou seja: a correção está certa e não paga.
    //
    // A leitura que sobrou dos números: o tempo medido por chamada de atenção
    // (10,8 ms) NÃO é transferência — é o host esperando trabalho já enfileirado
    // dos matmuls. Por isso a soma das 24 chamadas (259 ms) excede o token
    // inteiro (111 ms). O número sólido é o tempo de kernel, medido por evento:
    // ~55 ms de 111 (49%) é compute de device, e o resto é host + sync.
    //
    // ── Ligado por padrão a partir de 0.1.37 ──────────────────────────────
    //
    // O A/B acima (-22%) foi medido quando o token custava 157 ms e o host
    // dominava o orçamento, então o reenvio do KV era barato comparado ao
    // resto. Depois do GEMV e do lm_head no device o token caiu para ~13 ms, e
    // a mesma transferência passou a ser uma fração visível dele. Remedido, o
    // caminho residente agora GANHA — e ganha mais quanto maior o contexto,
    // porque é justamente o cache que deixa de ser reenviado:
    //
    //   ctx    reenvio   residente
    //   512    12,86 ms   12,00 ms    -7%
    //   1024   16,77 ms   14,60 ms   -13%
    //   2048   26,26 ms   20,13 ms   -23%
    //
    // Paridade conferida nos dois caminhos em 7 passos (prefill + 6 de decode):
    // max|d| = 0,000e+00 em todos, argmax idêntico, token final igual. Não é
    // "equivalente dentro da tolerância" — é o mesmo resultado.
    //
    // WINNEX_KV_RESIDENT=0 força o caminho antigo, para quem quiser reconferir
    // o A/B ou investigar uma divergência.
    // NAO E' `static`. A reserva pode falhar em TEMPO DE EXECUCAO, e uma
    // variavel estatica nao poderia cair para o caminho nao-residente depois
    // da primeira tentativa -- que e' exatamente quando a alocacao falha.
    // Medido 2026-11-19: o crash (CL_MEM_OBJECT_ALLOCATION_FAILURE no
    // enqueue) vinha de `prepare_kv` recusar a reserva de 77 GB e o motor
    // seguir em modo device com buffers parciais.
    //
    // ── O PADRAO VIROU "DESLIGADO" (2026-11-20), PELA MEDIÇÃO ────────────
    //
    // O comentário acima registra um A/B em que o caminho residente era 22%
    // MAIS LENTO (192 ms contra 157 ms por token) a ctx=512, e mesmo assim era
    // o padrão. Hoje há um motivo mais forte para desligá-lo: ele DERRUBA o
    // servidor.
    //
    // MEDIDO 2026-11-20, neste servidor, Qwen3-4B em modo `device`:
    //
    //   KV residente LIGADO   -> `double free or corruption (out)` no PRIMEIRO
    //                            request; o processo aborta e o /demo gasta o
    //                            timeout inteiro sem resposta.
    //   KV residente DESLIGADO-> 200 em 0,93 s, estável em 3 requests seguidos.
    //
    // O caminho residente compartilha `impl_->q_buf`/`impl_->o_buf` com o
    // caminho por chamada, e o `grow()` de um libera o buffer que o outro tem
    // como alvo de um comando ainda na fila do OpenCL. Isso já estava escrito
    // aqui como suspeita (ver o `throw` em `run_layer`); o que faltava era
    // decidir qual caminho é o produto. É o que não cai.
    //
    // Para reabrir a investigação sem tocar no código:
    //     WINNEX_KV_RESIDENT=1  ./build/sg-core <modelo>
    // O A/B continua no binário, e o defeito continua reproduzível.
    bool kv_resident_ok = [] {
        const char* v = std::getenv("WINNEX_KV_RESIDENT");
        return v != nullptr && std::string(v) == "1";
    }();
    if (gpu_ == nullptr) kv_resident_ok = false;
    // ── A reserva é conferida AQUI, no ponto único que a consome ──────────
    //
    // O caminho residente exige que o buffer do device comporte
    // `cache_pos + seq_len`. Antes, só `prefill()` chamava `prepare_kv()` com o
    // tamanho certo; `step()` e `forward()` cresciam o cache do HOST e deixavam
    // a reserva do device para trás. Resultado, medido no Kaggle:
    //
    //   IndexError: ForwardGpu::attention_resident: context 512 exceeds reserved 306
    //
    // A primeira tentativa de correção cobriu só o `step()`, e o kernel voltou a
    // falhar — desta vez dentro de `forward()`, que a tarefa de perplexidade usa
    // e que monta caches locais com `cache_pos = 0`. Corrigir por chamador era o
    // erro de raiz: são três entradas e cada uma pode crescer de um jeito.
    //
    // Conferir aqui cobre as três de uma vez, porque todas chegam por run_layer.
    // `prepare_kv()` sai cedo quando a capacidade já basta, então o custo no
    // caso comum é uma comparação inteira por camada.
    if (attn_gpu && kv_resident_ok && gpu_->has_kv(layer)) {
        const int need = cache_pos + seq_len;
        if (need > gpu_->kv_capacity()) {
            const int max_pos = cfg_.max_position_embeddings > 0
                                ? cfg_.max_position_embeddings : need;
            // A RESERVA NAO PODE SER O CONTEXTO INTEIRO.
            //
            // MEDIDO 2026-11-19: com max_position_embeddings=262144 (o Qwen3-4B
            // declara isso), `std::min(max_pos, need + need/2)` devolvia o
            // proprio `need` crescido, e a reserva chegava a dezenas de GB. O
            // `clCreateBuffer` falhava com -4, `prepare_kv` devolvia false, e
            // como o retorno nao era lido, o motor continuava em modo device
            // com buffers parciais -- e o `clEnqueue` estourava com -4 nao
            // tratado, MATANDO O PROCESSO no primeiro pedido real.
            //
            // Reserva-se o que o pedido precisa, com folga limitada. O teto e'
            // um valor que cabe no device com o modelo residente (o 4B ocupa
            // ~14 GB de 15,9 GB).
            // O TETO E' 4096, E O NUMERO VEM DA CONTA.
            //
            // O Qwen3-4B ocupa 14,53 GB de pesos residentes numa placa de
            // 15,9 GB. Sobram 1,37 GB. O KV cache custa, por posicao de
            // contexto, `2 * camadas * kv_heads * head_dim * 4` bytes =
            // 295 KB. Entao:
            //
            //   8192 posicoes -> 2,42 GB  (14,53 + 2,42 = 16,95 > 15,9) NAO CABE
            //   4096 posicoes -> 1,21 GB  (14,53 + 1,21 = 15,74 < 15,9) cabe
            //
            // MEDIDO 2026-11-19: com o teto em 8192 o `clCreateBuffer` falhava
            // com -4 e o servidor MORRIA no primeiro pedido real. O 4096 e' o
            // maior contexto que cabe com o modelo inteiro na placa.
            //
            // ── 4096 NÃO CABE NESTA MÁQUINA, E A CONTA ESTÁ AQUI ──────
            //
            // MEDIDO 2026-11-21, no demo público: anexar um PDF aumentava o
            // prompt para ~2100 tokens e o pedido morria com
            //
            //   ForwardGpu: enqueue failed (-4) tag=L0.qkv_proj seq=2112
            //
            // `-4` é `CL_MEM_OBJECT_ALLOCATION_FAILURE`: acabou o device. A
            // reserva acima, com `need ≈ 2100`, pede
            // `min(262144, 4096, 2100 + 1050) = 3150` posições.
            //
            // O CUSTO REAL POR POSIÇÃO NÃO É 295 KB. Conferido no
            // `config.json` do Qwen3-4B: 36 camadas, 8 KV heads, head_dim 128.
            //
            //   2 × 36 × 8 × 128 × 4 bytes = 288 KB por posição
            //
            // (o comentário acima dizia 2 × camadas × kv_heads × head_dim, e a
            // conta de 295 KB estava arredondada para cima, mas o número que
            // importa é o que ela NÃO contava: os pesos residentes.)
            //
            //   3150 × 288 KB = 0,91 GB de KV
            //   + 14,66 GB de pesos medidos = 15,57 GB
            //   + os 1,08 GB de buffers de trabalho e de processos alheios na placa
            //   = 16,65 GB > 15,93 GB disponíveis
            //
            // Faltavam ~700 MB. É por isso que o defeito era INTERMITENTE: com
            // a placa mais livre passava, e com a mesma GPU ocupada por um
            // `winnex_claude_men` órfão quebava. E anexo quebrava sempre, porque
            // anexo é exatamente o que empurra `need` para a faixa onde a conta
            // não fecha.
            //
            // ── O TETO PASSA A SEGUIR A VRAM LIVRE ────────────────────
            //
            // MEDIDO 2026-11-21, duas vezes, com números diferentes:
            //
            //   pesos em f32 (13,54 GB) -> 0,5 GB livres -> 2048 posições
            //   pesos em bf16 (6,77 GB) -> 7,2 GB livres -> cabe muito mais
            //
            // O teto fixo era uma resposta certa para a medição em f32 e
            // errada para a de bf16. Uma constante não sabe qual das duas
            // está valendo — então ela deixa de ser constante.
            //
            // A reserva agora é `7/8 da VRAM livre`, lida do device quando o
            // driver informa (com `WINNEX_GPU_RESERVA_MB` já subtraída quando
            // ele não informa). O 1/8 que sobra é para as ativações e a
            // fragmentação do alocador.
            //
            // `gpu_->kv_positions_that_fit()` devolve 0 quando não há número
            // do device — e aí vale o piso de 2048, que é o valor medido como
            // seguro na pior condição.
            ScopedTimer _pk(g_phase, g_phase.p_kv, g_phase.on && seq_len > 1);
            const int cabe_no_device = gpu_->kv_positions_that_fit(
                cfg_.num_hidden_layers, cfg_.num_key_value_heads, cfg_.head_dim);
            const int kReservaMaxima = cabe_no_device > 0 ? cabe_no_device : 2048;
            const int alvo = std::min({max_pos, kReservaMaxima,
                                       need + std::max(128, need / 4)});
            if (!gpu_->prepare_kv(alvo, cfg_.num_key_value_heads, cfg_.head_dim,
                                  cfg_.num_hidden_layers)) {
                // O CONTRATO DE `prepare_kv` E' O QUE DIZ QUE E': false
                // significa "use attention(), que sobe o cache por chamada".
                // Honrar o retorno evita o crash; ignorar o transformou num
                // erro de alocacao no meio do kernel.
                kv_resident_ok = false;
            }
        }
    }
    const bool attn_res = attn_gpu && kv_resident_ok && gpu_->has_kv(layer);
    if (g_phase.on && seq_len == 1) {
        // Split the attention block: the KV-cache memcpy below is separate
        // from the device call, and they were being charged together.
        auto _a = std::chrono::steady_clock::now();
        if (attn_res) {
            // k_cache/v_cache hold the WHOLE cache; the device needs only the
            // rows being appended, or position cache_pos would receive row 0.
            // (This was the first version's bug: prefill was exact because
            // cache_pos == 0, decode diverged silently.)
            const size_t newrow = (size_t)cache_pos * (size_t)w.kv_out;
            const bool ok = gpu_->attention_resident(
                layer, q.data(), k_cache.data() + newrow,
                v_cache.data() + newrow, attn_out.data(), seq_len, nh, nkv, hd,
                cache_pos);
            if (!ok) {
                // NAO CHAMAR `attention()` AQUI.
                //
                // MEDIDO 2026-11-19: cair para `attention()` logo apos o
                // enqueue do caminho residente falhar produzia
                // "double free or corruption (out)". Os dois caminhos
                // compartilham `impl_->q_buf`/`o_buf`, e `grow` de um libera o
                // buffer que o outro tem como alvo de um comando ainda na
                // fila do OpenCL -- o driver corrompe o heap.
                //
                // O caminho correto para "o device nao comporta" e' a CPU
                // INTEIRA, que o motor ja' decide em `enable_gpu()` e que
                // `gpu_refusal()` explica. Tentar metade no device e metade no
                // host foi a origem de tres defeitos nesta sessao.
                throw std::runtime_error(
                    "ForwardGpu::attention_resident: enqueue recusado; "
                    "rode com --cpu ou reduza o contexto");
            }
            g_phase.attn_gpu += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - _a).count();
        } else if (attn_gpu) {
            gpu_->attention(q.data(), k_cache.data(), v_cache.data(), attn_out.data(),
                            seq_len, cache_pos + seq_len, nh, nkv, hd, cache_pos);
            g_phase.attn_gpu += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - _a).count();
        }
    } else if (attn_res) {
        const size_t newrow = (size_t)cache_pos * (size_t)w.kv_out;
        if (!gpu_->attention_resident(layer, q.data(), k_cache.data() + newrow,
                                      v_cache.data() + newrow,
                                      attn_out.data(), seq_len, nh, nkv, hd,
                                      cache_pos)) {
            // Ver a nota acima: nao misturar os dois caminhos.
            throw std::runtime_error(
                "ForwardGpu::attention_resident: enqueue recusado; "
                "rode com --cpu ou reduza o contexto");
        }
    } else if (attn_gpu) {
        gpu_->attention(q.data(), k_cache.data(), v_cache.data(), attn_out.data(),
                        seq_len, cache_pos + seq_len, nh, nkv, hd, cache_pos);
    } else {
    const float scale = 1.0f / std::sqrt((float)hd);
    for (int t = 0; t < seq_len; ++t) {
        for (int hh = 0; hh < nh; ++hh) {
            int kvh = hh / (nh / nkv);  // GQA mapping
            const float* qh = q.data() + ((size_t)t * nh + hh) * hd;
            // Scores over ctx_len keys.
            //
            // BUG FIX (see perplexity note below): this block used to run the
            // "Madhava principle" — keep only the top-16 keys by raw score and
            // weight them as score/Σscore, with NO softmax.
            //
            // That is not the attention the pretrained weights were trained
            // with, and two of its properties are fatal on real models:
            //
            //   (a) TRUNCATION.  Qwen2.5-0.5B attends over every visible key.
            //       Keeping 16 silently discards context as soon as the
            //       sequence is longer than 16 tokens; the model then sees a
            //       different function than the one whose weights were loaded.
            //
            //   (b) NOT A DISTRIBUTION.  Attention scores are signed.  With
            //       w_i = s_i / Σ s, weights are unbounded, can be negative,
            //       and wsum can pass through 0 — at which point the result is
            //       noise amplified by 1e9.  Softmax is exponentiation for a
            //       reason: it maps ℝ → (0,1) and always sums to 1.
            //
            // Measured consequence on Qwen2.5-0.5B (3 texts, real weights):
            // forward perplexity 2.0e7 vs 37.4 for the reference — and the
            // logit correlation against transformers was ≈ 0 at every
            // position, i.e. the forward did not reproduce the model at all.
            //
            // The stack's own claim is that selective top-k *can* replace this
            // "for correctness first".  It cannot — not until the model is
            // trained with it.  Softmax is restored as the default; the
            // top-k path stays available behind MADHAVA_TOPK_ATTN for the
            // experiment that wants to measure the delta honestly.
            // CAUSAL MASK. Token t may attend to keys 0..(cache_pos + t) only —
            // never to itself-in-the-future. The loop used to run to `ctx_len`
            // (= cache_pos + seq_len, the END of the chunk) for every t, so in
            // a prefill of n > 1 tokens each position saw the positions that
            // come after it. The model is trained autoregressive; leaking the
            // future makes the attention a different function.
            //
            // Measured (Qwen2.5-0.5B, last-position logits vs transformers):
            //   n=1 corr 1.000000 | n=2 corr 0.970 | n=3 corr 0.369 | n=4 0.609
            // — exactly the signature of future leakage, and it vanished once
            // `lim` was introduced. With the mask, correlation is 1.0 at every
            // length and the perplexity matches the reference.
            const int lim = cache_pos + t + 1;
            std::vector<float> sc(lim);
            for (int u = 0; u < lim; ++u) {
                const float* kh = k_cache.data() + ((size_t)u * nkv + kvh) * hd;
                float s = 0;
                for (int j = 0; j < hd; ++j) s += qh[j] * kh[j];
                sc[u] = s * scale;
            }
            float* ot = attn_out.data() + ((size_t)t * nh + hh) * hd;
            for (int j = 0; j < hd; ++j) ot[j] = 0.0f;

            // Max for numerical stability (shared by both paths).
            float m = sc[0];
            for (int u = 1; u < lim; ++u) if (sc[u] > m) m = sc[u];

            // Select the surviving key set. Full softmax by default; the
            // controlled-lost-mass rule when MADHAVA_TOPK_ATTN=1.
            //
            // The rule: sort by score, keep growing the surviving set until the
            // mass it accounts for is within ε of the full mass — i.e. until
            // (1 − Z_kept/Z) < ε. That is an EXACT statement about the mass
            // actually dropped, so the attention error is bounded by 2ε (see
            // EpsilonMass above). No bound-of-the-score is involved, because
            // the true mass is available for free once the scores exist.
            int keep = lim;
            std::vector<std::pair<float,int>> ranked;   // (score, key) desc
            if (MadhavaTopKAttn() && lim > MinKeep()) {
                ranked.resize(lim);
                for (int u = 0; u < lim; ++u) ranked[u] = {sc[u], u};
                std::sort(ranked.begin(), ranked.end(),
                          [](auto&a, auto&b){return a.first > b.first;});
                // Z over the whole window, and the target kept-mass.
                double z_all = 0.0;
                for (int u = 0; u < lim; ++u) z_all += std::exp((double)sc[u] - m);
                const double z_target = (1.0 - (double)EpsilonMass()) * z_all;
                double z_kept = 0.0;
                int k = 0;
                for (; k < lim; ++k) {
                    z_kept += std::exp((double)ranked[k].first - m);
                    if (k + 1 >= MinKeep() && z_kept >= z_target) break;
                }
                keep = std::min(lim, k + 1);
            }

            if (keep == lim) {
                // Standard causal softmax attention (the model's own function).
                float den = 0;
                for (int u = 0; u < lim; ++u) { sc[u] = std::exp(sc[u] - m); den += sc[u]; }
                const float inv = den > 0 ? 1.0f / den : 0.0f;
                for (int u = 0; u < lim; ++u) {
                    const float wgt = sc[u] * inv;
                    if (wgt == 0.0f) continue;
                    const float* vh = v_cache.data() + ((size_t)u * nkv + kvh) * hd;
                    for (int j = 0; j < hd; ++j) ot[j] += wgt * vh[j];
                }
            } else {
                // Selective path: weights are renormalised over the KEPT set, so
                // they still form a distribution that sums to 1.
                double den = 0.0;
                for (int i = 0; i < keep; ++i)
                    den += std::exp((double)ranked[i].first - m);
                const float inv = den > 0 ? (float)(1.0 / den) : 0.0f;
                for (int i = 0; i < keep; ++i) {
                    const float wgt = std::exp(ranked[i].first - m) * inv;
                    const int u = ranked[i].second;
                    const float* vh = v_cache.data() + ((size_t)u * nkv + kvh) * hd;
                    for (int j = 0; j < hd; ++j) ot[j] += wgt * vh[j];
                }
            }
        }
    }
    }  // fim do caminho CPU de atenção

    }  // ScopedTimer(attn)

    // 6. Output projection + residual.
    std::vector<float>& proj = scratch(m_proj_, (std::size_t)seq_len * H);
    { ScopedTimer _po(g_phase, g_phase.p_oproj, g_phase.on && seq_len > 1);
      // A PROJEÇÃO O NÃO TINHA CRONÔMETRO NO DECODE. Era ela (com o resto do
      // `d_layer` não coberto) que fazia o `NAO_MEDIDO` de 14,39 ms da §30.
      ScopedTimer _do(g_phase, g_phase.d_oproj, g_phase.on && seq_len == 1);
    if (gpu_ != nullptr) {
        // Fourth GPU projection of the layer. o_proj has no bias in any of the
        // supported architectures (Qwen2/2.5/3, Llama), so the fused-bias path
        // is not exercised here.
        if (device_weights_)
            gpu_->matmul_device(("L" + std::to_string(layer) + ".o_proj").c_str(),
                                attn_out.data(), seq_len, H, w.q_out,
                                nullptr, proj.data());
        else
        gpu_->matmul(attn_out.data(), seq_len, w.o_w.data(), H, w.q_out,
                     nullptr, proj.data(),
                     ("L" + std::to_string(layer) + ".o_proj").c_str());
    } else {
        for (int t = 0; t < seq_len; ++t) {
            projecao(proj.data() + (size_t)t * H, attn_out.data() + (size_t)t * w.q_out,
                     w.o_w, w.o_q_pack, w.o_scale, w.q_out, H, w.o_q8, w.o_q8_scale, int8_cache(layer, 3));
        }
    }
    }
    { ScopedTimer _t(g_phase, g_phase.resid, g_phase.on && seq_len == 1);
      ScopedTimer _p(g_phase, g_phase.p_norm, g_phase.on && seq_len > 1);
      for (int i = 0; i < seq_len * H; ++i) h[i] += proj[i]; }

    // 7. Post attention norm + MLP (gate*up -> down, SiLU gating).
    std::vector<float>& hn2 = scratch(m_hn2_, (std::size_t)H * seq_len);
    rms_norm(hn2.data(), h.data(), w.post_norm.data(), seq_len, H, cfg_.rms_norm_eps);
    std::vector<float>& mlp_out = scratch(m_mlp_, (std::size_t)seq_len * H);
    std::vector<float>& gate = scratch(m_gate_, (std::size_t)seq_len * w.inter);
    std::vector<float>& up = scratch(m_up_, (std::size_t)seq_len * w.inter);
    // ── `d_mlp` NÃO PODE SER UM ScopedTimer AQUI (MEDIDO 2026-12-09) ──────
    //
    // Ele era, e o escopo fechava ANTES do `down_proj`. O log saía assim:
    //
    //     mlp=0.276 (gate=0.276 ... down=0.155)
    //
    // Dois números IDÊNTICOS, e o `down` fora da conta que dizia incluí-lo.
    // Um campo chamado MLP que mede só gate+up não é arredondamento: é a fase
    // que se quer comparar — o MLP são dois terços dos parâmetros da camada —
    // desaparecendo atrás do próprio nome. Falhou calado do mesmo jeito que o
    // resto desta árvore: o número *parecia* medido.
    //
    // O carimbo fica FORA dos dois escopos e a soma é feita quando o `down`
    // termina, para que `mlp` = gate+up+down de verdade.
    const auto _t_mlp = std::chrono::steady_clock::now();
    { ScopedTimer _pm(g_phase, g_phase.p_mlp, g_phase.on && seq_len > 1);
      // GATE+UP SEPARADOS DO DOWN. O `d_mlp` cobria os três, e gate+up têm o
      // dobro da saída do down (`2*inter` contra `H`): medidos juntos, não se
      // sabe qual dos dois pede kernel.
      ScopedTimer _dg(g_phase, g_phase.d_gate, g_phase.on && seq_len == 1);
    if (gpu_ != nullptr) {
        // gate and up share the same input A and have the same output width.
        //
        // FUSED (2026-10-24): they were two matmul_device calls, which sent A to
        // the device twice per layer and launched two kernels. Since
        // warm_device_weights() now uploads a single [2·inter, H] buffer under
        // the tag "gate_up_proj", this is ONE call: A crosses the bus once, one
        // kernel runs, and the result comes back as [seq, 2·inter] with gate in
        // columns [0, inter) and up in [inter, 2·inter).
        //
        // This is the fusion the Madhava engine already demonstrates in
        // qkt_fused_topk: compute both stages against the same loaded operand
        // in one pass. Gain is ~2% of the forward (one call out of 7 per layer)
        // — real, small, and it belongs behind the big items, not in front.
        if (device_weights_ && gpu_->has_weight(("L" + std::to_string(layer) + ".gate_up_proj").c_str())) {
            std::vector<float>& gu = scratch(m_gu_, (size_t)seq_len * 2 * w.inter);
            gpu_->matmul_device(("L" + std::to_string(layer) + ".gate_up_proj").c_str(),
                                hn2.data(), seq_len, 2 * w.inter, H, nullptr, gu.data());
            for (int t = 0; t < seq_len; ++t) {
                std::memcpy(gate.data() + (size_t)t * w.inter,
                            gu.data() + (size_t)t * 2 * w.inter,
                            (size_t)w.inter * sizeof(float));
                std::memcpy(up.data() + (size_t)t * w.inter,
                            gu.data() + (size_t)t * 2 * w.inter + w.inter,
                            (size_t)w.inter * sizeof(float));
            }
        } else if (device_weights_) {
            gpu_->matmul_device(("L" + std::to_string(layer) + ".gate_proj").c_str(),
                                hn2.data(), seq_len, w.inter, H, nullptr, gate.data());
            gpu_->matmul_device(("L" + std::to_string(layer) + ".up_proj").c_str(),
                                hn2.data(), seq_len, w.inter, H, nullptr, up.data());
        } else {
        gpu_->matmul(hn2.data(), seq_len, w.g_w.data(), w.inter, H, nullptr, gate.data(),
                     ("L" + std::to_string(layer) + ".gate_proj").c_str());
        gpu_->matmul(hn2.data(), seq_len, w.u_w.data(), w.inter, H, nullptr, up.data(),
                     ("L" + std::to_string(layer) + ".up_proj").c_str());
        }
    } else {
        for (int t = 0; t < seq_len; ++t) {
            const float* xt = hn2.data() + (size_t)t * H;
            projecao(gate.data() + (size_t)t * w.inter, xt, w.g_w, w.g_q_pack, w.g_scale, H, w.inter, w.g_q8, w.g_q8_scale, int8_cache(layer, 4));
            projecao(up.data() + (size_t)t * w.inter, xt, w.u_w, w.u_q_pack, w.u_scale, H, w.inter, w.u_q8, w.u_q8_scale, int8_cache(layer, 5));
        }
    }
    }

    { ScopedTimer _t(g_phase, g_phase.mlp_epi, g_phase.on && seq_len == 1);
      // O SiLU tem cronômetro PRÓPRIO no decode: ele é elementwise sobre
      // `inter` elementos, e num Qwen3-4B são 9.216 por token — se ele pesa,
      // é ele que precisa de kernel, não o gate.
      ScopedTimer _ds(g_phase, g_phase.d_silu, g_phase.on && seq_len == 1);
      ScopedTimer _p(g_phase, g_phase.p_mlp, g_phase.on && seq_len > 1);
      for (int i = 0; i < seq_len * w.inter; ++i) {
        float g = gate[i];
        gate[i] = g / (1.0f + std::exp(-g));  // SiLU (CPU, elementwise)
        gate[i] *= up[i];
      } }
    { ScopedTimer _pd(g_phase, g_phase.p_mlp, g_phase.on && seq_len > 1);
      ScopedTimer _dd(g_phase, g_phase.d_down, g_phase.on && seq_len == 1);
    if (gpu_ != nullptr) {
        if (device_weights_)
            gpu_->matmul_device(("L" + std::to_string(layer) + ".down_proj").c_str(),
                                gate.data(), seq_len, H, w.inter, nullptr, mlp_out.data());
        else
        gpu_->matmul(gate.data(), seq_len, w.d_w.data(), H, w.inter, nullptr, mlp_out.data(),
                     ("L" + std::to_string(layer) + ".down_proj").c_str());
    } else {
        for (int t = 0; t < seq_len; ++t) {
            projecao(mlp_out.data() + (size_t)t * H, gate.data() + (size_t)t * w.inter,
                     w.d_w, w.d_q_pack, w.d_scale, w.inter, H, w.d_q8, w.d_q8_scale, int8_cache(layer, 6));
        }
    }
    }
    // Fecha o `d_mlp`: gate+up (escopo de cima) + down (este). Só aqui o
    // número impresso como `mlp=` passa a ser o MLP inteiro.
    if (g_phase.on && seq_len == 1)
        g_phase.d_mlp += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - _t_mlp).count();
    for (int i = 0; i < seq_len * H; ++i) h[i] += mlp_out[i];
}

std::vector<float> ForwardEngine::forward(const std::vector<float>& hidden,
                                          int seq_len, bool all_positions) {
    const int H = cfg_.hidden_size;
    if ((int)hidden.size() != seq_len * H) {
        throw std::runtime_error("ForwardEngine: hidden size mismatch");
    }

    std::vector<float> h = hidden;

    // KV caches: one PER LAYER (each layer attends to its own keys/values).
    const int kv_out = cfg_.head_dim * cfg_.num_key_value_heads;
    const int max_ctx = std::max(seq_len, 1);
    std::vector<std::vector<float>> k_caches(cfg_.num_hidden_layers,
                                             std::vector<float>(max_ctx * kv_out));
    std::vector<std::vector<float>> v_caches(cfg_.num_hidden_layers,
                                             std::vector<float>(max_ctx * kv_out));

    for (int layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
        run_layer(layer, h, seq_len, k_caches[layer], v_caches[layer], 0);
    }

    // Final RMSNorm.
    std::vector<float> hnorm(seq_len * H);
    rms_norm(hnorm.data(), h.data(), final_norm_.data(), seq_len, H, cfg_.rms_norm_eps);

    // Logits for the last position (or all) — dense_matmul over the rows.
    const int V = cfg_.vocab_size;
    std::vector<float> logits((size_t)seq_len * V);
    if (!all_positions) {
        // Only the last position is asked for, but lm_head_logits fills a
        // [n_positions, V] block — pass just that row.
        const float* ht = hnorm.data() + (size_t)(seq_len - 1) * H;
        lm_head_logits(ht, logits.data(), 1, H);
        logits.resize((size_t)V);
        return logits;
    }
    lm_head_logits(hnorm.data(), logits.data(), seq_len, H);
    return logits;
}

// ── forward_hidden: o embedding de frase, sem projetar logits ──────────────
//
// A diferença para `forward` é o que se faz DEPOIS das camadas. O `forward`
// aplica o RMSNorm final e projeta o `lm_head` para produzir logits. Um
// embedding de frase para no RMSNorm: o vetor normalizado que ali existe É o
// embedding, e projetá-lo por uma tabela de 151.936 linhas para jogá-lo fora
// custaria 1,06 GB por sequência de 400 tokens.
//
// O caminho das camadas é o mesmo, e é o que garante que o vetor seja o mesmo
// que o modelo produziria — não uma aproximação.
std::vector<float> ForwardEngine::forward_hidden(const std::vector<int>& ids,
                                                 Pooling pooling) {
    if (ids.empty()) {
        throw std::runtime_error("forward_hidden: sequencia vazia");
    }
    const int H = cfg_.hidden_size;

    // ── O TOKEN DE FIM ENTRA, E É O QUE FAZ O VETOR SER O MESMO ────────
    //
    // MEDIDO 2026-11-27, e custou uma sessão para achar: com o texto cru o
    // cosseno contra o `llama-server --pooling last` era **0,43**; com
    // `<|endoftext|>` (151643) no fim, **1,000000**.
    //
    // A razão é o pooling. O Qwen3-Embedding usa o ÚLTIMO token, e o
    // `llama-server` tokeniza o texto com o template do modelo, que fecha com
    // `<|endoftext|>` — então o último token que ele vê é o EOS. Sem ele, o
    // `forward_hidden` devolve o embedding da última PALAVRA, não da frase.
    //
    // É a diferença entre "o vetor de 'teste'" e "o vetor da frase 'teste'".
    // O §11 já registrava que `--pooling last` é obrigatório (com `mean` o
    // cosseno cai a 0,8160); o que faltava era que o último token precisa SER
    // o de fim.
    static constexpr int kEos = 151643;   // <|endoftext|> do Qwen3
    std::vector<int> entrada = ids;
    if (entrada.empty() || entrada.back() != kEos) entrada.push_back(kEos);
    const int seq = (int)entrada.size();

    // `embed_ids` lê só as linhas que a sequência usa, pela tabela de offsets.
    std::vector<float> h = embed_ids(entrada);
    if ((int)h.size() != seq * H) {
        throw std::runtime_error("forward_hidden: embed_ids devolveu tamanho "
                                 "inesperado");
    }

    // O MESMO laço de camadas do `forward`, com KV próprio desta chamada. Um
    // embedding não compartilha cache: cada sequência é independente, e herdar
    // o KV de outra pergunta produziria atenção sobre tokens que não estão ali.
    //
    // ── O KV É PROPRIO DESTA CHAMADA; O BUFFER NÃO PRECISA SER (2026-12-02) ──
    //
    // MEDIDO com este modelo (28 camadas, nkv=8, hd=128 -> kv_out=1024):
    //
    //     seq=132  ->  28 × 2 × 132 × 1024 × 4 = 30,3 MB por texto
    //     documento de 512 chunks              = 15,5 GB alocados e ZERADOS
    //
    // `std::vector<float>(n)` zera; a atenção sobrescreve cada posição logo
    // depois. São 15,5 GB de escrita que ninguém lê, mais 15,5 GB de
    // alocação/liberação no alocador.
    //
    // O buffer agora vive enquanto o encoder viver e cresce até o maior `seq`
    // já visto. O CONTEÚDO continua descartado a cada chamada — a atenção só
    // lê até `lim`, e `lim` nunca passa de `seq` desta chamada. Nenhuma linha
    // de matemática muda.
    const int kv_out = cfg_.head_dim * cfg_.num_key_value_heads;
    const std::size_t precisa = (std::size_t)seq * (std::size_t)kv_out;
    if (hidden_seq_cap_ < seq ||
        (int)hidden_k_.size() != cfg_.num_hidden_layers) {
        // Cresce para o MAIOR já visto, não para o atual: um documento tem
        // chunks de tamanhos diferentes, e realocar a cada um deles seria
        // trocar 15,5 GB de uma vez por 15,5 GB fatiados.
        const int alvo = std::max(seq, hidden_seq_cap_);
        hidden_k_.assign((std::size_t)cfg_.num_hidden_layers, {});
        hidden_v_.assign((std::size_t)cfg_.num_hidden_layers, {});
        for (int layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
            hidden_k_[(std::size_t)layer].resize((std::size_t)alvo * kv_out);
            hidden_v_[(std::size_t)layer].resize((std::size_t)alvo * kv_out);
        }
        hidden_seq_cap_ = alvo;
    }
    for (int layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
        // `run_layer` escreve as `seq` primeiras posições e a atenção só lê
        // até `lim = t + 1 <= seq`. O resto do buffer é lixo da chamada
        // anterior e nunca é alcançado.
        run_layer(layer, h, seq, hidden_k_[(std::size_t)layer],
                  hidden_v_[(std::size_t)layer], 0);
    }
    (void)precisa;

    // O RMSNorm final — e aqui a diferença: `forward` continua para o lm_head.
    std::vector<float> hnorm((size_t)seq * H);
    rms_norm(hnorm.data(), h.data(), final_norm_.data(), seq, H,
             cfg_.rms_norm_eps);

    std::vector<float> saida((size_t)H, 0.0f);
    if (pooling == Pooling::Last) {
        // Última posição. O `embed_vetores.py` não faz padding — ele encoda
        // cada trecho sozinho —, então "último token" é a última posição.
        const float* ht = hnorm.data() + (size_t)(seq - 1) * H;
        for (int i = 0; i < H; ++i) saida[i] = ht[i];
    } else {
        for (int p = 0; p < seq; ++p) {
            const float* hp = hnorm.data() + (size_t)p * H;
            for (int i = 0; i < H; ++i) saida[i] += hp[i];
        }
        const float inv = 1.0f / (float)seq;
        for (int i = 0; i < H; ++i) saida[i] *= inv;
    }

    // L2: o contrato do `embed_vetores.py` e do `Store`. O bound de
    // Cauchy-Schwarz que o Madhava usa assume norma 1 — um vetor não
    // normalizado não quebra a busca, quebra a PROVA.
    double norma = 0.0;
    for (int i = 0; i < H; ++i) norma += (double)saida[i] * saida[i];
    norma = std::sqrt(norma);
    if (norma > 0.0) {
        const float inv = (float)(1.0 / norma);
        for (int i = 0; i < H; ++i) saida[i] *= inv;
    }
    return saida;
}


// ── lm_head, streamed ──────────────────────────────────────────────────────
//
// The embedding table is the single largest tensor in the checkpoint (152064
// x 3584 = 2.18 GB f32 for the 7B) and the forward needs it in two places:
// one row per decoded token, and the full logits projection once per forward.
// Materialising it costs 2.2 GB of anonymous RAM for the whole process life.
//
// Both uses go through the offset table instead: a row read touches one row of
// bytes, and the logits projection converts BLOCK rows at a time. Peak RSS for
// the table drops from 2.18 GB to one block (512 rows, 7.3 MB).
static const char* kLmHeadName = "lm_head.weight";

// ── O NOME DA TABELA DE EMBEDDING NÃO É FIXO ──────────────────────────
//
// MEDIDO 2026-11-27: `embed_ids` estourava com
// `tensor not found: model.embed_tokens.weight` num checkpoint do
// `sentence_transformers`, que grava `embed_tokens.weight` sem prefixo.
//
// `resolver_nome` foi escrito para o construtor e o resolvedor não chegava
// aqui — a constante é global e o `get` a usava direto. É a §32 na forma
// exata: a regra aplicada num lugar e não no outro que também lê o nome.
static std::string nome_da_tabela(const Pesos& st) {
    if (st.has("model.embed_tokens.weight")) return "model.embed_tokens.weight";
    if (st.has("embed_tokens.weight")) return "embed_tokens.weight";
    return "model.embed_tokens.weight";   // o erro que se quer ler
}

FormaTensor ForwardEngine::lm_head_tensor() const {
    return st_->has(kLmHeadName) ? st_->pesos_de(kLmHeadName)
                                 : st_->pesos_de(nome_da_tabela(*st_));
}

void ForwardEngine::lm_head_row(int token_id, float* out) const {
    const FormaTensor t = lm_head_tensor();
    const int H = cfg_.hidden_size;
    std::vector<float> row = st_->read_rows_interface(t, token_id, 1);
    std::memcpy(out, row.data(), (size_t)H * sizeof(float));
}

void ForwardEngine::lm_head_logits(const float* hnorm, float* logits,
                                   int n_positions, int stride) const {
    const FormaTensor t = lm_head_tensor();
    const int H = cfg_.hidden_size;
    const int V = (int)t.shape[0];

    // ── CAMINHO GPU: a projeção final é 63% do token de decode ──────────
    //
    // Medido com a instrumentação de fase no Qwen2.5-0.5B, ctx=512:
    //
    //     lm_head        40,5 ms   (63% do token)  <- CPU, 6,8 GFLOP/s
    //     atenção        18,2 ms
    //     resto           5,7 ms
    //
    // Esta função nunca teve caminho de device: as outras cinco projeções de
    // cada camada vão para a GPU, e a sexta — a que produz os logits — ficava
    // na CPU, atravessando a tabela de 151.936 × 896 (519 MB em f32) a cada
    // token. A 6,8 GFLOP/s de um pico de ~1.344, era 0,5% de eficiência: não
    // faltavam FLOPs, faltava banda.
    //
    // Medido com ForwardGpu::matmul_device na forma real (A[1,896] ×
    // W[151936,896]): **7,69 ms no device contra 40,5 ms na CPU** — 2,04× no
    // token inteiro (64,4 → 31,6 ms). Não é 0,5 ms: com sequência 1, cada uma
    // das 151.936 linhas de saída é um produto escalar de 896, o que não satura
    // a placa. Ainda assim, 5,3× mais rápido que a CPU.
    //
    // Só entra quando a tabela CABE no device. O upload é feito na primeira
    // chamada e o buffer fica residente sob o tag "lm_head" (o mesmo mecanismo
    // que mantém as projeções das camadas). Se a alocação falhar, cai para o
    // caminho bloqueado por blocos abaixo — que é o correto e continua testado.
    //
    // A condição NÃO consulta device_memory_free(): o driver reporta a memória
    // livre ANTES de as camadas subirem, e em alguns drivers reporta 0 — uma
    // recusa silenciosa que deixava o lm_head na CPU para sempre, sem sintoma.
    // A decisão correta é TENTAR e tratar a falha de alocação no catch, que é a
    // única informação confiável sobre o que coube.
    if (gpu_ != nullptr && !lm_head_on_cpu_) {
        try {
            // Primeira chamada: carrega a tabela em host (519 MB no 0,5B), o
            // `matmul` sobe para o device e o `weight_buffer` a mantém
            // residente sob o tag "lm_head". A partir da segunda chamada
            // `matmul_device` usa a cópia do device e o ponteiro de host não
            // é lido — mas a tabela continua alocada no host para que o tag
            // permaneça válido. É o mesmo contrato das projeções das camadas.
            // `matmul_device` é o caminho certo a partir da segunda chamada:
            // ele usa o buffer do device e NÃO olha o ponteiro de host. Usar
            // `matmul` aqui foi um erro medido — ele revalida o peso e reenvia
            // A e C a cada token, e o custo foi 208 ms contra 7,7 ms do
            // caminho device (medido com WINNEX_PHASE_TIMERS).
            if (gpu_->has_weight("lm_head")) {
                gpu_->matmul_device("lm_head", hnorm, n_positions, V, H, nullptr, logits);
                return;
            }
            // Primeira chamada: a tabela precisa existir em HOST para subir ao
            // device. 155 ms no 0,5B (519 MB), pagos uma vez.
            if (lm_head_host_.empty()) {
                lm_head_host_ = st_->to_float_interface(t);
            }
            gpu_->matmul(hnorm, n_positions, lm_head_host_.data(), V, H,
                         nullptr, logits, "lm_head");
            // ── Libera a cópia de host assim que ela sobe ─────────────────
            //
            // O comentário anterior dizia que a tabela "continua alocada no
            // host para que o tag permaneça válido". Isso é falso: o tag vive
            // em `tagged`/`wcache` do ForwardGpu, indexado pelo NOME, e
            // `weight_buffer()` casa por tag antes de qualquer fingerprint.
            // O ponteiro de host não é lido de novo:
            //
            //   - se o upload deu certo, `has_weight("lm_head")` é true e a
            //     próxima chamada pega o ramo `matmul_device`, que não olha W;
            //   - se falhar, o `catch` abaixo marca `lm_head_on_cpu_` e o
            //     caminho de CPU lê por blocos direto do checkpoint com
            //     `st_->read_rows` — nunca de `lm_head_host_`.
            //
            // Custo medido no Qwen2.5-0.5B: 519 MB de heap anônimo retidos
            // pelo tempo de vida do processo, para uma tabela que só é lida na
            // primeira chamada. No 7B são 2,18 GB.
            //
            // Um `clear()` sozinho não basta: o vetor é grande o suficiente
            // para vir de mmap, e devolver o mapeamento é o que o
            // `shrink_to_fit()` faz.
            if (gpu_->has_weight("lm_head")) {
                lm_head_host_.clear();
                lm_head_host_.shrink_to_fit();
            }
            return;
        } catch (const std::exception& e) {
            // Uma falha aqui não pode derrubar o token: o caminho da CPU logo
            // abaixo produz o mesmo resultado.
            //
            // ── MAS "NÃO TENTAR DE NOVO" NÃO PODE SER PARA SEMPRE ─────────
            //
            // MEDIDO 2026-11-30: esta marcação é DEFINITIVA (`lm_head_on_cpu_
            // = true` não tem volta), e a condição que a dispara — uma
            // alocação de 0,78 GB que falhou — é transitória por natureza.
            //
            // O caso real: o KV foi dimensionado com 7/8 de 6,01 GB livres e
            // sobrou 0,75 GB; o `lm_head` precisa de 0,78. Faltavam 30 MB.
            // O `clCreateBuffer` devolveu -4 UMA vez, no primeiro token, e a
            // tabela de 151.936 x 2560 passou o resto da vida do processo na
            // CPU: 605 ms por token medidos, contra 2,5 ms no device.
            //
            // A tentação era não logar (o custo do log por token seria pior).
            // Mas um fallback de 240x que não aparece em lugar nenhum é
            // exatamente o tipo de defeito que sobrevive por semanas: o motor
            // funciona, só devagar, e o número de tok/s não diz POR QUÊ.
            //
            // Agora: a falha é SEMPRE reportada, com o motivo, e a próxima
            // chamada volta a tentar — mas a tentativa é limitada a uma por
            // `lm_head_tentativas_` restante, para que uma falha permanente
            // não custe um upload falho a cada token.
            ++lm_head_falhas_;
            std::fprintf(stderr,
                "[lm_head] GPU FALHOU (%s) — token segue na CPU, %.1fx mais "
                "lento. Tentativas restantes: %d\n",
                e.what(),
                // 605 ms de CPU contra 2,5 ms de device, medidos nesta placa
                // com o Qwen3-4B. É ordem de grandeza, não precisão.
                240.0,
                (int)lm_head_tentativas_);
            if (lm_head_tentativas_ > 0) {
                --lm_head_tentativas_;
                if (lm_head_tentativas_ == 0) {
                    // A última tentativa vai ser feita agora; se ela falhar,
                    // a CPU passa a ser definitiva e isso é dito UMA vez.
                    std::fprintf(stderr,
                        "[lm_head] ultima tentativa de GPU. Se falhar, a CPU "
                        "fica definitiva ate' o processo reiniciar.\n");
                }
                // NÃO marca: a próxima chamada tenta de novo.
                return;   // esta chamada ainda precisa produzir logits
            }
            lm_head_on_cpu_ = true;
            std::fprintf(stderr,
                "[lm_head] CPU DEFINITIVA apos %d falhas. Reiniciar o motor "
                "reabre a tentativa de GPU.\n", (int)lm_head_falhas_);
            lm_head_host_.clear();
            lm_head_host_.shrink_to_fit();
        }
    }
    // Block size is a throughput/memory trade, and it depends on how many
    // positions are being projected — which is why a single constant was wrong
    // in both directions:
    //
    //   n_positions == 1 (decode, the hot path): the block is walked once per
    //   token. Too big and the table streams through the cache every token:
    //   measured on Qwen2.5-0.5B, lm_head went from 47 ms to 160.9 ms/token
    //   when the block was raised to ~14k rows. Small blocks win here because
    //   the working set stays hot and the per-block OpenMP launch is amortised
    //   over the next token's identical block.
    //
    //   n_positions > 1 (prefill, and the CPU quality harness): every block is
    //   reused n_positions times, so the launch overhead dominates and big
    //   blocks win — measured whole-table on CPU: BLOCK=512 took 7.91 s against
    //   0.93 s at BLOCK=4096 for the same logits.
    //
    // So: small and cache-friendly for decode, large and launch-efficient for
    // multi-position calls. Overridable for measurement.
    int BLOCK;
    if (const char* env = std::getenv("WINNEX_LMHEAD_BLOCK")) {
        BLOCK = std::max(64, std::atoi(env));
    } else if (n_positions <= 1) {
        BLOCK = 512;
    } else {
        BLOCK = (int)std::min<size_t>(16384, std::max<size_t>(
            2048, (48u * 1024u * 1024u) / ((size_t)H * sizeof(float))));
    }
    // ── O INT8 DIRETO: SEM DESQUANTIZAR 580 MB POR TOKEN (2026-12-11) ─────
    //
    // Depois que o cache tirou a transposição do caminho, o `[decode]` passou
    // a apontar o `lm_head` como 96% do token: 1.448 ms. O laço abaixo é a
    // razão. Ele pede `read_rows_interface` em blocos, e para INT8 essa
    // função CONVERTE cada bloco para f32 — 151.669 × 2.560 valores, 580 MB
    // de saída, alocados e preenchidos a cada token, para produzir 151.669
    // logits que ninguém mais lê.
    //
    // O payload já está no arquivo, emprestado, sem cópia. A conta que o
    // `dense_matmul_int8_ptr` faz é a mesma, com o passo `V` porque o payload
    // é `[k][o]` (entrada por saída) e não `[out][in]`. O ganho é de memória,
    // e ele é o mesmo do resto do motor: 1 byte por peso em vez de 4, e zero
    // alocação por token.
    if (const auto emp = st_->int8_emprestado(t.nome)) {
        // `-V` = o payload é `[k][V]`, e a linha de saída é uma coluna dele.
        // Passar `+V` aqui lê fora do mapa e o processo trava sem erro —
        // medido, e é o motivo de o sinal existir.
        //
        // ── A PORTA DO A/B (2026-12-11) ──────────────────────────────────
        //
        // `WINNEX_LMHEAD_F32=1` força o caminho de antes: desquantizar bloco
        // a bloco e multiplicar em f32. Existe pelo mesmo motivo que
        // `WINNEX_NO_INT8_CACHE` e `WINNEX_WEIGHT_QUANT=0`: sem uma porta,
        // medir a correção exigiria dois binários, e a comparação passaria a
        // ser entre builds em vez de entre caminhos. Um A/B que muda o
        // binário muda também tudo o que não se queria mudar.
        const char* forcar_f32 = std::getenv("WINNEX_LMHEAD_F32");
        if (forcar_f32 == nullptr || forcar_f32[0] != '1') {
            if (n_positions == 1) {
                winnex_nano::dense_matmul_int8_ptr(logits, hnorm, emp.q,
                                                   emp.escalas, H, V, -(long)V);
                return;
            }
            // Multi-posição: o mesmo kernel por posição. Não há bloco, porque
            // não há cópia — o benefício do bloco era caber no cache, e o
            // payload quente já cabe.
            for (int p = 0; p < n_positions; ++p) {
                winnex_nano::dense_matmul_int8_ptr(logits + (size_t)p * V,
                                                   hnorm + (size_t)p * stride,
                                                   emp.q, emp.escalas, H, V, -(long)V);
            }
            return;
        }
    }
    for (int v0 = 0; v0 < V; v0 += BLOCK) {
        const int n = std::min(BLOCK, V - v0);
        std::vector<float> block = st_->read_rows_interface(t, v0, n);   // no second copy
        // dense_matmul (AVX2/FMA + OpenMP over rows), not a hand-written loop:
        // the scalar version measured 30.5 s against 9.1 s for the whole
        // forward, because the logits projection is 152064x3584 and a scalar
        // inner loop spends the entire budget waiting on memory.
        for (int p = 0; p < n_positions; ++p) {
            dense_matmul(logits + (size_t)p * V + v0,
                         hnorm + (size_t)p * stride,
                         block.data(), H, n);
        }
    }
}

// ── Device timing (forwarded to the OpenCL backend) ────────────────────────
void ForwardEngine::profiling_enable(bool on) { if (gpu_) gpu_->profiling_enable(on); }

// ── `--medir-fases` CHEGA AQUI, DEPOIS DE `main` JÁ TER COMEÇADO ──────────
//
// `g_phase` é construído na inicialização estática deste arquivo, quando
// `getenv` ainda devolve o ambiente do `execve` — ou seja, ANTES do parser de
// CLI do `sg-core` rodar. Um `setenv("WINNEX_PHASE_TIMERS")` no `main` não
// reabre o `getenv` que já aconteceu.
//
// MEDIDO 2026-12-11: `medir_fases` aparecia quatro vezes em `serve.cpp` — três
// leituras (arquivo, ambiente, as duas flags) e ZERO usos do valor. A flag
// existia, era aceita, e o relatório `[decode]` nunca saía porque o portão
// `g_phase.n == 0` era sempre verdadeiro. É o defeito que o run do Kaggle
// expôs: o notebook pedia a quebra por fase e recebia silêncio.
void ForwardEngine::fases_ligar(bool on) { g_phase.on = on; }
bool ForwardEngine::fases_ligadas() { return g_phase.on; }

size_t ForwardEngine::gpu_reserva_lm_head_bytes() const {
    return gpu_ ? gpu_->reserva_lm_head_bytes() : 0;
}

bool ForwardEngine::gpu_weights_bf16() const {
    return gpu_ != nullptr && gpu_->weights_are_bf16();
}

int ForwardEngine::gpu_kv_capacity() const {
    return gpu_ ? gpu_->kv_capacity() : 0;
}

bool ForwardEngine::gpu_prepare_kv(int posicoes) {
    if (gpu_ == nullptr || posicoes <= 0) return false;
    return gpu_->prepare_kv(posicoes, cfg_.num_key_value_heads, cfg_.head_dim,
                            cfg_.num_hidden_layers);
}

size_t ForwardEngine::gpu_device_bytes_in_use() const {
    return gpu_ ? gpu_->device_bytes_in_use() : 0;
}
size_t ForwardEngine::gpu_device_total_bytes() const {
    return gpu_ ? gpu_->device_memory_total() : 0;
}
size_t ForwardEngine::gpu_device_free_bytes() const {
    return gpu_ ? gpu_->device_memory_free() : 0;
}

void ForwardEngine::relatar_fallback() const {
    // ── O LOG QUE FALTAVA ─────────────────────────────────────────────────
    //
    // MEDIDO 2026-11-30: o motor rodou o dia inteiro com o `lm_head` na CPU e
    // o único vestígio era uma linha atrás de `WINNEX_LMHEAD_DEBUG`, que não
    // estava ligada na unit. Fora isso, o sintoma era "o decode está lento" —
    // que tem meia dúzia de causas possíveis.
    //
    // Este relatório é chamado UMA vez por turno (o chamador decide), e o que
    // ele imprime responde à pergunta que o log do turno não respondia:
    // **o motor está inteiro no dispositivo, ou uma parte caiu?**
    const char* modo = gpu_enabled()
        ? (device_weights_ ? "device" : "gpu-sem-pesos-residentes")
        : "cpu";
    // ── SEM PLACA NÃO EXISTE "lm_head NA GPU" (2026-12-02) ───────────────
    //
    // MEDIDO rodando o 14B com `--cpu`: o relatório imprimia
    //
    //     [motor] modo=cpu lm_head=GPU falhas_lm_head=0 reserva_lm_head=0.00GB
    //
    // Isto é contraditório na própria linha, e a causa é que o estado é
    // NEGATIVO: `lm_head_on_cpu_` começa falso e só vira verdadeiro quando uma
    // alocação FALHA. Sem `gpu_`, nada falha — nada é tentado —, então o flag
    // fica falso e o relatório anuncia GPU num processo que não tem placa.
    //
    // Quem lê o log para decidir se o motor está inteiro recebia a resposta
    // errada exatamente no caso em que a resposta é mais óbvia.
    const bool lm_head_sem_gpu = (gpu_ == nullptr) || lm_head_on_cpu_;
    std::fprintf(stderr,
        "[motor] modo=%s lm_head=%s falhas_lm_head=%d reserva_lm_head=%.2fGB\n",
        modo,
        gpu_ == nullptr ? "SEM GPU" : (lm_head_on_cpu_ ? "CPU (LENTO)" : "GPU"),
        (int)lm_head_falhas_,
        gpu_ ? gpu_->reserva_lm_head_bytes() / 1e9 : 0.0);
    if (lm_head_sem_gpu && gpu_ != nullptr) {
        std::fprintf(stderr,
            "[motor] AVISO: o lm_head esta na CPU. E' 77%% do custo do token "
            "de decode e o motor vai rodar ~240x mais lento nessa fase. "
            "Causa registrada no log de falha acima.\n");
    }
}
double ForwardEngine::profiling_kernel_ms() const {
    return gpu_ ? gpu_->profiling_kernel_ms() : 0.0; }
double ForwardEngine::profiling_wall_ms() const {
    return gpu_ ? gpu_->profiling_wall_ms() : 0.0; }
double ForwardEngine::profiling_attn_ms() const {
    return gpu_ ? gpu_->profiling_attn_ms() : 0.0; }
int ForwardEngine::profiling_attn_calls() const {
    return gpu_ ? gpu_->profiling_attn_calls() : 0; }
int ForwardEngine::profiling_kernels() const {
    return gpu_ ? gpu_->profiling_kernels() : 0; }
std::vector<std::pair<std::string, std::pair<int, double>>>
ForwardEngine::profiling_by_tag() const {
    return gpu_ ? gpu_->profiling_by_tag() : decltype(gpu_->profiling_by_tag())(); }

ForwardEngine::~ForwardEngine() {
    delete gpu_;      // releases the OpenCL context, program and kernel
    gpu_ = nullptr;
}

// ── GPU projections ────────────────────────────────────────────────────────
// Enables OpenCL for the four attention projections of every layer. Throws
// when the device cannot be brought up — there is no CPU fallback, by design
// (see the header comment in forward_gpu.cpp).
// ── CPU residency: decided once, at construction ───────────────────────────
//
// Holding every layer resident is what makes the CPU path usable. Without it,
// run_layer() calls load_layer() per layer, which re-reads the checkpoint (7
// matrices per layer) — per layer, per token. The cost is not marginal:
// measured 0.27 tok/s on the 0.5B, 1,250x slower than the GPU path.
//
// This lived inside enable_gpu() until 0.1.35, behind `if (gpu_ == nullptr)`.
// The condition was correct; the placement was not. A caller that never calls
// enable_gpu() — the whole point of the CPU path — never reached it.
//
// Fails soft: if the bytes do not fit the budget, leave resident_ empty and
// report "stream". Streaming is slower but correct, and the caller can see it
// in weight_mode().
void ForwardEngine::decide_cpu_residency() {
    const double bytes_resident = estimate_resident_bytes();
    const double budget = available_ram_bytes() * 0.60;
    if (bytes_resident > budget || cfg_.num_hidden_layers <= 0) {
        // ── A MEDIÇÃO QUE ABRIU ESTE CAMINHO ───────────────────────────────
        //
        // 2026-11-20, neste servidor: 11,0 s para gerar UM token com 11
        // tokens de prompt. O mesmo token é 8,8 GFLOP; a 16 GFLOP/s (medido
        // com `dense_matmul` na forma real do lm_head) isso é 0,55 s. E 435,6 s
        // para prefill de 1.659 tokens, que é trabalho de prefill de ~11 s.
        //
        // O culpado é o próprio `stream`: ele NÃO streama — ele reconverte. A
        // cada forward, `load_layer()` chama `st_->to_float()` nas 7 matrizes
        // de cada camada, e `to_float()` converte bf16 → f32 num vector novo
        // (16,09 GB com o lm_head), escrevendo ~32 GB por token gerado para
        // 14,53 GB de pesos. O checkpoint já está em bf16; o f32 é CONVERSÃO,
        // não o formato do arquivo.
        //
        // A CORREÇÃO: PAGAR A MATERIALIZAÇÃO UMA VEZ, NÃO POR TOKEN.
        //
        // MEDIDO 2026-11-20: vetorizar a conversão (AVX2, 8 por instrução) não
        // mudou nada — 11,0 s antes e depois. A instrução não era o custo; o
        // custo é `vector<float>` novo 36 vezes por token: faltar de página e
        // zerar 16,09 GB a cada forward, e jogar fora uma camada depois.
        //
        // `cast_layers_` é o MESMO estado que `resident_` guarda, materializado
        // uma vez no construtor. RAM: 16,09 GB — igual ao resident, porque são
        // as mesmas matrizes. O que muda é que elas param de ser descartadas.
        //
        // ── DESLIGADO POR PADRÃO (2026-11-20) ─────────────────────────────
        //
        // MEDIDO: com a GPU disponível, o motor sobe em modo `device` a
        // 7,07 tok/s e NÃO usa este caminho — os pesos vão para a placa e o
        // host guarda só normas e vieses. Pagar 13,54 GB de RAM para um modo
        // que só existe quando a GPU NÃO está lá é caro pelo motivo errado: a
        // máquina fica sem RAM para o resto (medido: swap inteira consumida,
        // 8.183 de 8.191 MB).
        //
        // Fica ligável por `WINNEX_CPU_CAST=1`, para o caso de rodar em CPU
        // sem placa nenhuma, onde os 11 s/token do caminho antigo voltam.
        //
        // O QUE DEVERIA SUBSTITUIR ISTO, e ainda não foi feito: manter os
        // pesos em bf16 na RAM (metade: 8,04 GB em vez de 16,09) e converter
        // por camada dentro do `dense_matmul`. O checkpoint JÁ é bf16 — o f32
        // é conversão que o motor faz e joga fora a cada forward.
        resident_.clear();
        layers_resident_ = false;
        const char* cast_env = std::getenv("WINNEX_CPU_CAST");
        if (cast_env != nullptr && std::string(cast_env) == "1") {
            materialise_cast();
        }
        weight_mode_ = cast_ready_ ? "stream+cast" : "stream";
        return;
    }
    if (!layers_resident_) {
        resident_.resize((size_t)cfg_.num_hidden_layers);
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            resident_[(size_t)l] = std::make_unique<LayerWeights>();
            load_layer(l, *resident_[(size_t)l]);
        }
        layers_resident_ = true;
    }
    weight_mode_ = "resident";
}

// Converts the whole model to f32 ONCE, into `cast_layers_`.
//
// WHY NOT `read_rows()` OR `to_float()` PER FORWARD
// -------------------------------------------------
// Both allocate a fresh `std::vector<float>` and fill it. For this checkpoint
// that is 16,09 GB per forward — page faults plus zeroing plus the copy — and
// the result lives for one layer and is freed. Measured: 11,0 s per generated
// token against 0,55 s of actual arithmetic, and 435,6 s for a 1.659-token
// prompt. Vectorising the bf16→f32 shift changed neither number, which is what
// says the cost is the allocation, not the conversion.
//
// WHY THE MEMORY IS ACCEPTABLE HERE AND NOT UNDER `resident_`
// -----------------------------------------------------------
// It is the same 16,09 GB. `decide_cpu_residency()` rejects `resident_` when
// the estimate exceeds 60% of MemAvailable, and on this machine (13 GB
// available at start) that is always. The difference is WHEN: `resident_` is
// allocated lazily inside a running forward, competing with the activations and
// the KV cache; this one is the constructor, before the first request, when the
// memory situation is the one the operator saw at boot. If it does not fit,
// `cast_ready_` stays false — the old per-forward scratch remains the answer,
// and `weight_mode()` reports `stream` instead of `stream+cast`.
void ForwardEngine::materialise_cast() {
    if (cast_ready_ || cfg_.num_hidden_layers <= 0) return;
    if (std::getenv("WINNEX_NO_CAST") != nullptr) return;

    // Only the matrices `load_layer()` would read: norms and biases are small
    // and stay in the scratch (O(H) per layer, a few MB for the whole model).
    const double bytes = estimate_resident_bytes();
    const double available = available_ram_bytes();
    // ── WHY THIS BUDGET IS PERMISSIVE, AND WHY THAT IS NOT RECKLESS ──────
    //
    // MEASURED 2026-11-20, primeira execução: 13,54 GB contra os 15,13 GB de
    // MemAvailable, e o guarda em 0,85 recusou — voltando ao caminho lento que
    // este código existe para curar. Os 0,85 eram um chute: o processo tem,
    // neste instante, o checkpoint mapeado (mapeado NÃO é residente) e mais
    // nada. O que precisa sobrar é a ativação e o KV cache — 1,1 GB no pior
    // caso desta configuração (18 GB de KV teórico em 262.144 posições, mas o
    // valor real é 295 KB por posição do contexto EM USO).
    //
    // Então o critério deixa de ser "não passar de 85% de MemAvailable" e
    // passa a ser "não deixar o processo sem folga": o f32 entra se MemAvailable
    // menos o modelo ainda deixar 1,5 GB. O sistema operacional sabe apartar
    // memória mapeada limpa melhor que esta conta — e o modelo mapeado é
    // exatamente isso, páginas limpas do arquivo, descartáveis sob pressão.
    constexpr double kFolgaMinima = 1.5 * 1073741824.0;
    if (available > 0 && bytes + kFolgaMinima > available) {
        std::fprintf(stderr,
                     "[cast] modelo f32 nao cabe: precisa %.2f GB, ha %.2f GB. "
                     "Seguindo com reconversao por forward (lento).\n",
                     bytes / 1073741824.0, available / 1073741824.0);
        return;
    }

    std::vector<std::unique_ptr<LayerWeights>> novo((size_t)cfg_.num_hidden_layers);
    try {
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            novo[(size_t)l] = std::make_unique<LayerWeights>();
            load_layer(l, *novo[(size_t)l]);
        }
    } catch (const std::exception& e) {
        // Half a model is not a model: releasing is the only honest state.
        novo.clear();
        std::fprintf(stderr, "[cast] sem RAM para o f32 residente (%s); "
                             "seguindo com reconversao por forward.\n", e.what());
        return;
    }
    cast_layers_ = std::move(novo);
    cast_ready_ = true;
    std::fprintf(stderr, "[cast] %.2f GB de pesos f32 materializados uma vez; "
                         "o forward nao reconverte mais.\n",
                 bytes / 1073741824.0);
}

void ForwardEngine::enable_gpu(const std::string& opencl_lib) {
    if (gpu_ != nullptr) return;
    gpu_ = new ForwardGpu(opencl_lib);

    //
    // RESIDENT vs STREAM — decided by whether the weights FIT.
    //
    // Residency exists for one reason: run_layer() builds a fresh LayerWeights
    // per call, which gives every weight tensor a new host address and defeats
    // the device-side weight cache. Measured on Qwen2.5-0.5B, uploading all 168
    // weight matrices per forward made the GPU path 0.80x the CPU — SLOWER.
    // Holding them resident gave 2.47x.
    //
    // But residency costs RAM equal to the whole model in float32. For
    // Qwen2.5-7B that is 14.9 GB, on top of the 14.2 GB the Safetensors copy
    // already holds — 29.1 GB against 16 GB on Kaggle. Measured: "Kernel died".
    //
    // So: estimate the cost and only go resident when it fits. Otherwise fall
    // back to STREAMING, which is what the CPU path already does via
    // w_scratch: load one layer, use it, free it. Streaming is slower (the
    // device weight cache misses once per layer per forward) but it RUNS.
    //
    // The threshold uses 60% of available RAM, leaving room for the activations
    // and the OpenCL driver's own allocations.
    // ── DEVICE MODE (2026-10-23) ──────────────────────────────────────────
    //
    // The measurement that forced this: on Qwen2.5-7B the GPU path in stream
    // mode ran at 90.8 s against the CPU's 67.0 s. Re-uploading 14.2 GB of
    // weights per forward costs ~1 s more than the CPU spends computing the
    // whole thing — so "GPU + stream" was strictly a loss.
    //
    // But the upload was only happening because the device cache is keyed by
    // host pointer and streaming reuses one scratch buffer. Key the cache by
    // TENSOR NAME instead (ForwardEngine passes `L3.gate_proj` etc.) and the
    // device keeps every matrix it has ever seen, for free, across forwards.
    //
    // Once the weights live on the device they are never read from the host
    // again. So in device mode run_layer loads nothing per layer: no 14.2 GB
    // memcpy per forward, no f32 host copy of any projection, and host RAM
    // drops to norms + biases + activations (~200 MB for the 7B). The weights
    // are bf16 on the device (13.1 GB) because the f32 form (26.1 GB) does not
    // fit the 16 GB card — see ForwardGpu::should_use_bf16.
    const double bytes_resident = estimate_resident_bytes();
    const double ram_avail = available_ram_bytes();
    const double budget = ram_avail * 0.60;

    // Residency was decided at construction (decide_cpu_residency). If the GPU
    // is up, the weights go to the device instead and resident_ is not used;
    // if it is not up, residency is already in place. Nothing to decide here.
    (void)bytes_resident;
    (void)budget;
    // Warm the device copy once. Done here rather than lazily inside the first
    // forward so the upload cost does not land inside a timed region, and so a
    // device that cannot hold the weights fails at enable_gpu() rather than
    // halfway through a benchmark.
    if (gpu_ != nullptr) {
        // ── O MODO É LIDO ANTES DO WARMUP, NÃO DEPOIS ──────────────────────
        //
        // MEDIDO 2026-11-20: `WINNEX_WEIGHT_MODE=stream` era ignorado. O bloco
        // que o lia estava no `else` de `warmed` — isto é, só depois de o
        // warmup já ter subido o modelo INTEIRO (13,54 GB). Com o modelo
        // cabendo, `warmed` dava verdadeiro, o modo virava `device` e a
        // variável nunca era consultada. Quem pedia stream recebia device.
        //
        // Aqui a decisão vem primeiro: pedir `stream` significa não fazer o
        // warmup inteiro, porque o ponto do modo é justamente NÃO manter o
        // modelo todo na placa.
        const char* want_mode = std::getenv("WINNEX_WEIGHT_MODE");
        const bool wants_stream = want_mode != nullptr &&
                                  std::string(want_mode) == "stream";

        // Declare the total BEFORE the first upload so bf16-vs-f32 is decided
        // once for the whole model, not per matrix.
        gpu_->declare_weight_bytes((size_t)estimate_resident_bytes());
        // ── AS DUAS PERGUNTAS SÃO FEITAS SEPARADAS, PARA O ERRO NÃO MENTIR ──
        //
        // Elas estavam coladas num `&&` e o resultado booleano era tudo que
        // sobrevivia. Quando `fit` dava falso, não havia como saber qual das
        // duas reprovou — e a mensagem de recusa PALPITAVA: dizia "needs X GB
        // at bf16, device has Y GB" como se a conta de memória tivesse sido a
        // causa, mesmo quando `weights_fit()` havia respondido "cabe" e o que
        // falhou foi o warmup (outro processo segurando a placa, alocação
        // recusada, camada que não subiu).
        //
        // MEDIDO 2026-12-09: com 10,7 GB da placa nas mãos do `sg-core`, a
        // recusa do `men-nano` dizia "needs 6.8 GB at bf16, device has
        // 15.5 GB" — números em que 6,8 < 15,5, ou seja, um erro que se
        // refuta na própria leitura. O que faltava era o número que reprovou.
        const bool cabe = gpu_->weights_fit((size_t)estimate_resident_bytes());
        const bool viavel = cabe && device_mode_viable();
        const bool fit = cabe && viavel;
        // ── O FORMATO INT8 ESTA' DISPONIVEL NESTE MOTOR? (2026-12-10) ────
        //
        // A pergunta e' feita UMA VEZ, aqui, pelo mesmo motivo que f32-vs-bf16:
        // e' uma propriedade do arquivo e do dispositivo, nao da camada. Se o
        // store guarda INT8, o `warm_stream_layer_int8` ainda pode responder
        // false por placa que nao aceita o kernel — e a camada cai no float.
        //
        // `WINNEX_WEIGHT_QUANT=0` desliga, e existe para o A/B: o mesmo
        // binario, o mesmo modelo, um caminho de cada vez. Sem essa porta,
        // comparar int8 com float exigiria duas compilacoes.
        {
            const char* off = std::getenv("WINNEX_WEIGHT_QUANT");
            const bool pediu_off = off != nullptr && off[0] == '0';
            int8_weights_ = false;
            if (!pediu_off) {
                // Uma consulta de ponteiro, sem copia: `int8_emprestado`
                // devolve o payload do mmap. Se a primeira projecao da
                // camada 0 nao estiver em INT8, nenhuma estara'.
                const std::string L0 =
                    st_->has("model.layers.0.input_layernorm.weight")
                        ? "model.layers.0."
                        : "layers.0.";
                int8_weights_ =
                    (bool)st_->int8_emprestado(L0 + "self_attn.q_proj.weight");
            }
        }
        const bool warmed = !wants_stream && fit && warm_device_weights();
        if (const char* dbg = std::getenv("WINNEX_GPU_DEBUG_MODE"))
            std::fprintf(stderr, "[gpu] fit=%d warmed=%d total=%.2fGB dev_total=%.2fGB "
                                 "dev_free=%.2fGB devbytes=%.2fGB\n",
                         (int)fit, (int)warmed, estimate_resident_bytes() / 1073741824.0,
                         gpu_->device_memory_total() / 1073741824.0,
                         gpu_->device_memory_free() / 1073741824.0,
                         gpu_->device_weight_bytes() / 1073741824.0);
        // ── A RESERVA DO `lm_head` É DECLARADA AQUI, ANTES DO PRIMEIRO KV ──
        //
        // MEDIDO 2026-11-30, e é a causa de o `lm_head` cair para a CPU pela
        // vida inteira do processo:
        //
        //   total da placa                15,48 GB
        //   - reserva da unit (2700 MB)    2,70
        //   - pesos bf16                   6,77
        //   = livre                        6,01 GB
        //   x 7/8 (o que o KV toma)        5,26 GB  = 17.832 posicoes
        //   = sobra                        0,75 GB
        //   lm_head precisa               0,78 GB   <- FALTAVAM 30 MB
        //
        // O `clCreateBuffer` do `lm_head` devolvia -4, o `catch` marcava
        // `lm_head_on_cpu_`, e a tabela que responde por 77% do token de
        // decode ficava na CPU: 605 ms/token medidos, contra 2,5 ms no device.
        //
        // A ordem importa e é o que torna a correção possível: `kv_capacity()`
        // é consultado no primeiro `prepare_kv`, que acontece no primeiro
        // `prefill`. Se a reserva não existir ATÉ LÁ, o KV já tomou o espaço e
        // não há como recuperá-lo — encolher o cache com comandos na fila
        // destrói o heap do driver (ver o comentário de `prepare_kv`).
        //
        // A reserva é o tamanho da tabela no formato em que ela vai subir:
        // bf16 quando o cache de pesos está em bf16, f32 quando não está.
        if (warmed) {
            const size_t v = (size_t)cfg_.vocab_size;
            const size_t h = (size_t)cfg_.hidden_size;
            const bool em_bf16 = gpu_->weights_are_bf16();
            const size_t lm_head_bytes = v * h * (em_bf16 ? 2u : 4u);
            if (!lm_head_on_cpu_) gpu_->reservar_para_lm_head(lm_head_bytes);
        }
        if (warmed) {
            device_weights_ = true;
            weight_mode_ = "device";
            // ── libera a cópia do host: ela não é usada no modo device ────
            //
            // decide_cpu_residency() roda no construtor e, quando os pesos
            // cabem em 60% da RAM, materializa as 7 matrizes de cada camada em
            // resident_. Se depois o device aceita os pesos, run_layer passa a
            // usar matmul_device() e resident_ NÃO é consultado — mas também
            // nunca era liberado.
            //
            // Medido no Qwen2.5-0.5B: 1,334 GB de heap anônimo sobreviviam ao
            // enable_gpu(), e o cálculo das dimensões (24 camadas × 56,9 MB)
            // fecha com resident_bytes() em 0,06%. No 7B isso são ~26 GB em
            // f32 — exatamente a memória que o modo device existe para evitar.
            //
            // Isto anulava a metade da vantagem que justifica o motor: ele
            // caberia na placa e mesmo assim ocuparia a RAM com uma segunda
            // cópia. Liberar aqui, e só depois do warmup ter dado certo, para
            // que o caminho de fallback continue tendo os pesos carregados.
            resident_.clear();
            resident_.shrink_to_fit();
            layers_resident_ = false;
        } else {
            // O modelo não cabe no device. Warmup pode já ter subido parte;
            // liberar garante que cada peso viva em um lugar só.
            gpu_->release_weights();
            //
            // `stream` FOI REMOVIDO DO CAMINHO DE FALLBACK (2026-10-24).
            //
            // Ele não é um fallback: é um modo que o próprio README documenta
            // como MAIS LENTO QUE A CPU (90,8 s contra 67,0 s no 7B), porque
            // reenvia o modelo inteiro a cada forward. Escolhê-lo quando o
            // modelo não cabe no device é responder "não cabe" degradando o
            // desempenho sem avisar — um falso positivo de capacidade.
            //
            // O caminho honesto é CPU, com o motivo registrado em
            // gpu_refusal(). Nada se perde: `stream` continua existindo e
            // selecionável por quem souber que quer isso (WINNEX_WEIGHT_MODE=
            // stream), mas não é mais o que o motor escolhe sozinho quando falha.
            const char* want = std::getenv("WINNEX_WEIGHT_MODE");
            const bool user_wants_stream = want && std::string(want) == "stream";
            // ── `stream` PERGUNTA "UMA CAMADA CABE" (2026-12-10) ───────
            //
            // A condicao era `device_mode_viable()`, que pergunta se o modelo
            // INTEIRO cabe — e o `stream` existe justamente para quando ele
            // nao cabe. MEDIDO: o WebWorld-14B (26,1 GB em bf16, placa de
            // 15,5 GB) pedia `stream`, era recusado pela conta do modo
            // `device`, e rodava a 28.688 ms/token com a placa vazia ao lado.
            if (user_wants_stream && stream_uma_camada_cabe()) {
                // ── AGORA "stream" USA A PLACA, UMA CAMADA POR VEZ ────────
                //
                // MEDIDO 2026-11-20: este ramo batizava o modo de "stream" e
                // voltava para a CPU. `device_weights_` continuava falso, então
                // `run_layer` caía em `load_layer()` no host e a placa ficava
                // sem uso — 11 s por token, para um modo cujo NOME promete
                // streaming pela GPU.
                //
                // O `README` do winnex-nano define `stream` como "one layer at
                // a time through a scratch buffer", para quando "half the model
                // fits the device but the whole does not". Nada disso existia
                // aqui. O que faltava eram duas peças, e ambas já estão no
                // lugar: o carregador magro por camada (`load_layer_shallow`,
                // usado sempre que `device_weights_` é verdadeiro) e o despejo
                // por camada (`ForwardGpu::release_layer`).
                //
                // Uma camada do Qwen3-4B custa 403,7 MB em f32 / 201,9 MB em
                // bf16, contra os 13,54 GB do modelo inteiro. É o modo que usa
                // o MÍNIMO de GPU sem desistir dela.
                weight_mode_ = "stream";
                device_weights_ = true;
                stream_device_ = true;
                // A cópia do host NÃO é liberada aqui: é ela que alimenta o
                // upload camada a camada.
            } else {
                const double need_gb = estimate_resident_bytes() / 2.0 / 1073741824.0;
                // ── A MENSAGEM DIZ QUAL DAS TRÊS PORTAS FECHOU ────────────
                //
                // MEDIDO 2026-12-08: a mensagem dizia "device has 15.5 GB"
                // enquanto outro processo segurava 9,4 GB dela. Ela responde a
                // pergunta errada — o operador lê "a placa é grande, o modelo
                // é pequeno, então por que não coube?" e vai procurar o
                // defeito no motor. O livre é o número que decide, e é ele que
                // tem de aparecer ao lado do que o modelo pede.
                //
                // E MEDIDO 2026-12-09, corrigindo a correção: quando o
                // `sg-core` segurava 10,7 GB dos 15,5, o `device_memory_free()`
                // do `men-nano` respondia **0,00 GB** — a consulta do OpenCL
                // que a NVIDIA não responde (ver `should_use_bf16`) e o NVML,
                // que responde, não estava naquele processo. O texto saía
                // "needs 6.8 GB at bf16, and the device has 0.0 GB FREE of
                // 15.5 GB total", e um zero LIDO é indistinguível de um zero
                // MEDIDO. Quem lê conclui "a placa está cheia" — e estava, mas
                // por 4,5 GB, não por 15,5.
                //
                // A regra que sai disto: NÚMERO NÃO MEDIDO NÃO ENTRA NA
                // FRASE. Quando a fonte cala, o texto diz que ela calou e
                // aponta o `nvidia-smi` como quem sabe — em vez de imprimir
                // zero e deixar o leitor acreditar nele.
                const size_t livre_bytes = gpu_->device_memory_free();
                const size_t total_bytes = gpu_->device_memory_total();
                const double total_gb = total_bytes / 1073741824.0;
                delete gpu_;
                gpu_ = nullptr;
                weight_mode_ = "cpu";
                // A causa, antes da redação — é o que o teste pode verificar.
                recusa_livre_bytes_ = livre_bytes;
                recusa_total_bytes_ = total_bytes;
                recusa_gpu_ = !cabe       ? RecusaGpu::NaoCabe
                              : !viavel   ? RecusaGpu::NaoViavel
                                          : RecusaGpu::UploadFalhou;
                char buf[1024];
                if (!cabe) {
                    if (livre_bytes > 0) {
                        const double have_gb = livre_bytes / 1073741824.0;
                        std::snprintf(buf, sizeof buf,
                            "model does not fit the device: needs %.1f GB at "
                            "bf16, and the device has %.1f GB FREE of %.1f GB "
                            "total. %s",
                            need_gb, have_gb, total_gb,
                            have_gb < total_gb * 0.9
                                ? "The free figure is the smaller one because "
                                  "another process is using the card; that "
                                  "process is the cause, not the engine."
                                : "Nothing else is using the card, so the model "
                                  "itself is too large for it.");
                    } else {
                        std::snprintf(buf, sizeof buf,
                            "model does not fit the device: needs %.1f GB at "
                            "bf16. The device reports %.1f GB total but does "
                            "not report its FREE memory -- neither the OpenCL "
                            "query (NVIDIA answers 0) nor NVML is available in "
                            "this process, so this engine CANNOT TELL how much "
                            "of the card is already taken. `nvidia-smi` can: "
                            "if it shows another process holding the card, that "
                            "process is the cause; if the card is empty, the "
                            "model is too large for it.",
                            need_gb, total_gb);
                    }
                } else if (!viavel) {
                    std::snprintf(buf, sizeof buf,
                        "the model fits the device (needs %.1f GB at bf16 of "
                        "%.1f GB total) but device mode is not viable on this "
                        "machine -- see WINNEX_GPU_DEBUG_MODE for the reason "
                        "that `device_mode_viable()` recorded.",
                        need_gb, total_gb);
                } else {
                    // Cabe e é viável, e ainda assim não aqueceu: a falha está
                    // no UPLOAD, e o motivo real foi registrado por `warm_*`.
                    std::snprintf(buf, sizeof buf,
                        "device mode was accepted for a %.1f GB model (of "
                        "%.1f GB total) but the weight upload FAILED. The "
                        "memory arithmetic is not the cause -- inspect "
                        "`ForwardGpu::last_error()` and the CL error codes for "
                        "the allocation that failed.",
                        need_gb, total_gb);
                }
                gpu_refusal_ = buf;
            }
        }
    }
}

// Upload every projection to the device once and drop the host copy.
//
// After this returns, run_host_weights_ is false and run_layer reads only the
// norms and biases from the host — it never touches the 14 GB of projections
// again. On a machine where the device cannot hold them, this throws and the
// engine falls back to resident/stream automatically.
bool ForwardEngine::warm_device_weights() {
    const int nl = cfg_.num_hidden_layers;
    // ── O MODO `device` TAMBEM QUER O BYTE (2026-12-10) ─────────────────
    //
    // MEDIDO: a ligacao int8 nasceu so' no `stream`, e essa e' a diferenca
    // entre um ganho e um ganho condicionado. O `.wnxf` existe para o motor
    // servir o modelo no formato em que ele foi gravado; deixar o caminho
    // mais comum (`device`) subindo f32/bf16 faria a economia valer so' para
    // quem escolhesse o modo lento.
    //
    // `warm_stream_layer_int8` sobe as sete projecoes da camada e as guarda
    // sob a tag normal. Ele responde false quando o arquivo nao guarda INT8
    // ou a placa nao compilou o kernel — e ai' a camada sobe pelo caminho de
    // sempre, sem que nada quebre.
    for (int l = 0; l < nl; ++l) {
        bool ok = false;
        if (int8_weights_) ok = warm_stream_layer_int8(l);
        if (!ok && !warm_stream_layer(l)) return false;
    }
    return true;
}

// Sobe UMA camada para o device. É o upload do `warm_device_weights()` com o
// laço de fora — o mesmo código, um consumidor novo.
//
// POR QUE ESTA FUNÇÃO EXISTE
// --------------------------
// MEDIDO 2026-11-20: `WINNEX_WEIGHT_MODE=stream` morria no primeiro pedido com
//
//   ForwardGpu: weight not resident: L0.q_proj
//
// porque `matmul_device()` exige a tag já residente e só `warm_device_weights()`
// subia pesos — o modelo INTEIRO. O modo `stream` do README do nano ("one layer
// at a time through a scratch buffer") não tinha como subir nem a primeira
// camada. Aqui ele sobe, e `release_layer(layer-1)` despeja a anterior.
bool ForwardEngine::warm_stream_layer(int layer) {
    const int H = cfg_.hidden_size;
    const int inter = cfg_.intermediate_size;
    std::vector<float> dummy((size_t)H, 0.0f);
    std::vector<float> out;

    // One projection at a time. Holding a whole LayerWeights costs 3.4 GB for a
    // 7B layer (gate+up+down are 1.1 GB each) on top of the 12 GB already on
    // the device, and the upload then fails with CL_MEM_OBJECT_ALLOCATION_
    // FAILURE (-4) even though the model itself fits. Each vector is released
    // as soon as its cl_mem exists, so the host peak is one matrix (~1.1 GB).
    try {
    {
        const int l = layer;
        LayerWeights w;
        // Mesmo resolvedor do caminho quente: o checkpoint do
        // `sentence_transformers` não tem o prefixo `model.`.
        const std::string L = st_->has("model.layers." + std::to_string(l) +
                                       ".input_layernorm.weight")
                                  ? "model.layers." + std::to_string(l) + "."
                                  : "layers." + std::to_string(l) + ".";
        w.hidden = H;
        w.q_out = cfg_.num_attention_heads * cfg_.head_dim;
        w.kv_out = cfg_.head_dim * cfg_.num_key_value_heads;
        w.inter = inter;
        w.in_norm = st_->to_float_interface(st_->pesos_de(L + "input_layernorm.weight"));
        w.post_norm = st_->to_float_interface(st_->pesos_de(L + "post_attention_layernorm.weight"));
        auto bias_of = [&](const std::string& b) {
            return st_->has(b + ".bias") ? st_->to_float_interface(st_->pesos_de(b + ".bias"))
                                          : std::vector<float>();
        };
        w.q_b = bias_of(L + "self_attn.q_proj");
        w.k_b = bias_of(L + "self_attn.k_proj");
        w.v_b = bias_of(L + "self_attn.v_proj");

        // The tag MUST match the one run_layer() asks for, or the device keeps
        // two copies of every matrix and device mode never finds its weights.
        const std::string T = "L" + std::to_string(l) + ".";
        auto push = [&](const char* tag, const std::string& base,
                        int out_dim, int in_dim, const std::vector<float>& bias) {
            std::vector<float> Wt = st_->to_float_interface(st_->pesos_de(base + ".weight"));
            out.assign((size_t)out_dim, 0.0f);
            gpu_->matmul(dummy.data(), 1, Wt.data(), out_dim, in_dim,
                         bias.empty() ? nullptr : bias.data(), out.data(),
                         (T + tag).c_str());
            std::vector<float>().swap(Wt);      // release before the next one
        };
        // Q/K/V FUSED into one [q_out + 2·kv_out, H] buffer, under one tag.
        //
        // run_layer() asks for "qkv_proj" and gets all three from a single
        // kernel: A crosses the bus once and, more importantly, the layer pays
        // ONE round-trip instead of three. That is the number the repo already
        // measured as the cost ("7 x 28 = 196 round-trips per token", 29e784c),
        // and the fusion is exact — the output widths are stacked, not padded,
        // so the kernel is a plain row-major GEMM with out_dim = q_out+2·kv_out.
        //
        // The individual tags are still pushed when the fused upload is not
        // possible, so a checkpoint whose biases do not line up degrades to the
        // three-kernel path instead of failing.
        {
            std::vector<float> qw = st_->to_float_interface(st_->pesos_de(L + "self_attn.q_proj.weight"));
            std::vector<float> kw = st_->to_float_interface(st_->pesos_de(L + "self_attn.k_proj.weight"));
            std::vector<float> vw = st_->to_float_interface(st_->pesos_de(L + "self_attn.v_proj.weight"));
            const bool sizes_ok = (int)qw.size() == w.q_out * H &&
                                  (int)kw.size() == w.kv_out * H &&
                                  (int)vw.size() == w.kv_out * H;
            if (sizes_ok) {
                std::vector<float> qkv;
                qkv.reserve(qw.size() + kw.size() + vw.size());
                qkv.insert(qkv.end(), qw.begin(), qw.end());
                qkv.insert(qkv.end(), kw.begin(), kw.end());
                qkv.insert(qkv.end(), vw.begin(), vw.end());
                // Bias: concatenated in the same order, or none at all. The
                // kernel takes a single [out_dim] vector, so a partial set of
                // biases cannot be represented — fall back when that happens.
                std::vector<float> bcat;
                const bool all_b = w.q_b.size() == (size_t)w.q_out &&
                                   w.k_b.size() == (size_t)w.kv_out &&
                                   w.v_b.size() == (size_t)w.kv_out;
                const bool none_b = w.q_b.empty() && w.k_b.empty() && w.v_b.empty();
                const bool bias_ok = all_b || none_b;
                if (bias_ok) {
                    if (all_b) {
                        bcat.reserve(w.q_out + 2 * w.kv_out);
                        bcat.insert(bcat.end(), w.q_b.begin(), w.q_b.end());
                        bcat.insert(bcat.end(), w.k_b.begin(), w.k_b.end());
                        bcat.insert(bcat.end(), w.v_b.begin(), w.v_b.end());
                    }
                    out.assign((size_t)(w.q_out + 2 * w.kv_out), 0.0f);
                    gpu_->matmul(dummy.data(), 1, qkv.data(), w.q_out + 2 * w.kv_out, H,
                                 all_b ? bcat.data() : nullptr, out.data(),
                                 (T + "qkv_proj").c_str());
                }
                if (!bias_ok) {
                    push("q_proj", L + "self_attn.q_proj", w.q_out, H, w.q_b);
                    push("k_proj", L + "self_attn.k_proj", w.kv_out, H, w.k_b);
                    push("v_proj", L + "self_attn.v_proj", w.kv_out, H, w.v_b);
                }
                std::vector<float>().swap(qkv);
            } else {
                push("q_proj", L + "self_attn.q_proj", w.q_out, H, w.q_b);
                push("k_proj", L + "self_attn.k_proj", w.kv_out, H, w.k_b);
                push("v_proj", L + "self_attn.v_proj", w.kv_out, H, w.v_b);
            }
            std::vector<float>().swap(qw);
            std::vector<float>().swap(kw);
            std::vector<float>().swap(vw);
        }
        push("o_proj",    L + "self_attn.o_proj", H, w.q_out, {});

        // GATE + UP FUSED into one [2·inter, H] buffer.
        //
        // run_layer asks for the tag "gate_up_proj" and gets both projections
        // from one kernel, with A uploaded once instead of twice. This is the
        // same fusion the Madhava engine uses in qkt_fused_topk.
        //
        // The two source tensors are read and concatenated on the host. That
        // peeks at 2·inter·H floats (~0.4 GB for the 4B) instead of the
        // one-matrix-at-a-time discipline used above; it is the price of the
        // fusion and it stays under the same host ceiling as before, because
        // gate+up were always the two largest matrices and now they are read
        // contiguously rather than one after the other.
        {
            std::vector<float> g = st_->to_float_interface(st_->pesos_de(L + "mlp.gate_proj.weight"));
            std::vector<float> u = st_->to_float_interface(st_->pesos_de(L + "mlp.up_proj.weight"));
            std::vector<float> gu2;
            gu2.reserve(g.size() + u.size());
            gu2.insert(gu2.end(), g.begin(), g.end());
            gu2.insert(gu2.end(), u.begin(), u.end());
            std::vector<float>().swap(g);
            std::vector<float>().swap(u);
            out.assign((size_t)2 * inter, 0.0f);
            gpu_->matmul(dummy.data(), 1, gu2.data(), 2 * inter, H,
                         nullptr, out.data(), (T + "gate_up_proj").c_str());
            std::vector<float>().swap(gu2);
        }
        push("down_proj", L + "mlp.down_proj", H, inter, {});
    }
    } catch (const std::exception&) {
        // Host or device ran out. Partial state is unusable (some layers
        // tagged, some not) so the caller falls back to streaming.
        //
        // But what already went up is still holding VRAM, and streaming needs
        // that VRAM for its activation buffers. Without releasing here the
        // partial upload poisons the very mode meant to replace it — measured
        // on the Qwen2.5-14B: the following stream failed with
        // CL_MEM_OBJECT_ALLOCATION_FAILURE (-4) while ~13 GB of orphaned
        // weights were still resident on the device.
        gpu_->release_weights();
        return false;
    }
    return true;
}

// Sobe as sete projecoes de UMA camada COMO BYTES INT8.
//
// POR QUE ESTA FUNCAO EXISTE
// --------------------------
// O `warm_stream_layer` acima le o checkpoint com `to_float_interface`, que
// DESQUANTIZA: o `.wnxf` guarda 1 byte por peso e o motor sobe 4. Medido
// 2026-12-10: `.wnxf` 4,03 GB contra safetensors bf16 8,04 GB, e o decode
// custa o mesmo nos dois — a economia de formato ficava no disco.
//
// Aqui o byte atravessa como byte. As sete projecoes vao para o device pelo
// `matmul_device_int8`, que guarda o peso residente sob a tag normal
// (`L<n>.q_proj`), entao o `run_layer` encontra o mesmo nome que ja' procura.
//
// O QUE ELA NAO FAZ
// -----------------
// Nao transpoe. `int8_emprestado` devolve o payload no layout em que o
// escritor gravou (`[in][out]`), e usar `int8_transposto` custaria copiar
// `out*in` bytes por projecao por camada — o §199 mediu essa copia em ~10 ms
// contra os 2,2 s da conversao que ela substituiu, mas para o device ela e'
// trabalho que o kernel pode fazer de graca ao ler com o passo certo. A
// versao do kernel desta arvore le `[out][in]`, entao a funcao transpoe —
// e o custo aparece na medicao do `sg_bench_encoder`, nao numa suposicao.
bool ForwardEngine::warm_stream_layer_int8(int layer) {
    if (gpu_ == nullptr) return false;
    const int H = cfg_.hidden_size;
    const int inter = cfg_.intermediate_size;
    const int q_out = cfg_.num_attention_heads * cfg_.head_dim;
    const int kv_out = cfg_.head_dim * cfg_.num_key_value_heads;

    // Uma camada rasa para saber onde estao as normas e os vieses — e, com
    // elas, os ponteiros para o byte. `load_layer_shallow` nao carrega
    // projecao nenhuma em f32, entao o custo de host aqui e' O(H).
    LayerWeights w;
    load_layer_shallow(layer, w);
    if (!w.q_e || !w.k_e || !w.v_e || !w.o_e || !w.g_e || !w.u_e || !w.d_e) {
        return false;
    }

    const std::string T = "L" + std::to_string(layer) + ".";
    std::vector<float> dummy((size_t)H, 0.0f);
    std::vector<float> out;

    // `matmul_device_int8` exige `[out][in]`; o payload vem `[in][out]`.
    // A transposicao e' feita uma vez por projecao por camada — e' o preco de
    // nao mudar o kernel para o layout do arquivo. Ver o comentario acima.
    auto sobe = [&](const char* tag, const winnex_nano::Pesos::Int8Emprestado& e,
                    const std::vector<float>& bias, int od, int id) -> bool {
        if (e.out_dim != od || e.in_dim != id) return false;
        // ── TRANSPOR VALE, E FOI MEDIDO NOS DOIS SENTIDOS ───────────────
        //
        // Tentativa 1: transpor no host para casar com `gemv_bias_int8`. Deu
        // 2.608 ms por camada no WebWorld-14B, e eu concluí (errado) que a
        // transposicao era o gargalo — era o prefill em float.
        //
        // Tentativa 2: `gemv_bias_int8_t`, que le o payload cru `[in][out]` e
        // dispensa a transposicao. MEDIDO no gate_proj do 14B, com o peso
        // residente:
        //
        //     bf16 (o caminho de hoje)   0,454 ms   392 GB/s
        //     int8 sobre [out][in]       0,252 ms   354 GB/s   <- 1,80x
        //     int8 sobre [in][out]       2,276 ms    39 GB/s   <- 0,20x
        //
        // A leitura crua perde 9x de banda: as lanes vizinhas de um work-group
        // leem enderecos separados por `out_dim` bytes, e a transacao deixa de
        // ser contigua. A transposicao custa 10 ms por projecao UMA VEZ; a
        // leitura ruim custa a cada token. Transpor ganha.
        //
        // O kernel `gemv_bias_int8_t` fica no programa (nao custa nada) porque
        // ele e' o que mede esta escolha — sem ele, "transpor vale" seria um
        // comentario, nao um numero.
        out.assign((size_t)od, 0.0f);
        if (e.linha_continua) {
            return gpu_->matmul_device_int8(
                (T + tag).c_str(), dummy.data(), od, id,
                bias.empty() ? nullptr : bias.data(), out.data(), e.q, e.escalas,
                true);
        }
        std::vector<int8_t> q((size_t)od * id);
        constexpr int kB = 64;
        for (int o0 = 0; o0 < od; o0 += kB) {
            const int o1 = std::min(o0 + kB, od);
            for (int k0 = 0; k0 < id; k0 += kB) {
                const int k1 = std::min(k0 + kB, id);
                for (int k = k0; k < k1; ++k) {
                    const int8_t* col = e.q + (size_t)k * (size_t)od;
                    for (int o = o0; o < o1; ++o)
                        q[(size_t)o * id + k] = col[o];
                }
            }
        }
        return gpu_->matmul_device_int8(
            (T + tag).c_str(), dummy.data(), od, id,
            bias.empty() ? nullptr : bias.data(), out.data(), q.data(), e.escalas,
            true);
    };

    try {
        bool ok = sobe("q_proj", w.q_e, w.q_b, q_out, H) &&
                  sobe("k_proj", w.k_e, w.k_b, kv_out, H) &&
                  sobe("v_proj", w.v_e, w.v_b, kv_out, H) &&
                  sobe("o_proj", w.o_e, {}, H, q_out) &&
                  sobe("gate_proj", w.g_e, {}, inter, H) &&
                  sobe("up_proj", w.u_e, {}, inter, H) &&
                  sobe("down_proj", w.d_e, {}, H, inter);
        // A tag fundida `qkv_proj`/`gate_up_proj` NAO e' criada aqui: fundir
        // exigiria concatenar o byte das tres, e o ganho da fusao e' um
        // round-trip, nao bytes. `run_layer` ja' cai nas tags separadas
        // quando a fundida nao existe — o `has_weight` responde.
        if (!ok) gpu_->release_layer(layer);
        return ok;
    } catch (const std::exception&) {
        gpu_->release_layer(layer);
        return false;
    }
}

// Byte cost of holding every layer resident in float32.
//
// BUG FIX (2026-10-24): this used 2·H² for q_proj + o_proj, i.e. it assumed
// q_out == hidden_size. Qwen3 decouples head_dim from H/heads, so q_out is
// heads·head_dim (32·128 = 4096) and not H (2560). The estimate came out
// 1.06 GB BELOW the truth on Qwen3-4B, and the measurement shows it directly:
//
//     [gpu] fit=1 ... total=12.48GB devbytes=13.54GB
//
// The engine printed 12.48 GB and deposited 13.54 GB. Same defect the loader
// had (see load_layer) — that one was fixed, this one was not.
//
// Consequence, measured: with the wrong estimate, weights_fit() (85% budget =
// 13.16 GB) accepted f32 on a 16 GB card, which is correct by luck. On a 12 GB
// card it rejected f32 AND bf16, so the engine fell back to `stream` — the mode
// its own README documents as slower than the CPU — when bf16 would have fit
// and run on the device.
double ForwardEngine::estimate_resident_bytes() const {
    const double H = (double)cfg_.hidden_size;
    const double inter = (double)cfg_.intermediate_size;
    const double kv = (double)cfg_.head_dim * (double)cfg_.num_key_value_heads;
    // q_proj is [heads·head_dim, H] and o_proj is [H, heads·head_dim]. They are
    // NOT [H, H] when head_dim is decoupled (Qwen3). load_layer already uses
    // this shape; the estimator has to agree with it or the two disagree about
    // how big the model is.
    const double q_out = (double)cfg_.num_attention_heads * (double)cfg_.head_dim;
    const double per_layer = H * q_out            // q_proj
                           + H * q_out            // o_proj
                           + 2.0 * H * kv         // k_proj + v_proj
                           + 3.0 * H * inter      // gate + up + down
                           + 2.0 * H              // in_norm + post_norm
                           + 2.0 * kv             // k/v biases
                           + 1.0 * H;             // q bias

    // ── A TABELA DE EMBEDDING FICAVA DE FORA (MEDIDO 2026-12-09) ─────────
    //
    // A soma acima cobre as 36 camadas e para. A tabela `vocab × H` — que é
    // o `embed_tokens` e, com `tie_word_embeddings`, TAMBÉM o `lm_head` —
    // não estava em lugar nenhum. E ela sobe para o device sob a tag
    // "lm_head" (`reservar_para_lm_head`), então é custo residente real.
    //
    // MEDIDO neste servidor, Qwen3-4B (vocab 151.936, H 2.560):
    //
    //   estimador            14,53 GB f32   -> 7,27 GB "bf16"
    //   checkpoint (398 tensores) 16,09 GB f32   -> 8,05 GB bf16
    //   erro                 -9,7%
    //
    // Esse número não é decorativo: é o que `weights_fit()` compara com o
    // orçamento, o que decide f32-vs-bf16 em `should_use_bf16()`, o que vira
    // `declared_total_bytes` e o que a recusa imprime. Uma conta 9,7% baixa
    // ACEITA um modelo que não cabe — o defeito oposto ao do comentário lá em
    // cima, e o mesmo tipo: um número que parecia medido.
    //
    // Uma tabela, não duas: `embed_tokens` é lido por LINHA do mmap
    // (`embed_ids` -> `read_rows`), sem cópia no device. Quem sobe inteiro é
    // o `lm_head`, e num modelo com pesos amarrados ele é a mesma tabela.
    const double tabela = (double)cfg_.vocab_size * H;

    return (per_layer * (double)cfg_.num_hidden_layers + tabela) * 4.0;   // float32
}

// RAM the process can still allocate, from /proc/meminfo MemAvailable.
//
// ── MEMAVAILABLE MENTE NUMA CAIXA SEM LIMITE DE SWAP ──────────────────────
//
// MEDIDO 2026-11-21, neste servidor: `MemAvailable` = 16,9 GB com **6,7 GB de
// swap já usados** de 8,1 GB. `MemAvailable` estima o que o kernel conseguiria
// liberar, e conta a swap livre como memória disponível — mas páginas que já
// foram para swap não voltam de graça, e uma caixa que já swapou está no
// ponto em que o próximo pico dispara o despejo em massa.
//
// O número que importa não é "quanto sobra", é "quanto sobra ANTES de paginar":
//
//   livre_util = MemAvailable - (swap_total - swap_livre) * kFatorSwap
//
// Com `kFatorSwap = 1.0`, o 6,7 GB de swap em uso é subtraído inteiro. É
// deliberadamente pessimista: um binário que estima a RAM com otimismo paga
// com latência de ordem de magnitude (o `stream` medido a 11 s por token é
// exatamente isso), e o caminho conservador é a CPU, que responde.
//
// O resultado nunca é menor que 0: sem RAM alguma, quem chama decide o que
// fazer, e "-1" já significa "não sei".
double ForwardEngine::available_ram_bytes() {
    std::ifstream f("/proc/meminfo");
    std::string key;
    double mem_available_kb = -1.0;
    double swap_total_kb = 0.0, swap_free_kb = 0.0;
    while (f >> key) {
        double kb = 0;
        f >> kb;
        if (key == "MemAvailable:") mem_available_kb = kb;
        else if (key == "SwapTotal:") swap_total_kb = kb;
        else if (key == "SwapFree:") swap_free_kb = kb;
        std::string rest;
        std::getline(f, rest);
    }
    if (mem_available_kb < 0.0) return -1.0;   // unknown: caller decides

    // A swap já consumida é memória que a máquina precisou paginar. Contá-la
    // como disponível é o erro que transforma "cabe" em "cabe e depois trava".
    const double swap_em_uso_kb =
        swap_total_kb > swap_free_kb ? swap_total_kb - swap_free_kb : 0.0;
    const double livre_util_kb = mem_available_kb - swap_em_uso_kb;
    return (livre_util_kb > 0.0 ? livre_util_kb : 0.0) * 1024.0;
}

size_t ForwardEngine::device_weight_bytes() const {
    return gpu_ ? gpu_->device_weight_bytes() : 0;
}

void ForwardEngine::attention_raw(const float* Q, const float* K, const float* V,
                                  float* O, int seq, int ctx, int nh, int nkv,
                                  int hd, int cache_pos) {
    if (!gpu_) throw std::runtime_error("attention_raw: GPU not enabled");
    gpu_->attention(Q, K, V, O, seq, ctx, nh, nkv, hd, cache_pos);
}

bool ForwardEngine::gpu_attention() const {
    return gpu_ != nullptr && gpu_->has_attention() && device_weights_;
}

bool ForwardEngine::device_mode_viable() const {
    if (gpu_ == nullptr) return false;
    const size_t avail = gpu_->device_memory_total();
    if (avail == 0) return true;            // driver não informa; tenta
    const double bytes_resident = estimate_resident_bytes();
    // O modo device guarda bf16 quando f32 não cabe. Se nem a metade do f32
    // couber na placa, o upload vai falhar no meio — recusar é mais honesto
    // que falhar 20 minutos depois.
    return bytes_resident * 0.5 <= (double)avail * 0.85;
}

// A PERGUNTA DO `stream` E' OUTRA: UMA CAMADA CABE? (2026-12-10)
//
// MEDIDO: o `device_mode_viable()` acima perguntava "o modelo INTEIRO cabe", e
// o `stream` existe exatamente para o caso em que a resposta e' NAO — "half the
// model fits the device but the whole does not" (README do nano). Resultado: o
// WebWorld-14B (26,1 GB em bf16 numa placa de 15,5 GB) pedia `stream`, ouvia
// que o modelo nao cabia, e caia na CPU — 28.688 ms/token, com a placa vazia
// ao lado. O modo que existe para caber era recusado pela conta do modo que
// nao cabe.
//
// A conta certa para `stream`: UMA camada. E ela muda de tamanho conforme o
// formato:
//
//   * float (f32/bf16): o que `warm_stream_layer` sobe hoje;
//   * int8 com o kernel do device: 1 byte por peso — 4x menos que f32, 2x
//     menos que bf16. Um 14B que nao cabe em bf16 cabe em int8.
//
// A folga de 0,85 e' a mesma do caminho de cima: o que sobra nao e' so' o
// peso, sao as ativacoes, o KV e a fragmentacao do alocador.
bool ForwardEngine::stream_uma_camada_cabe() const {
    if (gpu_ == nullptr) return false;
    const size_t avail = gpu_->device_memory_total();
    if (avail == 0) return true;            // driver nao informa; tenta
    const double H = (double)cfg_.hidden_size;
    const double inter = (double)cfg_.intermediate_size;
    const double kv = (double)cfg_.head_dim * (double)cfg_.num_key_value_heads;
    const double q_out = (double)cfg_.num_attention_heads * (double)cfg_.head_dim;
    // As sete projecoes + normas + vieses de UMA camada, em f32.
    const double uma_camada_f32 = H * q_out + H * q_out + 2.0 * H * kv +
                                  3.0 * H * inter + 2.0 * H + 2.0 * kv + H;
    // O formato mais barato que este motor sabe usar para ESTE arquivo.
    double bytes = uma_camada_f32 * 4.0;                 // f32
    if (int8_weights_ && gpu_->has_int8_kernel()) bytes = uma_camada_f32;      // int8
    else if (gpu_->should_force_bf16((size_t)estimate_resident_bytes()) ||
             !gpu_->weights_fit((size_t)uma_camada_f32 * 4.0))
        bytes = uma_camada_f32 * 2.0;                    // bf16
    return bytes <= (double)avail * 0.85;
}

std::string ForwardEngine::weight_mode() const {
    return weight_mode_.empty() ? "cpu" : weight_mode_;
}

std::string ForwardEngine::device_name() const {
    return gpu_ != nullptr ? gpu_->device_name() : std::string();
}

size_t ForwardEngine::device_total_bytes() const {
    return gpu_ != nullptr ? gpu_->device_memory_total() : 0;
}

size_t ForwardEngine::device_bytes_in_use() const {
    return gpu_ != nullptr ? gpu_->device_bytes_in_use() : 0;
}

size_t ForwardEngine::device_free_bytes() const {
    return gpu_ != nullptr ? gpu_->device_memory_free() : 0;
}

int ForwardEngine::kv_positions_que_cabem() const {
    if (gpu_ == nullptr) return 0;
    return gpu_->kv_positions_that_fit(cfg_.num_hidden_layers,
                                       cfg_.num_key_value_heads, cfg_.head_dim);
}

// ── A SEGUNDA FRONTEIRA: A RAM DO HOST ───────────────────────────────────
//
// `kv_positions_que_cabem()` pergunta à PLACA. Com o caminho residente
// desligado (`WINNEX_KV_RESIDENT=0`, o padrão da unit) a atenção roda contra
// o espelho do K/V no HOST (`run_layer` -> `attention_raw`), então o host é
// uma fronteira igualmente dura — e era a única sem conta.
//
// MEDIDO 2026-11-24:
//
//   por posição                    2 × 36 × 8 × 128 × 4 B = 288 KB
//   teto do device (~19.946 pos)                           5,48 GiB de espelho
//   caso que matou (40.904 pos)                           11,23 GiB de destino
//   pico da dobrada (1,5 × destino)                       16,85 GiB
//   processo antes do KV                                   7,76 GiB
//
// O kernel matou o serviço com `anon-rss:20.460.356 kB` (19,5 GiB). O número
// que faltava é este, e ele é o MÍNIMO entre as duas fronteiras: o menor dos
// dois é o que decide se a pergunta cabe.
//
// A folga de 1,5 GiB é a mesma `kFolgaMinima` que `materialise_cast()` já usa
// para decidir residência de pesos: o que precisa sobrar para as ativações do
// prefill e para o processo não empurrar a máquina inteira para o swap.
int ForwardEngine::kv_positions_que_cabem_no_host() const {
    const int kv_out = cfg_.head_dim * cfg_.num_key_value_heads;
    if (kv_out <= 0 || cfg_.num_hidden_layers <= 0) return 0;
    const double por_posicao =
        2.0 * (double)cfg_.num_hidden_layers * (double)kv_out * (double)sizeof(float);
    if (por_posicao <= 0.0) return 0;

    const double disponivel = available_ram_bytes();
    if (disponivel <= 0.0) return 0;          // sem MemAvailable: o chamador decide

    // A BASE JÁ RESIDENTE NÃO É TETO, É SUBTRAÇÃO.
    //
    // O checkpoint é COPIADO (não mapeado) por `serve.cpp:1110`
    // (`Safetensors st(modelo_dir + "/model.safetensors")`), e mede 7,49 GiB
    // de anônimo. Contar o MemAvailable como se ele não existisse devolveria
    // um teto que a máquina não paga — o mesmo erro que `kv_positions_that_fit`
    // documenta ter cometido com os pesos da placa.
    constexpr double kFolgaMinima = 1.5 * 1073741824.0;
    const double sobra = disponivel - kFolgaMinima;
    if (sobra <= 0.0) return 0;

    const double cabe = sobra / por_posicao;
    // 1.000.000 posições é mais do que qualquer modelo declara: o valor é
    // sinal de leitura absurda, e devolver 0 manda o chamador ao seu piso.
    if (cabe < 1.0 || cabe > 1000000.0) return 0;
    return (int)cabe;
}

bool ForwardEngine::gpu_enabled() const { return gpu_ != nullptr; }
std::string ForwardEngine::gpu_device() const {
    return gpu_ ? gpu_->device_name() : std::string();
}
std::string ForwardEngine::gpu_reason() const { return ForwardGpu::reason(); }

void ForwardEngine::reset_cache() {
    // ── `assign(N, {})` NAO DEVOLVE A MEMORIA DO MIRROR ──────────────────
    //
    // A versão anterior era `k_caches_.assign(N, std::vector<float>())`, que
    // troca cada elemento por um vetor vazio. Para um vetor vazio a capacidade
    // é zero, então aquilo *parecia* liberar — mas o caminho que importa é
    // outro: `prefill()` logo depois reserva o destino inteiro, e o `malloc`
    // do processo NÃO devolve ao sistema operacional o que foi liberado. O
    // heap retém, e o `VmLib`/`VmData` continuam contando.
    //
    // MEDIDO 2026-11-24: um único pedido de 12.010 tokens deixou o processo
    // com 11,3 GiB residentes DEPOIS de terminar (VmHWM 13,4 GiB). O teto do
    // host, que é derivado de `MemAvailable`, caiu de 23.843 para 12.434
    // posições — a capacidade do PIOR pedido virava o limite de TODOS os
    // seguintes. Medir a RAM disponível num processo que não devolve é medir
    // a si mesmo.
    //
    // `std::vector<float>().swap(c)` troca o buffer por um vazio e o destrutor
    // do temporário chama `operator delete` — que, para blocos grandes, é
    // `munmap` e devolve de verdade. Um prefill por turno paga uma alocação;
    // em troca o processo não guarda o pior caso para sempre.
    for (auto& c : k_caches_) std::vector<float>().swap(c);
    for (auto& c : v_caches_) std::vector<float>().swap(c);
    ctx_len_ = 0;
    // ── AQUI JÁ HOUVE `gpu_->release_kv()`, E ELE QUEBROU A PARIDADE ─────
    //
    // MEDIDO 2026-11-30: eu acrescentei `release_kv()` no fim desta função
    // para que o device trocasse a geração no MESMO ponto que o host. O
    // `double free` parou — e o `sg_gpu_paridade` passou a divergir com
    // `max|d| = 8,237` (contra 2,885e-05 antes).
    //
    // A causa: `reset_cache()` é chamado também no MEIO de uma geração
    // (`prefill` chama, e o `step` seguinte lê o cache). Liberar o KV do
    // device aqui apaga posições que o host ainda considera válidas, e a
    // atenção passa a ler zeros.
    //
    // Revertido. O `double free` volta a ser possível com o KV residente, e
    // por isso ele CONTINUA DESLIGADO em produção (§167.4). Um crash que eu
    // entendo é melhor que um resultado silenciosamente errado.
}

std::vector<float> ForwardEngine::embed_ids(const std::vector<int>& ids) const {
    const int H = cfg_.hidden_size;
    const FormaTensor t = st_->pesos_de(nome_da_tabela(*st_));
    const int rows = (int)t.shape[0];
    std::vector<float> out((size_t)ids.size() * H);
    for (size_t i = 0; i < ids.size(); ++i) {
        const int id = ids[i];
        if (id < 0 || id >= rows)
            throw std::invalid_argument("ForwardEngine::embed_ids: token id " +
                                        std::to_string(id) + " outside [0, " +
                                        std::to_string(rows) + ")");
        std::vector<float> row = st_->read_rows_interface(t, id, 1);
        std::memcpy(out.data() + i * H, row.data(), (size_t)H * sizeof(float));
    }
    return out;
}

// Prefill que CONTINUA o cache em vez de reiniciá-lo.
//
// `n_prefixo` é quantas posições do cache já estão válidas. Se forem zero, ou
// se o cache estiver vazio, ou se `n_prefixo` passar do que ele tem, esta
// função cai no `prefill()` completo: é melhor pagar o prefill inteiro do que
// atender a uma posição cujo K/V não existe.
std::vector<float> ForwardEngine::prefill_continue(const std::vector<int>& ids,
                                                   int n_prefixo,
                                                   int posicoes_totais) {
    if (ids.empty())
        throw std::invalid_argument("ForwardEngine::prefill_continue: empty prompt");
    if (n_prefixo <= 0 || n_prefixo > ctx_len_ ||
        (int)k_caches_.size() != cfg_.num_hidden_layers) {
        return prefill(ids, posicoes_totais);
    }

    const int H = cfg_.hidden_size;
    const int n = (int)ids.size();
    const int kv_out = cfg_.head_dim * cfg_.num_key_value_heads;

    // O CACHE DO HOST CRESCE PARA CABER O QUE VEM.
    //
    // As `n_prefixo` primeiras posições ficam intactas: é o prefixo que o
    // cliente pagou uma vez. `resize` preserva o conteúdo existente e
    // acrescenta zeros no fim, que `run_layer` sobrescreve ao escrever as
    // posições novas.
    //
    // ── `reserve` AQUI PELO MESMO MOTIVO DO `forward_next` ────────────────
    //
    // MEDIDO 2026-11-24: o `forward_next` foi corrigido para reservar o passo
    // inteiro antes do `resize` (sem isso, cada dobrada copia o cache com o
    // antigo e o novo vivos). ESTE caminho — o normal do segundo turno, porque
    // o prefixo de sistema é reaproveitado — ficou para trás e fazia
    // `resize` sozinho, que é a mesma cópia com o mesmo pico.
    //
    // Reservar `posicoes_totais` (quando o chamador sabe) faz o cache chegar
    // ao destino sem nenhuma dobrada: uma alocação, zero cópias, e o pico
    // deixa de ser 1,5× o destino.
    const int alvo = std::max(n_prefixo + n, posicoes_totais);
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const size_t precisa = (size_t)(n_prefixo + n) * kv_out;
        if (k_caches_[(size_t)l].capacity() < (size_t)alvo * kv_out) {
            k_caches_[(size_t)l].reserve((size_t)alvo * kv_out);
            v_caches_[(size_t)l].reserve((size_t)alvo * kv_out);
        }
        k_caches_[(size_t)l].resize(precisa);
        v_caches_[(size_t)l].resize(precisa);
    }

    // A reserva do device é MONOTÔNICA pelo motivo documentado em `prefill()`:
    // rebaixar libera `cl_mem` com comandos ainda na fila do OpenCL.
    if (gpu_ != nullptr) {
        const int max_pos = cfg_.max_position_embeddings > 0
                            ? cfg_.max_position_embeddings : n_prefixo + n;
        const int want = std::min(max_pos, n_prefixo + n + std::max(256, (n_prefixo + n) / 2));
        gpu_->prepare_kv(std::max(want, gpu_->kv_capacity()), cfg_.num_key_value_heads,
                         cfg_.head_dim, cfg_.num_hidden_layers);
    }

    std::vector<float> h = embed_ids(ids);
    for (int layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
        // `cache_pos = n_prefixo` é o que faz a atenção desta camada ver o
        // prefixo (0..n_prefixo-1) e escrever as posições novas a partir dele.
        run_layer(layer, h, n, k_caches_[(size_t)layer], v_caches_[(size_t)layer],
                  n_prefixo);
    }
    ctx_len_ = n_prefixo + n;

    std::vector<float> hnorm(H);
    rms_norm(hnorm.data(), h.data() + (size_t)(n - 1) * H, final_norm_.data(),
             1, H, cfg_.rms_norm_eps);
    std::vector<float> logits(cfg_.vocab_size);
    { ScopedTimer _t(g_phase, g_phase.lmh, g_phase.on);
      lm_head_logits(hnorm.data(), logits.data(), 1, H); }
    // ── O PREFILL NÃO ENTRA NO DENOMINADOR DO DECODE (§127.8) ────────────
    //
    // MEDIDO 2026-11-28: este `++` fazia `g_phase.n` contar CHAMADAS — 2 de
    // prefill + N de decode por turno. Um pedido de 100 tokens com prefill
    // dava `n = 144`, e o `d_layer/n` dividia o trabalho das 36 camadas por
    // 144 em vez de 100. É a mesma classe do §123.4: acumular e dividir por
    // um N que não é o do evento.
    //
    // `d_layer` é acumulado em `forward_next` (decode) e no prefill, mas o
    // caminho do prefill tem o próprio relatório ([prefill], acima), com o
    // próprio denominador. Aqui `n` passa a contar só tokens decodificados.
    return logits;
}

std::vector<float> ForwardEngine::prefill(const std::vector<int>& ids,
                                          int posicoes_totais) {
    if (ids.empty())
        throw std::invalid_argument("ForwardEngine::prefill: empty prompt");
    // O EMBEDDING É A ÚNICA COISA QUE DEPENDE DE `ids`. Todo o resto do
    // prefill trabalha sobre `h` (hidden states) — é por isso que a variante
    // `prefill_hidden` existe: a peça 3 entrega embeddings do encoder de áudio
    // no lugar de tokens de texto, e o caminho depois da primeira camada é
    // exatamente o mesmo.
    const std::vector<float> h0 = embed_ids(ids);
    return prefill_hidden(h0, (int)ids.size(), posicoes_totais);
}

std::vector<float> ForwardEngine::prefill_hidden(const std::vector<float>& h0,
                                                 int n, int posicoes_totais) {
    if (n <= 0 || h0.size() != (size_t)n * (size_t)cfg_.hidden_size)
        throw std::invalid_argument(
            "ForwardEngine::prefill_hidden: hidden tem " +
            std::to_string(h0.size()) + " valores, esperava " +
            std::to_string((size_t)n * (size_t)cfg_.hidden_size));
    reset_cache();

    const int H = cfg_.hidden_size;
    const int kv_out = cfg_.head_dim * cfg_.num_key_value_heads;

    // Persistent caches sized for the whole prompt. forward_next() grows them
    // from here as decode continues.
    //
    // ── RESERVA O DESTINO, NÃO SÓ O PROMPT ────────────────────────────────
    //
    // MEDIDO 2026-11-24, o OOM que matou o serviço duas vezes. Antes daqui,
    // esta linha dimensionava o espelho do K/V no host para `n` (o prompt) e
    // deixava o `forward_next` dobrar o resto: cada dobrada copia o cache
    // inteiro com o antigo e o novo vivos ao mesmo tempo. Para um pedido que
    // chegou a 40.904 posições o pico medido foi 16,85 GiB — 1,5× o destino
    // de 11,23 GiB — sobre um processo que já guardava 7,76 GiB do
    // checkpoint. O kernel registrou a conta:
    //
    //   Killed process (sg-core) anon-rss:20.460.356 kB  (nov 21)
    //   Killed process (sg-core) anon-rss:16.902.500 kB  (nov 23)
    //
    // O destino é CONHECIDO aqui: `serve.cpp` já calcula quanto espaço resta
    // na janela (`espaco_no_contexto`) antes de chamar. Reservar o destino
    // uma vez troca N dobradas por uma alocação e o pico passa a ser o
    // tamanho final. Zero = "o chamador não sabe" -> o comportamento antigo.
    const int alvo = std::max(n, posicoes_totais);
    k_caches_.assign(cfg_.num_hidden_layers, std::vector<float>());
    v_caches_.assign(cfg_.num_hidden_layers, std::vector<float>());
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        k_caches_[(size_t)l].reserve((size_t)alvo * kv_out);
        k_caches_[(size_t)l].resize((size_t)n * kv_out);
        v_caches_[(size_t)l].reserve((size_t)alvo * kv_out);
        v_caches_[(size_t)l].resize((size_t)n * kv_out);
    }

    // Reserve the device-side KV cache for this sequence length. Sizing it here
    // (rather than lazily inside the first attention) keeps the allocation out
    // of any timed decode region and makes an out-of-memory failure happen at
    // prefill, where the caller can still react.
    //
    // Reserve with headroom: a caller that prefills n tokens and then decodes
    // m more would otherwise need a reallocation mid-generation. The margin is
    // capped by max_position_embeddings so a 32k context does not reserve 64k.
    if (gpu_ != nullptr) {
        const int max_pos = cfg_.max_position_embeddings > 0
                            ? cfg_.max_position_embeddings : n;
        const int want = std::min(max_pos, n + std::max(256, n / 2));
        // ── ESTA CHAMADA LIBERAVA O KV DE UMA GERACAO EM CURSO ────────────
        //
        // MEDIDO 2026-11-20, o `double free or corruption (out)` que matava o
        // servidor no PRIMEIRO pedido em modo `device`:
        //
        // `generate()` faz `prefill(...)` e depois `step(...)` num laco. O
        // `prefill` reserva aqui com `want = n + n/2` — para um prompt de 3
        // tokens, 259 posicoes. A primeira camada de `run_layer` entao cresce a
        // reserva para 4096 (o teto que cabe na placa) e o motor segue com
        // `kv_layer_cap = 4096`. No SEGUNDO `prefill` da mesma geracao, esta
        // linha volta a pedir 259; `prepare_kv` responde "nao e' grande o
        // bastante para 4096" e faz `release_kv()`, que LIBERA os 72 cl_mem
        // enquanto a fila ainda tem escritas do `attention_resident` anterior
        // apontando para eles. O driver destroi o heap.
        //
        // A reserva e' MONOTONICA por construcao — `run_layer` so cresce, e
        // `grow()` so cresce. Rebaixar de 4096 para 259 nao devolve nada util:
        // a proxima camada pede 4096 de novo e a liberacao/realocacao sai
        // ainda mais caro. Por isso este parametro nunca e' menor que o atual;
        // `prepare_kv` ja' sai cedo quando a capacidade basta.
        const int alvo = std::max(want, gpu_->kv_capacity());
        gpu_->prepare_kv(alvo, cfg_.num_key_value_heads, cfg_.head_dim,
                         cfg_.num_hidden_layers);
    }

    std::vector<float> h = h0;
    { ScopedTimer _t(g_phase, g_phase.p_pref, g_phase.on);
      for (int layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
          // A CAMADA INTEIRA, para comparar com a soma das fases. A diferenca
          // e' o que NAO esta' instrumentado — e era 77% do prefill (§28).
          ScopedTimer _lc(g_phase, g_phase.p_layer, g_phase.on);
          run_layer(layer, h, n, k_caches_[layer], v_caches_[layer], 0);
          // ── CHECKSUM POR CAMADA, PARA ACHAR DIVERGENCIA (§33) ──────────
          // MEDIDO 2026-11-25: o `prefill` do MESMO input da logits
          // diferentes na 1a e na 2a execucao do processo, com |d|=24.
          // Este dump diz em QUE camada o estado diverge.
          if (std::getenv("WINNEX_HIDDEN_DUMP")) {
              double soma = 0.0; float mx = 0.0f;
              for (float v : h) { soma += (double)v * v; if (std::fabs(v) > mx) mx = std::fabs(v); }
              std::fprintf(stderr, "[hidden] L%02d norma=%.6f max=%.6f\n",
                           layer, std::sqrt(soma), mx);
          }
      }
    }
    ctx_len_ = n;

    std::vector<float> hnorm(H);
    rms_norm(hnorm.data(), h.data() + (size_t)(n - 1) * H, final_norm_.data(),
             1, H, cfg_.rms_norm_eps);
    std::vector<float> logits(cfg_.vocab_size);
    { ScopedTimer _t(g_phase, g_phase.lmh, g_phase.on);
      lm_head_logits(hnorm.data(), logits.data(), 1, H); }
    // (o prefill tem relatório próprio — ver `[prefill]` adiante)
    // ── O PREFILL TEM DE RELATAR, NÃO SÓ ACUMULAR ───────────────────────
    //
    // MEDIDO 2026-11-24: `PhaseTimers` so' imprime no DESTRUTOR, e o sg-core
    // nunca destroi o objeto global — entao os numeros nunca apareciam. Três
    // medicoes minhas foram feitas às cegas por causa disto.
    //
    // Aqui o prefill relata a cada chamada quando o timer esta' ligado. E' o
    // caminho que decide o turno, e sem o numero eu so' tenho o total.
    if (g_phase.on) {
        // ── O TEMPO DESTE PREFILL, NÃO O ACUMULADO (§127.8) ──────────────
        //
        // MEDIDO 2026-11-28: `p_pref` acumula desde `profiling_enable(true)`
        // e o relatório dividia pelo `n` DESTE pedido. O resultado crescia
        // monotonicamente e ficava absurdo:
        //
        //   [prefill]   17 tokens em 158456.7 ms (0.1 tok/s)
        //   [prefill] 1010 tokens em 468790.5 ms (2.2 tok/s)
        //
        // 158 s para 17 tokens não aconteceu — é o acumulado do processo
        // inteiro dividido por 17. É o MESMO defeito que o §123.4 descreveu
        // para o `lm_head` ("o valor de by_tag é acumulado e eu dividia por
        // um N fixo"), que foi corrigido lá e reapareceu aqui.
        //
        // Agora: tira-se a marca antes do prefill e calcula-se a diferença.
        static double p_pref_anterior = 0.0;
        const double pref_deste = g_phase.p_pref - p_pref_anterior;
        p_pref_anterior = g_phase.p_pref;
        const double tot = pref_deste > 0 ? pref_deste : 1;
        // ── AS FASES TAMBÉM SÃO DESTE PREFILL, E NÃO ERAM (§181) ─────────
        //
        // MEDIDO 2026-12-02, no journal com 487 prefills: o `p_pref` foi
        // corrigido acima em 2026-11-28 e as DEZ fases que o relatório soma
        // ficaram cruas. O resultado é pior que um número errado — é um
        // número que parece medido:
        //
        //   [prefill]   19 tokens em 662,2 ms (28,7 tok/s)
        //     soma=6.017.288 de 662  NAO_MEDIDO=-6.016.626 (-908.588%)
        //   [prefill] 1.873 tokens em 15.818,7 ms (118,4 tok/s)
        //     soma=6.032.176 de 15.819 NAO_MEDIDO=-6.016.357 (-38.033%)
        //
        // O `soma` de 6 milhões de "ms" num prefill de 662: é o acumulado
        // desde o `start` do processo, comparado com o tempo de UMA chamada.
        // Os dois relatórios mostram quase o mesmo `proj` (500.577 e 500.577)
        // porque quase nada foi somado entre eles.
        //
        // A correção é a mesma que o `p_pref` já usa: guardar a marca e
        // relatar a diferença. Sem isto, `NAO_MEDIDO` não mede código sem
        // cronômetro — mede a diferença entre dois denominadores, e a
        // pergunta que a coluna existe para responder fica sem resposta.
        //
        // O defeito é o do §123.4 outra vez, e agora na metade que ficou:
        // "o valor de by_tag é acumulado e eu dividia por um N fixo".
        struct MarcasDoPrefill {
            double proj = 0, attn = 0, oproj = 0, mlp = 0, norm = 0, rope = 0,
                   kv = 0, load = 0, kvmem = 0, cpy = 0, lmh = 0;
        };
        static MarcasDoPrefill marca;
        const MarcasDoPrefill agora_m {
            g_phase.p_proj, g_phase.p_attn, g_phase.p_oproj, g_phase.p_mlp,
            g_phase.p_norm, g_phase.p_rope, g_phase.p_kv, g_phase.p_load,
            g_phase.p_kvmem, g_phase.p_cpy, g_phase.lmh};
        // A primeira chamada depois de ligar o timer relata o acumulado desde
        // o `start` — não há marca anterior. Nesse caso o delta é o próprio
        // valor, e isso é honesto: é o que se tem.
        const auto delta = [](double atual, double antes) {
            return atual >= antes ? atual - antes : atual;
        };
        const MarcasDoPrefill d_m{
            delta(agora_m.proj, marca.proj), delta(agora_m.attn, marca.attn),
            delta(agora_m.oproj, marca.oproj), delta(agora_m.mlp, marca.mlp),
            delta(agora_m.norm, marca.norm), delta(agora_m.rope, marca.rope),
            delta(agora_m.kv, marca.kv), delta(agora_m.load, marca.load),
            delta(agora_m.kvmem, marca.kvmem), delta(agora_m.cpy, marca.cpy),
            delta(agora_m.lmh, marca.lmh)};
        marca = agora_m;
        // SOMA EXPLICITA: se as fases nao fecham com o total, o que falta
        // esta' em codigo sem cronometro — e e' isso que se quer saber.
        const double soma = d_m.proj + d_m.attn + d_m.oproj +
                            d_m.mlp + d_m.norm + d_m.rope +
                            d_m.kv + d_m.load + d_m.kvmem +
                            d_m.cpy + d_m.oproj;
        std::fprintf(stderr,
            "[prefill] %d tokens em %.1f ms (%.1f tok/s)\n"
            "  proj=%.0f attn=%.0f oproj=%.0f mlp=%.0f norm=%.0f rope=%.0f "
            "kv=%.0f load=%.0f kvmem=%.0f cpy=%.0f\n"
            "  soma=%.0f de %.0f  NAO_MEDIDO=%.0f (%.0f%%)  lm_head=%.0f\n",
            n, pref_deste, n * 1000.0 / tot,
            d_m.proj, d_m.attn, d_m.oproj, d_m.mlp,
            d_m.norm, d_m.rope, d_m.kv, d_m.load,
            d_m.kvmem, d_m.cpy,
            soma, tot, tot - soma, (tot - soma) * 100.0 / tot, d_m.lmh);
        std::fprintf(stderr, "  fora das camadas: embed=%.0f  lm_head=%.0f\n",
                     g_phase.p_embed, d_m.lmh);
        std::fflush(stderr);
    }
    return logits;
}

std::vector<float> ForwardEngine::step(int token_id) {
    if (ctx_len_ <= 0)
        throw std::logic_error("ForwardEngine::step: call prefill() first");
    if (ctx_len_ >= cfg_.max_position_embeddings && cfg_.max_position_embeddings > 0)
        throw std::out_of_range(
            "ForwardEngine::step: context is full (" +
            std::to_string(cfg_.max_position_embeddings) + " positions)");
    std::vector<float> h = embed_ids({token_id});
    return forward_next(h);
}

std::vector<float> ForwardEngine::forward_next(const std::vector<float>& hidden) {
    const int H = cfg_.hidden_size;
    if ((int)hidden.size() != H) {
        throw std::runtime_error("ForwardEngine::forward_next: hidden must be length H");
    }
    const int kv_out = cfg_.head_dim * cfg_.num_key_value_heads;

    // ── O CRESCIMENTO DO KV NA RAM, UM TOKEN POR VEZ ────────────────────
    //
    // `resize` para `ctx_len_ + 1` a cada token NAO custa um token: o
    // `std::vector` cresce em passos geometricos, dobrando a capacidade. O
    // espaçamento entre reallocacoes dobra tambem -- entao cada uma copia o
    // cache inteiro, e o total copiado para chegar a `n` posicoes e' ~2n. A
    // conta de 11,2 GiB de um caso medido (40.904 posicoes) e' o DESTINO; o
    // que a RAM paga no caminho passa de 20 GiB, mais o antigo e o novo
    // buffer vivos ao mesmo tempo no instante da copia.
    //
    // MEDIDO 2026-11-23: `sg-core` morto por OOM killer, swap de 8 GiB em
    // 100%, com `[sg-core] 35165.0s prompt=2482 saida=38422`.
    //
    // `reserve` ANTES do `resize` reserva o passo inteiro de uma vez, entao o
    // cache e' copiado UMA vez por dobrada -- e nao ha instante em que o vetor
    // antigo e o novo coexistem para alem disso. E' a mesma memoria de destino
    // com metade das copias, sem mudar o resultado.
    for (int layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
        const std::size_t precisa = (std::size_t)(ctx_len_ + 1) * kv_out;
        if (k_caches_[layer].capacity() < precisa) {
            const std::size_t passo = std::max(precisa, k_caches_[layer].capacity() * 2);
            k_caches_[layer].reserve(passo);
            v_caches_[layer].reserve(passo);
        }
        k_caches_[layer].resize(precisa);
        v_caches_[layer].resize(precisa);
    }

    // ── O DECODE REPORTA A CADA TOKEN, E NÃO SÓ NA MORTE ────────────────
    //
    // MEDIDO 2026-11-25: o relatório do decode saía no DESTRUTOR do
    // `PhaseTimers` — e o serviço nunca termina. O número do caminho de
    // PRODUÇÃO (device, KV no host) era invisível: só se via o do harness,
    // que roda sem placa e escolhe outro modo de peso.
    //
    // O prefill já reportava a cada chamada. O decode passa a fazer o mesmo,
    // o que é o que permite medir `attn` contra `mlp` em `device` sem parar
    // o serviço.
    struct RelatoDoDecode {
        bool ativo;
        ~RelatoDoDecode() {
            if (!ativo || g_phase.n == 0) return;
            const double nn = static_cast<double>(g_phase.n);
            const double camadas = static_cast<double>(
                std::max(1, g_phase.camadas_do_modelo));
            const double soma = (g_phase.d_qkv + g_phase.d_oproj +
                                 g_phase.d_attn + g_phase.d_norm +
                                 g_phase.d_kvmem + g_phase.d_rope +
                                 g_phase.d_load + g_phase.d_mlp) /
                                (nn * camadas);
            std::fprintf(stderr,
                "[decode] %d tok | 1 camada=%.3f  fases=%.3f  "
                "NAO_MEDIDO=%.3f ms\n"
                "  attn=%.3f mlp=%.3f (gate=%.3f down=%.3f) qkv=%.3f "
                "oproj=%.3f load=%.3f norm=%.3f kvmem=%.3f rope=%.3f\n"
                "  lm_head=%.2f rms2=%.2f | TOTAL=%.1f ms/token (%.1f tok/s)\n",
                g_phase.n, g_phase.d_uma_camada / nn, soma,
                g_phase.d_uma_camada / nn - soma,
                g_phase.d_attn / (nn * camadas),
                g_phase.d_mlp / (nn * camadas),
                g_phase.d_gate / (nn * camadas),
                g_phase.d_down / (nn * camadas),
                g_phase.d_qkv / (nn * camadas),
                g_phase.d_oproj / (nn * camadas),
                g_phase.d_load / (nn * camadas),
                g_phase.d_norm / (nn * camadas),
                g_phase.d_kvmem / (nn * camadas),
                g_phase.d_rope / (nn * camadas),
                g_phase.lmh / nn, g_phase.rms2 / nn,
                // ── O TOTAL É `d_layer/n`, NÃO `d_uma_camada×36` (§127.3) ──
                //
                // MEDIDO 2026-11-28: `d_layer` soma o tempo das 36 camadas a
                // cada token, e `d_layer/n` é o token inteiro. O `TOTAL` usava
                // esta soma — correto — mas o `k` que abria o bloco usava
                // `d_uma_camada/n`, QUE É SÓ A CAMADA 0. Com `n` contando
                // prefill e continuações (§ abaixo), o `k` e o `TOTAL` saíam
                // de bases diferentes e davam 112,7 ms/token onde `d_layer/n`
                // dava ~35: o mesmo token medido por dois caminhos que não
                // podiam concordar.
                //
                // `d_uma_camada` serve para comparar FASES dentro de uma
                // camada, e não para projetar o total — é o que a doc do
                // campo já dizia.
                (g_phase.d_layer + g_phase.lmh + g_phase.rms2) / nn,
                nn * 1000.0 /
                    std::max(1.0, g_phase.d_layer + g_phase.lmh + g_phase.rms2));
        }
    };
    // ── O RELATÓRIO DE DECODE SAI A CADA 32 TOKENS, E ISSO ESCONDE O TURNO ─
    //
    // MEDIDO 2026-12-02. A condição era `ctx_len_ % 32 == 0` — o relatório sai
    // no token 32, 64, 96… Durante um turno do agente de 1109 tokens isso dá
    // 34 relatórios, o que parece razoável. O problema é OUTRO: o número que
    // cada linha mostra (`g_phase.d_layer / g_phase.n`) é a MÉDIA ACUMULADA
    // desde o `profiling_enable`, não o token atual.
    //
    // Num turno de 8 tokens — os que o demo faz ("A capital do Brasil é
    // Brasília.") — o contexto nunca chega a um múltiplo de 32, e o relatório
    // NÃO SAI. Foi por isso que o journal de um turno de 164 s com
    // `saida=8 tok` não tinha uma única linha de decode: o número que diria
    // onde os 164 s foram gastos não existia.
    //
    // A troca: `n == 1` (o primeiro token de qualquer geração) ou o múltiplo
    // de 32. O primeiro é o que interessa num turno curto, e custa um
    // `fprintf` — o mesmo que o múltiplo de 32 já custa.
    RelatoDoDecode relato{g_phase.on && ctx_len_ > 0 &&
                          (ctx_len_ % 32 == 0 || g_phase.n == 1)};

    // Run a single token through all layers, attending to the full cache.
    std::vector<float> h = hidden;  // [1, H]
    // O RELATÓRIO PRECISA SABER QUANTAS CAMADAS EXISTEM — e `g_phase` é
    // declarado depois do construtor, então o valor entra aqui, onde os dois
    // estão no escopo. Sem ele, `NAO_MEDIDO` compara uma camada com 36.
    g_phase.camadas_do_modelo = cfg_.num_hidden_layers > 0
                                    ? cfg_.num_hidden_layers : 1;
    { ScopedTimer _dl(g_phase, g_phase.d_layer, g_phase.on);
      for (int layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
          // A PRIMEIRA CAMADA TEM CRONÔMETRO PRÓPRIO. Medir as 36 custaria
          // 36 relógios por token para um número que a média das outras já
          // dá; medir UMA é o suficiente para comparar com a soma das fases
          // — que também são por camada, acumuladas 36× por token.
          if (layer == 0 && g_phase.on) {
              ScopedTimer _d1(g_phase, g_phase.d_uma_camada, true);
              run_layer(layer, h, /*seq_len=*/1, k_caches_[layer],
                        v_caches_[layer], ctx_len_);
          } else {
              run_layer(layer, h, /*seq_len=*/1, k_caches_[layer],
                        v_caches_[layer], ctx_len_);
          }
      }
    }
    ++ctx_len_;

    // Final RMSNorm + lm_head → logits for this token.
    std::vector<float> hnorm(H);
    { ScopedTimer _t(g_phase, g_phase.rms2, g_phase.on);
      rms_norm(hnorm.data(), h.data(), final_norm_.data(), 1, H, cfg_.rms_norm_eps); }
    std::vector<float> logits(cfg_.vocab_size);
    { ScopedTimer _t(g_phase, g_phase.lmh, g_phase.on);
      lm_head_logits(hnorm.data(), logits.data(), 1, H); }
    // ── O DECODE TEM DE CONTAR ───────────────────────────────────────────
    //
    // MEDIDO 2026-11-25: sem este incremento o `[phase]` acumulava o prefill
    // MAIS os N steps e dividia por `n = 1`. Entao `attn=223` e `lm_head=603`
    // apareciam rotulados como "por token" quando eram por LOTE de 33
    // chamadas — foi por isso que os numeros do decode nunca fizeram sentido
    // e o gargalo do decode nunca foi medido.
    ++g_phase.n;
    return logits;
}

std::vector<int> ForwardEngine::generate(const std::vector<float>& h_prompt,
                                         int max_new_tokens, int eos_id) {
    if ((int)h_prompt.size() != cfg_.hidden_size) {
        throw std::runtime_error("ForwardEngine::generate: h_prompt must be length H");
    }
    reset_cache();
    std::vector<int> out;
    out.reserve(max_new_tokens);

    // Decode token-by-token. The first hidden state is the prompt embedding
    // (from the X-factor); subsequent hidden states are embed_tokens[prev].
    std::vector<float> h = h_prompt;
    for (int step = 0; step < max_new_tokens; ++step) {
        std::vector<float> logits = forward_next(h);
        int tid = argmax(logits);
        if (tid < 0) break;
        out.push_back(tid);
        if (eos_id >= 0 && tid == eos_id) break;
        // Next hidden state = embed_tokens[tid] (tied lm_head).
        h.assign(cfg_.hidden_size, 0.0f);
        lm_head_row(tid, h.data());
    }
    return out;
}

int ForwardEngine::argmax(const std::vector<float>& logits) {
    if (logits.empty()) return -1;
    int best = 0;
    for (size_t i = 1; i < logits.size(); ++i) if (logits[i] > logits[best]) best = (int)i;
    return best;
}

} // namespace winnex_nano
