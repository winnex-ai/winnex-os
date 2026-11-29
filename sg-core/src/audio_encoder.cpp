// audio_encoder.cpp — o encoder de áudio do Qwen3-ASR (peça 3, §113).
//
// A ESPECIFICAÇÃO NÃO FOI SUPOSTA. Ela vem do grafo do llama.cpp vendorizado,
// lido tensor por tensor e linha por linha antes de escrever qualquer coisa:
//
//   geometria     mtmd/models/qwen3a.cpp:44   [OW=13, OH=16, OC=480, n_chunks]
//   achatamento   qwen3a.cpp:44-49            c*16 + f, [OW,OH,OC] -> [OH,OC,OW]
//   posição       qwen3a.cpp:60-70            pos[0:13] repetido por chunk
//   bloco         mtmd-graph.cpp:107-330      ln1 -> attn -> +res -> ln2 -> ffn
//   ativação      qwen3a.cpp:72               GGML_GELU_ERF
//   normalização  qwen3a.cpp:72               NORM_TYPE_NORMAL (LayerNorm)
//   avgpool       mtmd-model.h:1358           qwen3a NÃO está na lista
//
// AS SEIS DIFERENÇAS QUE FALHAM EM SILÊNCIO (§113.13): LayerNorm não RMSNorm,
// GELU-ERF não SiLU, bias em todas as projeções, posição aditiva que reseta por
// chunk, FFN up→down sem gate, e ausência de RoPE e de máscara causal. Errar
// qualquer uma dá um modelo que carrega, responde, e responde pior.

#include "winnex_nano/audio_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "winnex_nano/tensor_ops.hpp"

namespace winnex_nano {

namespace {

// Um tensor 2D lido do GGUF, na ordem [out][in] (a do safetensors).
struct Matriz {
    int linhas = 0, colunas = 0;
    std::vector<float> dados;
};

Matriz ler_matriz(const Gguf& g, const std::string& nome) {
    if (!g.has(nome)) {
        throw std::runtime_error("AudioEncoder: tensor ausente '" + nome + "'");
    }
    const auto s = g.shape(nome);
    if (s.size() != 2) {
        throw std::runtime_error("AudioEncoder: '" + nome + "' nao e' 2D");
    }
    Matriz m;
    m.linhas = (int)s[0];
    m.colunas = (int)s[1];
    m.dados = g.to_float(nome);
    if ((size_t)m.linhas * (size_t)m.colunas != m.dados.size()) {
        throw std::runtime_error("AudioEncoder: '" + nome + "' com " +
                                 std::to_string(m.dados.size()) + " valores para " +
                                 std::to_string(m.linhas) + "x" + std::to_string(m.colunas));
    }
    return m;
}

std::vector<float> ler_vetor(const Gguf& g, const std::string& nome) {
    if (!g.has(nome)) {
        throw std::runtime_error("AudioEncoder: tensor ausente '" + nome + "'");
    }
    return g.to_float(nome);
}

// y[linhas][saida] = x[linhas][entrada] · W^T + b
//
// `W` está em [saida][entrada] (a ordem que `Gguf::to_float` devolve), então
// cada linha de saída é um produto escalar com a coluna de x. É o mesmo padrão
// do `dense_matmul`, mas com bias — o texto não tem bias e o ViT tem em tudo.
void projetar(const float* x, int linhas, const Matriz& w, const std::vector<float>* b,
              float* y) {
    if (w.colunas != (int)0 && false) return;   // guarda morta; ver assert abaixo
    for (int i = 0; i < linhas; ++i) {
        const float* xi = x + (size_t)i * (size_t)w.colunas;
        float* yi = y + (size_t)i * (size_t)w.linhas;
        for (int o = 0; o < w.linhas; ++o) {
            const float* wo = w.dados.data() + (size_t)o * (size_t)w.colunas;
            float s = b ? (*b)[(size_t)o] : 0.0f;
            for (int k = 0; k < w.colunas; ++k) s += xi[k] * wo[k];
            yi[o] = s;
        }
    }
}

}  // namespace

// ── ConfigAudio ───────────────────────────────────────────────────────────
ConfigAudio ConfigAudio::do_mmproj(const Gguf& g) {
    ConfigAudio c;

    auto exigir = [&](const char* chave) -> const GgufValor* {
        const GgufValor* v = g.valor(chave);
        if (v == nullptr) {
            // Um default silencioso aqui muda a arquitetura e não falha. O erro
            // com o nome da chave é o que torna o problema legível.
            throw std::runtime_error(std::string("AudioEncoder: metadado ausente '") +
                                     chave + "' — o arquivo nao e' um mmproj de audio?");
        }
        return v;
    };

    c.n_mel_bins    = (int)exigir("clip.audio.num_mel_bins")->como_int("clip.audio.num_mel_bins");
    c.hidden        = (int)exigir("clip.audio.embedding_length")->como_int("clip.audio.embedding_length");
    c.n_camadas     = (int)exigir("clip.audio.block_count")->como_int("clip.audio.block_count");
    c.n_cabecas     = (int)exigir("clip.audio.attention.head_count")->como_int("clip.audio.attention.head_count");
    c.ffn           = (int)exigir("clip.audio.feed_forward_length")->como_int("clip.audio.feed_forward_length");
    c.dim_projecao  = (int)exigir("clip.audio.projection_dim")->como_int("clip.audio.projection_dim");
    c.eps_norm      = (float)exigir("clip.audio.attention.layer_norm_epsilon")
                          ->como_float("clip.audio.attention.layer_norm_epsilon");

    // Os dois que não têm metadado próprio: saem do formato dos tensores.
    // `a.conv2d.N.weight` é 4D ([C_out, C_in, kH, kW]), não 2D — por isso a
    // leitura é por `shape()` e não pelo `ler_matriz`, que exige 2D. O primeiro
    // teste do encoder bateu exatamente aqui: "a.conv2d.2.weight nao e' 2D".
    const auto s_conv = g.shape("a.conv2d.2.weight");
    if (s_conv.size() != 4) {
        throw std::runtime_error("AudioEncoder: a.conv2d.2.weight nao e' 4D");
    }
    c.n_conv_canais = (int)s_conv[0];

    const auto s_pos = g.shape("a.position_embd.weight");
    if (s_pos.size() != 2) {
        throw std::runtime_error("AudioEncoder: a.position_embd.weight nao e' 2D");
    }
    c.max_posicoes = (int)s_pos[0];

    if (c.hidden % c.n_cabecas != 0) {
        throw std::runtime_error("AudioEncoder: hidden " + std::to_string(c.hidden) +
                                 " nao e' divisivel por " + std::to_string(c.n_cabecas) +
                                 " cabecas");
    }
    return c;
}

// ── Carregamento ──────────────────────────────────────────────────────────
void AudioEncoder::carregar(const Gguf& g, int camada, Bloco& b) {
    const std::string P = "a.blk." + std::to_string(camada) + ".";
    b.ln1_w  = ler_vetor(g, P + "ln1.weight");
    b.ln1_b  = ler_vetor(g, P + "ln1.bias");
    b.q_w    = ler_matriz(g, P + "attn_q.weight").dados;
    b.q_b    = ler_vetor(g, P + "attn_q.bias");
    b.k_w    = ler_matriz(g, P + "attn_k.weight").dados;
    b.k_b    = ler_vetor(g, P + "attn_k.bias");
    b.v_w    = ler_matriz(g, P + "attn_v.weight").dados;
    b.v_b    = ler_vetor(g, P + "attn_v.bias");
    // NOME: `attn_out`, não `attn_output` (§113.8 — o primeiro nome que eu
    // supus não existia no arquivo).
    b.o_w    = ler_matriz(g, P + "attn_out.weight").dados;
    b.o_b    = ler_vetor(g, P + "attn_out.bias");
    b.ln2_w  = ler_vetor(g, P + "ln2.weight");
    b.ln2_b  = ler_vetor(g, P + "ln2.bias");
    b.up_w   = ler_matriz(g, P + "ffn_up.weight").dados;
    b.up_b   = ler_vetor(g, P + "ffn_up.bias");
    b.down_w = ler_matriz(g, P + "ffn_down.weight").dados;
    b.down_b = ler_vetor(g, P + "ffn_down.bias");
}

AudioEncoder::AudioEncoder(const Gguf& mmproj, ConfigAudio cfg) : cfg_(cfg) {
    // Sanidade do config contra os tensores: um config lido de outro modelo
    // produziria matrizes com forma incompatível, e o erro apareceria no meio
    // do forward em vez de aqui.
    const Matriz pos = ler_matriz(mmproj, "a.position_embd.weight");
    if (pos.linhas < cfg_.max_posicoes) {
        throw std::runtime_error("AudioEncoder: a.position_embd tem " +
                                 std::to_string(pos.linhas) + " posicoes, o config pede " +
                                 std::to_string(cfg_.max_posicoes));
    }

    // OS PESOS DE CONV SÃO 4D ([C_out, C_in, kH, kW]), não 2D. O `conv2d` os
    // recebe como vetor achatado na ordem [C_out][C_in][kH][kW] — que é
    // exatamente a ordem de `Gguf::to_float`, sem permuta. Passar pelo
    // `ler_matriz` (que exige 2D) foi o erro que os dois primeiros testes
    // pegaram, primeiro no .2 e depois no .1.
    conv1_w = ler_vetor(mmproj, "a.conv2d.1.weight");
    conv1_b = ler_vetor(mmproj, "a.conv2d.1.bias");
    conv2_w = ler_vetor(mmproj, "a.conv2d.2.weight");
    conv2_b = ler_vetor(mmproj, "a.conv2d.2.bias");
    conv3_w = ler_vetor(mmproj, "a.conv2d.3.weight");
    conv3_b = ler_vetor(mmproj, "a.conv2d.3.bias");
    conv_out_w = ler_matriz(mmproj, "a.conv_out.weight").dados;

    posicao  = pos.dados;
    post_ln_w = ler_vetor(mmproj, "a.post_ln.weight");
    post_ln_b = ler_vetor(mmproj, "a.post_ln.bias");

    proj_w = ler_matriz(mmproj, "mm.a.mlp.1.weight").dados;
    proj_b = ler_vetor(mmproj, "mm.a.mlp.1.bias");
    proj_w2 = ler_matriz(mmproj, "mm.a.mlp.2.weight").dados;
    proj_b2 = ler_vetor(mmproj, "mm.a.mlp.2.bias");

    pesos_.resize((size_t)cfg_.n_camadas);
    for (int i = 0; i < cfg_.n_camadas; ++i) carregar(mmproj, i, pesos_[(size_t)i]);
}

// ── O forward ─────────────────────────────────────────────────────────────
std::vector<float> AudioEncoder::codificar(const std::vector<float>& mel, int quadros) const {
    const int nM = cfg_.n_mel_bins;
    if (mel.size() != (size_t)nM * (size_t)quadros) {
        throw std::runtime_error("AudioEncoder: mel com " + std::to_string(mel.size()) +
                                 " valores, esperava " + std::to_string(nM) + "x" +
                                 std::to_string(quadros));
    }

    // ── 1. TRÊS CONV 3×3 STRIDE 2 + GELU ─────────────────────────────────
    //
    // A geometria, conferida contra o comentário do grafo:
    //     mel   128 -> 64 -> 32 -> 16      (OH)
    //     tempo 100 -> 50 -> 25 -> 13      (OW, ceil)
    //
    // ── O CONV RODA POR CHUNK, NÃO SOBRE O MAPA INTEIRO ──────────────────
    //
    // DEFEITO QUE O SMOKE TEST PEGOU (§113.19): eu rodei os três conv sobre
    // `[1, 128, quadros]` de uma vez. Para 200 quadros isso dá W = 200 -> 100
    // -> 50 -> 25, e 25 tokens em vez de 26 (2 chunks × 13). A conta "100 ->
    // 50 -> 25 -> 13" só vale DENTRO de um chunk.
    //
    // O grafo do llama.cpp faz isso explicitamente: `ggml_view_4d` recorta a
    // entrada em `[chunk_size, n_mel, 1, n_chunks]` antes da primeira conv
    // (qwen3a.cpp:18-24), e as três conv rodam em lote sobre esse eixo. Ou
    // seja: cada 100 quadros é um exemplo independente, e a saída de cada um
    // são 13 tokens.
    const int tam_chunk = 100;
    const int n_chunks = quadros / tam_chunk;
    if (n_chunks <= 0) {
        throw std::runtime_error("AudioEncoder: " + std::to_string(quadros) +
                                 " quadros mel nao formam um chunk de 100");
    }

    // ── O ViT VE TODOS OS TOKENS DE UMA VEZ (§116.58) ───────────────────
    //
    // DEFEITO ENCONTRADO POR LEITURA DO GRAFO: eu rodava o ViT POR CHUNK (13
    // tokens, 3 vezes). O grafo faz outra coisa — `reshape_2d(7680,
    // OW*n_chunks)` (qwen3a.cpp:48-49) colapsa os chunks numa sequência única
    // de 39 tokens, e `build_vit(inp, n_pos = 13*n_chunks)` roda a ATENÇÃO
    // sobre os 39. A atenção é o único componente que cruza chunks.
    //
    // Com a atenção por chunk, cada token enxerga 1/3 do áudio. É exatamente
    // o sintoma medido: o modelo "ouve" algo, mas não o suficiente para
    // identificar o idioma.
    const int n_total = n_chunks * 13;
    std::vector<float> X_total((size_t)n_total * (size_t)cfg_.hidden);

    for (int chunk = 0; chunk < n_chunks; ++chunk) {
        // Recorta o chunk: as bandas mel inteiras, 100 quadros de tempo.
        std::vector<float> atual((size_t)nM * (size_t)tam_chunk);
        for (int m = 0; m < nM; ++m) {
            const float* src = mel.data() + (size_t)m * (size_t)quadros +
                               (size_t)chunk * (size_t)tam_chunk;
            std::memcpy(atual.data() + (size_t)m * (size_t)tam_chunk, src,
                        (size_t)tam_chunk * sizeof(float));
        }
        int C = 1, H = nM, W = tam_chunk;

        auto conv_gelu = [&](const std::vector<float>& w, const std::vector<float>& b, int c_out) {
            const int Ho = (H + 2 * 1 - 3) / 2 + 1;
            const int Wo = (W + 2 * 1 - 3) / 2 + 1;
            std::vector<float> y = conv2d(atual.data(), C, H, W, w, c_out, 3, 3, 2, 1, &b);
            if (y.empty()) {
                throw std::runtime_error("AudioEncoder: conv2d falhou em " +
                                         std::to_string(C) + "x" + std::to_string(H) + "x" +
                                         std::to_string(W) + " -> " + std::to_string(c_out));
            }
            gelu_erf_inplace(y.data(), (int)y.size());
            atual = std::move(y);
            C = c_out;
            H = Ho;
            W = Wo;
        };

        conv_gelu(conv1_w, conv1_b, cfg_.n_conv_canais);
        conv_gelu(conv2_w, conv2_b, cfg_.n_conv_canais);
        conv_gelu(conv3_w, conv3_b, cfg_.n_conv_canais);

    // ── 2. O ACHATAMENTO: DUAS ORDENS POSSÍVEIS, E O TEXTO DECIDE ────────
    //
    // O grafo faz permute(2,0,1,3) sobre [OW,OH,OC,N], o que dá [OH,OC,OW,N],
    // e achata OH*OC. A QUESTÃO é qual eixo varia mais rápido no índice
    // linear k de 0..7679:
    //
    //   ORDEM A (o comentário do grafo: "h+16*c = c*16+f")
    //       k = c*OH + f      c percorre devagar, f (banda mel) rápido
    //
    //   ORDEM B (a memória do ggml: nb[0]=strides[OH], nb[1]=strides[OC])
    //       k = f*OC + c      f percorre devagar, c (canal) rápido
    //
    // Os dois testes estatísticos do §116.26 e §116.29 NÃO separaram as duas
    // — os pesos em Q8_0 não têm vizinhança correlacionada. O instrumento que
    // decide é o produto: só uma das ordens produz português a partir de fala
    // em português. `WINNEX_ASR_ORDEM=B` troca sem recompilar.
    const int n_tokens = W;                  // 13 por chunk
    if (H != 16 || W != 13 || C != cfg_.n_conv_canais) {
        throw std::runtime_error("AudioEncoder: geometria inesperada C=" +
                                 std::to_string(C) + " H=" + std::to_string(H) +
                                 " W=" + std::to_string(W) +
                                 " (esperado C=480 H=16 W=13)");
    }

        const char* ord_env = std::getenv("WINNEX_ASR_ORDEM");
        const bool ordem_b = (ord_env != nullptr && (ord_env[0] == 'B' || ord_env[0] == 'b'));

        // Matriz [OH*OC, n_tokens] na ordem escolhida.
        std::vector<float> parches((size_t)(H * C) * (size_t)n_tokens);
        for (int c = 0; c < C; ++c) {
            for (int f = 0; f < H; ++f) {
                const int linha = ordem_b ? (f * C + c) : (c * H + f);
                for (int t = 0; t < n_tokens; ++t) {
                    parches[(size_t)linha * (size_t)n_tokens + (size_t)t] =
                        atual[((size_t)c * (size_t)H + (size_t)f) * (size_t)n_tokens + (size_t)t];
                }
            }
        }

        // conv_out: [896, 7680] · [7680, n_tokens] -> [896, n_tokens]
        Matriz cov;
        cov.linhas = cfg_.hidden;
        cov.colunas = H * C;
        cov.dados = conv_out_w;

        std::vector<float> oculto((size_t)cfg_.hidden * (size_t)n_tokens);
        for (int o = 0; o < cfg_.hidden; ++o) {
            const float* wo = cov.dados.data() + (size_t)o * (size_t)cov.colunas;
            for (int t = 0; t < n_tokens; ++t) {
                float s = 0.0f;
                for (int k = 0; k < cov.colunas; ++k) {
                    s += wo[k] * parches[(size_t)k * (size_t)n_tokens + (size_t)t];
                }
                oculto[(size_t)o * (size_t)n_tokens + (size_t)t] = s;
            }
        }

        // Reorganiza para [token][hidden] e soma a POSIÇÃO.
        //
        // POSIÇÃO: pos[0:13] SOMADO, E RESETA POR CHUNK. Não é RoPE e não é
        // sequencial: o grafo usa `position_embeddings[0:13]` repetido por
        // chunk ("position indices reset 0..12 per chunk, not sequential
        // across chunks", qwen3a.cpp:60-70). A tabela tem 1500 linhas e o
        // qwen3a usa 13.
        std::vector<float> X((size_t)n_tokens * (size_t)cfg_.hidden);
        for (int t = 0; t < n_tokens; ++t) {
            const float* p = posicao.data() + (size_t)t * (size_t)cfg_.hidden;
            float* xt = X.data() + (size_t)t * (size_t)cfg_.hidden;
            for (int o = 0; o < cfg_.hidden; ++o) {
                xt[o] = oculto[(size_t)o * (size_t)n_tokens + (size_t)t] + p[o];
            }
        }

        // Copia os 13 tokens do chunk para a sequência total. A POSIÇÃO é
        // somada aqui, e reinicia a cada chunk — é o que o grafo faz com
        // `ggml_repeat(pos[0:13])`.
        std::memcpy(X_total.data() + (size_t)(chunk * 13) * (size_t)cfg_.hidden,
                    X.data(), (size_t)13 * (size_t)cfg_.hidden * sizeof(float));
    }   // fim do laço de chunks

    // ── 4. OS 18 BLOCOS, SOBRE OS 39 TOKENS ──────────────────────────────
    {
        const int n_tokens = n_total;
        std::vector<float>& X = X_total;
        //
        // A ordem, do `build_vit` (mtmd-graph.cpp:107-330), sem pre_ln no
        // qwen3a:
        //   ln1 -> attn -> +residual -> ln2 -> ffn(gelu_erf) -> +residual
        const int D = cfg_.hidden;
        const int cab = cfg_.n_cabecas;
        const int dh = D / cab;
        const float escala = 1.0f / std::sqrt((float)dh);

        std::vector<float> norm((size_t)n_tokens * (size_t)D);
        std::vector<float> Q((size_t)n_tokens * (size_t)D);
        std::vector<float> K((size_t)n_tokens * (size_t)D);
        std::vector<float> V((size_t)n_tokens * (size_t)D);
        std::vector<float> att((size_t)n_tokens * (size_t)D);
        std::vector<float> proj((size_t)n_tokens * (size_t)D);
        std::vector<float> meio((size_t)n_tokens * (size_t)cfg_.ffn);
        std::vector<float> pontuacoes((size_t)n_tokens * (size_t)n_tokens);

        for (int l = 0; l < cfg_.n_camadas; ++l) {
            const Bloco& B = pesos_[(size_t)l];

            // ln1
            layer_norm(norm.data(), X.data(), B.ln1_w.data(), B.ln1_b.data(),
                       n_tokens, D, cfg_.eps_norm);

            // q, k, v — cada um com bias
            Matriz Wq{D, D, B.q_w};
            Matriz Wk{D, D, B.k_w};
            Matriz Wv{D, D, B.v_w};
            projetar(norm.data(), n_tokens, Wq, &B.q_b, Q.data());
            projetar(norm.data(), n_tokens, Wk, &B.k_b, K.data());
            projetar(norm.data(), n_tokens, Wv, &B.v_b, V.data());

            // ATENÇÃO TOTAL: sem máscara, sem cache, sem RoPE.
            for (int h = 0; h < cab; ++h) {
                for (int q = 0; q < n_tokens; ++q) {
                    const float* qh = Q.data() + (size_t)q * (size_t)D + (size_t)h * (size_t)dh;
                    for (int k = 0; k < n_tokens; ++k) {
                        const float* kh = K.data() + (size_t)k * (size_t)D + (size_t)h * (size_t)dh;
                        float s = 0.0f;
                        for (int j = 0; j < dh; ++j) s += qh[j] * kh[j];
                        pontuacoes[(size_t)q * (size_t)n_tokens + (size_t)k] = s * escala;
                    }
                }
                softmax_linhas(pontuacoes.data(), n_tokens, n_tokens);
                for (int q = 0; q < n_tokens; ++q) {
                    float* oh = att.data() + (size_t)q * (size_t)D + (size_t)h * (size_t)dh;
                    for (int j = 0; j < dh; ++j) oh[j] = 0.0f;
                    for (int k = 0; k < n_tokens; ++k) {
                        const float wg = pontuacoes[(size_t)q * (size_t)n_tokens + (size_t)k];
                        if (wg == 0.0f) continue;
                        const float* vh = V.data() + (size_t)k * (size_t)D + (size_t)h * (size_t)dh;
                        for (int j = 0; j < dh; ++j) oh[j] += wg * vh[j];
                    }
                }
            }

            // out projection + residual 1
            Matriz Wo{D, D, B.o_w};
            projetar(att.data(), n_tokens, Wo, &B.o_b, proj.data());
            for (size_t i = 0; i < X.size(); ++i) X[i] += proj[i];

            // ln2
            layer_norm(norm.data(), X.data(), B.ln2_w.data(), B.ln2_b.data(),
                       n_tokens, D, cfg_.eps_norm);

            // ffn up -> gelu_erf -> down, e residual 2
            Matriz Wup{cfg_.ffn, D, B.up_w};
            Matriz Wdown{D, cfg_.ffn, B.down_w};
            projetar(norm.data(), n_tokens, Wup, &B.up_b, meio.data());
            gelu_erf_inplace(meio.data(), (int)meio.size());
            projetar(meio.data(), n_tokens, Wdown, &B.down_b, proj.data());
            for (size_t i = 0; i < X.size(); ++i) X[i] += proj[i];
        }

        // ── 5. POST_LN E PROJEÇÃO PARA O LLM ─────────────────────────────
        layer_norm(norm.data(), X.data(), post_ln_w.data(), post_ln_b.data(),
                   n_tokens, D, cfg_.eps_norm);

        Matriz W1{D, D, proj_w};
        std::vector<float> p1((size_t)n_tokens * (size_t)D);
        projetar(norm.data(), n_tokens, W1, &proj_b, p1.data());
        gelu_erf_inplace(p1.data(), (int)p1.size());

        // mm.a.mlp.2: [1024, 896] -> a dimensão do LLM.
        //
        // O BIAS EXISTE E É FÁCIL DE ESQUECER: `mm.a.mlp.2.bias [1024]` está
        // no arquivo (§113.8), e o `build_ffn` do grafo o passa como
        // `mm_2_b` (qwen3a.cpp:79-84). Um bias a menos não falha — desloca
        // todos os 1024 valores por uma constante.
        Matriz W2{cfg_.dim_projecao, D, proj_w2};
        std::vector<float> saida((size_t)n_tokens * (size_t)cfg_.dim_projecao);
        projetar(p1.data(), n_tokens, W2, &proj_b2, saida.data());

        // A saída é a sequência inteira: 13*n_chunks tokens de `dim_projecao`.
        return saida;
    }
}

}  // namespace winnex_nano
