// asr.cpp — a rota de áudio do sg-core: WAV -> texto, sem llama.cpp.
//
// ── POR QUE ESTE ARQUIVO EXISTE (§140) ──────────────────────────────────
// O `audio_encoder.cpp` tem 458 linhas, compila, e NINGUÉM O CHAMA. Medido
// 2026-11-29: `grep -rn "AudioEncoder" sg-core/src/*.cpp`, fora do próprio
// arquivo, devolve vazio. O caminho completo existe num programa de /tmp
// (`asr_loop.cpp`, 120 linhas) que junta as peças medidas nos §113-§115 —
// e um programa em /tmp não é uma rota.
//
// Este arquivo é a fiação. Ele NÃO corrige a transcrição: o §118.1 mediu
// 1 de 9 palavras certas, e o defeito está no encoder de áudio (§116.33).
// O que ele faz é tornar o caminho MEDÍVEL com a mesma entrada do
// llama-server — o que quatro instrumentos tentaram e não conseguiram
// (§116.30), porque comparar exigia dois programas com dois formatos.
//
// ── OS NÚMEROS DE ENTRADA, do §113 ─────────────────────────────────────
//   sample_rate 16000 · n_fft 400 · hop 160 · mel 128 · fmin 0 · fmax 8000
//   escala SLANEY · log10 · normalização Whisper global (max−8, +4, /4)
#include "winnex_nano/asr.hpp"

#include "winnex_nano/audio_encoder.hpp"
#include "winnex_nano/bpe.hpp"
#include "winnex_nano/forward.hpp"
#include "winnex_nano/gguf.hpp"
#include "winnex_nano/tensor_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace winnex_nano {

namespace {

// ── WAV: SÓ O QUE SE USA, E COM O ERRO NOMEADO ─────────────────────────
//
// O parser é pequeno porque o formato que chega aqui é o que o `_para_wav` do
// gateway produz: PCM, 16 bits. Um WAV de 24 bits ou não-PCM é recusado COM O
// MOTIVO em vez de ser lido errado — ler errado produziria um mel plausível e
// uma transcrição pior, que é o defeito desta peça já.
struct Wav {
    std::vector<float> pcm;   // mono, normalizado para [-1, 1]
    int taxa = 0;
    std::string erro;
};

uint32_t le_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}
uint16_t le_u16(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

Wav ler_wav(const std::string& caminho) {
    Wav w;
    std::ifstream f(caminho, std::ios::binary);
    if (!f) { w.erro = "nao abriu " + caminho; return w; }
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)),
                           std::istreambuf_iterator<char>());
    if (b.size() < 44 || std::memcmp(b.data(), "RIFF", 4) != 0 ||
        std::memcmp(b.data() + 8, "WAVE", 4) != 0) {
        w.erro = "nao e' RIFF/WAVE";
        return w;
    }

    int canais = 0, bits = 0, formato = 0;
    std::size_t pos_dados = 0, tam_dados = 0;
    // Varre os chunks em vez de assumir o layout de 44 bytes: um WAV com
    // `LIST` antes de `data` é comum, e o offset fixo leria o cabeçalho.
    for (std::size_t i = 12; i + 8 <= b.size();) {
        const char* id = reinterpret_cast<const char*>(b.data() + i);
        const uint32_t sz = le_u32(b.data() + i + 4);
        if (std::memcmp(id, "fmt ", 4) == 0 && i + 24 <= b.size()) {
            formato = le_u16(b.data() + i + 8);
            canais  = le_u16(b.data() + i + 10);
            w.taxa  = (int)le_u32(b.data() + i + 12);
            bits    = le_u16(b.data() + i + 22);
        } else if (std::memcmp(id, "data", 4) == 0) {
            pos_dados = i + 8;
            tam_dados = std::min<std::size_t>(sz, b.size() - pos_dados);
        }
        i += 8 + (std::size_t)sz + (sz & 1);
    }

    if (formato != 1) {
        w.erro = "WAV nao-PCM (formato " + std::to_string(formato) + ")";
        return w;
    }
    if (bits != 16) { w.erro = "WAV de " + std::to_string(bits) + " bits; so 16"; return w; }
    if (canais < 1) { w.erro = "WAV sem canais"; return w; }
    if (tam_dados == 0) { w.erro = "WAV sem chunk `data`"; return w; }

    const std::size_t n_am = tam_dados / 2 / (std::size_t)canais;
    w.pcm.resize(n_am);
    for (std::size_t i = 0; i < n_am; ++i) {
        // Estéreo vira mono pela média: descartar um canal perderia metade do
        // sinal, e o ASR espera a soma do que foi gravado.
        int acc = 0;
        for (int c = 0; c < canais; ++c) {
            const std::size_t off =
                pos_dados + (i * (std::size_t)canais + (std::size_t)c) * 2;
            acc += (int)(int16_t)le_u16(b.data() + off);
        }
        w.pcm[i] = (float)acc / (float)canais / 32768.0f;
    }
    return w;
}

}  // namespace

// Tudo o que exige o cabeçalho completo vive aqui — ver `asr.hpp`.
struct AsrPronto::Interno {
    std::unique_ptr<Gguf> mmproj, llm;
    std::unique_ptr<PesosGguf> pesos;
    ConfigAudio cfg_audio{};
    ModelConfig cfg{};
    std::unique_ptr<AudioEncoder> enc;
    std::unique_ptr<ForwardEngine> motor;
};

AsrPronto::AsrPronto() = default;
AsrPronto::~AsrPronto() = default;
AsrPronto::AsrPronto(AsrPronto&&) noexcept = default;
AsrPronto& AsrPronto::operator=(AsrPronto&&) noexcept = default;

bool AsrPronto::carregar(const std::string& llm_gguf, const std::string& mmproj,
                         const std::string& tokenizer_json,
                         const std::string& config_json, std::string* erro) {
    auto falha = [&](const std::string& m) {
        if (erro) *erro = m;
        return false;
    };
    try {
        in_ = std::make_unique<Interno>();
        in_->mmproj = std::make_unique<Gguf>(mmproj);
        in_->cfg_audio = ConfigAudio::do_mmproj(*in_->mmproj);
        in_->enc = std::make_unique<AudioEncoder>(*in_->mmproj, in_->cfg_audio);

        in_->llm = std::make_unique<Gguf>(llm_gguf);
        in_->pesos = std::make_unique<PesosGguf>(*in_->llm);
        in_->cfg = load_config(config_json);
        in_->motor = std::make_unique<ForwardEngine>(in_->cfg, *in_->pesos);

        bpe_ = std::make_unique<Bpe>();
        // O TOKENIZADOR É JSON, como os pesos são safetensors/wnxf (§141).
        //
        // Eu tinha acrescentado leitura do vocab de dentro do GGUF; revertido,
        // porque este caminho não deve depender do formato que a árvore existe
        // para eliminar (§121). Um modelo cujo tokenizador só vive em GGUF
        // NÃO é servível aqui — limitação declarada, não contornada.
        if (!bpe_->load(tokenizer_json))
            return falha("tokenizer: " + bpe_->last_error());

        // Os três tokens especiais vêm do TOKENIZADOR, não de constantes
        // mágicas: um tokenizador diferente teria outros ids, e o prompt
        // deixaria de ser o prompt sem que nada falhasse.
        auto um = [&](const char* s, int padrao) {
            const auto v = bpe_->encode_special(s);
            return v.empty() ? padrao : v[0];
        };
        tok_pad_ = um("<|audio_pad|>", 151676);
        tok_fim_ = um("<|im_end|>",    151645);
        tok_eos_ = um("<|endoftext|>", 151643);

        dim_projecao_ = in_->cfg_audio.dim_projecao;
        hidden_ = in_->cfg.hidden_size;
        if (dim_projecao_ <= 0 || hidden_ <= 0)
            return falha("config sem dim_projecao/hidden_size");
        return true;
    } catch (const std::exception& e) {
        in_.reset();
        return falha(e.what());
    }
}

std::string AsrPronto::transcrever(const std::string& wav, std::string* erro) const {
    auto falha = [&](const std::string& m) {
        if (erro) *erro = m;
        return std::string();
    };
    if (!in_ || !in_->motor) return falha("ASR nao carregado");

    const Wav w = ler_wav(wav);
    if (!w.erro.empty()) return falha(w.erro);
    if (w.taxa != 16000)
        return falha("WAV a " + std::to_string(w.taxa) +
                     " Hz; o encoder exige 16000 (o gateway converte antes)");
    if (w.pcm.size() < 1600) return falha("audio curto demais (< 0,1 s)");

    // ── 1. O MEL, com os números do §113 ─────────────────────────────────
    int quadros = 0;
    const auto mag = stft_magnitude(w.pcm.data(), (int)w.pcm.size(), 400, 160, &quadros);
    const auto banco = mel_filterbank(128, 400, 16000, 0.0f, -1.0f);
    auto mel = mel_log(mag, quadros, banco, 128, 201);

    // A normalização Whisper é GLOBAL — precisa do máximo de TODOS os quadros.
    // Fazer por quadro daria um resultado que "funciona" e corta o sinal
    // (§112.10 registra o caso).
    float mmax = -1e30f;
    for (float v : mel) mmax = std::max(mmax, v);
    mmax -= 8.0f;
    for (float& v : mel) v = (std::max(v, mmax) + 4.0f) / 4.0f;

    // O encoder começa com conv de stride e pooling 4×4 três vezes: ele quer
    // múltiplos de 100 quadros. O resto é descartado — é o que o llama-server
    // também faz, e é o que permite comparar os dois com a mesma entrada.
    const int quadros_enc = (quadros / 100) * 100;
    if (quadros_enc <= 0)
        return falha("audio curto: " + std::to_string(quadros) + " quadros mel (minimo 100)");

    std::vector<float> mel_enc((std::size_t)128 * (std::size_t)quadros_enc);
    for (int m = 0; m < 128; ++m)
        std::memcpy(mel_enc.data() + (std::size_t)m * (std::size_t)quadros_enc,
                    mel.data() + (std::size_t)m * (std::size_t)quadros,
                    (std::size_t)quadros_enc * sizeof(float));

    // ── 2. O ENCODER ─────────────────────────────────────────────────────
    const auto audio_emb = in_->enc->codificar(mel_enc, quadros_enc);
    const int n_audio = (int)(audio_emb.size() / (std::size_t)dim_projecao_);
    if (n_audio <= 0) return falha("encoder devolveu 0 tokens de audio");

    // ── 3. O PROMPT, idêntico ao do :30003 (§116.51) ─────────────────────
    std::vector<int> ids;
    auto add = [&](const std::string& s, bool especial) {
        auto v = especial ? bpe_->encode_special(s) : bpe_->encode(s);
        ids.insert(ids.end(), v.begin(), v.end());
    };
    add("<|im_start|>", true);
    add("user\n", false);
    // A frase "Transcribe audio to text" NÃO é opcional: sem ela o modelo não
    // recebe a instrução e responde qualquer coisa. E o idioma vai NO TEXTO —
    // sem ele o modelo adivinhou holandês (§116.51).
    const char* env_idioma = std::getenv("WINNEX_ASR_IDIOMA");
    const std::string idioma = (env_idioma && *env_idioma) ? env_idioma : "portuguese";
    add("Transcribe audio to text (language: " + idioma + ")", false);
    add("<|audio_start|>", true);
    ids.insert(ids.end(), (std::size_t)n_audio, tok_pad_);
    add("<|audio_end|>", true);
    add("<|im_end|>\n", false);
    add("<|im_start|>", true);
    add("assistant\n", false);

    // ── 4. OS EMBEDDINGS, com o áudio substituindo os pads ───────────────
    std::vector<float> h = in_->motor->embed_ids(ids);
    int pos_pad = -1;
    for (std::size_t i = 0; i < ids.size(); ++i)
        if (ids[i] == tok_pad_) { pos_pad = (int)i; break; }
    if (pos_pad < 0 || pos_pad + n_audio > (int)ids.size())
        return falha("os <|audio_pad|> nao estao no prompt (tokenizador?)");
    for (int i = 0; i < n_audio; ++i)
        std::memcpy(h.data() + (std::size_t)(pos_pad + i) * (std::size_t)hidden_,
                    audio_emb.data() + (std::size_t)i * (std::size_t)dim_projecao_,
                    (std::size_t)hidden_ * sizeof(float));

    // ── 5. GERAR ─────────────────────────────────────────────────────────
    auto logits = in_->motor->prefill_hidden(h, (int)ids.size());
    std::vector<int> saida;
    for (int passo = 0; passo < kMaxTokens; ++passo) {
        int prox = 0;
        float mx = logits[0];
        for (std::size_t i = 1; i < logits.size(); ++i)
            if (logits[i] > mx) { mx = logits[i]; prox = (int)i; }
        if (prox == tok_fim_ || prox == tok_eos_) break;
        saida.push_back(prox);
        logits = in_->motor->step(prox);
    }
    return bpe_->decode(saida);
}

}  // namespace winnex_nano
