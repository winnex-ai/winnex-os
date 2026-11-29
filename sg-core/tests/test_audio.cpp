// test_audio.cpp — STFT e mel da peça 3, contra o gabarito do audio.hpp (§112).
//
// O GABARITO NÃO É TEÓRICO. `sawtooth` e `harmonic_stack` do `winnex-math`
// produzem sinal com espectro conhecido por construção:
//
//   sawtooth         harmônico k em k·f0, amplitude ∝ 1/k
//   harmonic_stack   harmônico k em k·f0, amplitude = amplitudes[k]
//
// Um STFT com janela errada, hop errado ou padding errado perde essas
// assinaturas. É a única coisa que o `audio.hpp` contribui para o ASR (§111.3),
// e aqui ela é usada para o que ele serve.
//
// As funções do gabarito estão reimplementadas abaixo com o MESMO corpo do
// header (duas linhas cada), em vez de incluir `winnex_math` inteiro: a árvore
// não depende dele, e manter a dependência fora do caminho crítico foi decisão
// do §81.7.

#include "winnex_nano/tensor_ops.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int falhas = 0;
constexpr double kPi = 3.14159265358979323846;

void ok(const std::string& nome) { std::printf("  [PASS] %s\n", nome.c_str()); }
void falha(const std::string& nome, const std::string& detalhe) {
    ++falhas;
    std::printf("  [FAIL] %s — %s\n", nome.c_str(), detalhe.c_str());
}
void checa(const std::string& nome, bool cond, const std::string& detalhe = "") {
    if (cond) ok(nome); else falha(nome, detalhe);
}

// ── O gabarito, igual ao audio.hpp ────────────────────────────────────────
double sawtooth(double phase_normalised) {
    const double p = phase_normalised - std::floor(phase_normalised);
    return 2.0 * p - 1.0;
}
double harmonic_stack(double t, double fundamental, const std::vector<double>& amplitudes) {
    double acc = 0.0;
    for (std::size_t k = 0; k < amplitudes.size(); ++k) {
        acc += amplitudes[k] * std::sin(2.0 * kPi * fundamental * (double)(k + 1) * t);
    }
    return acc;
}

// Índice do bin de frequência mais próximo de `hz`.
int bin_de(double hz, int n_fft, int sr) { return (int)std::lround(hz * n_fft / sr); }

// Amplitude de pico do quadro `q` no bin `k`.
float pico(const std::vector<float>& mag, int quadros, int n_bins, int q, int k) {
    (void)quadros;
    return mag[(std::size_t)q * (std::size_t)n_bins + (std::size_t)k];
}

}  // namespace

int main() {
    using namespace winnex_nano;
    std::printf("=== audio: STFT e mel contra o gabarito do audio.hpp ===\n\n");

    constexpr int kSr = 16000, kNfft = 400, kHop = 160;
    const int n_bins = kNfft / 2 + 1;   // 201

    // ── 1. A JANELA DE HANN ───────────────────────────────────────────────
    {
        const auto w = janela_hann(400);
        checa("janela_hann(400) tem 400 amostras", w.size() == 400);
        checa("primeira amostra = 0 (periódica, não simétrica)",
              std::fabs(w[0]) < 1e-7, "veio " + std::to_string(w[0]));
        // A simétrica teria a última também em 0; a periódica tem ~1e-5.
        checa("última amostra ≠ 0 (prova que N, e não N−1)",
              std::fabs(w[399]) > 1e-6, "veio " + std::to_string(w[399]));
        checa("pico no centro ≈ 1", std::fabs(w[200] - 1.0f) < 1e-4,
              "veio " + std::to_string(w[200]));
    }

    // ── 2. SAWTOOTH: OS HARMÔNICOS TÊM DE CAIR EM 1/k ─────────────────────
    {
        const double f0 = 200.0;
        const int n = 16000;   // 1 s
        std::vector<float> s((std::size_t)n);
        for (int i = 0; i < n; ++i) {
            s[(std::size_t)i] = (float)sawtooth(f0 * (double)i / (double)kSr);
        }
        int quadros = 0;
        const auto mag = stft_magnitude(s.data(), n, kNfft, kHop, &quadros);
        checa("stft devolve quadros × 201 bins",
              quadros > 0 && mag.size() == (std::size_t)quadros * (std::size_t)n_bins,
              "quadros=" + std::to_string(quadros) + " n=" + std::to_string(mag.size()));

        // Um quadro do meio: longe das pontas, onde o padding não influi.
        const int q = quadros / 2;
        // Os cinco primeiros harmônicos caem dentro de 8 kHz.
        float amp[5];
        for (int k = 1; k <= 5; ++k) {
            amp[k - 1] = pico(mag, quadros, n_bins, q, bin_de(f0 * k, kNfft, kSr));
        }

        // A ASSINATURA: o harmônico 1 domina, e a razão entre harmônicos
        // consecutivos é ~1/k. Com janela errada ou normalização errada, a
        // razão muda de forma monotônica — e é isso que o teste pega.
        checa("sawtooth: harmônico 1 é o maior",
              amp[0] > amp[1] && amp[0] > amp[2],
              "a1=" + std::to_string(amp[0]) + " a2=" + std::to_string(amp[1]));

        char buf[256];
        std::snprintf(buf, sizeof buf, "a2/a1=%.3f (esperado ~0.5) a3/a1=%.3f (esperado ~0.333)",
                      amp[1] / amp[0], amp[2] / amp[0]);
        // Tolerância de 15%: o sawtooth é discreto (aliasing do §"naive"),
        // e a razão exata 1/k só vale no contínuo.
        const bool razao_ok = std::fabs(amp[1] / amp[0] - 0.5) < 0.075 &&
                              std::fabs(amp[2] / amp[0] - 1.0 / 3.0) < 0.05;
        checa("sawtooth: amplitude cai como 1/k", razao_ok, buf);
    }

    // ── 3. HARMONIC_STACK: CADA HARMÔNICO NO SEU BIN ──────────────────────
    {
        const double f0 = 440.0;
        const std::vector<double> amps = {1.0, 0.0, 0.5, 0.0, 0.25};
        const int n = 16000;
        std::vector<float> s((std::size_t)n);
        for (int i = 0; i < n; ++i) {
            s[(std::size_t)i] = (float)harmonic_stack((double)i / kSr, f0, amps);
        }
        int quadros = 0;
        const auto mag = stft_magnitude(s.data(), n, kNfft, kHop, &quadros);
        const int q = quadros / 2;

        const float a1 = pico(mag, quadros, n_bins, q, bin_de(f0, kNfft, kSr));
        const float a2 = pico(mag, quadros, n_bins, q, bin_de(f0 * 2, kNfft, kSr));
        const float a3 = pico(mag, quadros, n_bins, q, bin_de(f0 * 3, kNfft, kSr));
        const float a5 = pico(mag, quadros, n_bins, q, bin_de(f0 * 5, kNfft, kSr));

        // O harmônico 2 tem amplitude ZERO no gabarito: ele tem de sumir.
        char buf[256];
        std::snprintf(buf, sizeof buf, "a1=%.3f a2=%.3f a3=%.3f a5=%.3f", a1, a2, a3, a5);
        checa("harmonic_stack: harmônico 1 presente", a1 > 1.0f, buf);
        checa("harmonic_stack: harmônico 2 AUSENTE (amplitude 0 no gabarito)",
              a2 < a1 * 0.02f, buf);
        checa("harmonic_stack: harmônico 3 em 0.5 do primeiro",
              std::fabs(a3 / a1 - 0.5f) < 0.08f, buf);
        checa("harmonic_stack: harmônico 5 em 0.25 do primeiro",
              std::fabs(a5 / a1 - 0.25f) < 0.05f, buf);
    }

    // ── 4. O PADDING DE REFLEXÃO ──────────────────────────────────────────
    //
    // ── DUAS ASSERÇÕES ERRADAS ANTES DESTA (§116.70, §116.71) ────────────
    //
    // 1ª versão: `primeiro > 0.5 * meio`. Falsa premissa — o quadro 0 de um
    // STFT com reflexão NÃO é uma senoide contínua: a reflexão de `sin` em
    // t=0 é `-sin`, e as duas metades da janela CANCELAM. Medido: o quadro 0
    // tem 1,2% da energia de um quadro do meio, e isso está CORRETO.
    //
    // 2ª versão: comparar contra um zero-padding calculado à mão. Também
    // errada — errei o índice da janela do quadro 0 (o quadro começa em
    // `pad` no sinal estendido, não em 0), e a referência saiu com o dobro
    // do valor em vez do esperado.
    //
    // ── O QUE ESTE TESTE PODE PROVAR, E É EXATAMENTE ISSO ────────────────
    //
    // Com um sinal CONSTANTE (DC), reflexão e zero-padding diferem de forma
    // inconfundível e sem cancelamento:
    //     reflexão   -> o quadro 0 vê 1.0 em toda a janela -> |X(0)| = soma
    //     zero       -> o quadro 0 vê 0 na metade e 1 na outra -> |X(0)| = metade
    // A razão é 2, sem aproximação. E um STFT que IGNORE o padding daria o
    // mesmo que zero-padding, então o teste separa reflexão de "esqueceu".
    {
        std::vector<float> dc(16000, 1.0f);
        int quadros = 0;
        const auto mag = stft_magnitude(dc.data(), 16000, kNfft, kHop, &quadros);
        const float x0 = pico(mag, quadros, n_bins, 0, 0);   // bin DC do quadro 0

        // Gabarito: a janela de Hann aplicada a 1.0 constante.
        const auto janela_ref = janela_hann(kNfft);
        double soma_ref = 0.0;
        for (int n = 0; n < kNfft; ++n) soma_ref += janela_ref[(std::size_t)n];

        // Com REFLEXÃO de um sinal constante, a janela inteira vale 1 -> |X(0)|
        // é a soma da janela. Com zero-padding seria metade (200 amostras a 0).
        const double esperado_reflexao = soma_ref;
        const double esperado_zero      = soma_ref / 2.0;

        char buf[220];
        std::snprintf(buf, sizeof buf,
                      "|X(0)|=%.3f  gabarito reflexao=%.3f  zero=%.3f",
                      x0, esperado_reflexao, esperado_zero);
        const bool eh_reflexao = std::fabs((double)x0 - esperado_reflexao) < 0.02 * esperado_reflexao;
        const bool nao_eh_zero = std::fabs((double)x0 - esperado_zero) > 0.10 * esperado_zero;
        checa("padding de reflexão: o quadro 0 ve o sinal constante (nao zero)", 
              eh_reflexao, buf);
        checa("padding de reflexão: distingue de zero-padding", nao_eh_zero, buf);
    }

    // ── 5. O BANCO MEL: 128 × 201, SLANEY, ÁREA NORMALIZADA ───────────────
    {
        const auto banco = mel_filterbank(128, kNfft, kSr, 0.0f, -1.0f);
        checa("mel_filterbank devolve 128 × 201",
              banco.size() == (std::size_t)128 * (std::size_t)n_bins,
              "n=" + std::to_string(banco.size()));

        // Cada filtro tem de ter suporte não-vazio e não-negativo.
        int vazios = 0, negativos = 0;
        for (int m = 0; m < 128; ++m) {
            double soma = 0.0;
            for (int k = 0; k < n_bins; ++k) {
                const float v = banco[(std::size_t)m * (std::size_t)n_bins + (std::size_t)k];
                if (v < 0.0f) ++negativos;
                soma += v;
            }
            if (soma <= 0.0) ++vazios;
        }
        checa("nenhum filtro mel vazio", vazios == 0, "vazios=" + std::to_string(vazios));
        checa("nenhum peso mel negativo", negativos == 0, "neg=" + std::to_string(negativos));

        // SLANEY, NÃO HTK: a diferença aparece na proporção dos centros. Na
        // escala Slaney os filtros graves são mais estreitos em Hz; na HTK
        // são quase uniformes em Hz. Com 128 filtros entre 0 e 8000 Hz, o
        // filtro do meio em Slaney fica abaixo da mediana linear.
        const int k_meio = n_bins / 2;
        int m_pico = -1;
        float maior = 0.0f;
        for (int m = 0; m < 128; ++m) {
            const float v = banco[(std::size_t)m * (std::size_t)n_bins + (std::size_t)k_meio];
            if (v > maior) { maior = v; m_pico = m; }
        }
        char buf[200];
        std::snprintf(buf, sizeof buf,
                      "filtro de pico no bin %d (%.0f Hz) e' o m=%d", k_meio,
                      k_meio * (double)kSr / kNfft, m_pico);
        // Em Slaney, 4 kHz cai perto do filtro 100 de 128; em HTK ficaria ~88.
        checa("escala Slaney: 4 kHz cai acima do filtro 95",
              m_pico >= 95, buf);
    }

    // ── 6. LOG10, NÃO LOG NATURAL ────────────────────────────────────────
    {
        // Um espectro com magnitude constante igual a 10 em todas as bandas
        // tem de dar log10 = 1 (menos a normalização da área do filtro).
        std::vector<float> mag((std::size_t)2 * (std::size_t)n_bins, 10.0f);
        const auto banco = mel_filterbank(128, kNfft, kSr, 0.0f, -1.0f);
        const auto mel = mel_log(mag, 2, banco, 128, n_bins);
        checa("mel_log devolve quadros × 128",
              mel.size() == (std::size_t)2 * (std::size_t)128,
              "n=" + std::to_string(mel.size()));

        // A razão entre dois valores log10 é a razão dos logs, não dos ln.
        // Com magnitude 10 contra 100, log10 dá 1 e 2 (diferença 1);
        // ln daria 2.303 e 4.605 (diferença 2.303) — fator ln(10).
        std::vector<float> mag2((std::size_t)2 * (std::size_t)n_bins, 10.0f);
        for (int k = 0; k < n_bins; ++k) {        // o segundo quadro com 100
            mag2[(std::size_t)n_bins + (std::size_t)k] = 100.0f;
        }
        const auto mel2 = mel_log(mag2, 2, banco, 128, n_bins);
        // Compara um filtro qualquer onde os dois quadros têm a mesma base.
        const int m = 40;
        // A ORIENTAÇÃO É [n_mel][quadros] desde o §113.20. O teste original
        // indexava como [quadros][n_mel] e passava por acidente: com
        // quadros=2 e n_mel=128 os dois índices caem no mesmo lugar.
        const double d = (double)mel2[(std::size_t)m * 2 + 1] - mel2[(std::size_t)m * 2 + 0];
        char buf[200];
        std::snprintf(buf, sizeof buf, "diferenca=%.4f (log10 espera 1.0, ln espera 2.303)", d);
        checa("mel_log usa log10 (diferença = 1.0, não 2.303)",
              std::fabs(d - 1.0) < 0.01, buf);
    }

    std::printf("\n%d falha(s)\n", falhas);
    return falhas == 0 ? 0 : 1;
}
