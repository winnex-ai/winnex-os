// asr.hpp — a transcrição de áudio do sg-core, sem llama.cpp.
//
// ── O QUE ESTA PEÇA É, E O QUE ELA NÃO É (§140) ─────────────────────────
// É a FIAÇÃO do caminho que os §113-§115 montaram peça por peça: PCM -> STFT
// -> mel -> AudioEncoder -> prompt do ASR -> ForwardEngine -> tokens. Antes
// dela, essas peças só se encontravam num programa de /tmp (asr_loop.cpp), e
// um programa em /tmp não é uma rota.
//
// NÃO é a correção da transcrição. MEDIDO (§118.1): 1 de 9 palavras certas
// contra o oráculo do llama-server. O defeito está no encoder de áudio
// (§116.33 — os pesos das três conv nunca foram validados contra nada).
// Esta peça existe para que a comparação com o llama-server passe a ser
// possível COM A MESMA ENTRADA, que é o que quatro instrumentos tentaram e
// não conseguiram (§116.30).
//
// BSL 1.1 | pay@winnex.ai | (c) Winnex Brasil Soluções Empresariais LTDA-ME
#ifndef WINNEX_NANO_ASR_HPP
#define WINNEX_NANO_ASR_HPP

#include <memory>
#include <string>

namespace winnex_nano {

class Gguf;
class AudioEncoder;
class ForwardEngine;
class Bpe;
class PesosGguf;
struct ConfigAudio;
struct ModelConfig;

// A `ModelConfig` do LLM de ASR é o mesmo struct do motor de conversa — a
// arquitetura é lida do `config.json`, não presumida (§134.5). Por isso ele
// fica POR VALOR aqui: um `unique_ptr<ConfigAudio>` só adiava o include e o
// `.cpp` o inclui de qualquer forma.

// O ASR carregado: dois modelos (o LLM de ASR e o mmproj do encoder) e o
// tokenizador. UM objeto, porque as três peças têm de viver juntas — o
// encoder devolve `dim_projecao` (1024) e o LLM espera `hidden_size`; separar
// os donos permitiria carregar um sem o outro e falhar no memcpy.
class AsrPronto {
public:
    // O CONSTRUTOR NÃO É `= default` (§140).
    //
    // MEDIDO hoje, três builds seguidos com o mesmo erro:
    //   "invalid application of sizeof to incomplete type AsrPronto::Interno"
    //
    // O default, gerado no cabeçalho, instancia o `default_delete<Interno>` ali
    // — onde `Interno` ainda é incompleto, porque ele está declarado dentro
    // desta classe e definido só no `asr.cpp`. O destrutor customizado
    // (`~AsrPronto();`) já estava certo e não bastava: um construtor
    // except-spec (noexcept) precisa destruir os membros, e para isso instancia
    // o deleter. Declarar o construtor aqui e defini-lo no `.cpp` move essa
    // instanciação para onde o tipo é completo.
    //
    // O erro aponta para `unique_ptr.h:83`, que é o lugar errado para procurar
    // a causa — a causa é uma decisão de ONDE o construtor é gerado.
    AsrPronto();
    ~AsrPronto();
    AsrPronto(const AsrPronto&) = delete;
    AsrPronto& operator=(const AsrPronto&) = delete;
    // O MOVE TEM DE ESTAR DECLARADO AQUI (§140).
    //
    // MEDIDO hoje: sem estas duas linhas, o `std::make_unique<AsrPronto>` no
    // `serve.cpp` não compila — `unique_ptr` exige o tipo COMPLETO no ponto em
    // que o destrutor é instanciado, e `Interno` é incompleto neste cabeçalho.
    // O erro aponta para `unique_ptr.h` ("sizeof to incomplete type"), que é o
    // lugar errado para procurar a causa: a causa é o move implícito que não
    // podia ser gerado.
    AsrPronto(AsrPronto&&) noexcept;
    AsrPronto& operator=(AsrPronto&&) noexcept;

    // Carrega os três arquivos. Devolve false e o motivo em `erro` — um ASR
    // que carrega pela metade e responde vazio é o defeito do §84.2.
    bool carregar(const std::string& llm_gguf, const std::string& mmproj,
                  const std::string& tokenizer_json,
                  const std::string& config_json, std::string* erro);

    // WAV PCM 16-bit mono 16 kHz -> texto. Devolve o texto cru do modelo
    // (`language Portuguese<asr_text>...`) sem recortar: quem chama decide o
    // que fazer com o cabeçalho, e recortar aqui esconderia a qualidade.
    std::string transcrever(const std::string& wav, std::string* erro) const;

    bool pronto() const { return in_ != nullptr; }

    //: Teto de tokens gerados. Uma transcrição de 30 s cabe em ~200; 512 dá
    //: folga para áudio longo e impede um modelo degenerado de girar.
    static constexpr int kMaxTokens = 512;

private:
    // `Interno` guarda tudo o que exige o cabeçalho completo (os modelos, o
    // encoder, o motor e as configs). O cabeçalho público fica então com
    // tipos INCOMPLETOS, e quem só quer chamar `transcrever` não paga os
    // 3.000 linhas de `forward.hpp` para compilar.
    struct Interno;
    std::unique_ptr<Interno> in_;
    std::unique_ptr<Bpe> bpe_;
    int dim_projecao_ = 0;   // do mmproj, para o memcpy do audio
    int hidden_ = 0;         // do LLM, para o mesmo memcpy

    // Os três tokens especiais, resolvidos do BPE — não constantes mágicas:
    // um tokenizador diferente teria outros ids, e o prompt deixaria de ser
    // o prompt sem que nada falhasse.
    int tok_pad_ = -1, tok_fim_ = -1, tok_eos_ = -1;
};

}  // namespace winnex_nano

#endif  // WINNEX_NANO_ASR_HPP
