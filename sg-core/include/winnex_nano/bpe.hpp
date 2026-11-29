// bpe.hpp — texto <-> ids, pelo vocabulario que viaja com o modelo.
//
// O QUE ESTA PECA E
// -----------------
// O BPE do modelo, lido do `tokenizer.json` que o checkpoint ja' traz. E' o
// formato aberto do HuggingFace: um objeto JSON com o vocabulario e a lista de
// merges. Nao ha dependencia — nem Python, nem `tokenizers`, nem Rust.
//
// POR QUE ELA ESTAVA FALTANDO
// ---------------------------
// O motor de origem recebe ids prontos: `prefill(std::vector<int>)`. As pecas
// de tokenizacao do `winnex-nano` (`SpectralTokenizer`, `EngineTokenizer`) nao
// estao no caminho de geracao — `PECAS.md` §1 mediu isso. Para SERVIR texto,
// que o servidor anterior fazia, a conversao tem de existir em algum lugar.
//
// LIMITE HONESTO
// --------------
// O `pre_tokenizer` do Qwen e' uma `Sequence` com regex. Este arquivo aplica o
// `ByteLevel` (o remapeamento dos 256 bytes) e faz os merges, mas NAO aplica a
// regex de split. Para texto latino normal o resultado coincide; para padroes
// que a regex separaria (varias quebras de linha, marcadores de codigo), pode
// diferir do BPE de referencia. `verificar_contra()` existe para medir isso em
// vez de supor.
#ifndef WINNEX_NANO_BPE_HPP
#define WINNEX_NANO_BPE_HPP

#include <array>
#include <string>
#include <string>
#include <unordered_map>
#include <vector>

namespace winnex_nano {

class Bpe {
public:
    bool load(const std::string& tokenizer_json);


    std::vector<int> encode(const std::string& texto) const;
    // Respeita os marcadores <|...|> como tokens unicos (chat template).
    std::vector<int> encode_special(const std::string& texto) const;
    std::string decode(const std::vector<int>& ids) const;

    // Diagnostico temporario: bytes de byte_char_[b] e se o token existe.
    void debug_dump(int b) const;

    size_t vocab_size() const { return token_para_id_.size(); }
    const std::string& last_error() const { return ultimo_erro_; }

private:
    void byte_para_char();

    std::unordered_map<std::string, int> token_para_id_;
    std::vector<std::string> id_para_token_;
    // A chave e' o par (a, b) num mapa ordenado por insercao: o rank e' a
    // posicao na lista de merges, e a busca usa o menor rank.
    struct ParHash {
        size_t operator()(const std::pair<std::string, std::string>& p) const {
            return std::hash<std::string>()(p.first) * 1000003u ^
                   std::hash<std::string>()(p.second);
        }
    };
    std::unordered_map<std::pair<std::string, std::string>, int, ParHash> merges_;
    std::array<std::string, 256> byte_char_{};
    std::string ultimo_erro_;
};

}  // namespace winnex_nano

#endif
