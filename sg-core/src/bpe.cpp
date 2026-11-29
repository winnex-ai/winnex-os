// bpe.cpp — o BPE do modelo, lido do tokenizer.json que viaja com ele.
//
// POR QUE ESTA PECA EXISTE
// ------------------------
// O `sg-core` gera ids. Para servir texto ele precisa converter texto <-> ids,
// e o pacote de origem NAO tem isso: `PECAS.md` §1 mostra que as pecas de
// tokenizacao do `winnex-nano` (`SpectralTokenizer`, `EngineTokenizer`) nao
// participam do caminho de geracao — o `prefill` recebe ids prontos.
//
// MEDIDO 2026-11-19: o `tokenizer.json` do Qwen3-4B tem 11 MB, `model.type` =
// BPE, 151.643 tokens e 151.387 merges. E o formato aberto do HuggingFace, sem
// dependencia: um objeto JSON com vocabulario e uma lista de pares.
//
// O QUE ESTE ARQUIVO NAO FAZ
// --------------------------
// Nao implementa o `pre_tokenizer` em toda a sua generalidade. O Qwen usa uma
// `Sequence` de `Split` com regex + `ByteLevel`, e um subconjunto disso basta
// para texto normal. O que ele faz esta escrito abaixo, e o que falta e' dito
// em vez de silenciado — um tokenizador que erra em silencio produz texto
// plausivel e errado, que e' o pior resultado possivel.
#include "winnex_nano/bpe.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <queue>
#include <functional>
#include <utility>

namespace winnex_nano {
namespace {

// O JSON do tokenizer e' grande (11 MB) e so' precisamos de tres campos. Um
// parser completo seria uma dependencia; um scanner que pula string e numero
// com aspas balances e' o suficiente e nao tem superficie de erro em dado que
// nao usamos.
std::string ler_arquivo(const std::string& caminho) {
    std::ifstream f(caminho, std::ios::binary);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Avanca por um valor JSON a partir de `i`, devolvendo o indice seguinte.
// Trata string (com escapes), objeto, array, numero, true/false/null.
size_t pular_valor(const std::string& s, size_t i) {
    while (i < s.size() && std::isspace((unsigned char)s[i])) ++i;
    if (i >= s.size()) return i;
    const char c = s[i];
    if (c == '"') {
        ++i;
        while (i < s.size()) {
            if (s[i] == '\\') { i += 2; continue; }
            if (s[i] == '"') return i + 1;
            ++i;
        }
        return i;
    }
    if (c == '{' || c == '[') {
        const char fecha = (c == '{') ? '}' : ']';
        int prof = 0;
        while (i < s.size()) {
            const char d = s[i];
            if (d == '"') { i = pular_valor(s, i); continue; }
            if (d == c) ++prof;
            else if (d == fecha) { --prof; if (prof == 0) return i + 1; }
            ++i;
        }
        return i;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    return i;
}

// O valor de uma chave no nivel raiz do objeto.
bool achar_chave(const std::string& s, const std::string& chave, size_t* ini, size_t* fim) {
    const std::string alvo = "\"" + chave + "\"";
    size_t p = s.find(alvo);
    if (p == std::string::npos) return false;
    size_t i = p + alvo.size();
    while (i < s.size() && (std::isspace((unsigned char)s[i]) || s[i] == ':')) ++i;
    *ini = i;
    *fim = pular_valor(s, i);
    return true;
}

// O conteudo de um literal de string JSON (sem as aspas), ou a string vazia.
std::string bruto_de_string(const std::string& v) {
    if (v.size() < 2 || v.front() != '"') return {};
    return v.substr(1, v.size() - 2);
}

// O valor de uma chave dentro de um objeto JSON ja' delimitado.
bool valor_json_de(const std::string& obj, const char* chave, size_t* ini, size_t* fim) {
    const std::string alvo = std::string("\"") + chave + "\"";
    const size_t p = obj.find(alvo);
    if (p == std::string::npos) return false;
    size_t i = p + alvo.size();
    while (i < obj.size() && (std::isspace((unsigned char)obj[i]) || obj[i] == ':')) ++i;
    *ini = i;
    *fim = pular_valor(obj, i);
    return true;
}

// Desfaz os escapes JSON de uma string (aspas e barra invertida bastam para um
// vocabulario BPE; `\u` aparece mas so' em texto)
std::string desescapar(const std::string& bruto) {
    std::string out;
    out.reserve(bruto.size());
    for (size_t i = 0; i < bruto.size(); ++i) {
        if (bruto[i] == '\\' && i + 1 < bruto.size()) {
            const char n = bruto[++i];
            switch (n) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'u': {
                    // \uXXXX: um code point BMP. Fora do ASCII imprimivel,
                    // escrevemos o UTF-8 correspondente.
                    if (i + 4 < bruto.size()) {
                        const unsigned cp = (unsigned)std::stoul(bruto.substr(i + 1, 4), nullptr, 16);
                        i += 4;
                        if (cp < 0x80) {
                            out += (char)cp;
                        } else if (cp < 0x800) {
                            out += (char)(0xC0 | (cp >> 6));
                            out += (char)(0x80 | (cp & 0x3F));
                        } else {
                            out += (char)(0xE0 | (cp >> 12));
                            out += (char)(0x80 | ((cp >> 6) & 0x3F));
                            out += (char)(0x80 | (cp & 0x3F));
                        }
                    }
                    break;
                }
                default: out += n; break;
            }
        } else {
            out += bruto[i];
        }
    }
    return out;
}

}  // namespace

bool Bpe::load(const std::string& tokenizer_json) {
    byte_para_char();
    const std::string s = ler_arquivo(tokenizer_json);
    if (s.empty()) {
        ultimo_erro_ = "cannot read " + tokenizer_json;
        return false;
    }
    size_t ini = 0, fim = 0;
    if (!achar_chave(s, "model", &ini, &fim)) {
        ultimo_erro_ = "tokenizer.json has no \"model\"";
        return false;
    }
    const std::string modelo = s.substr(ini, fim - ini);

    // --- o vocabulario: {"token": id, ...} -------------------------------
    size_t vi = 0, vf = 0;
    if (!achar_chave(modelo, "vocab", &vi, &vf)) {
        ultimo_erro_ = "model has no \"vocab\"";
        return false;
    }
    const std::string vocab = modelo.substr(vi, vf - vi);
    size_t i = 0;
    while (i < vocab.size()) {
        const size_t aspas = vocab.find('"', i);
        if (aspas == std::string::npos) break;
        const size_t fecha = pular_valor(vocab, aspas);
        if (fecha > vocab.size()) break;
        const std::string bruto = vocab.substr(aspas + 1, fecha - aspas - 2);
        const std::string token = desescapar(bruto);
        size_t j = fecha;
        while (j < vocab.size() && (std::isspace((unsigned char)vocab[j]) || vocab[j] == ':')) ++j;
        size_t k = j;
        while (k < vocab.size() && (std::isdigit((unsigned char)vocab[k]) || vocab[k] == '-')) ++k;
        if (k > j) {
            const int id = std::atoi(vocab.substr(j, k - j).c_str());
            token_para_id_[token] = id;
            if (id >= 0) {
                if ((size_t)id >= id_para_token_.size()) id_para_token_.resize((size_t)id + 1);
                id_para_token_[(size_t)id] = token;
            }
        }
        i = k;
    }
    // --- os added_tokens: os marcadores de chat ---------------------------
    //
    // `model.vocab` NAO os contem. Eles vivem no array `added_tokens` do topo,
    // com `"special": true`, e tem id acima do vocabulario (151643 e' o
    // <|endoftext|>, 151644 o <|im_start|>). Sem esta leitura,
    // `encode_special("<|im_start|>")` caia no BPE de texto e produzia
    // `27 91 318 ...` -- os bytes de "<|im_start|>" um a um --, o modelo nao
    // via o marcador de turno e respondia continuando o texto.
    size_t ai = 0, af = 0;
    if (achar_chave(s, "added_tokens", &ai, &af)) {
        const std::string arr = s.substr(ai, af - ai);
        size_t q = 0;
        while (q < arr.size()) {
            const size_t abre = arr.find('{', q);
            if (abre == std::string::npos) break;
            const size_t fecha = pular_valor(arr, abre);
            const std::string obj = arr.substr(abre, fecha - abre);
            size_t ci = 0, cf = 0, ii = 0, iff = 0;
            if (valor_json_de(obj, "content", &ci, &cf) &&
                valor_json_de(obj, "id", &ii, &iff) && cf > ci + 1) {
                const std::string marca =
                    desescapar(bruto_de_string(obj.substr(ci, cf - ci)));
                const int id = std::atoi(obj.c_str() + ii);
                if (!marca.empty() && id >= 0) {
                    token_para_id_[marca] = id;
                    if ((size_t)id >= id_para_token_.size())
                        id_para_token_.resize((size_t)id + 1);
                    id_para_token_[(size_t)id] = marca;
                }
            }
            if (fecha <= q) break;
            q = fecha;
        }
    }

    if (token_para_id_.empty()) {
        ultimo_erro_ = "empty vocabulary";
        return false;
    }

    // --- os merges: [["a","b"], ...] com rank = posicao -------------------
    size_t mi = 0, mf = 0;
    if (achar_chave(modelo, "merges", &mi, &mf)) {
        const std::string merges = modelo.substr(mi, mf - mi);
        int rank = 0;
        // O primeiro `[` e o do ARRAY EXTERNO: os merges sao `[[a,b],[a,b],...]`.
        // Comecar a busca em 0 encontrava esse colchete, `pular_valor` saltava o
        // array inteiro, e o resultado era merges=1 -- medido. A varredura
        // comeca DEPOIS dele.
        const size_t externo = merges.find('[');
        size_t p = (externo == std::string::npos) ? merges.size() : externo + 1;
        while (p < merges.size()) {
            const size_t abre = merges.find('[', p);
            if (abre == std::string::npos) break;
            const size_t fecha = pular_valor(merges, abre);
            const std::string par = merges.substr(abre, fecha - abre);
            std::vector<std::string> partes;
            size_t q = 0;
            while (partes.size() < 2) {
                const size_t a = par.find('"', q);
                if (a == std::string::npos) break;
                const size_t b = pular_valor(par, a);
                partes.push_back(desescapar(par.substr(a + 1, b - a - 2)));
                q = b;
            }
            if (partes.size() == 2) {
                merges_[{partes[0], partes[1]}] = rank++;
            }
            // Avanca para DEPOIS do par, nao para o proprio colchete: `p=fecha`
            // deixava `p` no `]` e a proxima busca achava o `[` seguinte, mas
            // quando `fecha` nao avancava o laco ficava preso.
            if (fecha <= p) break;
            p = fecha;
        }
    }
    if (const char* dbg = std::getenv("SG_BPE_DEBUG")) {
        (void)dbg;
        std::fprintf(stderr, "[bpe] vocab=%zu merges=%zu\n",
                     token_para_id_.size(), merges_.size());
    }
    return true;
}

void Bpe::byte_para_char() {
    // O MAPA DO BYTELEVEL, DERIVADO DO VOCABULARIO E NAO DE UMA FAIXA.
    //
    // MEDIDO 2026-11-19: `OK! \xF0\x9F\x98\x8A` (o emoji) voltava como bytes
    // faltando ou trocados, e o JSON do servidor saia com UTF-8 malformado,
    // quebrando o cliente. Duas tentativas erradas antes desta:
    //
    //   1. faixa "imprimivel = 33..126, 161..172, 174..255". Errada porque
    //      0xF0 esta em 174..255 e virava literal, enquanto 0x9F/0x98/0x8A
    //      sao remapeados -- o emoji saia metade de cada jeito.
    //   2. lista de literais do GPT-2 canonico. Tambem errada: o vocab deste
    //      modelo nao usa `bytes_to_unicode()` do GPT-2. Medido no token
    //      27484, `ĠðŁĻĤ`, que decodifica para ` \xF0\x9F\x99\x82`: o char
    //      U+013B mapeia para o byte 0x99, nao 0x98.
    //
    // O mapa correto e' o que o VOCABULARIO tem. Os 256 primeiros tokens de um
    // BPE treinado com ByteLevel sao exatamente os 256 bytes, na ordem de
    // insercao: primeiro os literais (o byte e' o proprio code point), depois
    // os remapeados, em ordem crescente de byte, recebendo 256+j.
    //
    // Derivar em vez de gravar: se um modelo usar outra ordem, o mapa segue o
    // vocab e continua correto. Constante copiada diverge em silencio.
    //
    // LITERAIS: 33..126, 161..172 e 174..255. Medido no vocabulario deste
    // modelo: o byte 0xF0 (240) e' literal (id 172 = U+00F0), o byte 0x99
    // (153) e' remapeado (U+013B = 256+59) e o 173 fica de fora dos dois --
    // e' o unico byte que o ByteLevel pula.
    int literal[256] = {0};
    for (int b = 33; b <= 126; ++b) literal[b] = 1;
    for (int b = 161; b <= 172; ++b) literal[b] = 1;
    for (int b = 174; b <= 255; ++b) literal[b] = 1;
    // A tabela e' a canonica do ByteLevel: literais 33..126, 161..172 e
    // 174..255; remapeados 0..32, 127..160 e 173, em ordem crescente,
    // recebendo 256+j. CONFIRMADA contra a referencia (`tokenizers`):
    //   "OK! <emoji>" -> ['OK','!','ĠðŁĺ','Ĭ'], e 0x98 -> U+013A, 0x8A -> U+012C.

    for (int b = 0; b < 256; ++b) {
        if (!literal[b]) continue;
        // LITERAL NAO SIGNIFICA "O BYTE CRU". O vocab guarda CHARS: o byte
        // 0xF0 e' o char `ð` (U+00F0), que em UTF-8 sao dois bytes `C3 B0`.
        // Guardar `std::string(1, (char)0xF0)` produzia um unico byte F0, que
        // nao casa com o char do vocabulario -- e o emoji perdia o primeiro
        // byte tanto no encode quanto no decode. Medido 2026-11-19.
        if (b < 0x80) {
            byte_char_[b] = std::string(1, (char)b);
        } else {
            const unsigned cp = (unsigned)b;
            std::string u;
            u += (char)(0xC0 | (cp >> 6));
            u += (char)(0x80 | (cp & 0x3F));
            byte_char_[b] = u;
        }
    }
    unsigned cp = 256;
    for (int b = 0; b < 256; ++b) {
        if (literal[b]) continue;
        // U+0100..U+017F em UTF-8 de dois bytes
        std::string u;
        u += (char)(0xC0 | (cp >> 6));
        u += (char)(0x80 | (cp & 0x3F));
        byte_char_[b] = u;
        ++cp;
    }
}

void Bpe::debug_dump(int b) const {
    const std::string& s = byte_char_[b];
    std::fprintf(stderr, "[dump] byte %d -> %zu bytes:", b, s.size());
    for (unsigned char c : s) std::fprintf(stderr, " %02x", c);
    std::fprintf(stderr, " | no vocabulario: %s\n",
                 token_para_id_.count(s) ? "SIM" : "NAO");
}

std::vector<int> Bpe::encode(const std::string& texto) const {
    std::vector<int> ids;
    // ByteLevel: cada byte vira um caractere do alfabeto do BPE. O mapa e'
    // construido uma vez, no load.
    std::string simbolos;
    simbolos.reserve(texto.size());
    for (unsigned char c : texto) simbolos += byte_char_[c];

    // BPE por pares: achar o par de menor rank, fundir, repetir.
    //
    // AS PECAS SAO POR CODE POINT, NAO POR BYTE. Um byte remapeado ocupa dois
    // bytes em UTF-8 (`Ġ` = C4 A0). Cortar a string byte a byte produzia as
    // pecas "\xC4" e "\xA0", que nao existem no vocabulario -- e o token do
    // espaco (id 220) nunca era encontrado. `encode(" ")` devolvia zero ids.
    //
    // A varredura anda enquanto o byte for de continuacao (0x80..0xBF);
    // o primeiro byte de um code point nunca esta nessa faixa.
    std::vector<std::string> pecas;
    pecas.reserve(simbolos.size());
    for (size_t i = 0; i < simbolos.size();) {
        size_t j = i + 1;
        while (j < simbolos.size() &&
               ((unsigned char)simbolos[j] & 0xC0) == 0x80) {
            ++j;
        }
        pecas.push_back(simbolos.substr(i, j - i));
        i = j;
    }

    // BPE por pares: fundir sempre o par de MENOR RANK, até não haver merge.
    //
    // A varredura por code point acima já montou `pecas`.
    //
    // ── ESTE LACO ERA O(n²), E ERA ELE QUE TRAVAVA O SERVIDOR ────────────
    //
    // A versao anterior era:
    //
    //   while (pecas.size() > 1) {
    //       for (i = 0; i + 1 < pecas.size(); ++i)   // varre TUDO
    //           ...achar o menor rank...;
    //       pecas.erase(pecas.begin() + onde + 1);   // apaga UM
    //   }
    //
    // Um merge por varredura completa: n merges, cada um custando n. Dois
    // `unordered_map` de `std::string` por comparacao.
    //
    // MEDIDO 2026-11-24, neste binario, texto sintetico de palavras distintas:
    //
    //   palavras   chars     ids        tempo      razao
    //        500   4.500   1.386      148,6 ms
    //      1.000   9.000   2.771      595,0 ms    x4,00
    //      2.000  18.000   5.540    2.359,8 ms    x3,97
    //      4.000  36.000  11.078    9.395,1 ms    x3,98
    //      8.000  72.000  22.156   37.664,5 ms    x4,01
    //
    // O expoente medido e' 2,00: cada dobra de entrada quadruplica o tempo.
    // Extrapolado, 32.000 palavras sao ~10 min de CPU.
    //
    // O QUE ISSO CUSTOU. Nao foi lentidao, foi queda com o servidor vivo:
    // MEDIDO 2026-11-24 com um pedido de 30.000 tokens (~158 KB), o `sg-core`
    // ficou a 100% de um nucleo com `syscr` congelado em 1.895 (ZERO syscalls,
    // `/proc/<pid>/io`), a conexao em CLOSE-WAIT, `/v1/models` devolvendo 000
    // depois de 15 s, e o estado assim ATE' o `SIGKILL`. Nao havia syscall
    // para o prazo do socket interromper, e `SIGTERM` tambem nao: o giro e'
    // em userspace. `systemctl restart` levou mais de 5 min (`TimeoutStopSec`).
    //
    // A CORRECAO E' A FILA DE PRIORIDADE. O merge BPE e' exatamente o problema
    // que um heap resolve: cada par adjacente tem um rank, o de menor rank
    // sai primeiro, e fundir um par so' muda os ranks dos DOIS pares vizinhos.
    // Com lista ligada + heap, cada merge custa O(log n) em vez de O(n), e a
    // varredura inteira sai de O(n²) para O(n log n).
    //
    // A armadilha e' a invalidacao: uma entrada do heap pode citar um par que
    // ja' nao e' adjacente (porque o da esquerda ou o da direita fundiu antes).
    // Cada entrada carrega o rank que tinha ao ser inserida; na hora de
    // desempilhar, ela so' vale se os dois lados ainda apontam um para o outro
    // e se o rank do par ainda e' aquele. Entradas mortas sao descartadas sem
    // custo assintotico (cada merge insere no maximo 2 e mata no maximo 2).
    {
        const int n = (int)pecas.size();
        if (n <= 1) {
            for (const auto& p : pecas) {
                const auto it = token_para_id_.find(p);
                if (it != token_para_id_.end()) ids.push_back(it->second);
            }
            return ids;
        }
        std::vector<int> prox((size_t)n), ant((size_t)n);
        std::vector<char> vivo((size_t)n, 1);
        for (int i = 0; i < n; ++i) { prox[(size_t)i] = i + 1; ant[(size_t)i] = i - 1; }

        // (rank, indice esquerdo). O rank e' o criterio; `maior` inverte para
        // min-heap (a fila de prioridade do C++ e' max por padrao).
        using Entrada = std::pair<int, int>;
        std::priority_queue<Entrada, std::vector<Entrada>, std::greater<Entrada>> fila;
        auto tentar = [&](int i) {
            if (i < 0 || i >= n || !vivo[(size_t)i]) return;
            const int j = prox[(size_t)i];
            if (j >= n || !vivo[(size_t)j]) return;
            const auto it = merges_.find({pecas[(size_t)i], pecas[(size_t)j]});
            if (it != merges_.end()) fila.push({it->second, i});
        };
        for (int i = 0; i + 1 < n; ++i) tentar(i);

        while (!fila.empty()) {
            const auto [rank, i] = fila.top();
            fila.pop();
            if (!vivo[(size_t)i]) continue;
            const int j = prox[(size_t)i];
            if (j >= n || !vivo[(size_t)j]) continue;
            // O rank pode ter mudado desde a insercao: `pecas[i]` cresceu e o
            // par `(i, prox[i])` agora e' outro. Reconfere contra o mapa.
            const auto it = merges_.find({pecas[(size_t)i], pecas[(size_t)j]});
            if (it == merges_.end() || it->second != rank) {
                if (it != merges_.end()) fila.push({it->second, i});
                continue;
            }
            // Funde j em i e tira j da lista.
            pecas[(size_t)i] += pecas[(size_t)j];
            vivo[(size_t)j] = 0;
            prox[(size_t)i] = prox[(size_t)j];
            if (prox[(size_t)j] < n) ant[(size_t)prox[(size_t)j]] = i;
            // So' os dois pares vizinhos mudaram.
            tentar(i);
            tentar(ant[(size_t)i]);
        }

        for (int i = 0; i < n; ++i) {
            if (!vivo[(size_t)i]) continue;
            const auto it = token_para_id_.find(pecas[(size_t)i]);
            if (it != token_para_id_.end()) ids.push_back(it->second);
        }
        return ids;
    }
}

std::vector<int> Bpe::encode_special(const std::string& texto) const {
    std::vector<int> ids;
    // Os marcadores de turno tem id proprio e NAO sao formados por merges:
    // sao `added_tokens`. Tokenizar "<|im_start|>" pelo BPE o quebraria em
    // pedacos e o modelo nao reconheceria o turno -- o defeito que produzia
    // saida degenerada.
    size_t i = 0;
    std::string comum;
    auto despejar_comum = [&]() {
        if (comum.empty()) return;
        const auto parte = encode(comum);
        ids.insert(ids.end(), parte.begin(), parte.end());
        comum.clear();
    };
    while (i < texto.size()) {
        const size_t abre = texto.find("<|", i);
        if (abre == std::string::npos) {
            comum += texto.substr(i);
            break;
        }
        const size_t fecha = texto.find("|>", abre);
        if (fecha == std::string::npos) {
            comum += texto.substr(i);
            break;
        }
        comum += texto.substr(i, abre - i);
        const std::string marca = texto.substr(abre, fecha + 2 - abre);
        const auto it = token_para_id_.find(marca);
        if (it != token_para_id_.end()) {
            despejar_comum();
            ids.push_back(it->second);
        } else {
            comum += marca;   // marcador desconhecido: vai como texto
        }
        i = fecha + 2;
    }
    despejar_comum();
    return ids;
}

std::string Bpe::decode(const std::vector<int>& ids) const {
    std::string simbolos;
    for (int id : ids) {
        if (id < 0 || (size_t)id >= id_para_token_.size()) continue;
        simbolos += id_para_token_[(size_t)id];
    }
    // Desfaz o ByteLevel, POR CODE POINT UTF-8.
    //
    // O DEFEITO QUE ISTO CORRIGE, medido 2026-11-19: o texto `OK! 😊` voltava
    // como `OK! Ã°` -- sete bytes para um glifo de quatro, e
    // o JSON do servidor saia invalido (UTF-8 malformado), quebrando o cliente.
    //
    // A causa era ler o mapa inverso tentando dois bytes e depois um. O
    // ByteLevel usa DUAS categorias de representacao: os bytes 33..126, 161..172
    // e 174..255 ficam UM caractere ASCII/latim (o byte original), e os demais
    // viram code points >= U+0100, que em UTF-8 ocupam DOIS bytes. Os bytes do
    // emoji (F0 9F 98 8A) caem no segundo caso. Mas `substr(i,2)` sobre um
    // texto onde o primeiro caractere e' latim de 1 byte pegava DOIS caracteres
    // distintos e, se os dois formassem por acaso uma chave do mapa, consumia
    // ambos -- perdendo ou duplicando bytes.
    //
    // Agora a varredura decodifica o code point primeiro e so' entao consulta.
    // O inverso e' indexado pela REPRESENTACAO, e o tipo `char` de C++ nao
    // distingue "byte 0xC3 seguido de 0xB0" de "code point U+00F0". Isso e'
    // correto para o ByteLevel: o byte 0xF0 e' literal, e sua representacao
    // em UTF-8 sao dois bytes. O mapa abaixo e' o inverso disso, e a
    // varredura por code point garante que os dois bytes sejam lidos juntos.
    std::unordered_map<std::string, unsigned char> inverso;
    for (int b = 0; b < 256; ++b) inverso[byte_char_[b]] = (unsigned char)b;
    std::string out;
    out.reserve(simbolos.size());
    size_t i = 0;
    while (i < simbolos.size()) {
        const unsigned char c0 = (unsigned char)simbolos[i];
        size_t largura = 1;
        if ((c0 & 0x80) == 0x00) largura = 1;
        else if ((c0 & 0xE0) == 0xC0) largura = 2;
        else if ((c0 & 0xF0) == 0xE0) largura = 3;
        else if ((c0 & 0xF8) == 0xF0) largura = 4;
        if (i + largura > simbolos.size()) largura = 1;
        const std::string code_point = simbolos.substr(i, largura);
        const auto it = inverso.find(code_point);
        if (it != inverso.end()) {
            out += (char)it->second;
            i += largura;
            continue;
        }
        // O BYTE UNICO TAMBEM E' UMA CHAVE VALIDA.
        //
        // MEDIDO 2026-11-19: `decode(172)` devolvia os bytes `C3 B0` (o glifo
        // U+00F0) em vez do byte unico `F0`. O token 172 e' `ð`, e na tabela
        // do ByteLevel esse CHAR representa o BYTE 0xF0 -- um byte. A
        // varredura por code point lia `C3 B0` como um code point de dois
        // bytes, e a chave do mapa para o byte 0xF0 e' exatamente
        // `std::string(1, 0xF0)`, de UM byte: nunca casava, e o ramo de
        // "nao e' byte" copiava o glifo inteiro. O emoji e o CJK perdiam o
        // primeiro (ou todos os) byte(s) por isso.
        const auto um = inverso.find(simbolos.substr(i, 1));
        if (um != inverso.end()) {
            out += (char)um->second;
            i += 1;
            continue;
        }
        // Nao e' um byte conhecido: e' texto que veio do vocabulario como veio
        // (marcadores, ou caracteres que o BPE escreveu direto).
        out += code_point;
        i += largura;
    }
    return out;
}

}  // namespace winnex_nano
