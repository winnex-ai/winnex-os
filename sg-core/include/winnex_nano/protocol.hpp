// protocol.hpp — ler `system` e `content` de um corpo Anthropic/OpenAI.
//
// POR QUE ESTE ARQUIVO EXISTE, SEPARADO DO `serve.cpp`
// ---------------------------------------------------
// O defeito que ele corrige passou despercebido por três dias porque a lógica
// morava dentro de uma função de 900 linhas, sem teste, atrás de um servidor
// que exige GPU e 20 s de carga para subir. O parser é PURO: entra uma string
// JSON, sai texto. Não precisa de modelo, de socket nem de cwd — e por isso o
// teste dele roda em milissegundos e falha quando o defeito volta.
//
// O DEFEITO, MEDIDO EM 2026-11-21
// -------------------------------
// A versão anterior concatenava TODA string do array `content`, inclusive os
// nomes das chaves. Com o corpo real que o `winnex-code` envia:
//
//     enviado:  [{"type":"text","text":"ola"}]
//     modelo:   "textolatytypetext"
//
// e o `system`, cujo primeiro bloco é
// `{"type":"text","text":"...","cache_control":{"type":"ephemeral"}}`,
// começava com `cache_controltypeephemeraltext`. A assinatura apareceu na
// resposta que o visitante leu: `The input "textolat" does not appear to be a
// complete query`.
//
// O CONTRATO, QUE É O DO PROTOCOLO
// --------------------------------
//   "texto"                              -> o texto
//   [{"type":"text","text":"..."}, ...]  -> a concatenação dos `text`
//   outro bloco (`tool_use`, `image`, ...) -> NADA
//
// Bloco que não é texto contribui com nada de propósito: este servidor não faz
// function calling, e entregar ao modelo o nome da chave de um bloco que ele
// não pode usar é pior que não entregar bloco nenhum.
//
// BSL 1.1 | pay@winnex.ai

#ifndef WINNEX_NANO_PROTOCOL_HPP
#define WINNEX_NANO_PROTOCOL_HPP

#include <cctype>
#include <cstddef>
#include <string>
#include <vector>

namespace winnex_nano {
namespace protocol {

// Avança por um valor JSON a partir de `i`. Devolve o índice do primeiro byte
// DEPOIS do valor. Não valida a sintaxe: um corpo malformado devolve um limite
// qualquer, e quem chama trata o resultado como vazio.
inline std::size_t pular_valor(const std::string& s, std::size_t i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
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
            if (s[i] == '"') { i = pular_valor(s, i); continue; }
            if (s[i] == c) ++prof;
            else if (s[i] == fecha) { --prof; if (prof == 0) return i + 1; }
            ++i;
        }
        return i;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    return i;
}

// Desfaz os escapes de uma string JSON. Entrada: o CONTEÚDO entre aspas.
inline std::string desescapar_json(const std::string& bruto) {
    std::string out;
    out.reserve(bruto.size());
    for (std::size_t i = 0; i < bruto.size(); ++i) {
        if (bruto[i] == '\\' && i + 1 < bruto.size()) {
            const char n = bruto[++i];
            switch (n) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'u': {
                    if (i + 4 < bruto.size()) {
                        unsigned cp = 0;
                        bool ok = true;
                        for (int k = 1; k <= 4; ++k) {
                            const char h = bruto[i + static_cast<std::size_t>(k)];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
                            else { ok = false; break; }
                        }
                        if (!ok) { out += n; break; }
                        i += 4;
                        if (cp < 0x80) {
                            out += static_cast<char>(cp);
                        } else if (cp < 0x800) {
                            out += static_cast<char>(0xC0 | (cp >> 6));
                            out += static_cast<char>(0x80 | (cp & 0x3F));
                        } else {
                            out += static_cast<char>(0xE0 | (cp >> 12));
                            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                            out += static_cast<char>(0x80 | (cp & 0x3F));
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

// O valor de uma chave NO NÍVEL DE TOPO de um objeto já delimitado.
//
// Percorrer só o primeiro nível é o que impede que uma pergunta contendo
// `"role":` — um JSON colado no texto — seja lida como a chave da mensagem.
inline bool valor_de(const std::string& obj, const std::string& chave,
                     std::size_t* ini, std::size_t* fim) {
    if (obj.empty() || obj[0] != '{') return false;
    std::size_t i = 1;
    while (i < obj.size() && obj[i] != '}') {
        while (i < obj.size() && (std::isspace(static_cast<unsigned char>(obj[i]))
                                  || obj[i] == ',')) ++i;
        if (i >= obj.size() || obj[i] != '"') break;
        const std::size_t fim_chave = pular_valor(obj, i);
        if (fim_chave < i + 2) break;
        const std::string nome = desescapar_json(obj.substr(i + 1, fim_chave - i - 2));
        i = fim_chave;
        while (i < obj.size() && (std::isspace(static_cast<unsigned char>(obj[i]))
                                  || obj[i] == ':')) ++i;
        const std::size_t fim_valor = pular_valor(obj, i);
        if (nome == chave) {
            *ini = i;
            *fim = fim_valor;
            return true;
        }
        i = fim_valor;
    }
    return false;
}

// O texto de um campo `content`/`system`, PELO PROTOCOLO — não pela forma.
// Ver a nota do topo do arquivo para o contrato e para o defeito que ele evita.
inline std::string texto_do_campo(const std::string& valor) {
    if (valor.empty()) return {};
    if (valor[0] == '"') {
        if (valor.size() < 2) return {};
        return desescapar_json(valor.substr(1, valor.size() - 2));
    }
    if (valor[0] != '[') return {};   // nem string, nem array: não é do protocolo

    std::string out;
    std::size_t p = 0;
    while (p < valor.size()) {
        const std::size_t abre = valor.find('{', p);
        if (abre == std::string::npos) break;
        const std::size_t fecha = pular_valor(valor, abre);
        if (fecha <= abre) break;
        const std::string bloco = valor.substr(abre, fecha - abre);

        std::size_t ti = 0, tf = 0;
        std::string tipo;
        if (valor_de(bloco, "type", &ti, &tf) && tf > ti + 1) {
            tipo = desescapar_json(bloco.substr(ti + 1, tf - ti - 2));
        }
        // Sem `type`, o bloco é tratado como texto: é a forma mais antiga do
        // protocolo, e recusá-la quebraria um cliente que só manda `text`.
        if (tipo.empty() || tipo == "text") {
            std::size_t vi = 0, vf = 0;
            if (valor_de(bloco, "text", &vi, &vf)) {
                if (vf > vi && bloco[vi] == '"') {
                    out += desescapar_json(bloco.substr(vi + 1, vf - vi - 2));
                }
            }
        }
        p = fecha;
    }
    return out;
}

// Uma mensagem do array `messages`, já com o texto resolvido.
struct Mensagem {
    std::string role;
    std::string content;
};

// Extrai o array `messages` de um corpo de requisição.
inline std::vector<Mensagem> ler_mensagens(const std::string& corpo) {
    std::vector<Mensagem> out;
    std::size_t ini = 0, fim = 0;
    if (!valor_de(corpo, "messages", &ini, &fim)) return out;
    const std::string arr = corpo.substr(ini, fim - ini);
    std::size_t p = 0;
    while (p < arr.size()) {
        const std::size_t abre = arr.find('{', p);
        if (abre == std::string::npos) break;
        const std::size_t fecha = pular_valor(arr, abre);
        if (fecha <= abre) break;
        const std::string obj = arr.substr(abre, fecha - abre);
        Mensagem m;
        std::size_t a = 0, b = 0;
        if (valor_de(obj, "role", &a, &b) && b > a + 1 && obj[a] == '"') {
            m.role = desescapar_json(obj.substr(a + 1, b - a - 2));
        }
        if (valor_de(obj, "content", &a, &b)) {
            m.content = texto_do_campo(obj.substr(a, b - a));
        }
        out.push_back(std::move(m));
        p = fecha;
    }
    return out;
}

}  // namespace protocol
}  // namespace winnex_nano

#endif  // WINNEX_NANO_PROTOCOL_HPP
