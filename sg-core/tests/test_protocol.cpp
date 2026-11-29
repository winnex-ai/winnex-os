// test_protocol.cpp — o texto que o modelo recebe, pelo protocolo.
//
// POR QUE ESTE ARQUIVO EXISTE
// ---------------------------
// MEDIDO 2026-11-21, em produção: o demo público respondia
//
//     visitante: "ola"
//     motor:     The input "textolat" does not appear to be a complete query
//
// `textolat` é `"text"` + `ola` + `"type"` + `"text"` — os nomes das chaves JSON
// do bloco, concatenados ao texto. O `serve.cpp` antigo pegava TODA string do
// array `content`, inclusive as chaves, e o mesmo acontecia com o `system`, que
// começava com `cache_controltypeephemeraltext`.
//
// O DEFEITO SOBREVIVEU TRÊS DIAS PORQUE NÃO TINHA TESTE. O parser morava dentro
// de uma função de 900 linhas, atrás de um servidor que exige GPU e 20 s de
// carga para subir. Nenhum teste em milissegundos olhava o texto que o modelo
// recebe — e era exatamente esse texto que estava errado.
//
// O QUE É AFIRMADO
// ----------------
// Cada caso abaixo é um corpo REAL, não inventado, e o que ele afirma é o texto
// que o modelo lê:
//
//   1. `content` string                   -> o texto, sem nada em volta;
//   2. `content` em blocos (a forma do
//      `winnex-code`)                     -> só o `text`, sem `type`/`text`;
//   3. `system` string                    -> o texto;
//   4. `system` em blocos com
//      `cache_control`                    -> só o `text`, sem `cache_control`;
//   5. bloco que não é texto (`tool_use`,
//      `image`)                           -> nada (este servidor não faz
//                                             function calling; ver serve.cpp);
//   6. vários blocos de texto            -> concatenados na ordem;
//   7. pergunta que CONTÉM um JSON       -> `valor_de` não confunde as chaves
//      de dentro do texto                    aninhadas com as do objeto;
//   8. escapes (`\n`, `\"`, `é`)    -> desfeitos;
//   9. corpo malformado                  -> vazio, sem crash.
//
// O CASO 7 É O QUE JUSTIFICA O PARSER DE TOPO. A versão anterior procurava
// `"role"` com `find`, em qualquer profundidade: um visitante que colasse um
// JSON na pergunta trocava a chave da mensagem.
//
// BSL 1.1 | pay@winnex.ai

#include "winnex_nano/protocol.hpp"

#include <cstdio>
#include <string>

namespace {

int falhas = 0;

void check(bool ok, const char* o_que, const std::string& obtido,
           const std::string& esperado) {
    if (ok) {
        std::printf("  ok   %s\n", o_que);
        return;
    }
    ++falhas;
    std::printf("  FAIL %s\n       esperado: %s\n       obtido:   %s\n",
                o_que, esperado.c_str(), obtido.c_str());
}

void igual(const std::string& obtido, const std::string& esperado, const char* o_que) {
    check(obtido == esperado, o_que, obtido, esperado);
}

// O texto da primeira mensagem de um corpo, que é o que o `serve.cpp` entrega
// ao tokenizador.
std::string texto_da_primeira(const std::string& corpo) {
    const auto mensagens = winnex_nano::protocol::ler_mensagens(corpo);
    return mensagens.empty() ? std::string() : mensagens.front().content;
}

}  // namespace

int main() {
    using winnex_nano::protocol::texto_do_campo;
    using winnex_nano::protocol::ler_mensagens;

    std::printf("protocol: o texto que vai ao modelo\n");

    // ── 1. `content` como string ──────────────────────────────────────────
    {
        const std::string corpo =
            R"json({"model":"qwen3-4b","messages":[{"role":"user","content":"ola"}]})json";
        igual(texto_da_primeira(corpo), "ola", "content string passa direto");
    }

    // ── 2. `content` em blocos — A FORMA DO winnex-code ───────────────────
    {
        // Corpo capturado de um proxy entre o motor e este servidor.
        const std::string corpo =
            R"json({"model":"qwen3-4b","messages":[{"role":"user",)json"
            R"json("content":[{"type":"text","text":"responda apenas: ok"}]}]})json";
        const std::string texto = texto_da_primeira(corpo);
        igual(texto, "responda apenas: ok", "content em blocos: só o texto");
        check(texto.find("type") == std::string::npos, "content em blocos: sem a chave `type`",
              texto, "<sem `type`>");
        check(texto.find("text") == texto.find("responda") - 0 ||
                  texto.find("text") == std::string::npos,
              "content em blocos: sem a chave `text` colada", texto, "<sem `text`>");
    }

    // ── 3. `system` como string ───────────────────────────────────────────
    {
        const std::string corpo =
            R"json({"system":"Você é um agente.","messages":[{"role":"user","content":"oi"}]})json";
        std::size_t a = 0, b = 0;
        const bool achou = winnex_nano::protocol::valor_de(corpo, "system", &a, &b);
        check(achou, "`system` é encontrado no topo do corpo", achou ? "sim" : "não", "sim");
        igual(achou ? texto_do_campo(corpo.substr(a, b - a)) : std::string(),
              "Você é um agente.", "system string passa direto");
    }

    // ── 4. `system` em blocos com `cache_control` — O SEGUNDO DEFEITO ─────
    {
        // Forma real que o `client.cpp:42` envia.
        const std::string corpo =
            R"json({"system":[{"type":"text","text":"You are an agent.",)json"
            R"json("cache_control":{"type":"ephemeral"}}],)json"
            R"json("messages":[{"role":"user","content":"oi"}]})json";
        std::size_t a = 0, b = 0;
        winnex_nano::protocol::valor_de(corpo, "system", &a, &b);
        const std::string texto = texto_do_campo(corpo.substr(a, b - a));
        igual(texto, "You are an agent.", "system em blocos: só o texto");
        check(texto.find("cache_control") == std::string::npos,
              "system em blocos: sem `cache_control`", texto, "<sem cache_control>");
        check(texto.find("ephemeral") == std::string::npos,
              "system em blocos: sem `ephemeral`", texto, "<sem ephemeral>");
    }

    // ── 5. bloco que não é texto não contribui ────────────────────────────
    {
        const std::string blocos =
            R"json([{"type":"tool_use","id":"t1","name":"Read","input":{"path":"x"}},)json"
            R"json({"type":"text","text":"depois da ferramenta"}])json";
        igual(texto_do_campo(blocos), "depois da ferramenta",
              "tool_use não vira texto; o bloco de texto seguinte sim");
    }
    {
        // DELIMITADOR CUSTOMIZADO, E NAO O PARENTESE-ASPA PADRAO.
        //
        // O corpo termina em tres fecha-chaves, fecha-colchete, aspa, e o
        // parentese-aspa do fim fecha um raw string literal comum -- o
        // compilador continua lendo o que vem depois como codigo, e o teste
        // afirmava sobre uma string truncada. Foi o que fez este caso
        // "falhar" com o texto do caso ANTERIOR: o literal invadia o bloco
        // de cima.
        const std::string blocos =
            R"json([{"type":"image","source":{"type":"base64","data":"AAAA"}}])json";
        igual(texto_do_campo(blocos), "", "image não vira texto nem base64");
    }

    // ── 6. vários blocos de texto, na ordem ───────────────────────────────
    {
        const std::string blocos =
            R"json([{"type":"text","text":"um "},{"type":"text","text":"dois"}])json";
        igual(texto_do_campo(blocos), "um dois", "vários blocos concatenam na ordem");
    }

    // ── 7. JSON colado na pergunta não troca a chave da mensagem ──────────
    {
        // O visitante colou um JSON. Antes, o `find('"role"')` do nível errado
        // podia casar ESTE, e a mensagem perdia o texto real.
        const std::string corpo =
            R"json({"messages":[{"role":"user","content":"veja: {\"role\":\"assistant\"} e diga"}]})json";
        igual(texto_da_primeira(corpo), "veja: {\"role\":\"assistant\"} e diga",
              "JSON dentro do texto não é lido como chave");
    }

    // ── 8. escapes ────────────────────────────────────────────────────────
    {
        const std::string blocos =
            R"json([{"type":"text","text":"linha1\nlinha2\t\"aspas\" é"}])json";
        igual(texto_do_campo(blocos), "linha1\nlinha2\t\"aspas\" é", "escapes são desfeitos");
    }

    // ── 9. corpo malformado devolve vazio, sem crash ──────────────────────
    {
        igual(texto_do_campo(""), "", "string vazia devolve vazio");
        igual(texto_do_campo("nao-e-json"), "", "não-JSON devolve vazio");
        igual(texto_do_campo("[{"), "", "array truncado devolve vazio");
        const auto vazio = ler_mensagens("");
        check(vazio.empty(), "corpo vazio não produz mensagem",
              std::to_string(vazio.size()), "0");
    }

    // ── A REGRESSÃO, NA FORMA DO SINTOMA ──────────────────────────────────
    // O texto que o visitante leu como resposta, reproduzido: se o parser
    // voltar a concatenar chaves, `textolat` volta a aparecer.
    {
        const std::string corpo =
            R"json({"messages":[{"role":"user","content":[{"type":"text","text":"ola"}]}]})json";
        const std::string texto = texto_da_primeira(corpo);
        check(texto.find("textola") == std::string::npos,
              "regressão: `textola` não aparece", texto, "<sem textola>");
        check(texto.find("typetext") == std::string::npos,
              "regressão: `typetext` não aparece", texto, "<sem typetext>");
        igual(texto, "ola", "regressão: o modelo lê exatamente `ola`");
    }

    if (falhas == 0) {
        std::printf("protocol: todos os casos passaram\n");
        return 0;
    }
    std::printf("protocol: %d falha(s)\n", falhas);
    return 1;
}
