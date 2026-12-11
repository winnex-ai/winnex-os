// prompts.cpp — o corpo do prompt vem de um arquivo, escolhido por nome.
//
// Ver `include/winnex/prompts.hpp` para o defeito que isto fecha.
//
// A REGRA QUE GOVERNA ESTE ARQUIVO: o motor não opina sobre o texto. Ele
// MONTA o que o arquivo diz, na ordem que o arquivo diz, e recusa o que não
// sabe montar em vez de ignorar. Um motor que engole uma seção desconhecida
// faz o operador achar que a sua instrução entrou.
//
// BSL 1.1 | Winnex Brasil Solucoes Empresariais LTDA-ME
#include "winnex/prompts.hpp"

#include "winnex/credentials.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>

namespace winnex {
namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

//: A ORDEM EM QUE O CORPO É MONTADO, e ela não é arbitrária.
//:
//: `harness` primeiro porque diz o que é o ambiente; `contexto` e `turnos`
//: depois porque são as duas economias que o agente precisa respeitar; o resto
//: (persona, idioma, tarefa) por último, porque o que fica no FIM do system
//: prompt é o que o modelo obedece com mais força — e é onde o operador deve
//: pôr a instrução que mais importa para ele.
const std::vector<std::string>& ordem_padrao() {
    static const std::vector<std::string> ordem = {
        "intro", "harness", "contexto", "turnos", "persona", "idioma", "tarefa",
    };
    return ordem;
}

}  // namespace

const std::vector<std::string>& prompts_secoes_conhecidas() { return ordem_padrao(); }

std::string PromptSet::corpo() const {
    std::string out;
    // A ORDEM DECLARADA MANDA; o que estiver no mapa e não estiver nela entra
    // depois, em ordem alfabética. Isso é deliberado: um arquivo que declara
    // uma seção nova não faz o motor recusá-la por não estar na lista — ele a
    // põe no fim, onde o operador pode vê-la e movê-la para onde quiser.
    std::vector<std::string> nomes;
    for (const auto& n : (ordem.empty() ? ordem_padrao() : std::vector<std::string>(ordem))) {
        if (secoes.count(n)) nomes.push_back(n);
    }
    for (const auto& [n, _] : secoes) {
        if (std::find(nomes.begin(), nomes.end(), n) == nomes.end()) nomes.push_back(n);
    }

    bool primeiro = true;
    for (const auto& n : nomes) {
        const auto it = secoes.find(n);
        if (it == secoes.end() || it->second.empty()) continue;
        if (!primeiro) out += "\n\n";
        out += it->second;
        primeiro = false;
    }
    return out;
}

std::string prompts_path() {
    if (const char* override = std::getenv("WNNEX_PROMPTS"); override && *override) {
        return override;
    }
    std::error_code ec;

    // A MESMA ORDEM DO `providers_path()`, e pelo mesmo motivo medido: um
    // binário instalado e uma cópia editada pelo usuário moram em lugares
    // diferentes, e procurar num só faz o segundo ser invisível.
    const fs::path beside = fs::path(credentials_path()).parent_path() / "prompts.json";
    if (fs::exists(beside, ec)) return beside.string();

    const fs::path self = fs::weakly_canonical(fs::path("/proc/self/exe"), ec);
    if (!ec) {
        fs::path directory = self.parent_path();
        for (int up = 0; up < 3 && !directory.empty(); ++up) {
            const fs::path candidate = directory / "prompts.json";
            if (fs::exists(candidate, ec)) return candidate.string();
            if (directory.parent_path() == directory) break;
            directory = directory.parent_path();
        }
        const fs::path base = self.parent_path();
        const fs::path candidates[] = {
            base / ".." / "share" / "winnex-code" / "prompts.json",
            base / "share" / "winnex-code" / "prompts.json",
        };
        for (const auto& candidate : candidates) {
            if (fs::exists(candidate, ec)) return fs::weakly_canonical(candidate, ec).string();
        }
    }
    return beside.string();   // devolve o lugar onde ele deveria estar
}

bool prompts_load(const std::string& caminho,
                  std::map<std::string, PromptSet>* conjuntos,
                  std::string* padrao,
                  std::string* erro) {
    conjuntos->clear();
    padrao->clear();

    std::error_code ec;
    if (!fs::exists(caminho, ec)) {
        if (erro) *erro = "no prompts file at " + caminho;
        return false;
    }
    std::ifstream entrada(caminho);
    if (!entrada) {
        if (erro) *erro = "cannot read " + caminho;
        return false;
    }
    json raiz;
    try {
        entrada >> raiz;
    } catch (const std::exception& exc) {
        if (erro) *erro = std::string("invalid JSON in ") + caminho + ": " + exc.what();
        return false;
    }

    if (!raiz.contains("conjuntos") || !raiz["conjuntos"].is_object()) {
        if (erro) *erro = caminho + ": missing \"conjuntos\" object";
        return false;
    }
    *padrao = raiz.value("default", "");

    const auto conhecidas = ordem_padrao();
    for (const auto& [nome, corpo] : raiz["conjuntos"].items()) {
        if (!corpo.is_object()) {
            if (erro) *erro = caminho + ": conjunto \"" + nome + "\" is not an object";
            return false;
        }
        PromptSet conjunto;
        conjunto.nome = nome;
        conjunto.descricao = corpo.value("descricao", "");

        if (corpo.contains("ordem") && corpo["ordem"].is_array()) {
            for (const auto& item : corpo["ordem"]) {
                if (item.is_string()) conjunto.ordem.push_back(item.get<std::string>());
            }
        }
        if (!corpo.contains("secoes") || !corpo["secoes"].is_object()) {
            if (erro) *erro = caminho + ": conjunto \"" + nome + "\" has no \"secoes\"";
            return false;
        }
        for (const auto& [secao, texto] : corpo["secoes"].items()) {
            // ── SEÇÃO DESCONHECIDA É ERRO, NÃO AVISO ─────────────────────
            //
            // Um `harnes` (com um "s") seria montado no fim do corpo por
            // `PromptSet::corpo()` e o operador nunca saberia que a sua seção
            // entrou fora de ordem — ou, pior, que o texto dele substituiu
            // nada. Recusar com o nome é o que transforma o erro de digitação
            // num erro visível.
            if (std::find(conhecidas.begin(), conhecidas.end(), secao) == conhecidas.end()) {
                if (erro) {
                    *erro = caminho + ": conjunto \"" + nome + "\" has unknown section \"" +
                            secao + "\" (known: ";
                    for (std::size_t i = 0; i < conhecidas.size(); ++i) {
                        *erro += (i ? ", " : "") + conhecidas[i];
                    }
                    *erro += ")";
                }
                return false;
            }
            if (!texto.is_string()) {
                if (erro) *erro = caminho + ": section \"" + secao + "\" is not a string";
                return false;
            }
            conjunto.secoes[secao] = texto.get<std::string>();
        }
        (*conjuntos)[nome] = std::move(conjunto);
    }

    if (conjuntos->empty()) {
        if (erro) *erro = caminho + ": no prompt set defined";
        return false;
    }
    // O `default` do arquivo pode apontar para um conjunto que não existe. É
    // erro do ARQUIVO, e ele aparece na primeira vez que alguém não pedir um
    // nome — que é o caso mais comum.
    if (!padrao->empty() && conjuntos->count(*padrao) == 0) {
        if (erro) *erro = caminho + ": default \"" + *padrao + "\" is not one of the sets";
        return false;
    }
    return true;
}

bool prompts_pick(const std::map<std::string, PromptSet>& conjuntos,
                  const std::string& padrao,
                  const std::string& nome,
                  PromptSet* saida,
                  std::string* erro) {
    std::string escolhido = nome;
    if (escolhido.empty()) {
        if (padrao.empty()) {
            if (erro) *erro = "no prompt set named and the file declares no default";
            return false;
        }
        escolhido = padrao;
    }
    const auto it = conjuntos.find(escolhido);
    if (it == conjuntos.end()) {
        if (erro) {
            *erro = "unknown prompt set \"" + escolhido + "\" (available: ";
            bool primeiro = true;
            for (const auto& [n, _] : conjuntos) {
                if (!primeiro) *erro += ", ";
                *erro += n;
                primeiro = false;
            }
            *erro += ")";
        }
        return false;
    }
    *saida = it->second;
    return true;
}

PromptSet prompts_embutido() {
    // ── O CORPO DE ANTES, PARTIDO EM SEÇÕES ──────────────────────────────
    //
    // É o mesmo texto que estava em `main.cpp` como uma constante só (1.844
    // chars). Partido, ele passa a ser o conjunto que vale quando não há
    // arquivo — e o operador pode copiá-lo e editar só a seção que quer.
    //
    // Ele NÃO foi encurtado de propósito: encurtar o corpo muda como o agente
    // se comporta, e isso exige teste de tarefa, não de token. O que muda hoje
    // é QUEM escolhe o texto, não qual é o texto.
    PromptSet p;
    p.nome = "embutido";
    p.descricao = "o corpo que estava compilado no binário";
    p.secoes["intro"] =
        "You are an agent working with the user toward their goals, using your own judgment.";
    p.secoes["harness"] =
        "# Harness\n"
        " - Text you output outside of tool use is shown to the user as plain text.\n"
        " - Prefer the dedicated file tools over shell commands when one fits.\n"
        " - Reference code as file_path:line_number.\n"
        " - For actions that are hard to reverse, confirm first unless told to proceed.\n"
        " - Report outcomes faithfully: if a command failed, say so with its output.\n"
        " - When the task is done, say so in one short sentence.";
    p.secoes["contexto"] =
        "# Context is your scarcest resource\n"
        "Every tool result stays in the conversation and is re-sent on every later\n"
        "turn. A single careless command can cost more than the whole task.\n"
        "\n"
        " - Never list a large directory in full (`ls -la`, `find`). Narrow first:\n"
        "   `ls dir | head -20`, or `grep -l <term> dir/*` to find what you need.\n"
        " - Never `cat` a file to read it; use Read, which numbers the lines and\n"
        "   lets you take a range.\n"
        " - When a corpus is large, search it instead of enumerating it:\n"
        "   `grep -rl \"<term>\" corpus/ | head -10`, then Read only those files.\n"
        " - One good search beats ten reads. If a result is long, say what you\n"
        "   learned and move on rather than reading more of the same.";
    p.secoes["turnos"] =
        "# Turns are your second scarcest resource\n"
        "Every turn re-sends the whole conversation. An agent that spends its\n"
        "first three turns finding out what is in the directory has already paid\n"
        "for the work once before starting it.\n"
        "\n"
        " - If you already know the file, Read it. Do not Glob, then Grep, then\n"
        "   Read: that is three turns for one fact.\n"
        " - When two tool calls do not depend on each other, send both in the same\n"
        "   response instead of one per turn.\n"
        " - For a task with more than two steps, call TodoWrite first. The list is\n"
        "   re-stated to you every turn, and it is what you still have after the\n"
        "   conversation is compacted.";
    p.ordem = ordem_padrao();
    return p;
}

}  // namespace winnex
