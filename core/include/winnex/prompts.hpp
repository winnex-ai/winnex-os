// prompts.hpp — o corpo do prompt, escolhido por NOME e não embutido no código.
//
// O DEFEITO QUE ISTO FECHA (2026-12-11)
// -------------------------------------
// O prompt do agente era uma constante C++ (`default_prompt`, 1.844 chars,
// ~461 tokens) somada a outras constantes: `_DIRETIVA_RESPOSTA` no gateway,
// as seções `# Harness`, `# Context is your scarcest resource` e `# Turns are
// your second scarcest resource`. Quem operava o produto não escolhia nada:
// o corpo do prompt era o que o binário decidisse, e mudá-lo exigia recompilar.
//
// Medido na produção: 2.700 tokens de contexto fixo por pedido, dos quais 430
// eram essas três seções. A 5,65 ms por token de entrada, 2,4 s por turno.
// Um operador que quisesse um agente mais enxuto — ou um tom diferente, ou
// outra língua — não tinha onde pedir.
//
// O QUE MUDA
// ----------
// O corpo passa a ser um CONJUNTO NOMEADO num arquivo (`prompts.json`), e o
// usuário escolhe qual usar. O código deixa de ter opinião sobre o texto.
//
//   prompts.json
//     {
//       "default": "agente",
//       "conjuntos": {
//         "agente": { "descricao": "...", "secoes": { "harness": "...", ... } },
//         "enxuto": { "secoes": { "harness": "..." } }
//       }
//     }
//
// A ordem das seções é a de `ordem`, declarada no arquivo — a ordem do corpo
// importa (o que vem por último é o que o modelo obedece com mais força), e
// deixá-la implícita na ordem de um `map` seria deixar o acaso decidir.
//
// TRÊS REGRAS QUE NÃO SÃO DECORATIVAS
// -----------------------------------
//   1. Conjunto pedido e inexistente é ERRO, não queda para o padrão. Uma
//      queda silenciosa faria o operador achar que escolheu um corpo e estar
//      rodando outro — o mesmo defeito que o §54.9 registra para índice.
//   2. Sem `prompts.json`, o corpo embutido continua valendo e o motivo é
//      impresso. Um binário que perde o arquivo não pode ficar mudo.
//   3. Seção desconhecida no arquivo é ERRO. Um `harnes` (com um "s") seria
//      ignorado e o operador não saberia que a sua seção nunca entrou.
//
// BSL 1.1 | Winnex Brasil Solucoes Empresariais LTDA-ME
#ifndef WINNEX_PROMPTS_HPP
#define WINNEX_PROMPTS_HPP

#include <map>
#include <string>
#include <vector>

namespace winnex {

//: Um conjunto nomeado de seções de prompt.
struct PromptSet {
    std::string nome;
    std::string descricao;
    //: nome da seção -> texto. A ordem em que entram está em `ordem`.
    std::map<std::string, std::string> secoes;
    //: Os nomes na ordem em que o corpo é montado.
    std::vector<std::string> ordem;

    bool vazio() const { return secoes.empty(); }

    //: O corpo inteiro, na ordem declarada. Seções vazias não entram.
    std::string corpo() const;
};

//: O arquivo de conjuntos, na ordem de busca que `providers_path()` já usa.
std::string prompts_path();

//: Carrega os conjuntos. `erro` explica o motivo quando devolve false.
bool prompts_load(const std::string& caminho,
                  std::map<std::string, PromptSet>* conjuntos,
                  std::string* padrao,
                  std::string* erro);

//: O conjunto pedido, ou o padrão do arquivo quando `nome` é vazio.
//:
//: `nome` inexistente NÃO cai no padrão: devolve false com o motivo, e a
//: lista dos que existem — um erro sem a lista manda a pessoa adivinhar.
bool prompts_pick(const std::map<std::string, PromptSet>& conjuntos,
                  const std::string& padrao,
                  const std::string& nome,
                  PromptSet* saida,
                  std::string* erro);

//: As seções que o motor conhece. Nome fora desta lista é erro, porque uma
//: seção que o motor não sabe montar nunca entraria no corpo em silêncio.
const std::vector<std::string>& prompts_secoes_conhecidas();

//: O corpo embutido, para quando não há arquivo. É o mesmo texto de antes,
//: particionado nas seções que agora podem ser substituídas.
PromptSet prompts_embutido();

}  // namespace winnex

#endif  // WINNEX_PROMPTS_HPP
