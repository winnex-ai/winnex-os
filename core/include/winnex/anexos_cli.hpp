// anexos_cli.hpp — as rotas de diagnóstico de anexo e de memória.
//
// POR QUE ESTE ARQUIVO EXISTE
// ---------------------------
// O gateway chamava quatro rotas que este binário não tinha:
//
//     --listar-anexos      o painel de documentos da conversa
//     --resumo-anexos      as frações de participação (o produto)
//     --medir-atribuicao   mede e PERSISTE as frações
//     --escada             a memória em %, por degrau
//
// MEDIDO 2026-11-21: o `subprocess` do gateway voltava `exit=2` ("is not an
// option this build accepts"), o gateway capturava a exceção e devolvia
// estrutura vazia COM STATUS 200. O `/demo/relevancia` registrou 43.566
// respostas 200 que eram, todas, essa falha silenciosa. O painel mostrava "—"
// em todo documento e o log de requests dizia "saúde".
//
// O CONTRATO É O DO GATEWAY, NÃO O MEU
// ------------------------------------
// Cada rota devolve uma única linha JSON em stdout, com os campos que o
// `gateway.py` já lê (`resumo.get("documentos")`, `escada.get("degraus")`,
// ...). O formato foi lido do consumidor; um campo com outro nome produziria
// um painel vazio com HTTP 200 — o defeito que este arquivo corrige.
//
// NENHUMA DELAS CHAMA O MODELO. Custam zero token e existem para que a medição
// tenha um dono no motor, e não uma segunda implementação em Python.
//
// BSL 1.1 | pay@winnex.ai

#ifndef WINNEX_ANEXOS_CLI_HPP
#define WINNEX_ANEXOS_CLI_HPP

#include <string>

#include "winnex/cli_options.hpp"

#include <cstdint>
#include <vector>

namespace winnex {

// O diretório da sessão em vigor: `$WNNEX_SESSION_DIR` quando há uma, o padrão
// do usuário quando não há.
//
// ── POR QUE ISTO É PÚBLICO, E NÃO UM DETALHE DESTE ARQUIVO ────────────────
// MEDIDO 2026-12-01: o `main.cpp` derivava o diretório da trilha WORM por conta
// própria (`default_session_dir()`), SEM olhar `$WNNEX_SESSION_DIR`. O gateway
// manda a variável e procura a trilha em `<sessão>/worm/`; o motor gravava em
// `~/.winnex-agent/worm/`. As duas pontas nunca se encontravam, e o painel
// reportava `trilha_legivel: False` em 100% dos turnos — com a trilha existindo
// no disco, em outro lugar.
//
// Uma função e não duas: "onde fica a sessão" é um fato só, e a segunda
// implementação dele diverge no primeiro caso em que a variável importa.
std::string diretorio_da_sessao();

// O caminho do registro de uma sessão.
//
// A sessão é `$WNNEX_SESSION_DIR` quando há uma; sem ela, o diretório padrão do
// usuário — o mesmo que o resto do motor usa. O registro mora em
// `<sessão>/anexos.jsonl`, e é lá que o gateway grava e lê.
std::string registro_de_anexos_da_sessao();

// O texto com os bytes inválidos removidos, como sequência UTF-8.
//
// ── POR QUE ELA EXPORTA, E NÃO FICA SÓ NO `anexos.cpp` ────────────────────
//
// A rota `--extrair-texto-json` devolve o texto dentro de um JSON, e
// `nlohmann::json` ABORTA o processo num byte inválido (`type_error.316`) a
// menos que o `dump` receba `error_handler_t::replace`. Isso resolve o dump e
// não resolve o texto: o consumidor recebe U+FFFD no lugar do byte e não
// distingue "o documento tinha um caractere estranho" de "a extração perdeu
// alguma coisa". Limpar na entrada é a primeira defesa, e é a que dá ao
// chamador um texto cujo comprimento significa algo.
//
// É um envoltório fino: a implementação continua no anônimo do `anexos.cpp`,
// que é onde nasceu e onde tem o comentário que a explica. Duas cópias da
// mesma regra divergem no primeiro caso que uma trata e a outra não.
std::string utf8_validado_publico(const std::string& entrada);

// Executa a rota pedida, se alguma. Devolve -1 quando nenhuma se aplica (o caso
// comum: uma tarefa normal), ou o código de saída quando rodou.
//
// A separação é a mesma das outras rotas de diagnóstico: o `Options` diz QUAL,
// esta função FAZ. Quem não pediu nenhuma não paga nada.
int run_anexos_diagnostics(const Options& options);

//: Lê o arquivo `--vetores`, com os TRECHOS quando ele tem o formato `WNXC`.
//:
//: ── POR QUE OS TEXTOS SAEM JUNTO (2026-11-25) ────────────────────────────
//: O `ler_vetores` original devolve só os vetores: serve à MEDIÇÃO, que
//: compara cossenos e não precisa do texto. O bloco do prompt precisa dos
//: dois — o vetor para escolher o trecho e o texto para pôr no prompt.
//:
//: Mandar só os índices e reabrir o PDF no motor custaria a extração inteira
//: (0,33 s para 1,5 MB, e minutos para um livro) a cada turno. O texto já
//: está no arquivo; não usá-lo seria pagar duas vezes pelo mesmo trabalho.
//:
//: `dono[i]` é o índice do anexo a que o trecho `i` pertence. `textos` vem
//: vazio no formato antigo — e aí o chamador cai no ranking padrão.
bool ler_vetores_com_textos(const std::string& caminho, int dim,
                           std::vector<std::vector<float>>* vetores,
                           std::string* erro,
                           std::vector<std::uint32_t>* dono,
                           std::vector<std::string>* textos,
                           std::vector<std::string>* shas = nullptr,
                           //: A página de cada chunk (formato WNXD).
                           //: Vazio nos formatos anteriores, e aí o bloco
                           //: cita o nome do arquivo sem endereço (§177).
                           std::vector<std::uint32_t>* paginas = nullptr);

}  // namespace winnex

#endif  // WINNEX_ANEXOS_CLI_HPP
