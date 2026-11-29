// roteador.cpp — a ferramenta certa, escolhida pelo host.
//
// Ver roteador.hpp para o problema e a divisão de trabalho. Este arquivo tem
// três partes: o vocabulário, o cosseno contra os gatilhos, e a extração do
// alvo (número de página, nome de tabela) que a pergunta contém.
//
// ── SEM `regex`, E A RAZÃO É MEDIDA ────────────────────────────────────
//
// O §23 proíbe regex para decidir estrutura de documento, e o motivo prático
// aparece aqui: `\d+` casa com "12 de março", "R$ 208,00" e "v2.1.3". O número
// de página que o visitante pede vem SEMPRE depois de uma palavra-âncora
// ("página 208", "page 208", "capítulo 3"), e é essa vizinhança que separa os
// casos — não o padrão. `numero_ancorado` lê a âncora como texto e o número
// como texto, sem máquina de estados.

#include "winnex/roteador.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <string>
#include <vector>

#include "winnex/http.hpp"
#include "winnex/anexo.hpp"
#include "winnex/message.hpp"

namespace winnex {

namespace {

// ── UTF-8: A ÂNCORA ACENTUADA NÃO É O MESMO BYTE QUE A SEM ACENTO ───────
//
// MEDIDO 2026-11-26, no teste: `numero_ancorado("resuma a página 12", …)`
// devolvia 0. A causa não era o casamento — era a COMPARAÇÃO.
//
// "página" em UTF-8 é `p \xc3 \xa1 g i n a`; "pagina" é `p a g i n a`. São
// strings diferentes, e `find` as trata como diferentes com razão. O
// `tolower` não ajuda: ele só mexe em ASCII, e os dois bytes de `á` ficam
// como estão.
//
// A correção dobra o texto para ASCII antes de comparar. Não é transliteração
// completa — é o conjunto que aparece em âncora de documento em português:
// á à â ã ä é ê ë í î ï ó ô õ ö ú û ü ç ñ. Cobre "página", "capítulo",
// "seção", "tabela", "índice" e os plurais.
//
// O que NÃO se faz: ignorar a diferença. Comparar bytes crus faria o sistema
// entender "pagina" e não "página" — e o visitante que escreve com acento é o
// caso comum, não a exceção.
std::string dobrar_para_ascii(const std::string& s);

std::string minusculo(const std::string& s) {
    const std::string dobrado = dobrar_para_ascii(s);
    std::string r;
    r.reserve(dobrado.size());
    for (unsigned char c : dobrado) r.push_back(static_cast<char>(std::tolower(c)));
    return r;
}

// A tabela é explícita porque `iconv` traria locale, e locale é estado global
// que muda o resultado de uma função pura.
std::string dobrar_para_ascii(const std::string& s) {
    static const std::pair<const char*, char> kTabela[] = {
        {"\xc3\xa1", 'a'}, {"\xc3\xa0", 'a'}, {"\xc3\xa2", 'a'},
        {"\xc3\xa3", 'a'}, {"\xc3\xa4", 'a'},
        {"\xc3\xa9", 'e'}, {"\xc3\xa8", 'e'}, {"\xc3\xaa", 'e'}, {"\xc3\xab", 'e'},
        {"\xc3\xad", 'i'}, {"\xc3\xac", 'i'}, {"\xc3\xae", 'i'}, {"\xc3\xaf", 'i'},
        {"\xc3\xb3", 'o'}, {"\xc3\xb2", 'o'}, {"\xc3\xb4", 'o'},
        {"\xc3\xb5", 'o'}, {"\xc3\xb6", 'o'},
        {"\xc3\xba", 'u'}, {"\xc3\xb9", 'u'}, {"\xc3\xbb", 'u'}, {"\xc3\xbc", 'u'},
        {"\xc3\xa7", 'c'}, {"\xc3\xb1", 'n'},
        {"\xc3\x81", 'A'}, {"\xc3\x80", 'A'}, {"\xc3\x82", 'A'},
        {"\xc3\x83", 'A'}, {"\xc3\x84", 'A'},
        {"\xc3\x89", 'E'}, {"\xc3\x88", 'E'}, {"\xc3\x8a", 'E'}, {"\xc3\x8b", 'E'},
        {"\xc3\x8d", 'I'}, {"\xc3\x8c", 'I'}, {"\xc3\x8e", 'I'}, {"\xc3\x8f", 'I'},
        {"\xc3\x93", 'O'}, {"\xc3\x92", 'O'}, {"\xc3\x94", 'O'},
        {"\xc3\x95", 'O'}, {"\xc3\x96", 'O'},
        {"\xc3\x9a", 'U'}, {"\xc3\x99", 'U'}, {"\xc3\x9b", 'U'}, {"\xc3\x9c", 'U'},
        {"\xc3\x87", 'C'}, {"\xc3\x91", 'N'},
    };
    std::string r;
    r.reserve(s.size());
    std::size_t i = 0;
    while (i < s.size()) {
        bool trocou = false;
        if (static_cast<unsigned char>(s[i]) == 0xc3 && i + 1 < s.size()) {
            for (const auto& par : kTabela) {
                if (s[i] == par.first[0] && s[i + 1] == par.first[1]) {
                    r.push_back(par.second);
                    i += 2;
                    trocou = true;
                    break;
                }
            }
        }
        if (!trocou) r.push_back(s[i++]);
    }
    return r;
}

// Um pedaço de texto é "palavra" se todos os caracteres são alfanuméricos ou
// acentuados. Usado para casar a âncora em fronteira de palavra: "page" não
// pode casar dentro de "pager", e "página" não pode casar dentro de "páginas"
// sem que a função saiba que está no plural — e ela sabe, porque compara o
// prefixo até o primeiro caractere não-letra.
bool letra(unsigned char c) {
    return std::isalnum(c) != 0 || c >= 0x80;   // UTF-8 multibyte conta como letra
}

// ── MONTAR O ARGUMENTO É O QUE SEPARA ESCOLHER DE FINGIR ────────────────
//
// Devolve o JSON de entrada, ou string vazia quando o host NÃO SABE montá-lo.
// Vazio significa "não escolha esta ferramenta" — e é a resposta certa para
// toda ferramenta cujo argumento depende de informação que o host não tem.
//
// O que o host SABE montar hoje:
//   Read  com página  — o número está ancorado no texto da pergunta;
//   Grep              — o termo é o que sobra depois das palavras de comando.
//
// O que ele NÃO sabe, e por isso não escolhe:
//   Bash/SQL     — exige o esquema da tabela, que está no CSV/banco e não
//                  foi lido; inventar `SELECT *` produz erro ou, pior, uma
//                  resposta sobre a tabela errada.
//   Write/Edit   — exige o conteúdo/caminho, que é o trabalho inteiro.
//
// A lista curta é deliberada. Cada ferramenta que o host passa a montar tem
// de vir com o teste que prova o argumento, não só a intenção.
std::string montar_argumento(const Gatilho& g, const std::string& pergunta,
                             const std::vector<std::string>& anexos) {
    if (g.ferramenta == "Grep" && !anexos.empty()) {
        // O TERMO: as palavras significativas da pergunta, sem as de comando.
        // "procure a palavra traição no livro" -> "traicao". O que se remove
        // são as palavras que aparecem em toda pergunta de busca; o resto é
        // o termo, e ele não é adivinhado.
        static const char* kComando[] = {
            "procure", "procura", "busque", "busca", "encontre", "acha", "ache",
            "pesquise", "onde", "em", "que", "parte", "do", "da", "de", "no",
            "na", "o", "a", "os", "as", "um", "uma", "texto", "documento",
            "arquivo", "livro", "pdf", "anexado", "anexo", "fala", "sobre",
            "search", "find", "for", "the", "in", "file", "text", "about"};
        const std::string baixo = minusculo(pergunta);
        std::string termo;
        std::size_t i = 0;
        while (i < baixo.size()) {
            while (i < baixo.size() && !letra(static_cast<unsigned char>(baixo[i]))) ++i;
            const std::size_t ini = i;
            while (i < baixo.size() && letra(static_cast<unsigned char>(baixo[i]))) ++i;
            if (ini == i) break;
            const std::string palavra = baixo.substr(ini, i - ini);
            bool eh_comando = false;
            for (const char* c : kComando) {
                if (palavra == c) { eh_comando = true; break; }
            }
            if (eh_comando) continue;
            if (palavra.size() < 3) continue;   // "a", "de", "em" já saíram
            if (!termo.empty()) termo += " ";
            termo += palavra;
        }
        if (termo.empty()) return {};           // só palavras de comando

        std::string entrada = "{\"pattern\":\"";
        for (const unsigned char ch : termo) {
            if (ch == '"' || ch == '\\') { entrada += '\\'; entrada += static_cast<char>(ch); }
            else entrada += static_cast<char>(ch);
        }
        entrada += "\",\"path\":\"";
        entrada += anexos.front();
        entrada += "\"}";
        return entrada;
    }

    // `Bash`, `Write`, `Edit` e o resto: o host não sabe o argumento.
    return {};
}

}  // namespace

std::vector<Gatilho> gatilhos_padrao() {
    // O VOCABULÁRIO É UMA LISTA DE DADOS, NÃO DE CÓDIGO.
    //
    // Cada linha diz "esta frase significa esta ferramenta". Acrescentar uma
    // ferramenta nova é acrescentar uma linha aqui — não mexer em `if`. As
    // descrições são frases que um visitante escreveria, não nomes de função:
    // o vetor tem de ficar perto da PERGUNTA, não da implementação.
    return {
        // ── Ler uma página de um PDF ─────────────────────────────────────
        {"Read", "resuma a pagina do livro", "pagina"},
        {"Read", "o que diz o capitulo do documento", "pagina"},
        {"Read", "leia a pagina numero do pdf anexado", "pagina"},
        {"Read", "qual o conteudo da secao do texto", "pagina"},
        {"Read", "read page of the attached pdf", "pagina"},
        {"Read", "conteudo da ultima pagina do documento", "pagina"},

        // ── Consultar dados ─────────────────────────────────────────────
        {"Bash", "faca uma consulta sql na tabela do banco de dados", "tabela"},
        {"Bash", "quantas linhas tem a tabela e qual a media da coluna", "tabela"},
        {"Bash", "consulte o banco de dados e some os valores", "tabela"},
        {"Bash", "query the sqlite database and count the rows", "tabela"},

        // ── Planilha ────────────────────────────────────────────────────
        {"Bash", "leia a planilha do excel e some a coluna", "planilha"},
        {"Bash", "quantas linhas tem a planilha e qual o total", "planilha"},
        {"Bash", "faca uma operacao na planilha xlsx e calcule", "planilha"},

        // ── Procurar dentro de um arquivo grande ────────────────────────
        {"Grep", "procure a palavra dentro do documento anexado", ""},
        {"Grep", "em que parte do texto fala sobre o assunto", ""},
        {"Grep", "search for the term inside the attached file", ""},

        // ── Criar ou alterar código ─────────────────────────────────────
        {"Write", "crie um aplicativo que faz", ""},
        {"Write", "crie um arquivo com o codigo", ""},
        {"Write", "gere um programa em python que", ""},
        {"Edit", "corrija o erro no arquivo do codigo", ""},
    };
}

int numero_ancorado(const std::string& pergunta,
                    const std::vector<std::string>& ancoras,
                    int teto) {
    const std::string baixo = minusculo(pergunta);
    for (const auto& ancora_bruta : ancoras) {
        const std::string ancora = minusculo(ancora_bruta);
        if (ancora.empty()) continue;
        std::size_t pos = 0;
        while ((pos = baixo.find(ancora, pos)) != std::string::npos) {
            // FRONTEIRA À ESQUERDA: a âncora não pode começar no meio de uma
            // palavra. "page" dentro de "pager" e "tabela" dentro de
            // "tabelas" são o mesmo risco; o lado direito é livre porque
            // plural é o caso comum.
            const bool esquerda_ok = pos == 0 || !letra(static_cast<unsigned char>(baixo[pos - 1]));
            if (!esquerda_ok) {
                pos += ancora.size();
                continue;
            }
            // Pula a âncora e o que fica entre ela e o número.
            //
            // ── PULAR LETRAS SOLTAS ERA O DEFEITO ────────────────────────
            //
            // A versão anterior pulava `n`, `o` e `º` como CARACTERES, para
            // aceitar "página nº 33". MEDIDO no teste: "pagina numero 33"
            // devolvia 0, porque o laço consumia o `n`, parava no `u` de
            // "umero" e desistia.
            //
            // A palavra inteira é o que se pula, não a letra. As permitidas
            // são as que aparecem entre a âncora e o número numa pergunta
            // real — "nº", "numero", "no", "number" —, e a comparação é por
            // palavra completa.
            static const char* kPonteiros[] = {"numero", "number", "num", "no", "n"};
            std::size_t i = pos + ancora.size();
            for (;;) {
                const std::size_t antes = i;
                while (i < baixo.size() && (baixo[i] == ' ' || baixo[i] == ':' ||
                                            baixo[i] == '.' || baixo[i] == '#')) {
                    ++i;
                }
                // "º" em UTF-8 é C2 BA; volta_para_ascii deixa passar, então
                // ele é tratado como separador aqui.
                if (i + 1 < baixo.size() &&
                    static_cast<unsigned char>(baixo[i]) == 0xc2 &&
                    static_cast<unsigned char>(baixo[i + 1]) == 0xba) {
                    i += 2;
                    continue;
                }
                bool pulou_palavra = false;
                for (const char* ponteiro : kPonteiros) {
                    const std::size_t n = std::strlen(ponteiro);
                    if (baixo.compare(i, n, ponteiro) != 0) continue;
                    // Palavra completa: o que vem depois não pode ser letra.
                    const std::size_t fim = i + n;
                    if (fim < baixo.size() && letra(static_cast<unsigned char>(baixo[fim]))) {
                        continue;
                    }
                    i = fim;
                    pulou_palavra = true;
                    break;
                }
                if (!pulou_palavra && i == antes) break;   // nada mudou: sai
            }
            if (i >= baixo.size() || !std::isdigit(static_cast<unsigned char>(baixo[i]))) {
                pos += ancora.size();
                continue;
            }
            // O número: dígitos consecutivos.
            long long valor = 0;
            const std::size_t inicio = i;
            while (i < baixo.size() && std::isdigit(static_cast<unsigned char>(baixo[i]))) {
                valor = valor * 10 + (baixo[i] - '0');
                if (valor > teto) return 0;   // não é uma página: é um preço, um ano
                ++i;
            }
            if (i == inicio) {
                pos += ancora.size();
                continue;
            }
            // E DEPOIS DO NÚMERO: `208,00` é dinheiro, não página. Um
            // separador decimal imediatamente após os dígitos desqualifica.
            if (i < baixo.size() && (baixo[i] == ',' || baixo[i] == '.')) {
                pos = i + 1;
                continue;
            }
            return static_cast<int>(valor);
        }
    }
    return 0;
}

namespace {

//: O encoder. Uma chamada por pergunta, e ela é a MESMA que o gateway já usa
//: para os documentos — mesmo modelo, mesmo espaço, mesmo cosseno.
//:
//: Devolve lista vazia quando não há encoder: o chamador então não escolhe
//: ferramenta nenhuma. Isto NÃO é um fallback silencioso — o rastreamento em
//: `motivo` diz por quê, e o `Client` segue sem ferramenta, que é o
//: comportamento de antes desta classe existir.
std::vector<std::vector<float>> vetores_do_encoder(const std::vector<std::string>& textos) {
    const char* url = std::getenv("WINNEX_EMBED_URL");
    if (url == nullptr || *url == '\0' || textos.empty()) return {};

    std::string corpo = "{\"input\":[";
    for (std::size_t i = 0; i < textos.size(); ++i) {
        if (i != 0) corpo += ",";
        corpo += "\"";
        for (const unsigned char c : textos[i]) {
            if (c == '"' || c == '\\') { corpo += '\\'; corpo += static_cast<char>(c); }
            else if (c == '\n') corpo += "\\n";
            else if (c < 0x20) { /* fora de controle */ }
            else corpo += static_cast<char>(c);
        }
        corpo += "\"";
    }
    corpo += "],\"model\":\"embedding\"}";

    const std::string destino = std::string(url) + "/v1/embeddings";
    // `post` mora em `winnex`, não num `winnex::http` — o header declara as
    // funções soltas. O teste de compilação pegou isto, que é o trabalho dele.
    //
    // ── ENCODER FORA DO AR NÃO É EXCEÇÃO: É `{}` (§148) ─────────────────
    //
    // MEDIDO 2026-11-30: com `WINNEX_EMBED_URL` apontando para uma porta sem
    // listener, `winnex::post` levanta `std::runtime_error("connect failed:
    // ...")` de `http.cpp:90`. Esta função não protegia a chamada, e a
    // exceção subia até `main` — que a deixou escapar (`terminate`).
    //
    // O efeito no produto: **um encoder indisponível derrubava o agente**, em
    // vez de seguir sem medição. O código abaixo JÁ trata o caso de "sem
    // vetores" (`vetores.size() != textos.size()` -> "encoder indisponivel"),
    // e essa intenção estava escrita — só não era alcançável, porque a
    // exceção acontecia antes do retorno.
    //
    // O teste `roteador` falhava com `Subprocess aborted` exatamente por
    // isto, e apontar o teste para outra porta seria esconder o defeito:
    // qualquer porta morta em produção produzia o mesmo aborto.
    std::string resposta_body;
    long resposta_status = 0;
    try {
        const auto resposta = winnex::post(destino, corpo,
                                           Headers{{"content-type", "application/json"}}, 120);
        resposta_status = resposta.status;
        resposta_body = resposta.body;
    } catch (const std::exception&) {
        // Sem encoder: o chamador recebe vazio e escolhe sem medição —
        // que é o comportamento declarado em `escolher_ferramenta`.
        return {};
    }
    if (resposta_status != 200) return {};

    try {
        const auto dados = json::parse(resposta_body);
        std::vector<std::vector<float>> saida;
        for (const auto& item : dados.at("data")) {
            saida.push_back(item.at("embedding").get<std::vector<float>>());
        }
        return saida;
    } catch (const std::exception&) {
        return {};
    }
}

double cosseno(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty() || a.size() != b.size()) return 0.0;
    double ponto = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ponto += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return ponto / (std::sqrt(na) * std::sqrt(nb));
}

}  // namespace

FerramentaEscolhida escolher_ferramenta(const std::string& pergunta,
                                        const std::vector<std::string>& anexos,
                                        const std::vector<Gatilho>& vocabulario,
                                        double minimo) {
    FerramentaEscolhida escolha;
    if (pergunta.empty() || vocabulario.empty()) return escolha;

    // TODOS OS GATILHOS NUM PEDIDO SÓ. A pergunta é a primeira entrada e os
    // gatilhos vêm depois: uma requisição ao encoder custa ~40 ms quentes, e
    // uma por gatilho custaria 21 × 40 ms por turno.
    std::vector<std::string> textos;
    textos.reserve(vocabulario.size() + 1);
    textos.push_back(pergunta);
    for (const auto& g : vocabulario) textos.push_back(g.descricao);

    const auto vetores = vetores_do_encoder(textos);
    if (vetores.size() != textos.size()) {
        escolha.motivo = "encoder indisponivel; sem escolha de ferramenta";
        return escolha;
    }

    // ORDENA TODOS E SÓ ENTÃO FILTRA. Escolher o máximo e depois verificar se
    // ele é viável descartaria a segunda melhor opção por um motivo que não
    // tem a ver com a pergunta ("não há PDF anexo") — e devolveria "nada a
    // fazer" quando havia uma alternativa boa.
    struct Candidato { std::size_t indice; double nota; };
    std::vector<Candidato> ordem;
    ordem.reserve(vocabulario.size());
    for (std::size_t i = 0; i < vocabulario.size(); ++i) {
        ordem.push_back({i, cosseno(vetores[0], vetores[i + 1])});
    }
    std::sort(ordem.begin(), ordem.end(),
              [](const Candidato& a, const Candidato& b) { return a.nota > b.nota; });

    // ── O NÚMERO ANCORADO DECIDE ANTES DO COSSENO ───────────────────────
    //
    // MEDIDO 2026-11-26 com o encoder vivo, contra os gatilhos reais:
    //
    //   "analise o livro"                       Read/pagina = 0,750
    //   "faça um resumo da pagina 208 a 209"    Read/pagina = 0,771
    //
    // Os dois ficam a 0,021 de distância. Nenhum limiar separa esses dois
    // casos, e o motivo é que eles falam do MESMO assunto — o cosseno mede
    // assunto, e a diferença entre eles não é de assunto.
    //
    // O que separa é a única coisa que muda o que fazer: uma pergunta NOMEIA
    // a página e a outra não. Isso é um fato do texto, não uma medida de
    // proximidade, e `numero_ancorado` o responde exatamente.
    //
    // Então a ordem é: o número primeiro, o cosseno como desempate do resto.
    // O cosseno continua governando o que não tem alvo nomeável (Write,
    // Bash/SQL, Grep) — onde ele mede bem: 0,744 para "crie um aplicativo"
    // contra 0,432 para a segunda opção.
    if (!anexos.empty()) {
        // ── O TETO É O NÚMERO DE PÁGINAS DO ARQUIVO, NÃO UM NÚMERO ESCOLHIDO ──
        //
        // A primeira versão usava `2000` — um teto escolhido, e portanto a
        // forma que o TREE §23 proíbe ("número escolhido por intuição e
        // chamado de medido").
        //
        // O §23-bis item 5 dá a regra que substitui: "não infere nada; a
        // página é um FATO do arquivo". E o fato existe: `paginas_do_pdf()`
        // devolve o número real, e o `Read` já o usa (`tools.cpp:320`) para
        // recusar "não há página 400" num livro de 137.
        //
        // Sem contagem legível (PDF corrompido, ou arquivo que não é PDF), o
        // teto cai para 1: nenhuma página é lida, e o host não escolhe. É
        // melhor que um teto inventado deixar passar "página 9999" e a
        // ferramenta falhar no contexto do modelo.
        const int total_paginas = winnex::paginas_do_pdf(anexos.front());
        if (total_paginas > 0) {
            const int pagina =
                numero_ancorado(pergunta, {"pagina", "page", "pg"}, total_paginas);
            if (pagina > 0) {
                escolha.nome = "Read";
                escolha.entrada_json = "{\"file_path\":\"" + anexos.front() +
                                       "\",\"page\":" + std::to_string(pagina) + "}";
                escolha.motivo = "pergunta nomeia a pagina " + std::to_string(pagina) +
                                 " de " + std::to_string(total_paginas) +
                                 "; o numero e' um fato do arquivo";
                escolha.pontuacao = 1.0;   // fato do texto, não medida
                return escolha;
            }
        } else {
            escolha.motivo = "nao consegui ler o numero de paginas de " +
                             anexos.front() + "; sem teto real, nao escolho Read";
        }
    }

    for (const auto& c : ordem) {
        if (c.nota < minimo) break;          // a lista está ordenada: nada abaixo passa
        const Gatilho& g = vocabulario[c.indice];

        // ── A VIABILIDADE, VERIFICADA ANTES DE ESCOLHER ─────────────────
        //
        // `Read` com página precisa de um PDF no turno. Escolher a ferramenta
        // e falhar depois seria pior que não escolher: o resultado dela entra
        // no prompt, e um erro de ferramenta ensina o modelo a ignorar o
        // bloco inteiro.
        if (g.ferramenta == "Read" && anexos.empty()) continue;
        if (g.ferramenta == "Grep" && anexos.empty()) continue;
        // `Read` só se escolhe com página nomeada, e isso já foi decidido
        // acima — se chegou aqui, não havia número. Pular evita que um
        // gatilho de assunto ("resuma o livro") vire leitura da página 1.
        if (g.ferramenta == "Read") continue;

        // ── SEM ARGUMENTO, NÃO HÁ FERRAMENTA ────────────────────────────
        //
        // MEDIDO 2026-11-26, com o vocabulário real e o encoder vivo:
        //
        //   "analise o livro"          -> Grep   {}     ← sem padrão
        //   "resumo da pagina 208"     -> Bash   {}     ← sem comando
        //   "quantas linhas a tabela"  -> Bash   {}     ← sem SQL
        //
        // Uma escolha com `{}` é PIOR que nenhuma escolha. Ela produz um
        // resultado de erro que entra no contexto como turno de ferramenta,
        // e o modelo recebe "Grep falhou: falta o padrão" — ruído que ensina
        // a ignorar o bloco. A regra do arquivo já dizia isto para o `Read`
        // ("escolher a ferramenta e falhar depois seria pior"); ela vale para
        // todas.
        //
        // Escolher bem exige montar o argumento. `Read` com página sabe
        // (o número está no texto). `Grep` precisa do termo — que está no
        // texto mas exige saber qual. `Bash` precisa do comando — que exige
        // saber o esquema da tabela. Enquanto o host não sabe montar o
        // argumento, ele NÃO escolhe, e o modelo responde com o que tem.
        //
        // Isto é a diferença entre "o host decide" e "o host finge decidir".
        const std::string entrada = montar_argumento(g, pergunta, anexos);
        if (entrada.empty()) {
            // ── A SEGUNDA OPÇÃO NÃO PODE SER POR MOTIVO ERRADO ──────────
            //
            // MEDIDO 2026-11-26: "faca uma consulta sql na tabela vendas",
            // com um PDF no turno, escolhia `Grep` no PDF. O gatilho de SQL
            // casou primeiro (certo), o host não sabe montar o SQL, e o laço
            // CAÍA PARA O PRÓXIMO — que era o `Grep`, sobre um documento que
            // não tem nada a ver com a pergunta.
            //
            // Um resultado de `Grep` sobre o PDF errado é pior que nenhum:
            // ele entra no contexto como se fosse a resposta da pergunta, e o
            // modelo redige em cima dele. Quando o melhor casamento do
            // vocabulário é uma ferramenta que o host não sabe montar, o host
            // NÃO TROCA DE FERRAMENTA — ele não escolhe nenhuma.
            //
            // A alternativa certa para esta pergunta é o modelo responder
            // que precisa do arquivo de dados, não um grep no livro.
            escolha.nome.clear();
            escolha.motivo = "o melhor casamento e' '" + g.descricao +
                             "' (cosseno " + std::to_string(c.nota).substr(0, 4) +
                             "), mas o host nao sabe montar o argumento de " +
                             g.ferramenta + "; nao escolhe nada em vez de "
                             "cair para uma ferramenta de assunto diferente";
            return escolha;
        }
        escolha.nome = g.ferramenta;
        escolha.pontuacao = c.nota;
        escolha.entrada_json = entrada;
        escolha.motivo = "gatilho '" + g.descricao + "' (cosseno " +
                         std::to_string(c.nota).substr(0, 4) + ")";
        return escolha;
    }

    escolha.nome.clear();
    escolha.motivo = "nenhum gatilho acima de " + std::to_string(minimo).substr(0, 4);
    return escolha;
}

}  // namespace winnex
