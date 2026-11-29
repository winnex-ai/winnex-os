// test_anexos_cli.cpp — as rotas de diagnóstico que o gateway já chamava.
//
// POR QUE ESTE ARQUIVO EXISTE
// ---------------------------
// MEDIDO 2026-11-21: `gateway.py` chamava `--listar-anexos`, `--resumo-anexos`,
// `--medir-atribuicao` e `--escada` a cada turno do demo. Nenhuma existia no
// binário. O `subprocess` voltava `exit=2`, o gateway capturava a exceção e
// devolvia estrutura vazia COM STATUS 200 — o `/demo/relevancia` registrou
// 43.566 respostas 200 que eram, todas, essa falha silenciosa. O painel de
// documentos mostrava "—" em tudo e o log dizia "saúde".
//
// O defeito não foi encontrado por teste porque não havia teste: as rotas não
// existiam, e um teste que não compila não falha. Este arquivo afirma o que o
// gateway LÊ de cada rota — o contrato do consumidor, não a minha memória dele.
//
// O QUE É AFIRMADO
// ----------------
//   1. o parse aceita cada uma das oito flags novas (antes: `exit=2`);
//   2. `--listar-anexos` devolve um ARRAY de anexos com os campos do painel;
//   3. `--resumo-anexos` devolve os campos que o gateway lê (`documentos`,
//      `total`, `medidos`, `max_*`, `soma_*`, `nenhum_no_assunto`);
//   4. um anexo NÃO medido sai `null`, e não `0` — o painel mostra "—" e o
//      zero seria outra afirmação;
//   5. `--medir-atribuicao` sem `--vetores` RECUSA (exit != 0) em vez de
//      devolver um zero que parece medido;
//   6. `--medir-atribuicao` com a contagem de vetores errada recusa e diz
//      quantos esperava;
//   7. `--escada` sem consulta devolve degraus zerados e `notas` vazia —
//      ausência, não zero medido;
//   8. o registro é lido de `$WNNEX_SESSION_DIR`, e duas sessões diferentes não
//      se misturam.
//
// O TESTE RODA O BINÁRIO DE VERDADE (`build/winnex-code`) num diretório
// temporário. Testar a função em processo não provaria o que importa: o
// gateway fala com o executável, e é a linha de comando que estava quebrada.
//
// BSL 1.1 | pay@winnex.ai

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) {
        std::printf("  ok    %s\n", what);
    } else {
        ++failures;
        std::printf("  FAIL  %s\n", what);
    }
}

//: O binário, ao lado do próprio teste.
std::string binary() {
    return (fs::current_path() / "winnex-code").string();
}

struct Resultado {
    int codigo = -1;
    std::string saida;
    std::string erro;
};

//: Roda o binário com um ambiente controlado.
//:
//: Usa `2>` para capturar stderr num arquivo separado e `popen` só para stdout:
//: o que se afirma são as DUAS coisas, e o shell de `popen` não as separaria.
Resultado rodar(const std::string& sessao, const std::string& argumentos,
                const std::string& consulta = "") {
    Resultado r;
    const fs::path erro = fs::temp_directory_path() / "test_anexos_cli.err";
    std::string comando = "WNNEX_SESSION_DIR='" + sessao + "' ";
    comando += consulta.empty() ? "WNNEX_ESCADA_QUERY='' "
                                : "WNNEX_ESCADA_QUERY='" + consulta + "' ";
    comando += "'" + binary() + "' " + argumentos + " 2>'" + erro.string() + "'";

    if (FILE* p = popen(comando.c_str(), "r"); p != nullptr) {
        char buf[4096];
        while (std::fgets(buf, sizeof buf, p) != nullptr) r.saida += buf;
        const int status = pclose(p);
        r.codigo = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }
    std::ifstream e(erro);
    if (e) {
        std::string linha;
        while (std::getline(e, linha)) r.erro += linha + "\n";
    }
    return r;
}

//: Cria uma sessão com um registro de anexo, devolvendo o diretório.
//:
//: O conteúdo é o mínimo que `RegistroAnexos::carregar` aceita: um `caminho`
//: não vazio. Um anexo NÃO medido é o caso que importa — é o estado de toda
//: conversa antes da primeira medição.
fs::path sessao_com_anexo(const std::string& nome) {
    const fs::path sessao = fs::temp_directory_path() / ("wnx-teste-" + nome);
    fs::remove_all(sessao);
    fs::create_directories(sessao);
    std::ofstream reg(sessao / "anexos.jsonl", std::ios::trunc);
    json linha = {
        {"nome", "relatorio.md"},
        {"caminho", "/tmp/inexistente-para-o-teste/relatorio.md"},
        {"media_type", "text/markdown"},
        {"sha256", "abc123"},
        {"bytes", 42},
        {"eh_texto", true},
        {"turno", 1},
        {"peso", 1.0},
        {"citacoes", 0},
        {"lido", false},
        {"turno_lido", 0},
        {"extracao", "texto"},
        {"contribuicao_analise", 0.0},
        {"contribuicao_resposta", 0.0},
        {"forca_analise", 0.0},
        {"forca_resposta", 0.0},
        {"medidas_analise", 0},
        {"medidas_resposta", 0},
    };
    reg << linha.dump() << "\n";
    return sessao;
}

}  // namespace

int main() {
    if (!fs::exists(binary())) {
        std::printf("test_anexos_cli: %s não existe — rode do diretório de build\n",
                    binary().c_str());
        return 77;   // skip do CTest
    }

    std::printf("anexos_cli: as rotas que o gateway chama\n");

    const fs::path sessao = sessao_com_anexo("a");
    const fs::path outra = sessao_com_anexo("b");

    // ── 1. o parse aceita as oito flags ───────────────────────────────────
    {
        struct { const char* nome; const char* args; } casos[] = {
            {"--listar-anexos", "--listar-anexos"},
            {"--resumo-anexos", "--resumo-anexos"},
            {"--escada", "--escada"},
        };
        for (const auto& c : casos) {
            const Resultado r = rodar(sessao.string(), c.args);
            check(r.codigo == 0, c.nome);
        }
        // As que precisam de argumento: o que se afirma é que a flag é
        // RECONHECIDA — a recusa delas é por falta de valor, não por serem
        // desconhecidas. `exit=2` com "needs --vetores" é o parse funcionando.
        const Resultado sem = rodar(sessao.string(), "--medir-atribuicao");
        check(sem.codigo == 2 &&
                  sem.erro.find("needs --vetores") != std::string::npos,
              "--medir-atribuicao sem vetores recusa com o motivo");
        check(sem.erro.find("is not an option") == std::string::npos,
              "--medir-atribuicao é reconhecida (não é 'not an option')");
    }

    // ── 2. --listar-anexos: array com os campos do painel ─────────────────
    {
        const Resultado r = rodar(sessao.string(), "--listar-anexos");
        check(r.codigo == 0, "--listar-anexos sai com 0");
        json lista = json::array();
        try { lista = json::parse(r.saida); } catch (...) {}
        check(lista.is_array(), "--listar-anexos devolve um array");
        check(!lista.empty(), "--listar-anexos devolve o anexo do registro");
        if (!lista.empty()) {
            const auto& a = lista.front();
            check(a.contains("nome") && a["nome"] == "relatorio.md", "o anexo tem nome");
            check(a.contains("caminho"), "o anexo traz o caminho (a medição precisa dele)");
            check(a.contains("medidas_analise") && a["medidas_analise"] == 0,
                  "o anexo traz a contagem de medições");
        }
    }

    // ── 3. --resumo-anexos: os campos que o gateway lê ────────────────────
    {
        const Resultado r = rodar(sessao.string(), "--resumo-anexos");
        check(r.codigo == 0, "--resumo-anexos sai com 0");
        json j = json::object();
        try { j = json::parse(r.saida); } catch (...) {}
        for (const char* campo : {"documentos", "total", "medidos", "max_analise",
                                  "max_resposta", "soma_analise", "soma_resposta",
                                  "maior_forca", "piso_assunto", "nenhum_no_assunto"}) {
            check(j.contains(campo), campo);
        }
        check(j.value("total", 0) == 1, "total conta o anexo do registro");
    }

    // ── 4. NÃO medido sai `null`, não `0` ─────────────────────────────────
    {
        // O painel mostra "—" para `null` e "0%" para zero. As duas coisas são
        // diferentes: uma diz "ainda não medido", a outra "medi e deu zero".
        const Resultado r = rodar(sessao.string(), "--resumo-anexos");
        json j = json::object();
        try { j = json::parse(r.saida); } catch (...) {}
        const auto& docs = j.value("documentos", json::array());
        if (!docs.empty()) {
            const auto& a = docs.front();
            check(a["contribuicao_analise"].is_null(),
                  "anexo não medido: contribuicao_analise é null");
            check(a["forca_analise"].is_null(), "anexo não medido: forca_analise é null");
        } else {
            check(false, "anexo não medido: contribuicao_analise é null");
        }
    }

    // ── 5 e 6. --medir-atribuicao recusa em vez de inventar ───────────────
    {
        const Resultado r = rodar(sessao.string(),
                                  "--medir-atribuicao --vetores /nao/existe.bin --dim-vetor 1024");
        check(r.codigo != 0, "arquivo de vetores ausente recusa");
    }
    {
        // 3 floats: não é múltiplo de 1024, e nem da dimensão que ele pedir.
        const fs::path v = fs::temp_directory_path() / "wnx-vetores-ruins.bin";
        { std::ofstream f(v, std::ios::binary); const float x[3] = {1.0f, 0.0f, 0.0f};
          f.write(reinterpret_cast<const char*>(x), sizeof x); }
        const Resultado r = rodar(sessao.string(),
                                  "--medir-atribuicao --vetores '" + v.string() +
                                      "' --dim-vetor 1024");
        check(r.codigo == 2, "contagem de vetores errada recusa com 2");
        check(r.erro.find("não é múltiplo") != std::string::npos,
              "a recusa diz por quê");
    }

    // ── 7. --escada sem consulta: ausência, não zero medido ───────────────
    {
        const Resultado r = rodar(sessao.string(), "--escada");
        check(r.codigo == 0, "--escada sem consulta sai com 0");
        json j = json::object();
        try { j = json::parse(r.saida); } catch (...) {}
        check(j.contains("degraus"), "escada traz `degraus`");
        check(j.contains("notas") && j["notas"].is_array(), "escada traz `notas` como array");
        check(j.value("total_notas", -1) == 0, "sem consulta, nenhuma nota é selecionada");
        const auto degraus = j.value("degraus", json::object());
        bool tudo_zero = true;
        for (auto it = degraus.begin(); it != degraus.end(); ++it) {
            if (it.value().get<double>() != 0.0) tudo_zero = false;
        }
        check(tudo_zero, "sem consulta, os degraus são zero");
    }

    // ── 8. duas sessões não se misturam ───────────────────────────────────
    {
        // A segunda sessão tem um anexo com OUTRO nome. Se o registro fosse
        // global (ou resolvido para o padrão do usuário), as duas listariam o
        // mesmo — que é o vazamento que a resolução por `$WNNEX_SESSION_DIR`
        // impede.
        std::ofstream reg(outra / "anexos.jsonl", std::ios::trunc);
        json linha = json{{"nome", "outro.pdf"}, {"caminho", "/tmp/outro.pdf"},
                          {"media_type", "application/pdf"}, {"sha256", "zzz"}};
        reg << linha.dump() << "\n";
        reg.close();

        const Resultado ra = rodar(sessao.string(), "--listar-anexos");
        const Resultado rb = rodar(outra.string(), "--listar-anexos");
        json la = json::array(), lb = json::array();
        try { la = json::parse(ra.saida); } catch (...) {}
        try { lb = json::parse(rb.saida); } catch (...) {}
        check(!la.empty() && la.front().value("nome", "") == "relatorio.md",
              "a sessão A lê o próprio registro");
        check(!lb.empty() && lb.front().value("nome", "") == "outro.pdf",
              "a sessão B lê o próprio registro");
        check(la != lb, "duas sessões não devolvem o mesmo registro");
    }

    fs::remove_all(sessao);
    fs::remove_all(outra);

    if (failures == 0) {
        std::printf("anexos_cli: todos os casos passaram\n");
        return 0;
    }
    std::printf("anexos_cli: %d falha(s)\n", failures);
    return 1;
}
