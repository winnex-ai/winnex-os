// test_worm.cpp — the audit log must detect an altered record.
//
// The whole value of the log is that its answer to "what did it do" can be
// trusted after the box is gone. A chain that verifies against itself proves
// nothing, so the tests alter records and require detection.

#include "winnex/worm.hpp"
#include "winnex/anexos.hpp"

#include <thread>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <unistd.h>

#include <nlohmann/json.hpp>

namespace fs = std::filesystem;

namespace {

int failures = 0;
fs::path sandbox;

void check(bool condition, const char* what) {
    if (condition) { std::printf("  ok    %s\n", what); }
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

fs::path records_file() {
    for (const auto& entry : fs::recursive_directory_iterator(sandbox)) {
        if (entry.is_regular_file() && entry.path().filename() == "records.jsonl") {
            return entry.path();
        }
    }
    return {};
}

void test_hash_matches_the_known_vector() {
    section("sha3-256");
    // A hash function that is subtly wrong still chains against itself, so the
    // value is checked against the official vector for "abc".
    check(winnex::Worm::sha3_hex("abc") ==
              "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532",
          "sha3_256(\"abc\") matches the published vector");
    check(winnex::Worm::sha3_hex("").size() == 64, "the empty string still hashes to 64 hex chars");
}

void test_chain_grows_and_verifies() {
    section("append and verify");

    winnex::Worm worm((sandbox / "w1").string());
    for (int i = 1; i <= 4; ++i) {
        worm.append("tool_call", "{\"n\":" + std::to_string(i) + "}");
    }
    check(worm.size() == 4, "four blocks on disk");

    std::string details;
    check(worm.verify(&details), "the chain verifies");
    check(details.find("4 blocks") != std::string::npos, "and reports how many");

    // A fresh reader, with nothing in memory, must reach the same conclusion.
    winnex::Worm fresh((sandbox / "w1").string());
    std::string fresh_details;
    check(fresh.verify(&fresh_details), "a new process verifies the same chain");
}

void test_an_altered_record_is_detected() {
    section("tampering");

    const fs::path file = records_file();
    check(!file.empty(), "the records file exists");

    std::string text;
    {
        std::ifstream input(file);
        text.assign((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    }
    // The payload is JSON inside a JSON string, so the quotes are escaped:
    // the text on disk is \\"n\\":2, not "n":2.
    const std::size_t at = text.find("n\\\":2");
    check(at != std::string::npos, "the record to alter is there");
    if (at != std::string::npos) text.replace(at, 6, "n\\\":9");
    {
        std::ofstream output(file, std::ios::trunc);
        output << text;
    }

    winnex::Worm reader((sandbox / "w1").string());
    std::string details;
    check(!reader.verify(&details), "an altered record breaks the chain");
    check(details.find("altered") != std::string::npos || details.find("does not link") != std::string::npos,
          "and the report says so");
}

void test_a_removed_middle_record_is_detected() {
    section("a gap in the middle");

    winnex::Worm worm((sandbox / "w2").string());
    for (int i = 1; i <= 5; ++i) {
        worm.append("tool_call", "{\"n\":" + std::to_string(i) + "}");
    }

    // Remove the third line, keeping the rest intact. The remaining blocks are
    // individually valid; only the seq/prev link reveals the gap.
    fs::path file;
    for (const auto& entry : fs::recursive_directory_iterator(sandbox / "w2")) {
        if (entry.is_regular_file() && entry.path().filename() == "records.jsonl") file = entry.path();
    }
    std::vector<std::string> lines;
    {
        std::ifstream input(file);
        std::string line;
        while (std::getline(input, line)) if (!line.empty()) lines.push_back(line);
    }
    check(lines.size() == 5, "five lines before the removal");
    lines.erase(lines.begin() + 2);
    {
        std::ofstream output(file, std::ios::trunc);
        for (const auto& line : lines) output << line << '\n';
    }

    winnex::Worm reader((sandbox / "w2").string());
    std::string details;
    check(!reader.verify(&details), "removing a record in the middle is detected");
    check(details.find("seq") != std::string::npos || details.find("does not link") != std::string::npos,
          "because the links no longer line up");
}

}  // namespace

// DOIS ESCRITORES NÃO PODEM BIFURCAR A CADEIA.
//
// MEASURED 2026-11-18, na trilha real de produção: 2.235 blocos, `--auditar`
// acusou "block 1032 does not link". A causa eram DOIS blocos com o mesmo
// `seq=1031`, ambos com o mesmo `prev_hash` — dois processos leram a mesma
// cauda e ambos gravaram. A cadeia se bifurcou, e a partir dali qualquer
// verificação falha para sempre.
//
// O serviço roda vários processos do agente ao mesmo tempo, então isso não é
// um caso de laboratório: é o estado normal de uso.
//
// A correção é uma trava de arquivo em `<base>/.lock`, com a cauda RELIDA
// dentro dela. Este teste falha sem a trava — medido: sem o `flock`, dois
// escritores produzem "block 2 does not link: prev_hash is (empty)".
void test_two_writers_do_not_fork_the_chain() {
    section("two concurrent writers do not fork the chain");

    const fs::path dir = fs::path(sandbox) / "concorrencia";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const std::string base = dir.string();

    // Quatro escritores, cada um com o seu `Worm` — que é o que quatro
    // processos do agente fazem. Cada um grava 25 blocos.
    constexpr int kEscritores = 4;
    constexpr int kPorEscritor = 25;
    std::vector<std::thread> threads;
    threads.reserve(kEscritores);
    for (int i = 0; i < kEscritores; i++) {
        threads.emplace_back([&base, i]() {
            winnex::Worm w(base);
            for (int j = 0; j < kPorEscritor; j++) {
                w.append("teste", "escritor-" + std::to_string(i));
            }
        });
    }
    for (auto& t : threads) t.join();

    winnex::Worm leitor(base);
    std::string detalhe;
    const bool integra = leitor.verify(&detalhe);
    const std::string texto_ok =
        "the chain verifies after concurrent writes" +
        (detalhe.empty() ? std::string() : (": " + detalhe));
    check(integra, texto_ok.c_str());
    const std::string texto_n =
        "every block was written (" + std::to_string(leitor.size()) + " of " +
        std::to_string(kEscritores * kPorEscritor) + ")";
    check(leitor.size() == static_cast<std::uint64_t>(kEscritores * kPorEscritor),
          texto_n.c_str());
}

// ── O QUE O AGENTE REALMENTE ABRIU (2026-12-01) ─────────────────────────────
//
// `RegistroAnexos::marcar_lidos` existia, documentada — "reads the WORM records
// and marks `lido` on every attachment whose absolute path appears in a `Read`
// tool call" — e NUNCA ERA CHAMADA. Medido antes da correção:
//
//     grep -rn marcar_lidos core/  ->  a declaração e a definição, mais nada
//
// O `lido` ficava preso em `false`, e o painel dizia "citado 0x · lido=nao"
// para um turno em que o agente tinha lido o documento. O número que separa
// "o documento foi ENTREGUE" de "o documento foi USADO" era sempre zero por
// construção.
//
// Este teste falha se a marcação voltar a não acontecer — e falha também se ela
// passar a marcar o que não foi lido, que seria o defeito oposto.
void test_marcar_lidos_le_a_trilha_e_marca_so_o_que_foi_aberto() {
    const fs::path dir = sandbox / "marcar";
    fs::create_directories(dir);

    // Dois anexos; só um é lido.
    const fs::path aberto = dir / "aberto.pdf";
    const fs::path nao_aberto = dir / "nao_aberto.pdf";
    { std::ofstream a(aberto); a << "conteudo lido"; }
    { std::ofstream b(nao_aberto); b << "conteudo ignorado"; }

    const fs::path registro_json = dir / "anexos.jsonl";
    {
        std::ofstream r(registro_json);
        const std::string cam = aberto.string();
        // o formato que `RegistroAnexos` grava: um objeto por linha
        r << nlohmann::json({{"caminho", aberto.string()}, {"nome", "aberto.pdf"},
                             {"media_type", "application/pdf"},
                             {"bytes", 13}, {"extracao", "texto"},
                             {"lido", false}, {"turno_lido", 0}}).dump() << "\n";
        r << nlohmann::json({{"caminho", nao_aberto.string()}, {"nome", "nao_aberto.pdf"},
                             {"media_type", "application/pdf"},
                             {"bytes", 17}, {"extracao", "texto"},
                             {"lido", false}, {"turno_lido", 0}}).dump() << "\n";
        (void)cam;
    }

    // A trilha, como o `dispatch_safe` a escreve: a forma do registro real.
    winnex::Worm trilha((dir / "worm").string());
    nlohmann::json chamada = {
        {"tool", "Read"},
        {"input", {{"file_path", aberto.string()}, {"page", 3}}},
        {"failed", false}, {"output_bytes", 120}, {"actor", ""}};
    trilha.append("tool_call", chamada.dump());

    winnex::RegistroAnexos registro(registro_json.string());
    const std::size_t marcados = registro.marcar_lidos(trilha.caminho_de_hoje(), 1);

    check(marcados == 1, "marcar_lidos marca exatamente o anexo que a trilha cita");
    const auto anexos = registro.todos();
    bool o_aberto = false, o_outro = false;
    for (const auto& a : anexos) {
        if (a.nome == "aberto.pdf") o_aberto = a.lido;
        if (a.nome == "nao_aberto.pdf") o_outro = a.lido;
    }
    check(o_aberto, "o anexo que a trilha cita fica lido=true");
    check(!o_outro, "o anexo que a trilha NAO cita fica lido=false");

    // SEM TRILHA, NADA É MARCADO — ausência de prova não vira prova.
    winnex::RegistroAnexos vazio(registro_json.string());
    const std::size_t sem_trilha =
        vazio.marcar_lidos((dir / "nao_existe.jsonl").string(), 2);
    check(sem_trilha == 0, "sem trilha, nenhum anexo e' marcado como lido");
}

int main() {
    sandbox = fs::temp_directory_path() / ("winnex_worm_" + std::to_string(::getpid()));
    fs::remove_all(sandbox);
    fs::create_directories(sandbox);

    test_hash_matches_the_known_vector();
    test_two_writers_do_not_fork_the_chain();
    test_chain_grows_and_verifies();
    test_an_altered_record_is_detected();
    test_a_removed_middle_record_is_detected();
    test_marcar_lidos_le_a_trilha_e_marca_so_o_que_foi_aberto();

    fs::remove_all(sandbox);
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
