// test_memory.cpp — three tiers, three lifetimes.
//
// The ladder only helps if each tier is where its lifetime says it is: the
// session tier must die with the box, the project tier must outlive it, and the
// source tier must outlive the project. Getting that wrong is invisible at
// runtime and shows up as a stale fact months later.

#include "winnex/memory.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

int failures = 0;
fs::path sandbox;

void check(bool condition, const char* what) {
    if (condition) { std::printf("  ok    %s\n", what); }
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

void test_the_three_tiers_are_separate() {
    section("the ladder is three files");

    const auto paths = winnex::memory_paths_for((sandbox / "work").string(),
                                                (sandbox / "sess").string());
    check(!paths.source.empty(), "source has a path");
    check(!paths.project.empty(), "project has a path");
    check(!paths.session.empty(), "session has a path");
    check(paths.source != paths.project, "source and project are different files");
    check(paths.project != paths.session, "project and session are different files");

    // The project tier travels with the repository; the session tier does not.
    check(paths.project.find("/.winnex/memory/") != std::string::npos,
          "the project tier lives under .winnex of the project");
    check(paths.session.find("sess") != std::string::npos,
          "the session tier lives under the session directory");
}

void test_entries_are_read_back_per_tier() {
    section("remember and read");

    fs::create_directories(sandbox / "work");
    fs::create_directories(sandbox / "sess");
    const auto paths = winnex::memory_paths_for((sandbox / "work").string(),
                                                (sandbox / "sess").string());

    check(winnex::remember(paths.source, "source", "prefere portugues", "user"),
          "a source memory is stored");
    check(winnex::remember(paths.project, "project", "compila com cmake", "verify"),
          "a project memory is stored");
    check(winnex::remember(paths.session, "session", "build em /work/build", "agent"),
          "a session memory is stored");

    const auto all = winnex::read_all(paths);
    check(all.size() == 3, "all three come back");
    if (all.empty()) return;   // nothing to index; the failure is already counted

    const auto source_only = winnex::read_tier(paths.source, "source");
    check(source_only.size() == 1, "a tier reads only its own entries");
    check(source_only.size() == 1 && source_only[0].text == "prefere portugues",
          "and keeps the text");
}

void test_recall_picks_the_right_tier() {
    section("recall");

    const auto paths = winnex::memory_paths_for((sandbox / "work").string(),
                                                (sandbox / "sess").string());
    const auto all = winnex::read_all(paths);

    const auto about_build = winnex::recall(all, "onde esta o build", 4);
    check(!about_build.empty(), "a question about the build finds something");
    check(!about_build.empty() && about_build[0].tier == "session",
          "and the session note is the first answer");

    const auto about_toolchain = winnex::recall(all, "como compilar o projeto", 4);
    check(!about_toolchain.empty(), "a question about compiling finds something");
    check(!about_toolchain.empty() && about_toolchain[0].tier == "project",
          "and the project note leads");

    // A question with nothing in common must return nothing rather than a
    // confident wrong answer.
    check(winnex::recall(all, "zebra quinhentos", 4).empty(),
          "an unrelated question recalls nothing");
}

void test_render_is_grouped_by_scope() {
    section("render");

    const auto paths = winnex::memory_paths_for((sandbox / "work").string(),
                                                (sandbox / "sess").string());
    const auto all = winnex::read_all(paths);
    if (all.empty()) { check(false, "nothing was stored, so nothing can be rendered"); return; }
    const std::string rendered = winnex::render_memory(all);

    check(rendered.find("[source]") != std::string::npos, "the source tier is marked");
    check(rendered.find("[project]") != std::string::npos, "the project tier is marked");
    check(rendered.find("[session]") != std::string::npos, "the session tier is marked");
    // Widest scope first: that is the order of authority.
    check(rendered.find("[source]") < rendered.find("[session]"),
          "the widest scope is written first");
}

// ── O TETO DE CARACTERE DA MEMÓRIA (2026-12-11) ─────────────────────────
//
// POR QUE ESTE TESTE EXISTE: `relevant(prompt, 8)` limita a OITO notas, mas
// nada limitava o tamanho de cada uma. Medido no arquivo real desta árvore
// (129 notas): a maior tem 610 caracteres, a mediana 350, e as oito maiores
// somam 4.854 caracteres — ~1.213 tokens. Com o prefill medido a 5,65 ms por
// token de entrada, oito notas longas custam **6,9 s por turno**, em até 40
// turnos. O custo é por TURNO: a memória é recalculada a cada chamada.
//
// O teto é por CARACTERE porque é o caractere que vira token, não a nota.
void test_render_has_a_character_ceiling() {
    section("render ceiling");

    auto nota = [](std::size_t tamanho, const char* marca) {
        winnex::MemoryEntry e;
        e.tier = "source";
        e.text = std::string(tamanho, 'x') + marca;
        return e;
    };

    // (a) oito notas grandes: o render não pode passar do teto.
    std::vector<winnex::MemoryEntry> grandes;
    for (int i = 0; i < 8; ++i) grandes.push_back(nota(600, " grande"));
    const std::string r1 = winnex::render_memory(grandes);
    check(r1.size() <= 1600, "oito notas de 600 chars cabem no teto de 1600");
    check(r1.size() > 200, "e o teto não zerou a memória");

    // (b) uma nota ENORME sozinha: é truncada, e DIZ isso.
    std::vector<winnex::MemoryEntry> enorme{nota(5000, "")};
    const std::string r2 = winnex::render_memory(enorme);
    check(r2.size() <= 1600, "uma nota de 5000 chars é truncada");
    check(r2.find("(truncada)") != std::string::npos,
          "e a nota truncada avisa que foi truncada");

    // (c) O CASO QUE A PRIMEIRA VERSÃO ERRAVA: duas curtas e uma enorme.
    //
    // A primeira implementação contava quantas notas INTEIRAS cabiam e parava
    // na que estourava — a enorme era DESCARTADA em vez de truncada. O teto
    // existe para limitar o custo, não para escolher o que o modelo pode ler:
    // a nota longa é justamente a que tem mais conteúdo.
    std::vector<winnex::MemoryEntry> misto{nota(10, " curta"), nota(10, " curta"),
                                           nota(3000, " enorme")};
    const std::string r3 = winnex::render_memory(misto);
    check(r3.size() <= 1600, "duas curtas + uma enorme cabem no teto");
    check(r3.find("(truncada)") != std::string::npos,
          "a enorme entra TRUNCADA, não descartada");

    // (d) notas pequenas passam inteiras e sem o aviso.
    std::vector<winnex::MemoryEntry> pequenas;
    for (int i = 0; i < 3; ++i) pequenas.push_back(nota(20, " fato"));
    const std::string r4 = winnex::render_memory(pequenas);
    check(r4.find("(truncada)") == std::string::npos,
          "notas que cabem inteiras não ganham o aviso de truncamento");
    check(r4.find("fato") != std::string::npos, "e o texto delas está lá");

    // (e) vazio continua vazio: um teto não pode INVENTAR memória.
    check(winnex::render_memory({}).empty(), "lista vazia rende string vazia");
}

}  // namespace

int main() {
    sandbox = fs::temp_directory_path() / ("winnex_memory_" + std::to_string(::getpid()));
    fs::remove_all(sandbox);
    fs::create_directories(sandbox);
    static std::string source_env;
    source_env = (sandbox / "source.jsonl").string();
    setenv("WNNEX_SOURCE_MEMORY", source_env.c_str(), 1);

    test_the_three_tiers_are_separate();
    test_entries_are_read_back_per_tier();
    test_recall_picks_the_right_tier();
    test_render_is_grouped_by_scope();
    test_render_has_a_character_ceiling();

    fs::remove_all(sandbox);
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
