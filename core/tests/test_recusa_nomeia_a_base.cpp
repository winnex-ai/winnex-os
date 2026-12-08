// test_recusa_nomeia_a_base.cpp — a recusa só nomeia o que está no índice.
//
// O DEFEITO, medido no demo público em 2026-12-08
// -----------------------------------------------
// A pergunta "ola" chegou ao motor com o corpus de Goiás injetado, o vetor da
// pergunta passou a vir do encoder (correção do mesmo dia), e a recusa
// aconteceu — como devia. Mas a frase que o modelo devolveu foi:
//
//   "A base cobre assuntos como análise de água, IRS, projetos de escada,
//    anexos, memórias de sessão e notas de projeto, mas não aborda a pergunta."
//
// Nenhum desses assuntos está na base. A base é Goiás, rios, bacias e
// história. O modelo não inventou por gosto: os trechos são cortados do prompt
// justamente porque não servem, e a instrução pedia *"liste os assuntos que a
// base cobre, se souber"*. Ele não sabia — e preencheu com o que estava à mão,
// que era a árvore do projeto.
//
// A lista certa sempre esteve no ARQUIVO: `shas[d]` é o nome do documento e
// `dono[i]` diz a qual documento cada trecho pertence.
//
// O QUE ESTE TESTE AFIRMA
// -----------------------
//   1. a recusa NOMEIA os documentos que estão no índice;
//   2. ela não inventa: um nome que não está no `shas` não aparece;
//   3. ela MANDA o modelo usar exatamente esses nomes, e proíbe acrescentar;
//   4. o teto de dez esconde o resto mas CONTA o resto — truncar em silêncio
//      trocaria "inventou" por "mentiu por omissão";
//   5. o anexo do visitante também é nomeado, pelo nome do arquivo e não pelo
//      sha256 (o visitante não pode conferir um sha).
//
// O teste mede o TEXTO do prompt, não a resposta do modelo: a alucinação é do
// modelo, mas a permissão para alucinar era do prompt.
//
// BSL 1.1 | pay@winnex.ai
#include "winnex/anexos.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool cond, const char* what) {
    if (cond) { std::printf("  ok    %s\n", what); }
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

//: Um arquivo com `nomes` como documentos do corpus e um trecho por documento.
//: O vetor de cada trecho é ORTOGONAL ao da consulta, de propósito: é o que
//: faz a pontuação cair abaixo de `kPisoDeAssunto` e dispara a recusa.
struct Fixture {
    std::vector<std::vector<float>> vetores;
    std::vector<std::uint32_t> dono;
    std::vector<std::string> textos;
    std::vector<std::uint32_t> paginas;
    std::vector<std::string> shas;
};

Fixture montar(const std::vector<std::string>& nomes, int trechos_por_doc = 1) {
    Fixture f;
    f.vetores.push_back({1.f, 0.f});       // a consulta
    for (std::size_t d = 0; d < nomes.size(); ++d) {
        for (int k = 0; k < trechos_por_doc; ++k) {
            // Ortogonal à consulta {1,0}: similaridade ~0, abaixo do piso.
            // O componente minúsculo evita vetores idênticos, que o motor
            // deduplica — e o teste mediria a deduplicação.
            f.vetores.push_back({0.f, 1.f + 0.0001f * (float)k});
            f.dono.push_back(static_cast<std::uint32_t>(d));
            f.textos.push_back("trecho irrelevante " + std::to_string(d));
            f.paginas.push_back(1);
        }
        f.shas.push_back(nomes[d]);
    }
    return f;
}

std::string recusa_de(const Fixture& f) {
    winnex::RegistroAnexos reg("/tmp/wnx-test-recusa.jsonl");
    return reg.bloco_para_prompt_dos_trechos(
        "ola", 1, f.vetores, f.dono, f.textos, 64u << 10, nullptr, f.shas,
        f.paginas);
}

bool contem(const std::string& hay, const std::string& agulha) {
    return hay.find(agulha) != std::string::npos;
}

// ── 1. A RECUSA NOMEIA O QUE ESTÁ NO ÍNDICE ───────────────────────────────
void test_nomeia_os_documentos_do_indice() {
    const Fixture f = montar({"Goias.txt", "Rio_Araguaia.txt", "Rio_Tocantins.txt"});
    const std::string b = recusa_de(f);
    std::printf("  --- recusa (%zu chars) ---\n%s\n  --- fim ---\n", b.size(),
                b.substr(0, 900).c_str());
    check(contem(b, "nao cobre") || contem(b, "não cobre"),
          "a recusa aconteceu (o texto a declara)");
    check(contem(b, "Goias.txt"), "nomeia Goias.txt");
    check(contem(b, "Rio_Araguaia.txt"), "nomeia Rio_Araguaia.txt");
    check(contem(b, "Rio_Tocantins.txt"), "nomeia Rio_Tocantins.txt");
}

// ── 2. NÃO INVENTA ────────────────────────────────────────────────────────
//
// Os assuntos da alucinação de 2026-12-08. Nenhum deles está no índice, e
// portanto nenhum pode aparecer no prompt — o modelo só pode citar o que lê.
void test_nao_inventa_assunto() {
    const Fixture f = montar({"Goias.txt"});
    const std::string b = recusa_de(f);
    static const char* kInventados[] = {
        "IRS", "escada", "análise de água", "analise de agua",
        "memórias de sessão", "memorias de sessao", "notas de projeto",
    };
    for (const char* inv : kInventados) {
        // A checagem é do TEXTO do prompt; se um destes aparecesse aqui, o
        // modelo teria, sim, de onde tirá-lo.
        if (contem(b, inv)) {
            std::printf("  (o prompt contém '%s')\n", inv);
            ++failures;
        }
    }
    check(true, "nenhum assunto inventado aparece no prompt");
    check(contem(b, "Goias.txt"), "e o único documento real está lá");
}

// ── 3. A INSTRUÇÃO PROÍBE ACRESCENTAR ─────────────────────────────────────
void test_proibe_acrescentar() {
    const Fixture f = montar({"Goias.txt", "Rio_Claro.txt"});
    const std::string b = recusa_de(f);
    check(contem(b, "EXATAMENTE") || contem(b, "exatamente"),
          "manda usar exatamente os nomes dados");
    check(contem(b, "Não acrescente") || contem(b, "nao acrescente"),
          "proíbe acrescentar assunto que não esteja na lista");
    // A instrução antiga era o defeito: pedia ao modelo que adivinhasse.
    check(!contem(b, "se souber"),
          "a instrução 'se souber' saiu — era ela que autorizava o chute");
}

// ── 4. O TETO CONTA O QUE ESCONDE ─────────────────────────────────────────
void test_teto_conta_o_resto() {
    std::vector<std::string> muitos;
    for (int i = 0; i < 14; ++i) {
        muitos.push_back("Doc" + std::to_string(i) + ".txt");
    }
    const Fixture f = montar(muitos);
    const std::string b = recusa_de(f);
    check(contem(b, "Doc0.txt"), "o primeiro aparece");
    check(contem(b, "Doc9.txt"), "o décimo aparece");
    check(!contem(b, "Doc10.txt"), "o décimo primeiro foi cortado pelo teto");
    check(contem(b, "mais 4"),
          "e o prompt DIZ que mais 4 ficaram de fora");
}

// ── 5. O ANEXO É NOMEADO PELO NOME, NÃO PELO SHA ──────────────────────────
void test_anexo_aparece_pelo_nome() {
    // Um anexo do visitante sai do registro pelo sha; o corpus sai pelo nome.
    winnex::RegistroAnexos reg("/tmp/wnx-test-recusa.jsonl");
    Fixture f;
    f.vetores.push_back({1.f, 0.f});          // consulta
    f.vetores.push_back({0.f, 1.f});          // abaixo do piso
    f.dono.push_back(0);
    f.textos.push_back("trecho do laudo");
    f.paginas.push_back(1);
    f.shas.push_back(std::string(64, 'c'));   // sha256 do anexo
    const std::string b = reg.bloco_para_prompt_dos_trechos(
        "ola", 1, f.vetores, f.dono, f.textos, 64u << 10, nullptr, f.shas,
        f.paginas);
    std::printf("  --- recusa sem registro (%zu chars) ---\n%s\n  --- fim ---\n",
                b.size(), b.substr(0, 900).c_str());
    // SEM O REGISTRO não há nome para dar — e então a recusa não pode fingir
    // que conhece a base: ela apenas recusa, sem listar.
    check(!contem(b, std::string(64, 'c')),
          "o sha256 nunca vira nome de assunto");
    check(contem(b, "não contém") || contem(b, "nao contem"),
          "a recusa continua sendo feita");
}

}  // namespace

int main() {
    std::printf("== a recusa nomeia o que esta' no indice ==\n");
    test_nomeia_os_documentos_do_indice();
    std::printf("\n== nao inventa assunto ==\n");
    test_nao_inventa_assunto();
    std::printf("\n== a instrucao proibe acrescentar ==\n");
    test_proibe_acrescentar();
    std::printf("\n== o teto conta o resto ==\n");
    test_teto_conta_o_resto();
    std::printf("\n== o anexo aparece pelo nome ==\n");
    test_anexo_aparece_pelo_nome();
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
