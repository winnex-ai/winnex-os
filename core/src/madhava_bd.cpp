// madhava_bd.cpp — a base vetorial em camadas, com a matemática do Madhava.
//
// Ver `madhava_bd.hpp` para o que este componente é e a divergência
// deliberada com o ZVEC (o realinhamento posicional que não preserva a
// matemática que ele afirma preservar).

#include "winnex/madhava_bd.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "winnex/hrr.hpp"

namespace fs = std::filesystem;

namespace winnex {
namespace {

//: O arquivo do índice, ao lado do diretório que dá identidade a ele.
//:
//: Um só arquivo, e não um por camada: as camadas são um CRITÉRIO DE ORDEM
//: sobre o mesmo conjunto, não três cópias. Guardar três arquivos faria a
//: promoção custar uma escrita, e a promoção é só um contador.
fs::path arquivo_do_indice(const std::string& dir) {
    return fs::path(dir) / "madhava-bd.idx";
}

constexpr std::uint32_t kMagic = 0x4D424449;   // "MBDI"
constexpr std::uint32_t kVersao = 1;

}  // namespace

std::string RespostaBD::escopo_em_portugues() const {
    // A FRASE QUE O ZVEC NÃO PODE DIZER.
    //
    // O ZVEC promete "compreensão ininterrupta de 254k tokens". O madhava-bd
    // promete o que pode provar: quantos trechos foram consultados, e quantos
    // foram excluídos COM cota. Uma afirmação menor e verdadeira vale mais
    // que uma maior e falsa — é a regra da §23 aplicada ao texto do produto.
    std::ostringstream s;
    s << trechos.size() << " trecho(s) na resposta";
    if (excluidos_com_prova >= 0) {
        s << "; " << excluidos_com_prova
          << " excluído(s) com prova, " << bound_violations
          << " violação(ões) do bound";
    } else {
        s << "; sem prova nesta consulta (pool menor que K)";
    }
    if (!recall_guarantee.empty()) s << " [" << recall_guarantee << "]";
    return s.str();
}

struct BaseVetorial::Impl {
    std::string diretorio;
    std::vector<Trecho> trechos;
    bool carregado = false;
};

BaseVetorial::BaseVetorial(std::string diretorio)
    : impl_(new Impl()) {
    impl_->diretorio = std::move(diretorio);
}

BaseVetorial::~BaseVetorial() {
    std::string erro;
    if (impl_ && !impl_->trechos.empty()) salvar(&erro);
}

std::size_t BaseVetorial::acrescentar(const std::vector<Trecho>& novos) {
    if (novos.empty()) return 0;
    // A IDENTIDADE DO TRECHO É (documento, offset), não o texto: o mesmo
    // parágrafo repetido em duas páginas é dois trechos com posições
    // diferentes, e colapsá-los perderia a segunda ocorrência — que é
    // justamente o que uma citação por página precisa distinguir.
    std::size_t entraram = 0;
    for (const auto& t : novos) {
        const bool ja = std::any_of(
            impl_->trechos.begin(), impl_->trechos.end(), [&](const Trecho& e) {
                return e.documento == t.documento && e.offset == t.offset;
            });
        if (ja) continue;
        impl_->trechos.push_back(t);
        ++entraram;
    }
    if (entraram > 0) {
        std::string erro;
        salvar(&erro);
    }
    impl_->carregado = true;
    return entraram;
}

bool BaseVetorial::salvar(std::string* erro) {
    std::error_code ec;
    fs::create_directories(impl_->diretorio, ec);
    if (ec) {
        if (erro) *erro = "não consegui criar " + impl_->diretorio + ": " + ec.message();
        return false;
    }
    const auto destino = arquivo_do_indice(impl_->diretorio);
    const auto temporario = destino.string() + ".tmp";
    std::ofstream f(temporario, std::ios::binary | std::ios::trunc);
    if (!f) {
        if (erro) *erro = "não consegui escrever " + temporario;
        return false;
    }
    f.write(reinterpret_cast<const char*>(&kMagic), 4);
    f.write(reinterpret_cast<const char*>(&kVersao), 4);
    const std::uint32_t n = static_cast<std::uint32_t>(impl_->trechos.size());
    f.write(reinterpret_cast<const char*>(&n), 4);
    for (const auto& t : impl_->trechos) {
        const std::uint32_t dim = static_cast<std::uint32_t>(t.vetor.size());
        f.write(reinterpret_cast<const char*>(&dim), 4);
        f.write(reinterpret_cast<const char*>(&t.documento), 4);
        f.write(reinterpret_cast<const char*>(&t.pagina), 4);
        f.write(reinterpret_cast<const char*>(&t.offset), 4);
        f.write(reinterpret_cast<const char*>(&t.acessos), 4);
        f.write(reinterpret_cast<const char*>(t.vetor.data()),
                static_cast<std::streamsize>(dim * sizeof(float)));
        const std::uint32_t tam = static_cast<std::uint32_t>(t.texto.size());
        f.write(reinterpret_cast<const char*>(&tam), 4);
        f.write(t.texto.data(), static_cast<std::streamsize>(tam));
    }
    f.flush();
    if (!f) {
        if (erro) *erro = "falha ao gravar o índice";
        return false;
    }
    f.close();
    // A TROCA É ATÔMICA: um leitor concorrente vê o índice antigo ou o novo,
    // nunca um pela metade. A mesma regra do `_reescrever_historico`.
    fs::rename(temporario, destino, ec);
    if (ec) {
        if (erro) *erro = "não consegui trocar o índice: " + ec.message();
        return false;
    }
    return true;
}

bool BaseVetorial::abrir(std::string* erro) {
    const auto origem = arquivo_do_indice(impl_->diretorio);
    if (!fs::is_regular_file(origem)) {
        // Índice ausente não é erro: é o primeiro turno de uma conversa.
        impl_->carregado = true;
        return true;
    }
    std::ifstream f(origem, std::ios::binary);
    if (!f) {
        if (erro) *erro = "não consegui abrir " + origem.string();
        return false;
    }
    std::uint32_t magic = 0, versao = 0, n = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&versao), 4);
    f.read(reinterpret_cast<char*>(&n), 4);
    if (magic != kMagic || versao != kVersao) {
        // UM ÍNDICE DE OUTRA VERSÃO NÃO É LIDO EM SILÊNCIO: ler os campos na
        // ordem errada produz trechos com vetor trocado, e o Madhava daria
        // uma prova sobre dados que não são os do documento.
        if (erro) *erro = "índice com magic/versão desconhecidos: " + origem.string();
        return false;
    }
    impl_->trechos.clear();
    impl_->trechos.reserve(n);
    for (std::uint32_t i = 0; i < n; i++) {
        Trecho t;
        std::uint32_t dim = 0;
        if (!f.read(reinterpret_cast<char*>(&dim), 4)) break;
        f.read(reinterpret_cast<char*>(&t.documento), 4);
        f.read(reinterpret_cast<char*>(&t.pagina), 4);
        f.read(reinterpret_cast<char*>(&t.offset), 4);
        f.read(reinterpret_cast<char*>(&t.acessos), 4);
        if (dim > (1u << 20)) {
            if (erro) *erro = "vetor com dimensão absurda: " + std::to_string(dim);
            return false;
        }
        t.vetor.resize(dim);
        f.read(reinterpret_cast<char*>(t.vetor.data()),
               static_cast<std::streamsize>(dim * sizeof(float)));
        std::uint32_t tam = 0;
        f.read(reinterpret_cast<char*>(&tam), 4);
        if (tam > (16u << 20)) {
            if (erro) *erro = "trecho com tamanho absurdo: " + std::to_string(tam);
            return false;
        }
        t.texto.resize(tam);
        f.read(t.texto.data(), static_cast<std::streamsize>(tam));
        impl_->trechos.push_back(std::move(t));
    }
    impl_->carregado = true;
    return true;
}

RespostaBD BaseVetorial::consultar(const std::string& pergunta,
                                   const std::vector<float>& vetor_pergunta,
                                   int k) {
    RespostaBD r;
    if (impl_->trechos.empty()) {
        r.recall_guarantee = "pool_only";
        return r;
    }
    if (vetor_pergunta.empty()) {
        // Sem vetor de consulta não há cosseno: devolver os primeiros seria
        // uma resposta fabricada. O chamador sabe que não houve consulta.
        r.recall_guarantee = "";
        return r;
    }
    const auto t0 = std::chrono::steady_clock::now();

    // CADA TRECHO É UM `DocumentoBusca` — o tipo que o `buscar_madhava` já
    // recebe. O `madhava-bd` NÃO reimplementa a matemática: ele a organiza.
    std::vector<DocumentoBusca> docs;
    docs.reserve(impl_->trechos.size());
    for (std::size_t i = 0; i < impl_->trechos.size(); i++) {
        DocumentoBusca d;
        d.indice = static_cast<int>(i);
        d.texto = impl_->trechos[i].texto;
        d.vetor = impl_->trechos[i].vetor;
        d.raio_incerteza = 0.0;   // texto extraído, sem OCR
        docs.push_back(std::move(d));
    }
    const int kk = std::min<int>(k > 0 ? k : 12, static_cast<int>(docs.size()));
    const auto res = buscar_madhava(docs, pergunta, vetor_pergunta, kk);

    r.excluidos_com_prova = res.excluidos_com_prova;
    r.bound_violations = res.bound_violations;
    r.commitment_json = res.commitment_json;
    r.latencia_ms = res.latencia_ms;
    r.recall_guarantee = res.tem_commitment ? "exact_global" : "pool_only";

    for (const auto& linha : res.resultados) {
        if (linha.indice < 0 ||
            static_cast<std::size_t>(linha.indice) >= impl_->trechos.size()) {
            continue;
        }
        // A PROMOÇÃO PARA `Quente` ACONTECE AQUI, no único ponto em que o
        // trecho é usado. É o critério do ZVEC (frequência) com o dado que
        // esta árvore tem (acessos), sem uma segunda estrutura de cache.
        impl_->trechos[static_cast<std::size_t>(linha.indice)].acessos += 1;
        r.trechos.push_back(impl_->trechos[static_cast<std::size_t>(linha.indice)]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    r.latencia_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return r;
}

std::size_t BaseVetorial::total() const { return impl_->trechos.size(); }

std::size_t BaseVetorial::quentes() const {
    // QUENTE = recuperado pelo menos uma vez. O limiar é 1 porque o índice é
    // pequeno o bastante (2 MB para um livro) para que "usado" já signifique
    // algo; um limiar maior exigiria uma janela temporal que este componente
    // não tem.
    return static_cast<std::size_t>(std::count_if(
        impl_->trechos.begin(), impl_->trechos.end(),
        [](const Trecho& t) { return t.acessos > 0; }));
}

}  // namespace winnex
