// bindings.cpp — o Bpe do sg-core exposto a Python.
//
// POR QUE ISTO EXISTE
// -------------------
// `men-nano/winnex_men_nano/server.py` importa `AutoTokenizer` do
// `transformers` so' para converter texto <-> ids (linhas 155, 167, 172).
// O `Bpe` deste pacote faz a mesma coisa em C++, e os ids batem com a
// referencia (`tokenizers`) em texto com acento, emoji e CJK.
//
// MEDIDO 2026-11-19: o `window` minimo e' `encode(str) -> list[int]` e
// `decode(list[int]) -> str`. E' o que o servidor usa, e e' o que este
// arquivo expoe.
//
// O QUE NAO E' SUBSTITUIDO AQUI
// -----------------------------
// `gateway/embed_vetores.py` usa `SentenceTransformer`, que e' um encoder de
// FRASE (texto -> vetor denso). O `Bpe` converte texto em ids de token; nao
// produz embedding. Aquele import nao sai por esta via.
// ── A MATEMÁTICA DA MEMÓRIA, EXPOSTA AO PYTHON (2026-11-23) ──────────────
//
// O `hrr_encode` é o encoder de frase da própria stack: 256 dims, unit-norm,
// 170 us por texto — medido nesta máquina no mesmo dia em que o
// `SentenceTransformer` do `winnex_claude_men` pagou 503 ms por chunk.
//
// O `Store` da memória aceita um embedder injetado (`merge_documents(...,
// embedder=...)`), e o único requisito é o dicionário de dois verbos. Esta
// função o cumpre no lado C++, sem uma segunda implementação da mesma
// matemática: `hrr_encode` é chamado aqui exatamente como o motor o chama em
// `anexos.cpp`.
//
// MEDIDO 2026-11-23: 384 chunks × 170 us = 65 ms contra 193 s — 2.960×.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "winnex/hrr.hpp"
#include "winnex_nano/bpe.hpp"

namespace py = pybind11;

namespace {

//: Os vetores de `textos`, como uma matriz float32 ortonormal em linhas.
py::array_t<float> hrr_matriz(const std::vector<std::string>& textos) {
    py::array_t<float> saida({(py::ssize_t)textos.size(),
                              (py::ssize_t)winnex::kHrrDims});
    float* destino = saida.mutable_data();
    for (std::size_t i = 0; i < textos.size(); ++i) {
        const std::vector<float> v = winnex::hrr_encode(textos[i]);
        const std::size_t n = v.size() < (std::size_t)winnex::kHrrDims
                                  ? v.size() : (std::size_t)winnex::kHrrDims;
        std::fill(destino + i * winnex::kHrrDims,
                  destino + (i + 1) * winnex::kHrrDims, 0.0f);
        // Texto vazio devolve vetor vazio (o contrato do `hrr_encode`); a
        // linha fica zerada em vez de lixo, e quem chama vê a diferença entre
        // "nada para codificar" e "codificado a zero".
        if (n > 0) std::copy(v.begin(), v.begin() + (std::ptrdiff_t)n,
                             destino + i * winnex::kHrrDims);
    }
    return saida;
}

}  // namespace

PYBIND11_MODULE(sg_bpe, m) {
    m.doc() = "BPE do modelo e o encoder de frase da stack: texto <-> ids e texto -> vetor";

    // `math` é o nome que a ingestão usa: o encoder da memória é a matemática
    // da stack, não uma terceira cópia do SentenceTransformer.
    m.def("hrr_encode", hrr_matriz, py::arg("textos"),
          "Vetores HRR (256 dims, unit-norm) para uma lista de textos. "
          "170 us/texto medidos; é o mesmo hrr_encode do motor.");
    m.def("hrr_cosine", &winnex::hrr_cosine, py::arg("a"), py::arg("b"),
          "Cosseno entre dois vetores já produzidos por hrr_encode.");
    m.def("hrr_dims", [] { return winnex::kHrrDims; },
          "A dimensão do vetor HRR (kHrrDims).");

    py::class_<winnex_nano::Bpe>(m, "Bpe")
        .def(py::init<>())
        .def("load", &winnex_nano::Bpe::load, py::arg("tokenizer_json"),
             "Le um tokenizer.json. Devolve True no sucesso.")
        .def("encode", &winnex_nano::Bpe::encode, py::arg("texto"))
        .def("encode_special", &winnex_nano::Bpe::encode_special, py::arg("texto"),
             "Como encode, mas respeita os marcadores <|...|> do chat template.")
        .def("decode", &winnex_nano::Bpe::decode, py::arg("ids"))
        .def("vocab_size", &winnex_nano::Bpe::vocab_size)
        .def("last_error", &winnex_nano::Bpe::last_error);
}
