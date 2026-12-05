// anexos.hpp — the attachment registry of a conversation, with weight.
//
// An attachment is not a memory note: the provenance is different. A note the
// agent wrote; an attachment the VISITOR delivered. The registry exists so that
// difference cannot be lost from sight — its own tier, a literal marker and a
// path outside the project.
//
// Relevance uses the formula from memory_index.cpp (lexical + 1.0 * spectral).
// What is new is the WEIGHT IN THE CONVERSATION: it decays when the attachment
// is set aside and rises when it is cited.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "winnex/anexo.hpp"
#include "winnex/busca.hpp"

namespace winnex {

//: How much the weight falls on a turn that does not mention the attachment.
inline constexpr double kFatorDecaimento = 0.85;
//: How much it rises on a turn that mentions it.
inline constexpr double kFatorCitacao = 1.5;
//: Ceiling. An attachment cited ten times cannot swallow the context.
inline constexpr double kPesoMaximo = 3.0;
//: Floor. Not zero: the attachment keeps existing, just at the back of the queue.
inline constexpr double kPesoMinimo = 0.10;

//: A file delivered by the visitor, with its state in the conversation.
struct AnexoRegistro {
    std::string nome;
    std::string caminho;      // absolute, always under sessions/<id>/anexos/
    std::string media_type;
    std::string sha256;
    std::size_t bytes = 0;
    bool eh_texto = false;
    int turno = 0;            // which turn it was attached in
    double peso = 1.0;        // evolves with the conversation
    int citacoes = 0;         // how many turns mentioned it
    //: Whether the AGENT OPENED this file in the last run — read from the
    //: trace, not guessed from the question.
    //:
    //: MEASURED 2026-11-17, and it is the distinction the panel could not
    //: make: a conversation with five attached `.md` files received "analyse
    //: these files"; the agent OPENED all five with Read in the first three
    //: seconds, analysed them and answered. The panel, however, showed all
    //: five as "cited 3x" — which only means "the word *files* appeared in
    //: the question" — and no sign that they had been opened. A reader
    //: concludes the opposite of what happened.
    //:
    //: `citacoes` counts MENTION in the question; this field counts READS of
    //: the file. They are different things, and the second is the one that
    //: answers "did the agent use my document?".
    bool lido = false;
    //: The turn in which the agent last opened it. Zero means never.
    int turno_lido = 0;
    //: The textual content extracted from the file (pdftotext/unzip/strings).
    //: It is what gives the attachment SEMANTICS: without it, relevance would
    //: compare only the name, and two drawing PDFs would be indistinguishable.
    std::string texto_extraido;
    //: How the text was obtained: "texto" (the PDF's own layer), "ocr"
    //: (recognised from the rendered page, because the layer was a picture of
    //: words), "ilegivel" (neither worked), "binario".
    //:
    //: It is recorded because the reader must know what to trust. Text from a
    //: PDF layer and text from OCR have different failure modes — one misses
    //: characters, the other misreads them — and a number quoted from a scan
    //: deserves the caveat.
    std::string extracao = "texto";

    // ---------------------------------------------------------------------
    // TWO MEASURES, BECAUSE A DOCUMENT HAS TWO JOBS IN A CONVERSATION
    // ---------------------------------------------------------------------
    // An attachment can matter for the ANALYSIS and still not appear in the
    // ANSWER. A foundation drawing that the agent read to understand the
    // question may never be quoted in the reply — and a contract cited in the
    // answer may have contributed nothing to the reasoning.
    //
    // The engine measures both, per document, and they evolve separately:
    //
    //   contribuicao_analise  — how much this document shaped the search. It is
    //                           the cosine between the question and the
    //                           document, computed by the chosen method, for
    //                           EVERY document — not only the ones that made
    //                           the top-K.
    //
    //   contribuicao_resposta — how much this document appears in what was
    //                           actually written. Measured after the answer by
    //                           matching the document's own content against the
    //                           reply text: a document whose excerpts are
    //                           quoted scores high; one that was read and
    //                           ignored scores near zero.
    //
    // Both are FRACTIONS OF A WHOLE (they sum to 1 across the attachments of
    // one turn), because the question a company asks is "how much of this
    // answer came from THIS document", not "what number did the engine print".
    double contribuicao_analise = 0.0;
    double contribuicao_resposta = 0.0;

    // ---------------------------------------------------------------------
    // THE TWO MAGNITUDES THE FRACTION ALONE DOES NOT CARRY
    // ---------------------------------------------------------------------
    // MEASURED 2026-11-17, and it is what the bar could not say: in a
    // conversation that starts on the contract and drifts to subjects no
    // document covers, the contract's cosine falls from 0.62 to 0.09 — "the
    // document became almost irrelevant", exactly what the reader needs to
    // see. But the FRACTION (r / sum) barely moves: 51% -> 40%.
    //
    // The reason is arithmetic, not an implementation defect: when ALL the
    // cosines fall together (the question drifted from every one of them),
    // dividing by the total preserves the proportion. The fraction measures
    // "how much of THIS among the documents", and that question does not have
    // the answer that matters — which is "how much of the document the
    // conversation still uses".
    //
    // One fraction cannot express both. These two fields hold what is
    // missing:
    //
    //   forca_analise — the RAW mean cosine against the question, divided by
    //                   nobody. It is what falls when the subject drifts.
    //                   Lives in [0,1] and is the number that deserves the
    //                   bar.
    //
    //   forca_resposta — the same against the text the agent wrote.
    //
    // The fraction still exists, and is still right: it answers "which of the
    // documents weighed most in this question". The two together answer the
    // whole question — and either alone misleads.
    double forca_analise = 0.0;
    double forca_resposta = 0.0;

    //: How many turns each measure has been accumulated over. A document
    //: attached on turn 1 and still relevant on turn 9 accumulates nine
    //: readings; the mean is what the prompt shows.
    int medidas_analise = 0;
    int medidas_resposta = 0;
};

    //: THE FLOOR BELOW WHICH NO ATTACHMENT ADDRESSES THE QUESTION.
    //:
    //: Measured 2026-11-17 with the real encoder, three real attachments and
    //: eleven queries, on the SAME quantity this floor is compared against —
    //: `forca_analise`, which is the cosine of the document's CENTROID:
    //:
    //:   queries the documents ANSWER   -> 0.449 .. 0.661  (6 cases)
    //:   queries NO document answers   -> 0.207 .. 0.350  (5 cases)
    //:
    //: No overlap in the sample. 0.399 is the midpoint, and it is a MEASURED
    //: boundary, not a round number chosen for looks.
    //:
    //: THE FIRST VALUE WAS 0.386 AND IT WAS WRONG — measured on the best
    //: chunk, not on the centroid. The best chunk separates lower (up to
    //: 0.323 on off-topic questions) because a single paragraph can look
    //: related by chance; the centroid has the whole document behind it. Using
    //: the chunk's floor against the centroid's number made the test 0.013
    //: too permissive, which is exactly the kind of small error that reports
    //: "on topic" for a question nothing answers.
    //:
    //: WHY IT BELONGS HERE AND NOT IN THE PANEL: the panel would otherwise
    //: hardcode a constant that the engine's own numbers define, and the two
    //: would drift the moment the encoder changes. It is data about the
    //: measurement, so it ships with the measurement.
inline constexpr double kPisoDeAssunto = 0.399;

//: An attachment with the three numbers that decide its order in the prompt.
struct AnexoPontuado {
    const AnexoRegistro* anexo = nullptr;
    double lexical = 0.0;
    double spectral = 0.0;
    double relevancia = 0.0;   // lexical + kSpectralWeight * spectral
    double combinado = 0.0;    // relevancia * peso
};

// The set of attachments of ONE conversation. Persisted as JSONL beside the
// session: the same format memory and checkpoint use, for the same reason — it
// survives a killed process and needs no database.
class RegistroAnexos {
public:
    explicit RegistroAnexos(std::string caminho);

    //: Stores a received attachment. The same sha256 does not duplicate:
    //: re-attaching only returns the weight to the maximum.
    //:
    //: Returns TRUE when the attachment was new to the registry, FALSE when it
    //: was already there. The caller needs the difference because there is
    //: second, derived state that must not be written twice: the session
    //: memory line. Measured 2026-11-17 — the gateway re-sends the whole
    //: registry every turn so the measurement has a vector per attachment, and
    //: because the memory write did not deduplicate, four lines accumulated
    //: for two attachments, and the model read the same fact twice.
    //: `pagina_de`/`pagina_ate` recortam o OCR de um PDF (1-based, fechado).
    //: Zero significa o documento inteiro — ver `AnexoPedido` em `anexo.hpp`
    //: para por que o chamador fatia em vez de esperar.
    bool adicionar(const ResultadoAnexo& anexo, int turno,
                   int pagina_de = 0, int pagina_ate = 0);

    //: The conversation rule. Called once per turn, with the question.
    void atualizar_pesos(const std::string& pergunta);

    //: Marks which attachments the agent ACTUALLY OPENED, from the turn's trace.
    //:
    //: Reads the WORM records of `arquivo_trilha` and marks `lido` on every
    //: attachment whose absolute path appears in a `Read` tool call. Called
    //: after the run, because the trace only exists then.
    //:
    //: Returning the count lets the caller report "the agent opened N of M" —
    //: the number that separates "the document was delivered" from "the
    //: document was used", which is the whole question the panel asks.
    std::size_t marcar_lidos(const std::string& arquivo_trilha, int turno);

    //: The attachments ordered by relevance x weight.
    //: `metodo` picks the ranking. Padrao is the historical behaviour and the
    //: default; Madhava proves the exclusion but needs vectors the caller
    //: supplies (see busca.hpp).
    std::vector<AnexoPontuado> relevantes(const std::string& pergunta,
                                          std::size_t limite = 6,
                                          MetodoBusca metodo = MetodoBusca::Padrao) const;

    //: A MESMA busca, com o certificado do Madhava quando houve um.
    //:
    //: ── POR QUE ESTA SOBRECARGA, E NÃO UMA FUNÇÃO NOVA ──────────────────
    //:
    //: `relevantes` devolve a lista. A prova é outra coisa: ela diz quantos
    //: documentos a cota PROVOU fora do top-K, contra que placar, e por qual
    //: rota a garantia vale. Esconder isso num campo do `AnexoPontuado` faria
    //: cada linha carregar uma cópia da mesma prova (~400 B por anexo).
    //:
    //: `consulta` sai preenchido só quando o método produziu prova; `vazio`
    //: distingue "não há prova" de "a prova diz zero". É o que se assina e o
    //: que entra no WORM.
    struct ProvaDaConsulta {
        std::string commitment_json;   //: vazio quando não houve prova
        bool tem_commitment = false;
        int excluidos_com_prova = 0;
        int bound_violations = 0;
        double latencia_ms = 0.0;
    };
    std::vector<AnexoPontuado> relevantes(const std::string& pergunta,
                                          std::size_t limite,
                                          MetodoBusca metodo,
                                          ProvaDaConsulta* prova) const;

    //: The block that goes into the system prompt, with the [ANEXO] marker and
    //: the path.
    //:
    //: ── `turno_atual` NÃO É OPCIONAL, E É A CORREÇÃO (2026-11-25) ───────
    //:
    //: A primeira versão listava o REGISTRO INTEIRO. Numa conversa com 9
    //: anexos de turnos anteriores, toda pergunta nova recebia os 9 no
    //: prompt: medido, 16.913 tokens para "qual o prazo de entrega?".
    //:
    //: O parâmetro é obrigatório de propósito. Um filtro opcional seria
    //: esquecido por um chamador novo, e o defeito voltaria sem quebrar
    //: nada — que é como ele apareceu. Um argumento sem default obriga quem
    //: chama a decidir de que turno está falando.
    std::string bloco_para_prompt(const std::string& pergunta, int turno_atual,
                                  std::size_t limite = 6) const;

    //: O bloco do prompt escolhido por TRECHO, com o certificado do Madhava.
    //:
    //: ── POR QUE ESTA SOBRECARGA EXISTE (2026-11-25) ─────────────────────
    //: A versão acima chama `relevantes()` sem método, isto é: SEMPRE o
    //: ranking padrão (lexical + espectral). O Madhava — que é o diferencial
    //: do produto e já tem a prova — nunca pontuava o que ia para o prompt.
    //:
    //: MEDIDO: um livro de 1,2M chars vira 512 chunks de 256. O ranking
    //: padrão os colapsa num vetor por documento (ou, depois da §50, amostra
    //: 8 KiB do começo, meio e fim). Em nenhum dos dois o trecho que
    //: responde chega ao modelo — e é ele que a pergunta pede.
    //:
    //: Com os chunks, o Madhava pontua CADA trecho e o prompt leva os que
    //: couberem, com o commitment dizendo quantos foram excluídos COM PROVA.
    //:
    //: `chunks` vem do arquivo `--vetores` (`WNXC`): cada vetor é um trecho,
    //: e `dono[i]` diz de qual anexo ele veio. Vazio = sem chunks, e o
    //: chamador cai no método padrão sem quebrar.
    std::string bloco_para_prompt_dos_trechos(
        const std::string& pergunta, int turno_atual,
        const std::vector<std::vector<float>>& vetores_consulta_e_chunks,
        const std::vector<std::uint32_t>& dono,
        const std::vector<std::string>& textos,
        std::size_t orcamento_chars,
        ProvaDaConsulta* prova = nullptr,
        const std::vector<std::string>& shas = {},
        //: A página de cada trecho (formato WNXD, §177: G1).
        //:
        //: Vazio nos formatos anteriores. Com ela, o bloco cita
        //: `## livro.pdf, pagina 87` — o endereço que o modelo pode repetir
        //: na resposta e que o `Read(page=87)` abre. Sem ela, cita só o nome,
        //: que é o que a árvore fazia e o que o produto não pode continuar
        //: fazendo.
        const std::vector<std::uint32_t>& paginas = {}) const;

    //: Measures every attachment's share of the ANALYSIS, for this question.
    //:
    //: Runs BEFORE the agent answers, on every attachment — not only the ones
    //: that reach the prompt. A document that ranked 8th still shaped the
    //: search space, and the company wants to know by how much.
    //:
    //: `relevancias` holds one number per attachment, in registry order: the
    //: cosine (or the default method's score) between the question and the
    //: document. They are normalised to fractions of the total and accumulated
    //: into `contribuicao_analise`.
    void medir_analise(const std::vector<double>& relevancias);


    //: Measures every attachment's share of the ANSWER, after it was written.
    //:
    //: Compares each attachment's own text against the reply: a document
    //: whose content the answer restates scores high, one that was read and
    //: ignored scores near zero.
    //:
    //: (The first version counted shared words — "a regex with a thesaurus",
    //: which misses every paraphrase and counts a word used in the opposite
    //: sense. The exact cosine replaced it; the old description survived in
    //: this comment for a while and is corrected here.)
    //: `vetor_resposta` is the embedding of what was written, and
    //: `vetores_anexos` one per attachment, in registry order. The measure is
    //: the engine's exact cosine between them — the same metric the search
    //: uses, not a lexical approximation of it.
    void medir_resposta(const std::vector<float>& vetor_resposta,
                        const std::vector<std::vector<float>>& vetores_anexos);


    //: The current shares, one per attachment in registry order. Empty when
    //: nothing has been measured yet.
    std::vector<std::pair<double, double>> contribuicoes() const;

    //: Everything the panel needs, computed HERE and not in the caller.
    //:
    //: The gateway used to receive the per-document numbers and then compute
    //: the ceiling, the ordering and the count in Python. That put a second
    //: implementation of "which document matters most" in a place that cannot
    //: be reconciled with the engine — the same defect the engine already fixed
    //: once for rankings (two implementations of "relevant" drift apart, and
    //: the one the reader sees is not the one the agent used).
    //:
    //: The ordering rule: by the ANALYSIS share, descending — it exists from
    //: the first answer, while the answer share only appears after the reply is
    //: compared against the text. Ties break on the answer share, then on the
    //: name, so the order is DETERMINISTIC: two calls with the same registry
    //: return the same order, which a list that reshuffles per request cannot
    //: promise.
    struct ResumoAtribuicao {
        //: Indices into `todos()`, already in display order.
        std::vector<std::size_t> ordem;
        //: The ceiling of each scale across the conversation, so a caller can
        //: paint a relative colour. 0 when nothing was measured.
        double max_analise = 0.0;
        double max_resposta = 0.0;
        //: How many attachments have at least one measurement.
        std::size_t medidos = 0;
        //: The sum of the analysis shares. It is 1.0 when every attachment was
        //: measured in the same turn — and the panel shows it, because a sum
        //: that is not 1.0 means a turn is missing, and a percentage that does
        //: not close is a number the reader must not trust.
        double soma_analise = 0.0;
        double soma_resposta = 0.0;
        //: True when NO attachment clears `kPisoDeAssunto` for this
        //: conversation. It means the question has left the material behind:
        //: the fractions still sum to 100%, because a fraction of a whole
        //: always sums to 100% — but there is no whole worth dividing.
        //:
        //: This is the honest answer to a question nobody can answer from the
        //: documents, and it is the one the panel could not give before: with
        //: two cosines of 0.09 and 0.11, division reports "46% / 54%", which
        //: reads as "both matter" when what happened is "neither is on topic".
        bool nenhum_no_assunto = false;
        //: The highest raw strength across the attachments. Reported so a
        //: reader can see HOW far below (or above) the floor the conversation
        //: sits, instead of a bare boolean.
        double maior_forca = 0.0;
    };
    ResumoAtribuicao resumo() const;

    bool vazio() const { return anexos_.empty(); }
    std::size_t tamanho() const { return anexos_.size(); }
    const std::vector<AnexoRegistro>& todos() const { return anexos_; }

    //: Set how the text of one entry was obtained, and persist it.
    //:
    //: `adicionar` decides this at entry, which is the only path PRODUCTION
    //: uses. This exists for the two cases that cannot go through it: a caller
    //: that learns the provenance after the fact (a re-extraction, an OCR that
    //: ran later), and a test that must build a registry entry whose label it
    //: controls — a test that had to reimplement extraction to check the label
    //: would be testing its own reimplementation.
    //:
    //: Returns false when the index is out of range, so a caller cannot write
    //: the wrong entry by arithmetic.
    bool marcar_extracao(std::size_t indice, const std::string& extracao);

    void carregar();
    void salvar() const;

private:
    static bool a_linha_json(const std::string& linha, AnexoRegistro* saida);
    static std::string para_linha_json(const AnexoRegistro& anexo);

    std::string caminho_;
    std::vector<AnexoRegistro> anexos_;
};

}  // namespace winnex
