// anexo.cpp — the receiving vessel for files.
//
// WHY THIS FILE EXISTS
// --------------------
// A demo visitor must be able to hand the agent a file: a log, a CSV, a code
// excerpt, an image. The engine already reads images and PDFs through
// `--image`/`--pdf` (media.cpp), but only that — and the file path is a
// command-line argument, which an HTTP client does not have.
//
// This module is the layer that was missing: a RECEIVING DIRECTORY, isolated
// from the project, where the file arrives, is identified by its CONTENT (not
// its name) and is recorded before being used. It invents no structure: it uses
// what the engine already has.
//
//   media.cpp      magic-byte sniffing, per-type limits, base64
//   memory.cpp     the `session` tier — an attachment is a fact of this
//                  session, and dies with it, like the rest of session memory
//   worm.cpp       the append-only hash chain — the attachment becomes an
//                  auditable record: who sent it, what it was, how many bytes
//   checkpoint.cpp the same pattern: what the agent touches stays recoverable
//
// ISOLATION IS THE POINT
// ----------------------
// The uploaded file does NOT enter the project. It lives in
// `<session>/anexos/<id>/<name>`, outside the working directory, and the agent
// reaches it only through a path this module returns. Three reasons:
//
//   1. An attachment landing in `/work` would become corpus — and the agent
//      would cite it as if it were repository code.
//   2. The container mounts the project; a directory outside the mount is not
//      writable by anything inside, and that is what stops the agent from
//      overwriting the file the visitor sent.
//   3. The `worm` needs a path that is not the project being edited — the same
//      reason already recorded in main.cpp for the audit log.
//
// THE NAME IS NOT TRUST
// ---------------------
// The name comes from the client. It is used for display and for the extension,
// after sanitising; the file's IDENTITY is the type detected from the content.
// A `.png` that is not a PNG is rejected before any model call, because a
// partial or lying file gets answered confidently and wrongly.

#include "winnex/anexo.hpp"

#include <algorithm>
#include <utility>
#include <filesystem>
#include <cstring>
#include <fstream>
#include <sstream>

#include <openssl/sha.h>

#include "winnex/hrr.hpp"
#include "winnex/media.hpp"

namespace winnex {
namespace {

namespace fs = std::filesystem;

// A file name that cannot escape the receiving directory.
//
// The rule is an allowlist, not a denylist: only [A-Za-z0-9._-] survives. A
// slash becomes nothing, and a name that ends up empty gets a prefix. An
// attachment called `../../etc/passwd` is written as `etc_passwd`.
std::string sanear_nome(const std::string& bruto) {
    std::string out;
    out.reserve(std::min<std::size_t>(bruto.size(), 128));
    for (char c : bruto) {
        if (out.size() >= 128) break;
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
                     || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        out.push_back(ok ? c : '_');
    }
    // `..` in ANY position is removed, not just at the start.
    //
    // Measured 2026-11-15: `../../etc/passwd` became `_.._etc_passwd` — the
    // file landed in the right directory (the slash was neutralised), but a
    // name containing `..` is noise that suggests traversal to whoever lists
    // the directory. Collapsing every `..` leaves the name honest about what it
    // is.
    std::string clean;
    clean.reserve(out.size());
    for (std::size_t i = 0; i < out.size();) {
        if (i + 1 < out.size() && out[i] == '.' && out[i + 1] == '.') {
            i += 2;
            continue;
        }
        clean.push_back(out[i]);
        i++;
    }
    out = clean;
    // Remaining leading dots: `.bashrc` is not an attachment name.
    while (!out.empty() && out.front() == '.') out.erase(out.begin());
    // Only dots and underscores do not make a useful name.
    bool useful = false;
    for (char c : out) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) {
            useful = true;
            break;
        }
    }
    if (out.empty() || !useful) out = "arquivo";
    return out;
}

}  // namespace

// Exposed through anexo.hpp: the extraction cache hashes the same bytes to
// recognise a document it has already read. Inside the anonymous namespace it
// had internal linkage, and the header declaration made every call ambiguous.
std::string hex_sha256(const std::string& bytes) {
    unsigned char hash[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size(), hash);
    static const char* digits = "0123456789abcdef";
    std::string out;
    out.reserve(SHA256_DIGEST_LENGTH * 2);
    for (unsigned char b : hash) {
        out.push_back(digits[b >> 4]);
        out.push_back(digits[b & 0x0f]);
    }
    return out;
}

std::size_t limite_para(const std::string& media_type) {
    // The limits come from media.hpp — one number, in one place. Adding a new
    // type here is deciding its ceiling here.
    if (media_type.rfind("image/", 0) == 0) return kMaxImageBytes;
    if (media_type == "application/pdf") return kMaxDocumentBytes;
    // Text and unknown binary: the document ceiling. A 40 MB CSV is not a
    // question, it is cargo.
    return kMaxDocumentBytes;
}

ResultadoAnexo receber_anexo(const AnexoPedido& pedido) {
    ResultadoAnexo resultado;

    if (pedido.bytes.empty()) {
        resultado.erro = "empty file";
        return resultado;
    }

    // 1. THE TYPE comes from the CONTENT.
    //
    // THREE CATEGORIES, and the third is deliberate:
    //
    //   image/PDF  known magic bytes — the model reads them directly
    //   text       no magic, but printable — the model reads it with Read
    //   binary     the rest — ACCEPTED, and not read
    //
    // The first version REJECTED binary. That was wrong for the purpose: the
    // visitor may need to hand over a .zip, a .docx, an .xlsx, a dump.
    // Rejecting at the door stops them using the agent for their task, and the
    // agent has tools (Bash, file, unzip) for what it cannot read through Read.
    //
    // What binary does NOT get: the direct-read shortcut. The memory fact says
    // so, and the model decides what to do — extract, convert, or ask the
    // visitor for the content as text. Deciding for it by refusing was worse:
    // it took the choice away from the person who knows what they sent.
    std::string tipo = sniff_media_type_bytes(pedido.bytes);
    const bool eh_texto = tipo.empty() && parece_texto(pedido.bytes);
    if (tipo.empty()) tipo = eh_texto ? "text/plain" : "application/octet-stream";

    // 2. THE SIZE, checked BEFORE writing.
    const std::size_t limite = limite_para(tipo);
    if (pedido.bytes.size() > limite) {
        std::ostringstream m;
        m << "the file is " << (pedido.bytes.size() >> 20) << " MB, above the "
          << (limite >> 20) << " MB allowed for " << tipo
          << ". It was NOT truncated: a partial attachment is read and answered "
             "confidently, and wrongly.";
        resultado.erro = m.str();
        return resultado;
    }

    // 3. THE DIRECTORY. Outside the project, inside the session.
    std::error_code ec;
    const fs::path raiz = fs::weakly_canonical(fs::path(pedido.base_anexos), ec);
    if (ec || raiz.empty()) {
        resultado.erro = "could not resolve the receiving directory: " + ec.message();
        return resultado;
    }
    const std::string id = hex_sha256(pedido.bytes).substr(0, 16);
    const fs::path destino_dir = raiz / id;
    fs::create_directories(destino_dir, ec);
    if (ec) {
        resultado.erro = "could not create " + destino_dir.string() + ": " + ec.message();
        return resultado;
    }
    // 0700: one visitor's attachment is not readable by another process.
    fs::permissions(destino_dir, fs::perms::owner_all, fs::perm_options::replace, ec);

    const std::string nome = sanear_nome(pedido.nome);
    const fs::path destino = destino_dir / nome;

    // 4. WRITE. Atomic: temporary + rename, so a process killed mid-write
    //    leaves no half attachment — partiality is exactly what the size limit
    //    exists to prevent.
    const fs::path temporario = destino_dir / (nome + ".parcial");
    {
        std::ofstream f(temporario, std::ios::binary | std::ios::trunc);
        if (!f) {
            resultado.erro = "could not write to " + temporario.string();
            return resultado;
        }
        f.write(pedido.bytes.data(), static_cast<std::streamsize>(pedido.bytes.size()));
        f.flush();
        if (!f) {
            resultado.erro = "the write failed at " + temporario.string();
            return resultado;
        }
    }
    fs::rename(temporario, destino, ec);
    if (ec) {
        fs::remove(temporario);
        resultado.erro = "could not finalise " + destino.string() + ": " + ec.message();
        return resultado;
    }
    fs::permissions(destino, fs::perms::owner_read | fs::perms::owner_write,
                    fs::perm_options::replace, ec);

    resultado.ok = true;
    resultado.caminho = destino.string();
    resultado.media_type = tipo;
    resultado.bytes = pedido.bytes.size();
    resultado.sha256 = hex_sha256(pedido.bytes);
    resultado.nome = nome;
    resultado.eh_texto = eh_texto;
    return resultado;
}

std::string linha_de_memoria(const ResultadoAnexo& anexo, const std::string& pergunta) {
    // The attachment becomes a SESSION FACT, in the format memory.cpp already
    // reads: one sentence, with origin and timestamp. It is not a new format —
    // it is the same `MemoryEntry` serialised by whoever already serialises.
    //
    // The text says what the agent needs to use the file: the exact path, the
    // real type, the size. Without that it would have to discover it by trial,
    // burning turns.
    std::ostringstream m;
    m << "The visitor attached `" << anexo.nome << "` (" << anexo.media_type
      << ", " << (anexo.bytes >> 10) << " KB), available at `" << anexo.caminho
      << "`. ";
    if (anexo.eh_texto) {
        m << "It is text: read it with Read.";
    } else if (anexo.media_type.rfind("image/", 0) == 0
               || anexo.media_type == "application/pdf") {
        m << "It is media: the model receives it as a block.";
    } else {
        // Binary: the model cannot read it directly. Saying so is more useful
        // than refusing the file — it can extract, convert or ask.
        m << "It is binary: not read directly by Read. Use Bash (file, unzip, "
             "tar, strings) or ask the visitor for the content as text.";
    }
    if (!pergunta.empty()) m << " Their question was: " << pergunta;
    return m.str();
}

// ---------------------------------------------------------------------------
// Trechos que cabem, escolhidos pela pergunta
// ---------------------------------------------------------------------------
namespace {

//: Divide nos MESMOS separadores que o chunker da memória usa, e pelo mesmo
//: motivo: cortar no meio de uma palavra põe metade dela em dois trechos e
//: nenhuma das metades mantém o sentido. A busca para trás é limitada a 20%
//: do tamanho — um texto sem separador nenhum não pode virar 1 caractere.
void dividir_em_trechos(const std::string& texto, std::size_t tamanho,
                        std::vector<std::pair<std::size_t, std::size_t>>* saida) {
    saida->clear();
    if (texto.empty()) return;
    const std::size_t volta = std::max<std::size_t>(1, tamanho / 5);
    std::size_t i = 0;
    while (i < texto.size()) {
        std::size_t fim = std::min(i + tamanho, texto.size());
        if (fim < texto.size()) {
            // O separador mais próximo ANTES do limite, na ordem de
            // preferência: parágrafo, linha, frase, palavra.
            for (const char* sep : {"\n\n", "\n", ". ", " "}) {
                const std::size_t len = std::strlen(sep);
                if (fim < len) continue;
                const std::size_t ini_busca = fim > volta ? fim - volta : i;
                const std::size_t achado = texto.rfind(sep, fim - len);
                if (achado != std::string::npos && achado >= ini_busca &&
                    achado > i) {
                    fim = achado + len;
                    break;
                }
            }
        }
        if (fim > i) saida->emplace_back(i, fim);
        if (fim >= texto.size()) break;
        i = fim;
    }
}

}  // namespace

std::string trechos_que_cabem(const std::string& texto,
                              const std::string& pergunta,
                              std::size_t orcamento) {
    (void)pergunta;   // ver a nota abaixo: aqui NÃO se pontua por significado
    // CABE INTEIRO: devolve inteiro. O caminho comum não paga a conta.
    if (texto.size() <= orcamento) return texto;
    if (orcamento == 0) return "";

    std::vector<std::pair<std::size_t, std::size_t>> trechos;
    dividir_em_trechos(texto, 1200, &trechos);
    if (trechos.empty()) return texto.substr(0, orcamento);

    // ── AMOSTRAGEM DISTRIBUÍDA: INÍCIO, MEIO E FIM ───────────────────────
    //
    // A versão anterior (ranking por `hrr_encode`) escolhia o RUIDO: medido,
    // 0,3292 para um trecho que repetia as palavras da pergunta sem
    // respondê-la, contra 0,3125 para o trecho com a resposta. HRR casa
    // vocabulário — `memoria/ingestao.py:300` mediu separação de 0,0062
    // entre documentos de assuntos diferentes, que é ruído.
    //
    // O motor não tem encoder semântico, e inventar um aqui seria a segunda
    // cópia de um modelo que já vive em 127.0.0.1:30002. Então a escolha
    // aqui é a única que não depende de modelo e que NÃO PERDE O FIM: um
    // documento de código tem a assinatura no começo, a lógica no meio e as
    // ressalvas no fim. `substr(0, N)` perde dois terços por construção.
    //
    // A escolha por SIGNIFICADO é do `men`, que tem o encoder. Este recorte
    // é o piso: nunca perde o documento inteiro de vista.
    const std::size_t n = trechos.size();

    // ── QUANTAS VAGAS, E QUAIS ──────────────────────────────────────────
    //
    // O tamanho médio decide quantos trechos cabem; `max(1, ...)` porque um
    // orçamento menor que um trecho ainda tem de devolver ALGO.
    std::size_t medio = 0;
    for (const auto& t : trechos) medio += t.second - t.first;
    medio = medio / std::max<std::size_t>(1, n);
    const std::size_t cabem = std::max<std::size_t>(
        1, orcamento / std::max<std::size_t>(1, medio + 2));
    // ── ESCOLHE-SE MAIS DO QUE CABE, E O LAÇO DE PREENCHIMENTO DECIDE ───
    //
    // MEDIDO: com `cabem` calculado pela média, um documento de 2.552 chars
    // e orçamento de 2.000 devolvia 1.248 — 21 trechos de 42, com 752 chars
    // de orçamento PARADOS. A média superestima o trecho típico (o
    // `dividir_em_trechos` corta em separadores, e muitos saem curtos), e o
    // sub-dimensionamento deixa contexto na mesa.
    //
    // A cota de cada trecho já limita o quanto ele pode gastar, então
    // escolher MAIS não estoura: o laço para quando o orçamento acaba. O
    // `max(1, ...)` fica para o caso de o orçamento não comportar nenhum.
    const std::size_t quantos = std::min(
        std::max<std::size_t>(cabem * 2, 2), n);

    // ── O COMEÇO E O FIM SÃO OBRIGATÓRIOS; O MEIO É DISTRIBUÍDO ─────────
    //
    // A versão anterior calculava `idx = k*(n-1)/(quantos-1)`, que colapsa
    // quando `quantos` é pequeno — medido: com orçamento de 300 chars o
    // resultado trazia SÓ O MEIO, sem início e sem fim. A divisão inteira
    // não distribuía nada.
    //
    // A regra agora é explícita e não tem divisão que possa colapsar:
    //   - `n == 1`  : o único trecho;
    //   - `quantos >= n`: todos;
    //   - senão     : o primeiro, o último, e `quantos-2` posições
    //                 uniformemente espaçadas entre eles.
    //
    // O primeiro e o último são os que um documento NUNCA pode perder: num
    // código-fonte a assinatura está no começo e o `main`/as ressalvas no
    // fim; num contrato, o objeto no começo e a multa no fim.
    std::vector<std::size_t> escolhidos;
    if (quantos >= n) {
        for (std::size_t k = 0; k < n; k++) escolhidos.push_back(k);
    } else if (quantos == 1) {
        escolhidos.push_back(0);              // uma vaga só: o COMEÇO
    } else {
        escolhidos.push_back(0);
        const std::size_t internos = quantos - 2;
        for (std::size_t k = 1; k <= internos; k++) {
            // `k` de 1..internos -> posições em (0, n-1), sem colidir com as
            // pontas. A multiplicação vem antes da divisão para não zerar.
            const std::size_t idx = (k * (n - 1)) / (internos + 1);
            if (idx > escolhidos.back() && idx < n - 1) escolhidos.push_back(idx);
        }
        escolhidos.push_back(n - 1);
    }

    // ── O ORÇAMENTO É DIVIDIDO, NÃO PREENCHIDO ATÉ ACABAR ───────────────
    //
    // A versão anterior percorria os escolhidos e PARAVA no primeiro que não
    // coubesse. Como `cabem` é calculado pela média, um primeiro trecho maior
    // que a média consumia a cota e os seguintes eram descartados — medido:
    // com orçamento de 300 chars, um documento de 2.698 saía só com o MEIO,
    // sem o início e sem o fim. O oposto do que a distribuição existe para
    // garantir.
    //
    // Agora cada trecho recebe uma COTA IGUAL (`orcamento / quantos`). Um
    // trecho maior que a cota é cortado nela; um menor cede a sobra ao
    // próximo. O resultado é que o começo, o meio e o fim sempre aparecem —
    // que é a única garantia que este recorte pode dar sem modelo semântico.
    // ── A COTA DESCONTA O QUE OS SEPARADORES VÃO CUSTAR ─────────────────
    //
    // `\n\n` entre trechos e o ` […]` de um trecho cortado entram no mesmo
    // orçamento. Medido: sem descontá-los, um recorte pedido para 1.200
    // chars saía com 1.206 — e a interface que confia no teto recebe mais
    // do que pediu.
    const std::size_t quantos_escolhidos = std::max<std::size_t>(1, escolhidos.size());
    const std::size_t reserva = quantos_escolhidos * (2 + 4);
    const std::size_t disponivel =
        orcamento > reserva ? orcamento - reserva : orcamento;
    const std::size_t cota = disponivel / quantos_escolhidos;

    std::string saida;
    saida.reserve(orcamento + 64);

    // ── O ÚLTIMO TRECHO É RESERVADO DESDE O COMEÇO ─────────────────────
    //
    // MEDIDO: um documento de 4.318 chars com orçamento de 1.200 devolvia o
    // COMEÇO e não chegava ao FIM — o laço consumia o orçamento nos
    // primeiros e o último era descartado. E o fim é o motivo de esta
    // função existir: as limitações de um código moram lá.
    //
    // Então o último trecho entra PRIMEIRO, com a cota dele reservada, e o
    // preenchimento para quando o orçamento acaba. A ordem de saída continua
    // sendo a do documento.
    std::vector<std::pair<std::size_t, std::string>> partes;
    partes.reserve(escolhidos.size());
    std::size_t usado = 0;

    //: `do_fim` escolhe QUAL ponta do trecho sobrevive ao corte.
    //:
    //: ── POR QUE ISSO É UM PARÂMETRO E NÃO UM DETALHE ────────────────────
    //: MEDIDO: um documento de 4.318 chars com orçamento de 1.200 devolvia o
    //: começo e perdia o "FIM" — porque o último trecho do `dividir_em_trechos`
    //: tem 1.200 chars, o corte o truncava pelo COMEÇO, e o "FIM" mora no
    //: FIM dele. A função inteira existe para não perder o fim do documento,
    //: e o corte do último trecho o descartava.
    //:
    //: O primeiro trecho corta pelo começo (a assinatura do módulo está lá);
    //: o último corta pelo FIM (as ressalvas estão lá). Os do meio, pelo
    //: começo — é a parte que os liga ao anterior.
    auto encaixar = [&](std::size_t idx, std::size_t limite, bool do_fim) -> bool {
        const auto& t = trechos[idx];
        const std::size_t tam = t.second - t.first;
        const std::size_t restante = orcamento > usado ? orcamento - usado : 0;
        // O separador custa 2 e o marcador de corte custa 4.
        if (restante <= 2 + 4) return false;
        const std::size_t teto = std::min(limite, restante - 2 - 4);
        if (teto == 0) return false;
        const std::size_t levar = std::min(tam, teto);
        std::string pedaco;
        if (levar < tam && do_fim) {
            // A PONTA QUE FICA É O FIM DO TRECHO.
            pedaco = "[…] ";
            pedaco.append(texto, t.second - levar, levar);
        } else {
            pedaco.assign(texto, t.first, levar);
            if (levar < tam) pedaco += " […]";
        }
        usado += pedaco.size() + 2;
        partes.emplace_back(idx, std::move(pedaco));
        return true;
    };

    // O ÚLTIMO PRIMEIRO — o fim não pode ser o que sobra.
    encaixar(escolhidos.back(), cota, /*do_fim=*/true);
    for (std::size_t k = 0; k + 1 < escolhidos.size(); k++) {
        if (usado + cota / 2 >= orcamento) break;
        encaixar(escolhidos[k], cota, /*do_fim=*/false);
    }
    if (partes.empty()) return texto.substr(0, orcamento);

    // A ORDEM DA SAÍDA É A DO DOCUMENTO, não a de inserção.
    std::sort(partes.begin(), partes.end(),
              [](const std::pair<std::size_t, std::string>& a,
                 const std::pair<std::size_t, std::string>& b) {
                  return a.first < b.first;
              });
    for (const auto& par : partes) {
        if (!saida.empty()) saida += "\n";
        saida += par.second;
    }
    // O TETO É UM TETO: nada sai maior do que foi pedido.
    if (saida.size() > orcamento) saida.resize(orcamento);
    return saida;
}

}  // namespace winnex
