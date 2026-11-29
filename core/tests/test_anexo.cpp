// test_anexo.cpp — o recipiente de recebimento de arquivos.
//
// What this suite proves, and why each case exists:
//
//   1. A file is identified by its CONTENT, not its name. A `.png` that is not
//      a PNG must be handled as what it really is before reaching the model —
//      a lying file gets answered confidently and wrongly.
//   2. The client's name does not escape the directory. `../../etc/passwd` is a
//      trivial attack and must become a harmless name.
//   3. The limit is checked BEFORE writing, and nothing is truncated.
//   4. The file is written where it was told, with owner-only permissions.
//   5. The attachment becomes a memory fact with path, type and size — what the
//      agent needs to use it without discovering it by trial.

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include "winnex/anexo.hpp"
#include "winnex/media.hpp"
#include "winnex/anexos.hpp"

namespace fs = std::filesystem;

static int falhas = 0;

static void checar(bool condicao, const std::string& o_que) {
    if (condicao) {
        std::printf("  ok    %s\n", o_que.c_str());
    } else {
        std::printf("  FALHA %s\n", o_que.c_str());
        falhas++;
    }
}

// A temporary directory that goes away at the end. It does not hardcode /tmp:
// the suite runs inside a container in some environments, where /tmp may not
// exist — and a test that depends on it fails for the wrong reason.
static fs::path diretorio_temporario() {
    std::error_code ec;
    fs::path base = fs::temp_directory_path(ec);
    if (ec) base = fs::current_path(ec);
    fs::path dir = base / ("winnex_anexo_" + std::to_string(::getpid()));
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    return dir;
}

// Magic bytes of a minimal PNG, with room for whatever content the test wants.
static std::string png_falso(const std::string& corpo = "conteudo") {
    return std::string("\x89PNG\r\n\x1a\n", 8) + corpo;
}

int main() {
    const fs::path raiz = diretorio_temporario();
    const std::string base = raiz.string();

    // ---- 1. CONTENT DECIDES THE TYPE --------------------------------------
    {
        winnex::AnexoPedido p;
        p.nome = "foto.png";
        p.bytes = png_falso();
        p.base_anexos = base;
        auto r = winnex::receber_anexo(p);
        checar(r.ok, "a valid PNG is accepted");
        checar(r.media_type == "image/png", "PNG is recognised from the content");
        checar(fs::exists(r.caminho), "the file exists on disk");
    }
    {
        // The name says .png, the content is not. Content wins.
        winnex::AnexoPedido p;
        p.nome = "mentira.png";
        p.bytes = "isto e texto, nao um png";
        p.base_anexos = base;
        auto r = winnex::receber_anexo(p);
        checar(r.ok, "a .png that is text is accepted as text");
        checar(r.media_type == "text/plain",
               "the type comes from the content, not the extension");
    }
    {
        // Opaque binary: no known magic and containing NUL.
        //
        // It used to be refused. Since 2026-11-16 it is ACCEPTED, and the test
        // changed with it: refusing at the door stopped the visitor sending a
        // .zip, a .docx, a dump — and the agent has tools for what it cannot
        // read through `Read`. What it does NOT get is the direct-read
        // shortcut, and that is what the test now checks.
        //
        // CORRECTED 2026-11-18: the sample used to START with `PK\x03\x04` —
        // the ZIP signature — while claiming to have "no known magic". That is
        // a zip header, and the sniffer is right to call it one. The lesson is
        // in which sample was chosen: a test that picks its bytes to match the
        // OLD answer stops testing the question. Real opaque bytes have no
        // signature at all, and that is the case worth checking.
        winnex::AnexoPedido p;
        p.nome = "blob.bin";
        p.bytes = std::string("\x00\x01\x02\x00binary\x00sem assinatura", 24);
        p.base_anexos = base;
        auto r = winnex::receber_anexo(p);
        checar(r.ok, "opaque binary is ACCEPTED (the visitor decides what to send)");
        checar(r.media_type == "application/octet-stream",
               "binary is identified as such, not as text");
        checar(!r.eh_texto, "binary is not marked as text");

        // AND A ZIP IS A ZIP — the type decides which extractor runs.
        winnex::AnexoPedido z;
        z.nome = "pacote.zip";
        z.bytes = std::string("PK\x03\x04\x14\x00\x00\x00\x08\x00arquivo", 24);
        z.base_anexos = base;
        auto rz = winnex::receber_anexo(z);
        checar(rz.ok, "a zip is accepted");
        checar(rz.media_type == "application/zip",
               "the ZIP signature is recognised as a zip");

        // E UMA PLANILHA NÃO É UM ZIP COMUM: o tipo decide o extrator, e um
        // `.xlsx` lido como arquivo dá a lista de XMLs em vez dos números.
        winnex::AnexoPedido x;
        x.nome = "precos.xlsx";
        x.bytes = std::string(
            "PK\x03\x04\x14\x00\x00\x00\x08\x00"
            "[Content_Types].xml docProps/app.xml xl/worksheets/sheet1.xml", 72);
        x.base_anexos = base;
        auto rx = winnex::receber_anexo(x);
        checar(rx.ok, "a spreadsheet is accepted");
        checar(rx.media_type ==
                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
               "a .xlsx is recognised as a spreadsheet, not as a plain zip");
    }

    // ---- 2. THE NAME DOES NOT ESCAPE --------------------------------------
    {
        winnex::AnexoPedido p;
        p.nome = "../../etc/passwd";
        p.bytes = "conteudo de texto qualquer";
        p.base_anexos = base;
        auto r = winnex::receber_anexo(p);
        checar(r.ok, "a traversal name is still accepted (sanitised)");
        checar(r.caminho.find(base) == 0,
               "the file landed INSIDE the receiving directory");
        checar(r.nome.find("..") == std::string::npos,
               "the final name does not contain `..`");
        checar(r.nome.find('/') == std::string::npos,
               "the final name does not contain a slash");
    }

    // ---- 3. SIZE IS CHECKED FIRST, AND NOTHING IS TRUNCATED ---------------
    {
        winnex::AnexoPedido p;
        p.nome = "grande.png";
        // One byte above the image limit: refuse, not cut.
        p.bytes = png_falso(std::string(winnex::kMaxImageBytes, 'x'));
        p.base_anexos = base;
        auto r = winnex::receber_anexo(p);
        checar(!r.ok, "above the limit is refused");
        checar(r.erro.find("truncated") != std::string::npos,
               "the refusal says it was NOT truncated");
        checar(!fs::exists(base + "/" + r.sha256.substr(0, 16) + "/grande.png"),
               "nothing was written for the refused file");
    }
    {
        winnex::AnexoPedido p;
        p.nome = "vazio.txt";
        p.base_anexos = base;
        auto r = winnex::receber_anexo(p);
        checar(!r.ok, "an empty file is refused");
    }

    // ---- 4. THE WRITTEN FILE MATCHES --------------------------------------
    {
        const std::string conteudo = "uma linha\noutra linha\n";
        winnex::AnexoPedido p;
        p.nome = "log.txt";
        p.bytes = conteudo;
        p.base_anexos = base;
        auto r = winnex::receber_anexo(p);
        checar(r.ok, "text is accepted");
        checar(r.bytes == conteudo.size(), "the reported size is the real one");
        checar(r.sha256.size() == 64, "the sha256 has 64 hex characters");

        std::ifstream f(r.caminho, std::ios::binary);
        const std::string lido((std::istreambuf_iterator<char>(f)),
                               std::istreambuf_iterator<char>());
        checar(lido == conteudo, "the written content is identical to what was sent");

        // Permissions: only the owner reads. A visitor's attachment is not public.
        const auto perms = fs::status(r.caminho).permissions();
        const bool outros_sem_leitura =
            (perms & fs::perms::others_read) == fs::perms::none;
        checar(outros_sem_leitura, "the file is not readable by others");
    }

    // ---- 5. THE MEMORY FACT -----------------------------------------------
    {
        winnex::AnexoPedido p;
        p.nome = "recorte.txt";
        p.bytes = "int main() { return 0; }";
        p.base_anexos = base;
        auto r = winnex::receber_anexo(p);
        const std::string frase = winnex::linha_de_memoria(r, "o que faz isso?");
        checar(frase.find("recorte.txt") != std::string::npos,
               "the memory fact cites the file name");
        checar(frase.find(r.caminho) != std::string::npos,
               "the memory fact cites the path — the agent need not guess");
        checar(frase.find("text/plain") != std::string::npos,
               "the memory fact cites the detected type");
        checar(frase.find("o que faz isso?") != std::string::npos,
               "the memory fact preserves the visitor's question");
    }

    // ---- 6. THE TEXT DETECTOR ---------------------------------------------
    {
        checar(winnex::parece_texto("linha 1\nlinha 2\n"),
               "plain ASCII is text");
        checar(winnex::parece_texto("acentuação em UTF-8: ação, ção"),
               "multibyte UTF-8 is text");
        checar(!winnex::parece_texto(std::string("abc\x00def", 7)),
               "NUL means binary");
        checar(!winnex::parece_texto(
                   std::string(100, static_cast<char>(0x01))),
               "control bytes are binary");
    }

    std::error_code ec;
    fs::remove_all(raiz, ec);

    // ---- 7. THE RECORD SURVIVES A ROUND TRIP, INCLUDING HOW IT WAS READ ---
    //
    // Measured 2026-11-16: `extracao` was added to the struct, used by the
    // extraction logic, and never serialised. It vanished at the first save and
    // read back empty, so a caller deciding how far to trust a number had no
    // way to know whether it came from the file's own text layer or from a
    // model reading pixels. The field is the difference between a quotation and
    // a transcription, and that difference must survive the disk.
    {
        const fs::path arquivo = fs::temp_directory_path() / "winnex-test-anexos-extracao.jsonl";
        fs::remove(arquivo, ec);
        winnex::ResultadoAnexo a;
        a.ok = true;
        a.caminho = "/tmp/fatura.pdf";
        a.nome = "fatura.pdf";
        a.media_type = "application/pdf";
        a.bytes = 4096;
        a.eh_texto = false;
        a.sha256 = "abc123";

        {
            winnex::RegistroAnexos r(arquivo.string());
            r.adicionar(a, 1);
            checar(r.tamanho() == 1, "the attachment was recorded");
        }
        {
            // A NEW registry reads what the previous one wrote.
            winnex::RegistroAnexos r(arquivo.string());
            checar(r.tamanho() == 1, "the record survived the save/load cycle");
            if (r.tamanho() == 1) {
                checar(r.todos()[0].media_type == "application/pdf",
                       "the media type survived");
                // The default when the field is absent is "texto", which is
                // what an attachment written before the field existed actually
                // was — never an empty string a reader would have to guess at.
                checar(!r.todos()[0].extracao.empty(),
                       "the extraction provenance is never empty after a round trip");
            }
        }
        fs::remove(arquivo, ec);
    }

    // ---- 8. THE PROMPT BLOCK SAYS HOW THE TEXT WAS OBTAINED ----------------
    //
    // The field existed, was serialised, and was NOT shown in the block the
    // agent reads. Measured 2026-11-18: a scanned document came back with a
    // 3-character text layer, `extracao` was "ilegivel", and the block said
    // nothing about it — so the agent read three characters and answered about
    // a document it never actually had.
    //
    // Two cases, because the label must appear only when it CHANGES the
    // decision: "texto" is the unremarkable case and printing it would be noise
    // on every ordinary attachment.
    {
        const fs::path arquivo = fs::temp_directory_path() / "winnex-test-anexos-bloco.jsonl";
        fs::remove(arquivo, ec);

        winnex::ResultadoAnexo legivel;
        legivel.ok = true;
        legivel.caminho = "/tmp/relatorio.pdf";
        legivel.nome = "relatorio.pdf";
        legivel.media_type = "application/pdf";
        legivel.bytes = 8192;
        legivel.eh_texto = false;
        legivel.sha256 = "aaa111";

        winnex::ResultadoAnexo sem_camada;
        sem_camada.ok = true;
        sem_camada.caminho = "/tmp/digitalizado.pdf";
        sem_camada.nome = "digitalizado.pdf";
        sem_camada.media_type = "application/pdf";
        sem_camada.bytes = 65536;
        sem_camada.eh_texto = false;
        sem_camada.sha256 = "bbb222";

        winnex::RegistroAnexos r(arquivo.string());
        r.adicionar(legivel, 1);
        r.adicionar(sem_camada, 1);
        // `extracao` lives on the REGISTRY entry, not on the receive result:
        // the result describes the file that arrived, the registry describes
        // what is known about it after extraction — and extraction happens
        // later, when a question needs the content.
        {
            auto todos = r.todos();
            for (std::size_t i = 0; i < todos.size(); i++) {
                if (todos[i].nome == "digitalizado.pdf") r.marcar_extracao(i, "ilegivel");
            }
        }

        // O TURNO VAI EXPLÍCITO desde 2026-11-25: o bloco só lista os anexos
        // DESTE turno. O registro foi preenchido com turno 1 logo acima.
        const std::string bloco = r.bloco_para_prompt("analise o documento", 1, 6);
        checar(bloco.find("[ANEXO]") != std::string::npos,
               "the block names the attachments");
        checar(bloco.find("extraction: ilegivel") != std::string::npos,
               "an unreadable document says so in the block");
        checar(bloco.find("do not opine on the content from the name alone")
                   != std::string::npos,
               "and says what to do about it");
        // "texto" is the ordinary case: it must NOT be printed, or every
        // attachment carries a line that tells the agent nothing.
        std::size_t ocorrencias = 0;
        for (std::size_t p = bloco.find("extraction: texto");
             p != std::string::npos; p = bloco.find("extraction: texto", p + 1)) {
            ocorrencias++;
        }
        checar(ocorrencias == 0,
               "a normally extracted document prints no extraction line");

        fs::remove(arquivo, ec);
    }

    // ---- O ANEXO DE ONTEM NÃO ENTRA NO PROMPT DE HOJE (2026-11-25) --------
    //
    // MEDIDO no demo: uma conversa acumulou 9 documentos (23 MB). Toda
    // pergunta seguinte recebia os nove no prompt — 16.913 tokens para
    // "qual o prazo de entrega?". O orçamento de anexo é POR DOCUMENTO, e
    // nove sob o mesmo teto somam nove vezes.
    //
    // A causa tinha TRÊS elos, e os três eram silenciosos:
    //   1. `bloco_para_prompt` listava o registro INTEIRO, sem turno;
    //   2. a lambda `registrar` recebia `std::size_t bytes`, fazia
    //      `(void)bytes` e cravava `adicionar(recebido, 1)` — todo anexo de
    //      toda execução virava turno 1;
    //   3. o motor não recebia o número do turno de lugar nenhum.
    //
    // Este bloco trava o EFEITO: o prompt de um turno não menciona o anexo
    // de outro. Se qualquer um dos três elos voltar, ele falha.
    {
        const auto arquivo2 = fs::temp_directory_path() / "winnex_test_turnos.jsonl";
        fs::remove(arquivo2, ec);

        auto montar = [](const char* nome, const char* sha) {
            winnex::ResultadoAnexo a;
            a.ok = true;
            a.nome = nome;
            a.caminho = std::string("/tmp/") + nome;
            a.media_type = "text/plain";
            a.bytes = 40;
            a.sha256 = sha;
            a.eh_texto = true;
            return a;
        };

        winnex::RegistroAnexos r2(arquivo2.string());
        r2.adicionar(montar("velho1.txt", "v1"), 1);
        r2.adicionar(montar("velho2.txt", "v2"), 1);
        r2.adicionar(montar("deste.txt", "d1"), 2);

        const std::string b2 = r2.bloco_para_prompt("qual o prazo?", 2, 8);
        checar(b2.find("deste.txt") != std::string::npos,
               "o bloco mostra o anexo do turno ATUAL");
        checar(b2.find("velho") == std::string::npos,
               "o bloco NAO leva anexo de turno anterior");

        // Sem anexo neste turno o bloco é VAZIO — não um cabeçalho sem
        // conteúdo, que ensina o modelo a inventar o que viria depois.
        checar(r2.bloco_para_prompt("qual o prazo?", 3, 8).empty(),
               "sem anexo neste turno, o bloco e' vazio");

        // E o turno 1 continua vendo os DELE: um filtro que zera tudo seria
        // "correto" e inútil — o anexo que o visitante acabou de mandar tem
        // de aparecer.
        const std::string b1 = r2.bloco_para_prompt("qual o prazo?", 1, 8);
        checar(b1.find("velho1.txt") != std::string::npos,
               "o turno 1 continua vendo os anexos do turno 1");
        checar(b1.find("deste.txt") == std::string::npos,
               "o turno 1 NAO ve o anexo do turno 2");

        fs::remove(arquivo2, ec);
    }

    // ---- O RECORTE NÃO PERDE O DOCUMENTO (2026-11-25) ---------------------
    //
    // MEDIDO no `bench_conhecimento_v2.py` (28.638 bytes): o orçamento de
    // 12.000 cortava os PRIMEIROS 12.000 bytes. O modelo leu 44% do arquivo
    // e a análise que produziu omitiu justamente as limitações do código —
    // que ficam no fim. Não foi falha do modelo: o material não chegou, e o
    // que chegou foi escolhido por POSIÇÃO.
    //
    // A primeira correção usou `hrr_encode` para escolher por relevância.
    // MEDIDO, e ele escolheu o RUÍDO: 0,3292 para um trecho que repetia as
    // palavras da pergunta sem respondê-la, contra 0,3125 para o trecho com
    // a resposta. HRR casa vocabulário — `memoria/ingestao.py:300` mediu
    // separação de 0,0062 entre documentos de assuntos diferentes.
    //
    // Sem encoder semântico no motor, a garantia possível é outra: o recorte
    // NUNCA perde o começo nem o fim. Este bloco trava isso.
    {
        std::string doc = "INICIO assinatura do modulo.\n\n";
        for (int i = 0; i < 60; i++) {
            doc += "CORPO " + std::to_string(i) +
                   " linha de implementacao com tamanho tipico de sessenta chars.\n\n";
        }
        doc += "FIM ressalvas e limitacoes do codigo.\n";

        // DOCUMENTO QUE CABE: volta inteiro, sem tocar.
        const std::string inteiro =
            winnex::trechos_que_cabem(doc, "pergunta", doc.size() + 100);
        checar(inteiro == doc, "documento que cabe volta inteiro, sem recorte");

        // DOCUMENTO QUE NÃO CABE: começo E fim presentes.
        const std::string recorte = winnex::trechos_que_cabem(doc, "pergunta", 1200);
        checar(recorte.size() <= 1200, "o recorte respeita o orcamento");
        checar(recorte.find("INICIO") != std::string::npos,
               "o recorte NAO perde o comeco do documento");
        checar(recorte.find("FIM") != std::string::npos,
               "o recorte NAO perde o fim do documento — o defeito medido");

        // E O ORÇAMENTO É USADO: um recorte que devolve metade do que cabe
        // desperdiça contexto que o modelo poderia ter lido.
        checar(recorte.size() > 1200 / 2,
               "o recorte usa a maior parte do orcamento, nao um decimo");

        // ORÇAMENTO MINÚSCULO AINDA DEVOLVE ALGO — e não o vazio, que faria
        // o anexo sumir do prompt sem aviso.
        const std::string minimo = winnex::trechos_que_cabem(doc, "pergunta", 50);
        checar(!minimo.empty() && minimo.size() <= 50,
               "orcamento minusculo devolve um pedaco, nao o vazio");
    }

    // ---- O ORÇAMENTO VEM DO CONTEXTO, NÃO DE UM NÚMERO FIXO --------------
    //
    // MEDIDO 2026-11-25: o orçamento era 12.000 fixos, e o sg-core desta
    // placa comporta 19.344 tokens — um arquivo de 28.638 bytes CABE, e foi
    // truncado em 12.000. O modelo respondeu sobre 44% do documento e a
    // análise omitiu justamente as limitações, que ficam no fim.
    //
    // A conta é: `(contexto - sistema - resposta) * chars_por_token`. Ela
    // tem de CRESCER com o contexto e CAIR no padrão seguro quando o número
    // é pequeno demais para valer a pena.
    {
        // Sem a variável: o padrão medido como seguro.
        ::unsetenv("WINNEX_CTX_TOKENS");
        const std::size_t padrao = winnex::orcamento_texto_anexo(64u << 10);
        checar(padrao == 12000, "sem WINNEX_CTX_TOKENS, o orcamento e' 12.000");

        // Com um contexto grande: cresce, e cabe o arquivo do caso real.
        ::setenv("WINNEX_CTX_TOKENS", "19344", 1);
        const std::size_t grande = winnex::orcamento_texto_anexo(64u << 10);
        checar(grande > 28638, "com contexto de 19.344 tok, cabe um arquivo de 28.638 bytes");

        // Com um contexto pequeno: NÃO inventa orçamento grande. Um documento
        // que ocupa a janela inteira não deixa espaço para responder sobre
        // ele, e isso é pior que truncar.
        ::setenv("WINNEX_CTX_TOKENS", "4096", 1);
        const std::size_t pequeno = winnex::orcamento_texto_anexo(64u << 10);
        checar(pequeno == 12000, "contexto pequeno cai no padrao, nao no maximo");

        // Um valor absurdo não pode virar orçamento absurdo.
        ::setenv("WINNEX_CTX_TOKENS", "-5", 1);
        checar(winnex::orcamento_texto_anexo(64u << 10) == 12000,
               "contexto invalido cai no padrao");
        ::unsetenv("WINNEX_CTX_TOKENS");
    }

    std::printf("\n%s (%d falha%s)\n", falhas == 0 ? "PASSOU" : "FALHOU",
                falhas, falhas == 1 ? "" : "s");
    return falhas == 0 ? 0 : 1;
}
