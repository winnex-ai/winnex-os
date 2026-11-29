// serve.cpp — o `sg-core serve`: inferencia nativa por HTTP, sem terceiro.
//
// O QUE ESTE BINARIO SUBSTITUI
// ----------------------------
// O servidor de inferencia em Python/CUDA (7,4 GB de VRAM) respondia
// `/v1/chat/completions` para o motor `winnex-code`. Este binario responde o
// mesmo caminho, com o mesmo corpo, usando o `ForwardEngine` do `sg-core`:
// safetensors por mmap, matmul AVX2, atencao por OpenCL. Nenhum Python, nenhum
// CUDA, nenhum container.
//
// O CONTRATO VEM DO CLIENTE, NAO DA MINHA MEMORIA.
// `openai_wire.cpp` e' quem consome esta resposta, entao o formato foi lido de
// la': `choices[0].message.content`, `choices[0].finish_reason`,
// `usage.prompt_tokens` / `usage.completion_tokens`. Um campo com outro nome
// produziria uma resposta vazia com HTTP 200 -- o defeito que o gateway ja'
// documentou ("200 com ZERO caracteres").
//
// O QUE ELE NAO FAZ, e por que
// ----------------------------
// Nao faz `tools` / function calling. O motor envia `tools` no corpo e espera
// `tool_calls` de volta; um modelo de 4B local nao tem o formato de function
// calling treinado de forma confiavel, e inventar um parser de tool calls
// dentro deste servidor seria uma segunda implementacao da camada de
// ferramentas. O que ele faz: responde texto. O agente continua decidindo o
// que fazer com ele.
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <functional>
#include <fstream>
#include <cstdlib>
#include <cerrno>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#if defined(__GLIBC__)
#include <execinfo.h>   // backtrace: glibc, NAO musl (§146.46)
#endif
#include <unistd.h>
#endif

#include "winnex_nano/bpe.hpp"
#include "winnex_nano/forward.hpp"
#include "winnex_nano/protocol.hpp"
#include "winnex_nano/safetensors.hpp"
#include "winnex_nano/wnxf.hpp"

// O PARSER DO PROTOCOLO VEM DE `protocol.hpp`, e não mais daqui.
//
// Ele morava neste arquivo, sem teste, atrás de um servidor que exige GPU e
// 20 s de carga para subir — e por isso o defeito de 2026-11-21 (o modelo lendo
// `textolatytypetext`) sobreviveu três dias. O parser é puro; o teste dele roda
// em milissegundos.
using winnex_nano::protocol::ler_mensagens;
using winnex_nano::protocol::Mensagem;
using winnex_nano::protocol::texto_do_campo;
using winnex_nano::protocol::valor_de;

namespace {

std::atomic<bool> rodando{true};

void ao_sinal(int) { rodando = false; }

// ── O SEGV DEIXA DE SER MUDO (§106 → §107) ──────────────────────────────
//
// MEDIDO 2026-11-27: o modo `--so-encoder` morreu 12 vezes em uma hora com
// `status=11/SEGV`, e NENHUMA dessas mortes disse onde. O §106 listou o que
// faltava e concluiu que sem `gdb`, sem `coredumpctl` e sem core dump "cada
// tentativa é chute". Mas a informação não estava na máquina — estava no
// processo. `execinfo.h` é glibc, não exige root, e `backtrace_symbols_fd` é
// assíncrono-seguro o bastante para rodar DENTRO do handler.
//
// O RESULTADO VAI PARA UM ARQUIVO, NÃO PARA O stderr. Sob systemd o stderr é
// o journal, e o journal trunca o que não couber; um despejo de pilha é
// justamente o que não pode ser truncado. O caminho é o que o §106 apontou
// como inexistente: `TREE_SEGV_PATH` no ambiente, com um padrão no /tmp.
//
// A REENTRÂNCIA É POSSÍVEL, e por isso há um limite. Se o despejo disparar um
// segundo SEGV (pilha corrompida, sinal a caminho do handler), o `_exit`
// imediato é a única saída segura: continuar seria girar dentro do handler.
static volatile sig_atomic_t ja_no_despejo = 0;

void ao_segv(int sig) {
    if (ja_no_despejo != 0) _exit(128 + sig);
    ja_no_despejo = 1;

    const char* caminho = std::getenv("TREE_SEGV_PATH");
    if (caminho == nullptr || *caminho == '\0') caminho = "/tmp/sg-core-segv.txt";

    const int fd = ::open(caminho, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) {
        char cab[128];
        const int n = std::snprintf(cab, sizeof cab,
                                    "=== sinal=%d (%s) pid=%d ===\n", sig,
                                    sig == SIGBUS ? "SIGBUS" : "SIGSEGV",
                                    (int)::getpid());
        if (n > 0) (void)!::write(fd, cab, (size_t)n);
        // ── O DESPEJO DE PILHA É DE GLIBC, E O PENDRAVE É MUSL (§146.46) ─
        //
        // MEDIDO 2026-11-30, no `docker build` do Dockerfile.minimal:
        // `execinfo.h: No such file or directory`. O `#if defined(__linux__)`
        // da linha 51 inclui o header em TODO Linux, e o Alpine (musl) não
        // tem `backtrace`/`backtrace_symbols_fd`. O motor compilava em glibc
        // e não em musl — e o motor do pendrive TEM de ser musl.
        //
        // A glibc define `__GLIBC__`; a musl não. O despejo continua onde
        // funciona, e onde não funciona o handler morre como antes deste
        // bloco existir — sem roubar o sinal de quem o espera.
#if defined(__GLIBC__)
        void* pilha[64];
        const int quadros = ::backtrace(pilha, 64);
        ::backtrace_symbols_fd(pilha, quadros, fd);
#else
        (void)!::write(fd, "(despejo de pilha indisponivel: sem execinfo neste libc)\n", 57);
#endif
        (void)!::write(fd, "=== fim ===\n", 11);
        ::close(fd);
    }
    // O comportamento padrão — morrer — é reexecutado para não roubar o sinal
    // de quem o espera (systemd, o shell, um debugger anexado).
    ::signal(sig, SIG_DFL);
    ::raise(sig);
}
// ---------------------------------------------------------------------------
// JSON minimo: so' o necessario para ler o corpo da requisicao. Um cliente
// externo existiria aqui se ele nao fosse uma dependencia.
// ---------------------------------------------------------------------------
// ── `input` DO FORMATO OPENAI: STRING OU LISTA DE STRINGS ────────────────
//
// O `embed_vetores.py` manda lista (um lote de 32 trechos); um cliente
// interativo manda string. Aceitar os dois evita que o cliente tenha de saber
// qual formato este servidor prefere — e é o que o `llama-server` faz.
static std::vector<std::string> ler_entradas_embeddings(const std::string& corpo) {
    std::vector<std::string> saida;
    const std::size_t pos = corpo.find("\"input\"");
    if (pos == std::string::npos) return saida;
    std::size_t i = corpo.find(':', pos);
    if (i == std::string::npos) return saida;
    ++i;
    while (i < corpo.size() && std::isspace((unsigned char)corpo[i])) ++i;
    if (i >= corpo.size()) return saida;

    auto ler_string = [&corpo](std::size_t& k) -> std::string {
        // `k` aponta para a aspa de abertura.
        std::string out;
        ++k;
        while (k < corpo.size() && corpo[k] != '"') {
            if (corpo[k] == '\\' && k + 1 < corpo.size()) {
                const char c = corpo[k + 1];
                if (c == 'n') out += '\n';
                else if (c == 't') out += '\t';
                else if (c == 'r') out += '\r';
                else out += c;
                k += 2;
                continue;
            }
            out += corpo[k++];
        }
        if (k < corpo.size()) ++k;   // fecha a aspa
        return out;
    };

    if (corpo[i] == '"') {
        saida.push_back(ler_string(i));
        return saida;
    }
    if (corpo[i] != '[') return saida;
    ++i;
    while (i < corpo.size()) {
        while (i < corpo.size() && (std::isspace((unsigned char)corpo[i]) ||
                                    corpo[i] == ',')) ++i;
        if (i >= corpo.size() || corpo[i] == ']') break;
        if (corpo[i] == '"') saida.push_back(ler_string(i));
        else ++i;
    }
    return saida;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out += (char)c;
                }
        }
    }
    return out;
}

long ler_inteiro(const std::string& corpo, const char* chave, long padrao) {
    size_t a = 0, b = 0;
    if (!valor_de(corpo, chave, &a, &b)) return padrao;
    const std::string v = corpo.substr(a, b - a);
    if (v.empty() || !std::isdigit((unsigned char)v[0])) return padrao;
    return std::atol(v.c_str());
}

// ---------------------------------------------------------------------------
// O modelo, carregado uma vez.
// ---------------------------------------------------------------------------
struct Motor {
    std::unique_ptr<winnex_nano::ForwardEngine> forward;
    std::unique_ptr<winnex_nano::Bpe> bpe;
    // ── O SEGUNDO ENGINE: O ENCODER (2026-11-27, §84) ──────────────────
    //
    // O `sg-core` serve o Qwen3-4B (hidden 2560); o encoder precisa do
    // Qwen3-Embedding-0.6B (hidden 1024). São modelos diferentes, e o
    // `forward` de um não produz o vetor do outro.
    //
    // Por que DOIS engines no mesmo processo, e não um segundo serviço:
    //   1. o `embed_vetores.py` já fala `:30001` — um serviço a mais seria
    //      mais uma porta, mais um unit e mais um health para monitorar;
    //   2. os dois modelos somam 10 GB de queda de VRAM, e o 4B já ocupa a
    //      placa — um processo separado brigaria pelo mesmo espaço sem saber;
    //   3. e a razão que decide: o `winnex-embed` (:30002) é um `llama-server`
    //      que existe SÓ para isto. Carregando o encoder aqui, ele sai.
    //
    // `encoder` fica nulo quando nenhum modelo de embedding foi configurado —
    // e aí a rota `/v1/embeddings` responde 503 com o motivo, em vez de
    // mentir servindo o modelo de conversa (foi o que o §84.2 mediu: 2560
    // dims onde o cliente esperava 1024).
    std::unique_ptr<winnex_nano::ForwardEngine> encoder;
    std::unique_ptr<winnex_nano::Bpe> encoder_bpe;
    // (o ASR saiu daqui no §141: dependia de GGUF — ver a rota de áudio)
    std::mutex uso_encoder;       // o KV do encoder também é único
    std::string encoder_motivo;   // por que não há encoder, se não há
    // ── O NOME QUE VAI NA RESPOSTA É O DO ENCODER, NÃO O DO MOTOR (§108.3) ──
    //
    // MEDIDO 2026-11-28: com o encoder carregado no processo de conversa, a
    // rota `/v1/embeddings` respondia `"model": ".../qwen3-4b"` — o nome do
    // modelo de CONVERSA — para vetores que são do Qwen3-Embedding-0.6B. O
    // vetor estava certo (cosseno 0,9999999 contra o llama-server) e o rótulo
    // estava errado, que é a pior combinação: um cliente que grava o nome no
    // índice vetorial grava "qwen3-4b" e depois não sabe por que a busca
    // degradou. É o §84.2 por outro caminho — lá o tamanho denunciava, aqui
    // nada denuncia.
    //
    // Vazio quando não há encoder; a rota só responde com encoder carregado.
    std::string encoder_modelo;
    std::mutex uso;               // um forward por vez: o KV cache e' unico
    int eos = -1;
    // Abaixo disto, o cache de prefixo não compensa: refazer o prefill inteiro
    // custa menos que a lógica de comparação — e, mais importante, um prefixo
    // curto demais não é o prompt de sistema, é a pergunta.
    static constexpr int kPrefixoMinimo = 64;
    int fim_turno = -1;   // <|im_end|> do chat template

    // `ao_token`, quando dado, recebe o TEXTO de cada token conforme ele sai.
    // É o que o SSE precisa para não inventar latência: o prefill continua
    // sendo o custo dominante (~40 s), mas o cliente vê o primeiro token antes
    // de o último existir. Sem o callback, o stream seria um único evento com
    // a resposta inteira — formato certo e ganho nenhum.
    // ── CACHE DE PREFIXO: O PROMPT FIXO PAGO UMA VEZ ──────────────────────
    //
    // MEDIDO 2026-11-20: todo pedido ao sg-core carrega ~1.800 tokens que não
    // mudam — o prompt de sistema do motor e a lista de ferramentas — e
    // `prefill()` reinicia o cache, então eles eram reprocessados em cada
    // pedido. Eram 40 dos 41 s de latência de um pedido de chat.
    //
    // `prefixo_` guarda o começo do último prompt que passou por aqui. Se o
    // prompt novo COMEÇA com ele, só o resto sobe para o device.
    //
    // POR QUE COMPARAR TOKENS, E NÃO TEXTO: o mesmo texto pode tokenizar
    // diferente com outro tokenizador, e a comparação de texto custaria uma
    // passada de encode por pedido. Os ids já estão decodificados aqui.
    //
    // A PARIDADE MEDIDA NA FAIXA QUE ESTE CÓDIGO USA.
    //
    // MEDIDO 2026-11-20: a primeira medição usou corte em 8 de 12 tokens, mas
    // `kPrefixoMinimo` é 64 — eram caminhos de código diferentes, e o número
    // que justificava o atalho não descrevia o que roda em produção.
    //
    // Remedido na faixa real, checkpoint Qwen3-4B, prompt de 200 tokens:
    //
    //     corte= 64 : max|d| = 0.000e+00  cos = 1.00000000  argmax IGUAL
    //     corte=100 : max|d| = 0.000e+00  cos = 1.00000000  argmax IGUAL
    //     corte=150 : max|d| = 0.000e+00  cos = 1.00000000  argmax IGUAL
    //
    // Bit a bit, não "dentro da tolerância" — e agora nos cortes que o atalho
    // de fato executa. O teste está em `tests/test_prefill_continue.cpp`, no
    // `ctest`: uma medição única vira afirmação sem teste na próxima mudança.
    std::vector<int> prefixo_;    // tokens já no cache persistente

    // ── O TETO DE SEGURANCA, E POR QUE ELE EXISTE AGORA ───────────────────
    //
    // MEDIDO 2026-11-23: um pedido com `prompt=2482` gerou `saida=38422`
    // tokens em 35.165 s. Nao parou no `<|im_end|>`: foi empurrado ate o fim
    // do contexto, e o gateway o abandonou nos 600 s. Duas coisas falharam
    // juntas -- o teto de contexto estava dobrado (ver
    // `kv_positions_that_fit`) e nao havia teto de SAIDA.
    //
    // O teto de contexto corrigido ja' e' memoria limitada de verdade, mas
    // ele ainda e' grande: uma resposta degenerada que nao emite `eos` o
    // consome inteiro, e o efeito de fora e' o mesmo -- o visitante esperando.
    // Este teto e' o que transforma "o modelo nao parou" em "a resposta foi
    // cortada", que e' um desfecho que o gateway sabe reportar.
    //
    // O PADRAO E' ALTO DE PROPOSITO. A politica do servidor e' "gerar ate o
    // modelo parar", e a barra mais baixa ja' recusou resposta legitima antes:
    // o `max_tokens` padrao de 256 truncava no primeiro paragrafo. 8192 e' o
    // que o proprio motor pede (`client.cpp`), entao este teto so' morde no
    // caso que o motor nao pediu nada -- que e' exatamente o caso degenerado.
    static int kTetoSaidaPadrao() {
        static const int lido = [] {
            const char* v = std::getenv("WINNEX_MAX_SAIDA_TOKENS");
            const long n = v != nullptr ? std::atol(v) : 0;
            return n > 0 ? (int)n : 8192;
        }();
        return lido;
    }

    // ── O QUE O PREFIXO REAPROVEITOU, PARA FORA (§148.3) ────────────────
    //
    // MEDIDO 2026-11-30: o `sg-core` SABE quantos tokens do prompt vieram do
    // cache de prefixo — é a variável `comum`, logo abaixo — e jogava esse
    // número fora. O `/v1/chat/completions` respondia só
    // `{prompt_tokens, completion_tokens, total_tokens}`, e o agente, que lê
    // `prompt_tokens_details.cached_tokens` (openai_wire.cpp:199), imprimia
    // `0 cache` em todo turno.
    //
    // **O cache funcionava. O número que o provava não saía do motor.** O
    // §142.5 diagnosticou "o agente não usa o cache" olhando o `0 cache`
    // impresso — e o que faltava não era o uso, era o relato.
    //
    // A leitura é do último valor de `comum` do pedido concluído. O
    // `atender` é serial por pedido (o `uso` é um mutex), então não há
    // corrida: um pedido por vez escreve e lê este campo.
    int prefixo_reaproveitado = 0;

    std::string gerar(const std::vector<int>& entrada, int max_novos,
                      const std::function<void(const std::string&)>* ao_token = nullptr,
                      const std::atomic<bool>* cancelar = nullptr) {
        std::lock_guard<std::mutex> trava(uso);

        // ── ENTRADA VAZIA: FALHAR AQUI, NÃO NO KERNEL ────────────────────
        //
        // MEDIDO 2026-11-23, cinco vezes no mesmo dia: `sg-core` em `R` a
        // 100% de um núcleo, porta aceitando e `/v1/models` devolvendo 000 de-
        // pois de 30 s. Nenhuma linha de erro no journal. A assinatura é um
        // laço de computação com o atendimento preso — não uma leitura
        // bloqueada, que daria `S` e zero de CPU.
        //
        // `prefill` já recusa zero ids, mas `prefill_continue` só recusa ids
        // vazios; com `comum >= kPrefixoMinimo` e `resto` vazio ele cai em
        // `prefill` e lança — e a exceção sobe por `atender` até `main` e mata
        // o SERVIDOR. Antes de morrer, o caminho de SSE já emitiu o cabeçalho;
        // o cliente fica com a conexão aberta esperando um corpo que nunca vem,
        // e o `accept` seguinte nunca é alcançado pelo cliente morto.
        //
        // Uma recusa explícita transforma o travamento num 400 legível.
        if (entrada.empty()) {
            throw std::invalid_argument(
                "gerar: prompt vazio — o corpo da requisição chegou sem tokens");
        }

        // Quanto do começo já está no cache? O mínimo entre o que guardamos e
        // o que o prompt novo repete. O último token fica de fora de propósito:
        // ele é o que produz o logits da primeira geração, e reaproveitá-lo
        // exigiria reaproveitar também o logits dele.
        int comum = 0;
        const int limite = (int)std::min(prefixo_.size(), entrada.size()) - 1;
        while (comum < limite && prefixo_[(size_t)comum] == entrada[(size_t)comum]) ++comum;

        // ── O DESTINO DO CACHE É SABIDO AQUI, E NÃO ERA USADO ────────────
        //
        // O teto de geração (`max_novos`, calculado em `atender` como o espaço
        // que resta na janela) é conhecido ANTES do prefill. Passá-lo adiante
        // faz `prefill`/`prefill_continue` reservarem o destino de uma vez, em
        // vez de crescer dobrando — e a dobrada é o que dobra o pico.
        //
        // MEDIDO 2026-11-24: o pico da dobrada de 40.904 posições era 16,85 GiB
        // contra um destino de 11,23 GiB, sobre 7,76 GiB de checkpoint. Foi o
        // que o kernel matou com `anon-rss:20.460.356 kB`.
        const int posicoes_totais =
            max_novos > 0 ? (int)entrada.size() + max_novos : 0;

        std::vector<float> logits;
        if (comum >= kPrefixoMinimo) {
            std::vector<int> resto(entrada.begin() + comum, entrada.end());
            logits = forward->prefill_continue(resto, comum, posicoes_totais);
        } else {
            forward->reset_cache();
            logits = forward->prefill(entrada, posicoes_totais);
            comum = 0;
        }
        // O prefixo que fica guardado é o prompt INTEIRO deste pedido: o
        // próximo pode estender este mesmo começo.
        prefixo_ = entrada;
        // E o que este pedido reaproveitou vai para o `usage` (§148.3).
        prefixo_reaproveitado = comum;

        // SEM `reserve(max_novos)`: com o teto agora sendo o contexto inteiro
        // (milhares de posições), reservar tudo de uma vez pediria dezenas de
        // MB para uma resposta que tipicamente usa dezenas de tokens. O vetor
        // cresce sozinho e para no `<|im_end|>`, que é o fim real.
        std::vector<int> saida;
        const int teto = std::min(max_novos, kTetoSaidaPadrao());
        for (int i = 0; i < teto; ++i) {
            // A DESCONEXAO DO CLIENTE PARA A GERACAO.
            //
            // O `send` do SSE descobre que o navegador foi embora e levanta o
            // sinal. Sem esta leitura, o laço continuava ate' `kTetoSaidaPadrao`
            // empurrando tokens para um socket morto -- o mesmo defeito que
            // `ler_requisicao` ja' documenta para `recv`, agora na saida.
            if (cancelar != nullptr && cancelar->load()) {
                std::fprintf(stderr, "[sg-core] geracao cancelada pelo cliente em %d tokens\n", i);
                break;
            }
            const int prox = forward->argmax(logits);
            if (prox == eos || prox == fim_turno) break;
            saida.push_back(prox);
            if (ao_token != nullptr) {
                const std::string peca = bpe->decode({prox});
                if (!peca.empty()) (*ao_token)(peca);
            }
            logits = forward->step(prox);
        }
        return bpe->decode(saida);
    }
};

// ---------------------------------------------------------------------------
// HTTP: o minimo para responder um POST com keep-alive.
// ---------------------------------------------------------------------------
std::string ler_requisicao(int fd, std::string* caminho, size_t* content_length) {
    std::string bruto;
    char buf[4096];
    // ── O CABECALHO TAMBEM PRECISA DE PRAZO TOTAL ────────────────────────
    //
    // MEDIDO 2026-11-23: conexoes em CLOSE-WAIT com `recv-q` de 81.482 bytes
    // depois de o cliente ter sido morto com SIGKILL. O `SO_RCVTIMEO` de 30 s
    // reinicia a cada `recv` que devolve algo — um cliente que manda 1 byte a
    // cada 29 s (ou um pacote em buffer, que o kernel entrega em pedacos)
    // mantem esta leitura viva indefinidamente. E o atendimento e' um por vez:
    // uma conexao assim prende o produto inteiro.
    //
    // 30 s para o cabecalho e' folgado: a maior linha de requisicao real tem
    // <1 KB.
    const auto prazo_cabecalho =
        std::chrono::steady_clock::now() + std::chrono::seconds(30);
    // O PRIMEIRO `recv` TEM `SO_RCVTIMEO` DE 30 s, E O PRAZO TEM DE SER
    // MENOR QUE ELE — SENÃO O RELÓGIO NUNCA É CONSULTADO.
    //
    // MEDIDO 2026-11-24: `sg-core` em `R` a 100% de um núcleo com uma conexão
    // em CLOSE-WAIT de 90 bytes e ZERO linhas no journal. A causa: o `recv` é
    // BLOQUEANTE com `SO_RCVTIMEO` de 30 s, então cada `recv` demora até 30 s
    // para devolver EAGAIN — e o prazo de 30 s do laço vence no MESMO
    // instante. Na prática o relógio nunca era olhado antes da chamada
    // bloquear de novo, e a conexão morta com 90 bytes em buffer fazia o
    // `recv` devolver dados instantaneamente... até o buffer acabar, quando
    // ficava 30 s e voltava. O resultado parecia 100% de CPU.
    //
    // A correção: USAR `poll` ANTES DO `recv`, com o tempo que falta do
    // prazo. `poll` devolve na hora, respeita o prazo, e o `recv` só roda
    // quando há byte para ler — sem bloqueio e sem esperar 30 s por um
    // cliente que já foi embora.
    while (bruto.find("\r\n\r\n") == std::string::npos) {
        const auto agora = std::chrono::steady_clock::now();
        if (agora > prazo_cabecalho) {
            std::fprintf(stderr,
                         "[sg-core] cabecalho incompleto descartado (%zu bytes em 30 s)\n",
                         bruto.size());
            std::fflush(stderr);
            return {};
        }
        const auto falta_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            prazo_cabecalho - agora).count();
        pollfd espera{fd, POLLIN, 0};
        const int pronto = ::poll(&espera, 1, (int)std::max<long long>(1, falta_ms));
        if (pronto <= 0) continue;   // prazo esgotado ou interrupção: o topo do laço decide
        if ((espera.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) return {};
        const ssize_t n = ::recv(fd, buf, sizeof buf, 0);
        if (n < 0) {
            // ── EAGAIN SO' COM O PRAZO VENCIDO EXPLICITO ─────────────────
            //
            // MEDIDO 2026-11-24, a causa final de `sg-core` em `R` a 100% de
            // um nucleo: uma conexao em `CLOSE-WAIT` de 90 bytes NAO tem fd
            // no processo; o `accept` a devolveu e o `recv` a le. O cliente
            // sumiu, o kernel entrega os 90 bytes e depois EAGAIN. Com
            // `continue`, o laco volta ao topo, olha o relogio, e recomeca o
            // `poll` — que devolve `POLLIN` na hora, porque os 90 bytes AINDA
            // ESTAO no buffer (o `recv` anterior consumiu zero). Gira para
            // sempre sem uma linha de log.
            //
            // A regra que fecha: EAGAIN com o prazo do cabecalho AINDA NA
            // FRENTE e' progresso lento — espera-se mais. EAGAIN depois do
            // prazo e' cliente que nao vai mandar o resto — descarta. O
            // relogio, e nao o errno, decide.
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
                if (std::chrono::steady_clock::now() >= prazo_cabecalho) {
                    std::fprintf(stderr,
                                 "[sg-core] cabecalho incompleto descartado (%zu bytes)\n",
                                 bruto.size());
                    std::fflush(stderr);
                    return {};
                }
                continue;
            }
            return {};
        }
        if (n == 0) return {};                    // EOF: o cliente fechou
        bruto.append(buf, (size_t)n);
        if (bruto.size() > 1u << 20) return {};   // 1 MB de cabecalho: recusa
    }
    // ── CABECALHO AUSENTE: O `npos + 4` vira 3 E O RESTO LÊ LIXO ────────
    //
    // MEDIDO 2026-11-24, a causa das travadas que eu nao conseguia achar:
    //
    //   `recv` devolve EAGAIN -> `continue`, o prazo de 30 s vence,
    //   `return {}`. O `atender` recebe caminho vazio mas `content_length`
    //   fica com o valor ANTERIOR (o ponteiro e' do chamador) — e o laco do
    //   corpo entra com um `content_length` que nao veio deste pedido.
    //
    // Aqui o `find` do cabecalho ja' falhou em chegar ao fim do laco so' por
    // timeout, e `npos + 4` e' um wrap que produz o indice 3. Tudo o que vem
    // depois le o buffer de outro pedido. A guarda e' explicita: sem
    // `\r\n\r\n` nao ha' pedido, e nada abaixo deve rodar.
    if (bruto.find("\r\n\r\n") == std::string::npos) {
        *content_length = 0;
        caminho->clear();
        return {};
    }
    const size_t fim_cabecalho = bruto.find("\r\n\r\n") + 4;
    // A linha de requisicao: "POST /caminho HTTP/1.1"
    const size_t e1 = bruto.find(' ');
    const size_t e2 = bruto.find(' ', e1 + 1);
    if (e1 != std::string::npos && e2 != std::string::npos) {
        *caminho = bruto.substr(e1 + 1, e2 - e1 - 1);
    }
    // Content-Length, em minusculas
    std::string cab = bruto.substr(0, fim_cabecalho);
    for (auto& c : cab) c = (char)std::tolower((unsigned char)c);
    const size_t cl = cab.find("content-length:");
    *content_length = 0;
    if (cl != std::string::npos) {
        *content_length = (size_t)std::atol(cab.c_str() + cl + 15);
    }
    std::string corpo = bruto.substr(fim_cabecalho);
    // O `recv` DE CABECALHO NAO TEM PRAZO.
    //
    // MEDIDO 2026-11-19: `/v1/messages` recebia `http=000` em 20 s e deixava a
    // conexao em CLOSE-WAIT com bytes nao lidos; `/v1/models` respondia em
    // 0,0001 s. A diferenca entre os dois e' o CORPO: o `curl -d` manda
    // cabecalho e corpo em pacotes separados, e o cabecalho chega antes do
    // corpo. Se o primeiro `recv` devolve so' o cabecalho, o laco do corpo
    // espera o resto -- e no CPU/stream a geracao leva 25 s, entao o cliente
    // desiste antes de a resposta sair.
    //
    // O prazo ficou no `accept` (30 s), nao aqui: sem ele, uma conexao que nao
    // envia o fim do cabecalho prende o servidor inteiro, porque o atendimento
    // e' um por vez.
    if (const char* dbg = std::getenv("SG_DEBUG"); dbg != nullptr) {
        std::fprintf(stderr, "[sg-core] req %s: %zu bytes, cl=%zu, corpo=%zu\n",
                     caminho->c_str(), bruto.size(), *content_length, corpo.size());
        std::fflush(stderr);
    }
    // ── O PRAZO DA LEITURA DO CORPO E' TOTAL, NAO POR PACOTE ─────────────
    //
    // `SO_RCVTIMEO` reinicia a cada pacote: um cliente que manda 1 byte a cada
    // 29 s mantem esta leitura viva para sempre. E, como o atendimento e' um
    // por vez, isso prende o servidor INTEIRO.
    //
    // MEDIDO 2026-11-23: uma conexao anunciou `Content-Length` de 2,5 MB e
    // enviou 0. O processo ficou em `Rsl` queimando um nucleo, nenhum pedido
    // concluido, porta aberta, e `systemctl restart` preso em `deactivating`
    // por mais de 2 min -- a conexao morta continuava no `recv`.
    //
    // 30 s para o corpo e' ~10x o maior prompt real (4.981 tokens, ~20 KB) e
    // pequeno o bastante para que um cliente travado custe meio minuto de
    // fila, nao a madrugada. Estourou: a conexao e' descartada e o laco volta
    // ao `accept`.
    const auto prazo_corpo = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (corpo.size() < *content_length) {
        const auto agora = std::chrono::steady_clock::now();
        if (agora > prazo_corpo) {
            std::fprintf(stderr,
                         "[sg-core] corpo incompleto descartado: %zu de %zu bytes em 30 s\n",
                         corpo.size(), *content_length);
            std::fflush(stderr);
            corpo.clear();
            return corpo;
        }
        // ── `poll` ANTES DO `recv`, PELO MESMO MOTIVO DO CABECALHO ──────
        //
        // MEDIDO 2026-11-24: com `recv` bloqueante e `SO_RCVTIMEO` de 30 s,
        // o relogio do laco so' era consultado a cada 30 s — e um cliente
        // que manda um pedaco do corpo e morre deixa o `recv` acordando em
        // EAGAIN no limite do prazo. `poll` devolve na hora, respeita o
        // prazo e so' chama `recv` quando ha' byte.
        const auto falta_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            prazo_corpo - agora).count();
        pollfd espera{fd, POLLIN, 0};
        const int pronto = ::poll(&espera, 1, (int)std::max<long long>(1, falta_ms));
        if (pronto <= 0) continue;   // prazo: o topo do laco decide
        if ((espera.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) break;
        const ssize_t n = ::recv(fd, buf, sizeof buf, 0);
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
            break;
        }
        if (n == 0) break;                        // EOF: veio menos que o anunciado
        corpo.append(buf, (size_t)n);
    }
    return corpo;
}

void responder(int fd, int status, const std::string& corpo) {
    const char* motivo = status == 200 ? "OK"
                       : status == 404 ? "Not Found"
                       : status == 413 ? "Payload Too Large"
                       : status == 503 ? "Service Unavailable"
                       : "Bad Request";
    char cab[512];
    const int n = std::snprintf(cab, sizeof cab,
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        status, motivo, corpo.size());
    (void)::send(fd, cab, (size_t)n, 0);
    (void)::send(fd, corpo.data(), corpo.size(), 0);
}


void atender(int fd, Motor* motor, const std::string& nome_modelo) {
    std::string caminho;
    size_t len = 0;
    const std::string corpo = ler_requisicao(fd, &caminho, &len);

    // ── SEM CAMINHO NAO HA' PEDIDO: FECHA E VOLTA AO `accept` ───────────
    //
    // MEDIDO 2026-11-24, e esta era a travada que eu vinha perseguindo ha'
    // horas sem conseguir nomear: conexoes em `CLOSE-WAIT` com exatamente 90
    // bytes nao lidos, `sg-core` em `R` a 100% de um nucleo, `/v1/models`
    // devolvendo 000, e o journal SEM uma linha de erro.
    //
    // A cadeia: o cliente anuncia uma requisicao, manda 90 bytes e morre
    // antes do `\r\n\r\n`. `ler_requisicao` estoura o prazo de 30 s do
    // cabecalho e devolve string vazia — mas `caminho` tambem fica vazio, e
    // o `atender` NAO CHECAVA isso. Caia no caminho de `/v1/messages` com
    // corpo vazio, `caminho` vazio, e o resto da funcao tentava interpretar
    // um pedido que nunca existiu.
    //
    // A regra e' a do protocolo: sem `POST /caminho` nao ha' requisicao, e a
    // resposta e' fechar — o laco volta ao `accept` e o servidor se
    // recupera sozinho, sem `SIGKILL` e sem restart manual.
    if (caminho.empty()) {
        std::fprintf(stderr, "[sg-core] requisicao sem caminho descartada (%zu bytes)\n",
                     len);
        std::fflush(stderr);
        return;
    }

    // ── O TETO DE ENTRADA EM BYTES, ANTES DE TOKENIZAR ───────────────────
    //
    // MEDIDO 2026-11-24: o ponto de falha remoto deste servidor não era o
    // modelo, era o TOKENIZADOR. `Bpe::encode` era O(n²) — medido, expoente
    // 2,00 — e roda em `serve.cpp` ANTES de qualquer checagem de contexto.
    // Um pedido de 158 KB deixou o processo a 100% de um núcleo com `syscr`
    // congelado (zero syscalls: nada para o prazo do socket interromper), e
    // `SIGTERM` não o parava: o giro é userspace. `/v1/models` morreu em 15 s
    // e o estado durou até o `SIGKILL`.
    //
    // O laço foi corrigido para O(n log n) (bpe.cpp), e ESTE teto fica como
    // a segunda linha de defesa — a que não depende de o tokenizador estar
    // certo. É o mesmo padrão que `ler_requisicao` já usa para o cabeçalho
    // (`> 1 MB: recusa`) e que o corpo não tinha.
    //
    // O padrão cobre o maior prompt real com folga: o do motor é ~1.900
    // tokens (~8 KB) e um anexo é orçado em 12.000 chars (~48 KB em UTF-8).
    // 512 KB é quatro vezes o pior caso do produto, e um centésimo do que
    // derrubou o servidor.
    static const size_t kMaxEntradaBytes = [] {
        const char* v = std::getenv("WINNEX_PROMPT_MAX_BYTES");
        const long n = v != nullptr ? std::atol(v) : 0;
        return n > 0 ? (size_t)n : (size_t)(512u << 10);
    }();
    if (corpo.size() > kMaxEntradaBytes) {
        responder(fd, 413,
            "{\"error\":{\"message\":\"corpo de " + std::to_string(corpo.size()) +
                " bytes excede o teto de entrada (" +
                std::to_string(kMaxEntradaBytes) +
                "); anexe um documento menor ou divida-o\"}}");
        std::fprintf(stderr, "[sg-core] corpo recusado: %zu > %zu bytes\n",
                     corpo.size(), kMaxEntradaBytes);
        std::fflush(stderr);
        return;
    }

    // ── `/v1/embeddings`: O ENCODER SAI DO LLAMA-SERVER ──────────────────
    //
    // MEDIDO 2026-11-27: o `forward_hidden` do motor produz o MESMO vetor que
    // o `llama-server --pooling last`, com cosseno 0,9999997547 e diferença
    // máxima de 1,317e-04 por componente. A equivalência foi provada antes
    // desta rota existir — ela só expõe o que já estava calculado.
    //
    // O FORMATO É O DO OPENAI, byte a byte o que o `embed_vetores.py` espera:
    // `{"input": [...], "model": "..."}` entra, e
    // `{"data": [{"embedding": [...], "index": i}], "usage": {...}}` sai.
    // Assim o encoder da árvore substitui o llama-server SEM que o cliente
    // mude uma linha — e um cliente que muda junto com o servidor é onde nasce
    // a segunda implementação que o §7 desta árvore já registrou.
    if (caminho == "/v1/embeddings" || caminho == "/embeddings") {
        const auto entradas = ler_entradas_embeddings(corpo);
        if (entradas.empty()) {
            responder(fd, 400,
                      "{\"error\":{\"message\":\"campo `input` ausente ou "
                      "vazio; aceito string ou lista de strings\"}}");
            return;
        }
        // ── SEM ENCODER, 503 COM MOTIVO — NUNCA O MODELO DE CONVERSA ──
        //
        // MEDIDO no §84.2: a primeira versão desta rota usava
        // `motor->forward`, que é o Qwen3-4B, e devolvia 2560 dims onde o
        // cliente esperava 1024. O status era 200 e o `data[].embedding`
        // existia — um cliente que não confere o tamanho gravaria o índice
        // com vetores de outro espaço e a busca devolveria resultados sem
        // erro e sem sentido.
        if (!motor->encoder || !motor->encoder_bpe) {
            responder(fd, 503,
                      "{\"error\":{\"message\":\"este servidor nao tem "
                      "modelo de embedding: " +
                          json_escape(motor->encoder_motivo) +
                          "\",\"type\":\"encoder_ausente\"}}");
            return;
        }
        std::string dados;
        long long total_tokens = 0;
        {
            // A trava é a do ENCODER, não a do motor de conversa: os dois
            // modelos são independentes, e serializar um contra o outro
            // faria um turno de conversa bloquear um lote de vetorização
            // sem nenhuma razão.
            std::lock_guard<std::mutex> trava(motor->uso_encoder);
            for (std::size_t i = 0; i < entradas.size(); ++i) {
                const auto ids = motor->encoder_bpe->encode(entradas[i]);
                total_tokens += (long long)ids.size();
                const auto vetor = motor->encoder->forward_hidden(ids);
                if (!dados.empty()) dados += ",";
                dados += "{\"object\":\"embedding\",\"index\":" +
                         std::to_string(i) + ",\"embedding\":[";
                for (std::size_t k = 0; k < vetor.size(); ++k) {
                    if (k != 0) dados += ",";
                    char num[32];
                    // 8 casas: o vetor é L2-normalizado, e mais dígitos que
                    // isto não sobrevivem ao `float` que o modelo produz.
                    std::snprintf(num, sizeof(num), "%.8g", vetor[k]);
                    dados += num;
                }
                dados += "]}";
            }
        }
        responder(fd, 200,
                  "{\"object\":\"list\",\"model\":\"" +
                      json_escape(motor->encoder_modelo) +
                      "\",\"data\":[" + dados + "],\"usage\":{\"prompt_tokens\":" +
                      std::to_string(total_tokens) + ",\"total_tokens\":" +
                      std::to_string(total_tokens) + "}}");
        return;
    }

    // `/v1/models`: o motor pergunta quais existem antes de gerar.
    if (caminho == "/v1/models" || caminho == "/models") {
        const std::string j =
            "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(nome_modelo) +
            "\",\"object\":\"model\",\"owned_by\":\"sg-core\"}]}";
        responder(fd, 200, j);
        return;
    }
    // ── A ROTA DE ÁUDIO DA PEÇA 3 (§140) ────────────────────────────────
    //
    // O encoder de áudio compilava e NINGUÉM O CHAMAVA. Esta rota é a fiação:
    // WAV -> mel -> AudioEncoder -> prompt do ASR -> ForwardEngine -> texto.
    //
    // O CONTRATO É O DO OPENAI, o mesmo que o llama-server do :30003 expõe:
    // `multipart/form-data` com um campo `file`. Um cliente que já fala com o
    // :30003 troca de porta sem mudar uma linha — e é o que permite a
    // comparação direta §116.30 nunca conseguiu fazer.
    //
    // SE O SG_CORE_ASR_* NÃO ESTIVER CONFIGURADO, a rota responde 503 com o
    // motivo. Um servidor que finge transcrever devolveria texto vazio, e
    // "não entendeu" e "não está no ar" passariam a ser a mesma tela.
    if (caminho == "/v1/audio/transcriptions") {
        // ── A ROTA EXISTE E RECUSA COM MOTIVO (§141) ────────────────────
        //
        // MEDIDO 2026-11-29: a rota chegou a ser fiada ao `asr.cpp`, que lia o
        // mmproj por GGUF. Foi REVERTIDA junto com o resto do caminho GGUF —
        // fiar o áudio hoje faria a produção depender do formato que a árvore
        // existe para eliminar (§121).
        //
        // A ROTA FICA, respondendo 501. Duas razões:
        //   1. um cliente que pergunta "tem áudio?" recebe a resposta certa
        //      (não existe ainda), em vez de 404 — que significa "rota errada";
        //   2. a mensagem diz o que falta, que é a condição para a peça 3
        //      voltar: o mmproj em safetensors ou `.wnxf`.
        responder(fd, 501,
                  "{\"error\":{\"message\":\"ASR nativo nao ligado: a peca 3 "
                  "exige o encoder de audio em safetensors ou .wnxf; o formato "
                  "GGUF nao entra no caminho de producao\"}}");
        return;
    }

    if (caminho == "/health") {
        // ── A CAPACIDADE DE CONTEXTO VAI AQUI, E É O QUE FALTAVA ─────────
        //
        // MEDIDO 2026-11-25: o `bench_conhecimento_v2.py` (28.638 bytes) foi
        // truncado em 12.000 e o modelo respondeu sobre 44% do arquivo. O
        // SG-CORE COMPORTA 17.036 tokens nesta placa — o número que ele mesmo
        // devolve quando recusa —, e o arquivo inteiro custa ~9.200. O
        // truncamento estava três vezes abaixo do necessário.
        //
        // A causa de o limite não ser usado: ninguém sabia o número. Ele era
        // calculado aqui (`kTetoDeContextoPorMemoria`, a partir de
        // `kv_positions_que_cabem`) e só saía como TEXTO DE ERRO, depois de
        // o pedido já ter falhado. Quem monta o prompt — o motor — precisa
        // dele ANTES, e não tinha por onde perguntar.
        //
        // A conta é a MESMA da recusa, e não uma segunda: `limite_de_contexto()`
        // é a função que as duas usam. Um número derivado em dois lugares
        // diverge no dia em que a placa mudar — a §32 desta árvore.
        const int cabe_no_device = motor->forward->kv_positions_que_cabem();
        const int cabe_no_host = motor->forward->kv_positions_que_cabem_no_host();
        int teto = cabe_no_device > 0 ? cabe_no_device : 3072;
        if (cabe_no_host > 0 && cabe_no_host < teto) teto = cabe_no_host;
        const int limite = std::min(motor->forward->max_context(), teto);
        responder(fd, 200,
                  "{\"status\":\"ok\",\"contexto_tokens\":" +
                      std::to_string(limite) +
                      ",\"contexto_declarado\":" +
                      std::to_string(motor->forward->max_context()) + "}");
        return;
    }
    // DUAS ROTAS, PORQUE O MOTOR USA A OUTRA.
    //
    // MEDIDO 2026-11-19: o gateway chamava `/v1/chat/completions` e recebia
    // HTTP 404 -- "rota nao encontrada". O motor fala `protocol=anthropic`
    // por padrao (`client.hpp:131`) e o gateway nao passa `--protocol`, entao
    // o pedido ia para `/v1/messages`. Um servidor que so' fala OpenAI nao
    // serve a um motor que nasce Anthropic; o alias existia justamente para
    // cobrir essa diferenca.
    //
    // A diferenca entre os dois corpos: Anthropic manda `system` no TOPO
    // (string ou array de blocos) e nao como mensagem; OpenAI o manda como a
    // primeira mensagem. As duas rotas convergem para o mesmo prompt.
    const bool anthropic = (caminho == "/v1/messages" || caminho == "/v1/messages/count_tokens");
    if (!anthropic && caminho != "/v1/chat/completions" && caminho != "/chat/completions") {
        responder(fd, 404, "{\"error\":{\"message\":\"rota nao encontrada\"}}");
        return;
    }

    const auto inicio = std::chrono::steady_clock::now();
    auto mensagens = ler_mensagens(corpo);
    if (anthropic) {
        // O `system` do topo vira a primeira mensagem, na ordem correta.
        size_t si = 0, sf = 0;
        if (valor_de(corpo, "system", &si, &sf)) {
            Mensagem sistema;
            sistema.role = "system";
            // O `system` tem a MESMA forma que o `content` — string ou array
            // de blocos — e por isso passa pela mesma função. É aqui que o
            // `cache_control` do primeiro bloco deixava de ser chave e virava
            // a primeira palavra do prompt.
            sistema.content = texto_do_campo(corpo.substr(si, sf - si));
            if (!sistema.content.empty()) {
                mensagens.insert(mensagens.begin(), std::move(sistema));
            }
        }
    }
    if (mensagens.empty()) {
        responder(fd, 400, "{\"error\":{\"message\":\"messages ausente\"}}");
        return;
    }
    // O CHAT TEMPLATE DO QWEN3, montado aqui porque o modelo nao adivinha.
    //
    // MEDIDO 2026-11-19: mandar o texto cru ("responda apenas: ok") produzia
    // `ok respondentdo apenas: ok ok ...` -- o modelo continuava o texto em vez
    // de responder, porque nao havia marcador de turno. O Qwen3 usa:
    //
    //   <|im_start|>user\n{pergunta}<|im_end|>\n<|im_start|>assistant\n
    //
    // e para na primeira ocorrencia de <|im_end|>. Sem isto, uma saida
    // degenerada e' o resultado esperado, nao um defeito do motor.
    std::string prompt;
    bool tem_system = false;
    size_t chars_system = 0;
    for (const auto& m : mensagens) {
        if (m.content.empty()) continue;
        if (m.role == "system") { tem_system = true; chars_system += m.content.size(); }
        prompt += "<|im_start|>" + (m.role.empty() ? "user" : m.role) + "\n";
        prompt += m.content + "<|im_end|>\n";
    }
    (void)tem_system;
    prompt += "<|im_start|>assistant\n";

    // ── DE ONDE VEM O PROMPT DE ~1.800 TOKENS, MEDIDO EM CADA PARTE ──────
    //
    // MEDIDO 2026-11-20: o pedido "ola" pelo gateway chega aqui com
    // `prompt=1832 tok`, enquanto o mesmo pedido direto à API tem 11 tok. A
    // diferença decide se o custo é do Python, do motor ou do sg-core — e a
    // conclusão anterior ("o Python carrega responsabilidade que já está no
    // C++") só pode ser aceita ou recusada com a conta feita.
    //
    // O que se mediu do lado do motor: harness (`main.cpp`) ~209 tok,
    // foundation do corpus ~152 tok e o bloco de ambiente ~80. Sobram ~1.390
    // tok sem explicação no TEXTO. O suspeito é o `tools[]`: o motor manda as
    // especificações no corpo, e este servidor NÃO as usa — `ler_mensagens`
    // lê `messages` e o `system`, nada mais.
    //
    // Se o `tools[]` chegasse a este prompt, o modelo estaria pagando por
    // ~1.400 tokens que ele não pode usar (este server não faz function
    // calling, ver a nota no topo do arquivo). A linha abaixo separa as duas
    // hipóteses de uma vez: `sys=` é o system, `tools=` é o tamanho do array
    // que veio no corpo e NÃO entrou no texto.
    size_t chars_tools = 0;
    {
        size_t a = 0, b = 0;
        if (valor_de(corpo, "tools", &a, &b)) chars_tools = b - a;
    }
    if (std::getenv("SG_DEBUG_PROMPT") != nullptr) {
        std::fprintf(stderr,
                     "[sg-core] prompt: total=%zu chars | system=%zu chars (~%zu tok) "
                     "| tools[]=%zu chars (NAO entra no prompt) | msgs=%zu\n",
                     prompt.size(), chars_system, chars_system / 4, chars_tools,
                     mensagens.size());
        // SG_DEBUG_PROMPT=2 grava o SYSTEM inteiro num arquivo, para decompor
        // de qual peça do motor ele vem. Contar chars totais diz que existe um
        // problema; ver o texto diz QUAL peça o produz.
        if (const char* dump = std::getenv("SG_DEBUG_PROMPT_DUMP")) {
            std::FILE* f = std::fopen(dump, "wb");
            if (f != nullptr) {
                for (const auto& m : mensagens) {
                    if (m.role != "system") continue;
                    std::fwrite(m.content.data(), 1, m.content.size(), f);
                    std::fputc('\n', f);
                }
                std::fclose(f);
                std::fprintf(stderr, "[sg-core] system gravado em %s\n", dump);
            }
        }
        std::fflush(stderr);
    }

    // ── `max_tokens` NÃO É MAIS UM TETO DE RESPOSTA ──────────────────────
    //
    // MEDIDO 2026-11-21: o motor envia `max_tokens: 8192` e o sg-core parava a
    // geração nesse número — a resposta do visitante era TRUNCADA no meio da
    // frase sempre que precisasse de mais. E o pior caso era silencioso: um
    // cliente que não mandasse o campo recebia o padrão **256**, que é um
    // parágrafo.
    //
    // O teto correto não é um número escolhido: é O CONTEXTO QUE SOBRA. O
    // modelo para sozinho ao emitir `<|im_end|>` (`eos`/`fim_turno`), e o
    // único limite físico é a janela — `limite_contexto` posições, do KV que
    // a placa comporta. Gerar até lá é a resposta inteira; parar antes é uma
    // escolha que ninguém pediu.
    //
    // O campo continua aceito e continua significando "no máximo N": quem pede
    // um limite explícito o tem. O que deixa de existir é o padrão arbitrário
    // e o teto que o motor impunha sem saber o tamanho da resposta.
    const bool pediu_limite = [] (const std::string& c) {
        std::size_t a = 0, b = 0;
        return winnex_nano::protocol::valor_de(c, "max_tokens", &a, &b);
    }(corpo);
    const int limite_pedido = pediu_limite ? (int)ler_inteiro(corpo, "max_tokens", 0) : 0;

    const auto ids = motor->bpe->encode_special(prompt);
    if (ids.empty()) {
        responder(fd, 400, "{\"error\":{\"message\":\"prompt vazio apos tokenizar\"}}");
        return;
    }
    // O LIMITE QUE O PEDIDO PODE PAGAR NÃO É `max_position_embeddings`.
    //
    // MEDIDO 2026-11-21: `max_context()` devolve 262.144 — o que o modelo
    // DECLARA suportar. A placa não comporta isso: com os pesos residentes
    // (14,4 GB de 15,93 GB) sobram ~1,5 GB, e cada posição de KV custa 288 KB.
    //
    // O efeito de usar o número do modelo como teto: um anexo grande passava
    // por esta checagem, entrava no `prefill`, e morria no meio com
    // `CL_MEM_OBJECT_ALLOCATION_FAILURE (-4)` — depois de 30 s de trabalho e
    // com um erro que não diz ao cliente o que fazer.
    //
    // O TETO É 3072, E O NÚMERO VEIO DE MEDIÇÃO, NÃO DE CONTA.
    //
    // A primeira versão deste teto foi 2048 (medido: cabem ~8.000 posições de
    // KV "com folga"). Estava conservador demais para um produto de anexo: o
    // prompt de sistema do motor é ~1.900 tokens, então 2048 não deixa espaço
    // para NENHUM documento — até um `.md` de 51 bytes dava 2277 tokens e era
    // recusado. Um limite que recusa o caso normal não é proteção, é defeito.
    //
    //   3072 × 288 KB = 0,84 GB de KV
    //   + 14,4 GB de pesos medidos = 15,25 GB
    //   + as ativações do prefill = abaixo dos 15,93 GB da placa
    //
    // Continua sendo recusa ANTES do trabalho: 400 imediato com o número e a
    // saída, em vez de um `-4` no meio do prefill.
    // ── ESTE TETO DEIXOU DE SER CONSTANTE (2026-11-21) ────────────────
    //
    // Ele já foi 2048 e depois 3072, cada um certo para UMA medição de VRAM:
    //
    //   pesos em f32 (13,54 GB), 0,5 GB livres  -> 3072 já era o limite
    //   pesos em bf16 (6,77 GB), 7,2 GB livres  -> 3072 recusa documentos
    //                                              que a placa agora comporta
    //
    // A correção que tornou bf16 automático (forward_gpu.cpp) dobrou a memória
    // livre, e o teto fixo virou o novo gargalo: um `.txt` de 8.324 tokens foi
    // recusado com 7,4 GB de VRAM parados. Um número escolhido por medição
    // envelhece na primeira vez que a memória muda.
    //
    // Então o teto é PERGUNTADO ao device — `kv_positions_that_fit()`, a mesma
    // conta que a reserva do KV usa, para as duas não divergirem. O piso de
    // 3072 fica para quando o device não responde: é o valor medido como
    // seguro na pior condição (pesos em f32, placa cheia).
    const int piso_medido = 3072;
    const int cabe_no_device = motor->forward->kv_positions_que_cabem();
    // ── O TETO É O MENOR DOS DOIS, NÃO O DA PLACA ─────────────────────────
    //
    // MEDIDO 2026-11-24, o OOM que matou o serviço duas vezes. O número abaixo
    // era o teto do DEVICE (~19.946 posições nesta instalação) e o espelho do
    // K/V no HOST era alocado para a mesma contagem, em f32 (288 KB por
    // posição). Com `WINNEX_KV_RESIDENT=0` — o padrão da unit — a atenção roda
    // contra esse espelho, então a placa nunca foi a única fronteira:
    //
    //   teto do device  ~19.946 pos  ->  5,48 GiB de espelho no host
    //   caso que matou   40.904 pos  -> 11,23 GiB de destino, 16,85 GiB de pico
    //   processo antes do KV          ->  7,76 GiB (checkpoint copiado)
    //   kernel                       ->  Killed, anon-rss 20.460.356 kB
    //
    // O menor dos dois é o que decide se a pergunta cabe. Um deles sem conta
    // é um limite que não limita — e o do host não tinha conta nenhuma.
    const int cabe_no_host = motor->forward->kv_positions_que_cabem_no_host();
    int teto_de_memoria = cabe_no_device > 0 ? cabe_no_device : piso_medido;
    if (cabe_no_host > 0 && cabe_no_host < teto_de_memoria) {
        teto_de_memoria = cabe_no_host;
    }
    const int kTetoDeContextoPorMemoria = teto_de_memoria;
    const int limite_contexto =
        std::min(motor->forward->max_context(), kTetoDeContextoPorMemoria);
    if ((int)ids.size() >= limite_contexto) {
        responder(fd, 400,
            "{\"error\":{\"message\":\"prompt de " + std::to_string(ids.size()) +
                " tokens excede o que a placa comporta (" +
                std::to_string(limite_contexto) +
                "); anexe um documento menor ou divida-o\"}}");
        return;
    }
    // A RESPOSTA VAI ATÉ ONDE O CONTEXTO PERMITE, não até um número fixo.
    //
    // `limite_contexto - prompt` é o espaço que resta na janela; gerar até lá
    // é a resposta inteira. Um `max_tokens` explícito do cliente ainda corta
    // mais cedo — porque aí o limite foi pedido, não imposto.
    const int espaco_no_contexto = limite_contexto - (int)ids.size();
    const int pedido = limite_pedido > 0
                           ? std::min(limite_pedido, espaco_no_contexto)
                           : espaco_no_contexto;

    // ── O CAMINHO SSE, QUE O MOTOR PEDE E NÃO RECEBIA ────────────────────
    //
    // MEDIDO 2026-11-20: sem SSE, o `StreamAssembler` do motor não acha
    // `data:` nenhum, desiste e repete a requisição no modo buffered. O pedido
    // "ola" virou DUAS chamadas com prompt de 1939 tokens: 48,7 s + 48,9 s =
    // 97,6 s. O prefill era pago duas vezes por causa do formato da resposta.
    //
    // Aqui o texto é emitido conforme os tokens saem (`ao_token`), então o
    // cliente vê o primeiro token antes de o último existir. O prefill
    // continua sendo o custo dominante; o que muda é que ele deixa de ser
    // cobrado duas vezes.
    const bool quer_stream = [] (const std::string& c) {
        // `"stream": true` — procura a chave e o literal, sem parser completo.
        size_t a = 0, b = 0;
        if (!valor_de(c, "stream", &a, &b)) return false;
        const std::string v = c.substr(a, b - a);
        return v.find("true") != std::string::npos;
    }(corpo);

    if (quer_stream) {
        // O cabeçalho sai ANTES da geração: o cliente precisa saber que a
        // resposta é um fluxo, e não esperar o Content-Length que nunca vem.
        char cab[512];
        const int n = std::snprintf(cab, sizeof cab,
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n\r\n");
        (void)::send(fd, cab, (size_t)n, 0);

        // ── O `send` PRECISA DIZER QUANDO O CLIENTE FOI EMBORA ────────────
        //
        // Era `(void)::send(...)`: o erro era descartado. Quando o navegador
        // fecha a conexao, `send` devolve -1 com `EPIPE` (e o processo leva
        // `SIGPIPE` no proximo, o que aqui nao acontece porque `MSG_NOSIGNAL`
        // esta' posto) -- mas o retorno era jogado fora, entao a geracao
        // seguia ate' o teto empurrando tokens para um socket morto.
        //
        // MEDIDO 2026-11-23: um pedido do demo morreu aos 600 s do lado do
        // gateway enquanto o sg-core continuou gerando por 35.165 s. O cliente
        // tinha ido embora havia horas e o modelo nao sabia.
        //
        // O `cliente_foi_embora` e' lido por `gerar` a cada token: e' o unico
        // jeito de parar uma geracao de 13 ms por token sem esperar o fim.
        std::atomic<bool> cliente_foi_embora{false};
        // ── O `send` TAMBEM PRECISA DE PRAZO TOTAL ───────────────────────
        //
        // MEDIDO 2026-11-23: `sg-core` em `Rsl` a 100% de um nucleo, porta
        // aceitando, `/v1/models` devolvendo 000, e o journal SEM erro. A
        // thread que girava era a do `atender`, não as do OpenCL.
        //
        // A leitura ganhou prazo total (cabeçalho e corpo). A ESCRITA não:
        // `send` com `SO_SNDTIMEO` reinicia a cada escrita parcial — um
        // cliente que morre com o buffer do socket cheio faz o servidor
        // recomeçar o relógio a cada pedaço. E como o atendimento é um por
        // vez, isso prende o produto inteiro até o `TimeoutStopSec`.
        //
        // ── O PRAZO E' DE SILENCIO, NAO DE RESPOSTA ──────────────────────
        //
        // MEDIDO 2026-11-23, no proprio teste desta correcao: uma resposta de
        // 1.200 tokens levou 60,3 s para ser GERADA (18 tok/s) e o prazo de
        // 60 s a cortou no meio, com 128 KB ja entregues. O prazo estava
        // contando o DECODE, nao a escrita — 300 tokens levam 11 s, 1.200
        // levam 44 s, e 3.000 levam dois minutos, qualquer que seja a
        // velocidade do cliente.
        //
        // A regra certa: o relogio reinicia a cada escrita que PROGRIDE. Um
        // cliente morto nao consome nada, entao o silencio cresce sem limite e
        // a conexao cai; um cliente que le (mesmo devagar) reinicia o relogio.
        // Este e' o mesmo principio do prazo de leitura por pacote que este
        // arquivo ja critica — com uma diferenca que importa: aqui o silencio
        // e' de ESCRITA NO KERNEL, que aceita o que cabe no buffer. Enquanto
        // houver geracao, ele progride.
        // (a declaracao fica logo abaixo, junto com `ja_escreveu`: o relogio
        // so' passa a valer depois da PRIMEIRA escrita — ver o comentario la')
        // ── O CANCELAMENTO NAO PODE ENGOLIR O FIM DO STREAM ─────────────
        //
        // MEDIDO 2026-11-23, no demo público: quatro turnos seguidos com
        // `cannot parse response: [json.exception.parse_error.101] ... last
        // read: 'e'`. O journal do sg-core mostrava, para cada um deles:
        //
        //   [sg-core] geracao cancelada pelo cliente em 211 tokens
        //   [sg-core] 64.2s  prompt=6182 tok  saida=211 tok (sse)
        //
        // O cliente NÃO tinha ido embora: a conexão foi marcada como morta
        // quando o `send` de um pedaço devolveu escrito parcial — coisa que
        // acontece com o socket buffer cheio num turno longo (neste mesmo dia
        // o buffer tem 81 KB e uma resposta de 300 tokens passa disso).
        //
        // A partir daí `enviar` devolvia cedo em TODA chamada, inclusive nas
        // de `content_block_stop`, `message_delta` e `message_stop`. O stream
        // chegava ao motor sem os eventos finais, o motor tentava parsear o
        // que sobrou e morria com parse error — 130 s de prefill perdidos e o
        // visitante com resposta vazia.
        //
        // A regra: cancelamento encerra a GERAÇÃO, não o PROTOCOLO. Enquanto o
        // cliente ainda está lendo, os eventos finais saem; o `msg->` só é
        // `true` quando não há mais a quem escrever.
        bool encerrando = false;
        // ── O RELOGIO COMECA NA PRIMEIRA ESCRITA, NAO NA ENTRADA ─────────
        //
        // MEDIDO 2026-11-23: `saida=1 tok` em quatro turnos seguidos, cada um
        // depois de ~79 s de prefill. O prazo era medido a partir do inicio
        // do bloco SSE, entao os 79 s de PREFILL consumiam 79 de 30 s — e o
        // primeiro evento ja saia com o prazo vencido. O comentario de
        // `content_block_stop` acima diz "cancelamento encerra a GERACAO, nao
        // o PROTOCOLO"; o prazo quebrou essa mesma regra sete linhas depois.
        //
        // O que o prazo deve medir e' SILENCIO DE ESCRITA: o tempo desde a
        // ultima escrita que o kernel aceitou. Durante o prefill o servidor
        // nao escreve nada e nao ha' cliente a acusar — o modo correto de
        // cobrir isso e' o proprio `gerar` (que ja' tem o `cancelar`), nao um
        // relogio que corre enquanto o modelo calcula.
        //
        // ── E O PREFILL NAO TEM RELOGIO NENHUM ───────────────────────────
        //
        // A guarda `ja_escreveu` nao bastou: os dois primeiros eventos saem
        // ANTES do prefill (message_start e content_block_start), e com eles
        // o `ja_escreveu` ficava verdadeiro. Os 80 s de prefill que vinham
        // depois consumiam o prazo — e o turno saiu com `saida=1 tok` de novo.
        //
        // MEDIDO 2026-11-23, quatro vezes seguidas com anexo:
        //
        //   [sg-core] cliente nao consumiu a resposta em 30 s de silencio
        //   [sg-core] 80.1s  prompt=3303 tok  saida=1 tok (sse)
        //
        // A regra correta: enquanto o servidor esta' DENTRO da geracao e sem
        // token novo, o silencio de escrita e' legítimo e o prazo nao e' dele.
        // O relogio so' volta a valer quando houver progresso de geracao —
        // `gerar` marca `ultima_geracao` a cada token. Antes do primeiro token
        // e durante o prefill, quem limita e' o modelo, nao a escrita.
        static const std::chrono::seconds kSilencioMaximo{30};
        auto prazo_escrita = std::chrono::steady_clock::now() + kSilencioMaximo;
        bool ja_escreveu = false;
        std::atomic<bool> geracao_comecou{false};   // `gerar` liga no primeiro token
        std::atomic<int64_t> ultimo_token_ms{0};    // relogio do ultimo token gerado
        auto agora_ms = [] {
            return (int64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        auto enviar = [&](const char* dados, size_t n) {
            if (encerrando) return;
            // ── O SILENCIO SO' E' DO CLIENTE SE A GERACAO PROGRIDE ───────
            //
            // MEDIDO 2026-11-23, no sg-core que acabou de subir:
            //
            //   22:38:57  76.1s  prompt=3168 tok  saida=1 tok  <- cancelado
            //   22:39:07   9.5s  prompt=3168 tok  saida=52 tok  <- mesmo prompt, OK
            //
            // O prefill de 3.168 tokens leva 76 s — mais que o prazo de 30 s.
            // Enquanto o modelo preenche o cache, o servidor nao emite token
            // nenhum, o kernel aceita os primeiros KB e para, e o relogio de
            // escrita vence. A geracao morre ANTES do primeiro token, e o
            // motor, ao ver o stream cortado, repete o pedido: o segundo
            // responde em 9,5 s porque o KV do prefixo ja' esta' quente.
            //
            // Ou seja: o atraso nao e' cliente lento, e' PREFILL. O silencio
            // de escrita so' acusa cliente mudo quando ha' token saindo e ele
            // nao chega ao socket. Por isso a condicao exige os dois: geracao
            // em curso E o ultimo token recente. Token parado nao e' cliente
            // parado — e' o modelo calculando o proximo.
            // A REGRA, SEM ELEGANCIA: o relogio e' do ULTIMO TOKEN, e so'.
            //
            // A tentativa com `token_recente` falhou pelo mesmo motivo das
            // duas anteriores — ela olhava o instante da ESCRITA, e a
            // escrita que vence e' a do `content_block_delta` que vem DEPOIS
            // de 76 s de prefill: nesse instante o ultimo token e' o de
            // agora, "recente" e' verdadeiro, e o `prazo_escrita` antigo (de
            // 76 s atras) vence de novo. Medido:
            //
            //   22:41:41  [sg-core] 76.0s  prompt=3168 tok  saida=1 tok
            //   [sg-core] cliente nao consumiu a resposta em 30 s de silencio
            //
            // O que o prazo quer dizer e' "o cliente nao esta' consumindo o
            // que JA' saiu". Isso se mede com um relogio que so' anda com
            // tokens: parado durante o prefill (nenhum token) e' normal;
            // parado durante o decode (37 ms entre tokens) e' cliente mudo.
            if (!ja_escreveu) {
                // nada saiu ainda: nao ha' consumo a acusar
            } else if (geracao_comecou.load()) {
                const int64_t ultimo = ultimo_token_ms.load();
                if (ultimo > 0 && (agora_ms() - ultimo) >= 30'000) {
                    std::fprintf(stderr,
                                 "[sg-core] cliente nao consumiu a resposta em 30 s de silencio; conexao encerrada\n");
                    std::fflush(stderr);
                    encerrando = true;
                    cliente_foi_embora.store(true);
                    return;
                }
            }
            const ssize_t escritos = ::send(fd, dados, n, MSG_NOSIGNAL);
            if (escritos == -1 && (errno == EAGAIN || errno == EWOULDBLOCK
                                   || errno == EINTR)) {
                // Timeout de envio ou interrupcao: a conexao NAO morreu. Marcar
                // aqui cancelaria uma geracao cujo cliente esta' apenas lento;
                // o prazo de silencio acima é quem decide quando desistir.
                return;
            }
            // ESCRITA QUE PROGREDIU REINICIA O RELOGIO. É a diferença entre
            // "cliente lento mas lendo" e "cliente sumiu": o primeiro faz o
            // kernel aceitar bytes, o segundo não.
            if (escritos > 0) {
                ja_escreveu = true;
                prazo_escrita = std::chrono::steady_clock::now()
                                + std::chrono::seconds(30);
            }
            if (escritos < 0 || (size_t)escritos < n) {
                // ── ESCRITA PARCIAL NÃO É CLIENTE MORTO ──────────────────
                //
                // O buffer do socket enche; o kernel manda o que cabe e diz
                // quantos bytes foram. Antes isto marcava `cliente_foi_embora`
                // e matava a geração de um cliente que estava lendo. O que
                // restar do bloco tem de sair: `send` de novo, que é o que
                // este laço faz, com o prazo total acima como único teto.
                const char* resto = dados + (escritos > 0 ? (size_t)escritos : 0u);
                const size_t n_resto = n - (escritos > 0 ? (size_t)escritos : 0u);
                if (escritos < 0) {
                    // ERRO DE VERDADE (EPIPE/ECONNRESET): aí sim não há a quem
                    // escrever, e o protocolo pode ser abandonado.
                    encerrando = true;
                    cliente_foi_embora.store(true);
                    return;
                }
                if (n_resto > 0) {
                    const ssize_t segundos = ::send(fd, resto, n_resto, MSG_NOSIGNAL);
                    if (segundos < 0) {
                        encerrando = true;
                        cliente_foi_embora.store(true);
                    }
                }
            }
        };
        auto evento = [&](const char* nome, const std::string& dados) {
            std::string bloco = "event: ";
            bloco += nome;
            bloco += "\ndata: ";
            bloco += dados;
            bloco += "\n\n";
            enviar(bloco.data(), bloco.size());
        };

        const std::string id_msg = "msg_sgcore";
        // O `message_start` SAI ANTES DE O PREFIXO SER COMPARADO, então não
        // há `cache_read_input_tokens` aqui: o número só existe depois do
        // `gerar`. Ele vai no `message_delta`, que é onde o cliente lê o
        // consumo final (§148.3).
        evento("message_start",
               "{\"type\":\"message_start\",\"message\":{\"id\":\"" + id_msg +
                   "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" +
                   json_escape(nome_modelo) + "\",\"content\":[],\"stop_reason\":null,"
                   "\"usage\":{\"input_tokens\":" + std::to_string(ids.size()) +
                   ",\"output_tokens\":0}}}");
        evento("content_block_start",
               "{\"type\":\"content_block_start\",\"index\":0,"
               "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");

        // O delta vai em UM buffer por token; `send` por peça evita montar a
        // resposta inteira na memória antes de enviar.
        bool ja_enviou = false;
        std::function<void(const std::string&)> emitir =
            [&](const std::string& peca) {
                ja_enviou = true;
                // O PRIMEIRO TOKEN LIGA O RELOGIO DE SILENCIO. Antes dele o
                // servidor esta' no prefill (80 s com 3 kb de anexo), e o
                // prazo de escrita nao tem o que medir: nao ha' cliente
                // recebendo para acusar lentidao.
                geracao_comecou.store(true);
                // O RELOGIO DE SILENCIO E' DO ULTIMO TOKEN. Um token a cada
                // ~37 ms (27 tok/s) diz que a geracao progride; o que o
                // prazo acusa e' um cliente que nao consome o que ja' saiu.
                ultimo_token_ms.store(agora_ms());
                evento("content_block_delta",
                       "{\"type\":\"content_block_delta\",\"index\":0,"
                       "\"delta\":{\"type\":\"text_delta\",\"text\":\"" +
                           json_escape(peca) + "\"}}");
            };

        std::string texto;
        try {
            texto = motor->gerar(ids, pedido, &emitir, &cliente_foi_embora);
        } catch (const std::exception& e) {
            evento("error", std::string("{\"type\":\"error\",\"error\":{\"message\":\"") +
                                json_escape(e.what()) + "\"}}");
            return;
        }
        (void)ja_enviou;
        evento("content_block_stop", "{\"type\":\"content_block_stop\",\"index\":0}");
        // O `cached_tokens` VAI TAMBÉM NO CAMINHO SSE (§148.3). É por aqui
        // que o demo e o agente falam — o corpo não-streaming é o outro.
        evento("message_delta",
               "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\","
               "\"stop_sequence\":null},\"usage\":{\"output_tokens\":" +
                   std::to_string(motor->bpe->encode(texto).size()) +
                   ",\"cache_read_input_tokens\":" +
                   std::to_string(motor->prefixo_reaproveitado) + "}}");
        evento("message_stop", "{\"type\":\"message_stop\"}");

        // O LOG DE TEMPO SAI TAMBÉM NO CAMINHO SSE.
        //
        // MEDIDO 2026-11-20: o `return` daqui passava por cima do
        // `fprintf("[sg-core] %.1fs prompt=...")` que fica no fim da função.
        // Depois do SSE entrar no ar, NENHUMA chamada aparecia no journal —
        // e a contagem "chamadas ao sg-core por pedido", que é como a chamada
        // dupla foi diagnosticada, passou a devolver zero sempre. Um caminho
        // novo que silencia a instrumentação do antigo apaga a evidência que
        // existe para achar o próximo defeito.
        const auto segundos_sse =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - inicio).count();
        std::fprintf(stderr, "[sg-core] %.1fs  prompt=%zu tok  saida=%zu tok (sse)\n",
                     segundos_sse, ids.size(), motor->bpe->encode(texto).size());
        std::fflush(stderr);
        return;
    }

    // A GERAÇÃO PODE FALHAR, E A FALHA É UM ERRO DO PEDIDO — NÃO DO PROCESSO.
    //
    // MEDIDO 2026-11-21: sem este `try`, uma exceção do `ForwardGpu` subia por
    // `serve()` até o `main()` e matava o SERVIDOR INTEIRO. O sintoma chegou
    // como "o anexo derruba a resposta": anexar um PDF aumenta o prompt, o
    // `clEnqueueNDRangeKernel` devolve `CL_MEM_OBJECT_ALLOCATION_FAILURE` (-4)
    // porque a placa tem ~600 MiB livres, `forward_gpu.cpp:1633` lança
    // `std::runtime_error`, e o processo abortava com `status=6/ABRT`.
    //
    // O caminho de STREAM já tinha este `try` (logo acima) e o de corpo único
    // não — a diferença de tratamento entre as duas rotas do MESMO servidor é
    // exatamente o defeito que o comentário das linhas 505-520 descreve para o
    // formato da resposta. Aqui ele reapareceu na robustez.
    //
    // A resposta é 500 com o motivo, e o servidor SOBREVIVE: o próximo pedido
    // tenta de novo, e o cliente tem um erro legível em vez de um corpo vazio.
    std::string texto;
    try {
        texto = motor->gerar(ids, pedido);
    } catch (const std::exception& e) {
        responder(fd, 500, std::string("{\"type\":\"error\",\"error\":{\"message\":\"") +
                                json_escape(e.what()) + "\"}}");
        std::fprintf(stderr, "[sg-core] geracao falhou: %s\n", e.what());
        std::fflush(stderr);
        return;
    }
    const auto segundos =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - inicio).count();

    const auto saida_ids = motor->bpe->encode(texto);
    // ── O `prompt_tokens_details` DO PADRÃO OPENAI (§148.3) ─────────────
    //
    // O agente (`openai_wire.cpp:197-202`) lê `cached_tokens` daqui. Sem o
    // campo, ele reporta `0 cache` mesmo quando o prefixo foi reaproveitado
    // inteiro — e foi isso que fez o §142.5 concluir que o agente não usava
    // o cache.
    //
    // A CONVENÇÃO DO PADRÃO: `prompt_tokens` é o TOTAL, incluindo os que
    // vieram do cache; `cached_tokens` é a parte que foi lida do KV. O
    // `openai_wire` subtrai uma da outra para o "new". Emitir as duas com a
    // mesma semântica é o que evita a dupla contagem que o comentário dele
    // registra.
    char uso[320];
    std::snprintf(uso, sizeof uso,
        "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%zu,\"total_tokens\":%zu,"
        "\"prompt_tokens_details\":{\"cached_tokens\":%d}}",
        ids.size(), saida_ids.size(), ids.size() + saida_ids.size(),
        motor->prefixo_reaproveitado);

    // ── A ROTA ANTHROPIC DEVOLVE CORPO ANTHROPIC ─────────────────────────
    //
    // MEDIDO 2026-11-20: o `winnex-code` fala `POST /v1/messages` e lê a
    // resposta em `content[]`/`stop_reason` (`message.cpp:228`,
    // `Completion::from_json`). Este servidor aceitava a rota e respondia
    // SEMPRE no formato OpenAI (`choices[0].message.content`). O motor recebia
    // um corpo válido com os campos errados, `content` e `stop_reason` saíam
    // vazios, e a geração terminava com:
    //
    //   response carried neither content nor a stop reason
    //
    // O request inteiro custou 39,5 s de GPU e voltou vazio. O sintoma não
    // aponta para "formato": aponta para "o modelo não respondeu". Duas rotas
    // no mesmo servidor exigem dois formatos — a diferença de entrada
    // (`system` no topo) já era tratada; a de saída não era.
    std::string j;
    if (anthropic) {
        // `cache_read_input_tokens` É O NOME ANTHROPIC DO MESMO NÚMERO (§148.3).
        // `cache_creation_input_tokens` é zero porque o motor não grava o
        // prefixo em cache separado — o KV cache é o próprio cache.
        char uso_a[320];
        std::snprintf(uso_a, sizeof uso_a,
            "\"usage\":{\"input_tokens\":%zu,\"output_tokens\":%zu,"
            "\"cache_read_input_tokens\":%d,\"cache_creation_input_tokens\":0}",
            ids.size(), saida_ids.size(), motor->prefixo_reaproveitado);
        j = "{\"id\":\"msg_sgcore\",\"type\":\"message\",\"role\":\"assistant\","
            "\"model\":\"" + json_escape(nome_modelo) + "\","
            // Um bloco de TEXTO, nunca vazio: `content: []` com `stop_reason`
            // preenchido também seria recusado por um leitor que exige texto.
            "\"content\":[{\"type\":\"text\",\"text\":\"" + json_escape(texto) + "\"}],"
            "\"stop_reason\":\"end_turn\",\"stop_sequence\":null," + uso_a + "}";
    } else {
        j = "{\"id\":\"sgcore\",\"object\":\"chat.completion\",\"created\":0,"
            "\"model\":\"" + json_escape(nome_modelo) + "\","
            "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
            json_escape(texto) + "\"},\"finish_reason\":\"stop\"}]," + uso + "}";
    }
    std::fprintf(stderr, "[sg-core] %.1fs  prompt=%zu tok  saida=%zu tok\n", segundos,
                 ids.size(), saida_ids.size());
    responder(fd, 200, j);
}

// ── O LAÇO DO SERVIDOR, EXTRAÍDO PARA O `--so-encoder` (§96.6) ──────
//
// Era o corpo do `main`. Saiu para uma função porque há DOIS modos
// de arranque agora: o normal (conversa + encoder) e o
// `--so-encoder` (só o encoder, numa porta diferente). O laço é o
// mesmo — o que muda é qual `Motor` ele serve.
static int servir(Motor* motor, const std::string& nome_modelo, int porta) {
    std::signal(SIGINT, ao_sinal);
    std::signal(SIGTERM, ao_sinal);
    // O SEGV GANHA UM AUTÓPSIA (§106 → §107). `SA_RESETHAND` via `sigaction`
    // não serve aqui: o handler precisa poder chamar `backtrace`, e a rota
    // `signal`+`raise` acima devolve o sinal ao tratamento padrão no fim.
    std::signal(SIGSEGV, ao_segv);
    // SIGBUS TAMBÉM. Um mmap de arquivo que encolhe por baixo do processo dá
    // SIGBUS, não SIGSEGV — e no journal as duas mortes aparecem como
    // `code=dumped, status=11`. Cobrir os dois custa uma linha e remove a
    // ambiguidade que fez o §106 tratar o sintoma como se fosse um só.
    std::signal(SIGBUS, ao_segv);

    const int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { std::perror("socket"); return 1; }
    const int um = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &um, sizeof um);
    // NAO-BLOQUEANTE: e' o que faz o `accept` devolver `EAGAIN` em vez de
    // segurar o processo -- ver o `poll` de 200 ms no laco abaixo, que existe
    // para o `SIGTERM` ser atendido e o restart nao esperar o `TimeoutStopSec`.
    ::fcntl(srv, F_SETFL, ::fcntl(srv, F_GETFL, 0) | O_NONBLOCK);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    // O ENDERECO E' CONFIGURAVEL, E O PADRAO E' LOOPBACK.
    //
    // MEDIDO 2026-11-19: o motor roda em modo `container` (`--network host`,
    // `tools.cpp:1036`). Dentro do container, `127.0.0.1` e' o PROPRIO
    // container -- nao o host. Uma verificacao com `docker run --network host`
    // confirmou: `wget http://127.0.0.1:30001/v1/models` de dentro deu
    // timeout. O `/demo/ask` gastou 180 s, o timeout do demo, porque o pedido
    // nunca chegava aqui.
    //
    // Escutar em 0.0.0.0 deixa o container alcancar o host pelo IP da ponte
    // (`10.100.0.1`, a interface WireGuard, que e' a que o gateway ja usa).
    // O padrao continua sendo loopback: um servidor de inferencia exposto na
    // rede sem pedido seria uma porta aberta que ninguem pediu.
    const char* bind_addr = std::getenv("SG_CORE_BIND");
    addr.sin_addr.s_addr = ::inet_addr(bind_addr && *bind_addr ? bind_addr : "127.0.0.1");
    addr.sin_port = htons((uint16_t)porta);
    if (::bind(srv, (sockaddr*)&addr, sizeof addr) != 0) { std::perror("bind"); return 1; }
    if (::listen(srv, 16) != 0) { std::perror("listen"); return 1; }
    std::fprintf(stderr, "[sg-core] ouvindo em http://%s:%d/v1\n",
                 bind_addr && *bind_addr ? bind_addr : "127.0.0.1", porta);

    while (rodando) {
        const int fd = ::accept(srv, nullptr, nullptr);
        // O `accept` NAO ACORDA COM O SINAL, E ISSO TRAVAVA O RESTART.
        //
        // MEDIDO 2026-11-23: `systemctl --user restart winnex-sg-core` ficou
        // mais de 2 minutos em `deactivating`. O `SIGTERM` chega, `ao_sinal`
        // poe `rodando = false`, mas o processo esta' BLOQUEADO em `accept` --
        // e `std::signal` instala o handler com `SA_RESTART`. Ele so' sairia
        // na proxima conexao, que nao vem porque o servico esta' parando.
        // `TimeoutStopSec=5min` mascarava o defeito: o restart sempre
        // funcionava, cinco minutos depois.
        //
        // Aqui o `accept` nao pode ser interrompido, entao ele deixa de ser
        // bloqueante: a espera vira um `poll` de 200 ms, que ve o flag e sai.
        // O custo e' um wakeup a cada 200 ms num processo que passa a vida
        // dentro de um forward de segundos.
        if (fd < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
                pollfd espera{srv, POLLIN, 0};
                ::poll(&espera, 1, 200);
                continue;
            }
            break;
        }
        // PRAZO EM TODA CONEXAO, E POR UM DEFEITO MEDIDO.
        //
        // MEDIDO 2026-11-19: `curl /v1/models` deu 30 s e ZERO bytes, e o
        // `ss` mostrou a conexao em CLOSE-WAIT com 13.754 bytes nao lidos. O
        // servidor tinha respondido; sem `SO_RCVTIMEO`, ele ficava PRESO em
        // `recv` esperando o fim de uma requisicao cujo cliente ja' tinha ido
        // embora -- e, como o atendimento e' um por vez, uma conexao assim
        // travava o servidor inteiro. O gateway chamava, nao recebia e gastava
        // os 180 s de timeout.
        //
        // Com o prazo, `recv` devolve -1, `ler_requisicao` retorna vazio, o
        // servidor fecha e volta ao `accept`.
        timeval tv{};
        tv.tv_sec = 30;
        tv.tv_usec = 0;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);

        // ── O FD ACEITO NAO PODE SER NAO-BLOQUEANTE ──────────────────────
        //
        // MEDIDO 2026-11-23: `sg-core` em `Rsl` a 100% de um nucleo, porta
        // aceitando, `/v1/models` devolvendo 000, e ZERO pedidos no journal.
        // A thread do main girava no `accept` — porque o `O_NONBLOCK` do
        // socket de escuta e' herdado por TODO fd que o `accept` devolve.
        //
        // Com o fd aceito nao-bloqueante, o primeiro `recv` de cabecalho
        // devolve `EAGAIN` (o cliente ainda esta' mandando), e `read_some`
        // devolve 0 — que `ler_requisicao` interpreta como "conexao fechada".
        // O servidor fecha o fd, o cliente reconecta, e o laco aceita de novo,
        // em roda, sem nunca ler o pedido. Foi por isso que os turnos com
        // anexo sairam `saida=1 tok` e sem nada no journal: o pedido nunca
        // chegou a ser lido.
        //
        // A correcao: o fd aceito volta a ser BLOQUEANTE (o `O_NONBLOCK` fica
        // so' no socket de escuta, que e' onde ele serve para o SIGTERM).
        // Os prazos de 30 s em `SO_RCVTIMEO`/`SO_SNDTIMEO` continuam sendo o
        // que impede um cliente mudo de prender o atendimento.
        {
            const int flags = ::fcntl(fd, F_GETFL, 0);
            if (flags >= 0) ::fcntl(fd, F_SETFL, flags & ~O_NONBLOCK);
        }

        // Um atendimento por vez: o KV cache do motor e' unico e um segundo
        // forward concorrente o corromperia. A fila e' do sistema operacional.
        //
        // ── O fd DEVE SER FECHADO EM TODOS OS CAMINHOS (2026-11-27) ──────
        //
        // MEDIDO: o sg-core travou DUAS vezes em `R` a ~200% de CPU sem
        // responder, com conexoes em CLOSE-WAIT de ~185 bytes nao lidos.
        // A varredura mostrou que `::close(fd)` estava DEPOIS do `atender`,
        // e `atender` tem `return` antecipado em varios caminhos (corpo
        // grande, rota inexistente, erro de parse). Num deles o fd vazava:
        // a conexao ficava em CLOSE-WAIT com o buffer cheio, e o laco
        // seguinte aceitava outra — ate o processo gastar o que tinha.
        //
        // O `close` agora esta num guarda de escopo: ele roda mesmo quando
        // `atender` retorna cedo ou levanta. Um fd vazado num servidor que
        // aceita uma conexao por vez e' um vazamento de recurso que PARA o
        // servico, nao que o degrada.
        if (std::getenv("SG_DEBUG") != nullptr) std::fprintf(stderr, "[sg-core] conexao aceita fd=%d\n", fd);

        // ── O ATENDIMENTO PASSA A TER THREAD (§128.8) ────────────────────
        //
        // MEDIDO 2026-11-28: o laço aceitava UMA conexão, e `atender` rodava
        // inteiro antes do `accept` seguinte. O que isso custa, medido:
        //
        //   gateway aceita WINNEX_CONCORRENCIA=4
        //   sg-core atende 1
        //   -> um pedido de 4 tokens, que o serviço resolve em 0,4 s, teve
        //      PAREDE de 67 s: os outros três estavam na fila do `accept`,
        //      com o socket connectado e o pedido ainda NÃO LIDO.
        //
        // A CORREÇÃO NÃO É CONCORRÊNCIA DE FORWARD — essa é impossível e
        // continua sendo: o `Motor::uso` é um `std::mutex` segurado por todo
        // o `gerar`, e o KV cache é único. O que se ganha aqui é o que se
        // pode ganhar sem tocar nisso:
        //
        //   1. a conexão é ACEITA e LIDA em paralelo, então o cliente sabe
        //      que foi recebido (o `recv` de cabeçalho sai do caminho);
        //   2. a ordem de chegada é a ordem de espera no `uso` — o mutex do
        //      C++ não promete FIFO, mas uma thread esperando num `lock` não
        //      bloqueia o `accept`, que era o defeito;
        //   3. o `SO_RCVTIMEO` de 30 s deixa de ser o único prazo: um cliente
        //      mudo prende uma thread, não o servidor.
        //
        // O TETO É OBRIGATÓRIO. Sem ele, cem conexões criam cem threads com
        // 12 GB de modelo cada uma na mesma máquina. `SG_CORE_THREADS` decide,
        // e o padrão é o mesmo número que o gateway usa (4) — assim o servidor
        // não fica devendo o que o cliente já prometeu.
        //
        // O QUE ESTA THREAD **NÃO** FAZ, e é deliberado: ao final ela dá
        // `detach`, e se o processo receber `SIGTERM` as threads em voo morrem
        // com ele. É o mesmo contrato de antes — o serviço encerra e o socket
        // fecha. Uma fila com `join` seria código novo para um caso (desligar
        // no meio de um forward de 300 s) que já é o `TimeoutStopSec`.
        //
        // ── O fd PERTENCE À THREAD, E ESTE FOI O DEFEITO DA 1ª VERSÃO ────
        //
        // MEDIDO 2026-11-28: a primeira versão mantinha o `FechaFd` no escopo
        // do laço E passava um segundo `FechaFd` para dentro da thread. O do
        // laço fechava o fd quando a iteração terminava — antes da thread
        // usá-lo — e o servidor respondia `requisicao sem caminho descartada
        // (0 bytes)` em toda conexão. Dois donos para o mesmo fd é o mesmo
        // erro do `close` duplo: o fd não pode ter dono no laço E na thread.
        //
        // Aqui o fd é passado e o laço NÃO guarda cópia: se a thread nascer,
        // ela é a única dona; se não nascer, o caminho de erro fecha.
        struct FechaFd {
            int fd;
            ~FechaFd() { if (fd >= 0) ::close(fd); }
        };
        std::thread t;
        try {
            t = std::thread([fd, motor, nome_modelo]() {
                FechaFd guarda{fd};
                try {
                    atender(fd, motor, nome_modelo);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[sg-core] conexao fd=%d: %s\n", fd, e.what());
                }
            });
            t.detach();
        } catch (const std::system_error& e) {
            // Sem thread, atende aqui: um servidor mais lento é melhor que um
            // servidor que descarta conexão por falta de recurso.
            std::fprintf(stderr, "[sg-core] sem thread (%s); atendendo inline\n", e.what());
            FechaFd inline_fd{fd};
            atender(fd, motor, nome_modelo);
        }
    }
    ::close(srv);
    std::fprintf(stderr, "[sg-core] encerrado\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string modelo_dir = argc > 1 ? argv[1] : "";
    int porta = 30001;
    bool usar_gpu = true;
    // ── `--so-encoder`: UMA INSTÂNCIA SÓ PARA EMBEDDINGS (§96.6) ────────
    //
    // MEDIDO 2026-11-27, quatro tentativas: servir conversa e encoder no
    // MESMO processo não funciona. O laço é serial e um turno ocupa
    // `atender` por 302,6 s (§95.1); dar uma thread ao encoder piorou, porque
    // o `ForwardGpu` não foi escrito para duas threads na mesma OpenCL
    // (§96.2).
    //
    // A saída é o PROCESSO separado — que é o que o `winnex-embed` já faz,
    // só que com `llama-server`. Com esta flag, a mesma unit sobe um
    // `sg-core` carregado SÓ com o modelo de embedding, e o `llama.cpp` sai
    // do caminho de embeddings sem uma linha de concorrência nova.
    //
    // Custo: 1,2 GB de RAM a mais (o encoder em dois processos — o :30001
    // continua com o dele). É o preço de não reescrever o ForwardGpu.
    bool so_encoder = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--port" && i + 1 < argc) porta = std::atoi(argv[++i]);
        else if (a == "--model" && i + 1 < argc) modelo_dir = argv[++i];
        else if (a == "--cpu") usar_gpu = false;
        else if (a == "--so-encoder") so_encoder = true;
    }
    // Com `--so-encoder`, o modelo POSICIONAL é o de embedding, e não há
    // modelo de conversa a carregar.
    // O `argv[1]` pode ser a PRÓPRIA flag (`sg-core --so-encoder <dir>`).
    // Nesse caso `modelo_dir` recebeu "--so-encoder" e o diretório ficou em
    // `argv[2]`. Foi o defeito medido na primeira execução do modo.
    if (so_encoder && (modelo_dir.empty() || modelo_dir == "--so-encoder")) {
        modelo_dir.clear();
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            if (a.rfind("--", 0) == 0) continue;
            modelo_dir = a;
            break;
        }
    }
    if (so_encoder && !modelo_dir.empty()) {
        // `setenv` em vez de parâmetro: o bloco de carga do encoder já lê
        // `WINNEX_EMBED_MODELO`, e duplicar o caminho criaria a segunda
        // cópia que a §32 desta árvore descreve.
        ::setenv("WINNEX_EMBED_MODELO", modelo_dir.c_str(), 1);
    }
    if (modelo_dir.empty()) {
        std::fprintf(stderr,
            "uso: sg-core <modelo_dir> [--port N] [--cpu]\n"
            "  modelo_dir precisa ter config.json, model.safetensors e tokenizer.json\n");
        return 2;
    }

    if (so_encoder) {
        // SÓ O ENCODER: `motor->forward` fica nulo, e as rotas de conversa
        // respondem 503 com o motivo em vez de tentar usar um modelo que
        // não existe. O BPE de conversa também não é carregado.
        std::fprintf(stderr, "[sg-core] modo --so-encoder: carregando apenas "
                             "o modelo de embedding\n");
        auto motor_enc = std::make_unique<Motor>();
        motor_enc->encoder_motivo =
            "instancia --so-encoder: este servidor nao faz conversa";
        const char* dir_enc = std::getenv("WINNEX_EMBED_MODELO");
        if (dir_enc == nullptr || *dir_enc == '\0') {
            std::fprintf(stderr, "[sg-core] --so-encoder sem modelo\n");
            return 2;
        }
        try {
            auto cfg_enc = winnex_nano::load_config(
                std::string(dir_enc) + "/config.json");
            static winnex_nano::Safetensors st_enc(
                std::string(dir_enc) + "/model.safetensors");
            motor_enc->encoder =
                std::make_unique<winnex_nano::ForwardEngine>(cfg_enc, st_enc);
            motor_enc->encoder_bpe = std::make_unique<winnex_nano::Bpe>();
            if (!motor_enc->encoder_bpe->load(std::string(dir_enc) +
                                              "/tokenizer.json")) {
                std::fprintf(stderr, "[sg-core] tokenizer do encoder: %s\n",
                             motor_enc->encoder_bpe->last_error().c_str());
                return 1;
            }
            std::fprintf(stderr, "[sg-core] encoder: %s (hidden %d)\n",
                         dir_enc, cfg_enc.hidden_size);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[sg-core] encoder NAO carregou: %s\n", e.what());
            return 1;
        }
        return servir(motor_enc.get(), std::string(dir_enc), porta);
    }

    std::fprintf(stderr, "[sg-core] carregando %s\n", modelo_dir.c_str());
    auto motor = std::make_unique<Motor>();
    motor->bpe = std::make_unique<winnex_nano::Bpe>();
    // ── O TOKENIZADOR É JSON, E O GGUF NÃO É ACEITO AQUI (§141) ─────────
    //
    // MEDIDO 2026-11-29: eu acrescentei um fallback que lia o vocab dos
    // metadados de um `.gguf` quando não havia `tokenizer.json`. Foi
    // REVERTIDO: faria o caminho de produção depender do formato que a árvore
    // existe para eliminar (§121, §123).
    //
    // A consequência é declarada: um modelo cujo tokenizador só existe dentro
    // de GGUF NÃO é servível por este caminho. O `tokenizer.json` é o formato
    // do safetensors, que é o que a produção usa — a mesma regra dos pesos.
    if (!motor->bpe->load(modelo_dir + "/tokenizer.json")) {
        std::fprintf(stderr, "[sg-core] tokenizer: %s\n",
                     motor->bpe->last_error().c_str());
        return 1;
    }
    auto cfg = winnex_nano::load_config(modelo_dir + "/config.json");
    // ── O FORMATO PRÓPRIO (.wnxf) ENTRA AQUI (§123.28) ──────────────────
    //
    // Este bloco esteve AUSENTE desde o §123.20, com o motivo escrito: o
    // `read_rows` devolvia a linha errada e o modelo gerava "utions!utions!".
    //
    // O defeito não estava no leitor. MEDIDO 2026-11-28 com ASan: o ESCRITOR
    // dimensionava o payload das escalas por `shape[1]` (colunas) e gravava
    // `shape[0]` (linhas) — no `embed_tokens` do encoder, um WRITE de 606.676
    // bytes 4 KB além do fim de um bloco de 155 MB, por cima do heap dos
    // tensores seguintes. Três consequências, e as três explicam as oito
    // tentativas do §123.26:
    //   1. o arquivo saía com payloads sobrepostos — nenhum leitor podia
    //      acertar a ordem, porque a ordem no disco já não era a do tensor;
    //   2. o `to_float` e o `read_rows` liam o MESMO payload corrompido, e
    //      por isso concordavam entre si e discordavam do safetensors;
    //   3. o round-trip de cosseno do vetor achatado não via nem a ordem nem
    //      a sobreposição, e aprovava.
    //
    // Com o escritor corrigido (`p.bytes.resize(n + sh[0]*sizeof(float))`), a
    // verificação de UMA LINHA, elemento a elemento, dá 985/985 no encoder e
    // 1265/1265 no 4B: `read_rows` ≡ `to_float` exato, e ambos dentro de meio
    // passo de quantização contra o safetensors.
    //
    // A escolha é pelo ARQUIVO: se `model.wnxf` existe, ele é o modelo. Sem
    // fallback silencioso para o safetensors — um servidor que carrega outro
    // arquivo sem dizer é o defeito do §55.5 na versão de pesos.
    const std::string caminho_wnxf = modelo_dir + "/model.wnxf";
    const bool usar_wnxf = std::ifstream(caminho_wnxf).good();
    // ── O GGUF NÃO ENTRA AQUI (§141) ────────────────────────────────────
    //
    // MEDIDO 2026-11-29: eu acrescentei um ramo que carregava o modelo de
    // `.gguf` quando não houvesse `.wnxf` nem `model.safetensors`. Foi
    // revertido porque **contradiz o objetivo declarado da árvore** (§121:
    // "eliminar o GGUF com formato próprio"), e porque faria o caminho de
    // PRODUÇÃO depender do formato que a árvore existe para substituir.
    //
    // A ORDEM QUE VALE é a do §124: `.wnxf` (formato próprio) e, na falta
    // dele, `safetensors` (o formato da conversa em produção). Nenhum GGUF.
    //
    // O Qwen3-ASR existe só em GGUF, então ele NÃO é servível por este
    // caminho enquanto não houver conversão. Isso é uma limitação declarada,
    // não um bug a contornar com o formato que se quer eliminar.
    static std::unique_ptr<winnex_nano::Wnxf> pesos_wnxf;
    static std::unique_ptr<winnex_nano::Safetensors> pesos_st;
    if (usar_wnxf) {
        pesos_wnxf = std::make_unique<winnex_nano::Wnxf>(caminho_wnxf);
        std::fprintf(stderr,
                     "[sg-core] pesos: %s (%zu tensores, %.2f GB, %zu corrompidos)\n",
                     caminho_wnxf.c_str(), pesos_wnxf->count(),
                     pesos_wnxf->tamanho_payload() / 1e9,
                     pesos_wnxf->tensores_corrompidos());
        motor->forward = std::make_unique<winnex_nano::ForwardEngine>(cfg, *pesos_wnxf);
    } else {
        pesos_st = std::make_unique<winnex_nano::Safetensors>(modelo_dir + "/model.safetensors");
        motor->forward = std::make_unique<winnex_nano::ForwardEngine>(cfg, *pesos_st);
    }
    if (usar_gpu) {
        try {
            motor->forward->enable_gpu();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[sg-core] opencl indisponivel: %s\n", e.what());
        }
    }

    // ── O ENCODER, QUANDO CONFIGURADO ─────────────────────────────────
    //
    // `WINNEX_EMBED_MODELO` aponta o diretório do modelo de embedding. Ausente,
    // o motor sobe sem encoder e `/v1/embeddings` responde 503 — o que é
    // correto: um servidor que serve o modelo de conversa como encoder
    // devolve vetores de 2560 dims para um cliente que espera 1024 (§84.2).
    //
    // NÃO há fallback para o modelo de conversa. Dois modelos diferentes não
    // produzem o mesmo espaço vetorial, e servir um pelo outro é o defeito do
    // §55.5 em versão de inferência.
    {
        const char* dir_enc = std::getenv("WINNEX_EMBED_MODELO");
        if (dir_enc != nullptr && *dir_enc != '\0') {
            try {
                auto cfg_enc = winnex_nano::load_config(
                    std::string(dir_enc) + "/config.json");
                // O `Safetensors` tem de viver tanto quanto o engine, que
                // guarda um ponteiro não-possuidor. Um `static` aqui é a
                // forma mais direta de garantir isso sem mudar a assinatura
                // do `ForwardEngine`.
                static winnex_nano::Safetensors st_enc(
                    std::string(dir_enc) + "/model.safetensors");
                motor->encoder =
                    std::make_unique<winnex_nano::ForwardEngine>(cfg_enc, st_enc);
                motor->encoder_bpe = std::make_unique<winnex_nano::Bpe>();
                if (!motor->encoder_bpe->load(std::string(dir_enc) +
                                              "/tokenizer.json")) {
                    throw std::runtime_error(
                        "tokenizer do encoder: " +
                        motor->encoder_bpe->last_error());
                }
                // O nome do modelo é o ÚLTIMO componente do diretório: é o que
                // o cliente vê (ex.: "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
                // no cache HF). O `--so-encoder` passa direto esse caminho, e
                // ali o nome é o do snapshot — por isso o `basename`, e não o
                // caminho inteiro.
                motor->encoder_modelo = std::string(dir_enc);
                const auto barra = motor->encoder_modelo.find_last_of('/');
                if (barra != std::string::npos && barra + 1 < motor->encoder_modelo.size())
                    motor->encoder_modelo = motor->encoder_modelo.substr(barra + 1);
                std::fprintf(stderr,
                             "[sg-core] encoder: %s (hidden %d)\n",
                             dir_enc, cfg_enc.hidden_size);
            } catch (const std::exception& e) {
                motor->encoder.reset();
                motor->encoder_bpe.reset();
                motor->encoder_motivo = e.what();
                std::fprintf(stderr, "[sg-core] encoder NAO carregou: %s\n",
                             e.what());
            }
        } else {
            motor->encoder_motivo =
                "WINNEX_EMBED_MODELO nao configurada; este servidor nao tem "
                "modelo de embedding";
            std::fprintf(stderr,
                         "[sg-core] sem encoder (WINNEX_EMBED_MODELO vazia)\n");
        }
    }
    // ── O ASR NÃO CARREGA AQUI (§141) ───────────────────────────────────
    //
    // Ele chegou a carregar. Foi revertido porque o encoder de áudio fala
    // GGUF na entrada (`ConfigAudio::do_mmproj(const Gguf&)`), e fazer o
    // caminho de produção depender do GGUF contradiz o objetivo da árvore
    // (§121: eliminá-lo). A rota `/v1/audio/transcriptions` responde 501 com
    // o motivo; o código da peça 3 fica no repositório, fora do build, até o
    // mmproj existir em safetensors ou `.wnxf`.
    // Os ids de parada vem do proprio tokenizer, nao de constante: o Qwen3 usa
    // <|im_end|> = 151645 e <|endoftext|> = 151643, e um modelo Qwen2 usa
    // outros. Procurar no mapa evita gravar o numero aqui.
    for (const char* marca : {"<|im_end|>", "<|endoftext|>"}) {
        const auto ids = motor->bpe->encode_special(marca);
        if (ids.size() == 1) {
            if (motor->fim_turno < 0) motor->fim_turno = ids[0];
            if (motor->eos < 0) motor->eos = ids[0];
        }
    }
    std::fprintf(stderr, "[sg-core] vocab=%zu  gpu=%d  modo=%s  contexto=%d\n",
                 motor->bpe->vocab_size(), (int)motor->forward->gpu_enabled(),
                 motor->forward->weight_mode().c_str(), motor->forward->max_context());
    std::fprintf(stderr, "[sg-core] eos=%d fim_turno=%d\n", motor->eos, motor->fim_turno);

    return servir(motor.get(), modelo_dir, porta);
}

