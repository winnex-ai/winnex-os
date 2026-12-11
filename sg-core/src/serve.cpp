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
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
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
#include <map>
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
#include "winnex_nano/cache_prefixo.hpp"
#include "winnex_nano/filtro_razao.hpp"
#include "winnex_nano/forward.hpp"
// O OCR NATIVO (§150) — a rota `/v1/ocr` é a primeira consumidora dele.
// Guardado por macro: o `ocr_nativo.cpp` depende do `onnx.cpp`, que não
// compila (funções `resize` e `conv2d_eixos` ausentes). Sem a guarda, o
// SERVIDOR INTEIRO deixa de linkar por causa de uma rota.
#ifdef WINNEX_COM_OCR_NATIVO
#include "winnex_nano/onnx.hpp"
#endif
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

//: Lê uma chave de TEXTO do corpo, com descarte de aspas.
//:
//: Existe para `session_id`, que é o que torna o cache de prefixo por sessão
//: em vez de por processo (§168). Devolve `padrao` quando a chave não existe
//: ou não é string — nunca lança, porque um campo ausente não é erro: é o
//: cliente que não declara sessão, e ele cai na default.
std::string ler_texto(const std::string& corpo, const char* chave,
                      const std::string& padrao) {
    size_t a = 0, b = 0;
    if (!valor_de(corpo, chave, &a, &b)) return padrao;
    std::string v = corpo.substr(a, b - a);
    if (v.size() >= 2 && v.front() == '"' && v.back() == '"')
        v = v.substr(1, v.size() - 2);
    // Um id de sessão não tem espaço nem controle; se tiver, é JSON mal
    // formado e o certo é ignorá-lo em vez de propagar lixo para a chave.
    for (char c : v)
        if (static_cast<unsigned char>(c) < 0x20) return padrao;
    return v.empty() ? padrao : v;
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
    // ── O PREFIXO É POR SESSÃO, NÃO DO PROCESSO ──────────────────────────
    //
    // MEDIDO 2026-11-30, e é o defeito que o §156.3 descreve de outro ângulo:
    // `prefixo_` era UMA variável do processo. Todo cliente que fala com o
    // `sg-core` a sobrescreve, então o cache de prefixo do visitante é
    // destruído pelo observador (e vice-versa) a cada troca.
    //
    // O sintoma medido: `cached_tokens` oscilando entre 1595 e 0 no mesmo
    // minuto, e um turno de 65 caracteres custando 73 s (§143.4). O cache
    // funcionava (§148.2) — mas só enquanto dois clientes não se alternassem.
    //
    // A chave é a SESSÃO do chamador. Cada entrada guarda o último prompt
    // daquela sessão, e o `comum` é calculado contra ELA. `prefixo_` continua
    // existindo como a sessão default, para clientes que não declaram nada.
    //
    // O que isto NÃO resolve: o KV do device continua único (`uso`), então
    // ainda há uma sessão por vez computando. O que muda é que alternar entre
    // sessões deixa de custar o prefill inteiro de ambas.
    static constexpr std::size_t kMaxSessoes = 16;
    std::map<std::string, std::vector<int>> prefixos_por_sessao;
    std::vector<int> prefixo_;    // a sessão default (sem cabeçalho)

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

    //: Por que a ÚLTIMA geração parou: `"end_turn"` ou `"max_tokens"`.
    //:
    //: MEDIDO 2026-12-02: o `stop_reason` das duas rotas era a CONSTANTE
    //: `"end_turn"` (`finish_reason: "stop"` no formato OpenAI), escrita no
    //: corpo da resposta sem consultar nada. Uma resposta cortada ao meio e
    //: uma resposta que o modelo encerrou saíam IDÊNTICAS — e o registro do
    //: turno, que lê este campo para classificar a saúde do produto, contava
    //: os cortes como sucesso.
    //:
    //: Enquanto o corte de "Brasília" existia, este é o campo que faltava
    //: para achá-lo: `gerar()` gerou 8 tokens e o texto saiu com 6, e nada no
    //: corpo dizia que a conta não fechava. O `end_turn` fixo era a razão de
    //: o defeito parecer comportamento normal do modelo.
    //:
    //: O padrão é `end_turn` porque é o desfecho comum; o laço sobrescreve
    //: quando o fim foi outro.
    std::string motivo_parada = "end_turn";

    std::string gerar(const std::vector<int>& entrada, int max_novos,
                      const std::function<void(const std::string&)>* ao_token = nullptr,
                      const std::atomic<bool>* cancelar = nullptr,
                      const std::string& sessao = std::string()) {
        std::lock_guard<std::mutex> trava(uso);
        prefixo_reaproveitado = 0;
        motivo_parada = "end_turn";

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
        // A sessão escolhe QUAL prefixo comparar. Sem cabeçalho, cai na
        // default — que é o comportamento anterior, e continua correto para
        // quem fala sozinho com o servidor.
        std::vector<int>& prefixo_da_sessao =
            sessao.empty() ? prefixo_ : prefixos_por_sessao[sessao];
        comum = winnex_nano::prefixo_comum(prefixo_da_sessao, entrada);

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
        // ── O DESTINO NÃO PODE SER A JANELA INTEIRA: 5 GB DE HOST POR TURNO ──
        //
        // MEDIDO 2026-11-30, com `WINNEX_KV_RESIDENT=1`: o serviço abortava
        // com `double free or corruption (out)` no PRIMEIRO pedido, com 5
        // tokens de saída. A causa não era o KV do device — era este número.
        //
        // Quando o cliente NÃO manda `max_tokens` (o caso do /demo, e de
        // qualquer cliente que não seja o agente), `max_novos` vira
        // `espaco_no_contexto` = 17.024 nesta placa. A linha abaixo então pede
        // ao motor uma reserva de 17.036 posições, e o `prefill_continue`
        // reserva, no HOST, `2 × 36 camadas × 17036 × 1024 × 4` = **5,02 GB**
        // — para uma resposta que tipicamente usa dezenas de tokens.
        //
        // Com o KV residente desligado o pico passava; com ele ligado, a troca
        // dos `cl_mem` no meio do `resize` do host corrompia o heap.
        //
        // A reserva existe para o pico do `resize` não dobrar (§ doc do
        // `prefill_continue`). Ela não precisa cobrir a janela inteira para
        // isso: cobrir o que ESTE turno vai usar já elimina a dobrada. O resto
        // cresce depois, com o mesmo custo que cresceria antes.
        //
        // O teto é `kReservaMaximaTurno`: 2048 posições cobrem o turno comum
        // com folga, custam 0,6 GB em vez de 5,02, e ainda deixam o vetor
        // atingir o destino sem uma única realocação em qualquer resposta de
        // até 2048 tokens. Acima disso o vetor cresce sozinho — que é o
        // comportamento anterior, e o certo para o caso raro.
        static const int kReservaMaximaTurno = [] {
            const char* v = std::getenv("WINNEX_RESERVA_TURNO");
            const long n = v != nullptr ? std::atol(v) : 0;
            return n > 0 ? (int)n : 2048;
        }();
        const int posicoes_totais =
            max_novos > 0
                ? (int)entrada.size() +
                      std::min(max_novos, std::max(0, kReservaMaximaTurno - (int)entrada.size()))
                : 0;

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
        prefixo_da_sessao = entrada;
        // Um teto no número de sessões: cada uma guarda o último prompt, que
        // é da ordem do prompt (milhares de ids). Sem teto, um cliente que
        // varia a chave a cada pedido faria o mapa crescer sem limite — e o
        // `sg-core` é um processo de vida longa.
        while (prefixos_por_sessao.size() > kMaxSessoes)
            prefixos_por_sessao.erase(prefixos_por_sessao.begin());
        // E o que este pedido reaproveitou vai para o `usage` (§148.3).
        prefixo_reaproveitado = comum;

        // SEM `reserve(max_novos)`: com o teto agora sendo o contexto inteiro
        // (milhares de posições), reservar tudo de uma vez pediria dezenas de
        // MB para uma resposta que tipicamente usa dezenas de tokens. O vetor
        // cresce sozinho e para no `<|im_end|>`, que é o fim real.
        std::vector<int> saida;
        const int teto = std::min(max_novos, kTetoSaidaPadrao());
        // ── UM TOKEN NÃO É UM CARACTERE ──────────────────────────────────
        //
        // `bpe->decode({prox})` decodifica UM token isolado. Um token é uma
        // sequência de BYTES, e a fronteira entre dois tokens pode cair no
        // meio de um caractere UTF-8. Emitir cada `decode({prox})` direto
        // entrega ao cliente peças de UTF-8 inválido, que só formam texto
        // quando coladas — e quem as recebe separadas (cada delta é um evento
        // SSE) descarta o byte solto.
        //
        // A guarda: `pendente` acumula e só emite até a última fronteira de
        // caractere. O resto fica para o token seguinte, que o completa.
        //
        // NOTA DE 2026-12-02: ao investigar palavras embaralhadas no demo,
        // esta guarda foi escrita primeiro como a CORREÇÃO — e não mudou nada.
        // A causa medida estava adiante, no `FiltroRazao`, que também cortava
        // em offset de byte (`include/winnex_nano/filtro_razao.hpp`); foi lá
        // que o `ó` de "tópicos" se partiu. Esta guarda continua de pé porque
        // o problema que ela cobre é real e independente — mas ela NÃO era o
        // defeito do demo.
        std::string pendente;
        auto comprimento_completo = [](const std::string& s) -> size_t {
            size_t i = 0;
            while (i < s.size()) {
                const unsigned char c = (unsigned char)s[i];
                size_t largura = 1;
                if ((c & 0x80) == 0x00) largura = 1;
                else if ((c & 0xE0) == 0xC0) largura = 2;
                else if ((c & 0xF0) == 0xE0) largura = 3;
                else if ((c & 0xF8) == 0xF0) largura = 4;
                else return i;            // byte de continuação solto: corta aqui
                if (i + largura > s.size()) return i;   // caractere incompleto
                i += largura;
            }
            return i;
        };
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
            if (prox == eos || prox == fim_turno) {
                // ── QUEM DECIDIU O FIM: O MODELO OU O CÓDIGO? ─────────────
                //
                // MEDIDO 2026-12-02, ao investigar respostas cortadas no demo
                // ("A capital do Brasil é **Brasí"). A primeira suspeita foi
                // ruído numérico: um EOS vencendo o segundo colocado por 1e-3
                // seria o motor cortando a frase, não o modelo terminando.
                //
                // A margem existe para responder isso e fica: quando uma
                // resposta vier cortada de novo, esta linha diz na hora se o
                // modelo quis parar (margem grande) ou se dois tokens
                // empataram (margem ~0) — e o segundo caso é defeito nosso,
                // não do modelo. Sem ela, "veio cortado" e "o modelo parou"
                // são indistinguíveis no journal, e foi essa confusão que
                // fez o defeito do `FiltroRazao` parecer problema do modelo.
                //
                // O custo é uma passada nos logits, UMA vez por turno, no
                // token que encerra. O laço de decodificação não paga nada.
                int segundo = -1;
                float v1 = -3.4e38f, v2 = -3.4e38f;
                int i1 = -1;
                for (size_t k = 0; k < logits.size(); ++k) {
                    if (k == (size_t)prox) continue;
                    if (logits[k] > v1) { v2 = v1; segundo = i1; v1 = logits[k]; i1 = (int)k; }
                    else if (logits[k] > v2) { v2 = logits[k]; segundo = (int)k; }
                }
                const float v_eos = logits[(size_t)prox];
                const std::string fim_texto = bpe->decode(saida);
                std::fprintf(stderr,
                    "[eos] token %d em %d saida=%zu margem=%.4f (2o=%d, %.4f)"
                    " | texto='%s'\n",
                    prox, i, saida.size(), v_eos - v1, segundo, v1,
                    fim_texto.substr(fim_texto.size() > 60 ? fim_texto.size() - 60 : 0)
                        .c_str());
                std::fflush(stderr);
                // O MODELO PEDIU PARA PARAR. É este o caso que merece
                // `end_turn` — e, até 2026-12-02, era o único que o servidor
                // sabia reportar, mesmo quando não era o que tinha acontecido.
                motivo_parada = "end_turn";
                break;
            }
            saida.push_back(prox);
            if (ao_token != nullptr) {
                pendente += bpe->decode({prox});
                const size_t corte = comprimento_completo(pendente);
                if (corte > 0) {
                    const std::string pronto = pendente.substr(0, corte);
                    pendente.erase(0, corte);
                    (*ao_token)(pronto);
                }
            }
            logits = forward->step(prox);
            // O TETO É UM FIM, E NÃO É O MESMO FIM.
            //
            // O laço pode terminar de três maneiras: o modelo emitiu o token
            // de fim (acima), o cliente desconectou (acima), ou o contador
            // chegou ao teto. As duas primeiras já estão tratadas no ponto em
            // que acontecem; esta é a terceira, e ela precisa dizer o que é.
            //
            // Sem esta linha, `motivo_parada` ficava no padrão e um corte por
            // teto saía como `end_turn` — foi assim que uma resposta cortada
            // no meio de "Brasília" passou por resposta completa (§194).
            if (i + 1 >= teto) motivo_parada = "max_tokens";
        }
        // O RESTO SAI NO FIM, mesmo que incompleto: não há próximo token.
        if (ao_token != nullptr && !pendente.empty()) (*ao_token)(pendente);
        return bpe->decode(saida);
    }
};

// ---------------------------------------------------------------------------
// HTTP: o minimo para responder um POST com keep-alive.
// ---------------------------------------------------------------------------
std::string ler_requisicao(int fd, std::string* caminho, size_t* content_length,
                           std::string* cabecalhos = nullptr) {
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
    // O CABEÇALHO VAI PARA QUEM O PEDIR (§177: a rota do OCR). Sem isto, só
    // o `Content-Length` sobrevivia à leitura, e as dimensões da imagem
    // chegariam a lugar nenhum.
    if (cabecalhos != nullptr) *cabecalhos = cab;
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
    std::string cabecalhos;
    const std::string corpo = ler_requisicao(fd, &caminho, &len, &cabecalhos);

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
    // ── O TETO DO TEXTO NÃO SE APLICA À IMAGEM (§177.58) ─────────────────
    //
    // MEDIDO 2026-12-01: a rota `/v1/ocr` recebia **413 Payload Too Large**
    // para uma página A4 a 200 dpi — 1200x300 RGB são 1.080.000 bytes, e o
    // teto do texto é 512 KB.
    //
    // O teto existe para o TEXTO: um prompt de 512 KB derrubou o servidor por
    // causa do tokenizador quadrático (o comentário acima registra). Uma
    // imagem não passa pelo tokenizador — o pipeline do OCR a redimensiona e
    // a limita a 8 MP na própria rota. Aplicar-lhe o teto do texto é a
    // segunda vez que o mesmo número serve a dois propósitos e o segundo
    // sofre (a primeira foi o teto de extração de 64 KiB, §177).
    static const size_t kMaxImagemBytes = [] {
        const char* v = std::getenv("WINNEX_OCR_MAX_BYTES");
        const long n = v != nullptr ? std::atol(v) : 0;
        return n > 0 ? (size_t)n : (size_t)(32u << 20);
    }();
    const size_t teto_de_agora =
        (caminho == "/v1/ocr") ? kMaxImagemBytes : kMaxEntradaBytes;
    if (corpo.size() > teto_de_agora) {
        responder(fd, 413,
            "{\"error\":{\"message\":\"corpo de " + std::to_string(corpo.size()) +
                " bytes excede o teto de entrada (" +
                std::to_string(teto_de_agora) +
                "); anexe um documento menor ou divida-o\"}}");
        std::fprintf(stderr, "[sg-core] corpo recusado: %zu > %zu bytes\n",
                     corpo.size(), teto_de_agora);
        std::fflush(stderr);
        return;
    }

#ifdef WINNEX_COM_OCR_NATIVO
    // ── `/v1/ocr`: O PIPELINE NATIVO DO (§150), QUE NÃO TINHA ROTA ───────
    //
    // MEDIDO 2026-12-01: `ocr_nativo.cpp` tem 27 KB, 11 tensores e 9/9 linhas
    // medidas, os modelos estão em `~/winnex-models/ocria/`, e **nenhuma rota
    // o chamava** — `/v1/ocr` respondia 404 e o caminho do PDF sem texto
    // marcava "sem texto" para sempre.
    //
    // O efeito no produto: a pergunta "o que tem na página 87" funciona num
    // livro com camada de texto e é impossível num livro escaneado. É o G2 do
    // §177, e a peça estava pronta.
    //
    // O CORPO É BINÁRIO, e o formato é o mais simples que não mente: RGB cru,
    // 3 bytes por pixel, com as dimensões em cabeçalho. Um PNG/JPEG exigiria
    // um decodificador no motor, e o chamador (gateway) já tem um.
    if (caminho == "/v1/ocr") {
        winnex_nano::ConfigOcrNativo cfg = winnex_nano::config_ocr_nativo_do_ambiente();
        if (!winnex_nano::ocr_nativo_disponivel(cfg)) {
            responder(fd, 503,
                      "{\"error\":{\"message\":\"OCR nativo indisponivel: os .onnx "
                      "nao estao em WINNEX_OCRIA_DIR\"}}");
            return;
        }
        // Dimensões pelos cabeçalhos — e o produto delas tem de fechar com o
        // corpo, senão o pipeline lê fora do buffer.
        size_t largura = 0, altura = 0;
        auto cab = [&](const char* nome) -> long {
            char alvo[64];
            std::snprintf(alvo, sizeof(alvo), "%s: ", nome);
            const size_t p = cabecalhos.find(alvo);
            return p == std::string::npos ? 0 : std::atol(cabecalhos.c_str() + p + std::strlen(alvo));
        };
        largura = (size_t)cab("x-winnex-largura");
        altura = (size_t)cab("x-winnex-altura");
        if (largura == 0 || altura == 0 ||
            corpo.size() != largura * altura * 3) {
            responder(fd, 400,
                      "{\"error\":{\"message\":\"corpo tem de ser RGB cru: "
                      "largura x altura x 3 bytes, com x-winnex-largura e "
                      "x-winnex-altura\"}}");
            return;
        }
        // O TETO, porque o OCR é caro e um corpo de 32 MB vira minutos de
        // trabalho. 8 MP é folga sobre uma página A4 a 300 dpi (2480x3508).
        if (largura * altura > 8000000u) {
            responder(fd, 400, "{\"error\":{\"message\":\"imagem acima de 8 MP\"}}");
            return;
        }
        winnex_nano::ResultadoOcrNativo r = winnex_nano::ocr_nativo(
            cfg, reinterpret_cast<const unsigned char*>(corpo.data()),
            (int)largura, (int)altura);
        char num[64];
        std::snprintf(num, sizeof(num), "%.2f", r.latencia_ms);
        std::string j = "{\"ok\":";
        j += r.ok ? "true" : "false";
        j += ",\"texto\":\"" + json_escape(r.texto) + "\",\"linhas\":" +
             std::to_string(r.linhas) + ",\"caracteres\":" +
             std::to_string(r.caracteres) + ",\"confianca\":" +
             std::to_string(r.confianca) + ",\"latencia_ms\":" + num;
        if (!r.erro.empty()) j += ",\"erro\":\"" + json_escape(r.erro) + "\"";
        j += "}";
        std::fprintf(stderr, "[sg-core] ocr %zux%zu -> %d linhas, %d chars, %s ms"
                             " (rec=%d fallback=%d/%d)%s\n",
                     largura, altura, r.linhas, r.caracteres, num,
                     r.reconhecedores, r.linhas_fallback, r.linhas,
                     r.ok ? "" : " (FALHOU)");
        std::fflush(stderr);
        responder(fd, r.ok ? 200 : 422, j);
        return;
    }
#else
    // O OCR EXISTE E NÃO SERVE AINDA (§177.35). A rota responde com o
    // motivo em vez de 404: "não tenho" e "não funciona" são coisas
    // diferentes, e o cliente precisa saber qual das duas é.
    if (caminho == "/v1/ocr") {
        responder(fd, 503,
                  "{\"error\":{\"message\":\"OCR nativo compilado fora do motor: "
                  "o executor ONNX (onnx.cpp) nao compila nesta arvore\"}}");
        return;
    }
#endif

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
            // ── A ROTA GASTAVA METADE DO TEMPO AQUI, NO HOST (2026-12-02) ──
            //
            // MEDIDO com `sg_bench_encoder` (mesmo modelo, mesmos textos):
            //
            //     motor cru (`forward_hidden`)   1,41 ms/token
            //     rota HTTP /v1/embeddings       2,15 ms/token
            //     -> 0,74 ms/token = 52% de acréscimo SÓ para montar o JSON
            //
            // E o custo é aritmético: 1024 floats por vetor × 512 chunks de um
            // documento são **524.288 chamadas de `snprintf`**, cada uma com
            // um `dados += ` que pode realocar a string inteira. `snprintf`
            // com `%.8g` consulta o locale a cada chamada e custa ~200 ns;
            // 524 mil delas são ~105 ms por documento só de formatação, mais
            // a realocação geométrica do `std::string` por cima.
            //
            // DUAS CORREÇÕES, e nenhuma muda o BYTE da resposta:
            //   1. `reserve` com o tamanho máximo calculado — a string cresce
            //      uma vez, não log2(n) vezes;
            //   2. um `append` por valor, usando o COMPRIMENTO que o próprio
            //      `snprintf` devolve, em vez de `dados += num` (que faz
            //      `strlen` de novo em cada float).
            //
            // O formato continua `%.8g`: é contrato com o cliente, e é o que
            // o comentário abaixo justifica (8 casas é o que sobrevive ao
            // `float`). Trocar o formato economizaria mais e quebraria o
            // consumidor — o ganho certo não paga o risco errado.
            {
                // 16 chars cobrem "%.8g" de um float normalizado (-0.12345678
                // são 12; 16 dá folga para expoente). O resto é o esqueleto.
                const std::size_t dim0 =
                    motor->encoder->hidden_size();
                const std::size_t por_vetor = 48 + dim0 * 16 + 1;
                dados.reserve(entradas.size() * por_vetor + 64);
            }
            char num[32];
            for (std::size_t i = 0; i < entradas.size(); ++i) {
                const auto ids = motor->encoder_bpe->encode(entradas[i]);
                total_tokens += (long long)ids.size();
                const auto vetor = motor->encoder->forward_hidden(ids);
                if (i != 0) dados.push_back(',');
                dados += "{\"object\":\"embedding\",\"index\":";
                dados += std::to_string(i);
                dados += ",\"embedding\":[";
                for (std::size_t k = 0; k < vetor.size(); ++k) {
                    if (k != 0) dados.push_back(',');
                    // 8 casas: o vetor é L2-normalizado, e mais dígitos que
                    // isto não sobrevivem ao `float` que o modelo produz.
                    const int n = std::snprintf(num, sizeof(num), "%.8g", vetor[k]);
                    if (n > 0) dados.append(num, (std::size_t)n < sizeof(num)
                                                     ? (std::size_t)n
                                                     : sizeof(num) - 1);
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

    // ── `/v1/device`: O QUE A PLACA É E QUANTO TEM — POR OPENCL ─────────
    //
    // Para o painel de admin: RAM e VRAM em tempo real, e o nome do modelo
    // carregado. A VRAM é lida por `CL_DEVICE_GLOBAL_MEM_SIZE`, que é
    // obrigatório no padrão OpenCL.
    //
    // POR QUE NÃO `nvidia-smi`: o `sg-core` roda em qualquer dispositivo que
    // fale OpenCL — AMD, Intel, NVIDIA, ou `pocl` em CPU. Chamar `nvidia-smi`
    // funcionaria só na NVIDIA e devolveria vazio (ou erro) em todo o resto.
    // Um painel que mede zero numa AMD não é um painel: é uma armadilha, e
    // "0 de VRAM" é indistinguível de uma placa vazia.
    if (caminho == "/v1/device" || caminho == "/device") {
        const size_t total = motor->forward->device_total_bytes();
        const size_t livre = motor->forward->device_free_bytes();
        const std::string nome = motor->forward->device_name();
        // `livre` = 0 significa "o driver não informa", e vai como `null` em
        // vez de 0 para o painel poder dizer "desconhecido" em vez de mentir.
        std::string livre_json = livre > 0 ? std::to_string(livre) : "null";
        const size_t em_uso = motor->forward->device_bytes_in_use();
        // ── POR QUE O CONTEXTO UTIL NAO E' O DECLARADO (MEDIDO 2026-12-09) ──
        //
        // `/v1/device` devolvia `contexto_tokens: 22203` ao lado de
        // `contexto_declarado: 262144`, e nada dizia POR QUE os dois diferem.
        // Um numero menor que o outro, sem causa escrita, e' exatamente a
        // classe de defeito que esta arvore persegue: o leitor nao sabe se o
        // 262144 e' um teto de arquitetura que nunca sera alcancado, ou se
        // algo esta' errado.
        //
        // A causa e' fisica e calculavel: cada posicao de contexto custa
        // `2 x camadas x (nkv*hd) x 4 B` de KV. No Qwen3-4B sao 288 KB por
        // posicao; 262144 posicoes custariam 75,5 GB de VRAM, que a placa nao
        // tem. O que cabe e' o que a conta der, e o MENOR entre "cabe na
        // placa" e "o modelo declara" e' o limite real.
        //
        // Os tres campos abaixo tornam a conta auditavel em vez de implicita:
        // o teto do KV, o custo por posicao, e qual das duas fronteiras venceu.
        const int kv_cabem = motor->forward->kv_positions_que_cabem();
        const int declarado = motor->forward->max_context();
        const int util = std::min(declarado, std::max(1, kv_cabem));
        const auto& cf = motor->forward->config();
        const long long kv_por_posicao =
            2LL * (long long)cf.num_hidden_layers *
            (long long)(cf.head_dim * cf.num_key_value_heads) *
            (long long)sizeof(float);
        // Qual fronteira manda. `kv` = a placa; `declarado` = o config.json.
        const char* limite = (kv_cabem > 0 && kv_cabem < declarado)
                                 ? "kv_na_placa" : "declarado_pelo_modelo";
        responder(fd, 200,
                  "{\"ok\":true,"
                  "\"dispositivo\":\"" + json_escape(nome) + "\","
                  "\"modo\":\"" + json_escape(motor->forward->weight_mode()) + "\","
                  "\"memoria_total_bytes\":" + std::to_string(total) + ","
                  "\"memoria_livre_bytes\":" + livre_json + ","
                  // CONTABILIZADO, não perguntado ao driver. É o que torna a
                  // barra de VRAM possível na NVIDIA, que não informa o livre.
                  "\"memoria_em_uso_bytes\":" + std::to_string(em_uso) + ","
                  "\"contexto_tokens\":" + std::to_string(util) + ","
                  // A CONTA, EXPLICITA: o teto do KV, quanto custa cada
                  // posicao, e qual das duas fronteiras venceu.
                  "\"contexto_limitado_por\":\"" + limite + "\","
                  "\"contexto_kv_cabem\":" + std::to_string(kv_cabem) + ","
                  "\"kv_bytes_por_posicao\":" + std::to_string(kv_por_posicao) + ","
                  "\"contexto_declarado\":" +
                      std::to_string(motor->forward->max_context()) + "}");
        return;
    }

    if (caminho == "/health") {
        // ── O MODO `--so-encoder` NÃO TEM `forward`, E ISSO NÃO É ERRO ────
        //
        // MEDIDO 2026-12-10: `sg-core --so-encoder` carregava o encoder
        // (hidden 1024), anunciava "ouvindo em .../v1" e morria com SEGV no
        // primeiro `GET /health`. A causa: esta rota desreferencia
        // `motor->forward`, que é NULO nesse modo — o processo existe só
        // para embedar e não carrega modelo de conversa, por desenho.
        //
        // O sintoma enganava: o log dizia "ouvindo" e o cliente recebia
        // "Empty reply from server". Um serviço que anuncia estar no ar e cai
        // na primeira sonda de saúde é pior que um que não sobe.
        if (!motor->forward) {
            responder(fd, 200,
                      std::string("{\"status\":\"ok\",\"modo\":\"so-encoder\","
                                  "\"encoder\":") +
                          (motor->encoder ? "true" : "false") + "}");
            return;
        }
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

    // ── `tools[]` ENTRA NO PROMPT, NO FORMATO DO QWEN3 (2026-12-11) ──────
    //
    // O que este servidor fazia antes: lia `messages` e `system`, ignorava
    // `tools` e devolvia texto. Para um chat isso basta. Para um AGENTE, nao:
    // o `winnex-code` manda as ferramentas no corpo e so executa se receber
    // `tool_calls` de volta — sem isso ele responde "arquivo criado" e nao
    // cria arquivo nenhum, porque a camada de ferramentas nunca foi chamada.
    //
    // MEDIDO 2026-12-11, contra este proprio motor: `prompt_tokens=14` com e
    // sem uma lista de ferramentas de ~80 tokens. O `tools[]` era descartado
    // em silencio — HTTP 200, `tool_calls: null`, e o agente sem o que fazer.
    //
    // O formato abaixo nao foi inventado: foi lido da saida do modelo. Com a
    // definicao de `Write` em `<tools>` e a instrucao de resposta, o
    // qwen3-4b devolve exatamente
    //
    //   <tool_call>{"name":"Write","arguments":{"path":...}}</tool_call>
    //
    // e NAO devolve isso quando a definicao entra no lugar errado — na
    // primeira tentativa o modelo ecoou a definicao misturada com os
    // argumentos. O parser abaixo aceita SO o formato medido; o que nao casar
    // continua sendo texto, que e' o comportamento seguro.
    size_t tools_inicio = 0, tools_fim = 0;
    const bool tem_tools = valor_de(corpo, "tools", &tools_inicio, &tools_fim);
    if (tem_tools) {
        const std::string bloco = corpo.substr(tools_inicio, tools_fim - tools_inicio);
        std::string bloco_sistema =
            "# Tools\n\nYou have access to the following functions:\n\n<tools>\n" +
            bloco +
            "\n</tools>\n\n"
            "If you choose to call a function ONLY reply in the following format "
            "with NO suffix:\n<tool_call>\n"
            "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
            "</tool_call>\n";
        prompt += "<|im_start|>system\n" + bloco_sistema + "<|im_end|>\n";
        tem_system = true;
        chars_system += bloco_sistema.size();
    }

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
    // ── A SESSÃO DO CHAMADOR, E ELA É O QUE SALVA O CACHE DE PREFIXO ────
    //
    // MEDIDO 2026-11-30: `prefixo_` era uma variável do PROCESSO, então todo
    // cliente sobrescrevia o prefixo do anterior. O observador e o visitante
    // falam com o mesmo `sg-core`: alternar entre eles custava o prefill
    // inteiro dos dois, e o `cached_tokens` oscilava entre 1595 e 0.
    //
    // A chave vem do corpo (`session_id`) ou do cabeçalho `x-session-id`. O
    // corpo é o caminho do agente; o cabeçalho serve a um cliente simples que
    // não quer mexer no corpo do formato OpenAI, onde `session_id` não existe.
    //
    // Ausente = sessão default = o comportamento anterior. Nenhum cliente
    // precisa mudar para o servidor ficar correto; quem se identificar ganha.
    std::string sessao = ler_texto(corpo, "session_id", std::string());
    if (sessao.empty()) sessao = ler_texto(corpo, "sessionId", std::string());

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
    // ── SEM PLACA, O PISO NÃO É UM TETO (MEDIDO 2026-12-11) ───────────────
    //
    // A linha era `cabe_no_device > 0 ? cabe_no_device : piso_medido`, e o
    // efeito foi medido quando a pilha Docker subiu sem GPU:
    //
    //   prompt de 3.210 tokens -> 400 "excede o que a placa comporta (3072)"
    //
    // O `grep no log` do agente mostra por que isso importa: o prompt dele —
    // fundação, esquema das ferramentas, memória — tem 3.195 tokens. O motor
    // recusava TODA pergunta por 123 tokens.
    //
    // A causa: em modo `cpu`, `kv_positions_que_cabem()` devolve 0
    // (forward.cpp:3745, "não há placa"). O teto virava a constante
    // `piso_medido`, QUE É UM PISO — o valor para "nenhuma das duas fronteiras
    // respondeu". E o `cabe_no_host` não o corrigia, porque a condição abaixo
    // só o aplica quando ele é MENOR.
    //
    // Um piso promovido a teto é um limite inventado: nesta máquina o host
    // responde ~79.872 posições, oito vezes a constante, e a metade disso
    // seria recusada com a memória sobrando.
    //
    // A regra nova: quem responde é o menor entre os que RESPONDERAM. A
    // constante fica só para o caso em que nenhum dos dois respondeu.
    int teto_de_memoria = cabe_no_device > 0 ? cabe_no_device : 0;
    if (cabe_no_host > 0 && (teto_de_memoria == 0 || cabe_no_host < teto_de_memoria)) {
        teto_de_memoria = cabe_no_host;
    }
    if (teto_de_memoria <= 0) teto_de_memoria = piso_medido;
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
        // ── O RACIOCÍNIO NÃO CHEGA AO CLIENTE, E ISSO É NO FLUXO ────────
        //
        // MEDIDO 2026-11-30: o WebWorld-8B gasta 70% dos tokens gerados dentro
        // de `<think>`. O caminho SSE emite cada pedaço CONFORME ELE SAI, então
        // um corte no fim chegaria tarde — o visitante já teria lido o
        // raciocínio. O filtro roda aqui, um pedaço de cada vez.
        //
        // As marcas vêm do MODELO (`marca_razao_*`), nunca do código: o 4B não
        // declara nenhuma e o filtro é passagem direta.
        winnex_nano::FiltroRazao filtro(motor->forward->marca_razao_abre(),
                                        motor->forward->marca_razao_fecha());
        std::function<void(const std::string&)> emitir =
            [&](const std::string& bruto) {
                const std::string peca = filtro.filtrar(bruto);
                if (peca.empty()) return;   // ainda dentro do raciocínio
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
            texto = motor->gerar(ids, pedido, &emitir, &cliente_foi_embora, sessao);
            // ── O QUE FICOU RETIDO SAI AGORA ────────────────────────────
            //
            // O filtro segura um sufixo que pode ser o começo da marca
            // partido entre tokens. No fim da geração não há próximo pedaço:
            // `finalizar()` devolve o que era texto legítimo e descarta o que
            // estava dentro do raciocínio.
            //
            // ── E NÃO PODE PASSAR PELO `filtrar()` DE NOVO (§194) ───────
            //
            // MEDIDO 2026-12-02: a primeira correção foi `emitir(resto)`, e
            // o fim da resposta continuou sumindo. `resto` é o que
            // `finalizar()` JÁ devolveu, isto é, texto filtrado e pronto
            // para o cliente. Passá-lo por `emitir()` chama `filtrar()` de
            // novo, que RETÉM os mesmos `abre_.size()-1` bytes — agora para
            // um "próximo pedaço" que não existe mais, porque `finalizar()`
            // já foi chamado.
            //
            //   finalizar()      -> "ília."            (6 bytes)
            //   filtrar("ília.") -> ""  (retém os 6)
            //
            // O evento `content_block_delta` tem de sair direto. Daí o
            // `evento(...)` explícito abaixo, em vez de `emitir(resto)`.
            const std::string resto = filtro.finalizar();
            if (!resto.empty()) {
                ja_enviou = true;
                geracao_comecou.store(true);
                ultimo_token_ms.store(agora_ms());
                evento("content_block_delta",
                       "{\"type\":\"content_block_delta\",\"index\":0,"
                       "\"delta\":{\"type\":\"text_delta\",\"text\":\"" +
                           json_escape(resto) + "\"}}");
            }
            // O `texto` inteiro também sai filtrado: é ele que vai para o
            // `usage` e para o que o chamador guarda. Sem isto, o raciocínio
            // continuaria entrando no histórico do turno seguinte — que é o
            // custo de 70% que o filtro existe para evitar.
            //
            // ── SEM `finalizar()` AQUI, O FIM DA RESPOSTA SE PERDIA ─────
            //
            // MEDIDO 2026-12-02, no demo público e depois no motor cru:
            //
            //   [eos] ... texto='A capital do Brasil é Brasília.'   <- 32 bytes
            //   [texto] apos filtro: 27 bytes | fim='A capital do Brasil é Bras'
            //
            // A resposta chegava ao visitante cortada em "Brasí" (o caso
            // relatado), e `completion_tokens` contava 6 em vez de 8. O
            // `stop_reason` dizia `end_turn`, então nada no registro acusava
            // um corte — o turno parecia ter terminado normalmente.
            //
            // O `filtrar` RETÉM um sufixo: os últimos `abre_.size() - 1` bytes
            // podem ser o começo de uma marca partida entre dois pedaços. No
            // 4B as marcas são `<think>`/`</think>`, então a retenção é de 6
            // bytes — e "ília." mede exatamente 6. Sem `finalizar()`, esses
            // bytes nunca voltam: `filtrar` guarda para um "próximo pedaço"
            // que não existe, porque o texto inteiro é passado de uma vez.
            //
            // O caminho de corpo único (não-stream, logo abaixo) sempre teve
            // `+ f.finalizar()`; este não tinha. É o MESMO filtro usado de
            // duas maneiras, e a diferença de uma chamada custou o final de
            // toda resposta em fluxo.
            winnex_nano::FiltroRazao ftexto(motor->forward->marca_razao_abre(),
                                            motor->forward->marca_razao_fecha());
            //
            // ── A ORDEM DOS OPERANDOS NÃO É ESPECIFICADA EM C++ ─────────
            //
            // MEDIDO 2026-12-02 (`g++ -std=c++17`, esta máquina):
            //
            //   std::string limpo = f.filtrar(t) + f.finalizar();
            //   -> 27 bytes     (perde "ília.")
            //
            //   std::string a = f.filtrar(t);
            //   std::string limpo = a + f.finalizar();
            //   -> 33 bytes     (correto)
            //
            // `filtrar` e `finalizar` são ambos chamadas de função, e a ordem
            // em que os dois operandos de `+` são avaliados é NÃO ESPECIFICADA
            // (C++17 [expr.add]/[intro.execution]). O g++ avalia da DIREITA
            // para a esquerda aqui: `finalizar()` roda primeiro, sobre um
            // buffer ainda vazio, devolve `""`, e só depois `filtrar()` retém
            // o sufixo para um "próximo pedaço" que nunca existirá.
            //
            // Escrever as duas chamadas em instruções separadas elimina a
            // questão: não há ordem a especificar quando a sequência é o
            // próprio texto do programa.
            std::string filtrado = ftexto.filtrar(texto);
            texto = filtrado + ftexto.finalizar();
            if (filtro.viu_razao()) {
                std::fprintf(stderr,
                    "[sg-core] raciocinio removido: %zu chars (marca %s do modelo)\n",
                    filtro.descartados(), motor->forward->marca_razao_abre().c_str());
                std::fflush(stderr);
            }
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
               "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" +
                   json_escape(motor->motivo_parada) + "\","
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
        // ── KERNEL × ESPERA, SEPARADOS (2026-12-02) ──────────────────────
        //
        // `profiling_attn_ms` é a soma dos eventos de profiling dos kernels de
        // atenção — o tempo DENTRO do device. O `[decode]` relata `attn=` por
        // camada, que inclui as esperas em volta e não distingue as duas
        // coisas. A diferença entre os dois números é o que se pode atacar com
        // fila; o número do device é o que exige kernel.
        if (motor->forward && motor->forward->profiling_attn_calls() > 0) {
            const int n = motor->forward->profiling_attn_calls();
            std::fprintf(stderr,
                "[sg-core] atencao no device: %.1f ms em %d chamadas "
                "(%.3f ms por camada); o resto do `attn=` e' espera\n",
                motor->forward->profiling_attn_ms(), n,
                motor->forward->profiling_attn_ms() / n);
        }
        motor->forward->relatar_fallback();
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
        texto = motor->gerar(ids, pedido, nullptr, nullptr, sessao);
        // ── O CORPO ÚNICO TAMBÉM, E É O CAMINHO DO AGENTE ───────────────
        //
        // O agente (`winnex-code`) usa `stream: false` em quase tudo. Aqui não
        // há fluxo para filtrar — o texto chega inteiro e a marca é removida
        // de uma vez. É o mesmo filtro, com o mesmo `finalizar` implícito pela
        // chamada única.
        //
        // Sem isto, os 70% de raciocínio do 8B entrariam no histórico de cada
        // ida-e-volta e o prefill pagaria por eles 40 vezes por turno.
        {
            winnex_nano::FiltroRazao f(motor->forward->marca_razao_abre(),
                                       motor->forward->marca_razao_fecha());
            // ── DUAS INSTRUÇÕES, NÃO UMA (§194) ─────────────────────────
            //
            // `f.filtrar(texto) + f.finalizar()` numa expressão só perdia o
            // fim de TODA resposta: a ordem dos operandos de `+` é não
            // especificada, e o g++ avalia da direita para a esquerda —
            // `finalizar()` sobre o buffer vazio, `filtrar()` depois. Medido
            // aqui: 27 bytes na forma de uma expressão, 33 na de duas.
            std::string filtrado = f.filtrar(texto);
            std::string limpo = filtrado + f.finalizar();
            if (f.viu_razao()) {
                std::fprintf(stderr,
                    "[sg-core] raciocinio removido: %zu chars (marca %s do modelo)\n",
                    f.descartados(), motor->forward->marca_razao_abre().c_str());
                std::fflush(stderr);
            }
            texto = std::move(limpo);
        }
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
            "\"stop_reason\":\"" + json_escape(motor->motivo_parada) + "\","
            "\"stop_sequence\":null," + uso_a + "}";
    } else {
        // `finish_reason` É O NOME OPENAI DO MESMO MOTIVO. `"length"` quando o
        // teto de tokens encerrou a geração, `"stop"` quando o modelo emitiu o
        // token de fim. Antes era `"stop"` sempre, e um corte por teto se
        // apresentava como resposta completa (§194).
        std::string fim_openai =
            motor->motivo_parada == "max_tokens" ? "length" : "stop";

        // ── `<tool_call>` VIRA `tool_calls` NO CORPO OPENAI (2026-12-11) ──
        //
        // O formato medido do qwen3-4b e':
        //
        //   <tool_call>{"name":"Write","arguments":{"path":"a","content":"b"}}
        //   </tool_call>
        //
        // e o `openai_wire.cpp` do agente le `choices[0].message.tool_calls[]`
        // com `function.name` e `function.arguments` (STRING, nao objeto — e'
        // o que o padrao OpenAI define e o que o agente faz `json.loads`).
        //
        // A REGRA DE SEGURANCA: se o bloco nao aparecer, ou aparecer sem
        // `name`, a resposta continua sendo texto puro. Um parser que
        // adivinhasse aqui transformaria uma resposta legitima em chamada de
        // ferramenta errada — e o agente executaria a coisa errada.
        std::string tool_calls_json;
        if (tem_tools) {
            const std::size_t abre = texto.find("<tool_call>");
            const std::size_t fecha = texto.find("</tool_call>");
            if (abre != std::string::npos && fecha != std::string::npos && fecha > abre) {
                const std::string dentro =
                    texto.substr(abre + 11, fecha - abre - 11);
                const std::size_t n = dentro.find("\"name\"");
                const std::size_t a = dentro.find("\"arguments\"");
                if (n != std::string::npos && a != std::string::npos) {
                    // O `arguments` e' um OBJETO no texto do modelo e tem de
                    // sair como STRING no corpo OpenAI. Copiar o objeto cru
                    // daria `tool_calls` que o agente le como dicionario e
                    // depois tenta `json.loads` num dict.
                    std::size_t obj_i = dentro.find('{', a + 11);
                    std::string args;
                    if (obj_i != std::string::npos) {
                        int fundura = 0;
                        for (std::size_t k = obj_i; k < dentro.size(); ++k) {
                            const char c = dentro[k];
                            if (c == '{') ++fundura;
                            args += c;
                            if (c == '}') {
                                if (--fundura == 0) break;
                            }
                        }
                    }
                    // O nome vai entre aspas, depois de `"name":`.
                    std::string nome;
                    {
                        std::size_t q = dentro.find('"', n + 6);
                        if (q != std::string::npos) {
                            const std::size_t q2 = dentro.find('"', q + 1);
                            if (q2 != std::string::npos) {
                                nome = dentro.substr(q + 1, q2 - q - 1);
                            }
                        }
                    }
                    if (!nome.empty()) {
                        tool_calls_json =
                            "\"tool_calls\":[{\"id\":\"call_sgcore\",\"type\":\"function\","
                            "\"function\":{\"name\":\"" + json_escape(nome) +
                            "\",\"arguments\":\"" + json_escape(args) + "\"}}]";
                        fim_openai = "tool_calls";
                        // O texto que o agente ve e' vazio quando ha' chamada:
                        // o bloco `<tool_call>` nao e' conteudo para o usuario,
                        // e devolve-lo junto faria o agente exibir o JSON.
                        texto.clear();
                        std::fprintf(stderr,
                            "[sg-core] tool_call: %s (%zu bytes de argumentos)\n",
                            nome.c_str(), args.size());
                        std::fflush(stderr);
                    }
                }
            }
        }
        // O `tool_calls` SÓ APARECE QUANDO EXISTE. Um array vazio é um valor
        // que o leitor pode interpretar como "o modelo decidiu não usar
        // ferramenta"; a ausência do campo é a mesma coisa, sem inventar
        // semântica que o padrão não define.
        const std::string membros =
            "\"message\":{\"role\":\"assistant\",\"content\":\"" +
            json_escape(texto) + "\"" +
            (tool_calls_json.empty() ? std::string() : "," + tool_calls_json) + "}";
        j = "{\"id\":\"sgcore\",\"object\":\"chat.completion\",\"created\":0,"
            "\"model\":\"" + json_escape(nome_modelo) + "\","
            "\"choices\":[{\"index\":0," + membros +
            ",\"finish_reason\":\"" + fim_openai + "\"}]," +
            uso + "}";
    }
    std::fprintf(stderr, "[sg-core] %.1fs  prompt=%zu tok  saida=%zu tok\n", segundos,
                 ids.size(), saida_ids.size());
    // ── O ESTADO DO MOTOR VAI PARA O LOG A CADA TURNO ────────────────────
    //
    // MEDIDO 2026-11-30: o `lm_head` passou o dia na CPU e o log não dizia
    // nada. O tempo do turno estava lá, mas "lento" não diz ONDE. Uma linha
    // por turno custa um `fprintf` e responde a pergunta de imediato.
    motor->forward->relatar_fallback();
    std::fflush(stderr);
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

// ═══════════════════════════════════════════════════════════════════════════
// A CONFIGURAÇÃO DO MOTOR, FORA DO CÓDIGO
//
// Pedido do dono da árvore: *"o sistema deve ser mais parametrável e ter mais
// linhas de comando para troca de modelos e mudanças de configurações, evitar
// hardcoding"*.
//
// Antes disto, trocar o modelo exigia editar a unit do systemd; a reserva de
// VRAM era lida em DOIS lugares com padrões diferentes (2700 num, 1024 no
// outro); e o teto de contexto era calculado no meio do `atender`. Nenhum
// lugar dizia quais parâmetros existiam. Um operador não conseguia responder
// "o que este serviço aceita?" sem ler 2000 linhas.
//
// A regra que o §134.5 já tinha provado para a ARQUITETURA vale para a
// OPERAÇÃO: nada que descreva o ambiente entra no código. Modelo, placa,
// contexto, teto e marca de raciocínio são ambiente.
//
// ── A PRECEDÊNCIA, E ELA É A ORDEM DE APLICAÇÃO ────────────────────────────
//
//     arquivo  <  ambiente  <  linha de comando
//
// Cada campo é aplicado nessa ordem, então o último a escrever vence. Aplicar
// na ordem inversa faria a flag ser sobrescrita pelo arquivo, e o sintoma
// ("a flag não funciona") é o mais caro de diagnosticar porque a flag está
// certa.
//
// ── O QUE NÃO VEM PARA CÁ ──────────────────────────────────────────────────
//
// Números de ARQUITETURA (hidden_size, camadas, head_dim). São do modelo, vêm
// do `config.json` do checkpoint, e duplicá-los aqui criaria dois lugares para
// o mesmo fato.
// ═══════════════════════════════════════════════════════════════════════════
struct Configuracao {
    std::string diretorio;          // o checkpoint
    std::string bind = "10.100.0.1";
    int porta = 30001;
    int reserva_mb = 2700;          // folga para os outros processos da placa
    int contexto_max = 0;           // 0 = o motor calcula pelo que cabe
    int reserva_turno = 2048;       // reserva de host por turno
    int max_saida = 0;              // 0 = sem teto além do contexto
    std::string dtype = "auto";     // auto | f32 | bf16
    std::string modo_pesos = "auto";// auto | device | stream
    // -1 = ninguém decidiu; vale o que `WINNEX_PHASE_TIMERS` já disser.
    // 0/1 = desligado/ligado, e a decisão vence o ambiente. Era `bool = true`
    // e o valor `true` não ligava nada — ver o comentário em `main`.
    int medir_fases = -1;
    std::string marca_razao_abre;   // vazio = passagem direta
    std::string marca_razao_fecha;
    bool ajuda = false;
    std::string origem;             // o arquivo aplicado, para o log

    static std::string caminho_padrao() {
        // O diretório de instalação primeiro, o de trabalho depois: quem roda a
        // partir de `build/` (o caso dos testes) acha o arquivo do repositório.
        static const char* kCandidatos[] = {
            "/etc/winnex/sg-core.conf",
            "config/sg-core.conf",
            "../config/sg-core.conf",
        };
        for (const char* c : kCandidatos) {
            std::ifstream f(c);
            if (f) return c;
        }
        return std::string();
    }

    //: Lê `chave = valor`. Comentários com `#`. Ignora linha malformada em vez
    //: de abortar: um arquivo de configuração com um erro de digitação não
    //: pode impedir o serviço de subir, e o log diz o que foi ignorado.
    void carregar_arquivo(const std::string& caminho) {
        if (caminho.empty()) return;
        std::ifstream f(caminho);
        if (!f) return;
        origem = caminho;
        std::string linha;
        while (std::getline(f, linha)) {
            const std::size_t h = linha.find('#');
            if (h != std::string::npos) linha.erase(h);
            const std::size_t eq = linha.find('=');
            if (eq == std::string::npos) continue;
            std::string chave = aparar(linha.substr(0, eq));
            std::string valor = aparar(linha.substr(eq + 1));
            if (chave.empty()) continue;
            aplicar(chave, valor);
        }
    }

    static std::string aparar(std::string v) {
        const auto esp = [](unsigned char c) { return std::isspace(c) != 0; };
        while (!v.empty() && esp((unsigned char)v.front())) v.erase(v.begin());
        while (!v.empty() && esp((unsigned char)v.back())) v.pop_back();
        return v;
    }

    //: O ÚNICO lugar que sabe o nome de um parâmetro. O arquivo, o ambiente e
    //: a CLI passam todos por aqui — três parsers para as mesmas chaves é como
    //: se cria a divergência que esta configuração existe para evitar.
    void aplicar(const std::string& chave, const std::string& valor) {
        if (chave == "diretorio" || chave == "modelo") { diretorio = valor; return; }
        if (chave == "bind") { bind = valor; return; }
        if (chave == "marca_razao_abre") { marca_razao_abre = valor; return; }
        if (chave == "marca_razao_fecha") { marca_razao_fecha = valor; return; }
        if (chave == "dtype") { dtype = valor; return; }
        if (chave == "modo_pesos") { modo_pesos = valor; return; }
        if (chave == "porta") { porta = std::atoi(valor.c_str()); return; }
        if (chave == "reserva_mb") { reserva_mb = std::atoi(valor.c_str()); return; }
        if (chave == "contexto_max") { contexto_max = std::atoi(valor.c_str()); return; }
        if (chave == "reserva_turno") { reserva_turno = std::atoi(valor.c_str()); return; }
        if (chave == "max_saida") { max_saida = std::atoi(valor.c_str()); return; }
        if (chave == "medir_fases") { medir_fases = valor != "0" ? 1 : 0; return; }
        std::fprintf(stderr, "[sg-core] config: chave desconhecida '%s' ignorada\n",
                     chave.c_str());
    }

    //: As variáveis que a árvore já usava continuam valendo. Uma unit do
    //: systemd ajusta UM parâmetro por ambiente sem copiar o arquivo inteiro —
    //: e as units em produção já têm `WINNEX_GPU_RESERVA_MB`.
    void aplicar_ambiente() {
        auto env = [](const char* nome) -> const char* { return std::getenv(nome); };
        if (const char* v = env("WINNEX_GPU_RESERVA_MB")) aplicar("reserva_mb", v);
        if (const char* v = env("WINNEX_CONTEXTO_MAX")) aplicar("contexto_max", v);
        if (const char* v = env("WINNEX_RESERVA_TURNO")) aplicar("reserva_turno", v);
        if (const char* v = env("WINNEX_MAX_SAIDA_TOKENS")) aplicar("max_saida", v);
        if (const char* v = env("WINNEX_GPU_DTYPE")) aplicar("dtype", v);
        if (const char* v = env("WINNEX_WEIGHT_MODE")) aplicar("modo_pesos", v);
        if (const char* v = env("WINNEX_MODELO")) aplicar("diretorio", v);
        if (const char* v = env("SG_CORE_BIND")) aplicar("bind", v);
        // A PORTA PELO AMBIENTE, que faltava junto com o `--port` morto.
        //
        // MEDIDO 2026-12-05: nem `--port` nem `SG_CORE_PORT` chegavam ao
        // `servir()` — a única forma de escolher a porta era editar o padrão
        // no código-fonte. `bind` sempre teve a variável dele; a porta não.
        // É o que impede subir uma segunda instância (um A/B, um encoder
        // separado) sem parar a produção.
        if (const char* v = env("SG_CORE_PORT")) aplicar("porta", v);
        if (const char* v = env("WINNEX_MARCA_RAZAO")) {
            aplicar("marca_razao_abre", v);
            if (marca_razao_fecha.empty() && v[0] == '<')
                marca_razao_fecha = "</" + std::string(v).substr(1);
        }
        if (const char* v = env("WINNEX_MEDIR_FASES")) aplicar("medir_fases", v);
    }

    //: A CLI vence tudo, e é a que o operador digita. `--ajuda` lista o que
    //: existe — sem isso, "quais parâmetros este serviço aceita?" só se
    //: responde lendo o código.
    void aplicar_cli(int argc, char** argv, int* porta_out, bool* gpu,
                     bool* so_encoder, std::string* modelo_dir) {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            const bool tem_valor = (i + 1 < argc);
            if (a == "--config") { if (tem_valor) ++i; continue; }  // já lido
            if (a == "--ajuda" || a == "-h") { ajuda = true; continue; }
            if (a == "--port" && tem_valor) { aplicar("porta", argv[++i]); continue; }
            if (a == "--model" && tem_valor) { *modelo_dir = argv[++i]; continue; }
            if (a == "--modelo" && tem_valor) { *modelo_dir = argv[++i]; continue; }
            if (a == "--bind" && tem_valor) { aplicar("bind", argv[++i]); continue; }
            if (a == "--cpu") { *gpu = false; continue; }
            // ── `--so-encoder` TEM VALOR OPCIONAL, E O PARSER DAS DUAS
            //    PASSADAS PRECISA SABER DISSO (corrigido 2026-12-10)
            //
            // MEDIDO: `sg-core --so-encoder --bind 127.0.0.1 --port 31999`
            // tentava abrir `127.0.0.1/config.json`. O `--so-encoder` nao
            // estava na lista `kComValor` de NENHUM dos dois loops de
            // argumentos, entao o `--bind` era pulado como flag (sem
            // consumir o valor) e `127.0.0.1` virava o diretorio posicional
            // do modelo. Tres sintomas, uma causa:
            //   · o modelo virava o IP;
            //   · a porta e o bind do `--so-encoder` eram ignorados;
            //   · `WINNEX_EMBED_MODELO` era sobrescrito pelo posicional.
            //
            // Ele consome o proximo argumento SO' quando ele nao comeca com
            // `--`: e' o diretorio do encoder, forma que o bloco de
            // resolucao logo abaixo ja' documentava.
            if (a == "--so-encoder") {
                *so_encoder = true;
                if (tem_valor && i + 1 < argc &&
                    std::string(argv[i + 1]).rfind("--", 0) != 0) {
                    ++i;
                    *modelo_dir = argv[i];
                }
                continue;
            }
            if (a == "--contexto" && tem_valor) { aplicar("contexto_max", argv[++i]); continue; }
            if (a == "--reserva-mb" && tem_valor) { aplicar("reserva_mb", argv[++i]); continue; }
            if (a == "--reserva-turno" && tem_valor) { aplicar("reserva_turno", argv[++i]); continue; }
            if (a == "--max-saida" && tem_valor) { aplicar("max_saida", argv[++i]); continue; }
            if (a == "--dtype" && tem_valor) { aplicar("dtype", argv[++i]); continue; }
            if (a == "--modo-pesos" && tem_valor) { aplicar("modo_pesos", argv[++i]); continue; }
            if (a == "--marca-razao" && tem_valor) {
                // `'<reason>'` ou `'<reason>,</reason>'`
                const std::string v = argv[++i];
                const std::size_t virgula = v.find(',');
                if (virgula == std::string::npos) {
                    aplicar("marca_razao_abre", v);
                    aplicar("marca_razao_fecha", v[0] == '<' ? "</" + v.substr(1) : v);
                } else {
                    aplicar("marca_razao_abre", v.substr(0, virgula));
                    aplicar("marca_razao_fecha", v.substr(virgula + 1));
                }
                continue;
            }
            if (a == "--sem-filtro-razao") { marca_razao_abre.clear(); marca_razao_fecha.clear(); continue; }
            if (a == "--medir-fases") { medir_fases = 1; continue; }
            if (a == "--sem-medir-fases") { medir_fases = 0; continue; }
        }
        // ── `--port` NUNCA CHEGAVA AO `servir()` (MEDIDO 2026-12-05) ──────
        //
        // O `entrada(argv[++i])` acima escrevia em `conf.porta`, e o
        // `servir(motor, modelo, porta)` recebia a variável LOCAL do main —
        // que só tinha o valor padrão (30001) ou o da variável de ambiente
        // `SG_CORE_PORT` (que nem é lida em `aplicar_ambiente`).
        //
        // O `(void)porta_out;` era a assinatura do defeito, e ele estava
        // escrito aqui como se fosse intencional: o parâmetro existia para
        // "não avisar de não usado", e nada o preenchia. Tentar subir uma
        // segunda instância numa porta separada dava colisão de bind — e o
        // sintoma (EADDRINUSE, ou o processo morrendo em silêncio) não diz
        // "a flag está morta".
        //
        // A CLI vence o ambiente, e é o que o comentário de `aplicar_cli`
        // promete. Devolver o valor é o que faz a promessa valer.
        if (porta_out != nullptr) *porta_out = porta;
    }
};

//: A configuração ativa, para o resto do arquivo. Um `struct` global em vez de
//: passar por parâmetro em vinte funções: o valor é único por processo, como a
//: configuração de um modelo.
static Configuracao& g_conf() {
    static Configuracao c;
    return c;
}

static void imprimir_ajuda(const char* prog) {
    std::printf(
        "uso: %s [modelo] [opcoes]\n\n"
        "  O diretorio do modelo tambem pode vir do arquivo de configuracao\n"
        "  ou de WINNEX_MODELO. Precedencia: CLI > ambiente > arquivo.\n\n"
        "  --config <arq>        arquivo de configuracao (padrao: config/sg-core.conf)\n"
        "  --model <dir>         diretorio do checkpoint\n"
        "  --port <n>            porta (padrao 30001)\n"
        "  --bind <ip>           endereco de escuta\n"
        "  --cpu                 nao usar OpenCL\n"
        "  --so-encoder          subir so o modelo de embedding\n"
        "  --contexto <n>        teto de contexto em posicoes (0 = pelo que cabe)\n"
        "  --reserva-mb <n>      VRAM reservada para outros processos\n"
        "  --reserva-turno <n>   posicoes de KV reservadas por turno (host)\n"
        "  --max-saida <n>       teto de tokens por resposta (0 = sem teto)\n"
        "  --dtype <auto|f32|bf16>\n"
        "  --modo-pesos <auto|device|stream>\n"
        "  --marca-razao '<abre>'  ou  '<abre>,<fecha>'  (vazio = sem filtro)\n"
        "  --sem-filtro-razao    repassar o raciocinio como texto\n"
        "  --sem-medir-fases     desligar a instrumentacao por camada\n"
        "  -h, --ajuda           esta lista\n\n"
        "Variaveis de ambiente equivalentes: WINNEX_MODELO, WINNEX_GPU_RESERVA_MB,\n"
        "  WINNEX_CONTEXTO_MAX, WINNEX_RESERVA_TURNO, WINNEX_MAX_SAIDA_TOKENS,\n"
        "  WINNEX_GPU_DTYPE, WINNEX_WEIGHT_MODE, WINNEX_MARCA_RAZAO,\n"
        "  SG_CORE_BIND, WINNEX_MEDIR_FASES\n",
        prog);
}

int main(int argc, char** argv) {
    // ── O PRIMEIRO ARGUMENTO SÓ É MODELO SE NÃO FOR UMA FLAG ────────────
    //
    // MEDIDO 2026-11-30, na primeira execução com `--config`: o positional
    // capturava `"--config"` como diretório do modelo, e o motor tentava abrir
    // `--config/tokenizer.json`. A flag foi lida corretamente e a posicional
    // a sobrescreveu.
    //
    // A regra antiga (`argv[1]`) funcionava enquanto a primeira coisa que se
    // podia escrever era um caminho. Agora que há flags, o positional tem de
    // ser procurado: o primeiro argumento que NÃO começa com `-`.
    std::string modelo_dir;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (!a.empty() && a[0] == '-') {
            // Pula também o VALOR da flag, quando ela tem um. Sem isto,
            // `--config x` faria de `x` o diretório do modelo.
            static const char* kComValor[] = {
                "--config", "--model", "--modelo", "--port", "--bind",
                "--contexto", "--reserva-mb", "--reserva-turno", "--max-saida",
                "--dtype", "--modo-pesos", "--marca-razao",
            };
            // `--so-encoder` TEM VALOR OPCIONAL, e por isso não entra na
            // lista acima: consumir o argumento seguinte sempre faria
            // `--so-encoder --bind X` pular o `--bind` e ler `X` como
            // posicional. Aqui ele só consome quando o seguinte não é flag.
            //
            // MEDIDO 2026-12-10, na primeira tentativa desta correção: a
            // flag foi para `kComValor` e o efeito foi exatamente esse — o
            // `--bind` virou "valor" e `127.0.0.1` virou diretório do modelo.
            if (a == "--so-encoder") {
                if (i + 1 < argc &&
                    std::string(argv[i + 1]).rfind("--", 0) != 0) {
                    ++i;
                }
                continue;
            }
            for (const char* f : kComValor)
                if (a == f) { ++i; break; }
            continue;
        }
        modelo_dir = a;
        break;
    }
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

    // ═══ A CONFIGURAÇÃO VEM DE ARQUIVO, E A LINHA DE COMANDO VENCE ═══════
    //
    // Pedido do dono da árvore: *"o sistema deve ser mais parametrável e ter
    // mais linhas de comando para troca de modelos e mudanças de configurações,
    // evitar hardcoding"*.
    //
    // A precedência é declarada e única:
    //
    //     linha de comando  >  ambiente  >  arquivo  >  padrão
    //
    // Cada parâmetro é resolvido UMA vez, aqui, e o resto do programa só lê o
    // resultado. Antes, `WINNEX_GPU_RESERVA_MB` era lido em dois lugares com
    // padrões diferentes (2700 num, 1024 no outro), e o contexto era calculado
    // no meio do `atender` — dois lugares para o mesmo fato, que é a forma de
    // divergir sem ninguém notar.
    // O ARQUIVO PRIMEIRO, E A LINHA DE COMANDO POR CIMA.
    //
    // A ordem de aplicação É a precedência: o arquivo entra, depois o ambiente,
    // depois a CLI. Aplicar na ordem inversa faria a CLI ser sobrescrita pelo
    // arquivo — e o sintoma seria "a flag não funciona", que é o mais caro de
    // diagnosticar porque a flag está certa.
    Configuracao conf;
    {
        // `--config` pode apontar outro arquivo, e precisa ser lido ANTES.
        std::string caminho_conf = Configuracao::caminho_padrao();
        for (int i = 1; i + 1 < argc; ++i)
            if (std::string(argv[i]) == "--config") caminho_conf = argv[i + 1];
        conf.carregar_arquivo(caminho_conf);
    }
    conf.aplicar_ambiente();
    conf.aplicar_cli(argc, argv, &porta, &usar_gpu, &so_encoder, &modelo_dir);
    if (modelo_dir.empty()) modelo_dir = conf.diretorio;
    if (conf.ajuda) { imprimir_ajuda(argv[0]); return 0; }
    // ── `--medir-fases` ERA UM NO-OP COMPLETO (MEDIDO 2026-12-11) ─────────
    //
    // O `g_phase.on` — a ÚNICA chave que liga os cronômetros por camada —
    // nasce de `std::getenv("WINNEX_PHASE_TIMERS")` em `forward.cpp`, e de
    // mais nada. `medir_fases` era parseado do arquivo de config, do
    // ambiente (`WINNEX_MEDIR_FASES`) e das duas flags de CLI, e o valor
    // morria dentro de `aplicar_cli`: `grep medir_fases` dava quatro
    // escritas e zero leituras.
    //
    // A consequência é a que apareceu no run do Kaggle: o notebook passa
    // `--medir-fases` explicitamente para obter a quebra por fase, o motor
    // aceita a flag sem reclamar, e `[decode]` não sai porque `g_phase.n`
    // fica em 0. O instrumento existia e a chave não estava ligada em nada.
    //
    // A env var continua valendo como antes (produção a usa); a flag agora
    // VENCE, porque quem a digita na linha de comando está pedindo o custo
    // da instrumentação de propósito. Sem ninguém decidir (`-1`), o
    // ambiente fica exatamente como está — nem liga nem desliga.
    if (conf.medir_fases == 1)      ::setenv("WINNEX_PHASE_TIMERS", "1", 1);
    else if (conf.medir_fases == 0) ::unsetenv("WINNEX_PHASE_TIMERS");
    // O `setenv` acima sozinho NÃO liga nada: o `g_phase.on` já foi lido na
    // inicialização estática de `forward.cpp`, antes deste `main`. Quem liga
    // de fato é o setter, que escreve na global em runtime. Os dois juntos:
    // o `setenv` para processos filhos e para quem reler `getenv`, o setter
    // para o processo atual, que é o que mede.
    if (conf.medir_fases >= 0)
        winnex_nano::ForwardEngine::fases_ligar(conf.medir_fases == 1);
    if (!conf.marca_razao_abre.empty())
        std::fprintf(stderr, "[sg-core] filtro de raciocinio: %s ... %s\n",
                     conf.marca_razao_abre.c_str(), conf.marca_razao_fecha.c_str());
    g_conf() = conf;
    std::fprintf(stderr, "[sg-core] config: %s%s\n", conf.origem.c_str(),
                 conf.origem.empty() ? " (padroes e ambiente)" : "");
    // Com `--so-encoder`, o modelo POSICIONAL é o de embedding, e não há
    // modelo de conversa a carregar.
    // O `argv[1]` pode ser a PRÓPRIA flag (`sg-core --so-encoder <dir>`).
    // Nesse caso `modelo_dir` recebeu "--so-encoder" e o diretório ficou em
    // `argv[2]`. Foi o defeito medido na primeira execução do modo.
    // ── O VALOR DE UMA FLAG NÃO É DIRETÓRIO DE MODELO ─────────────────────
    //
    // MEDIDO 2026-12-10, com `sg-core --so-encoder --bind 127.0.0.1 --port
    // 31999`: o parser de flags acertava (`modelo_dir` ficava vazio), e este
    // bloco logo depois o contaminava com `127.0.0.1`. O `--bind` NÃO
    // estava na lista de flags que consomem o argumento seguinte, então o
    // valor dele era lido como posicional.
    //
    // O sintoma é o pior tipo: o motor anunciava "carregando apenas o modelo
    // de embedding" e tentava abrir `127.0.0.1/config.json` — a mensagem
    // certa com o caminho errado.
    //
    // Duas correções: `--bind` (e as outras que têm valor) entram na lista,
    // e um `WINNEX_EMBED_MODELO` já definido VENCE a varredura — o ambiente
    // é declaração explícita de quem chamou, e não há por que procurar um
    // posicional quando ele já disse qual é o modelo.
    const char* env_enc = std::getenv("WINNEX_EMBED_MODELO");
    const bool tem_env_enc = (env_enc != nullptr && *env_enc != '\0');
    // COM O AMBIENTE DEFINIDO, O DIRETÓRIO DO ENCODER É ELE.
    //
    // MEDIDO 2026-12-10: `WINNEX_EMBED_MODELO=... sg-core --so-encoder
    // --bind 127.0.0.1 --port N` imprimia o USO e saía com rc=2. O
    // `modelo_dir` ficava vazio (correto: não há posicional), e a checagem
    // de "sem modelo" logo abaixo não sabia que o ambiente já respondera —
    // ela só olhava o posicional.
    if (so_encoder && modelo_dir.empty() && tem_env_enc) {
        modelo_dir = env_enc;
    }
    if (so_encoder && !tem_env_enc &&
        (modelo_dir.empty() || modelo_dir == "--so-encoder")) {
        modelo_dir.clear();
        static const char* kComValor2[] = {
            "--config", "--model", "--modelo", "--port", "--bind",
            "--contexto", "--reserva-mb", "--reserva-turno", "--max-saida",
            "--dtype", "--modo-pesos", "--marca-razao",
        };
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            if (a.rfind("--", 0) == 0) {
                for (const char* f : kComValor2)
                    if (a == f) { ++i; break; }
                continue;
            }
            modelo_dir = a;
            break;
        }
    }
    if (so_encoder && !modelo_dir.empty()) {
        // `setenv` em vez de parâmetro: o bloco de carga do encoder já lê
        // `WINNEX_EMBED_MODELO`, e duplicar o caminho criaria a segunda
        // cópia que a §32 desta árvore descreve.
        //
        // A `setenv` de um diretorio explicito VENCE o ambiente: quem digita
        // `--so-encoder /caminho` esta' dizendo qual modelo usar, e herdar o
        // `WINNEX_EMBED_MODELO` do shell seria ignorar o que foi digitado.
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
        // ── A POSSE DO MOTOR NÃO PODE DEPENDER DA PILHA DO `main` ────────
        //
        // MEDIDO 2026-12-10, na T4: `--so-encoder` carregava o encoder,
        // anunciava "ouvindo" e morria com SIGSEGV dentro de uma thread de
        // `servir()` — `Motor::gerar` no topo do despejo. O caminho de
        // CONVERSA monta o motor num `static` (serve.cpp:2856) e este o
        // montava num `unique_ptr` LOCAL.
        //
        // Hoje o `servir()` bloqueia e o local sobrevive ate' o fim, entao os
        // dois funcionam na maioria das vezes. Mas o `servir` cria uma thread
        // por conexao e faz `detach()`: nada garante que a ultima thread
        // terminou antes de o `main` desmontar este objeto. Uma corrida de
        // desmontagem e' exatamente o que um SEGV intermitente parece.
        //
        // `static` aqui faz o objeto viver o processo inteiro — a mesma
        // garantia que o caminho de conversa ja' tinha sem ter escrito a
        // razao.
        static std::unique_ptr<Motor> motor_enc = [] {
            auto m = std::make_unique<Motor>();
            m->encoder_motivo =
                "instancia --so-encoder: este servidor nao faz conversa";
            return m;
        }();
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
            // ── A GPU LIGA AQUI TAMBÉM, E A FALHA DELA NÃO DERRUBA ──────
            //
            // MEDIDO 2026-12-10, na T4: `--so-encoder` carregava o encoder,
            // anunciava "ouvindo" e morria com SIGSEGV numa thread criada
            // por `pthread_create`. A pilha do despejo mostrou o caminho, e a
            // diferença com o caminho principal (serve.cpp:3125) é esta:
            //
            //   · o principal chama `encoder->enable_gpu()` dentro de um
            //     `try`, e cai para CPU com o motivo escrito;
            //   · este NÃO ligava a GPU — o encoder rodava inteiro na CPU
            //     enquanto a thread do servidor existia, e a primeira
            //     requisição encontrava o estado pela metade.
            //
            // O `try` em volta é o que transforma uma falha de GPU num
            // encoder mais lento em vez de um processo morto. Um serviço de
            // embedding em CPU é pior que um em GPU; um serviço de embedding
            // que some é pior que os dois.
            if (usar_gpu) {
                try {
                    motor_enc->encoder->enable_gpu();
                    std::fprintf(stderr, "[sg-core] encoder: GPU ligada\n");
                } catch (const std::exception& e) {
                    std::fprintf(stderr,
                                 "[sg-core] encoder segue na CPU: %s\n", e.what());
                }
            }
            // ── O RÓTULO DO ENCODER, QUE FALTAVA NESTE CAMINHO ──────────
            //
            // MEDIDO 2026-12-10: no modo `--so-encoder`, `/v1/embeddings`
            // devolvia `"model": ""` — o caminho principal preenche
            // `encoder_modelo` (serve.cpp:3090) e este, que constrói o
            // `Motor` por conta própria, não preenchia.
            //
            // É a §84.2 outra vez, na forma mais barata de não notar: os
            // VETORES estavam certos (1024 dims) e o rótulo estava vazio. Um
            // cliente que grava o nome no índice vetorial grava "" e depois
            // não sabe por que a busca degradou.
            {
                std::string nome = std::string(dir_enc);
                const auto barra = nome.find_last_of('/');
                if (barra != std::string::npos && barra + 1 < nome.size())
                    nome = nome.substr(barra + 1);
                motor_enc->encoder_modelo = nome;
            }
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
        // ── SHARDS: O ÍNDICE MANDA, E O MOTOR JÁ SABIA LER (§134.5) ─────
        //
        // MEDIDO 2026-11-30: o `Safetensors::add_shard` existe desde o §114
        // com o comentário que descreve exatamente este caso —
        //
        //   "hub checkpoints ship as model-00001-of-0000N.safetensors and the
        //    index maps each tensor to its shard. Refusing to open those meant
        //    every caller had to concatenate 15 GB of files before the engine
        //    would run — the Kaggle notebook among them."
        //
        // A capacidade estava construída e NÃO FIADA: `grep -rn add_shard`
        // fora do leitor dava vazio. O Qwen/WebWorld-8B vem em 4 arquivos de
        // 16,4 GB, e este `else` só procurava `model.safetensors` — que o
        // checkpoint não tem.
        //
        // DOIS DEFEITOS DE ESCALA CORRIGIDOS JUNTOS:
        //
        //   1. O `Safetensors(path)` COPIA o payload inteiro para `owned_`
        //      (safetensors.cpp:97). Num 8B são 16,4 GB de RSS antes do
        //      primeiro peso ser usado — sobre 31 GB de RAM, com o gateway e
        //      o observador rodando. `view()` empresta o ponteiro e não copia.
        //
        //   2. Os 4 shards precisam estar residentes ao mesmo tempo (o engine
        //      guarda ponteiros para os tensores). `mmap` deixa o kernel
        //      paginar sob demanda, e o `MAP_SHARED` não consome RSS até a
        //      página ser tocada.
        //
        // O `mmap` é `PROT_READ` e `MAP_PRIVATE`: o arquivo não é escrito, e
        // as páginas sujas ficam no processo — o que importa é não pagar
        // 16 GB de cópia na subida.
        const std::string caminho_indice = modelo_dir + "/model.safetensors.index.json";
        const std::string caminho_unico = modelo_dir + "/model.safetensors";

        // ── A LISTA DE ARQUIVOS VEM ANTES DO mmap, PARA OS DOIS CASOS ────
        //
        // O `mmap` vivia DENTRO do ramo do índice. Um checkpoint de arquivo
        // ÚNICO caía no `else`, que chamava `Safetensors(path)` — o construtor
        // que COPIA o payload inteiro para `owned_` (safetensors.cpp:106).
        //
        // MEDIDO 2026-12-09 neste servidor, Qwen3-4B (um arquivo de 8,04 GB,
        // sem `model.safetensors.index.json`):
        //
        //   região anônima do processo   8,04 GB
        //   residente                    2,00 GB
        //   em swap                      6,04 GB   <- swap do sistema a 98,9%
        //
        // São 6 GB de swap presos a um arquivo que o kernel poderia paginar e
        // DESCARTAR: um `.safetensors` é read-only e limpo sob pressão. A
        // capacidade existia — `Safetensors::view` — e uma das duas portas não
        // passava por ela. É a mesma forma do §160, onde `add_shard` estava
        // pronto e não fiado.
        //
        // A lista é construída primeiro e o `mmap` vem depois, um laço só. Não
        // por elegância: enquanto houver dois caminhos de carga, um deles vai
        // ficar para trás na próxima correção.
        std::vector<std::string> arquivos;
        std::ifstream teste_indice(caminho_indice);
        if (teste_indice.good()) {
            // O índice tem `weight_map: {tensor -> arquivo}`. Para carregar
            // os shards basta a LISTA de arquivos distintos; o mapeamento
            // tensor->shard é reconstruído pelo `add_shard`, que lê o header
            // de cada um.
            std::string bruto((std::istreambuf_iterator<char>(teste_indice)),
                              std::istreambuf_iterator<char>());
            {
                // Extração dos nomes de arquivo do JSON, sem parser: as
                // entradas são `"<tensor>": "<arquivo>.safetensors"`. Procurar
                // a extensão e voltar até a aspa funciona porque nenhum nome
                // de tensor contém `.safetensors`.
                const std::string ext = ".safetensors";
                std::size_t p = 0;
                while ((p = bruto.find(ext, p)) != std::string::npos) {
                    std::size_t fim = p + ext.size();
                    // Volta até a aspa de abertura do valor.
                    std::size_t ini = bruto.rfind('"', p);
                    if (ini == std::string::npos) break;
                    ++ini;
                    std::string nome = bruto.substr(ini, fim - ini);
                    // Deduplica: cada shard aparece uma vez por tensor.
                    if (std::find(arquivos.begin(), arquivos.end(), nome) == arquivos.end())
                        arquivos.push_back(nome);
                    p = fim;
                }
            }
            if (arquivos.empty())
                throw std::runtime_error("Safetensors: indice de shards em " +
                                         caminho_indice + " nao listou nenhum arquivo");
            std::sort(arquivos.begin(), arquivos.end());   // ordem do índice
        } else {
            // ── ARQUIVO ÚNICO: A MESMA LISTA, COM UM ELEMENTO ─────────────
            //
            // É este ramo que copiava 8,04 GB. Ele deixa de ter caminho
            // próprio: só decide QUAIS arquivos, e o `mmap` abaixo é o único
            // que abre alguma coisa.
            std::ifstream so(caminho_unico);
            if (!so.good())
                throw std::runtime_error(
                    "Safetensors: nem " + caminho_indice + " nem " +
                    caminho_unico + " existem em " + modelo_dir);
            arquivos.push_back("model.safetensors");
        }
        {
            // Os mmaps vivem enquanto o processo viver: o `Safetensors` guarda
            // ponteiros emprestados. `static` é a forma direta de garantir
            // isso, como o comentário do encoder acima já registra.
            static std::vector<void*> mapeamentos;
            static std::vector<size_t> tamanhos;
            mapeamentos.reserve(arquivos.size());
            tamanhos.reserve(arquivos.size());

            std::unique_ptr<winnex_nano::Safetensors> st;
            size_t total_bytes = 0;
            for (std::size_t i = 0; i < arquivos.size(); ++i) {
                const std::string cam = modelo_dir + "/" + arquivos[i];
                uint64_t payload_off = 0;
                const std::string header =
                    winnex_nano::Safetensors::read_header(cam, &payload_off);

                const int fd = ::open(cam.c_str(), O_RDONLY);
                if (fd < 0)
                    throw std::runtime_error("Safetensors: nao abriu o shard " + cam);
                struct stat stt{};
                if (::fstat(fd, &stt) != 0) { ::close(fd); throw std::runtime_error("fstat"); }
                const size_t tam = (size_t)stt.st_size;
                void* base = ::mmap(nullptr, tam, PROT_READ, MAP_PRIVATE, fd, 0);
                ::close(fd);   // o mapeamento sobrevive ao fd
                if (base == MAP_FAILED)
                    throw std::runtime_error("Safetensors: mmap falhou em " + cam);

                mapeamentos.push_back(base);
                tamanhos.push_back(tam);
                total_bytes += tam;

                const uint8_t* payload =
                    (const uint8_t*)base + (size_t)payload_off;
                const size_t payload_len = tam - (size_t)payload_off;

                if (i == 0) {
                    st = std::make_unique<winnex_nano::Safetensors>(
                        winnex_nano::Safetensors::view(payload, payload_len, header));
                } else {
                    st->add_shard(payload, payload_len, header);
                }
            }
            pesos_st = std::move(st);
            std::fprintf(stderr,
                         "[sg-core] pesos: %zu arquivo(s), %.2f GB mapeados (mmap), "
                         "%zu tensores\n",
                         arquivos.size(), (double)total_bytes / 1e9,
                         pesos_st->count());
        }
        // ── O ARQUIVO DE CONFIGURAÇÃO SOBREPÕE O QUE O MODELO DECLARA ────
        //
        // MEDIDO 2026-11-30: a marca de raciocínio configurada em
        // `sg-core.conf` não chegava ao filtro, porque o filtro lê o
        // `ModelConfig` — que vem do `config.json` do checkpoint — e o meu
        // `Configuracao` era um segundo objeto desconectado dele.
        //
        // A ordem é a mesma da precedência: o `config.json` do modelo declara
        // o que ELE é (arquitetura, não se toca); o arquivo do OPERADOR
        // declara o que o AMBIENTE precisa, e vence — o operador está vendo a
        // saída real do modelo, e um arquivo do checkpoint não pode saber o
        // que ele emite depois de quantizado.
        //
        // Vazio no operador = mantém o que o modelo declarou. É o que faz o
        // `sg-core.conf` do 4B (sem marca) não apagar uma marca legítima.
        if (!conf.marca_razao_abre.empty()) {
            cfg.marca_razao_abre = conf.marca_razao_abre;
            cfg.marca_razao_fecha = conf.marca_razao_fecha;
        }
        if (!conf.dtype.empty() && conf.dtype != "auto")
            ::setenv("WINNEX_GPU_DTYPE", conf.dtype.c_str(), 1);
        if (!conf.modo_pesos.empty() && conf.modo_pesos != "auto")
            ::setenv("WINNEX_WEIGHT_MODE", conf.modo_pesos.c_str(), 1);
        motor->forward = std::make_unique<winnex_nano::ForwardEngine>(cfg, *pesos_st);
    }
    if (usar_gpu) {
        try {
            motor->forward->enable_gpu();
            // ── O PROFILER DA GPU EXISTIA E NUNCA ERA LIGADO (2026-12-02) ──
            //
            // `ForwardEngine::profiling_enable` e `profiling_attn_ms` estão
            // declarados e implementados desde que o evento de profiling foi
            // criado, e `grep` mostra que NENHUM chamador os usa: o evento é
            // alocado em `attention_resident`, medido com
            // `clGetEventProfilingInfo`, somado em `g_prof.attn_ns` — e
            // ninguém lê o resultado.
            //
            // A consequência, medida hoje: o `[decode]` diz
            // `attn=5,00 ms` por camada, e a atenção é 60% do token. O que
            // esse número NÃO diz é quanto é kernel e quanto é espera — e sem
            // essa separação a próxima correção da atenção é chute. É a mesma
            // situação do instrumento do prefill antes do §180.5: um número
            // que parece medido e não responde a pergunta para a qual existe.
            //
            // Ligado com `WINNEX_PHASE_TIMERS=1`, que é o que a produção já
            // usa — assim o custo do evento não aparece onde não é pedido.
            if (std::getenv("WINNEX_PHASE_TIMERS") != nullptr)
                motor->forward->profiling_enable(true);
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
                // ── O ENCODER NÃO LIGAVA A GPU (medido 2026-12-01) ────────
                //
                // O motor de conversa recebe `enable_gpu()` logo abaixo
                // (`if (usar_gpu)`), e o encoder era construído e ficava
                // rodando na CPU para sempre. Medido, com a GPU ociosa:
                //
                //     GPU util durante 309 chunks vetorizados: 0% (60/60
                //     amostras). 478 ms por chunk de 256 chars.
                //
                // O encoder é o Qwen3-Embedding-0.6B: 1.136 MB em bf16
                // (28 camadas, hidden 1024), e há 5.854 MiB livres na placa.
                // Ele cabe com folga — não caberia se fosse o 4B.
                //
                // O `try` é obrigatório: `enable_gpu()` levanta quando o
                // OpenCL não está disponível, e a resposta certa é seguir na
                // CPU (mais lento e correto) em vez de derrubar a rota de
                // embeddings. A mesma política do motor de conversa.
                if (usar_gpu) {
                    try {
                        motor->encoder->enable_gpu();
                        std::fprintf(stderr, "[sg-core] encoder: GPU ligada\n");
                    } catch (const std::exception& e) {
                        std::fprintf(stderr,
                                     "[sg-core] encoder segue na CPU: %s\n",
                                     e.what());
                    }
                }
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

