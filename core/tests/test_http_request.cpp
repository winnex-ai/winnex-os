// test_http_request.cpp — a requisição que a camada HTTP MONTA.
//
// A suíte `http` fala com `api.deepseek.com`, e com razão: ali estão o
// handshake TLS real e a decodificação de SSE real. Mas ela não enxerga a
// requisição — um servidor de verdade responde 200 tendo recebido `POST` ou
// `GET`, com ou sem `user-agent`. As três decisões medidas em 2026-11-18 só
// podem ser provadas lendo o que foi escrito no socket:
//
//   1. `get()` manda a linha `GET /... HTTP/1.1`, e NÃO manda corpo de
//      `content-length: 0`. Antes de 2026-11-18 `WebFetch` fazia um POST de
//      corpo vazio, e um servidor que valida o método respondia 403 ou 405 —
//      o agente concluía que a página não existia. MEDIDO na mesma máquina e
//      no mesmo minuto: `curl` (UA padrão) -> 200 em api.github.com;
//      `curl -A ''` -> 403.
//
//   2. Todo pedido sai com `user-agent: winnex-code/<versão>` quando o
//      chamador não manda um. `post()` também, e é por isso que o teste cobre
//      os dois caminhos: o defeito não era do GET, era do `build_request`.
//
//   3. O `accept` do chamador vence o padrão do provedor de modelo. O padrão
//      (`text/event-stream, application/json`) pedido a um site comum é pedir
//      o tipo errado.
//
// O servidor abaixo é local e de uma conexão por vez. Ele NÃO valida método
// nem cabeçalhos: é exatamente o ponto — este teste existe para ler a
// requisição, não para simular a recusa. A recusa real está medida contra o
// host público acima e não é reproduzível sem rede.

#include "winnex/http.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

namespace {

int falhas = 0;

void checar(bool condicao, const char* o_que) {
    if (condicao) {
        std::printf("  ok    %s\n", o_que);
    } else {
        std::printf("  FALHA %s\n", o_que);
        ++falhas;
    }
}

void secao(const char* nome) { std::printf("\n== %s ==\n", nome); }

// O que o servidor viu. Preenchido pela thread de serviço antes da resposta
// sair, então já está pronto quando o cliente retorna.
struct Visto {
    std::string metodo;      // "GET" ou "POST"
    std::string cabecalhos;  // o head inteiro, minúsculo, sem a linha do método
    std::string corpo;
};

// Servidor de uma conexão. Responde 200 com um corpo curto e encerra, para
// que `connection: close` do cliente não espere.
class ServidorLocal {
public:
    explicit ServidorLocal(Visto* visto) : visto_(visto) {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        int sim = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &sim, sizeof(sim));

        sockaddr_in endereco{};
        endereco.sin_family = AF_INET;
        endereco.sin_addr.s_addr = ::htonl(INADDR_LOOPBACK);
        endereco.sin_port = 0;   // qualquer porta livre
        ::bind(listen_fd_, reinterpret_cast<sockaddr*>(&endereco), sizeof(endereco));
        socklen_t tamanho = sizeof(endereco);
        ::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&endereco), &tamanho);
        porta_ = ntohs(endereco.sin_port);
        ::listen(listen_fd_, 4);

        thread_ = std::thread([this] { servir(); });
    }

    ~ServidorLocal() {
        // Acorda o accept e deixa a thread terminar. Fechar antes de esperar
        // evita travar onde o accept não é interrompido por uma flag.
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        if (thread_.joinable()) thread_.join();
    }

    std::string url(const std::string& caminho) const {
        return "http://127.0.0.1:" + std::to_string(porta_) + caminho;
    }

private:
    void servir() {
        const int cliente = ::accept(listen_fd_, nullptr, nullptr);
        if (cliente < 0) return;

        std::string pedido;
        char buffer[8192];
        while (pedido.find("\r\n\r\n") == std::string::npos) {
            const ssize_t n = ::recv(cliente, buffer, sizeof(buffer), 0);
            if (n <= 0) { ::close(cliente); return; }
            pedido.append(buffer, static_cast<std::size_t>(n));
        }
        const std::size_t fim_do_head = pedido.find("\r\n\r\n");
        const std::string head = pedido.substr(0, fim_do_head);

        std::size_t content_length = 0;
        {
            const std::string minusculo = para_minusculo(head);
            const std::string chave = "content-length:";
            const auto at = minusculo.find(chave);
            if (at != std::string::npos) {
                content_length = std::strtoul(minusculo.c_str() + at + chave.size(),
                                              nullptr, 10);
            }
        }
        while (pedido.size() < fim_do_head + 4 + content_length) {
            const ssize_t n = ::recv(cliente, buffer, sizeof(buffer), 0);
            if (n <= 0) break;
            pedido.append(buffer, static_cast<std::size_t>(n));
        }

        // Separa a linha do método dos cabeçalhos: o teste do `accept` precisa
        // do cabeçalho, não da requisição inteira.
        const std::size_t primeiro_espaco = head.find(' ');
        const std::size_t segundo_espaco = head.find(' ', primeiro_espaco + 1);
        if (primeiro_espaco != std::string::npos && segundo_espaco != std::string::npos) {
            visto_->metodo = head.substr(0, primeiro_espaco);
        }
        const std::size_t fim_da_linha = head.find("\r\n");
        visto_->cabecalhos = fim_da_linha == std::string::npos
                                 ? std::string()
                                 : para_minusculo(head.substr(fim_da_linha + 2));
        visto_->corpo = pedido.substr(fim_do_head + 4);

        const std::string corpo = "ok";
        const std::string resposta = "HTTP/1.1 200 OK\r\ncontent-length: " +
                                     std::to_string(corpo.size()) +
                                     "\r\nconnection: close\r\n\r\n" + corpo;
        ::send(cliente, resposta.data(), resposta.size(), 0);
        ::shutdown(cliente, SHUT_RDWR);
        ::close(cliente);
    }

    static std::string para_minusculo(const std::string& texto) {
        std::string saida;
        saida.reserve(texto.size());
        for (char c : texto) {
            saida.push_back(c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c);
        }
        return saida;
    }

    Visto* visto_;
    int listen_fd_ = -1;
    int porta_ = 0;
    std::thread thread_;
};

bool contem(const std::string& palheiro, const std::string& agulha) {
    return palheiro.find(agulha) != std::string::npos;
}

// 1. O GET é um GET de verdade: linha do método certa, e sem `content-length`,
//    que é o que alguns servidores leem como requisição estranha.
void test_get_e_get() {
    secao("get() manda GET, e sem content-length");

    Visto visto;
    ServidorLocal servidor(&visto);
    const auto resposta = winnex::get(servidor.url("/pagina"), {{"accept", "text/html"}}, 10);

    checar(resposta.ok(), "resposta 200");
    checar(visto.metodo == "GET", "a linha do método diz GET");
    checar(!contem(visto.cabecalhos, "content-length:"),
           "um GET nao carrega content-length");
    checar(visto.corpo.empty(), "um GET nao carrega corpo");
}

// 2. O `user-agent` que faltava. Sem ele, api.github.com responde 403 a
//    qualquer cliente — medido, e é o defeito que a seção anterior corrigiu.
void test_user_agent_padrao() {
    secao("user-agent padrao no GET");

    Visto visto;
    ServidorLocal servidor(&visto);
    winnex::get(servidor.url("/x"), {}, 10);

    checar(contem(visto.cabecalhos, "user-agent: winnex-code/"),
           "o GET leva user-agent com o nome do produto e a versao");
}

// 3. O `post()` paga o mesmo defeito: o `build_request` é o mesmo. Este caso
//    existe para que uma futura mudança em `build_request` não conserte o GET
//    e quebre o provedor de modelo.
void test_user_agent_no_post() {
    secao("user-agent padrao no POST");

    Visto visto;
    ServidorLocal servidor(&visto);
    winnex::post(servidor.url("/v1/messages"), R"({"a":1})", {}, 10);

    checar(visto.metodo == "POST", "o POST continua POST");
    checar(contem(visto.cabecalhos, "user-agent: winnex-code/"),
           "o POST tambem leva user-agent");
    checar(contem(visto.cabecalhos, "content-length: 7"),
           "o POST mantem o content-length do corpo");
}

// 4. O `user-agent` do chamador vence o padrão — senão um cliente que precisa
//    se identificar (ou que fala com um host que exige um UA próprio) não
//    consegue.
void test_user_agent_do_chamador() {
    secao("user-agent do chamador vence o padrao");

    Visto visto;
    ServidorLocal servidor(&visto);
    winnex::get(servidor.url("/x"), {{"user-agent", "meu-cliente/9"}}, 10);

    checar(contem(visto.cabecalhos, "user-agent: meu-cliente/9"),
           "o UA do chamador aparece");
    checar(!contem(visto.cabecalhos, "user-agent: winnex-code/"),
           "o UA padrao nao e enviado por cima");
}

// 5. O `accept` do chamador vence o padrão do provedor de modelo. Pedir
//    `text/event-stream` a um site comum é pedir o tipo errado, e um servidor
//    que negocie conteúdo pode responder 406.
void test_accept_do_chamador() {
    secao("accept do chamador vence o padrao");

    Visto visto;
    ServidorLocal servidor(&visto);
    winnex::get(servidor.url("/x"), {{"accept", "text/html"}}, 10);

    checar(contem(visto.cabecalhos, "accept: text/html"), "o accept do chamador aparece");
    checar(!contem(visto.cabecalhos, "text/event-stream"),
           "o accept padrao do provedor nao e enviado por cima");
}

// 6. Sem `accept` do chamador, o padrão continua sendo o do provedor de modelo:
//    removê-lo quebraria o streaming, que é o caminho mais usado.
void test_accept_padrao_sem_chamador() {
    secao("accept padrao quando o chamador nao manda");

    Visto visto;
    ServidorLocal servidor(&visto);
    winnex::get(servidor.url("/x"), {}, 10);

    checar(contem(visto.cabecalhos, "accept: text/event-stream, application/json"),
           "o padrao do provedor e mantido");
}

}  // namespace

int main() {
    std::printf("test_http_request — a requisicao que a camada HTTP monta\n");

    test_get_e_get();
    test_user_agent_padrao();
    test_user_agent_no_post();
    test_user_agent_do_chamador();
    test_accept_do_chamador();
    test_accept_padrao_sem_chamador();

    std::printf("\n%s\n", falhas == 0 ? "todos os casos passaram" : "HOUVE FALHAS");
    return falhas == 0 ? 0 : 1;
}
