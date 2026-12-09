// test_recusa.cpp — a mensagem de recusa da GPU não pode mentir.
//
// O DEFEITO QUE ESTE TESTE GUARDA (2026-12-09)
// --------------------------------------------
// Quando o device não aceita os pesos, o motor cai para CPU e grava o motivo
// em `gpu_refusal()`. Esse texto é a ÚNICA coisa que o operador vê — e ele
// estava afirmando uma conta de memória que não tinha sido feita.
//
// Medido nesta máquina, com o `sg-core` de produção segurando 10,7 GB dos
// 15,5 GB da placa: o `men-nano` recusou com
//
//     "model does not fit the device: needs 6.8 GB at bf16, device has
//      15.5 GB. Running on the CPU, which is FASTER ..."
//
// Nessa frase 6,8 é MENOR que 15,5. O erro refuta a si mesmo na leitura, e
// quem o lê conclui que o motor não sabe fazer uma comparação. Pior: a única
// saída que ele oferecia — `WINNEX_WEIGHT_MODE=stream` — era justamente o
// caminho que `device_mode_viable()` tinha acabado de recusar, então seguir a
// instrução não levava a lugar nenhum.
//
// A causa era dupla:
//   (a) `weights_fit()` e `device_mode_viable()` estavam colados num `&&` e o
//       booleano resultante era tudo o que sobrevivia — não havia como saber
//       QUAL das duas reprovou, e o texto palpitava "memória";
//   (b) o número impresso vinha de `device_memory_free()`, que naquele
//       processo devolvia 0 (a NVIDIA não responde a consulta do OpenCL e o
//       NVML não estava carregado). Zero LIDO é indistinguível de zero
//       MEDIDO, e o texto escrevia "0.0 GB FREE" como se tivesse medido.
//
// O QUE ESTE TESTE AFIRMA
// -----------------------
//   1. Se a mensagem imprime "device has N GB FREE", então N > 0 — porque um
//      número não medido não entra na frase.
//   2. Se imprime "needs X GB" e "N GB FREE", então X > N. Uma recusa por
//      memória cuja necessidade é MENOR que o disponível é uma contradição.
//   3. A mensagem NUNCA manda usar `stream` quando `device_mode_viable()`
//      disse que não; e quando manda, diz que é por escolha do operador.
//   4. `gpu_refusal()` é vazio quando o device foi aceito, e não vazio quando
//      não foi. Um motivo em branco é o mesmo que nenhum motivo.
//
// POR QUE ELE PODE PASSAR SEM MEDIR NADA: numa máquina sem GPU, ou cuja placa
// aceita o modelo, o caminho de recusa não é exercitado e o teste devolve 77
// (skip). Um verde ali afirmaria sobre um texto que não foi gerado.
//
// Uso: test_recusa <modelo_dir>
//
// BSL 1.1 | pay@winnex.ai

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "winnex_nano/forward.hpp"
#include "winnex_nano/pesos.hpp"

namespace {

// A decisão acontece em `enable_gpu()`, antes de qualquer tensor ser lido.
// Um `Pesos` vazio evita mapear 8 GB de pesos só para ler uma frase.
struct Vazio : winnex_nano::Pesos {
    bool has(const std::string&) const override { return false; }
    winnex_nano::FormaTensor pesos_de(const std::string&) const override {
        return winnex_nano::FormaTensor{};
    }
    std::vector<float> to_float_interface(
        const winnex_nano::FormaTensor&) const override { return {}; }
    std::vector<float> read_rows_interface(
        const winnex_nano::FormaTensor&, int, int) const override { return {}; }
};

int falhas = 0;

void checar(bool ok, const char* o_que) {
    std::printf("  [%s] %s\n", ok ? "ok" : "FALHA", o_que);
    if (!ok) ++falhas;
}

// Lê o primeiro "%.1f" que aparece DEPOIS de `marca` no texto. Devolve -1
// quando a marca não existe — e é isso que distingue "não mediu" de "mediu 0".
double numero_apos(const std::string& s, const char* marca) {
    const size_t p = s.find(marca);
    if (p == std::string::npos) return -1.0;
    return std::atof(s.c_str() + p + std::strlen(marca));
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    if (argc < 2) {
        std::fprintf(stderr, "uso: %s <modelo_dir>\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];

    std::printf("modelo: %s\n", dir.c_str());

    std::unique_ptr<winnex_nano::ModelConfig> cfg;
    try {
        cfg = std::make_unique<winnex_nano::ModelConfig>(
            winnex_nano::load_config(dir + "/config.json"));
    } catch (const std::exception& e) {
        std::printf("[PULADO] config ilegivel: %s\n", e.what());
        return 77;
    }

    Vazio v;
    winnex_nano::ForwardEngine eng(*cfg, v);
    eng.enable_gpu();

    const bool no_device = eng.gpu_enabled();
    const std::string motivo = eng.gpu_refusal();
    const auto causa = eng.recusa_gpu();

    std::printf("modo=%s gpu=%d causa=%d\n", eng.weight_mode().c_str(),
                (int)no_device, (int)causa);
    std::printf("motivo: %s\n\n", motivo.empty() ? "(vazio)" : motivo.c_str());

    // ── 4. o motivo existe se, e somente se, houve recusa ───────────────
    checar(no_device == motivo.empty(),
           "gpu_refusal() vazio <=> o device foi aceito");
    checar(no_device == (causa == winnex_nano::ForwardEngine::RecusaGpu::Nenhuma),
           "recusa_gpu() diz Nenhuma <=> o device foi aceito");

    if (no_device) {
        std::printf("\n[PULADO] o device aceitou este modelo; a mensagem de "
                    "recusa nao foi gerada nesta maquina.\n");
        return 77;
    }
    if (motivo.empty()) {
        std::printf("\nFALHA: recusou sem dizer por que.\n");
        return 1;
    }

    // ── 1. número não medido não entra na frase ─────────────────────────
    //
    // A frase é "the device has N GB FREE of M GB total": N vem depois de
    // "has " e M depois de "FREE of ". Ler o número que segue "FREE of "
    // pegaria o TOTAL — que é exatamente o erro que a mensagem antiga fazia,
    // então o teste não pode repeti-lo.
    const bool falou_do_livre = motivo.find("GB FREE of ") != std::string::npos;
    const double livre = numero_apos(motivo, "has ");
    const double total = numero_apos(motivo, "FREE of ");
    const bool mediu = eng.recusa_livre_medido();

    checar(falou_do_livre == mediu,
           "a mensagem cita o livre exatamente quando ele foi medido");

    if (falou_do_livre) {
        checar(livre > 0.0,
               "a mensagem cita o livre e o valor e' > 0 (nao e' um zero lido)");
        checar(livre <= total,
               "o livre citado nao e' maior que o total citado");
    } else {
        std::printf("  [ok] a mensagem NAO cita o livre (a fonte nao respondeu)\n");
    }

    // ── 2. a recusa por memória não pode se contradizer ─────────────────
    //
    // Só vale quando a causa declarada é a conta de memória. As outras duas
    // causas não têm obrigação de citar número nenhum — e não podem ser
    // acusadas por uma conta que elas não fizeram.
    const double precisa = numero_apos(motivo, "needs ");
    if (causa == winnex_nano::ForwardEngine::RecusaGpu::NaoCabe) {
        if (mediu) {
            char msg[256];
            std::snprintf(msg, sizeof msg,
                          "a necessidade (%.1f GB) e' MAIOR que o livre "
                          "(%.1f GB) -- %.1f GB de contradicao",
                          precisa, livre, precisa - livre);
            checar(precisa > livre, msg);
        } else {
            // Sem o livre medido, a recusa por memória não se sustenta: o
            // texto tem de dizer que NÃO SABE, e não usar o total como se
            // fosse disponível. Foi o defeito de 2026-12-09.
            checar(motivo.find("does not report its FREE") != std::string::npos ||
                   motivo.find("nvidia-smi") != std::string::npos,
                   "sem o livre medido, a mensagem DIZ que nao sabe");
            checar(motivo.find("device has ") == std::string::npos,
                   "sem o livre medido, a mensagem nao afirma 'device has N GB'");
        }
    } else if (causa == winnex_nano::ForwardEngine::RecusaGpu::UploadFalhou) {
        // A falha está no upload, não na conta. Uma mensagem que culpa a
        // memória manda o operador medir a coisa errada.
        checar(motivo.find("upload FAILED") != std::string::npos,
               "a recusa por upload diz que o upload falhou");
        checar(motivo.find("does not fit") == std::string::npos,
               "a recusa por upload NAO diz que o modelo nao cabe");
    } else {
        checar(motivo.find("not viable") != std::string::npos,
               "a recusa por inviabilidade diz isso");
    }

    // ── 3. a saída oferecida tem de existir ─────────────────────────────
    //
    // `stream` só é uma saída quando `device_mode_viable()` aceita. Mandar o
    // operador para um caminho já recusado é o defeito de 2026-12-09: o texto
    // terminava em "Set WINNEX_WEIGHT_MODE=stream to force the stream path"
    // num caso em que o próprio motor já havia decidido que o device não
    // comporta o modelo.
    if (motivo.find("WINNEX_WEIGHT_MODE=stream") != std::string::npos) {
        checar(eng.device_mode_viable(),
               "so' manda usar `stream` quando `device_mode_viable()` aceita");
    } else {
        std::printf("  [ok] a mensagem nao oferece `stream` (nao seria uma "
                    "saida neste caso)\n");
    }

    std::printf("\n%s\n", falhas == 0 ? "OK" : "FALHOU");
    return falhas == 0 ? 0 : 1;
}
