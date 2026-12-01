// parametros.hpp — os parâmetros do motor, num lugar só.
//
// ── POR QUE ESTE ARQUIVO EXISTE ─────────────────────────────────────────────
//
// Pedido do dono da árvore: *"o sistema deve ser mais parametrável e ter mais
// linhas de comando para troca de modelos e mudanças de configurações, evitar
// hardcoding"*.
//
// O defeito que ele corrige, medido: `WINNEX_GPU_RESERVA_MB` era lido em DOIS
// lugares e com PADRÕES DIFERENTES —
//
//     forward_gpu.cpp  uma leitura com padrão 1024
//     forward_gpu.cpp  outra leitura com padrão 2700
//
// — e o serviço em produção declara 2700. Enquanto a unit declarar, os dois
// concordam; no dia em que ela não declarar, os dois discordam e a conta de
// VRAM do KV e a de `should_use_bf16` passam a descrever placas diferentes.
// Dois lugares para o mesmo fato é a forma de divergir sem ninguém notar.
//
// Aqui há UM valor por parâmetro, resolvido uma vez pela precedência
// arquivo < ambiente < CLI, e todos os consumidores leem o mesmo.
//
// ── O QUE **NÃO** ENTRA ────────────────────────────────────────────────────
//
// Número de arquitetura (hidden_size, camadas, head_dim, vocab). Esses vêm do
// `config.json` do checkpoint e o §134.5 já provou que não entram no código.
// Este arquivo é sobre AMBIENTE: o que muda entre instalações e entre modelos.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_NANO_PARAMETROS_HPP
#define WINNEX_NANO_PARAMETROS_HPP

#include <cstdlib>
#include <string>

namespace winnex_nano {

/**
 * Os parâmetros que descrevem o AMBIENTE do motor, não o modelo.
 *
 * `carregar()` é chamado uma vez; o resto do código lê os campos. Nenhum
 * consumidor chama `getenv` para estas chaves — é a regra que impede os dois
 * padrões divergentes de voltarem.
 */
struct Parametros {
    //: VRAM reservada para os OUTROS processos da placa.
    //: O padrão 2700 é o medido nesta instalação (men-nano 762 + observadores
    //: 512 + encoder ~1450). É o MAIOR dos dois valores que o código usava, e
    //: o serviço em produção declara esse número na unit.
    int reserva_mb = 2700;

    //: Teto OPERACIONAL de contexto, em posições. 0 = o motor calcula pelo que
    //: a placa comporta. Existe porque o modelo declara 262144 e a placa
    //: comporta ~17000; reservar o que o modelo declara faminta o resto.
    int contexto_max = 0;

    //: Reserva de host por turno, em posições de KV.
    //: O `prefill_continue` aloca 2 x camadas x posições x kv_out x 4 bytes no
    //: HOST. Com a janela inteira isso dava 5,02 GB por turno para uma resposta
    //: de 20 tokens (§165).
    int reserva_turno = 2048;

    //: Teto de tokens por resposta quando o cliente não pede um.
    int max_saida = 0;

    //: "auto" | "f32" | "bf16". `auto` = bf16 quando cabe.
    std::string dtype = "auto";

    //: "auto" | "device" | "stream".
    std::string modo_pesos = "auto";

    //: Marcas que delimitam raciocínio no TEXTO GERADO. Vazio = passagem
    //: direta. Vêm do operador, e não do modelo, porque são comportamento
    //: observado e não propriedade declarada — ver `config/sg-core.conf`.
    std::string marca_razao_abre;
    std::string marca_razao_fecha;

    bool medir_fases = true;

    /**
     * Resolve um parâmetro pela precedência: ambiente, depois o padrão.
     *
     * O ARQUIVO e a CLI são aplicados pelo `Configuracao` do `serve.cpp`, que
     * tem acesso a `argv`. Este `carregar` existe para os consumidores que
     * rodam fora do servidor (os testes, o `bench_gemm`), para que uma variável
     * de ambiente valha igual nos dois.
     */
    static Parametros carregar() {
        Parametros p;
        auto inteiro = [](const char* nome, int padrao) {
            const char* v = std::getenv(nome);
            if (v == nullptr) return padrao;
            const int n = std::atoi(v);
            // `0` é valor legítimo para `contexto_max`/`max_saida` (sem teto),
            // mas não para `reserva_mb`/`reserva_turno`: zero ali seria uma
            // reserva que não reserva. O chamador decide; aqui não se filtra.
            return n;
        };
        auto texto = [](const char* nome, const std::string& padrao) {
            const char* v = std::getenv(nome);
            return (v != nullptr && *v != '\0') ? std::string(v) : padrao;
        };
        p.reserva_mb = inteiro("WINNEX_GPU_RESERVA_MB", p.reserva_mb);
        p.contexto_max = inteiro("WINNEX_CONTEXTO_MAX", p.contexto_max);
        p.reserva_turno = inteiro("WINNEX_RESERVA_TURNO", p.reserva_turno);
        p.max_saida = inteiro("WINNEX_MAX_SAIDA_TOKENS", p.max_saida);
        p.dtype = texto("WINNEX_GPU_DTYPE", p.dtype);
        p.modo_pesos = texto("WINNEX_WEIGHT_MODE", p.modo_pesos);
        p.marca_razao_abre = texto("WINNEX_MARCA_RAZAO", p.marca_razao_abre);
        if (!p.marca_razao_abre.empty() && p.marca_razao_fecha.empty() &&
            p.marca_razao_abre[0] == '<') {
            p.marca_razao_fecha = "</" + p.marca_razao_abre.substr(1);
        }
        const char* fases = std::getenv("WINNEX_MEDIR_FASES");
        if (fases != nullptr) p.medir_fases = std::string(fases) != "0";
        return p;
    }

    /** A reserva efetiva em bytes, nunca negativa. */
    size_t reserva_bytes() const {
        return (reserva_mb > 0 ? (size_t)reserva_mb : 0u) * 1024u * 1024u;
    }
};

/** Os parâmetros ativos do processo. Único por processo, como a placa. */
inline Parametros& parametros() {
    static Parametros p = Parametros::carregar();
    return p;
}

}  // namespace winnex_nano

#endif  // WINNEX_NANO_PARAMETROS_HPP
