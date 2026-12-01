// filtro_razao.hpp — separa o raciocínio do texto, com as marcas do MODELO.
//
// O PROBLEMA
// ----------
// MEDIDO 2026-11-30, com o Qwen/WebWorld-8B: o modelo emite o raciocínio antes
// da resposta, e **70% dos tokens gerados são raciocínio** (169 de 220 numa
// amostra). O `sg-core` não conhecia a marca e repassava tudo cru — para o
// cliente E para o histórico do turno seguinte.
//
// POR QUE ISSO NÃO É COSMÉTICO
// ----------------------------
// O agente faz até 40 idas-e-voltas por turno, e o histórico é o que ele
// reenvia em cada uma. Raciocínio no histórico acumula:
//
//     volta 1:      0 tok de raciocínio no prompt
//     volta 8:  4.900 tok
//     volta 40: 27.300 tok
//
// e o prefill paga por cada um, em cada volta. Com o teto de contexto, o
// raciocínio acumulado ainda expulsa o corpus — o turno piora conforme as
// voltas passam.
//
// ── AS MARCAS VÊM DO MODELO, NÃO DAQUI ─────────────────────────────────────
//
// O §134.5 desta árvore já provou a regra: nenhum número de arquitetura no
// código. Marca de raciocínio é arquitetura — é o `chat_template` do modelo
// que a declara, e cada um declara a sua:
//
//     qwen3-4b          `chat_template` SEM `<think>`   -> não há o que filtrar
//     qwen-webworld-8b  `chat_template` COM `<think>`   -> filtra `<think>…`
//
// Escrever `<think>` aqui dentro faria este arquivo mentir no dia em que um
// modelo usasse outra marca — e o sintoma seria silencioso (o filtro não
// encontraria nada e repassaria o raciocínio inteiro). A primeira versão deste
// filtro tinha `<reason>` fixo por eu ter lido a saída do modelo, e não o
// `chat_template`: o resultado foi um filtro que **não filtrava nada**.
//
// POR QUE UM FILTRO DE FLUXO, E NÃO UM CORTE NO FIM
// -------------------------------------------------
// O caminho SSE emite cada pedaço ao cliente CONFORME ELE SAI. Um corte no fim
// chegaria tarde. O filtro aceita pedaços de qualquer tamanho, inclusive no
// meio da marca — o tokenizador não respeita a marca como um token só.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_NANO_FILTRO_RAZAO_HPP
#define WINNEX_NANO_FILTRO_RAZAO_HPP

#include <cstring>
#include <string>
#include <vector>

namespace winnex_nano {

/**
 * Remove os blocos de raciocínio de um fluxo de texto, em pedaços.
 *
 * As marcas são dadas no construtor, na forma que o `config.json`/template do
 * modelo declara. Sem marcas, o filtro é passagem direta — e é o caso do 4B.
 *
 * Uso:
 *     FiltroRazao f({"<think>", "</think>"});
 *     for (cada pedaco) {
 *         std::string limpo = f.filtrar(pedaco);
 *         if (!limpo.empty()) emitir(limpo);
 *     }
 *     std::string resto = f.finalizar();
 *     if (!resto.empty()) emitir(resto);
 *
 * `filtrar` pode devolver vazio: um pedaço que abre a marca e ainda não a
 * fechou não tem nada a emitir, e é o comportamento correto.
 *
 * `finalizar` é obrigatório. Se o modelo abrir e nunca fechar (o teto de
 * tokens chegou antes), o que sobrou está DENTRO do raciocínio e é descartado;
 * mas um `<` que parecia o começo da marca e não era é devolvido aqui.
 */
class FiltroRazao {
public:
    FiltroRazao() = default;
    FiltroRazao(const std::string& abre, const std::string& fecha)
        : abre_(abre), fecha_(fecha) {}

    std::string filtrar(const std::string& pedaco) {
        if (abre_.empty() || fecha_.empty()) return pedaco;   // passagem direta
        bruto_ += pedaco;
        return consumir(false);
    }

    std::string finalizar() {
        if (abre_.empty() || fecha_.empty()) return std::string();
        return consumir(true);
    }

    /** Quantos caracteres foram descartados como raciocínio. Para o log. */
    std::size_t descartados() const { return descartados_; }
    bool viu_razao() const { return viu_razao_; }

private:
    std::string consumir(bool fim) {
        std::string saida;
        for (;;) {
            if (dentro_) {
                const std::size_t p = bruto_.find(fecha_);
                if (p == std::string::npos) {
                    // Nada a emitir: ou ainda estamos no raciocínio, ou o
                    // fechamento está partido entre dois pedaços. Guarda o
                    // sufixo que pode ser o começo dele.
                    const std::size_t guardar =
                        fim ? 0 : std::min(bruto_.size(), fecha_.size() - 1);
                    descartados_ += bruto_.size() - guardar;
                    bruto_.erase(0, bruto_.size() - guardar);
                    return saida;
                }
                descartados_ += p + fecha_.size();
                bruto_.erase(0, p + fecha_.size());
                dentro_ = false;
                continue;
            }
            const std::size_t p = bruto_.find(abre_);
            if (p == std::string::npos) {
                // Emite tudo, menos um sufixo que pode ser o começo da marca
                // partido entre pedaços. Sem isto, "<thi" seguido de "nk>"
                // passaria como texto.
                //
                // No `finalizar` (fim=true) não há pedaço seguinte: guardar
                // zero e emitir o resto é o que devolve o que foi retido.
                const std::size_t guardar =
                    fim ? 0 : std::min(bruto_.size(), abre_.size() - 1);
                saida.append(bruto_, 0, bruto_.size() - guardar);
                bruto_.erase(0, bruto_.size() - guardar);
                return saida;
            }
            // Antes da marca pode haver texto legítimo: emite e continua,
            // porque pode haver OUTRA marca depois.
            descartados_ += abre_.size();
            saida.append(bruto_, 0, p);
            bruto_.erase(0, p + abre_.size());
            dentro_ = true;
            viu_razao_ = true;
        }
    }

    std::string abre_;
    std::string fecha_;
    std::string bruto_;
    bool dentro_ = false;
    bool viu_razao_ = false;
    std::size_t descartados_ = 0;
};

}  // namespace winnex_nano

#endif  // WINNEX_NANO_FILTRO_RAZAO_HPP
