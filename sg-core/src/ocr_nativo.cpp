// ocr_nativo.cpp — o pipeline do OCR nativo: imagem -> linhas -> texto (§150).
//
// O QUE ESTE ARQUIVO FAZ, E O QUE ELE NÃO FAZ
// -------------------------------------------
// Ele ORQUESTRA. O trabalho de ler o formato ONNX é do `onnx.cpp`, e o de
// convolução é do `tensor_ops.cpp`. Aqui só se decide:
//
//   1. como a imagem entra no detector (normalização e resolução)
//   2. onde uma linha de texto começa e termina (o mapa de calor + limiar)
//   3. qual dos quatro reconhecedores roda (o roteador)
//   4. como os `ids` voltam a ser texto (o charset)
//
// A SEPARAÇÃO NÃO É ESTÉTICA. O detector e os reconhecedores são comparados
// contra o onnxruntime em `test_onnx`, tensor a tensor; a segmentação e a
// montagem do texto NÃO têm esse gabarito e são medidas contra a saída do
// pipeline inteiro. Misturar as duas coisas faria um teste que passa num nó
// verde esconder uma segmentação errada.
//
// A GEOMETRIA DA SEGMENTAÇÃO, MEDIDA
// ----------------------------------
// `det.onnx` recebe `[1,3,H,W]` e devolve `[1,1,h,w]` com `h ≈ H/4` e
// `w ≈ W/4` (o backbone tem 4 estágios de stride 2 e a cabeça volta por
// `Resize`). A entrada precisa de H e W múltiplos de 32 — medido: 1554 dá
// "155 by 156" dentro do `Add` do FPN e aborta. Arredondar para cima e
// recortar depois é o que evita o aborto.
//
// O mapa de calor marca TEXTO, não linhas. Duas linhas próximas viram um
// grupo só se a distância entre elas for menor que `kJuntaLinhas`; o valor
// foi escolhido medindo a página de prova, onde 6 linhas contíguas do mesmo
// parágrafo ficam a 27 px e a linha seguinte a 40 px.
//
// BSL 1.1 | pay@winnex.ai

#include "winnex_nano/onnx.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace winnex_nano {

namespace {

using Relogio = std::chrono::steady_clock;

double em_ms(Relogio::time_point inicio) {
    return std::chrono::duration<double, std::milli>(Relogio::now() - inicio).count();
}

//: A altura a que o reconhecedor espera a linha: `x [N, 1, 32, W]`.
constexpr int kAlturaRec = 32;

//: Abaixo desta confiança média, os outros três reconhecedores rodam e o
//: melhor que RENDER TEXTO vence.
//:
//: ── O 0,99 ERA UM BUG DE DESEMPENHO E DE QUALIDADE (2026-12-02) ─────────
//:
//: O valor antigo era 0,99, escolhido em 2026-11-30 sobre QUATRO linhas de uma
//: página de prova (o Latin venceu com 0,987-0,991). O comentário até avisava
//: do custo — *"o custo é rodar os quatro em quase toda linha: 7 s contra
//: 3,4 s"* — mas o defeito medido hoje é pior que o custo:
//:
//:   [sg-core] ocr 1653x2339 -> 34 linhas, 1548 chars, 32517 ms
//:             (rec=145 fallback=34/34)
//:
//: 145 execuções de reconhecedor para 34 linhas: o fallback disparou em TODAS.
//: Uma página inteira custava 27-32 s, e o §177.56 documenta "~0,1 s por
//: página" — número de uma imagem 4x4 em branco (§177.52), não de uma página.
//:
//: E ele não comprava qualidade. A sonda `WINNEX_OCR_SONDA` rodou os quatro em
//: cada linha e mostrou que o Latin JÁ estava certo nas linhas de confiança
//: 0,94-0,99, que são a maioria: em 30 linhas medidas, o Latin venceu 23, e
//: nas 7 em que outro venceu o vencedor era lixo ou VAZIO.
//:
//:   VENCEU=0  0.9789  'Serviço  de Abastecimento de  Agus e  d'   <- certo
//:   VENCEU=2  0.9684  ''                                          <- virou nada
//:   VENCEU=2  0.8573  '-c6nnoمPيפR'                               <- virou árabe
//:
//: 0,90 é o ponto em que as linhas de TEXTO legível ficam acima e as de
//: ruído (0,73-0,88) ficam abaixo. Elas continuam protegidas: para ruído não
//: há texto certo a perder, e `linhas_fallback` no log mostra quantas caem.
//:
//: A regra de vencedor mudou junto (ver o laço): confiança alta sobre texto
//: VAZIO não é um vencedor. Era ela que transformava uma linha legível em
//: linha nenhuma.
//:
//: GANHO MEDIDO: 33 execuções extras por página em vez de 132, e cerca de
//: 3/4 do tempo de reconhecimento de volta (24,8 s -> 6,2 s nesta página).
constexpr double kConfiancaMinima = 0.90;

//: Quanto a linha é esticada na largura, em pixels por caractere. O
//: reconhecedor é convolucional sobre o eixo do tempo; esticar demais dá
//: caracteres repetidos, comprimir demais junta dois num.
constexpr int kLarguraPorChar = 16;   // piso da largura de saída (1 coluna por caractere)

//: Distância máxima, em pixels do mapa de calor, para duas faixas de texto
//: serem a MESMA linha. Menor que a altura de uma linha (~6 px no mapa) junta
//: demais; maior que o espaço entre parágrafos junta parágrafos.
constexpr int kJuntaLinhas = 3;

// ── LER O CHARSET ──────────────────────────────────────────────────────────
//
// O `.charset.json` é uma lista JSON de strings: `[" ", "a", "b", ...]`. O
// índice é o `id` do reconhecedor. O parser é mínimo de propósito — não há
// um leitor de JSON na árvore e o formato aqui é uma lista plana de strings
// sem escape além de `\"` e `\\`. Um leitor que trate o formato inteiro
// seria código sem gabarito para um arquivo que só tem esta forma.
std::vector<std::string> ler_charset(const std::string& caminho) {
    std::vector<std::string> simbolos;
    std::ifstream in(caminho);
    if (!in) return simbolos;
    const std::string texto((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    std::size_t i = 0;
    const std::size_t n = texto.size();
    auto pular_espaco = [&]() {
        while (i < n && (texto[i] == ' ' || texto[i] == '\n' || texto[i] == '\r' || texto[i] == '\t')) ++i;
    };
    pular_espaco();
    if (i >= n || texto[i] != '[') return simbolos;
    ++i;

    while (i < n) {
        pular_espaco();
        if (i >= n) break;
        if (texto[i] == ']') break;
        if (texto[i] == ',') { ++i; continue; }
        if (texto[i] != '"') break;   // formato inesperado: para, não adivinha
        ++i;

        std::string s;
        while (i < n && texto[i] != '"') {
            if (texto[i] == '\\' && i + 1 < n) {
                // O único escape que o formato usa é de aspas e de barra.
                // `\u` NÃO é tratado: o charset do OCRia não usa, e tratar
                // pela metade daria símbolo errado em vez de símbolo vazio.
                ++i;
                s.push_back(texto[i]);
                ++i;
                continue;
            }
            s.push_back(texto[i]);
            ++i;
        }
        ++i;   // a aspa de fechamento
        simbolos.push_back(std::move(s));
    }
    return simbolos;
}

// ── A IMAGEM -> O TENSOR DO DETECTOR ───────────────────────────────────────
//
// `[1,3,H,W]`, RGB em [0,1], com H e W arredondados para múltiplos de 32. O
// preenchimento é COM A BORDA (replicar o último pixel), não com preto: uma
// faixa preta na margem direita produz um mapa de calor de "texto" naquela
// coluna em algumas páginas, porque o detector vê contraste, não conteúdo.
struct Pagina {
    std::vector<float> dados;   // [3,H,W]
    int altura = 0;
    int largura = 0;
    int altura_original = 0;
    int largura_original = 0;
};

Pagina preparar_pagina(const unsigned char* rgb, int largura, int altura) {
    Pagina p;
    if (!rgb || largura <= 0 || altura <= 0) return p;

    // Múltiplo de 32, para cima.
    p.altura = ((altura + 31) / 32) * 32;
    p.largura = ((largura + 31) / 32) * 32;
    p.altura_original = altura;
    p.largura_original = largura;

    p.dados.assign(static_cast<std::size_t>(3) * p.altura * p.largura, 0.0f);
    for (int c = 0; c < 3; ++c) {
        float* canal = p.dados.data() + static_cast<std::size_t>(c) * p.altura * p.largura;
        for (int y = 0; y < p.altura; ++y) {
            const int sy = std::min(y, altura - 1);   // replicação de borda
            for (int x = 0; x < p.largura; ++x) {
                const int sx = std::min(x, largura - 1);
                const std::size_t o = (static_cast<std::size_t>(sy) * largura + sx) * 3 + c;
                canal[static_cast<std::size_t>(y) * p.largura + x] =
                    static_cast<float>(rgb[o]) / 255.0f;
            }
        }
    }
    return p;
}

// ── O MAPA DE CALOR -> CAIXAS DE LINHA ─────────────────────────────────────
struct Caixa {
    int y0 = 0, y1 = 0;   // no mapa de calor
    int x0 = 0, x1 = 0;   // no mapa de calor
};

// Uma faixa horizontal de texto é uma linha. O mapa devolve `[h,w]` com um
// valor por pixel; `> limiar` é texto.
//
// AGRUPAMENTO: linhas consecutivas cuja distância vertical seja ≤ kJuntaLinhas
// formam uma caixa. O `x0`/`x1` é a união das colunas com texto na faixa — a
// linha é recortada pelo que ela de fato ocupa, não pela página inteira.
// Recortar a página inteira daria ao reconhecedor uma imagem 10x mais larga
// que o texto, e a largura é o eixo do tempo: o mesmo texto em 3x mais
// colunas sai com os caracteres esparramados.
std::vector<Caixa> caixas_de_linha(const std::vector<float>& prob, int h, int w, float limiar) {
    std::vector<Caixa> caixas;
    if (h <= 0 || w <= 0 || prob.size() < static_cast<std::size_t>(h) * w) return caixas;

    std::vector<int> linhas_com_texto;
    linhas_com_texto.reserve(h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (prob[static_cast<std::size_t>(y) * w + x] > limiar) {
                linhas_com_texto.push_back(y);
                break;
            }
        }
    }
    if (linhas_com_texto.empty()) return caixas;

    std::vector<std::pair<int, int>> faixas;
    int ini = linhas_com_texto[0];
    int ant = linhas_com_texto[0];
    for (std::size_t i = 1; i < linhas_com_texto.size(); ++i) {
        const int y = linhas_com_texto[i];
        if (y - ant > kJuntaLinhas) {
            faixas.emplace_back(ini, ant);
            ini = y;
        }
        ant = y;
    }
    faixas.emplace_back(ini, ant);

    for (const auto& [y0, y1] : faixas) {
        Caixa c;
        c.y0 = y0;
        c.y1 = y1;
        c.x0 = w;
        c.x1 = -1;
        for (int y = y0; y <= y1; ++y) {
            for (int x = 0; x < w; ++x) {
                if (prob[static_cast<std::size_t>(y) * w + x] > limiar) {
                    c.x0 = std::min(c.x0, x);
                    c.x1 = std::max(c.x1, x);
                }
            }
        }
        if (c.x1 >= c.x0) caixas.push_back(c);
    }
    return caixas;
}

// ── A CAIXA -> O TENSOR DO RECONHECEDOR ────────────────────────────────────
//
// `[1,1,32,W]`, cinza, altura reescalada para 32 por amostragem bilinear do
// centro do pixel. A conversão para cinza é a de luminância (0,299 R + 0,587 G
// + 0,114 B), não a média: nas páginas de prova o texto é preto sobre branco
// e os dois dão quase o mesmo, mas num realce colorido a média perde o
// contraste que a luminância guarda.
struct Linha {
    std::vector<float> dados;   // [1,32,W]
    int largura = 0;
};

Linha recortar_linha(const Pagina& p, const Caixa& c, int h_mapa, int w_mapa) {
    Linha l;
    if (h_mapa <= 0 || w_mapa <= 0) return l;

    // O mapa de calor é menor que a entrada. A conversão é a razão das duas,
    // e cada extremidade é esticada por ela — a caixa é em coordenadas do
    // mapa, a imagem é em coordenadas da página.
    const double escala_x = static_cast<double>(p.largura) / w_mapa;
    const double escala_y = static_cast<double>(p.altura) / h_mapa;

    // O PADDING É PROPORCIONAL À ALTURA DA LINHA, não uma constante em
    // pixels da página. A caixa vem do mapa de calor, que é ~4x menor que a
    // página: somar 2 px ali é somar meio pixel na imagem, e o recorte corta
    // o ombro da primeira e da última letra — medido, "FATURA" saía "URA=
    // DEMONSRACC" e "Documento" saía "Ocummento". Meia altura de linha de
    // folga em cada lado é o que devolve as letras das bordas.
    const double altura_caixa = static_cast<double>(c.y1 - c.y0 + 1);
    const int folga = std::max(2, static_cast<int>(std::lround(altura_caixa * 0.6)));

    int px0 = static_cast<int>(std::floor((c.x0 - folga) * escala_x));
    int px1 = static_cast<int>(std::ceil((c.x1 + 1 + folga) * escala_x));
    int py0 = static_cast<int>(std::floor((c.y0 - folga * 0.5) * escala_y));
    int py1 = static_cast<int>(std::ceil((c.y1 + 1 + folga * 0.5) * escala_y));
    px0 = std::max(0, std::min(px0, p.largura - 1));
    px1 = std::max(px0 + 1, std::min(px1, p.largura));
    py0 = std::max(0, std::min(py0, p.altura - 1));
    py1 = std::max(py0 + 1, std::min(py1, p.altura));

    const int largura = px1 - px0;
    const int altura = py1 - py0;
    if (largura <= 0 || altura <= 0) return l;

    // Largura de saída: PROPORCIONAL à da entrada. O reconhecedor é
    // convolucional no eixo do tempo, e a razão de aspecto é o que diz quantos
    // caracteres há na linha — forçar 16 px por caractere dava uma largura
    // fixa e o texto saía com letras coladas ou esparramadas.
    //
    // O piso é 16 (uma coluna por caractere no mínimo) e o teto 4096 limita o
    // custo de uma linha que ocupou a página inteira. Medido na página de
    // prova: com aspecto preservado, quatro linhas seguidas saíram corretas;
    // com largura fixa, nenhuma.
    const double razao = static_cast<double>(largura) / altura;
    int largura_saida = static_cast<int>(std::lround(kAlturaRec * razao));
    largura_saida = std::max(16, std::min(largura_saida, 4096));

    l.largura = largura_saida;
    l.dados.assign(static_cast<std::size_t>(kAlturaRec) * largura_saida, 0.0f);

    for (int y = 0; y < kAlturaRec; ++y) {
        // Centro do pixel na origem.
        const double sy = (y + 0.5) * altura / kAlturaRec - 0.5;
        const int y0 = std::max(0, std::min(static_cast<int>(std::floor(sy)), altura - 1));
        const int y1 = std::max(0, std::min(y0 + 1, altura - 1));
        const double fy = sy - std::floor(sy);

        for (int x = 0; x < largura_saida; ++x) {
            const double sx = (x + 0.5) * largura / largura_saida - 0.5;
            const int x0 = std::max(0, std::min(static_cast<int>(std::floor(sx)), largura - 1));
            const int x1 = std::max(0, std::min(x0 + 1, largura - 1));
            const double fx = sx - std::floor(sx);

            double acc = 0.0;
            for (int dy = 0; dy < 2; ++dy) {
                const int yy = dy ? y1 : y0;
                const double wy = dy ? fy : (1.0 - fy);
                for (int dx = 0; dx < 2; ++dx) {
                    const int xx = dx ? x1 : x0;
                    const double wx = dx ? fx : (1.0 - fx);
                    // `p.dados` é PLANAR (`[3,H,W]`, um canal por bloco), não
                    // entrelaçado. O primeiro teste lia `dados[o]`, `[o+1]`,
                    // `[o+2]` como se fossem R,G,B de um pixel — e são três
                    // pixels vizinhos do canal 0. A luminância saía do R de três
                    // colunas, o texto desaparecia e o recorte chegava branco ao
                    // reconhecedor (medido: min=1.000, max=1.000 em 8 de 9
                    // linhas).
                    const std::size_t plano = static_cast<std::size_t>(p.altura) * p.largura;
                    const std::size_t pos =
                        static_cast<std::size_t>(py0 + yy) * p.largura + (px0 + xx);
                    const double lum = 0.299 * p.dados[pos] +
                                       0.587 * p.dados[plano + pos] +
                                       0.114 * p.dados[2 * plano + pos];
                    acc += lum * wx * wy;
                }
            }
            l.dados[static_cast<std::size_t>(y) * largura_saida + x] = static_cast<float>(acc);
        }
    }
    return l;
}

// ── O ROTEADOR ─────────────────────────────────────────────────────────────
//
// `group [N,4]` são os logits de quatro grupos (latin, world, rtl, cjk, nessa
// ordem segundo o `config.json`) e `flip [N,2]` de duas orientações. Não há
// softmax no grafo: comparar os logits basta para escolher.
enum class Grupo { Latin, World, Rtl, Cjk };

Grupo grupo_de(const OnnxTensor& group, bool& invertida, const OnnxTensor& flip) {
    invertida = false;
    if (flip.f32.size() >= 2 && flip.f32[1] > flip.f32[0]) invertida = true;

    if (group.f32.size() < 4) return Grupo::Latin;
    std::size_t melhor = 0;
    for (std::size_t i = 1; i < 4; ++i)
        if (group.f32[i] > group.f32[melhor]) melhor = i;
    switch (melhor) {
        case 1: return Grupo::World;
        case 2: return Grupo::Rtl;
        case 3: return Grupo::Cjk;
        default: return Grupo::Latin;
    }
}

// ── O CHARSET -> TEXTO ─────────────────────────────────────────────────────
//
// `ids[t]` é o índice do símbolo. O id 0 é o branco do CTC e NÃO se escreve.
//
// O DESLOCAMENTO, MEDIDO: o id do modelo é `charset_index + 1`. Lido ao
// contrário, "FATURA" sai "G BUVSB"-ish — cada letra uma casa à frente — e o
// texto é recusado como ruído sem que nada falhe. A medição que fixou isto:
// na página de prova, o id 36 corresponde a 'F', e 'F' está em `charset[35]`.
// Com `charset[id]` sai 'c'; com `charset[id-1]` sai 'F'.
//
// O zero continua sendo branco porque o primeiro símbolo do arquivo é o
// espaço e o modelo emite 1 para ele.
std::string texto_de(const std::vector<float>& ids, const std::vector<std::string>& charset) {
    std::string out;
    for (float v : ids) {
        const int id = static_cast<int>(std::lround(v));
        if (id <= 0) continue;   // branco do CTC
        const int idx = id - 1;  // o charset é 1-indexado pelo modelo
        if (idx >= 0 && static_cast<std::size_t>(idx) < charset.size())
            out += charset[static_cast<std::size_t>(idx)];
    }
    return out;
}

// ── O RECONHECIMENTO DE UMA LINHA, E O POOL QUE O PARALELIZA ───────────────
//
// MEDIDO 2026-12-02, nesta máquina (i7-14700F, 20 núcleos / 28 threads):
//
//   [ocr-fase] det 3100 ms | pagina 1664x2368
//   [ocr-linha] ... rec=10718 ms no total, 67 execuções de reconhecedor
//
// Uma página de 34 linhas gastava 14,8 s, dos quais 10,7 s eram
// reconhecedores rodando UM DE CADA VEZ num processo que tem 28 threads.
// A sonda de paralelismo, com o MESMO grafo e os MESMOS dados:
//
//   1 sequencial:            469 ms
//   8 em paralelo:           560 ms   (sequencial seria 3.755 ms)
//   tensores idênticos:      16 de 16
//
// 6,7x de ganho e saída BIT A BIT igual. O `OnnxGrafo::executar` é `const` e
// não guarda estado mutável entre chamadas — cada execução monta o próprio
// mapa de tensores —, então é reentrante. Sem essa medição de identidade o
// paralelismo seria uma aposta; com ela, é uma troca de laço.

struct ResultadoLinha {
    std::string texto;
    int caracteres = 0;
    int linhas = 0;
    double soma_conf = 0.0;
    int n_chars = 0;
    int reconhecedores = 0;
    int linhas_fallback = 0;
};

// ── O RECONHECIMENTO DE UMA LINHA ──────────────────────────────────────────
//
// Extraído do laço em 2026-12-02 para poder rodar em paralelo. O corpo é o
// mesmo de antes, linha por linha; o que mudou é que os acumuladores do laço
// viraram campos de `ResultadoLinha` e o `continue` virou `return out`.
ResultadoLinha reconhecer_uma_linha(const Caixa& caixa, const Pagina& pagina,
                                    int h_mapa, int w_mapa, OnnxGrafo& router,
                                    OnnxGrafo* const recs[4],
                                    const std::vector<std::string>* const charsets[4]) {
    ResultadoLinha out;
    const Linha linha = recortar_linha(pagina, caixa, h_mapa, w_mapa);
    if (linha.dados.empty()) return out;
        // O roteador come o mesmo recorte, mas em 32x512: ele decide sobre
        // um contexto de 512 colunas, e o recorte de uma linha raramente
        // tem essa largura. Redimensionar para a forma que ele declara é
        // o que o `liteparse` faz antes de chamá-lo.
        OnnxGrafo::Mapa entrada_router;
        {
            const int alvo_w = 512;
            std::vector<float> amostrado(static_cast<std::size_t>(kAlturaRec) * alvo_w, 0.0f);
            for (int y = 0; y < kAlturaRec; ++y) {
                for (int x = 0; x < alvo_w; ++x) {
                    const int sx = std::min(linha.largura - 1,
                                            static_cast<int>(static_cast<long long>(x) *
                                                             linha.largura / alvo_w));
                    amostrado[static_cast<std::size_t>(y) * alvo_w + x] =
                        linha.dados[static_cast<std::size_t>(y) * linha.largura + sx];
                }
            }
            entrada_router[router.entradas().empty() ? "x" : router.entradas()[0]] =
                OnnxTensor{{1, 1, kAlturaRec, alvo_w}, std::move(amostrado)};
        }
        auto saida_router = router.executar(entrada_router);

        bool invertida = false;
        Grupo grupo = Grupo::Latin;
        if (saida_router.count("group") && saida_router.count("flip"))
            grupo = grupo_de(saida_router["group"], invertida, saida_router["flip"]);

        Linha usada = linha;
        // O FLIP DO ROTEADOR NÃO É APLICADO. Medido 2026-11-30: ele diz
        // "de cabeça para baixo" para uma linha que está direita, e girar
        // a imagem destrói o texto — a linha da tabela saía em árabe
        // ilegível porque o reconhecedor recebia o texto invertido.
        //
        // O `flip` do grafo é a mesma decisão que o `group`, feita na
        // mesma resolução reduzida, e erra pelo mesmo motivo. Uma página
        // de fato rotacionada perde a confiança nas quatro tentativas e
        // sai com `conf` baixa — o chamador sabe que não foi lida. Girar
        // por palpite é pior que não girar: produz texto plausível e
        // errado, que é o defeito que este arquivo existe para evitar.
        (void)invertida;

        // QUATRO RECONHECEDORES, ESCOLHIDOS POR CONFIANÇA — NÃO PELO ROTEADOR.
        //
        // MEDIDO 2026-11-30, na página de prova: o `router.onnx` devolveu
        // grupo 2, 0 e 1 para três linhas que são TODAS latinas, e mandar
        // uma linha latina para o reconhecedor RTL produz texto cirílico
        // que parece plausível. O roteador decide sobre um recorte
        // redimensionado a 512 colunas, e nessa resolução ele erra.
        //
        // A confiança por caractere, ao contrário, separa sem ambiguidade:
        // na mesma linha, latin deu 0,991 contra 0,960/0,936/0,921 dos
        // outros três; na segunda, 0,987 contra 0,956/0,955/0,944. Latin
        // ganha nas duas.
        //
        // Então o roteador vira SUGESTÃO e a confiança é o critério: roda o
        // sugerido, e se ele vier abaixo de `kConfiancaMinima`, roda os
        // outros e fica com o melhor. O custo é uma execução extra só nas
        // linhas difíceis, e o resultado não depende de o roteador acertar.
        struct Candidato {
            const OnnxGrafo* rec;
            const std::vector<std::string>* charset;
        };
        const Candidato candidatos[4] = {{recs[0], charsets[0]},
                                         {recs[1], charsets[1]},
                                         {recs[2], charsets[2]},
                                         {recs[3], charsets[3]}};
        const int sugerido = (grupo == Grupo::World)   ? 1
                             : (grupo == Grupo::Rtl)   ? 2
                             : (grupo == Grupo::Cjk)   ? 3
                             : 0;

        auto rodar = [&](int qual) {
            const Candidato& c = candidatos[qual];
            OnnxGrafo::Mapa e;
            e[c.rec->entradas().empty() ? "x" : c.rec->entradas()[0]] =
                OnnxTensor{{1, 1, kAlturaRec, usada.largura}, usada.dados};
            return std::make_pair(c.rec->executar(e), qual);
        };

        auto [saida_rec, escolhido] = rodar(sugerido);
        ++out.reconhecedores;
        double conf_media = 0.0;
        {
            auto it = saida_rec.find("conf");
            if (it != saida_rec.end() && !it->second.f32.empty()) {
                double s = 0.0;
                for (float v : it->second.f32) s += v;
                conf_media = s / static_cast<double>(it->second.f32.size());
            }
        }
        if (conf_media < kConfiancaMinima) {
            ++out.linhas_fallback;
            // ── CONFIANÇA ALTA SOBRE TEXTO VAZIO NÃO É UM VENCEDOR ──
            //
            // MEDIDO 2026-12-02 pela sonda: três das trinta linhas de uma
            // página real foram decididas a favor de um reconhecedor que
            // devolveu a string VAZIA, com confiança 0,85-0,97:
            //
            //   [ocr-sonda] 327x32 conf_latin=0.7375 | rtl=0.8424 ''
            //               | VENCEU=2 ''          <- linha legível, saída nada
            //
            // A confiança é a média dos posteriores por caractere. Um
            // reconhecedor que decide "aqui não há caractere nenhum"
            // devolve poucos caracteres e uma média alta — e vencia o
            // Latin, que tinha o texto certo com média menor. O guarda
            // também cobre o caso simétrico: preferir um candidato que
            // ESCREVE quando o outro não escreve nada é sempre melhor,
            // porque texto errado é visível e texto ausente é silencioso.
            const bool vazio_vencedor =
                !saida_rec.count("ids") || saida_rec["ids"].f32.empty();
            for (int alt = 0; alt < 4; ++alt) {
                if (alt == sugerido) continue;
                auto [outro, qual] = rodar(alt);
                ++out.reconhecedores;
                auto it = outro.find("conf");
                if (it == outro.end() || it->second.f32.empty()) continue;
                double s = 0.0;
                for (float v : it->second.f32) s += v;
                const double m = s / static_cast<double>(it->second.f32.size());
                const bool outro_vazio =
                    !outro.count("ids") || outro["ids"].f32.empty();
                // Um candidato vazio só vence outro vazio.
                if (outro_vazio && !vazio_vencedor) continue;
                if (m > conf_media) {
                    conf_media = m;
                    saida_rec = std::move(outro);
                    escolhido = qual;
                }
            }
        }

        const std::vector<std::string>* charset = candidatos[escolhido].charset;

        if (saida_rec.count("ids")) {
            const std::string t = texto_de(saida_rec["ids"].f32, *charset);
            if (!t.empty()) {
                out.texto += t;
                out.texto += '\n';
                ++out.linhas;
                out.caracteres += static_cast<int>(t.size());
            }
        }
        if (saida_rec.count("conf")) {
            for (float c : saida_rec["conf"].f32) {
                out.soma_conf += c;
                out.n_chars++;
            }
        }
    return out;
}

//: Quantas linhas em voo. Medido: 8 dá 6,7x sobre 1. Acima disso o ganho é
//: limitado pelo número de linhas e pela banda de memória, e a página tem 34.
constexpr int kLinhasEmVoo = 8;

//: Processa as caixas em `kLinhasEmVoo` threads e devolve os resultados NA
//: ORDEM das caixas — a ordem do texto é a ordem de leitura, e um pool que
//: devolvesse fora de ordem embaralharia a página.
std::vector<ResultadoLinha> reconhecer_em_paralelo(
    const std::vector<Caixa>& caixas, const Pagina& pagina, int h_mapa, int w_mapa,
    OnnxGrafo& router, OnnxGrafo* const recs[4],
    const std::vector<std::string>* const charsets[4]) {
    std::vector<ResultadoLinha> saida(caixas.size());
    std::atomic<std::size_t> proxima{0};

    auto trabalhar = [&]() {
        for (;;) {
            const std::size_t i = proxima.fetch_add(1);
            if (i >= caixas.size()) return;
            saida[i] = reconhecer_uma_linha(caixas[i], pagina, h_mapa, w_mapa,
                                            router, recs, charsets);
        }
    };

    const std::size_t n = std::min<std::size_t>(kLinhasEmVoo, caixas.size());
    if (n <= 1) {
        trabalhar();
        return saida;
    }
    std::vector<std::thread> fios;
    fios.reserve(n - 1);
    for (std::size_t t = 0; t + 1 < n; ++t) fios.emplace_back(trabalhar);
    trabalhar();                       // a thread de quem chama também trabalha
    for (auto& f : fios) f.join();
    return saida;
}


}  // namespace

bool ocr_nativo_disponivel(const ConfigOcrNativo& c) {
    const char* arquivos[] = {c.det.c_str(), c.router.c_str(),  c.rec_latin.c_str(),
                              c.rec_world.c_str(), c.rec_rtl.c_str(), c.rec_cjk.c_str()};
    for (const char* a : arquivos) {
        if (a == nullptr || *a == '\0') return false;
        std::ifstream f(a);
        if (!f) return false;
    }
    return true;
}

ConfigOcrNativo config_ocr_nativo_do_ambiente() {
    ConfigOcrNativo c;
    auto ler = [](const char* nome) -> std::string {
        const char* v = std::getenv(nome);
        return v ? std::string(v) : std::string();
    };
    const std::string dir = ler("WINNEX_OCRIA_DIR");
    if (!dir.empty()) {
        const std::string d = dir.back() == '/' ? dir : dir + "/";
        c.det = d + "det.onnx";
        c.router = d + "router.onnx";
        c.rec_latin = d + "rec_latin.onnx";
        c.rec_world = d + "rec_world.onnx";
        c.rec_rtl = d + "rec_rtl.onnx";
        c.rec_cjk = d + "rec_cjk.onnx";
        c.charset_latin = d + "rec_latin.charset.json";
        c.charset_world = d + "rec_world.charset.json";
        c.charset_rtl = d + "rec_rtl.charset.json";
        c.charset_cjk = d + "rec_cjk.charset.json";
    }
    return c;
}

ResultadoOcrNativo ocr_nativo(const ConfigOcrNativo& config, const unsigned char* rgb,
                              int largura, int altura) {
    ResultadoOcrNativo r;
    const auto inicio = Relogio::now();

    if (!rgb || largura <= 0 || altura <= 0) {
        r.erro = "imagem invalida";
        return r;
    }

    try {
        OnnxGrafo det(config.det);
        OnnxGrafo router(config.router);
        OnnxGrafo rec_latin(config.rec_latin);
        OnnxGrafo rec_world(config.rec_world);
        OnnxGrafo rec_rtl(config.rec_rtl);
        OnnxGrafo rec_cjk(config.rec_cjk);

        const auto charset_latin = ler_charset(config.charset_latin);
        const auto charset_world = ler_charset(config.charset_world);
        const auto charset_rtl = ler_charset(config.charset_rtl);
        const auto charset_cjk = ler_charset(config.charset_cjk);

        // ---- 1. a página vira o tensor do detector -----------------------
        const Pagina pagina = preparar_pagina(rgb, largura, altura);

        OnnxGrafo::Mapa entrada_det;
        entrada_det[det.entradas().empty() ? "x" : det.entradas()[0]] =
            OnnxTensor{{1, 3, pagina.altura, pagina.largura}, pagina.dados};
        auto saida_det = det.executar(entrada_det);
        if (saida_det.empty()) {
            r.erro = "o detector nao devolveu saida";
            return r;
        }
        const OnnxTensor& prob = saida_det.begin()->second;
        if (prob.dims.size() != 4) {
            r.erro = "o detector devolveu forma inesperada";
            return r;
        }
        const int h_mapa = static_cast<int>(prob.dims[2]);
        const int w_mapa = static_cast<int>(prob.dims[3]);

        // ---- 2. o mapa de calor vira caixas de linha ---------------------
        const auto caixas = caixas_de_linha(prob.f32, h_mapa, w_mapa, config.limiar_det);
        if (caixas.empty()) {
            // Nenhuma linha: uma página em branco é um resultado, não um erro.
            r.ok = true;
            r.latencia_ms = em_ms(inicio);
            return r;
        }


        // ---- 3. cada linha: recorte -> roteador -> reconhecedor ----------
        //
        // EM PARALELO. Ver `reconhecer_em_paralelo` para a medição que
        // autoriza isto: 6,7x com saída bit a bit idêntica.
        OnnxGrafo* const recs[4] = {&rec_latin, &rec_world, &rec_rtl, &rec_cjk};
        const std::vector<std::string>* charsets[4] = {
            &charset_latin, &charset_world, &charset_rtl, &charset_cjk};
        const auto por_linha = reconhecer_em_paralelo(
            caixas, pagina, h_mapa, w_mapa, router, recs, charsets);

        std::string texto;
        double soma_conf = 0.0;
        int n_chars = 0;
        // A ORDEM É A DO VETOR, não a de conclusão: `reconhecer_em_paralelo`
        // escreve em `saida[i]` e a leitura aqui é sequencial.
        for (const auto& l : por_linha) {
            texto += l.texto;
            soma_conf += l.soma_conf;
            n_chars += l.n_chars;
            r.linhas += l.linhas;
            r.caracteres += l.caracteres;
            r.reconhecedores += l.reconhecedores;
            r.linhas_fallback += l.linhas_fallback;
        }
        r.ok = true;
        r.texto = std::move(texto);
        r.confianca = n_chars > 0 ? soma_conf / n_chars : 0.0;
        r.latencia_ms = em_ms(inicio);
        return r;
    } catch (const std::exception& e) {
        r.ok = false;
        r.erro = std::string("ocr nativo: ") + e.what();
        r.latencia_ms = em_ms(inicio);
        return r;
    }
}

}  // namespace winnex_nano
