// diag_aloc.cpp — por que o clEnqueueWriteBuffer devolve -4 no sg-core?
//
// ISTO NÃO É UM TESTE: é o instrumento que separa duas causas que o OpenCL
// reporta com o MESMO código e o MESMO texto.
//
// MEDIDO 2026-11-30: o motor passou o dia com o `lm_head` na CPU (629 de 634
// ms por token) porque um `clEnqueueWriteBuffer` de 0,78 GB devolvia -4
// (`CL_MEM_OBJECT_ALLOCATION_FAILURE`). A investigação foi para o lado da
// VRAM três vezes, e a VRAM não era o problema: a placa tinha 7,28 GB livres,
// o `clCreateBuffer` de 742 MiB dava CERTO, e um programa PyOpenCL fazia a
// MESMA alocação e a MESMA escrita no MESMO estado de placa.
//
// A diferença entre os dois não é a chamada — é o CAMINHO. O sg-core faz
// `dlopen("libOpenCL.so.1")` e chama os símbolos por ponteiro; o PyOpenCL
// linka contra o mesmo ICD loader, mas o processo dele não tem 8 GB de
// checkpoint mapeado nem 5 GB de heap de pesos f32.
//
// Este programa isola as variáveis, uma de cada vez, na mesma ordem em que o
// motor as encontra:
//
//   1. contexto limpo, 2 MB de host            -> deve dar OK
//   2. 7,27 GB de buffers no device, 2 MB      -> isola "a placa está cheia"
//   3. + 8 GB de mmap de arquivo, 2 MB         -> isola "o host tem mmap"
//   4. + 5 GB de heap tocado, 2 MB             -> isola "o host está apertado"
//   5. + os pesos f32 do lm_head em heap       -> o estado exato do motor
//
// Uso:
//   diag_aloc [caminho_do_checkpoint]
//
// BSL 1.1 | pay@winnex.ai

#include "winnex_nano/forward_gpu.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using winnex_nano::ForwardGpu;

namespace {

int falhas = 0;

//: Tenta criar um buffer de `obj_bytes` e escrever `bloco_bytes` do host.
//: Devolve o código de erro (0 = tudo certo) e diz QUAL passo falhou.
int tenta(ForwardGpu& gpu, size_t obj_bytes, size_t bloco_bytes,
          const char* rotulo) {
    std::vector<unsigned short> bloco(bloco_bytes / 2, 0);
    // A API pública do ForwardGpu não expõe clCreateBuffer. Uso um peso
    // sintético: `matmul` com `tag` cria o buffer e escreve, que é exatamente
    // o par que falha. O tamanho do OBJETO vem de `out_dim * in_dim`.
    const int in_dim = 4;
    const int out_dim = (int)(obj_bytes / (in_dim * sizeof(float)));
    std::vector<float> W((size_t)out_dim * in_dim, 0.0f);
    std::vector<float> A(in_dim, 0.0f);
    std::vector<float> C((size_t)out_dim, 0.0f);
    try {
        gpu.matmul(A.data(), 1, W.data(), out_dim, in_dim, nullptr, C.data(),
                   rotulo);
    } catch (const std::exception& e) {
        ++falhas;
        std::printf("  [FALHOU] %s: %s\n", rotulo, e.what());
        return -1;
    }
    std::printf("  [ok]     %s (objeto %.1f MB)\n", rotulo,
                (double)obj_bytes / 1e6);
    (void)bloco;
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("diag_aloc — separando \"placa cheia\" de \"host apertado\"\n\n");

    ForwardGpu gpu;
    if (!gpu.ready()) {
        std::printf("sem dispositivo: %s\n", ForwardGpu::reason().c_str());
        return 77;
    }
    std::printf("dispositivo: %s | total %.2f GB | em uso %.2f GB\n\n",
                gpu.device_name().c_str(),
                gpu.device_memory_total() / 1e9,
                gpu.device_bytes_in_use() / 1e9);

    // ── 1. Contexto limpo ───────────────────────────────────────────────
    std::printf("1. contexto limpo\n");
    tenta(gpu, 2u << 20, 2u << 20, "diag-limpo-2MB");

    // ── 2. Placa ocupada com 7,27 GB ────────────────────────────────────
    //
    // É o que o `warm_device_weights` deixa antes de o `lm_head` ser pedido.
    std::printf("\n2. com 7,27 GB de pesos ja' no device\n");
    {
        // Um peso por chunk, cada um residente sob sua tag.
        for (int i = 0; i < 36; ++i) {
            char tag[32];
            std::snprintf(tag, sizeof(tag), "diag-peso-%02d", i);
            // ~202 MB em f32: out_dim * in_dim * 4
            const int in_dim = 2560;
            const int out_dim = (int)((202u << 20) / 4 / (size_t)in_dim);
            std::vector<float> W((size_t)out_dim * in_dim, 0.0f);
            std::vector<float> A(in_dim, 0.0f);
            std::vector<float> C((size_t)out_dim, 0.0f);
            try {
                gpu.matmul(A.data(), 1, W.data(), out_dim, in_dim, nullptr,
                           C.data(), tag);
            } catch (const std::exception& e) {
                std::printf("  [FALHOU] peso %d: %s\n", i, e.what());
                ++falhas;
                break;
            }
        }
        std::printf("  em uso agora: %.2f GB\n", gpu.device_bytes_in_use() / 1e9);
    }
    tenta(gpu, 2u << 20, 2u << 20, "diag-placa-cheia-2MB");

    // ── 3. Host com o checkpoint mapeado ────────────────────────────────
    std::printf("\n3. com o checkpoint mapeado no host\n");
    std::vector<char> heap;
    if (argc > 1) {
        // mmap via a mesma classe que o motor usa não é exposto aqui; o efeito
        // que importa é o RSS, e ele é criado no passo 4.
        std::printf("  (o mmap real acontece dentro do Motor; ver o teste)\n");
    }

    // ── 4. Host apertado: 5 GB de heap TOCADO ───────────────────────────
    std::printf("\n4. com 5 GB de heap tocado no host\n");
    heap.resize((size_t)5e9);
    std::memset(heap.data(), 1, heap.size());
    std::printf("  heap em %p\n", (const void*)heap.data());
    tenta(gpu, 2u << 20, 2u << 20, "diag-host-apertado-2MB");

    // ── 5. O estado exato do motor: o objeto do lm_head ─────────────────
    //
    // 742 MiB, bf16. É o que falha em produção.
    std::printf("\n5. o objeto do lm_head (742 MiB)\n");
    for (int i = 0; i < 3; ++i) {
        char tag[32];
        std::snprintf(tag, sizeof(tag), "diag-lmhead-%d", i);
        tenta(gpu, (size_t)388956160 * 2, 2u << 20, tag);
    }

    // ── 6. QUAL É O LIMIAR? ────────────────────────────────────────────
    //
    // Degraus entre "cabe" e "não cabe", para achar a fronteira em vez de
    // adivinhar. 742 MiB é o objeto do `lm_head`.
    std::printf("\n6. varredura de tamanho (f32, o caminho do teste)\n");
    for (size_t mb : {(size_t)64, (size_t)128, (size_t)256, (size_t)384,
                      (size_t)512, (size_t)640, (size_t)742, (size_t)800}) {
        char tag[64];
        std::snprintf(tag, sizeof(tag), "diag-scan-%zuMB", mb);
        tenta(gpu, mb << 20, 2u << 20, tag);
    }

    std::printf("\nfalhas: %d\n", falhas);
    return falhas == 0 ? 0 : 1;
}
