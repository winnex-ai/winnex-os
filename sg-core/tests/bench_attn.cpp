// bench_attn.cpp — a atenção medida nos contextos que o produto usa.
//
// POR QUE ESTE TESTE EXISTE
// -------------------------
// MEDIDO 2026-11-30, depois de o `lm_head` voltar para o dispositivo, no
// serviço de produção (Qwen3-4B, modo `device`, `WINNEX_KV_RESIDENT=0`):
//
//   attn=2.00  norm=0.69  mlp=0.28  qkv=0.11  oproj=0.08  NAO_MEDIDO=0.92
//                                                       ms por camada
//
// A atenção é 50% da camada e o token custa 138,8 ms. O `lm_head` já está em
// 2,6 ms. O próximo gargalo é este, e ele CRESCE com o contexto — que é
// exatamente a direção em que um turno de demo vai.
//
// O QUE MEDIR, E POR QUE IMPORTA
// ------------------------------
// O kernel `attention_device_kv` faz TRÊS passadas sobre K por cabeça (uma
// para o máximo, uma para o denominador, uma para o resultado), em f32, e a
// terceira relê K de novo. O volume por token em ctx=2048 é 1,8 GB em f32.
// A 448 GB/s isso são 4 ms de banda pura, contra os 2 ms medidos — ou seja,
// **já está no teto de banda**, e o único jeito de baixar é mover menos bytes.
//
// Este banco mede o kernel como ele está e a banda efetiva, para que a decisão
// de reescrevê-lo (bf16, uma ou duas passadas em vez de três) seja tomada com
// número, não por intuição.
//
// Uso:
//   bench_attn [--ctx N] [--reps N]
//
// BSL 1.1 | pay@winnex.ai

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <CL/cl.h>
#include <dlfcn.h>

// ── O LOADER É POR `dlopen`, COMO NO `sg_core` ────────────────────────────
//
// O motor não linka contra `libOpenCL`: ele a abre em tempo de execução
// (`load_opencl`). Ligar este banco direto contra a biblioteca o faria medir
// um caminho de chamada DIFERENTE do produto — e num trabalho que existe para
// comparar com o produto, isso é o defeito mais caro possível.
//
// A `libOpenCL.so.1` não tem symlink de desenvolvimento nesta máquina
// (`-lOpenCL` não resolve), o que é mais um motivo: o caminho do produto é o
// que funciona.
namespace {

struct Api {
    cl_int (*clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
    cl_int (*clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
    cl_int (*clGetDeviceInfo)(cl_device_id, cl_device_info, size_t, void*, size_t*);
    cl_context (*clCreateContext)(const cl_context_properties*, cl_uint, const cl_device_id*,
                                  void (*)(const char*, const void*, size_t, void*), void*, cl_int*);
    cl_command_queue (*clCreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*);
    cl_program (*clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
    cl_int (*clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*,
                             void (*)(cl_program, void*), void*);
    cl_int (*clGetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*);
    cl_kernel (*clCreateKernel)(cl_program, const char*, cl_int*);
    cl_mem (*clCreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*);
    cl_int (*clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*);
    cl_int (*clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*,
                                     const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*);
    cl_int (*clFinish)(cl_command_queue);
    cl_int (*clReleaseMemObject)(cl_mem);
    cl_int (*clReleaseKernel)(cl_kernel);
    cl_int (*clReleaseProgram)(cl_program);
    cl_int (*clReleaseCommandQueue)(cl_command_queue);
    cl_int (*clReleaseContext)(cl_context);
};

Api g;
bool carregar(std::string* motivo) {
    void* h = dlopen("libOpenCL.so.1", RTLD_NOW);
    if (h == nullptr) h = dlopen("libOpenCL.so", RTLD_NOW);
    if (h == nullptr) { *motivo = "libOpenCL nao encontrada"; return false; }
#define CARREGA(campo, nome)                                                  \
    do {                                                                      \
        g.campo = (decltype(g.campo))dlsym(h, nome);                          \
        if (g.campo == nullptr) { *motivo = "simbolo ausente: " nome; return false; } \
    } while (0)
    CARREGA(clGetPlatformIDs, "clGetPlatformIDs");
    CARREGA(clGetDeviceIDs, "clGetDeviceIDs");
    CARREGA(clGetDeviceInfo, "clGetDeviceInfo");
    CARREGA(clCreateContext, "clCreateContext");
    CARREGA(clCreateCommandQueue, "clCreateCommandQueue");
    CARREGA(clCreateProgramWithSource, "clCreateProgramWithSource");
    CARREGA(clBuildProgram, "clBuildProgram");
    CARREGA(clGetProgramBuildInfo, "clGetProgramBuildInfo");
    CARREGA(clCreateKernel, "clCreateKernel");
    CARREGA(clCreateBuffer, "clCreateBuffer");
    CARREGA(clSetKernelArg, "clSetKernelArg");
    CARREGA(clEnqueueNDRangeKernel, "clEnqueueNDRangeKernel");
    CARREGA(clFinish, "clFinish");
    CARREGA(clReleaseMemObject, "clReleaseMemObject");
    CARREGA(clReleaseKernel, "clReleaseKernel");
    CARREGA(clReleaseProgram, "clReleaseProgram");
    CARREGA(clReleaseCommandQueue, "clReleaseCommandQueue");
    CARREGA(clReleaseContext, "clReleaseContext");
#undef CARREGA
    return true;
}

using Relogio = std::chrono::steady_clock;

double em_ms(Relogio::time_point a) {
    return std::chrono::duration<double, std::milli>(Relogio::now() - a).count();
}

const char* kAttnSrc = R"(
// Cópia fiel de `attention_device_kv` (forward_gpu.cpp:885), sem o `attention_
// split`. Mantida aqui LITERAL de propósito: se o kernel do motor mudar, este
// banco tem de mudar junto, ou ele mede outra coisa.
//
// ATUALIZADO 2026-12-09: o kernel passou a fazer UMA passada (softmax online)
// em vez de três. Este banco mede o que o motor executa, então a cópia muda
// com ele.
__kernel void attention_f32(
    __global const float* Q, __global const float* K, __global const float* V,
    __global float* O, int seq, int ctx, int nh, int nkv, int hd, int cache_pos)
{
    const int t = (int)get_global_id(0);
    const int h = (int)get_global_id(1);
    if (t >= seq || h >= nh) return;
    const int gqa = nh / nkv;
    const int kvh = h / gqa;
    const int pos = cache_pos + t;
    const int lim = pos + 1;
    const __global float* qh = Q + ((size_t)t * nh + h) * hd;
    const float scale = rsqrt((float)hd);

    __global float* oh = O + ((size_t)t * nh + h) * hd;
    for (int j = 0; j < hd; ++j) oh[j] = 0.0f;

    float m = -INFINITY;
    float den = 0.0f;
    for (int u = 0; u < lim; ++u) {
        const __global float* kh = K + ((size_t)u * nkv + kvh) * hd;
        float s = 0.0f;
        for (int j = 0; j < hd; ++j) s += qh[j] * kh[j];
        s *= scale;
        if (s > m) {
            const float corr = (m == -INFINITY) ? 0.0f : exp(m - s);
            den *= corr;
            for (int j = 0; j < hd; ++j) oh[j] *= corr;
            m = s;
        }
        const float w = exp(s - m);
        den += w;
        const __global float* vh = V + ((size_t)u * nkv + kvh) * hd;
        for (int j = 0; j < hd; ++j) oh[j] += w * vh[j];
    }
    const float inv = den > 0.0f ? 1.0f / den : 0.0f;
    for (int j = 0; j < hd; ++j) oh[j] *= inv;
}
)";

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int ctx = 2048;
    int reps = 20;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--ctx") == 0) ctx = std::atoi(argv[i + 1]);
        else if (std::strcmp(argv[i], "--reps") == 0) reps = std::atoi(argv[i + 1]);
    }

    const int nh = 32, nkv = 8, hd = 128, seq = 1;

    cl_platform_id plat; cl_device_id dev; cl_uint n = 0;
    std::string motivo;
    if (!carregar(&motivo)) { std::printf("sem OpenCL: %s\n", motivo.c_str()); return 77; }
    if (g.clGetPlatformIDs(1, &plat, &n) != CL_SUCCESS ||
        g.clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &n) != CL_SUCCESS) {
        std::printf("sem dispositivo OpenCL\n");
        return 77;
    }
    char nome[256] = {0};
    g.clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(nome) - 1, nome, nullptr);
    std::printf("bench_attn — %s\n", nome);
    std::printf("ctx=%d  nh=%d nkv=%d hd=%d seq=%d  reps=%d\n\n", ctx, nh, nkv, hd, seq, reps);

    cl_int err = CL_SUCCESS;
    cl_context ctxo = g.clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    cl_command_queue q = g.clCreateCommandQueue(ctxo, dev, 0, &err);
    cl_program prog = g.clCreateProgramWithSource(ctxo, 1, (const char**)&kAttnSrc,
                                                nullptr, &err);
    err = g.clBuildProgram(prog, 1, &dev, "-cl-fast-relaxed-math", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        char log[4096] = {0};
        g.clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, nullptr);
        std::printf("build falhou:\n%s\n", log);
        return 1;
    }
    cl_kernel k = g.clCreateKernel(prog, "attention_f32", &err);

    const size_t n_q = (size_t)seq * nh * hd;
    const size_t n_kv = (size_t)ctx * nkv * hd;
    std::vector<float> Q(n_q, 0.1f), K(n_kv, 0.1f), V(n_kv, 0.1f), O(n_q, 0.0f);

    cl_mem bq = g.clCreateBuffer(ctxo, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               n_q * sizeof(float), Q.data(), &err);
    cl_mem bk = g.clCreateBuffer(ctxo, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               n_kv * sizeof(float), K.data(), &err);
    cl_mem bv = g.clCreateBuffer(ctxo, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               n_kv * sizeof(float), V.data(), &err);
    cl_mem bo = g.clCreateBuffer(ctxo, CL_MEM_WRITE_ONLY, n_q * sizeof(float),
                               nullptr, &err);

    g.clSetKernelArg(k, 0, sizeof(cl_mem), &bq);
    g.clSetKernelArg(k, 1, sizeof(cl_mem), &bk);
    g.clSetKernelArg(k, 2, sizeof(cl_mem), &bv);
    g.clSetKernelArg(k, 3, sizeof(cl_mem), &bo);
    g.clSetKernelArg(k, 4, sizeof(int), &seq);
    g.clSetKernelArg(k, 5, sizeof(int), &ctx);
    g.clSetKernelArg(k, 6, sizeof(int), &nh);
    g.clSetKernelArg(k, 7, sizeof(int), &nkv);
    g.clSetKernelArg(k, 8, sizeof(int), &hd);
    const int cache_pos = ctx - 1;
    g.clSetKernelArg(k, 9, sizeof(int), &cache_pos);

    const size_t gsz[2] = {(size_t)seq, (size_t)nh};
    for (int i = 0; i < 3; ++i) {
        g.clEnqueueNDRangeKernel(q, k, 2, nullptr, gsz, nullptr, 0, nullptr, nullptr);
    }
    g.clFinish(q);

    const auto t0 = Relogio::now();
    for (int i = 0; i < reps; ++i) {
        g.clEnqueueNDRangeKernel(q, k, 2, nullptr, gsz, nullptr, 0, nullptr, nullptr);
    }
    g.clFinish(q);
    const double ms = em_ms(t0) / reps;

    // Bytes que o kernel toca. O laço é sobre `lim = cache_pos+1 = ctx`, e
    // desde 2026-12-09 percorre K UMA vez e V uma vez (softmax online). Antes
    // eram K três vezes e V uma. É a conta mínima — o hardware pode fazer mais
    // por causa da granularidade de transação, mas nunca menos.
    const double bytes_K = 1.0 * (double)ctx * nkv * hd * 4.0;
    const double bytes_V = 1.0 * (double)ctx * nkv * hd * 4.0;
    const double bytes = bytes_K + bytes_V;
    const double banda_pico = 448.0;   // GB/s, a mesma referência do bench_gemm

    std::printf("%-28s %12s\n", "medida", "valor");
    std::printf("%s\n", std::string(42, '-').c_str());
    std::printf("%-28s %9.2f ms\n", "atenção, 1 camada", ms);
    std::printf("%-28s %9.2f GB\n", "bytes lidos (K 3x + V)", bytes / 1e9);
    std::printf("%-28s %9.1f GB/s\n", "banda efetiva", bytes / (ms * 1e6));
    std::printf("%-28s %9.0f%%\n", "% do pico (448 GB/s)",
                100.0 * (bytes / (ms * 1e6)) / banda_pico);
    const double por_token = ms * 36.0;
    std::printf("%-28s %9.1f ms\n", "36 camadas (1 token)", por_token);

    std::printf("\n");
    if (bytes / (ms * 1e6) >= 0.60 * banda_pico) {
        std::printf("VEREDITO: limitado por BANDA (%.0f%% do pico). O único "
                    "caminho é mover menos bytes: bf16 corta 50%%, e fundir a "
                    "1a e a 2a passada corta mais 33%%.\n",
                    100.0 * (bytes / (ms * 1e6)) / banda_pico);
    } else {
        std::printf("VEREDITO: usa %.0f%% do pico — há folga de banda, então o "
                    "custo é outro (latência de uma thread por cabeça, ou o "
                    "numero de work-groups).\n",
                    100.0 * (bytes / (ms * 1e6)) / banda_pico);
    }

    g.clReleaseMemObject(bq); g.clReleaseMemObject(bk);
    g.clReleaseMemObject(bv); g.clReleaseMemObject(bo);
    g.clReleaseKernel(k); g.clReleaseProgram(prog);
    g.clReleaseCommandQueue(q); g.clReleaseContext(ctxo);
    return 0;
}
