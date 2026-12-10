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
    cl_int (*clGetKernelWorkGroupInfo)(cl_kernel, cl_device_id, cl_kernel_work_group_info, size_t, void*, size_t*);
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
    CARREGA(clGetKernelWorkGroupInfo, "clGetKernelWorkGroupInfo");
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

const int kAttTg = 32;   // espelha o ATT_TG do kernel; o host confere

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

// ── attention_split: O KERNEL QUE O MOTOR USA DE FATO (2026-12-10) ────────
//
// O banco media so' o kernel acima, que resolve UMA linha de atencao por
// work-item: no decode o grid e' (1, nh) = 32 itens numa placa de 36 CUs. Ele
// e' o `attention_device_kv`, e o motor o APOSENTOU — `forward_gpu.cpp:2445`
// registra a medicao: o residente era 2,8x MAIS LENTO que o split no mesmo
// prompt. Medir so' ele dava 489 ms/token de atencao no relatorio, contra
// 8,2 ms que o servico gasta. Um banco que mede o caminho morto decide sobre
// o caminho morto.
//
// Este e' copia fiel de `attention_split` (forward_gpu.cpp:755): softmax
// online em float4, ATT_TG work-items por linha reduzindo (m, l, O) em
// __local. Os literais ATT_TG/ATT_HD_MAX sao duplicados de proposito, como la'
// — e o host confere o reqd_work_group_size depois do build.
#define ATT_TG 32
#define ATT_HD_MAX 128

__kernel __attribute__((reqd_work_group_size(ATT_TG, 1, 1)))
void attention_split(
    __global const float* Q, __global const float* K, __global const float* V,
    __global float* O, int seq, int ctx, int nh, int nkv, int hd, int cache_pos)
{
    const int g = (int)get_global_id(1);
    const int t = g / nh, h = g % nh;
    const int lid = (int)get_local_id(0);
    if (t >= seq || h >= nh) return;

    const int gqa = nh / nkv;
    const int kvh = h / gqa;
    const int lim = cache_pos + t + 1;
    const __global float* qh = Q + ((size_t)t * nh + h) * hd;
    const float scale = rsqrt((float)hd);

    __local float s_m[ATT_TG], s_l[ATT_TG];
    __local float s_o[ATT_TG][ATT_HD_MAX];

    float m = -INFINITY, l = 0.0f;
    float4 acc[ATT_HD_MAX / 4];
    for (int j = 0; j < ATT_HD_MAX / 4; ++j) acc[j] = (float4)(0.0f);

    const __global float4* q4 = (const __global float4*)qh;
    const int hd4 = hd >> 2;

    for (int u = lid; u < lim; u += ATT_TG) {
        const __global float* kh = K + ((size_t)u * nkv + kvh) * hd;
        const __global float4* k4 = (const __global float4*)kh;
        float4 a = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
        for (int j = 0; j < hd4; ++j) {
            const float4 qq = q4[j], kk = k4[j];
            a.x += qq.x * kk.x; a.y += qq.y * kk.y;
            a.z += qq.z * kk.z; a.w += qq.w * kk.w;
        }
        float s = ((a.x + a.y) + (a.z + a.w)) * scale;
        for (int j = (hd4 << 2); j < hd; ++j) s += 0.0f;   // hd e' mult. de 4 aqui

        const float mn = fmax(m, s);
        const float corr = (m == -INFINITY) ? 0.0f : exp(m - mn);
        const float p = exp(s - mn);
        l = l * corr + p;
        m = mn;
        const __global float* vh = V + ((size_t)u * nkv + kvh) * hd;
        const __global float4* v4 = (const __global float4*)vh;
        for (int j = 0; j < hd4; ++j) {
            const float4 vv = v4[j];
            float4 ao = acc[j];
            ao.x = ao.x * corr + p * vv.x;
            ao.y = ao.y * corr + p * vv.y;
            ao.z = ao.z * corr + p * vv.z;
            ao.w = ao.w * corr + p * vv.w;
            acc[j] = ao;
        }
    }

    s_m[lid] = m; s_l[lid] = l;
    {
        const float* ap = (const float*)acc;
        for (int j = 0; j < hd; ++j) s_o[lid][j] = ap[j];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int st = ATT_TG / 2; st > 0; st >>= 1) {
        if (lid < st) {
            const float m1 = s_m[lid], m2 = s_m[lid + st];
            const float mn = fmax(m1, m2);
            const float c1 = (m1 == -INFINITY) ? 0.0f : exp(m1 - mn);
            const float c2 = (m2 == -INFINITY) ? 0.0f : exp(m2 - mn);
            s_l[lid] = s_l[lid] * c1 + s_l[lid + st] * c2;
            for (int j = 0; j < hd; ++j)
                s_o[lid][j] = s_o[lid][j] * c1 + s_o[lid + st][j] * c2;
            s_m[lid] = mn;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        const float inv = s_l[0] > 0.0f ? 1.0f / s_l[0] : 0.0f;
        __global float* oh = O + ((size_t)t * nh + h) * hd;
        for (int j = 0; j < hd; ++j) oh[j] = s_o[0][j] * inv;
    }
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

    // ── O MESMO TRABALHO NO KERNEL QUE O MOTOR USA ───────────────────────
    //
    // MEDIR SO' O DE CIMA E' MEDIR O CAMINHO MORTO. O servico reporta
    // `attn=0.229 ms/camada` (8,2 ms/token) com o split; o kernel acima da'
    // 489 ms/token no mesmo contexto. Os dois numeros nao podem estar certos
    // ao mesmo tempo, e so' medindo os dois lado a lado se descobre qual.
    //
    // `ms_split` fica FORA do bloco: o veredito no fim do arquivo e' dele.
    double ms_split = 0.0;
    {
        cl_kernel ks = g.clCreateKernel(prog, "attention_split", &err);
        if (err == CL_SUCCESS && ks != nullptr) {
            // CL_KERNEL_WORK_GROUP_SIZE e' o MAXIMO que o device aceita (256
            // nesta placa) — NAO o `reqd_work_group_size`. Confundir os dois
            // imprime "DIVERGE" num kernel correto, que e' o mesmo tipo de
            // instrumento que mente que este banco existia para consertar.
            // O atributo compilado vem de CL_KERNEL_COMPILE_WORK_GROUP_SIZE.
            size_t reqd[3] = {0, 0, 0};
            g.clGetKernelWorkGroupInfo(ks, dev, CL_KERNEL_COMPILE_WORK_GROUP_SIZE,
                                       sizeof(reqd), reqd, nullptr);
            std::printf("\nreqd_work_group_size do split = %zu (ATT_TG=%d)%s\n",
                        reqd[0], kAttTg,
                        (reqd[0] == (size_t)kAttTg) ? " ok" : " DIVERGE");

            for (int a = 0; a < 10; ++a) {
                cl_int li = a;
                const void* p = (a < 4) ? (const void*)((a == 0) ? &bq : (a == 1) ? &bk
                                       : (a == 2) ? &bv : &bo)
                                        : (const void*)&li;
                if (a == 4) li = seq;
                else if (a == 5) li = ctx;
                else if (a == 6) li = nh;
                else if (a == 7) li = nkv;
                else if (a == 8) li = hd;
                else if (a == 9) li = cache_pos;
                if (a >= 4) p = (const void*)&li;
                g.clSetKernelArg(ks, a, (a < 4) ? sizeof(cl_mem) : sizeof(int), p);
            }
            const size_t gsz_s[2] = {(size_t)kAttTg, (size_t)seq * (size_t)nh};
            const size_t lsz_s[2] = {(size_t)kAttTg, 1};
            for (int i = 0; i < 3; ++i)
                g.clEnqueueNDRangeKernel(q, ks, 2, nullptr, gsz_s, lsz_s, 0, nullptr, nullptr);
            g.clFinish(q);
            const auto ts = Relogio::now();
            for (int i = 0; i < reps; ++i)
                g.clEnqueueNDRangeKernel(q, ks, 2, nullptr, gsz_s, lsz_s, 0, nullptr, nullptr);
            g.clFinish(q);
            const double ms_s = em_ms(ts) / reps;
            ms_split = ms_s;   // o veredito e' do kernel que o motor usa

            std::printf("%-28s %9.2f ms\n", "split, 1 camada", ms_s);
            std::printf("%-28s %9.2f ms  (%.1fx)\n", "split, 36 camadas",
                        ms_s * 36.0, ms / (ms_s > 0 ? ms_s : 1.0));
            std::printf("%-28s %9.1f GB/s\n", "split, banda efetiva",
                        bytes / (ms_s * 1e6));

            // A razão que o serviço mede é a que vale: se o split for muito
            // mais rápido, é ELE o gargalo a atacar — e o de cima é história.
            std::printf("\nO MOTOR USA O SPLIT. O gargalo de atencao que conta "
                        "e' %.1f ms/token, nao %.1f.\n", ms_s * 36.0, ms * 36.0);
            g.clReleaseKernel(ks);
        } else {
            std::printf("\nsplit NAO compilou (err=%d) — o motor cairia no "
                        "caminho serial.\n", (int)err);
        }
    }

    // ── O VEREDITO E' DO KERNEL QUE O MOTOR USA (2026-12-10) ─────────────
    //
    // Antes esta linha julgava `ms`, o kernel SERIAL — que o motor aposentou.
    // O texto saia com "usa 0% do pico" e virava manchete sobre a atencao do
    // motor, quando o motor roda o outro kernel. E' o mesmo defeito que este
    // banco existia para consertar, so' que no rodape: o numero certo estava
    // tres linhas acima e o veredito olhava para o errado.
    //
    // O split e' medido no bloco acima; `ms_split > 0` significa que ele
    // compilou e rodou. Sem ele, o veredito volta a ser do serial e diz isso.
    std::printf("\n");
    if (ms_split > 0.0) {
        const double gbs_split = bytes / (ms_split * 1e6);
        std::printf("VEREDITO (kernel que o motor usa, split): %.0f%% do pico de "
                    "banda, %.1f ms/token.\n",
                    100.0 * gbs_split / banda_pico, ms_split * 36.0);
        if (gbs_split < 0.20 * banda_pico) {
            // Nao citar um numero de CUs: ele muda com a placa (36 na 5060 Ti,
            // 40 na T4) e um literal aqui viraria o mesmo tipo de numero
            // inventado que este banco foi feito para eliminar.
            std::printf("  Ha' folga de banda: o custo NAO e' mover K/V. E' "
                        "ocupacao — o grid do split e' (ATT_TG=%d) x (seq*nh) "
                        "work-groups, com a reducao em __local pesando mais que "
                        "a leitura.\n", kAttTg);
            std::printf("  O alvo e' o tiling por grupo de GQA (as 4 cabecas de "
                        "consulta releem o MESMO K/V) e menos work-groups por "
                        "linha.\n");
        } else {
            std::printf("  Limitado por banda: o caminho e' mover menos bytes "
                        "(bf16 corta 50%%).\n");
        }
        std::printf("  O serial abaixo custa %.1fx mais e NAO e' o do produto; "
                    "fica como referencia do que foi trocado.\n",
                    ms / (ms_split > 0 ? ms_split : 1.0));
    } else {
        std::printf("VEREDITO (SEM o split: ele nao rodou nesta placa): o "
                    "numero e' do kernel SERIAL, %.0f%% do pico.\n",
                    100.0 * (bytes / (ms * 1e6)) / banda_pico);
        std::printf("  NAO use este numero para falar da atencao do motor — "
                    "ele mede o kernel aposentado.\n");
    }

    g.clReleaseMemObject(bq); g.clReleaseMemObject(bk);
    g.clReleaseMemObject(bv); g.clReleaseMemObject(bo);
    g.clReleaseKernel(k); g.clReleaseProgram(prog);
    g.clReleaseCommandQueue(q); g.clReleaseContext(ctxo);
    return 0;
}
