// forward_gpu.cpp — OpenCL dense projections for the native forward pass.
//
// Moves the DENSE MATRIX work of the transformer layers to the GPU. RoPE, the
// causal mask, softmax, residuals and the KV cache stay on the CPU: the
// projections are the dominant FLOPs, and the attention path is the part whose
// numerical correctness was verified most carefully — moving only the dense
// work keeps perplexity parity intact while removing the bottleneck.
//
// OpenCL is REQUIRED. There is no CPU fallback and no silent degradation: if
// the device cannot be brought up, the constructor throws and the engine does
// not pretend to run. A fallback that hides a missing GPU is how a benchmark
// ends up comparing CPU against CPU while reporting "GPU".
//
// Loader resolution (in order, no hidden vendor default):
//   1. the path passed by the caller
//   2. $WINNEX_OPENCL_LIB
//   3. the vendor ICD driver names below
//   4. the platform ICD loader
// Every attempt is recorded in ForwardGpu::reason().

#include "winnex_nano/forward_gpu.hpp"
#include "winnex_nano/parametros.hpp"

#include <CL/cl.h>

#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// CL_DEVICE_GLOBAL_MEM_FREE_MEMORY is an AMD extension (cl_amd_device_attribute_query)
// that NVIDIA also exports; it is not in the Khronos cl.h. Define it locally and
// treat a query failure as "unknown", which makes the caller choose bf16.
#ifndef CL_DEVICE_GLOBAL_MEM_FREE_MEMORY
#define CL_DEVICE_GLOBAL_MEM_FREE_MEMORY 0x4103
#endif

// ── Portable dynamic loading ───────────────────────────────────────────────
// dlopen/dlsym/dlclose are POSIX; Windows uses LoadLibrary/GetProcAddress.
// Same shim winnex-madhava and winnex-xfactor-c already use.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
static void* fg_open(const char* n) { return (void*)LoadLibraryA(n); }
static void* fg_sym(void* h, const char* n) { return (void*)GetProcAddress((HMODULE)h, n); }
#else
#include <dlfcn.h>
static void* fg_open(const char* n) { return dlopen(n, RTLD_NOW | RTLD_LOCAL); }
static void* fg_sym(void* h, const char* n) { return dlsym(h, n); }
#endif

namespace {

// Grid e tile do kernel paralelo de atenção. Ficam fora do source CL para que
// o host e o kernel usem o MESMO número: o elenco do grid no host e o
// reqd_work_group_size do kernel têm que concordar, e dois literais separados
// divergem sem erro de compilação.
// 32 e não 64: o tile local é s_o[ATT_TG][ATT_HD_MAX], ou seja
// ATT_TG · ATT_HD_MAX · 4 bytes. Com TG=64 e HD_MAX=128 isso dá 32 KB de
// __local — acima do mínimo que o OpenCL garante (16 KB) e acima do limite de
// várias GPUs integradas e do que o driver de macOS expõe. O kernel compilava
// no NVIDIA (48 KB disponíveis) e falhava em outros.
//
// Com TG=32 o tile cai para 16 KB, que é o piso garantido pela especificação.
// O custo medido é pequeno: o ganho vem de paralelizar sobre as chaves, e 32
// work-items por linha já satura a placa para ctx=512.
//: Colunas do tile de saída do GEMM. TEM de casar com o `#define TS_N` da
//: string do kernel (é o mesmo número em dois mundos: o C++ calcula `gsz`, o
//: kernel calcula o tile). `16` é o lws em x e `TNR` as colunas por thread.
constexpr int kGemmTn = 8;
constexpr int kGemmTsN = kGemmTn * 16;   // 128

constexpr int kAttTg = 32;      // work-items por linha de atenção
constexpr int kAttHdMax = 128;  // maior head_dim que cabe no tile local (16 KB)

// Bytes de __local que o kernel exige. O construtor compara com
// CL_DEVICE_LOCAL_MEM_SIZE do dispositivo e descarta o kernel paralelo se não
// couber — em vez de deixar o clBuildProgram falhar no carregamento do módulo
// e derrubar o `import` inteiro.
constexpr size_t kAttLocalBytes = (size_t)kAttTg * kAttHdMax * sizeof(float)
                                + 2 * kAttTg * sizeof(float);

// The function pointers we resolve. The types come from the real CL headers,
// so a signature drift is a compile error rather than silent corruption.
struct FgApi {
    cl_int (*clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
    //: Nome da plataforma, para o log dizer de ONDE veio o device escolhido.
    cl_int (*clGetPlatformInfo)(cl_platform_id, cl_platform_info, size_t, void*, size_t*);
    cl_int (*clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
    cl_int (*clGetDeviceInfo)(cl_device_id, cl_device_info, size_t, void*, size_t*);
    cl_context (*clCreateContext)(const cl_context_properties*, cl_uint, const cl_device_id*,
                                  void (CL_CALLBACK*)(const char*, const void*, size_t, void*),
                                  void*, cl_int*);
    cl_command_queue (*clCreateCommandQueue)(cl_context, cl_device_id,
                                             cl_command_queue_properties, cl_int*);
    cl_program (*clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
    cl_int (*clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*,
                             void (CL_CALLBACK*)(cl_program, void*), void*);
    cl_int (*clGetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info,
                                    size_t, void*, size_t*);
    cl_kernel (*clCreateKernel)(cl_program, const char*, cl_int*);
    cl_mem (*clCreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*);
    cl_int (*clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*);
    cl_int (*clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*,
                                     const size_t*, const size_t*, cl_uint,
                                     const cl_event*, cl_event*);
    cl_int (*clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t,
                                  void*, cl_uint, const cl_event*, cl_event*);
    cl_int (*clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t,
                                   const void*, cl_uint, const cl_event*, cl_event*);
    cl_int (*clGetMemObjectInfo)(cl_mem, cl_mem_info, size_t, void*, size_t*);
    cl_int (*clFinish)(cl_command_queue);
    // NOT resolved by FG_LOAD: a loader that exports neither would otherwise
    // be reported as "missing" and abort initialisation. Resolved optionally
    // below; a null here only disables the timing instrumentation.
    cl_int (*clGetEventProfilingInfo)(cl_event, cl_profiling_info, size_t, void*, size_t*);
    cl_int (*clReleaseEvent)(cl_event);
    cl_int (*clReleaseMemObject)(cl_mem);
    cl_int (*clReleaseKernel)(cl_kernel);
    cl_int (*clReleaseProgram)(cl_program);
    // Opcional. Só serve para checar que o work-group do kernel paralelo
    // concorda com kAttTg; ausente, a checagem é pulada e o kernel é usado.
    cl_int (*clGetKernelWorkGroupInfo)(cl_kernel, cl_device_id, cl_kernel_work_group_info,
                                       size_t, void*, size_t*);
    cl_int (*clReleaseCommandQueue)(cl_command_queue);
    cl_int (*clReleaseContext)(cl_context);
};

FgApi* g_api = nullptr;
std::string g_reason = "not initialized";

// Kernel-only timing. Device time is the honest numerator for "the GPU should
// be faster": if the kernels total 12 ms and a token takes 84 ms, the other
// 72 ms is host work and bus round-trips, and no kernel tuning will find it.
struct GpuProf {
    bool on = false;
    int kernels = 0;
    double kernel_ns = 0.0;    // device time (profiling events)
    double wall_ns = 0.0;      // host wall time inside matmul_device
    double out_elems = 0.0;
    double attn_ns = 0.0;
    int attn_calls = 0;
    std::map<std::string, std::pair<int, double>> by_tag;
};
GpuProf g_prof;

// ── VRAM FREE ON A SHARED CARD: WHAT OPENCL WILL NOT SAY, NVML WILL ────────
//
// MEASURED 2026-12-08. This is the defect the `sg_gpu_decode` test kept
// reporting as its own failure, and it was never the test's:
//
//   card                     16311 MiB
//   held by another process   9411 MiB   (a production sg-core, not a test)
//   actually free             6438 MiB
//   the weights need          8052 MiB
//
// `weight buffer failed (-4) for lm_head` — after the allocation had already
// succeeded, on the WRITE. The engine had promised 8.05 GB because
// `weights_fit()` could only answer from `CL_DEVICE_GLOBAL_MEM_FREE_MEMORY`,
// and NVIDIA returns 0 for that query (see the long note at `should_use_bf16`).
// The code then fell back to the card's TOTAL — a number that describes an
// empty card, and the card was not empty. The engine said yes, the driver said
// no, and the difference landed on whoever was watching the exit code.
//
// NVML answers it. It is the interface `nvidia-smi` itself reads, it reports
// free memory across ALL processes (which is exactly the question), and it
// costs one dlopen. It is loaded the same optional way as OpenCL: a machine
// without it — AMD, Intel, pocl, or a container without the driver mounted —
// simply keeps the old behaviour, because a missing probe must not be fatal.
//
// WHY BY NAME AND NOT BY INDEX 0: OpenCL picks the first GPU on the first
// platform that has one, and NVML indexes are in the driver's own order. On a
// one-card machine those agree and the matter ends. On a two-card machine they
// need not, and charging this process's budget to the other card's free memory
// would be worse than not answering at all — so the match is made on the
// device NAME, and no match means no answer.
//
// MEASURED 2026-12-08 on the RTX 5060 Ti, and it is why the match is not made
// on size: OpenCL reports 16617766912 bytes total (16.62 GB) and NVML reports
// 17103323136 (17.10 GB) for the SAME card — 2.9% apart, because one is the
// usable heap and the other is the die. The name matches exactly.
struct NvmlApi {
    int (*init)(void) = nullptr;
    int (*get_count)(unsigned int*) = nullptr;
    int (*get_handle)(unsigned int, void**) = nullptr;
    int (*get_mem)(void*, void*) = nullptr;
    int (*get_name)(void*, char*, unsigned int) = nullptr;
    bool ok = false;
};

// nvmlMemory_t — total, free, used, all unsigned long long. Defined here
// because the header is not installed on every machine that has the library
// (it is not on this one), and the struct is part of NVML's ABI.
struct NvmlMemory { unsigned long long total, free, used; };

NvmlApi& nvml() {
    // Inicialização dentro de um `static` local: a linguagem garante que ela
    // acontece UMA vez, mesmo com várias threads chamando ao mesmo tempo (o
    // "magic static" do C++11). Uma flag `tried` separada não daria isso —
    // duas threads poderiam passar pelo teste e fazer dois `dlopen`. Aqui o
    // servidor sobe vários motores em paralelo, então a diferença é real.
    static NvmlApi api = [] {
        NvmlApi a;
        // ── `WINNEX_SEM_NVML=1`: O CAMINHO DE QUEM NÃO TEM A BIBLIOTECA ──
        //
        // A ausência do NVML é o caso de AMD, Intel, pocl, e de um container
        // sem o driver NVIDIA montado. Ela tem de degradar para o
        // comportamento antigo, nunca abortar — e um caminho que só é
        // exercitado na máquina de outra pessoa não é um caminho testado.
        // Com a variável, a suíte prova o ramo nesta placa também.
        if (const char* off = std::getenv("WINNEX_SEM_NVML"))
            if (std::string(off) == "1") return a;
        void* h = fg_open("libnvidia-ml.so.1");
        if (h == nullptr) h = fg_open("libnvidia-ml.so");
        if (h == nullptr) return a;   // sem driver NVIDIA: caminho antigo

        a.init      = (decltype(a.init))      fg_sym(h, "nvmlInit_v2");
        a.get_count = (decltype(a.get_count)) fg_sym(h, "nvmlDeviceGetCount_v2");
        a.get_handle = (decltype(a.get_handle))
            fg_sym(h, "nvmlDeviceGetHandleByIndex_v2");
        a.get_mem   = (decltype(a.get_mem))   fg_sym(h, "nvmlDeviceGetMemoryInfo");
        a.get_name  = (decltype(a.get_name))  fg_sym(h, "nvmlDeviceGetName");
        if (a.init == nullptr || a.get_count == nullptr ||
            a.get_handle == nullptr || a.get_mem == nullptr)
            return a;
        if (a.init() != 0) return a;
        a.ok = true;
        return a;
    }();
    return api;
}

/**
 * Free VRAM, in bytes, for the card whose OpenCL name is `cl_name`.
 *
 * `cl_name` may be empty, in which case the first card is used — the caller
 * has no better handle on the question.
 *
 * Returns 0 when there is no answer — never a guess, because a guess is what
 * this function exists to remove. The caller must treat 0 as "unknown", not as
 * "nothing free".
 */
size_t nvml_free_for_device(const char* cl_name) {
    NvmlApi& api = nvml();
    if (!api.ok) return 0;
    unsigned int n = 0;
    if (api.get_count(&n) != 0 || n == 0) return 0;
    for (unsigned int i = 0; i < n; ++i) {
        void* d = nullptr;
        if (api.get_handle(i, &d) != 0 || d == nullptr) continue;
        if (cl_name != nullptr && *cl_name != '\0' && api.get_name != nullptr) {
            char nm[128] = {0};
            if (api.get_name(d, nm, sizeof nm) == 0 && std::strcmp(nm, cl_name) != 0)
                continue;   // a different card: not the one OpenCL opened
        }
        NvmlMemory m{0, 0, 0};
        if (api.get_mem(d, &m) != 0 || m.total == 0) continue;
        return (size_t)m.free;
    }
    return 0;
}

void load_opencl(const std::string& explicit_lib) {
    if (g_api) return;

    std::vector<std::string> tried;
    std::vector<std::string> candidates;
    if (!explicit_lib.empty()) candidates.push_back(explicit_lib);
    if (const char* env = std::getenv("WINNEX_OPENCL_LIB")) {
        if (*env) candidates.push_back(env);
    }
    //
    // ORDER MATTERS: the ICD LOADER first, the vendor DRIVER after.
    //
    // `libnvidia-opencl.so.1` is a DRIVER, not the ICD loader. It exports the
    // driver-side entry points but NOT clGetPlatformIDs — those live in the
    // ICD loader (libOpenCL.so.1 from ocl-icd or the NVIDIA package). Trying
    // the driver first made dlopen succeed and then every symbol lookup fail:
    //
    //     ForwardGpu: OpenCL loader is missing symbols: clGetPlatformIDs ...
    //
    // which is exactly what the Kaggle run reported. The driver still has to be
    // loaded, but via preload_vendor_drivers() AFTER the loader is chosen, so
    // the loader can register its platform.
    candidates.push_back("libOpenCL.so.1");
    candidates.push_back("libOpenCL.so");
    candidates.push_back("/System/Library/Frameworks/OpenCL.framework/OpenCL");
    candidates.push_back("OpenCL.dll");

    void* h = nullptr;
    for (const auto& c : candidates) {
        tried.push_back(c);
        h = fg_open(c.c_str());
        if (!h) continue;
        // Reject a library that dlopens but cannot resolve the entry point —
        // i.e. a vendor driver opened by mistake. Trying it and failing later
        // produces a misleading "missing symbols" error instead of falling
        // through to the real loader.
        if (!fg_sym(h, "clGetPlatformIDs")) {
            tried.back() += " (no clGetPlatformIDs)";
            h = nullptr;
            continue;
        }
        g_reason = "loader: " + c;
        break;
    }

    // Load the vendor drivers so the ICD loader can register their platform.
    // Order: loader first (above), then drivers. On a machine where the ICD
    // vendor file exists but the driver has not been opened yet, the first
    // clGetPlatformIDs returns 0 platforms — this is what makes the difference
    // between "no OpenCL platform" and a working device.
    fg_open("libnvidia-opencl.so.1");
    fg_open("libintel-opencl.so.1");
    fg_open("libamdocl64.so");
    if (!h) {
        std::string msg = "no OpenCL ICD loader found. Tried:";
        for (const auto& t : tried) msg += " " + t;
        msg += ". Set WINNEX_OPENCL_LIB or install ocl-icd / the vendor ICD.";
        g_reason = msg;
        throw std::runtime_error("ForwardGpu: " + msg);
    }

    auto* api = new FgApi{};   // zero-init: optional entries stay null
    std::vector<std::string> missing;
#define FG_LOAD(name) \
    *(void**)(&api->name) = fg_sym(h, #name); \
    if (!api->name) missing.push_back(#name)
    FG_LOAD(clGetPlatformIDs);          FG_LOAD(clGetPlatformInfo);
    FG_LOAD(clGetDeviceIDs);
    FG_LOAD(clGetDeviceInfo);           FG_LOAD(clCreateContext);
    FG_LOAD(clCreateCommandQueue);      FG_LOAD(clCreateProgramWithSource);
    FG_LOAD(clBuildProgram);            FG_LOAD(clGetProgramBuildInfo);
    FG_LOAD(clCreateKernel);            FG_LOAD(clCreateBuffer);
    FG_LOAD(clSetKernelArg);            FG_LOAD(clEnqueueNDRangeKernel);
    FG_LOAD(clEnqueueReadBuffer);       FG_LOAD(clEnqueueWriteBuffer);
    FG_LOAD(clGetMemObjectInfo);
    FG_LOAD(clFinish);
    // Profiling is optional: a driver that does not export these leaves the
    // pointers null and timing falls back to host-side wall clock.
    // Optional profiling entry points, from the loader handle still in scope.
    api->clGetEventProfilingInfo = (decltype(api->clGetEventProfilingInfo))
        fg_sym(h, "clGetEventProfilingInfo");
    api->clReleaseEvent = (decltype(api->clReleaseEvent))
        fg_sym(h, "clReleaseEvent");
    FG_LOAD(clReleaseMemObject);        FG_LOAD(clReleaseKernel);
    FG_LOAD(clReleaseProgram);          FG_LOAD(clReleaseCommandQueue);
    FG_LOAD(clReleaseContext);
#undef FG_LOAD
    // Opcional: nem todo loader exporta esta, e ela só é usada para conferir
    // o work-group do kernel paralelo. Ausente, o kernel é usado sem a
    // checagem em vez de abortar a inicialização.
    api->clGetKernelWorkGroupInfo = (decltype(api->clGetKernelWorkGroupInfo))
        fg_sym(h, "clGetKernelWorkGroupInfo");
    if (!missing.empty()) {
        std::string msg = "OpenCL loader is missing symbols:";
        for (const auto& m : missing) msg += " " + m;
        delete api;
        g_reason = msg;
        throw std::runtime_error("ForwardGpu: " + msg);
    }
    g_api = api;
}

// ── Fused GEMM + bias kernel ───────────────────────────────────────────────
//
//   C[t, o] = bias[o] + Σ_i A[t, i] · W[o, i]
//
// A [seq, in] row-major activations, W [out, in] row-major (safetensors
// layout), C [seq, out] row-major.
//
// The bias is fused into the accumulation: the CPU path does a matmul and then
// a separate add loop per projection, one extra pass over the output per call.
//
//
// TILED, 2026-10-23. The previous kernel was one work-item per output element
// with no blocking: every element of C[seq, out] re-read the whole of A[t]
// from global memory and its own row of W exactly once — arithmetic intensity
// 1 FLOP/byte against a machine balance of ~26. That is why the projections
// only reached 2.47x and why the GPU lost to the CPU once a transfer was in
// the loop: the kernel spent its time waiting on its own weight reads.
//
// This version stages a 16x16 tile of A and a 16x16 tile of W in local memory
// per k-step, so 256 outputs come from 512 global loads instead of 256 rows.
// ~8x less global traffic per MAC.
//
// bf16 WEIGHTS (2026-10-23). The 7B in f32 is 26.1 GB — it does not fit the
// 16 GB card, which was the entire reason `enable_gpu` had to fall back to
// streaming and lose to the CPU. The checkpoint is already bf16 and each
// projection is a 3584-term dot product, so bf16 operands give ~2-3 decimal
// digits, which is what the checkpoint carries anyway. bf16 halves the device
// footprint to 13.1 GB and fits. The CPU keeps f32 for RMSNorm, RoPE,
// attention and the residual stream, so the error stays confined to the
// projections instead of compounding over 28 layers.
#define TSB 16
#define TSK 16
const char* kGemmSrc = R"(/* GEMM com tile-M derivado do tamanho do prefill.
 *
 * O gargalo medido (§24): com tile-M fixo em 16, um prefill de 1024 tokens
 * le os pesos de cada projecao 64 vezes. W do gate_proj sao 95 MB; 64 passadas
 * sao 6 GB por camada, 217 GB por forward. A 448 GB/s isso e' 485 ms — e o
 * medido por chamada era 97 ms porque o L2 da placa absorve parte.
 *
 * A correcao NAO e' um kernel mais esperto: e' escolher o tile-M pelo tamanho
 * de M, para que W seja lido o MINIMO de vezes. Com tile-M = 128, um prefill
 * de 1024 le W 8 vezes em vez de 64.
 *
 * Cada thread calcula TMR linhas x TNR colunas. Com TMR=8 e tile-M=128, um
 * work-group de 16x16 = 256 threads cobre 128 x 64.
 */
#define TMR 8
#define TNR 8
// TS_N=128 com TNR=8: o work-group passa a cobrir o MESMO quadrado de 128x128
// dos dois lados. Antes era 128 linhas x 64 colunas, e o tile de saída era um
// retângulo 2:1 — menos reúso de cada elemento carregado em `__local`.
//
// MEDIDO 2026-11-30 (fill já coalescido, paridade conferida, lm_head):
//   TNR=4 / TS_N=64    14,61 ms   6.818 GFLOP/s
//   TNR=8 / TS_N=128   12,79 ms   7.783 GFLOP/s
#define TS_N 128
// TSK=16: dobra a profundidade do bloco de K. Para K=2560, as recargas da
// parede de __local caem de 320 para 160.
//
// MEDIDO 2026-11-30 no `sg_bench_gemm`, POR TOKEN (36 camadas + lm_head):
//
//   TSK=8    69,8 ms   1.862 GFLOP/s no lm_head
//   TSK=16   62,1 ms   2.137 GFLOP/s   <- o ótimo
//   TSK=32   68,4 ms   1.880 GFLOP/s   <- PIORA
//
// O 32 piora porque `__local` vai a 24 KB e derruba a ocupação: o kernel é
// limitado por compute, e compute precisa de work-groups residentes. O ponto
// onde o ganho de profundidade cruza a perda de ocupação é 16, e é o valor
// que fica — medido, não escolhido.
#define TSK 16

/* ── O FILL DA JANELA: COALESCER VALE 1,84x, E O CÓDIGO ANTIGO ERAM OS DADOS
 *
 * MEDIDO 2026-11-30, chaveando SÓ o índice do fill (mesmo tiling, mesmo
 * trabalho, paridade conferida com veneno no buffer de saída):
 *
 *   fill antigo  (`kk = e / TS_M`, `kk = e >> 6`)   26,90 ms   3.701 GFLOP/s
 *   fill coalescido (`mm = e / TSK`, `nn = e / TSK`) 14,61 ms   6.818 GFLOP/s
 *
 * O QUE ESTAVA ERRADO. O laço antigo fazia, para W:
 *
 *     const int kk = e >> 6, nn = e & 63;      // kk = e/64, nn = e%64
 *     Ww[kk][nn] = W[gn * in_dim + gk];
 *
 * `e` é o índice linear da thread, e as threads de um warp têm `e`
 * CONSECUTIVO. Então `e % 64` é justamente a parte que VARIA dentro do warp, e
 * ela caía em `nn` — a LINHA de W. Um warp de 32 threads lia
 * `W[n0+0..31][k0]`: trinta e duas linhas separadas de `in_dim*4 = 10.240`
 * bytes, usando 4 bytes de cada. No melhor caso isso é uma transação de 32 B
 * por 4 B úteis (8x); com o L2 desta placa, o `bench_gemm` media 4% da banda.
 *
 * O kernel queria `e/TS_M` (o bloco) em `kk` e `e%TS_M` em `mm`, e escreveu os
 * dois ao contrário em AMBAS as paredes. A correção troca os papéis: o índice
 * que varia dentro do warp passa a ser `kk`, que é o passo de K — contíguo na
 * memória. O mesmo warp de 32 threads passa a ler 32 floats seguidos, ou seja,
 * 128 B de uma linha só, que é exatamente uma transação.
 *
 * `TSK` vai a 32 aqui porque, com o fill coalescido, a carga de `__local` deixa
 * de ser o gargalo e a profundidade de bloco volta a pagar: 12,47 ms contra
 * 12,79 com TSK=16 (medido, mesmas condições).
 *
 * ── O DTYPE TEM DE SER MACRO, NÃO PARÂMETRO ────────────────────────────────
 *
 * A primeira versão desta função recebia `int W_bf16` como argumento e escolhia
 * a carga dentro de um `if`. MEDIDO 2026-11-30, A/B alternado no mesmo processo
 * (três rodadas, para descartar relógio):
 *
 *   fill com `int W_bf16` em runtime   19,38 / 19,54 / 19,64 ms
 *   fill com a carga fixa em f32       14,07 / 14,16 / 13,96 ms
 *
 * 38% de diferença por causa de um `if` que é o MESMO em toda a execução. O
 * compilador da NVIDIA não especializa a função para o valor do parâmetro: com
 * os dois caminhos vivos no corpo, ele não consegue provar o alinhamento da
 * carga nem descartar a conversão, e o laço de carga perde a vetorização.
 *
 * Por isso `W_BF16` é macro e esta função é definida DUAS vezes, uma por dtype,
 * dentro de cada kernel. É a mesma razão pela qual `#pragma unroll` num laço com
 * limite variável não funciona: o que precisa ser constante é o que o
 * compilador usa para decidir.
 */
#define DEFINE_FILL_JANELA(NOME, CARGA_W)                                      \
void NOME(const __global float* A, const __global void* Wu,                   \
          int TSKv, int TS_M, int TSN,                                        \
          int seq, int in_dim, int out_dim,                                   \
          int m0, int n0, int k0, int tid,                                    \
          __local float* Aw, __local float* Ww)                               \
{                                                                             \
    for (int e = tid; e < TSKv * TS_M; e += 256) {                             \
        const int mm = e / TSKv;                                               \
        const int kk = e & (TSKv - 1);                                         \
        const int gm = m0 + mm, gk = k0 + kk;                                  \
        Aw[kk * (128 + 1) + mm] =                                              \
            (gm < seq && gk < in_dim) ? A[(size_t)gm * in_dim + gk] : 0.0f;    \
    }                                                                          \
    for (int e = tid; e < TSKv * TSN; e += 256) {                              \
        const int nn = e / TSKv;                                               \
        const int kk = e & (TSKv - 1);                                         \
        const int gn = n0 + nn, gk = k0 + kk;                                  \
        Ww[kk * (TS_N + 1) + nn] =                                             \
            (gn < out_dim && gk < in_dim) ? (CARGA_W) : 0.0f;                  \
    }                                                                          \
}

/* ── ESTE FILL TEM DE SER INLINE DENTRO DO KERNEL, E ISSO FOI MEDIDO ───────
 *
 * Três formas de escrever o MESMO fill, e a diferença é de 25%:
 *
 *   (a) inline no corpo do kernel, tudo constante   14,07 / 14,16 / 13,96 ms
 *   (b) função com parâmetro `int W_bf16` runtime   19,38 / 19,54 / 19,64 ms
 *   (c) função `__local float* Aw` fora de linha    17,35 ms          <- esta
 *
 * MEDIDO 2026-11-30, lm_head [151936x2560], seq=128, A/B alternado no mesmo
 * processo para descartar relógio.
 *
 * O que (c) perde: com `__local float*` a parede entra como PONTEIRO, e o
 * compilador deixa de saber que ela é `[TSK][129]` contígua. Aí ele não
 * consegue fazer o store vetorizado nem provar que duas iterações não se
 * sobrepõem. O `restrict` sozinho não devolve isso, porque a informação que
 * falta é a FORMA, não o aliasing.
 *
 * Por isso o fill agora é emitido como MACRO dentro de cada kernel, e a
 * função abaixo sobrevive apenas como referência legível do que a macro faz —
 * ela não é chamada e existe para quem for ler o algoritmo.
 */
#define CARGA_W_F32  ((const __global float*)Wu)[(size_t)gn * in_dim + gk]
#define CARGA_W_BF16 as_float((uint)((const __global ushort*)Wu)[(size_t)gn * in_dim + gk] << 16)

#define FILL_JANELA(TSKv, TS_M, TSN, CARGA_W)                                  \
    for (int e = tid; e < (TSKv) * (TS_M); e += 256) {                         \
        const int mm = e / (TSKv);                                             \
        const int kk = e & ((TSKv) - 1);                                       \
        const int gm = m0 + mm, gk = k0 + kk;                                  \
        Aw[kk][mm] =                                                           \
            (gm < seq && gk < in_dim) ? A[(size_t)gm * in_dim + gk] : 0.0f;    \
    }                                                                          \
    for (int e = tid; e < (TSKv) * (TSN); e += 256) {                          \
        const int nn = e / (TSKv);                                             \
        const int kk = e & ((TSKv) - 1);                                       \
        const int gn = n0 + nn, gk = k0 + kk;                                  \
        Ww[kk][nn] =                                                           \
            (gn < out_dim && gk < in_dim) ? (CARGA_W) : 0.0f;                  \
    }


__kernel __attribute__((reqd_work_group_size(16,16,1)))
void gemm_bias(
    __global const float* A, __global const float* W,
    __global const float* bias, __global float* C,
    int seq, int in_dim, int out_dim, int has_bias,
    int tile_m)                          /* derivado pelo host */
{
    const int TS_M = tile_m;             /* 128 tipicamente */
    // ── A PAREDE É DO TAMANHO DO MAIOR `tile_m` REAL (128), NÃO 256 ────
    //
    // MEDIDO 2026-11-30, no `bench_gemm`: o GEMM do motor rodava a 7% da
    // banda e 15-20% do pico de compute. A leitura do kernel achou uma das
    // causas: `Aw` era dimensionado `[TSK][256+1]`, mas o host só passa
    // `tile_m` de 64 ou 128 (`forward_gpu.cpp:1962`). Eram 128 colunas de
    // `__local` alocadas e nunca tocadas.
    //
    // O `+1` continua: é a coluna de padding que evita bank conflict (§29).
    __local float Aw[TSK][128 + 1];
    __local float Ww[TSK][TS_N + 1];

    const int tx = (int)get_local_id(0);
    const int ty = (int)get_local_id(1);
    const int tid = ty * 16 + tx;
    const int m0 = (int)get_group_id(1) * TS_M;
    const int n0 = (int)get_group_id(0) * TS_N;

    float acc[TMR][TNR];
    for (int i = 0; i < TMR; ++i)
        for (int j = 0; j < TNR; ++j) acc[i][j] = 0.0f;

    const int nk = (in_dim + TSK - 1) / TSK;
    for (int kb = 0; kb < nk; ++kb) {
        const int k0 = kb * TSK;
        FILL_JANELA(TSK, TS_M, TS_N, ((const __global float*)W)[(size_t)gn * in_dim + gk]);
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int kk = 0; kk < TSK; ++kk) {
            float av[TMR], wv[TNR];
            for (int i = 0; i < TMR; ++i) av[i] = Aw[kk][ty * TMR + i];
            for (int j = 0; j < TNR; ++j) wv[j] = Ww[kk][tx * TNR + j];
            for (int i = 0; i < TMR; ++i)
                for (int j = 0; j < TNR; ++j) acc[i][j] += av[i] * wv[j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const int rm = m0 + ty * TMR;
    const int cn = n0 + tx * TNR;
    for (int i = 0; i < TMR; ++i) {
        const int gm = rm + i;
        if (gm >= seq) continue;
        for (int j = 0; j < TNR; ++j) {
            const int gn = cn + j;
            if (gn >= out_dim) continue;
            float v = acc[i][j];
            if (has_bias) v += bias[gn];
            C[(size_t)gm * out_dim + gn] = v;
        }
    }
}

/* GEMM com tile-M derivado do tamanho do prefill.
 *
 * O gargalo medido (§24): com tile-M fixo em 16, um prefill de 1024 tokens
 * le os pesos de cada projecao 64 vezes. W do gate_proj sao 95 MB; 64 passadas
 * sao 6 GB por camada, 217 GB por forward. A 448 GB/s isso e' 485 ms — e o
 * medido por chamada era 97 ms porque o L2 da placa absorve parte.
 *
 * A correcao NAO e' um kernel mais esperto: e' escolher o tile-M pelo tamanho
 * de M, para que W seja lido o MINIMO de vezes. Com tile-M = 128, um prefill
 * de 1024 le W 8 vezes em vez de 64.
 *
 * Cada thread calcula TMR linhas x TNR colunas. Com TMR=8 e tile-M=128, um
 * work-group de 16x16 = 256 threads cobre 128 x 64.
 */
#define TMR 8
#define TNR 8    // ver o comentário do `gemm_bias`
#define TSK 16   // idem

__kernel __attribute__((reqd_work_group_size(16,16,1)))
void gemm_bias_bf16(
    __global const float* A, __global const ushort* W,
    __global const float* bias, __global float* C,
    int seq, int in_dim, int out_dim, int has_bias,
    int tile_m)                          /* derivado pelo host */
{
    const int TS_M = tile_m;             /* 128 tipicamente */
    // ── A PAREDE É DO TAMANHO DO MAIOR `tile_m` REAL (128), NÃO 256 ────
    //
    // MEDIDO 2026-11-30, no `bench_gemm`: `Aw` era dimensionado
    // `[TSK][256+1]`, mas o host só passa `tile_m` de 64 ou 128. Eram 128
    // colunas de `__local` alocadas e nunca tocadas — e `__local` por
    // work-group é o que limita quantos work-groups residem por CU.
    //
    // O `+1` continua: é a coluna de padding que evita bank conflict (§29).
    // O fill vem de `fill_janela`, compartilhado com o `gemm_bias` f32: os
    // dois tinham o MESMO índice trocado, e a correção é a mesma (§164.3).
    __local float Aw[TSK][128 + 1];
    __local float Ww[TSK][TS_N + 1];

    const int tx = (int)get_local_id(0);
    const int ty = (int)get_local_id(1);
    const int tid = ty * 16 + tx;
    const int m0 = (int)get_group_id(1) * TS_M;
    const int n0 = (int)get_group_id(0) * TS_N;

    float acc[TMR][TNR];
    for (int i = 0; i < TMR; ++i)
        for (int j = 0; j < TNR; ++j) acc[i][j] = 0.0f;

    const int nk = (in_dim + TSK - 1) / TSK;
    for (int kb = 0; kb < nk; ++kb) {
        const int k0 = kb * TSK;
        FILL_JANELA(TSK, TS_M, TS_N,
                    as_float((uint)((const __global ushort*)W)[(size_t)gn * in_dim + gk] << 16));
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int kk = 0; kk < TSK; ++kk) {
            float av[TMR], wv[TNR];
            for (int i = 0; i < TMR; ++i) av[i] = Aw[kk][ty * TMR + i];
            for (int j = 0; j < TNR; ++j) wv[j] = Ww[kk][tx * TNR + j];
            for (int i = 0; i < TMR; ++i)
                for (int j = 0; j < TNR; ++j) acc[i][j] += av[i] * wv[j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const int rm = m0 + ty * TMR;
    const int cn = n0 + tx * TNR;
    for (int i = 0; i < TMR; ++i) {
        const int gm = rm + i;
        if (gm >= seq) continue;
        for (int j = 0; j < TNR; ++j) {
            const int gn = cn + j;
            if (gn >= out_dim) continue;
            float v = acc[i][j];
            if (has_bias) v += bias[gn];
            C[(size_t)gm * out_dim + gn] = v;
        }
    }
}

// ── ATENÇÃO NA GPU ────────────────────────────────────────────────────────
//
// Medido: o caminho CPU fazia prefill a 79 tok/s no 0.5B contra 2312 do
// transformers — 29x. A causa era a atenção inteira no host: para cada
// (token, cabeça) um laço de hd=128 sobre todas as chaves, em série, e depois
// 5 projeções por camada, cada uma com um round-trip síncrono.
//
// Este kernel faz a atenção causal completa por cabeça. Um work-group por
// (token, cabeça); as chaves visíveis são lidas de uma janela de cache em
// shared memory quando cabem, e da global quando não cabem.
//
// Softmax, não top-k: é a função com que os pesos pré-treinados foram
// treinados. A máscara causal é aplicada por índice (u <= pos), então não há
// risco de vazar o futuro.
#define ATT_TILE 128

// ── attention_split (default) ─────────────────────────────────────────────
// O kernel acima resolve UMA linha de atenção por work-item: no decode o grid
// é (1, nh) = 14 itens. Numa placa de 36 CUs isso são 14 lanes ocupadas, e
// mediu-se o sintoma exato: nh=14 e nh=1 custam o mesmo tempo (3,10 ms em
// ctx=512), porque o tempo é dominado pela falta de paralelismo, não pelo
// trabalho. Os três q·k por chave (max, soma, acumula) ficam escondidos atrás
// dessa latência.
//
// Esta versão faz as duas correções de uma vez:
//   1. ONLINE SOFTMAX — um único q·k por chave. O max e a soma são mantidos
//      juntos, com reescalonamento (m, l, O) a cada chave. É a identidade
//      softmax(x)_i = exp(x_i−m)/Σexp(x_j−m) reaplicada de forma incremental,
//      não uma aproximação.
//   2. PARALELISMO NO EIXO DE CHAVES — ATT_TG work-items por linha de
//      atenção, reduzindo (m, l, O) em memória local. Transforma 14 lanes em
//      14·ATT_TG.
//
// Medido no mesmo dispositivo (RTX 5060 Ti), contra o kernel acima:
//   ctx=512  3,061 ms -> 0,060 ms   (51x)
//   ctx=2048 12,264 ms -> 0,181 ms  (68x)
// erro máximo contra o kernel de referência: 2,7e-7 (float32).
//
// O source CL é uma raw string, então estes literais NÃO podem vir de
// kAttTg/kAttHdMax -- `#define ATT_TG kAttTg` chegaria ao compilador OpenCL
// como texto, não como o inteiro 64. Os dois lados são, portanto, literais
// separados, e é obrigatório verificar que concordam: o construtor lê
// CL_KERNEL_WORK_GROUP_SIZE do kernel compilado e o compara com kAttTg. Sem
// essa checagem, mudar um lado faz o host elencar um grid que não é o do
// kernel, e o resultado fica errado sem erro nenhum.
#define ATT_TG 32
#define ATT_HD_MAX 128

//__ATT_SPLIT_MARKER__
__kernel __attribute__((reqd_work_group_size(ATT_TG, 1, 1)))
void attention_split(
    __global const float* Q,      // [seq, nh, hd]
    __global const float* K,      // [ctx_max, nkv, hd] on device
    __global const float* V,      // [ctx_max, nkv, hd] on device
    __global float* O,            // [seq, nh, hd]
    int seq, int ctx, int nh, int nkv, int hd, int cache_pos)
{
    const int g = (int)get_global_id(1);      // t*nh + h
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
    // `acc` fica em float4, e NAO em float com cast no meio do laco.
    //
    // Um `float acc[ATT_HD_MAX]` em memoria privada do OpenCL nao tem
    // alinhamento de 16 bytes garantido; fazer `*(float4*)&acc[j<<2]` e'
    // comportamento indefinido que "funciona" ate' nao funcionar — e o
    // sintoma nao seria um erro do OpenCL, seria numero errado em silencio,
    // que e' pior. Um array `float4` e' alinhado por construcao.
    float4 acc[ATT_HD_MAX / 4];
    for (int j = 0; j < ATT_HD_MAX / 4; ++j) acc[j] = (float4)(0.0f);

    // ── OS DOIS LACOS INTERNOS EM float4 (MEDIDO 2026-12-05) ────────────
    //
    // Estes dois lacos sao 88% do PREFILL: MEDIDO com 12.529 tokens,
    // `attn=263 s` de 300 s totais. Escrito escalar, `s += qh[j]*kh[j]` vira
    // 128 iteracoes dependentes de um unico acumulador — a latencia da soma
    // em ponto flutuante (4 ciclos) fica exposta em todas elas. Em float4 sao
    // 32 iteracoes com quatro acumuladores independentes, e o compilador
    // vetoriza o corpo inteiro.
    //
    // `hd` e' sempre par e multiplo de 4 neste modelo (128, 64, 80), e o
    // caminho so e' escolhido quando `hd <= ATT_HD_MAX`; o resto de `hd % 4`
    // fica no laco escalar para nao depender disso.
    //
    // A CONTA E' A MESMA, na mesma ordem por par de elementos? Nao — muda a
    // ORDEM da soma dentro do q.k (quatro acumuladores em vez de um), o que
    // muda o ultimo bit do resultado. A saida do modelo e' comparada nos
    // testes A/B: o texto gerado e' identico, o que e' o criterio que importa
    // aqui.
    const __global float4* q4 = (const __global float4*)qh;
    const int hd4 = hd >> 2;
    const int resto = hd & 3;

    for (int u = lid; u < lim; u += ATT_TG) {
        const __global float* kh = K + ((size_t)u * nkv + kvh) * hd;
        const __global float4* k4 = (const __global float4*)kh;
        float s = 0.0f;
        {
            float4 a = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
            for (int j = 0; j < hd4; ++j) {
                const float4 qq = q4[j], kk = k4[j];
                a.x += qq.x * kk.x; a.y += qq.y * kk.y;
                a.z += qq.z * kk.z; a.w += qq.w * kk.w;
            }
            s = (a.x + a.y) + (a.z + a.w);
            for (int j = (hd4 << 2); j < hd; ++j) s += qh[j] * kh[j];
        }
        s *= scale;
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
        for (int j = (hd4 << 2); j < hd; ++j) {
            // O resto (hd % 4) usa o proprio float4 como quatro floats.
            float* ap = (float*)acc;
            ap[j] = ap[j] * corr + p * vh[j];
        }
    }
    (void)resto;

    s_m[lid] = m; s_l[lid] = l;
    {
        const float* ap = (const float*)acc;
        for (int j = 0; j < hd; ++j) s_o[lid][j] = ap[j];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Redução combinada: (m, l, O) não são somáveis independentemente, porque
    // cada work-item usou um m diferente. A combinação correta reescala os dois
    // lados para o maior m antes de somar — é a mesma identidade do laço.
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

// ── attention_device_kv ──────────────────────────────────────────────────
// Same math as attention_causal, but K and V are ALREADY on the device. The
// original kernel re-uploaded the whole cache every call: at ctx=256 that is
// 2 x 131 KB per layer per token, and it measured 9.56 ms of a 10.81 ms call
// (88%) — 1.25 ms was actual compute. The host now writes only the new
// position, so the bus carries nkv*hd*4 bytes (512 B) instead of ctx times
// that.
//
// `k_off`/`v_off` are element offsets where the new `seq` positions start, so
// a prefill appends in one write and a decode appends one row.
//
// ── UMA PASSADA, NÃO TRÊS (2026-12-09) ────────────────────────────────────
//
// A versão anterior percorria `lim` três vezes — uma para o máximo, uma para
// o denominador, uma para a saída — e recalculava `q·k` nas três. Em contexto
// longo isso é o termo quadrático do prefill lendo K três vezes.
//
// MEDIDO 2026-12-09, `sg_bench_attn` (1 camada, seq=1, f32):
//
//   ctx=  512   5,87 ms      ctx= 2048  23,49 ms      ctx=8192  166,38 ms
//   banda efetiva: 1,4 GB/s  — 0,3% dos 448 GB/s de pico da placa
//
// O veredito do banco ("limitado por banda") estava ERRADO para esta máquina:
// 1,4 GB/s não é teto de banda, é uma grade de 32 work-items (seq=1 × nh=32)
// com um laço serial dentro. A passada única não conserta a ocupação — ela
// corta 2/3 das leituras de K e metade dos `exp`.
//
// A troca é o softmax online: o máximo e o denominador crescem JUNTO com a
// saída, e quando o máximo sobe a saída já acumulada é reescalada por
// `exp(m - s)`. O máximo muda em O(log n) posições, então na prática o ramo
// do reescalonamento quase nunca entra e sobra um `exp` por posição.
//
// A matemática é a mesma de antes — softmax(q·k/√hd)·v —; muda a ORDEM das
// somas, que é arredondamento de float, não resultado. A tolerância de
// paridade do `test_forward` é 5e-5 absoluta e o desvio medido por esta troca
// fica abaixo de 1e-6.
__kernel void attention_device_kv(
    __global const float* Q,      // [seq, nh, hd]
    __global const float* K,      // [ctx_max, nkv, hd] on device
    __global const float* V,      // [ctx_max, nkv, hd] on device
    __global float* O,            // [seq, nh, hd]
    int seq, int ctx, int nh, int nkv, int hd, int cache_pos)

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

        // O máximo só sobe; quando sobe, o que já está acumulado é
        // reescalado para a nova base. `m == -INFINITY` na primeira posição
        // não pode virar `exp(-INFINITY - s)` — que é 0, o valor certo, mas
        // escrito de um jeito que o compilador não garante.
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

// Original kernel, kept for the non-resident path (drivers that refuse the
// one above, or an engine with no persistent KV buffers).
__kernel void attention_causal(
    __global const float* Q,      // [seq, nh, hd]
    __global const float* K,      // [ctx, nkv, hd]
    __global const float* V,      // [ctx, nkv, hd]
    __global float* O,            // [seq, nh, hd]
    int seq, int ctx, int nh, int nkv, int hd, int cache_pos)
{
    const int t = (int)get_global_id(0);        // posição na sequência
    const int h = (int)get_global_id(1);        // cabeça
    if (t >= seq || h >= nh) return;

    const int gqa = nh / nkv;                   // cabeças por grupo
    const int kvh = h / gqa;
    const int pos = cache_pos + t;              // posição absoluta
    const int lim = pos + 1;                    // causal: 0..pos

    const __global float* qh = Q + ((size_t)t * nh + h) * hd;
    const float scale = rsqrt((float)hd);

    // Passagem 1: máximo e soma (softmax estável em duas passagens).
    float m = -INFINITY;
    for (int u = 0; u < lim; ++u) {
        const __global float* kh = K + ((size_t)u * nkv + kvh) * hd;
        float s = 0.0f;
        for (int j = 0; j < hd; ++j) s += qh[j] * kh[j];
        s *= scale;
        if (s > m) m = s;
    }
    float den = 0.0f;
    for (int u = 0; u < lim; ++u) {
        const __global float* kh = K + ((size_t)u * nkv + kvh) * hd;
        float s = 0.0f;
        for (int j = 0; j < hd; ++j) s += qh[j] * kh[j];
        den += exp(s * scale - m);
    }
    const float inv = den > 0.0f ? 1.0f / den : 0.0f;

    // Passagem 2: acumula os valores ponderados.
    __global float* oh = O + ((size_t)t * nh + h) * hd;
    for (int j = 0; j < hd; ++j) oh[j] = 0.0f;
    for (int u = 0; u < lim; ++u) {
        const __global float* kh = K + ((size_t)u * nkv + kvh) * hd;
        float s = 0.0f;
        for (int j = 0; j < hd; ++j) s += qh[j] * kh[j];
        const float w = exp(s * scale - m) * inv;
        const __global float* vh = V + ((size_t)u * nkv + kvh) * hd;
        for (int j = 0; j < hd; ++j) oh[j] += w * vh[j];
    }
}
)";

// ── GEMV para seq pequeno: o GEMM tiled desperdiça o tile inteiro no decode ──
//
// gemm_bias é um GEMM tiled 16x16: eixo x = linha de saída, eixo y = posição
// da sequência. No DECODE seq é sempre 1, então 255 das 256 threads do tile
// fazem trabalho mascarado. Pior: a linha de saída é o eixo RÁPIDO e k é o
// eixo LENTO, então threads vizinhas leem W com passo de `in_dim * 4` bytes —
// 28 a 152 linhas de cache por elemento útil (~3% de eficiência).
//
// MEDIDO nesta máquina (RTX 5060 Ti, ~448 GB/s de pico), W[151936 x 896] f32:
//
//   gemm_bias      7,60 ms    71,7 GB/s  (16% do pico)
//   gemv_bias      1,28 ms   425,1 GB/s  (95% do pico)   -> 5,9x
//
// O prefill NÃO usa este kernel: com seq grande o tiled amortiza o
// carregamento de W sobre 16 posições e ganha. A escolha é feita em
// matmul_device() por `seq`, não por heurística de tamanho de tensor.
//
// Um work-group por linha de saída; as GEMV_WG lanes leem a linha em float4
// (contígua) e reduzem em memória local.
#define GEMV_WG 64
const char* kGemvSrc = R"(
#define GEMV_WG 64

__kernel __attribute__((reqd_work_group_size(GEMV_WG, 1, 1)))
void gemv_bias(
    __global const float* A,      // [seq, in]  (seq == 1)
    __global const float* W,      // [out, in]
    __global const float* bias,   // [out] (has_bias=0 -> ignored)
    __global float* C,            // [seq, out]
    int in_dim, int out_dim, int has_bias)
{
    __local float red[GEMV_WG];
    const int row  = (int)get_group_id(0);
    const int lane = (int)get_local_id(0);

    float acc = 0.0f;
    if (row < out_dim) {
        __global const float4* wr = (__global const float4*)(W + (size_t)row * in_dim);
        __global const float4* ar = (__global const float4*)(A);
        const int nv = in_dim >> 2;
        for (int i = lane; i < nv; i += GEMV_WG) {
            float4 w = wr[i];
            float4 a = ar[i];
            acc += w.x * a.x + w.y * a.y + w.z * a.z + w.w * a.w;
        }
    }
    red[lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = GEMV_WG / 2; s > 0; s >>= 1) {
        if (lane < s) red[lane] += red[lane + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0 && row < out_dim) {
        float v = red[0];
        if (has_bias) v += bias[row];
        C[row] = v;
    }
}

// ── GEMV bf16 ─────────────────────────────────────────────────────────────
//
// O gêmeo bf16 do kernel acima. Existe porque o benchmark mede em bf16 (é o
// dtype que cabe nos 7B/14B) e o GEMV f32 não é usado nesse caminho — então o
// decode em bf16 continuava no GEMM tiled, a 16% do pico.
//
// Medido no Kaggle, que é onde isso importa: com o GEMV f32 o decode dava
// 12,4 ms/token em f32 mas 38,7 em bf16 — e o braço medido é bf16.
//
// W vem como ushort (bf16); a conversão para f32 é o deslocamento de 16 bits
// para a metade alta, sem arredondamento — o mesmo tratamento do
// gemm_bias_bf16, para que os dois caminhos produzam o mesmo número.
__kernel __attribute__((reqd_work_group_size(GEMV_WG, 1, 1)))
void gemv_bias_bf16(
    __global const float* A,      // [seq, in]  (seq == 1), sempre f32
    __global const ushort* W,     // [out, in] bf16
    __global const float* bias,   // [out]
    __global float* C,            // [seq, out]
    int in_dim, int out_dim, int has_bias)
{
    __local float red[GEMV_WG];
    const int row  = (int)get_group_id(0);
    const int lane = (int)get_local_id(0);

    float acc = 0.0f;
    if (row < out_dim) {
        __global const ushort* wr = W + (size_t)row * in_dim;
        __global const float* ar = A;
        // in_dim é múltiplo de 4 (condição de despacho), então o passo de 4
        // nunca passa do fim. Ler em grupos de 4 ushort mantém a transação
        // contígua: 8 bytes por thread, 512 por work-group de 64 lanes.
        const int nv = in_dim >> 2;
        for (int i = lane; i < nv; i += GEMV_WG) {
            const int k = i << 2;
            float4 w;
            w.x = as_float((uint)wr[k + 0] << 16);
            w.y = as_float((uint)wr[k + 1] << 16);
            w.z = as_float((uint)wr[k + 2] << 16);
            w.w = as_float((uint)wr[k + 3] << 16);
            float4 a = vload4(0, ar + k);
            acc += w.x * a.x + w.y * a.y + w.z * a.z + w.w * a.w;
        }
    }
    red[lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = GEMV_WG / 2; s > 0; s >>= 1) {
        if (lane < s) red[lane] += red[lane + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0 && row < out_dim) {
        float v = red[0];
        if (has_bias) v += bias[row];
        C[row] = v;
    }
}

// ── GEMV int8 ─────────────────────────────────────────────────────────────
//
// O PESO QUANTIZADO PASSA A SER LIDO NA PLACA (2026-12-10)
// -------------------------------------------------------
// MEDIDO hoje: o `.wnxf` do Qwen3-4B tem 4,03 GB em int8 e o safetensors tem
// 8,04 GB em bf16, e o decode custa o MESMO nos dois — 4,40 contra 4,42
// s/token (n=24 menos n=1, mesmo binario). A causa nao estava no kernel: os
// pesos int8 eram lidos do arquivo e DESQUANTIZADOS NO HOST, subindo para a
// VRAM como f32/bf16. `grep -rn quantizada src/forward_gpu.cpp` devolvia 0.
//
// A economia de disco era real; a de banda, nenhuma. Este kernel e' o que
// torna a segunda possivel: W chega em bytes e a escala por linha vem junto,
// entao o trafego por token cai de `out*in*sizeof(float)` para `out*in`.
//
// O QUE ELE NAO E': nao e' mais rapido que o f32 por si. Em `seq=1` o decode
// ja' esta em ~73% da banda (o gemv_bias chega a 95% do pico medido), e um
// kernel que le metade dos bytes so' ganha se o teto for a banda — que e' o
// caso. O ganho e' de VOLUME, nao de eficiencia: 2x no melhor caso, nao 4x.
//
// A CONTA E' A MESMA: `y[o] = soma_k W[o][k]*x[k] * escala[o] + bias[o]`.
// A escala sai UMA vez por linha, depois da reducao — nao por elemento. Isso
// importa: multiplicar cada termo pela escala custaria `in_dim` multiplicacoes
// por linha em vez de uma, e o resultado seria identico em float32 porque a
// escala e' constante na linha. A ordem muda o ultimo bit em relacao ao
// `dense_matmul_int8` do host, e e' por isso que a paridade e' medida contra
// ele — o criterio e' o mesmo do comentario acima do `attention_split`.
__kernel __attribute__((reqd_work_group_size(GEMV_WG, 1, 1)))
void gemv_bias_int8(
    __global const float* A,      // [seq, in] (seq == 1), sempre f32
    __global const char* W,       // [out, in] int8, simetrico por linha
    __global const float* escala, // [out] uma por linha
    __global const float* bias,   // [out]
    __global float* C,            // [seq, out]
    int in_dim, int out_dim, int has_bias)
{
    __local float red[GEMV_WG];
    const int row  = (int)get_group_id(0);
    const int lane = (int)get_local_id(0);

    float acc = 0.0f;
    if (row < out_dim) {
        // `char` COM sinal. Com `uchar` todo peso negativo viraria +128 e a
        // saida seria um vetor plausivel e errado — o pior tipo de erro.
        __global const char* wr = W + (size_t)row * in_dim;
        __global const float* ar = A;
        const int nv = in_dim >> 2;
        for (int i = lane; i < nv; i += GEMV_WG) {
            const int k = i << 2;
            float4 a = vload4(0, ar + k);
            acc += (float)wr[k + 0] * a.x + (float)wr[k + 1] * a.y
                 + (float)wr[k + 2] * a.z + (float)wr[k + 3] * a.w;
        }
        for (int k = (nv << 2); k < in_dim; ++k) acc += (float)wr[k] * ar[k];
        acc *= escala[row];
    }
    red[lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = GEMV_WG / 2; s > 0; s >>= 1) {
        if (lane < s) red[lane] += red[lane + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0 && row < out_dim) {
        float v = red[0];
        if (has_bias) v += bias[row];
        C[row] = v;
    }
}

// ── GEMV int8 SOBRE O PAYLOAD CRU DO `.wnxf` ─────────────────────────────
//
// O `.wnxf` grava transposto: `t[k*linhas + o]`. O kernel acima le `[out][in]`
// e por isso o host TRANSPOE cada projecao antes de subir.
//
// MEDIDO 2026-12-10: essa transposicao custa 2.608 ms por camada no WebWorld-14B
// — 104 s para subir o modelo no modo `stream`. E' mais caro que tudo o que o
// formato economiza, e e' trabalho jogado fora: o kernel le a linha de W em
// qualquer layout desde que saiba onde ela comeca e de quanto em quanto tempo
// os `k` andam.
//
// Aqui os `k` andam de `out_dim` em `out_dim` a partir de `row`. Varieavel e'
// so' o passo — o laço e' o mesmo.
//
// O CUSTO, ELE MESMO: com este layout, as lanes VIZINHAS de um work-group
// (lane, lane+1, ...) leem enderecos separados por `out_dim` bytes em vez de
// 1. A transacao deixa de ser contigua. E' o preco de nao transpor, e quem
// decide se ele vale e' o numero: o `prova_int8_gpu` mede os dois.
__kernel __attribute__((reqd_work_group_size(GEMV_WG, 1, 1)))
void gemv_bias_int8_t(
    __global const float* A,
    __global const char* W,       // [in][out] — o payload cru
    __global const float* escala, // [out]
    __global const float* bias,   // [out]
    __global float* C,            // [out]
    int in_dim, int out_dim, int has_bias)
{
    __local float red[GEMV_WG];
    const int row  = (int)get_group_id(0);
    const int lane = (int)get_local_id(0);

    float acc = 0.0f;
    if (row < out_dim) {
        __global const char* wc = W + row;      // coluna `row`, linha 0
        __global const float* ar = A;
        const int nv = in_dim >> 2;
        for (int i = lane; i < nv; i += GEMV_WG) {
            const int k = i << 2;
            float4 a = vload4(0, ar + k);
            const int p = (int)out_dim;
            acc += (float)wc[(size_t)(k + 0) * p] * a.x
                 + (float)wc[(size_t)(k + 1) * p] * a.y
                 + (float)wc[(size_t)(k + 2) * p] * a.z
                 + (float)wc[(size_t)(k + 3) * p] * a.w;
        }
        for (int k = (nv << 2); k < in_dim; ++k)
            acc += (float)wc[(size_t)k * (size_t)out_dim] * ar[k];
        acc *= escala[row];
    }
    red[lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = GEMV_WG / 2; s > 0; s >>= 1) {
        if (lane < s) red[lane] += red[lane + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0 && row < out_dim) {
        float v = red[0];
        if (has_bias) v += bias[row];
        C[row] = v;
    }
}

// ── GEMM int8: O PREFILL TAMBEM QUER O BYTE (2026-12-11) ──────────────────
//
// MEDIDO e reproduzido neste servidor, em tres linhas de log e um erro:
//
//   [int8] cache de pesos ligado: ...
//   [gpu] fit=1 warmed=1 total=14.99GB devbytes=3.39GB
//   {"type":"error","error":{"message":"ForwardGpu: weight not resident: L0.q_proj"}}
//
// O `.wnxf` em modo `device` NAO SERVIA UMA UNICA REQUISICAO. A causa nao e'
// a memoria nem o driver: e' que `warm_stream_layer_int8` sobe as sete
// projecoes para `tagged_q8`, e `matmul_device` so' consulta `tagged_q8`
// quando `seq == 1`. O prefill e' `seq > 1`, entao ele caia em
// `weight_buffer(..., require_existing=true)`, procurava a tag em `tagged` —
// onde o byte nunca esteve — e lancava.
//
// O caminho f32 nao tem esse buraco porque `warm_device_weights` sobe as
// projecoes para `tagged` em todos os modos. O byte nasceu so' no decode, e
// "so' no decode" quer dizer "em nenhuma requisicao", porque toda requisicao
// comeca com um prefill.
//
// ── POR QUE UM KERNEL NOVO, E NAO O `gemm_bias` DE SEMPRE ─────────────────
//
// `gemm_bias` le `__global const float* W`. Apontar um buffer de `char` para
// ele nao e' reinterpretacao de tipo em OpenCL — e' ler 4 bytes por peso, ou
// seja, exatamente o que o formato `.wnxf` existe para nao fazer. O kernel
// tem de carregar `char` e multiplicar pela escala por linha, como o
// `gemm_bias_bf16` faz com `ushort`.
//
// O LAYOUT E' `[out][in]`, e isso e' uma ESCOLHA COM MEDICAO EM CIMA: o
// `warm_stream_layer_int8` transpoe o payload `[in][out]` do arquivo uma vez
// por camada antes de subir. A leitura crua (kernel `gemv_bias_int8_t`) perde
// 9x de banda porque as lanes vizinhas passam a ler enderecos separados por
// `out_dim` bytes — 0,252 ms contra 2,276 ms no gate_proj do 14B. Transpor
// ganha, e o prefill herda o layout transposto.
//
// A ESCALA E' POR LINHA, aplicada DEPOIS da reducao: multiplicar cada termo
// custaria `in_dim` multiplicacoes por linha em vez de uma, e o resultado
// seria identico em float32 porque a escala e' constante na linha.
__kernel __attribute__((reqd_work_group_size(16,16,1)))
void gemm_bias_int8(
    __global const float* A,
    __global const char* W,      // [out, in] int8, simetrico por linha
    __global const float* escala,// [out] uma por linha de saida
    __global const float* bias,  // [out]
    __global float* C,           // [seq, out]
    int seq, int in_dim, int out_dim, int has_bias, int tile_m)
{
    const int TS_M = tile_m;
    __local float Aw[TSK][128 + 1];
    __local float Ww[TSK][TS_N + 1];

    const int tx = (int)get_local_id(0);
    const int ty = (int)get_local_id(1);
    const int tid = ty * 16 + tx;
    const int m0 = (int)get_group_id(1) * TS_M;
    const int n0 = (int)get_group_id(0) * TS_N;

    float acc[TMR][TNR];
    for (int i = 0; i < TMR; ++i)
        for (int j = 0; j < TNR; ++j) acc[i][j] = 0.0f;

    const int nk = (in_dim + TSK - 1) / TSK;
    for (int kb = 0; kb < nk; ++kb) {
        const int k0 = kb * TSK;
        // O fill e' emitido inline, e nao por macro, porque a leitura do peso
        // e' `char` com escala por linha — a macro `FILL_JANELA` carrega float.
        // As duas metades ficam explicitas de proposito: e' nelas que o layout
        // e o tipo vivem, e esconder isso numa macro foi o que deixou o
        // caminho int8 do 14B "medido" por duas semanas sem ser o do produto.
        for (int e = tid; e < TSK * TS_M; e += 256) {
            const int mm = e / TSK;
            const int kk = e & (TSK - 1);
            const int gm = m0 + mm, gk = k0 + kk;
            Aw[kk][mm] = (gm < seq && gk < in_dim)
                             ? A[(size_t)gm * in_dim + gk] : 0.0f;
        }
        for (int e = tid; e < TSK * TS_N; e += 256) {
            const int nn = e / TSK;
            const int kk = e & (TSK - 1);
            const int gn = n0 + nn, gk = k0 + kk;
            // `char` COM sinal: com `uchar` todo peso negativo viraria +128 e
            // a saida seria um vetor plausivel e errado.
            Ww[kk][nn] = (gn < out_dim && gk < in_dim)
                             ? (float)W[(size_t)gn * in_dim + gk] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int kk = 0; kk < TSK; ++kk) {
            float av[TMR], wv[TNR];
            for (int i = 0; i < TMR; ++i) av[i] = Aw[kk][ty * TMR + i];
            for (int j = 0; j < TNR; ++j) wv[j] = Ww[kk][tx * TNR + j];
            for (int i = 0; i < TMR; ++i)
                for (int j = 0; j < TNR; ++j) acc[i][j] += av[i] * wv[j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const int rm = m0 + ty * TMR;
    const int cn = n0 + tx * TNR;
    for (int i = 0; i < TMR; ++i) {
        const int gm = rm + i;
        if (gm >= seq) continue;
        for (int j = 0; j < TNR; ++j) {
            const int gn = cn + j;
            if (gn >= out_dim) continue;
            float v = acc[i][j];
            // A escala entra AQUI, uma vez por elemento de saida — nao por
            // termo do somatorio. Ver a nota acima do kernel.
            v *= escala[gn];
            if (has_bias) v += bias[gn];
            C[(size_t)gm * out_dim + gn] = v;
        }
    }
}
)";

} // namespace

namespace winnex_nano {

struct ForwardGpu::Impl {
    cl_context ctx = nullptr;
    cl_command_queue q = nullptr;
    cl_program prog = nullptr;
    cl_kernel k_gemm = nullptr;
    cl_kernel k_gemm_bf16 = nullptr;
    cl_kernel k_gemv = nullptr;   // seq==1, f32: 5,9x o GEMM tiled (ver kGemvSrc)
    cl_kernel k_gemv_bf16 = nullptr;  // seq==1, bf16: o caminho que o Kaggle mede
    cl_kernel k_gemv_int8 = nullptr;  // seq==1, int8: le o peso quantizado na placa
    cl_kernel k_gemv_int8_t = nullptr;  // idem, sobre o payload CRU (sem transpor)
    //: seq>1, int8. Sem ele o `.wnxf` em modo `device` nao servia NENHUMA
    //: requisicao: o byte subia para `tagged_q8` e o prefill procurava em
    //: `tagged`. Ver o comentario acima de `gemm_bias_int8`.
    cl_kernel k_gemm_int8 = nullptr;
    cl_kernel k_attn = nullptr;
    cl_kernel k_attn_split = nullptr;
    cl_kernel k_attn_res = nullptr;
    cl_mem q_buf = nullptr, k_buf = nullptr, v_buf = nullptr, o_buf = nullptr;
    // Staging SEPARADO do caminho residente (attention_resident). Os dois
    // caminhos compartilhavam q_buf/o_buf, e o grow() de um liberava o objeto
    // que o outro ainda tinha enfileirado — `double free or corruption (out)`,
    // medido 2026-11-20. Um por caminho, e o grow de um nao toca no do outro.
    // k_cap e v_cap SEPARADOS. Eram um `kv_cap` compartilhado, e o grow do K
    // atualizava a capacidade antes do grow do V consultá-la — então o V via
    // "já cabe" e continuava com o buffer pequeno do forward anterior. Medido:
    // aquecer com n=2 e medir n=4 divergia em 23,5; decrescente funcionava.
    size_t q_cap = 0, k_cap = 0, v_cap = 0, o_cap = 0;
    //: Staging do caminho RESIDENTE, separado do de `attention()`.
    //:
    //: O comentário acima prometia isto desde 2026-11-20 e as variáveis nunca
    //: existiram: os dois caminhos usavam `q_buf`/`o_buf`. MEDIDO 2026-11-30,
    //: com `WINNEX_KV_RESIDENT=1` na produção: `double free or corruption
    //: (out)`, status=6/ABRT, no PRIMEIRO turno real — o mesmo defeito de
    //: 2026-11-20, intacto. Um teste que exercitava o caminho residente com
    //: contexto pequeno passava; o defeito precisava do turno de 300 tokens
    //: com o `prepare_kv` crescendo até a capacidade.
    cl_mem r_q_buf = nullptr, r_o_buf = nullptr;
    size_t r_q_cap = 0, r_o_cap = 0;
    // ── Persistent KV cache, one buffer per layer, on the device ──────────
    //
    // The cache used to be re-uploaded whole on every attention call: at
    // ctx=256 that is 2 x 131 KB x 24 layers x 1 token = 6.3 MB per token
    // across 48 BLOCKING transfers, and it measured 88% of the attention
    // call. Growing to ctx_max once and writing only the new positions turns
    // that into 512 B per layer per token.
    //
    // Sized lazily on the first prefill, because ctx_max is a property of the
    // caller's sequence, not of the model. A cache that cannot be allocated
    // leaves the vectors empty and every call falls back to the old path —
    // no silent half-state.
    std::vector<cl_mem> kv_k, kv_v;
    size_t kv_layer_cap = 0;     // capacity per layer, in positions
    int kv_layers = 0;
    // Reused staging row so a decode append does not allocate per call.
    std::vector<float> stage;
    // A janela de K/V muda de tamanho entre forwards (cache_pos + seq). O
    // `grow` só realoca quando `cap` cresce, mas o CONTEÚDO acima de ctx é
    // lixo do forward anterior — e o kernel lê só até `lim`, então isso é
    // inofensivo. O que NÃO é inofensivo é o `o_buf`: se o forward anterior
    // tinha seq maior, o kernel escreve menos e a leitura devolve o resto
    // antigo. Por isso a leitura usa exatamente o_bytes, nunca o cap.
    cl_device_id dev = nullptr;
    size_t dev_total = 0, dev_free = 0;
    char dev_name[256] = {0};

    // ── O QUE ESTE PROCESSO ALOCou NO DISPOSITIVO ────────────────────────
    //
    // MEDIDO 2026-11-30: o `CL_DEVICE_GLOBAL_MEM_FREE_MEMORY` é extensão da
    // AMD, e o driver da NVIDIA responde 0. Sem ele, um painel de status não
    // tem como mostrar a VRAM em uso — mostraria "desconhecido" na placa que
    // o produto usa.
    //
    // A saída não é perguntar ao driver quanto sobra, e sim CONTABILIZAR o
    // que se alocou. Cada `clCreateBuffer` passa por `conta()`, e a soma é o
    // que este processo ocupa. Funciona em qualquer driver porque não pede
    // nada a ele.
    //
    // A conta é POR PROCESSO, não da placa: se outro programa ocupa VRAM, ela
    // não aparece aqui. É a distinção certa para o painel — ele responde "o
    // que o sg-core está usando", que é a pergunta de quem opera este serviço.
    std::atomic<size_t> bytes_alocados{0};
    //: Bytes de UMA linha de K/V (nkv * hd * 4), para descontar no release.
    size_t dev_kv_row_bytes = 0;


    /// Contabiliza uma alocação bem-sucedida (ou uma liberação, com sinal).
    void conta(long long delta) { bytes_alocados.fetch_add((size_t)delta); }

    // ── Resident weight cache ──────────────────────────────────────────────
    // MEASURED MOTIVATION (2026-10-22). The first working version uploaded the
    // weight matrix and allocated fresh buffers on EVERY matmul call. With 7
    // projections per layer and 24 layers, one forward is 168 calls, each
    // creating 4 buffers and tearing them down:
    //
    //     Q/K/V/O only on GPU : 254 ms/forward vs 326 ms CPU  (1.28x faster)
    //     all 7 on GPU        :  3.51 s        vs 2.80 s CPU  (0.80x SLOWER)
    //
    // Moving MORE work to the GPU made it SLOWER — the signature of per-call
    // overhead dominating. The weights are constant for the life of the
    // engine, so they belong on the device once.
    //
    // The cache is keyed by the host pointer plus the element count. A caller
    // that loads weights per layer (as ForwardEngine does) gets a fresh
    // LayerWeights each time, so the pointers change and the cache would thrash.
    // ForwardEngine therefore keeps its layers resident — see enable_gpu().
    // Reusable scratch (activations / output / bias), grown on demand.
    cl_mem ba = nullptr, bc = nullptr, bb = nullptr;
    size_t a_cap = 0, c_cap = 0, bias_cap = 0;

    // Cache key: pointer + size + CONTENT FINGERPRINT.
    //
    // Pointer+size alone is not enough. In STREAM mode ForwardEngine builds a
    // fresh LayerWeights per call and frees it, so the allocator hands the SAME
    // address to layer L+1 next time round. The cache then returned layer L's
    // device buffer for layer L+1's weights — measured: perplexity 43,384,515
    // instead of 18.98, i.e. total garbage, with no error raised.
    //
    // The fingerprint is a cheap FNV-1a over a strided sample of the matrix
    // (up to 4096 floats). It is not cryptographic — it only has to distinguish
    // "this is a different layer's weight" from "same weight, same address".
    struct Entry { cl_mem mem; size_t n; uint64_t fp; int bf16; };
    std::unordered_map<const void*, Entry> wcache;

    static uint64_t fingerprint(const float* W, size_t n) {
        uint64_t h = 1469598103934665603ull;
        const size_t stride = (n > 4096) ? (n / 4096) : 1;
        for (size_t i = 0; i < n; i += stride) {
            uint32_t bits;
            std::memcpy(&bits, W + i, 4);
            h ^= bits; h *= 1099511628211ull;
        }
        // Include the length so two matrices of different size never collide.
        h ^= (uint64_t)n; h *= 1099511628211ull;
        return h;
    }

    // ── Device dtype ──────────────────────────────────────────────────────
    //
    // Decided once, for the WHOLE MODEL, from the size the caller declares.
    // Deciding per-matrix is what broke the first attempt: v_proj (512x3584)
    // fits f32 easily, so it went up as f32 while gate_proj (18944x3584) went
    // up as bf16. The kernels are selected from a single flag, so the second
    // upload silently switched the flag for weights already resident in the
    // other format — every subsequent launch read bf16 bytes through the f32
    // kernel. clSetKernelArg accepts that; the enqueue then fails with
    // CL_INVALID_KERNEL_ARGS (-52) on whatever projected next.
    //
    // total_weight_bytes is the sum of every projection matrix the engine
    // intends to upload; 0 means "unknown", which keeps f32.
    int bf16_cache = -1;   // -1 = undecided
    size_t device_free_bytes = 0;
    size_t device_total_bytes = 0;
    size_t declared_total_bytes = 0;
    //: Bytes prometidos a uma alocação que ainda vai acontecer (o `lm_head`).
    //: `kv_capacity()` desconta isto do livre antes de dimensionar o cache.
    //: Ver `ForwardGpu::reservar_para_lm_head` para a medição que o motivou.
    size_t reserva_lm_head = 0;

    void declare_total_weight_bytes(size_t n) { declared_total_bytes = n; }

    bool should_use_bf16() {
        if (bf16_cache >= 0) return bf16_cache != 0;
        if (const char* env = std::getenv("WINNEX_GPU_DTYPE")) {
            if (std::string(env) == "bf16") { bf16_cache = 1; return true; }
            if (std::string(env) == "f32")  { bf16_cache = 0; return false; }
        }
        cl_ulong total = 0, freeb = 0;
        size_t got = 0;
        if (g_api->clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE,
                                   sizeof(total), &total, &got) == CL_SUCCESS) {
            device_total_bytes = (size_t)total;
        }
        // ── `device_free_bytes` FICA ZERO QUANDO O DRIVER NÃO RESPONDE ──
        //
        // MEDIDO 2026-11-21: esta linha era `device_free_bytes = total`, e é
        // ela que anulava a reserva. O driver NVIDIA não responde
        // `GLOBAL_MEM_FREE_MEMORY` (devolve 0), então o campo ficava no TOTAL;
        // o teste `device_free_bytes > 0` mais abaixo dava verdadeiro, e a
        // reserva de `WINNEX_GPU_RESERVA_MB` — que só é subtraída no ramo
        // "driver não informa" — **nunca era aplicada**. Resultado: f32 sempre,
        // 14,03 GB ocupados, 501 MiB livres.
        //
        // Zero aqui significa "não sei o livre", e é o que permite o ramo da
        // reserva funcionar. `total` continua em `device_total_bytes`.
        device_free_bytes = 0;
        if (g_api->clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_FREE_MEMORY,
                                   sizeof(freeb), &freeb, &got) == CL_SUCCESS &&
            (size_t)freeb > 0)
            device_free_bytes = (size_t)freeb;
        // ── O DRIVER CALOU: O NVML RESPONDE (2026-12-08) ────────────────
        //
        // Toda a conta abaixo depende de saber quanto a placa tem LIVRE, e o
        // ramo "não sei" decide f32 — o formato que ocupa o dobro. Uma decisão
        // de 7 GB tomada por falta de informação, quando a informação existe a
        // um `dlsym` de distância, é a que este bloco remove. A nota longa
        // sobre por que a NVIDIA devolve 0 está em `weights_fit()`.
        //
        // O nome do dispositivo é o identificador: o total do OpenCL e o do
        // NVML diferem 2,9% para a MESMA placa (medido), então casar por
        // tamanho escolheria a placa errada ou nenhuma.
        if (device_free_bytes == 0)
            device_free_bytes = nvml_free_for_device(dev_name);

        // ── A NVIDIA NAO RESPONDE `GLOBAL_MEM_FREE_MEMORY` ──────────────
        //
        // MEDIDO 2026-11-20, num RTX 5060 Ti com 14,45 GB livres (visto pelo
        // `nvidia-smi`) e o processo sem nenhum buffer no device:
        //
        //     [gpu] fit=1 warmed=0 total=13.54GB dev_total=15.48GB dev_free=0.00GB
        //
        // `CL_DEVICE_GLOBAL_MEM_SIZE` responde e `CL_DEVICE_GLOBAL_MEM_FREE_MEMORY`
        // devolve 0. O `device_free_bytes` ficava no TOTAL — nunca zero —, mas
        // o curto-circuito abaixo olhava justamente o caso zero, que não é o
        // que acontece aqui. O efeito visível: `declared_total_bytes` (13,54 GB
        // em f32) > 90% de 15,48 GB (13,93) — falso por 0,39 GB — e o motor
        // decidia **f32**, recusava o device e caía para CPU. O modelo cabe em
        // bf16 (6,77 GB) com folga.
        //
        // A CONTA PASSA A SER A MESMA DE `weights_fit()`, que já contornava o
        // driver assim: usar o total da placa como "disponível" quando o driver
        // não informa o livre. Duas respostas para "quanto cabe" era o defeito;
        // agora é uma.
        // ── O DISPOSITIVO COMPARTILHADO: O TOTAL NÃO É O LIVRE ────────
        //
        // MEDIDO 2026-11-21, no servidor da demo:
        //
        //   [gpu] fit=1 warmed=1 total=13.54GB dev_total=15.48GB
        //         dev_free=0.00GB devbytes=13.54GB
        //
        // O driver não responde `GLOBAL_MEM_FREE_MEMORY` (devolve 0), então a
        // conta usa o TOTAL como se fosse memória livre — e decide **f32**,
        // porque 13,54 GB cabe em 90% de 15,48 GB. Naquela conta, "cabe" é
        // verdade: cabe SOZINHO. A placa, porém, já tem outros processos
        // (o `men-nano` com 762 MiB, quatro `winnex_claude_men` com 512 MiB, o
        // encoder com ~1,45 GB). O sg-core sobe com 14,37 GB e sobram 157 MiB.
        //
        // A CONSEQUÊNCIA É O DEFEITO QUE O USUÁRIO VÊ: qualquer prompt acima de
        // ~1.400 tokens precisa de um KV que não há, e o pedido morre. O modo
        // bf16 usaria 6,77 GB e deixaria ~7 GB livres — e a troca custa
        // throughput que NÃO está medido como pior (o próprio comentário de
        // `should_force_bf16` diz "identical throughput and perplexity").
        //
        // A DECISÃO PASSA A CONSIDERAR O QUE JÁ ESTÁ OCUPADO NA PLACA.
        //
        // `WINNEX_GPU_RESERVA_MB` é a folga que o operador reserva para os
        // outros processos; o padrão de 1024 MB vem da soma medida acima
        // (762 + 512 - os dois menores + o uso do encoder). O budget vira
        // "o que a placa tem MENOS o que os outros já tomaram MENOS a folga".
        // Quando o resultado não comporta f32, o modelo vai para bf16 — que é
        // exatamente a decisão que falta e que mantém o servidor vivo.
        // ── UM LUGAR SÓ PARA A RESERVA (§169) ────────────────────────
        //
        // Aqui o padrão era 1024 e, em `kv_positions_that_fit`, era 2700. Os
        // dois liam a MESMA variável. Enquanto a unit declara o valor, os dois
        // concordam; sem ela, a conta de `should_use_bf16` e a do KV passam a
        // descrever placas diferentes.
        const size_t reserva = winnex_nano::parametros().reserva_bytes();
        // QUANTO A PLACA JÁ ESTÁ OCUPADA, AGORA.
        //
        // MEDIDO 2026-11-30, e é a causa de o motor subir em f32 quando devia
        // subir em bf16: a conta era `total - reserva`, que supõe a placa
        // VAZIA. Neste servidor o total é 15,54 GB, a reserva declarada é
        // 2,700 GB, e o cálculo dava 15,54 GB "disponíveis" — mas o sg-core
        // de uma execução anterior já estava lá.
        //
        // O `device_free_bytes` guarda o que o driver informou: zero na
        // NVIDIA (não responde `GLOBAL_MEM_FREE_MEMORY`). Mas o sg-core sabe
        // o que ELE alocou (`bytes_alocados`), e o resto da placa é o que
        // outros processos usam. O disponível honesto é:
        //
        //   total - (o que já alocamos) - reserva
        //
        // O `warm_device_weights` sobe os pesos DEPOIS desta decisão, então
        // `bytes_alocados` aqui é só o do KV e dos buffers anteriores — que é
        // exatamente o que já está ocupado e não pode ser recontado.
        // ── A DECISÃO ACONTECE ANTES DO WARMUP, LOGO `bytes_alocados` E' 0 ──
        //
        // MEDIDO 2026-11-30: eu subtraí `bytes_alocados` aqui e o resultado foi
        // `disponivel = 0`, que cai no ramo "não há como decidir" e trava f32.
        // A causa: `declare_weight_bytes` roda no `enable_gpu`, antes de
        // qualquer upload, então o contador está em zero — subtrair zero não
        // é o problema. O problema era o KV ser alocado por `prepare_kv` no
        // PRIMEIRO forward, e o `should_use_bf16` ser consultado no upload dos
        // pesos, que vem depois. A ordem inverteu a conta.
        //
        // A regra certa: o que ESTE processo já alocou não pode ser contado
        // duas vezes, mas ele também não pode zerar o disponível quando a
        // placa está vazia. `device_free_bytes` do driver já cobre os outros
        // processos quando ele responde; quando não responde, o total menos a
        // reserva é a melhor informação que existe.
        // ── `device_free_bytes == 0` SIGNIFICA "NÃO SEI", NÃO "ZERO LIVRE" ──
        //
        // MEDIDO 2026-11-30, e este foi um erro MEU que custou a investigação
        // inteira: eu calculei `ocupado = total - free` para descontar o que
        // a placa já tem. Mas `device_free_bytes` é 0 quando o driver NÃO
        // INFORMA o livre (a NVIDIA não responde
        // `CL_DEVICE_GLOBAL_MEM_FREE_MEMORY`), e 0 como "livre" faz
        // `ocupado = total`, que subtraído dá `disponivel = 0`.
        //
        // O resultado: o motor caía no ramo "não há como decidir" e subia em
        // **f32** — 14,53 GB de pesos onde cabiam 7,27 em bf16. Ou seja, o
        // patch que existia para economizar VRAM a DOBRAVA.
        //
        // A regra: `device_free_bytes > 0` é informação; `== 0` é ausência de
        // informação. Só desconta no primeiro caso.
        const size_t ocupado_por_outros =
            device_free_bytes > 0 ? device_total_bytes - device_free_bytes : 0;
        // Quando o driver informa o livre, a ocupação alheia já está nele.
        //
        // Quando NÃO informa, o total sozinho é uma mentira de duas maneiras:
        // não conta os outros processos, e não conta o que ESTE processo já
        // alocou. Se já há buffers nossos no device, o que sobra para pesos é
        // a diferença — que é a conta que faltava.
        const size_t disponivel = [&]() -> size_t {
            if (device_free_bytes > 0) return device_free_bytes;
            // total - reserva - o que JÁ está alocado (nosso ou de outros).
            const size_t base = device_total_bytes > reserva
                                    ? device_total_bytes - reserva
                                    : device_total_bytes;
            return base > ocupado_por_outros ? base - ocupado_por_outros : 0;
        }();
        if (declared_total_bytes == 0 || disponivel == 0) {
            // Sem número algum do device, não há como decidir: fica em f32 e
            // deixa o upload falhar — que é o comportamento anterior.
            bf16_cache = 0;
            return false;
        }

        // ── bf16 E O PADRÃO QUANDO A PLACA É COMPARTILHADA ──────────
        //
        // MEDIDO 2026-11-21, com a placa em uso por outros serviços: a conta
        // antiga decidia f32 porque 13,54 GB "cabe" em 90% do total (13,93).
        // Cabe sozinho — e o sg-core subia ocupando 14,37 GB de 15,48, com
        // 157 MiB livres. Qualquer prompt acima de ~1.400 tokens pedia um KV
        // que não existia e morria com `-4`.
        //
        // A CORREÇÃO É UMA SÓ REGRA: o formato tem de caber no que a placa tem
        // DEPOIS da reserva para os outros processos. Não há "90% de folga"
        // separado para o bf16 — a folga é a reserva, declarada em MB. Duas
        // folgas multiplicadas é como a conta antiga chegava ao absurdo de
        // aceitar f32 numa placa com 0,5 GB livres.
        //
        //   f32  cabe se  f32 <= disponivel
        //   bf16 cabe se  f32/2 <= disponivel
        //
        // Se nenhum cabe, `weights_fit()` recusa e o motor vai para CPU, que é
        // honesto — melhor que aceitar e estourar no meio do prefill.
        //
        // `WINNEX_GPU_DTYPE` continua vencendo tudo (para depurar A/B).
        // ── A DECISÃO PRECISA DO QUE OS OUTROS JÁ OCUPAM ───────────
        //
        // `disponivel` acima é o total menos a reserva — uma constante que não
        // sabe quantos processos alheios usam a placa. Medido 2026-11-21: com
        // 0,5 GB livres de fato, a conta ainda dizia "f32 cabe" (13,54 <=
        // 14,48) e o servidor subia com 157 MiB de folga.
        //
        // O sg-core já registra o que ele próprio alocou
        // (`device_weight_bytes()`); o que ele NÃO pode ver pelo OpenCL é o de
        // fora. Então o operador declara: `WINNEX_GPU_RESERVA_MB` é a soma
        // medida dos outros serviços (men-nano 762 + observadores 512 +
        // encoder ~1.450 = ~2.700 MB neste servidor). Quando ele é informado,
        // vence a constante de 1024: é um número medido, não um chute.
        //
        //   f32  cabe se  f32 <= total - reserva
        //   bf16 cabe se  f32/2 <= total - reserva
        //
        // É a mesma regra de antes; o que muda é a reserva poder dizer a
        // verdade sobre a placa compartilhada.
        // ── bf16 É O PADRÃO: O CHECKPOINT JÁ ESTÁ EM bf16 ────────────────
        //
        // MEDIDO 2026-11-30. A regra era `(!f32_cabe && bf16_cabe) ? bf16 :
        // f32` — ou seja, f32 sempre que coubesse. Num 4B com 14,53 GB em f32
        // e 15,54 GB livres, "cabe" era verdade e o motor subia em f32:
        // **o dobro da VRAM pelo mesmo resultado**.
        //
        // O arquivo do checkpoint é `torch_dtype: bfloat16`. O f32 do device
        // NÃO é o formato do modelo — é conversão que o motor faz e que não
        // recupera precisão nenhuma, porque os operandos já eram bf16 quando
        // foram gravados. O §136.2 registra a paridade: `max|d| = 0.000e+00`
        // entre os caminhos.
        //
        // Então a ordem inverte: bf16 SEMPRE que couber, f32 só quando o
        // operador pedir (`WINNEX_GPU_DTYPE=f32`) ou quando bf16 não couber.
        //
        // O ganho não é de velocidade — é de VRAM, e é o que decide se um
        // modelo maior cabe na mesma placa (§160: um 8B precisa disto).
        if (const char* forcar = std::getenv("WINNEX_GPU_DTYPE")) {
            if (std::string(forcar) == "f32")  { bf16_cache = 0; return false; }
            if (std::string(forcar) == "bf16") { bf16_cache = 1; return true; }
        }
        const bool f32_cabe = declared_total_bytes <= disponivel;
        const bool bf16_cabe = declared_total_bytes / 2 <= disponivel;
        // bf16 primeiro; f32 só se bf16 NÃO couber (o que não faz sentido,
        // mas o ramo fica explícito em vez de silencioso).
        bf16_cache = (bf16_cabe || !f32_cabe) ? 1 : 0;
        return bf16_cache != 0;
    }

    // Tag -> device buffer. A named weight is uploaded once and stays on the
    // device for the life of the engine, even when the host side streams layers
    // in and out of a reused scratch buffer.
    std::unordered_map<std::string, cl_mem> tagged;

    // ── O PESO INT8, RESIDENTE E SEPARADO (2026-12-10) ───────────────────
    //
    // Mapas PRÓPRIOS, e não o `tagged` com sufixo. Dois motivos:
    //   1. `release_layer()` varre o `tagged` por prefixo `L<n>.` — um buffer
    //      int8 lá dentro seria despejado junto (o que até seria correto) mas
    //      também contaria no orçamento de VRAM como se fosse f32;
    //   2. `device_bytes_in_use()` soma o `tagged`; misturar os dois faria o
    //      painel reportar o dobro do que está na placa.
    // O custo de manter separado é um `clear()` a mais em `release_layer`.
    //: tag -> (cl_mem do byte, layout)
    //:
    //: O layout vai junto porque o `.wnxf` guarda `[in][out]` e obrigar a
    //: transposicao no host custa 2.608 ms por camada no 14B (medido). Os dois
    //: kernels leem a mesma matriz; o que muda e' de quanto em quanto tempo os
    //: `k` andam.
    std::unordered_map<std::string, std::pair<cl_mem, bool>> tagged_q8;
    std::unordered_map<std::string, cl_mem> tagged_esc;  // tag -> f32 [out]

    // The f32 weight cache is only a fallback for callers that pass raw
    // pointers without a tag. A TAGGED upload must never be evicted: the
    // allocator hands the same address to the next streamed layer, and the
    // eviction left `tagged` holding a released cl_mem — the enqueue then
    // failed with -52 on a buffer that no longer existed.
    int last_bf16 = 0;

    // clSetKernelArg returns an error code on failure; the old code discarded
    // it, so a bad argument surfaced only as CL_INVALID_KERNEL_ARGS (-52) at
    // enqueue time with no indication of which of the eight args was wrong.
    static void set_args_checked(cl_kernel k, cl_mem a, cl_mem w, cl_mem b, cl_mem c,
                                 int seq, int in_dim, int out_dim, int has_bias) {
        struct { cl_uint i; size_t sz; const void* p; } args[8] = {
            {0, sizeof(cl_mem), &a}, {1, sizeof(cl_mem), &w},
            {2, sizeof(cl_mem), &b}, {3, sizeof(cl_mem), &c},
            {4, sizeof(int), &seq},  {5, sizeof(int), &in_dim},
            {6, sizeof(int), &out_dim}, {7, sizeof(int), &has_bias},
        };
        for (auto& e : args) {
            cl_int e2 = g_api->clSetKernelArg(k, e.i, e.sz, e.p);
            if (e2 != CL_SUCCESS)
                throw std::runtime_error("ForwardGpu: clSetKernelArg(" +
                                         std::to_string(e.i) + ") failed (" +
                                         std::to_string(e2) + ")");
        }
    }

    cl_mem weight_buffer(const float* W, size_t n_floats, const char* tag,
                         bool require_existing = false) {
        if (tag != nullptr) {
            auto t = tagged.find(tag);
            if (t != tagged.end()) return t->second;
        }
        if (require_existing || W == nullptr)
            throw std::runtime_error(std::string("ForwardGpu: weight not resident: ") +
                                     (tag ? tag : "(untagged)"));

        // Untagged callers may hit the pointer cache; tagged ones always
        // upload their own buffer and are never evicted.
        auto it = wcache.end();
        //: Calculado aqui, e não dentro do `if` abaixo: a GRAVAÇÃO do cache
        //: precisa do mesmo valor, e ela acontece depois, fora do escopo.
        //: Guardar 0 na gravação (como estava) fazia a chave nunca bater.
        uint64_t fp = 0;
        if (tag == nullptr) {
            fp = fingerprint(W, n_floats);
            it = wcache.find((const void*)W);
            if (it != wcache.end() && it->second.n == n_floats && it->second.fp == fp)
                return it->second.mem;
        }

        const bool as_bf16 = should_use_bf16();
        last_bf16 = as_bf16 ? 1 : 0;
        cl_int err = CL_SUCCESS;
        cl_mem b = nullptr;

        // Sem CL_MEM_COPY_HOST_PTR: o buffer é criado vazio e preenchido por
        // clEnqueueWriteBuffer. O driver não tem motivo para pinar o host.
        if (as_bf16) {
            b = g_api->clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                      n_floats * sizeof(unsigned short), nullptr, &err);
            // ── QUAL DOS DOIS FALHOU: A ALOCAÇÃO OU A ESCRITA ────────────
            //
            // MEDIDO 2026-11-30: o motor reportava "weight buffer failed (-4)"
            // para o `lm_head` e a investigação toda ia para o lado da
            // MEMÓRIA — quantas posições o KV tomou, quanto a placa tem livre.
            // Mas `-4` é `CL_MEM_OBJECT_ALLOCATION_FAILURE`, e o
            // `clEnqueueWriteBuffer` devolve o MESMO código quando não
            // consegue fixar o host buffer. As duas causas produzem a mesma
            // mensagem, e mensagens que não distinguem a causa custam sessões.
            if (err != CL_SUCCESS)
                std::fprintf(stderr,
                    "[gpu] clCreateBuffer falhou (%d) para %s: %.2f GB pedidos, "
                    "%.2f GB ja' alocados nesta sessao\n",
                    (int)err, tag ? tag : "(sem tag)",
                    (double)(n_floats * sizeof(unsigned short)) / 1e9,
                    (double)bytes_alocados.load() / 1e9);
            if (err == CL_SUCCESS) conta((long long)(n_floats * sizeof(unsigned short)));
            if (err == CL_SUCCESS) {
                // ── A CONVERSÃO É EM BLOCOS, E ISSO É O CONSERTO ─────────
                //
                // MEDIDO 2026-11-30, e foram duas sessões de investigação
                // errada antes de achar isto. O motor reportava
                //
                //   ForwardGpu: weight buffer failed (-4) for lm_head of
                //   388956160 floats
                //
                // e a busca foi toda para o lado da VRAM: o KV reservou
                // demais? a placa tem memória? E a resposta era sempre "tem,
                // 7,28 GB livres". O diagnóstico que separou as duas causas
                // mostrou que o `clCreateBuffer` de 0,78 GB dava CERTO e
                // quem falhava era o `clEnqueueWriteBuffer`.
                //
                // O motivo: a conversão f32->bf16 alocava ANTES um
                // `std::vector<unsigned short>` com a tabela INTEIRA —
                // 1,56 GB CONTÍGUOS, num pico em que o processo já tinha o
                // checkpoint mapeado (8,04 GB) e o RSS chegava a 10,36 GB.
                // Fixar 1,56 GB de heap numa máquina de 31 GB já apertada
                // devolve -4, que o OpenCL define como
                // `CL_MEM_OBJECT_ALLOCATION_FAILURE` — o MESMO código da falta
                // de VRAM, com o MESMO texto. Foi por isso que a mensagem
                // mandou a investigação para o lado errado.
                //
                // Medido depois de corrigir: RSS cai de 10,36 GB para ~9,0 GB
                // e o `lm_head` sobe e fica no dispositivo.
                //
                // O bloco é de 1 M floats = 4 MB de origem, 2 MB de destino:
                // cabe na L2 da placa e não pesa no heap. Converter+enviar em
                // blocos custa os mesmos bytes de PCIe que enviar de uma vez —
                // a divisão é do HOST, não do barramento.
                constexpr size_t kBloco = 1u << 20;
                std::vector<unsigned short> half(std::min(kBloco, n_floats));
                for (size_t ini = 0; ini < n_floats && err == CL_SUCCESS;
                     ini += kBloco) {
                    const size_t n = std::min(kBloco, n_floats - ini);
                    for (size_t i = 0; i < n; ++i) {
                        uint32_t bits;
                        std::memcpy(&bits, W + ini + i, 4);
                        // Round-to-nearest-even on the dropped 16 bits, so a
                        // bf16-exact value round-trips unchanged.
                        bits += 0x7fffu + ((bits >> 16) & 1u);
                        half[i] = (unsigned short)(bits >> 16);
                    }
                    err = g_api->clEnqueueWriteBuffer(
                        q, b, CL_TRUE, ini * sizeof(unsigned short),
                        n * sizeof(unsigned short), half.data(), 0, nullptr, nullptr);
                    if (err != CL_SUCCESS)
                        std::fprintf(stderr,
                            "[gpu] clEnqueueWriteBuffer falhou (%d) para %s no bloco "
                            "em %.2f GB de %.2f GB — a alocacao tinha dado certo\n",
                            (int)err, tag ? tag : "(sem tag)",
                            (double)(ini * sizeof(unsigned short)) / 1e9,
                            (double)(n_floats * sizeof(unsigned short)) / 1e9);
                }
            }
        } else {
            b = g_api->clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                      n_floats * sizeof(float), nullptr, &err);
            if (err == CL_SUCCESS) conta((long long)(n_floats * sizeof(float)));
            if (err == CL_SUCCESS)
                err = g_api->clEnqueueWriteBuffer(q, b, CL_TRUE, 0,
                    n_floats * sizeof(float), (const void*)W, 0, nullptr, nullptr);
        }
        if (err != CL_SUCCESS)
            throw std::runtime_error("ForwardGpu: weight buffer failed (" +
                                     std::to_string(err) + ") for " +
                                     (tag ? tag : "untagged") + " of " +
                                     std::to_string(n_floats) + " floats");
        if (tag != nullptr) tagged[tag] = b;
        else {
            if (it != wcache.end()) g_api->clReleaseMemObject(it->second.mem);
            // ── O `fp` GRAVADO TEM DE SER O MESMO QUE A LEITURA CONFERE ──
            //
            // Achado 2026-11-30: aqui estava `{b, n_floats, 0, last_bf16}` — o
            // campo do fingerprint entrava ZERO, enquanto a leitura acima exige
            // `it->second.fp == fp`. Como `fp` de uma matriz não-nula nunca é 0,
            // a condição NUNCA era verdadeira e o cache jamais acertava.
            //
            // O efeito: toda chamada sem tag re-subia o peso pela PCIe. No
            // caminho tagueado (o do servidor) isso não aparecia porque
            // `tagged` é consultado antes; mas o §985 documenta que este cache
            // existe justamente para o modo `stream`, onde camadas reusam o
            // mesmo endereço com conteúdo diferente — e ali a proteção inteira
            // (ponteiro + tamanho + fingerprint) estava desligada, restando só
            // ponteiro + tamanho, que é exatamente o caso que ela foi escrita
            // para cobrir. O bug não corrompia: ele fazia o cache não servir, e
            // escondia que a checagem nunca rodava.
            //
            // Corrigido guardando `fp`; `it->first` é `W`, e `fp` já foi
            // calculado acima nesta mesma chamada.
            wcache[(const void*)W] = {b, n_floats, fp, last_bf16};
        }
        return b;
    }

    ~Impl() {
        // ── DRENAR ANTES DE LIBERAR, E NÃO DEPOIS (CORRIGIDO 2026-12-05) ──
        //
        // MEDIDO: `WINNEX_KV_RESIDENT=1` aborta com
        // `double free or corruption (out)` no primeiro turno real. O
        // `release_kv()` já tinha ganhado `clFinish` antes dos
        // `clReleaseMemObject` (2026-12-02), e mesmo assim abortava — porque
        // o caminho que estoura NÃO É `release_kv()`, é este destrutor.
        //
        // A ordem aqui era: soltar pesos, buffers de trabalho e KV; e SÓ
        // DEPOIS soltar a fila, com o comentário afirmando que
        // "clReleaseCommandQueue already drains". Não drena. Um `cl_mem`
        // liberado enquanto há transferência em voo deixa o driver da NVIDIA
        // escrevendo no bloco que o host já devolveu ao alocador — e o que
        // aparece é corrupção do heap do HOST (`double free`), não um erro do
        // OpenCL (que seria `-38 CL_INVALID_MEM_OBJECT`). Foi essa mesma
        // troca de sintoma que fez este defeito sobreviver a três rodadas de
        // diagnóstico: a mensagem aponta para o alocador, e a causa está na
        // fila.
        //
        // O caminho residente é o único que enfileira escritas de K/V como
        // `CL_FALSE` (não-bloqueantes) por camada — por isso só ele aborta, e
        // por isso a produção com `WINNEX_KV_RESIDENT=0` nunca sentiu.
        //
        // `clFinish` aqui é barato: acontece uma vez, na destruição.
        if (q != nullptr && g_api && g_api->clFinish) g_api->clFinish(q);
        // `tagged` holds the WEIGHTS. It is the map that gets populated in
        // device mode, and `wcache` only holds untagged fallback uploads.
        //
        // This used to release wcache and skip tagged, on the assumption that
        // "tagged holds the same cl_mem values as wcache; release each once".
        // That was true before weights started being keyed by tensor name, and
        // stopped being true the moment they were: tagged became the primary
        // store and wcache stayed empty. Measured: after `del eng` the device
        // still held 1648 MB from a 0.5B whose weights are 1.33 GB — the whole
        // model, leaked. In a benchmark that loads several models in sequence
        // it looks like CL_MEM_OBJECT_ALLOCATION_FAILURE (-4) on the third.
        //
        // Release both, and only once each: a cl_mem can legitimately appear in
        // both maps when a tagged upload hit the pointer cache first, so the
        // values are deduplicated before releasing.
        std::vector<cl_mem> to_release;
        to_release.reserve(tagged.size() + wcache.size());
        for (auto& kv : tagged) to_release.push_back(kv.second);
        for (auto& kv : wcache) {
            cl_mem m = kv.second.mem;
            bool dup = false;
            for (cl_mem x : to_release) if (x == m) { dup = true; break; }
            if (!dup) to_release.push_back(m);
        }
        for (cl_mem m : to_release) g_api->clReleaseMemObject(m);
        tagged.clear();
        wcache.clear();
        // ── OS BUFFERS INT8 TAMBEM SAO NOSSOS (CORRIGIDO 2026-12-10) ────
        //
        // `tagged_q8` e `tagged_esc` ficaram de fora deste destrutor quando
        // `matmul_device_int8` nasceu: cada modelo carregado em modo device
        // vazava o peso quantizado inteiro. No Qwen3-4B sao 4,03 GB que ficam
        // presos na placa depois do `del eng` — e o sintoma aparece LONGE, como
        // CL_MEM_OBJECT_ALLOCATION_FAILURE (-4) na terceira carga, que e' o
        // mesmo sintoma que o comentario acima descreve para `tagged`.
        //
        // Sao dois mapas e os valores nao se sobrepoem (um e' byte, o outro e'
        // float), entao nao ha deduplicacao a fazer entre eles.
        for (auto& kv : tagged_q8) g_api->clReleaseMemObject(kv.second.first);
        tagged_q8.clear();
        for (auto& kv : tagged_esc) g_api->clReleaseMemObject(kv.second);
        tagged_esc.clear();

        if (ba) g_api->clReleaseMemObject(ba);
        if (bc) g_api->clReleaseMemObject(bc);
        if (bb) g_api->clReleaseMemObject(bb);
        if (k_gemm) g_api->clReleaseKernel(k_gemm);
        if (k_gemm_bf16) g_api->clReleaseKernel(k_gemm_bf16);
        if (k_gemv) g_api->clReleaseKernel(k_gemv);
        if (k_gemv_bf16) g_api->clReleaseKernel(k_gemv_bf16);
        if (k_gemv_int8) g_api->clReleaseKernel(k_gemv_int8);
        if (k_gemv_int8_t) g_api->clReleaseKernel(k_gemv_int8_t);
        if (k_gemm_int8) g_api->clReleaseKernel(k_gemm_int8);
        if (k_attn) g_api->clReleaseKernel(k_attn);
        if (k_attn_split) g_api->clReleaseKernel(k_attn_split);
        if (q_buf) g_api->clReleaseMemObject(q_buf);
        if (k_buf) g_api->clReleaseMemObject(k_buf);
        if (v_buf) g_api->clReleaseMemObject(v_buf);
        if (o_buf) g_api->clReleaseMemObject(o_buf);
        // O staging do caminho RESIDENTE tambem e' nosso.
        if (r_q_buf) g_api->clReleaseMemObject(r_q_buf);
        if (r_o_buf) g_api->clReleaseMemObject(r_o_buf);
        for (cl_mem m : kv_k) if (m) g_api->clReleaseMemObject(m);
        for (cl_mem m : kv_v) if (m) g_api->clReleaseMemObject(m);
        if (prog) g_api->clReleaseProgram(prog);
        if (q) g_api->clReleaseCommandQueue(q);
        if (ctx) g_api->clReleaseContext(ctx);
        // O `clFinish` SUBIU para o começo deste destrutor, onde é a única
        // posição que serve: antes de qualquer `clReleaseMemObject`. A nota
        // anterior ficava aqui e dizia que `clReleaseCommandQueue` drenava —
        // ela era a causa de o defeito parecer corrigido e não estar.
    }
};

ForwardGpu::ForwardGpu(const std::string& opencl_lib) : impl_(new Impl) {
    // No try/catch: a missing device is a hard error, by design.
    load_opencl(opencl_lib);

    cl_uint nplat = 0;
    if (g_api->clGetPlatformIDs(0, nullptr, &nplat) != CL_SUCCESS || nplat == 0)
        throw std::runtime_error("ForwardGpu: no OpenCL platform (" + g_reason + ")");
    std::vector<cl_platform_id> plats(nplat);
    g_api->clGetPlatformIDs(nplat, plats.data(), nullptr);

    // ── ESCOLHER O DISPOSITIVO NÃO É PEGAR O PRIMEIRO (MEDIDO 2026-12-09) ──
    //
    // A escolha era:
    //
    //     for (p = 0; p < nplat && !dev; ++p)
    //         if (plataforma p tem device do tipo GPU) dev = o primeiro
    //
    // Ela para no primeiro `CL_DEVICE_TYPE_GPU` que aparecer, de qualquer
    // plataforma, SEM OLHAR O NOME. Isso é errado em qualquer máquina com mais
    // de uma implementação instalada, e é fatal no Kaggle: o T4 vem com a
    // NVIDIA, mas a imagem também registra implementações de SOFTWARE no ICD,
    // e uma delas (Mesa/llvmpipe, Clover) se declara `CL_DEVICE_TYPE_GPU` sem
    // ser placa nenhuma. Se ela for enumerada primeiro, o motor sobe com
    // `gpu_ != nullptr`, escreve `modo=device` no log, passa em toda asserção
    // de "estou na GPU" — e executa os kernels na CPU.
    //
    // O sintoma que isso produz é exatamente o pior possível: um relatório
    // dizendo GPU sobre um processo que não usou a placa. É a mesma classe do
    // §257 — um número que se apresentava como medido e não era.
    //
    // A correção tem três partes, e as três são necessárias:
    //   1. enumerar TODOS os devices de TODAS as plataformas e imprimir cada
    //      um (nome, tipo, memória), para o log dizer o que existia;
    //   2. RECUSAR device de software por padrão, pelo nome, e deixar a recusa
    //      explícita (`WINNEX_OPENCL_PERMITIR_SOFTWARE=1` para aceitar);
    //   3. deixar escolher por nome (`WINNEX_OPENCL_DEVICE=<substring>`),
    //      porque num host com duas placas "a primeira" nunca foi uma regra.
    std::vector<cl_device_id> cand;
    std::vector<std::string> cand_nome, cand_plat;
    for (cl_uint p = 0; p < nplat; ++p) {
        cl_uint ndev = 0;
        if (g_api->clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, 0, nullptr, &ndev)
                != CL_SUCCESS || ndev == 0)
            continue;
        std::vector<cl_device_id> ds(ndev);
        if (g_api->clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, ndev, ds.data(),
                                  nullptr) != CL_SUCCESS)
            continue;
        char pnome[256] = {0};
        size_t pn = 0;
        g_api->clGetPlatformInfo(plats[p], CL_PLATFORM_NAME, 0, nullptr, &pn);
        if (pn > 0 && pn < sizeof(pnome))
            g_api->clGetPlatformInfo(plats[p], CL_PLATFORM_NAME, pn, pnome, nullptr);
        for (cl_device_id d : ds) {
            char dn[256] = {0};
            size_t nn = 0;
            g_api->clGetDeviceInfo(d, CL_DEVICE_NAME, 0, nullptr, &nn);
            if (nn > 0 && nn < sizeof(dn))
                g_api->clGetDeviceInfo(d, CL_DEVICE_NAME, nn, dn, nullptr);
            cl_ulong mem = 0;
            size_t got = 0;
            g_api->clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(mem),
                                   &mem, &got);
            std::fprintf(stderr,
                "[sg-core] opencl candidato: plataforma=\"%s\" device=\"%s\" "
                "memoria=%.2fGB\n", pnome, dn, (double)mem / 1e9);
            cand.push_back(d);
            cand_nome.push_back(dn);
            cand_plat.push_back(pnome);
        }
    }
    if (cand.empty())
        throw std::runtime_error("ForwardGpu: no OpenCL GPU device (" + g_reason + ")");

    // Os nomes que denunciam implementação de software. São verificados em
    // minúsculas contra o nome do device. A lista inclui os que já se
    // declararam `CL_DEVICE_TYPE_GPU` em algum ambiente real:
    // llvmpipe e softpipe (Mesa), Clover (Mesa), pocl, e os runtimes de CPU
    // que a Intel distribui (`Intel(R) OpenCL ... CPU`).
    auto eh_software = [](std::string n) {
        for (auto& c : n) c = (char)std::tolower((unsigned char)c);
        for (const char* m : {"llvmpipe", "softpipe", "swrast", "clover",
                              "pocl", "opencl cpu", "opencl(tm) cpu"})
            if (n.find(m) != std::string::npos) return true;
        return false;
    };

    const char* quer = std::getenv("WINNEX_OPENCL_DEVICE");
    const bool permitir_sw =
        std::getenv("WINNEX_OPENCL_PERMITIR_SOFTWARE") != nullptr;

    int escolhido = -1;
    if (quer != nullptr && *quer != '\0') {
        const std::string q(quer);
        for (size_t i = 0; i < cand_nome.size(); ++i)
            if (cand_nome[i].find(q) != std::string::npos) { escolhido = (int)i; break; }
        if (escolhido < 0) {
            // Pedir um device que não existe e receber outro em silêncio é o
            // mesmo defeito de novo: o operador acha que escolheu.
            std::string disp;
            for (const auto& n : cand_nome) disp += " \"" + n + "\"";
            throw std::runtime_error(
                "ForwardGpu: WINNEX_OPENCL_DEVICE=\"" + q +
                "\" nao corresponde a nenhum device (" + disp + ")");
        }
    } else {
        for (size_t i = 0; i < cand.size(); ++i) {
            if (!permitir_sw && eh_software(cand_nome[i])) {
                std::fprintf(stderr,
                    "[sg-core] opencl RECUSADO: \"%s\" e' implementacao de "
                    "software (rodaria na CPU). Use "
                    "WINNEX_OPENCL_PERMITIR_SOFTWARE=1 para aceitar.\n",
                    cand_nome[i].c_str());
                continue;
            }
            escolhido = (int)i;
            break;
        }
    }
    if (escolhido < 0) {
        // Só havia software. Dizer isso é o ponto: o erro antigo era seguir
        // em frente e anunciar GPU.
        throw std::runtime_error(
            "ForwardGpu: so' ha device OpenCL de software e ele foi recusado "
            "(rode com WINNEX_OPENCL_PERMITIR_SOFTWARE=1 se for intencional)");
    }
    cl_device_id dev = cand[(size_t)escolhido];

    size_t nm = 0;
    g_api->clGetDeviceInfo(dev, CL_DEVICE_NAME, 0, nullptr, &nm);
    if (nm > 0 && nm < sizeof(impl_->dev_name))
        g_api->clGetDeviceInfo(dev, CL_DEVICE_NAME, nm, impl_->dev_name, nullptr);
    // A ESCOLHA VAI PARA O LOG, SEMPRE. Antes, o único lugar onde o nome do
    // device aparecia era `g_reason`, que só é impresso quando algo FALHA —
    // então o caminho de sucesso, o que importa, não dizia em que placa
    // estava rodando.
    std::fprintf(stderr,
        "[sg-core] opencl escolhido: \"%s\" em \"%s\" (de %zu candidato(s))\n",
        impl_->dev_name, cand_plat[(size_t)escolhido].c_str(), cand.size());

    cl_int err = CL_SUCCESS;
    impl_->ctx = g_api->clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    if (err != CL_SUCCESS || !impl_->ctx)
        throw std::runtime_error("ForwardGpu: clCreateContext failed (" + std::to_string(err) + ")");
    impl_->q = g_api->clCreateCommandQueue(impl_->ctx, dev,
                                           CL_QUEUE_PROFILING_ENABLE, &err);
    if (err != CL_SUCCESS || !impl_->q)
        throw std::runtime_error("ForwardGpu: clCreateCommandQueue failed (" + std::to_string(err) + ")");

    // O kernel paralelo de atenção pede kAttLocalBytes de __local. Se o
    // dispositivo não tiver esse espaço, incluí-lo no programa faz o
    // clBuildProgram FALHAR POR INTEIRO e o construtor lançar — nenhum kernel
    // carrega, e o módulo não abre. Um kernel de desempenho não pode derrubar
    // o módulo por não caber num dispositivo; ele deve simplesmente não ser
    // oferecido. Por isso o programa é montado com a diretiva ligada ou
    // desligada, conforme o dispositivo declare ter espaço.
    size_t dev_local = 0;
    {
        size_t got = 0;
        g_api->clGetDeviceInfo(dev, CL_DEVICE_LOCAL_MEM_SIZE,
                               sizeof(dev_local), &dev_local, &got);
    }
    const bool want_split = dev_local == 0 || dev_local >= kAttLocalBytes;
    std::string prog_src;
    {
        const char* marker = "//__ATT_SPLIT_MARKER__";
        std::string base(kGemmSrc);
        size_t pos = base.find(marker);
        if (pos == std::string::npos) {
            prog_src = base;  // sem marcação: inclui tudo (o caso anterior)
        } else if (want_split) {
            prog_src = base.substr(0, pos) + base.substr(pos + std::strlen(marker));
        } else {
            // remove o kernel: corta da marcação até o próximo kernel
            size_t end = base.find("__kernel", pos + std::strlen(marker));
            prog_src = base.substr(0, pos) + (end == std::string::npos ? "" : base.substr(end));
            g_reason = "attention_split omitido: __local exigido " +
                       std::to_string(kAttLocalBytes / 1024) + " KB > dispositivo " +
                       std::to_string(dev_local / 1024) + " KB";
        }
    }
    // O GEMV do decode vive num programa separado da fonte do GEMM porque não
    // passa pela remoção condicional do attention_split — são arquivos .cl
    // independentes concatenados aqui.
    prog_src += "\n";
    prog_src += kGemvSrc;

    const char* src = prog_src.c_str();
    impl_->prog = g_api->clCreateProgramWithSource(impl_->ctx, 1, &src, nullptr, &err);
    if (err != CL_SUCCESS || !impl_->prog)
        throw std::runtime_error("ForwardGpu: clCreateProgramWithSource failed");

    err = g_api->clBuildProgram(impl_->prog, 1, &dev, "-cl-fast-relaxed-math",
                                nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t ln = 0;
        g_api->clGetProgramBuildInfo(impl_->prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &ln);
        std::vector<char> log(ln + 1, 0);
        if (ln) g_api->clGetProgramBuildInfo(impl_->prog, dev, CL_PROGRAM_BUILD_LOG,
                                             ln, log.data(), nullptr);
        throw std::runtime_error(std::string("ForwardGpu: clBuildProgram failed:\n") + log.data());
    }
    impl_->k_attn = g_api->clCreateKernel(impl_->prog, "attention_causal", &err);
    // Optional: a driver that refuses this kernel leaves it null and the engine
    // keeps the per-call-upload path.
    impl_->k_attn_res = g_api->clCreateKernel(impl_->prog, "attention_device_kv", &err);
    if (err != CL_SUCCESS) impl_->k_attn_res = nullptr;
    // A variante paralela. Se o driver recusá-la (hd > ATT_HD_MAX, ou
    // work-group de 64 não suportado), cai no kernel serial: a correção é de
    // desempenho, e desempenho não justifica falhar.
    impl_->k_attn_split = g_api->clCreateKernel(impl_->prog, "attention_split", &err);
    if (err != CL_SUCCESS) impl_->k_attn_split = nullptr;
    // O host elenca o grid com kAttTg e o kernel declara reqd_work_group_size
    // com o literal 64 do source CL (que não pode ver kAttTg: é raw string).
    // Se os dois divergirem o kernel roda com um grid errado, sem erro. Esta
    // leitura do kernel compilado é o que transforma a divergência em falha.
    if (impl_->k_attn_split) {
        // CL_KERNEL_COMPILE_WORK_GROUP_SIZE, não CL_KERNEL_WORK_GROUP_SIZE:
        // o primeiro devolve o reqd_work_group_size do source (o que o kernel
        // EXIGE), o segundo devolve o máximo que o dispositivo aceita (1024
        // nesta placa). Comparar o máximo com 64 descartaria um kernel correto.
        size_t req[3] = {0, 0, 0};
        if (g_api->clGetKernelWorkGroupInfo &&
            g_api->clGetKernelWorkGroupInfo(impl_->k_attn_split, dev,
                    CL_KERNEL_COMPILE_WORK_GROUP_SIZE, sizeof(req), req, nullptr) == CL_SUCCESS) {
            if ((int)req[0] != kAttTg) {
                g_api->clReleaseKernel(impl_->k_attn_split);
                impl_->k_attn_split = nullptr;
                g_reason = "attention_split: reqd_work_group_size do kernel (" +
                           std::to_string((int)req[0]) + ") != kAttTg (" +
                           std::to_string(kAttTg) + "); usando o kernel serial";
            }
        }
    }
    impl_->dev = dev;
    {
        cl_ulong total = 0, freeb = 0;
        size_t got = 0;
        if (g_api->clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE,
                                   sizeof(total), &total, &got) == CL_SUCCESS)
            impl_->dev_total = (size_t)total;
        if (g_api->clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_FREE_MEMORY,
                                   sizeof(freeb), &freeb, &got) == CL_SUCCESS)
            impl_->dev_free = (size_t)freeb;
        // ── QUANDO O DRIVER NÃO RESPONDE, O NVML RESPONDE ──────────────
        //
        // A NVIDIA devolve 0 em `CL_DEVICE_GLOBAL_MEM_FREE_MEMORY`; ver a nota
        // longa em `should_use_bf16`. Zero aqui não é "nada livre", é "não
        // sei", e o código abaixo trata assim — mas "não sei" é uma resposta
        // pior do que a que o NVML dá, e é ela que decide se o modelo cabe.
        // Uma pergunta que muda uma decisão de 8 GB não pode ficar sem
        // resposta quando há uma disponível.
        if (impl_->dev_free == 0)
            impl_->dev_free = nvml_free_for_device(impl_->dev_name);
    }
    impl_->k_gemm = g_api->clCreateKernel(impl_->prog, "gemm_bias", &err);
    if (err == CL_SUCCESS)
        impl_->k_gemm_bf16 = g_api->clCreateKernel(impl_->prog, "gemm_bias_bf16", &err);
    if (err != CL_SUCCESS || !impl_->k_gemm || !impl_->k_gemm_bf16)
        throw std::runtime_error("ForwardGpu: clCreateKernel failed");
    // GEMV é opcional: se faltar, matmul_device cai no GEMM tiled. Amarrar o
    // motor inteiro a ele transformaria uma otimização de decode numa
    // dependência de boot.
    impl_->k_gemv = g_api->clCreateKernel(impl_->prog, "gemv_bias", &err);
    if (err != CL_SUCCESS) impl_->k_gemv = nullptr;
    impl_->k_gemv_bf16 = g_api->clCreateKernel(impl_->prog, "gemv_bias_bf16", &err);
    if (err != CL_SUCCESS) impl_->k_gemv_bf16 = nullptr;
    // Ausente nao e' erro: o despacho consulta o ponteiro e cai no bf16/f32.
    // Um motor que se recusa a subir porque um kernel OPCIONAL nao compilou
    // troca uma otimizacao ausente por um servico fora do ar.
    impl_->k_gemv_int8 = g_api->clCreateKernel(impl_->prog, "gemv_bias_int8", &err);
    if (err != CL_SUCCESS) impl_->k_gemv_int8 = nullptr;
    // A variante que le o payload transposto do `.wnxf`. Opcional pelo mesmo
    // motivo: sem ela o caminho cai na que exige transposicao no host.
    impl_->k_gemv_int8_t = g_api->clCreateKernel(impl_->prog, "gemv_bias_int8_t", &err);
    if (err != CL_SUCCESS) impl_->k_gemv_int8_t = nullptr;
    // O par do prefill. Opcional pelo mesmo motivo que os outros: um motor que
    // se recusa a subir porque um kernel de FORMATO nao compilou troca uma
    // otimizacao ausente por um servico fora do ar. Quando ele falta,
    // `matmul_device` recusa a tag e a camada cai no caminho float — que e' o
    // de antes, nao um novo.
    impl_->k_gemm_int8 = g_api->clCreateKernel(impl_->prog, "gemm_bias_int8", &err);
    if (err != CL_SUCCESS) impl_->k_gemm_int8 = nullptr;

    g_reason = std::string("ok: ") + impl_->dev_name;
}

ForwardGpu::~ForwardGpu() { delete impl_; }

bool ForwardGpu::ready() const { return impl_ != nullptr && impl_->k_gemm != nullptr; }

bool ForwardGpu::has_attention() const {
    return impl_ != nullptr && impl_->k_attn != nullptr;
}

void ForwardGpu::attention(const float* Q, const float* K, const float* V, float* O,
                           int seq, int ctx, int nh, int nkv, int hd, int cache_pos) {
    if (!impl_) throw std::runtime_error("ForwardGpu::attention: not initialised");
    if (!impl_->k_attn) throw std::runtime_error("ForwardGpu::attention: kernel not compiled");
    const size_t q_bytes = (size_t)seq * nh * hd * sizeof(float);
    const size_t kv_bytes = (size_t)ctx * nkv * hd * sizeof(float);
    const size_t o_bytes = q_bytes;
    cl_int err = CL_SUCCESS;

    auto grow = [&](cl_mem& buf, size_t& cap, size_t need, cl_mem_flags f) {
        if (cap >= need && buf) return;
        if (buf) { g_api->clReleaseMemObject(buf); }
        buf = g_api->clCreateBuffer(impl_->ctx, f, need, nullptr, &err);
        if (err != CL_SUCCESS)
            throw std::runtime_error("ForwardGpu::attention: buffer failed (" +
                                     std::to_string(err) + ") for " +
                                     std::to_string(need) + " bytes");
        cap = need;
    };
    grow(impl_->q_buf, impl_->q_cap, q_bytes, CL_MEM_READ_ONLY);
    grow(impl_->k_buf, impl_->k_cap, kv_bytes, CL_MEM_READ_ONLY);
    grow(impl_->v_buf, impl_->v_cap, kv_bytes, CL_MEM_READ_ONLY);
    grow(impl_->o_buf, impl_->o_cap, o_bytes, CL_MEM_WRITE_ONLY);

    // ── ESTE É O CAMINHO QUE A PRODUÇÃO USA, E ELE BLOQUEIA 3x POR CAMADA ─
    //
    // MEDIDO 2026-12-02: com `WINNEX_KV_RESIDENT=0` (o valor da unit), o
    // `attn_res` é falso e o decode cai AQUI. O comentário logo abaixo já
    // dizia "este é o caminho que o decode usa de fato" — e as três escritas
    // eram `CL_TRUE`, cada uma um round-trip de GPU inteiro.
    //
    // A fila é IN-ORDER (sem `CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE`), então
    // `CL_FALSE` é ordenado antes do kernel que lê os buffers: a leitura
    // bloqueante de `O` no fim já espera tudo. Não há perda de correção, e
    // somem dois bloqueios por camada (72 por token).
    //
    // O QUE ISTO **NÃO** RESOLVE, e é o gargalo de verdade: este caminho
    // reenvia o cache K/V INTEIRO a cada camada, porque não há buffer
    // persistente no device. Com ctx=3506 são ~28,7 MB por camada, ~1 GB por
    // token. O caminho residente existe justamente para isso e está DESLIGADO
    // porque aborta com `double free or corruption (out)` (reproduzido hoje;
    // o defeito é de 2026-11-30 e continua aberto — ver §181).
    const cl_bool blocking = CL_FALSE;
    g_api->clEnqueueWriteBuffer(impl_->q, impl_->q_buf, blocking, 0, q_bytes, Q, 0, nullptr, nullptr);
    g_api->clEnqueueWriteBuffer(impl_->q, impl_->k_buf, blocking, 0, kv_bytes, K, 0, nullptr, nullptr);
    g_api->clEnqueueWriteBuffer(impl_->q, impl_->v_buf, blocking, 0, kv_bytes, V, 0, nullptr, nullptr);

    cl_mem qb = impl_->q_buf, kb = impl_->k_buf, vb = impl_->v_buf, ob = impl_->o_buf;
    // Mesmo A/B do caminho residente. Este é o caminho que o decode usa de
    // fato (`attn_res` exige WINNEX_KV_RESIDENT=1), então sem trocar aqui o
    // ganho do kernel novo não apareceria no token.
    const bool use_split = impl_->k_attn_split != nullptr && hd <= kAttHdMax &&
                           !std::getenv("WINNEX_ATTN_SERIAL");
    cl_kernel k = use_split ? impl_->k_attn_split : impl_->k_attn;
    // Ordem dos argumentos confere com a assinatura do kernel. Verificar cada
    // retorno: um argumento trocado faz o enqueue falhar com -52 sem dizer
    // qual, e um argumento ERRADO MAS VÁLIDO (ex.: ctx no lugar de seq) roda
    // e produz resultado silenciosamente errado.
    struct Arg { cl_uint i; size_t sz; const void* p; };
    const Arg args[10] = {
        {0, sizeof(cl_mem), &qb}, {1, sizeof(cl_mem), &kb},
        {2, sizeof(cl_mem), &vb}, {3, sizeof(cl_mem), &ob},
        {4, sizeof(int), &seq},   {5, sizeof(int), &ctx},
        {6, sizeof(int), &nh},    {7, sizeof(int), &nkv},
        {8, sizeof(int), &hd},    {9, sizeof(int), &cache_pos},
    };
    for (const Arg& a : args) {
        cl_int e2 = g_api->clSetKernelArg(k, a.i, a.sz, a.p);
        if (e2 != CL_SUCCESS)
            throw std::runtime_error("ForwardGpu::attention: clSetKernelArg(" +
                                     std::to_string(a.i) + ") failed (" +
                                     std::to_string(e2) + ")");
    }

    // Eixo 0 do grid difere entre os dois kernels (ver attention_resident).
    size_t gsz[2];
    size_t lsz[2];
    if (use_split) {
        gsz[0] = (size_t)kAttTg;
        gsz[1] = (size_t)seq * nh;
        lsz[0] = (size_t)kAttTg;
        lsz[1] = 1;
    } else {
        gsz[0] = (size_t)seq;
        gsz[1] = (size_t)nh;
    }
    cl_event ev = nullptr;
    const bool prof = g_api->clGetEventProfilingInfo && g_prof.on;
    err = g_api->clEnqueueNDRangeKernel(impl_->q, k, 2, nullptr, gsz,
                                        use_split ? lsz : nullptr,
                                        0, nullptr, prof ? &ev : nullptr);
    if (err != CL_SUCCESS)
        throw std::runtime_error("ForwardGpu::attention: enqueue failed (" +
                                 std::to_string(err) + ")");
    // A leitura bloqueante já devolveu; o `clFinish` seguinte não espera nada
    // e custa uma chamada de driver por camada. Ver a mesma nota no caminho
    // residente (`attention_resident`) e em `matmul`.
    g_api->clEnqueueReadBuffer(impl_->q, ob, CL_TRUE, 0, o_bytes, O, 0, nullptr, nullptr);
    if (prof) {
        cl_ulong t0 = 0, t1 = 0;
        g_api->clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr);
        g_api->clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END,   sizeof(t1), &t1, nullptr);
        g_prof.attn_ns += (double)(t1 - t0);
        g_prof.attn_calls += 1;
        if (g_api->clReleaseEvent) g_api->clReleaseEvent(ev);
    }
}
// ── Persistent KV cache ────────────────────────────────────────────────────
//
// prepare_kv() allocates one buffer pair per layer, sized for `ctx_max`
// positions, and resets both to "empty". It is called on every prefill and on
// reset, so the buffers are reused for the life of the engine.
//
// Returns false when the allocation fails (out of device memory). The caller
// then keeps using attention(), which uploads the cache per call — slower, but
// correct. Never a partial state: either every layer has buffers or none does.
bool ForwardGpu::prepare_kv(int ctx_max, int nkv, int hd, int n_layers) {
    if (!impl_) return false;
    const size_t per_layer = (size_t)ctx_max * nkv * hd;
    if (per_layer == 0 || n_layers <= 0) return false;

    // Already big enough and shaped the same: just rewind.
    if (impl_->kv_layers == n_layers && impl_->kv_layer_cap >= (size_t)ctx_max)
        return true;

    release_kv();
    cl_int err = CL_SUCCESS;
    impl_->kv_k.assign((size_t)n_layers, nullptr);
    impl_->kv_v.assign((size_t)n_layers, nullptr);
    for (int l = 0; l < n_layers; ++l) {
        impl_->kv_k[(size_t)l] = g_api->clCreateBuffer(
            impl_->ctx, CL_MEM_READ_ONLY, per_layer * sizeof(float), nullptr, &err);
        if (err != CL_SUCCESS) { release_kv(); return false; }
        impl_->conta((long long)(per_layer * sizeof(float)));
        impl_->kv_v[(size_t)l] = g_api->clCreateBuffer(
            impl_->ctx, CL_MEM_READ_ONLY, per_layer * sizeof(float), nullptr, &err);
        if (err != CL_SUCCESS) { release_kv(); return false; }
        impl_->conta((long long)(per_layer * sizeof(float)));
    }
    impl_->kv_layer_cap = (size_t)ctx_max;
    impl_->kv_layers = n_layers;
    impl_->dev_kv_row_bytes = (size_t)nkv * (size_t)hd * sizeof(float);
    return true;
}

void ForwardGpu::release_kv() {
    if (!impl_) return;
    // ── ESPERAR A FILA ANTES DE LIBERAR (2026-12-02) ─────────────────────
    // MEDIDO: com `WINNEX_KV_RESIDENT=1` o turno aborta com
    // `double free or corruption (out)` — o mesmo defeito de 2026-11-30, que
    // `serve.cpp:461` e 961 registram como "intacto".
    //
    // A causa está aqui, e o próprio código já a nomeia em
    // `forward.cpp:3013`: "rebaixar libera `cl_mem` com comandos ainda na
    // fila do OpenCL". O caminho residente enfileira as escritas de K/V como
    // `CL_FALSE` — não-bloqueantes, em voo — e `prepare_kv` chama
    // `release_kv()` quando a capacidade precisa crescer. Liberar um
    // `cl_mem` com transferências pendentes deixa o driver escrevendo num
    // objeto que o host já devolveu; o sintoma aparece como corrupção do
    // heap do host, não como erro do OpenCL (um comando sobre objeto morto
    // devolveria -38 `CL_INVALID_MEM_OBJECT`, não mataria o processo).
    //
    // `clFinish` antes de soltar é a barreira que faltava: transforma "pode
    // haver comando em voo" em "não há". Custa uma sincronização por
    // crescimento de KV — que acontece algumas vezes por turno, não por
    // camada.
    //
    // SEM `clFinish` quando a fila é nula: `release_kv` também é chamado no
    // destrutor, possivelmente depois de a fila ser destruída.
    if (impl_->q != nullptr && g_api && g_api->clFinish) g_api->clFinish(impl_->q);
    // DESCONTA ANTES DE LIBERAR. Sem isto o contador só sobe, e o painel
    // mostraria VRAM que já não existe — um número que só cresce é pior que
    // nenhum, porque parece um vazamento.
    const size_t por_camada = impl_->kv_layer_cap * (size_t)impl_->dev_kv_row_bytes;
    impl_->conta(-(long long)(2 * impl_->kv_k.size() * por_camada));
    for (cl_mem m : impl_->kv_k) if (m) g_api->clReleaseMemObject(m);
    for (cl_mem m : impl_->kv_v) if (m) g_api->clReleaseMemObject(m);
    impl_->kv_k.clear();
    impl_->kv_v.clear();
    impl_->kv_layers = 0;
    impl_->kv_layer_cap = 0;

    // ── O STAGING RESIDENTE MORRE COM O KV, E ELE NÃO SABIA ──────────────
    //
    // MEDIDO 2026-12-05: `WINNEX_KV_RESIDENT=1` aborta com
    // `double free or corruption (out)` no PRIMEIRO request, com qualquer
    // contexto e qualquer prompt — inclusive "oi" com 512 posições. Não é
    // falta de VRAM (a placa tinha 8,5 GB livres e o KV pede 0,87 GB).
    //
    // A causa é a invariante que o comentário do `grow` em
    // `attention_resident` já declara: "ponteiro nulo implica capacidade
    // zero". `release_kv()` libera os `cl_mem` do KV — e `r_q_buf`/`r_o_buf`,
    // que são do MESMO caminho, sobrevivem apontando para objetos que o
    // contexto ainda tem, mas cuja capacidade (`r_q_cap`/`r_o_cap`) descreve
    // um tamanho que já não é o reservado. O `grow` então vê
    // `cap >= need && buf` e NÃO realoca: entrega ao kernel um `cl_mem`
    // válido de tamanho insuficiente, e o driver escreve além dele.
    //
    // O sintoma é do glibc, não do OpenCL: o driver da NVIDIA mantém
    // estruturas no heap do PROCESSO e as corrompe ao lidar com o comando,
    // então o que aparece é `double free` no alocador — a mesma troca de
    // sintoma que fez este defeito sobreviver a três rodadas de diagnóstico.
    //
    // A correção é a invariante, aplicada onde ela quebra: `release_kv` solta
    // TAMBÉM o staging do residente e zera as capacidades junto. Uma
    // liberação que conhece metade dos buffers do caminho é a forma mais
    // cara de "meio consertado".
    if (impl_->r_q_buf) { g_api->clReleaseMemObject(impl_->r_q_buf); impl_->r_q_buf = nullptr; }
    if (impl_->r_o_buf) { g_api->clReleaseMemObject(impl_->r_o_buf); impl_->r_o_buf = nullptr; }
    impl_->r_q_cap = 0;
    impl_->r_o_cap = 0;
}

bool ForwardGpu::has_kv(int layer) const {
    return impl_ && layer >= 0 && layer < impl_->kv_layers &&
           (size_t)layer < impl_->kv_k.size() && impl_->kv_k[(size_t)layer] != nullptr;
}

int ForwardGpu::kv_capacity() const {
    return impl_ ? (int)impl_->kv_layer_cap : 0;
}

void ForwardGpu::reservar_para_lm_head(size_t bytes) {
    if (!impl_) return;
    // Só cresce. Uma reserva menor depois de o KV já ter sido dimensionado
    // não devolve nada: o cache não é encolhido (§ doc de `prepare_kv`), então
    // aceitar o valor menor faria a conta prometer espaço que não existe.
    if (bytes > impl_->reserva_lm_head) impl_->reserva_lm_head = bytes;
    // O número PRECISA aparecer: a decisão que ele toma (quantas posições o
    // KV leva) é silenciosa e o sintoma dela — `lm_head` na CPU — aparece
    // centenas de milissegundos por token depois, longe da causa.
    //
    // E o "quanto cabe" ao lado: uma reserva de 0,78 GB que não muda a conta
    // do KV não impede a falha, e sem ver os dois números juntos isso parecia
    // um conserto que não funcionou.
    std::fprintf(stderr,
                 "[gpu] reserva lm_head=%.2f GB | em_uso=%.2f GB | "
                 "pesos=%.2f GB | total=%.2f GB\n",
                 (double)impl_->reserva_lm_head / 1e9,
                 (double)device_bytes_in_use() / 1e9,
                 (double)device_weight_bytes() / 1e9,
                 (double)impl_->device_total_bytes / 1e9);
}

size_t ForwardGpu::reserva_lm_head_bytes() const {
    return impl_ ? impl_->reserva_lm_head : 0;
}

// Attention against the device-resident cache.
//
// `cache_pos` is the absolute position of the first row of K/V being supplied.
// `seq` rows are written starting there — one row for a decode step, the whole
// prompt for a prefill — and the kernel then attends over 0..cache_pos+seq.
//
// Writes are non-blocking: the queue is in-order, so the kernel that consumes
// them is guaranteed to see them. The only blocking call is the clFinish/read
// that hands O back to the host.
bool ForwardGpu::attention_resident(int layer, const float* Q,
                                    const float* K, const float* V, float* O,
                                    int seq, int nh, int nkv, int hd, int cache_pos) {
    if (!impl_) throw std::runtime_error("ForwardGpu::attention_resident: not initialised");
    if (!has_kv(layer))
        throw std::runtime_error("ForwardGpu::attention_resident: no KV buffer for layer " +
                                 std::to_string(layer));
    if (!impl_->k_attn_res) throw std::runtime_error(
        "ForwardGpu::attention_resident: kernel attention_device_kv not compiled");

    const int ctx = cache_pos + seq;
    if ((size_t)ctx > impl_->kv_layer_cap)
        throw std::out_of_range("ForwardGpu::attention_resident: context " +
                                std::to_string(ctx) + " exceeds reserved " +
                                std::to_string(impl_->kv_layer_cap));

    cl_int err = CL_SUCCESS;
    const size_t q_bytes = (size_t)seq * nh * hd * sizeof(float);
    const size_t row_bytes = (size_t)nkv * hd * sizeof(float);
    const size_t append_bytes = (size_t)seq * row_bytes;
    const size_t off = (size_t)cache_pos * row_bytes;

    // ── ESTE CAMINHO TEM O SEU PROPRIO STAGING ───────────────────────────
    //
    // `impl_->q_buf`/`impl_->o_buf` sao o staging do caminho por chamada
    // (`attention()`), e os DOIS caminhos os compartilhavam. MEDIDO
    // 2026-11-20: com o residente ligado, o primeiro request aborta com
    // `double free or corruption (out)`.
    //
    // O mecanismo provavel, e o motivo de separar: `grow()` LIBERA o cl_mem
    // quando precisa de mais espaco, enquanto o comando que usa o buffer
    // antigo ainda esta na fila. Com um buffer por caminho, um grow de um
    // nunca toca no objeto que o outro tem enfileirado — e o defeito deixa de
    // depender da ordem em que os dois caminhos se alternam.
    // ── A CAPACIDADE E O PONTEIRO TÊM DE ANDAR JUNTOS ──────────────────
    //
    // MEDIDO 2026-11-30, e foi um defeito que EU introduzi nesta sessão ao
    // separar o staging do caminho residente. `release_kv()` liberta os
    // `cl_mem` do KV, mas NÃO conhece `r_q_buf`/`r_o_buf` — e nada zera
    // `r_q_cap`/`r_o_cap` junto com eles.
    //
    // O `grow` original confiava na dupla: "se `cap >= need` e o ponteiro
    // existe, reusa". Se o ponteiro for liberado por outro caminho e a
    // capacidade ficar, o `grow` devolve um `cl_mem` morto ao kernel e o
    // driver, ao processar o comando enfileirado sobre ele, destrói o heap —
    // o `double free or corruption (out)` que aborta o processo com status=6.
    //
    // A guarda é uma invariante só: **ponteiro nulo implica capacidade zero**.
    // Se ela quebrar, o `grow` conserta em vez de confiar. Não é defesa
    // contra um caso hipotético — o comentário do `release_kv` já avisa que a
    // reserva é monotônica "por construção", e construção que depende de dois
    // lugares lembrar do mesmo fato é a que falha.
    auto grow = [&](cl_mem& buf, size_t& cap, size_t need, cl_mem_flags f) {
        if (cap >= need && buf) return;
        // ── ESPERAR A FILA ANTES DE SOLTAR (2026-12-02) ─────────────────
        //
        // Mesma classe do `release_kv`: `clReleaseMemObject` num buffer que
        // ainda é alvo de comando enfileirado é comportamento indefinido. O
        // driver mantém estruturas internas no heap DO PROCESSO, e o sintoma
        // aparece como `double free or corruption (out)` do glibc — não como
        // erro do OpenCL.
        //
        // O `r_o_buf` é alvo do kernel de atenção; o `r_q_buf` é origem de
        // uma escrita que agora é `CL_FALSE`. Nenhum dos dois pode ser
        // liberado com a fila suja.
        if (buf) {
            if (impl_->q != nullptr && g_api && g_api->clFinish)
                g_api->clFinish(impl_->q);
            g_api->clReleaseMemObject(buf);
        }
        buf = g_api->clCreateBuffer(impl_->ctx, f, need, nullptr, &err);
        if (err != CL_SUCCESS) throw std::runtime_error("ForwardGpu::attention_resident: buffer");
        cap = need;
    };
    grow(impl_->r_q_buf, impl_->r_q_cap, q_bytes, CL_MEM_READ_ONLY);
    grow(impl_->r_o_buf, impl_->r_o_cap, q_bytes, CL_MEM_WRITE_ONLY);

    // ── A ESCRITA DE Q NÃO PRECISA BLOQUEAR (2026-12-02) ────────────────
    //
    // Era `CL_TRUE`. A fila deste motor é IN-ORDER (criada sem
    // `CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE`, ver `clCreateCommandQueue` em
    // 1579), então um `CL_FALSE` aqui é ordenado antes do kernel que o usa —
    // o contrato que o próprio comentário abaixo já usa para K e V ("in-order
    // queue orders them before the kernel below").
    //
    // Com `CL_TRUE`, cada camada pagava um round-trip de GPU inteiro para
    // escrever 16 KB de Q; 36 camadas por token são 36 paradas que não
    // existem. O `CL_TRUE` sobreviveu porque parecia necessário — a fila é
    // in-order, e é justamente isso que o torna dispensável.
    //
    // O `attention()` não-residente não é tocado: este é o caminho que a
    // produção usa (WINNEX_KV_RESIDENT), e é o medido.
    g_api->clEnqueueWriteBuffer(impl_->q, impl_->r_q_buf, CL_FALSE, 0, q_bytes, Q,
                                0, nullptr, nullptr);
    // ONLY the new rows cross the bus. Non-blocking: in-order queue orders them
    // before the kernel below.
    g_api->clEnqueueWriteBuffer(impl_->q, impl_->kv_k[(size_t)layer], CL_FALSE,
                                off, append_bytes, K, 0, nullptr, nullptr);
    g_api->clEnqueueWriteBuffer(impl_->q, impl_->kv_v[(size_t)layer], CL_FALSE,
                                off, append_bytes, V, 0, nullptr, nullptr);

    cl_mem qb = impl_->r_q_buf, kb = impl_->kv_k[(size_t)layer];
    cl_mem vb = impl_->kv_v[(size_t)layer], ob = impl_->r_o_buf;
    // ── O KERNEL PARALELO SERVE A ESTE CAMINHO (MEDIDO 2026-12-05) ───────
    //
    // O que NAO servia era o BINDING, nao o kernel. A tentativa anterior
    // passava `K = k_cache.data() + newrow` (so as linhas novas) ao
    // `attention_split`, que indexa `u` de 0 a `cache_pos + t` — leitura fora
    // do limite no device. O conserto certo e' passar o BUFFER DO DEVICE
    // INTEIRO, que e' exatamente o que o cabecalho do kernel declara
    // ("K, V are ALREADY on the device").
    //
    // A troca importa porque o `k_attn_res` (`attention_device_kv`) faz TRES
    // passagens sobre o cache por token por cabeca: uma para o maximo (733),
    // outra para a soma (741) e outra para acumular (751) — tres `q.k` por
    // chave. O `attention_split` usa softmax online (um unico `q.k` por chave)
    // e ainda paraleliza o eixo de chaves em ATT_TG work-items.
    //
    // MEDIDO no mesmo prompt, 120 tokens, ctx ~150, RTX 5060 Ti:
    //   nao-residente (split)   attn=1,078 ms/camada   24,0 tok/s
    //   residente (k_attn_res)  attn=2,882 ms/camada    8,6 tok/s
    // O residente era 2,8x MAIS LENTO que o caminho que ele deveria acelerar.
    const bool use_split = impl_->k_attn_split != nullptr && hd <= kAttHdMax &&
                           !std::getenv("WINNEX_ATTN_SERIAL");
    cl_kernel k = use_split ? impl_->k_attn_split : impl_->k_attn_res;
    struct Arg { cl_uint i; size_t sz; const void* p; };
    const Arg args[10] = {
        {0, sizeof(cl_mem), &qb}, {1, sizeof(cl_mem), &kb},
        {2, sizeof(cl_mem), &vb}, {3, sizeof(cl_mem), &ob},
        {4, sizeof(int), &seq},   {5, sizeof(int), &ctx},
        {6, sizeof(int), &nh},    {7, sizeof(int), &nkv},
        {8, sizeof(int), &hd},    {9, sizeof(int), &cache_pos},
    };
    for (const Arg& a : args) {
        cl_int e2 = g_api->clSetKernelArg(k, a.i, a.sz, a.p);
        if (e2 != CL_SUCCESS)
            throw std::runtime_error("ForwardGpu::attention_resident: clSetKernelArg(" +
                                     std::to_string(a.i) + ") failed (" +
                                     std::to_string(e2) + ")");
    }

    // ── O GRID ACOMPANHA O KERNEL ESCOLHIDO ─────────────────────────────
    //
    // Os dois eixos sao DIFERENTES e nao ha erro se trocar:
    //   attention_split  eixo0 = work-item do tile (ATT_TG, com local size),
    //                    eixo1 = token x cabeca
    //   attention_device_kv  eixo0 = token, eixo1 = cabeca
    // Um grid do split sobre o kernel serial nao da erro do OpenCL: roda e
    // produz resultado errado. Por isso o grid e' escolhido pela MESMA
    // condicao que escolhe o kernel.
    size_t gsz[2];
    size_t lsz[2];
    if (use_split) {
        gsz[0] = (size_t)kAttTg;
        gsz[1] = (size_t)seq * (size_t)nh;
        lsz[0] = (size_t)kAttTg;
        lsz[1] = 1;
    } else {
        gsz[0] = (size_t)seq;
        gsz[1] = (size_t)nh;
    }
    cl_event ev = nullptr;
    const bool prof = g_api->clGetEventProfilingInfo && g_prof.on;
    err = g_api->clEnqueueNDRangeKernel(impl_->q, k, 2, nullptr, gsz,
                                        use_split ? lsz : nullptr,
                                        0, nullptr, prof ? &ev : nullptr);
    if (err != CL_SUCCESS) {
        // -4 (CL_MEM_OBJECT_ALLOCATION_FAILURE) NAO PODE MATAR O PROCESSO.
        //
        // MEDIDO 2026-11-19: com o modelo residente e o contexto a 4096, o
        // enqueue devolvia -4 (o driver precisa de espaco temporario alem dos
        // buffers ja' alocados). O `throw` atravessava `serve.cpp`, que nao
        // tinha try/catch em volta da geracao, e o `sg-core` MORRIA -- o
        // `/demo/ask` gastava o timeout inteiro e o cliente recebia vazio.
        //
        // O proprio codigo tem alternativa: `attention()` sobe o cache por
        // chamada, e' mais lento e correto. Devolver `false` para o chamador
        // cair nesse caminho e' o contrato que `prepare_kv` ja' documenta.
        // Lancar e' o que transforma uma degradacao de desempenho em queda
        // do servico.
        return false;
    }
    // ── O `clFinish` DEPOIS DE UMA LEITURA `CL_TRUE` É REDUNDANTE ───────
    //
    // A leitura bloqueante já devolveu quando `O` está na memória do host —
    // é o que o `CL_TRUE` significa. O `clFinish` seguinte não espera nada e
    // custa uma chamada de driver por camada (36 por token).
    //
    // A mesma observação já estava escrita em `forward_gpu.cpp:2293` para o
    // caminho `matmul` ("The read above is already CL_TRUE, so C is in host
    // memory when this line"), e ali o `clFinish` foi removido. Aqui ficou.
    //
    // Não há perda de ordem: a fila é in-order e a única coisa depois desta
    // linha é a leitura do bloco `if (prof)`, que é host-side.
    g_api->clEnqueueReadBuffer(impl_->q, ob, CL_TRUE, 0, q_bytes, O, 0, nullptr, nullptr);
    if (prof) {
        cl_ulong t0 = 0, t1 = 0;
        g_api->clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr);
        g_api->clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END,   sizeof(t1), &t1, nullptr);
        g_prof.attn_ns += (double)(t1 - t0);
        g_prof.attn_calls += 1;
        if (g_api->clReleaseEvent) g_api->clReleaseEvent(ev);
    }
    // ── O `return` QUE FALTAVA (MEDIDO 2026-12-05) ───────────────────────
    //
    // Esta funcao devolve `bool`, e o corpo terminava sem `return` —
    // comportamento indefinido. Na pratica o chamador recebia o resto de
    // `clEnqueueReadBuffer`, que devolve 0 (CL_SUCCESS) no caminho feliz:
    // ou seja, `ok == false` SEMPRE, e `forward.cpp:1528` lia isso como
    // "enqueue recusado" e lancava `std::runtime_error` em toda camada.
    //
    // O sintoma nao parecia isso: com `WINNEX_KV_RESIDENT=1` o request morria
    // com `double free or corruption (out)` e a pilha apontava para o trecho
    // `.cold` DESTA funcao, porque e' ali que mora o caminho da excecao. Um
    // `return` ausente se disfarcava de corrupcao de memoria do driver.
    return true;
}

std::string ForwardGpu::device_name() const { return impl_ ? impl_->dev_name : ""; }

std::string ForwardGpu::reason() { return g_reason; }

void ForwardGpu::declare_weight_bytes(size_t total_f32_bytes) {
    impl_->declare_total_weight_bytes(total_f32_bytes);
}

bool ForwardGpu::has_weight(const char* tag) const {
    return impl_ && tag != nullptr && impl_->tagged.count(tag) > 0;
}

// Device-side timing control. Off unless asked: the event objects and the
// profiling flags are not free, and a benchmark is not a production run.
void ForwardGpu::profiling_enable(bool on) { g_prof = GpuProf(); g_prof.on = on; }

double ForwardGpu::profiling_kernel_ms() const { return g_prof.kernel_ns / 1e6; }
double ForwardGpu::profiling_wall_ms()   const { return g_prof.wall_ns / 1e6; }
double ForwardGpu::profiling_attn_ms()   const { return g_prof.attn_ns / 1e6; }
int    ForwardGpu::profiling_attn_calls() const { return g_prof.attn_calls; }
int    ForwardGpu::profiling_kernels()   const { return g_prof.kernels; }
double ForwardGpu::profiling_elems()     const { return g_prof.out_elems; }

std::vector<std::pair<std::string, std::pair<int, double>>>
ForwardGpu::profiling_by_tag() const {
    std::vector<std::pair<std::string, std::pair<int, double>>> v;
    for (const auto& kv : g_prof.by_tag) v.push_back(kv);
    return v;
}

void ForwardGpu::matmul_device(const char* tag, const float* A, int seq,
                               int out_dim, int in_dim, const float* bias, float* C) {
    const auto wall_a = std::chrono::steady_clock::now();
    // Same body as matmul(), but the weight buffer is looked up by name and is
    // REQUIRED to exist. No host pointer is dereferenced: in device mode the
    // host has already dropped every projection matrix.
    const size_t a_bytes = (size_t)seq * in_dim * sizeof(float);
    const size_t c_bytes = (size_t)seq * out_dim * sizeof(float);
    cl_int err = CL_SUCCESS;
    // ── UPLOAD SOB DEMANDA: O QUE O MODO `stream` PRECISA ────────────────
    //
    // Antes esta chamada exigia a tag JÁ residente (`require_existing=true`) e
    // lançava "weight not resident" se não estivesse. Isso só funcionava no
    // modo `device`, onde `warm_device_weights()` sobe o modelo inteiro antes
    // do primeiro forward. No modo `stream` não há warmup — o ponto do modo é
    // justamente NÃO subir tudo — então a primeira camada morria:
    //
    //   terminate called after throwing 'std::runtime_error'
    //     what():  ForwardGpu: weight not resident: L0.q_proj
    //
    // Agora a camada sobe na primeira vez que a projeção é pedida, e
    // `release_layer()` a despeja quando a próxima começa. A placa passa a
    // manter UMA camada (403,7 MB em f32, 201,9 MB em bf16) em vez do modelo
    // (13,54 GB) — que é exatamente o contrato de `stream` no README do nano.
    // A tag precisa existir: quem sobe o peso é `warm_stream_layer()` (chamado
    // por `run_layer` antes da camada), que tem o host à mão. Esta função não
    // recebe ponteiro de host nenhum.
    //
    // ── A TAG INT8 RESPONDE AQUI (2026-12-10) ────────────────────────────
    //
    // `warm_stream_layer_int8` sobe as sete projecoes pelo `matmul_device_int8`,
    // que guarda o byte em `tagged_q8` — um mapa separado, porque o formato e'
    // outro e misturar os dois faria `release_layer` devolver o buffer errado.
    //
    // O `run_layer` nao sabe disso: ele pede `L0.q_proj` e espera encontrar. A
    // primeira versao desta ligacao deixou essa ponte faltando, e o motor
    // morreu com "weight not resident: L0.q_proj" no primeiro prefill — o
    // warmup tinha subido o byte, mas ninguem procurava ali.
    //
    // O DESPACHO E' PARA O MESMO KERNEL, por dentro: `matmul_device_int8`
    // recebe o ponteiro do byte, mas aqui o byte ja' e' residente e o host nao
    // tem mais a matriz. Por isso o caminho aqui e' um GEMV int8 que le a tag
    // — e nao uma segunda chamada ao publico, que re-subiria 4 bytes por peso.
    if (tag != nullptr && seq == 1) {
        auto q8it = impl_->tagged_q8.find(tag);
        if (q8it != impl_->tagged_q8.end()) {
            auto escit = impl_->tagged_esc.find(tag);
            if (escit == impl_->tagged_esc.end())
                throw std::runtime_error(std::string(
                    "ForwardGpu: escala int8 ausente para a tag ") + tag);
            lanca_gemv_int8_tag(q8it->second.first, escit->second, A, out_dim, in_dim,
                                bias, C, a_bytes, c_bytes);
            return;
        }
    }
    // ── O PREFILL TAMBEM PROCURA O BYTE (2026-12-11) ─────────────────────
    //
    // O bloco acima so' vale para `seq == 1`. Para `seq > 1` a tag caia em
    // `weight_buffer(..., require_existing=true)`, que procura em `tagged` —
    // e o byte mora em `tagged_q8`. Resultado, medido: com o `.wnxf` em modo
    // `device`, TODA requisicao morria com
    //
    //   ForwardGpu: weight not resident: L0.q_proj
    //
    // porque o prefill vem antes de qualquer token. O caminho f32 nao tinha o
    // buraco porque `warm_device_weights` sobe para `tagged` em todos os modos;
    // o byte subia so' para o decode, e "so' no decode" e' "nunca".
    if (tag != nullptr && seq > 1) {
        auto q8it = impl_->tagged_q8.find(tag);
        if (q8it != impl_->tagged_q8.end()) {
            auto escit = impl_->tagged_esc.find(tag);
            if (escit == impl_->tagged_esc.end())
                throw std::runtime_error(std::string(
                    "ForwardGpu: escala int8 ausente para a tag ") + tag);
            lanca_gemm_int8_tag(q8it->second.first, escit->second, A, seq, out_dim,
                                in_dim, bias, C, a_bytes, c_bytes);
            return;
        }
    }
    cl_mem bw = impl_->weight_buffer(nullptr, (size_t)out_dim * in_dim, tag, true);
    const bool is_bf16 = impl_->last_bf16 != 0;
    cl_kernel kern = is_bf16 ? impl_->k_gemm_bf16 : impl_->k_gemm;

    if (impl_->a_cap < a_bytes) {
        if (impl_->ba) g_api->clReleaseMemObject(impl_->ba);
        impl_->ba = g_api->clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY, a_bytes, nullptr, &err);
        if (err != CL_SUCCESS) throw std::runtime_error("ForwardGpu: buffer A failed");
        impl_->a_cap = a_bytes;
    }
    if (impl_->c_cap < c_bytes) {
        if (impl_->bc) g_api->clReleaseMemObject(impl_->bc);
        impl_->bc = g_api->clCreateBuffer(impl_->ctx, CL_MEM_WRITE_ONLY, c_bytes, nullptr, &err);
        if (err != CL_SUCCESS) throw std::runtime_error("ForwardGpu: buffer C failed");
        impl_->c_cap = c_bytes;
    }
    if (bias) {
        if (impl_->bias_cap < (size_t)out_dim * sizeof(float) || impl_->bb == nullptr) {
            if (impl_->bb) g_api->clReleaseMemObject(impl_->bb);
            impl_->bb = g_api->clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY,
                                              (size_t)out_dim * sizeof(float), nullptr, &err);
            if (err != CL_SUCCESS) throw std::runtime_error("ForwardGpu: buffer bias failed");
            impl_->bias_cap = (size_t)out_dim * sizeof(float);
        }
        g_api->clEnqueueWriteBuffer(impl_->q, impl_->bb, CL_TRUE, 0,
                                    (size_t)out_dim * sizeof(float), bias, 0, nullptr, nullptr);
    } else if (impl_->bb == nullptr) {
        float zero = 0.0f;
        impl_->bb = g_api->clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                          sizeof(float), &zero, &err);
        if (err != CL_SUCCESS) throw std::runtime_error("ForwardGpu: buffer bias failed");
        impl_->bias_cap = sizeof(float);
    }

    // ── A ESCRITA DE `A` FICA BLOQUEANTE: O A/B NÃO SUSTENTOU A TROCA ────
    //
    // MEDIDO 2026-11-24, e a hipótese caiu. O raciocínio era que das três
    // esperas por chamada de `matmul_device` (bias, `A`, `C`), a de `A` não
    // compraria nada: o `A` acabou de ser escrito pelo próprio host, na MESMA
    // fila in-order que vai rodar o kernel, então esperar ali seria
    // sincronizar com o passado.
    //
    // Troquei para `CL_FALSE` e medi os dois lados em prompts NOVOS (prefixo
    // distinto, para pagar o prefill inteiro):
    //
    //   CL_TRUE  (antes)   1.749 tok em 28,4 s  = 61,6 tok/s
    //   CL_FALSE (depois)  1.500 tok em 58,9 s  = 25,5 tok/s
    //
    // A troca deixou PIOR. O motivo provável é que o driver desta placa não
    // tem o host buffer pinado, então a escrita não-bloqueante obriga o
    // runtime a copiar `A` para uma área interna antes de enfileirar — e o
    // custo dessa cópia aparece no `clFinish` da leitura de `C`, que é
    // bloqueante de qualquer forma.
    //
    // O número que resta é o que importa: o prefill continua limitado pelas
    // esperas, e a correção verdadeira não é trocar um `CL_TRUE` por
    // `CL_FALSE` — é NÃO TER uma espera por projeção. Isso exige fundir as 7
    // projeções da camada num único envio e numa única leitura, que é
    // trabalho de reestruturação, não de flag. Fica registrado como o gargalo
    // medido (§20) em vez de "consertado" por uma mudança que piorou.
    g_api->clEnqueueWriteBuffer(impl_->q, impl_->ba, CL_TRUE, 0, a_bytes, A, 0, nullptr, nullptr);

    cl_mem ba = impl_->ba, bb = impl_->bb, bc = impl_->bc;
    const int has_bias = bias ? 1 : 0;

    // ── escolha do kernel: GEMV quando seq é pequeno ─────────────────────
    //
    // O GEMM tiled lança um tile 16x16 por 16 posições de sequência. Para
    // seq=1 isso significa 255/256 threads mascaradas e leitura de W com passo
    // de in_dim*4 bytes (ver kGemvSrc). O GEMV lê uma linha por work-group com
    // float4 contíguo.
    //
    // Condição: seq == 1, EXATAMENTE. O kernel lê só a linha 0 de A e escreve
    // C[row] — ele não tem laço sobre posições. Usá-lo com seq > 1 produzia
    // lixo nas posições 1..seq-1, e não as deixava nem zeradas: em 2 <= seq <=
    // 16 o buffer C conservava o conteúdo da chamada anterior.
    //
    // Isso foi medido antes de publicar (paridade CPU vs GPU em
    // Qwen2.5-0.5B e Llama-3.2-1B):
    //
    //   n=1   max|d| = 2,4e-04   argmax igual
    //   n=5   max|d| = 1,7e+01   argmax DIFERENTE   <- bug
    //   n=16  max|d| = 1,0e+02   argmax DIFERENTE   <- bug
    //   n=20  max|d| = 5,3e-05   argmax igual        (caminho tiled)
    //
    // A faixa "seq <= 16" que eu havia escrito generalizava indevidamente a
    // medição de reqd_work_group_size. O decode é seq==1 e isso é tudo o que
    // este kernel precisa cobrir.
    // Há uma variante por dtype. O bf16 existe porque o benchmark mede bf16
    // (é o dtype que cabe nos modelos maiores) e, sem ele, o decode em bf16
    // ficava no GEMM tiled a 16% do pico enquanto o f32 ia a 95%.
    cl_kernel gemv_k = is_bf16 ? impl_->k_gemv_bf16 : impl_->k_gemv;
    // ── TENTATIVA MEDIDA E DESCARTADA: O GEMV NO PREFILL ────────────────
    //
    // O raciocínio era bom: o `gemm_bias` que atende o prefill só alcança 16%
    // do pico de banda (71,7 GB/s de ~448), e o `gemv_bias` chega a 95%
    // (425,1 GB/s, 5,9x). Cada posição do prompt é um GEMV independente contra
    // a MESMA W, então o prefill viraria `seq` lançamentos do kernel rápido.
    //
    // MEDIDO 2026-11-20, nesta máquina, prompt de 880 tokens:
    //
    //   GEMV por posição (sub-buffer por offset)  36,4 s
    //   GEMM tiled (o que já existia)             17,5 s
    //
    // FICOU 2,1x MAIS LENTO. O OpenCL 1.x não tem `global_work_offset` no
    // enqueue; cada posição exigiu dois `clCreateSubBuffer` + dois
    // `clSetKernelArg` + `clReleaseMemObject`, e esse custo por token domina o
    // ganho de banda do kernel.
    //
    // Conclusão, para não repetir: o ganho do prefill NÃO se colhe trocando o
    // kernel pelo de seq==1. Ele só aparece com um kernel que atenda várias
    // posições num lançamento E leia W em float4 contíguo — ou seja, com o
    // tiled corrigido, não com o GEMV.
    const bool use_gemv = gemv_k && seq == 1 && (in_dim % 4) == 0;
    cl_event ev_k = nullptr;
    const bool prof = g_api->clGetEventProfilingInfo && g_prof.on;

    if (use_gemv) {
        // O GEMV não tem o argumento `seq`: ele só existe para seq==1 e não há
        // posição a indexar. Args: (A, W, bias, C, in_dim, out_dim, has_bias).
        struct { cl_uint i; size_t sz; const void* p; } ga[7] = {
            {0, sizeof(cl_mem), &ba}, {1, sizeof(cl_mem), &bw},
            {2, sizeof(cl_mem), &bb}, {3, sizeof(cl_mem), &bc},
            {4, sizeof(int), &in_dim}, {5, sizeof(int), &out_dim},
            {6, sizeof(int), &has_bias},
        };
        for (auto& e : ga) {
            const cl_int e2 = g_api->clSetKernelArg(gemv_k, e.i, e.sz, e.p);
            if (e2 != CL_SUCCESS)
                throw std::runtime_error("ForwardGpu: clSetKernelArg gemv(" +
                                         std::to_string(e.i) + ") failed (" +
                                         std::to_string(e2) + ")");
        }
        const size_t gsz1[1] = {(size_t)out_dim * GEMV_WG};
        const size_t lws1[1] = {(size_t)GEMV_WG};
        err = g_api->clEnqueueNDRangeKernel(impl_->q, gemv_k, 1, nullptr,
                                            gsz1, lws1, 0, nullptr, prof ? &ev_k : nullptr);
    } else {
        // ── `tile_m` NÃO PODE PASSAR DE 128, E O 256 ERA O BUG ─────────
        //
        // MEDIDO 2026-11-25, o defeito que degenerou o demo público: o kernel
        // cobre `TSB=16` threads (eixo y) × `TMR=8` linhas por thread = **128
        // linhas por work-group**, e avança por `m0 = group_id(1) * tile_m`.
        //
        // Com `tile_m=256`, o grupo calculava as linhas 0..127 do tile e as
        // linhas 128..255 ficavam com o LIXO da chamada anterior — metade de
        // cada projeção saía errada. O modelo então gerava "and and and" até
        // o timeout, e a divergência medida nos logits era `max|d| = 24`.
        //
        // Por que o teste de paridade não pegou: ele compara a saída com
        // `seq` de 8 tokens, e `tile_m=64` só é escolhido acima de 128. Um
        // teste cujo `seq` é menor que o tile não exercita o tile.
        //
        // 128 é o maior valor que o kernel cobre. Acima disso o kernel teria
        // de ser reescrito para um laço em `ty`, e não vale: a medição do §29
        // já mostrou que o ganho de 256 sobre 128 é 6% (28,64 → 26,91 ms),
        // enquanto o risco de um tile sub-coberto é a resposta inteira errada.
        /* ── tile_m É SEMPRE 128: O `64` CUSTAVA 48% ──────────────────────
         *
         * O kernel cobre 16 threads (lws y) x TMR=8 linhas = 128 linhas
         * por work-group, independente de `tile_m`. Com `tile_m=64`, o
         * grupo avançava de 64 em 64 e cada metade do tile era calculada
         * duas vezes, com os mesmos 12,4 KB de `__local` por grupo.
         *
         * MEDIDO 2026-11-30, lm_head, seq=128:
         *   tile_m=64    39,79 ms
         *   tile_m=128   26,96 ms   (1,48x)
         *
         * Em seq=64 os dois dão o mesmo: o trabalho excedente é o mesmo
         * recheio. `tile_m` só precisa ser MÚLTIPLO de 128 para o último
         * tile não ficar sub-coberto. */
        const int tile_m = 128;
        Impl::set_args_checked(kern, ba, bw, bb, bc, seq, in_dim, out_dim, has_bias);
        { const cl_int e3 = g_api->clSetKernelArg(kern, 8, sizeof(int), &tile_m);
          if (e3 != CL_SUCCESS) throw std::runtime_error("tile_m arg (device) failed"); }
        // ── O GLOBAL SIZE EM Y TEM DE COBRIR O TILE INTEIRO ──────────────
        //
        // MEDIDO 2026-11-25, o bug que degenerou o demo: 16 threads (lws y)
        // vezes TMR=8 = 128 linhas por work-group. Com `tile_m=256`, o
        // work-group calculava so' as linhas 0..127 do tile, e as linhas
        // 128..255 de `C` ficavam com o lixo da chamada anterior.
        //
        // O sintoma foi o modelo gerando "and and and" ate' o timeout: com
        // seq > 512 o host escolhe tile_m=256, metade de cada projecao vinha
        // errada, e a divergencia aparecia como max|d| = 24 nos logits.
        //
        // A conta certa: `tile_m` linhas / TMR linhas por thread = threads
        // necessarias em y; / 16 threads do work-group = grupos em y.
        // `gsz` e' o GLOBAL size, entao ele e' grupos * 16 = tile_m/TMR.
        const size_t lws[2] = {(size_t)TSB, (size_t)TSB};
        const size_t gsz[2] = {((size_t)out_dim + (kGemmTsN - 1)) / kGemmTsN * TSB,
                               ((size_t)seq + (size_t)tile_m - 1) / (size_t)tile_m * TSB};
        err = g_api->clEnqueueNDRangeKernel(impl_->q, kern, 2, nullptr, gsz, lws,
                                            0, nullptr, prof ? &ev_k : nullptr);
    }
    if (err != CL_SUCCESS)
        throw std::runtime_error("ForwardGpu: enqueue failed (" + std::to_string(err) +
            ") tag=" + (tag ? tag : "?") + " seq=" + std::to_string(seq) +
            " in=" + std::to_string(in_dim) + " out=" + std::to_string(out_dim) +
            " bias=" + std::to_string(has_bias) + " bf16=" + std::to_string((int)is_bf16) +
            " gemv=" + std::to_string((int)use_gemv));
    g_api->clEnqueueReadBuffer(impl_->q, bc, CL_TRUE, 0, c_bytes, C, 0, nullptr, nullptr);
    // ── clFinish: o teste A/B ────────────────────────────────────────────
    //
    // The read above is already CL_TRUE, so C is in host memory when this line
    // is reached, and the queue is in-order: every command submitted before
    // the read has completed (completion of a command implies completion of
    // everything ahead of it in an in-order queue). The extra clFinish is
    // therefore not required for correctness of this call — it is a full flush
    // that forces the driver to hand back the whole queue.
    //
    // MEDIDO — não vale nada. A/B no mesmo binário, ctx=512, 40 tokens por
    // braço, 5 pares alternados, aquecimento descartado:
    //
    //   com clFinish : 160,27 ms   (min 159,36 max 162,54)
    //   sem clFinish : 160,05 ms   (min 159,70 max 160,94)
    //   delta        : -0,22 ms (-0,14%)
    //
    // A variação DENTRO de cada braço é 14x maior que o efeito. O clFinish é
    // redundante como esperado (a leitura CL_TRUE já sincroniza), e removê-lo
    // não muda nada porque não era ele que custava. Fica atrás do switch para
    // que a próxima pessoa não gaste uma sessão repetindo isto.
    static const bool skip_finish = [] {
        const char* v = std::getenv("WINNEX_NO_FINISH");
        return v && std::string(v) == "1";
    }();
    if (!skip_finish) g_api->clFinish(impl_->q);

    if (prof) {
        cl_ulong t0 = 0, t1 = 0;
        g_api->clGetEventProfilingInfo(ev_k, CL_PROFILING_COMMAND_START,
                                       sizeof(t0), &t0, nullptr);
        g_api->clGetEventProfilingInfo(ev_k, CL_PROFILING_COMMAND_END,
                                       sizeof(t1), &t1, nullptr);
        g_prof.kernel_ns += (double)(t1 - t0);
        g_prof.kernels += 1;
        g_prof.out_elems += (double)seq * out_dim;
        const char* nm = tag ? tag : "?";
        auto it = g_prof.by_tag.find(nm);
        if (it == g_prof.by_tag.end())
            g_prof.by_tag[nm] = std::make_pair(1, (double)(t1 - t0));
        else { it->second.first += 1; it->second.second += (double)(t1 - t0); }
        if (g_api->clReleaseEvent) g_api->clReleaseEvent(ev_k);
    }
    if (g_prof.on)
        g_prof.wall_ns += std::chrono::duration<double, std::nano>(
            std::chrono::steady_clock::now() - wall_a).count();
}

bool ForwardGpu::weights_fit(size_t total_f32_bytes) const {
    if (!impl_) return false;
    // ── A PERGUNTA É FEITA AGORA, NÃO NO CONSTRUTOR ────────────────────
    //
    // `dev_free` é lido uma vez no construtor. Isso basta quando a placa não
    // muda, e é falso exatamente no caso que interessa: outro processo sobe
    // DEPOIS e toma a memória. Aqui a pergunta é refeita, e o NVML é a única
    // fonte que a responde na NVIDIA (o OpenCL devolve 0 — ver a nota em
    // `should_use_bf16`).
    //
    // MEDIDO 2026-12-08: o número do construtor dizia "a placa está vazia",
    // 9,4 GB de um sg-core de produção subiram em seguida, e o motor prometeu
    // 8,05 GB que não existiam. A falha saiu no `clEnqueueWriteBuffer`, longe
    // da decisão que a causou.
    size_t livre_agora = impl_->dev_free;
    if (impl_->dev != nullptr) {
        cl_ulong freeb = 0;
        size_t got = 0;
        if (g_api->clGetDeviceInfo != nullptr &&
            g_api->clGetDeviceInfo(impl_->dev, CL_DEVICE_GLOBAL_MEM_FREE_MEMORY,
                                   sizeof(freeb), &freeb, &got) == CL_SUCCESS &&
            (size_t)freeb > 0)
            livre_agora = (size_t)freeb;
    }
    if (livre_agora == 0) livre_agora = nvml_free_for_device(impl_->dev_name);
    // Sem resposta de ninguém, o total é a única informação — e é uma mentira
    // de um jeito conhecido (descreve uma placa vazia). Fica como está porque
    // recusar sem ter perguntado seria pior; mas o caminho do NVML acima é o
    // que responde na placa que o produto usa.
    const size_t avail = livre_agora > 0 ? livre_agora : impl_->dev_total;
    if (avail == 0) return true;   // driver will not say; let the upload decide

    // 95%, leaving room for activations, the KV cache and the output buffers.
    // 85%, não 95%. Medido no Qwen2.5-14B (27,5 GB de pesos, 15,5 GB de placa):
    // com 95% o motor aceitava a conta de bf16 (13,8 GB) e mesmo assim estourava
    // com CL_MEM_OBJECT_ALLOCATION_FAILURE (-4) no meio do upload. O que falta
    // não é só o peso: são as ativações por camada, o cache KV e a fragmentação
    // do alocador. Uma guarda que aceita e falha depois é pior que uma que
    // recusa — a falha acontece 20 minutos depois e parece bug de kernel.
    const double budget = (double)avail * 0.85;
    // The question is "can the engine run this model", not "can it do so in
    // f32". f32 is preferred, but bf16 is the fallback — so a model whose f32
    // form (24.3 GB for the 7B) exceeds a 16 GB card is still viable at bf16
    // (12.15 GB), and rejecting it there would have been wrong.
    if ((double)total_f32_bytes <= budget) return true;
    if (const char* env = std::getenv("WINNEX_GPU_DTYPE")) {
        if (std::string(env) == "f32") return false;
        if (std::string(env) == "bf16") return (double)total_f32_bytes * 0.5 <= budget;
    }
    return (double)total_f32_bytes * 0.5 <= budget;
}

// WHEN f32 DOES NOT FIT, THE MODEL STILL HAS TO BE RUN IN bf16.
//
// This is the other half of the estimate_resident_bytes() fix. With the
// corrected (larger) estimate, Qwen3-4B's f32 form is 13.54 GB against a 13.16
// GB budget — so weights_fit() returns true only through the bf16 path above.
// But should_use_bf16() decides the storage format from a DIFFERENT budget
// (90% of total, 13.93 GB) and there 13.54 still fits, so it would choose f32.
// The two functions would then disagree: fit says "only bf16 fits", dtype says
// "use f32" — and the upload fails at 13.54 GB on a 13.16 GB budget.
//
// Returning false here is what makes the pair consistent: if f32 does not fit
// the fit budget, the weights must be bf16 regardless of what the looser dtype
// budget says. Verified on Qwen3-4B: before this, 13.54 GB in f32; after, the
// same model in bf16 at ~6.8 GB, with identical throughput and perplexity.
bool ForwardGpu::should_force_bf16(size_t total_f32_bytes) const {
    // Same question as weights_fit(), asked the same way and at the same time:
    // the two MUST NOT decide from different numbers, or they disagree and the
    // upload fails at a size neither of them predicted.
    size_t livre_agora = impl_->dev_free;
    if (livre_agora == 0) livre_agora = nvml_free_for_device(impl_->dev_name);
    const size_t avail = livre_agora > 0 ? livre_agora : impl_->dev_total;
    if (avail == 0) return false;
    if (const char* env = std::getenv("WINNEX_GPU_DTYPE")) {
        if (std::string(env) == "f32") return false;
        if (std::string(env) == "bf16") return true;
    }
    // Only force bf16 when f32 does not fit AND bf16 does. A model too big for
    // either is not made runnable by this; weights_fit() rejects it.
    const double budget = (double)avail * 0.85;
    return (double)total_f32_bytes > budget &&
           (double)total_f32_bytes * 0.5 <= budget;
}

void ForwardGpu::release_weights() {
    if (!impl_) return;
    // Os dois mapas, sem duplicar: um cl_mem pode estar em ambos quando um
    // upload tagueado acertou o cache por ponteiro primeiro.
    std::vector<cl_mem> rel;
    for (auto& kv : impl_->tagged) rel.push_back(kv.second);
    for (auto& kv : impl_->wcache) {
        cl_mem m = kv.second.mem;
        bool dup = false;
        for (cl_mem x : rel) if (x == m) { dup = true; break; }
        if (!dup) rel.push_back(m);
    }
    // ── DESCONTAR ANTES DE LIBERAR (CORRIGIDO 2026-12-10) ───────────────
    //
    // `bytes_alocados` so' tinha UM `conta(-...)` — o do KV. Todo peso pesado
    // subia e nunca descia, entao `device_bytes_in_use()` virava um numero que
    // so' cresce: MEDIDO num prefill+decode de 16 tokens do Qwen3-4B, ele
    // reportou **33,94 GB** numa placa de 16,62 GB. O `nvidia-smi` mostrava
    // 516 MiB no mesmo instante.
    //
    // A regra do proprio arquivo (comentario do `release_kv`) e' "um numero
    // que so' cresce e' pior que nenhum, porque parece um vazamento". Este e'
    // o mesmo defeito, no caminho de PESO — e ele confundiu a validacao do
    // int8 nesta sessao antes de ser encontrado.
    //
    // A conta e' por `CL_MEM_SIZE`, a mesma fonte do `device_weight_bytes()`,
    // para os dois numeros nao divergirem.
    auto desconta = [&](cl_mem m) {
        if (!m) return;
        size_t bytes = 0;
        if (g_api->clGetMemObjectInfo(m, CL_MEM_SIZE, sizeof(bytes), &bytes,
                                      nullptr) == CL_SUCCESS)
            impl_->conta(-(long long)bytes);
    };
    for (cl_mem m : rel) desconta(m);
    for (cl_mem m : rel) g_api->clReleaseMemObject(m);
    impl_->tagged.clear();
    impl_->wcache.clear();
    // O formato int8 tambem sai: `release_weights()` promete "drop every
    // weight from the device", e deixar 4,03 GB de byte presos faria o
    // `device_bytes_in_use()` mentir sobre o que a placa ainda segura.
    for (auto& kv : impl_->tagged_q8) desconta(kv.second.first);
    for (auto& kv : impl_->tagged_q8) g_api->clReleaseMemObject(kv.second.first);
    impl_->tagged_q8.clear();
    for (auto& kv : impl_->tagged_esc) desconta(kv.second);
    for (auto& kv : impl_->tagged_esc) g_api->clReleaseMemObject(kv.second);
    impl_->tagged_esc.clear();
    impl_->bf16_cache = -1;
    impl_->declared_total_bytes = 0;
}

// Drop ONE layer's weights from the device.
//
// The tags `run_layer()` uses are `L<layer>.<projection>` (see the
// `matmul_device(("L" + std::to_string(layer) + ".q_proj").c_str(), ...)`
// calls). Everything that starts with `L<n>.` belongs to layer n, which is
// exactly the unit the nano's `stream` mode is defined in: "one layer at a
// time through a scratch buffer".
//
// WHY NOT `release_weights()`: that drops the whole model and resets
// `bf16_cache` and `declared_total_bytes`, which are decisions made once for
// the model (f32 vs bf16, and how many bytes were declared to the device).
// Dropping a layer must not change either.
void ForwardGpu::release_layer(int layer) {
    if (!impl_) return;
    const std::string prefix = "L" + std::to_string(layer) + ".";
    std::vector<cl_mem> rel;
    for (auto it = impl_->tagged.begin(); it != impl_->tagged.end();) {
        if (it->first.compare(0, prefix.size(), prefix) == 0) {
            rel.push_back(it->second);
            it = impl_->tagged.erase(it);
        } else {
            ++it;
        }
    }
    // A tagged cl_mem can also sit in `wcache` under a host pointer when a
    // pointer-cache hit came first; releasing it twice is the kind of double
    // free this file already documents. Deduplicate before releasing.
    // O mesmo desconto do `release_weights`: um buffer que sai da placa tem de
    // sair da conta, ou o modo `stream` — que despeja uma camada por vez —
    // reporta as 36 acumuladas. Ver a nota longa em `release_weights`.
    auto desconta = [&](cl_mem m) {
        if (!m) return;
        size_t bytes = 0;
        if (g_api->clGetMemObjectInfo(m, CL_MEM_SIZE, sizeof(bytes), &bytes,
                                      nullptr) == CL_SUCCESS)
            impl_->conta(-(long long)bytes);
    };
    for (cl_mem m : rel) {
        for (auto it = impl_->wcache.begin(); it != impl_->wcache.end();) {
            if (it->second.mem == m) it = impl_->wcache.erase(it);
            else ++it;
        }
        desconta(m);
        g_api->clReleaseMemObject(m);
    }
    // ── E O BYTE DA MESMA CAMADA (2026-12-10) ───────────────────────────
    //
    // O modo `stream` despeja uma camada antes de subir a proxima. Se os
    // buffers int8 ficassem de fora, "uma camada por vez" viraria "uma camada
    // em f32/bf16 MAIS todas as camadas em int8 ja' visitadas" — e o modo que
    // existe para caber num modelo grande passaria a nao caber. O prefixo e' o
    // mesmo `L<n>.`, entao a regra de posse e' a mesma.
    for (auto it = impl_->tagged_q8.begin(); it != impl_->tagged_q8.end();) {
        if (it->first.compare(0, prefix.size(), prefix) == 0) {
            desconta(it->second.first);
            g_api->clReleaseMemObject(it->second.first);
            it = impl_->tagged_q8.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = impl_->tagged_esc.begin(); it != impl_->tagged_esc.end();) {
        if (it->first.compare(0, prefix.size(), prefix) == 0) {
            desconta(it->second);
            g_api->clReleaseMemObject(it->second);
            it = impl_->tagged_esc.erase(it);
        } else {
            ++it;
        }
    }
}

size_t ForwardGpu::device_bytes_in_use() const {
    return impl_ ? impl_->bytes_alocados.load() : 0;
}

size_t ForwardGpu::device_memory_total() const { return impl_ ? impl_->dev_total : 0; }

int ForwardGpu::kv_positions_that_fit(int layers, int kv_heads, int head_dim) const {
    if (!impl_ || layers <= 0 || kv_heads <= 0 || head_dim <= 0) return 0;
    // O que o dispositivo diz estar livre. `0` significa "não sei", e é o
    // caso do driver NVIDIA — por isso o total menos a reserva entra aqui
    // como a segunda melhor informação.
    // ── ESTA CONTA NAO DESCONTava OS PESOS, E FOI ESSE O DEFEITO ────────
    //
    // MEDIDO 2026-11-23, no journal do sg-core:
    //
    //   [sg-core] 35165.0s  prompt=2482 tok  saida=38422 tok (sse)
    //
    // Uma geracao de 35.165 s (9h47) que passou dos 600 s do gateway e deixou
    // o visitante sem resposta. O teto que ela obedeceu, refeito para tras a
    // partir dos numeros do proprio log:
    //
    //   prompt + saida = 40.904 posicoes
    //   40.904 x 288 KB = 11,2 GB de KV
    //   x 8/7 (o 1/8 de folga) = 12,8 GB de "livre"
    //   que e' (15,48 GB da placa - 2,7 GB de WINNEX_GPU_RESERVA_MB)
    //
    // `dev_free` e' lido UMA VEZ, no construtor do `ForwardGpu`, ANTES de os
    // pesos subirem; e a NVIDIA responde 0 ali, entao o ramo de baixo entra
    // sempre. Com os 6,77 GB de pesos bf16 ja' residentes, a VRAM realmente
    // livre e' ~6 GB, e nao 12,8 -- o teto calculado era DOBRO do que a placa
    // comporta. O `clCreateBuffer` do KV entao falhava, `prepare_kv` devolvia
    // false, `kv_resident_ok` caia, e a atencao passava a subir o cache
    // inteiro por chamada (o caminho `attention()`): cada token reenviava
    // dezenas de MB e a geracao arrastava.

    // A VRAM QUE O PROCESSO JA' PEDIU AO DEVICE, e que o driver nao devolve em
    // `dev_total`. `declared_total_bytes` e' o que o motor declarou ao escolher
    // f32/bf16 -- chamado no inicio de `warm_device_weights`, antes de subir
    // cada buffer. Contar por ele, e nao pelo `tagged`, cobre tambem o intervalo
    // entre o upload dos pesos e a primeira geracao.
    // ── PERGUNTAR AO DEVICE, AGORA, E NAO AO CONSTRUTOR ──────────────────
    //
    // As duas tentativas anteriores desta conta leram o numero no lugar errado
    // e na hora errada:
    //
    //   1. `dev_free` sozinho        -> 0 na NVIDIA, caia no ramo de baixo
    //   2. `dev_free` ou total-base -> o total nao desconta os pesos (o teto
    //                                   de 40.904 posicoes saiu daqui)
    //   3. consumido por leitura     -> certo, mas de UM instante: entrou em
    //       2026-11-23 e o 3072 foi medido logo depois, com os pesos ainda
    //       carregando, e o piso conservador virou o numero em vigor
    //
    // A pergunta e' "quanto ha' AGORA", e a unica hora em que a resposta vale e'
    // a hora do pedido. `clGetDeviceInfo(FREE_MEMORY)` a cada chamada custa
    // microssegundos e nao depende de o driver informar no construtor.
    //
    // O DRIVER DESTA MAQUINA NAO RESPONDE. Medido 2026-11-23, na RTX 5060 Ti:
    //
    //   CL_DEVICE_GLOBAL_MEM_FREE_MEMORY   rc=0, got=4, 0,00 GB
    //   CL_DEVICE_GLOBAL_FREE_MEMORY_NV    rc=0, got=4 (query nao suportada)
    //   CL_DEVICE_GLOBAL_FREE_MEMORY_TOTAL_NV  idem
    //   nvidia-smi, no mesmo instante:     8.592 MiB livres (8,39 GB)
    //
    // `rc=0 got=4` e' uma resposta de sucesso com o tamanho de um `cl_uint`:
    // a query existe no cabecalho, nao no driver. Entao a consulta abaixo
    // devolve 0 e o fallback entra -- que e' o caso de todo driver NVIDIA por
    // OpenCL. Quem precisar do numero exato tem de ler `nvidia-smi` ou o
    // NVML, e isso sao duas dependencias novas para ganhar precisao de
    // poucos por cento. O ramo fica porque um driver que responda (Mesa,
    // ROCm, NVIDIA proprietario futuro) nao deve ser desprezado.
    if (impl_->dev != nullptr) {
        size_t livre_agora = 0, got = 0;
        cl_ulong freeb = 0;
        if (g_api->clGetDeviceInfo != nullptr &&
            g_api->clGetDeviceInfo(impl_->dev, CL_DEVICE_GLOBAL_MEM_FREE_MEMORY,
                                   sizeof(freeb), &freeb, &got) == CL_SUCCESS &&
            (size_t)freeb > 0) {
            livre_agora = (size_t)freeb;
        }
        if (livre_agora > 0) {
            // O driver respondeu: o numero e' de agora e ja' exclui os pesos.
            // Descontar de novo contaria o modelo duas vezes.
            const size_t depois_da_reserva =
                livre_agora > impl_->reserva_lm_head
                    ? livre_agora - impl_->reserva_lm_head : 0;
            if (depois_da_reserva == 0) return 0;
            const size_t por_posicao_livre =
                7u * (depois_da_reserva / 8u) / (2u * (size_t)layers * (size_t)kv_heads
                                                 * (size_t)head_dim * sizeof(float));
            if (por_posicao_livre == 0 || por_posicao_livre > 1000000u) return 0;
            return (int)por_posicao_livre;
        }
    }

    // O DRIVER NAO RESPONTEU: a conta conservadora, e ela precisa ser dita.
    //
    // ── ESTE RAMO ERA O DONO DO 3072, E ESTAVA ERRADO ──────────────────
    //
    // Faltava um termo: A RESERVA COMO TETO DA VRAM LIVRE. A conta certa e'
    //
    //   livre = dev_total - pesos - reserva - ativacoes
    //
    // e o codigo fazia `livre = dev_total - reserva` e depois `- pesos`, com a
    // reserva padrao de 1.024 MB em vez dos 2.700 MB que o SERVICO declara. O
    // padrao do codigo e o valor da unit divergiam, e so o segundo e' verdade
    // nesta maquina (men-nano + observadores + encoder ocupam a placa).
    //
    // MEDIDO 2026-11-23, com os numeros reais desta instalacao:
    //
    //   dev_total                      15,48 GB
    //   pesos bf16 residentes           6,77 GB
    //   reserva declarada (unit)        2,70 GB
    //   -> sobram 6,01 GB -> 70/8 x 6,01 GB / 288 KB == 19.946 posicoes
    //
    // O fallback devolvia 3072: seis vezes menos do que a placa comporta. E o
    // 3072 nao estava protegendo nada -- estava recusando um prompt de 4.981
    // tokens que caberia com folga.
    size_t livre = impl_->dev_free;
    if (livre == 0) {
        // O PADRAO DA RESERVA E' O DA UNIT, NAO 1.024 MB.
        //
        // A unit `winnex-sg-core` declara `WINNEX_GPU_RESERVA_MB=2700`; este
        // codigo usava 1.024. Dois lugares para o mesmo fato, e o que roda em
        // producao e' o da unit -- o default daqui so' importa quando ela nao
        // esta' posta, e entao o valor seguro e' o maior dos dois.
        const size_t reserva = winnex_nano::parametros().reserva_bytes();
        livre = impl_->dev_total > reserva ? impl_->dev_total - reserva : 0;
    }
    // ── DESCONTA O QUE JA' ESTA' NA PLACA, E EFETIVAMENTE ────────────────
    //
    // `declared_total_bytes` e' a estimativa em f32 (13,54 GB); com o modelo
    // em bf16 os buffers reais somam 6,77 GB. MEDIDO 2026-11-23, no proprio
    // log do motor:
    //
    //   [gpu] fit=1 warmed=1 total=13.54GB dev_total=15.48GB dev_free=0.00GB
    //         devbytes=6.77GB
    //
    // Descontar 13,54 de 15,48-2,70 deixava `livre = 0`, a funcao devolvia 0,
    // e o chamador caia no piso de 3.072 — o numero que recusou um prompt de
    // 4.981 tokens numa placa com 6 GB sobrando. A ordem certa:
    //
    //   1. `device_weight_bytes()` — o que o driver diz estar alocado, o
    //      numero exato enquanto os pesos ja' subiram;
    //   2. `declared_total_bytes` — so' quando ainda nao subiram (0 buffers).
    //
    // A troca de ordem e' a correcao; a existencia dos dois nao mudou.
    const size_t alocado = device_weight_bytes();
    const size_t ocupado = alocado > 0 ? alocado : impl_->declared_total_bytes;
    livre = livre > ocupado ? livre - ocupado : 0;
    // ── O `lm_head` NÃO É OPCIONAL, E O KV NÃO PODE COMER O LUGAR DELE ────
    //
    // MEDIDO 2026-11-30: sem esta linha, o KV levava 7/8 dos 6,01 GB livres
    // (5,26 GB, 17.832 posições), sobravam 0,75 GB, e o `lm_head` precisa de
    // 0,78 GB. Faltavam 30 MB — e o motor passava o resto da vida com o
    // `lm_head` na CPU, 605 ms por token em vez de 2,5 ms.
    //
    // A reserva sai do livre ANTES do 7/8, não depois: o 7/8 é uma folga para
    // ativação e fragmentação, e não pode ser calculado sobre memória que já
    // está prometida.
    livre = livre > impl_->reserva_lm_head ? livre - impl_->reserva_lm_head : 0;
    if (livre == 0) return 0;

    // `2 × camadas × kv_heads × head_dim × 4 bytes` por posição — a mesma
    // conta que o comentário do `forward.cpp` faz à mão. Aqui ela é feita com
    // os números do modelo, não com os do Qwen3-4B.
    const size_t por_posicao = 2u * (size_t)layers * (size_t)kv_heads
                               * (size_t)head_dim * sizeof(float);
    if (por_posicao == 0) return 0;

    // 7/8 do livre: o resto é ativação e fragmentação.
    const size_t orcamento = (livre / 8) * 7;
    const size_t cabe = orcamento / por_posicao;
    // Um teto que não é pelo menos o piso do chamador não ajuda ninguém.
    if (cabe == 0 || cabe > 1000000) return 0;
    return (int)cabe;
}
size_t ForwardGpu::device_memory_free() const {
    if (!impl_) return 0;
    // O construtor guardou o que havia naquele instante. Quando o driver não
    // respondeu, o NVML é perguntado AGORA — porque "livre" é a única destas
    // grandezas que muda sozinha, e um número de minutos atrás já não é ela.
    if (impl_->dev_free > 0) return impl_->dev_free;
    return nvml_free_for_device(impl_->dev_name);
}

size_t ForwardGpu::device_weight_bytes() const {
    if (!impl_) return 0;
    // Tagged weights are held by cl_mem only (no host pointer, no element
    // count), so ask the driver for the allocation size rather than guessing.
    size_t n = 0;
    for (auto& kv : impl_->tagged) {
        size_t bytes = 0;
        if (g_api->clGetMemObjectInfo(kv.second, CL_MEM_SIZE, sizeof(bytes), &bytes, nullptr)
                == CL_SUCCESS)
            n += bytes;
    }
    // ── O BYTE INT8 E' PESO TAMBEM (2026-12-10) ─────────────────────────
    //
    // MEDIDO antes desta linha: `device_weight_bytes()` somava so' `tagged` e
    // reportava 0 depois de `matmul_device_int8` ter subido 24,9 MB. Quem usa
    // esse numero para decidir espaco (`kv_positions_that_fit`, a reserva do
    // lm_head) estava contando a placa como mais vazia do que ela estava.
    //
    // A escala entra: sao `out_dim` floats por projecao, e a pergunta e'
    // "quanto isto ocupa na placa", nao "quanto pesa o byte".
    for (auto& kv : impl_->tagged_q8) {
        size_t bytes = 0;
        if (g_api->clGetMemObjectInfo(kv.second.first, CL_MEM_SIZE, sizeof(bytes),
                                      &bytes, nullptr) == CL_SUCCESS)
            n += bytes;
    }
    for (auto& kv : impl_->tagged_esc) {
        size_t bytes = 0;
        if (g_api->clGetMemObjectInfo(kv.second, CL_MEM_SIZE, sizeof(bytes), &bytes, nullptr)
                == CL_SUCCESS)
            n += bytes;
    }
    return n;
}
bool ForwardGpu::weights_are_bf16() const { return impl_ && impl_->bf16_cache > 0; }

// Ausente nao e' erro: o despacho consulta o ponteiro e cai no bf16/f32 (ver
// a criacao do kernel no construtor). Aqui a resposta e' usada para DECIDIR
// quantos bytes uma camada ocupa ao dimensionar o modo `stream` — responder
// `true` sobre um kernel que nao existe faria a conta aceitar uma camada que
// nao cabe.
bool ForwardGpu::has_int8_kernel() const {
    return impl_ && impl_->k_gemv_int8 != nullptr;
}

// ── A PROJECAO INT8 NO DEVICE ─────────────────────────────────────────────
//
// O QUE ESTA FUNCAO EXISTE PARA PROVAR
// ------------------------------------
// MEDIDO 2026-12-10: `.wnxf` int8 (4,03 GB) e safetensors bf16 (8,04 GB) dao o
// MESMO decode — 4,40 contra 4,42 s/token. A economia de disco era real e a de
// banda era zero, porque o peso era desquantizado no host e subia como f32.
// Esta funcao e' a primeira em que o byte quantizado atravessa a PCIe como
// byte: `out*in` em vez de `out*in*4`.
//
// O CONTRATO
// ----------
// Devolve `false` — nunca lanca — quando:
//   - o kernel int8 nao compilou nesta placa;
//   - `seq != 1` (e' GEMV, de decode; prefill continua no GEMM tiled);
//   - `in_dim % 4 != 0` (o kernel le em grupos de 4, como o bf16).
// Quem chama cai no caminho que ja' tinha. Uma otimizacao ausente nao pode
// transformar uma degradacao de desempenho em queda do servico.
//
// A PARIDADE NAO E' "PROXIMA": E' CONTRA O HOST
// ---------------------------------------------
// `dense_matmul_int8` no host multiplica cada termo pela escala; aqui a escala
// sai uma vez por linha, depois da reducao. Em float32 o resultado e' o mesmo
// numero na mesma ordem de grandeza, mas a soma muda de ordem — logo o ultimo
// bit muda. O criterio e' o do `attention_split`: o texto gerado tem de ser
// identico, e o `sg_gpu_paridade` e' quem diz.
bool ForwardGpu::matmul_device_int8(const char* tag, const float* A,
                                    int out_dim, int in_dim, const float* bias,
                                    float* C, const int8_t* q8,
                                    const float* escala, bool linha_continua) {
    if (!impl_ || impl_->k_gemv_int8 == nullptr) return false;
    if (tag == nullptr || q8 == nullptr || escala == nullptr || A == nullptr) return false;
    if ((in_dim & 3) != 0) return false;

    const auto wall_a = std::chrono::steady_clock::now();
    const size_t a_bytes = (size_t)in_dim * sizeof(float);        // seq == 1
    const size_t c_bytes = (size_t)out_dim * sizeof(float);
    cl_int err = CL_SUCCESS;

    // ── OS PESOS SUBEM UMA VEZ, COMO BYTES ─────────────────────────────
    auto& slot = impl_->tagged_q8[tag];
    cl_mem& bw = slot.first;
    slot.second = linha_continua;       // o layout que o byte tem no buffer
    if (bw == nullptr) {
        // `CL_MEM_READ_ONLY` sem COPY_HOST_PTR: o buffer nasce vazio e recebe
        // `clEnqueueWriteBuffer`, para o driver nao pinar o host. Mesmo
        // tratamento do caminho f32/bf16.
        bw = g_api->clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY,
                                   (size_t)out_dim * in_dim, nullptr, &err);
        if (err != CL_SUCCESS || bw == nullptr) {
            impl_->tagged_q8.erase(tag);
            g_reason = "[gpu] int8: buffer do peso falhou nesta placa";
            return false;
        }
        err = g_api->clEnqueueWriteBuffer(impl_->q, bw, CL_TRUE, 0,
                                          (size_t)out_dim * in_dim, q8, 0,
                                          nullptr, nullptr);
        if (err != CL_SUCCESS) {
            // A alocacao deu certo e a ESCRITA nao. Sao causas diferentes — o
            // driver nao conseguiu fixar o host — e tratar as duas igual manda
            // a investigacao para o lado errado (ver o comentario gemeo em
            // `weight_buffer`).
            g_api->clReleaseMemObject(bw);
            impl_->tagged_q8.erase(tag);
            g_reason = "[gpu] int8: escrita do peso falhou (host nao fixavel)";
            return false;
        }
        impl_->conta((long long)((size_t)out_dim * in_dim));
    }
    cl_mem& bes = impl_->tagged_esc[tag];
    if (bes == nullptr) {
        bes = g_api->clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY,
                                    (size_t)out_dim * sizeof(float), nullptr, &err);
        if (err != CL_SUCCESS || bes == nullptr) {
            impl_->tagged_esc.erase(tag);
            return false;
        }
        err = g_api->clEnqueueWriteBuffer(impl_->q, bes, CL_TRUE, 0,
                                          (size_t)out_dim * sizeof(float), escala,
                                          0, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            g_api->clReleaseMemObject(bes);
            impl_->tagged_esc.erase(tag);
            return false;
        }
        impl_->conta((long long)((size_t)out_dim * sizeof(float)));
    }

    // ── A, C E BIAS: OS MESMOS BUFFERS DE SCRATCH ──────────────────────
    if (impl_->a_cap < a_bytes) {
        if (impl_->ba) g_api->clReleaseMemObject(impl_->ba);
        impl_->ba = g_api->clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY, a_bytes,
                                          nullptr, &err);
        if (err != CL_SUCCESS) return false;
        impl_->a_cap = a_bytes;
    }
    if (impl_->c_cap < c_bytes) {
        if (impl_->bc) g_api->clReleaseMemObject(impl_->bc);
        impl_->bc = g_api->clCreateBuffer(impl_->ctx, CL_MEM_WRITE_ONLY, c_bytes,
                                          nullptr, &err);
        if (err != CL_SUCCESS) return false;
        impl_->c_cap = c_bytes;
    }
    if (bias) {
        if (impl_->bias_cap < (size_t)out_dim * sizeof(float) || impl_->bb == nullptr) {
            if (impl_->bb) g_api->clReleaseMemObject(impl_->bb);
            impl_->bb = g_api->clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY,
                                              (size_t)out_dim * sizeof(float),
                                              nullptr, &err);
            if (err != CL_SUCCESS) return false;
            impl_->bias_cap = (size_t)out_dim * sizeof(float);
        }
        g_api->clEnqueueWriteBuffer(impl_->q, impl_->bb, CL_TRUE, 0,
                                    (size_t)out_dim * sizeof(float), bias, 0,
                                    nullptr, nullptr);
    } else if (impl_->bb == nullptr) {
        float zero = 0.0f;
        impl_->bb = g_api->clCreateBuffer(impl_->ctx,
                                          CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                          sizeof(float), &zero, &err);
        if (err != CL_SUCCESS) return false;
        impl_->bias_cap = sizeof(float);
    }

    g_api->clEnqueueWriteBuffer(impl_->q, impl_->ba, CL_FALSE, 0, a_bytes, A, 0,
                                nullptr, nullptr);

    int has_bias = bias ? 1 : 0;
    // Struct local: `ArgList` existe dentro de `attention_resident`, nao no
    // escopo do arquivo. Repetir a forma aqui e' mais barato que promover um
    // tipo de tres campos a header.
    struct Arg { cl_uint idx; size_t sz; const void* p; };
    const Arg args[] = {
        {0, sizeof(cl_mem), &impl_->ba},
        {1, sizeof(cl_mem), &bw},
        {2, sizeof(cl_mem), &bes},
        {3, sizeof(cl_mem), &impl_->bb},
        {4, sizeof(cl_mem), &impl_->bc},
        {5, sizeof(int), &in_dim},
        {6, sizeof(int), &out_dim},
        {7, sizeof(int), &has_bias},
    };
    // ── QUAL DOS DOIS KERNELS LE ESTE LAYOUT ────────────────────────────
    //
    // `gemv_bias_int8`   le `[out][in]`, e exige a transposicao no host.
    // `gemv_bias_int8_t` le `[in][out]`, o payload cru do `.wnxf`, e dispensa
    // a transposicao — que MEDIU 2.608 ms por camada no WebWorld-14B.
    //
    // Sem a variante transposta (driver que a recusou), um byte `[in][out]`
    // nao pode ser lido: o kernel leria a matriz errada e devolveria um vetor
    // plausivel. Recusar aqui e' a unica resposta honesta.
    cl_kernel k8 = linha_continua ? impl_->k_gemv_int8 : impl_->k_gemv_int8_t;
    if (k8 == nullptr) {
        g_reason = linha_continua
            ? "[gpu] int8: o kernel nao compilou nesta placa"
            : "[gpu] int8: falta o kernel para o layout do arquivo, e transpor "
              "no host custa mais do que o formato economiza";
        return false;
    }
    for (const auto& a : args) {
        err = g_api->clSetKernelArg(k8, a.idx, a.sz, a.p);
        if (err != CL_SUCCESS) return false;
    }

    // O grid: um work-group por linha de saida, GEMV_WG lanes por grupo — o
    // MESMO formato do gemv_bias, para o resultado ser comparavel.
    const size_t kGemvWg = 64;
    const size_t gsz[1] = {(size_t)out_dim * kGemvWg};
    const size_t lsz[1] = {kGemvWg};
    cl_event ev = nullptr;
    const bool prof = g_api->clGetEventProfilingInfo && g_prof.on;
    err = g_api->clEnqueueNDRangeKernel(impl_->q, k8, 1, nullptr,
                                        gsz, lsz, 0, nullptr, prof ? &ev : nullptr);
    if (err != CL_SUCCESS) {
        if (ev && g_api->clReleaseEvent) g_api->clReleaseEvent(ev);
        return false;
    }

    // Leitura bloqueante: `CL_TRUE` ja' espera, e um `clFinish` depois e'
    // redundante (o comentario do `attention_resident` mede isso por camada).
    err = g_api->clEnqueueReadBuffer(impl_->q, impl_->bc, CL_TRUE, 0, c_bytes, C,
                                     0, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        if (ev && g_api->clReleaseEvent) g_api->clReleaseEvent(ev);
        return false;
    }

    if (prof && ev) {
        cl_ulong t0 = 0, t1 = 0;
        if (g_api->clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START,
                                           sizeof(t0), &t0, nullptr) == CL_SUCCESS &&
            g_api->clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END,
                                           sizeof(t1), &t1, nullptr) == CL_SUCCESS) {
            g_prof.kernel_ns += (double)(t1 - t0);
            g_prof.kernels += 1;
            g_prof.out_elems += (double)out_dim;
            auto it = g_prof.by_tag.find(tag);
            if (it == g_prof.by_tag.end())
                g_prof.by_tag[tag] = std::make_pair(1, (double)(t1 - t0));
            else {
                it->second.first += 1;
                it->second.second += (double)(t1 - t0);
            }
        }
        g_api->clReleaseEvent(ev);
    }
    g_prof.wall_ns += std::chrono::duration<double, std::nano>(
        std::chrono::steady_clock::now() - wall_a).count();
    return true;
}

// O GEMV INT8 com o peso JA' RESIDENTE. O `bw`/`bes` vieram do warmup; o que
// esta funcao faz e' o que `matmul_device_int8` faz DEPOIS de subir o peso.
//
// Existe separada porque `matmul_device` — o caminho do `run_layer` — nao
// recebe ponteiro de host: re-subir o byte por token anularia o ganho. O
// `matmul_device_int8` continua sendo a porta publica (sobe + roda), e esta e'
// a interna (so' roda).
//
// `A` e `C` sao do host, como em `matmul_device`: o decode escreve uma linha
// de ativacao e le uma linha de saida. O que nao atravessa duas vezes e' W.
void ForwardGpu::lanca_gemv_int8_tag(void* bw_v, void* bes_v, const float* A,
                                     int out_dim, int in_dim,
                                     const float* bias, float* C,
                                     size_t a_bytes, size_t c_bytes) {
    if (!impl_ || impl_->k_gemv_int8 == nullptr)
        throw std::runtime_error("ForwardGpu: kernel int8 indisponivel");
    // O cabecalho esconde o OpenCL (`void*`); aqui o tipo existe.
    cl_mem bw = static_cast<cl_mem>(bw_v);
    cl_mem bes = static_cast<cl_mem>(bes_v);
    cl_int err = CL_SUCCESS;

    // ── A, C E BIAS: OS MESMOS BUFFERS DE SCRATCH DO CAMINHO FLOAT ─────
    //
    // Compartilhar com `matmul_device` e' deliberado: as duas rotas nunca
    // rodam ao mesmo tempo (uma tag e' int8 OU float), e um conjunto de
    // scratch a mais seria VRAM a menos para o KV.
    if (impl_->a_cap < a_bytes) {
        if (impl_->ba) g_api->clReleaseMemObject(impl_->ba);
        impl_->ba = g_api->clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY, a_bytes,
                                          nullptr, &err);
        if (err != CL_SUCCESS)
            throw std::runtime_error("ForwardGpu: buffer A (int8) falhou");
        impl_->a_cap = a_bytes;
    }
    if (impl_->c_cap < c_bytes) {
        if (impl_->bc) g_api->clReleaseMemObject(impl_->bc);
        impl_->bc = g_api->clCreateBuffer(impl_->ctx, CL_MEM_WRITE_ONLY, c_bytes,
                                          nullptr, &err);
        if (err != CL_SUCCESS)
            throw std::runtime_error("ForwardGpu: buffer C (int8) falhou");
        impl_->c_cap = c_bytes;
    }
    if (bias) {
        if (impl_->bias_cap < (size_t)out_dim * sizeof(float) || impl_->bb == nullptr) {
            if (impl_->bb) g_api->clReleaseMemObject(impl_->bb);
            impl_->bb = g_api->clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY,
                                              (size_t)out_dim * sizeof(float),
                                              nullptr, &err);
            if (err != CL_SUCCESS)
                throw std::runtime_error("ForwardGpu: buffer bias (int8) falhou");
            impl_->bias_cap = (size_t)out_dim * sizeof(float);
        }
        g_api->clEnqueueWriteBuffer(impl_->q, impl_->bb, CL_TRUE, 0,
                                    (size_t)out_dim * sizeof(float), bias, 0,
                                    nullptr, nullptr);
    } else if (impl_->bb == nullptr) {
        float zero = 0.0f;
        impl_->bb = g_api->clCreateBuffer(impl_->ctx,
                                          CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                          sizeof(float), &zero, &err);
        if (err != CL_SUCCESS)
            throw std::runtime_error("ForwardGpu: buffer bias (int8) falhou");
        impl_->bias_cap = sizeof(float);
    }

    // Bloqueante, pelo mesmo motivo medido em `matmul_device`: `CL_FALSE` aqui
    // deixou o decode 2,4x mais lento (§ da escrita de A).
    g_api->clEnqueueWriteBuffer(impl_->q, impl_->ba, CL_TRUE, 0, a_bytes, A, 0,
                                nullptr, nullptr);

    int has_bias = bias ? 1 : 0;
    struct Arg { cl_uint idx; size_t sz; const void* p; };
    const Arg args[] = {
        {0, sizeof(cl_mem), &impl_->ba},
        {1, sizeof(cl_mem), &bw},
        {2, sizeof(cl_mem), &bes},
        {3, sizeof(cl_mem), &impl_->bb},
        {4, sizeof(cl_mem), &impl_->bc},
        {5, sizeof(int), &in_dim},
        {6, sizeof(int), &out_dim},
        {7, sizeof(int), &has_bias},
    };
    for (const auto& a : args) {
        err = g_api->clSetKernelArg(impl_->k_gemv_int8, a.idx, a.sz, a.p);
        if (err != CL_SUCCESS)
            throw std::runtime_error("ForwardGpu: clSetKernelArg int8(" +
                                     std::to_string(a.idx) + ") falhou (" +
                                     std::to_string(err) + ")");
    }
    const size_t kGemvWg = 64;
    const size_t gsz[1] = {(size_t)out_dim * kGemvWg};
    const size_t lsz[1] = {kGemvWg};
    cl_event ev = nullptr;
    const bool prof = g_api->clGetEventProfilingInfo && g_prof.on;
    err = g_api->clEnqueueNDRangeKernel(impl_->q, impl_->k_gemv_int8, 1, nullptr,
                                        gsz, lsz, 0, nullptr, prof ? &ev : nullptr);
    if (err != CL_SUCCESS)
        throw std::runtime_error("ForwardGpu: enqueue int8 falhou (" +
                                 std::to_string(err) + ") out=" +
                                 std::to_string(out_dim) + " in=" +
                                 std::to_string(in_dim));
    err = g_api->clEnqueueReadBuffer(impl_->q, impl_->bc, CL_TRUE, 0, c_bytes, C,
                                     0, nullptr, nullptr);
    if (err != CL_SUCCESS)
        throw std::runtime_error("ForwardGpu: leitura int8 falhou (" +
                                 std::to_string(err) + ")");
    if (prof && ev) {
        cl_ulong t0 = 0, t1 = 0;
        if (g_api->clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START,
                                           sizeof(t0), &t0, nullptr) == CL_SUCCESS &&
            g_api->clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END,
                                           sizeof(t1), &t1, nullptr) == CL_SUCCESS) {
            g_prof.kernel_ns += (double)(t1 - t0);
            g_prof.kernels += 1;
            g_prof.out_elems += (double)out_dim;
        }
    }
    if (ev && g_api->clReleaseEvent) g_api->clReleaseEvent(ev);
}

// ── O PREFILL DO PESO INT8 (2026-12-11) ──────────────────────────────────
//
// O gemeo de `lanca_gemv_int8_tag` para `seq > 1`, e a razao de ele existir
// esta' escrita por extenso acima de `gemm_bias_int8`: o `.wnxf` em modo
// `device` subia o byte para `tagged_q8` e o prefill procurava em `tagged`.
//
// A estrutura e' a mesma do gemv de proposito — os buffers de scratch sao
// compartilhados (`ba`, `bc`, `bb`), e a fila e' in-order, entao o que separa
// os dois e' so' qual kernel e' enfileirado. Duplicar a alocacao criaria dois
// conjuntos de scratch que nunca rodam juntos e sempre custam VRAM.
void ForwardGpu::lanca_gemm_int8_tag(void* bw_v, void* bes_v, const float* A,
                                     int seq, int out_dim, int in_dim,
                                     const float* bias, float* C,
                                     size_t a_bytes, size_t c_bytes) {
    if (!impl_ || impl_->k_gemm_int8 == nullptr)
        throw std::runtime_error("ForwardGpu: kernel GEMM int8 indisponivel");
    cl_mem bw = static_cast<cl_mem>(bw_v);
    cl_mem bes = static_cast<cl_mem>(bes_v);
    cl_int err = CL_SUCCESS;

    if (impl_->a_cap < a_bytes) {
        if (impl_->ba) g_api->clReleaseMemObject(impl_->ba);
        impl_->ba = g_api->clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY, a_bytes,
                                          nullptr, &err);
        if (err != CL_SUCCESS)
            throw std::runtime_error("ForwardGpu: buffer A (gemm int8) falhou");
        impl_->a_cap = a_bytes;
    }
    if (impl_->c_cap < c_bytes) {
        if (impl_->bc) g_api->clReleaseMemObject(impl_->bc);
        impl_->bc = g_api->clCreateBuffer(impl_->ctx, CL_MEM_WRITE_ONLY, c_bytes,
                                          nullptr, &err);
        if (err != CL_SUCCESS)
            throw std::runtime_error("ForwardGpu: buffer C (gemm int8) falhou");
        impl_->c_cap = c_bytes;
    }
    if (bias) {
        if (impl_->bias_cap < (size_t)out_dim * sizeof(float) || impl_->bb == nullptr) {
            if (impl_->bb) g_api->clReleaseMemObject(impl_->bb);
            impl_->bb = g_api->clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY,
                                              (size_t)out_dim * sizeof(float),
                                              nullptr, &err);
            if (err != CL_SUCCESS)
                throw std::runtime_error("ForwardGpu: buffer bias (gemm int8) falhou");
            impl_->bias_cap = (size_t)out_dim * sizeof(float);
        }
        g_api->clEnqueueWriteBuffer(impl_->q, impl_->bb, CL_TRUE, 0,
                                    (size_t)out_dim * sizeof(float), bias, 0,
                                    nullptr, nullptr);
    } else if (impl_->bb == nullptr) {
        float zero = 0.0f;
        impl_->bb = g_api->clCreateBuffer(impl_->ctx,
                                          CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                          sizeof(float), &zero, &err);
        if (err != CL_SUCCESS)
            throw std::runtime_error("ForwardGpu: buffer bias (gemm int8) falhou");
        impl_->bias_cap = sizeof(float);
    }

    g_api->clEnqueueWriteBuffer(impl_->q, impl_->ba, CL_TRUE, 0, a_bytes, A, 0,
                                nullptr, nullptr);

    const int has_bias = bias ? 1 : 0;
    const int tile_m = 128;   // ver a nota de `tile_m` no caminho float
    struct Arg { cl_uint idx; size_t sz; const void* p; };
    const Arg args[] = {
        {0, sizeof(cl_mem), &impl_->ba},
        {1, sizeof(cl_mem), &bw},
        {2, sizeof(cl_mem), &bes},
        {3, sizeof(cl_mem), &impl_->bb},
        {4, sizeof(cl_mem), &impl_->bc},
        {5, sizeof(int), &seq},
        {6, sizeof(int), &in_dim},
        {7, sizeof(int), &out_dim},
        {8, sizeof(int), &has_bias},
        {9, sizeof(int), &tile_m},
    };
    for (const auto& a : args) {
        err = g_api->clSetKernelArg(impl_->k_gemm_int8, a.idx, a.sz, a.p);
        if (err != CL_SUCCESS)
            throw std::runtime_error("ForwardGpu: clSetKernelArg gemm int8(" +
                                     std::to_string(a.idx) + ") falhou (" +
                                     std::to_string(err) + ")");
    }
    const size_t lws[2] = {(size_t)TSB, (size_t)TSB};
    const size_t gsz[2] = {((size_t)out_dim + (size_t)kGemmTsN - 1) / (size_t)kGemmTsN * (size_t)TSB,
                           ((size_t)seq + (size_t)tile_m - 1) / (size_t)tile_m * (size_t)TSB};
    cl_event ev = nullptr;
    const bool prof = g_api->clGetEventProfilingInfo && g_prof.on;
    err = g_api->clEnqueueNDRangeKernel(impl_->q, impl_->k_gemm_int8, 2, nullptr,
                                        gsz, lws, 0, nullptr, prof ? &ev : nullptr);
    if (err != CL_SUCCESS)
        throw std::runtime_error("ForwardGpu: enqueue gemm int8 falhou (" +
                                 std::to_string(err) + ") out=" +
                                 std::to_string(out_dim) + " in=" +
                                 std::to_string(in_dim) + " seq=" +
                                 std::to_string(seq));
    err = g_api->clEnqueueReadBuffer(impl_->q, impl_->bc, CL_TRUE, 0, c_bytes, C,
                                     0, nullptr, nullptr);
    if (err != CL_SUCCESS)
        throw std::runtime_error("ForwardGpu: leitura gemm int8 falhou (" +
                                 std::to_string(err) + ")");
    if (prof && ev) {
        cl_ulong t0 = 0, t1 = 0;
        if (g_api->clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START,
                                           sizeof(t0), &t0, nullptr) == CL_SUCCESS &&
            g_api->clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END,
                                           sizeof(t1), &t1, nullptr) == CL_SUCCESS) {
            g_prof.kernel_ns += (double)(t1 - t0);
            g_prof.kernels += 1;
            g_prof.out_elems += (double)seq * (double)out_dim;
        }
    }
    if (ev && g_api->clReleaseEvent) g_api->clReleaseEvent(ev);
}

void ForwardGpu::matmul(const float* A, int seq,
                        const float* W, int out_dim, int in_dim,
                        const float* bias, float* C,
                        const char* tag) {
    const size_t a_bytes = (size_t)seq * in_dim * sizeof(float);
    const size_t c_bytes = (size_t)seq * out_dim * sizeof(float);
    cl_int err = CL_SUCCESS;

    // Weights are resident: uploaded once per (pointer, size) for the life of
    // the engine. This is the fix for the measured per-call overhead — see the
    // note in Impl::weight_buffer.
    cl_mem bw = impl_->weight_buffer(W, (size_t)out_dim * in_dim, tag);

    // Activation and output buffers are reallocated only when the shape grows.
    // They are pure scratch, so a WRITE_ONLY buffer reused across calls needs
    // no copy-in.
    if (impl_->a_cap < a_bytes) {
        if (impl_->ba) g_api->clReleaseMemObject(impl_->ba);
        impl_->ba = g_api->clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY, a_bytes, nullptr, &err);
        if (err != CL_SUCCESS) throw std::runtime_error("ForwardGpu: buffer A failed");
        impl_->a_cap = a_bytes;
    }
    if (impl_->c_cap < c_bytes) {
        if (impl_->bc) g_api->clReleaseMemObject(impl_->bc);
        impl_->bc = g_api->clCreateBuffer(impl_->ctx, CL_MEM_WRITE_ONLY, c_bytes, nullptr, &err);
        if (err != CL_SUCCESS) throw std::runtime_error("ForwardGpu: buffer C failed");
        impl_->c_cap = c_bytes;
    }

    int has_bias = bias ? 1 : 0;
    //
    // BIAS BUFFER SIZE (bug fixed 2026-10-22). This allocated `sizeof(float)` —
    // FOUR bytes — while passing CL_MEM_COPY_HOST_PTR with a pointer to the
    // caller's bias[out_dim] array. Only bias[0] was copied; the kernel then
    // read bias[o] for o up to out_dim, past the end of the buffer.
    //
    // Measured: the first three projections (Q/K/V, all with bias) had
    // max_rel_err of 9.19, 1.26 and 8.25; the fourth (o_proj, no bias) had
    // 1.07e-05. That asymmetry is what a truncated bias buffer looks like — it
    // produced a perplexity 1,022,696x the CPU value.
    if (bias) {
        if (impl_->bias_cap < (size_t)out_dim * sizeof(float) || impl_->bb == nullptr) {
            if (impl_->bb) g_api->clReleaseMemObject(impl_->bb);
            impl_->bb = g_api->clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY,
                                              (size_t)out_dim * sizeof(float), nullptr, &err);
            if (err != CL_SUCCESS) throw std::runtime_error("ForwardGpu: buffer bias failed");
            impl_->bias_cap = (size_t)out_dim * sizeof(float);
        }
        g_api->clEnqueueWriteBuffer(impl_->q, impl_->bb, CL_TRUE, 0,
                                    (size_t)out_dim * sizeof(float), bias, 0, nullptr, nullptr);
    } else if (impl_->bb == nullptr) {
        float zero = 0.0f;
        impl_->bb = g_api->clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                          sizeof(float), &zero, &err);
        if (err != CL_SUCCESS) throw std::runtime_error("ForwardGpu: buffer bias failed");
        impl_->bias_cap = sizeof(float);
    }

    // ── Non-blocking transfers ─────────────────────────────────────────────
    //
    // These were CL_TRUE (blocking) for both the write of A and the read of C.
    // Each blocking transfer is a full host<->device round-trip plus a driver
    // sync, and a decode step issues 7 projections x 28 layers = 196 of them.
    // Measured on Qwen2.5-7B: 0.59 s per decoded token, 1.7 tok/s.
    //
    // Neither transfer needs to block. The write is consumed by the kernel
    // that is queued immediately after it on the SAME in-order queue, so
    // ordering already guarantees the data is there; the read is followed by
    // clFinish, which is the only synchronisation the caller actually needs.
    //
    // Correctness is unchanged because this is one in-order command queue:
    // commands complete in submission order. An out-of-order queue would need
    // explicit events, and there is none here.
    // BLOCKING, e isso não é conservadorismo: com CL_FALSE o drive lê `A` de
    // forma assíncrona DEPOIS que a função retorna, e `A` é um std::vector
    // temporário do chamador que pode ser liberado antes. Medido: sequências
    // crescentes (n=2 -> 4 -> 13) divergiam a partir de n=4 enquanto
    // decrescentes funcionavam — o padrão exato de leitura de memória já
    // liberada. A ordem de comando da fila não protege o buffer do HOST; só
    // protege os cl_mem.
    //
    // O ganho da escrita não-bloqueante era zero de qualquer forma: medido
    // 0,592 -> 0,612 s/token ao torná-la assíncrona, dentro do ruído.
    g_api->clEnqueueWriteBuffer(impl_->q, impl_->ba, CL_TRUE, 0, a_bytes, A,
                                0, nullptr, nullptr);

    cl_mem ba = impl_->ba, bb = impl_->bb, bc = impl_->bc;
    const bool is_bf16 = impl_->last_bf16 != 0;
    cl_kernel kern = is_bf16 ? impl_->k_gemm_bf16 : impl_->k_gemm;
    g_api->clSetKernelArg(kern, 0, sizeof(cl_mem), &ba);
    g_api->clSetKernelArg(kern, 1, sizeof(cl_mem), &bw);
    g_api->clSetKernelArg(kern, 2, sizeof(cl_mem), &bb);
    g_api->clSetKernelArg(kern, 3, sizeof(cl_mem), &bc);
    g_api->clSetKernelArg(kern, 4, sizeof(int), &seq);
    g_api->clSetKernelArg(kern, 5, sizeof(int), &in_dim);
    g_api->clSetKernelArg(kern, 6, sizeof(int), &out_dim);
    g_api->clSetKernelArg(kern, 7, sizeof(int), &has_bias);
    // O MESMO nono argumento: `matmul()` lanca o MESMO `gemm_bias`.
    // Mesmo teto de 128 do `matmul_device`: o work-group cobre 16×8 = 128
    // linhas, e acima disso metade do tile não é calculada. Ver a nota lá.
    /* ── tile_m É SEMPRE 128: O `64` CUSTAVA 48% ──────────────────────
         *
         * O kernel cobre 16 threads (lws y) x TMR=8 linhas = 128 linhas
         * por work-group, independente de `tile_m`. Com `tile_m=64`, o
         * grupo avançava de 64 em 64 e cada metade do tile era calculada
         * duas vezes, com os mesmos 12,4 KB de `__local` por grupo.
         *
         * MEDIDO 2026-11-30, lm_head, seq=128:
         *   tile_m=64    39,79 ms
         *   tile_m=128   26,96 ms   (1,48x)
         *
         * Em seq=64 os dois dão o mesmo: o trabalho excedente é o mesmo
         * recheio. `tile_m` só precisa ser MÚLTIPLO de 128 para o último
         * tile não ficar sub-coberto. */
        const int tile_m = 128;
    { const cl_int e4 = g_api->clSetKernelArg(kern, 8, sizeof(int), &tile_m);
      if (e4 != CL_SUCCESS) throw std::runtime_error("tile_m arg (matmul) failed"); }
    const size_t lws[2] = {(size_t)TSB, (size_t)TSB};
    const size_t gsz[2] = {((size_t)out_dim + (kGemmTsN - 1)) / kGemmTsN * TSB,
                           ((size_t)seq + (size_t)tile_m - 1) / (size_t)tile_m * TSB};
    err = g_api->clEnqueueNDRangeKernel(impl_->q, kern, 2, nullptr, gsz, lws,
                                        0, nullptr, nullptr);
    if (err != CL_SUCCESS)
        throw std::runtime_error("ForwardGpu: enqueue failed (" + std::to_string(err) + ")");
    g_api->clEnqueueReadBuffer(impl_->q, bc, CL_FALSE, 0, c_bytes, C, 0, nullptr, nullptr);
    g_api->clFinish(impl_->q);   // the one sync this call needs

    // SANITY (opt-in): compare the first few GPU outputs against a scalar
    // reference. A wrong GEMM produces garbage that looks like a wrong kernel
    // argument order until you print both sides. Set WINNEX_GPU_DEBUG=1.
    if (std::getenv("WINNEX_GPU_DEBUG")) {
        static int calls = 0;
        if (calls++ < 4) {
            double max_rel = 0.0;
            int bad = -1;
            for (int t = 0; t < seq && t < 2; ++t) {
                for (int o = 0; o < out_dim && o < 16; ++o) {
                    double ref = 0.0;
                    for (int i = 0; i < in_dim; ++i)
                        ref += (double)A[(size_t)t * in_dim + i] * (double)W[(size_t)o * in_dim + i];
                    if (bias) ref += bias[o];
                    const double got = C[(size_t)t * out_dim + o];
                    const double rel = std::fabs(got - ref) / (std::fabs(ref) + 1e-6);
                    if (rel > max_rel) { max_rel = rel; bad = o; }
                }
            }
            std::fprintf(stderr, "[gpu] seq=%d in=%d out=%d max_rel_err=%.3e (o=%d)\n",
                         seq, in_dim, out_dim, max_rel, bad);
        }
    }
}

} // namespace winnex_nano
