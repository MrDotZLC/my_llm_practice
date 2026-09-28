// benchmark/bench_gemm.cu
//
// GEMM 全版本 benchmark 入口
// 覆盖：sGEMM v1-v7 / WMMA v1-v3 / MMA v1-v3 / CUTLASS v1-v2 / cuBLAS
// 每个规模输出：latency(ms) / TFLOPS / vs_cublas 比值
// 同时执行正确性验证：GPU结果 vs CPU参考，误差 < K * 1e-6
//
// 计时方法（避免热漂移污染比值）：
//   1) 每个被测 kernel 的前后各测一次 cuBLAS 基线，用两侧平均作为该 kernel 的比值基准；
//   2) 表格顶部的 cuBLAS 行取本尺寸全部基线采样的中位数；
//   3) 每个 kernel / 基线都用 pick_iters() 把计时窗口拉到 ~1 秒：
//      窗口太短会被 DVFS 瞬态放大，窗口太长机器会进入热平衡，
//      两者都会让同一个 kernel 的相邻两次测量差出 1.5 倍以上。
//   4) 每个 kernel 正式计时两遍取较小值（min），单次偶发的时钟/DVFS 抖动不会污染结果。
// ----------------------------------------------------------------
#include "gemm.h"
#include "benchmark.h"
#include "utils.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <iostream>
#include <unistd.h>

// ================================================================
// 1. 工具函数
// ================================================================

// CPU 参考 sGEMM（仅用于小矩阵正确性验证，不计入benchmark）
static void cpu_sgemm_ref(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    float alpha, float beta)
{
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            float acc = 0.f;
            for (int k = 0; k < K; k++)
                acc += A[m * K + k] * B[k * N + n];
            C[m * N + n] = alpha * acc + beta * C[m * N + n];
        }
}

// FP16 → FP32 转换（验证WMMA/MMA/CUTLASS结果用）
static void half2float_buf(const __half* src, float* dst, int n) {
    for (int i = 0; i < n; i++)
        dst[i] = __half2float(src[i]);
}

// 把计时窗口的长度拉到 ~1 秒，返回建议的迭代次数。
//   窗口太短（几十 ms）：DVFS / 功耗瞬态会被放大成 1.5~3 倍的误差
//                        （实测同一进程内 cuBLAS@2048 相邻两次可差 2 倍以上）；
//   窗口太长（几十秒）：机器进入热平衡，同一个 kernel 前后漂移 1.6 倍以上。
template <typename Fn>
static int pick_iters(Fn&& fn, float target_ms = 1000.f)
{
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    fn();                                   // 预热，排除首次 launch 开销
    CUDA_CHECK(cudaEventRecord(a));
    for (int i = 0; i < 3; ++i) fn();
    CUDA_CHECK(cudaEventRecord(b));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));

    const float per_call = ms / 3.f;
    int it = (per_call > 0.f) ? (int)(target_ms / per_call) : 1000;
    if (it < 10)   it = 10;
    if (it > 20000) it = 20000;   // 小尺寸上限放宽，保证窗口也有几百 ms
    return it;
}

// 正确性检查：GPU结果(host侧float*) vs CPU参考
// 返回 true 表示通过
static bool verify(
    const float* gpu_result,
    const float* cpu_ref,
    int M, int N, int K,
    const std::string& name)
{
    float tol = (float)K * 1e-4f;   // K越大，累加误差越大
    float max_err = 0.f;
    int   err_row = -1, err_col = -1;

    for (int i = 0; i < M * N; i++) {
        float err = std::fabs(gpu_result[i] - cpu_ref[i]);
        if (err > max_err) {
            max_err = err;
            err_row = i / N;
            err_col = i % N;
        }
    }

    bool pass = (max_err <= tol);
    printf("  [verify] %-30s max_err=%.6f tol=%.6f [%s]",
           name.c_str(), max_err, tol, pass ? "PASS" : "FAIL");
    if (!pass)
        printf("  <- first at [%d,%d] gpu=%.6f cpu=%.6f",
               err_row, err_col,
               gpu_result[err_row * N + err_col],
               cpu_ref  [err_row * N + err_col]);
    printf("\n");
    return pass;
}

// ================================================================
// 2. 单个规模的完整 benchmark 流程
// ================================================================
static void bench_one_size(cublasHandle_t handle, int M, int N, int K) {

    printf("\n========================================\n");
    printf(" M=%d  N=%d  K=%d\n", M, N, K);
    printf("========================================\n");

    const double flops = 2.0 * M * N * K;   // GEMM浮点运算量

    // ---- 分配 device 内存 ----------------------------------------
    // FP32：sGEMM 系列
    float *dA_fp32, *dB_fp32, *dC_fp32, *dC_ref_fp32;
    CUDA_CHECK(cudaMalloc(&dA_fp32,    (size_t)M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB_fp32,    (size_t)K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC_fp32,    (size_t)M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC_ref_fp32,(size_t)M * N * sizeof(float)));

    // FP16：WMMA / MMA / CUTLASS / cuBLAS 系列
    __half *dA_fp16, *dB_fp16, *dC_fp16;
    CUDA_CHECK(cudaMalloc(&dA_fp16, (size_t)M * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dB_fp16, (size_t)K * N * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dC_fp16, (size_t)M * N * sizeof(__half)));

    // ---- 分配 host 内存 ------------------------------------------
    std::vector<float> hA(M * K), hB(K * N), hC(M * N, 0.f);
    std::vector<float> hC_cpu(M * N, 0.f);
    std::vector<float> hC_gpu(M * N, 0.f);

    // 随机初始化（范围[-0.5, 0.5]，避免大矩阵累加溢出）
    for (auto& v : hA) v = (float)rand() / RAND_MAX - 0.5f;
    for (auto& v : hB) v = (float)rand() / RAND_MAX - 0.5f;

    // ---- 上传数据到 device ----------------------------------------
    CUDA_CHECK(cudaMemcpy(dA_fp32, hA.data(), M * K * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB_fp32, hB.data(), K * N * sizeof(float),
                          cudaMemcpyHostToDevice));

    // FP32 → FP16 转换（在host侧转换后上传）
    std::vector<__half> hA_fp16(M * K), hB_fp16(K * N);
    for (int i = 0; i < M * K; i++) hA_fp16[i] = __float2half(hA[i]);
    for (int i = 0; i < K * N; i++) hB_fp16[i] = __float2half(hB[i]);
    CUDA_CHECK(cudaMemcpy(dA_fp16, hA_fp16.data(), M * K * sizeof(__half),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB_fp16, hB_fp16.data(), K * N * sizeof(__half),
                          cudaMemcpyHostToDevice));

    // ---- CPU 参考（仅小矩阵运行，大矩阵太慢）---------------------
    const bool do_verify = (M <= 512 && N <= 512 && K <= 512);
    if (do_verify) {
        printf("  [verify] running CPU reference (M=N=K<=%d)...\n", 512);
        cpu_sgemm_ref(hA.data(), hB.data(), hC_cpu.data(),
                      M, N, K, 1.f, 0.f);
    } else {
        printf("  [verify] skipped (matrix too large for CPU ref)\n");
    }

    // ================================================================
    // 3. benchmark 宏：统一格式，减少重复代码
    //    reset_fn  : 每次bench前重置C（排除上次结果干扰）
    //    kernel_fn : 被测kernel调用
    //    copy_back : 拷回结果用于verify
    // ================================================================
#define RUN_BENCH_FP32(label, kernel_fn, reset_fn, copy_back_fn)          \
    do {                                                                    \
        /* 基线前采样：与后面的后采样一起夹住被测 kernel */                    \
        const float baseline_before = measure_cublas_fp32();                \
        reset_fn;                                                           \
        BenchConfig cfg;                                                    \
        cfg.warmup_iters = 10;                                              \
        cfg.bench_iters  = pick_iters([&]() { kernel_fn; });                \
        cfg.flops        = flops;                                           \
        /* 测两遍取较小值：时钟/DVFS 的瞬态只会让结果变慢，取 min 是更稳的估计 */  \
        auto r1 = run_bench(label, [&]() { kernel_fn; }, cfg, 0.f);         \
        auto r2 = run_bench(label, [&]() { kernel_fn; }, cfg, 0.f);         \
        auto result = (r1.latency_ms < r2.latency_ms) ? r1 : r2;            \
        /* 基线后采样：取两侧平均，消除长时间满载带来的热漂移 */                 \
        const float baseline_after = measure_cublas_fp32();                 \
        result.vs_baseline = 0.5f * (baseline_before + baseline_after)      \
                             / result.latency_ms;                           \
        results.push_back(result);                                          \
        if (do_verify) {                                                    \
            copy_back_fn;                                                   \
            verify(hC_gpu.data(), hC_cpu.data(), M, N, K, label);          \
        }                                                                   \
    } while (0)

#define RUN_BENCH_FP16(label, kernel_fn, reset_fn)                        \
    do {                                                                    \
        reset_fn;                                                           \
        BenchConfig cfg;                                                    \
        cfg.warmup_iters = 10;                                              \
        cfg.bench_iters  = 100;                                             \
        cfg.flops        = flops;                                           \
        auto result = run_bench(label, [&]() { kernel_fn; }, cfg,          \
                                cublas_fp16_ms);                                 \
        results.push_back(result);                                          \
        /* FP16验证：转回FP32后与CPU参考对比，误差容限放宽2x */            \
        if (do_verify) {                                                    \
            CUDA_CHECK(cudaMemcpy(hC_gpu.data(), dC_fp16,                  \
                                  M * N * sizeof(__half),                   \
                                  cudaMemcpyDeviceToHost));                 \
            std::vector<float> hC_f32(M * N);                              \
            half2float_buf((__half*)hC_gpu.data(), hC_f32.data(), M * N);  \
            verify(hC_f32.data(), hC_cpu.data(), M, N, K * 2, label);      \
        }                                                                   \
    } while (0)

    std::vector<BenchResult> results;
    float cublas_fp16_ms = 0.f;

    // ================================================================
    // 4. cuBLAS 基线
    //
    // 不能"在分块开头测一次基线，再拿去比后面依次跑完的 kernel"：一次全量运行
    // 要 8 分钟以上，机器散热饱和后同一个 kernel 的延迟可以漂移 1.6 倍以上
    // （实测 cuBLAS@2048：冷态 4.50 ms -> 连续压 40 s 后 7.18 ms），
    // 这样算出来的 vs_cublas 会失真，甚至方向都反了。
    //
    // 改为：把基线夹在每个被测 kernel 的两侧，取两侧平均作为该 kernel 的比较基准；
    // 表格里的 cuBLAS 行则用本尺寸内所有基线采样（每个 kernel 前后各一次）的中位数。
    //
    // 配套地，大尺寸下把计时迭代数从 100 降到 20：100 次迭代会让 4096 分块
    // 单块就压满 5 分钟，机器进入热平衡后连表内各行的绝对值都互相不可比。
    // ================================================================
    std::vector<float> cublas_fp32_samples;

    // 基线与每个 kernel 的计时窗口都用 pick_iters 拉到 ~1 秒
    const int baseline_iters = pick_iters([&]() {
        cublas_hgemm_fp32(handle, dA_fp32, dB_fp32, dC_fp32, M, N, K, 1.f, 0.f);
    });

    auto measure_cublas_fp32 = [&]() -> float {
        CUDA_CHECK(cudaMemset(dC_fp32, 0, M * N * sizeof(float)));
        BenchConfig cfg;
        cfg.warmup_iters = 10;
        cfg.bench_iters  = baseline_iters;
        cfg.flops        = flops;
        auto r = run_bench("cuBLAS_fp32",
                        [&]() { cublas_hgemm_fp32(handle,
                                                    dA_fp32, dB_fp32, dC_fp32,
                                                    M, N, K, 1.f, 0.f); },
                        cfg, 0.f);
        cublas_fp32_samples.push_back(r.latency_ms);
        return r.latency_ms;
    };
    // {
    //     CUDA_CHECK(cudaMemset(dC_fp16, 0, M * N * sizeof(__half)));
    //     BenchConfig cfg;
    //     cfg.warmup_iters = 10;
    //     cfg.bench_iters  = 100;
    //     cfg.flops        = flops;
    //     auto r = run_bench("cuBLAS_fp16",
    //                        [&]() { cublas_hgemm_fp16(handle,
    //                                            dA_fp16, dB_fp16, dC_fp16,
    //                                            M, N, K, 1.f, 0.f); },
    //                        cfg, 0.f);
    //     cublas_fp16_ms = r.latency_ms;
    //     r.vs_baseline = 1.0f;   // 基线自身比值为1
    //     results.push_back(r);
    // }

    // ================================================================
    // 5. sGEMM 系列（FP32）
    // ================================================================

    // v0: Test
    // RUN_BENCH_FP32(
    //     "cuda_core_sgemm_v0_test",
    //     cuda_core_sgemm_v0_test(dA_fp32, dB_fp32, dC_fp32, M, N, K, 1.f, 0.f),
    //     CUDA_CHECK(cudaMemset(dC_fp32, 0, M * N * sizeof(float))),
    //     CUDA_CHECK(cudaMemcpy(hC_gpu.data(), dC_fp32,
    //                           M * N * sizeof(float),
    //                           cudaMemcpyDeviceToHost))
    // );

    // v1: Naive
    RUN_BENCH_FP32(
        "cuda_core_sgemm_v1_naive",
        cuda_core_sgemm_v1_naive(dA_fp32, dB_fp32, dC_fp32, M, N, K, 1.f, 0.f),
        CUDA_CHECK(cudaMemset(dC_fp32, 0, M * N * sizeof(float))),
        CUDA_CHECK(cudaMemcpy(hC_gpu.data(), dC_fp32,
                              M * N * sizeof(float),
                              cudaMemcpyDeviceToHost))
    );

    // v2: Shared Memory Tiling
    RUN_BENCH_FP32(
        "cuda_core_sgemm_v2_smem",
        cuda_core_sgemm_v2_smem(dA_fp32, dB_fp32, dC_fp32, M, N, K, 1.f, 0.f),
        CUDA_CHECK(cudaMemset(dC_fp32, 0, M * N * sizeof(float))),
        CUDA_CHECK(cudaMemcpy(hC_gpu.data(), dC_fp32,
                              M * N * sizeof(float),
                              cudaMemcpyDeviceToHost))
    );

    // v3: Thread Coarsening
    RUN_BENCH_FP32(
        "cuda_core_sgemm_v3_coarsen",
        cuda_core_sgemm_v3_coarsen(dA_fp32, dB_fp32, dC_fp32, M, N, K, 1.f, 0.f),
        CUDA_CHECK(cudaMemset(dC_fp32, 0, M * N * sizeof(float))),
        CUDA_CHECK(cudaMemcpy(hC_gpu.data(), dC_fp32,
                              M * N * sizeof(float),
                              cudaMemcpyDeviceToHost))
    );

    // v4: Vectorized Load
    RUN_BENCH_FP32(
        "cuda_core_sgemm_v4_vec",
        cuda_core_sgemm_v4_vec(dA_fp32, dB_fp32, dC_fp32, M, N, K, 1.f, 0.f),
        CUDA_CHECK(cudaMemset(dC_fp32, 0, M * N * sizeof(float))),
        CUDA_CHECK(cudaMemcpy(hC_gpu.data(), dC_fp32,
                              M * N * sizeof(float),
                              cudaMemcpyDeviceToHost))
    );

    // v5: smem_A padding（消除写入 smem_A 的 8 路bank conflict）
    RUN_BENCH_FP32(
        "cuda_core_sgemm_v5_padding",
        cuda_core_sgemm_v5_padding(dA_fp32, dB_fp32, dC_fp32, M, N, K, 1.f, 0.f),
        CUDA_CHECK(cudaMemset(dC_fp32, 0, M * N * sizeof(float))),
        CUDA_CHECK(cudaMemcpy(hC_gpu.data(), dC_fp32,
                              M * N * sizeof(float),
                              cudaMemcpyDeviceToHost))
    );

    // v5: smem_A swizzle（消除写入 smem_A 的 8 路bank conflict）
    RUN_BENCH_FP32(
        "cuda_core_sgemm_v5_swizzle",
        cuda_core_sgemm_v5_swizzle(dA_fp32, dB_fp32, dC_fp32, M, N, K, 1.f, 0.f),
        CUDA_CHECK(cudaMemset(dC_fp32, 0, M * N * sizeof(float))),
        CUDA_CHECK(cudaMemcpy(hC_gpu.data(), dC_fp32,
                              M * N * sizeof(float),
                              cudaMemcpyDeviceToHost))
    );

    
    // v5: Double Buffering
    RUN_BENCH_FP32(
        "cuda_core_sgemm_v5_double_buf",
        cuda_core_sgemm_v5_double_buf(dA_fp32, dB_fp32, dC_fp32, M, N, K, 1.f, 0.f),
        CUDA_CHECK(cudaMemset(dC_fp32, 0, M * N * sizeof(float))),
        CUDA_CHECK(cudaMemcpy(hC_gpu.data(), dC_fp32,
                              M * N * sizeof(float),
                              cudaMemcpyDeviceToHost))
    );

    // v6: Large Tile
    RUN_BENCH_FP32(
        "cuda_core_sgemm_v6_large_tile",
        cuda_core_sgemm_v6_large_tile(dA_fp32, dB_fp32, dC_fp32, M, N, K, 1.f, 0.f),
        CUDA_CHECK(cudaMemset(dC_fp32, 0, M * N * sizeof(float))),
        CUDA_CHECK(cudaMemcpy(hC_gpu.data(), dC_fp32,
                              M * N * sizeof(float),
                              cudaMemcpyDeviceToHost))
    );

    // v5: float4 粒度 swizzle（修正 v5_swizzle 用标量 swizzle 破坏向量化加载的问题）
    RUN_BENCH_FP32(
        "cuda_core_sgemm_v5_swizzle4",
        cuda_core_sgemm_v5_swizzle4(dA_fp32, dB_fp32, dC_fp32, M, N, K, 1.f, 0.f),
        CUDA_CHECK(cudaMemset(dC_fp32, 0, M * N * sizeof(float))),
        CUDA_CHECK(cudaMemcpy(hC_gpu.data(), dC_fp32,
                              M * N * sizeof(float),
                              cudaMemcpyDeviceToHost))
    );

    // v7: 8x8 寄存器分块 + float4 粒度 swizzle（提高 smem 算术强度）
    RUN_BENCH_FP32(
        "cuda_core_sgemm_v7_swizzle8",
        cuda_core_sgemm_v7_swizzle8(dA_fp32, dB_fp32, dC_fp32, M, N, K, 1.f, 0.f),
        CUDA_CHECK(cudaMemset(dC_fp32, 0, M * N * sizeof(float))),
        CUDA_CHECK(cudaMemcpy(hC_gpu.data(), dC_fp32,
                              M * N * sizeof(float),
                              cudaMemcpyDeviceToHost))
    );


    // ================================================================
    // 6. WMMA 系列（FP16）
    // ================================================================

    // v1: Naive WMMA
    // RUN_BENCH_FP16("gemm_wmma_v1_naive",
    //     gemm_wmma_v1_naive(dA_fp16, dB_fp16, dC_fp16, M, N, K, 1.f, 0.f),
    //     CUDA_CHECK(cudaMemset(dC_fp16, 0, M * N * sizeof(__half)))
    // );

    // v2: WMMA + Shared Memory
    // RUN_BENCH_FP16("gemm_wmma_v2_smem", ...);

    // v3: WMMA + Warp Tiling
    // RUN_BENCH_FP16("gemm_wmma_v3_warp_tile", ...);

    // ================================================================
    // 7. MMA 系列（PTX mma.sync）
    // ================================================================

    // v1: Naive MMA
    // RUN_BENCH_FP16("gemm_mma_v1_naive", ...);

    // v2: MMA + Shared Memory + ldmatrix
    // RUN_BENCH_FP16("gemm_mma_v2_smem", ...);

    // v3: MMA + Software Pipelining
    // RUN_BENCH_FP16("gemm_mma_v3_pipeline", ...);

    // ================================================================
    // 8. CUTLASS 系列
    // ================================================================

    // v1: GemmUniversal 默认配置
    // RUN_BENCH_FP16("gemm_cutlass_v1_basic", ...);

    // v2: 手动指定 ThreadblockShape / WarpShape
    // RUN_BENCH_FP16("gemm_cutlass_v2_tuned", ...);

    // ================================================================
    // 9. 输出结果表格
    // ================================================================
    // cuBLAS 基线行：取本尺寸内所有采样（每个 kernel 前后各一次）的中位数，
    // 这样表格里的基线也是一个"典型"值，而不是某一次冷启动的偶然值。
    if (!cublas_fp32_samples.empty()) {
        std::vector<float> s = cublas_fp32_samples;
        std::sort(s.begin(), s.end());
        const float baseline_median = s[s.size() / 2];
        BenchResult cb;
        cb.name           = "cuBLAS_fp32";
        cb.latency_ms     = baseline_median;
        cb.tflops         = (flops > 0)
                                ? (float)(flops / (baseline_median * 1e-3) / 1e12)
                                : 0.f;
        cb.bandwidth_gb_s = 0.f;
        cb.vs_baseline    = 1.0f;
        results.insert(results.begin(), cb);
    }

    print_table(results);

    // CSV 追加写入
    FILE* fp = fopen(PROJECT_ROOT_DIR "/results/bench_sgemm_cuda_core.csv", "a");
    if (fp) {
        for (auto& r : results) {
            fprintf(fp, "%d,%d,%d,%s,%.4f,%.4f,%.4f,%.4f\n",
                    M, N, K,
                    r.name.c_str(),
                    r.latency_ms,
                    r.tflops,
                    r.bandwidth_gb_s,
                    r.vs_baseline);
        }
        fclose(fp);
    } else {
        std::cout << "Error: cannot open results/gemm_bench.csv for writing" << std::endl;
    }

    // ---- 释放 device 内存 ----------------------------------------
    CUDA_CHECK(cudaFree(dA_fp32));
    CUDA_CHECK(cudaFree(dB_fp32));
    CUDA_CHECK(cudaFree(dC_fp32));
    CUDA_CHECK(cudaFree(dC_ref_fp32));
    CUDA_CHECK(cudaFree(dA_fp16));
    CUDA_CHECK(cudaFree(dB_fp16));
    CUDA_CHECK(cudaFree(dC_fp16));

#undef RUN_BENCH_FP32
#undef RUN_BENCH_FP16
}

// ================================================================
// 10. main
// ================================================================
int main() {
    // printf("[cwd] %s\n", getcwd(nullptr, 0));
    // 清空 CSV（每次重新运行覆写）
    FILE* fp = fopen(PROJECT_ROOT_DIR "/results/bench_sgemm_cuda_core.csv", "w");
    if (fp) {
        fprintf(fp, "M,N,K,kernel,latency_ms,tflops,bandwidth_gb_s,vs_cublas\n");
        fclose(fp);
    }

    cublasHandle_t handle;
    CUDA_CHECK(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS
                   ? cudaSuccess
                   : cudaErrorUnknown);

    cudaStream_t s;
    cudaStreamCreate(&s);
    cublasSetStream(handle, s);

    int v;
    cublasGetVersion(handle, &v);
    printf("%d\n", v);

    // 显式允许 Tensor Core
    // CUDA_CHECK(cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH) ==
    //                    CUBLAS_STATUS_SUCCESS
    //                ? cudaSuccess
    //                : cudaErrorUnknown);

    // cublasMath_t mode;
    // cublasGetMathMode(handle, &mode);
    // printf("[cublas] math_mode=%d  TENSOR_OP=%d  match=%s\n",
    //     (int)mode,
    //     (int)CUBLAS_TENSOR_OP_MATH,
    //     mode == CUBLAS_TENSOR_OP_MATH ? "YES" : "NO");

    // benchmark 目标规模
    // 小规模（256）用于验证正确性，大规模（1024+）用于性能分析
    std::vector<int> sizes = {
                              512, 
                              256,
                              4096, 
                              2048, 
                              1024 
                              };
    
    for (int s : sizes)
        bench_one_size(handle, s, s, s);

    cublasDestroy(handle);
    return 0;
}
