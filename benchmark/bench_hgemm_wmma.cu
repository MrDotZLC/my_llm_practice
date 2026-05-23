// benchmark/bench_hgemm_wmma.cu
#include "gemm.h"
#include "benchmark.h"
#include "utils.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <vector>
#include <cstdio>
#include <cmath>
#include <string>

// ================================================================
// 工具函数
// ================================================================

static void cpu_sgemm_ref(
    const float* A, const float* B, float* C,
    int M, int N, int K)
{
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            float acc = 0.f;
            for (int k = 0; k < K; k++)
                acc += A[m * K + k] * B[k * N + n];
            C[m * N + n] = acc;
        }
}

static bool verify(
    const float* gpu_result,
    const float* cpu_ref,
    int M, int N, int K,
    const std::string& name)
{
    // FP16 输入累加误差上界：K * eps_fp16，放宽 8 倍余量
    float tol = (float)K * (1.f / 1024.f) * 8.f;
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
// 单规模 benchmark
// ================================================================
static void bench_one_size(cublasHandle_t handle, int M, int N, int K) {

    printf("\n========================================\n");
    printf(" M=%d  N=%d  K=%d\n", M, N, K);
    printf("========================================\n");

    const double flops = 2.0 * M * N * K;

    // ---- 分配 device 内存 ----
    __half *dA_fp16, *dB_fp16, *dC_fp16;
    float  *dC_wmma;

    CUDA_CHECK(cudaMalloc(&dA_fp16, M * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dB_fp16, K * N * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dC_fp16, M * N * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dC_wmma, M * N * sizeof(float)));

    // ---- 初始化 host 数据 ----
    std::vector<float> hA(M * K), hB(K * N);
    std::vector<float> hC_cpu(M * N, 0.f);
    std::vector<float> hC_gpu(M * N, 0.f);

    for (auto& v : hA) v = (float)rand() / RAND_MAX - 0.5f;
    for (auto& v : hB) v = (float)rand() / RAND_MAX - 0.5f;

    std::vector<__half> hA_fp16(M * K), hB_fp16(K * N);
    for (int i = 0; i < M * K; i++) hA_fp16[i] = __float2half(hA[i]);
    for (int i = 0; i < K * N; i++) hB_fp16[i] = __float2half(hB[i]);

    CUDA_CHECK(cudaMemcpy(dA_fp16, hA_fp16.data(), M * K * sizeof(__half),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB_fp16, hB_fp16.data(), K * N * sizeof(__half),
                          cudaMemcpyHostToDevice));

    // ---- CPU 参考 ----
    const bool do_verify = (M <= 512 && N <= 512 && K <= 512);
    if (do_verify) {
        printf("  [verify] running CPU reference...\n");
        cpu_sgemm_ref(hA.data(), hB.data(), hC_cpu.data(), M, N, K);
    } else {
        printf("  [verify] skipped (matrix too large)\n");
    }

    std::vector<BenchResult> results;

    // ================================================================
    // baseline：cuBLAS FP16 Tensor Core
    // ================================================================
    float cublas_fp16_ms = 0.f;
    {
        CUDA_CHECK(cudaMemset(dC_fp16, 0, M * N * sizeof(__half)));
        BenchConfig cfg;
        cfg.warmup_iters = 10;
        cfg.bench_iters  = 100;
        cfg.flops        = flops;
        auto r = run_bench("cuBLAS_fp16",
                           [&]() {
                               cublas_hgemm_fp16(handle,
                                                dA_fp16, dB_fp16, dC_fp16,
                                                M, N, K);
                           }, cfg, 0.f);
        cublas_fp16_ms = r.latency_ms;
        r.vs_baseline  = 1.0f;
        results.push_back(r);
    }

    // ================================================================
    // WMMA benchmark 宏
    // ================================================================
#define RUN_BENCH_WMMA(label, kernel_fn, reset_fn)                        \
    do {                                                                    \
        reset_fn;                                                           \
        BenchConfig cfg;                                                    \
        cfg.warmup_iters = 10;                                              \
        cfg.bench_iters  = 100;                                             \
        cfg.flops        = flops;                                           \
        auto result = run_bench(label, [&]() { kernel_fn; }, cfg,          \
                                cublas_fp16_ms);                            \
        results.push_back(result);                                          \
        if (do_verify) {                                                    \
            CUDA_CHECK(cudaMemcpy(hC_gpu.data(), dC_wmma,                  \
                                  M * N * sizeof(float),                    \
                                  cudaMemcpyDeviceToHost));                 \
            verify(hC_gpu.data(), hC_cpu.data(), M, N, K, label);          \
        }                                                                   \
    } while (0)

    // ================================================================
    // WMMA 系列
    // ================================================================
    RUN_BENCH_WMMA(
        "wmma_hgemm_v1_naive",
        wmma_hgemm_v1_naive(dA_fp16, dB_fp16, dC_wmma, M, N, K),
        CUDA_CHECK(cudaMemset(dC_wmma, 0, M * N * sizeof(float)))
    );

    // wmma_hgemm_v2_smem
    RUN_BENCH_WMMA(
        "wmma_hgemm_v2_smem",
        wmma_hgemm_v2_smem(dA_fp16, dB_fp16, dC_wmma, M, N, K),
        CUDA_CHECK(cudaMemset(dC_wmma, 0, M * N * sizeof(float)))
    );
    // wmma_hgemm_v3_coarsen
    RUN_BENCH_WMMA(
        "wmma_hgemm_v3_coarsen",
        wmma_hgemm_v3_coarsen(dA_fp16, dB_fp16, dC_wmma, M, N, K),
        CUDA_CHECK(cudaMemset(dC_wmma, 0, M * N * sizeof(float)))
    );
    // wmma_v4_double_buf
    RUN_BENCH_WMMA(
        "wmma_hgemm_v4_double_buf",
        wmma_hgemm_v4_double_buf(dA_fp16, dB_fp16, dC_wmma, M, N, K),
        CUDA_CHECK(cudaMemset(dC_wmma, 0, M * N * sizeof(float)))
    );

    // ================================================================
    // 输出 & CSV
    // ================================================================
    print_table(results);

    FILE* fp = fopen(PROJECT_ROOT_DIR "/results/hgemm_wmma_bench.csv", "a");
    if (fp) {
        for (auto& r : results)
            fprintf(fp, "%d,%d,%d,%s,%.4f,%.4f,%.4f,%.4f\n",
                    M, N, K,
                    r.name.c_str(),
                    r.latency_ms,
                    r.tflops,
                    r.bandwidth_gb_s,
                    r.vs_baseline);
        fclose(fp);
    }

    // ---- 释放 ----
    CUDA_CHECK(cudaFree(dA_fp16));
    CUDA_CHECK(cudaFree(dB_fp16));
    CUDA_CHECK(cudaFree(dC_fp16));
    CUDA_CHECK(cudaFree(dC_wmma));

#undef RUN_BENCH_WMMA
}

// ================================================================
// main
// ================================================================
int main() {
    FILE* fp = fopen(PROJECT_ROOT_DIR "/results/hgemm_wmma_bench.csv", "w");
    if (fp) {
        fprintf(fp, "M,N,K,kernel,latency_ms,tflops,bandwidth_gb_s,vs_cublas_fp16\n");
        fclose(fp);
    }

    cublasHandle_t handle;
    cublasCreate(&handle);
    cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH);

    std::vector<int> sizes = {
                              256,
                              512, 
                            //   4096, 
                              2048, 
                              1024 
                              };
    for (int s : sizes)
        bench_one_size(handle, s, s, s);

    cublasDestroy(handle);
    return 0;
}