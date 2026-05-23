// test_cublas.cu
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <chrono>

int main() {
    cublasHandle_t handle;
    cublasCreate(&handle);
    cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH);

    int M = 512, N = 512, K = 512;
    float *dA, *dB, *dC;
    cudaMalloc(&dA, M*K*sizeof(float));
    cudaMalloc(&dB, K*N*sizeof(float));
    cudaMalloc(&dC, M*N*sizeof(float));

    float alpha = 1.f, beta = 0.f;

    // 预热
    {
        // 分配足够大的 buffer，触发真实 memory 压力
        constexpr int N_WARM = 512;  // 改小，降低功耗
        float *dA, *dB, *dC;
        cudaMalloc(&dA, (size_t)N_WARM * N_WARM * sizeof(float));
        cudaMalloc(&dB, (size_t)N_WARM * N_WARM * sizeof(float));
        cudaMalloc(&dC, (size_t)N_WARM * N_WARM * sizeof(float));
        cudaMemset(dA, 1, N_WARM * N_WARM * sizeof(float));
        cudaMemset(dB, 1, N_WARM * N_WARM * sizeof(float));

        cublasHandle_t h_warm;
        cublasCreate(&h_warm);
        float alpha = 1.f, beta = 0.f;

        // 缩短预热时间，避免热积累
        auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count() < 1.0) {
            cublasGemmEx(h_warm,
                CUBLAS_OP_N, CUBLAS_OP_N, N_WARM, N_WARM, N_WARM,
                &alpha, dB, CUDA_R_32F, N_WARM,
                        dA, CUDA_R_32F, N_WARM,
                &beta,  dC, CUDA_R_32F, N_WARM,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            cudaDeviceSynchronize();  // 每次同步，避免 kernel 堆积
        }
        cudaDeviceSynchronize();
        cublasDestroy(h_warm);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
        printf("[warmup] done\n");
    }

    // 计时
    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (int i = 0; i < 100; i++) {
        cublasGemmEx(handle,
            CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
            &alpha, dB, CUDA_R_32F, N, dA, CUDA_R_32F, K,
            &beta,  dC, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.f;
    cudaEventElapsedTime(&ms, start, stop);
    printf("512x512x512 FP32: %.4f ms avg\n", ms / 100);

    // test_cublas.cu，计时结束后追加
    int clock_mhz = 0;
    cudaDeviceGetAttribute(&clock_mhz, cudaDevAttrClockRate, 0);
    printf("GPU clock (cudaDevAttrClockRate): %d kHz = %.0f MHz\n",
       clock_mhz, clock_mhz / 1000.f);

    double flops = 2.0 * M * N * K;
    printf("TFLOPS: %.4f\n", flops / (ms/100 * 1e-3) / 1e12);

    cublasDestroy(handle);
    return 0;
}