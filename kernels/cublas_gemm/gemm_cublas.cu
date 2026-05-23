// kernels/gemm/gemm_cublas.cu
#include "gemm.h"

void cublas_hgemm_fp16(
    cublasHandle_t handle,
    const __half* A, const __half* B, __half* C,
    int M, int N, int K,
    float alpha, float beta)
{
    // cuBLAS 使用列主序，等价于行主序下计算 C = B^T * A^T
    // 即：cublas接收的参数顺序是 B, A（交换）
    // transa=CUBLAS_OP_N, transb=CUBLAS_OP_N 对应 C = B * A（列主序）
    // 行主序输入 A[M,K], B[K,N] → 列主序视角下 A是[K,M]，B是[N,K]
    // 所以调用：C(列主序)[N,M] = B(列主序)[N,K] * A(列主序)[K,M]
    cublasStatus_t stat = cublasGemmEx(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,                         // 注意：N在前，M在后
        &alpha,
        B, CUDA_R_16F, N,                // B 作为左矩阵
        A, CUDA_R_16F, K,                // A 作为右矩阵
        &beta,
        C, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F_FAST_16F,     // FP32累加
        CUBLAS_GEMM_DEFAULT              // 自动选择Tensor Core路径
    );

    if (stat != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[gemm_cublas] cublasGemmEx failed: %d\n", stat);
        exit(EXIT_FAILURE);
    }
}

void cublas_hgemm_fp32(
    cublasHandle_t handle,
    const float* A, const float* B, float* C,
    int M, int N, int K,
    float alpha, float beta)
{
    // 列主序等价变换：行主序 C[M,N] = A[M,K] * B[K,N]
    // → cublas 列主序：C[N,M] = B[N,K] * A[K,M]
    cublasStatus_t stat = cublasSgemm(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, N,
        A, K,
        &beta,
        C, N
    );

    if (stat != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[gemm_cublas_fp32] cublasGemmEx failed: %d\n", stat);
        exit(EXIT_FAILURE);
    }
}

// void cublas_hgemm_fp32(
//     cublasHandle_t handle,
//     const float* A, const float* B, float* C,
//     int M, int N, int K,
//     float alpha, float beta)
// {
//     // 列主序等价变换：行主序 C[M,N] = A[M,K] * B[K,N]
//     // → cublas 列主序：C[N,M] = B[N,K] * A[K,M]
//     cublasStatus_t stat = cublasGemmEx(
//         handle,
//         CUBLAS_OP_N, CUBLAS_OP_N,
//         N, M, K,
//         &alpha,
//         B, CUDA_R_32F, N,
//         A, CUDA_R_32F, K,
//         &beta,
//         C, CUDA_R_32F, N,
//         CUBLAS_COMPUTE_32F,          // 纯 FP32，不降精度
//         CUBLAS_GEMM_DEFAULT
//     );

//     if (stat != CUBLAS_STATUS_SUCCESS) {
//         fprintf(stderr, "[gemm_cublas_fp32] cublasGemmEx failed: %d\n", stat);
//         exit(EXIT_FAILURE);
//     }
// }