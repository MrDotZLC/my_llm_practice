// include/gemm.h
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include "utils.h"

// ----------------------------------------------------------------
// 接口约定：
//   Naive / Shared Memory  — FP32
//   WMMA / MMA / CUTLASS   — FP16 输入，FP32 累加，FP16 输出
//   cuBLAS                 — FP16，作为性能基线
//
// 所有指针均为 device 指针，row-major 布局
// C = alpha * A * B + beta * C
// ----------------------------------------------------------------

// FP32 test（测试验证用）
void cuda_core_sgemm_v0_test(
    float*  A, float*  B, float*  C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP32 Naive（正确性验证用）
void cuda_core_sgemm_v1_naive(
    const float*  A, const float*  B, float*  C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP32 Shared Memory Tiling（使用共享内存优化访问）
void cuda_core_sgemm_v2_smem(
    const float*  A, const float*  B, float*  C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP32 Coarsened Tiling（每线程计算4个元素）
void cuda_core_sgemm_v3_coarsen(
    const float*  A, const float*  B, float*  C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP32 Vectorized Coarsened Tiling （使用 float4 向量化访问和计算）
void cuda_core_sgemm_v4_vec(
    const float*  A, const float*  B, float*  C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// // FP32 Warp Tiling（每个 warp 负责固定的输出子块，提升 L1/smem 局部性）
void cuda_core_sgemm_v5_warp(
    const float*  A, const float*  B, float*  C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP32 smem_A padding（消除写入 smem_A 的 8 路bank conflict）
void cuda_core_sgemm_v5_padding(
    const float*  A, const float*  B, float*  C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP32 smem_A swizzle（消除写入 smem_A 的 8 路bank conflict）
void cuda_core_sgemm_v5_swizzle(
    const float*  A, const float*  B, float*  C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP32 double buffering（消除 smem 读取时延）
// 本地环境不支持 cp.async()，依赖发射编译器 LDG 指令，模拟类似效果
void cuda_core_sgemm_v5_double_buf(
    const float*  A, const float*  B, float*  C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP32 large tile（更大的 tile ，提高算术强度）
void cuda_core_sgemm_v6_large_tile(
    const float*  A, const float*  B, float*  C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP32 float4 粒度 swizzle（修正 v5_swizzle 用标量 swizzle 破坏向量化加载的问题）
void cuda_core_sgemm_v5_swizzle4(
    const float*  A, const float*  B, float*  C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP32 8x8 寄存器分块 + float4 粒度 swizzle（大 tile + 更高算术强度）
void cuda_core_sgemm_v7_swizzle8(
    const float*  A, const float*  B, float*  C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);


// FP16 WMMA Naive（Tensor Core，mma fragment API）
void wmma_hgemm_v1_naive(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP16 WMMA smem（shared memory）
void wmma_hgemm_v2_smem(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP16 WMMA warp tile（）
void wmma_hgemm_v3_coarsen(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP16 WMMA double buf（）
void wmma_hgemm_v4_double_buf(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP16 MMA（PTX mma.sync 内联汇编）
void mma_hgemm_v1_naive(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP16 MMA ldmatrix（ldmatrix 优化 smem → register 加载）
void mma_hgemm_v2_ldmatrix(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP16 MMA large tile（使用更大的tile，减少同步次数）
void mma_hgemm_v3_large_tile(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP16 MMA pipeline（流水线隐藏加载时延）
void mma_hgemm_v4_pipeline(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP16 CUTLASS pipeline（等价于 mma_hgemm_v4_pipeline）
void cutlass_hgemm_v1_basic(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP16 CUTLASS customize epilogue（fused bias + activation）
void cutlass_hgemm_v2_epilogue(
    const __half* A, const __half* B, float* C,
    const float* bias,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP16 cuBLAS（性能基线）
void cublas_hgemm_fp16(
    cublasHandle_t handle,
    const __half* A, const __half* B, __half* C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);

// FP32 cuBLAS（性能基线）
void cublas_hgemm_fp32(
    cublasHandle_t handle,
    const float* A, const float* B, float* C,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f);
