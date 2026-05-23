#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include "utils.h"

// warp reduce 工具（所有版本共用）
__device__ __forceinline__ float warp_reduce_max(float val) {
    constexpr unsigned FULL_MASK = 0xffffffff;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(FULL_MASK, val, offset));
    }
    val = __shfl_sync(FULL_MASK, val, 0);
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    constexpr unsigned FULL_MASK = 0xffffffff;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(FULL_MASK, val, offset);
    }
    val = __shfl_sync(FULL_MASK, val, 0);
    return val;
}

// 辅助函数：Block 级别的 Max 规约
__device__ __forceinline__ float block_reduce_max(float val, float* shared_max) {
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    // 1. Warp 内部规约
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }

    if (lane == 0) shared_max[wid] = val;
    __syncthreads();

    // 2. 最后一个 Warp 对各 Warp 结果规约
    val = (threadIdx.x < blockDim.x / 32) ? shared_max[lane] : 0.f;
    if (wid == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
        }
    }
    return val;
}

// 辅助函数：Block 级别的 Sum 规约
__device__ __forceinline__ float block_reduce_sum(float val, float* shared_sum) {
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }

    if (lane == 0) shared_sum[wid] = val;
    __syncthreads();

    val = (threadIdx.x < blockDim.x / 32) ? shared_sum[lane] : 0.0f;
    if (wid == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
    }
    return val;
}

// ================================================================
// FlashAttention 函数声明
// 输入：Q[seq_len, head_dim], K[seq_len, head_dim], V[seq_len, head_dim]
// 输出：O[seq_len, head_dim]
// 均为 FP16，row_major
// ================================================================

void flash_attn_v1_naive(
    const __half* Q,
    const __half* K,
    const __half* V,
    __half*       O,
    int seq_len,
    int head_dim
);

// v2：online softmax + smem tiling，O(N) HBM 访问
void flash_attn_v2_tiled(
    const __half* Q,
    const __half* K,
    const __half* V,
    __half*       O,
    int seq_len,
    int head_dim);

// v3：MMA PTX 替代 FP32 计算
void flash_attn_v3_mma(
    const __half* Q,
    const __half* K,
    const __half* V,
    __half*       O,
    int seq_len,
    int head_dim);

// v4：Multi-Head + Causal Mask + 可变 head_dim
// Q/K/V/O: [batch, num_heads, seq_len, head_dim]
void flash_attn_v4_full(
    const __half* Q, const __half* K, const __half* V,
    __half* O,
    int batch_size, int num_heads,
    int seq_len,    int head_dim,
    bool causal);