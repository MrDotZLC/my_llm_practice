#include "attention.h"

// FlashAttention v1：标准 Attention，无 tiling
// 每个 block 处理一行 Q，完整计算 softmax(Q*K^T)*V
// 内存访问模式：O(N²)，所有 K/V 全部加载到 Global Memory

// 计算流程：
// 1. S[i][j] = Q[i] · K[j] / sqrt(d)   QK^T
// 2. P[i][j] = softmax(S[i])             softmax
// 3. O[i]    = P[i] · V                  PV

static constexpr int WARP_SIZE = 32;

// 每个 block 处理一行 Q（对应输出 O 的一行）
// blockDim.x = head_dim（假设 head_dim <= 1024）
__global__ void flash_attn_v1_naive_kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    __half*       __restrict__ O,
    int seq_len,
    int head_dim)
{
    float scale = 1.f / sqrtf((float)head_dim);
    const int q_idx = blockIdx.x;
    const int tid = threadIdx.x;

    if (q_idx >= seq_len) {
        return;
    }

    // ---- smem：存储 S（attention scores）和 P（softmax 结果）----
    extern __shared__ float s_scores[]; // [seq_len]，QK^T 结果

    // ---- step 1：计算 S[q_idx][j] = Q[q_idx] · K[j] * scale ----
    const __half* q_row = Q + q_idx * head_dim; 

    for (int kv_idx = 0; kv_idx < seq_len; kv_idx++) {
        const __half* k_row = K + kv_idx * head_dim;

        float dot = 0.f;
        // 每个线程负责 head_dim 中的一部分
        for (int d = tid; d < head_dim; d += blockDim.x) {
            dot += __half2float(q_row[d]) * __half2float(k_row[d]);
        }

        // block reduce
        __shared__ float shared_sum[32];
        dot = block_reduce_sum(dot, shared_sum);

        // 写入 smem（只有 lane 0 写）
        if (tid == 0) {
            s_scores[kv_idx] = dot * scale;
        }
    }
    __syncthreads();

    // ---- step 2：softmax ----
    // 2a. 求最大值（数值稳定性）
    float max_val = -FLT_MAX;
    for (int j = tid; j < seq_len; j += blockDim.x) {
        max_val = fmaxf(max_val, s_scores[j]);
    }
    __shared__ float shared_max[32];
    max_val = block_reduce_max(max_val, shared_max);
    __syncthreads();

    // 2b. exp(s - max) 并求和
    float sum_exp = 0.f;
    for (int j = tid; j < seq_len; j += blockDim.x) {
        s_scores[j] = expf(s_scores[j]  - max_val);
        sum_exp += s_scores[j];
    }
    __shared__ float shared_sum[32];
    sum_exp = block_reduce_sum(sum_exp, shared_sum);
    __shared__ float inv_sum;
    if (tid == 0) {
        inv_sum = 1.f / (sum_exp + 1e-6f);
    }

    // 2c. 归一化
    for (int j = tid; j < seq_len; j += blockDim.x) {
        s_scores[j] *= inv_sum;
    }
    __syncthreads();

    // ---- step 3：O[q_idx] = P * V ----
    // 每个线程负责输出的若干维度
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float out = 0.f;
        for (int j = 0; j < seq_len; j++) {
            out += s_scores[j] * __half2float(V[j * head_dim + d]);
        }
        O[q_idx * head_dim + d] = __float2half(out);
    }
}   


void flash_attn_v1_naive(
    const __half* Q, const __half* K, const __half* V,
    __half* O, int seq_len, int head_dim)
{
    // 每 block 处理一行 Q
    // blockDim.x = min(head_dim, 128)，保证至少 4 warps
    const int threads = min(head_dim, 128);
    const int smem_bytes = seq_len * sizeof(float);  // s_scores

    flash_attn_v1_naive_kernel<<<seq_len, threads, smem_bytes>>>(
        Q, K, V, O, seq_len, head_dim);
    CUDA_CHECK_LAST();
}