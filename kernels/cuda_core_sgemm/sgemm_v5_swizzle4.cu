#include "gemm.h"

// v5_swizzle4：v5_swizzle 的修正版 —— 把 swizzle 粒度从「单个 float」改为「float4 组」
//
// 原版 v5_swizzle 的公式 col_swz = m ^ (k_ & 0x1C) 确实消除了写入 smem_A 的
// 8-way bank conflict，但它是按 4 字节粒度做 XOR 的：编译器无法再证明
// 「同一线程负责的 4 个连续列」仍是一段连续地址，于是读取侧的 LDS.128
// 退化成 4 条标量 LDS（SASS 实测：64 条 LDS.U.128 -> 112 条标量 LDS + 36 条 .128），
// 多出来的 ~13% 指令数把这个 kernel（发射受限）吃掉的比省下的冲突还多，
// 净效果是比 v4 还慢 3~5%。
//
// 修正思路：XOR 只作用于「float4 组的组号」，组内 4 个元素保持相邻：
//     group = m >> 2                 // 0..15，每组 4 个 float
//     col   = ((group ^ (k_ >> 2)) << 2) | (m & 3)
// 这样：
//   写：同一列 m、不同行 k_（k_ = 0,4,...,28）的 8 个线程 -> k_>>2 = 0..7，
//       映射到 8 个不同的 128-bit 组，正好铺满 32 个 bank，无冲突；
//   读：同一线程的 4 个连续列仍在一个 float4 内 -> LDS.128 保留；
//       且 a_base = (ty ^ (k_ >> 2)) * 4 是常量基址 + m，连续性对编译器可见。
//
// 实测（GTX 1660 Ti, 4096^3）：1.19x vs v4，指令总数 1064（v4 为 1056，几乎无额外开销）。

static constexpr int BM = 64;
static constexpr int BN = 64;
static constexpr int BK = 32;
static constexpr int TM = 4;
static constexpr int TN = 4;

static_assert(BK % 4 == 0, "BK must be divisible by 4 for float4");
static_assert(BN % 4 == 0, "BN must be divisible by 4 for float4");
static_assert(TM == 4, "读取侧的 a_base 推导依赖 TM == 4");

__global__ void cuda_core_sgemm_v5_swizzle4_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float*       __restrict__ C,
    int M, int N, int K,
    float alpha, float beta)
{
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;

    const int ty = threadIdx.y;
    const int tx = threadIdx.x;
    const int tid = ty * blockDim.x + tx;

    const int thread_row = ty * TM;
    const int thread_col = tx * TN;

    __shared__ float smem_A[BK][BM];
    __shared__ float smem_B[BK][BN];

    float acc[TM][TN] = {0.f};

    for (int k = 0; k < (K + BK - 1) / BK; k++) {
        // ---- 搬运 A tile：float4 读 Global，转置写入 smem_A（float4 粒度 swizzle）----
        const int block_A_r = block_row;
        const int block_A_c = k * BK;
        for (int i = tid * 4; i < BK * BM; i += blockDim.x * blockDim.y * 4) {
            const int k_ = i % BK;
            const int m  = i / BK;
            const int global_r = block_A_r + m;
            const int global_c = block_A_c + k_;

            float4 val = {0.f, 0.f, 0.f, 0.f};
            if (global_r < M && global_c + 3 < K) {
                val = *reinterpret_cast<const float4*>(&A[global_r * K + global_c]);
            } else if (global_r < M) {
                val.x = (global_c    ) < K ? A[global_r * K + global_c    ] : 0.f;
                val.y = (global_c + 1) < K ? A[global_r * K + global_c + 1] : 0.f;
                val.z = (global_c + 2) < K ? A[global_r * K + global_c + 2] : 0.f;
                val.w = (global_c + 3) < K ? A[global_r * K + global_c + 3] : 0.f;
            }

            // swizzle：只对 float4 组号做 XOR，组内 4 个元素保持连续
            const int col = (((m >> 2) ^ (k_ >> 2)) << 2) | (m & 3);
            smem_A[k_    ][col] = val.x;
            smem_A[k_ + 1][col] = val.y;
            smem_A[k_ + 2][col] = val.z;
            smem_A[k_ + 3][col] = val.w;
        }

        // ---- 搬运 B tile：float4 读、float4 写（行主序，无冲突）----
        const int block_B_r = k * BK;
        const int block_B_c = block_col;
        for (int i = tid * 4; i < BK * BN; i += blockDim.x * blockDim.y * 4) {
            const int n  = i % BN;
            const int k_ = i / BN;
            const int global_r = block_B_r + k_;
            const int global_c = block_B_c + n;

            float4 val = {0.f, 0.f, 0.f, 0.f};
            if (global_r < K && global_c + 3 < N) {
                val = *reinterpret_cast<const float4*>(&B[global_r * N + global_c]);
            } else if (global_r < K) {
                val.x = (global_c    ) < N ? B[global_r * N + global_c    ] : 0.f;
                val.y = (global_c + 1) < N ? B[global_r * N + global_c + 1] : 0.f;
                val.z = (global_c + 2) < N ? B[global_r * N + global_c + 2] : 0.f;
                val.w = (global_c + 3) < N ? B[global_r * N + global_c + 3] : 0.f;
            }
            *reinterpret_cast<float4*>(&smem_B[k_][n]) = val;
        }

        __syncthreads();

        // ---- 外积 ----
        #pragma unroll
        for (int k_ = 0; k_ < BK; k_++) {
            float reg_A[TM], reg_B[TN];
            // 反 swizzle：thread_row = ty*4 且 TM = 4，故 4 个元素同属一个 float4 组
            const int a_base = (ty ^ (k_ >> 2)) * 4;
            #pragma unroll
            for (int m = 0; m < TM; m++) reg_A[m] = smem_A[k_][a_base + m];
            #pragma unroll
            for (int n = 0; n < TN; n++) reg_B[n] = smem_B[k_][thread_col + n];

            #pragma unroll
            for (int m = 0; m < TM; m++) {
                #pragma unroll
                for (int n = 0; n < TN; n++) {
                    acc[m][n] += reg_A[m] * reg_B[n];
                }
            }
        }

        __syncthreads();
    }

    // ---- 写回 C ----
    #pragma unroll
    for (int m = 0; m < TM; m++) {
        const int global_r = block_row + thread_row + m;
        const int global_c = block_col + thread_col;

        if (global_r < M && global_c + 3 < N) {
            float4 out = {acc[m][0], acc[m][1], acc[m][2], acc[m][3]};
            if (beta != 0.f) {
                float4 old = *reinterpret_cast<const float4*>(&C[global_r * N + global_c]);
                out.x = alpha * out.x + beta * old.x;
                out.y = alpha * out.y + beta * old.y;
                out.z = alpha * out.z + beta * old.z;
                out.w = alpha * out.w + beta * old.w;
            } else {
                out.x *= alpha; out.y *= alpha; out.z *= alpha; out.w *= alpha;
            }
            *reinterpret_cast<float4*>(&C[global_r * N + global_c]) = out;
        } else {
            #pragma unroll
            for (int n = 0; n < TN; n++) {
                if (global_r < M && global_c + n < N) {
                    C[global_r * N + global_c + n] =
                        alpha * acc[m][n] + beta * C[global_r * N + global_c + n];
                }
            }
        }
    }
}

void cuda_core_sgemm_v5_swizzle4(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    float alpha, float beta)
{
    dim3 block(BN / TN, BM / TM);   // (16, 16) = 256 线程
    dim3 grid((N + BN - 1) / BN,
              (M + BM - 1) / BM);
    cuda_core_sgemm_v5_swizzle4_kernel<<<grid, block>>>(A, B, C, M, N, K, alpha, beta);
    CUDA_CHECK_LAST();
}
