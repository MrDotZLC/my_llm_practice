#include "gemm.h"

// 策略：在 v3 基础上，搬运阶段用 float4 替代标量 float
//       A tile：float4 读 Global Memory，分散写入转置 smem
//       B tile：float4 读 Global Memory，float4 写入 smem

static constexpr int BM = 64;
static constexpr int BN = 64;
static constexpr int BK = 32;
static constexpr int TM = 4;
static constexpr int TN = 4;

// warp tile 参数
static constexpr int WARP_TILE_M = 16;   // 每warp负责的M方向元素数
static constexpr int WARP_TILE_N = 32;   // 每warp负责的N方向元素数
static constexpr int WARP_ROWS   = BM / WARP_TILE_M;   // 4
static constexpr int WARP_COLS   = BN / WARP_TILE_N;   // 2

static_assert(WARP_TILE_M / TM * WARP_TILE_N / TN == 32,
              "warp tile must contain exactly 32 threads");
static_assert(WARP_ROWS * WARP_COLS * 32 == 256,
              "block must have 256 threads");
static_assert(BK % 4 == 0, "BK must be divisible by 4");
static_assert(BN % 4 == 0, "BN must be divisible by 4");


__global__ void cuda_core_sgemm_v5_warp_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float*       __restrict__ C,
    int M, int N, int K,
    float alpha, float beta) 
{
    // block 对应的起始元素索引
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;

    // block 内线程索引
    const int ty = threadIdx.y;
    const int tx = threadIdx.x;

    const int tid = ty * blockDim.x + tx;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;

    // warp 在 block 内的位置
    const int warp_row = warp_id / WARP_COLS;   // 0..3
    const int warp_col = warp_id % WARP_COLS;   // 0..1

    // lane 在 warp tile 内的位置
    // warp tile 内列方向有 WARP_TILE_N/TN = 8 个线程
    const int lane_row = lane_id / (WARP_TILE_N / TN);   // 0..3
    const int lane_col = lane_id % (WARP_TILE_N / TN);   // 0..7

    // Tile 内线程负责计算的 C 起始元素索引 
    const int thread_row = warp_row * WARP_TILE_M + lane_row * TM;
    const int thread_col = warp_col * WARP_TILE_N + lane_col * TN;

    __shared__ float smem_A[BK][BM];
    __shared__ float smem_B[BK][BN];

    float acc[TM][TN] = {0.f};
    float reg_A[TM], reg_B[TN];
    // // 故意填充非零垃圾值
    #pragma unroll
    for (int i = 0; i < TM; i++) reg_A[i] = 99999.f;
    #pragma unroll
    for (int i = 0; i < TN; i++) reg_B[i] = 99999.f;

    for (int k = 0; k < (K + BK - 1) / BK; ++k) {
        // ---- 搬运 A tile：float4 读，分散写入转置 smem -----------
        // 遍历方向：M为外层，K为内层（与Global Memory连续方向一致）
        // 每线程处理4个元素（float4），步长=256线程*4个元素
        const int block_A_r = block_row;
        const int block_A_c = k * BK;
        for (int i = tid * 4; i < BK * BM; i += blockDim.x * blockDim.y * 4) {
            int k_ = i % BK;
            int m = i / BK;
            int global_r = block_A_r + m;
            int global_c = block_A_c + k_;
            float4 val = {0.f, 0.f, 0.f, 0.f};

            if (global_r < M && global_c + 3 < K) {
                val = *reinterpret_cast<const float4 *>(
                    &A[global_r * K + global_c]);
            } else {
                if (global_r < M) {
                    val.x = (global_c     < K) ? A[global_r * K + global_c    ] : 0.f;
                    val.y = (global_c + 1 < K) ? A[global_r * K + global_c + 1] : 0.f;
                    val.z = (global_c + 2 < K) ? A[global_r * K + global_c + 2] : 0.f;
                    val.w = (global_c + 3 < K) ? A[global_r * K + global_c + 3] : 0.f;
                }
            }

            // 转置写入 semem_A
            smem_A[k_    ][m] = val.x;
            smem_A[k_ + 1][m] = val.y;
            smem_A[k_ + 2][m] = val.z;
            smem_A[k_ + 3][m] = val.w;
        }

        // ---- 搬运 B tile：float4 读，float4 写入 smem -----------
        for (int i = tid * 4; i < BK * BN; i += blockDim.x * blockDim.y * 4) {
            int n = i % BN;
            int k_ = i / BN;
            int global_r = k * BK + k_;
            int global_c = block_col + n;
            float4 val = {0.f, 0.f, 0.f, 0.f};

            if (global_r < K && global_c + 3 < N) {
                val = *reinterpret_cast<const float4 *>(
                    &B[global_r * N + global_c]);
            } else {
                if (global_r < K) {
                    val.x = (global_c     < N) ? B[global_r * N + global_c    ] : 0.f;
                    val.y = (global_c + 1 < N) ? B[global_r * N + global_c + 1] : 0.f;
                    val.z = (global_c + 2 < N) ? B[global_r * N + global_c + 2] : 0.f;
                    val.w = (global_c + 3 < N) ? B[global_r * N + global_c + 3] : 0.f;
                }
            }

            *reinterpret_cast<float4*>(&smem_B[k_][n]) = val;
        }

        __syncthreads();

        // 计算外积
        #pragma unroll
        for (int k_ = 0; k_ < BK; k_++) {
            #pragma unroll
            for (int m = 0; m < TM; m++) {
                reg_A[m] = smem_A[k_][thread_row + m];
            }
            #pragma unroll
            for (int n = 0; n < TN; n++) {
                reg_B[n] = smem_B[k_][thread_col + n];
            }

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

    // 写回 C
    #pragma unroll
    for (int m = 0; m < TM; m++) {
        int global_r = block_row + thread_row + m;
        int global_c = block_col + thread_col;

        if (global_r < M && global_c + 3 < N) {
            float4 out = {acc[m][0], acc[m][1], acc[m][2], acc[m][3]};
            if (beta != 0.f) {
                float4 old =
                    *reinterpret_cast<float4 *>(&C[global_r * N + global_c]);
                out.x = alpha * out.x + beta * old.x;
                out.y = alpha * out.y + beta * old.y;
                out.z = alpha * out.z + beta * old.z;
                out.w = alpha * out.w + beta * old.w;
            } else {
                out.x *= alpha;
                out.y *= alpha;
                out.z *= alpha;
                out.w *= alpha;
            }
            *reinterpret_cast<float4*>(&C[global_r * N + global_c]) = out;
        } else {
            #pragma unroll
            for (int n = 0; n < TN; n++) {
                int col = global_c + n;
                if (global_r < M && col < N) {
                    C[global_r * N + col] =
                        alpha * acc[m][n] + beta * C[global_r * N + col];
                }
            }
        }
    }
}

void cuda_core_sgemm_v5_warp(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    float alpha, float beta)
{
    dim3 block(BN / TN, BM / TM);
    dim3 grid((N + BN - 1) / BN,
              (M + BM - 1) / BM);
    cuda_core_sgemm_v5_warp_kernel<<<grid, block>>>(A, B, C, M, N, K, alpha, beta);
    CUDA_CHECK_LAST();
}
