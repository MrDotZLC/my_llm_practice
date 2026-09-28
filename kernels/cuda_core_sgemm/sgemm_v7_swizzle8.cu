#include "gemm.h"

// v7_swizzle8：在 v5_swizzle4 的基础上，把寄存器分块从 4x4 提到 8x8
//
// 为什么要提寄存器分块：这个 kernel 的真实瓶颈是 smem -> 寄存器这条通路，而不是
// Global Memory 的延迟。两个实测证据：
//   1) 在 v5 上叠加双缓冲 + 寄存器预取（v5_double_buf / 本文件衍生实验）：~1.00x，无收益；
//   2) 保留全部 smem 访存/同步，只删掉 Global 读写：仅 1.10~1.24x。
// 即 Global 访存只占 ~10-20%，剩下的是「smem 读 + FMA + 同步」这条骨架在限制。
//
// 而 4x4 分块所需的 smem 读流量恰好卡在硬件平衡点上：
//   4x4: (TM + TN) = 8 个 float / (2*TM*TN) = 32 flop  ->  1.0 byte/flop
//   8x8: (TM + TN) = 16 个 float / 128 flop             ->  0.5 byte/flop
// GTX 1660 Ti（SM75）每 SM 为 LDS 128 B/cycle、FMA 128 flop/cycle，正好也是 1 B/flop，
// 所以 4x4 想跑满 FMA 就必须让 LDS 同时 100% 满载 —— 没有任何余量，实测只能到峰值 ~50%。
// 提到 8x8 把这条通路的压力砍半，LDS 降到 ~50%，FMA 就能真正跑起来。
//
// 两处必须做对，否则 8x8 的收益会被 bank conflict 吃掉：
//   A 侧：沿用 v5_swizzle4 的 float4 粒度 swizzle，转置写入无冲突、读取仍是 LDS.128。
//   B 侧：**不能**让线程直接拥有连续的 8 列（tx*8 .. tx*8+7）。那样 LDS.128 相位内
//        地址步长为 8，(8*tx) % 32 只覆盖 4 个 bank -> 4-way conflict。
//        把 8 列拆成 {4*tx .. 4*tx+3} 与 {64 + 4*tx .. +3} 两段后，相位内步长回到 4，
//        铺满 32 个 bank，无冲突。
//
// 实测（GTX 1660 Ti，同进程对比；绝对 TFLOPS 随温度/时钟漂移，比值稳定）：
//   相对 v5_swizzle4: 1024^3 1.49x / 2048^3 1.62x / 4096^3 1.47~1.63x
//   4096^3: 3.30~4.05 TFLOPS = 峰值 5.44 的 61%~74%，cuBLAS FP32 的 0.85~1.0（5 次同进程测量）
// 寄存器 116 / smem 32KB / 无 spill，occupancy 50%（smem 与寄存器双重限制）。

static constexpr int BM = 128;
static constexpr int BN = 128;
static constexpr int BK = 32;
static constexpr int TM = 8;
static constexpr int TN = 8;
static constexpr int NTX = BN / TN;   // 16
static constexpr int NTY = BM / TM;   // 16

static_assert(NTX * NTY == 256, "block must have 256 threads");
static_assert(BK % 4 == 0, "BK must be divisible by 4 for float4");
static_assert(BN % 4 == 0, "BN must be divisible by 4 for float4");
static_assert(TM == 8 && TN == 8, "读取侧的 swizzle 反解与列拆分依赖 TM == TN == 8");

// 每线程负责的 8 列拆成两段，各自的 4 列保持连续（保证 LDS.128 且无 bank conflict）
static constexpr int COL_SPLIT = BN / 2;   // 64

__global__ __launch_bounds__(256, 2)
void cuda_core_sgemm_v7_swizzle8_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float*       __restrict__ C,
    int M, int N, int K,
    float alpha, float beta)
{
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;

    const int tx  = threadIdx.x;              // 0..15
    const int ty  = threadIdx.y;              // 0..15
    const int tid = ty * NTX + tx;

    __shared__ float smem_A[BK][BM];   // 行内按 float4 组 swizzle
    __shared__ float smem_B[BK][BN];   // 普通行主序

    float acc[TM][TN];
    #pragma unroll
    for (int r = 0; r < TM; r++)
        #pragma unroll
        for (int c = 0; c < TN; c++) acc[r][c] = 0.f;

    for (int k = 0; k < (K + BK - 1) / BK; k++) {
        // ---- 搬运 A tile：float4 读 Global，转置写入 + float4 粒度 swizzle ----
        for (int i = tid * 4; i < BK * BM; i += NTX * NTY * 4) {
            const int k_ = i % BK;
            const int m  = i / BK;
            const int global_r = block_row + m;
            const int global_c = k * BK + k_;

            float4 val = {0.f, 0.f, 0.f, 0.f};
            if (global_r < M && global_c + 3 < K) {
                val = *reinterpret_cast<const float4*>(&A[global_r * K + global_c]);
            } else if (global_r < M) {
                val.x = (global_c    ) < K ? A[global_r * K + global_c    ] : 0.f;
                val.y = (global_c + 1) < K ? A[global_r * K + global_c + 1] : 0.f;
                val.z = (global_c + 2) < K ? A[global_r * K + global_c + 2] : 0.f;
                val.w = (global_c + 3) < K ? A[global_r * K + global_c + 3] : 0.f;
            }

            const int col = (((m >> 2) ^ (k_ >> 2)) << 2) | (m & 3);
            smem_A[k_    ][col] = val.x;
            smem_A[k_ + 1][col] = val.y;
            smem_A[k_ + 2][col] = val.z;
            smem_A[k_ + 3][col] = val.w;
        }

        // ---- 搬运 B tile：float4 读、float4 写（行主序，无冲突）----
        for (int i = tid * 4; i < BK * BN; i += NTX * NTY * 4) {
            const int n  = i % BN;
            const int k_ = i / BN;
            const int global_r = k * BK + k_;
            const int global_c = block_col + n;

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

        // ---- 8x8 外积 ----
        #pragma unroll
        for (int k_ = 0; k_ < BK; k_++) {
            float reg_A[TM], reg_B[TN];
            const int swz = k_ >> 2;                       // 0..7
            // 行 ty*8+0..3 与 ty*8+4..7 分属两个 float4 组
            const int a0 = (((2 * ty    ) ^ swz) << 2);
            const int a1 = (((2 * ty + 1) ^ swz) << 2);
            #pragma unroll
            for (int r = 0; r < 4; r++) reg_A[r]     = smem_A[k_][a0 + r];
            #pragma unroll
            for (int r = 0; r < 4; r++) reg_A[4 + r] = smem_A[k_][a1 + r];
            // 列拆成两段，保证 LDS.128 相位内步长为 4
            #pragma unroll
            for (int c = 0; c < 4; c++) reg_B[c]     = smem_B[k_][tx * 4 + c];
            #pragma unroll
            for (int c = 0; c < 4; c++) reg_B[4 + c] = smem_B[k_][COL_SPLIT + tx * 4 + c];

            #pragma unroll
            for (int r = 0; r < TM; r++) {
                #pragma unroll
                for (int c = 0; c < TN; c++) {
                    acc[r][c] += reg_A[r] * reg_B[c];
                }
            }
        }

        __syncthreads();
    }

    // ---- 写回 C ----
    #pragma unroll
    for (int r = 0; r < TM; r++) {
        const int global_r = block_row + ty * TM + r;
        if (global_r >= M) continue;

        #pragma unroll
        for (int half = 0; half < 2; half++) {
            const int global_c = block_col + half * COL_SPLIT + tx * 4;
            if (global_c + 3 < N) {
                float4 out = {acc[r][half * 4 + 0], acc[r][half * 4 + 1],
                              acc[r][half * 4 + 2], acc[r][half * 4 + 3]};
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
                for (int c = 0; c < 4; c++) {
                    if (global_c + c < N) {
                        C[global_r * N + global_c + c] =
                            alpha * acc[r][half * 4 + c] + beta * C[global_r * N + global_c + c];
                    }
                }
            }
        }
    }
}

void cuda_core_sgemm_v7_swizzle8(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    float alpha, float beta)
{
    // smem 32KB，显式申请最大 carveout
    cudaFuncSetAttribute(
        cuda_core_sgemm_v7_swizzle8_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);

    dim3 block(NTX, NTY);           // (16, 16) = 256 线程
    dim3 grid((N + BN - 1) / BN,
              (M + BM - 1) / BM);
    cuda_core_sgemm_v7_swizzle8_kernel<<<grid, block>>>(A, B, C, M, N, K, alpha, beta);
    CUDA_CHECK_LAST();
}
