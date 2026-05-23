#include "gemm.h"
#include <cuda_fp16.h>

// MMA PTX v3：寄存器 prefetch 模拟 software pipelining
// 相比 v2：LDG 提前发射到寄存器，MMA 结束后写入 smem[next]
// SM75 无 cp.async，依赖编译器将 LDG 与 MMA 交叠调度
// 预期收益：< 5%

static constexpr int MMA_TILE_M = 16;
static constexpr int MMA_TILE_N = 8;
static constexpr int MMA_TILE_K = 8;

static constexpr int BLOCK_TILE_M = 128;
static constexpr int BLOCK_TILE_N = 128;
static constexpr int BLOCK_TILE_K = MMA_TILE_K * 2;  // 16

static constexpr int WARP_TILE_M = MMA_TILE_M;
static constexpr int WARP_TILE_N = MMA_TILE_N * 2;

static constexpr int TILES_PER_WARP_X = 2;
static constexpr int TILES_PER_WARP_Y = 2;

static constexpr int WARPS_PER_BLOCK_X =
    BLOCK_TILE_N / (WARP_TILE_N * TILES_PER_WARP_X);  // 4
static constexpr int WARPS_PER_BLOCK_Y =
    BLOCK_TILE_M / (WARP_TILE_M * TILES_PER_WARP_Y);  // 4


__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
    uint32_t addr;
    asm volatile(
        "{.reg .u64 u64addr;\n"
        " cvta.to.shared.u64 u64addr, %1;\n"
        " cvt.u32.u64 %0, u64addr;}\n"
        : "=r"(addr) : "l"(smem_ptr)
    );
    return addr;
}

__device__ __forceinline__ void mma_m16n8k8(
    float* d, uint32_t* a, uint32_t* b, float* c)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3},"
        "{%4, %5},"
        "{%6},"
        "{%7, %8, %9, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]),
          "r"(b[0]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x1(uint32_t& r0, uint32_t addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.trans.m8n8.x1.shared.b16 {%0}, [%1];\n"
        : "=r"(r0) : "r"(addr)
    );
}

// 协作加载：Global Memory → 寄存器（prefetch 用）
__device__ __forceinline__ void ldg_to_reg(
    uint32_t& reg_a, uint32_t& reg_b,
    const __half* A, const __half* B,
    int bk, int tid,
    int block_row, int block_col,
    int K, int N) 
{
    const int THREADS_PER_ROW_A = BLOCK_TILE_K / 4;
    const int load_row_A = tid / THREADS_PER_ROW_A;
    const int load_col_A = (tid % THREADS_PER_ROW_A) * 4;
    reg_a = *reinterpret_cast<const uint32_t*>(
        A + (block_row + load_row_A) * K + bk + load_col_A);

    // 注：每线程只 prefetch 4 half（float2 = 64bit），
    // 但 smem_A 需要 float2（4 half），此处存低 4 half
    // 完整做法需 reg_a_hi 存高 4 half，此处简化为单 u32 演示
    const int THREADS_PER_ROW_B = BLOCK_TILE_N / 4;
    const int load_row_B = tid / THREADS_PER_ROW_B;
    const int load_col_B = (tid % THREADS_PER_ROW_B) * 4;
    reg_b = *reinterpret_cast<const uint32_t*>(
        B + (bk + load_row_B) * N + block_col + load_col_B);
}

__global__ void mma_hgemm_v4_pipeline_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float*        __restrict__ C,
    int M, int N, int K)
{
    // ---- 双缓冲 smem ----
    __shared__ __half smem_A[2][BLOCK_TILE_M][BLOCK_TILE_K];  // [2][128][16]
    __shared__ __half smem_B[2][BLOCK_TILE_K][BLOCK_TILE_N];  // [2][16][128]

    const int lane_id      = threadIdx.x % 32;
    const int warp_x       = threadIdx.x / 32;
    const int warp_y       = threadIdx.y;
    const int tid          = threadIdx.y * blockDim.x + threadIdx.x;

    const int lane_group   = lane_id / 4;
    const int tid_in_group = lane_id % 4;

    const int tile_row =
        blockIdx.y * BLOCK_TILE_M + warp_y * TILES_PER_WARP_Y * WARP_TILE_M;
    const int tile_col =
        blockIdx.x * BLOCK_TILE_N + warp_x * TILES_PER_WARP_X * WARP_TILE_N;

    if (tile_row >= M || tile_col >= N) return;

    // ---- 协作加载辅助参数 ----
    const int THREADS_PER_ROW_A = BLOCK_TILE_K / 4;   // 4
    const int THREADS_PER_ROW_B = BLOCK_TILE_N / 4;   // 32

    const int load_row_A = tid / THREADS_PER_ROW_A;
    const int load_col_A = (tid % THREADS_PER_ROW_A) * 4;
    const int load_row_B = tid / THREADS_PER_ROW_B;
    const int load_col_B = (tid % THREADS_PER_ROW_B) * 4;

    // ---- prefetch 寄存器（float2 = 4 half）----
    float2 prefetch_a, prefetch_b;

    // ---- accumulator ----
    float acc[TILES_PER_WARP_Y][TILES_PER_WARP_X][2][4];
    #pragma unroll
    for (int m = 0; m < TILES_PER_WARP_Y; m++)
        #pragma unroll
        for (int n = 0; n < TILES_PER_WARP_X; n++)
            #pragma unroll
            for (int lr = 0; lr < 2; lr++)
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    acc[m][n][lr][i] = 0.f;

    // ---- LDG lambda：Global Memory → 寄存器 ----
    auto ldg = [&](int bk, float2& pa, float2& pb) {
        pa = *reinterpret_cast<const float2*>(
            A + (blockIdx.y * BLOCK_TILE_M + load_row_A) * K + bk + load_col_A);
        pb = *reinterpret_cast<const float2*>(
            B + (bk + load_row_B) * N + blockIdx.x * BLOCK_TILE_N + load_col_B);
    };

    // ---- STS lambda：寄存器 → smem ----
    auto sts = [&](int buf, const float2& pa, const float2& pb) {
        *reinterpret_cast<float2*>(&smem_A[buf][load_row_A][load_col_A]) = pa;
        *reinterpret_cast<float2*>(&smem_B[buf][load_row_B][load_col_B]) = pb;
    };

    // ---- MMA lambda：ldmatrix + mma_sync ----
    auto do_mma = [&](int buf) {
        uint32_t reg_a[TILES_PER_WARP_Y][2];
        uint32_t reg_b[TILES_PER_WARP_X][2];

        #pragma unroll
        for (int ki = 0; ki < BLOCK_TILE_K / MMA_TILE_K; ki++) {
            #pragma unroll
            for (int m = 0; m < TILES_PER_WARP_Y; m++) {
                const int smem_row = warp_y * TILES_PER_WARP_Y * WARP_TILE_M
                                   + m * WARP_TILE_M + lane_id % 16;
                ldmatrix_x2(reg_a[m][0], reg_a[m][1],
                            smem_u32addr(
                                &smem_A[buf][smem_row][ki * MMA_TILE_K]));
            }
            #pragma unroll
            for (int n = 0; n < TILES_PER_WARP_X; n++) {
                const int smem_row  = ki * MMA_TILE_K + lane_id % MMA_TILE_K;
                const int col_left  = warp_x * TILES_PER_WARP_X * WARP_TILE_N
                                    + n * WARP_TILE_N;
                const int col_right = col_left + MMA_TILE_N;
                ldmatrix_x1(reg_b[n][0],
                            smem_u32addr(&smem_B[buf][smem_row][col_left]));
                ldmatrix_x1(reg_b[n][1],
                            smem_u32addr(&smem_B[buf][smem_row][col_right]));
            }
            #pragma unroll
            for (int m = 0; m < TILES_PER_WARP_Y; m++)
                #pragma unroll
                for (int n = 0; n < TILES_PER_WARP_X; n++) {
                    mma_m16n8k8(acc[m][n][0], reg_a[m],
                                &reg_b[n][0], acc[m][n][0]);
                    mma_m16n8k8(acc[m][n][1], reg_a[m],
                                &reg_b[n][1], acc[m][n][1]);
                }
        }
    };

    // ---- Prologue：预加载 bk=0 到 buf[0] ----
    ldg(0, prefetch_a, prefetch_b);
    sts(0, prefetch_a, prefetch_b);
    __syncthreads();

    // ---- 主循环 ----
    int cur = 0;
    for (int bk = 0; bk < K - BLOCK_TILE_K; bk += BLOCK_TILE_K) {
        const int next = 1 - cur;

        // 提前发射下一轮 LDG（编译器将其与 MMA 交叠）
        ldg(bk + BLOCK_TILE_K, prefetch_a, prefetch_b);

        do_mma(cur);

        // MMA 结束后将预取数据写入 smem[next]
        sts(next, prefetch_a, prefetch_b);
        __syncthreads();
        cur = next;
    }

    // ---- Epilogue：处理最后一块 ----
    do_mma(cur);

    // ---- 写回 C ----
    #pragma unroll
    for (int m = 0; m < TILES_PER_WARP_Y; m++)
        #pragma unroll
        for (int n = 0; n < TILES_PER_WARP_X; n++) {
            const int base_row = tile_row + m * WARP_TILE_M;
            const int base_col = tile_col + n * WARP_TILE_N;

            const int row0 = base_row + lane_group;
            const int row1 = base_row + lane_group + 8;
            const int col0 = base_col + tid_in_group * 2;
            const int col1 = base_col + tid_in_group * 2 + MMA_TILE_N;

            if (row0 < M && col0 + 1 < N) {
                C[row0 * N + col0]     = acc[m][n][0][0];
                C[row0 * N + col0 + 1] = acc[m][n][0][1];
            }
            if (row1 < M && col0 + 1 < N) {
                C[row1 * N + col0]     = acc[m][n][0][2];
                C[row1 * N + col0 + 1] = acc[m][n][0][3];
            }
            if (row0 < M && col1 + 1 < N) {
                C[row0 * N + col1]     = acc[m][n][1][0];
                C[row0 * N + col1 + 1] = acc[m][n][1][1];
            }
            if (row1 < M && col1 + 1 < N) {
                C[row1 * N + col1]     = acc[m][n][1][2];
                C[row1 * N + col1 + 1] = acc[m][n][1][3];
            }
        }
}

void mma_hgemm_v4_pipeline(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha, float beta)
{
    dim3 block(WARPS_PER_BLOCK_X * 32, WARPS_PER_BLOCK_Y);  // (128, 4)
    dim3 grid(
        (N + BLOCK_TILE_N - 1) / BLOCK_TILE_N,
        (M + BLOCK_TILE_M - 1) / BLOCK_TILE_M
    );

    mma_hgemm_v4_pipeline_kernel<<<grid, block>>>(A, B, C, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}