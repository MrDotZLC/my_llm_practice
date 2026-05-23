#include "gemm.h"

#define FETCH_FLOAT4(pointer) (reinterpret_cast<float4 *>(&(pointer))[0])

static constexpr int BM = 128;
static constexpr int BN = 128;
static constexpr int BK = 8;
static constexpr int TM = 8;
static constexpr int TN = 8;

static_assert(BK % 4 == 0, "BK must be divisible by 4 for float4"); // 保证 Tile A 能沿 K 轴写入float4
static_assert(BN % 4 == 0, "BN must be divisible by 4 for float4"); // 保证 Tile B 能沿 N 轴写入float4

__global__ void cuda_core_sgemm_v0_test_kernel(
    float* __restrict__ A,
    float* __restrict__ B,
    float*       __restrict__ C,
    int M, int N, int K,
    float alpha, float beta) 
{
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int tid = ty * blockDim.x + tx;

    __shared__ float a_shared[2][BK][BM];
    __shared__ float b_shared[2][BK][BN];

    float accum[TM][TN] = {0.f};
    float a_reg[TM] = {0.f};
    float b_reg[TN] = {0.f};
    float a_trans[4] = {0.f};

    float *a_begin = A + by * BM * K; // GMem中一整行（包含K/BK个block）
    float *b_begin = B + bx * BN;     // GMem中一整列（包含K/BK个block）

    // 每个线程每次搬运4个float数据
    const int a_tile_thread_per_row = BK / 4; // 该block的x方向有2条线程负责
    const int b_tile_thread_per_row = BN / 4; // 该block的x方向有32条线程负责

    // 将整个GMem划分成多个tile，每个block处理一个tile
    const int a_tile_tid_x = tid % a_tile_thread_per_row; // 处理A GMem数据的x索引
    const int a_tile_tid_y = tid / a_tile_thread_per_row; // 处理A GMem数据的y索引
    const int b_tile_tid_x = tid % b_tile_thread_per_row; // 处理B GMem数据的x索引
    const int b_tile_tid_y = tid / b_tile_thread_per_row; // 处理B GMem数据的y索引

    // 预加载第一块：将A GMem对应block、tile_tid中大小为4*1的float4数据块一次性存入Register
    FETCH_FLOAT4(a_trans[0]) = FETCH_FLOAT4(a_begin[a_tile_tid_y * K + a_tile_tid_x * 4]);
    // 将Register中的数据转置后存入SMem
    a_shared[0][a_tile_tid_x * 4 + 0][a_tile_tid_y] = a_trans[0];
    a_shared[0][a_tile_tid_x * 4 + 1][a_tile_tid_y] = a_trans[1];
    a_shared[0][a_tile_tid_x * 4 + 2][a_tile_tid_y] = a_trans[2];
    a_shared[0][a_tile_tid_x * 4 + 3][a_tile_tid_y] = a_trans[3];
    FETCH_FLOAT4(b_shared[0][b_tile_tid_y][b_tile_tid_x * 4]) = 
        FETCH_FLOAT4(b_begin[b_tile_tid_y * N + b_tile_tid_x * 4]);
    __syncthreads();
    int write_stage_idx = 1;
    for (int s = BK; s < K; s += BK) {
        // 预加载下一块
        FETCH_FLOAT4(a_trans[0]) = 
            FETCH_FLOAT4(a_begin[a_tile_tid_y * K + a_tile_tid_x * 4 + s]);
        // 将Register中的数据转置后存入SMem
        a_shared[write_stage_idx][a_tile_tid_x * 4 + 0][a_tile_tid_y] = a_trans[0];
        a_shared[write_stage_idx][a_tile_tid_x * 4 + 1][a_tile_tid_y] = a_trans[1];
        a_shared[write_stage_idx][a_tile_tid_x * 4 + 2][a_tile_tid_y] = a_trans[2];
        a_shared[write_stage_idx][a_tile_tid_x * 4 + 3][a_tile_tid_y] = a_trans[3];
        FETCH_FLOAT4(b_shared[write_stage_idx][b_tile_tid_y][b_tile_tid_x * 4]) = 
            FETCH_FLOAT4(b_begin[(b_tile_tid_y + s) * N + b_tile_tid_x * 4]);

        write_stage_idx = write_stage_idx ^ 1;
        for (int k = 0; k < BK; k++) { // 每条线程计算K
            // 使用外积计算
            // a是按列取的，只能按列存到寄存器
            FETCH_FLOAT4(a_reg[0]) = FETCH_FLOAT4(a_shared[write_stage_idx][k][ty * TM]);
            FETCH_FLOAT4(a_reg[4]) = FETCH_FLOAT4(a_shared[write_stage_idx][k][ty * TM + 4]);
            
            // b是按行取的，可以用float4一次性存到寄存器
            FETCH_FLOAT4(b_reg[0]) = FETCH_FLOAT4(b_shared[write_stage_idx][k][tx * TN]);
            FETCH_FLOAT4(b_reg[4]) = FETCH_FLOAT4(b_shared[write_stage_idx][k][tx * TN + 4]);

            for (int i = 0; i < TM; i++) {
                for (int j = 0; j < TN; j++) {
                    accum[i][j] += a_reg[i] * b_reg[j];
                }
            }
        }
        __syncthreads();
    }
    // 流程中最后一块的数据计算
    write_stage_idx = write_stage_idx ^ 1;
    for (int k = 0; k < BK; k++) { // 每条线程计算K
        // 使用外积计算
        // a是按列取的，只能按列存到寄存器
        FETCH_FLOAT4(a_reg[0]) = FETCH_FLOAT4(a_shared[write_stage_idx][k][ty * TM]);
        FETCH_FLOAT4(a_reg[4]) = FETCH_FLOAT4(a_shared[write_stage_idx][k][ty * TM + 4]);
        
        // b是按行取的，可以用float4一次性存到寄存器
        FETCH_FLOAT4(b_reg[0]) = FETCH_FLOAT4(b_shared[write_stage_idx][k][tx * TN]);
        FETCH_FLOAT4(b_reg[4]) = FETCH_FLOAT4(b_shared[write_stage_idx][k][tx * TN + 4]);

        for (int i = 0; i < TM; i++) {
            for (int j = 0; j < TN; j++) {
                accum[i][j] += a_reg[i] * b_reg[j];
            }
        }
    }

    float *c_begin = C + by * BM * N + bx * BN;

    for (int i = 0; i < TM; i++) {
        // 连续的，可以一次性存储
        FETCH_FLOAT4(c_begin[(ty * TM + i) * N + tx * TN]) = 
            FETCH_FLOAT4(accum[i][0]);
        FETCH_FLOAT4(c_begin[(ty * TM + i) * N + tx * TN + 4]) = 
            FETCH_FLOAT4(accum[i][4]);
        // for (int j = 0; j < N_NUM_PER_THREAD; j++) {
        //     c_begin[(ty * M_NUM_PER_THREAD + i) * N + tx * N_NUM_PER_THREAD + j] = temp[i][j];
        // }
    }

}

void cuda_core_sgemm_v0_test(
    float* A, float* B, float* C,
    int M, int N, int K,
    float alpha, float beta)
{
    dim3 block(BN / TN, BM / TM);
    dim3 grid((N + BN - 1) / BN,
              (M + BM - 1) / BM);
    cuda_core_sgemm_v0_test_kernel<<<grid, block>>>(A, B, C, M, N, K, alpha, beta);
    CUDA_CHECK_LAST();
}
