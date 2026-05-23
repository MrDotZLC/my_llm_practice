// kernels/gemm/wmma_v1.cu
// WMMA v1：每个 warp 直接从 Global Memory 读取，无 smem 复用
// 每个 warp 负责输出 C 的一个 16×16 tile
// block = (WARPS_X * 32, WARPS_Y)，每 block 共 WARPS_X * WARPS_Y 个 warp

#include "gemm.h"
#include <mma.h>
using namespace nvcuda;

// ---- tile 参数 ----
static constexpr int BM = 64;   // block tile 行数 = WARP_NUM_Y * WM
static constexpr int BN = 64;   // block tile 列数 = WARP_NUM_X * WN
static constexpr int BK = 16;   // K 维步长，等于 WMMA fragment K 尺寸

static constexpr int WM = 16;   // warp tile 行数，固定为 WMMA_M
static constexpr int WN = 16;   // warp tile 列数，固定为 WMMA_N

static constexpr int WARP_NUM_X = BN / WN;   // = 4，block 内 x 方向 warp 数
static constexpr int WARP_NUM_Y = BM / WM;   // = 4，block 内 y 方向 warp 数

__global__ void wmma_hgemm_v1_naive_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float*       __restrict__ C,
    int M, int N, int K) 
{
    // ---- warp 在 block 内的 2D 坐标 ----
    const int warp_x = threadIdx.x / 32;
    const int warp_y = threadIdx.y;

    // 该 warp 负责的 C tile 左上角（全局行列坐标）
    const int c_row = blockIdx.y * BM + warp_y * WM;
    const int c_col = blockIdx.x * BN + warp_x * WN;

    if (c_row >= M || c_col >= N) {
        return;
    }

    // ---- fragment 声明 ----
    wmma::fragment<wmma::matrix_a, WM, WN, BK, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WM, WN, BK, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WM, WN, BK, float>              c_frag;

    wmma::fill_fragment(c_frag, 0.f);

    // ---- K 维循环，步长 BK ----
    for (int bk = 0; bk < K; bk += BK) {
        const __half* a_ptr = A + c_row * K + bk;
        const __half* b_ptr = B + bk * N + c_col;

        wmma::load_matrix_sync(a_frag, a_ptr, K);
        wmma::load_matrix_sync(b_frag, b_ptr, N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    // 写回 C
    wmma::store_matrix_sync(C + c_row * N + c_col, c_frag, N, wmma::mem_row_major);
}

void wmma_hgemm_v1_naive(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha, float beta) 
{
    dim3 block(WARP_NUM_X * 32, WARP_NUM_Y);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

    wmma_hgemm_v1_naive_kernel<<<grid, block>>>(A, B, C, M, N, K);
    CUDA_CHECK_LAST();
}
