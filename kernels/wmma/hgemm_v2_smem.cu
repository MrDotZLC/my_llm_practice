#include "gemm.h"
#include <mma.h>
using namespace nvcuda;

// WMMA v2：smem tiling，block 内 warp 共享复用 A、B tile
// 相比 v1：消除 Global Memory 重复读取

static constexpr int BM = 64;
static constexpr int BN = 64;
static constexpr int BK = 16;
static constexpr int WM = 16;
static constexpr int WN = 16;
static constexpr int WARP_NUM_X = BN / WN;   // 4
static constexpr int WARP_NUM_Y = BM / WM;   // 4

__global__ void wmma_hgemm_v2_smem_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float*        __restrict__ C,
    int M, int N, int K)
{
    __shared__ __half smem_A[BM][BK]; // 64x16
    __shared__ __half smem_B[BK][BN]; // 16x64

    // warp 坐标
    const int warp_x = threadIdx.x / 32;
    const int warp_y = threadIdx.y;

    // ---- 该 warp 负责的 C tile 左上角 ----
    const int c_row = blockIdx.y * BM + warp_y * WM;
    const int c_col = blockIdx.x * BN + warp_x * WN;
    
    // ---- fragment 声明 ----
    wmma::fragment<wmma::matrix_a, WM, WN, BK, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WM, WN, BK, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WM, WN, BK, float> c_frag;
    
    wmma::fill_fragment(c_frag, 0.f);

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;

    for (int bk = 0; bk < K; bk += BK) {
        // 512 线程，每个加载 2 个half
        {
            int row = tid / (BK / 2);
            int col = (tid % (BK / 2)) * 2;

            *reinterpret_cast<half2 *>(&smem_A[row][col]) =
                *reinterpret_cast<const half2 *>(A + (blockIdx.y * BM + row) * K +
                                                bk + col);
        }
        {
            int row = tid / (BN / 2);
            int col = (tid % (BN / 2)) * 2;
            *reinterpret_cast<half2 *>(&smem_B[row][col]) =
                *reinterpret_cast<const half2 *>(B + (bk + row) * N +
                                                 blockIdx.x * BN + col);
        }
        __syncthreads();

        wmma::load_matrix_sync(a_frag, &smem_A[warp_y * WM][0], BK);
        wmma::load_matrix_sync(b_frag, &smem_B[0][warp_x * WN], BN);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        __syncthreads();
    }

    // 写回
    if (c_row < M && c_col < N) {
        wmma::store_matrix_sync(C + c_row * N + c_col, c_frag, N,
                                wmma::mem_row_major);
    }
}

void wmma_hgemm_v2_smem(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha, float beta) 
{
    dim3 block(WARP_NUM_X * 32, WARP_NUM_Y);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

    wmma_hgemm_v2_smem_kernel<<<grid, block>>>(A, B, C, M, N, K);
    CUDA_CHECK_LAST();
}
