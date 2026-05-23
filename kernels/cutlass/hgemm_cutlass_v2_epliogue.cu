#include "gemm.h"
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination_relu.h>

// CUTLASS v2：自定义 Epilogue，fused bias broadcast
// D[i][j] = alpha * (A*B)[i][j] + bias[j]
// bias 通过 ldc=0 实现行方向 broadcast

using ElementA           = cutlass::half_t;
using ElementB           = cutlass::half_t;
using ElementC           = float;
using ElementAccumulator = float;

using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::RowMajor;
using LayoutC = cutlass::layout::RowMajor;

// CUTLASS 内置的 bias
using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
    ElementC,
    128 / cutlass::sizeof_bits<ElementC>::value,
    ElementAccumulator,
    ElementAccumulator
>;

using OperatorClass = cutlass::arch::OpClassTensorOp;
using ArchTag       = cutlass::arch::Sm75;

using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 32>;
using WarpShape        = cutlass::gemm::GemmShape<64, 64, 32>;
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 8>;

using CutlassGemmV2 = cutlass::gemm::device::Gemm<
    ElementA, LayoutA,
    ElementB, LayoutB,
    ElementC, LayoutC,
    ElementAccumulator,
    OperatorClass,
    ArchTag,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    EpilogueOp,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    2
>;

void cutlass_hgemm_v2_epilogue(
    const __half* A, const __half* B, float* C,
    const float* bias,   // [N]，每列一个偏置
    int M, int N, int K,
    float alpha, float beta)
{
    const cutlass::half_t* cutlass_A = 
        reinterpret_cast<const cutlass::half_t*>(A);
    const cutlass::half_t* cutlass_B = 
        reinterpret_cast<const cutlass::half_t*>(B);

    CutlassGemmV2 gemm_op;

    // alpha=1, beta=1：D = 1*(A*B) + 1*bias
    typename EpilogueOp::Params epilogue_params(alpha, beta);

    // GemmUniversal 支持 bias 通过 C 矩阵 broadcast 实现：
    // 将 bias 作为 C，ldc=0 → 每行复用同一行（broadcast 到所有行）
    typename CutlassGemmV2::Arguments args(
        {M, N, K},
        {cutlass_A, K},
        {cutlass_B, N},
        {bias, 0},           // C = bias，ldc=0 触发 broadcast
        {C, N},              // D = 输出
        epilogue_params
    );

    cutlass::Status status = gemm_op.can_implement(args);
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "[cutlass_v2] can_implement failed: %d\n",
                (int)status);
        return;
    }

    status = gemm_op(args);
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "[cutlass_v2] gemm failed: %d\n", (int)status);
    }
}