#include "gemm.h"

#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/util/host_tensor.h>

// CUTLASS v1：device::Gemm 模板，FP16 输入 FP32 accumulate
// 对标手写 MMA v2/v3，验证 CUTLASS 分层抽象的正确性

using ElementA           = cutlass::half_t;
using ElementB           = cutlass::half_t;
using ElementC           = float;
using ElementAccumulator = float;

using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::RowMajor;
using LayoutC = cutlass::layout::RowMajor;

// Epilogue：D = alpha * (A*B) + beta * C
// LinearCombination 是最基础的 epilogue，对应 cuBLAS 的 alpha/beta
using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
    ElementC,       // 输出类型
    128 / cutlass::sizeof_bits<ElementC>::value,  // 向量化宽度（float→4）
    ElementAccumulator, // A*B 的类型
    ElementAccumulator  // C 的类型
>;

// OperatorClass：使用 Tensor Core
using OperatorClass = cutlass::arch::OpClassTensorOp;

// ArchTag：SM75
using ArchTag = cutlass::arch::Sm75;

// Tile 尺寸
using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 32>;
using WarpShape        = cutlass::gemm::GemmShape<32, 32, 32>;
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 8>;

// 完整 Gemm 类型
using CutlassGemm = cutlass::gemm::device::Gemm<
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
    2    // Stages：2-stage pipeline
>;

// Host 入口
void cutlass_hgemm_v1_basic(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha, float beta)
{
    // CUTLASS 使用自己的指针包装类型
    const cutlass::half_t* cutlass_A =
        reinterpret_cast<const cutlass::half_t*>(A);
    const cutlass::half_t* cutlass_B =
        reinterpret_cast<const cutlass::half_t*>(B);

    CutlassGemm gemm_op;

    // alpha=1, beta=0：纯矩阵乘，不累加旧 C
    typename CutlassGemm::Arguments args(
        {M, N, K},              // problem size
        {cutlass_A, K},         // A + lda
        {cutlass_B, N},         // B + ldb
        {C, N},                 // C + ldc（输入，beta 用）
        {C, N},                 // D + ldd（输出）
        {1.0f, 0.0f}            // alpha, beta
    );

    // 检查参数合法性
    cutlass::Status status = gemm_op.can_implement(args);
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "[cutlass_v1] can_implement failed: %d\n",
                (int)status);
        return;
    }

    // 执行
    status = gemm_op(args);
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "[cutlass_v1] gemm failed: %d\n", (int)status);
    }
}