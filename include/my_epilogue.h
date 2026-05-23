#pragma once
#include <cutlass/epilogue/thread/activation.h>
#include <cutlass/epilogue/thread/linear_combination_generic.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>

// bias + ReLU epilogue
// D[i][j] = ReLU(alpha * accum[i][j] + bias[j])
template <
    typename ElementOutput,
    int Count,
    typename ElementAccumulator = float,
    typename ElementBias        = ElementOutput>
class LinearCombinationBiasRelu {
public:
    static int const kCount = Count;

    struct Params {
        ElementAccumulator alpha;
        ElementBias const* bias;   // [N]，每列一个 bias

        Params(ElementAccumulator alpha_, ElementBias const* bias_)
            : alpha(alpha_), bias(bias_) {}
    };

    using FragmentOutput      = cutlass::Array<ElementOutput, kCount>;
    using FragmentAccumulator = cutlass::Array<ElementAccumulator, kCount>;

    CUTLASS_HOST_DEVICE
    LinearCombinationBiasRelu(Params const& params)
        : alpha_(params.alpha), bias_(params.bias) {}

    // 对每个输出元素执行：ReLU(alpha * accum + bias)
    FragmentOutput operator()(
        FragmentAccumulator const& accum,
        int column_offset) const   // column_offset：当前 fragment 对应的列起始
    {
        FragmentOutput output;
        #pragma unroll
        for (int i = 0; i < kCount; i++) {
            float val = float(alpha_) * float(accum[i])
                      + float(bias_[column_offset + i]);
            output[i] = ElementOutput(val > 0.f ? val : 0.f);  // ReLU
        }
        return output;
    }

private:
    ElementAccumulator alpha_;
    ElementBias const* bias_;
}