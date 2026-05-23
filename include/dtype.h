#pragma once
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

enum class DType {
    FP32,
    FP16,
    INT8
};

// dtype到C++类型的映射，kernel模板参数用
template<DType D> struct DTypeTraits;
template<> struct DTypeTraits<DType::FP32> { using type = float; };
template<> struct DTypeTraits<DType::FP16> { using type = __half; };
template<> struct DTypeTraits<DType::INT8> { using type = int8_t; };
