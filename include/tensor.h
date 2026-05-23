#pragma once
#include <cuda_runtime.h>
#include <vector>
#include "dtype.h"

struct Tensor {
    void*                   data = nullptr;
    std::vector<int>        shape;
    std::vector<int>        stride;
    size_t                  bytes = 0;
    DType                   dtype = DType::FP32;
    bool                    on_device = true;

    int numel() const {
        int n = 1;
        for (auto s : shape) {
            n *= s;
        }
        return n;
    }

    // 构造row-major stride，shape确定后调用一次
    void compute_strides() {
        stride.resize(shape.size());
        int s = 1;
        for (int i = (int)shape.size() - 1; i >= 0; i--) {
            stride[i] = s;
            s *= shape[i];
        }
    }

    int offset(const std::vector<int>& idx) const {
        int off = 0;
        for (size_t i = 0; i < idx.size(); i++) {
            off += idx[i] * stride[i];
        }
        return off;
    }
};
