#include "utils.h"
#include <cuda_runtime.h>
#include <iostream>

int dtype_size(DType t) {
    switch (t) {
        case DType::FP32:   return 4;
        case DType::FP16:   return 2;
        case DType::INT8:   return 1;
        default:            return 4;
    }
}

void allocate_tensor(Tensor& t) {
    t.compute_strides();
    t.bytes = (size_t)t.numel() * dtype_size(t.dtype);
    CUDA_CHECK(cudaMalloc(&t.data, t.bytes));
}

void free_tensor(Tensor& t) {
    if (t.data) {
        CUDA_CHECK(cudaFree(t.data));
        t.data = nullptr;
        t.bytes = 0;
    }
}

void print_gpu_usage() {
    size_t free_mem = 0, total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    size_t used_mem = total_mem - free_mem;
    printf("[GPU Mem] Used: %zu MiB / Total: %zu MiB\n",
           used_mem >> 20, total_mem >> 20);
}