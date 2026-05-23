#pragma once
#include "tensor.h"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// ----------------------------------------------------------------
// CUDA错误检查：任何CUDA API调用都必须包在这个宏里
// ----------------------------------------------------------------
#define CUDA_CHECK(call)                                          \
    do {                                                          \
        cudaError_t err = (call);                                 \
        if (err != cudaSuccess) {                                 \
            fprintf(stderr, "[CUDA_CHECK] %s:%d  %s\n",           \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE);                                   \
        }                                                         \
    } while (0)

#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())

int dtype_size(DType t);
void allocate_tensor(Tensor& t);
void free_tensor(Tensor& t);
void print_gpu_usage();
