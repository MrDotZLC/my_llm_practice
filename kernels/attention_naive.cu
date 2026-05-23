#include <cuda_runtime.h>

__global__ void attention_naive(
    float* q,
    float* k,
    float* v,
    float* out,
    int seq_len,
    int dim
) {
    int idx = blockIdx.x;
    
}