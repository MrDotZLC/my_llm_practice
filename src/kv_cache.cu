#include "kv_cache.h"
#include <cuda_runtime.h>

void init_kv_cache(KVCache &cache, int num_layers, int num_heads,
                   int max_seq_len, int head_dim, bool is_fp16) {
    cache.num_layers    = num_layers;
    cache.num_heads     = num_heads;
    cache.max_seq_len   = max_seq_len;
    cache.head_dim      = head_dim;
    cache.cur_len       = 0;
    cache.is_fp16       = is_fp16;

    // 总大小：num_layers * 2(K+V) * max_seq_len * num_heads * head_dim
    size_t elem_bytes = is_fp16 ? sizeof(__half) : sizeof(float); 
    size_t total = (size_t)num_layers * 2 * max_seq_len * num_heads * head_dim;
    CUDA_CHECK(cudaMalloc(&cache.data, total * elem_bytes));
    CUDA_CHECK(cudaMemset(cache.data, 0, total * elem_bytes));
}

void free_kv_cache(KVCache &cache) {
    if (cache.data) {
        CUDA_CHECK(cudaFree(cache.data));
        cache.data = nullptr;
    }
}

template<typename T>
void append_kv_cache(KVCache& cache, int layer, T* k_new, T* v_new) {
    if (cache.cur_len >= cache.max_seq_len) {
        fprintf(stderr, "[KVCache] overflow: cur_len=%d >= max_seq_len=%d\n", cache.cur_len, cache.max_seq_len);
        exit(EXIT_FAILURE);
    }

    size_t head_elems = (size_t)cache.num_heads * cache.head_dim;
    size_t offset    = (size_t)cache.cur_len * head_elems;

    cudaMemcpy(cache.k_ptr<T>(layer) + offset, k_new, head_elems * sizeof(T),
               cudaMemcpyDeviceToDevice);
    cudaMemcpy(cache.v_ptr<T>(layer) + offset, v_new, head_elems * sizeof(T),
               cudaMemcpyDeviceToDevice);
}

template void append_kv_cache<float>(KVCache&, int, float*, float*);
template void append_kv_cache<__half>(KVCache&, int, __half*, __half*);