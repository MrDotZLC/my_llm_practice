#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include "utils.h"

// ----------------------------------------------------------------
// 多层KV Cache，支持FP32和FP16
// 内存布局：[num_layers, 2, max_seq_len, num_heads, head_dim]
//           2 = K(0) 和 V(1)
// ----------------------------------------------------------------
struct KVCache {
    void *data = nullptr;
    int max_seq_len = 0;
    int num_layers = 0;
    int num_heads = 0;
    int head_dim = 0;
    int cur_len = 0;
    bool is_fp16 = false;

    // 单层、单个头的K或V的元素个数
    size_t kv_stride() const {
        return (size_t) max_seq_len * num_heads * head_dim;
    }

    // 第 layer 层 KV 矩阵起始指针
    template <typename T>
    T *k_ptr(int layer) const {
        return reinterpret_cast<T *>(data) + layer * 2 * kv_stride() +
               0 * kv_stride();
    }

    template <typename T>
    T *v_ptr(int layer) const {
        return reinterpret_cast<T *>(data) + layer * 2 * kv_stride() +
               1 * kv_stride();
    }
};

void init_kv_cache(KVCache &cache, int num_layers, int num_heads,
                   int max_seq_len, int head_dim,
                   bool is_fp16 = true);

void free_kv_cache(KVCache &cache);

template <typename T>
void append_kv_cache(KVCache &cache, int layer, T *k_new, T *v_new);
