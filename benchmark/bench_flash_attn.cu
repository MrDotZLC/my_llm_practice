#include "attention.h"
#include "benchmark.h"
#include "utils.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <vector>
#include <cstdio>
#include <cmath>
#include <string>

// FlashAttention 系列 benchmark
// verify 策略：
//   v1 GPU vs CPU FP32 参考（输入来自同一 FP16 buffer）容限 1e-2
//   v2 GPU vs v1 GPU 输出                                容限 1e-3
//   v3 GPU vs v2 GPU 输出        

// CPU 参考：标准 attention，支持 causal mask
static void cpu_attention_ref(
    const __half* Q, const __half* K, const __half* V,
    float* O, int seq_len, int head_dim, bool causal)
{
    const float scale = 1.f / sqrtf((float) head_dim);
    std::vector<float> S(seq_len);

    for (int i = 0; i < seq_len; i++) {
        float max_val = -1e30f;
        for (int j = 0; j < seq_len; j++) {
            if (causal && j > i) {
                S[j] = -1e20f;
                continue;
            }
            float dot = 0.f;
            for (int d = 0; d < head_dim; d++) {
                dot += __half2float(Q[i * head_dim + d]) *
                       __half2float(K[j * head_dim + d]);
            }
            S[j] = dot * scale;
            max_val = fmaxf(max_val, S[j]);
        }
        float sum = 0.f;
        for (int j = 0; j < seq_len; j++) {
            S[j] = (causal && j > i) ? 0.f : expf(S[j] - max_val);
            sum += S[j];
        }
        for (int d = 0; d < head_dim; d++) {
            float out = 0.f;
            for (int j = 0; j <= (causal ? i : seq_len - 1); j++) {
                out += S[j] / sum * __half2float(V[j * head_dim + d]);
            }
            O[i * head_dim + d] = out;
        }
    }
}

static bool verify(
    const float* gpu, const float* cpu,
    int seq_len, int head_dim, const std::string& name)
{
    const float tol = 1e-2f;   // FP16 softmax 误差较大，容限放宽
    float max_err = 0.f;
    int err_row = -1, err_col = -1;

    for (int i = 0; i < seq_len * head_dim; i++) {
        float err = std::fabs(gpu[i] - cpu[i]);
        if (err > max_err) {
            max_err = err;
            err_row = i / head_dim;
            err_col = i % head_dim;
        }
    }
    bool pass = max_err <= tol;
    printf("  [verify] %-30s max_err=%.6f tol=%.6f [%s]",
           name.c_str(), max_err, tol, pass ? "PASS" : "FAIL");
    if (!pass)
        printf("  <- [%d,%d] gpu=%.6f cpu=%.6f",
               err_row, err_col,
               gpu[err_row*head_dim+err_col],
               cpu[err_row*head_dim+err_col]);
    printf("\n");
    return pass;
}

// 工具：device __half buffer → host float buffer
static void copy_output(
    const __half* d_src, float* h_dst, int n)
{
    std::vector<__half> tmp(n);
    CUDA_CHECK(cudaMemcpy(tmp.data(), d_src,
                          n * sizeof(__half), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++)
        h_dst[i] = __half2float(tmp[i]);
}


static void bench_one_size(int seq_len, int head_dim) {

    printf("\n========================================\n");
    printf(" seq_len=%d  head_dim=%d\n", seq_len, head_dim);
    printf("========================================\n");

    // FLOPs：QK^T + softmax(近似) + PV
    // QK^T: 2 * seq_len * seq_len * head_dim
    // PV:   2 * seq_len * seq_len * head_dim
    const double flops = 4.0 * seq_len * seq_len * head_dim;
    const int    n     = seq_len * head_dim;

    // ---- 分配 device 内存 ----
    __half *dQ, *dK, *dV, *dO;
    CUDA_CHECK(cudaMalloc(&dQ, n * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dK, n * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dV, n * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dO, n * sizeof(__half)));

    // ---- 生成随机数，直接存为 FP16 ----
    std::vector<__half> hQ(n), hK(n), hV(n);
    for (auto& v : hQ) v = __float2half((float)rand() / RAND_MAX - 0.5f);
    for (auto& v : hK) v = __float2half((float)rand() / RAND_MAX - 0.5f);
    for (auto& v : hV) v = __float2half((float)rand() / RAND_MAX - 0.5f);

    CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), n * sizeof(__half),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, hK.data(), n * sizeof(__half),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, hV.data(), n * sizeof(__half),
                          cudaMemcpyHostToDevice));
    
    // ---- CPU 参考 ----
    const bool do_verify = (seq_len <= 256);
    std::vector<float> hO_cpu(n, 0.f);
    // std::vector<float> hO_gpu(n, 0.f);  // 当前版本输出（临时）

    if (do_verify) {
        printf("  [verify] running CPU reference...\n");
        cpu_attention_ref(hQ.data(), hK.data(), hV.data(),
                          hO_cpu.data(), seq_len, head_dim, false);
    } else {
        printf("  [verify] skipped\n");
    }

    std::vector<BenchResult> results;

#define RUN_BENCH_ATTN(label, kernel_fn, reset_fn)                        \
    do {                                                                    \
        reset_fn;                                                           \
        BenchConfig cfg;                                                    \
        cfg.warmup_iters = 10;                                               \
        cfg.bench_iters  = 100;                                              \
        cfg.flops        = flops;                                           \
        auto result = run_bench(label, [&]() { kernel_fn; }, cfg, 0.f);    \
        CUDA_CHECK(cudaGetLastError());                                     \
        CUDA_CHECK(cudaDeviceSynchronize());                                \
        results.push_back(result);                                          \
        if (do_verify) {                                                    \
            std::vector<__half> hO_half(seq_len*head_dim);                 \
            std::vector<float> hO_gpu_local(seq_len*head_dim, 0.f); /* 隔离 */\
            CUDA_CHECK(cudaMemcpy(hO_half.data(), dO,                      \
                       seq_len*head_dim*sizeof(__half),                     \
                       cudaMemcpyDeviceToHost));                            \
            for (int i = 0; i < seq_len*head_dim; i++)                     \
                hO_gpu_local[i] = __half2float(hO_half[i]);                      \
            verify(hO_gpu_local.data(), hO_cpu.data(),                           \
                   seq_len, head_dim, label);                               \
        }                                                                   \
    } while (0)

    RUN_BENCH_ATTN(
        "flash_attn_v1_naive",
        flash_attn_v1_naive(dQ, dK, dV, dO, seq_len, head_dim),
        CUDA_CHECK(cudaMemset(dO, 0, seq_len*head_dim*sizeof(__half)))
    );

    RUN_BENCH_ATTN(
        "flash_attn_v2_tiled",
        flash_attn_v2_tiled(dQ, dK, dV, dO, seq_len, head_dim),
        CUDA_CHECK(cudaMemset(dO, 0, seq_len*head_dim*sizeof(__half)))
    );

    RUN_BENCH_ATTN(
        "flash_attn_v3_mma",
        flash_attn_v3_mma(dQ, dK, dV, dO, seq_len, head_dim),
        CUDA_CHECK(cudaMemset(dO, 0, seq_len*head_dim*sizeof(__half)))
    );

    print_table(results);

    FILE* fp = fopen(PROJECT_ROOT_DIR "/results/flash_attn_bench.csv", "a");
    if (fp) {
        for (auto& r : results)
            fprintf(fp, "%d,%d,%s,%.4f,%.4f,%.4f,%.4f\n",
                    seq_len, head_dim, r.name.c_str(),
                    r.latency_ms, r.tflops, r.bandwidth_gb_s, r.vs_baseline);
        fclose(fp);
    }

    CUDA_CHECK(cudaFree(dQ)); CUDA_CHECK(cudaFree(dK));
    CUDA_CHECK(cudaFree(dV)); CUDA_CHECK(cudaFree(dO));

#undef RUN_BENCH_ATTN
}

static void bench_v4(int seq_len, int head_dim,
                     int batch_size, int num_heads, bool causal)
{
    printf("\n========================================\n");
    printf(" v4 | seq=%d hd=%d B=%d H=%d causal=%s\n",
           seq_len, head_dim, batch_size, num_heads,
           causal ? "true" : "false");
    printf("========================================\n");

    const int n     = seq_len * head_dim;
    const int total = batch_size * num_heads * n;
    const double flops =
        4.0 * batch_size * num_heads * (double)seq_len * seq_len * head_dim;

    __half *dQ, *dK, *dV, *dO;
    CUDA_CHECK(cudaMalloc(&dQ, total * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dK, total * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dV, total * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dO, total * sizeof(__half)));

    std::vector<__half> hQ(total), hK(total), hV(total);
    for (auto& v : hQ) v = __float2half((float)rand()/RAND_MAX - 0.5f);
    for (auto& v : hK) v = __float2half((float)rand()/RAND_MAX - 0.5f);
    for (auto& v : hV) v = __float2half((float)rand()/RAND_MAX - 0.5f);

    CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), total*sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, hK.data(), total*sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, hV.data(), total*sizeof(__half), cudaMemcpyHostToDevice));

    // ---- 修正 1：全量开辟 CPU 验证空间，覆盖所有 Batch 和 Head ----
    const bool do_verify = (seq_len <= 256);
    std::vector<float> hO_cpu(total, 0.f); 

    if (do_verify) {
        printf("  [verify] running CPU reference for all heads...\n");
        // 逐个 Head 跑算力对齐，确保 Stride 逻辑无误
        for (int b = 0; b < batch_size; b++) {
            for (int h = 0; h < num_heads; h++) {
                int offset = (b * num_heads + h) * n;
                // 注意：请根据你实际的 CPU 函数名调整（例如 cpu_attention_ref_causal）
                cpu_attention_ref(hQ.data() + offset, 
                                  hK.data() + offset, 
                                  hV.data() + offset,
                                  hO_cpu.data() + offset, 
                                  seq_len, head_dim, causal);
            }
        }
    } else {
        printf("  [verify] skipped\n");
    }

    // benchmark
    BenchConfig cfg;
    cfg.warmup_iters = 10;
    cfg.bench_iters  = 100;
    cfg.flops        = flops;

    // ---- 修正 2：在正式性能测试前再次清零，确保排除干扰 ----
    CUDA_CHECK(cudaMemset(dO, 0, total * sizeof(__half)));
    
    auto result = run_bench("flash_attn_v4_full",
        [&]() {
            flash_attn_v4_full(dQ, dK, dV, dO,
                               batch_size, num_heads,
                               seq_len, head_dim, causal);
        }, cfg, 0.f);

    print_result(result);
    FILE* fp = fopen(PROJECT_ROOT_DIR "/results/flash_attn_v4_bench.csv", "a");
    if (fp) {
        fprintf(fp, "%d,%d,%d,%d,%s,%s,%.4f,%.4f,%.4f\n",
                seq_len, head_dim, batch_size, num_heads,
                causal ? "true" : "false",
                result.name.c_str(),
                result.latency_ms,
                result.tflops,
                result.bandwidth_gb_s);
        fclose(fp);
    }

    // ---- 修正 3：拉回完整大小的 GPU 数据进行全局对齐比对 ----
    if (do_verify) {
        std::vector<__half> hO_half(total);
        std::vector<float> hO_gpu(total);
        
        CUDA_CHECK(cudaMemcpy(hO_half.data(), dO, total * sizeof(__half), cudaMemcpyDeviceToHost));
        
        for (int i = 0; i < total; i++) {
            hO_gpu[i] = __half2float(hO_half[i]);
        }
        
        // 传入 total_elements 进行全量验证
        verify(hO_gpu.data(), hO_cpu.data(), batch_size * num_heads * seq_len, head_dim,
               "flash_attn_v4_full");
    }

    CUDA_CHECK(cudaFree(dQ)); CUDA_CHECK(cudaFree(dK));
    CUDA_CHECK(cudaFree(dV)); CUDA_CHECK(cudaFree(dO));
}

int main() {
    FILE* fp = fopen(PROJECT_ROOT_DIR "/results/flash_attn_bench.csv", "w");
    if (fp) {
        fprintf(fp, "seq_len,head_dim,kernel,latency_ms,tflops,bandwidth_gb_s,vs_baseline\n");
        fclose(fp);
    }
    FILE* fp2 = fopen(PROJECT_ROOT_DIR "/results/flash_attn_v4_bench.csv", "w");
    if (fp2) {
        fprintf(fp2, "seq_len,head_dim,batch_size,num_heads,causal,"
                    "kernel,latency_ms,tflops,bandwidth_gb_s\n");
        fclose(fp2);
    }

    // 典型 LLM attention 规模
    // head_dim 固定 64（v3 硬编码），seq_len 变化
    bench_one_size(128,  64);
    bench_one_size(256,  64);
    bench_one_size(512,  64);
    bench_one_size(1024, 64);

    // v4：各配置组合
    bench_v4(16, 64, 1, 1, true);
    // causal=false，验证与 v3 等价
    bench_v4(256,  64,  1, 1, false);
    bench_v4(256,  64,  1, 1, true);   // causal

    // 不同 head_dim
    bench_v4(256,  32,  1, 1, true);
    bench_v4(256, 128,  1, 1, true);

    // multi-head
    bench_v4(512,  64,  2, 8, true);
    bench_v4(1024, 64,  1, 12, true);

    return 0;
}