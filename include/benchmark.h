// include/benchmark.h
#pragma once
#include "utils.h"
#include <cuda_runtime.h>
#include <functional>
#include <string>
#include <vector>
#include <cstdio>

struct BenchConfig {
    int    warmup_iters = 10;
    int    bench_iters  = 100;
    // 目标操作的浮点计算量，用于计算TFLOPS
    // 传0表示不计算TFLOPS（纯带宽类kernel）
    double flops        = 0.0;
    // 目标操作的数据搬运量（bytes），用于计算带宽
    // 传0表示不计算带宽
    double bytes        = 0.0;
};

struct BenchResult {
    std::string name;
    float       latency_ms;       // 单次平均延迟
    float       tflops;           // 0表示未测量
    float       bandwidth_gb_s;   // 0表示未测量
    float       vs_baseline;      // 与基线的比值，1.0=持平，>1.0=更快
};

// 打印单条结果
inline void print_result(const BenchResult& r) {
    printf("  %-30s | lat: %7.3f ms", r.name.c_str(), r.latency_ms);
    if (r.tflops > 0)        printf(" | %6.2f TFLOPS", r.tflops);
    if (r.bandwidth_gb_s > 0) printf(" | %7.2f GB/s",  r.bandwidth_gb_s);
    if (r.vs_baseline > 0)   printf(" | vs_baseline: %.2fx", r.vs_baseline);
    printf("\n");
}

// 打印结果表格（多条对比）
inline void print_table(const std::vector<BenchResult>& results) {
    printf("\n%-30s | %-12s | %-14s | %-12s | %s\n",
           "Kernel", "Latency(ms)", "TFLOPS", "BW(GB/s)", "vs_baseline");
    printf("%s\n", std::string(90, '-').c_str());
    for (auto& r : results) print_result(r);
    printf("\n");
}

// ----------------------------------------------------------------
// 核心         ：统一benchmark执行函数
// fn           ：被测kernel的调用（已绑定参数）
// config       ：warmup/iters/flops/bytes
// name         ：显示名称
// baseline_ms  ：基线延迟（传0表示无基线）
// ----------------------------------------------------------------
inline BenchResult run_bench(const std::string&      name,
                              std::function<void()>   fn,
                              const BenchConfig&      config,
                              float                   baseline_ms = 0.f) {
    // Warmup：让GPU进入稳定状态，排除首次launch开销
    for (int i = 0; i < config.warmup_iters; i++) fn();
    CUDA_CHECK(cudaDeviceSynchronize());

    // 计时
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < config.bench_iters; i++) fn();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    float lat_ms = total_ms / config.bench_iters;

    BenchResult r;
    r.name         = name;
    r.latency_ms   = lat_ms;
    r.tflops        = (config.flops > 0)
                          ? static_cast<float>(config.flops / (lat_ms * 1e-3) / 1e12)
                          : 0.f;
    r.bandwidth_gb_s = (config.bytes > 0)
                           ? static_cast<float>(config.bytes / (lat_ms * 1e-3) / 1e9)
                           : 0.f;
    r.vs_baseline   = (baseline_ms > 0) ? baseline_ms / lat_ms : 0.f;
    return r;
}