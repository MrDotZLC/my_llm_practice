# llm-kernel-bench

本项目是一个以 LLM 推理场景为背景的 CUDA Kernel 优化实践记录，系统覆盖 SGEMM、HGEMM（WMMA / MMA PTX / CUTLASS）与 FlashAttention 的逐步优化链路，兼具可运行的 benchmark 框架与完整的性能分析报告。

A hands-on CUDA kernel optimization project covering SGEMM, HGEMM (WMMA / MMA PTX / CUTLASS) and FlashAttention, built as a systematic study of GPU performance engineering for LLM inference.

## 目录 / Table of Contents

* [项目概述 / Project Overview](https://www.google.com/search?q=%23%E9%A1%B9%E7%9B%AE%E6%A6%82%E8%BF%B0--project-overview)
* [目录结构 / Repository Structure](https://www.google.com/search?q=%23%E7%9B%AE%E5%BD%95%E7%BB%93%E6%9E%84--repository-structure)
* [运行环境 / Environment](https://www.google.com/search?q=%23%E8%BF%90%E8%A1%8C%E7%8E%AF%E5%A2%83--environment)
* [Kernel 优化路线 / Kernel Roadmap](https://www.google.com/search?q=%23kernel-%E4%BC%98%E5%8C%96%E8%B7%AF%E7%BA%BF--kernel-roadmap)
* [基准测试结果 / Benchmark Results](https://www.google.com/search?q=%23%E5%9F%BA%E5%87%86%E6%B5%8B%E8%AF%95%E7%BB%93%E6%9E%9C--benchmark-results)
* [构建与运行 / Build & Run](https://www.google.com/search?q=%23%E6%9E%84%E5%BB%BA%E4%B8%8E%E8%BF%90%E8%A1%8C--build--run)
* [注意事项 / Notes](https://www.google.com/search?q=%23%E6%B3%A8%E6%84%8F%E4%BA%8B%E9%A1%B9--notes)
* [性能分析报告 / Performance Analysis Report](https://www.google.com/search?q=%23%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A--performance-analysis-report)

---

## 项目概述 / Project Overview

**ZH:** 本项目以现代 LLM 推理引擎的核心算子（矩阵乘、Attention）为出发点，逐版本引入单项优化，实现对每项技术收益的可控测量。配套轻量级 benchmark 框架提供计时、TFLOPS 计算与 CSV 导出功能。区别于 cuda_practice，本项目聚焦于系统性优化链路，而非单点示例。

**EN:** This project implements and benchmarks a series of GPU kernels motivated by the computational primitives in modern LLM inference engines (GEMM and attention). Each kernel version introduces one targeted optimization, enabling direct, controlled measurement of each technique's impact. A lightweight benchmark harness provides timing, TFLOPS calculation, and CSV export.

---

## 目录结构 / Repository Structure

```text
llm-kernel-bench/
├── include/            # Kernel 与工具类头文件 / Kernel & utility headers
│   ├── gemm.h
│   ├── attention.h
│   ├── benchmark.h
│   ├── utils.h
│   ├── tensor.h
│   └── dtype.h
├── src/                # 工具类源文件 / Utility source files
│   ├── tensor.cpp
│   ├── kv_cache.cu
│   └── utils.cu
├── kernels/
│   ├── gemm/           # SGEMM v1–v6, WMMA v1–v4, MMA v1–v3, CUTLASS v1–v2
│   └── attention/      # FlashAttention v1–v4
├── benchmark/          # Harness: memory alloc, kernel dispatch, stats
│   ├── bench_gemm_cudacore.cu
│   ├── bench_hgemm_wmma.cu
│   ├── bench_hgemm_mma.cu
│   ├── bench_hgemm_cutlass.cu
│   └── bench_flash_attn.cu
├── results/            # 测试结果表格 / CSV benchmark outputs
├── docs/
│   └── PERFORMANCE_ANALYSIS.md   # 性能分析报告 / Detailed analysis report
└── CMakeLists.txt

```

---

## 运行环境 / Environment

| 项目 (Item) | 值 (Value) |
| --- | --- |
| OS | Windows 10 64-bit + WSL2 |
| GPU | NVIDIA GTX 1660 Ti (SM75, Turing) |
| Driver | 560.94 |
| CUDA Toolkit | 12.6.2 |
| CMake | 4.2.1 |
| Editor | VSCode 1.106.1 |
| VSCode Extensions | C/C++, C/C++ Extension Pack, CMake, CMake Tools, Nsight VSCode Edition |

**WSL2 环境限制 (WSL2 Constraints):**

* **WDDM clock lock @ 300 MHz (peak 1770 MHz):** All absolute TFLOPS ≈ 17% of native values.
* **Tensor Core not activated under WSL2:** FP16 paths perform on par with FP32.
* **nsys / ncu hardware counters unavailable:** Roofline verification via relative speedup only.

所有版本间加速比在原生 Linux 环境下仍然有效，绝对 TFLOPS 数据需在原生环境重新测量。
*All relative speedups (inter-version ratios) remain valid. Absolute TFLOPS should be re-measured in a native Linux environment.*

---

## Kernel 优化路线 / Kernel Roadmap

### SGEMM — FP32 CUDA Core

| Version | Key Optimization | BM×BN×BK | TFLOPS | Peak% |
| --- | --- | --- | --- | --- |
| v1 naive | Baseline, global memory | — | 0.32 | 5.9% |
| v2 smem | Shared memory tiling | 32×32×32 | 0.57 | 10.5% |
| v3 coarsen | Thread coarsening (TM=TN=4) | 64×64×32 | 1.13 | 20.8% |
| v4 vec | float4 vectorized load + smem_A transpose | 64×64×32 | 1.89 | 34.7% |
| v5 double_buf | Double buffering | 64×64×32 | 1.91 | 35.1% |
| v6 large_tile | Tile 128×128, cross ridge point | 128×128×16 | 2.53 | 46.5% |
| cuBLAS FP32 | Reference | — | ~2.5 | ~46% |

### HGEMM — FP16 Tensor Core (WMMA API)

| Version | Key Optimization | TFLOPS | vs cuBLAS FP16 |
| --- | --- | --- | --- |
| v1 naive | Global memory direct load | 0.41 | 0.97× |
| v2 smem | Shared memory tiling | 0.41 | 0.97× |
| v3 warp_coarsen | Per-warp 2×2 fragment coarsening | 0.70 | 1.67× |
| v4 double_buf | Shared memory double buffering | 0.71 | 1.68× |

### HGEMM — FP16 MMA PTX

| Version | Key Optimization | TFLOPS | vs cuBLAS FP16 |
| --- | --- | --- | --- |
| v1 naive | Global memory, manual B packing | 0.77 | 1.82× |
| v2 ldmatrix | smem tiling + ldmatrix | 0.70 | 1.67× |
| v3 pipeline | Register prefetch pipelining | 0.71 | 1.68× |

### HGEMM — CUTLASS

| Version | Key Feature | TFLOPS | vs cuBLAS FP16 |
| --- | --- | --- | --- |
| v1 basic | device::Gemm, 2-stage pipeline | 0.711 | 1.68× |
| v2 epilogue | Fused LinearCombinationRelu epilogue | 0.705 | 1.67× |

---

## 基准测试结果 / Benchmark Results

### FlashAttention v1–v3 speedup (head_dim=64, single head):

| seq_len | v1 (ms) | v2 (ms) | v3 (ms) | v3/v1 speedup |
| --- | --- | --- | --- | --- |
| 128 | 0.0795 | 0.0997 | 0.0665 | 1.2× |
| 256 | 0.2140 | 0.2689 | 0.0451 | 4.7× |
| 512 | 0.7180 | 0.3945 | 0.1417 | 5.1× |
| 1024 | 2.9923 | 1.6718 | 0.3926 | 7.6× |

---

## 构建与运行 / Build & Run

```bash
# 克隆并配置 / Clone and configure
git clone https://github.com/<your-username>/llm-kernel-bench.git
cd llm-kernel-bench
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

# 运行 benchmark / Run a benchmark
./bench_gemm_cudacore      # SGEMM v1–v6
./bench_hgemm_wmma         # WMMA v1–v4
./bench_hgemm_mma          # MMA PTX v1–v3
./bench_hgemm_cutlass      # CUTLASS v1–v2
./bench_flash_attn         # FlashAttention v1–v4

```

**Note:** For debugging, disable the debug build configuration in CMakeLists.txt. Debug mode introduces significant overhead and will make optimized kernels appear slower than baseline.
**注意：** 调试时请注释掉 CMakeLists.txt 中的 debug 配置，否则开销会掩盖优化收益。调试需将生成的二进制绝对路径填入 .vscode/launch.json 的 configurations.program 字段。

---

## 注意事项 / Notes

* **mma.sync accumulator constraint:** The d == c in-place accumulation pattern requires "+f" read-write constraints in inline PTX. Using "=f" causes register aliasing and silently produces incorrect results.
* **ldmatrix.trans for B/K fragments:** Row-major smem layout requires .trans to produce the column-major layout expected by mma.m16n8k8.
* **CUTLASS WarpShape:** GemmShape<32,32,32> triggers a crosswise ≤ cache line assertion. Use GemmShape<64,64,32>.
* **Causal mask must be register-level:** A smem-level mask in FlashAttention v4 causes incomplete coverage due to thread assignment asymmetry. Apply mask to accumulator registers after MMA, before writing back to smem.
* **warp_reduce broadcast:** `__shfl_down_sync` leaves the result only in lane 0; an additional `__shfl_sync(..., 0)` is required to broadcast to all lanes.

---

## 性能分析报告 / Performance Analysis Report

**ZH:** 详细的优化决策分析、Roofline 模型推导与经验总结见 docs/PERFORMANCE_ANALYSIS.md。
**EN:** See docs/PERFORMANCE_ANALYSIS.md for a full technical breakdown of optimization decisions, roofline analysis, and lessons learned.