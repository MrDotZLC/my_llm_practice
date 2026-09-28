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
│   ├── gemm.h          # 全部 GEMM kernel 的对外声明
│   ├── attention.h
│   ├── benchmark.h     # run_bench / BenchResult 计时工具
│   ├── tensor.h
│   ├── kv_cache.h
│   ├── my_epilogue.h
│   ├── utils.h
│   ├── dtype.h
│   └── hello.h
├── src/                # 工具类源文件 / Utility source files
│   ├── utils.cu
│   ├── kv_cache.cu
│   └── hello.cpp
├── kernels/
│   ├── cuda_core_sgemm/   # FP32 CUDA Core SGEMM v1–v7（含学习路径文档）
│   ├── cublas_gemm/       # cuBLAS 基线
│   ├── wmma/              # FP16 WMMA hgemm v1–v4
│   ├── mma/               # FP16 MMA PTX hgemm v1–v4
│   ├── cutlass/           # CUTLASS hgemm v1–v2
│   └── flash_attention/   # FlashAttention v1–v4（含文档）
├── benchmark/          # Harness: memory alloc, kernel dispatch, stats
│   ├── bench_sgemm_cuda_core.cu
│   ├── bench_hgemm_wmma.cu
│   ├── bench_hgemm_mma.cu
│   ├── bench_hgemm_cutlass.cu
│   ├── bench_flash_attn.cu
│   └── test_cublas.cpp / test_hello.cpp
├── results/            # 测试结果表格 / CSV benchmark outputs
├── 性能分析.md          # 性能分析报告 / Detailed analysis report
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

* **绝对 TFLOPS 随温度/时钟漂移：** 历史上出现过 WDDM 锁频，把性能压到原生峰值的约 17%。2026-09-28 用 Driver 560.94 复测，锁频已解除——cuBLAS FP32 可达 3.5~4.7 TFLOPS（5.44 TFLOPS 峰值的 65%~86%）——但同一台机器上仍会随温度漂移：本文旧表（1024³）的绝对值就比本次重跑高 30%~60%（v4 1.89 vs 1.34、cuBLAS ~2.5 vs 1.53），这是测量时机器更冷，不是算法差异。**跨版本比较只用同一进程内测得的比值。**
* **WSL2 下 Tensor Core 未激活：** FP16 路径的实测性能与 FP32 相当。
* **nsys / ncu 硬件计数器不可用：** 本机的 `ncu` 报 `Unknown Error on device 0`，因此瓶颈定位改用静态 SASS 分析（`cuobjdump -sass`）+ 消融实验（例如把 kernel 的全局访存整体删掉再测）。

旧表里 v1–v6 与 cuBLAS 的绝对 TFLOPS 是在更早、机器更冷的状态下测得的，数值偏高；跨版本加速比仍然有效。
*The older absolute TFLOPS values were measured in an earlier, cooler machine state and read high; relative speedups remain valid.*

---

## Kernel 优化路线 / Kernel Roadmap

### SGEMM — FP32 CUDA Core

全部版本在一次完整运行中重新测量（2026-09-28），按学习路径 2.1 → 2.10 的推进顺序排列：

| 版本 / Version | 核心优化 / Key Optimization | 分块 BM×BN×BK | 1024³ TFLOPS | 4096³ TFLOPS | 4096³ vs cuBLAS |
| --- | --- | --- | --- | --- | --- |
| v1 naive | 朴素实现，逐元素直读全局内存 | — | 0.23 | 0.25 | 0.09× |
| v2 smem | 共享内存分块（32×32，1 元素/线程） | 32×32×32 | 0.49 | 0.52 | 0.18× |
| v3 coarsen | 线程粗粒化 TM=TN=4 + smem_A 转置 | 64×64×32 | 0.90 | 0.94 | 0.36× |
| v4 vec | float4 向量化搬运 | 64×64×32 | 1.34 | 1.39 | 0.56× |
| v5 swizzle | 标量粒度 swizzle（**无效**，见 2.9） | 64×64×32 | 1.30 | 1.34 | 0.53× |
| v5 padding | smem_A padding，消 8 路写冲突 | 64×64×32 | 1.44 | 1.52 | 0.57× |
| v5 double_buf | 双缓冲 + 寄存器预取 | 64×64×32 | 1.35 | 1.47 | 0.56× |
| v6 large_tile | 128×128 大分块，跨 Roofline 拐点 | 128×128×16 | 1.85 | 2.04 | 0.76× |
| v5 swizzle4 | **float4 粒度 swizzle**（修正 v5 swizzle） | 64×64×32 | 1.41 | 1.64 | 0.61× |
| v7 swizzle8 | **8×8 寄存器分块 + float4 swizzle** | 128×128×32 | **2.13** | **2.33** | **0.87×** |
| cuBLAS FP32 | 官方参考基线 | — | 1.53 | 2.68 | 1.00× |

逐版本的推导见 [GEMM 优化学习路径](kernels/cuda_core_sgemm/GEMM优化学习路径（CUDA Core、WMMA、MMA、CUTLASS）.md) 第 2.9、2.10 节与 [性能分析报告](性能分析.md) 第 2.6、2.7 节。

> **关于 `results/bench_sgemm_cuda_core.csv` 的读法：** harness 做了三件事来保证比值可信——① 每个被测 kernel 前后各测一次 cuBLAS 基线，取两侧平均作为该 kernel 的比值基准；② 每个计时窗口用 `pick_iters()` 拉到 ~1 秒（太短会被 DVFS 瞬态放大，太长机器会进入热平衡）；③ 每个 kernel 正式计时两遍取较小值。表格里的 cuBLAS 行是本尺寸全部基线采样的中位数。
>
> 此前"分块开头测一次基线、再比后面几十秒到几分钟后才跑完的 kernel"的写法会让 `vs_cublas` 失真到 1.5 倍以上、甚至方向反掉（实测 cuBLAS@2048：冷态 4.50 ms → 连续压 40 s 后 7.18 ms）。改完后本次 4096³ 各行的隐含基准落在 48.8~55.5 ms（显示值 51.4 ms）。注意绝对 TFLOPS 仍取决于整机热状态，散热饱和时全表会整体偏低，**跨版本比较请只使用 `vs_cublas` 列**。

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
./bench_sgemm_cuda_core    # SGEMM v1–v7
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
* **Shared memory swizzle must be 128-bit granular:** XOR-ing the *column index* (e.g. `m ^ (k_ & 0x1C)`) does remove the bank conflict, but it also hides address contiguity from the compiler, so `LDS.128` degenerates into scalar loads (+13% instructions) and the kernel ends up *slower* than no swizzle at all. XOR the *float4 group index* instead: `col = (((m>>2) ^ (k_>>2)) << 2) | (m & 3)`. See `sgemm_v5_swizzle4.cu` / `sgemm_v7_swizzle8.cu`.
* **Check smem bytes-per-FLOP before choosing a register tile:** a 4×4 tile needs 1.0 byte/FLOP from smem, which exactly equals this GPU's LDS (128 B/cycle) : FMA (128 FLOP/cycle) ratio — so FMA can never exceed ~50% of peak, no matter how well it is scheduled. Going to 8×8 halves it to 0.5 byte/FLOP and gives a 1.5× speedup.

---

## 性能分析报告 / Performance Analysis Report

**ZH:** 详细的优化决策分析、Roofline 模型推导与经验总结见仓库根目录的 [性能分析.md](性能分析.md)；各 kernel 的逐版本推导见 [kernels/cuda_core_sgemm/GEMM优化学习路径（CUDA Core、WMMA、MMA、CUTLASS）.md](kernels/cuda_core_sgemm/GEMM优化学习路径（CUDA Core、WMMA、MMA、CUTLASS）.md)。  
**EN:** See [性能分析.md](性能分析.md) for the technical breakdown of optimization decisions and roofline analysis, and the per-version walkthrough under `kernels/cuda_core_sgemm/`.
