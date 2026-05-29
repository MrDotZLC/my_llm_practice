# Performance Analysis Report

**Project:** llm-kernel-bench  
**Hardware:** NVIDIA GTX 1660 Ti, SM75 (Turing), FP32 peak 5.44 TFLOPS, 288 GB/s HBM bandwidth  
**Environment:** WSL2 + WDDM, clock locked at 300 MHz (peak 1770 MHz); all absolute TFLOPS ≈ 17% of native. Relative speedups are environment-independent.

---

## Table of Contents

1. [Hardware Roofline Model](#1-hardware-roofline-model)
2. [SGEMM Optimization Chain](#2-sgemm-optimization-chain)  
   2.1 [v1 → v2: Shared Memory Tiling](#21-v1--v2-shared-memory-tiling)  
   2.2 [v2 → v3: Thread Coarsening](#22-v2--v3-thread-coarsening)  
   2.3 [v3 → v4: Vectorized Load + Bank Conflict Elimination](#23-v3--v4-vectorized-load--bank-conflict-elimination)  
   2.4 [v4 → v5: Double Buffering](#24-v4--v5-double-buffering)  
   2.5 [v5 → v6: Large Tile — Crossing the Ridge Point](#25-v5--v6-large-tile--crossing-the-ridge-point)  
3. [WMMA Optimization Chain](#3-wmma-optimization-chain)
4. [MMA PTX Optimization Chain](#4-mma-ptx-optimization-chain)
5. [CUTLASS Validation](#5-cutlass-validation)
6. [FlashAttention Optimization Chain](#6-flashattention-optimization-chain)  
   6.1 [v1: Standard Attention Baseline](#61-v1-standard-attention-baseline)  
   6.2 [v2: Online Softmax + KV Tiling](#62-v2-online-softmax--kv-tiling)  
   6.3 [v3: MMA PTX Acceleration](#63-v3-mma-ptx-acceleration)  
   6.4 [v4: Multi-Head, Causal, Variable head_dim](#64-v4-multi-head-causal-variable-head_dim)  
7. [Cross-Kernel Lessons Learned](#7-cross-kernel-lessons-learned)

---

## 1. Hardware Roofline Model

The GTX 1660 Ti Roofline parameters:

| Metric | Value |
|--------|-------|
| FP32 peak compute | 5.44 TFLOPS |
| FP16 Tensor Core peak | ~43.5 TFLOPS (not activated under WSL2) |
| HBM bandwidth | 288 GB/s |
| Ridge Point (FP32) | 5440 / 288 ≈ **18.9 FLOP/B** |
| Ridge Point (FP16 TC) | 43500 / 288 ≈ **151 FLOP/B** |

**Arithmetic Intensity (AI) for GEMM:**

For an M×N×K matrix multiplication with tile size BM×BN×BK:

$$
\text{AI}_{\text{tile}} = \frac{2 \cdot BM \cdot BN \cdot BK}{(BM + BN) \cdot BK \cdot \text{sizeof}(T)}
$$

At large BM=BN, this simplifies to:

$$
\text{AI}_{\text{tile}} \approx \frac{BM}{2 \cdot \text{sizeof}(T)} \quad \text{(FLOP/B)}
$$

| Tile Config | Dtype | AI (FLOP/B) | FP32 Ridge (18.9) | TC Ridge (151) |
|-------------|-------|-------------|-------------------|----------------|
| BM=BN=64 | FP32 | 16 | Below | — |
| BM=BN=128 | FP32 | 32 | **Above** | — |
| BM=BN=128 | FP16 | 64 | — | Below |
| BM=BN=256 | FP16 | 128 | — | Below |

This explains why v6 (BM=BN=128) is the only version that changes the bottleneck from memory-bound to compute-bound for FP32 CUDA Cores.

---

## 2. SGEMM Optimization Chain

### Summary Table (M=N=K=1024)

| Version | TFLOPS | Peak% | Key Technique |
|---------|--------|-------|---------------|
| v1 naive | 0.32 | 5.9% | Baseline |
| v2 smem | 0.57 | 10.5% | Shared memory tiling |
| v3 coarsen | 1.13 | 20.8% | Thread coarsening (TM=TN=4) |
| v4 vec | 1.89 | 34.7% | float4 + smem_A transpose |
| v5 double_buf | 1.91 | 35.1% | Double buffering |
| v6 large_tile | 2.53 | 46.5% | BM=BN=128, cross ridge point |
| cuBLAS FP32 | ~2.5 | ~46% | Reference |

---

### 2.1 v1 → v2: Shared Memory Tiling

**Problem:** v1 loads each element of A and B from global memory for every multiply-accumulate. For an M×N×K GEMM:

$$
\text{Global memory reads (v1)} = 2 \cdot M \cdot N \cdot K \cdot \text{sizeof(float)} \quad \text{bytes}
$$

Each of the MN output elements requires K reads from A's row and K reads from B's column, with no reuse.

**Solution:** Tile A and B into BM×BK and BK×BN shared memory blocks. Each tile is loaded once and reused BM (or BN) times:

$$
\text{Global memory reads (v2)} = \left(\frac{M}{BM} \cdot BM \cdot BK + \frac{N}{BN} \cdot BK \cdot BN\right) \cdot \frac{K}{BK} \cdot \text{sizeof(float)}
$$

$$
= (M + N) \cdot K \cdot \text{sizeof(float)}
$$

**Reduction ratio** with BM=BN=T:

$$
\frac{\text{v2}}{\text{v1}} = \frac{(M+N) \cdot K}{2MNK} \approx \frac{1}{T} \quad (M=N \gg 1)
$$

At BM=BN=32, theoretical read reduction ≈ 32×. Observed speedup: **1.78×** (limited by synchronization overhead at small tile size and low ILP).

**Tile parameters:** BM=BN=BK=32, block=(32,32), smem=8 KB.

---

### 2.2 v2 → v3: Thread Coarsening

**Problem:** In v2, each thread computes one output element. The register file is underutilized and the instruction-level parallelism (ILP) is 1.

**Solution:** Each thread computes a TM×TN (4×4=16) submatrix of the output tile via outer product accumulation:

```
for k_step in [0, BK):
    for m in [0, TM):      // load A[m][k_step] once → reuse TN times
        for n in [0, TN):  // load B[k_step][n] once → reuse TM times
            C[m][n] += A[m][k_step] * B[k_step][n]
```

**ILP gain:** 16 independent FMAs in flight per thread per k-step. The register file holds TM+TN=8 loaded values and TM×TN=16 accumulators simultaneously, hiding ALU latency.

**Tile parameters:** BM=BN=64, BK=32, TM=TN=4, block=(16,16), smem=16 KB.  
**Observed speedup:** 1.98× over v2.

---

### 2.3 v3 → v4: Vectorized Load + Bank Conflict Elimination

**Two independent improvements applied together:**

#### float4 Vectorized Global Load

Replacing 4 individual 32-bit loads with one 128-bit `LDG.E.128` instruction:
- Reduces load instruction count by 4×
- Saturates the 128-bit global memory bus per transaction
- Each thread loads one float4 = 16 bytes per global load

#### smem_A Transpose + Bank Conflict Analysis

In v3, smem_A is stored row-major: `smem_A[BK][BM]`. The inner loop accesses `smem_A[k][threadRow * TM + m]`, stepping along the M dimension. With BM=64 and 32 banks × 4 bytes = 128-byte stride, consecutive threads in a warp access the same bank → **4-way bank conflict** on every smem_A read.

**Fix:** Store smem_A transposed as `smem_A[BM][BK]`. The inner loop now reads `smem_A[threadRow * TM + m][k]`, which steps along the contiguous K dimension — consecutive warp threads access consecutive banks with no conflict.

**Combined effect:** +67% over v3 (0.57 TFLOPS → 1.89 TFLOPS per se from v2 baseline).

---

### 2.4 v4 → v5: Double Buffering

**Motivation:** Overlap the shared memory load for tile `k+1` with the computation of tile `k`, hiding global memory latency.

**Implementation:** Allocate 2× smem (32 KB total), alternate between ping/pong buffers:

```
prefetch tile[0] → smem[0]
for k in [1, K/BK):
    async_load tile[k] → smem[k % 2]  // issue early
    __syncthreads()
    compute smem[(k-1) % 2]            // overlap with above
__syncthreads()
compute smem[(K/BK-1) % 2]            // drain last tile
```

**Why the gain is marginal (+0.8%):** At BK=32, each compute tile requires:

$$
\text{FMAs per thread per tile} = BK \cdot TM \cdot TN = 32 \times 4 \times 4 = 512
$$

At 300 MHz and 2 FMAs/cycle, compute time ≈ 853 ns per tile. The global memory latency for a BK=32 tile is ~200–400 cycles. Since compute time >> load time at this tile size, the kernel is already effectively compute-bound at v4 — double buffering has no latency to hide.

**Conclusion:** Double buffering yields meaningful gains only when BK is large enough that load latency is non-trivial relative to compute time. At BK=64 or BK=128, the benefit would be more significant.

---

### 2.5 v5 → v6: Large Tile — Crossing the Ridge Point

**This is the only version transition that changes the bottleneck category.**

**Tile change:** BM=BN: 64 → 128, BK: 32 → 16.

**Arithmetic Intensity:**

$$
\text{AI}_{v5} = \frac{2 \times 64 \times 64 \times 32}{(64 + 64) \times 32 \times 4} = 16 \text{ FLOP/B}
$$

$$
\text{AI}_{v6} = \frac{2 \times 128 \times 128 \times 16}{(128 + 128) \times 16 \times 4} = 32 \text{ FLOP/B}
$$

With the FP32 ridge point at 18.9 FLOP/B:
- v5 AI=16 < 18.9 → **memory-bound**
- v6 AI=32 > 18.9 → **compute-bound**

**Observed speedup: +32.5%** (1.91 → 2.53 TFLOPS). The remaining gap to cuBLAS (~2.5 TFLOPS) is explained by:

- **Occupancy:** smem 32 KB / SM → max 2 blocks/SM → occupancy 50% (hardware limit: 4 blocks/SM at this register count)
- **Wave quantization:** At M=N=1024 with BM=BN=128, the grid has 8×8=64 blocks. GTX 1660 Ti has 24 SMs → 3 full waves (3×24=72 ≥ 64, so 2 full waves + a partial wave). The partial wave (16 blocks on 16 SMs) runs at ~67% utilization → ~7% overall throughput loss.

---

## 3. WMMA Optimization Chain

**Hardware context:** Under WSL2, WMMA instructions fall back to CUDA Core emulation. The Tensor Core pipeline is not activated. This means:
- smem tiling adds synchronization overhead with no compute benefit → v2 not faster than v1
- Warp coarsening (v3) still helps by reducing instruction overhead and improving ILP even without TC
- Double buffering (v4) adds marginal gain over v3 (+1.4%) for the same reasons as SGEMM v5

| Version | TFLOPS | vs cuBLAS FP16 | Key Technique |
|---------|--------|----------------|---------------|
| v1 naive | 0.41 | 0.97× | Global memory direct |
| v2 smem | 0.41 | 0.97× | smem tiling (no TC benefit) |
| v3 warp_coarsen | 0.70 | 1.67× | 2×2 fragment per warp |
| v4 double_buf | 0.71 | 1.68× | smem double buffering |

**Expected behavior in native Linux (TC activated):** v2 should outperform v1 significantly, and the entire chain should show 8–10× uplift over CUDA Core baselines, approaching TC ridge point behavior.

---

## 4. MMA PTX Optimization Chain

MMA PTX (`mma.sync.aligned.m16n8k8`) bypasses the WMMA abstraction layer, enabling explicit control over fragment layout and register allocation.

| Version | TFLOPS | vs cuBLAS FP16 | Key Technique |
|---------|--------|----------------|---------------|
| v1 naive | 0.77 | 1.82× | Manual B packing with `make_half2` |
| v2 ldmatrix (BK=8) | 0.65 | 1.53× | smem + `ldmatrix` |
| v2 ldmatrix (BK=16) | 0.70 | 1.67× | BK doubled |
| v3 pipeline | 0.71 | 1.68× | Register prefetch |

**v1 > v2 analysis (WSL2 only):** `ldmatrix` intrinsics and smem synchronization introduce overhead. Without TC acceleration, the compute phase is fast enough (CUDA Core FP16 ≈ FP32 throughput) that smem latency dominates. In a native TC-enabled environment, `ldmatrix` is essential for feeding the TC pipeline at full bandwidth.

**Key PTX implementation detail — accumulator constraint:**

```cpp
// CORRECT: "+f" declares d as both input (c) and output (d)
asm volatile(
    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
    : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
    : "r"(a0),"r"(a1),"r"(b0)
);

// INCORRECT: "=f" tells the compiler acc[] is write-only
// The compiler may alias input and output registers → silent wrong results
```

**B fragment loading — `ldmatrix.trans`:**

The `m16n8k8` instruction expects B in column-major layout. Storing B row-major in smem and applying `.trans` at load time is equivalent to a hardware-accelerated transpose, avoiding a separate smem transpose pass.

---

## 5. CUTLASS Validation

CUTLASS provides a template-based abstraction over MMA PTX. The v1 configuration mirrors the hand-written MMA v3 design:

```cpp
ThreadblockShape = GemmShape<128, 128, 32>
WarpShape        = GemmShape<64, 64, 32>   // NOT <32,32,32>: triggers crosswise assertion
InstructionShape = GemmShape<16, 8, 8>
Stages           = 2
```

| Version | TFLOPS | vs MMA v3 |
|---------|--------|-----------|
| cutlass_v1_basic | 0.711 | 1.007× |
| cutlass_v2_epilogue | 0.705 | 0.999× |
| MMA v3 pipeline | 0.706 | 1.000× |

**Conclusion:** The hand-written MMA v3 implementation matches CUTLASS v1 within 0.7%, validating that the manual PTX implementation is correct and approaches the CUTLASS-optimized baseline. This cross-validation provides confidence that the kernel logic is sound independent of WSL2 performance anomalies.

---

## 6. FlashAttention Optimization Chain

### 6.1 v1: Standard Attention Baseline

Standard scaled dot-product attention materializes the full N×N score matrix:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right) V
$$

**HBM access pattern:** Each element of S = QKᵀ is written to HBM, then read back for softmax, then written again as P, then read for PV. Total HBM access: O(N²).

For N=1024, d=64: S occupies 1024² × 4 bytes = 4 MB — exceeds L2 cache → every element causes an HBM round-trip.

---

### 6.2 v2: Online Softmax + KV Tiling

**Core insight (Dao et al., FlashAttention):** Softmax can be computed incrementally across KV tiles without materializing S. Maintain running statistics (m, l) per query row:

$$
m^{(t)} = \max\!\left(m^{(t-1)},\ \max_j S^{(t)}_j\right)
$$

$$
l^{(t)} = e^{m^{(t-1)}-m^{(t)}} \cdot l^{(t-1)} + \sum_j e^{S^{(t)}_j - m^{(t)}}
$$

$$
O^{(t)} = e^{m^{(t-1)}-m^{(t)}} \cdot O^{(t-1)} + \sum_j e^{S^{(t)}_j - m^{(t)}} \cdot V_j
$$

The correction factor $e^{m^{(t-1)}-m^{(t)}}$ rescales the previous partial output when the running maximum is updated. Final output:

$$
O = \frac{O^{(T)}}{l^{(T)}}
$$

**HBM access reduction:** S is never written to HBM. Only Q, K, V (read once) and O (written once) touch HBM → **O(N) access**.

**Observed speedup over v1:**

| seq_len | v1 (ms) | v2 (ms) | speedup |
|---------|---------|---------|---------|
| 256 | 0.2140 | 0.2689 | 0.80× |
| 512 | 0.7180 | 0.3945 | 1.82× |
| 1024 | 2.9923 | 1.6718 | 1.79× |

At seq_len=256, v2 is slower due to tile setup overhead. v2's benefit is O(N²) vs O(N), which only dominates at larger N. The crossover is between seq_len=256 and 512.

---

### 6.3 v3: MMA PTX Acceleration

Replaces the CUDA Core inner loops for QKᵀ and PV with `mma.m16n8k8` PTX instructions. Block = single warp (32 threads), Br=Bc=16.

**Speedup characteristic:** Unlike SGEMM where WSL2 prevents TC activation, the attention kernel still benefits from the reduced instruction count of MMA (even in CUDA Core mode) because the QKᵀ and PV loops represent a higher fraction of the total kernel time relative to smem overhead.

| seq_len | v2 (ms) | v3 (ms) | speedup |
|---------|---------|---------|---------|
| 256 | 0.2689 | 0.0451 | 5.96× |
| 512 | 0.3945 | 0.1417 | 2.78× |
| 1024 | 1.6718 | 0.3926 | 4.26× |

**v3/v1 cumulative speedup at N=1024: 7.6×.**

---

### 6.4 v4: Multi-Head, Causal, Variable head_dim

Three extensions over v3:

**1. Multi-head grid launch:**
```cpp
dim3 grid(ceil(N / Br), num_heads, batch_size);
// Each block processes one query tile for one head of one batch item
```

**2. Causal mask (register-level):**

Applied after MMA accumulation, before writing S to smem:

```cpp
// For each MMA output position (s_row, s_col):
if (kv_tile_start + s_col > q_tile_start + s_row)
    acc_S[i] = -1e20f;
```

Causal masking at smem level fails because the 16×8 MMA output tile does not map cleanly to the causal triangle boundary when Bc < MMA_N — some threads would overwrite positions already set by other threads. Register-level masking is applied per-thread before any inter-thread communication.

**3. Templated head_dim:**
```cpp
template <int HEAD_DIM>
__global__ void flash_attn_v4_kernel(...)
```
Allows compile-time loop unrolling and register allocation for head_dim ∈ {32, 64, 128}.

**Multi-head benchmark (causal=true):**

| seq_len | head_dim | B×H | latency (ms) | TFLOPS |
|---------|----------|-----|-------------|--------|
| 256 | 64 | 1×1 | 0.0438 | 0.383 |
| 512 | 64 | 2×8 | 0.7609 | 1.411 |
| 1024 | 64 | 1×12 | 2.1508 | 1.498 |
| 256 | 128 | 1×1 | 0.0796 | 0.422 |

---

## 7. Cross-Kernel Lessons Learned

| Observation | Technical Root Cause | Implication |
|-------------|----------------------|-------------|
| smem tiling alone gives diminishing returns without ILP | Single-output-per-thread leaves ALU pipeline ~90% idle | Thread coarsening is the primary ILP lever for GEMM |
| Double buffering only helps when load latency > compute time | At BK=32, FMA compute >> 128-bit LDG latency | Effective at BK≥64; design tile size before adding buffering |
| The ridge point crossing is a phase transition | AI crosses 18.9 FLOP/B → bottleneck switches from BW to FLOP | Tile size selection is the highest-leverage SGEMM optimization |
| Causal mask must be applied at register level in FlashAttention | smem-level masking violates MMA output tile ownership boundaries | Understand hardware data layout before choosing mask application point |
| CUTLASS ≈ hand-written MMA (within 0.7%) | CUTLASS WarpShape/ThreadblockShape maps to the same PTX schedule | Manual PTX provides correct foundation; CUTLASS adds swizzle and pipeline depth |
| WSL2 TC non-activation makes smem overhead visible | Without TC, FP16 compute is as cheap as FP32; smem sync dominates | Optimization design must be validated on target hardware |
| `"+f"` vs `"=f"` in PTX inline assembly is silently wrong | GCC/NVCC register allocator treats `"=f"` as write-only; may alias input | Always use `"+f"` for MMA accumulators used as both C and D |