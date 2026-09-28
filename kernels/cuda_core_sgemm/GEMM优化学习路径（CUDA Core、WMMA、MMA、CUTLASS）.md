// 其他笔记可访问我的[公开学习笔记](https://github.com/MrDotZLC/learning_journey_notes)
{% raw %}
## 一、硬件数据
1. 架构：Turing（TU116）
2. SM 数量：24
3. CUDA Cores：1536（= 24 × 64）
4. Boost Clock：约 1770 MHz（不同厂商略有浮动）
5. 显存：GDDR6，192-bit
6. 算力峰值：1536×2×1.77×109=5.44 TFLOPS
7. 理论显存带宽：288 GB/s
8. Ridge Point（屋脊点）：18.9FLOP/Byte
$$I_{\text{ridge}} = \frac{\text{算力峰值}}{\text{带宽峰值}} = \frac{5.44 \times 10^{12}}{288 \times 10^9} \approx 18.9 \ \text{FLOP/Byte}$$
9. GEMM 的算术强度：
	GEMM $C = A \times B$ ，矩阵尺寸$M \times N \times K$：

$$\text{浮点运算量} = 2MNK \ \text{FLOP}$$
$$\text{数据搬运量（理论最小）} = (MK + KN + MN) \times \text{sizeof(float)} \ \text{Bytes}$$

	当 M = N = K时：

$$I = \frac{2M^3}{3M^2 \times 4} = \frac{M}{6}$$

|M=N=K|算术强度|瓶颈|
|---|---|---|
|64|10.7 FLOP/Byte|带宽瓶颈|
|128|21.3 FLOP/Byte|算力瓶颈|
|512|85.3 FLOP/Byte|算力瓶颈|
|1024|170.7 FLOP/Byte|算力瓶颈|
|4096|682.7 FLOP/Byte|算力瓶颈|

## 二、CUDA Core SGEMM

[代码库](https://github.com/MrDotZLC/my_llm_practice/tree/main/kernels/cuda_core_sgemm)

### 版本对比总表

全部版本在一次完整运行中重新测量（2026-09-28，`results/bench_sgemm_cuda_core.csv`），按下面的章节顺序排列：

| 版本 | 核心优化技术 | 分块 BM×BN×BK | 1024³ TFLOPS | 4096³ TFLOPS | 4096³ vs cuBLAS | 详见 |
|---|---|---|---|---|---|---|
| v1 naive | 朴素实现，逐元素直读全局内存 | — | 0.23 | 0.25 | 0.09× | 2.1 |
| v2 smem | 共享内存分块（32×32，1 元素/线程） | 32×32×32 | 0.49 | 0.52 | 0.18× | 2.2 |
| v3 coarsen | 线程粗粒化 TM=TN=4 + smem_A 转置 | 64×64×32 | 0.90 | 0.94 | 0.36× | 2.3 |
| v4 vec | float4 向量化搬运 | 64×64×32 | 1.34 | 1.39 | 0.56× | 2.4 |
| v5 swizzle | 标量粒度 swizzle（**无效**） | 64×64×32 | 1.30 | 1.34 | 0.53× | 2.5 / 2.9 |
| v5 padding | smem_A padding，消 8 路写冲突 | 64×64×32 | 1.44 | 1.52 | 0.57× | 2.6 |
| v5 double_buf | 双缓冲 + 寄存器预取 | 64×64×32 | 1.35 | 1.47 | 0.56× | 2.7 |
| v6 large_tile | 128×128 大分块，跨 Roofline 拐点 | 128×128×16 | 1.85 | 2.04 | 0.76× | 2.8 |
| v5 swizzle4 | **float4 粒度 swizzle**（修正 v5 swizzle） | 64×64×32 | 1.41 | 1.64 | 0.61× | 2.9 |
| v7 swizzle8 | **8×8 寄存器分块 + float4 swizzle** | 128×128×32 | **2.13** | **2.33** | **0.87×** | 2.10 |
| cuBLAS FP32 | 官方参考基线 | — | 1.53 | 2.68 | 1.00× | — |

> `vs cuBLAS` 是同进程、紧邻时刻测得的比值（harness 的计时方法见 `benchmark/bench_sgemm_cuda_core.cu` 文件头）；绝对 TFLOPS 随整机热状态漂移（cuBLAS 实测在 3.5~4.7 TFLOPS 之间浮动），跨版本比较只看比值。
> 两个值得注意的反常点：**v7_swizzle8 在 1024³ 上反而超过 cuBLAS（1.88×）**，因为 cuBLAS 要到 4096 才真正发力；**v5 swizzle（标量粒度）比 v4 还慢**，原因见 2.9。
>
> 另：下面 2.1–2.8 各节正文表格里的绝对 TFLOPS 来自更早的测量会话（当时机器更冷，绝对值整体偏高 30%~60%，例如 v6 的 2.53→1.85、v4 的 1.89→1.34），那些数字只用于说明**同一节内部的相对关系**；跨版本、跨章节比较请以本表为准。

### 2.1 cuda_core_sgemm_v1_naive
Naive kernel 每次从 Global Memory 读数据，无复用。

实际访存量（M=N=K=1024）：

$$ \text{每个线程读 K 次 A、K 次 B} \Rightarrow \text{总读取} = M \times N \times 2K \times 4 \ \text{Bytes} $$

$$ = 1024 \times 1024 \times 2048 \times 4 \approx 8 \ \text{GB} $$

在 288 GB/s 下，**仅访存就需要约 27.8ms**，而算力上限对应的时间是：

$$ t_{\text{compute}} = \frac{2 \times 1024^3}{5.44 \times 10^{12}} \approx 0.39 \ \text{ms} $$

两者相差 70 倍——Naive kernel 的瓶颈完全在 Global Memory 访问，计算单元绝大多数时间在等数据。这是 Shared Memory Tiling（v2）存在的根本原因。

```
__global__ void sgemm_v1_naive_kernel(const float *A, const float *B, float *C, int M,
                               int N, int K, float alpha, float beta) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) {
        return;
    }

    // 沿 K 轴累加：每次迭代从 Global Memory 各读一个元素
    float acc = 0.f;
    for (int k = 0; k < K; ++k) {
        acc += A[row * K + k] * B[k * N + col];
    }

    C[row * N + col] = alpha * acc + beta * C[row * N + col];
}

// 16x16 block
void sgemm_v1_naive(const float *A, const float *B, float *C, int M, int N,
                    int K, float alpha, float beta) {
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    sgemm_v1_naive_kernel<<<grid, block>>>(A, B, C, M, N, K, alpha, beta);
}
```

---

### 2.2 cuda_core_sgemm_v2_shared_memory_tile
#### 2.2.1 方案分析

**Naive 访存：** tile 大小 $T \times T$ 为例，朴素矩阵乘会从全局内存 GM 中读同一元素 $2K$ 次。
**Shared Memory Tile 共享内存：** block中每个线程搬运 $A$ 和 $B$ 一些元素到共享内存，每个元素只从 GM 中读取 1 次，所有线程共用。假设 Block 有 $T^2$ 个线程，沿 $K$ 轴循环 $K/T$ 次，每次搬一对 Tile。

访存量变化：

$$ \text{Naive：} \quad \text{reads} = 2 \cdot M \cdot N \cdot K $$

$$ \text{Tiling：} \quad \text{reads} = 2 \cdot M \cdot N \cdot K \cdot \frac{1}{T} \cdot \underbrace{T}_{\text{tile内每元素被}T\text{个线程复用}} = \frac{2MNK}{T} $$

每个元素从 Global Memory 只读一次，但在 smem 里被复用 $T$ 次，Global Memory 访问量降低为原来的 $\dfrac{1}{T}$。
#### 2.2.2 代码

```CUDA
#include "gemm.h"

// 策略：block tile = 32x32，每线程计算 C 的一个元素
//       A/B tile 协作搬入 smem，每元素 Global Memory 只读一次
//       Global Memory 访问量从 O(MNK) 降至 O(MNK/T)

static constexpr int TILE = 32;

__global__ void sgemm_v2_smem_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float*       __restrict__ C,
    int M, int N, int K,
    float alpha, float beta)
{
    // 全局索引
    const int block_row = blockIdx.y * TILE;
    const int block_col = blockIdx.x * TILE;

    // block 内线程索引
    const int ty = threadIdx.y;
    const int tx = threadIdx.x;

    // C 的元素索引
    const int row = block_row + ty;
    const int col = block_col + tx;
    
    __shared__ float smem_A[TILE][TILE];
    __shared__ float smem_B[TILE][TILE];

    float acc = 0.f;

    // 沿 K 轴分 tile 循环
    for (int t = 0; t < (K + TILE - 1) / TILE; t++) {
        // 搬运 A Tile
        int a_row = block_row + ty;
        int a_col = t * TILE + tx;
        smem_A[ty][tx] = (a_row < M && a_col < K) 
                            ? A[a_row * K + a_col] 
                            : 0.f;

        // 搬运 B Tile
        int b_row = t * TILE + ty;
        int b_col = block_col + tx;
        smem_B[ty][tx] = (b_row < K && b_col < N) 
                            ? B[b_row * N + b_col]
                            : 0.f; 

        __syncthreads();

        // 计算 C Tile 的一个元素
        #pragma unroll
        for (int k = 0; k < TILE; k++) {
            acc += smem_A[ty][k] * smem_B[k][tx];
        }

        // 防止部分线程先执行后续迭代，导致 smem 被覆盖
        __syncthreads();
    }

    // 写回 C
    if (row < M && col < N) {
        C[row * N + col] = alpha * acc + beta * C[row * N + col];
    }
}

void sgemm_v2_smem(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    float alpha, float beta)
{
    dim3 block(TILE, TILE);   // 32x32 = 1024 线程/block
    dim3 grid((N + TILE - 1) / TILE,
              (M + TILE - 1) / TILE);
    sgemm_v2_smem_kernel<<<grid, block>>>(A, B, C, M, N, K, alpha, beta);
    CUDA_CHECK_LAST();
}
```

#### 2.2.3 数据分析

| M=N=K | v1 latency | v2 latency | v2/v1   |
| ----- | ---------- | ---------- | ------- |
| 256   | 0.570ms    | 0.837ms    | 1.47x 慢 |
| 512   | 4.181ms    | 6.098ms    | 1.46x 慢 |
| 1024  | 38.88ms    | 81.46ms    | 2.10x 慢 |
| 2048  | 499.7ms    | 646.3ms    | 1.29x 慢 |
| 4096  | 3988ms     | 5101ms     | 1.28x 慢 |

v2 在所有规模下均慢于 v1，且大矩阵（1024）最严重。**根本原因在于：vscode的 cmake tools 默认为 Debug 编译，CMakeLists.txt 不生效，导致耗时异常。**

正确耗时为：

| M=N=K | v1 latency (ms) | v2 latency (ms) | v2 / v1          |
| :---- | :-------------- | :-------------- | :--------------- |
| 256   | 0.1025          | 0.0656          | **0.64×（快 36%）** |
| 512   | 0.8095          | 0.4934          | **0.61×（快 39%）** |
| 1024  | 6.3936          | 3.7388          | **0.58×（快 42%）** |
| 2048  | 91.1972         | 49.7004         | **0.55×（快 45%）** |

大矩阵时，当前 v2 每个线程只计算 C 的 1 个元素，寄存器里只有 1 个累加器 `acc`，无法隐藏 smem 读取延迟。线程级别的计算效率成为瓶颈，抵消了 smem tiling 的效果。

#### 2.2.4 性能瓶颈推导
##### 2.2.4.1 当前 v2 的参数
```
nvcc -gencode arch=compute_75,code=sm_75 \
     -Xptxas=-v -cubin -I./include \
     ./kernels/gemm/sgemm_v2_smem.cu
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z20sgemm_v2_smem_kernelPKfS0_Pfiiiff' for 'sm_75'
ptxas info    : Function properties for _Z20sgemm_v2_smem_kernelPKfS0_Pfiiiff
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 42 registers, used 1 barriers, 8192 bytes smem, 396 bytes cmem[0]
```
	block = (32, 32) = 1024 线程
	每线程计算 C 的 1×1 个元素
	寄存器/线程 = 42
	smem = 8192 bytes（两个 float[32][32]）
##### 2.2.4.2 SM75 硬件限制

|资源|上限|
|---|---|
|每 SM 最大线程数|1024|
|每 SM 最大 warp 数|32|
|每 SM 寄存器总量|65536|
|每 SM smem|65536 bytes|
|每 SM 最大 block 数|16|
|每 block 最大线程数|1024|

各资源对驻留 block 数的限制：

$$ \text{寄存器限制：} \left\lfloor \frac{65536}{1024 \times 42} \right\rfloor = \left\lfloor 1.52 \right\rfloor = 1\ \text{block} $$

$$ \text{smem 限制：} \left\lfloor \frac{65536}{8192} \right\rfloor = 8\ \text{blocks} $$

$$ \text{线程数限制：} \left\lfloor \frac{1024}{1024} \right\rfloor = 1\ \text{block} $$

$$ \text{实际驻留：} \min(1, 8, 1) = \boxed{1\ \text{block/SM}} $$

$$ \text{Occupancy} = \frac{1 \times 1024}{1024} = 100\% $$

Occupancy 是 100%，但**只有 1 个 block 在驻留**，意味着：

- 只有 32 个 warp 可调度
- 没有额外 warp 可以在访存 stall 时切换执行
- **延迟隐藏能力为零**

##### 2.2.4.3 计算访存比分析

v2 每线程的工作：

$$ \text{计算量} = 2K\ \text{FLOP}\ (\text{K次FMA}) $$

$$ \text{smem 读取量} = 2K \times 4\ \text{Bytes}\ (\text{每次迭代读smem\_A和smem\_B各一次}) $$

$$ I_{v2} = \frac{2K\ \text{FLOP}}{2K \times 4\ \text{Bytes}} = 0.25\ \text{FLOP/Byte} $$

smem 的带宽约为 **19 TB/s**（SM75 理论值），0.25 FLOP/Byte 对应需要的算力：

$$ \text{需要算力} = 0.25 \times 19 \times 10^{12} = 4.75\ \text{TFLOPS} $$

而 SM75 的 FP32 算力只有 5.44 TFLOPS，两者已经非常接近——**v2 的计算和 smem 访问几乎是 1:1 的串行关系，smem 读取无法被计算隐藏**。

##### 2.2.4.4 指令级并行度（ILP）分析

v2 内层循环：

```cuda
for (int k = 0; k < TILE; k++) {
    acc += smem_A[ty][k] * smem_B[k][tx];
}
```

只有**一个累加器** `acc`，每次迭代的 FMA 依赖上一次的结果：

$$\text{acc}^{(k)} = \text{acc}^{(k-1)} + A_k \times B_k$$

这是一条**依赖链**，FMA 的延迟在 SM75 上约为 4 个时钟周期，每次迭代必须等待上一次 FMA 完成才能开始，**ILP = 1，流水线利用率极低**。

##### 2.2.4.5 解决办法：每个线程多干点活Thread Coarsening

**寄存器和线程数**：

每线程计算 $TM \times TN$ 个输出元素（取 $TM = TN = 4$）：

$$ \text{线程数/block} = \frac{64}{4} \times \frac{64}{4} = 256 $$

$$ \text{寄存器限制驻留块数：} \left\lfloor \frac{65536}{256 \times r} \right\rfloor $$

只要 $r < 256$（几乎必然满足），驻留 block 数 $\geq 1$，且线程数减少后每 SM 可驻留更多 block。

**计算访存比**：

每线程每次从 smem 读 $TM + TN = 8$ 个元素，完成 $TM \times TN \times 2 = 32$ 次 FLOP：

$$ I_{v3} = \frac{TM \times TN \times 2}{(TM + TN) \times 4} = \frac{32}{32} = 1\ \text{FLOP/Byte} $$

相比 v2 的 0.25 FLOP/Byte 提升 **4 倍**。

**ILP：**

$TM×TN=16$ 个独立累加器，彼此之间无依赖，编译器可以交错调度 FMA 指令填满流水线：

$$\text{ILP} = TM \times TN = 16$$

### 2.3 cuda_core_sgemm_v3_coarsen
#### 2.3.1 方案分析

**设计参数：**

$$ \text{block tile} = 64 \times 64, \quad \text{线程数/block} = 16 \times 16 = 256 $$

$$ \text{每线程负责} = TM \times TN = 4 \times 4\ \text{个输出元素} $$

$$ \text{smem} = (64 \times 32 + 32 \times 64) \times 4 = 16384\ \text{Bytes} = 16\ \text{KB} $$

$$ \text{smem 限制驻留块数} = \left\lfloor \frac{65536}{16384} \right\rfloor = 4\ \text{blocks/SM} $$
**线程到输出元素的映射：**

block 内 256 个线程排成 $16 \times 16$，每线程负责 $4 \times 4$ 输出：

$$ \text{thread}(ty, tx) \rightarrow C[block_{row} + ty \times 4 : ty \times 4 + 4, \ block_{col} + tx \times 4 : tx \times 4 + 4] $$

**外积计算原理：**

每次 K 轴迭代，从 smem 读：

- $A$ 的一列切片：$\text{regA}[TM]$，对应当前线程负责的 $TM$ 行
- $B$ 的一行切片：$\text{regB}[TN]$，对应当前线程负责的 $TN$ 列

外积更新 $TM \times TN$ 个累加器：

$$ \text{acc}[m][n] += \text{regA}[m] \times \text{regB}[n], \quad m \in [0, TM),\ n \in [0, TN) $$

每次 smem 读取 $TM + TN = 8$ 个元素，完成 $TM \times TN = 16$ 次 FMA，**16 个累加器彼此独立，ILP = 16**。

**外积计算带来的问题**：

外积计算的循环中，smem_A 要按列读取，导致大量等待“气泡“，将数据存入转置后的 smem_A ，虽然写入时会有 4 路 bank conflict，但能够提升 4 倍读取效率。

#### 2.3.2 代码
```cuda
#include "gemm.h"

// 策略：block tile=64×64，每线程算4×4输出元素
//       寄存器缓存regA[4]/regB[4]，外积展开16个独立FMA

static constexpr int BM = 64;   // tile M
static constexpr int BN = 64;   // tile N
static constexpr int BK = 32;   // tile K
static constexpr int TM = 4;    // 每线程负责的 M 维度元素数量
static constexpr int TN = 4;    // 每线程负责的 N 维度元素数量

static_assert(BM / TM * BN / TN == 256, "block must have 256 threads");

__global__ void sgemm_v3_coarsen_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float*       __restrict__ C,
    int M, int N, int K,
    float alpha, float beta)
{
    // block 起始位置索引
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;

    // block 内线程索引
    const int ty = threadIdx.y;
    const int tx = threadIdx.x;

    // 当前线程负责的输出元素起始坐标
    const int thread_row = ty * TM;
    const int thread_col = tx * TN;

    const int tid = ty * blockDim.x + tx; // 0 ~ 255

    // ---- Shared Memory ------------------------------------------
    // smem_A: [BK, BM] = [32, 64]  注意：转置存储，方便列方向读取
    // smem_B: [BK, BN] = [32, 64]
    // 转置smem_A的原因：
    //   计算时读 smem_A 的列（M方向），若按[BM,BK]存储，
    //   同warp内不同线程读同列不同行 → 4 路 bank conflict
    //   转置为[BK,BM]后，读同一K位置的不同M元素 → 连续行访问 → 无conflict

    __shared__ float smem_A[BK][BM]; // 转置存储，列方向读取
    __shared__ float smem_B[BK][BN];

    // 寄存器累加器
    float acc[TM][TN] = {0.f};

    // 搬运 A：smem_A[BK][BM]，按行主序，每线程负责连续8个元素
    // 搬运 B：smem_B[BK][BN]，按行主序，每线程负责连续8个元素
    // 每线程搬运的起始索引（步长256，共搬8次）
    // 2048 / 256 = 8，用循环处理

    for (int k = 0; k < (K + BK - 1) / BK; k++) {
        // ---- 协作搬运 A tile → smem_A[BK][BM]（转置存入）--------
        // A tile 原始形状：[BM, BK] = A[block_row:block_row+BM, k*BK:k*BK+BK]
        // 转置后存入 smem_A[BK][BM]：smem_A[k'][m'] = A[block_row+m'][k*BK+k']
        for (int i = tid; i < BM * BK; i += 256) {
            int m = i % BM;
            int k_ = i / BM;
            int global_r = block_row + m;
            int global_c = k * BK + k_;
            smem_A[k_][m] = (global_r < M && global_c < K)
                            ? A[global_r * K + global_c]
                            : 0.f;
        }

        // ---- 协作搬运 B tile → smem_B[BK][BN]（正常存入）--------
        for (int i = tid; i < BK * BN; i+= 256) {
            int n = i % BN;
            int k_ = i / BN;
            int global_r = k * BK + k_;
            int global_c = block_col + n;
            smem_B[k_][n] = (global_r < K && global_c < N)
                            ? B[global_r * N + global_c]
                            : 0.f;
        }

        __syncthreads();

        // ---- 外积累加 -------------------------------------------
        // 对当前 K slice 的每个 k' 位置：
        // 从当前线程负责的输出元素起始坐标，连续读取 TM/TN 个元素，进行外积累加
        float reg_A[TM], reg_B[TN];

        #pragma unroll
        for (int k_ = 0; k_ < BK; k_++) {
            #pragma unroll
            for (int m = 0; m < TM; m++) {
                reg_A[m] = smem_A[k_][thread_row + m];
            }
            #pragma unroll
            for (int n = 0; n < TN; n++) {
                reg_B[n] = smem_B[k_][thread_col + n];
            }

            // 外积更新 acc[TM][TN] += reg_A[TM] * reg_B[TN]
            #pragma unroll
            for (int m = 0; m < TM; m++) {
                #pragma unroll
                for (int n = 0; n < TN; n++) {
                    acc[m][n] += reg_A[m] * reg_B[n];
                }
            }
        }

        __syncthreads();
    }

    // ---- 写回全局内存 C --------------------------------------
    #pragma unroll
    for (int m = 0; m < TM; m++) {
        #pragma unroll
        for (int n = 0; n < TN; n++) {
            int global_r = block_row + thread_row + m;
            int global_c = block_col + thread_col + n;
            if (global_r < M && global_c < N) {
                C[global_r * N + global_c] =
                    alpha * acc[m][n] + beta * C[global_r * N + global_c];
            }
        }
    }
}

void sgemm_v3_coarsen(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    float alpha, float beta)
{
    dim3 block(BN / TN, BM / TM);   // (16, 16) = 256 线程
    dim3 grid((N + BN - 1) / BN,
              (M + BM - 1) / BM);
    sgemm_v3_coarsen_kernel<<<grid, block>>>(A, B, C, M, N, K, alpha, beta);
    CUDA_CHECK_LAST();
}

```

#### 2.3.3 数据分析
##### 2.3.3.1 v2 vs. v3

| M=N=K | v2 TFLOPS | v3 TFLOPS | 提升倍数  |
| ----- | --------- | --------- | ----- |
| 256   | 0.512     | 0.822     | 1.61x |
| 512   | 0.540     | 1.209     | 2.24x |
| 1024  | 0.574     | 1.300     | 2.26x |
| 2048  | 0.345     | 0.715     | 2.07x |

理论预测提升 4 倍，实际约 2 倍。差距原因：

smem 搬运阶段的开销没有减少。v3 的 BK=32，每次 K 迭代搬运：
$$ \text{smem\_A} = BM \times BK = 64 \times 32 = 2048\ \text{元素} $$ $$ \text{smem\_B} = BK \times BN = 32 \times 64 = 2048\ \text{元素} $$

256 个线程各搬 16 个元素，搬运本身占用了相当比例的执行时间，计算阶段的 ILP 提升被搬运开销稀释。

#### 2.3.4 瓶颈分析

v3 的搬运阶段是当前瓶颈，每线程用标量 `float` 搬运，每次 Global Memory 事务只读 4 bytes。 `float4` 一次读 16 bytes，在相同访存延迟下吞吐量提升 4 倍：

| 量                           | v3标量读 | v4 float4读 | 单位       |
| --------------------------- | ----- | ---------- | -------- |
| tile总数据量（smem_A + smem_B）   | 16384 | 16384      | bytes    |
| 每线程每次读取量                    | 4     | 16         | bytes/线程 |
| 每轮256线程搬运量                  | 1024  | 4096       | bytes/轮  |
| 完成tile搬运总轮次                 | 16    | 4          | 轮        |
| 每轮L2事务数（128bytes/事务）        | 8     | 32         | 次/轮      |
| 完成tile搬运总事务数                | 128   | 128        | 次        |
| 完成tile搬运总指令数（smem_A+smem_B） | 128   | 32         | 条        |

---

**结论**：

- 总事务数：相同（128次），带宽利用率不变
- 总指令数：减少 **4倍**（128→32条）

### 2.4 cuda_core_sgemm_v4_vec
#### 2.4.1 方案分析

v3 中 Tile A 的元素是逐个写入 SM，不用考虑写入方向，v4 是连续写入 4 个 float，减少 4 倍指令数，写入方向需要和读取方向保持一致，即沿着 K 轴方向。索引计算改为：

$$ k\_ = i \bmod BK, \quad m = i / BK $$

读取到寄存器进行外积计算时，暂不需要 Vectorized，因为 smem → 寄存器的读取**不经过L2事务**，瓶颈不在事务数和指令数，在**bank访问模式**。

#### 2.4.2 代码

```cuda
#include "gemm.h"

// 策略：在 v3 基础上，搬运阶段用 float4 替代标量 float
//       A tile：float4 读 Global Memory，分散写入转置 smem
//       B tile：float4 读 Global Memory，float4 写入 smem

static constexpr int BM = 64;
static constexpr int BN = 64;
static constexpr int BK = 32;
static constexpr int TM = 4;
static constexpr int TN = 4;

static_assert(BK % 4 == 0, "BK must be divisible by 4 for float4"); // 保证 Tile A 能沿 K 轴写入float4
static_assert(BN % 4 == 0, "BN must be divisible by 4 for float4"); // 保证 Tile B 能沿 N 轴写入float4

__global__ void sgemm_v4_vec_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float*       __restrict__ C,
    int M, int N, int K,
    float alpha, float beta) 
{
    // block 对应的起始元素索引
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;

    // block 内线程索引
    const int ty = threadIdx.y;
    const int tx = threadIdx.x;

    // Tile 内线程负责计算的 C 起始元素索引 
    const int thread_row = ty * TM;
    const int thread_col = tx * TN;

    const int tid = ty * blockDim.x + tx;

    __shared__ float smem_A[BK][BM];
    __shared__ float smem_B[BK][BN];

    float acc[TM][TN] = {0.f};
    float reg_A[TM], reg_B[TN];

    for (int k = 0; k < (K + BK - 1) / BK; ++k) {
        // ---- 搬运 A tile：float4 读，分散写入转置 smem -----------
        // 遍历方向：M为外层，K为内层（与Global Memory连续方向一致）
        // 每线程处理4个元素（float4），步长=256线程*4个元素
        const int block_A_r = block_row;
        const int block_A_c = k * BK;
        for (int i = tid * 4; i < BK * BM; i += blockDim.x * blockDim.y * 4) {
            int k_ = i % BK;
            int m = i / BK;
            int global_r = block_A_r + m;
            int global_c = block_A_c + k_;
            float4 val = {0.f, 0.f, 0.f, 0.f};

            if (global_r < M && global_c + 3 < K) {
                val = *reinterpret_cast<const float4 *>(
                    &A[global_r * K + global_c]);
            } else {
                if (global_r < M) {
                    val.x = (global_c     < K) ? A[global_r * K + global_c    ] : 0.f;
                    val.y = (global_c + 1 < K) ? A[global_r * K + global_c + 1] : 0.f;
                    val.z = (global_c + 2 < K) ? A[global_r * K + global_c + 2] : 0.f;
                    val.w = (global_c + 3 < K) ? A[global_r * K + global_c + 3] : 0.f;
                }
            }

            // 转置写入 semem_A
            smem_A[k_    ][m] = val.x;
            smem_A[k_ + 1][m] = val.y;
            smem_A[k_ + 2][m] = val.z;
            smem_A[k_ + 3][m] = val.w;
        }

        // ---- 搬运 B tile：float4 读，float4 写入 smem -----------
        for (int i = tid * 4; i < BK * BN; i += blockDim.x * blockDim.y * 4) {
            int n = i % BN;
            int k_ = i / BN;
            int global_r = k * BK + k_;
            int global_c = block_col + n;
            float4 val = {0.f, 0.f, 0.f, 0.f};

            if (global_r < K && global_c + 3 < N) {
                val = *reinterpret_cast<const float4 *>(
                    &B[global_r * N + global_c]);
            } else {
                if (global_r < K) {
                    val.x = (global_c     < N) ? A[global_r * N + global_c    ] : 0.f;
                    val.y = (global_c + 1 < N) ? A[global_r * N + global_c + 1] : 0.f;
                    val.z = (global_c + 2 < N) ? A[global_r * N + global_c + 2] : 0.f;
                    val.w = (global_c + 3 < N) ? A[global_r * N + global_c + 3] : 0.f;
                }
            }

            *reinterpret_cast<float4*>(&smem_B[k_][n]) = val;
        }

        __syncthreads();

        // 计算外积
        #pragma unroll
        for (int k_ = 0; k_ < BK; k_++) {
            #pragma unroll
            for (int m = 0; m < TM; m++) {
                reg_A[m] = smem_A[k_][thread_row + m];
            }
            #pragma unroll
            for (int n = 0; n < TN; n++) {
                reg_B[n] = smem_B[k_][thread_col + n];
            }

            #pragma unroll
            for (int m = 0; m < TM; m++) {
                #pragma unroll
                for (int n = 0; n < TN; n++) {
                    acc[m][n] += reg_A[m] * reg_B[n];
                }
            }
        }

        __syncthreads();
    }

    // 写回 C
    #pragma unroll
    for (int m = 0; m < TM; m++) {
        int global_r = block_row + thread_row + m;
        int global_c = block_col + thread_col;

        if (global_r < M && global_c + 3 < N) {
            float4 out = {acc[m][0], acc[m][1], acc[m][2], acc[m][3]};
            if (beta != 0.f) {
                float4 old =
                    *reinterpret_cast<float4 *>(&C[global_r * N + global_c]);
                out.x = alpha * out.x + beta * old.x;
                out.y = alpha * out.y + beta * old.y;
                out.z = alpha * out.z + beta * old.z;
                out.w = alpha * out.w + beta * old.w;
            } else {
                out.x *= alpha;
                out.y *= alpha;
                out.z *= alpha;
                out.w *= alpha;
            }
            *reinterpret_cast<float4*>(&C[global_r * N + global_c]) = out;
        } else {
            #pragma unroll
            for (int n = 0; n < TN; n++) {
                int col = global_c + n;
                if (global_r < M && col < N) {
                    C[global_r * N + col] =
                        alpha * acc[m][n] + beta * C[global_r * N + col];
                }
            }
        }
    }
}

void sgemm_v4_vec(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    float alpha, float beta)
{
    dim3 block(BN / TN, BM / TM);
    dim3 grid((N + BN - 1) / BN,
              (M + BM - 1) / BM);
    sgemm_v4_vec_kernel<<<grid, block>>>(A, B, C, M, N, K, alpha, beta);
    CUDA_CHECK_LAST();
}
```

#### 2.4.3 数据分析

|M=N=K|v3 TFLOPS|v4 TFLOPS|提升倍数|
|---|---|---|---|
|256|0.661|0.882|1.33x|
|512|0.958|1.625|1.70x|
|1024|1.113|1.836|1.65x|
|2048|0.666|1.129|1.70x|

| M=N=K | v1   | v2   | v3   | v4       |
| ----- | ---- | ---- | ---- | -------- |
| 1024  | 0.33 | 0.57 | 1.11 | **1.84** |
| 2048  | 0.19 | 0.34 | 0.67 | **1.13** |

#### 2.4.4 瓶颈分析

##### 2.4.3.1 理论峰值与实际效率

v4 在 1024 规模达到 1.8914 TFLOPS，与理论峰值 5.44 TFLOPS 的比值：

$$ \eta = \frac{\text{实际 TFLOPS}}{\text{理论峰值 TFLOPS}} = \frac{1.8914}{5.44} = 34.8\% $$

距离峰值仍有 3 倍空间。

##### 2.4.4.2 Roofline 定位

v4 的算术强度（M=N=K=1024）：

$$ I = \frac{2MNK}{(MK + KN + MN) \times 4\ \text{bytes}} = \frac{2 \times 1024^3}{3 \times 1024^2 \times 4} = \frac{2 \times 1024}{12} \approx 170.7\ \text{FLOP/Byte} $$

Ridge Point：

$$ I^* = \frac{5.44 \times 10^{12}}{288 \times 10^9} = 18.9\ \text{FLOP/Byte} $$

$I = 170.7 \gg I^* = 18.9$，**v4 深度处于计算瓶颈区**，理论上带宽不是限制因素。

但实际只达到 34.8% 峰值，说明瓶颈在**计算单元内部**，而非访存。

##### 2.4.4.3 Occupancy 分析

每个 block 的资源占用：

$$ \text{寄存器} = 59 \times 256 = 15104 $$

$$ \text{smem} = 16384\ \text{bytes} $$

SM75 限制：

- 寄存器/SM：65536，可容纳 $\lfloor 65536 / 15104 \rfloor = 4$ 个 block
- smem/SM：65536 bytes，可容纳 $\lfloor 65536 / 16384 \rfloor = 4$ 个 block
- 最大 block/SM：16
- 最大线程/SM：1024，每 block 256 线程，4 block = 1024 线程 ✓

实际 Occupancy：

$$ \text{warp/SM} = 4\ \text{block} \times \frac{256}{32}\ \text{warp/block} = 32\ \text{warp} $$

$$ \text{Occupancy} = \frac{32}{32} = 100\% $$

Occupancy 满载，SM 有足够的 warp 切换来掩盖延迟。**Occupancy 不是瓶颈。** 但效率仅 34.8%，说明瓶颈在**计算单元内部的指令执行**。

##### 2.4.4.4 bank conflict 分析

###### Tile A 写入阶段
```
// 转置写入 semem_A
smem_A[k_    ][m] = val.x;
smem_A[k_ + 1][m] = val.y;
smem_A[k_ + 2][m] = val.z;
smem_A[k_ + 3][m] = val.w;
```

`smem_A` 的列宽 $BM = 64$。

$$\text{Bank}(k\_, m) = (k\_ \times 64 + m) \pmod{32} = m \pmod{32}$$
$$m = i / BK$$
- **核心变量**：由于 `BK = 32`，对于第一个 Warp ($tid \in [0, 31]$)，每个线程处理 `i = tid * 4`。
    - $T_0: i=0 \Rightarrow m=0, k\_=0$。写入 `smem_A[0,1,2,3][0]`。
    - $T_1: i=4 \Rightarrow m=0, k\_=4$。写入 `smem_A[4,5,6,7][0]`。
    - ...
    - $T_7: i=28 \Rightarrow m=0, k\_=28$。写入 `smem_A[28,29,30,31][0]`。
    - $T_8: i=32 \Rightarrow m=1, k\_=0$。写入 `smem_A[0,1,2,3][1]`。
-  **计算结果**：$T_0$ 到 $T_7$ 这 8 个线程的 $m$ 全部等于 0。因此，这 8 个线程在执行 `smem_A[k_][m] = val.x` 时，全部指向 `Bank 0`。
- **结论**：**8 路 Bank Conflict**。

###### 计算阶段加载 `reg_A` 冲突分析

```
reg_A[m] = smem_A[k_][thread_row + m];
```

- **线程分布**：Warp 内线程的 `thread_row` 取决于 `ty`。
- **参数**：`blockDim.x = 16` (BN/TN)，意味着 Warp 前 16 个线程的 `ty = 0`，后 16 个线程的 `ty = 1`。
- **地址计算**：
    - $T_0 \dots T_{15}$: `thread_row = 0 * 4 = 0`。访问 `smem_A[k_][0+m]`。
    - $T_{16} \dots T_{31}$: `thread_row = 1 * 4 = 4`。访问 `smem_A[k_][4+m]`。
- **Bank 映射**：
    $$ \text{Bank} = (\text{Base} + \text{thread\_row} + m) \pmod{32}$$
    
	- 前 16 个线程全部访问同一个地址（同一 Bank 的同一位置），触发 **Broadcast（广播）** 机制，无冲突。
	- 后 16 个线程全部访问另一个相同地址，触发 **Broadcast**，无冲突。
- **结论**：**无冲突**。现代架构（Maxwell 之后）对于 Warp 内不同线程访问同一地址具有极好的广播支持。

###### 计算阶段加载 `reg_B` 冲突分析

```
reg_B[n] = smem_B[k_][thread_col + n];
```

- **线程分布**：`thread_col = tx * 4`。在一个 Warp 中，前 16 个线程的 `tx` 为 $0 \dots 15$，后 16 个线程的 `tx` 也是 $0 \dots 15$（假设 `blockDim.x = 16`）。
- **Bank 映射**：
    
    $$ \text{Bank}(tx) = (k\_ \times 64 + tx \times 4 + n) \pmod{32}$$
    
    - $T_0 (tx=0) \Rightarrow \text{Bank } 0$
    - $T_1 (tx=1) \Rightarrow \text{Bank } 4$
    - $T_2 (tx=2) \Rightarrow \text{Bank } 8$
    - ...
    - $T_7 (tx=7) \Rightarrow \text{Bank } 28$
    - $T_8 (tx=8) \Rightarrow \text{Bank } (32) \pmod{32} = 0$
- **冲突判定**：在同一个 Warp 的前 16 个线程中，$T_0$ 和 $T_8$ 都访问了 Bank 0。但注意，它们访问的是 **Bank 0 的不同地址**（$T_0$ 访问偏移 0，$T_8$ 访问偏移 32）。
- **结论**：**2 路 Bank Conflict**。由于 16 个线程就覆盖了一次 32 个 Banks 的循环（步长为 4），整个 Warp（32 线程）会请求同一个 Bank 4 次，但在每个半 Warp（Half-Warp）执行周期内是 2 路冲突。

###### 总结

|**阶段**|**涉及变量**|**冲突情况**|**原因简述**|
|---|---|---|---|
|**Tile A 写入**|`smem_A`|**8 路冲突**|8 个线程拥有相同的 $m$，映射到同一 Bank|
|**Tile B 写入**|`smem_B`|**无冲突**|`float4` 对齐写入且 $BN$ 是 32 倍数|
|**Tile A 读取**|`reg_A`|**无冲突**|同 Warp 内线程访问相同地址，触发 Broadcast|
|**Tile B 读取**|`reg_B`|**2 路冲突**|线程间步长为 4 个 float，32 线程循环命中 Bank|

###### 解决方案
- padding：
	- 将 `smem_A` 声明为 `smem_A[BK][BM + 1]`
	- 将 `smem_B` 声明为 `smem_A[BN][BK + 1]`（不推荐，需修改较多逻辑）
- swizzle
  对第 $r$ 行施加列偏移 $\delta(r) = r \times 4$，用 XOR 代替加法（无进位，单周期）。写入 smem_A 时 $k\_$ 步长为 4，令 $r = k_ / 4$，偏移即为 $k\_$ 本身。为防止 XOR 影响列索引 bit[5]（控制 0/32 段的选择，影响 smem_B 等其他访问模式），屏蔽 $k\_$ 的无关位，只保留 bit[4:2]：
$$\text{col\_swz} = m \oplus \left(k\_ \mathbin{\&} \text{0x1C}\right)$$
读取时施加相同变换即可无损还原逻辑索引。

##### 2.4.4.4 计算阶段的指令级分析

v4 计算外积的核心循环：

```cpp
for (int k_ = 0; k_ < BK; k_++) {       // 32次
    for (int m = 0; m < TM; m++)         // 4次：读 smem_A → reg_A
        reg_A[m] = smem_A[k_][...];
    for (int n = 0; n < TN; n++)         // 4次：读 smem_B → reg_B
        reg_B[n] = smem_B[k_][...];
    for (int m = 0; m < TM; m++)
        for (int n = 0; n < TN; n++)     // 16次 FMA
            acc[m][n] += reg_A[m] * reg_B[n];
}
```

每次 k_ 迭代的指令构成：

|指令类型|数量|延迟（SM75）|
|---|---|---|
|smem load（reg_A）|4|约 20 cycle|
|smem load（reg_B）|4|约 20 cycle|
|FFMA|16|4 cycle（throughput）|

smem load 到 FFMA 的依赖链：

```
reg_A[m] = smem_A[...]     ← 20 cycle latency
                    ↓
acc[m][n] += reg_A[m] * reg_B[n]   ← 必须等 reg_A 就绪
```

隐藏 smem load 延迟需要足够的独立指令填充。每次 k_ 迭代只有 16 个 FFMA 可用于掩盖 4 次 smem load 的延迟，**ILP 不足以完全掩盖 smem 读取延迟**。
搬运与计算**完全串行**，两段时间均存在资源空闲。这是比指令级 ILP 更上层的结构性浪费。

##### 2.4.4.6 方案分析

由分析可知，现有bank conflict 和 smem load 延迟问题，有如下 3 个方案：
- **swizzle** 解决 bank conflict
- **padding** 解决 bank conflict 
- **double buffering** 解决 smem load 延迟

### 2.5 cuda_core_sgemm_v5_swizzle
#### 2.5.1 方案分析

消除 v4 smem_A 的下入bank conflict，将不同行的同一逻辑列 m 映射到不同 bank，即对每一行施加一个不同的列偏移。
$$ \text{col\_swz} = m + \delta(r) \pmod{64} $$
加法的 bank 等价于 $(m + \delta) \bmod 32$，需要 8 行的 $\delta$ 各不相同且步长均匀覆盖 ${0,4,8,...,28}$，硬件上 XOR 无进位，计算更合适，即：
$$ \text{col\_swz} = m \oplus k\_ $$
但 $k\_$ 最大为 28（bit[4:0]），而列索引 $m \in [0,63]$ 占 6 bit，XOR 的有效范围需对齐。$k\_$ 的 bit[1:0] 恒为 0（4 的倍数），bit[4:2] 才是有效变化位，对应列索引的 bit[4:2]：

$$ \text{col\_swz} = m \oplus (k\_ \: \mathbin{\&} \underbrace{0\text{x}1\text{C}}_{0001\ 1100_2}) $$

`& 0x1C` 的作用是**屏蔽 $k\_$ 的 bit[1:0] 和 bit[7:5]**，只保留 bit[4:2]，防止 XOR 影响列索引的高位（bit[5]，对应 0/32 的选择），避免引入新的 conflict。

**验证 8 行互不碰撞**：

$k_ \in {0,4,8,12,16,20,24,28}$，mask = $k_ \mathbin{\&} 0\text{x}1\text{C}$ = ${0,4,8,12,16,20,24,28}$，$m=0$ 时 col_swz = mask，bank = mask，8 个不同值，✓。

**验证同一行内不引入新 conflict**：

固定 $k\_$，mask 为常数，col_swz = $m \oplus \text{const}$，相当于对列索引做常数 XOR，不改变同一行内不同 $m$ 之间的 bank 间距，原本无 conflict 的访问模式保持不变，✓。

#### 2.5.2 代码
```cuda
#include "gemm.h"

// v5_swizzle：在 v4 基础上，对 smem_A 写入/读取施加 swizzle
//   消除 smem_A 写入的 8-way bank conflict
//   smem_B 的 2-way conflict 在不转置条件下不可消除，保持原样
//
// Swizzle 公式：col_swz = m ^ (k_ & 0x1C)
//   作用：让不同 k_ 行的相同逻辑列映射到不同 bank
//   & 0x1C：只保留 k_ 的 bit[4:2]，防止影响列索引 bit[5]

static constexpr int BM = 64;
static constexpr int BN = 64;
static constexpr int BK = 32;
static constexpr int TM = 4;
static constexpr int TN = 4;

static_assert(BK % 4 == 0, "BK must be divisible by 4 for float4");
static_assert(BN % 4 == 0, "BN must be divisible by 4 for float4");

__global__ void sgemm_v5_swizzle_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float*       __restrict__ C,
    int M, int N, int K,
    float alpha, float beta)
{
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;

    const int ty = threadIdx.y;
    const int tx = threadIdx.x;

    const int thread_row = ty * TM;
    const int thread_col = tx * TN;

    const int tid = ty * blockDim.x + tx;

    __shared__ float smem_A[BK][BM];
    __shared__ float smem_B[BK][BN];

    float acc[TM][TN] = {0.f};
    float reg_A[TM], reg_B[TN];

    for (int k = 0; k < (K + BK - 1) / BK; k++) {

        const int block_A_r = block_row;
        const int block_A_c = k * BK;
        for (int i = tid * 4; i < BK * BM; i += blockDim.x * blockDim.y * 4) {
            int k_ = i % BK;
            int m  = i / BK;
            int global_r = block_A_r + m;
            int global_c = block_A_c + k_;

            float4 val = {0.f, 0.f, 0.f, 0.f};
            if (global_r < M && global_c + 3 < K) {
                val = *reinterpret_cast<const float4 *>(
                    &A[global_r * K + global_c]);
            } else if (global_r < M) {
                val.x = (global_c     < K) ? A[global_r * K + global_c    ] : 0.f;
                val.y = (global_c + 1 < K) ? A[global_r * K + global_c + 1] : 0.f;
                val.z = (global_c + 2 < K) ? A[global_r * K + global_c + 2] : 0.f;
                val.w = (global_c + 3 < K) ? A[global_r * K + global_c + 3] : 0.f;
            }

            // swizzle
            smem_A[k_    ][m ^ ((k_    ) & 0x1C)] = val.x;
            smem_A[k_ + 1][m ^ ((k_ + 1) & 0x1C)] = val.y;
            smem_A[k_ + 2][m ^ ((k_ + 2) & 0x1C)] = val.z;
            smem_A[k_ + 3][m ^ ((k_ + 3) & 0x1C)] = val.w;
        }

        const int block_B_r = k * BK;
        const int block_B_c = block_col;
        for (int i = tid * 4; i < BK * BN; i += blockDim.x * blockDim.y * 4) {
            int n  = i % BN;
            int k_ = i / BN;
            int global_r = block_B_r + k_;
            int global_c = block_B_c + n;

            float4 val = {0.f, 0.f, 0.f, 0.f};
            if (global_r < K && global_c + 3 < N) {
                val = *reinterpret_cast<const float4 *>(
                    &B[global_r * N + global_c]);
            } else if (global_r < K) {
                val.x = (global_c     < N) ? B[global_r * N + global_c    ] : 0.f;
                val.y = (global_c + 1 < N) ? B[global_r * N + global_c + 1] : 0.f;
                val.z = (global_c + 2 < N) ? B[global_r * N + global_c + 2] : 0.f;
                val.w = (global_c + 3 < N) ? B[global_r * N + global_c + 3] : 0.f;
            }
            *reinterpret_cast<float4 *>(&smem_B[k_][n]) = val;
        }

        __syncthreads();

        // 计算外积
        #pragma unroll
        for (int k_ = 0; k_ < BK; k_++) {
            const int swz = k_ & 0x1C;

            #pragma unroll
            for (int m = 0; m < TM; m++) {
                reg_A[m] = smem_A[k_][(thread_row + m) ^ swz];
            }
            #pragma unroll
            for (int n = 0; n < TN; n++) {
                reg_B[n] = smem_B[k_][thread_col + n];
            }

            #pragma unroll
            for (int m = 0; m < TM; m++) {
                #pragma unroll
                for (int n = 0; n < TN; n++) {
                    acc[m][n] += reg_A[m] * reg_B[n];
                }
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < TM; m++) {
        int global_r = block_row + thread_row + m;
        int global_c = block_col + thread_col;

        if (global_r < M && global_c + 3 < N) {
            float4 out = {acc[m][0], acc[m][1], acc[m][2], acc[m][3]};
            if (beta != 0.f) {
                float4 old = *reinterpret_cast<float4 *>(
                    &C[global_r * N + global_c]);
                out.x = alpha * out.x + beta * old.x;
                out.y = alpha * out.y + beta * old.y;
                out.z = alpha * out.z + beta * old.z;
                out.w = alpha * out.w + beta * old.w;
            } else {
                out.x *= alpha;
                out.y *= alpha;
                out.z *= alpha;
                out.w *= alpha;
            }
            *reinterpret_cast<float4 *>(&C[global_r * N + global_c]) = out;
        } else {
            #pragma unroll
            for (int n = 0; n < TN; n++) {
                int col = global_c + n;
                if (global_r < M && col < N) {
                    C[global_r * N + col] =
                        alpha * acc[m][n] + beta * C[global_r * N + col];
                }
            }
        }
    }
}

void sgemm_v5_swizzle(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    float alpha, float beta)
{
    dim3 block(BN / TN, BM / TM);   // (16, 16)
    dim3 grid((N + BN - 1) / BN, 
              (M + BM - 1) / BM);
    sgemm_v5_swizzle_kernel<<<grid, block>>>(A, B, C, M, N, K, alpha, beta);
    CUDA_CHECK_LAST();
}   
```

#### 2.5.3 数据分析

|M=N=K|v4 TFLOPS|v5 TFLOPS|v5 vs v4|
|---|---|---|---|
|256|1.0661|0.9384|**-12.0%**|
|512|1.5767|1.6023|+1.6%|
|1024|1.8914|1.8636|-1.5%|
|2048|1.1081|1.1161|+0.7%|

swizzle 的收益在误差范围内（±2%），**对整体性能无显著影响**。

#### 2.5.4 优化无效的原因分析

**smem_A 写入的 8-way conflict 本身权重低。** 写入 smem_A 发生在搬运阶段，每个 tile 迭代只执行一次，而计算阶段的 smem 读取执行 BK=32 次。搬运占总执行时间的比例本身就小，消除其 conflict 的绝对收益有限。

**SM75 的 warp 调度掩盖了部分 conflict 延迟。** 8-way conflict 理论上需要 8 轮串行内存事务，但 SM 内其他 warp 的指令可以填充这段等待，实际暴露的延迟低于理论值。

**256 规模的回退（-12%）** 是小矩阵下 L2/L1 cache 命中率高，smem 路径本身占比下降，swizzle 引入的额外 XOR 指令和索引计算反而成为相对开销。

> **⚠️ 本节结论已被 2.9 修正。** 上面的归因只对了一半。用 SASS 对拍可以看到真正的主因：`col_swz = m ^ (k_ & 0x1C)` 是按 4 字节粒度异或的，编译器因此无法证明线程负责的 4 个连续列仍然连续，**读取侧的 `LDS.128` 退化成了标量 LDS**（32 条 → 112 条），指令总数 +13%。消掉写冲突赚的 ~10% 被它吃光还倒亏。把异或改到 float4 组号粒度上即可两全，见 **2.9**。

### 2.6 cuda_core_sgemm_v5_padding

#### 2.6.1 方案分析

根据前面的分析：

- **smem_A 写入 8-way conflict**：跨行访问，行宽 64 是 32 的整数倍，padding +1 有效
- **smem_B 读取 2-way conflict**：同行内 tx 与 tx+8 碰撞，padding 对同行内冲突无效（§3.3 已证）

所以 padding 方案只处理 smem_A，smem_B 保持原样。

---

**方案**：`smem_A[BK][BM + 1]` = `smem_A[32][65]`

验证 padding +1 后 tid=0..7 的 bank：

$$ \text{addr}(k_, m) = k_ \times 65 + m $$

| tid | $k\_$ | $m$ | addr | bank |
| --- | ----- | --- | ---- | ---- |
| 0   | 0     | 0   | 0    | 0    |
| 1   | 4     | 0   | 260  | 4    |
| 2   | 8     | 0   | 520  | 8    |
| 3   | 12    | 0   | 780  | 12   |
| 4   | 16    | 0   | 1040 | 16   |
| 5   | 20    | 0   | 1300 | 20   |
| 6   | 24    | 0   | 1540 | 24   |
| 7   | 28    | 0   | 1820 | 28   |

8 个线程分散到 8 个不同 bank，无 conflict。smem 增量：

$$ 32 \times 1 \times 4 = 128\ \text{bytes},\quad \text{total} = 16384 + 128 = 16512\ \text{bytes} < 65536\ \text{bytes} $$

#### 2.6.2 代码

只改一行
```cuda
__shared__ float smem_A[BK][BM + 1]; // padding 1 行避免 bank conflict
__shared__ float smem_B[BK][BN];
```

#### 2.6.3 数据分析

|M=N=K|v4 TFLOPS|padding TFLOPS|delta|
|---|---|---|---|
|256|1.0625|0.9844|**-7.4%**|
|512|1.5733|1.5835|+0.6%|
|1024|1.8920|1.8533|-2.0%|
|2048|1.1428|1.1349|-0.7%|

两个现象需要解释：

1. **512 及以上**：与 v4 差异在 ±2% 以内，在测量噪声范围内，**无显著收益**
2. **256 规模**：明确退步 -7.4%

#### 2.6.4 优化无效的原因分析

256 规模下 grid 只有 $4 \times 4 = 16$ 个 block，SM75 共 24 个 SM，**大量 SM 空闲，每个活跃 SM 驻留的 warp 数远低于 32**，warp 切换掩盖延迟的能力大幅下降，conflict 的实际停顿开始暴露。

与此同时 padding 引入了新的开销：smem_A 行宽从 64 变为 65，**不再是 2 的幂次**，编译器无法用移位替代乘法计算行地址，地址计算指令数增加。这个额外开销在大规模下被 FFMA 计算掩盖，在 256 规模下无法被掩盖，导致明确退步。

padding 消除了 smem_A 写入的 8-way conflict，但 conflict 本身不在关键路径上，消除它的收益接近零，而引入的非 2 的幂次行宽开销在小规模下反而成为负担。

### 2.7 cuda_core_sgemm_v5_double_buf
#### 2.7.1 方案分析

v4 每个 tile 迭代的执行时间线：

```
[搬运 Global→smem] → [sync] → [计算 smem→reg→FFMA] → [sync]
      ↑ CUDA core 空闲                ↑ Global Memory 带宽空闲
```

用两块 smem 交替，将 tile_{k+1} 的 Global Memory 读取与 tile_k 的计算重叠：

```
预搬运 tile_0 → smem[0]
k=0: ldg tile_1→寄存器  ||  计算 smem[0]  →  sync  →  寄存器→smem[1]  →  sync
k=1: ldg tile_2→寄存器  ||  计算 smem[1]  →  sync  →  寄存器→smem[0]  →  sync
...
```

SM75 无 `cp.async`，用**寄存器 prefetch** 模拟：`ldg` 发射后不阻塞后续指令，在计算阶段执行期间数据从 Global Memory 到达寄存器，计算结束后再 `sts` 写入 smem。

**`ldg` 的作用**：
1. **只读缓存访问**
    - `ldg` 是 Load Global (read-only cache) 指令，数据会先尝试载入 **L1 只读缓存** 或 **L2**。
    - 对于重复访问的只读数据（如矩阵 A/B 的元素），可减少 L1/Shared Memory 的占用。
2. **寄存器直接载入**
    - 和普通 `global memory load` 类似，`ldg` 会将数据加载到寄存器，但**不会污染 Shared Memory 或 L1 写回缓存**。
3. **潜在的延迟隐藏**
    - 在某些 GPU 架构上（Kepler 及之后），`ldg` 可以和计算部分重叠，但这并不是严格的异步，只是对缓存访问延迟的优化。

smem 翻倍后每 SM 可驻留 block 数：

$$ \left\lfloor \frac{65536}{32768} \right\rfloor = 2\ \text{block},\quad \text{Occupancy} = \frac{2 \times 8}{32} = 50\% $$

warp 调度掩盖延迟的能力减半。**净收益取决于 overlap 节省的时间是否覆盖 Occupancy 损失，需实测判断。**

#### 2.7.2 代码

```cuda
#include "gemm.h"

static constexpr int BM = 64;
static constexpr int BN = 64;
static constexpr int BK = 32;
static constexpr int TM = 4;
static constexpr int TN = 4;

static_assert(BK % 4 == 0);
static_assert(BN % 4 == 0);

// ---------------------------------------------------------------
// 改动 1：用 PTX ld.global.ca 显式加载，无分支，编译器可乱序调度
// __ldg 走 texture cache 路径（只读），SM75 上等价于
// ld.global.nc.v4.f32，warp scheduler 可在数据未就绪时切换
// ---------------------------------------------------------------
__device__ __forceinline__ float4 ldg128_safe(
    const float* ptr, int r, int c, int rows, int cols)
{
    float4 val = {0.f, 0.f, 0.f, 0.f};
    if (r >= rows) return val;
    if (c + 3 < cols) {
        val = __ldg(reinterpret_cast<const float4*>(&ptr[r * cols + c]));
    } else {
        val.x = (c     < cols) ? ptr[r * cols + c    ] : 0.f;
        val.y = (c + 1 < cols) ? ptr[r * cols + c + 1] : 0.f;
        val.z = (c + 2 < cols) ? ptr[r * cols + c + 2] : 0.f;
        val.w = (c + 3 < cols) ? ptr[r * cols + c + 3] : 0.f;
    }
    return val;
}

// ---------------------------------------------------------------
// 改动 2：__launch_bounds__ 限制每线程寄存器数
// 256 线程/block，目标 occupancy = 2 blocks/SM（SM75 共 64KB smem）
// double buf 占 32KB，2 blocks × 32KB = 64KB，恰好满
// 限制寄存器 ≤ 64，保证 2 blocks 并发
// ---------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void sgemm_v5_double_buf_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float*       __restrict__ C,
    int M, int N, int K,
    float alpha, float beta)
{
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int tid = ty * blockDim.x + tx;

    const int thread_row = ty * TM;
    const int thread_col = tx * TN;

    // double buffer smem
    __shared__ float smem_A[2][BK][BM];
    __shared__ float smem_B[2][BK][BN];
    

    float acc[TM][TN] = {};
    float reg_A[TM], reg_B[TN];
    // 故意填充非零垃圾值
    #pragma unroll
    for (int i = 0; i < TM; i++) reg_A[i] = 99999.f;
    #pragma unroll
    for (int i = 0; i < TN; i++) reg_B[i] = 99999.f;

    // prefetch 寄存器：每线程 2 次 float4 × A/B
    // BK*BM / (256*4) = 32*64/1024 = 2
    float4 pA[2], pB[2];

    const int num_tiles  = (K + BK - 1) / BK;

    // ---- 预加载第 0 个 tile 到 smem[0] ----
    #pragma unroll
    for (int i = 0, idx = tid * 4; i < 2;
            i++, idx += 256 * 4) {
        int k_ = idx % BK, m = idx / BK;
        float4 v = ldg128_safe(A, block_row + m, 0 * BK + k_, M, K);
        smem_A[0][k_  ][m] = v.x;
        smem_A[0][k_+1][m] = v.y;
        smem_A[0][k_+2][m] = v.z;
        smem_A[0][k_+3][m] = v.w;
    }
    #pragma unroll
    for (int i = 0, idx = tid * 4; i < 2;
            i++, idx += 256 * 4) {
        int n = idx % BN, k_ = idx / BN;
        float4 v = ldg128_safe(B, 0 * BK + k_, block_col + n, K, N);
        *reinterpret_cast<float4*>(&smem_B[0][k_][n]) = v;
    }
    __syncthreads();

    // 主循环
    #pragma unroll
    for (int k = 0; k < num_tiles; k++) {
        const int cur     = k & 1;
        const int next    = cur ^ 1;
        const bool has_next = (k + 1 < num_tiles);

        // ---- 发射 ldg，prefetch tile_{k+1} 到寄存器 ----
        if (has_next) {
            #pragma unroll
            for (int i = 0, idx = tid * 4; i < 2;
                    i++, idx += 256 * 4) {
                int k_ = idx % BK, m = idx / BK;
                pA[i] = ldg128_safe(
                    A, block_row + m, (k+1) * BK + k_, M, K);
            }
            #pragma unroll
            for (int i = 0, idx = tid * 4; i < 2;
                    i++, idx += 256 * 4) {
                int n = idx % BN, k_ = idx / BN;
                pB[i] = ldg128_safe(
                    B, (k+1) * BK + k_, block_col + n, K, N);
            }
        }

        // ---- FMA（掩盖上方 ldg 的 latency）----
        #pragma unroll
        for (int k_ = 0; k_ < BK; k_++) {
            #pragma unroll
            for (int m = 0; m < TM; m++)
                reg_A[m] = smem_A[cur][k_][thread_row + m];
            #pragma unroll
            for (int n = 0; n < TN; n++)
                reg_B[n] = smem_B[cur][k_][thread_col + n];
            #pragma unroll
            for (int m = 0; m < TM; m++)
                #pragma unroll
                for (int n = 0; n < TN; n++)
                    acc[m][n] += reg_A[m] * reg_B[n];
        }

        // ---- sync + sts：此时 ldg 数据已就绪 ----
        if (has_next) {
            __syncthreads();
            #pragma unroll
            for (int i = 0, idx = tid * 4; i < 2;
                 i++, idx += 256 * 4) {
                int k_ = idx % BK, m = idx / BK;
                smem_A[next][k_  ][m] = pA[i].x;
                smem_A[next][k_+1][m] = pA[i].y;
                smem_A[next][k_+2][m] = pA[i].z;
                smem_A[next][k_+3][m] = pA[i].w;
            }
            #pragma unroll
            for (int i = 0, idx = tid * 4; i < 2;
                 i++, idx += 256 * 4) {
                int n = idx % BN, k_ = idx / BN;
                *reinterpret_cast<float4*>(&smem_B[next][k_][n]) = pB[i];
            }
            __syncthreads();
        }
    }

    // ---- 写回 C ----
    #pragma unroll
    for (int m = 0; m < TM; m++) {
        const int gr = block_row + thread_row + m;
        const int gc = block_col + thread_col;
        if (gr >= M) continue;
        // 前 4 列
        if (gc + 3 < N) {
            float4 out = {acc[m][0], acc[m][1], acc[m][2], acc[m][3]};
            if (beta != 0.f) {
                float4 old =
                    __ldg(reinterpret_cast<const float4 *>(&C[gr * N + gc]));
                out.x = alpha*out.x + beta*old.x;
                out.y = alpha*out.y + beta*old.y;
                out.z = alpha*out.z + beta*old.z;
                out.w = alpha*out.w + beta*old.w;
            } else {
                out.x *= alpha; out.y *= alpha;
                out.z *= alpha; out.w *= alpha;
            }
            *reinterpret_cast<float4*>(&C[gr * N + gc]) = out;
        } else {
            #pragma unroll
            for (int n = 0; n < TN; n++) {
                int col = gc + n;
                if (col < N)
                    C[gr * N + col] =
                        alpha * acc[m][n] + beta * C[gr * N + col];
            }
        }
    }
}

void sgemm_v5_double_buf(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    float alpha, float beta)
{
    // 改动 5：显式配置 smem 上限，保证 32KB 分配成功
    cudaFuncSetAttribute(
        sgemm_v5_double_buf_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);

    dim3 block(BN / TN, BM / TM);  // 16×16 = 256
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    sgemm_v5_double_buf_kernel<<<grid, block>>>(A, B, C, M, N, K, alpha, beta);
    CUDA_CHECK_LAST();
}
```

#### 2.7.3 数据分析

|M=N=K|v4_vec (TFLOPS)|v5_double_buf (TFLOPS)|增量|vs 峰值 (5.44T)|
|---|---|---|---|---|
|256|1.0638|1.0670|+0.3%|19.6%|
|512|1.6309|1.6061|-1.5%|29.5%|
|1024|1.8906|1.9253|+1.8%|35.4%|
|2048|1.1422|1.1466|+0.4%|21.1%|

Double Buffering 的理论模型假设 Global Memory Load 延迟可被 FMA 计算完全掩盖。实际有效的条件是：

$$ T_{\text{compute}}(\text{tile}_k) \geq T_{\text{ldg}}(\text{tile}_{k+1}) $$

对 v5 的参数 $BM=BN=64,\ BK=32,\ TM=TN=4$，计算量与搬运量：

$$ \text{FMA per tile} = BK \times TM \times TN = 32 \times 4 \times 4 = 512 \text{ FMA/thread} $$

$$ \text{LDG per tile (A+B)} = \frac{BK \times BM}{256 \times 4} \times 2 + \frac{BK \times BN}{256 \times 4} \times 2 = 2 + 2 = 4 \text{ float4/thread} $$

每次 float4 LDG 在 SM75 上的延迟约 200~400 cycle（L2 miss），而 512 FMA 在 peak 情况下需约：

$$ \frac{512 \text{ FMA}}{2 \text{ FMA/cycle}} = 256 \text{ cycles} $$

**计算窗口（256 cycles）< LDG 延迟（200–400 cycles）**，即 FMA 不足以掩盖 LDG。

此外，寄存器 prefetch 路径（SM75 无 `cp.async`）需要占用 `pA[2]` + `pB[2]` 共 16 个额外寄存器，寄存器压力从 v4 的 59 上升，导致 occupancy 降低抵消了延迟隐藏收益。

v5 的 sync 时序：

```
loop k:
  发射 LDG(tile_{k+1}) → 寄存器
  执行 FMA(tile_k) 从 smem[cur]        ← 试图掩盖 LDG
  __syncthreads()                       ← 等待所有 warp 到达
  写寄存器 → smem[next]
  __syncthreads()                       ← 保证 STS 完成
```

第一个 `__syncthreads()` 是全 block 屏障，若某个 warp 的 FMA 先完成，它必须等待最慢的 warp。在 256 线程（8 个 warp）下，warp divergence 使实际等待时间接近最坏情况。**两次 sync 仍然将搬运和计算串行化**，仅将 LDG latency 从 sync 之后移到 sync 之前，并未真正重叠。

#### 2.7.4 瓶颈分析

在 M=N=K=1024 时，v5 达到 1.9253 TFLOPS，对应峰值利用率 35.4%，主要瓶颈：

1. **smem_B 的 2-way bank conflict**（继承自 v4，未解决）
2. **double buffering 掩盖失效：** LDG 延迟（L2 miss）约 200–400 cycles，计算窗口不足以完全掩盖 LDG 延迟。
3. **寄存器压力升高**：`pA[2]/pB[2]` 额外占用 8 个寄存器，`--launch_bounds__(256,2)` 约束上限 64 个，marginal occupancy 不改善
4. **M=2048 性能断崖**：1.1466 TFLOPS，远低于 1024 规模的 1.9253，推测 L2 cache 失效（BM=64 的 block tile 数量增大，L2 working set 超出 2MB）

### 2.8 cuda_core_sgemm_v6_large_tile
#### 2.8.1 方案分析

v5（BM=BN=64, BK=32, TM=TN=4）在 M=N=K=1024 达到 1.9253 TFLOPS，占峰值 35.4%。剩余 64.6% 的损失来源需要逐层定位。

**计算访存比（tile 级）：**

$$ \text{AI}_{v5} = \frac{2 \times 64 \times 64}{(64 + 64) \times 4} = 16.0\ \text{FLOP/B} $$

Ridge Point = 18.9 FLOP/B，v5 的 AI 低于 Ridge Point，**仍处于 memory-bound 区间**。这是根本瓶颈——在 smem 复用率不足的情况下，无论如何优化计算侧（ILP、warp tiling）都无法突破带宽天花板。

优化方向1：提升 AI  → 增大 BM、BN

优化方向2：增强 double buffering 掩盖效果 → 增大计算窗口 → 增大 BK、TM×TN

三个方向的调整受 smem 和寄存器两个硬约束：

**smem 约束（SM75，64 KB/SM，目标 ≥2 blocks/SM）：**

$$ \text{smem\_per\_block} = 2 \times (BK \times BM + BK \times BN) \times 4 \leq \frac{64\text{ KB}}{2} = 32\text{ KB} $$

$$ BK \times (BM + BN) \leq 4096 $$

在 $BM = BN = 128$ 下：

$$ BK \leq \frac{4096}{256} = 16 $$

BK 最大取 16，smem = $2 \times 16 \times 256 \times 4 = 32\text{ KB}$，恰好满足 2 blocks/SM。

**寄存器约束（目标 2 blocks/SM，256 线程/block）：**

$$ \text{reg/thread} \leq \frac{65536}{256 \times 2} = 128 $$

`acc[TM][TN] = acc[8][8]` 占 64 个寄存器，加上 `reg_A[8]`、`reg_B[8]`、prefetch 寄存器，总计约 85–90 个，**满足 128 的上限**。

#### 2.8.2 代码
```cuda
#include "gemm.h"

static constexpr int BM = 128;
static constexpr int BN = 128;
static constexpr int BK = 16;
static constexpr int TM = 8;
static constexpr int TN = 8;

static_assert(BK % 4 == 0);
static_assert(BN % 4 == 0);

// 每线程 LDG 次数
static constexpr int LDG_A = (BK * BM) / (256 * 4);  // = 2
static constexpr int LDG_B = (BK * BN) / (256 * 4);  // = 2

__device__ __forceinline__ float4 ldg128_safe(
    const float* ptr, int r, int c, int rows, int cols)
{
    float4 val = {0.f, 0.f, 0.f, 0.f};
    if (r >= rows) return val;
    if (c + 3 < cols) {
        val = __ldg(reinterpret_cast<const float4*>(&ptr[r * cols + c]));
    } else {
        val.x = (c     < cols) ? ptr[r * cols + c    ] : 0.f;
        val.y = (c + 1 < cols) ? ptr[r * cols + c + 1] : 0.f;
        val.z = (c + 2 < cols) ? ptr[r * cols + c + 2] : 0.f;
        val.w = (c + 3 < cols) ? ptr[r * cols + c + 3] : 0.f;
    }
    return val;
}

// 256 线程/block，smem=16KB → 4 blocks/SM（SM75 64KB smem 下）
__global__ __launch_bounds__(256, 2)
void sgemm_v6_large_tile_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float*       __restrict__ C,
    int M, int N, int K,
    float alpha, float beta)
{
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    const int tx  = threadIdx.x;   // [0, BN/TN) = [0, 16)
    const int ty  = threadIdx.y;   // [0, BM/TM) = [0, 16)
    const int tid = ty * blockDim.x + tx;

    const int thread_row = ty * TM;
    const int thread_col = tx * TN;

    __shared__ float smem_A[2][BK][BM];
    __shared__ float smem_B[2][BK][BN];

    float acc[TM][TN] = {};
    float reg_A[TM], reg_B[TN];
    // 故意填充非零垃圾值
#pragma unroll
    for (int i = 0; i < TM; i++) reg_A[i] = 99999.f;
#pragma unroll
    for (int i = 0; i < TN; i++) reg_B[i] = 99999.f;

    // prefetch 寄存器：每线程 2 次 float4 × A/B
    // BK*BM / (256*4) = 16*128/1024 = 2
    float4 p_A[LDG_A], p_B[LDG_B];

    const int num_tiles  = (K + BK - 1) / BK;

    // ---- 预加载第 0 个 tile 到 smem[0] ----
#pragma unroll
    for (int i = 0, idx = tid * 4; i < LDG_A; i++, idx += 256 * 4) {
        int k_ = idx % BK, m = idx / BK;
        p_A[i] = ldg128_safe(A, block_row + m, 0 * BK + k_, M, K);
        smem_A[0][k_    ][m] = p_A[i].x;
        smem_A[0][k_ + 1][m] = p_A[i].y;
        smem_A[0][k_ + 2][m] = p_A[i].z;
        smem_A[0][k_ + 3][m] = p_A[i].w;
    }
#pragma unroll
    for (int i = 0, idx = tid * 4; i < LDG_B; i++, idx += 256 * 4) {
        int n = idx % BN, k_ = idx / BN;
        p_B[i] = ldg128_safe(B, 0 * BK + k_, block_col + n, K, N);
        *reinterpret_cast<float4*>(&smem_B[0][k_][n]) = p_B[i];
    }
    __syncthreads();

// 主循环
#pragma unroll
    for (int k = 0; k < num_tiles; k++) {
        const int cur     = k & 1;
        const int next    = cur ^ 1;
        const bool has_next = (k + 1 < num_tiles);

        // ---- 发射 ldg，prefetch tile_{k+1} 到寄存器 ----
        if (has_next) {
#pragma unroll
            for (int i = 0, idx = tid * 4; i < 2;
                    i++, idx += 256 * 4) {
                int k_ = idx % BK, m = idx / BK;
                p_A[i] = ldg128_safe(
                    A, block_row + m, (k+1) * BK + k_, M, K);
            }
#pragma unroll
            for (int i = 0, idx = tid * 4; i < 2;
                    i++, idx += 256 * 4) {
                int n = idx % BN, k_ = idx / BN;
                p_B[i] = ldg128_safe(
                    B, (k+1) * BK + k_, block_col + n, K, N);
            }
        }

        // ---- FMA（掩盖上方 ldg 的 latency）----
#pragma unroll
        for (int k_ = 0; k_ < BK; k_++) {
#pragma unroll
            for (int m = 0; m < TM; m++)
                reg_A[m] = smem_A[cur][k_][thread_row + m];
#pragma unroll
            for (int n = 0; n < TN; n++)
                reg_B[n] = smem_B[cur][k_][thread_col + n];
#pragma unroll
            for (int m = 0; m < TM; m++)
#pragma unroll
                for (int n = 0; n < TN; n++)
                    acc[m][n] += reg_A[m] * reg_B[n];
        }

        // ---- sync + sts：此时 ldg 数据已就绪 ----
        if (has_next) {
            __syncthreads();
#pragma unroll
            for (int i = 0, idx = tid * 4; i < 2;
                 i++, idx += 256 * 4) {
                int k_ = idx % BK, m = idx / BK;
                smem_A[next][k_  ][m] = p_A[i].x;
                smem_A[next][k_+1][m] = p_A[i].y;
                smem_A[next][k_+2][m] = p_A[i].z;
                smem_A[next][k_+3][m] = p_A[i].w;
            }
#pragma unroll
            for (int i = 0, idx = tid * 4; i < 2;
                 i++, idx += 256 * 4) {
                int n = idx % BN, k_ = idx / BN;
                *reinterpret_cast<float4*>(&smem_B[next][k_][n]) = p_B[i];
            }
            __syncthreads();
        }
    }

    // ---- 写回 C ----
#pragma unroll
    for (int m = 0; m < TM; m++) {
        const int gr = block_row + thread_row + m;
        const int gc = block_col + thread_col;
        if (gr >= M) continue;

        int remaining_cols = N - gc;

        if (remaining_cols >= 8) {
            // 拆成两个 float4 写回
            float4 out0 = {acc[m][0], acc[m][1], acc[m][2], acc[m][3]};
            float4 out1 = {acc[m][4], acc[m][5], acc[m][6], acc[m][7]};

            if (beta != 0.f) {
                float4 old0 = __ldg(reinterpret_cast<const float4*>(&C[gr * N + gc + 0]));
                float4 old1 = __ldg(reinterpret_cast<const float4*>(&C[gr * N + gc + 4]));

                out0.x = alpha*out0.x + beta*old0.x;
                out0.y = alpha*out0.y + beta*old0.y;
                out0.z = alpha*out0.z + beta*old0.z;
                out0.w = alpha*out0.w + beta*old0.w;

                out1.x = alpha*out1.x + beta*old1.x;
                out1.y = alpha*out1.y + beta*old1.y;
                out1.z = alpha*out1.z + beta*old1.z;
                out1.w = alpha*out1.w + beta*old1.w;
            } else {
                out0.x *= alpha; 
                out0.y *= alpha; 
                out0.z *= alpha; 
                out0.w *= alpha;
                out1.x *= alpha; 
                out1.y *= alpha; 
                out1.z *= alpha; 
                out1.w *= alpha;
            }

            *reinterpret_cast<float4*>(&C[gr * N + gc + 0]) = out0;
            *reinterpret_cast<float4*>(&C[gr * N + gc + 4]) = out1;

        } else {
            // 边界列不足 8，逐列写回
#pragma unroll
            for (int n = 0; n < TN && n < remaining_cols; n++) {
                C[gr * N + gc + n] =
                    alpha * acc[m][n] + beta * C[gr * N + gc + n];
            }
        }
    }
}

void sgemm_v6_large_tile(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    float alpha, float beta)
{
    // cudaFuncSetAttribute(
    //     sgemm_v6_large_tile_kernel,
    //     cudaFuncAttributePreferredSharedMemoryCarveout,
    //     cudaSharedmemCarveoutMaxShared);

    dim3 block(BN / TN, BM / TM);  // 16×16 = 256
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    sgemm_v6_large_tile_kernel<<<grid, block>>>(A, B, C, M, N, K, alpha, beta);
    CUDA_CHECK_LAST();
}
```

#### 2.8.3 数据分析

|M=N=K|v4_vec|v5_double_buf|v6 (BK=16)|峰值利用率|vs v4|
|---|---|---|---|---|---|
|256|1.0695|0.9347|0.5369|9.9%|−49.8%|
|512|1.5688|1.6267|1.6994|31.2%|+8.3%|
|1024|1.8902|1.9050|**2.5315**|**46.5%**|**+33.9%**|
|2048|1.1435|1.1473|1.6317|30.0%|+42.8%|

- **M=N=K=256：wave quantization 主导**

$$ \text{grid}_{v6} = \left\lceil\frac{256}{128}\right\rceil^2 = 4\ \text{blocks},\quad \text{grid}_{v4} = \left\lceil\frac{256}{64}\right\rceil^2 = 16\ \text{blocks} $$

SM75 共 24 SM，v6 仅 4 blocks，SM 利用率 $4/24 \approx 17\%$。v4 的 16 blocks 利用率 $67\%$，因此 v6 在此规模的性能（0.4863）不及 v4（1.0646）的一半。

- **M=N=K=512：v6 首次超越 v4**

$$ \text{grid}_{v6} = 16\ \text{blocks},\quad \text{SM 利用率} = 67\% $$

v6（1.6696）> v4（1.5742），差距 +6.1%。AI 提升（32 vs 16 FLOP/B）开始发挥作用，但 SM 利用率仍未饱和，收益有限。

- **M=N=K=1024：性能峰值**

$$ \text{grid}_{v6} = 64\ \text{blocks},\quad \text{blocks/SM} \approx 2\text{–}3,\quad \text{SM 利用率} = 100\% $$

v6（2.5081）vs v4（1.8965），提升 **+32.2%**。AI 超过 Ridge Point：

$$ \text{AI}_{v6} = 32.0\ \text{FLOP/B} > 18.9\ \text{FLOP/B (Ridge Point)} $$

Roofline 上界切换到 compute-bound：

$$ \text{上界} = \min(5.44,\ 0.288 \times 32.0) = \min(5.44,\ 9.22) = 5.44\ \text{TFLOPS} $$

实测 2.508 TFLOPS，利用率 46.1%，剩余损失来自 smem_B bank conflict（2-way，TN=8）。

- **M=N=K=2048：性能回落**

v6（1.6329）相比 1024 的 2.5081 下降 **-34.9%**，但仍比 v4（1.1406）高 +43.2%。回落原因：

working set 超出 L2：

$$ (A + B + C) = 3 \times 2048^2 \times 4\ \text{B} = 48\ \text{MB} \gg 1.5\ \text{MB (L2)} $$

每次 LDG 均为 DRAM miss，实际带宽受 288 GB/s 限制。此时 AI=32 的优势部分被 DRAM 延迟抵消，但大 tile 减少了 block 总数（256 blocks vs v4 的 1024 blocks），**总 LDG 次数降低 4 倍**，仍保留显著优势。

#### 2.8.4 瓶颈分析
##### 2.8.4.1 理论上限

SM75（GTX 1660 Ti）的硬件参数：

$$ \text{Peak FP32} = 5.44\ \text{TFLOPS},\quad \text{BW} = 288\ \text{GB/s},\quad \text{Ridge Point} = 18.9\ \text{FLOP/B} $$

v6 的 AI：

$$ \text{AI} = \frac{2 \times BM \times BN}{(BM + BN) \times 4} = \frac{2 \times 128 \times 128}{256 \times 4} = 32.0\ \text{FLOP/B} $$

AI > Ridge Point，Roofline 上界为 compute-bound：

$$ \text{Roofline} = 5.44\ \text{TFLOPS} $$

实测 1024 规模 2.5315 TFLOPS，利用率 **46.5%**，损失 **53.5%**。

损失来自四个层次，从硬件到算法依次剥离：

$$ \underbrace{5.44}_{\text{Peak}} \xrightarrow{-\text{occupancy}} \xrightarrow{-\text{bank conflict}} \xrightarrow{-\text{loop overhead}} \xrightarrow{-\text{其他}} 2.53 $$

##### 2.8.4.2 Occupancy 损失

SM75 资源上限：65536 寄存器/SM，64 KB smem/SM，32 warps/SM，1024 线程/SM。

v6 每 block：256 线程（8 warps），smem = 32 KB。

smem 约束：

$$ \left\lfloor \frac{64\ \text{KB}}{32\ \text{KB}} \right\rfloor = 2\ \text{blocks/SM} \Rightarrow 16\ \text{warps/SM} $$

寄存器约束（`__launch_bounds__(256, 2)` 限定上限 128/thread）：

$$ \left\lfloor \frac{65536}{256 \times 96} \right\rfloor = 2\ \text{blocks/SM} \Rightarrow 16\ \text{warps/SM} $$

实际寄存器数（`acc[64] + reg_A[8] + reg_B[8] + p_A[8] + p_B[8]` ≈ 96）与 smem 约束吻合，两者均限定为 **2 blocks/SM = 16 warps/SM**。

理论 warp occupancy：

$$ \frac{16}{32} = 50\% $$

occupancy = 50% 对应的 TFLOPS 上界（假设其他完美）：

$$ 5.44 \times 50\% = 2.72\ \text{TFLOPS} $$

实测 2.53，说明 **occupancy 是主导损失**，将上界从 5.44 压缩到 2.72。

##### 2.8.4.3 bank conflict 

smem_A 布局 `[2][BK][BN] = [2][16][128]`。
写入阶段：按列写入，4 路冲突；
读取阶段：warp 前 16 个线程访问同一个 bank $(ty \times 8) \: mod \: 32$，后 16 个访问另一个$((ty + 1) \times 8) \: mod \: 32$，Broadcast，无冲突。

smem_B 布局 `[2][BK][BN] = [2][16][128]`：
写入阶段：`n = idx % BN, k_ = idx / BN`，同一 warp 所有线程访问同一行，无冲突。
读取阶段：同一列 $tx$ 读取相同 bank $(tx \times 8 + n) \: mod \: 32$，Broadcast；同一行读取不同列，无冲突。

同一 warp 内 32 个线程，但 block 为 16×16，warp 按行优先排列（tx 方向），实际一个 warp 内 tx ∈ [0,15]（前 16 线程）或 tx ∈ [0,15]（后 16 线程共享同一 ty），一行线程有 4 路冲突，一个 warp 则有 8 路冲突。

smem 读基本被 FMA 掩盖，bank conflict 对 TFLOPS 几乎无影响。

##### 2.8.4.4 Loop Overhead 损失

每次迭代两次 `__syncthreads()`，共 $K/BK = 64$ 次迭代：

$$ \text{sync overhead} = 64 \times 2 \times 20\ \text{cycles} = 2560\ \text{cycles（估算）} $$

FMA 总周期（理想）：

$$ \frac{2 \times 1024^3}{5.44 \times 10^{12}} \times 1.8 \times 10^9 \approx 700{,}000\ \text{cycles/block} $$

overhead 占比 $\approx 0.4\%$，可忽略。

##### 2.8.4.5 Wave quantization（1024 规模）

$$ \text{grid} = \frac{1024}{128} \times \frac{1024}{128} = 64\ \text{blocks} $$

$$ 64 / 24\ \text{SM} = 2.67\ \text{blocks/SM（非整数）} $$

64 blocks 在 24 SM 上的分配：$24 \times 2 = 48$ blocks 第一波，$64 - 48 = 16$ blocks 第二波。第二波只占 $16/24 \approx 67\%$ 的 SM，产生 tail effect。

有效利用率修正：

$$ \frac{64}{3 \times 24} \times 3 = \frac{64}{72} \approx 88.9\%\ \text{的时间 SM 满负荷} $$

最后一波 16 blocks 在 16 个 SM 上运行时，另外 8 个 SM 空闲，等效损失约 $\frac{8}{24} \times \frac{T_{\text{last\_wave}}}{T_{\text{total}}}$。tail wave 占总时间的比例约 $1/3$，损失：

$$ \frac{8}{24} \times \frac{1}{3} \approx 11\%\ \text{的 SM 利用率损失} $$

这是 2.72 → 2.5315 之间 7.2% 损失的主要来源。

##### 2.8.4.5 总结

| 瓶颈                   | 当前损失     | 可解决性  | 解决方案                      |
| -------------------- | -------- | ----- | ------------------------- |
| Occupancy 50%        | 主导（~50%） | 部分可解  | 减小 smem（降 BK）或切换 WMMA     |
| smem_B bank conflict | ~0%      | 基本不可解 | 已被 FMA 掩盖                 |
| Loop overhead        | ~0.4%    | 基本不可解 | BK 已是约束下最大值，overhead 不可避免 |
| Wave quantization    | ~6.8%    | 基本不可解 | SM 7.5下，已经拉满了             |
| **smem→寄存器流量 = 1 Byte/flop** | **主导（~50%）** | **可解** | **寄存器分块 4×4 → 8×8，把流量减半，见 2.10** |

occupancy 是主导瓶颈，提升路径只有两条：

**路径 A：降低 smem 占用，换取更高 occupancy**

降低BK，减少smem，但是occupancy 提升被 BK 减小带来的其他代价（loop overhead 翻倍、double buf 窗口缩小）完全抵消。**路径 A 在当前框架内已无空间。**

**路径 B：切换 Tensor Core（WMMA）**

将 acc 寄存器存入 Tensor Core 的 fragment 中，缓解寄存器压力。

### 2.9 cuda_core_sgemm_v5_swizzle4（正确的 swizzle：XOR 只作用于 float4 组号）

#### 2.9.1 先补上 2.5 缺的那半个解释

2.5 的结论是"swizzle 收益在误差范围内"，归因于两点：写入冲突权重低、warp 调度掩盖了冲突延迟。这两条都对，但漏掉了最关键的一条——**2.5 的 swizzle 把读取侧的向量化加载打掉了**。

对三个版本做 SASS 对拍（`cuobjdump -sass`，统计 LDS 指令宽度）：

| 版本 | LDS.128 | LDS.64 | LDS.32（标量） | LOP3 | 指令总数 |
| --- | --- | --- | --- | --- | --- |
| v4_vec | 64 | 0 | 0 | 0 | 1056 |
| v5_padding | 56 | 16 | 16 | 0 | 1080 |
| v5_swizzle | 36 | 0 | **112** | 34 | 1192 |

v4 的内层循环每轮 k 只需要 2 条 `LDS.U.128`（A 取 4 个连续元素、B 取 4 个连续元素），共 32×2 = 64 条，完全向量化。

v5_swizzle 的读取写成 `smem_A[k_][(thread_row + m) ^ swz]`。**按 4 字节粒度异或之后，"连续"这个性质对编译器不再可见**：它无法证明同一线程负责的 4 个地址仍然相邻，于是 32 条 `LDS.128` 退化成 112 条标量 `LDS`，再加上 34 条 `LOP3` 做异或寻址，指令总数从 1056 涨到 1192（+13%）。

所以 2.5 的真实账本是：

$$
\underbrace{-10\%}_{\text{消掉 8 路写冲突的收益}} + \underbrace{+13\%}_{\text{LDS.128 退化为标量 + XOR 寻址}} \approx \text{净亏 3\%}
$$

实测确实如此：4096³ 下 v4 约 56.9 ms，v5_swizzle 约 59.2~61.3 ms。

**先验证"swizzle 到底有没有消掉冲突"**，把搬运阶段那 4 条 `smem_A[k_+j][...] = val.*` 的访存模式单独拿出来重复跑（纯 store 微基准）：

| smem_A 布局 | 耗时 | 吞吐 |
| --- | --- | --- |
| `[32][64]` 原始（8 路冲突） | 204.9 ms | 1310 Mstore/s |
| `[32][65]` padding | 37.2 ms | 7210 Mstore/s |
| `[32][64]` + 标量 swizzle | 36.7 ms | 7307 Mstore/s |

两者都把 8 路冲突彻底消掉了，成绩几乎一样。**冲突确实被消掉了，问题出在代价上。**

#### 2.9.2 方案：XOR 只作用于「float4 组的组号」

把 smem_A 的列索引按 4 个一组分成 group 与 local，异或只作用于 group：

$$
\text{group} = m \gg 2 \in [0,15], \qquad \text{local} = m \mathbin{\&} 3
$$

$$
\text{col} = \big((\text{group} \oplus (k\_ \gg 2)) \ll 2\big) \;|\; \text{local}
$$

**写侧验证（8 行互不碰撞）**：搬运循环里线程负责的是 `k_ = i % BK, m = i / BK`，warp 内 $k_ \in \{0,4,8,\dots,28\}$ 的 8 个线程共享同一个列 $m$。此时 $k_ \gg 2 = 0,1,\dots,7$，8 个组号两两不同，落到 8 个不同的 128-bit 组；每组占 4 个 bank，正好铺满 32 个 bank，无冲突。✓

**读侧验证（不破坏向量化）**：线程负责的 4 个连续列 $m = \text{thread\_row}+0..3$ 同属一个 group（$TM=4$ 且 $\text{thread\_row} = ty \times 4$ 是 4 的倍数），因此

$$
\text{col} = \big((ty \oplus (k\_ \gg 2)) \ll 2\big) + m
$$

是一个**常量基址 + 连续下标**，连续性对编译器完全可见，`LDS.128` 保住了。✓

#### 2.9.3 代码

见 [kernels/cuda_core_sgemm/sgemm_v5_swizzle4.cu](https://github.com/MrDotZLC/my_llm_practice/blob/main/kernels/cuda_core_sgemm/sgemm_v5_swizzle4.cu)。核心差异只有两行：

```cuda
// 写：只异或 float4 组号
const int col = (((m >> 2) ^ (k_ >> 2)) << 2) | (m & 3);
smem_A[k_][col] = val.x;  smem_A[k_+1][col] = val.y;
smem_A[k_+2][col] = val.z;  smem_A[k_+3][col] = val.w;

// 读：常量基址 + 连续下标 -> 仍是 LDS.128
const int a_base = (ty ^ (k_ >> 2)) * 4;
for (int m = 0; m < TM; m++) reg_A[m] = smem_A[k_][a_base + m];
```

#### 2.9.4 实测

SASS 指纹回到了 v4 的水平：`64 × LDS.U.128`，指令总数 1064（v4 是 1056，几乎零额外开销）。

| M=N=K | v4_vec | v5_padding | v5_swizzle（错粒度） | **v5_swizzle4** | swizzle4 vs v4 |
| --- | --- | --- | --- | --- | --- |
| 1024 | 1.14 ms | 1.10 ms | — | 1.06 ms | 1.07× |
| 2048 | 8.31 ms | 6.67 ms | — | 6.16 ms | 1.35× |
| 4096 | 57.9 ms | 53.1 ms | 61.3 ms | 50.3 ms | **1.19×** |

（同一台 GTX 1660 Ti，同进程对比；绝对 TFLOPS 随温度/时钟波动，比值稳定。）

**小结：bank conflict 分析必须落到"每条指令实际访存的地址"上，而不是标量下标上。** 同样是"消除 8 路冲突"，padding 几乎免费，标量粒度 swizzle 却要倒贴 13% 的指令数。CUTLASS 里所有 swizzle（`Swizzle<3,3,3>` 之类）都以 128-bit 为单位，原因就在这里。

### 2.10 cuda_core_sgemm_v7_swizzle8（提高寄存器分块：把 1 byte/flop 降到 0.5）

#### 2.10.1 先证伪两条直觉

在 swizzle4 的基础上想继续提升，直觉上有两条路：掩盖 Global 访存延迟、或者增大 tile 跨越屋脊点。实测都不成立。

**实验一：双缓冲 + 寄存器预取（在 swizzle4 上叠加，64×64×32 双缓冲）**

| M=N=K | swizzle4 | swizzle4 + 双缓冲 | 收益 |
| --- | --- | --- | --- |
| 1024 | 1.044 ms | 0.897 ms | 1.16× |
| 2048 | 7.411 ms | 6.762 ms | 1.10× |
| 4096 | 50.95 ms | 50.79 ms | **1.00×** |

大尺寸下完全没有收益。原因和 2.4 / 2.7 一样：$BK=32$ 时计算时间远大于 Global 加载延迟，而且双缓冲把 smem 从 16 KB 翻到 32 KB、占用率从 100% 掉到 50%，正好抵消。

**实验二：诊断版——保留全部 smem 访存/同步，只删掉 Global 读写**

| M=N=K | swizzle4 | 删掉 Global 访存 | 收益 |
| --- | --- | --- | --- |
| 1024 | 1.064 ms | 0.857 ms | 1.24× |
| 2048 | 6.163 ms | 5.613 ms | 1.10× |
| 4096 | 50.33 ms | 44.42 ms | 1.13× |

**把整块 Global 访存全部删掉，也只快 10~24%。** 也就是说 Global 访存只占 10~20%，剩下 80% 的时间花在"smem 读 + FMA + 同步"这条骨架上。想提速必须动这条骨架。

#### 2.10.2 卡点：4×4 分块的 smem 流量正好等于硬件平衡点

每个线程每轮 $k$ 需要从 smem 读 $TM + TN$ 个 float，完成 $2 \cdot TM \cdot TN$ 次浮点运算：

$$
\text{v5（4×4）}: \frac{(4+4) \times 4\ \text{Byte}}{2 \times 4 \times 4\ \text{flop}} = 1.0\ \text{Byte/flop}
\qquad
\text{v7（8×8）}: \frac{(8+8) \times 4}{2 \times 8 \times 8} = 0.5\ \text{Byte/flop}
$$

而 GTX 1660 Ti 每个 SM 的资源是：**LDS 128 Byte/cycle、FMA 128 flop/cycle**，恰好也是 1 Byte/flop。

$$
\text{要跑满 100\% FMA} \iff \text{LDS 也必须跑满 100\%}
$$

所以 4×4 分块从结构上就不可能超过 ~50% 的 FMA 利用率——实测的 50%~57%（含 Global 访存时约 50%）正是这个上界。这不是"occupancy 不够"或"调度不好"，而是**两条流水线的配比被写死了**。

把寄存器分块提到 8×8，smem 流量减半（LDS 需求降到 ~50%），FMA 才第一次真正成为瓶颈。

#### 2.10.3 实现要点：两处必须做对

**A 侧**：沿用 2.9 的 float4 粒度 swizzle。8 行分属两个 float4 组（$ty \times 8 + 0..3$ 与 $+4..7$），反解出两个常量基址即可，仍是 `LDS.128`。

**B 侧**：**不能**让线程直接拥有连续的 8 列 $tx \times 8 \dots tx \times 8 + 7$。`LDS.128` 的执行会先把 warp 拆成 4 个 8 线程的相位，相位内地址步长为 8，$(8 \cdot tx) \bmod 32$ 只覆盖 4 个 bank，每组占 4 个 bank → **4 路冲突**，正好把 8×8 带来的翻倍算术强度又还回去。

把每线程的 8 列拆成两段 $\{4tx \dots 4tx+3\}$ 与 $\{64 + 4tx \dots +3\}$（相隔 64 列），相位内步长回到 4，铺满 32 个 bank，无冲突。

读侧映射与写回必须一致：`acc[r][c]` 的 $c<4$ 对应前半段列，$c \ge 4$ 对应后半段列。

#### 2.10.4 代码

见 [kernels/cuda_core_sgemm/sgemm_v7_swizzle8.cu](https://github.com/MrDotZLC/my_llm_practice/blob/main/kernels/cuda_core_sgemm/sgemm_v7_swizzle8.cu)。关键片段：

```cuda
static constexpr int BM = 128, BN = 128, BK = 32, TM = 8, TN = 8;
static constexpr int COL_SPLIT = BN / 2;          // 64：列拆分点

// 读 A：两段 float4（swizzle 反解）
const int swz = k_ >> 2;
const int a0 = (((2 * ty    ) ^ swz) << 2);
const int a1 = (((2 * ty + 1) ^ swz) << 2);
for (int r = 0; r < 4; r++) reg_A[r]     = smem_A[k_][a0 + r];
for (int r = 0; r < 4; r++) reg_A[4 + r] = smem_A[k_][a1 + r];

// 读 B：列拆成两段，保证相位内步长为 4
for (int c = 0; c < 4; c++) reg_B[c]     = smem_B[k_][tx * 4 + c];
for (int c = 0; c < 4; c++) reg_B[4 + c] = smem_B[k_][COL_SPLIT + tx * 4 + c];
```

编译结果：116~128 寄存器、32 KB smem、无 spill，`128 × LDS.U.128`（32 轮 k × 4 条，全向量化），每线程每轮 k 为 4 条 `LDS.128` + 64 条 `FFMA`（算术强度 0.5 Byte/flop）。

#### 2.10.5 实测与结论

正确性：256/512/128/192×320/300/1000/320×256×192（含 128 的非整数倍尺寸、非平凡 $\alpha/\beta$）全部 PASS，max_err ≤ 6e-6。

性能（同进程对比，含 cuBLAS 参照）：

| M=N=K | v5_swizzle4 | **v7_swizzle8** | 加速比 | cuBLAS FP32 | swz8 / cuBLAS |
| --- | --- | --- | --- | --- | --- |
| 1024 | 1.076 ms / 2.00 TF | **0.720 ms / 2.98 TF** | 1.49× | 0.966 ms / 2.22 TF | 1.34× |
| 2048 | 7.699 ms / 2.23 TF | **4.762 ms / 3.61 TF** | 1.62× | 4.277 ms / 4.02 TF | 0.90× |
| 4096 | 61.33 ms / 2.24 TF | **41.65 ms / 3.30 TF** | 1.47× | 37.32 ms / 3.68 TF | 0.90× |

3.30~4.05 TFLOPS $\approx$ 峰值 5.44 的 **61%~74%**（随温度/时钟漂移），约为 cuBLAS FP32 的 **0.85~1.0×**（同进程测量 5 次：0.85 / 0.87 / 0.90 / 0.93 / 0.99）。差距已经不宽裕，且明显是边际收益递减区间：

* 双缓冲这条路已实测证伪（1.00×），Turing 没有 `cp.async`，也用不了 LDGSTS 流水线；
* 再加大寄存器分块（8×8 → 8×16）会把寄存器压到 1 block/SM，占用率反噬；
* 剩下约 26% 的差距主要来自每 tile 两次 `__syncthreads`、tile 边界与尾波效应，需要更细的调参（更大 BK、warp 级分工）才能榨出来。

**本节结论：当算力利用率卡在 50% 左右时，先算一遍"每条 FMA 要从 smem 搬多少字节"，再和硬件的 LDS/FMA 带宽比做对比。** 本例中 4×4 分块恰好压在平衡点上，这才是真正的天花板；occupancy 与 Global 延迟都是次要矛盾。

## 三、WMMA HGEMM（Tensor Core MMA）

[Tensor Core 介绍](Tensor%20Core%20介绍.md)

[代码库](https://github.com/MrDotZLC/my_llm_practice/tree/main/kernels/wmma)

### 3.1  wmma_hgemm_v1_naive

#### 3.1.1 参数设计
SM75 Tensor Core 唯一支持的 fragment 尺寸，三个参数均由硬件固定，无设计空间：

$$ (WM,\ WN,\ BK) = (16,\ 16,\ 16) $$

v1 无 smem，K 维每步直接调用一次 `mma_sync`，步长必须与 fragment K 尺寸对齐：

$$ BK = WK = 16 $$

SM75 硬性上限：

$$ \text{warps/block} \leq 32\ \Rightarrow\ \text{WARP\_NUM\_X} \times \text{WARP\_NUM\_Y} \leq 32 $$

v1 无 smem，寄存器消耗极低，选取：

$$ \text{WARP\_NUM\_X} = \text{WARP\_NUM\_Y} = 4\ \Rightarrow\ 16\ \text{warps/block} = 512\ \text{threads/block} $$

选 16 而非 32 的原因：保留余量，避免后续版本引入 smem 后触发 occupancy 硬降。

由 warp 数与 fragment 尺寸直接推导：

$$ BM = \text{WARP\_NUM\_Y} \times WM = 4 \times 16 = 64 $$

$$ BN = \text{WARP\_NUM\_X} \times WN = 4 \times 16 = 64 $$

#### 3.1.2 代码

```cuda
// kernels/gemm/wmma_v1.cu
// WMMA v1：每个 warp 直接从 Global Memory 读取，无 smem 复用
// 每个 warp 负责输出 C 的一个 16×16 tile
// block = (WARPS_X * 32, WARPS_Y)，每 block 共 WARPS_X * WARPS_Y 个 warp

#include "gemm.h"
#include <mma.h>
using namespace nvcuda;

// ---- tile 参数 ----
static constexpr int BM = 64;   // block tile 行数 = WARP_NUM_Y * WM
static constexpr int BN = 64;   // block tile 列数 = WARP_NUM_X * WN
static constexpr int BK = 16;   // K 维步长，等于 WMMA fragment K 尺寸

static constexpr int WM = 16;   // warp tile 行数，固定为 WMMA_M
static constexpr int WN = 16;   // warp tile 列数，固定为 WMMA_N

static constexpr int WARP_NUM_X = BN / WN;   // = 4，block 内 x 方向 warp 数
static constexpr int WARP_NUM_Y = BM / WM;   // = 4，block 内 y 方向 warp 数

__global__ void wmma_hgemm_v1_naive_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float*       __restrict__ C,
    int M, int N, int K) 
{
    // ---- warp 在 block 内的 2D 坐标 ----
    const int warp_x = threadIdx.x / 32;
    const int warp_y = threadIdx.y;

    // 该 warp 负责的 C tile 左上角（全局行列坐标）
    const int c_row = blockIdx.y * BM + warp_y * WM;
    const int c_col = blockIdx.x * BN + warp_x * WN;

    if (c_row >= M || c_col >= N) {
        return;
    }

    // ---- fragment 声明 ----
    wmma::fragment<wmma::matrix_a, WM, WN, BK, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WM, WN, BK, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WM, WN, BK, float>              c_frag;

    wmma::fill_fragment(c_frag, 0.f);

    // ---- K 维循环，步长 BK ----
    for (int bk = 0; bk < K; bk += BK) {
        const __half* a_ptr = A + c_row * K + bk;
        const __half* b_ptr = B + bk * N + c_col;

        wmma::load_matrix_sync(a_frag, a_ptr, K);
        wmma::load_matrix_sync(b_frag, b_ptr, N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    // 写回 C
    wmma::store_matrix_sync(C + c_row * N + c_col, c_frag, N, wmma::mem_row_major);
}

void wmma_hgemm_v1_naive(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha, float beta) 
{
    dim3 block(WARP_NUM_X * 32, WARP_NUM_Y);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

    wmma_hgemm_v1_naive_kernel<<<grid, block>>>(A, B, C, M, N, K);
    CUDA_CHECK_LAST();
}

```

### 3.2  wmma_hgemm_v2_smem
#### 3.2.1 参数设计

在 v1 基础上引入 smem，block 内所有 warp 共享复用 A、B tile。

**smem 尺寸约束（SM75，64 KB/SM）：**

$$ \text{smem} = (BM \times BK + BK \times BN) \times 2\ \text{Bytes} $$

保持 `BM = BN = 64`，`BK = 16`：

$$ \text{smem} = (64 \times 16 + 16 \times 64) \times 2 = 4096\ \text{Bytes} = 4\ \text{KB} $$

每 SM 可驻留：$64 / 4 = 16$ blocks，受 warp 上限约束实际为 $\lfloor 32 / 16 \rfloor = 2$ blocks，occupancy = $2 \times 16 / 32 = 100\%$。

block 共 512 线程，smem_A `[BM][BK]` = `[64][16]` = 1024 个 `half`。

每线程用 `float4`（128-bit）加载 8 个 `half`：

$$ \text{每线程加载量} = \frac{1024}{512} = 2\ \text{halfs（不够一个 float4）} $$

改用 128 线程（`WARP_NUM_X=4, WARP_NUM_Y=1`）？不合适，会改变 warp 布局。

实际做法：**512 线程各加载 2 个 half（`half2`，32-bit）**：

$$ \text{smem\_A 总量} = 64 \times 16 \times 2 = 2048\ \text{Bytes},\quad 512 \times 4\ \text{Bytes} = 2048\ \text{Bytes}\ \checkmark $$

smem_B 同理。

#### 3.2.2 代码
```cuda
#include "gemm.h"
#include <mma.h>
using namespace nvcuda;

// WMMA v2：smem tiling，block 内 warp 共享复用 A、B tile
// 相比 v1：消除 Global Memory 重复读取

static constexpr int BM = 64;
static constexpr int BN = 64;
static constexpr int BK = 16;
static constexpr int WM = 16;
static constexpr int WN = 16;
static constexpr int WARP_NUM_X = BN / WN;   // 4
static constexpr int WARP_NUM_Y = BM / WM;   // 4

__global__ void wmma_hgemm_v2_smem_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float*        __restrict__ C,
    int M, int N, int K)
{
    __shared__ __half smem_A[BM][BK]; // 64x16
    __shared__ __half smem_B[BK][BN]; // 16x64

    // warp 坐标
    const int warp_x = threadIdx.x / 32;
    const int warp_y = threadIdx.y;

    // ---- 该 warp 负责的 C tile 左上角 ----
    const int c_row = blockIdx.y * BM + warp_y * WM;
    const int c_col = blockIdx.x * BN + warp_x * WN;
    
    // ---- fragment 声明 ----
    wmma::fragment<wmma::matrix_a, WM, WN, BK, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WM, WN, BK, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WM, WN, BK, float> c_frag;
    
    wmma::fill_fragment(c_frag, 0.f);

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;

    for (int bk = 0; bk < K; bk += BK) {
        // 512 线程，每个加载 2 个half
        {
            int row = tid / (BK / 2);
            int col = (tid % (BK / 2)) * 2;

            *reinterpret_cast<half2 *>(&smem_A[row][col]) =
                *reinterpret_cast<const half2 *>(A + (blockIdx.y * BM + row) * K +
                                                bk + col);
        }
        {
            int row = tid / (BN / 2);
            int col = (tid % (BN / 2)) * 2;
            *reinterpret_cast<half2 *>(&smem_B[row][col]) =
                *reinterpret_cast<const half2 *>(B + (bk + row) * N +
                                                 blockIdx.x * BN + col);
        }
        __syncthreads();

        wmma::load_matrix_sync(a_frag, &smem_A[warp_y * WM][0], BK);
        wmma::load_matrix_sync(b_frag, &smem_B[0][warp_x * WN], BN);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        __syncthreads();
    }

    // 写回
    if (c_row < M && c_col < N) {
        wmma::store_matrix_sync(C + c_row * N + c_col, c_frag, N,
                                wmma::mem_row_major);
    }
}

void wmma_hgemm_v2_smem(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha, float beta) 
{
    dim3 block(WARP_NUM_X * 32, WARP_NUM_Y);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

    wmma_hgemm_v2_smem_kernel<<<grid, block>>>(A, B, C, M, N, K);
    CUDA_CHECK_LAST();
}

```

### 3.3  wmma_hgemm_v3_warp_tile
#### 3.3.1 参数设计

每个 warp 负责 `TM × TN` 个 fragment（v1/v2 中每 warp 只有 1×1 个 fragment），同时扩大 block tile。

**从约束反推参数：**

smem 上限 32 KB（为 v4 double buffering 预留空间，v3 占 16 KB）：

$$ (BM \times BK + BK \times BN) \times 2 \leq 16384\ \text{Bytes} $$

选 `TM = TN = 2`，`WARP_NUM_X = WARP_NUM_Y = 4`：

$$ BM = \text{WARP\_NUM\_Y} \times TM \times WM = 4 \times 2 \times 16 = 128 $$

$$ BN = \text{WARP\_NUM\_X} \times TN \times WN = 4 \times 2 \times 16 = 128 $$

选 `BK = 16`：

$$ \text{smem} = (128 \times 16 + 16 \times 128) \times 2 = 8192\ \text{Bytes} = 8\ \text{KB} $$

occupancy 验证：

$$ \text{blocks/SM} = \lfloor 64\ \text{KB} / 8\ \text{KB} \rfloor = 8,\quad \text{warps/SM} = 8 \times 16 = 128 > 32 $$

受 warp 上限约束：$\lfloor 32 / 16 \rfloor = 2$ blocks/SM，occupancy = 100%。

block = `(128, 4)` = 512 线程，smem_A `[BM][BK]` = `[128][16]` = 2048 个 `half`：

$$ \text{每线程加载量} = \frac{2048}{512} = 4\ \text{halfs} = \text{一个 float4（128-bit）} $$

smem_B `[BK][BN]` = `[16][128]` = 2048 个 `half`，同理每线程加载 4 个 `half`（float4）。

v2 用 `half2`，v3 升级为 `float4`，向量化宽度翻倍。

#### 3.3.2 代码

```
#include "gemm.h"
#include <mma.h>
using namespace nvcuda;

// WMMA v3：每 warp 持有 WARP_TILE_M×WARP_TILE_N 个 fragment，BM=BN=128
// 相比 v2：每 warp 计算量从 WM×WN 扩大到 WARP_TILE_M*WMMA_M × WARP_TILE_N*WMMA_N

static constexpr int WMMA_M = 16;   // fragment M 尺寸，SM75 硬件固定
static constexpr int WMMA_N = 16;   // fragment N 尺寸，SM75 硬件固定
static constexpr int WMMA_K = 16;   // fragment K 尺寸，SM75 硬件固定
static constexpr int BM = 128;      // block tile 行数
static constexpr int BN = 128;      // block tile 列数
static constexpr int BK = WMMA_K;   // K 维 tile 步长，等于 fragment K 尺寸
static constexpr int WARP_TILE_M = 2;   // 每 warp y 方向持有的 fragment 数
static constexpr int WARP_TILE_N = 2;   // 每 warp x 方向持有的 fragment 数
static constexpr int WARP_NUM_X = BN / (WARP_TILE_N * WMMA_N);   // 4
static constexpr int WARP_NUM_Y = BM / (WARP_TILE_M * WMMA_M);   // 4

__global__ void wmma_hgemm_v3_coarsen_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float*        __restrict__ C,
    int M, int N, int K)
{
    __shared__ __half smem_A[BM][WMMA_K];   // [128][16]
    __shared__ __half smem_B[WMMA_K][BN];   // [16][128]

    // ---- warp 坐标 ----
    const int warp_x = threadIdx.x / 32;
    const int warp_y = threadIdx.y;

    // ---- 该 warp 负责的 C tile 左上角 ----
    // warp 覆盖 WARP_TILE_M*WMMA_M 行 × WARP_TILE_N*WMMA_N 列
    const int warp_row = blockIdx.y * BM + warp_y * WARP_TILE_M * WMMA_M;
    const int warp_col = blockIdx.x * BN + warp_x * WARP_TILE_N * WMMA_N;

        // ---- fragment 声明：WARP_TILE_M×WARP_TILE_N 个 fragment ----
    wmma::fragment<wmma::matrix_a,
                   WMMA_M, WMMA_N, WMMA_K,
                   half, wmma::row_major> a_frag[WARP_TILE_M];
    wmma::fragment<wmma::matrix_b,
                   WMMA_M, WMMA_N, WMMA_K,
                   half, wmma::row_major> b_frag[WARP_TILE_N];
    wmma::fragment<wmma::accumulator,
                   WMMA_M, WMMA_N, WMMA_K,
                   float>                c_frag[WARP_TILE_M][WARP_TILE_N];

    for (int mi = 0; mi < WARP_TILE_M; mi++)
        for (int ni = 0; ni < WARP_TILE_N; ni++)
            wmma::fill_fragment(c_frag[mi][ni], 0.0f);
    
    // ---- 线程线性 id ----
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;

    // ---- K 维 tile 循环 ----
    for (int bk = 0; bk < K; bk += WMMA_K) {
        // smem_A[128][16]，共 2048 halfs，512 线程各加载 4 halfs
        // 每行 WMMA_K=16 halfs，每线程加载 4 → 每行由 4 个线程负责
        {
            int row = tid / (WMMA_K / 4);         // 0~127
            int col = (tid % (WMMA_K / 4)) * 4;  // 0,4,8,12

            *reinterpret_cast<float2*>(&smem_A[row][col]) =
                *reinterpret_cast<const float2*>(
                    A + (blockIdx.y * BM + row) * K + bk + col);
        }

        // smem_B[16][128]，共 2048 halfs，512 线程各加载 4 halfs
        // 每行 BN=128 halfs，每线程加载 4 → 每行由 32 个线程负责
        {
            int row = tid / (BN / 4);         // 0~15
            int col = (tid % (BN / 4)) * 4;  // 0,4,8,...,124

            *reinterpret_cast<float2*>(&smem_B[row][col]) =
                *reinterpret_cast<const float2*>(
                    B + (bk + row) * N + blockIdx.x * BN + col);
        }

        __syncthreads();

        // ---- 加载 fragment & 执行 MMA ----
        // 每 warp 执行 WARP_TILE_M × WARP_TILE_N 次 mma_sync
        for (int mi = 0; mi < WARP_TILE_M; mi++)
            wmma::load_matrix_sync(a_frag[mi],
                &smem_A[warp_y * WMMA_M * WARP_TILE_M + mi * WMMA_M][0], BK);

        for (int ni = 0; ni < WARP_TILE_N; ni++)
            wmma::load_matrix_sync(b_frag[ni],
                &smem_B[0][warp_x * WMMA_N * WARP_TILE_N + ni * WMMA_N], BN);

        for (int mi = 0; mi < WARP_TILE_M; mi++)
            for (int ni = 0; ni < WARP_TILE_N; ni++)
                wmma::mma_sync(c_frag[mi][ni],
                               a_frag[mi], b_frag[ni],
                               c_frag[mi][ni]);
        __syncthreads();
    }

    // ---- 写回 ----
    for (int mi = 0; mi < WARP_TILE_M; mi++)
        for (int ni = 0; ni < WARP_TILE_N; ni++) {
            int c_row = warp_row + mi * WMMA_M;
            int c_col = warp_col + ni * WMMA_N;
            if (c_row < M && c_col < N)
                wmma::store_matrix_sync(
                    C + c_row * N + c_col,
                    c_frag[mi][ni], N, wmma::mem_row_major);
        }
}

void wmma_hgemm_v3_coarsen(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha, float beta) 
{
    dim3 block(WARP_NUM_X * 32, WARP_NUM_Y);  // (128, 4)
    dim3 grid(
        (N + BN - 1) / BN,
        (M + BM - 1) / BM
    );

    wmma_hgemm_v3_coarsen_kernel<<<grid, block>>>(A, B, C, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}
```

### 3.4 wmma_hgemm_v4_double_buf
#### 3.4.1 设计思路

参考 2.7.1。

#### 3.4.2 代码
```cuda
#include "gemm.h"
#include <mma.h>
using namespace nvcuda;

// 相比 v3：将下一轮 smem 加载与当前轮 MMA 重叠，减少同步等待
// SM75 无 cp.async，重叠依赖编译器调度，预期收益 < 5%

static constexpr int WMMA_M = 16;   // fragment M 尺寸，SM75 硬件固定
static constexpr int WMMA_N = 16;   // fragment N 尺寸，SM75 硬件固定
static constexpr int WMMA_K = 16;   // fragment K 尺寸，SM75 硬件固定
static constexpr int BM = 128;      // block tile 行数
static constexpr int BN = 128;      // block tile 列数
static constexpr int BK = WMMA_K;   // K 维 tile 步长，等于 fragment K 尺寸
static constexpr int WARP_TILE_M = 2;   // 每 warp y 方向持有的 fragment 数
static constexpr int WARP_TILE_N = 2;   // 每 warp x 方向持有的 fragment 数
static constexpr int WARP_NUM_X = BN / (WARP_TILE_N * WMMA_N);   // 4
static constexpr int WARP_NUM_Y = BM / (WARP_TILE_M * WMMA_M);   // 4

__global__ void wmma_hgemm_v4_double_buf_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float*        __restrict__ C,
    int M, int N, int K)
{
    // 双缓冲
    __shared__ __half smem_A[2][BM][BK]; // (2, 128, 16)
    __shared__ __half smem_B[2][BK][BN]; // (2, 16, 128)

    const int warp_x = threadIdx.x / 32;
    const int warp_y = threadIdx.y;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;

    const int warp_row = blockIdx.y * BM + warp_y * WARP_TILE_M * WMMA_M;
    const int warp_col = blockIdx.x * BN + warp_x * WARP_TILE_N * WMMA_N;

    // fragment
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag[WARP_TILE_M];
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[WARP_TILE_N];
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag[WARP_TILE_M][WARP_TILE_N];
    
    for (int m = 0; m < WARP_TILE_M; m++) {
        for (int n = 0; n < WARP_TILE_N; n++) {
            wmma::fill_fragment(c_frag[m][n], 0.f);
        }
    }

    auto load_smem = [&](int buf, int bk) {
        const int THREADS_PER_ROW_A = BK / 4;
        const int load_row_A = tid / THREADS_PER_ROW_A;
        const int load_col_A = (tid % THREADS_PER_ROW_A) * 4;
        *reinterpret_cast<float2 *>(&smem_A[buf][load_row_A][load_col_A]) =
            *reinterpret_cast<const float2 *>(
                A + (blockIdx.y * BM + load_row_A) * K + bk + load_col_A);

        const int THREADS_PER_ROW_B = BN / 4;
        const int load_row_B = tid / THREADS_PER_ROW_B;
        const int load_col_B = (tid % THREADS_PER_ROW_B) * 4;
        *reinterpret_cast<float2*>(&smem_B[buf][load_row_B][load_col_B]) =
            *reinterpret_cast<const float2*>(
                B + (bk + load_row_B) * N + blockIdx.x * BN + load_col_B);
    };

    auto do_mma = [&](int buf) {
        const int warp_smem_A_row = warp_y * WMMA_M * WARP_TILE_M;
        const int warp_smem_A_col = warp_x * WMMA_N * WARP_TILE_N;

        for (int m = 0; m < WARP_TILE_M; m++) {
            wmma::load_matrix_sync(
                a_frag[m], &smem_A[buf][warp_smem_A_row + m * WMMA_M][0],
                BK);
        }
        for (int n = 0; n < WARP_TILE_N; n++) {
            wmma::load_matrix_sync(
                b_frag[n], &smem_B[buf][0][warp_smem_A_col + n * WMMA_N],
                BN);
        }
        for (int m = 0; m < WARP_TILE_M; m++) {
            for (int n = 0; n < WARP_TILE_N; n++) {
                wmma::mma_sync(c_frag[m][n], a_frag[m], b_frag[n], c_frag[m][n]);
            }
        }
    };

    // 预加载第 0 块
    int cur = 0;
    load_smem(cur, 0);
    __syncthreads();

    for (int bk = 0; bk < K - BK; bk += BK) {
        int next = 1 - cur;
        // 加载下一块
        load_smem(next, bk + BK);

        // 计算当前块
        do_mma(cur);
        __syncthreads(); // 确保 next 加载完毕，cur mma 计算完成

        cur = next;
    }

    // 计算最后一块
    do_mma(cur);

    // 写回
    for (int m = 0; m < WARP_TILE_M; m++) {
        for (int n = 0; n < WARP_TILE_N; n++) {
            int c_row = warp_row + m * WMMA_M;
            int c_col = warp_col + n * WMMA_N;
            if (c_row < M && c_col < N) {
                wmma::store_matrix_sync(C + c_row * N + c_col, c_frag[m][n], N,
                                        wmma::mem_row_major);
            }
        }
    }
}

void wmma_hgemm_v4_double_buf(
    const __half *A, const __half *B, float *C,
    int M, int N, int K, 
    float alpha, float beta) 
{
    dim3 block(WARP_NUM_X * 32, WARP_NUM_Y);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

    wmma_hgemm_v4_double_buf_kernel<<<grid, block>>>(A, B, C, M, N, K);
    CUDA_CHECK_LAST();
}
```

## 四、MMA PTX SGEMM（本地不支持tensor core）

[Tensor Core：HGEMM 半精度矩阵乘](Tensor%20Core：HGEMM%20半精度矩阵乘.md)

[代码库](https://github.com/MrDotZLC/my_llm_practice/tree/main/kernels/mma)

### 4.1 mma_hgemm_v1_naive
#### 4.1.1 参数设计

SM75 支持的 FP16 MMA 指令有两种：

|指令|M|N|K|A寄存器|B寄存器|C/D寄存器|
|---|---|---|---|---|---|---|
|`m16n8k8`|16|8|8|2×u32|1×u32|4×f32|
|`m8n8k4`|8|8|4|1×u32|1×u32|2×f32|

选 `m16n8k8`，计算密度更高。

注意：WMMA 用 `m16n16k16`，MMA PTX 的 `m16n8k8` 是更小的原子单元，需要组合使用才能覆盖相同输出区域。

#### 4.1.2 代码

```cuda
#include "gemm.h"
#include <cuda_fp16.h>

// MMA PTX v1：naive，无 shared memory，直接 Global Memory -> register
// 使用 mma.sync.aligned.m16n8k8
// 每 warp 每次 K tile 执行 2 次 MMA

static constexpr int MMA_TILE_M = 16;
static constexpr int MMA_TILE_N = 8;
static constexpr int MMA_TILE_K = 8;

static constexpr int BLOCK_TILE_M = 64;
static constexpr int BLOCK_TILE_N = 64;
static constexpr int BLOCK_TILE_K = MMA_TILE_K;

// 每 warp 输出区域：16 x 16（由两个 m16n8k8 拼接）
// WN = 2 * MMA_N = 16，对齐 WMMA m16n16k16 的输出宽度
// 每个 warp 寄存器存 8 个 FP32，a[2] 还能复用与左右两次 MMA
static constexpr int WARP_TILE_M = MMA_TILE_M;
static constexpr int WARP_TILE_N = MMA_TILE_N * 2;

static constexpr int WARPS_PER_BLOCK_X = BLOCK_TILE_N / WARP_TILE_N; // 4
static constexpr int WARPS_PER_BLOCK_Y = BLOCK_TILE_M / WARP_TILE_M; // 4

// ---- PTX mma 内联汇编封装 ----
// 执行 D = A * B + C，m16n8k8
// a[2]：A fragment，b[1]：B fragment，c[4]/d[4]：C/D fragment
__device__ __forceinline__ void mma_m16k8n8(
    float* d,           // 输出 d[4]
    uint32_t* a,        // 输入 a[2]
    uint32_t* b,        // 输入 b[1]
    float* c)           // 输入 c[4]
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3},"
        "{%4, %5},"
        "{%6},"
        "{%7, %8, %9, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]),
          "r"(b[0]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__global__ void mma_hgemm_v1_naive_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float*        __restrict__ C,
    int M, int N, int K) 
{
    const int lane_id = threadIdx.x % 32;
    const int warp_x  = threadIdx.x / 32;
    const int warp_y  = threadIdx.y;

    // 当前 warp 输出 tile 左上角
    const int tile_row = blockIdx.y * BLOCK_TILE_M + warp_y * WARP_TILE_M;
    const int tile_col = blockIdx.x * BLOCK_TILE_N + warp_x * WARP_TILE_N;

    if (tile_row >= M || tile_col >= N) {
        return;
    }

    // ---- 线程在 warp 内的分组 ----
    // 矩阵中 1 行 4 线程 8 个 FP16
    // group 行，tid_in_group 列
    const int lane_group   = lane_id / 4;
    const int tid_in_group = lane_id % 4;

    // ---- 寄存器声明 ----
    uint32_t reg_a[2];
    uint32_t reg_b[2];
    float   acc[2][4];

    // 初始化 accumulator
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            acc[i][j] = 0.0f;
        }
    }
    
    // ---- K 维循环，步长 MMA_K=8 ----
    for (int bk = 0; bk < K; bk += BLOCK_TILE_K) {
        // ---- 加载 A fragment ----
        // 每线程加载 A 的两行各 2 个 FP16
        // row0 = warp_row + group，row1 = warp_row + group + 8
        // col  = tid_in_group * 2（连续2个FP16打包为u32）
        {
            const int row0 = tile_row + lane_group;
            const int row1 = tile_row + lane_group + 8;
            const int col  = bk + tid_in_group * 2;

            reg_a[0] = *reinterpret_cast<const uint32_t *>(A + row0 * K + col);
            reg_a[1] = *reinterpret_cast<const uint32_t *>(A + row1 * K + col);
        }

        // ---- 加载 B fragment（左半：col warp_col，右半：col warp_col+8）----
        // B row_major 存储，但 mma 指令要求 col_major 视角
        // 等价于：从 B^T 的列加载
        // b_row = tid_in_group * 2（K 维方向）
        // b_col = warp_col + group（N 维方向）
        {
            const int row0  = bk + tid_in_group * 2;
            const int row1  = bk + tid_in_group * 2 + 1;
            const int col0 = tile_col + lane_group;              // 左半 tile 起始列
            const int col1 = tile_col + MMA_TILE_N + lane_group;          // 右半 tile 起始列

            __half2 b0 = make_half2(B[row0 * N + col0], B[row1 * N + col0]);
            __half2 b1 = make_half2(B[row0 * N + col1], B[row1 * N + col1]);

            reg_b[0] = *reinterpret_cast<const uint32_t*>(&b0);
            reg_b[1] = *reinterpret_cast<const uint32_t*>(&b1);
        }

        // ---- 执行 2 次 MMA ----
        mma_m16k8n8(acc[0], reg_a, &reg_b[0], acc[0]);
        mma_m16k8n8(acc[1], reg_a, &reg_b[1], acc[1]);
    }

    // ---- 写回 C ----
    // 每线程持有 c[0][0~3] 和 c[1][0~3]，共 8 个 FP32
    // 对应 C 的坐标由 group、tid_in_group 决定
    {
        const int row0 = tile_row + lane_group;
        const int row1 = tile_row + lane_group + 8;
        const int col0 = tile_col + tid_in_group * 2;
        const int col1 = tile_col + MMA_TILE_N + tid_in_group * 2;

        // 左半 tile
        if (row0 < M && col0 + 1 < N) {
            C[row0 * N + col0]     = acc[0][0];
            C[row0 * N + col0 + 1] = acc[0][1];
        }
        if (row1 < M && col0 + 1 < N) {
            C[row1 * N + col0]     = acc[0][2];
            C[row1 * N + col0 + 1] = acc[0][3];
        }

        // 右半 tile
        if (row0 < M && col1 + 1 < N) {
            C[row0 * N + col1]     = acc[1][0];
            C[row0 * N + col1 + 1] = acc[1][1];
        }
        if (row1 < M && col1 + 1 < N) {
            C[row1 * N + col1]     = acc[1][2];
            C[row1 * N + col1 + 1] = acc[1][3];
        }
    }
}

void mma_hgemm_v1_naive(
    const __half* A,
    const __half* B,
    float*        C,
    int M, int N, int K,
    float alpha, float beta)
{
    dim3 block(WARPS_PER_BLOCK_X * 32, WARPS_PER_BLOCK_Y);  // (128, 4)
    dim3 grid(
        (N + BLOCK_TILE_N - 1) / BLOCK_TILE_N, 
        (M + BLOCK_TILE_M - 1) / BLOCK_TILE_M
    );

    mma_hgemm_v1_naive_kernel<<<grid, block>>>(A, B, C, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}
```

### 4.2 mma_hgemm_v2_ldmatrix
#### 4.2.1 设计思路

**smem 协作加载：** Global Memory → smem，所有 warp 共享。

**ldmatrix 替代手动加载：** smem → register，硬件自动处理地址散集。

**B 的 col_major 问题在 ldmatrix 中如何处理：**

`ldmatrix.sync.aligned.m8n8.x1` 加载一个 $8 \times 8$ 的 FP16 tile，硬件**自动**按 col_major 视角重排寄存器，前提是 smem_B 以 row_major 存储且对齐。因此 v2 中不需要手动打包 `__half2`，ldmatrix 内部完成了这个转换。

每线程提供的 smem_B 地址规则：

$$

\text{smem\_row} = \text{lane\_id} \bmod MMA\_K \quad (0 \sim 7)

$$

lane 0~7 指向第 0~7 行，lane 8~15 重复指向 0~7 行（ldmatrix 内部处理重复）。

#### 4.2.2 代码
```cuda
#include "gemm.h"
#include <cuda_fp16.h>

// MMA PTX v2：smem tiling + ldmatrix
// 相比 v1：
//   1. 引入 smem，消除 Global Memory 重复读取
//   2. ldmatrix 替代手动地址计算，硬件处理 col_major 重排
//   3. 每 warp 持有 TILES_PER_WARP_Y × TILES_PER_WARP_X 个输出 tile（warp coarsening）

static constexpr int MMA_TILE_M = 16;
static constexpr int MMA_TILE_N = 8;
static constexpr int MMA_TILE_K = 8;

static constexpr int BLOCK_TILE_M = 128;
static constexpr int BLOCK_TILE_N = 128;
static constexpr int BLOCK_TILE_K = MMA_TILE_K;

// 每 warp 输出区域：16 x 16（由两个 m16n8k8 拼接）
// WN = 2 * MMA_N = 16，对齐 WMMA m16n16k16 的输出宽度
// 每个 warp 寄存器存 8 个 FP32，a[2] 还能复用与左右两次 MMA
static constexpr int WARP_TILE_M = MMA_TILE_M;
static constexpr int WARP_TILE_N = MMA_TILE_N * 2;

static constexpr int TILES_PER_WARP_X = 2;   // 每 warp x 方向 tile 数
static constexpr int TILES_PER_WARP_Y = 2;   // 每 warp y 方向 tile 数

static constexpr int WARPS_PER_BLOCK_X =
    BLOCK_TILE_N / (WARP_TILE_N * TILES_PER_WARP_X);  // 4
static constexpr int WARPS_PER_BLOCK_Y =
    BLOCK_TILE_M / (WARP_TILE_M * TILES_PER_WARP_Y);  // 4

// ================================================================
// PTX 工具函数
// ================================================================

__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
    uint32_t addr;
    asm volatile(
        "{.reg .u64 u64addr;\n"
        " cvta.to.shared.u64 u64addr, %1;\n"
        " cvt.u32.u64 %0, u64addr;}\n"
        : "=r"(addr) : "l"(smem_ptr)
    );
    return addr;
}

__device__ __forceinline__ void mma_m16n8k8(
    float* d, uint32_t* a, uint32_t* b, float* c)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3},"
        "{%4, %5},"
        "{%6},"
        "{%7, %8, %9, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]),
          "r"(b[0]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

// ldmatrix.x2：加载 2 个 8×8 FP16 tile → 2 个 u32 寄存器
// 用于 A fragment（m16n8k8 需要 a[2]）
__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr)
    );
}

// ldmatrix.x1：加载 1 个 8×8 FP16 tile → 1 个 u32 寄存器
// 用于 B fragment（m16n8k8 需要 b[1]）
__device__ __forceinline__ void ldmatrix_x1(uint32_t& r0, uint32_t addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.trans.m8n8.x1.shared.b16 {%0}, [%1];\n"
        : "=r"(r0) : "r"(addr)
    );
}

// Kernel
__global__ void mma_hgemm_v2_ldmatrix_kernel(
    const __half* __restrict__ A,  // [M, K] row_major
    const __half* __restrict__ B,  // [K, N] row_major
    float*        __restrict__ C,  // [M, N] row_major
    int M, int N, int K)
{
    __shared__ __half smem_A[BLOCK_TILE_M][BLOCK_TILE_K];  // [128][8]
    __shared__ __half smem_B[BLOCK_TILE_K][BLOCK_TILE_N];  // [8][128]

    const int lane_id      = threadIdx.x % 32;
    const int warp_x       = threadIdx.x / 32;
    const int warp_y       = threadIdx.y;
    const int tid          = threadIdx.y * blockDim.x + threadIdx.x;

    const int lane_group   = lane_id / 4;
    const int tid_in_group = lane_id % 4;

    // 该 warp 负责的输出 tile 左上角（全局坐标）
    const int tile_row =
        blockIdx.y * BLOCK_TILE_M + warp_y * TILES_PER_WARP_Y * WARP_TILE_M;
    const int tile_col =
        blockIdx.x * BLOCK_TILE_N + warp_x * TILES_PER_WARP_X * WARP_TILE_N;

    if (tile_row >= M || tile_col >= N) return;

    // ---- 寄存器声明 ----
    uint32_t reg_a[TILES_PER_WARP_Y][2];          // A fragment
    uint32_t reg_b[TILES_PER_WARP_X][2];          // B fragment（左/右各 1）
    float    acc[TILES_PER_WARP_Y][TILES_PER_WARP_X][2][4];    // accumulator

    #pragma unroll
    for (int m = 0; m < TILES_PER_WARP_Y; m++)
        #pragma unroll
        for (int n = 0; n < TILES_PER_WARP_X; n++)
            #pragma unroll
            for (int lr = 0; lr < 2; lr++)
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    acc[m][n][lr][i] = 0.f;

    // ---- 协作加载参数 ----
    // smem_A [BM][BK] = [128][8]：共 1024 half，512 线程各 2 half（u32）
    // smem_B [BK][BN] = [8][128]：共 1024 half，512 线程各 2 half（u32）
    const int THREADS_PER_ROW_A = BLOCK_TILE_K / 2;   // 4
    const int THREADS_PER_ROW_B = BLOCK_TILE_N / 2;   // 64

    // ---- K 维循环 ----
    for (int bk = 0; bk < K; bk += BLOCK_TILE_K) {
        // ---- 协作加载 smem_A ----
        {
            const int load_row_A = tid / THREADS_PER_ROW_A;
            const int load_col_A = (tid % THREADS_PER_ROW_A) * 2;
            *reinterpret_cast<uint32_t *>(&smem_A[load_row_A][load_col_A]) =
                *reinterpret_cast<const uint32_t *>(
                    A + (blockIdx.y * BLOCK_TILE_M + load_row_A) * K + bk +
                    load_col_A);
        }

        // ---- 协作加载 smem_B ----
        {
            const int load_row_B = tid / THREADS_PER_ROW_B;
            const int load_col_B = (tid % THREADS_PER_ROW_B) * 2;
            *reinterpret_cast<uint32_t *>(&smem_B[load_row_B][load_col_B]) =
                *reinterpret_cast<const uint32_t *>(B + (bk + load_row_B) * N +
                                                    blockIdx.x * BLOCK_TILE_N +
                                                    load_col_B);
        }

        __syncthreads();

        // ---- ldmatrix 加载 A fragment ----
        // ldmatrix.x2 覆盖 16 行（2 个 8×8 tile）
        // lane 0~15 各指向一行，lane 16~31 指向对应行+8
        // 每个 TILES_PER_WARP_Y 需要 1 次 ldmatrix.x2
        #pragma  unroll
        for (int m = 0; m < TILES_PER_WARP_Y; m++) {
            const int smem_row = warp_y * TILES_PER_WARP_Y * WARP_TILE_M +
                                 m * WARP_TILE_M + lane_id % 16;
            ldmatrix_x2(reg_a[m][0], reg_a[m][1],
                        smem_u32addr(&smem_A[smem_row][0]));
        }

        // ---- ldmatrix 加载 B fragment ----
        // ldmatrix.x1 覆盖 8 行，lane 0~7 各指向一行，lane 8~31 重复
        // 每个 TILES_PER_WARP_X tile 需要 2 次 ldmatrix.x1（左/右各一次）
        #pragma  unroll
        for (int n = 0; n < TILES_PER_WARP_X; n++) {
            const int smem_row  = lane_id % MMA_TILE_K;   // 0~7
            const int col_left  = warp_x * TILES_PER_WARP_X * WARP_TILE_N + n * WARP_TILE_N;
            const int col_right = col_left + MMA_TILE_N;
            ldmatrix_x1(reg_b[n][0],
                        smem_u32addr(&smem_B[smem_row][col_left]));
            ldmatrix_x1(reg_b[n][1],
                        smem_u32addr(&smem_B[smem_row][col_right]));
        }

        // ---- MMA 计算 ----
        #pragma unroll
        for (int m = 0; m < TILES_PER_WARP_Y; m++)
            #pragma unroll
            for (int n = 0; n < TILES_PER_WARP_X; n++) {
                mma_m16n8k8(acc[m][n][0], reg_a[m],
                            &reg_b[n][0], acc[m][n][0]);  // 左半
                mma_m16n8k8(acc[m][n][1], reg_a[m],
                            &reg_b[n][1], acc[m][n][1]);  // 右半
            }

        __syncthreads();
    }

    // ---- 写回 C ----
    #pragma unroll
    for (int m = 0; m < TILES_PER_WARP_Y; m++) {
        #pragma unroll
        for (int n = 0; n < TILES_PER_WARP_X; n++) { 
            const int base_row = tile_row + m * WARP_TILE_M;
            const int base_col = tile_col + n * WARP_TILE_N;

            const int row0 = base_row + lane_group;
            const int row1 = base_row + lane_group + 8;
            const int col0 = base_col + tid_in_group * 2;
            const int col1 = base_col + tid_in_group * 2 + MMA_TILE_N;

            if (row0 < M && col0 + 1 < N) {
                C[row0 * N + col0]     = acc[m][n][0][0];
                C[row0 * N + col0 + 1] = acc[m][n][0][1];
            }
            if (row1 < M && col0 + 1 < N) {
                C[row1 * N + col0]     = acc[m][n][0][2];
                C[row1 * N + col0 + 1] = acc[m][n][0][3];
            }
            if (row0 < M && col1 + 1 < N) {
                C[row0 * N + col1]     = acc[m][n][1][0];
                C[row0 * N + col1 + 1] = acc[m][n][1][1];
            }
            if (row1 < M && col1 + 1 < N) {
                C[row1 * N + col1]     = acc[m][n][1][2];
                C[row1 * N + col1 + 1] = acc[m][n][1][3];
            }
        }
    }
}

void mma_hgemm_v2_ldmatrix(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha, float beta)
{
    dim3 block(WARPS_PER_BLOCK_X * 32, WARPS_PER_BLOCK_Y);  // (128, 4)
    dim3 grid(
        (N + BLOCK_TILE_N - 1) / BLOCK_TILE_N,
        (M + BLOCK_TILE_M - 1) / BLOCK_TILE_M
    );

    mma_hgemm_v2_ldmatrix_kernel<<<grid, block>>>(A, B, C, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}
```

#### 4.2.3 数据分析

|版本|1024 TFLOPS|相对 cuBLAS|
|---|---|---|
|cuBLAS_fp16|0.43|1.00×|
|v1_naive|0.77|1.82×|
|v2_ldmatrix|0.68|1.60×|

v2 慢于 v1 的原因已确认为 Tensor Core 未激活导致 smem 开销无法被计算收益覆盖，Tensor Core 激活后结论会反转。

### 4.3 mma_hgemm_v3_large_tile
#### 4.3.1 参数设计

|项目|BK=8|BK=16|
|---|---|---|
|smem|4 KB|8 KB|
|加载粒度|`uint32_t`（2 half）|`float2`（4 half）|
|`__syncthreads()` 次数/K迭代|2|2（但 K 迭代数减半）|
|总 `__syncthreads()` 调用|2K/82K/8 2K/8|2K/162K/16 2K/16，减半|
|内层 ki 循环|无|`ki=0,1` 展开|

#### 4.3.2 代码
```cuda
#include "gemm.h"
#include <cuda_fp16.h>

// MMA PTX v2：smem tiling + ldmatrix
// 相比 v1：
//   1. 引入 smem，消除 Global Memory 重复读取
//   2. ldmatrix 替代手动地址计算，硬件处理 col_major 重排
//   3. 每 warp 持有 TILES_PER_WARP_Y × TILES_PER_WARP_X 个输出 tile（warp coarsening）

static constexpr int MMA_TILE_M = 16;
static constexpr int MMA_TILE_N = 8;
static constexpr int MMA_TILE_K = 8;

static constexpr int BLOCK_TILE_M = 128;
static constexpr int BLOCK_TILE_N = 128;
static constexpr int BLOCK_TILE_K = MMA_TILE_K * 2;

// 每 warp 输出区域：16 x 16（由两个 m16n8k8 拼接）
// WN = 2 * MMA_N = 16，对齐 WMMA m16n16k16 的输出宽度
// 每个 warp 寄存器存 8 个 FP32，a[2] 还能复用与左右两次 MMA
static constexpr int WARP_TILE_M = MMA_TILE_M;
static constexpr int WARP_TILE_N = MMA_TILE_N * 2;

static constexpr int TILES_PER_WARP_X = 2;   // 每 warp x 方向 tile 数
static constexpr int TILES_PER_WARP_Y = 2;   // 每 warp y 方向 tile 数

static constexpr int WARPS_PER_BLOCK_X =
    BLOCK_TILE_N / (WARP_TILE_N * TILES_PER_WARP_X);  // 4
static constexpr int WARPS_PER_BLOCK_Y =
    BLOCK_TILE_M / (WARP_TILE_M * TILES_PER_WARP_Y);  // 4

// ================================================================
// PTX 工具函数
// ================================================================

__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
    uint32_t addr;
    asm volatile(
        "{.reg .u64 u64addr;\n"
        " cvta.to.shared.u64 u64addr, %1;\n"
        " cvt.u32.u64 %0, u64addr;}\n"
        : "=r"(addr) : "l"(smem_ptr)
    );
    return addr;
}

__device__ __forceinline__ void mma_m16n8k8(
    float* d, uint32_t* a, uint32_t* b, float* c)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3},"
        "{%4, %5},"
        "{%6},"
        "{%7, %8, %9, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]),
          "r"(b[0]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

// ldmatrix.x2：加载 2 个 8×8 FP16 tile → 2 个 u32 寄存器
// 用于 A fragment（m16n8k8 需要 a[2]）
__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr)
    );
}

// ldmatrix.x1：加载 1 个 8×8 FP16 tile → 1 个 u32 寄存器
// 用于 B fragment（m16n8k8 需要 b[1]）
__device__ __forceinline__ void ldmatrix_x1(uint32_t& r0, uint32_t addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.trans.m8n8.x1.shared.b16 {%0}, [%1];\n"
        : "=r"(r0) : "r"(addr)
    );
}

// Kernel
__global__ void mma_hgemm_v3_large_tile_kernel(
    const __half* __restrict__ A,  // [M, K] row_major
    const __half* __restrict__ B,  // [K, N] row_major
    float*        __restrict__ C,  // [M, N] row_major
    int M, int N, int K)
{
    __shared__ __half smem_A[BLOCK_TILE_M][BLOCK_TILE_K];  // [128][8]
    __shared__ __half smem_B[BLOCK_TILE_K][BLOCK_TILE_N];  // [8][128]

    const int lane_id      = threadIdx.x % 32;
    const int warp_x       = threadIdx.x / 32;
    const int warp_y       = threadIdx.y;
    const int tid          = threadIdx.y * blockDim.x + threadIdx.x;

    const int lane_group   = lane_id / 4;
    const int tid_in_group = lane_id % 4;

    // 该 warp 负责的输出 tile 左上角（全局坐标）
    const int tile_row =
        blockIdx.y * BLOCK_TILE_M + warp_y * TILES_PER_WARP_Y * WARP_TILE_M;
    const int tile_col =
        blockIdx.x * BLOCK_TILE_N + warp_x * TILES_PER_WARP_X * WARP_TILE_N;

    if (tile_row >= M || tile_col >= N) return;

    // ---- 寄存器声明 ----
    uint32_t reg_a[TILES_PER_WARP_Y][2];          // A fragment
    uint32_t reg_b[TILES_PER_WARP_X][2];          // B fragment（左/右各 1）
    float    acc[TILES_PER_WARP_Y][TILES_PER_WARP_X][2][4];    // accumulator

    #pragma unroll
    for (int m = 0; m < TILES_PER_WARP_Y; m++)
        #pragma unroll
        for (int n = 0; n < TILES_PER_WARP_X; n++)
            #pragma unroll
            for (int lr = 0; lr < 2; lr++)
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    acc[m][n][lr][i] = 0.f;

    // ---- 协作加载参数 ----
    // smem_A [BM][BK] = [128][8]：共 1024 half，512 线程各 2 half（u32）
    // smem_B [BK][BN] = [8][128]：共 1024 half，512 线程各 2 half（u32）
    const int THREADS_PER_ROW_A = BLOCK_TILE_K / 4;   // 4
    const int THREADS_PER_ROW_B = BLOCK_TILE_N / 4;   // 64

    // ---- K 维循环 ----
    for (int bk = 0; bk < K; bk += BLOCK_TILE_K) {
        {
        // ---- 协作加载 smem_A ----
            const int load_row_A = tid / THREADS_PER_ROW_A;
            const int load_col_A = (tid % THREADS_PER_ROW_A) * 4;
            *reinterpret_cast<float2 *>(&smem_A[load_row_A][load_col_A]) =
                *reinterpret_cast<const float2 *>(
                    A + (blockIdx.y * BLOCK_TILE_M + load_row_A) * K + bk +
                    load_col_A);
        }

        // ---- 协作加载 smem_B ----
        {
            const int load_row_B = tid / THREADS_PER_ROW_B;
            const int load_col_B = (tid % THREADS_PER_ROW_B) * 4;
            *reinterpret_cast<float2 *>(&smem_B[load_row_B][load_col_B]) =
                *reinterpret_cast<const float2 *>(B + (bk + load_row_B) * N +
                                                    blockIdx.x * BLOCK_TILE_N +
                                                    load_col_B);
        }

        __syncthreads();

        #pragma unroll
        for (int ki = 0; ki < BLOCK_TILE_K / MMA_TILE_K; ki++) {  // ki = 0, 1
            // ---- ldmatrix 加载 A fragment ----
            // ldmatrix.x2 覆盖 16 行（2 个 8×8 tile）
            // lane 0~15 各指向一行，lane 16~31 指向对应行+8
            // 每个 TILES_PER_WARP_Y 需要 1 次 ldmatrix.x2
            #pragma  unroll
            for (int m = 0; m < TILES_PER_WARP_Y; m++) {
                const int smem_row = warp_y * TILES_PER_WARP_Y * WARP_TILE_M +
                                    m * WARP_TILE_M + lane_id % 16;
                ldmatrix_x2(reg_a[m][0], reg_a[m][1],
                            smem_u32addr(&smem_A[smem_row][ki * MMA_TILE_K]));
            }

            // ---- ldmatrix 加载 B fragment ----
            // ldmatrix.x1 覆盖 8 行，lane 0~7 各指向一行，lane 8~31 重复
            // 每个 TILES_PER_WARP_X tile 需要 2 次 ldmatrix.x1（左/右各一次）
            #pragma  unroll
            for (int n = 0; n < TILES_PER_WARP_X; n++) {
                const int smem_row  = ki * MMA_TILE_K + lane_id % MMA_TILE_K;   // 0~7
                const int col_left  = warp_x * TILES_PER_WARP_X * WARP_TILE_N + n * WARP_TILE_N;
                const int col_right = col_left + MMA_TILE_N;
                ldmatrix_x1(reg_b[n][0],
                            smem_u32addr(&smem_B[smem_row][col_left]));
                ldmatrix_x1(reg_b[n][1],
                            smem_u32addr(&smem_B[smem_row][col_right]));
            }

            // ---- MMA 计算 ----
            #pragma unroll
            for (int m = 0; m < TILES_PER_WARP_Y; m++) {
                #pragma unroll
                for (int n = 0; n < TILES_PER_WARP_X; n++) {
                    mma_m16n8k8(acc[m][n][0], reg_a[m],
                                &reg_b[n][0], acc[m][n][0]);  // 左半
                    mma_m16n8k8(acc[m][n][1], reg_a[m],
                                &reg_b[n][1], acc[m][n][1]);  // 右半
                }
            }
        }
        __syncthreads();
    }

    // ---- 写回 C ----
    #pragma unroll
    for (int m = 0; m < TILES_PER_WARP_Y; m++) {
        #pragma unroll
        for (int n = 0; n < TILES_PER_WARP_X; n++) { 
            const int base_row = tile_row + m * WARP_TILE_M;
            const int base_col = tile_col + n * WARP_TILE_N;

            const int row0 = base_row + lane_group;
            const int row1 = base_row + lane_group + 8;
            const int col0 = base_col + tid_in_group * 2;
            const int col1 = base_col + tid_in_group * 2 + MMA_TILE_N;

            if (row0 < M && col0 + 1 < N) {
                C[row0 * N + col0]     = acc[m][n][0][0];
                C[row0 * N + col0 + 1] = acc[m][n][0][1];
            }
            if (row1 < M && col0 + 1 < N) {
                C[row1 * N + col0]     = acc[m][n][0][2];
                C[row1 * N + col0 + 1] = acc[m][n][0][3];
            }
            if (row0 < M && col1 + 1 < N) {
                C[row0 * N + col1]     = acc[m][n][1][0];
                C[row0 * N + col1 + 1] = acc[m][n][1][1];
            }
            if (row1 < M && col1 + 1 < N) {
                C[row1 * N + col1]     = acc[m][n][1][2];
                C[row1 * N + col1 + 1] = acc[m][n][1][3];
            }
        }
    }
}

void mma_hgemm_v3_large_tile(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha, float beta)
{
    dim3 block(WARPS_PER_BLOCK_X * 32, WARPS_PER_BLOCK_Y);  // (128, 4)
    dim3 grid(
        (N + BLOCK_TILE_N - 1) / BLOCK_TILE_N,
        (M + BLOCK_TILE_M - 1) / BLOCK_TILE_M
    );

    mma_hgemm_v3_large_tile_kernel<<<grid, block>>>(A, B, C, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}
```

#### 4.3.3 数据分析

|规模|v2 BK=8|v3 BK=16|提升|
|---|---|---|---|
|256|0.1251|0.1255|+0.3%|
|512|0.4887|0.4905|+0.4%|
|1024|0.6781|0.7013|+3.4%|
|2048|0.4154|0.4302|+3.6%|

BK 翻倍带来的收益符合预期：`__syncthreads()` 减半，收益 3~4%，小矩阵因 launch overhead 主导，收益接近零。

### 4.4 mma_hgemm_v4_pipeline
#### 4.4.1 方案设计

在 v2 基础上的三处核心变化：

| 变化            | v2             | v3                            |
| ------------- | -------------- | ----------------------------- |
| smem 结构       | 单缓冲 `[BM][BK]` | 双缓冲 `[2][BM][BK]`             |
| 同步点           | 每次 K 迭代 2 次    | 主循环每次 1 次                     |
| Global Mem 加载 | 循环内同步加载        | prologue 预加载，主循环 LDG 与 MMA 交叠 |

#### 4.4.4.2 代码
```cuda
#include "gemm.h"
#include <cuda_fp16.h>

// MMA PTX v2：smem tiling + ldmatrix
// 相比 v1：
//   1. 引入 smem，消除 Global Memory 重复读取
//   2. ldmatrix 替代手动地址计算，硬件处理 col_major 重排
//   3. 每 warp 持有 TILES_PER_WARP_Y × TILES_PER_WARP_X 个输出 tile（warp coarsening）

static constexpr int MMA_TILE_M = 16;
static constexpr int MMA_TILE_N = 8;
static constexpr int MMA_TILE_K = 8;

static constexpr int BLOCK_TILE_M = 128;
static constexpr int BLOCK_TILE_N = 128;
static constexpr int BLOCK_TILE_K = MMA_TILE_K * 2;

// 每 warp 输出区域：16 x 16（由两个 m16n8k8 拼接）
// WN = 2 * MMA_N = 16，对齐 WMMA m16n16k16 的输出宽度
// 每个 warp 寄存器存 8 个 FP32，a[2] 还能复用与左右两次 MMA
static constexpr int WARP_TILE_M = MMA_TILE_M;
static constexpr int WARP_TILE_N = MMA_TILE_N * 2;

static constexpr int TILES_PER_WARP_X = 2;   // 每 warp x 方向 tile 数
static constexpr int TILES_PER_WARP_Y = 2;   // 每 warp y 方向 tile 数

static constexpr int WARPS_PER_BLOCK_X =
    BLOCK_TILE_N / (WARP_TILE_N * TILES_PER_WARP_X);  // 4
static constexpr int WARPS_PER_BLOCK_Y =
    BLOCK_TILE_M / (WARP_TILE_M * TILES_PER_WARP_Y);  // 4

// ================================================================
// PTX 工具函数
// ================================================================

__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
    uint32_t addr;
    asm volatile(
        "{.reg .u64 u64addr;\n"
        " cvta.to.shared.u64 u64addr, %1;\n"
        " cvt.u32.u64 %0, u64addr;}\n"
        : "=r"(addr) : "l"(smem_ptr)
    );
    return addr;
}

__device__ __forceinline__ void mma_m16n8k8(
    float* d, uint32_t* a, uint32_t* b, float* c)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3},"
        "{%4, %5},"
        "{%6},"
        "{%7, %8, %9, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]),
          "r"(b[0]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

// ldmatrix.x2：加载 2 个 8×8 FP16 tile → 2 个 u32 寄存器
// 用于 A fragment（m16n8k8 需要 a[2]）
__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr)
    );
}

// ldmatrix.x1：加载 1 个 8×8 FP16 tile → 1 个 u32 寄存器
// 用于 B fragment（m16n8k8 需要 b[1]）
__device__ __forceinline__ void ldmatrix_x1(uint32_t& r0, uint32_t addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.trans.m8n8.x1.shared.b16 {%0}, [%1];\n"
        : "=r"(r0) : "r"(addr)
    );
}

// Kernel
__global__ void mma_hgemm_v3_large_tile_kernel(
    const __half* __restrict__ A,  // [M, K] row_major
    const __half* __restrict__ B,  // [K, N] row_major
    float*        __restrict__ C,  // [M, N] row_major
    int M, int N, int K)
{
    __shared__ __half smem_A[BLOCK_TILE_M][BLOCK_TILE_K];  // [128][8]
    __shared__ __half smem_B[BLOCK_TILE_K][BLOCK_TILE_N];  // [8][128]

    const int lane_id      = threadIdx.x % 32;
    const int warp_x       = threadIdx.x / 32;
    const int warp_y       = threadIdx.y;
    const int tid          = threadIdx.y * blockDim.x + threadIdx.x;

    const int lane_group   = lane_id / 4;
    const int tid_in_group = lane_id % 4;

    // 该 warp 负责的输出 tile 左上角（全局坐标）
    const int tile_row =
        blockIdx.y * BLOCK_TILE_M + warp_y * TILES_PER_WARP_Y * WARP_TILE_M;
    const int tile_col =
        blockIdx.x * BLOCK_TILE_N + warp_x * TILES_PER_WARP_X * WARP_TILE_N;

    if (tile_row >= M || tile_col >= N) return;

    // ---- 寄存器声明 ----
    uint32_t reg_a[TILES_PER_WARP_Y][2];          // A fragment
    uint32_t reg_b[TILES_PER_WARP_X][2];          // B fragment（左/右各 1）
    float    acc[TILES_PER_WARP_Y][TILES_PER_WARP_X][2][4];    // accumulator

    #pragma unroll
    for (int m = 0; m < TILES_PER_WARP_Y; m++)
        #pragma unroll
        for (int n = 0; n < TILES_PER_WARP_X; n++)
            #pragma unroll
            for (int lr = 0; lr < 2; lr++)
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    acc[m][n][lr][i] = 0.f;

    // ---- 协作加载参数 ----
    // smem_A [BM][BK] = [128][8]：共 1024 half，512 线程各 2 half（u32）
    // smem_B [BK][BN] = [8][128]：共 1024 half，512 线程各 2 half（u32）
    const int THREADS_PER_ROW_A = BLOCK_TILE_K / 4;   // 4
    const int THREADS_PER_ROW_B = BLOCK_TILE_N / 4;   // 64

    // ---- K 维循环 ----
    for (int bk = 0; bk < K; bk += BLOCK_TILE_K) {
        {
        // ---- 协作加载 smem_A ----
            const int load_row_A = tid / THREADS_PER_ROW_A;
            const int load_col_A = (tid % THREADS_PER_ROW_A) * 4;
            *reinterpret_cast<float2 *>(&smem_A[load_row_A][load_col_A]) =
                *reinterpret_cast<const float2 *>(
                    A + (blockIdx.y * BLOCK_TILE_M + load_row_A) * K + bk +
                    load_col_A);
        }

        // ---- 协作加载 smem_B ----
        {
            const int load_row_B = tid / THREADS_PER_ROW_B;
            const int load_col_B = (tid % THREADS_PER_ROW_B) * 4;
            *reinterpret_cast<float2 *>(&smem_B[load_row_B][load_col_B]) =
                *reinterpret_cast<const float2 *>(B + (bk + load_row_B) * N +
                                                    blockIdx.x * BLOCK_TILE_N +
                                                    load_col_B);
        }

        __syncthreads();

        #pragma unroll
        for (int ki = 0; ki < BLOCK_TILE_K / MMA_TILE_K; ki++) {  // ki = 0, 1
            // ---- ldmatrix 加载 A fragment ----
            // ldmatrix.x2 覆盖 16 行（2 个 8×8 tile）
            // lane 0~15 各指向一行，lane 16~31 指向对应行+8
            // 每个 TILES_PER_WARP_Y 需要 1 次 ldmatrix.x2
            #pragma  unroll
            for (int m = 0; m < TILES_PER_WARP_Y; m++) {
                const int smem_row = warp_y * TILES_PER_WARP_Y * WARP_TILE_M +
                                    m * WARP_TILE_M + lane_id % 16;
                ldmatrix_x2(reg_a[m][0], reg_a[m][1],
                            smem_u32addr(&smem_A[smem_row][ki * MMA_TILE_K]));
            }

            // ---- ldmatrix 加载 B fragment ----
            // ldmatrix.x1 覆盖 8 行，lane 0~7 各指向一行，lane 8~31 重复
            // 每个 TILES_PER_WARP_X tile 需要 2 次 ldmatrix.x1（左/右各一次）
            #pragma  unroll
            for (int n = 0; n < TILES_PER_WARP_X; n++) {
                const int smem_row  = ki * MMA_TILE_K + lane_id % MMA_TILE_K;   // 0~7
                const int col_left  = warp_x * TILES_PER_WARP_X * WARP_TILE_N + n * WARP_TILE_N;
                const int col_right = col_left + MMA_TILE_N;
                ldmatrix_x1(reg_b[n][0],
                            smem_u32addr(&smem_B[smem_row][col_left]));
                ldmatrix_x1(reg_b[n][1],
                            smem_u32addr(&smem_B[smem_row][col_right]));
            }

            // ---- MMA 计算 ----
            #pragma unroll
            for (int m = 0; m < TILES_PER_WARP_Y; m++) {
                #pragma unroll
                for (int n = 0; n < TILES_PER_WARP_X; n++) {
                    mma_m16n8k8(acc[m][n][0], reg_a[m],
                                &reg_b[n][0], acc[m][n][0]);  // 左半
                    mma_m16n8k8(acc[m][n][1], reg_a[m],
                                &reg_b[n][1], acc[m][n][1]);  // 右半
                }
            }
        }
        __syncthreads();
    }

    // ---- 写回 C ----
    #pragma unroll
    for (int m = 0; m < TILES_PER_WARP_Y; m++) {
        #pragma unroll
        for (int n = 0; n < TILES_PER_WARP_X; n++) { 
            const int base_row = tile_row + m * WARP_TILE_M;
            const int base_col = tile_col + n * WARP_TILE_N;

            const int row0 = base_row + lane_group;
            const int row1 = base_row + lane_group + 8;
            const int col0 = base_col + tid_in_group * 2;
            const int col1 = base_col + tid_in_group * 2 + MMA_TILE_N;

            if (row0 < M && col0 + 1 < N) {
                C[row0 * N + col0]     = acc[m][n][0][0];
                C[row0 * N + col0 + 1] = acc[m][n][0][1];
            }
            if (row1 < M && col0 + 1 < N) {
                C[row1 * N + col0]     = acc[m][n][0][2];
                C[row1 * N + col0 + 1] = acc[m][n][0][3];
            }
            if (row0 < M && col1 + 1 < N) {
                C[row0 * N + col1]     = acc[m][n][1][0];
                C[row0 * N + col1 + 1] = acc[m][n][1][1];
            }
            if (row1 < M && col1 + 1 < N) {
                C[row1 * N + col1]     = acc[m][n][1][2];
                C[row1 * N + col1 + 1] = acc[m][n][1][3];
            }
        }
    }
}

void mma_hgemm_v3_large_tile(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha, float beta)
{
    dim3 block(WARPS_PER_BLOCK_X * 32, WARPS_PER_BLOCK_Y);  // (128, 4)
    dim3 grid(
        (N + BLOCK_TILE_N - 1) / BLOCK_TILE_N,
        (M + BLOCK_TILE_M - 1) / BLOCK_TILE_M
    );

    mma_hgemm_v3_large_tile_kernel<<<grid, block>>>(A, B, C, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}
```

#### 4.4.4.3 数据分析

v4 相比 v2（同为 BK=16 基础）：

|规模|v2|v4|提升|
|---|---|---|---|
|512|0.4933|0.5097|+3.3%|
|1024|0.6505|0.7064|+8.6%|
|2048|0.4296|0.4496|+4.7%|

收益来自 `__syncthreads()` 从每 K 迭代 2 次降为 1 次，在 Tensor Core 未激活（计算峰值低）的条件下，同步开销占比相对较高，因此 pipeline 收益比预期的 < 5% 略高。

无 smem 的零同步开销在当前环境下是结构性优势，Tensor Core 激活后此结论会完全反转——v4 的 smem 复用将消除 Global Memory 重复读取，收益远超同步开销。

## 五、CUTLASS SGEMM

[Cutlass 软件抽象分层与源码解析](Cutlass%20软件抽象分层与源码解析.md)

[代码库](https://github.com/MrDotZLC/my_llm_practice/tree/main/kernels/cutlass)

```
cutlass::gemm::device::Gemm          ← 设备层：对外接口，管理 grid/stream
        │
cutlass::gemm::kernel::Gemm          ← kernel 层：管理 block tile 循环
        │
cutlass::gemm::threadblock::Mma      ← threadblock 层：smem tiling + warp 分配
        │
cutlass::gemm::warp::MmaTensorOp     ← warp 层：ldmatrix + mma.sync
        │
cutlass::arch::Mma                   ← arch 层：PTX 指令封装
```

### 5.1 cutlass_hgemm_v1_basic
#### 5.1.1 参数选择（对齐手写 MMA v2）

```
ThreadblockShape = [128, 128, 32]   ← BM=128, BN=128, BK=32
WarpShape        = [32, 32, 32]     ← 每 warp 覆盖 32×32 输出
InstructionShape = [16, 8, 8]       ← m16n8k8，SM75
Stages           = 2                ← double buffering
```

BK 从 16 升为 32：CUTLASS 内部 pipeline 处理，BK 更大时 AI 更高：

$$AI = \frac{2 \times 128 \times 128 \times 32}{(128 \times 32 + 32 \times 128) \times 2} = 128\ \text{FLOP/B}$$

#### 5.1.2 代码

```cuda
#include "gemm.h"

#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/util/host_tensor.h>

// CUTLASS v1：device::Gemm 模板，FP16 输入 FP32 accumulate
// 对标手写 MMA v2/v3，验证 CUTLASS 分层抽象的正确性

using ElementA           = cutlass::half_t;
using ElementB           = cutlass::half_t;
using ElementC           = float;
using ElementAccumulator = float;

using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::RowMajor;
using LayoutC = cutlass::layout::RowMajor;

// Epilogue：D = alpha * (A*B) + beta * C
// LinearCombination 是最基础的 epilogue，对应 cuBLAS 的 alpha/beta
using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
    ElementC,       // 输出类型
    128 / cutlass::sizeof_bits<ElementC>::value,  // 向量化宽度（float→4）
    ElementAccumulator, // A*B 的类型
    ElementAccumulator  // C 的类型
>;

// OperatorClass：使用 Tensor Core
using OperatorClass = cutlass::arch::OpClassTensorOp;

// ArchTag：SM75
using ArchTag = cutlass::arch::Sm75;

// Tile 尺寸
using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 32>;
using WarpShape        = cutlass::gemm::GemmShape<32, 32, 32>;
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 8>;

// 完整 Gemm 类型
using CutlassGemm = cutlass::gemm::device::Gemm<
    ElementA, LayoutA,
    ElementB, LayoutB,
    ElementC, LayoutC,
    ElementAccumulator,
    OperatorClass,
    ArchTag,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    EpilogueOp,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    2    // Stages：2-stage pipeline
>;

// Host 入口
void cutlass_hgemm_v1_basic(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    float alpha, float beta)
{
    // CUTLASS 使用自己的指针包装类型
    const cutlass::half_t* cutlass_A =
        reinterpret_cast<const cutlass::half_t*>(A);
    const cutlass::half_t* cutlass_B =
        reinterpret_cast<const cutlass::half_t*>(B);

    CutlassGemm gemm_op;

    // alpha=1, beta=0：纯矩阵乘，不累加旧 C
    typename CutlassGemm::Arguments args(
        {M, N, K},              // problem size
        {cutlass_A, K},         // A + lda
        {cutlass_B, N},         // B + ldb
        {C, N},                 // C + ldc（输入，beta 用）
        {C, N},                 // D + ldd（输出）
        {1.0f, 0.0f}            // alpha, beta
    );

    // 检查参数合法性
    cutlass::Status status = gemm_op.can_implement(args);
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "[cutlass_v1] can_implement failed: %d\n",
                (int)status);
        return;
    }

    // 执行
    status = gemm_op(args);
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "[cutlass_v1] gemm failed: %d\n", (int)status);
    }
}
```

### 5.2 cutlass_hgemm_v2_epilogue
#### 5.2.1 方案设计

使用自定义 Epilogue ，当前 ThreadblockShape 和 WarpShape 不适配LinearCombinationRelu（会超过 SM75 的 cache line 限制），虽然这个版本没有使用，只用了 LinearCombination 用来与 v1 进行对比。

还是使用适配 fused bias + relu 的 ThreadblockShape 和 WarpShape 。

```
using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 32>;
using WarpShape        = cutlass::gemm::GemmShape<64, 64, 32>;
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 8>;
```

#### 5.2.2 代码

```cuda
#include "gemm.h"
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination_relu.h>

// CUTLASS v2：自定义 Epilogue，fused bias broadcast
// D[i][j] = alpha * (A*B)[i][j] + bias[j]
// bias 通过 ldc=0 实现行方向 broadcast

using ElementA           = cutlass::half_t;
using ElementB           = cutlass::half_t;
using ElementC           = float;
using ElementAccumulator = float;

using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::RowMajor;
using LayoutC = cutlass::layout::RowMajor;

// CUTLASS 内置的 bias
using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
    ElementC,
    128 / cutlass::sizeof_bits<ElementC>::value,
    ElementAccumulator,
    ElementAccumulator
>;

using OperatorClass = cutlass::arch::OpClassTensorOp;
using ArchTag       = cutlass::arch::Sm75;

using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 32>;
using WarpShape        = cutlass::gemm::GemmShape<64, 64, 32>;
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 8>;

using CutlassGemmV2 = cutlass::gemm::device::Gemm<
    ElementA, LayoutA,
    ElementB, LayoutB,
    ElementC, LayoutC,
    ElementAccumulator,
    OperatorClass,
    ArchTag,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    EpilogueOp,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    2
>;

void cutlass_hgemm_v2_epilogue(
    const __half* A, const __half* B, float* C,
    const float* bias,   // [N]，每列一个偏置
    int M, int N, int K,
    float alpha, float beta)
{
    const cutlass::half_t* cutlass_A = 
        reinterpret_cast<const cutlass::half_t*>(A);
    const cutlass::half_t* cutlass_B = 
        reinterpret_cast<const cutlass::half_t*>(B);

    CutlassGemmV2 gemm_op;

    // alpha=1, beta=1：D = 1*(A*B) + 1*bias
    typename EpilogueOp::Params epilogue_params(alpha, beta);

    // GemmUniversal 支持 bias 通过 C 矩阵 broadcast 实现：
    // 将 bias 作为 C，ldc=0 → 每行复用同一行（broadcast 到所有行）
    typename CutlassGemmV2::Arguments args(
        {M, N, K},
        {cutlass_A, K},
        {cutlass_B, N},
        {bias, 0},           // C = bias，ldc=0 触发 broadcast
        {C, N},              // D = 输出
        epilogue_params
    );

    cutlass::Status status = gemm_op.can_implement(args);
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "[cutlass_v2] can_implement failed: %d\n",
                (int)status);
        return;
    }

    status = gemm_op(args);
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "[cutlass_v2] gemm failed: %d\n", (int)status);
    }
}
```

#### 5.2.3 数据分析

| kernel                | TFLOPS | vs cuBLAS |
| --------------------- | ------ | --------- |
| cuBLAS_fp16           | 0.422  | 1.00×     |
| cutlass_v1_basic      | 0.711  | 1.68×     |
| cutlass_v2_epilogue   | 0.705  | 1.67×     |
| mma_hgemm_v4_pipeline | 0.706  | 1.66×     |

**v1 与 v2 性能几乎一致**，符合预期。

**CUTLASS v1 ≈ 手写 MMA v4**，0.711 vs 0.706 TFLOPS，误差在测量抖动范围内。说明手写 MMA v4 pipeline 的实现质量已接近 CUTLASS 模板库的水平。

**256 规模 CUTLASS 慢于 cuBLAS**，原因是 CUTLASS 的 ThreadblockShape=128×128 对小矩阵 wave quantization 损失严重：

$$ \text{blocks} = \frac{256}{128} \times \frac{256}{128} = 4\ \text{blocks} $$

4 blocks 在 24 SM 上只占用 4 个 SM，剩余 20 个 SM 空闲，利用率 16.7%。cuBLAS 会针对小矩阵自动选择更小的 tile，CUTLASS v1 固定 tile 尺寸无法适应。

{% endraw %}
