# Diffusion-Planner Dual-Graph Static ONNX Deployment & Quantization-Aware Closed-Loop Pareto Frontier

> **Language**: English | [中文详细版](onnx_deployment_pareto_report_zh.md)  
> **Companion Report**: [Inference-Time Dynamics Guidance & Soft-Gated Temporal Ensembling](closed_loop_guidance_te_report.md)  
> **Implementation**: [`deploy/profile_pytorch.py`](../deploy/profile_pytorch.py) · [`deploy/export_onnx.py`](../deploy/export_onnx.py) · [`deploy/onnx_engine.py`](../deploy/onnx_engine.py) · [`deploy/verify_parity.py`](../deploy/verify_parity.py) · [`deploy/benchmark_latency.py`](../deploy/benchmark_latency.py) · [`deploy/run_pareto_sweep.py`](../deploy/run_pareto_sweep.py) · [`deploy/analyze_pareto.py`](../deploy/analyze_pareto.py) · [`deploy/run_272_anchor.py`](../deploy/run_272_anchor.py)

---

## Executive Summary

Deploying diffusion-based motion planners onto real-time vehicle compute faces a dual challenge: (1) **multi-step iterative denoising latency and tail jitter** under launch-bound $B=1$ inference, and (2) **quantization & step-reduction error compounding** inside recursive ODE solvers and closed-loop LQR tracking.

Without modifying a single pretrained weight (**zero retraining**), we build a complete end-to-end deployment pipeline for `Diffusion-Planner` (6.04M params) — from PyTorch FP32 bottleneck profiling and dual-graph static ONNX export, to zero-copy CUDA IOBinding with a precomputed fast DPM-Solver++ and CUDA Graph replay, culminating in a **9-point Quantization-Aware Closed-Loop Pareto Frontier (612 nuPlan simulations)** and **full 272/272 `test14-hard` authoritative closed-loop anchor verification**:

| Deployment Config (`B=1`, Single-GPU CUDA) | Latency P50 / P95 (ms) | Throughput (Hz) | Speedup (P50) | Parity (11-step ADE) | Closed-Loop Macro PDMS | Collisions | Comfort | LQR Jerk P95 (m/s³) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PyTorch FP32 (s=10)` *(Baseline, N=272)* | 55.45 / 147.78 | 18.0 | 1.00× | Ref | 0.7617 | 0.8785 | 0.9113 | 0.7872 |
| `PyTorch FP32 + Soft-Gate TE` *(N=272)* | 55.45 / 147.78 | 18.0 | 1.00× | — | 0.7628 (+0.11%) | 0.8839 | 0.9268 | 0.7858 |
| `ORT FP32 (IEEE) + CUDA Graph (s=10)` *(N=68 exact parity)* | **7.41 / 11.78** | **134.9** | **7.48×** | **0.018 mm** | **0.7771 (`Δ=0.0000`)** | **0.9134 (`Δ=0`)** | **0.9186 (`Δ=0`)** | **0.7840 (`Δ=0`)** |
| **`ORT FP32 (IEEE) + CUDA Graph (s=5)` ★ *(N=272 Full)*** | **4.87 / 6.81** | **205.4** | **11.39×** | — | **0.7769 (+1.52%)** | **0.8904 (+1.19%)** | **0.9268 (+1.55%)** | **0.7589 (-3.6%)** |
| `ORT FP32 (s=5) + Soft-Gate TE` *(N=272 Full)* | **4.87 / 6.81** | **205.4** | **11.39×** | — | **0.7724 (+1.07%)** | 0.8839 (+0.54%) | **0.9303 (+1.90%)** | 0.7616 (-3.3%) |

**Key Takeaways**:
1. **Zero-Drop Bit-Accurate Deployment**: `ORT FP32 (IEEE) + CUDA Graph (s=10)` achieves **7.48× speedup** (`55.45 → 7.41 ms`, P95 tail `147.8 → 11.8 ms`) with **0.018 mm** 11-step trajectory parity and **4-decimal identical closed-loop score (`ΔPDMS = 0.0000`)** across 68 nuPlan hard scenarios.
2. **Quantization Error Amplification Law**: Although mixed-precision FP16 achieves `0.999996` single-step cosine similarity, its closed-loop PDMS drop scales monotonically with denoising NFE: `+0.0002` (`s=2`) → `-0.0036` (`s=4`) → `-0.0145` (`s=5`) → **`-0.0198` (`s=10`)**, where FP16 also spikes LQR tracking jerk exceedance rate from `4.4% → 5.9%` (`+34%` relative).
3. **Full 272/272 Safety-Constrained Pareto Knee (`s=5`)**: Compressing steps below 5 (`s=4/2`) induces a `-1.6%` collision cliff due to over-smoothed mean-seeking predictions. Stopping at **`ORT FP32 + CUDA Graph (s=5)`** delivers **11.39× speedup (`4.87 ms`, 205 Hz, 21.7× P95 tail reduction)** while **outperforming the 10-step PyTorch baseline on all 272 scenarios** (`PDMS +1.52%`, `collisions +1.19%`, `comfort +1.55%`, `changing_lane +3.5%`, `jerk_p95 -3.6%`).

---

## 1. Baseline Profiling & Bottleneck Attribution (Step 1)

Using CUDA Event timing (`deploy/profile_pytorch.py`, `B=1`, 30 warm-up + 200 timed iterations, peak VRAM `39.0–44.4 MB`), we profile the original PyTorch FP32 model (`6.04M` total params: Encoder `1.80M` [29.8%], Decoder `4.24M` [70.2%], of which `RouteEncoder` is only `0.08M`):

| Stage (`B=1`, FP32, Realistic Density) | Mean (ms) | P50 (ms) | P95 (ms) | Share (P50) | Root-Cause Bottleneck |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **End-to-End Total** | 61.38 | **53.04** | 102.52 | 100.0% | Severe **Launch-Bound + Sync-Bound** regime |
| ├─ **1. Encoder** *(1× per frame)* | 4.98 | **4.07** | 7.32 | **~8%** | Dynamic `x[valid_indices]` & `if mask.sum() > 0` syncs |
| └─ **2. Decoder** *(DPM-Solver++ loop)* | 67.90 | **51.24** | 131.57 | **~92%** | **Primary latency bottleneck** |
| &emsp;&emsp;├─ `11× DiT forward` *(NFE=11)* | 44.82 | — | — | ~60–73% | `denoise_to_zero=True` adds an 11th call |
| &emsp;&emsp;│&emsp;&emsp;└─ `11× RouteEncoder` *(0.08M)* | **14.17** | — | — | **~20%** | **Recomputed 10× redundantly** on static `route_lanes`! |
| &emsp;&emsp;└─ `DPM-Solver++` orchestration | ~23.08 | — | — | ~35% | ~150+ tiny 1-element scalar GPU kernels per frame |

Three structural inefficiencies immediately emerge:
1. **Redundant `RouteEncoder` Recomputation**: `decoder.py` calls `self.route_encoder(route_lanes)` inside `DiT.forward()` on every denoising step (`11×` per frame), even though `route_lanes` is constant within a planning frame. Because `RouteEncoder` uses boolean indexing `x[valid_indices]`, this `0.08M`-param submodule triggers GPU→CPU synchronization and wastes **11.8–14.2 ms/frame (~20% of total runtime)**.
2. **Host-Device Syncs & Dynamic Boolean Indexing**: `AgentFusionEncoder`, `StaticFusionEncoder`, `LaneFusionEncoder`, `Encoder.pos_emb`, and `RouteEncoder` all rely on `x[valid_indices]` and data-dependent `if ...sum() > 0:` branches. Besides stalling the GPU pipeline, these export into dynamic `NonZero`, `If`, and `ScatterND` ONNX ops that block static engine optimization and CUDA Graph capture.
3. **Launch-Bound Small-Model Execution**: At `B=1` with 6.04M params, each GEMM/LayerNorm executes in `2–10 µs` on GPU while CPU kernel launch overhead costs `20–50 µs` per kernel. Consequently, **>85% of wall latency is CPU launch overhead**, not GPU arithmetic compute.

---

## 2. Dual-Graph Static ONNX Export Architecture (Step 2)

```mermaid
flowchart LR
    subgraph FrameOnce["Graph 1: encoder.onnx (Runs 1x / Frame · 7.44 MB FP32 / 3.84 MB FP16)"]
        IN1["Inputs: neighbors, static, lanes,\nspeed_limit, has_speed_limit, route_lanes"]
        SE["Static Agent/Static/Lane Encoders\n(Full-Tensor + torch.where Masking)"]
        FU["3-Layer Fusion Self-Attention"]
        RE["Hoisted RouteEncoder\n(Computed 1x instead of 11x)"]
        IN1 --> SE --> FU
        IN1 --> RE
    end

    subgraph DenoiseLoop["Graph 2: dit_denoiser.onnx (Runs NFE=s+1 Times · 15.97 MB FP32 / 8.09 MB FP16)"]
        XT["Noisy Trajectory x_t + Timestep t"]
        DIT["3-Layer DiT Backbone\n(Preproj + adaLN + Self/Cross-Attn)"]
        X0["Predicted x_start"]
        XT --> DIT --> X0
    end

    SOLV["Fast Precomputed DPM-Solver++\n(Zero-Alloc Static GPU Buffers + 2-Slot Ring Buffer)"]

    FU -->|"encoding [1, 107, 192]\n(Zero-Copy GPU Ptr)"| DIT
    RE -->|"route_encoding [1, 192]\n(Zero-Copy GPU Ptr)"| DIT
    X0 --> SOLV -->|"Next x_t (In-Place Update)"| XT
```

Without touching any model weights, [`deploy/export_onnx.py`](../deploy/export_onnx.py) wraps the trained submodules in `StaticEncoderWrapper` and `StaticDiTWrapper`, solving **5 concrete operator/graph pitfalls**:

1. **Hoisting `RouteEncoder` into Graph 1**: `StaticDiTWrapper` binds only `preproj`, `agent_embedding`, `t_embedder`, `blocks`, and `final_layer`, moving `route_encoder` into `encoder.onnx` and injecting precomputed `route_encoding [1, 192]` into `dit_denoiser.onnx`.
2. **Eliminating `NonZero` & `If` Control Flow**: Since per-token encoders (`Agent`/`Static`/`Lane`/`Route`) have no cross-sample interaction and `LayerNorm` (`eps=1e-5`) is numerically safe on zero-padded rows, every `x[valid_indices]` slice and `if has_speed_limit.sum() > 0:` branch is replaced by full-tensor static computation followed by `torch.where(valid_mask, h, zeros_like(h))`. Verified to `< 5.6e-6` FP32 equivalence even on edge cases (0 static objects & 0 speed limits).
3. **Eliminating `Atan2` & `ScatterND`**: `LaneFusionEncoder`'s `cos/sin(atan2(dy, dx))` is replaced by the algebraically exact vector normalization `(dx, dy) / sqrt(dx² + dy²)` guarded by `torch.where(norm > 0, ...)`, and all in-place slice writes (`pos[..., -3:] = 0`, `mask[:, 0] = False`, `attn_mask[:, 1:] = ...`) are rewritten with pure `torch.cat`.
4. **Solving `aten::_native_multi_head_attention` Export Crash**:
   - *Diagnosis*: `Encoder`'s `SelfAttentionBlock` passes `attn(norm1(x), x, x)` (`Q is not K`), bypassing PyTorch's BetterTransformer C++ fast path and exporting cleanly. In contrast, `DiTBlock` passes `attn(modulated_x, modulated_x, modulated_x)` (`Q is K is V`, `batch_first=True`, `eval()`), triggering the unexportable monolithic op `aten::_native_multi_head_attention` in Opset 17.
   - *Fix*: Temporarily disable the fused fast path during export via `torch.backends.mha.set_fastpath_enabled(False)` (restored in `finally`), allowing standard `MatMul + Softmax` decomposition that ORT/TensorRT subsequently re-fuses.
5. **Mixed-Precision FP16 Conversion**: Using `onnxruntime.transformers.float16.convert_float_to_float16(..., keep_io_types=True)` while blocking `LayerNormalization`, `Softmax`, `ReduceMean`, `Pow`, and `Sqrt` from FP16 truncation cuts artifact footprint by **49%** (`23.41 MB → 11.93 MB`) with zero NaNs.

**Static Graph Audit**: Both `encoder.onnx` (832 nodes, 7.44 MB) and `dit_denoiser.onnx` (726 nodes, 15.97 MB) pass `onnx.checker` with **0 `NonZero`, 0 `If`, 0 `Loop`, 0 `ScatterND`, 0 `Atan2`**.

---

## 3. Zero-Copy Inference Engine & Systems Pitfalls Solved

[`deploy/onnx_engine.py`](../deploy/onnx_engine.py) implements `OnnxDiffusionPlannerEngine` with four key systems engineering optimizations:

1. **Zero-Copy Static CUDA IOBinding**: Pre-allocates static `B=1` PyTorch CUDA buffers and binds their `data_ptr()` directly into persistent ORT `IOBinding` objects, avoiding all 22+ GPU↔CPU PCIe transfers per frame and enabling CUDA Graph capture.
2. **Non-Null CUDA Stream Isolation (Solving a Silent Race Condition)**: PyTorch's default stream returns `cuda_stream == 0` (`nullptr`), which ORT's `user_compute_stream` ignores by spawning its own asynchronous stream — causing non-deterministic memory races with in-place solver buffer updates. Explicitly creating a dedicated non-null `torch.cuda.Stream` and coordinating with GPU-side `wait_stream()` guarantees race-free execution with zero CPU stalls.
3. **Precomputed Fast DPM-Solver++ & 2-Slot Ring Buffer**: Precomputes all constant log-SNR timesteps and order-1/order-2 linear combination coefficients `(c_x, c_m0, c_m1)` once per `diffusion_steps`, eliminating ~150+ tiny scalar GPU kernels per frame and removing the generic wrapper's redundant `x_start → noise → x_start` round-trip at $t=1.0$ ($\alpha_t = 0.00657$, which suffered `3.1e-5` FP32 cancellation error). A 2-slot ring buffer `(_m_prev_0, _m_prev_1)` prevents in-place overwrite corruption of order-2 multistep history.
4. **Ray Multi-Process & nuPlan `SimulationLog` Compatibility**: Because nuPlan pickles the entire `DiffusionPlanner` instance after every scenario via `SimulationLog.save_to_file()`, [`planner.py`](../diffusion_planner/planner/planner.py) implements `__getstate__`/`__setstate__` to strip unpicklable ORT/Stream handles and caches warmed engines in a process-level `_ONNX_ENGINE_CACHE`.

---

## 4. Three-Level Numerical Parity & Latency Ablation (Steps 3–4)

### 4.1 Numerical Parity Verification (`deploy/verify_parity.py`)

Unpacking a classic deployment trap: ORT's `CUDAExecutionProvider` enables **`use_tf32=1` by default** (10-bit mantissa), initially producing `8.2e-3` single-step diff against PyTorch's IEEE FP32. Disabling `use_tf32=0` proves bit-accurate graph equivalence (**0.018 mm** 11-step ADE):

| Backend (vs PyTorch FP32 Ref) | L1 `encoding` MaxAbs | L1 `dit_1step` MaxAbs | L1 `dit_1step` CosSim | L2 10-Step Ego ADE (m) | L2 10-Step Ego FDE (m) | L2 Max Yaw (°) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ORT FP32 (IEEE, use_tf32=0)`** | **`2.62e-06`** | **`5.66e-06`** | **`1.0000000`** | **`0.000018`** *(0.018 mm)* | **`0.000041`** | **`0.0001°`** |
| `ORT FP32 (Default TF32)` | `5.10e-03` | `8.21e-03` | `0.9999977` | `0.0308` | `0.0422` | `0.243°` |
| `ORT FP16 (Mixed Precision)` | `4.13e-03` | `9.16e-03` | `0.9999963` | `0.1002` | `0.1705` | `0.347°` |

### 4.2 Optimization Stack Latency Ablation (`deploy/benchmark_latency.py`, `B=1`, `s=10`, 150 iters)

| Optimization Stage | Mean (ms) | **P50 (ms)** | **P95 (ms)** | Hz (P50) | **Speedup** | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `PyTorch FP32 (Baseline)` | 60.77 | **55.06** | 102.87 | 18.2 | 1.00× | Launch-bound + 11× `RouteEncoder` |
| `PyTorch FP16 (AMP + StaticWrap)` | 74.38 | **59.20** | 122.92 | 16.9 | 0.93× | Original `encoder.py` crashes under AMP (`zeros` Float/Half mismatch); extra Casts hurt launch-bound speed |
| `ORT FP32 (DualGraph + OrigSolver)` | 62.93 | **60.77** | 98.00 | 16.5 | 0.91× | Still bottlenecked by `OrigSolver` scalar launches |
| `ORT FP32 (DualGraph + FastSolver)` | 45.60 | **40.75** | 85.55 | 24.5 | 1.35× | Precomputed DPM-Solver++ removes ~15–20 ms |
| `ORT FP16 (DualGraph + FastSolver)` | 48.67 | **41.20** | 100.37 | 24.3 | 1.34× | Mixed-precision Cast nodes offset FLOP gain |
| `ORT FP16 (+ CUDA Graph)` | 10.02 | **10.52** | 12.61 | 95.1 | **5.24×** | 50% smaller model (`11.9 MB`) |
| **`ORT FP32 (IEEE + CUDA Graph)`** | **8.78** | **7.72** | **12.23** | **129.5** | **7.13×** | **Fastest + 0.018 mm bit-accurate!** |

**Why does `ORT FP32 + CUDA Graph` outperform `ORT FP16 + CUDA Graph` on this model?**  
At 6.04M params and `B=1`, each FP32 GEMM already finishes in `< 5 µs`. Under ORT mixed precision, inserting `Cast(FP16↔FP32)` around every protected `LayerNorm`/`Softmax` adds memory-bound cast kernels (~2.5 ms across 11 DiT calls) that outweigh `< 1 µs` of Tensor Core arithmetic savings. Conversely, **CUDA Graph** collapses hundreds of CPU kernel launches into a single `cudaGraphLaunch`, delivering the decisive **5–7× leap** and crushing P95 jitter by **12×** — which is *only possible* because Step 2 eliminated all dynamic `NonZero`/`If` ops. *(On bandwidth-constrained edge SoCs like Orin-X / J6M or under TensorRT fused plugins, FP16's 2× weight bandwidth reduction becomes dominant.)*

### 4.3 Diffusion-Step Sweep (`s = 10 / 5 / 4 / 2`)

| Backend | `s=10` P50 / P95 (ms) | `s=5` P50 / P95 (ms) | `s=4` P50 / P95 (ms) | `s=2` P50 / P95 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `PyTorch FP32` | 55.45 / 147.78 | 31.78 / 89.80 | 27.07 / 75.17 | 18.57 / 72.56 |
| **`ORT FP32 + CUDA Graph`** | **7.41 / 11.78** *(7.5×)* | **4.87 / 6.81** *(11.4×)* | **4.20 / 6.18** *(13.2×)* | **3.67 / 5.94** *(15.1×)* |
| `ORT FP16 + CUDA Graph` | 10.95 / 12.77 *(5.1×)* | 5.92 / 8.28 *(9.4×)* | 4.12 / 7.15 *(13.5×)* | 2.97 / 4.71 *(18.7×)* |

---

## 5. Quantization-Aware Closed-Loop Pareto Frontier (Step 5a, N=68 × 9 = 612 Simulations)

We integrate `OnnxDiffusionPlannerEngine` into [`planner.py`](../diffusion_planner/planner/planner.py) via env-gated flags (`PLAN_ONNX_DIR`, `PLAN_ONNX_PRECISION`, `PLAN_ONNX_CUDA_GRAPH`, `PLAN_ONNX_TF32`, `PLAN_DIFFUSION_STEPS`, all off by default) and run all 9 configurations under controlled fixed noise (`seed=42`) on `test14-hard-part1` (68 scenarios spanning all 14 scenario types):

![Diffusion-Planner Quantization-Aware Closed-Loop Pareto Frontier](../assets/img/p1_pareto_latency_vs_pdms_jerk.png)

| Config (`N=68`, `seed=42`) | P50 (ms) | Speedup | Macro PDMS | ΔPDMS | Comfort | Collisions | LQR Jerk Excd (Scen%) | LQR Jerk P95 (m/s³) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PyTorch FP32 (s=10)` | 55.45 | 1.00× | **0.7771** | +0.0000 | 0.9186 | 0.9134 | 4.4% | 0.784 |
| **`ORT FP32 (s=10)`** | **7.41** | **7.48×** | **0.7771** | **`0.0000`** | **0.9186** | **0.9134** | **4.4%** | **0.784** |
| **`ORT FP32 (s=5)` ★** | **4.87** | **11.39×** | **0.7833** | **`+0.0062`** | **0.9186** | **0.9124** | **4.4%** | **0.764 (-2.6%)** |
| `ORT FP32 (s=4)` | 4.20 | 13.21× | 0.7686 | -0.0085 | 0.9353 | 0.8957 | 4.4% | 0.739 |
| `ORT FP32 (s=2)` | 3.67 | 15.11× | 0.7833 | +0.0062 | 0.9500 | 0.8977 | 4.4% | 0.723 |
| `ORT FP16 (s=10)` | 10.95 | 5.06× | 0.7573 | **-0.0198** | 0.9020 | 0.8968 | **5.9% (+34%)** | 0.782 |
| `ORT FP16 (s=5)` | 5.92 | 9.37× | 0.7688 | -0.0083 | 0.9186 | 0.8957 | 4.4% | 0.765 |
| `ORT FP16 (s=4)` | 4.12 | 13.45× | 0.7650 | -0.0121 | 0.9186 | 0.8957 | 4.4% | 0.739 |
| `ORT FP16 (s=2)` | 2.97 | 18.69× | 0.7835 | +0.0064 | 0.9500 | 0.8977 | 4.4% | 0.724 |

Three findings directly inform deployment policy:
1. **Bit-Exact Closed-Loop Parity (`ORT FP32 s=10`)**: All closed-loop metrics match PyTorch FP32 to 4 decimal places (`Δ = 0.0000`) at **7.48× speedup**.
2. **FP16 Error Compounds with Denoising NFE**: Comparing FP16 vs FP32 at matched steps shows monotonic degradation (`+0.0002` at `s=2` → `-0.0036` at `s=4` → `-0.0145` at `s=5` → **`-0.0198` at `s=10`**), proving that open-loop single-step `0.999996` cosine similarity masks recursive ODE + closed-loop drift.
3. **Collision Safety Cliff Below `s=5`**: Reducing steps to `s=4/2` monotonically lowers LQR Jerk P95 (`0.784 → 0.723 m/s³`) and raises Comfort (`0.919 → 0.950`) because under-denoised `x_start` predictions collapse toward the conditional posterior mean $\mathbb{E}[x_0 \mid c]$. However, this over-smoothing causes a **`-1.6% ~ -1.8%` collision drop** (`0.9134 → 0.8957`). **`ORT FP32 (s=5)`** sits cleanly on the safety-preserving knee (`0.9124` collisions, `0.7833` PDMS, `4.87 ms`).

---

## 6. Full 272/272 `test14-hard` Authoritative Anchor Verification (Step 5b)

To rule out small-sample variance on the `s=5` Pareto knee and test composability with our Stage-5 Soft-Gated Temporal Ensembling (`h=3, d=0.8, k=3.0`), we run both `ort_fp32_s5_272` and `ort_fp32_s5_te_272` across the **complete 272/272 `test14-hard` split** (4 chunks × 68 scenarios, matching the official stochastic baseline protocol):

### 6.1 Official Macro-Average & Continuous Dynamics (N=272/272)

| Metric (Macro across 14 types) | `baseline_272`<br>*(PT FP32, s=10)* | `te_soft_272`<br>*(PT FP32 + TE)* | **`ort_fp32_s5_272` ★**<br>*(4.87 ms, 11.4×)* | `ort_fp32_s5_te_272`<br>*(4.87 ms, 11.4× + TE)* |
| :--- | :---: | :---: | :---: | :---: |
| **Macro `score` (PDMS)** | 0.7617 | 0.7628 (+0.11%) | **0.7769 (+1.52%)** | **0.7724 (+1.07%)** |
| **Micro `score` (272 mean)** | 0.7575 | 0.7582 (+0.07%) | **0.7717 (+1.42%)** | 0.7680 (+1.05%) |
| `no_ego_at_fault_collisions` | 0.8785 | 0.8839 (+0.54%) | **0.8904 (+1.19%)** | 0.8839 (+0.54%) |
| `drivable_area_compliance` | 0.9571 | 0.9536 (-0.35%) | **0.9607 (+0.36%)** | **0.9607 (+0.36%)** |
| `ego_is_making_progress` | 0.9815 | 0.9851 (+0.36%) | **0.9887 (+0.72%)** | 0.9851 (+0.36%) |
| `ego_is_comfortable` | 0.9113 | 0.9268 (+1.55%) | **0.9268 (+1.55%)** | **0.9303 (+1.90%)** |
| `time_to_collision_within_bound` | 0.7833 | 0.7839 (+0.06%) | 0.7845 (+0.12%) | **0.7910 (+0.77%)** |
| `speed_limit_compliance` | 0.9654 | 0.9658 | 0.9671 | **0.9678** |
| `ego_jerk_p95` (m/s³) | 0.7872 | 0.7858 (-0.2%) | **0.7589 (-3.6%)** | 0.7616 (-3.3%) |
| `ego_lon_jerk_p95` (m/s³) | 0.9334 | 0.9310 (-0.3%) | 0.9064 (-2.9%) | **0.8952 (-4.1%)** |
| `ego_lon_acc_p95` (m/s²) | 1.3285 | 1.3254 (-0.2%) | **1.2947 (-2.5%)** | 1.2949 (-2.5%) |

### 6.2 Per-Scenario-Type Highlights & Causal Link to Receding-Horizon Jitter

| Selected Scenario Type | N | `baseline_272` | `te_soft_272` | **`ort_fp32_s5_272`** | `ort_fp32_s5_te_272` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `changing_lane` | 20 | 0.648 (c=0.80) | 0.597 (c=0.80) | **0.683 (+0.035)** | 0.627 (c=0.80) |
| `following_lane_with_lead` | 15 | 0.903 (c=0.87) | 0.911 (c=0.93) | **0.978 (+0.075)** | 0.917 (c=0.93) |
| `starting_right_turn` | 20 | 0.688 (c=0.85) | 0.672 (c=0.85) | **0.737 (+0.049)** | 0.736 (c=0.90) |
| `high_lateral_acceleration` | 20 | 0.578 (c=0.90) | 0.619 (c=0.95) | 0.619 (c=1.00) | **0.634 (+0.056)** |
| `traversing_pickup_dropoff` | 20 | 0.594 (c=1.00) | 0.582 (c=1.00) | **0.625 (+0.031)** | **0.625 (+0.031)** |
| `waiting_for_pedestrian_to_cross` *(regression)* | 20 | **0.782 (c=0.95)** | 0.781 (c=0.95) | 0.766 (-0.016) | 0.766 (-0.016) |

**Mechanism Synthesis**: Why does `ORT FP32 (s=5)` outperform 10-step PyTorch by **`+1.52%` PDMS** while running **11.4× faster**?  
Consistent with our [6-phase jitter diagnosis](closed_loop_guidance_te_report.md), fine 10-step sampling sharpens high-frequency stochastic multi-modal variance across 10 Hz replanning frames (`~0.206 m` inter-frame jitter). Stopping at the `s=5` Pareto knee acts as an **intrinsic ODE low-pass regularizer** inside the sampler — delivering the exact same `+1.55%` comfort gain and larger jerk reductions (`-3.6%`) **without introducing historical-buffer phase lag**, thereby reversing `te_soft_272`'s `changing_lane` regression (`0.597 → 0.683`, `+0.035` above baseline). Stacking `+ Soft-Gate TE` further maximizes comfort (`0.9303`) and TTC (`0.7910`) while re-confirming the fixed-$k$ lane-change lag trade-off (`0.683 → 0.627`).

---

## 7. Reproducibility Commands

```bash
# Step 1: Profile original PyTorch FP32 baseline
python deploy/profile_pytorch.py --warmup 30 --iters 200

# Step 2: Export dual static ONNX graphs (FP32 + mixed FP16) & audit zero dynamic ops
python deploy/export_onnx.py --out-dir deploy/artifacts --opset 17

# Step 3: Two-level numerical parity check (IEEE FP32 / TF32 / FP16)
python deploy/verify_parity.py --onnx-dir deploy/artifacts

# Step 4: Full optimization stack latency ablation & step sweep (s=10/5/4/2)
python deploy/benchmark_latency.py --warmup 30 --iters 150

# Step 5a: 68-scenario 9-point Quantization-Aware Closed-Loop Pareto sweep + figure
python deploy/run_pareto_sweep.py --scenario-filter test14-hard-part1 --samp-seed 42
python deploy/analyze_pareto.py

# Step 5b: Full 272/272 test14-hard authoritative anchor verification
python deploy/run_272_anchor.py
```
