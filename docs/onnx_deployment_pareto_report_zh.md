# Diffusion-Planner 双图静态 ONNX 部署加速与「量化-Aware 闭环帕累托前沿」技术报告

> **语言**：[English Report](onnx_deployment_pareto_report.md) | 中文详细版  
> **姊妹报告**：[Diffusion-Planner 推理侧动力学引导与软自适应门控时序融合技术报告](closed_loop_guidance_te_report_zh.md)  
> **核心代码**：[`deploy/profile_pytorch.py`](../deploy/profile_pytorch.py) · [`deploy/export_onnx.py`](../deploy/export_onnx.py) · [`deploy/onnx_engine.py`](../deploy/onnx_engine.py) · [`deploy/verify_parity.py`](../deploy/verify_parity.py) · [`deploy/benchmark_latency.py`](../deploy/benchmark_latency.py) · [`deploy/run_pareto_sweep.py`](../deploy/run_pareto_sweep.py) · [`deploy/analyze_pareto.py`](../deploy/analyze_pareto.py) · [`deploy/run_272_anchor.py`](../deploy/run_272_anchor.py)

---

## 核心摘要

将扩散规划模型（Diffusion-Planner，6.04M 参数）推向车端 10 Hz 实时闭环落地，面临两大核心工程瓶颈：
1. **单帧小模型多步去噪的发射瓶颈与长尾抖动**：$B=1$ 条件下 PyTorch Eager 延迟高达 `55.5 ms`（P95 长尾 `147.8 ms`），难以满足车端规控硬实时预算；
2. **量化截断与步数压缩在闭环迭代中的误差放大**：开环单步余弦相似度高达 `0.999996` 的 FP16 模型，进入多步 ODE 递推与 150 帧 LQR 闭环跟踪后究竟会不会掉点？去噪步数压到几步会触及安全悬崖？

在**不修改任何预训练权重（零重训）**的前提下，本文完整打通了从**性能摸底 Profiling → 双图静态 ONNX 导出 → 零拷贝 CUDA IOBinding + 预计算 FastSolver + CUDA Graph → 三级数值对齐 → 68 场景 9 点闭环帕累托扫描（612 次仿真）→ 全量 272/272 `test14-hard` 权威定锚**的全链路部署闭环：

| 部署档位（`B=1`，单卡 CUDA） | 单帧延迟 P50 / P95 (ms) | 吞吐 (Hz) | 加速比 (P50) | 11 步开环 ADE | nuPlan 闭环 Macro PDMS | 无责碰撞 | 舒适度 | LQR Jerk P95 (m/s³) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PyTorch FP32 (s=10)` *(全量 272 基线)* | 55.45 / 147.78 | 18.0 | 1.00× | 基准 | 0.7617 | 0.8785 | 0.9113 | 0.7872 |
| `PyTorch FP32 + Soft-Gate TE` *(全量 272)* | 55.45 / 147.78 | 18.0 | 1.00× | — | 0.7628 (+0.11%) | 0.8839 | 0.9268 | 0.7858 |
| `ORT FP32 (IEEE) + CUDA Graph (s=10)` *(N=68 严格对齐)* | **7.41 / 11.78** | **134.9** | **7.48×** | **0.018 mm** | **0.7771 (`Δ=0.0000`)** | **0.9134 (`Δ=0`)** | **0.9186 (`Δ=0`)** | **0.7840 (`Δ=0`)** |
| **`ORT FP32 (IEEE) + CUDA Graph (s=5)` ★ *(全量 272)*** | **4.87 / 6.81** | **205.4** | **11.39×** | — | **0.7769 (+1.52%)** | **0.8904 (+1.19%)** | **0.9268 (+1.55%)** | **0.7589 (-3.6%)** |
| `ORT FP32 (s=5) + Soft-Gate TE` *(全量 272)* | **4.87 / 6.81** | **205.4** | **11.39×** | — | **0.7724 (+1.07%)** | 0.8839 (+0.54%) | **0.9303 (+1.90%)** | 0.7616 (-3.3%) |

---

## 1. Step 1：原版 PyTorch FP32 性能摸底与三大瓶颈定位

使用 CUDA Event 精确计时（[`deploy/profile_pytorch.py`](../deploy/profile_pytorch.py)，`B=1`，预热 30 次 + 正式计时 200 次，峰值显存 `39.0 ~ 44.4 MB`），拆解 6.04M 参数模型（`Encoder 1.80M [29.8%]`、`Decoder 4.24M [70.2%]`，其中 `RouteEncoder` 仅 `0.08M`）的真实耗时分布：

| 阶段（`B=1`，FP32，真实稀疏密度） | Mean (ms) | P50 (ms) | P95 (ms) | P50 占比 | 根因定位 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **单帧端到端总耗时** | 61.38 | **53.04** | 102.52 | 100.0% | 严重 **Launch-Bound + Sync-Bound** |
| ├─ **1. Encoder** *(每帧 1 次)* | 4.98 | **4.07** | 7.32 | **~8%** | `x[valid_indices]` 与 `if mask.sum() > 0` 隐式同步 |
| └─ **2. Decoder** *(DPM-Solver++ 循环)* | 67.90 | **51.24** | 131.57 | **~92%** | **核心瓶颈所在** |
| &emsp;&emsp;├─ `11× DiT forward` *(实际 NFE=11)* | 44.82 | — | — | ~60–73% | `denoise_to_zero=True` 追加第 11 次前向 |
| &emsp;&emsp;│&emsp;&emsp;└─ 其中 `11× RouteEncoder` | **14.17** | — | — | **~20%** | **完全冗余重复算了 10 次！** |
| &emsp;&emsp;└─ `DPM-Solver++` 调度开销 | ~23.08 | — | — | ~35% | 每帧重复发射 ~150+ 个极小标量 GPU Kernel |

**Profiling 挖出的 3 个核心优化抓手**：
1. **`RouteEncoder` 重复计算黑洞**：原版 `decoder.py` 把 `self.route_encoder(route_lanes)` 写在 `DiT.forward()` 内，导致单帧内完全静态的导航路径被白白重算 11 次；加之其内部布尔索引触发 GPU→CPU 隐式同步，仅 0.08M 参数就吞掉了 **~14.2 ms/帧（整帧 20% 延迟）**。
2. **动态布尔索引与控制流阻断静态图优化**：`Agent/Static/Lane/Route` 编码器遍布 `x[valid_indices]`、`if has_speed_limit.sum() > 0:` 与原地切片赋值，不仅打断 GPU 流水线，导出 ONNX 还会生成 `NonZero`、`If`、`ScatterND` 等动态算子，直接导致 **CUDA Graph 无法捕获**。
3. **小模型是发射瓶颈（Launch-Bound）而非算力瓶颈（Compute-Bound）**：6M 模型在 `B=1` 下单个矩阵乘在 GPU 上仅需 `2~10 µs`，但 CPU 每次发射 Kernel 的驱动开销高达 `20~50 µs`，因此 >85% 的延迟浪费在 CPU 发射与同步上。

---

## 2. Step 2：双图静态 ONNX 拆分导出与 5 大实战算子坑

```mermaid
flowchart LR
    subgraph G1["图 1: encoder.onnx (每帧仅跑 1 次 · 7.44 MB FP32 / 3.84 MB FP16)"]
        I1["场景输入: neighbors, static, lanes,\nspeed_limit, has_speed_limit, route_lanes"]
        E1["静态全量编码 + torch.where 掩码\n(零 NonZero / 零 If / 零 Atan2)"]
        F1["3 层 Fusion Self-Attention"]
        R1["上提后的 RouteEncoder\n(11 次降为 1 次)"]
        I1 --> E1 --> F1
        I1 --> R1
    end

    subgraph G2["图 2: dit_denoiser.onnx (每帧跑 NFE=s+1 次 · 15.97 MB FP32 / 8.09 MB FP16)"]
        X1["带噪轨迹 x_t + 时间步 t"]
        D1["3 层 DiT 主干\n(Preproj + adaLN + Self/Cross-Attn)"]
        X0["去噪预测 x_start"]
        X1 --> D1 --> X0
    end

    S1["预计算 Fast DPM-Solver++\n(固定显存零拷贝 + 双槽环形缓存)"]

    F1 -->|"encoding [1, 107, 192]\n(GPU 显存指针零拷贝)"| D1
    R1 -->|"route_encoding [1, 192]\n(GPU 显存指针零拷贝)"| D1
    X0 --> S1 -->|"更新下一帧 x_t"| X1
```

在不改动任何权重的前提下，[`deploy/export_onnx.py`](../deploy/export_onnx.py) 通过 `StaticEncoderWrapper` 与 `StaticDiTWrapper` 依次攻克了 **5 个真实算子与图结构坑**：

1. **架构重组：将 `RouteEncoder` 上提至图 1**
   - `StaticDiTWrapper` 仅绑定 `preproj / agent_embedding / t_embedder / blocks / final_layer`，彻底把 `route_encoder` 剥离进 `encoder.onnx`，每帧只算 1 次并缓存 `route_encoding [1, 192]`。
2. **动态布尔索引与 `If` 分支的 100% 等价静态化**
   - 因为 `Agent / Static / Lane / Route` 各编码器均逐样本独立计算（无跨样本交互），且 `LayerNorm (eps=1e-5)` 对全 0 填充行不会产生 `NaN`，将所有 `x[valid_indices]` 和 `if valid.sum() > 0:` 改写为**全量静态前向 + `torch.where(valid_mask, h, zeros_like(h))`**。在常规稀疏场景及“0 静态物体 & 0 限速车道”极端边界下，PyTorch 静态包装器与原版误差 `< 5.6e-6`。
3. **消除 `Atan2` 与 `ScatterND`**
   - `LaneFusionEncoder` 的 `cos/sin(atan2(dy, dx))` 改写为代数完全等价的单位向量归一化 `(dx, dy) / sqrt(dx² + dy²)` 配合 `torch.where(norm > 0, ...)`，彻底消除推理后端支持不佳的 `Atan2`；
   - 所有原地切片赋值（如 `pos[..., -3:] = 0`、`mask[:, 0] = False`、`attn_mask[:, 1:] = ...`）统一改用纯 `torch.cat`，彻底消灭低效的 `ScatterND`。
4. **攻克 `aten::_native_multi_head_attention` 导出报错（典型 PyTorch 2.x 算子坑）**
   - **现象与根因**：`Encoder` 的 `SelfAttentionBlock` 写法为 `attn(norm1(x), x, x)`（Q 与 K/V 非同一张量），不触发 BetterTransformer C++ 融合快路径，故导出顺利；而 `DiTBlock` 写法为 `attn(modulated_x, modulated_x, modulated_x)`（`eval` + `batch_first=True` + `Q is K is V`），自动切入无 ONNX 符号映射的黑盒算子 `aten::_native_multi_head_attention`，在 Opset 17 报错。
   - **解法**：导出期间用 `torch.backends.mha.set_fastpath_enabled(False)` 强制拆解为标准 `MatMul + Softmax` 导出（`finally` 中恢复），进入 ORT/TRT 后再由推理引擎自行融合。
5. **混合精度 FP16 安全转换**
   - 调用 `onnxruntime.transformers.float16.convert_float_to_float16(..., keep_io_types=True)`，并将 `LayerNormalization / Softmax / ReduceMean / Pow / Sqrt` 加入保护黑名单，模型总体积缩小 **49%**（`23.41 MB → 11.93 MB`），全程零 `NaN/Inf`。

**静态计算图体检结果**：`encoder.onnx`（832 节点，7.44 MB）与 `dit_denoiser.onnx`（726 节点，15.97 MB）均通过 `onnx.checker`，**`NonZero = 0 / If = 0 / Loop = 0 / ScatterND = 0 / Atan2 = 0`**。

---

## 3. 零拷贝推理引擎与 4 个系统级实战坑（[`deploy/onnx_engine.py`](../deploy/onnx_engine.py)）

1. **隐式 `use_tf32=1` 陷阱（精度对齐排障）**：ORT `CUDAExecutionProvider` 默认开启 `use_tf32=1`（10-bit 尾数），初次对比 PyTorch IEEE FP32 时单步误差高达 `8.2e-3`（几乎和 FP16 一样大）；显式关闭 `use_tf32=0` 后误差直降 3 个数量级至 `5.66e-6`，11 步端到端 ADE 仅 **0.018 mm**，彻底自证导出零 bug。
2. **PyTorch 默认流 `cuda_stream == 0` 引发的 GPU 异步竞态坑**：起初直接把 `torch.cuda.current_stream().cuda_stream` 传给 ORT `user_compute_stream`，但默认流句柄为 `0`（`nullptr`），ORT 将其视为未设置并另开异步流，与 `FastSolver` 的原地显存更新发生 GPU 数据竞争（同种子轨迹乱跳！）。改为显式创建非零 `torch.cuda.Stream` + GPU 侧 `wait_stream()` 交接后，彻底实现零竞争、零 CPU 阻塞。
3. **预计算 Fast DPM-Solver++ 与双槽环形缓存**：将各步 `logSNR` 时间表及一阶/二阶更新标量系数 `(c_x, c_m0, c_m1)` 在初始化时一次预计算，省去每帧 ~150+ 个极小标量 Kernel；同时跳过原版通用包装器在 $t=1.0$（$\alpha_t=0.00657$）处冗余的 `x_start → noise → x_start` 往返（消除了 `3.1e-5` 的 FP32 有效数字抵消误差），并用 `(_m_prev_0, _m_prev_1)` 双槽缓存避免二阶多步法历史张量被原地覆写。
4. **nuPlan `SimulationLog` 序列化坑**：nuPlan 每个场景仿真结束时会调用 `pickle.dumps(planner)` 落盘，而 ORT 会话与 CUDA Stream 句柄不可 pickle。在 [`planner.py`](../diffusion_planner/planner/planner.py) 中实现 `__getstate__`/`__setstate__` 剥离句柄，并结合进程级 `_ONNX_ENGINE_CACHE` 在同 Worker 多场景间零重建复用会话。

---

## 4. Step 3–4：三级数值对齐与全优化栈延迟压测

### 4.1 两级开环数值对齐（[`deploy/verify_parity.py`](../deploy/verify_parity.py)）

| 推理后端（vs PyTorch FP32 基准） | L1 `encoding` MaxAbs | L1 `dit_1step` MaxAbs | L1 `dit_1step` CosSim | L2 10 步 Ego ADE (m) | L2 10 步 Ego FDE (m) | L2 最大航向误差 (°) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ORT FP32 (IEEE, use_tf32=0)`** | **`2.62e-06`** | **`5.66e-06`** | **`1.0000000`** | **`0.000018`** *(0.018 mm)* | **`0.000041`** | **`0.0001°`** |
| `ORT FP32 (默认 TF32)` | `5.10e-03` | `8.21e-03` | `0.9999977` | `0.0308` | `0.0422` | `0.243°` |
| `ORT FP16 (混合精度)` | `4.13e-03` | `9.16e-03` | `0.9999963` | `0.1002` | `0.1705` | `0.347°` |

### 4.2 逐层优化栈延迟消融（[`deploy/benchmark_latency.py`](../deploy/benchmark_latency.py)，`B=1`，`s=10`，150 次计时）

| 优化阶段 | Mean (ms) | **P50 (ms)** | **P95 (ms)** | 吞吐 (Hz) | **加速比 (P50)** | 关键洞察 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `PyTorch FP32 (Baseline)` | 60.77 | **55.06** | 102.87 | 18.2 | 1.00× | Launch-Bound + 11× `RouteEncoder` |
| `PyTorch FP16 (AMP + StaticWrap)` | 74.38 | **59.20** | 122.92 | 16.9 | **0.93×（反慢）** | 原版 `encoder.py` 甚至因 `zeros` Float/Half 冲突直接崩溃 |
| `ORT FP32 (DualGraph + OrigSolver)` | 62.93 | **60.77** | 98.00 | 16.5 | 0.91× | 仍被 `OrigSolver` 标量核发射拖累 |
| `ORT FP32 (DualGraph + FastSolver)` | 45.60 | **40.75** | 85.55 | 24.5 | 1.35× | 预计算求解器砍掉 ~15–20 ms |
| `ORT FP16 (DualGraph + FastSolver)` | 48.67 | **41.20** | 100.37 | 24.3 | 1.34× | 混合精度 Cast 节点抵消了算力收益 |
| `ORT FP16 (+ CUDA Graph)` | 10.02 | **10.52** | 12.61 | 95.1 | **5.24×** | 模型体积减半（`11.9 MB`） |
| **`ORT FP32 (IEEE + CUDA Graph)`** | **8.78** | **7.72** | **12.23** | **129.5** | **7.13×** | **既最快又 0.018 mm 比特级无损！** |

**为什么 `CUDA Graph` 带来 5–7× 飞跃，且 `ORT FP32 + CG` 反而快过 `ORT FP16 + CG`？**
- `CUDA Graph` 将整张静态计算图录制成单个 GPU DAG，CPU 只需 1 次 `cudaGraphLaunch` 即可一口气跑完数百个算子，彻底消除 Launch-Bound 瓶颈并把 **P95 长尾抖动压低 12 倍**（而这完全依赖于 Step 2 把图彻底静态化！）；
- 在 `B=1`、6M 小模型下，FP32 单次 GEMM 本已 `< 5 µs`，ORT 混合精度 FP16 在 `LayerNorm/Softmax` 两侧插入的大量 `Cast (FP16↔FP32)` 访存节点反而多耗了 ~2.5 ms。*(在带宽更紧张的车端 Orin-X / 征程 6M 或使用 TensorRT 原生插件融合 `Cast+LayerNorm` 时，FP16 的 2× 带宽优势才会反超。)*

### 4.3 去噪步数延迟扫描（`s = 10 / 5 / 4 / 2`）

| 推理后端 | `s=10` P50 / P95 (ms) | `s=5` P50 / P95 (ms) | `s=4` P50 / P95 (ms) | `s=2` P50 / P95 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `PyTorch FP32` | 55.45 / 147.78 | 31.78 / 89.80 | 27.07 / 75.17 | 18.57 / 72.56 |
| **`ORT FP32 + CUDA Graph`** | **7.41 / 11.78** *(7.5×)* | **4.87 / 6.81** *(11.4×)* | **4.20 / 6.18** *(13.2×)* | **3.67 / 5.94** *(15.1×)* |
| `ORT FP16 + CUDA Graph` | 10.95 / 12.77 *(5.1×)* | 5.92 / 8.28 *(9.4×)* | 4.12 / 7.15 *(13.5×)* | 2.97 / 4.71 *(18.7×)* |

---

## 5. Step 5a：量化-Aware 闭环帕累托前沿（`N=68 × 9 = 612` 次闭环仿真）

将双图引擎通过环境变量门控（`PLAN_ONNX_DIR`、`PLAN_ONNX_PRECISION`、`PLAN_ONNX_CUDA_GRAPH`、`PLAN_ONNX_TF32`、`PLAN_DIFFUSION_STEPS`，默认全关闭）接入 [`planner.py`](../diffusion_planner/planner/planner.py)，在 `test14-hard-part1`（68 场景，覆盖全 14 类场景，固定种子 `seed=42` 控制变量）上完整扫描 9 组配置：

![Diffusion-Planner 量化-Aware 闭环帕累托前沿](../assets/img/p1_pareto_latency_vs_pdms_jerk.png)

| 配置（`N=68`, `seed=42`） | P50 (ms) | 加速比 | Macro PDMS | ΔPDMS | Comfort | Collisions | LQR Jerk 超标 (场景%) | LQR Jerk P95 (m/s³) |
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

**三大核心发现**：
1. **比特级闭环零掉点（图 a）**：`ORT FP32 (s=10)` 在 **7.48× 加速**下，68 场景闭环全部指标小数点后 4 位与原版完全一致（`ΔPDMS = 0.0000`）。
2. **FP16 误差随去噪步数单调放大（图 a/c）**：`FP16 vs FP32` 闭环差值随 NFE 递推单调扩大：`+0.0002`（`s=2`）→ `-0.0036`（`s=4`）→ `-0.0145`（`s=5`）→ **`-0.0198`（`s=10`）**，且 `FP16 (s=10)` 是唯一触发 **LQR Jerk 超标率飙升（`4.4% → 5.9%`）** 的配置，证实单步开环 `0.999996` 余弦相似度无法替代多步闭环校验。
3. **步数压缩的碰撞安全悬崖（图 b）**：降到 `s=4 / 2` 步后，虽然轨迹向后验均值 $\mathbb{E}[x_0 \mid c]$ 坍缩导致舒适度虚高（`0.950`）、Jerk P95 下降（`0.723`），但过度平滑使紧迫避障响应变钝，**碰撞安全分断崖下跌 `-1.6% ~ -1.8%`**（`0.9134 → 0.8957`）。**`ORT FP32 (s=5)`** 精准卡在安全悬崖之前，锁定真正的安全约束帕累托拐点。

---

## 6. Step 5b：全量 272/272 `test14-hard` 权威定锚（4 臂完整对比）

为彻底排除 68 场景小样本方差，并验证与阶段 5「软自适应门控时序融合（`Soft-Gate TE, k=3.0`）」的组合效应，我们在全量 **272/272 `test14-hard`**（4 片 × 68 场景，与官方随机基线协议完全对齐）上完成权威定锚：

### 6.1 官方 Macro-Average 与连续动力学指标（N=272/272）

| 指标（14 类 Macro 均值） | `baseline_272`<br>*(PT FP32, s=10)* | `te_soft_272`<br>*(PT FP32 + TE)* | **`ort_fp32_s5_272` ★**<br>*(4.87 ms, 11.4×)* | `ort_fp32_s5_te_272`<br>*(4.87 ms, 11.4× + TE)* |
| :--- | :---: | :---: | :---: | :---: |
| **Macro `score` (PDMS)** | 0.7617 | 0.7628 (+0.11%) | **0.7769 (+1.52%)** | **0.7724 (+1.07%)** |
| **Micro `score` (272 均值)** | 0.7575 | 0.7582 (+0.07%) | **0.7717 (+1.42%)** | 0.7680 (+1.05%) |
| `no_ego_at_fault_collisions` | 0.8785 | 0.8839 (+0.54%) | **0.8904 (+1.19%)** | 0.8839 (+0.54%) |
| `drivable_area_compliance` | 0.9571 | 0.9536 (-0.35%) | **0.9607 (+0.36%)** | **0.9607 (+0.36%)** |
| `ego_is_making_progress` | 0.9815 | 0.9851 (+0.36%) | **0.9887 (+0.72%)** | 0.9851 (+0.36%) |
| `ego_is_comfortable` | 0.9113 | 0.9268 (+1.55%) | **0.9268 (+1.55%)** | **0.9303 (+1.90%)** |
| `time_to_collision_within_bound` | 0.7833 | 0.7839 (+0.06%) | 0.7845 (+0.12%) | **0.7910 (+0.77%)** |
| `speed_limit_compliance` | 0.9654 | 0.9658 | 0.9671 | **0.9678** |
| `ego_jerk_p95` (m/s³) | 0.7872 | 0.7858 (-0.2%) | **0.7589 (-3.6%)** | 0.7616 (-3.3%) |
| `ego_lon_jerk_p95` (m/s³) | 0.9334 | 0.9310 (-0.3%) | 0.9064 (-2.9%) | **0.8952 (-4.1%)** |
| `ego_lon_acc_p95` (m/s²) | 1.3285 | 1.3254 (-0.2%) | **1.2947 (-2.5%)** | 1.2949 (-2.5%) |

### 6.2 重点细分场景与跨阶段因果闭环

| 重点场景类型 | N | `baseline_272` | `te_soft_272` | **`ort_fp32_s5_272`** | `ort_fp32_s5_te_272` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `changing_lane` *(原 TE 短板)* | 20 | 0.648 (c=0.80) | 0.597 (c=0.80) | **0.683 (+0.035)** | 0.627 (c=0.80) |
| `following_lane_with_lead` | 15 | 0.903 (c=0.87) | 0.911 (c=0.93) | **0.978 (+0.075)** | 0.917 (c=0.93) |
| `starting_right_turn` | 20 | 0.688 (c=0.85) | 0.672 (c=0.85) | **0.737 (+0.049)** | 0.736 (c=0.90) |
| `high_lateral_acceleration` | 20 | 0.578 (c=0.90) | 0.619 (c=0.95) | 0.619 (c=1.00) | **0.634 (+0.056)** |
| `traversing_pickup_dropoff` | 20 | 0.594 (c=1.00) | 0.582 (c=1.00) | **0.625 (+0.031)** | **0.625 (+0.031)** |
| `waiting_for_pedestrian_to_cross` *(诚实披露退化)* | 20 | **0.782 (c=0.95)** | 0.781 (c=0.95) | 0.766 (-0.016) | 0.766 (-0.016) |

**机理解析（把前 6 阶段与 P1 串成一条完整因果链）**：
- 前期 6 阶段诊断已定位：10 Hz 闭环重规划下，原版 10 步去噪最大的失分源是**跨帧重采样随机高频抖动（`~0.206 m`）**。
- 将步数精准收缩至 **`s=5` 帕累托拐点**，相当于在 ODE 采样器内部引入了**“内生低通正则化”**——既压制了高频采样毛刺（`comfort +1.55%`、`jerk_p95 -3.6%`、碰撞与可行驶区域全面抬升），又**完全没有历史缓存融合带来的相位滞后**，从而把此前 `te_soft_272` 的唯一短板 `changing_lane` 从 `0.597` 直接反转提升至 **`0.683`（反超基线 `+3.5%`）**。
- 叠加上 `Soft-Gate TE` 后，舒适度进一步达到 **`0.9303 (+1.90%)`**、TTC 达到 **`0.7910 (+0.77%)`**、`lon_jerk_p95` 降幅达 **`-4.1%`**，而 `changing_lane` 再次复现滞后折损（`0.683 → 0.627`），为后续**工况自适应门控**提供了最扎实的实验依据。

---

## 7. 一键复现命令

```bash
# Step 1: 原版 PyTorch FP32 性能摸底 Profiling
python deploy/profile_pytorch.py --warmup 30 --iters 200

# Step 2: 双图静态 ONNX 导出 (FP32 + 混合 FP16) 及零动态算子体检
python deploy/export_onnx.py --out-dir deploy/artifacts --opset 17

# Step 3: 两级精度对齐 (IEEE FP32 / TF32 / FP16)
python deploy/verify_parity.py --onnx-dir deploy/artifacts

# Step 4: 全优化栈延迟消融与步数扫描 (s=10/5/4/2)
python deploy/benchmark_latency.py --warmup 30 --iters 150

# Step 5a: 68 场景 9 点帕累托闭环扫描与三联图生成
python deploy/run_pareto_sweep.py --scenario-filter test14-hard-part1 --samp-seed 42
python deploy/analyze_pareto.py

# Step 5b: 全量 272/272 test14-hard 权威定锚
python deploy/run_272_anchor.py
```
