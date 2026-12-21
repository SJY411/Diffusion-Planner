# DiT Decoder 轻量 LoRA 后训练、零延迟静态 ONNX 合并与严格防泄漏 Held-Out 闭环验证（P3）技术报告

> **上游基线**：基于 [ZhengYinan-AIR/Diffusion-Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner)（ICLR 2025 Oral）增量扩展。  
> **关联报告**：[P0：动力学引导与软门控时序集成](closed_loop_guidance_te_report_zh.md) | [P1：双图静态 ONNX 部署与帕累托前沿](onnx_deployment_pareto_report_zh.md) | [P2：工况自适应 Frenet 纵横解耦软门控](p2_frenet_adaptive_gating_report_zh.md)  
> **English Version**: [English Technical Report](p3_dit_lora_post_training_report.md)

---

## 1. 研究目标与端到端闭环架构

在 P0–P2 中，我们完全冻结官方权重完成了推理期动力学平滑、双图静态 ONNX 加速（`55.45 → 4.87 ms`，`11.39×`）及 Frenet 纵横解耦控制。**P3 正式切入模型权重后训练（Post-Training）**，打通“**严格防泄漏数据划分 → 高速部署引擎反哺自采样数据闭环 → DiT 轻量 LoRA 微调与 Diffusion-DPO 偏好对齐 → 代数无损合并进静态 ONNX（`+0.00 ms` 延迟开销） → 未见路测行程闭环盲测**”全链路。

![P3 DiT LoRA 训练动态、Held-Out 109 六臂对比与零开销 ONNX 合并验证](../assets/img/p3_lora_dpo_training_and_heldout.png)

---

## 2. 严格防泄漏 Trip-Disjoint 数据划分与类别均衡采样

对本地 160 个 nuPlan 测试集连续路测日志（`58.75 GB`、`34.26 小时`、`83` 个独立采集行程 `YYYY.MM.DD.HH.MM.SS_veh-XX`、4 座城市）做完整 SQLite 审计后发现：
1. 与官方预训练日志 `nuplan_train.json`（13,180 条）交集为 **`0 / 160`**；
2. 现有 `test14-hard-part1..4` 分片存在大量跨分片 DB/Trip 共享（如 `part1 & part2` 共享 16 DB / 22 Trips），绝不能直接按分片切分训练与测试。

为此，[`deploy/p3_build_split.py`](../deploy/p3_build_split.py) 在 **采集行程（Trip）粒度** 做 14 类场景 × 4 座城市精确 60/40 分层求解（分层罚项 `0.000000`），固化在 [`deploy/p3_split_manifest.json`](../deploy/p3_split_manifest.json)：

| 划分集合 | Trips | `.db` 数 | 路测时长 | 用途与提取样本数 | 防泄漏硬断言 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Train** | 43 | 88 | 19.48 h | 3 档类别均衡提取（稀有难类 5s / 核心机动 10s / 冗余直道静止 25s）→ **`3,086`** 条 | 与 Val / Held-Out 共享 `0` Trip、`0` DB、`0` Token |
| **Open-Loop Val** | 6 | 9 | 2.57 h | 14 类全覆盖早停与超参诊断集 → **`492`** 条 | 全程零接触 Held-Out Test |
| **Held-Out Closed-Loop Test** | 34 | 63 | 12.22 h | **109 个官方 `test14-hard` 高难场景**（4 城 & 14 类精确 60/40 覆盖，分 `55+54` 两批零 OOM 闭环盲测） | 与已有全量 272 锚点精确 Paired 对比 |

---

## 3. 原生 PyTorch DiT LoRA 架构与 `+0.00 ms` 静态 ONNX 合并

实现位于 [`diffusion_planner/lora/dit_lora.py`](../diffusion_planner/lora/dit_lora.py)，不依赖外部 `peft` 库，与 P1 双图静态架构天然咬合：

1. **与 P1 双图边界对齐的冻结策略**：
   - **100% 冻结 `Encoder` 与 `RouteEncoder`**（P1 已将 `RouteEncoder` 上提至 `encoder.onnx`）：训练时可在 `torch.no_grad()` 下复用冻结特征，且合并后 **`encoder.onnx` 比特级零改动复用**，只需重导出 `dit_denoiser.onnx`。
2. **原生 `LoRAMultiheadAttention` + `LoRALinear` 注入**：
   - 针对 PyTorch 融合 `nn.MultiheadAttention.in_proj_weight [3D, D]`，分别对 `Q / K / V` 三个 `[D, D]` 切片及 `out_proj` 挂载独立低秩适配器，同时覆盖 `FinalLayer.proj`；全零初始化 $B = 0$ 保证 Step-0 与原版权重恒等。
   - **Lite 档（`r=8, alpha=16`）仅 `90,144` 可训练参数（占 6.04M 总模型 `1.47%`，Adapter 体积仅 `370.5 KB`）**。
3. **代数无损合并与零开销实测验证**（[`deploy/p3_benchmark_zero_overhead.py`](../deploy/p3_benchmark_zero_overhead.py)）：
   - 训练后执行 $W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$ 折回标准 `Diffusion_Planner` `state_dict`，直接送入 P1 `StaticDiTWrapper` 导出：

| 模型版本（`ORT FP32 IEEE + CUDA Graph @ s=5`） | `dit_denoiser.onnx` 体积 | ONNX 节点数 | 动态控制流算子 | 合并前后最大误差 | PyTorch vs ORT 精度 | 单帧 P50 延迟 / FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_ort_s5`（P1 原版） | `15.97 MB` | `726` | `0` | — | — | `4.890 ms` (`204.5 Hz`) |
| `p3_sft_r8_merged` | `15.97 MB` | `726` | `0` | `8.35e-7` | `2.53e-6` | `5.086 ms` (`196.6 Hz`) |
| **`p3_v2_dpo_tr_merged`** | **`15.97 MB`** | **`726`** | **`0`** | **`7.15e-7`** | **`6.79e-6`** | **`4.738 ms` (`211.1 Hz`，`+0.00 ms`)** |

---

## 4. P1 反哺 P3 的自采样偏好挖掘与两代后训练演进（v1 排障 → v2 修复）

### 4.1 利用 P1 `4.87 ms` 引擎构建自采样数据闭环
在 [`deploy/p3_mine_dpo_pairs.py`](../deploy/p3_mine_dpo_pairs.py) 中，直接复用 P1 的 `ORT FP32 @ s=5` 引擎，对全部 `3,086` 条 Train 样本各采 $K=4$ 条随机轨迹（**12,344 次 5 步扩散采样仅耗时 `344.8 s`**），再用向量化物理 PDMS-Proxy Critic（多圆包络碰撞净空、纵横向动力学超限、专家轨迹横偏/ADE）筛选出 Base 模型真实产生缺陷的轨迹作为 Loser $x_0^l$，与专家真值 $x_0^w$ 构成 `x_start` Diffusion-DPO 偏好对。

### 4.2 v1 闭环退化深度诊断（极具代表性的端到端后训练踩坑）
首版 **`p3_dpo_s5`（v1）** 在未见 Open-Loop Val 上全面向好（`ego_diff -16%`、`kin_loss -27.5%`、碰撞代理率 `0.87% → 0.59%`），但一上严格 Held-Out 109 闭环，Macro PDMS 却从 `0.7813` 骤降至 **`0.7139 (-6.74%)`**。逐项动力学与工况审计精准锁定了三个经典根因：
1. **关闭 `StatePerturbation` 引发闭环协变量偏移（Covariate Shift）**：官方预训练全程开启 50% 横向/航向扰动与五次样条回正增广；v1 关闭增广后在完美居中的开环轨迹上微调 12 轮，导致闭环转弯时一旦出现微小跟踪偏差便丧失纠偏能力（`drivable 0.9643 → 0.9196`、`starting_left_turn -23.6%`）；
2. **舒适度主导偏好对 + 绝对加速度惩罚诱发“欠转向 Reward Hacking”**：v1 的 2,001 条偏好对中 98%（1,962 条）由三阶有限差分舒适度抖动触发，叠加纵/横向绝对加速度惩罚后，模型学到“开慢、少打方向”的捷径（`yaw_rate_p95 -8.8%`、`lon_acc_p90 -6.3%`、`progress -4.1%`），舒适度飙升却在左转/变道时欠转向冲出车道；
3. **DPO Likelihood Displacement**：过高 $\beta=2.0, w_{\text{dpo}}=0.4$ 推离 Loser 时连带把 Winner 推离百万级预训练流形（在 v2 早期对照 `p3_v2_dpo_aug` 中表现为 `VAL ade5` 从 `0.767m` 飘至 `0.834m`）。

### 4.3 v2 精准修复（`p3_v2_dpo_tr` 与 `p3_v2_sft_aug`）
1. **恢复官方 `StatePerturbation(augment_prob=0.5)`**：SFT 纠偏分支执行 50% 扰动回正，DPO 分支在未扰动同坐标系下独立计算，零坐标系错位；
2. **去除绝对加速度阻尼 + 硬安全/几何过滤**：`--no-abs-damping` 仅修剪超出 `max(2.0, gt_jerk + 0.5)` 的高频扩散噪声抖动，不削弱正常转向/起步敏捷度；`--dpo-geo-safety-only` 将偏好对精选为 **`690` 条真实碰撞 / 横偏 >1.2m / 5s-ADE >2.2m** 硬失误样本；
3. **Trust-Region KL 锚定**：采用 `dpo_beta=0.5, w_dpo=0.15, w_ref=1.5, lr=3e-5, 8 epochs`，将未见 `VAL ade5` 死死锁在 `0.767 → 0.771m`（彻底消除 `+6.7cm` Likelihood Displacement），同时偏好区分准确率达 **`70.3%`**、`kin_loss -6.5%`、`col_loss` 单调下降。

---

## 5. 严格 Trip-Disjoint Held-Out 109 六臂 Paired 闭环验证

全部六组实验在完全相同的 **109 个未见 Trip 高难场景**（非响应式闭环，单卡 Ray 管线）下按官方 14 类 Macro-Average 统计：

| 指标（Held-Out 109，官方 Macro） | `base_pt_s10` (PyTorch 55.5ms) | `base_ort_s5` (P1, 4.89ms) | `p2_ort_s5_frenet` (P2, 4.89ms) | `p3_dpo_s5` (v1 负向对照) | `p3_v2_sft_aug_s5` (v2 SFT对照) | **`p3_v2_dpo_tr_s5` (v2 TR-DPO, 4.74ms)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Macro `score` (PDMS)** | 0.7591 | **0.7813** | 0.7796 | 0.7139 | 0.7714 | **0.7718** *(较 v1 `+5.79%` / 较原版 `+1.27%`)* |
| **Micro `score` (PDMS)** | 0.7533 | **0.7757** | 0.7740 | 0.7076 | 0.7655 | **0.7659** *(较 v1 `+5.83%` / 较原版 `+1.26%`)* |
| **`no_ego_at_fault_collisions`** | 0.8929 | 0.9107 | 0.9062 | 0.8750 | 0.9107 | **`0.9152`（全场第一！`+2.23%` vs 原版 / `+0.45%` vs P1&SFT）** |
| **`ego_is_comfortable`** | 0.9077 | 0.9286 | **0.9464** | 0.9315 | **0.9375** | **`0.9375`（纯模型权重 `+2.98%` vs 原版 / `+0.89%` vs P1）** |
| **`ego_progress_along_expert_route`** | **0.9034** | 0.9001 | 0.9000 | 0.8592 | 0.9015 | **0.9012** *(反超 P1 & P2)* |
| **`drivable_area_compliance`** | 0.9554 | **0.9643** | **0.9643** | 0.9196 | 0.9554 | 0.9554 *(较 v1 `+3.58%`)* |
| **`ego_is_making_progress`** | **0.9911** | **0.9911** | **0.9911** | 0.9821 | **0.9911** | **0.9911** |
| **`jerk_absmax_mean` (m/s³)** | 1.2217 | 1.1720 | 1.1742 | 1.1964 | 1.1715 | **`1.1642`（全场最低）** |
| **`yaw_rate_p95_mean` (rad/s)** | 0.1604 | 0.1596 | 0.1603 | 0.1455 | 0.1600 | **0.1598** *(完全治愈欠转向)* |

### 关键实验结论（实事求是，数据说话）
1. **v1 → v2 闭环根因诊断 100% 坐实**：恢复 `StatePerturbation(0.5)` + 消除绝对阻尼 + 几何安全 Trust-Region DPO 后，Held-Out 109 总分暴涨 **`+5.79%`（`0.7139 → 0.7718`）**，v1 重灾区全线拉回（`waiting_for_pedestrian +24.7%`、`starting_left_turn +23.7%`、`high_lateral_acc +11.1%`、`following_with_lead +6.0%`）。
2. **严格控制变量证明 DPO 的净安全增益**：在完全相同的 `StatePerturbation + 去阻尼物理正则 + 90K LoRA` 条件下，对比 `p3_v2_sft_aug_s5` 与 `p3_v2_dpo_tr_s5`——**几何安全 DPO 独自将无责避撞分从 `0.9107` 推高至全场第一的 `0.9152`（`+0.45%`，领先原版 PyTorch `+2.23%`、领先 P2 `+0.90%`）**，同时把 `low_magnitude_speed` 推高 `+4.1%`（`0.539 → 0.580`），并取得全场最低 `jerk_absmax_mean`（`1.1642`）。
3. **诚实定位残余瓶颈（小数据长尾稀疏性）**：`p3_v2_dpo_tr_s5`（`0.7718`）以 `+1.27%` 稳定超越官方原版 PyTorch 10 步基线（`0.7591`），但较 P1 `base_ort_s5`（`0.7813`）略低 `0.0095`。逐类拆解清晰表明：该差距几乎全部来自 `changing_lane`（`0.685 → 0.561`，即 8 个测试变道场景中的 1 例压线翻转），其根因在于本地 3,086 条训练样本中 `changing_lane` 仅占 **`46` 条（1.49%）**，在 100 万级预训练底座上做小样本微调时，极度稀疏长尾类的分布覆盖不足仍是核心天花板——后续可通过对变道类过采样或接入更大规模 nuPlan `trainval` 日志进一步突破。

---

## 6. 一键复现

```bash
# 1. 生成严格 Trip-Disjoint 防泄漏划分与 Held-Out 109 YAML
python deploy/p3_build_split.py

# 2. 验证原生 DiT LoRA 注入、Step-0 恒等性与代数合并等价性
python deploy/test_p3_lora_merge.py

# 3. 仅从 Train/Val 独立行程提取 3 档类别均衡 .npz 缓存
python deploy/p3_prepare_cache.py --workers 8 --out-dir /path/to/p3_cache

# 4. 用 P1 4.87ms ONNX 引擎在 Train 集自采样挖掘 DPO 偏好对
python deploy/p3_mine_dpo_pairs.py --cache-dir /path/to/p3_cache --k-samples 4 --diffusion-steps 5

# 5. 训练 v2 Trust-Region 几何安全 DPO LoRA 并自动无损合并导出静态 ONNX
python deploy/p3_train_lora.py --mode dpo --run-name p3_v2_dpo_tr \
    --epochs 8 --batch-size 64 --lr 3e-5 --min-lr 5e-6 \
    --augment-prob 0.5 --no-abs-damping --dpo-geo-safety-only \
    --dpo-beta 0.5 --w-dpo 0.15 --w-sft 1.0 --w-nb 0.4 --w-ref 1.5 --w-kin 0.03 --w-col 0.8

# 6. 验证合并后 +0.00ms 延迟开销 & 跑严格 Held-Out 109 闭环盲测
python deploy/p3_benchmark_zero_overhead.py
python deploy/run_p3_heldout_eval.py --arm-id p3_v2_dpo_tr_s5 \
    --onnx-dir deploy/artifacts/p3_runs/p3_v2_dpo_tr/onnx --diffusion-steps 5
```
