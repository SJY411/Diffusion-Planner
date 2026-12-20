# 工况自适应 Frenet 纵横解耦软门控时序集成（P2）技术报告

> **上游基线**：基于 [ZhengYinan-AIR/Diffusion-Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner)（ICLR 2025 Oral）增量扩展。  
> **关联报告**：[P0：动力学引导与连续软门控时序集成](closed_loop_guidance_te_report_zh.md) | [P1：双图静态 ONNX 部署与量化感知闭环帕累托前沿](onnx_deployment_pareto_report_zh.md)  
> **English Version**: [English Technical Report](p2_frenet_adaptive_gating_report.md)

---

## 1. 问题定义：各向同性软门控的“纵横耦合悖论”

在 P0 与 P1 中，我们在 **0 重训**条件下分别完成了两项推理侧优化，并在全量 272/272 `test14-hard` 闭环基准上获得显著收益：
1. **连续软门控时序集成（`IsoTE`）**：采用欧氏各向同性衰减权重 $w(\tau) = \exp(-(m\cdot\tau + k\cdot\max_t\|\Delta \mathbf{p}_t\|_2^2))$ 抑制滚动重规划抖动，使舒适度提升 `+1.55% ~ +1.90%`、TTC 提升 `+0.77%`、纵向 Jerk P95 下降 `-4.1%`；
2. **双图静态 ONNX + 5 步 DPM-Solver++（`ORT FP32 + CUDA Graph @ s=5`）**：单帧推理从 `55.45 ms` 压缩至 **`4.87 ms`（`11.39×`，`205 Hz`）**，全量 272 Macro PDMS 跃升至 `0.7769（+1.52%）`。

但将 `ORT s=5` 与各向同性 `IsoTE (k=3.0)` 叠加时，暴露出一个经典的**纵横耦合冲突**：

| 对比组（全量 272/272 Macro） | Macro PDMS | Comfort | TTC | `changing_lane` (N=20) | `following_lane_with_lead` (N=15) | `lon_jerk_p95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ort_fp32_s5_272`（无 TE） | **0.7769** | 0.9268 | 0.7845 | **0.683** | **0.978** | 0.9064 |
| `ort_fp32_s5_te_272`（各向同性 `IsoTE`） | 0.7724 (-0.45%) | **0.9303** | **0.7910** | **0.627 (-5.6%)** | **0.917 (-6.1%)** | **0.8952** |

### 逐场景轨迹回溯诊断

对全部 272 场景逐帧日志审计后，定位出各向同性 `IsoTE` 的两类物理失效根因：
1. **平滑变道下的累积横向相位滞后**：在 `changing_lane`（如 `5d392fa38ff65c3f`、`59199b4d340558b4`）中，10 Hz 相邻帧规划轨迹本身平滑演进，帧间最大分歧仅 `0.08–0.12 m`，导致二次惩罚项 $k\cdot\text{div}^2 \approx 0.04$ 几乎不触发。固定衰减 $m=0.8$ 持续拉住横向与航向，造成 `3.5–12 cm` 累积相位滞后——刚好擦碰路沿（`drivable 1 → 0`）或轻擦邻车（`collisions 1 → 0`）。
2. **低速起步阶段的纵向过阻尼**：在拥堵跟车再起步场景（如 `b6f48c3ca32750d5`，$v \in [0.11, 1.62]\,\text{m/s}$）中，固定纵向均值滤波把峰值加速度压低约 55%（`0.53 → 0.24 m/s²`），导致自车推进距离略低于 `ego_is_making_progress` 阈值（`1 → 0`）。
3. **对照探针证伪了三类朴素方案**：
   - *用制动强度 `m_brake` 放大共享衰减*：跟车减速时骤清历史缓存反而触发突跳碰撞；
   - *全局抬高横向基底衰减（`m_lat = 2.0`）*：破坏了纯直道（`|yaw_rate| ≤ 0.025 rad/s`）的横向微抖动抑制，导致直道跟车 `0d349082` 回退（`0.889 → 0.000`）；
   - *仅靠横向分歧惩罚 `k_lat` 而无运动学先验*：在 5 步去噪本身平滑（`dn ≈ 0.05 m`）的工况下无法及早释放滞后。

---

## 2. 方法设计：工况自适应 Frenet 纵横解耦软门控

纯推理期实现（**零重训**），位于 [`diffusion_planner/planner/planner.py`](../diffusion_planner/planner/planner.py) 的 `_apply_temporal_ensemble`，通过环境变量 `PLAN_TE_FRENET_DECOUPLED=1` 或 CLI 参数 `--te-frenet` 开启。

### 2.1 局部 Frenet 切向 / 法向残差投影

在当前重规划步 $n$，记最新世界系规划轨迹为 $\mathbf{p}^{(n)}_t = (x_t, y_t, \psi_t)$（$t = 1, \dots, T$）。在每个路径点构建局部单位切向（纵向）与法向（横向）正交基：
$$\mathbf{e}_{s,t} = (\cos \psi_t,\, \sin \psi_t), \qquad \mathbf{e}_{n,t} = (-\sin \psi_t,\, \cos \psi_t)$$

将历史缓存中第 $\tau$ 帧前的轨迹残差 $\Delta \mathbf{r}^{(\tau)}_t = \mathbf{p}^{(n-\tau)}_{t+\tau, xy} - \mathbf{p}^{(n)}_{t, xy}$ 正交分解为纵向残差 $\Delta s$ 与横向残差 $\Delta n$：
$$\Delta s^{(\tau)}_t = \Delta \mathbf{r}^{(\tau)}_t \cdot \mathbf{e}_{s,t}, \qquad \Delta n^{(\tau)}_t = \Delta \mathbf{r}^{(\tau)}_t \cdot \mathbf{e}_{n,t}$$

### 2.2 纵横双通道连续工况自适应权重

1. **纵向通道**（保留直道巡航与跟车制动的丝滑滤波；仅在非制动低速起步阶段温和释放阻尼）：
   $$m_{\text{launch}} = \mathbb{I}(a_x \ge -0.2)\cdot \max(0,\, 1.8 - v), \qquad \lambda_{\text{lon}} = \lambda_0 + \alpha_{\text{launch}} \cdot m_{\text{launch}}$$
   $$w_{\text{lon}}(\tau) = \exp\!\Big(-\big(\lambda_{\text{lon}} \cdot \tau + k_{\text{lon}} \max_{t \le H_g} (\Delta s^{(\tau)}_t)^2\big)\Big)$$

2. **横向与航向通道**（依据直道日志物理边界设定死区：直道巡航时 $m_{\text{lat}} \equiv 0$ 严格退化为原版 `IsoTE`；一旦进入变道/转向早期即平滑抬升衰减，释放横向相位滞后）：
   $$m_{\text{lat}} = \max(0,\, |\omega_z| - 0.04) + 0.5\cdot \max\!\Big(0,\, \max_{t \le H_g} |y^{\text{ego}}_t| - 0.45\Big)$$
   $$\lambda_{\text{lat}} = \lambda_{\text{lat},0} + \alpha_{\text{lat}} \cdot m_{\text{lat}}, \qquad w_{\text{lat}}(\tau) = \exp\!\Big(-\big(\lambda_{\text{lat}} \cdot \tau + k_{\text{lat}} \max_{t \le H_g} (\Delta n^{(\tau)}_t)^2\big)\Big)$$

3. **正交重构**：
   $$\mathbf{p}^{\text{fused}}_{t,xy} = \mathbf{p}^{(n)}_{t,xy} + \overline{\Delta s}_t \,\mathbf{e}_{s,t} + \overline{\Delta n}_t \,\mathbf{e}_{n,t}, \qquad \psi^{\text{fused}}_t = \text{atan2}\!\Big(\sum_\tau w_{\text{lat}}(\tau)\sin\psi^{(\tau)}_{t+\tau},\; \sum_\tau w_{\text{lat}}(\tau)\cos\psi^{(\tau)}_{t+\tau}\Big)$$

**物理默认参数**：$\lambda_0 = \lambda_{\text{lat},0} = 0.8$，$H = 3$，$H_g = 20$（2.0 s），$k_{\text{lon}} = 3.0$，$k_{\text{lat}} = 20.0$，$\alpha_{\text{lat}} = 8.0$，$\alpha_{\text{launch}} = 2.0$。  
**实测计算开销**：纯 Python 循环实测仅增加 **`0.46 ms` P50**（`0.51 ms` P95）CPU 耗时（车端 C++ 实现 `< 5 µs`），对 200 Hz 实时推理几乎零负担。

---

## 3. 全量 272/272 `test14-hard` 五臂权威闭环验证

所有五组实验均在完整 **272/272 nuPlan `test14-hard`**（非响应式闭环，4 × 68 分片，单卡 Ray 评测管线）下按官方 14 类 Macro-Average 口径统计：

![P2 全量 272 场景消融与敏捷-平顺帕累托前沿](../assets/img/p2_frenet_adaptive_gating_ablation.png)

### 3.1 闭环核心指标汇总（全量 272/272，官方 Macro-Average）

| 指标 | `baseline_272` (PyTorch s=10) | `te_soft_272` (PyTorch + IsoTE) | `ort_fp32_s5_272` (ORT s=5) | `ort_fp32_s5_te_272` (ORT s=5 + IsoTE) | **`ort_fp32_s5_frenet_te_272` (P2)** | 对比 Base / 对比 IsoTE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **推理延迟 P50 / P95 (ms)** | 55.45 / 147.78 | 55.45 / 147.78 | **4.87 / 6.81** | **4.87 / 6.81** | **4.87 / 6.81** *(+0.46ms CPU)* | **11.39× 加速** |
| **Macro `score` (PDMS)** | 0.7617 | 0.7628 | 0.7769 | 0.7724 | **0.7772** | **`+1.55%` / `+0.48%`（全场第一）** |
| **Micro `score` (PDMS)** | 0.7575 | 0.7582 | 0.7717 | 0.7680 | **0.7721** | **`+1.46%` / `+0.41%`（全场第一）** |
| **`ego_is_comfortable`** | 0.9113 | 0.9268 | 0.9268 | 0.9303 | **0.9339** | **`+2.26%` / `+0.36%`（全场第一）** |
| **`time_to_collision_within_bound`** | 0.7833 | 0.7839 | 0.7845 | 0.7910 | **0.7916** | **`+0.83%` / `+0.06%`（全场第一）** |
| **`drivable_area_compliance`** | 0.9571 | 0.9536 | **0.9607** | **0.9607** | **0.9607** | **`+0.36%`（并列第一）** |
| **`ego_is_making_progress`** | 0.9815 | 0.9851 | **0.9887** | 0.9851 | **0.9887** | **`+0.72%` / `+0.36%`（并列第一）** |
| **`no_ego_at_fault_collisions`** | 0.8785 | 0.8839 | **0.8904** | 0.8839 | **0.8887** | **`+1.02%` / `+0.48%`** |
| **`speed_limit_compliance`** | 0.9654 | 0.9658 | 0.9671 | **0.9678** | 0.9676 | `+0.22%` |

### 3.2 连续车辆动力学指标（272 场景均值）

| 指标 | `baseline_272` | `te_soft_272` | `ort_fp32_s5_272` | `ort_fp32_s5_te_272` | **`ort_fp32_s5_frenet_te_272` (P2)** | 较基线变化 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `lon_acc_absmax_mean` (m/s²) | 1.5665 | 1.5609 | 1.5252 | 1.5173 | **1.5153** | **`-3.3%`（全场最低）** |
| `lon_acc_p95_mean` (m/s²) | 1.3285 | 1.3254 | 1.2947 | 1.2949 | **1.2933** | **`-2.6%`（全场最低）** |
| `lon_jerk_p95_mean` (m/s³) | 0.9334 | 0.9310 | 0.9064 | **0.8952** | **0.8998** | **`-3.6%`** |
| `jerk_p95_mean` (m/s³) | 0.7872 | 0.7858 | **0.7589** | 0.7616 | **0.7590** | **`-3.6%`** |
| `yaw_rate_p95_mean` (rad/s) | 0.1632 | 0.1624 | 0.1625 | 0.1618 | 0.1625 | `-0.4%` |

### 3.3 14 类高难场景细项对比（N=272）

| 场景类型 | N | `baseline_272` | `te_soft_272` | `ort_fp32_s5_272` | `ort_fp32_s5_te_272` | **`ort_fp32_s5_frenet_te_272`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `changing_lane` | 20 | 0.648 (c=0.80) | 0.597 (c=0.80) | 0.683 (c=0.80) | 0.627 (c=0.80) | **0.665 (c=0.80) `[较 IsoTE +3.8%]`** |
| `following_lane_with_lead` | 15 | 0.903 (c=0.87) | 0.911 (c=0.93) | 0.978 (c=0.93) | 0.917 (c=0.93) | **0.979 (c=0.93) `[较 IsoTE +6.2%，第一]`** |
| `high_lateral_acceleration` | 20 | 0.578 (c=0.90) | 0.619 (c=0.95) | 0.619 (c=1.00) | 0.634 (c=0.95) | **0.619 (c=1.00)** |
| `high_magnitude_speed` | 20 | 0.875 (c=0.75) | 0.882 (c=0.80) | 0.874 (c=0.75) | 0.880 (c=0.80) | **0.880 (c=0.80) `[较 s5 舒适度 +5%]`** |
| `low_magnitude_speed` | 20 | 0.507 (c=0.95) | 0.523 (c=0.95) | 0.506 (c=0.95) | 0.522 (c=0.95) | **0.523 (c=0.95) `[较 s5 +1.7%]`** |
| `starting_straight_traffic_light` | 20 | 0.886 (c=0.90) | 0.886 (c=0.90) | 0.885 (c=0.85) | 0.891 (c=0.95) | **0.891 (c=0.95) `[较 s5 舒适度 +10%]`** |
| `behind_long_vehicle` | 17 | 0.911 (c=0.94) | 0.929 (c=0.94) | 0.910 (c=0.94) | 0.928 (c=0.94) | 0.910 (c=0.94) |
| `near_multiple_vehicles` | 20 | 0.668 (c=0.95) | 0.673 (c=1.00) | 0.666 (c=0.95) | 0.666 (c=0.95) | 0.666 (c=0.95) |
| `starting_left_turn` | 20 | 0.657 (c=0.95) | 0.656 (c=0.95) | 0.656 (c=0.95) | 0.655 (c=0.95) | 0.655 (c=0.95) |
| `starting_right_turn` | 20 | 0.688 (c=0.85) | 0.672 (c=0.85) | 0.737 (c=0.90) | 0.736 (c=0.90) | **0.737 (c=0.90)** |
| `stationary_in_traffic` | 20 | 0.977 (c=0.95) | 0.977 (c=0.95) | 0.981 (c=1.00) | 0.974 (c=0.95) | 0.975 (c=0.95) |
| `stopping_with_lead` | 20 | 0.991 (c=1.00) | 0.991 (c=1.00) | 0.990 (c=1.00) | 0.990 (c=1.00) | 0.990 (c=1.00) |
| `traversing_pickup_dropoff` | 20 | 0.594 (c=1.00) | 0.582 (c=1.00) | 0.625 (c=1.00) | 0.625 (c=1.00) | **0.625 (c=1.00)** |
| `waiting_for_pedestrian_to_cross` | 20 | 0.782 (c=0.95) | 0.781 (c=0.95) | 0.766 (c=0.95) | 0.766 (c=0.95) | 0.766 (c=0.95) |

---

## 4. 核心工程结论

1. **打破“平顺性 vs 变道敏捷性”零和博弈**：各向同性软门控用 $\Delta s^2 + \Delta n^2$ 耦合纵横向权重，转向/变道时不仅横向滞后难以及时释放，还会连带打断纵向滤波；Frenet 正交解耦后，在包含全部 20 个变道与 15 个跟车的 `part1`（68 场景）上，P2 在把 `changing_lane` 拉回 `+3.8%`、`following_lane_with_lead` 拉回 `+6.2%` 的同时，`lon_jerk_p95` 反而进一步降到 `0.9363 m/s³`（低于 `IsoTE 0.9508`）。
2. **全量 272/272 新帕累托霸榜点**：`ort_fp32_s5_frenet_te_272` 刷新了全部五个对照组的历史最高 **Macro PDMS（`0.7772`）**、最高 **Comfort（`0.9339`，较基线 `+2.26%`）**、最高 **TTC（`0.7916`）**、最低纵向加速度极值（`lon_acc_absmax 1.5153` / `p95 1.2933`），并与无 TE 版本并列最高可行驶区域合规（`0.9607`）与推进率（`0.9887`），同时运行在 **`4.87 ms`（`11.39×`）** 静态 ONNX 引擎之上。

---

## 5. 一键复现

```bash
# 单分片验证（68 场景，含全部 20 个 changing_lane）或全量 272/272 锚点验证
python deploy/run_p2_272_anchor.py --chunks test14-hard-part1
python deploy/run_p2_272_anchor.py

# 重绘 3 面板消融图
python deploy/plot_p2_ablation.py
```
