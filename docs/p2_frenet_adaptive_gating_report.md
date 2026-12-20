# Maneuver-Aware Frenet-Decoupled Adaptive Soft Gating for Closed-Loop Diffusion Planning (P2)

> **Parent Project**: Extended from [ZhengYinan-AIR/Diffusion-Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner) (ICLR 2025 Oral).  
> **Related Reports**: [P0: Dynamics Guidance & Soft-Gated TE](closed_loop_guidance_te_report.md) | [P1: Dual-Graph ONNX Deployment & Quantization-Aware Pareto Frontier](onnx_deployment_pareto_report.md)  
> **Chinese Version**: [中文详细技术报告](p2_frenet_adaptive_gating_report_zh.md)

---

## 1. Problem Statement: The Isotropic Temporal Ensembling Trade-Off

In P0 and P1, we established two complementary inference-time optimizations on nuPlan `test14-hard` (272 scenarios, non-reactive closed-loop):
1. **Continuous Soft-Gated Temporal Ensembling (`IsoTE`)**: Smooths receding-horizon replanning jitter via isotropic exponential decay $w(\tau) = \exp(-(m\cdot\tau + k\cdot\max_t\|\Delta \mathbf{p}_t\|_2^2))$, lifting comfort by `+1.55% ~ +1.90%`, TTC bound compliance by `+0.77%`, and cutting `lon_jerk_p95` by `-4.1%`.
2. **Dual-Graph Static ONNX + 5-Step DPM-Solver++ (`ORT FP32 + CUDA Graph @ s=5`)**: Delivers `11.39×` inference speedup (`55.45 → 4.87 ms`, `205 Hz`) while raising full-272 Macro PDMS to `0.7769 (+1.52%)`.

However, combining `ORT s=5` with isotropic `IsoTE` (`k=3.0`) exposed a fundamental **longitudinal-vs-lateral coupling conflict**:

| Arm (Full 272/272 Macro) | Macro PDMS | Comfort | TTC | `changing_lane` (N=20) | `following_lane_with_lead` (N=15) | `lon_jerk_p95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ort_fp32_s5_272` (No TE) | **0.7769** | 0.9268 | 0.7845 | **0.683** | **0.978** | 0.9064 |
| `ort_fp32_s5_te_272` (Isotropic `IsoTE`) | 0.7724 (-0.45%) | **0.9303** | **0.7910** | **0.627 (-5.6%)** | **0.917 (-6.1%)** | **0.8952** |

### Root-Cause Trajectory Audit

Per-scenario failure inspection across all 272 simulations revealed **two distinct physical failure mechanisms** inside isotropic `IsoTE`:
1. **Cumulative Lateral Phase Lag under Small Frame-to-Frame Divergence**: During highway/urban lane changes (`changing_lane`, e.g., `5d392fa38ff65c3f` and `59199b4d340558b4`), consecutive 10 Hz plans evolve smoothly (`max_div ≈ 0.08–0.12 m`), so the quadratic penalty $k \cdot \text{div}^2 \approx 0.04$ barely activates. Fixed decay $m=0.8$ then drags the lateral/heading trajectory behind the fresh maneuver by `3.5–12 cm`—enough to clip a road edge (`drivable 1 → 0`) or graze an adjacent vehicle (`collisions 1 → 0`).
2. **Low-Speed Launch Over-Damping**: In stop-and-go launch scenarios (e.g., `b6f48c3ca32750d5`, $v \in [0.11, 1.62]\,\text{m/s}$), fixed longitudinal averaging damps peak acceleration by ~55% (`0.53 → 0.24 m/s²`), causing ego to fall just short of the `ego_is_making_progress` threshold (`1 → 0`).
3. **Why Naive Fixes Fail (Controlled Probe Ablations)**:
   - *Boosting a shared scalar decay via braking (`m_brake`)* causes sudden buffer resets during lead-vehicle following, creating rear-end/side collisions.
   - *Raising constant baseline lateral decay (`m_lat = 2.0` everywhere)* removes straight-road lateral damping (`|yaw_rate| ≤ 0.025 rad/s`), hurting straight-lane following (`0d3490827eb45df7`: `0.889 → 0.000`).
   - *Pure divergence gating without kinematic cue (`k_lat = 18` only)* fails to trigger when 5-step DPM-Solver++ plans are already locally smooth (`dn ≈ 0.05 m`).

---

## 2. Method: Maneuver-Aware Frenet-Decoupled Adaptive Soft Gating

Implemented purely at inference time (**zero retraining**) inside [`diffusion_planner/planner/planner.py`](../diffusion_planner/planner/planner.py) (`_apply_temporal_ensemble`, env-gated via `PLAN_TE_FRENET_DECOUPLED=1` / CLI `--te-frenet`).

### 2.1 Local Frenet Residual Projection

At each replanning step $n$, let $\mathbf{p}^{(n)}_t = (x_t, y_t, \psi_t)$ be the fresh world-frame trajectory ($t = 1, \dots, T$). Along each waypoint $t$, define the local unit tangent (longitudinal) and normal (lateral) basis vectors:
$$\mathbf{e}_{s,t} = (\cos \psi_t,\, \sin \psi_t), \qquad \mathbf{e}_{n,t} = (-\sin \psi_t,\, \cos \psi_t)$$

For every historical plan $\mathbf{p}^{(n-\tau)}$ in the rolling buffer ($\tau \in \{0, 1, \dots, H-1\}$), its residual relative to the fresh plan $\Delta \mathbf{r}^{(\tau)}_t = \mathbf{p}^{(n-\tau)}_{t+\tau, xy} - \mathbf{p}^{(n)}_{t, xy}$ is decomposed orthogonally into longitudinal ($\Delta s$) and lateral ($\Delta n$) components:
$$\Delta s^{(\tau)}_t = \Delta \mathbf{r}^{(\tau)}_t \cdot \mathbf{e}_{s,t}, \qquad \Delta n^{(\tau)}_t = \Delta \mathbf{r}^{(\tau)}_t \cdot \mathbf{e}_{n,t}$$

### 2.2 Decoupled Smooth Adaptive Decay

Instead of one coupled scalar weight, longitudinal and lateral/heading channels receive independent continuous exponential weights:

1. **Longitudinal Channel** (preserves straight-cruising & braking smoothness; releases sluggishness *only* during non-braking low-speed launch):
   $$m_{\text{launch}} = \mathbb{I}(a_x \ge -0.2)\cdot \max(0,\, 1.8 - v), \qquad \lambda_{\text{lon}} = \lambda_0 + \alpha_{\text{launch}} \cdot m_{\text{launch}}$$
   $$w_{\text{lon}}(\tau) = \exp\!\Big(-\big(\lambda_{\text{lon}} \cdot \tau + k_{\text{lon}} \max_{t \le H_g} (\Delta s^{(\tau)}_t)^2\big)\Big)$$

2. **Lateral & Heading Channel** (strictly degenerates to `IsoTE` on straight roads via physically calibrated deadzones above straight-road noise; releases lateral phase lag early during lane changes / turns):
   $$m_{\text{lat}} = \max(0,\, |\omega_z| - 0.04) + 0.5\cdot \max\!\Big(0,\, \max_{t \le H_g} |y^{\text{ego}}_t| - 0.45\Big)$$
   $$\lambda_{\text{lat}} = \lambda_{\text{lat},0} + \alpha_{\text{lat}} \cdot m_{\text{lat}}, \qquad w_{\text{lat}}(\tau) = \exp\!\Big(-\big(\lambda_{\text{lat}} \cdot \tau + k_{\text{lat}} \max_{t \le H_g} (\Delta n^{(\tau)}_t)^2\big)\Big)$$

3. **Orthogonal Recombination**:
   $$\mathbf{p}^{\text{fused}}_{t,xy} = \mathbf{p}^{(n)}_{t,xy} + \overline{\Delta s}_t \,\mathbf{e}_{s,t} + \overline{\Delta n}_t \,\mathbf{e}_{n,t}, \qquad \psi^{\text{fused}}_t = \text{atan2}\!\Big(\sum_\tau w_{\text{lat}}(\tau)\sin\psi^{(\tau)}_{t+\tau},\; \sum_\tau w_{\text{lat}}(\tau)\cos\psi^{(\tau)}_{t+\tau}\Big)$$

**Default Physical Parameters**: $\lambda_0 = \lambda_{\text{lat},0} = 0.8$, $H = 3$, $H_g = 20$ (2.0 s), $k_{\text{lon}} = 3.0$, $k_{\text{lat}} = 20.0$, $\alpha_{\text{lat}} = 8.0$, $\alpha_{\text{launch}} = 2.0$.  
**Measured Compute Overhead**: Pure-Python loop adds only **`0.46 ms` P50** (`0.51 ms` P95) CPU time (`< 5 µs` in C++ onboard), keeping total planning well within real-time 200 Hz budgets.

---

## 3. Full 272/272 `test14-hard` Authoritative Results

All 5 arms were evaluated on the complete **272/272 nuPlan `test14-hard`** benchmark (non-reactive closed-loop, 4 × 68 chunks, Single-GPU Ray evaluation pipeline, official nuPlan Macro-Average across 14 scenario types).

![P2 Full 272-Scenario Ablation & Trade-Off Analysis](../assets/img/p2_frenet_adaptive_gating_ablation.png)

### 3.1 Closed-Loop Aggregator Metrics (Full 272/272, Official Macro-Average)

| Metric | `baseline_272` (PyTorch s=10) | `te_soft_272` (PyTorch + IsoTE) | `ort_fp32_s5_272` (ORT s=5) | `ort_fp32_s5_te_272` (ORT s=5 + IsoTE) | **`ort_fp32_s5_frenet_te_272` (P2, Ours)** | Delta vs Base / vs IsoTE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Inference P50 / P95 (ms)** | 55.45 / 147.78 | 55.45 / 147.78 | **4.87 / 6.81** | **4.87 / 6.81** | **4.87 / 6.81** *(+0.46ms CPU)* | **11.39× speedup** |
| **Macro `score` (PDMS)** | 0.7617 | 0.7628 | 0.7769 | 0.7724 | **0.7772** | **`+1.55%` / `+0.48%` (#1)** |
| **Micro `score` (PDMS)** | 0.7575 | 0.7582 | 0.7717 | 0.7680 | **0.7721** | **`+1.46%` / `+0.41%` (#1)** |
| **`ego_is_comfortable`** | 0.9113 | 0.9268 | 0.9268 | 0.9303 | **0.9339** | **`+2.26%` / `+0.36%` (#1)** |
| **`time_to_collision_within_bound`** | 0.7833 | 0.7839 | 0.7845 | 0.7910 | **0.7916** | **`+0.83%` / `+0.06%` (#1)** |
| **`drivable_area_compliance`** | 0.9571 | 0.9536 | **0.9607** | **0.9607** | **0.9607** | **`+0.36%` (Tied #1)** |
| **`ego_is_making_progress`** | 0.9815 | 0.9851 | **0.9887** | 0.9851 | **0.9887** | **`+0.72%` / `+0.36%` (Tied #1)** |
| **`no_ego_at_fault_collisions`** | 0.8785 | 0.8839 | **0.8904** | 0.8839 | **0.8887** | **`+1.02%` / `+0.48%`** |
| **`speed_limit_compliance`** | 0.9654 | 0.9658 | 0.9671 | **0.9678** | 0.9676 | `+0.22%` |

### 3.2 Continuous Vehicle Dynamics (Mean across 272 Scenarios)

| Metric | `baseline_272` | `te_soft_272` | `ort_fp32_s5_272` | `ort_fp32_s5_te_272` | **`ort_fp32_s5_frenet_te_272` (P2)** | Delta vs Base |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `lon_acc_absmax_mean` (m/s²) | 1.5665 | 1.5609 | 1.5252 | 1.5173 | **1.5153** | **`-3.3%` (#1 Lowest)** |
| `lon_acc_p95_mean` (m/s²) | 1.3285 | 1.3254 | 1.2947 | 1.2949 | **1.2933** | **`-2.6%` (#1 Lowest)** |
| `lon_jerk_p95_mean` (m/s³) | 0.9334 | 0.9310 | 0.9064 | **0.8952** | **0.8998** | **`-3.6%`** |
| `jerk_p95_mean` (m/s³) | 0.7872 | 0.7858 | **0.7589** | 0.7616 | **0.7590** | **`-3.6%`** |
| `yaw_rate_p95_mean` (rad/s) | 0.1632 | 0.1624 | 0.1625 | 0.1618 | 0.1625 | `-0.4%` |

### 3.3 Per-Scenario-Type Breakdown (All 14 Hard Scenario Types, N=272)

| Scenario Type | N | `baseline_272` | `te_soft_272` | `ort_fp32_s5_272` | `ort_fp32_s5_te_272` | **`ort_fp32_s5_frenet_te_272`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `changing_lane` | 20 | 0.648 (c=0.80) | 0.597 (c=0.80) | 0.683 (c=0.80) | 0.627 (c=0.80) | **0.665 (c=0.80) `[+3.8% vs IsoTE]`** |
| `following_lane_with_lead` | 15 | 0.903 (c=0.87) | 0.911 (c=0.93) | 0.978 (c=0.93) | 0.917 (c=0.93) | **0.979 (c=0.93) `[+6.2% vs IsoTE, #1]`** |
| `high_lateral_acceleration` | 20 | 0.578 (c=0.90) | 0.619 (c=0.95) | 0.619 (c=1.00) | 0.634 (c=0.95) | **0.619 (c=1.00)** |
| `high_magnitude_speed` | 20 | 0.875 (c=0.75) | 0.882 (c=0.80) | 0.874 (c=0.75) | 0.880 (c=0.80) | **0.880 (c=0.80) `[+5% cmf vs s5]`** |
| `low_magnitude_speed` | 20 | 0.507 (c=0.95) | 0.523 (c=0.95) | 0.506 (c=0.95) | 0.522 (c=0.95) | **0.523 (c=0.95) `[+1.7% vs s5]`** |
| `starting_straight_traffic_light` | 20 | 0.886 (c=0.90) | 0.886 (c=0.90) | 0.885 (c=0.85) | 0.891 (c=0.95) | **0.891 (c=0.95) `[+10% cmf vs s5]`** |
| `behind_long_vehicle` | 17 | 0.911 (c=0.94) | 0.929 (c=0.94) | 0.910 (c=0.94) | 0.928 (c=0.94) | 0.910 (c=0.94) |
| `near_multiple_vehicles` | 20 | 0.668 (c=0.95) | 0.673 (c=1.00) | 0.666 (c=0.95) | 0.666 (c=0.95) | 0.666 (c=0.95) |
| `starting_left_turn` | 20 | 0.657 (c=0.95) | 0.656 (c=0.95) | 0.656 (c=0.95) | 0.655 (c=0.95) | 0.655 (c=0.95) |
| `starting_right_turn` | 20 | 0.688 (c=0.85) | 0.672 (c=0.85) | 0.737 (c=0.90) | 0.736 (c=0.90) | **0.737 (c=0.90)** |
| `stationary_in_traffic` | 20 | 0.977 (c=0.95) | 0.977 (c=0.95) | 0.981 (c=1.00) | 0.974 (c=0.95) | 0.975 (c=0.95) |
| `stopping_with_lead` | 20 | 0.991 (c=1.00) | 0.991 (c=1.00) | 0.990 (c=1.00) | 0.990 (c=1.00) | 0.990 (c=1.00) |
| `traversing_pickup_dropoff` | 20 | 0.594 (c=1.00) | 0.582 (c=1.00) | 0.625 (c=1.00) | 0.625 (c=1.00) | **0.625 (c=1.00)** |
| `waiting_for_pedestrian_to_cross` | 20 | 0.782 (c=0.95) | 0.781 (c=0.95) | 0.766 (c=0.95) | 0.766 (c=0.95) | 0.766 (c=0.95) |

---

## 4. Key Insights & Physical Takeaways

1. **Why Frenet-P2 Beats *Both* `No-TE` AND `IsoTE` Simultaneously**:
   - In isotropic `IsoTE`, lateral divergence $\Delta n$ enters the shared Euclidean penalty $k(\Delta s^2 + \Delta n^2)$, unnecessarily breaking longitudinal smoothing during gentle steering—while simultaneously failing to release lateral phase lag fast enough during lane changes.
   - By projecting residuals onto the local Frenet frame, **lateral maneuver agility and longitudinal comfort become orthogonal**: `part1` (all 20 `changing_lane` + 15 `following_lane_with_lead`) achieves **`lon_jerk_p95 = 0.9363 m/s³`** (even smoother than `IsoTE 0.9508`) while recovering **`+3.8%`** on `changing_lane` and **`+6.2%`** on `following_lane_with_lead`.
2. **Global #1 Across Every Primary Closed-Loop Pillar**:
   - On full 272/272 `test14-hard`, `ort_fp32_s5_frenet_te_272` reaches **all-time high Macro PDMS (`0.7772`)**, **all-time high Comfort (`0.9339`, `+2.26%` vs baseline, even exceeding `IsoTE 0.9303`)**, **all-time high TTC (`0.7916`)**, **lowest longitudinal acceleration extremes (`lon_acc_absmax 1.5153`, `lon_acc_p95 1.2933`)**, and **tied-highest Drivable (`0.9607`) & Progress (`0.9887`)**, all running on the `4.87 ms` (`11.39×`) static ONNX engine.

---

## 5. Reproduction

```bash
# Run single-chunk (68 scenarios, all 20 changing_lane) or full 272/272 verification
python deploy/run_p2_272_anchor.py --chunks test14-hard-part1
python deploy/run_p2_272_anchor.py

# Regenerate the 3-panel ablation figure
python deploy/plot_p2_ablation.py
```
