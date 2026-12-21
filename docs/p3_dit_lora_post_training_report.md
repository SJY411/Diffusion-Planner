# DiT Decoder Lightweight LoRA Post-Training, Zero-Overhead Static ONNX Merge & Strict Trip-Disjoint Held-Out Verification (P3)

> **Upstream Baseline**: Incremental extension of [ZhengYinan-AIR/Diffusion-Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner) (ICLR 2025 Oral).  
> **Related Reports**: [P0: Guidance & Soft-Gated TE](closed_loop_guidance_te_report.md) | [P1: Dual-Graph ONNX & Pareto Frontier](onnx_deployment_pareto_report.md) | [P2: Frenet-Decoupled Adaptive Gating](p2_frenet_adaptive_gating_report.md)  
> **中文版本**: [中文技术报告](p3_dit_lora_post_training_report_zh.md)

---

## 1. Objective & End-to-End Data-Model-Deployment Loop

While P0–P2 optimized closed-loop smoothness, real-time ONNX acceleration (`55.45 → 4.87 ms`, `11.39×`), and Frenet-decoupled temporal ensembling with frozen weights, **P3 introduces model-weight post-training** across a complete closed-loop pipeline:
1. **Strict Trip-Disjoint & DB-Disjoint Split**: 0 shared driving trips, 0 shared `.db` files, and 0 overlap with official pretraining (`nuplan_train.json`);
2. **P1-Accelerated Self-Rollout Preference Mining**: Reuses P1's `4.87 ms` static ONNX engine to sample 12,344 stochastic 5-step rollouts in `344.8 s`, mining authentic on-policy failure trajectories strictly inside Train trips;
3. **Native DiT Decoder LoRA (`90,144` params, `1.47%`) + Zero-Overhead Algebraic Merge**: Freezes `Encoder` and the hoisted `RouteEncoder` (bit-reusing P1's `encoder.onnx`) and folds LoRA weights directly back into standard `nn.Linear` and fused `nn.MultiheadAttention.in_proj_weight`, yielding an identical 726-node static `dit_denoiser.onnx` with **`+0.00 ms` latency overhead**;
4. **Controlled Closed-Loop Failure Diagnosis (v1 → v2)**: Exposes and resolves two canonical end-to-end post-training failure modes—**closed-loop covariate shift** from omitting `StatePerturbation` and **under-steering reward hacking + DPO likelihood displacement**—verified across **6 paired arms on 109 unseen Trip-Disjoint `test14-hard` scenarios**.

![P3 Training Dynamics, Held-Out 109 Six-Arm Comparison & Zero-Overhead ONNX Merge](../assets/img/p3_lora_dpo_training_and_heldout.png)

---

## 2. Anti-Leakage Trip-Disjoint Split (`deploy/p3_build_split.py`)

Auditing all 160 local nuPlan test logs (`58.75 GB`, `34.26 hrs`, `83` distinct driving trips across 4 cities) confirmed `0 / 160` overlap with `nuplan_train.json` and revealed heavy DB/Trip cross-sharing across the legacy `test14-hard-part1..4` shards. To eliminate same-log leakage, [`deploy/p3_build_split.py`](../deploy/p3_build_split.py) solves an exact 60/40 stratified **Trip-Disjoint** split across all 14 scenario types and 4 cities (`penalty = 0.000000`, locked in [`deploy/p3_split_manifest.json`](../deploy/p3_split_manifest.json)):

| Split | Trips | DBs | Duration | Role & Sample Count | Anti-Leakage Assertion |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Train** | 43 | 88 | 19.48 h | 3-tier class-balanced extraction (rare 5s / maneuver 10s / abundant 25s) → **`3,086`** samples | `0` shared trips, `0` shared DBs, `0` shared tokens |
| **Open-Loop Val** | 6 | 9 | 2.57 h | Full 14-type early stopping & diagnostics → **`492`** samples | Zero contact with Held-Out Test |
| **Held-Out Closed-Loop Test** | 34 | 63 | 12.22 h | **109 official `test14-hard` scenarios** (2 chunks `55+54`, exact 4-city & 14-type 60/40 coverage) | Paired evaluation against full-272 baselines |

---

## 3. Native DiT LoRA & Exact `+0.00 ms` Static ONNX Merge

Implemented in [`diffusion_planner/lora/dit_lora.py`](../diffusion_planner/lora/dit_lora.py) with zero external PEFT dependencies:
- **Frozen Backbone Aligned with P1**: Freezes `Encoder` + hoisted `RouteEncoder` (`0` trainable params), bit-reusing P1's `encoder.onnx`.
- **Fused Attention LoRA (`LoRAMultiheadAttention`)**: Injects independent low-rank adapters (`r=8, alpha=16`, zero-init $B=0$) into `Q/K/V` slices of `in_proj_weight` and `out_proj` across all 3 `DiTBlock` self-attention and cross-attention layers plus `FinalLayer.proj` (**`90,144` trainable params = `1.47%`**, `370.5 KB` adapter).
- **Exact Algebraic Fold & Latency Proof** ([`deploy/p3_benchmark_zero_overhead.py`](../deploy/p3_benchmark_zero_overhead.py)):

| Variant (`ORT FP32 IEEE + CUDA Graph @ s=5`) | `dit_denoiser.onnx` | Nodes | Dynamic Ops | Merge Diff | PT vs ORT Parity | P50 Latency / FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_ort_s5` (P1 Base) | `15.97 MB` | `726` | `0` | — | — | `4.890 ms` (`204.5 Hz`) |
| `p3_sft_r8_merged` | `15.97 MB` | `726` | `0` | `8.35e-7` | `2.53e-6` | `5.086 ms` (`196.6 Hz`) |
| **`p3_v2_dpo_tr_merged`** | **`15.97 MB`** | **`726`** | **`0`** | **`7.15e-7`** | **`6.79e-6`** | **`4.738 ms` (`211.1 Hz`, `+0.00 ms`)** |

---

## 4. Closed-Loop Failure Diagnosis (v1 → v2) & Six-Arm Held-Out 109 Results

Our first post-training iteration (`p3_dpo_s5`, v1) improved every open-loop Val metric (`ego_diff -16%`, `kin -27.5%`, `col_rate 0.87% → 0.59%`) yet dropped closed-loop Macro PDMS from `0.7813 → 0.7139 (-6.74%)`. Per-metric diagnostics isolated three root causes:
1. **Omitted `StatePerturbation` (Covariate Shift)**: Fine-tuning without official 50% lateral/heading recovery splines eroded closed-loop lane-recovery during turns (`drivable 0.9643 → 0.9196`, `starting_left_turn -23.6%`);
2. **Comfort-Dominated Pairs + Absolute Accel Penalty (Under-Steering Reward Hacking)**: 98% of v1 pairs (1,962/2,001) triggered on raw 3rd-order finite-difference jerk; combined with absolute `lon/lat_acc` penalties, the policy learned timid under-steering (`yaw_rate_p95 -8.8%`, `lon_acc_p90 -6.3%`, `progress -4.1%`);
3. **DPO Likelihood Displacement**: Aggressive $\beta=2.0, w_{\text{dpo}}=0.4$ drifted unseen `VAL ade5` by `+6.7 cm` (`0.767 → 0.834 m`).

**v2 Fix (`p3_v2_dpo_tr`)** restored `StatePerturbation(0.5)` on the recovery SFT branch, disabled absolute accel damping (`--no-abs-damping`), filtered DPO strictly to **`690` hard collision / lateral-drift (>1.2 m) / severe-ADE (>2.2 m)** pairs (`--dpo-geo-safety-only`), and applied Trust-Region KL anchoring (`beta=0.5, w_dpo=0.15, w_ref=1.5, lr=3e-5`), pinning `VAL ade5` at `0.771 m` while reaching `70.3%` preference accuracy.

| Metric (Held-Out 109, Official Macro) | `base_pt_s10` (55.5 ms) | `base_ort_s5` (P1, 4.89 ms) | `p2_ort_s5_frenet` (P2, 4.89 ms) | `p3_dpo_s5` (v1) | `p3_v2_sft_aug_s5` (v2 SFT) | **`p3_v2_dpo_tr_s5` (v2 TR-DPO, 4.74 ms)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Macro `score` (PDMS)** | 0.7591 | **0.7813** | 0.7796 | 0.7139 | 0.7714 | **0.7718** *(`+5.79%` vs v1 / `+1.27%` vs Base PT)* |
| **Micro `score` (PDMS)** | 0.7533 | **0.7757** | 0.7740 | 0.7076 | 0.7655 | **0.7659** |
| **`no_ego_at_fault_collisions`** | 0.8929 | 0.9107 | 0.9062 | 0.8750 | 0.9107 | **`0.9152` (#1 Overall: `+2.23%` vs PT, `+0.45%` vs P1/SFT)** |
| **`ego_is_comfortable`** | 0.9077 | 0.9286 | **0.9464** | 0.9315 | **0.9375** | **`0.9375` (`+2.98%` vs PT, `+0.89%` vs P1, 0 post-proc)** |
| **`ego_progress_along_expert_route`** | **0.9034** | 0.9001 | 0.9000 | 0.8592 | 0.9015 | **0.9012** *(beats P1 & P2)* |
| **`drivable_area_compliance`** | 0.9554 | **0.9643** | **0.9643** | 0.9196 | 0.9554 | 0.9554 *(`+3.58%` vs v1)* |
| **`jerk_absmax_mean` (m/s³)** | 1.2217 | 1.1720 | 1.1742 | 1.1964 | 1.1715 | **`1.1642` (#1 Lowest Overall)** |
| **`yaw_rate_p95_mean` (rad/s)** | 0.1604 | 0.1596 | 0.1603 | 0.1455 | 0.1600 | **0.1598** *(under-steering fully cured)* |

### Honest Takeaways
1. **Validated Closed-Loop Recovery (+5.79% Macro PDMS)**: Restoring `StatePerturbation` + eliminating absolute damping + Trust-Region Geo-Safety DPO fully recovered all v1 regressions (`waiting_for_pedestrian +24.7%`, `starting_left_turn +23.7%`, `high_lateral_acc +11.1%`, `following_with_lead +6.0%`).
2. **Isolated Net Gain of Geo-Safety DPO**: Against the exact same SFT+Aug control (`p3_v2_sft_aug_s5`), adding Trust-Region Geo-Safety DPO raised `no_ego_at_fault_collisions` from `0.9107 → 0.9152` (**#1 across all 6 arms**), lifted `low_magnitude_speed` by `+4.1%` (`0.539 → 0.580`), and achieved the lowest `jerk_absmax_mean` (`1.1642`) at **`+0.00 ms` latency cost**.
3. **Long-Tail Data Scarcity Boundary**: While `p3_v2_dpo_tr_s5` (`0.7718`) outperforms the upstream PyTorch 10-step baseline (`0.7591`) by `+1.27%`, it trails P1 `base_ort_s5` (`0.7813`) by `-0.0095`, almost entirely attributable to 1 boundary scenario in `changing_lane` (`0.685 → 0.561`) where the 3,086-sample Train pool contained only `46` `changing_lane` examples (`1.49%`). Scaling to larger `trainval` logs with rare-maneuver oversampling is the direct next step.
