# Diffusion-Planner: Closed-Loop Inference Optimization, Static ONNX Deployment & LoRA Post-Training

> **Attribution**: Extended from the official [ZhengYinan-AIR/Diffusion-Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner) (ICLR 2025 Oral).  
> Original upstream README is preserved in [README_upstream.md](README_upstream.md).  
> **Technical Deep-Dives**:  
> - **P0 — Closed-Loop Guidance & Soft-Gated TE**: [English Report](docs/closed_loop_guidance_te_report.md) | [中文详细技术报告](docs/closed_loop_guidance_te_report_zh.md)  
> - **P1 — Dual-Graph ONNX Deployment & Quantization-Aware Pareto Frontier**: [English Report](docs/onnx_deployment_pareto_report.md) | [中文详细技术报告](docs/onnx_deployment_pareto_report_zh.md)  
> - **P2 — Maneuver-Aware Frenet-Decoupled Adaptive Soft Gating**: [English Report](docs/p2_frenet_adaptive_gating_report.md) | [中文详细技术报告](docs/p2_frenet_adaptive_gating_report_zh.md)  
> - **P3 — DiT Decoder LoRA Post-Training, Zero-Overhead ONNX Merge & Trip-Disjoint Held-Out Eval**: [English Report](docs/p3_dit_lora_post_training_report.md) | [中文详细技术报告](docs/p3_dit_lora_post_training_report_zh.md)

This repository investigates and solves four core closed-loop deployment & post-training bottlenecks of diffusion-based motion planners:
1. **Receding-Horizon Trajectory Quality (P0, zero retraining)**: Composable lateral/longitudinal dynamics classifier guidance, receding-horizon jitter diagnostics, and continuous **Soft-Gated Temporal Ensembling**;
2. **Real-Time Deployment Acceleration & Quantization-Aware Closed-Loop Parity (P1, zero retraining)**: Dual-graph static ONNX export (0 `NonZero`/`If`/`ScatterND`/`Atan2`), `RouteEncoder` hoisting, zero-copy CUDA IOBinding + precomputed fast DPM-Solver++ + CUDA Graph replay (**7.5×–11.4× speedup**, P95 tail `147.8 → 6.8 ms`), validated via a **9-point Closed-Loop Pareto Frontier (612 simulations)** and **full 272/272 `test14-hard` authoritative anchor verification**;
3. **Maneuver-Aware Frenet-Decoupled Adaptive Soft Gating (P2, zero retraining)**: Projects historical trajectory residuals onto the fresh plan's local tangent/normal (Frenet) basis with orthogonal kinematic decay weights, resolving isotropic TE's `changing_lane` phase lag (`+3.8%`) and `following_lane_with_lead` regression (`+6.2%`) to achieve the **overall #1 full-272 PDMS (`0.7772`), Comfort (`0.9339`), and TTC (`0.7916`) at `4.87 ms` (`205 Hz`)**;
4. **DiT Decoder Lightweight LoRA Post-Training & `+0.00 ms` Static ONNX Merge (P3)**: Freezes `Encoder` + hoisted `RouteEncoder` (bit-reusing `encoder.onnx`), injects native `LoRAMultiheadAttention` + `LoRALinear` (`90,144` params = `1.47%`), leverages P1's `4.87 ms` engine to self-mine `12,344` rollouts strictly on **Trip-Disjoint** Train logs, cures closed-loop covariate shift (`StatePerturbation`) and under-steering reward hacking (`Trust-Region Geo-Safety DPO`), algebraically folds weights back into the 726-node `dit_denoiser.onnx` (`+0.00 ms` overhead, `6.79e-6` parity), and achieves **#1 `no_ego_at_fault_collisions` (`0.9152`, `+2.23%` vs PyTorch Base)** and **`+2.98%` comfort (`0.9375`)** on **109 unseen Trip-Disjoint `test14-hard` scenarios**.

---

## Core Contributions (Incremental Diff over Upstream)

| Category | Modified / Added Files | Summary |
| :--- | :--- | :--- |
| **Dynamics Guidance** | [`lateral_dynamics.py`](diffusion_planner/model/guidance/lateral_dynamics.py), [`longitudinal_dynamics.py`](diffusion_planner/model/guidance/longitudinal_dynamics.py) | Gaussian-smoothed linear surrogate gradient for lateral ($a_y, j_y$) and asymmetric longitudinal comfort penalties |
| **Composable Wrapper** | [`guidance_wrapper.py`](diffusion_planner/model/guidance/guidance_wrapper.py), [`collision.py`](diffusion_planner/model/guidance/collision.py) | Multi-guidance registry (`collision` / `lateral` / `longitudinal`), configurable continuous time window, batch-safe masking |
| **Inference Controls** | [`decoder.py`](diffusion_planner/model/module/decoder.py), [`config.py`](diffusion_planner/utils/config.py) | Config-driven `guidance_scale` & `diffusion_steps`; env-gated `PLAN_SAMP_SEED`, `PLAN_GUIDANCE_SCALE`, `PLAN_DIFFUSION_STEPS` |
| **Soft-Gated & Frenet-Decoupled TE** | [`planner.py`](diffusion_planner/planner/planner.py) | World-frame exponential-decay temporal ensembling with hard L2 gating (`PLAN_TE_GATE_THRESH`), continuous **Soft Adaptive Decay** (`PLAN_TE_SOFT_GATE_K`), and **Maneuver-Aware Frenet-Decoupled Lon/Lat Adaptive Gating** (`PLAN_TE_FRENET_DECOUPLED`), plus `PLAN_DUMP_DIR` and `PLAN_REPLAN_EVERY` |
| **Eval & Analysis Suite** | [`run_test14hard_local.py`](run_test14hard_local.py), [`compare_ab_results.py`](compare_ab_results.py), [`aggregate_chunked_272.py`](aggregate_chunked_272.py) | One-command `test14-hard` runner, multi-arm comparator, and chunked full-272 Macro/Micro + 18 continuous dynamics aggregator |
| **Dual-Graph Static ONNX Deployment** | [`deploy/export_onnx.py`](deploy/export_onnx.py), [`deploy/onnx_engine.py`](deploy/onnx_engine.py), [`planner.py`](diffusion_planner/planner/planner.py) | Splits `encoder.onnx` (hoisted `RouteEncoder`) + `dit_denoiser.onnx` (0 dynamic ops, FP32 & mixed FP16); zero-copy CUDA IOBinding, non-null CUDA stream isolation, precomputed Fast DPM-Solver++, CUDA Graph replay, env-gated `PLAN_ONNX_DIR` |
| **Deployment Verification & Pareto Suite** | [`deploy/profile_pytorch.py`](deploy/profile_pytorch.py), [`deploy/verify_parity.py`](deploy/verify_parity.py), [`deploy/benchmark_latency.py`](deploy/benchmark_latency.py), [`deploy/run_pareto_sweep.py`](deploy/run_pareto_sweep.py), [`deploy/analyze_pareto.py`](deploy/analyze_pareto.py), [`deploy/run_272_anchor.py`](deploy/run_272_anchor.py), [`deploy/run_p2_272_anchor.py`](deploy/run_p2_272_anchor.py), [`deploy/plot_p2_ablation.py`](deploy/plot_p2_ablation.py) | PyTorch FP32 bottleneck profiling, 2-level numerical parity (`0.018 mm`), latency ablation & step sweep, 9-point closed-loop Pareto sweep, and full-272 P1/P2 anchor runners |
| **DiT LoRA Post-Training & Merge (P3)** | [`diffusion_planner/lora/dit_lora.py`](diffusion_planner/lora/dit_lora.py), [`deploy/p3_build_split.py`](deploy/p3_build_split.py), [`deploy/p3_prepare_cache.py`](deploy/p3_prepare_cache.py), [`deploy/p3_mine_dpo_pairs.py`](deploy/p3_mine_dpo_pairs.py), [`deploy/p3_train_lora.py`](deploy/p3_train_lora.py), [`deploy/p3_benchmark_zero_overhead.py`](deploy/p3_benchmark_zero_overhead.py), [`deploy/run_p3_heldout_eval.py`](deploy/run_p3_heldout_eval.py), [`deploy/p3_compare_heldout.py`](deploy/p3_compare_heldout.py), [`deploy/plot_p3_results.py`](deploy/plot_p3_results.py) | Native PyTorch `LoRAMultiheadAttention` + `LoRALinear` (`90.1K` params, `1.47%`), exact algebraic weight merge (`7.15e-7` diff, `+0.00 ms` ONNX overhead), P1-accelerated self-rollout DPO mining, Trust-Region Geo-Safety DPO + `StatePerturbation` recovery, and strict Trip-Disjoint Held-Out 109 verification |
| **Technical Reports** | [`docs/closed_loop_guidance_te_report.md`](docs/closed_loop_guidance_te_report.md), [`docs/onnx_deployment_pareto_report.md`](docs/onnx_deployment_pareto_report.md), [`docs/p2_frenet_adaptive_gating_report.md`](docs/p2_frenet_adaptive_gating_report.md), [`docs/p3_dit_lora_post_training_report.md`](docs/p3_dit_lora_post_training_report.md) | Bilingual deep-dives covering mechanism ablations, 9-point quantization-aware Pareto frontier, Frenet-decoupled adaptive gating, DiT LoRA + Diffusion-DPO post-training, and full 272/272 + Held-Out 109 benchmarks |

All modifications are **config/env-gated and off by default**, preserving 100% backward compatibility with the upstream baseline.

---

## Highlight Results on nuPlan `test14-hard` (Non-Reactive, Single-GPU Ray Pipeline)

![Full 272-Scenario test14-hard Results](assets/img/test14hard_272_results.png)

### 1. Full `test14-hard` Benchmark (N=272/272, 100% Coverage, Official Macro-Average)
| Method | P50 / P95 (ms) | Speedup | `score` | `comfort` | `TTC` | `collisions` | `drivable` | `changing_lane` | `lon_jerk_p95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` *(PyTorch FP32, s=10)* | 55.45 / 147.78 | 1.00× | 0.7617 | 0.9113 | 0.7833 | 0.8785 | 0.9571 | 0.648 | 0.9334 |
| `te_soft_gate (IsoTE, k=3.0)` | 55.45 / 147.78 | 1.00× | 0.7628 (+0.11%) | 0.9268 (+1.55%) | 0.7839 | 0.8839 (+0.54%) | 0.9536 | 0.597 | 0.9310 |
| `ORT FP32 (IEEE) + CUDA Graph (s=5)` | **4.87 / 6.81** | **11.39×** | 0.7769 (+1.52%) | 0.9268 (+1.55%) | 0.7845 | **0.8904 (+1.19%)** | **0.9607 (+0.36%)** | **0.683** | 0.9064 (-2.9%) |
| `ORT FP32 (s=5) + IsoTE` | **4.87 / 6.81** | **11.39×** | 0.7724 (+1.07%) | 0.9303 (+1.90%) | 0.7910 | 0.8839 (+0.54%) | **0.9607 (+0.36%)** | 0.627 | **0.8952 (-4.1%)** |
| **`ORT FP32 (s=5) + Frenet-P2 (Ours)` ★** | **4.87 / 6.81** | **11.39×** | **0.7772 (+1.55%)** | **0.9339 (+2.26%)** | **0.7916 (+0.83%)** | 0.8887 (+1.02%) | **0.9607 (+0.36%)** | **0.665 (+3.8% vs IsoTE)** | **0.8998 (-3.6%)** |

![P2 Frenet-Decoupled Adaptive Soft Gating Full-272 Ablation](assets/img/p2_frenet_adaptive_gating_ablation.png)

- **Pareto-Dominant Full-272 Best (`ORT FP32 s=5 + Frenet-P2`)**: Runs at **`4.87 ms` (`11.39×`, `205 Hz`, P95 tail reduced `21.7×`, `+0.46 ms` Python CPU TE)** while achieving the **highest overall Macro PDMS (`0.7772`)**, **highest Comfort (`0.9339`, `+2.26%`)**, **highest TTC (`0.7916`, `+0.83%`)**, **lowest longitudinal acceleration extremes (`lon_acc_absmax -3.3%`, `p95 -2.6%`)**, and recovering isotropic TE's `changing_lane` (`0.627 → 0.665`, `+3.8%`) and `following_lane_with_lead` (`0.917 → 0.979`, `+6.2%`) regressions. See [`docs/p2_frenet_adaptive_gating_report.md`](docs/p2_frenet_adaptive_gating_report.md).

### 2. P3 DiT Decoder LoRA Post-Training & `+0.00 ms` Static ONNX Merge (Strict Trip-Disjoint Held-Out N=109)

![P3 DiT LoRA Training Dynamics, Held-Out 109 Comparison & Zero-Overhead Merge](assets/img/p3_lora_dpo_training_and_heldout.png)

| Arm (Strict Trip-Disjoint Held-Out 109, Official Macro) | P50 (ms) | `score` | `collisions` | `comfort` | `drivable` | `progress` | `jerk_absmax` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_pt_s10` *(PyTorch FP32, s=10)* | 55.45 | 0.7591 | 0.8929 | 0.9077 | 0.9554 | **0.9034** | 1.2217 |
| `base_ort_s5` *(P1 Static ONNX, s=5)* | 4.89 | **0.7813** | 0.9107 | 0.9286 | **0.9643** | 0.9001 | 1.1720 |
| `p2_ort_s5_frenet` *(P2 + Frenet TE)* | 4.89 | 0.7796 | 0.9062 | **0.9464** | **0.9643** | 0.9000 | 1.1742 |
| `p3_dpo_s5` *(v1 ablation: no `StatePerturbation` + comfort DPO)* | 4.74 | 0.7139 | 0.8750 | 0.9315 | 0.9196 | 0.8592 | 1.1964 |
| `p3_v2_sft_aug_s5` *(v2 control: `StatePerturbation` + non-damping physics)* | 4.74 | 0.7714 | 0.9107 | 0.9375 | 0.9554 | 0.9015 | 1.1715 |
| **`p3_v2_dpo_tr_s5` (v2 Trust-Region Geo-Safety DPO, merged ONNX)** | **4.74** *(+0.00 ms)* | **0.7718** | **0.9152 (#1)** | **0.9375** | 0.9554 | 0.9012 | **1.1642 (#1)** |

- **Zero-Overhead Weight Merge**: Folding `90,144` LoRA params (`1.47%`, `370.5 KB`) into base DiT preserves the exact 726-node `15.97 MB` `dit_denoiser.onnx` (`merge diff 7.15e-7`, `ORT parity 6.79e-6`, `4.74 ms` vs `4.89 ms` Base) while bit-reusing P1's `encoder.onnx`.
- **Closed-Loop Failure Cure (`+5.79%` v1 → v2)**: Restoring `StatePerturbation(0.5)` and replacing comfort-dominated pairs with `690` hard collision/lateral-drift pairs under Trust-Region KL (`w_ref=1.5`) cured under-steering reward hacking and delivered **#1 `no_ego_at_fault_collisions` (`0.9152`)** and **lowest `jerk_absmax` (`1.1642`)**. See [`docs/p3_dit_lora_post_training_report.md`](docs/p3_dit_lora_post_training_report.md).

### 3. Quantization-Aware Closed-Loop Pareto Frontier (N=68 × 9 = 612 Simulations, `seed=42`)

![Diffusion-Planner Quantization-Aware Closed-Loop Pareto Frontier](assets/img/p1_pareto_latency_vs_pdms_jerk.png)

- **Bit-Exact Zero-Drop Alignment (`ORT FP32 + CUDA Graph @ s=10`)**: Achieves **7.48× speedup** (`55.45 → 7.41 ms`) with **0.018 mm** 11-step ADE parity and **4-decimal identical closed-loop scores** (`PDMS 0.7771 vs 0.7771`, `Δ = 0.0000`).
- **FP16 NFE Error Amplification**: Despite `0.999996` single-step cosine similarity, FP16 closed-loop drop grows monotonically with denoising steps (`+0.0002` at `s=2` → `-0.0198` at `s=10`, raising LQR Jerk exceedance `4.4% → 5.9%`).
- **Safety Cliff Below `s=5`**: Reducing steps to `s=4/2` induces a `-1.6% ~ -1.8%` collision drop due to over-smoothed mean-seeking predictions, isolating `s=5` (`4.87 ms`) as the safety-constrained Pareto knee. See full ablation tables in [`docs/onnx_deployment_pareto_report.md`](docs/onnx_deployment_pareto_report.md).

### 3. Scaled 4-Arm Ablation (N=56, All 14 Hard Scenario Types)

![Soft Adaptive Decay Mechanism and 4-Arm Ablation](assets/img/soft_gate_mechanism_ablation.png)
| Method | `score` | `collisions` | `drivable` | `comfort` | `TTC` | `jerk_absmax` | `lon_acc_p95` | `yaw_rate_p95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 0.7156 | **0.8571** | 0.9464 | 0.8929 | **0.7857** | 1.3952 | 1.4162 | 0.1346 |
| `lateral_guidance (0.007, [0, 0.08])` | 0.7176 | 0.8393 | **0.9643** | 0.8929 | 0.7679 | 1.4021 | 1.4191 | 0.1344 |
| `te_hard_gate (h=3, d=0.8, g=1.0m)` | 0.7133 | **0.8571** | 0.9464 | 0.8750 | **0.7857** | 1.4237 | 1.4135 | 0.1338 |
| **`te_soft_gate (h=3, d=0.8, k=3.0)`** | **0.7356 (+2.00%)** | **0.8571** | **0.9643 (+1.79%)** | **0.9107 (+1.78%)** | **0.7857** | **1.3954** | **1.4080** | **0.1332** |

### 4. Mechanism Ablation (N=3): Curing Phase-Lag Collisions in Temporal Ensembling
| Method | `score` | `collisions` | `jerk_p90` | `lon_acc_p90` |
| :--- | :---: | :---: | :---: | :---: |
| `baseline` | 0.5410 | 1.0000 | 0.2973 | 0.3086 |
| `te_naive (h=8, d=0.3)` | 0.3183 | 0.6667 | 0.2782 | 0.2453 |
| **`te_hard_gate (h=3, d=0.8, gate=1.0m)`** | **0.5413** | **1.0000** | **0.2866 (-3.6%)** | **0.2854 (-7.5%)** |

### 5. Real-Scenario Closed-Loop Case Studies (BEV Trajectory, Plan-Layer Isolation & Jerk Peak Shaving)

![Real-Scenario BEV Trajectory Comparison](assets/img/case_bev_trajectory_comparison.png)
![Multi-Scenario Real BEV Trajectory Gallery](assets/img/case_bev_multi_scenario_gallery.png)
![Plan-Layer vs Executed Acceleration Comfort Flip](assets/img/case_plan_vs_exec_comfort_flip.png)
![Bidirectional Jerk Peak Shaving](assets/img/case_jerk_peak_shaving.png)

- **Multi-Scenario BEV Gallery**: Showcases two collision-avoidance wins (`a2fc81fb19985d60` turn `PDMS 0.000 → 0.688`, `99e63d494deb5808` pickup/dropoff `PDMS 0.000 → 0.609`) alongside the sole drivable-area boundary case (`5d392fa38ff65c3f` `changing_lane`, `0.12 m` max divergence clipping the right road edge under fixed $k=3.0$).
- **Plan-Layer Isolation (`9891d19fd245546a`)**: Feedforward plans remain comfortable everywhere (`median max 2.18 < 2.40 m/s²`), while Baseline execution overshoots to `2.57 m/s²` (`comfort=0`, `PDMS=0.872`); Soft-Gated TE pulls execution back inside bound (`2.39 m/s²`, `comfort=1`, `PDMS=0.995`, `lon_jerk -23.0%`).
- **Bidirectional Jerk Peak Shaving**: Simultaneously cures positive acceleration-jerk breaches (`4.22 → 3.60 m/s³`, `-14.7%`) and negative braking-jerk breaches (`-4.21 → -3.57 m/s³`, `-15.2%`).

See full tables, 14-scenario-type breakdown, and `changing_lane` failure-mode analysis in [`docs/closed_loop_guidance_te_report.md`](docs/closed_loop_guidance_te_report.md).

---

## Quick Reproduction

```bash
# 1. Download official checkpoint to ./checkpoints/
mkdir -p checkpoints
curl -fL https://huggingface.co/ZhengYinan2001/Diffusion-Planner/resolve/main/args.json -o checkpoints/args.json
curl -fL https://huggingface.co/ZhengYinan2001/Diffusion-Planner/resolve/main/model.pth -o checkpoints/model.pth

# 2. Set nuPlan paths
export NUPLAN_DEVKIT_ROOT=/path/to/nuplan-devkit
export NUPLAN_DATA_ROOT=/path/to/nuplan_test14hard_dbs
export NUPLAN_MAPS_ROOT=/path/to/nuplan_maps

# 3. Run closed-loop comparison (Ray parallel on GPU)
python run_test14hard_local.py --mode baseline --limit 56 --device cuda --worker ray_distributed --threads-per-node 6
python run_test14hard_local.py --mode lateral  --limit 56 --device cuda --worker ray_distributed --threads-per-node 6
python run_test14hard_local.py --mode baseline --limit 56 --device cuda --worker ray_distributed --threads-per-node 6 \
    --temporal-ensemble --te-decay 0.8 --te-history 3 --te-soft-gate-k 3.0

# 4. Compare single runs or aggregate chunked full-272 runs
python compare_ab_results.py --per-type --run baseline:<exp_dir_1> --run te_soft_gate:<exp_dir_2>
python aggregate_chunked_272.py --arm baseline_272:<p1>,<p2>,<p3>,<p4> --arm te_soft_272:<p1>,<p2>,<p3>,<p4>

# 5. Dual-graph static ONNX export, parity check, latency benchmark & closed-loop Pareto sweep
python deploy/export_onnx.py --out-dir deploy/artifacts --opset 17
python deploy/verify_parity.py --onnx-dir deploy/artifacts
python deploy/benchmark_latency.py --warmup 30 --iters 150
python deploy/run_pareto_sweep.py --scenario-filter test14-hard-part1 --samp-seed 42
python deploy/analyze_pareto.py
python deploy/run_272_anchor.py

# 6. P2 Maneuver-Aware Frenet-Decoupled Adaptive Soft Gating full-272 verification & figure
python deploy/run_p2_272_anchor.py
python deploy/plot_p2_ablation.py

# 7. P3 DiT LoRA post-training, zero-overhead ONNX merge & Trip-Disjoint Held-Out 109 eval
python deploy/p3_build_split.py
python deploy/test_p3_lora_merge.py
python deploy/p3_prepare_cache.py --workers 8 --out-dir /path/to/p3_cache
python deploy/p3_mine_dpo_pairs.py --cache-dir /path/to/p3_cache --k-samples 4 --diffusion-steps 5
python deploy/p3_train_lora.py --mode dpo --run-name p3_v2_dpo_tr \
    --epochs 8 --batch-size 64 --lr 3e-5 --min-lr 5e-6 \
    --augment-prob 0.5 --no-abs-damping --dpo-geo-safety-only \
    --dpo-beta 0.5 --w-dpo 0.15 --w-sft 1.0 --w-nb 0.4 --w-ref 1.5 --w-kin 0.03 --w-col 0.8
python deploy/p3_benchmark_zero_overhead.py
python deploy/run_p3_heldout_eval.py --arm-id p3_v2_dpo_tr_s5 --onnx-dir deploy/artifacts/p3_runs/p3_v2_dpo_tr/onnx --diffusion-steps 5
python deploy/plot_p3_results.py
```
