"""
P3 Step 4: Self-Rollout Failure Mining for Diffusion-DPO strictly on Train Trips.

Leverages P1's 4.87 ms static ONNX Runtime engine (`ORT FP32 IEEE @ s=5`) to
generate K=4 stochastic rollouts per Train sample (~90s for 5,777 samples on
single GPU), evaluates each rollout with a vectorized physical PDMS-proxy critic
(ego-neighbor multi-circle collision clearance, kinematics/comfort exceedance,
and expert-trajectory deviation), and saves authentic (Winner=GT, Loser=BadRollout)
preference pairs strictly inside the Train split for Diffusion-DPO training.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deploy.onnx_engine import OnnxDiffusionPlannerEngine
from diffusion_planner.utils.config import Config

# Pacifica ego footprint approximated by 3 circles along longitudinal axis
EGO_LENGTH = 5.176
EGO_WIDTH = 2.297
EGO_CIRCLE_OFFSETS = np.array([-1.5, 0.0, 1.5], dtype=np.float32)  # relative to rear/center approximation
EGO_CIRCLE_RADIUS = EGO_WIDTH * 0.5  # ~1.15 m


def compute_ego_kinematics(traj_xy_cs: np.ndarray, dt: float = 0.1) -> Dict[str, float]:
    """
    Evaluate longitudinal/lateral acceleration & jerk exceedances on an [80, 4]
    ego trajectory `(x, y, cos, sin)` in physical ego frame (anchored at t=0: 0,0,1,0).
    """
    xy = np.vstack([np.zeros((1, 2), dtype=np.float32), traj_xy_cs[:, :2]])  # [81, 2]
    vel = np.diff(xy, axis=0) / dt  # [80, 2]
    acc = np.diff(vel, axis=0) / dt  # [79, 2]
    jerk = np.diff(acc, axis=0) / dt  # [78, 2]

    # Project acc/jerk onto predicted heading unit vector
    cs = traj_xy_cs[:79, 2:4]
    cs_norm = np.linalg.norm(cs, axis=-1, keepdims=True) + 1e-6
    u = cs / cs_norm  # [79, 2] (cos, sin)
    n = np.stack([-u[:, 1], u[:, 0]], axis=-1)

    a_lon = np.sum(acc * u, axis=-1)
    a_lat = np.sum(acc * n, axis=-1)
    j_lon = np.sum(jerk * u[:78], axis=-1)
    j_mag = np.linalg.norm(jerk, axis=-1)

    # nuPlan comfort bounds (conservative proxy): |a_lon|<2.4 (dec -4.05), |a_lat|<2.5, |j_lon|<3.5, |j_mag|<4.5
    lon_acc_exc = float(np.maximum(0.0, np.maximum(a_lon - 2.4, -a_lon - 4.05)).max())
    lat_acc_exc = float(np.maximum(0.0, np.abs(a_lat) - 2.5).max())
    lon_jerk_exc = float(np.maximum(0.0, np.abs(j_lon) - 3.5).max())
    mag_jerk_exc = float(np.maximum(0.0, j_mag - 4.5).max())
    jerk_p95 = float(np.percentile(j_mag, 95))

    # Heading-velocity consistency when moving (v > 1.5 m/s)
    speed = np.linalg.norm(vel, axis=-1)
    moving = speed > 1.5
    if np.any(moving):
        v_dir = vel[moving] / (speed[moving, None] + 1e-6)
        h_dir = traj_xy_cs[moving, 2:4] / (np.linalg.norm(traj_xy_cs[moving, 2:4], axis=-1, keepdims=True) + 1e-6)
        cos_align = np.clip(np.sum(v_dir * h_dir, axis=-1), -1.0, 1.0)
        heading_misalign = float(np.mean(1.0 - cos_align))
    else:
        heading_misalign = 0.0

    kin_cost = (
        1.5 * lon_acc_exc
        + 1.5 * lat_acc_exc
        + 1.0 * lon_jerk_exc
        + 0.8 * mag_jerk_exc
        + 0.25 * max(0.0, jerk_p95 - 1.2)
        + 5.0 * heading_misalign
    )
    return {
        "kin_cost": float(kin_cost),
        "jerk_p95": jerk_p95,
        "comfort_viol": float((lon_acc_exc > 0.2) or (lat_acc_exc > 0.2) or (lon_jerk_exc > 0.5) or (mag_jerk_exc > 0.8)),
    }


def compute_min_neighbor_clearance(
    ego_xy_cs: np.ndarray,
    nb_future_xyh: np.ndarray,
    nb_past: np.ndarray,
    horizon: int = 50,
) -> float:
    """
    Compute minimum signed surface clearance (meters, <0 means overlap/collision)
    between ego trajectory `[80, 4]` and valid GT future neighbors `[N, 80, 3]`
    over the first `horizon` steps (5.0s, most reliable non-reactive horizon).
    """
    T = min(horizon, ego_xy_cs.shape[0], nb_future_xyh.shape[1])
    # Valid mask per (N, T)
    nb_xy = nb_future_xyh[:, :T, :2]  # [N, T, 2]
    nb_h = nb_future_xyh[:, :T, 2]    # [N, T]
    valid = (np.abs(nb_xy).sum(axis=-1) > 1e-4)  # [N, T]
    if not np.any(valid):
        return 10.0

    # Neighbor width/length from last past frame indices 6, 7 (clamp to sensible physical bounds)
    N = nb_future_xyh.shape[0]
    nb_w = np.clip(nb_past[:N, -1, 6], 0.6, 3.0).astype(np.float32)  # [N]
    nb_l = np.clip(nb_past[:N, -1, 7], 0.8, 12.0).astype(np.float32)  # [N]
    nb_r = nb_w * 0.5  # [N]
    nb_off = np.clip(nb_l * 0.30, 0.0, 3.5)  # [N], 3-circle longitudinal offsets: -off, 0, +off

    ego_xy = ego_xy_cs[:T, :2]  # [T, 2]
    ego_cs = ego_xy_cs[:T, 2:4]
    ego_cs = ego_cs / (np.linalg.norm(ego_cs, axis=-1, keepdims=True) + 1e-6)
    # Ego 3 circles: [T, 3, 2] (centered slightly ahead of rear axle by +1.4m)
    ego_centers = ego_xy[:, None, :] + (EGO_CIRCLE_OFFSETS[None, :, None] + 1.4) * ego_cs[:, None, :]

    # Neighbor 3 circles: [N, T, 3, 2]
    nb_cs = np.stack([np.cos(nb_h), np.sin(nb_h)], axis=-1)  # [N, T, 2]
    off_mult = np.array([-1.0, 0.0, 1.0], dtype=np.float32)[None, None, :, None]
    nb_centers = nb_xy[:, :, None, :] + (nb_off[:, None, None, None] * off_mult) * nb_cs[:, :, None, :]

    # Pairwise circle distance: [N, T, 3, 3]
    diff = ego_centers[None, :, :, None, :] - nb_centers[:, :, None, :, :]
    dist = np.linalg.norm(diff, axis=-1).min(axis=(-1, -2))  # [N, T]
    clearance = dist - (EGO_CIRCLE_RADIUS + nb_r[:, None])  # [N, T]
    clearance = np.where(valid, clearance, 10.0)
    return float(clearance.min())


def score_candidate(
    cand_xy_cs: np.ndarray,
    gt_xy_cs: np.ndarray,
    nb_future_xyh: np.ndarray,
    nb_past: np.ndarray,
    gt_clearance: float,
) -> Dict[str, float]:
    """Composite physical PDMS-proxy critic (higher is better, 0 = ideal)."""
    kin = compute_ego_kinematics(cand_xy_cs)
    clr = compute_min_neighbor_clearance(cand_xy_cs, nb_future_xyh, nb_past, horizon=50)

    # Only count collision penalty if GT ego itself was safe (clearance > 0.15m)
    if gt_clearance > 0.15:
        col_pen = float(max(0.0, 0.35 - clr) * 10.0 + (8.0 if clr < 0.0 else 0.0))
        is_col = clr < 0.0
    else:
        col_pen = 0.0
        is_col = False

    # Trajectory deviation vs expert GT (weighted toward 0-5s critical closed-loop window)
    disp = np.linalg.norm(cand_xy_cs[:, :2] - gt_xy_cs[:, :2], axis=-1)
    ade_5s = float(disp[:50].mean())
    ade_8s = float(disp.mean())
    fde_5s = float(disp[49])

    # Lateral offset relative to GT tangent (proxy for off-lane / drivable violation)
    gt_u = gt_xy_cs[:, 2:4] / (np.linalg.norm(gt_xy_cs[:, 2:4], axis=-1, keepdims=True) + 1e-6)
    gt_n = np.stack([-gt_u[:, 1], gt_u[:, 0]], axis=-1)
    lat_err = np.abs(np.sum((cand_xy_cs[:, :2] - gt_xy_cs[:, :2]) * gt_n, axis=-1))
    max_lat_5s = float(lat_err[:50].max())
    lat_pen = float(max(0.0, max_lat_5s - 0.8) * 2.5)

    total_cost = col_pen + kin["kin_cost"] + 0.8 * ade_5s + 0.3 * fde_5s + lat_pen
    return {
        "total_cost": float(total_cost),
        "col_pen": col_pen,
        "is_col": float(is_col),
        "clearance": clr,
        "kin_cost": kin["kin_cost"],
        "comfort_viol": kin["comfort_viol"],
        "ade_5s": ade_5s,
        "ade_8s": ade_8s,
        "max_lat_5s": max_lat_5s,
    }


def sample_k_rollouts_fast(
    engine: OnnxDiffusionPlannerEngine,
    inputs_norm: Dict[str, torch.Tensor],
    k_samples: int,
    diffusion_steps: int,
    base_seed: int,
) -> np.ndarray:
    """
    Encode once via `encoder.onnx`, then run K stochastic 5-step DPM-Solver++
    rollouts reusing the encoded GPU buffers. Returns `[K, 80, 4]` ego trajectories.
    """
    engine.run_encoder(inputs_norm)

    ego_current = inputs_norm["ego_current_state"][:, None, :4].to(engine.device)
    neighbors_current = inputs_norm["neighbor_agents_past"][:, : engine.predicted_neighbor_num, -1, :4].to(engine.device)
    neighbor_current_mask = torch.sum(torch.ne(neighbors_current[..., :4], 0), dim=-1) == 0
    current_states = torch.cat([ego_current, neighbors_current], dim=1)  # [1, P, 4]
    B, P, _ = current_states.shape

    sched = engine._get_dpm_schedule(diffusion_steps, B)
    t_gpu = sched["t_gpu"]
    updates = sched["updates"]

    rollouts = []
    for k in range(k_samples):
        gen = torch.Generator(device=engine.device).manual_seed(base_seed + k * 9973)
        noise = torch.randn(B, P, engine.future_len, 4, generator=gen, device=engine.device) * 0.5
        xT = torch.cat([current_states[:, :, None], noise], dim=2).reshape(B, P, -1)

        caller_stream = torch.cuda.current_stream(engine.device)
        engine._stream.wait_stream(caller_stream)
        with torch.cuda.stream(engine._stream):
            engine._dit_mask_buf.copy_(neighbor_current_mask)
            engine._dit_x_buf.copy_(xT)

            m_out = engine._run_dit_fast_step(t_gpu[0])
            engine._m_prev_0.copy_(m_out)
            engine._dit_x_buf.view(B, P, -1, 4)[:, :, 0, :].copy_(current_states)

            for idx, (step_order, c_x, c_m0, c_m1) in enumerate(updates):
                step = idx + 1
                if step_order == 1:
                    engine._dit_x_buf.mul_(c_x).add_(engine._m_prev_0, alpha=c_m0)
                else:
                    engine._dit_x_buf.mul_(c_x).add_(engine._m_prev_0, alpha=c_m0).add_(engine._m_prev_1, alpha=c_m1)
                engine._dit_x_buf.view(B, P, -1, 4)[:, :, 0, :].copy_(current_states)
                if step < diffusion_steps:
                    engine._m_prev_1, engine._m_prev_0 = engine._m_prev_0, engine._m_prev_1
                    m_out = engine._run_dit_fast_step(t_gpu[step])
                    engine._m_prev_0.copy_(m_out)

            out_x0 = engine._run_dit_fast_step(sched["t_zero_gpu"]).clone()
            out_x0.view(B, P, -1, 4)[:, :, 0, :].copy_(current_states)
        caller_stream.wait_stream(engine._stream)

        x0_phys = engine.state_normalizer.inverse(out_x0.reshape(B, P, -1, 4))[:, 0, 1:]  # [1, 80, 4]
        rollouts.append(x0_phys[0].detach().cpu().numpy().astype(np.float32))

    return np.stack(rollouts, axis=0)  # [K, 80, 4]


def main():
    parser = argparse.ArgumentParser(description="Mine Diffusion-DPO preference pairs on Train cache via P1 ONNX engine.")
    parser.add_argument("--cache-dir", type=str, default="/mnt/e/nuplan_work/p3_cache")
    parser.add_argument("--args-json", type=str, default=str(REPO_ROOT / "checkpoints" / "args.json"))
    parser.add_argument("--onnx-dir", type=str, default=str(REPO_ROOT / "deploy" / "artifacts"))
    parser.add_argument("--k-samples", type=int, default=4)
    parser.add_argument("--diffusion-steps", type=int, default=5)
    parser.add_argument("--min-cost-gap", type=float, default=0.8, help="Minimum critic cost gap (loser - winner) to keep pair")
    parser.add_argument("--out-file", type=str, default="/mnt/e/nuplan_work/p3_cache/dpo_pairs_train.npz")
    args = parser.parse_args()

    config = Config(args.args_json, guidance_fn=None)
    engine = OnnxDiffusionPlannerEngine(
        encoder_onnx_path=os.path.join(args.onnx_dir, "encoder.onnx"),
        dit_onnx_path=os.path.join(args.onnx_dir, "dit_denoiser.onnx"),
        config=config,
        device="cuda",
        enable_cuda_graph=False,
        use_tf32=False,
        fast_solver=True,
    )

    with open(os.path.join(args.cache_dir, "train_list.json"), "r", encoding="utf-8") as f:
        train_files = json.load(f)
    train_dir = os.path.join(args.cache_dir, "train")

    print(
        f"Mining DPO preference pairs strictly on Train split ({len(train_files)} samples)\n"
        f"  Engine: ORT FP32 IEEE @ s={args.diffusion_steps} | K={args.k_samples} rollouts/sample"
    )

    t0 = time.time()
    kept_indices = []
    kept_files = []
    kept_losers = []
    kept_margins = []
    kept_tags = []
    tag_counts = Counter()

    all_col_rollouts = 0
    all_comf_rollouts = 0
    all_ade5 = []

    obs_norm = config.observation_normalizer
    device = engine.device

    for i, fname in enumerate(train_files):
        raw = np.load(os.path.join(train_dir, fname))
        ego_gt = raw["ego_agent_future"].astype(np.float32)  # [80, 3]
        gt_xy_cs = np.concatenate(
            [ego_gt[:, :2], np.cos(ego_gt[:, 2:3]), np.sin(ego_gt[:, 2:3])], axis=-1
        ).astype(np.float32)
        nb_past = raw["neighbor_agents_past"][:32].astype(np.float32)
        nb_future = raw["neighbor_agents_future"][:10].astype(np.float32)

        # Build inference inputs identical to planner.py / train_epoch.py
        inputs = {
            "ego_current_state": torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device),
            "neighbor_agents_past": torch.from_numpy(nb_past[None]).to(device),
            "static_objects": torch.from_numpy(raw["static_objects"][None].astype(np.float32)).to(device),
            "lanes": torch.from_numpy(raw["lanes"][None].astype(np.float32)).to(device),
            "lanes_speed_limit": torch.from_numpy(raw["lanes_speed_limit"][None].astype(np.float32)).to(device),
            "lanes_has_speed_limit": torch.from_numpy(raw["lanes_has_speed_limit"][None].astype(np.bool_)).to(device),
            "route_lanes": torch.from_numpy(raw["route_lanes"][None].astype(np.float32)).to(device),
            "route_lanes_speed_limit": torch.from_numpy(raw["route_lanes_speed_limit"][None].astype(np.float32)).to(device),
            "route_lanes_has_speed_limit": torch.from_numpy(raw["route_lanes_has_speed_limit"][None].astype(np.bool_)).to(device),
        }
        inputs_norm = obs_norm(inputs)

        cands = sample_k_rollouts_fast(
            engine,
            inputs_norm,
            k_samples=args.k_samples,
            diffusion_steps=args.diffusion_steps,
            base_seed=100000 + i * 31,
        )

        gt_clr = compute_min_neighbor_clearance(gt_xy_cs, nb_future, nb_past, horizon=50)
        gt_score = score_candidate(gt_xy_cs, gt_xy_cs, nb_future, nb_past, gt_clr)

        cand_scores = [score_candidate(cands[k], gt_xy_cs, nb_future, nb_past, gt_clr) for k in range(args.k_samples)]
        for s in cand_scores:
            all_col_rollouts += int(s["is_col"] > 0.5)
            all_comf_rollouts += int(s["comfort_viol"] > 0.5)
            all_ade5.append(s["ade_5s"])

        # Pick worst rollout as Loser x_l
        worst_idx = int(np.argmax([s["total_cost"] for s in cand_scores]))
        worst_s = cand_scores[worst_idx]
        gap = worst_s["total_cost"] - gt_score["total_cost"]

        if gap >= args.min_cost_gap:
            if worst_s["is_col"] > 0.5:
                tag = "collision"
            elif worst_s["comfort_viol"] > 0.5:
                tag = "comfort"
            elif worst_s["max_lat_5s"] > 1.0:
                tag = "lateral_drift"
            else:
                tag = "deviation"

            kept_indices.append(i)
            kept_files.append(fname)
            kept_losers.append(cands[worst_idx])
            kept_margins.append(float(gap))
            kept_tags.append(tag)
            tag_counts[tag] += 1

        if (i + 1) % 500 == 0 or (i + 1) == len(train_files):
            el = time.time() - t0
            print(
                f"  [{i + 1:4d}/{len(train_files)}] {el:6.1f}s ({(i + 1)/el:5.1f} samp/s) | "
                f"pairs={len(kept_indices)} ({100.0*len(kept_indices)/(i+1):4.1f}%) | "
                f"tags={dict(tag_counts)}",
                flush=True,
            )

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        train_indices=np.asarray(kept_indices, dtype=np.int32),
        files=np.asarray(kept_files),
        losers_xy_cs=np.stack(kept_losers, axis=0).astype(np.float32) if kept_losers else np.zeros((0, 80, 4), dtype=np.float32),
        margins=np.asarray(kept_margins, dtype=np.float32),
        tags=np.asarray(kept_tags),
    )

    n_tot_rollouts = len(train_files) * args.k_samples
    summary = {
        "train_samples": len(train_files),
        "k_samples": args.k_samples,
        "total_rollouts": n_tot_rollouts,
        "elapsed_s": round(time.time() - t0, 1),
        "base_rollout_col_rate_pct": round(100.0 * all_col_rollouts / max(n_tot_rollouts, 1), 2),
        "base_rollout_comfort_viol_pct": round(100.0 * all_comf_rollouts / max(n_tot_rollouts, 1), 2),
        "base_rollout_mean_ade5_m": round(float(np.mean(all_ade5)), 3),
        "mined_pairs": len(kept_indices),
        "pair_yield_pct": round(100.0 * len(kept_indices) / max(len(train_files), 1), 2),
        "tag_breakdown": dict(tag_counts),
        "out_file": str(out_path),
    }
    summary_path = out_path.with_suffix(".json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== P3 SELF-ROLLOUT DPO MINING COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
