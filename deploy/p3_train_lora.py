"""
P3 Step 5 & 6: Lightweight DiT Decoder LoRA Post-Training (SFT+Physics & Self-Mined
Diffusion-DPO) + Exact Algebraic Weight Merge into Static ONNX (+0.00 ms overhead).

Two clean, controlled experimental arms:
  - `--mode sft`: Physics & Safety-Regularized LoRA SFT + Reference KL Anchor
  - `--mode dpo`: Self-Mined x_start Diffusion-DPO + Physics-Anchored SFT

Post-training pipeline (automatic upon training completion):
  1. Tracks per-epoch Train & Open-Loop Val metrics (diffusion loss, physical ADE/FDE,
     comfort exceedance, collision-proxy, DPO preference separation accuracy).
  2. Selects best checkpoint strictly on Open-Loop Val (zero Held-Out Test contact!).
  3. Saves lightweight LoRA adapter (`lora_adapter.pt`, ~0.36 MB).
  4. Algebraically folds LoRA weights into base DiT (`merge_and_unload_dit_lora`),
     saves standard `model_merged.pth`, exports `dit_denoiser.onnx` via P1's
     StaticDiTWrapper, copies P1's bit-identical `encoder.onnx`, and runs FP32
     equivalence verification (`max_abs_diff < 1e-5`).
"""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deploy.export_onnx import StaticDiTWrapper, StaticEncoderWrapper, inspect_onnx_graph, verify_wrapper_equivalence
from deploy.profile_pytorch import build_dummy_inputs, load_model
from diffusion_planner.lora import (
    LoRAConfig,
    count_lora_parameters,
    inject_dit_lora,
    merge_and_unload_dit_lora,
    save_lora_adapter,
)
from diffusion_planner.utils.data_augmentation import StatePerturbation


class P3CacheDataset(Dataset):
    """Loads pre-extracted Train or Val .npz samples (optionally paired with mined DPO losers)."""

    def __init__(
        self,
        split_dir: str,
        file_list: List[str],
        dpo_loser_map: Optional[Dict[str, np.ndarray]] = None,
        dpo_margin_map: Optional[Dict[str, float]] = None,
        agent_num: int = 32,
        predicted_neighbor_num: int = 10,
        only_dpo_pairs: bool = False,
    ):
        self.split_dir = split_dir
        self.agent_num = agent_num
        self.predicted_neighbor_num = predicted_neighbor_num
        self.dpo_loser_map = dpo_loser_map or {}
        self.dpo_margin_map = dpo_margin_map or {}
        if only_dpo_pairs:
            self.files = [f for f in file_list if f in self.dpo_loser_map]
        else:
            self.files = list(file_list)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        fname = self.files[idx]
        raw = np.load(os.path.join(self.split_dir, fname))
        ego_future = raw["ego_agent_future"].astype(np.float32)  # [80, 3]
        nb_past = raw["neighbor_agents_past"][: self.agent_num].astype(np.float32)
        nb_future = raw["neighbor_agents_future"][: self.predicted_neighbor_num].astype(np.float32)

        has_loser = fname in self.dpo_loser_map
        if has_loser:
            loser_xy_cs = self.dpo_loser_map[fname].astype(np.float32)  # [80, 4]
            margin = float(self.dpo_margin_map.get(fname, 1.0))
        else:
            loser_xy_cs = np.zeros((80, 4), dtype=np.float32)
            margin = 0.0

        return (
            raw["ego_current_state"].astype(np.float32),
            ego_future,
            nb_past,
            nb_future,
            raw["lanes"].astype(np.float32),
            raw["lanes_speed_limit"].astype(np.float32),
            raw["lanes_has_speed_limit"].astype(np.bool_),
            raw["route_lanes"].astype(np.float32),
            raw["route_lanes_speed_limit"].astype(np.float32),
            raw["route_lanes_has_speed_limit"].astype(np.bool_),
            raw["static_objects"].astype(np.float32),
            loser_xy_cs,
            np.float32(1.0 if has_loser else 0.0),
            np.float32(margin),
        )


def compute_differentiable_physics_losses(
    pred_ego_phys: torch.Tensor,
    gt_ego_phys: torch.Tensor,
    nb_future_xyh: torch.Tensor,
    nb_past_raw: torch.Tensor,
    t: torch.Tensor,
    sde_marginal_prob,
    t_thresh: float = 0.35,
    no_abs_damping: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """
    Differentiable kinematics/comfort + multi-circle collision margin losses
    computed directly on predicted physical ego trajectory `pred_ego_phys [B, 80, 4]`,
    gated smoothly by SNR `alpha_bar(t)` for low/medium noise steps `t < t_thresh`.
    """
    B, T, _ = pred_ego_phys.shape
    device = pred_ego_phys.device
    dt = 0.1

    # SNR weight: alpha_bar(t) = exp(2 * log_mean_coeff(t)), active only when t < t_thresh
    mean_coeff, _ = sde_marginal_prob(torch.ones((B, 1), device=device), t)
    alpha_bar = (mean_coeff.squeeze(-1) ** 2).clamp(0.0, 1.0)  # [B]
    active = (t < t_thresh).float() * alpha_bar  # [B]
    w_denom = active.sum().clamp(min=1e-4)

    # 1. Kinematics & comfort smoothness (anchored at ego origin [0, 0])
    zero_xy = torch.zeros((B, 1, 2), device=device, dtype=pred_ego_phys.dtype)
    xy = torch.cat([zero_xy, pred_ego_phys[:, :, :2]], dim=1)  # [B, 81, 2]
    vel = (xy[:, 1:] - xy[:, :-1]) / dt  # [B, 80, 2]
    acc = (vel[:, 1:] - vel[:, :-1]) / dt  # [B, 79, 2]
    jerk = (acc[:, 1:] - acc[:, :-1]) / dt  # [B, 78, 2]

    # Ground-truth jerk/acc reference so we don't over-damp sharp valid maneuvers
    gt_xy = torch.cat([zero_xy, gt_ego_phys[:, :, :2]], dim=1)
    gt_vel = (gt_xy[:, 1:] - gt_xy[:, :-1]) / dt
    gt_acc = (gt_vel[:, 1:] - gt_vel[:, :-1]) / dt
    gt_jerk = (gt_acc[:, 1:] - gt_acc[:, :-1]) / dt

    cs = pred_ego_phys[:, :79, 2:4]
    cs_norm = torch.sqrt((cs ** 2).sum(dim=-1, keepdim=True) + 1e-6)
    u = cs / cs_norm
    n = torch.stack([-u[..., 1], u[..., 0]], dim=-1)

    a_lon = (acc * u).sum(dim=-1)
    a_lat = (acc * n).sum(dim=-1)
    j_lon = (jerk * u[:, :78]).sum(dim=-1)
    j_mag = torch.sqrt((jerk ** 2).sum(dim=-1) + 1e-6)
    gt_j_mag = torch.sqrt((gt_jerk ** 2).sum(dim=-1) + 1e-6)

    # Robust Huber (Smooth-L1) hinge above nuPlan comfort thresholds (avoids 3rd-diff quadratic blowup)
    def _huber_hinge(excess: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
        return F.smooth_l1_loss(excess, torch.zeros_like(excess), reduction="none", beta=beta)

    lon_acc_exc = _huber_hinge(F.relu(a_lon - 2.3)) + _huber_hinge(F.relu(-a_lon - 3.9))
    lat_acc_exc = _huber_hinge(F.relu(a_lat.abs() - 2.4))
    lon_jerk_exc = _huber_hinge(F.relu(j_lon.abs() - 3.2))
    # Excess jerk over max(1.5, gt_j_mag + 0.3) -> trims spurious diffusion jitter without blunting real maneuvers
    rel_jerk_exc = _huber_hinge(F.relu(j_mag - torch.maximum(torch.full_like(gt_j_mag, 1.5), gt_j_mag + 0.3)))

    # Heading unit-norm & tangent alignment when moving (v > 1.5 m/s)
    unit_norm_pen = ((pred_ego_phys[:, :, 2:4].pow(2).sum(dim=-1) - 1.0).pow(2)).mean(dim=-1)
    speed = torch.sqrt((vel ** 2).sum(dim=-1) + 1e-6)
    v_dir = vel / speed.unsqueeze(-1)
    h_dir = pred_ego_phys[:, :, 2:4] / torch.sqrt((pred_ego_phys[:, :, 2:4] ** 2).sum(dim=-1, keepdim=True) + 1e-6)
    moving = (speed > 1.5).float()
    align_pen = ((1.0 - (v_dir * h_dir).sum(dim=-1).clamp(-1.0, 1.0)) * moving).sum(dim=-1) / moving.sum(dim=-1).clamp(min=1.0)

    if no_abs_damping:
        # Pure high-frequency jitter trimming + kinematic heading alignment (ZERO speed/cornering damping!)
        rel_jerk_only = _huber_hinge(F.relu(j_mag - torch.maximum(torch.full_like(gt_j_mag, 2.0), gt_j_mag + 0.5)))
        kin_per_sample = (
            0.35 * rel_jerk_only.mean(dim=-1)
            + 0.20 * unit_norm_pen
            + 0.80 * align_pen
        )
    else:
        kin_per_sample = (
            0.4 * lon_acc_exc.mean(dim=-1)
            + 0.4 * lat_acc_exc.mean(dim=-1)
            + 0.25 * lon_jerk_exc.mean(dim=-1)
            + 0.35 * rel_jerk_exc.mean(dim=-1)
            + 0.2 * unit_norm_pen
            + 1.0 * align_pen
        )  # [B]
    kin_loss = (kin_per_sample * active).sum() / w_denom

    # 2. Differentiable multi-circle ego-neighbor collision margin loss (0-5s window)
    H = 50
    nb_xy = nb_future_xyh[:, :, :H, :2]  # [B, N, H, 2]
    nb_h = nb_future_xyh[:, :, :H, 2]    # [B, N, H]
    nb_valid = (nb_xy.abs().sum(dim=-1) > 1e-4)  # [B, N, H]

    nb_w = nb_past_raw[:, : nb_xy.shape[1], -1, 6].clamp(0.6, 3.0)  # [B, N]
    nb_l = nb_past_raw[:, : nb_xy.shape[1], -1, 7].clamp(0.8, 12.0)  # [B, N]
    nb_r = nb_w * 0.5  # [B, N]
    nb_off = (nb_l * 0.30).clamp(0.0, 3.5)  # [B, N]

    ego_offsets = torch.tensor([-1.5 + 1.4, 0.0 + 1.4, 1.5 + 1.4], device=device, dtype=pred_ego_phys.dtype)
    ego_r = 1.15
    mult = torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=pred_ego_phys.dtype)

    # Neighbor circle centers: [B, N, H, 3, 2]
    nb_cs = torch.stack([torch.cos(nb_h), torch.sin(nb_h)], dim=-1)
    nb_centers = nb_xy.unsqueeze(3) + (nb_off[:, :, None, None, None] * mult[None, None, None, :, None]) * nb_cs.unsqueeze(3)

    # Check GT ego clearance (no grad) -> mask out noisy samples where GT itself overlaps
    with torch.no_grad():
        gt_u = gt_ego_phys[:, :H, 2:4] / torch.sqrt((gt_ego_phys[:, :H, 2:4] ** 2).sum(dim=-1, keepdim=True) + 1e-6)
        gt_c = gt_ego_phys[:, :H, :2].unsqueeze(2) + ego_offsets[None, None, :, None] * gt_u.unsqueeze(2)  # [B, H, 3, 2]
        gt_diff = gt_c[:, None, :, :, None, :] - nb_centers[:, :, :, None, :, :]
        gt_dist = torch.sqrt((gt_diff ** 2).sum(dim=-1) + 1e-6).amin(dim=(-1, -2))  # [B, N, H]
        gt_clr = torch.where(nb_valid, gt_dist - (ego_r + nb_r[:, :, None]), torch.full_like(gt_dist, 10.0))
        gt_safe_mask = (gt_clr.amin(dim=(-1, -2)) > 0.20).float()  # [B]

    pred_u = pred_ego_phys[:, :H, 2:4] / torch.sqrt((pred_ego_phys[:, :H, 2:4] ** 2).sum(dim=-1, keepdim=True) + 1e-6)
    pred_c = pred_ego_phys[:, :H, :2].unsqueeze(2) + ego_offsets[None, None, :, None] * pred_u.unsqueeze(2)  # [B, H, 3, 2]
    pred_diff = pred_c[:, None, :, :, None, :] - nb_centers[:, :, :, None, :, :]
    pred_dist = torch.sqrt((pred_diff ** 2).sum(dim=-1) + 1e-6)  # [B, N, H, 3, 3]
    pred_clr = pred_dist - (ego_r + nb_r[:, :, None, None, None])
    # Penalize penetration below 0.45m safety margin
    pen = F.relu(0.45 - pred_clr).pow(2).amax(dim=(-1, -2))  # [B, N, H]
    pen = torch.where(nb_valid, pen, torch.zeros_like(pen))
    col_per_sample = pen.amax(dim=1).mean(dim=-1) * gt_safe_mask  # [B]
    col_loss = (col_per_sample * active).sum() / w_denom

    with torch.no_grad():
        min_pred_clr = torch.where(nb_valid, pred_clr.amin(dim=(-1, -2)), torch.full_like(gt_clr, 10.0)).amin(dim=(-1, -2))
        col_rate = (((min_pred_clr < 0.0) & (gt_safe_mask > 0.5)).float() * active).sum() / w_denom
        ade_5s = (torch.norm(pred_ego_phys[:, :H, :2] - gt_ego_phys[:, :H, :2], dim=-1).mean(dim=-1) * active).sum() / w_denom
        jerk_p95_val = (torch.quantile(j_mag, 0.95, dim=-1) * active).sum() / w_denom

    stats = {
        "ade_5s": float(ade_5s.item()),
        "jerk_p95": float(jerk_p95_val.item()),
        "col_rate": float(col_rate.item()),
    }
    return kin_loss, col_loss, stats


def prepare_batch_tensors(batch, device: torch.device, obs_normalizer, aug: Optional[StatePerturbation] = None):
    inputs = {
        "ego_current_state": batch[0].to(device),
        "neighbor_agents_past": batch[2].to(device),
        "lanes": batch[4].to(device),
        "lanes_speed_limit": batch[5].to(device),
        "lanes_has_speed_limit": batch[6].to(device),
        "route_lanes": batch[7].to(device),
        "route_lanes_speed_limit": batch[8].to(device),
        "route_lanes_has_speed_limit": batch[9].to(device),
        "static_objects": batch[10].to(device),
    }
    ego_future_raw = batch[1].to(device)      # [B, 80, 3]
    nb_future_raw = batch[3].to(device)       # [B, 10, 80, 3]
    loser_xy_cs = batch[11].to(device)        # [B, 80, 4]
    has_loser = batch[12].to(device)          # [B]
    margin = batch[13].to(device)             # [B]

    # Save raw neighbor past sizes & future positions BEFORE normalization for physical collision metric
    if aug is not None:
        inputs, ego_future_raw, nb_future_raw = aug(inputs, ego_future_raw, nb_future_raw)

    nb_past_raw = inputs["neighbor_agents_past"].clone()
    nb_future_xyh = nb_future_raw.clone()

    ego_future = torch.cat(
        [
            ego_future_raw[..., :2],
            torch.stack([ego_future_raw[..., 2].cos(), ego_future_raw[..., 2].sin()], dim=-1),
        ],
        dim=-1,
    )
    nb_mask = torch.sum(torch.ne(nb_future_raw[..., :3], 0), dim=-1) == 0
    nb_future = torch.cat(
        [
            nb_future_raw[..., :2],
            torch.stack([nb_future_raw[..., 2].cos(), nb_future_raw[..., 2].sin()], dim=-1),
        ],
        dim=-1,
    )
    nb_future[nb_mask] = 0.0

    inputs_norm = obs_normalizer(inputs)
    return inputs_norm, ego_future, nb_future, nb_mask, nb_future_xyh, nb_past_raw, loser_xy_cs, has_loser, margin


def run_dit_with_cached_enc(
    dit_module: nn.Module,
    x_t: torch.Tensor,
    t: torch.Tensor,
    encoding: torch.Tensor,
    route_encoding: torch.Tensor,
    neighbor_current_mask: torch.Tensor,
) -> torch.Tensor:
    """Fast DiT forward injecting precomputed frozen `encoding` and `route_encoding`."""
    B, P, _ = x_t.shape
    h = dit_module.preproj(x_t)
    x_emb = torch.cat(
        [
            dit_module.agent_embedding.weight[0:1, :],
            dit_module.agent_embedding.weight[1:2, :].expand(P - 1, -1),
        ],
        dim=0,
    )
    h = h + x_emb.unsqueeze(0).expand(B, -1, -1)
    y = route_encoding + dit_module.t_embedder(t)

    ego_mask = torch.zeros((B, 1), dtype=torch.bool, device=x_t.device)
    attn_mask = torch.cat([ego_mask, neighbor_current_mask], dim=1)
    for block in dit_module.blocks:
        h = block(h, encoding, y, attn_mask)
    return dit_module.final_layer(h, y)


def forward_step(
    model: nn.Module,
    ref_dit: nn.Module,
    batch,
    config,
    args,
    device: torch.device,
    aug: Optional[StatePerturbation] = None,
    fixed_t: Optional[float] = None,
):
    inputs_norm, ego_future, nb_future, nb_future_mask, nb_future_xyh, nb_past_raw, loser_xy_cs, has_loser, _ = (
        prepare_batch_tensors(batch, device, config.observation_normalizer, aug=aug)
    )
    state_norm = config.state_normalizer
    sde_mp = model.sde.marginal_prob

    B, Pn, T, _ = nb_future.shape
    P = 1 + Pn
    ego_cur = inputs_norm["ego_current_state"][:, :4]
    nb_cur = inputs_norm["neighbor_agents_past"][:, :Pn, -1, :4]
    nb_cur_mask = torch.sum(torch.ne(nb_cur, 0), dim=-1) == 0
    nb_full_mask = torch.cat([nb_cur_mask.unsqueeze(-1), nb_future_mask], dim=-1)
    nb_future_valid = ~nb_future_mask

    gt_future = torch.cat([ego_future[:, None], nb_future], dim=1)  # [B, P, 80, 4]
    cur_states = torch.cat([ego_cur[:, None], nb_cur], dim=1)      # [B, P, 4]
    all_gt = torch.cat([cur_states[:, :, None, :], state_norm(gt_future)], dim=2)  # [B, P, 81, 4]
    all_gt[:, 1:][nb_full_mask] = 0.0

    # Frozen Encoder + RouteEncoder under no_grad (100% frozen!)
    with torch.no_grad():
        encoding = model.encoder(inputs_norm)["encoding"]
        route_encoding = model.decoder.decoder.dit.route_encoder(inputs_norm["route_lanes"])

    eps = 1e-3
    if fixed_t is not None:
        t = torch.full((B,), fixed_t, device=device, dtype=torch.float32)
    else:
        t = torch.rand(B, device=device) * (1.0 - eps) + eps
    z = torch.randn_like(gt_future)

    mean_w, std_w = sde_mp(all_gt[:, :, 1:, :], t)
    std_v = std_w.view(B, 1, 1, 1)
    x_t_w = torch.cat([all_gt[:, :, :1, :], mean_w + std_v * z], dim=2).reshape(B, P, -1)

    dit = model.decoder.decoder.dit
    pred_w = run_dit_with_cached_enc(dit, x_t_w, t, encoding, route_encoding, nb_cur_mask).reshape(B, P, T + 1, 4)[:, :, 1:, :]

    with torch.no_grad():
        ref_w = run_dit_with_cached_enc(ref_dit, x_t_w, t, encoding, route_encoding, nb_cur_mask).reshape(B, P, T + 1, 4)[:, :, 1:, :]

    # Standard x_start diffusion losses
    dpm_err = (pred_w - all_gt[:, :, 1:, :]).pow(2).sum(dim=-1)  # [B, P, T]
    ego_diff_loss = dpm_err[:, 0, :].mean()
    nb_valid_err = dpm_err[:, 1:, :][nb_future_valid]
    nb_diff_loss = nb_valid_err.mean() if nb_valid_err.numel() > 0 else torch.tensor(0.0, device=device)

    # Reference KL anchor (prevents forgetting 1M-sample pretraining)
    ref_kl_loss = (pred_w - ref_w).pow(2).sum(dim=-1).mean()

    # Differentiable physical kinematics & collision losses on ego x_0 prediction
    pred_ego_phys = state_norm.inverse(pred_w)[:, 0, :, :]  # [B, 80, 4]
    kin_loss, col_loss, phys_stats = compute_differentiable_physics_losses(
        pred_ego_phys, ego_future, nb_future_xyh, nb_past_raw, t, sde_mp,
        no_abs_damping=getattr(args, "no_abs_damping", False),
    )

    # Optional Diffusion-DPO loss on mined (Winner=GT, Loser=BadRollout) pairs
    # Note: if StatePerturbation `aug` is active, compute DPO cleanly on unperturbed raw batch
    # so `loser_xy_cs` remains in the exact ego-centric frame!
    dpo_loss = torch.tensor(0.0, device=device)
    dpo_acc = 0.0
    if args.mode == "dpo" and has_loser.sum().item() > 0.5:
        if aug is not None:
            # Re-extract clean unperturbed tensors ONLY for the paired indices
            in_clean, ef_clean, nbf_clean, nbfm_clean, _, _, l_clean, hl_clean, _ = prepare_batch_tensors(
                batch, device, config.observation_normalizer, aug=None
            )
            idx = torch.where(hl_clean > 0.5)[0]
            ec_c = in_clean["ego_current_state"][idx, :4]
            nbc_c = in_clean["neighbor_agents_past"][idx, :Pn, -1, :4]
            nbcm_c = torch.sum(torch.ne(nbc_c, 0), dim=-1) == 0
            nbfm_full_c = torch.cat([nbcm_c.unsqueeze(-1), nbfm_clean[idx]], dim=-1)
            gt_f_c = torch.cat([ef_clean[idx, None], nbf_clean[idx]], dim=1)
            cur_c = torch.cat([ec_c[:, None], nbc_c], dim=1)
            all_gt_c = torch.cat([cur_c[:, :, None, :], state_norm(gt_f_c)], dim=2)
            all_gt_c[:, 1:][nbfm_full_c] = 0.0

            gt_l_c = gt_f_c.clone()
            gt_l_c[:, 0, :, :] = l_clean[idx]
            all_loser_c = torch.cat([cur_c[:, :, None, :], state_norm(gt_l_c)], dim=2)
            all_loser_c[:, 1:][nbfm_full_c] = 0.0

            sub_in = {k: v[idx] for k, v in in_clean.items()}
            with torch.no_grad():
                enc_c = model.encoder(sub_in)["encoding"]
                route_c = model.decoder.decoder.dit.route_encoder(sub_in["route_lanes"])

            t_c = t[idx]
            z_c = z[idx]
            mw_c, sw_c = sde_mp(all_gt_c[:, :, 1:, :], t_c)
            ml_c, sl_c = sde_mp(all_loser_c[:, :, 1:, :], t_c)
            xt_w_c = torch.cat([all_gt_c[:, :, :1, :], mw_c + sw_c.view(-1, 1, 1, 1) * z_c], dim=2).reshape(len(idx), P, -1)
            xt_l_c = torch.cat([all_loser_c[:, :, :1, :], ml_c + sl_c.view(-1, 1, 1, 1) * z_c], dim=2).reshape(len(idx), P, -1)

            pw_c = run_dit_with_cached_enc(dit, xt_w_c, t_c, enc_c, route_c, nbcm_c).reshape(len(idx), P, T + 1, 4)[:, 0, 1:, :]
            pl_c = run_dit_with_cached_enc(dit, xt_l_c, t_c, enc_c, route_c, nbcm_c).reshape(len(idx), P, T + 1, 4)[:, 0, 1:, :]
            with torch.no_grad():
                rw_c = run_dit_with_cached_enc(ref_dit, xt_w_c, t_c, enc_c, route_c, nbcm_c).reshape(len(idx), P, T + 1, 4)[:, 0, 1:, :]
                rl_c = run_dit_with_cached_enc(ref_dit, xt_l_c, t_c, enc_c, route_c, nbcm_c).reshape(len(idx), P, T + 1, 4)[:, 0, 1:, :]

            err_theta_w = (pw_c - all_gt_c[:, 0, 1:]).pow(2).sum(dim=-1).mean(dim=-1)
            err_ref_w = (rw_c - all_gt_c[:, 0, 1:]).pow(2).sum(dim=-1).mean(dim=-1)
            err_theta_l = (pl_c - all_loser_c[:, 0, 1:]).pow(2).sum(dim=-1).mean(dim=-1)
            err_ref_l = (rl_c - all_loser_c[:, 0, 1:]).pow(2).sum(dim=-1).mean(dim=-1)
        else:
            pair_mask = has_loser > 0.5
            gt_loser_future = gt_future.clone()
            gt_loser_future[pair_mask, 0, :, :] = loser_xy_cs[pair_mask]
            all_loser = torch.cat([cur_states[:, :, None, :], state_norm(gt_loser_future)], dim=2)
            all_loser[:, 1:][nb_full_mask] = 0.0

            idx = torch.where(pair_mask)[0]
            mean_l, std_l = sde_mp(all_loser[idx, :, 1:, :], t[idx])
            std_lv = std_l.view(-1, 1, 1, 1)
            x_t_l = torch.cat([all_loser[idx, :, :1, :], mean_l + std_lv * z[idx]], dim=2).reshape(len(idx), P, -1)

            pred_l = run_dit_with_cached_enc(
                dit, x_t_l, t[idx], encoding[idx], route_encoding[idx], nb_cur_mask[idx]
            ).reshape(len(idx), P, T + 1, 4)[:, 0, 1:, :]
            with torch.no_grad():
                ref_l = run_dit_with_cached_enc(
                    ref_dit, x_t_l, t[idx], encoding[idx], route_encoding[idx], nb_cur_mask[idx]
                ).reshape(len(idx), P, T + 1, 4)[:, 0, 1:, :]

            err_theta_w = (pred_w[idx, 0] - all_gt[idx, 0, 1:]).pow(2).sum(dim=-1).mean(dim=-1)
            err_ref_w = (ref_w[idx, 0] - all_gt[idx, 0, 1:]).pow(2).sum(dim=-1).mean(dim=-1)
            err_theta_l = (pred_l - all_loser[idx, 0, 1:]).pow(2).sum(dim=-1).mean(dim=-1)
            err_ref_l = (ref_l - all_loser[idx, 0, 1:]).pow(2).sum(dim=-1).mean(dim=-1)

        # Standard Diffusion-DPO objective (Wallace et al. CVPR 2024):
        diff_w = err_theta_w - err_ref_w
        diff_l = err_theta_l - err_ref_l
        logits = -args.dpo_beta * (diff_w - diff_l)
        dpo_loss = -F.logsigmoid(logits).mean()
        dpo_acc = float((logits > 0).float().mean().item())

    if args.mode == "dpo":
        total_loss = (
            args.w_dpo * dpo_loss
            + args.w_sft * ego_diff_loss
            + args.w_nb * nb_diff_loss
            + args.w_ref * ref_kl_loss
            + args.w_kin * kin_loss
            + args.w_col * col_loss
        )
    else:
        total_loss = (
            args.w_sft * ego_diff_loss
            + args.w_nb * nb_diff_loss
            + args.w_ref * ref_kl_loss
            + args.w_kin * kin_loss
            + args.w_col * col_loss
        )

    metrics = {
        "total_loss": float(total_loss.item()),
        "ego_diff": float(ego_diff_loss.item()),
        "nb_diff": float(nb_diff_loss.item()),
        "ref_kl": float(ref_kl_loss.item()),
        "kin_loss": float(kin_loss.item()),
        "col_loss": float(col_loss.item()),
        "dpo_loss": float(dpo_loss.item()),
        "dpo_acc": dpo_acc,
        **phys_stats,
    }
    return total_loss, metrics


@torch.no_grad()
def evaluate_open_loop_val(model: nn.Module, ref_dit: nn.Module, val_loader: DataLoader, config, args, device: torch.device) -> Dict[str, float]:
    """Deterministic Open-Loop Val evaluation (fixed seed across epochs for clean curves)."""
    model.eval()
    rng_state = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device)
    torch.manual_seed(2026)
    torch.cuda.manual_seed(2026)

    agg: Dict[str, List[float]] = {}
    # Evaluate at fixed low-noise probe t=0.15 (measures geometric accuracy, jerk & collision cleanly)
    # plus uniform random t (measures full diffusion loss)
    for batch in val_loader:
        _, m_rand = forward_step(model, ref_dit, batch, config, args, device, aug=None, fixed_t=None)
        _, m_low = forward_step(model, ref_dit, batch, config, args, device, aug=None, fixed_t=0.15)
        rec = {
            "val_ego_diff": m_rand["ego_diff"],
            "val_nb_diff": m_rand["nb_diff"],
            "val_ref_kl": m_rand["ref_kl"],
            "val_kin_low_t": m_low["kin_loss"],
            "val_col_low_t": m_low["col_loss"],
            "val_ade5_low_t": m_low["ade_5s"],
            "val_jerk_p95_low_t": m_low["jerk_p95"],
            "val_col_rate_low_t": m_low["col_rate"],
        }
        for k, v in rec.items():
            agg.setdefault(k, []).append(v)

    torch.set_rng_state(rng_state)
    torch.cuda.set_rng_state(cuda_rng, device)
    return {k: float(np.mean(v)) for k, v in agg.items()}


def export_merged_onnx_bundle(
    merged_model: nn.Module,
    config,
    base_onnx_dir: str,
    out_onnx_dir: str,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Export merged DiT weights to `dit_denoiser.onnx`, copy bit-identical `encoder.onnx`
    from P1 (since Encoder + RouteEncoder were strictly frozen), and verify FP32 parity.
    """
    os.makedirs(out_onnx_dir, exist_ok=True)
    merged_model.eval().to(device)

    enc_wrapper = StaticEncoderWrapper(merged_model).eval().to(device)
    dit_wrapper = StaticDiTWrapper(merged_model).eval().to(device)
    inputs = build_dummy_inputs(config, batch_size=1, device=device, density="realistic", seed=42)
    verify_wrapper_equivalence(merged_model, enc_wrapper, dit_wrapper, inputs)

    # Reuse P1's bit-identical encoder.onnx (zero change because Encoder + RouteEncoder are frozen)
    src_enc = os.path.join(base_onnx_dir, "encoder.onnx")
    dst_enc = os.path.join(out_onnx_dir, "encoder.onnx")
    shutil.copy2(src_enc, dst_enc)

    dit_path = os.path.join(out_onnx_dir, "dit_denoiser.onnx")
    enc_args = (
        inputs["neighbor_agents_past"],
        inputs["static_objects"],
        inputs["lanes"],
        inputs["lanes_speed_limit"],
        inputs["lanes_has_speed_limit"],
        inputs["route_lanes"],
    )
    with torch.no_grad():
        enc_out, route_out = enc_wrapper(*enc_args)
    B = 1
    P = 1 + config.predicted_neighbor_num
    out_dim = (config.future_len + 1) * 4
    dummy_x = torch.randn(B, P, out_dim, device=device)
    dummy_t = torch.tensor([0.5], device=device, dtype=torch.float32)
    nb_cur = inputs["neighbor_agents_past"][:, : config.predicted_neighbor_num, -1, :4]
    nb_mask = torch.sum(torch.ne(nb_cur, 0), dim=-1) == 0

    prev_fast = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad():
            torch.onnx.export(
                dit_wrapper,
                (dummy_x, dummy_t, enc_out, route_out, nb_mask),
                dit_path,
                input_names=["x", "t", "cross_c", "route_encoding", "neighbor_current_mask"],
                output_names=["x_out"],
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_fast)

    inspect_onnx_graph(dit_path)

    # Verify ONNX Runtime FP32 IEEE output vs merged PyTorch output
    import onnxruntime as ort

    sess = ort.InferenceSession(
        dit_path,
        providers=[("CUDAExecutionProvider", {"use_tf32": 0}), "CPUExecutionProvider"],
    )
    ort_out = sess.run(
        ["x_out"],
        {
            "x": dummy_x.cpu().numpy(),
            "t": dummy_t.cpu().numpy(),
            "cross_c": enc_out.cpu().numpy(),
            "route_encoding": route_out.cpu().numpy(),
            "neighbor_current_mask": nb_mask.cpu().numpy(),
        },
    )[0]
    with torch.no_grad():
        pt_out = dit_wrapper(dummy_x, dummy_t, enc_out, route_out, nb_mask).cpu().numpy()
    max_diff = float(np.abs(ort_out - pt_out).max())
    print(f"[P3 ONNX Export Verification] Merged PyTorch vs ORT FP32(IEEE) max_abs_diff = {max_diff:.3e}")
    assert max_diff < 1e-4, f"ONNX parity mismatch: {max_diff}"
    return {
        "dit_onnx_size_mb": round(os.path.getsize(dit_path) / (1024 ** 2), 2),
        "pt_vs_ort_max_abs_diff": max_diff,
    }


def main():
    parser = argparse.ArgumentParser(description="Train P3 DiT Decoder LoRA (SFT or DPO) and merge into static ONNX.")
    parser.add_argument("--mode", type=str, choices=["sft", "dpo"], required=True)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default="/mnt/e/nuplan_work/p3_cache")
    parser.add_argument("--dpo-pairs", type=str, default="/mnt/e/nuplan_work/p3_cache/dpo_pairs_train.npz")
    parser.add_argument("--args-json", type=str, default=str(REPO_ROOT / "checkpoints" / "args.json"))
    parser.add_argument("--ckpt", type=str, default=str(REPO_ROOT / "checkpoints" / "model.pth"))
    parser.add_argument("--base-onnx-dir", type=str, default=str(REPO_ROOT / "deploy" / "artifacts"))
    parser.add_argument("--out-root", type=str, default=str(REPO_ROOT / "deploy" / "artifacts" / "p3_runs"))

    # LoRA config
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-mlp", action="store_true")

    # Optimization
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--augment-prob", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    # Loss weights
    parser.add_argument("--dpo-beta", type=float, default=2.0)
    parser.add_argument("--w-dpo", type=float, default=0.5)
    parser.add_argument("--w-sft", type=float, default=1.0)
    parser.add_argument("--w-nb", type=float, default=0.3)
    parser.add_argument("--w-ref", type=float, default=0.15)
    parser.add_argument("--w-kin", type=float, default=0.15)
    parser.add_argument("--w-col", type=float, default=0.8)
    parser.add_argument("--no-abs-damping", action="store_true", help="Disable absolute lon/lat acc damping (avoids timid under-steering)")
    parser.add_argument("--dpo-geo-safety-only", action="store_true", help="Keep only collision / lateral-drift / severe-ADE DPO pairs")
    parser.add_argument("--only-dpo-pairs", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out_root) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(os.path.join(args.cache_dir, "train_list.json"), "r", encoding="utf-8") as f:
        train_files = json.load(f)
    with open(os.path.join(args.cache_dir, "val_list.json"), "r", encoding="utf-8") as f:
        val_files = json.load(f)

    dpo_loser_map: Dict[str, np.ndarray] = {}
    dpo_margin_map: Dict[str, float] = {}
    if args.mode == "dpo":
        dpo_npz = np.load(args.dpo_pairs, allow_pickle=False)
        train_dir = os.path.join(args.cache_dir, "train")
        for fname, loser, m, tag in zip(dpo_npz["files"], dpo_npz["losers_xy_cs"], dpo_npz["margins"], dpo_npz["tags"]):
            f_str = str(fname)
            if args.dpo_geo_safety_only:
                is_col = str(tag) == "collision"
                if not is_col:
                    gt = np.load(os.path.join(train_dir, f_str))["ego_agent_future"].astype(np.float32)
                    disp = np.linalg.norm(loser[:50, :2] - gt[:50, :2], axis=-1)
                    u = np.stack([np.cos(gt[:50, 2]), np.sin(gt[:50, 2])], axis=-1)
                    n = np.stack([-u[:, 1], u[:, 0]], axis=-1)
                    max_lat = float(np.abs(((loser[:50, :2] - gt[:50, :2]) * n).sum(axis=-1)).max())
                    if not (max_lat > 1.2 or float(disp.mean()) > 2.2):
                        continue
            dpo_loser_map[f_str] = loser
            dpo_margin_map[f_str] = float(m)
        print(f"Loaded {len(dpo_loser_map)} mined DPO pairs from {args.dpo_pairs} (geo_safety_only={args.dpo_geo_safety_only})")

    train_ds = P3CacheDataset(
        os.path.join(args.cache_dir, "train"),
        train_files,
        dpo_loser_map=dpo_loser_map if args.mode == "dpo" else None,
        dpo_margin_map=dpo_margin_map if args.mode == "dpo" else None,
        only_dpo_pairs=args.only_dpo_pairs and args.mode == "dpo",
    )
    val_ds = P3CacheDataset(os.path.join(args.cache_dir, "val"), val_files)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    model, config = load_model(args.args_json, args.ckpt, device=str(device))
    model.eval()
    ref_dit = copy.deepcopy(model.decoder.decoder.dit).eval().to(device)
    for p in ref_dit.parameters():
        p.requires_grad = False

    lora_cfg = LoRAConfig(
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        target_attn=True,
        target_cross_attn=True,
        target_mlp=args.target_mlp,
        target_final_layer=True,
        target_adaln=False,
    )
    inject_dit_lora(model, lora_cfg)
    pstats = count_lora_parameters(model)
    print(f"\n=== P3 LoRA Run: {args.run_name} (mode={args.mode}) ===")
    print(f"  Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")
    print(f"  LoRA params: {pstats}")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(10, len(train_loader))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
        return (args.min_lr / args.lr) + (1.0 - args.min_lr / args.lr) * cos_val

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    aug = StatePerturbation(augment_prob=args.augment_prob, device=device) if args.augment_prob > 0.0 else None

    # EMA over trainable LoRA parameters only (ultra-lightweight)
    ema_state = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    def apply_ema_to_model():
        backup = {}
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in ema_state:
                    backup[n] = p.detach().clone()
                    p.copy_(ema_state[n])
        return backup

    def restore_from_backup(backup):
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in backup:
                    p.copy_(backup[n])

    # Epoch 0 baseline eval on Open-Loop Val
    history = []
    val0 = evaluate_open_loop_val(model, ref_dit, val_loader, config, args, device)
    print(
        f"  [Epoch  0/{args.epochs}] VAL ego_diff={val0['val_ego_diff']:.4f} | "
        f"ade5={val0['val_ade5_low_t']:.3f}m | jerk_p95={val0['val_jerk_p95_low_t']:.3f} | "
        f"kin={val0['val_kin_low_t']:.4f} | col={val0['val_col_low_t']:.5f} (rate={100*val0['val_col_rate_low_t']:.2f}%)"
    )
    history.append({"epoch": 0, "lr": 0.0, **val0})

    best_score = float("inf")
    best_ema_state = None
    best_epoch = 0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        # Keep frozen Encoder & RouteEncoder strictly in eval() mode (no dropout noise!)
        model.encoder.eval()
        model.decoder.decoder.dit.route_encoder.eval()

        ep_metrics: Dict[str, List[float]] = {}
        ep_t0 = time.time()

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss, m = forward_step(model, ref_dit, batch, config, args, device, aug=aug, fixed_t=None)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()

            # Update EMA
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in ema_state:
                        ema_state[n].mul_(args.ema_decay).add_(p.detach(), alpha=1.0 - args.ema_decay)

            for k, v in m.items():
                ep_metrics.setdefault(k, []).append(v)

        train_avg = {f"train_{k}": float(np.mean(v)) for k, v in ep_metrics.items()}

        # Evaluate EMA weights on Open-Loop Val
        backup = apply_ema_to_model()
        val_avg = evaluate_open_loop_val(model, ref_dit, val_loader, config, args, device)
        restore_from_backup(backup)

        # Composite Val selection score: diffusion accuracy + kinematics + collision safety
        val_select = (
            val_avg["val_ego_diff"]
            + 0.25 * val_avg["val_kin_low_t"]
            + 1.5 * val_avg["val_col_low_t"]
        )
        cur_lr = float(optimizer.param_groups[0]["lr"])
        row = {"epoch": epoch, "lr": cur_lr, "val_select": val_select, **train_avg, **val_avg}
        history.append(row)

        is_best = val_select < best_score
        if is_best:
            best_score = val_select
            best_epoch = epoch
            best_ema_state = {k: v.detach().cpu().clone() for k, v in ema_state.items()}

        dpo_str = f" dpo={train_avg['train_dpo_loss']:.3f}(acc={100*train_avg['train_dpo_acc']:.1f}%)" if args.mode == "dpo" else ""
        print(
            f"  [Epoch {epoch:2d}/{args.epochs}] {time.time()-ep_t0:4.1f}s lr={cur_lr:.2e} | "
            f"TR loss={train_avg['train_total_loss']:.4f} ego={train_avg['train_ego_diff']:.4f}{dpo_str} | "
            f"VAL ego={val_avg['val_ego_diff']:.4f} ade5={val_avg['val_ade5_low_t']:.3f}m "
            f"jerk={val_avg['val_jerk_p95_low_t']:.3f} kin={val_avg['val_kin_low_t']:.4f} "
            f"col={val_avg['val_col_low_t']:.5f} (rate={100*val_avg['val_col_rate_low_t']:.2f}%)"
            f"{'  *BEST*' if is_best else ''}",
            flush=True,
        )

    # Restore best EMA LoRA weights, save adapter, merge algebraically, export static ONNX
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in best_ema_state:
                p.copy_(best_ema_state[n].to(device))
    model.eval()

    adapter_path = str(out_dir / "lora_adapter.pt")
    save_lora_adapter(model, lora_cfg, adapter_path, extra={"best_epoch": best_epoch, "args": vars(args)})

    # Verify algebraic merge equivalence before saving
    dummy_in = build_dummy_inputs(config, batch_size=1, device=str(device), density="realistic", seed=77)
    P = 1 + config.predicted_neighbor_num
    out_dim = (config.future_len + 1) * 4
    dummy_x = torch.randn(1, P, out_dim, device=device)
    dummy_t = torch.tensor([0.3], device=device)
    nb_cur = dummy_in["neighbor_agents_past"][:, : config.predicted_neighbor_num, -1, :4]
    nb_mask = torch.sum(torch.ne(nb_cur, 0), dim=-1) == 0

    prev_fast = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    with torch.no_grad():
        enc_check = model.encoder(dummy_in)["encoding"]
        unmerged_out = model.decoder.decoder.dit(dummy_x, dummy_t, enc_check, dummy_in["route_lanes"], nb_mask)
        merge_and_unload_dit_lora(model)
        merged_out = model.decoder.decoder.dit(dummy_x, dummy_t, enc_check, dummy_in["route_lanes"], nb_mask)
    torch.backends.mha.set_fastpath_enabled(prev_fast)

    merge_diff = float((unmerged_out - merged_out).abs().max().item())
    print(f"\n[P3 Algebraic Merge Check] Unmerged vs Merged max_abs_diff = {merge_diff:.3e}")
    assert merge_diff < 1e-5, f"Merge diff too large: {merge_diff}"

    merged_ckpt_path = str(out_dir / "model_merged.pth")
    torch.save({"model": model.state_dict()}, merged_ckpt_path)

    onnx_dir = str(out_dir / "onnx")
    export_stats = export_merged_onnx_bundle(model, config, args.base_onnx_dir, onnx_dir, device=str(device))

    summary = {
        "run_name": args.run_name,
        "mode": args.mode,
        "lora_config": lora_cfg.to_dict(),
        "param_stats": pstats,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "best_epoch": best_epoch,
        "train_elapsed_s": round(time.time() - t_start, 1),
        "merge_max_abs_diff": merge_diff,
        "export_stats": export_stats,
        "epoch0_val": history[0],
        "best_val": history[best_epoch],
        "final_val": history[-1],
        "cli_args": vars(args),
    }
    with open(out_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with open(out_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== P3 RUN COMPLETE: {args.run_name} ===")
    print(f"  Best epoch: {best_epoch}/{args.epochs} | Elapsed: {summary['train_elapsed_s']}s")
    print(f"  Adapter:    {adapter_path} ({os.path.getsize(adapter_path)/1024:.1f} KB)")
    print(f"  Merged ONNX:{onnx_dir} (dit={export_stats['dit_onnx_size_mb']} MB, parity={export_stats['pt_vs_ort_max_abs_diff']:.2e})")


if __name__ == "__main__":
    main()
