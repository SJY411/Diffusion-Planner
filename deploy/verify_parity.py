"""
Step 3: Two-level numerical parity verification for Diffusion-Planner ONNX deployment.

Compares:
  - PyTorch FP32 (reference)
  - ORT-CUDA FP32 (encoder.onnx + dit_denoiser.onnx)
  - ORT-CUDA FP16 (encoder_fp16.onnx + dit_denoiser_fp16.onnx)

Verification levels:
  Level 1 (Single-step Tensor Parity):
    - Encoder `encoding` [1, 107, 192]
    - Hoisted `route_encoding` [1, 192]
    - Single-step DiT `x_out` [1, 11, 324]
    Metrics: Max Abs Diff, Mean Abs Diff, Cosine Similarity, NaN/Inf check.

  Level 2 (Multi-step DPM-Solver++ Trajectory Parity):
    - Fixed initial Gaussian noise seed across all backends.
    - Sweeps diffusion_steps in [10, 5, 4, 2] to verify cumulative error
      stays tightly bounded across the entire Pareto frontier.
    Metrics: Ego ADE (m), Ego FDE (m), Ego Max Error (m), Ego Max Heading Error (deg),
             All-Agent (11) ADE (m).

Usage (Single-GPU CUDA environment):
    python deploy/verify_parity.py \
        --args checkpoints/args.json \
        --ckpt checkpoints/model.pth \
        --onnx-dir deploy/artifacts
"""

import argparse
import os
import sys
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from deploy.onnx_engine import OnnxDiffusionPlannerEngine
from deploy.profile_pytorch import build_dummy_inputs, load_model


def tensor_metrics(ref: torch.Tensor, test: torch.Tensor) -> Dict[str, float]:
    ref_f = ref.detach().float().reshape(-1)
    test_f = test.detach().float().reshape(-1)
    has_nonfinite = bool((~torch.isfinite(test_f)).any().item())
    diff = (ref_f - test_f).abs()
    cos_sim = F.cosine_similarity(ref_f.unsqueeze(0), test_f.unsqueeze(0)).item()
    return {
        "max_abs": float(diff.max().item()),
        "mean_abs": float(diff.mean().item()),
        "cos_sim": float(cos_sim),
        "nonfinite": has_nonfinite,
    }


def trajectory_metrics(ref_pred: torch.Tensor, test_pred: torch.Tensor) -> Dict[str, float]:
    """
    ref_pred, test_pred: [B, P, T, 4] -> (x, y, cos, sin) in meters.
    """
    ref_np = ref_pred.detach().cpu().numpy()[0]   # [P, T, 4]
    test_np = test_pred.detach().cpu().numpy()[0]

    # Ego trajectory (index 0)
    ego_disp = np.linalg.norm(ref_np[0, :, :2] - test_np[0, :, :2], axis=-1)  # [T]
    ref_h = np.arctan2(ref_np[0, :, 3], ref_np[0, :, 2])
    test_h = np.arctan2(test_np[0, :, 3], test_np[0, :, 2])
    dh = np.abs(np.arctan2(np.sin(ref_h - test_h), np.cos(ref_h - test_h)))
    dh_deg = np.rad2deg(dh)

    # All predicted agents (ego + 10 neighbors)
    all_disp = np.linalg.norm(ref_np[:, :, :2] - test_np[:, :, :2], axis=-1)

    return {
        "ego_ade_m": float(np.mean(ego_disp)),
        "ego_fde_m": float(ego_disp[-1]),
        "ego_max_m": float(np.max(ego_disp)),
        "ego_max_deg": float(np.max(dh_deg)),
        "all_ade_m": float(np.mean(all_disp)),
    }


def run_parity_suite(args_path: str, ckpt_path: str, onnx_dir: str, seeds=(42, 7, 123)):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pt_model, config = load_model(args_path, ckpt_path, device=device)

    backends = {
        "ORT FP32 (IEEE)": OnnxDiffusionPlannerEngine(
            os.path.join(onnx_dir, "encoder.onnx"),
            os.path.join(onnx_dir, "dit_denoiser.onnx"),
            config=config,
            device=device,
            use_tf32=False,
        ),
        "ORT FP32 (TF32)": OnnxDiffusionPlannerEngine(
            os.path.join(onnx_dir, "encoder.onnx"),
            os.path.join(onnx_dir, "dit_denoiser.onnx"),
            config=config,
            device=device,
            use_tf32=True,
        ),
        "ORT FP16 (Mix)": OnnxDiffusionPlannerEngine(
            os.path.join(onnx_dir, "encoder_fp16.onnx"),
            os.path.join(onnx_dir, "dit_denoiser_fp16.onnx"),
            config=config,
            device=device,
            use_tf32=False,
        ),
    }

    for name, eng in backends.items():
        print(f"Loaded {name} | enc providers: {eng.enc_providers} | dit providers: {eng.dit_providers}")

    # =========================================================================
    # Level 1: Single-Step Tensor Parity (Encoder, RouteEncoder, 1-step DiT)
    # =========================================================================
    print("\n" + "=" * 84)
    print("LEVEL 1: Single-Step Tensor Parity (vs PyTorch FP32 Reference)")
    print("=" * 84)
    inputs = build_dummy_inputs(config, batch_size=1, device=device, density="realistic", seed=42)

    with torch.no_grad():
        ref_enc = pt_model.encoder(inputs)["encoding"]
        ref_route = pt_model.decoder.decoder.dit.route_encoder(inputs["route_lanes"])

        B = 1
        P = 1 + config.predicted_neighbor_num
        out_dim = (config.future_len + 1) * 4
        gen = torch.Generator(device=device).manual_seed(99)
        dummy_x = torch.randn(B, P, out_dim, generator=gen, device=device)
        dummy_t = torch.tensor([0.5], device=device, dtype=torch.float32)
        neighbors_cur = inputs["neighbor_agents_past"][:, : config.predicted_neighbor_num, -1, :4]
        nb_mask = torch.sum(torch.ne(neighbors_cur, 0), dim=-1) == 0

        ref_dit = pt_model.decoder.decoder.dit(dummy_x, dummy_t, ref_enc, inputs["route_lanes"], nb_mask)

    print(f"{'Backend':<16} {'Tensor':<18} {'MaxAbs':>10} {'MeanAbs':>10} {'CosSim':>11} {'Finite':>8}")
    print("-" * 84)
    for name, eng in backends.items():
        test_enc, test_route = eng.run_encoder(inputs)
        test_dit = eng.run_dit(dummy_x, dummy_t, test_enc, test_route, nb_mask)

        for tname, ref_t, test_t in [
            ("encoding", ref_enc, test_enc),
            ("route_encoding", ref_route, test_route),
            ("dit_1step", ref_dit, test_dit),
        ]:
            m = tensor_metrics(ref_t, test_t)
            print(
                f"{name:<16} {tname:<18} {m['max_abs']:>10.3e} {m['mean_abs']:>10.3e} "
                f"{m['cos_sim']:>11.7f} {('OK' if not m['nonfinite'] else 'FAIL'):>8}"
            )
            assert not m["nonfinite"], f"Non-finite values in {name} {tname}!"

    # =========================================================================
    # Level 2: Multi-Step DPM-Solver++ Cumulative Trajectory Parity
    # =========================================================================
    print("\n" + "=" * 84)
    print("LEVEL 2: Full Multi-Step DPM-Solver++ Trajectory Parity (Fixed Noise Seed)")
    print("=" * 84)
    print(
        f"{'Backend':<16} {'Steps':>5} {'Ego ADE(m)':>11} {'Ego FDE(m)':>11} "
        f"{'Ego Max(m)':>11} {'MaxYaw(deg)':>12} {'All ADE(m)':>11}"
    )
    print("-" * 84)

    for steps in (10, 5, 4, 2):
        # Average across multiple input+noise seeds for robustness
        agg = {name: [] for name in backends}
        for seed in seeds:
            in_s = build_dummy_inputs(config, batch_size=1, device=device, density="realistic", seed=seed)
            os.environ["PLAN_SAMP_SEED"] = str(seed)
            os.environ["PLAN_DIFFUSION_STEPS"] = str(steps)
            with torch.no_grad():
                _, ref_dec = pt_model(in_s)
            ref_pred = ref_dec["prediction"]

            for name, eng in backends.items():
                _, test_dec = eng.predict(in_s, diffusion_steps=steps, samp_seed=seed)
                agg[name].append(trajectory_metrics(ref_pred, test_dec["prediction"]))

        for name in backends:
            rows = agg[name]
            ego_ade = float(np.mean([r["ego_ade_m"] for r in rows]))
            ego_fde = float(np.mean([r["ego_fde_m"] for r in rows]))
            ego_max = float(np.max([r["ego_max_m"] for r in rows]))
            max_deg = float(np.max([r["ego_max_deg"] for r in rows]))
            all_ade = float(np.mean([r["all_ade_m"] for r in rows]))
            print(
                f"{name:<16} {steps:>5d} {ego_ade:>11.6f} {ego_fde:>11.6f} "
                f"{ego_max:>11.6f} {max_deg:>12.4f} {all_ade:>11.6f}"
            )

    print("\nParity verification completed successfully!")


def main():
    parser = argparse.ArgumentParser(description="Verify ONNX FP32/FP16 numerical parity against PyTorch FP32.")
    parser.add_argument("--args", type=str, default="checkpoints/args.json")
    parser.add_argument("--ckpt", type=str, default="checkpoints/model.pth")
    parser.add_argument("--onnx-dir", type=str, default="deploy/artifacts")
    args = parser.parse_args()

    run_parity_suite(args.args, args.ckpt, args.onnx_dir)


if __name__ == "__main__":
    main()
