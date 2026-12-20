"""
Step 1: PyTorch FP32 baseline latency profiling for Diffusion-Planner.

Measures single-frame (B=1) GPU inference latency using CUDA events and breaks
down per-frame cost into:
  - Encoder (Agent / Static / Lane / PosEmb / Fusion Transformer)
  - Decoder (DPM-Solver++ multi-step loop)
    - Exact number of DiT forward calls (NFE)
    - Redundant RouteEncoder recomputation inside DiT
    - Pure DiT Transformer backbone vs DPM-Solver orchestration overhead

Usage (Single-GPU CUDA environment):
    python deploy/profile_pytorch.py \
        --args checkpoints/args.json \
        --ckpt checkpoints/model.pth \
        --warmup 30 --iters 200
"""

import argparse
import os
import sys
import time
from typing import Dict, Tuple

import numpy as np
import torch

# Ensure repo root is importable when invoked as `python deploy/profile_pytorch.py`
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diffusion_planner.model.diffusion_planner import Diffusion_Planner
from diffusion_planner.utils.config import Config


def load_model(args_path: str, ckpt_path: str, device: str = "cuda") -> Tuple[Diffusion_Planner, Config]:
    config = Config(args_path)
    model = Diffusion_Planner(config)

    raw = torch.load(ckpt_path, map_location=device)
    if isinstance(raw, dict):
        if "ema_state_dict" in raw:
            state_dict = raw["ema_state_dict"]
        elif "model" in raw:
            state_dict = raw["model"]
        elif "state_dict" in raw:
            state_dict = raw["state_dict"]
        else:
            state_dict = raw
    else:
        state_dict = raw.state_dict()

    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {
            (k[len("module."):] if k.startswith("module.") else k): v
            for k, v in state_dict.items()
        }

    model.load_state_dict(state_dict)
    model.eval().to(device)
    return model, config


def build_dummy_inputs(
    config: Config,
    batch_size: int = 1,
    device: str = "cuda",
    density: str = "realistic",
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """
    Construct normalized model inputs matching nuPlan inference shapes.

    density:
      - 'realistic': ~50% valid agents, ~40% static objects, ~60% lanes, ~40% route lanes
      - 'full':      100% valid tokens (worst-case compute load)
    """
    gen = torch.Generator(device=device).manual_seed(seed)

    def _randn(*shape):
        return torch.randn(shape, generator=gen, device=device, dtype=torch.float32)

    B = batch_size
    ego_current_state = _randn(B, 10) * 0.5
    neighbor_agents_past = torch.zeros(B, config.agent_num, config.time_len, config.agent_state_dim, device=device)
    static_objects = torch.zeros(B, config.static_objects_num, config.static_objects_state_dim, device=device)
    lanes = torch.zeros(B, config.lane_num, config.lane_len, config.lane_state_dim, device=device)
    lanes_speed_limit = torch.zeros(B, config.lane_num, 1, device=device)
    lanes_has_speed_limit = torch.zeros(B, config.lane_num, 1, device=device, dtype=torch.bool)
    route_lanes = torch.zeros(B, config.route_num, config.route_len, config.route_state_dim, device=device)

    if density == "full":
        n_agents = config.agent_num
        n_static = config.static_objects_num
        n_lanes = config.lane_num
        n_routes = config.route_num
    else:
        n_agents = max(1, config.agent_num // 2)
        n_static = max(1, config.static_objects_num // 2)
        n_lanes = max(1, int(config.lane_num * 0.6))
        n_routes = max(1, int(config.route_num * 0.4))

    neighbor_agents_past[:, :n_agents] = _randn(B, n_agents, config.time_len, config.agent_state_dim) * 0.5
    static_objects[:, :n_static] = _randn(B, n_static, config.static_objects_state_dim) * 0.5
    lanes[:, :n_lanes] = _randn(B, n_lanes, config.lane_len, config.lane_state_dim) * 0.5
    n_speed = max(1, int(n_lanes * 0.7))
    lanes_speed_limit[:, :n_speed] = _randn(B, n_speed, 1).abs() * 0.5 + 0.2
    lanes_has_speed_limit[:, :n_speed] = True
    route_lanes[:, :n_routes] = _randn(B, n_routes, config.route_len, config.route_state_dim) * 0.5

    return {
        "ego_current_state": ego_current_state,
        "neighbor_agents_past": neighbor_agents_past,
        "static_objects": static_objects,
        "lanes": lanes,
        "lanes_speed_limit": lanes_speed_limit,
        "lanes_has_speed_limit": lanes_has_speed_limit,
        "route_lanes": route_lanes,
    }


def summarize_ms(samples_ms: np.ndarray) -> Dict[str, float]:
    return {
        "mean": float(np.mean(samples_ms)),
        "p50": float(np.percentile(samples_ms, 50)),
        "p95": float(np.percentile(samples_ms, 95)),
        "p99": float(np.percentile(samples_ms, 99)),
        "min": float(np.min(samples_ms)),
    }


def cuda_time_fn(fn, warmup: int, iters: int) -> np.ndarray:
    """Measure GPU+CPU wall latency per call using CUDA events."""
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()

        times = np.empty(iters, dtype=np.float64)
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        for i in range(iters):
            start_ev.record()
            fn()
            end_ev.record()
            torch.cuda.synchronize()
            times[i] = start_ev.elapsed_time(end_ev)
    return times


def count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def profile_model(model: Diffusion_Planner, inputs: Dict[str, torch.Tensor], warmup: int, iters: int, label: str):
    print(f"\n{'=' * 72}")
    print(f"Profiling Scenario: {label}")
    print(f"{'=' * 72}")

    # Count exact NFE (Number of Function Evaluations of DiT per frame)
    dit_call_count = 0
    orig_dit_forward = model.decoder.decoder.dit.forward

    def _counting_dit_forward(*args, **kwargs):
        nonlocal dit_call_count
        dit_call_count += 1
        return orig_dit_forward(*args, **kwargs)

    model.decoder.decoder.dit.forward = _counting_dit_forward
    with torch.no_grad():
        enc_out_sample, dec_out_sample = model(inputs)
    model.decoder.decoder.dit.forward = orig_dit_forward
    nfe = dit_call_count
    print(f"Exact DiT forward calls per frame (NFE, diffusion_steps={model.decoder.decoder._diffusion_steps}): {nfe}")
    print(f"Output prediction shape: {tuple(dec_out_sample['prediction'].shape)}")

    # 1. Total end-to-end forward (Encoder + Decoder)
    torch.cuda.reset_peak_memory_stats()
    total_ms = cuda_time_fn(lambda: model(inputs), warmup, iters)
    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    # 2. Encoder only
    enc_ms = cuda_time_fn(lambda: model.encoder(inputs), warmup, iters)

    # 3. Decoder only (full DPM-Solver++ loop with cached encoder output)
    with torch.no_grad():
        cached_enc = model.encoder(inputs)
    dec_ms = cuda_time_fn(lambda: model.decoder(cached_enc, inputs), warmup, iters)

    # 4. Single DiT forward step & RouteEncoder inside DiT
    dit = model.decoder.decoder.dit
    B = inputs["ego_current_state"].shape[0]
    P = 1 + model.decoder.decoder._predicted_neighbor_num
    output_dim = (model.decoder.decoder._future_len + 1) * 4
    dummy_x = torch.randn(B, P, output_dim, device=inputs["ego_current_state"].device)
    dummy_t = torch.tensor([0.5] * B, device=inputs["ego_current_state"].device)
    cross_c = cached_enc["encoding"]
    route_lanes = inputs["route_lanes"]
    neighbors_current = inputs["neighbor_agents_past"][:, : model.decoder.decoder._predicted_neighbor_num, -1, :4]
    neighbor_mask = torch.sum(torch.ne(neighbors_current[..., :4], 0), dim=-1) == 0

    dit_1step_ms = cuda_time_fn(
        lambda: dit(dummy_x, dummy_t, cross_c, route_lanes, neighbor_mask),
        warmup,
        iters,
    )
    route_enc_1step_ms = cuda_time_fn(
        lambda: dit.route_encoder(route_lanes),
        warmup,
        iters,
    )

    # 5. Encoder submodule breakdown
    enc = model.encoder.encoder
    enc_agent_ms = cuda_time_fn(lambda: enc.neighbor_encoder(inputs["neighbor_agents_past"]), warmup, iters)
    enc_static_ms = cuda_time_fn(lambda: enc.static_encoder(inputs["static_objects"]), warmup, iters)
    enc_lane_ms = cuda_time_fn(
        lambda: enc.lane_encoder(inputs["lanes"], inputs["lanes_speed_limit"], inputs["lanes_has_speed_limit"]),
        warmup,
        iters,
    )
    with torch.no_grad():
        en, mn, pn = enc.neighbor_encoder(inputs["neighbor_agents_past"])
        es, ms, ps = enc.static_encoder(inputs["static_objects"])
        el, ml, pl = enc.lane_encoder(inputs["lanes"], inputs["lanes_speed_limit"], inputs["lanes_has_speed_limit"])
        enc_in = torch.cat([en, es, el], dim=1)
        enc_mask = torch.cat([mn, ms, ml], dim=1)
    enc_fusion_ms = cuda_time_fn(lambda: enc.fusion(enc_in, enc_mask), warmup, iters)

    # Summarize
    s_total = summarize_ms(total_ms)
    s_enc = summarize_ms(enc_ms)
    s_dec = summarize_ms(dec_ms)
    s_dit1 = summarize_ms(dit_1step_ms)
    s_route1 = summarize_ms(route_enc_1step_ms)

    dit_total_est = s_dit1["mean"] * nfe
    route_total_est = s_route1["mean"] * nfe
    solver_overhead_est = max(0.0, s_dec["mean"] - dit_total_est)

    print(f"\n[End-to-End Summary | Peak GPU Mem: {peak_mem_mb:.1f} MB]")
    print(f"{'Stage':<34} {'Mean (ms)':>10} {'P50 (ms)':>10} {'P95 (ms)':>10} {'Share':>8}")
    print("-" * 76)
    print(
        f"{'Total (Encoder + Decoder)':<34} {s_total['mean']:>10.3f} {s_total['p50']:>10.3f} "
        f"{s_total['p95']:>10.3f} {'100.0%':>8}  ({1000.0 / s_total['mean']:.1f} Hz)"
    )
    print(
        f"{'  1. Encoder (1x per frame)':<34} {s_enc['mean']:>10.3f} {s_enc['p50']:>10.3f} "
        f"{s_enc['p95']:>10.3f} {100.0 * s_enc['mean'] / s_total['mean']:>7.1f}%"
    )
    print(
        f"{'  2. Decoder (DPM-Solver++ loop)':<34} {s_dec['mean']:>10.3f} {s_dec['p50']:>10.3f} "
        f"{s_dec['p95']:>10.3f} {100.0 * s_dec['mean'] / s_total['mean']:>7.1f}%"
    )

    print(f"\n[Decoder Internal Breakdown (NFE = {nfe} DiT calls)]")
    print(f"  - Single DiT forward:               {s_dit1['mean']:.3f} ms (P95: {s_dit1['p95']:.3f} ms)")
    print(f"  - {nfe}x DiT forward (estimated):      {dit_total_est:.3f} ms ({100.0 * dit_total_est / s_total['mean']:.1f}% of total)")
    print(f"      of which {nfe}x RouteEncoder:      {route_total_est:.3f} ms ({s_route1['mean']:.3f} ms/call, redundant {nfe - 1}x!)")
    print(f"  - DPM-Solver++ Python/CPU overhead: {solver_overhead_est:.3f} ms ({100.0 * solver_overhead_est / s_total['mean']:.1f}% of total)")

    print("\n[Encoder Submodule Breakdown]")
    for name, arr in [
        ("neighbor_encoder (AgentMixer)", enc_agent_ms),
        ("static_encoder (MLP)", enc_static_ms),
        ("lane_encoder (LaneMixer)", enc_lane_ms),
        ("fusion (3-layer SelfAttn)", enc_fusion_ms),
    ]:
        s = summarize_ms(arr)
        print(f"  - {name:<32} {s['mean']:>7.3f} ms (P95: {s['p95']:>6.3f} ms)")


def main():
    parser = argparse.ArgumentParser(description="Profile Diffusion-Planner PyTorch FP32 inference latency.")
    parser.add_argument("--args", type=str, default="checkpoints/args.json")
    parser.add_argument("--ckpt", type=str, default="checkpoints/model.pth")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for GPU latency profiling.")

    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
    model, config = load_model(args.args, args.ckpt, device="cuda")

    total_p = count_params(model)
    enc_p = count_params(model.encoder)
    dec_p = count_params(model.decoder)
    route_p = count_params(model.decoder.decoder.dit.route_encoder)
    print(
        f"Parameters: Total={total_p / 1e6:.2f}M | "
        f"Encoder={enc_p / 1e6:.2f}M ({100 * enc_p / total_p:.1f}%) | "
        f"Decoder={dec_p / 1e6:.2f}M ({100 * dec_p / total_p:.1f}%, RouteEncoder={route_p / 1e6:.2f}M)"
    )

    for density in ["realistic", "full"]:
        inputs = build_dummy_inputs(config, batch_size=args.batch_size, device="cuda", density=density)
        profile_model(model, inputs, warmup=args.warmup, iters=args.iters, label=f"FP32 | B={args.batch_size} | density={density}")


if __name__ == "__main__":
    main()
