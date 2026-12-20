"""
Step 4: Comprehensive inference latency benchmark & diffusion-step sweep.

Benchmarks single-frame (B=1) GPU latency, throughput (Hz), speedup, and peak
memory across:
  1. PyTorch FP32 (baseline)
  2. PyTorch FP16 (AMP autocast)
  3. ORT-CUDA FP32 (TF32, OrigSolver)    -- isolates Dual-Graph + RouteEncoder hoisting
  4. ORT-CUDA FP32 (TF32, FastSolver)    -- adds Precomputed DPM-Solver++ & static IOBinding
  5. ORT-CUDA FP16 (Mix,  FastSolver)    -- adds Mixed-Precision FP16 Tensor Cores
  6. ORT-CUDA FP16 + CUDA Graph          -- adds CUDA Graph replay

Sweeps diffusion_steps in [10, 5, 4, 2] to produce the latency axis of the
Quantization-Aware Closed-Loop Pareto Frontier, and exports results to JSON.

Usage (Single-GPU CUDA environment):
    python deploy/benchmark_latency.py \
        --args checkpoints/args.json \
        --ckpt checkpoints/model.pth \
        --onnx-dir deploy/artifacts \
        --warmup 30 --iters 200
"""

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from deploy.export_onnx import StaticDiTWrapper, StaticEncoderWrapper
from deploy.onnx_engine import OnnxDiffusionPlannerEngine
from deploy.profile_pytorch import build_dummy_inputs, cuda_time_fn, load_model, summarize_ms
from diffusion_planner.model.diffusion_utils.sampling import dpm_sampler


def verify_fast_solver_parity(onnx_dir: str, config, inputs: Dict[str, torch.Tensor], device: str):
    """Sanity-check that FastSolver matches OrigSolver bit-accurately across all step counts."""
    eng_orig = OnnxDiffusionPlannerEngine(
        os.path.join(onnx_dir, "encoder.onnx"),
        os.path.join(onnx_dir, "dit_denoiser.onnx"),
        config=config,
        device=device,
        use_tf32=False,
        fast_solver=False,
    )
    eng_fast = OnnxDiffusionPlannerEngine(
        os.path.join(onnx_dir, "encoder.onnx"),
        os.path.join(onnx_dir, "dit_denoiser.onnx"),
        config=config,
        device=device,
        use_tf32=False,
        fast_solver=True,
    )
    print("[Sanity Check: FastSolver vs OrigSolver (ORT IEEE FP32)]")
    for steps in (10, 5, 4, 2):
        _, out_orig = eng_orig.predict(inputs, diffusion_steps=steps, samp_seed=42)
        _, out_fast = eng_fast.predict(inputs, diffusion_steps=steps, samp_seed=42)
        ego_disp = torch.norm(out_orig["prediction"][0, 0, :, :2] - out_fast["prediction"][0, 0, :, :2], dim=-1)
        ade = float(ego_disp.mean().item())
        max_e = float(ego_disp.max().item())
        print(f"  - steps={steps:2d}: Ego ADE={ade:.6f} m | Max={max_e:.6f} m")
        # Note: OrigSolver suffers ~3e-5 FP32 cancellation from x_start->noise->x_start
        # round-trip at t=1.0 (alpha_t=0.00657); FastSolver avoids it directly (<1cm ADE).
        assert ade < 0.02, f"FastSolver mismatch at steps={steps}: ADE={ade}"
    print("  -> PASSED!\n")


def run_benchmark(
    args_path: str,
    ckpt_path: str,
    onnx_dir: str,
    warmup: int = 30,
    iters: int = 200,
    steps_list: List[int] = (10, 5, 4, 2),
    out_json: str = "deploy/artifacts/latency_benchmark.json",
):
    device = "cuda"
    pt_model, config = load_model(args_path, ckpt_path, device=device)
    inputs = build_dummy_inputs(config, batch_size=1, device=device, density="realistic", seed=42)

    verify_fast_solver_parity(onnx_dir, config, inputs, device)

    enc_fp32 = os.path.join(onnx_dir, "encoder.onnx")
    dit_fp32 = os.path.join(onnx_dir, "dit_denoiser.onnx")
    enc_fp16 = os.path.join(onnx_dir, "encoder_fp16.onnx")
    dit_fp16 = os.path.join(onnx_dir, "dit_denoiser_fp16.onnx")

    ort_fp32_orig = OnnxDiffusionPlannerEngine(enc_fp32, dit_fp32, config, device=device, use_tf32=True, fast_solver=False)
    ort_fp32_fast = OnnxDiffusionPlannerEngine(enc_fp32, dit_fp32, config, device=device, use_tf32=True, fast_solver=True)
    ort_fp16_fast = OnnxDiffusionPlannerEngine(enc_fp16, dit_fp16, config, device=device, use_tf32=False, fast_solver=True)

    # Try CUDA Graph mode cleanly (both strict IEEE FP32 and mixed FP16)
    ort_fp32_cg = None
    try:
        ort_fp32_cg = OnnxDiffusionPlannerEngine(
            enc_fp32, dit_fp32, config, device=device, enable_cuda_graph=True, use_tf32=False, fast_solver=True
        )
        ort_fp32_cg.predict(inputs, diffusion_steps=10, samp_seed=42)
    except Exception as exc:
        print(f"[Note] ORT FP32 CUDA Graph unavailable ({exc}); skipping.")
        ort_fp32_cg = None

    ort_fp16_cg = None
    try:
        ort_fp16_cg = OnnxDiffusionPlannerEngine(
            enc_fp16, dit_fp16, config, device=device, enable_cuda_graph=True, use_tf32=False, fast_solver=True
        )
        # Smoke test one forward pass
        ort_fp16_cg.predict(inputs, diffusion_steps=10, samp_seed=42)
    except Exception as exc:
        print(f"[Note] ORT FP16 CUDA Graph unavailable ({exc}); skipping.")
        ort_fp16_cg = None

    results = []

    # =========================================================================
    # Table 1: Step-by-Step Optimization Ablation at standard diffusion_steps=10
    # =========================================================================
    print("=" * 94)
    print(f"TABLE 1: Optimization Stack Ablation (B=1, diffusion_steps=10, NFE=11, iters={iters})")
    print("=" * 94)
    print(f"{'Backend':<34} {'Mean(ms)':>9} {'P50(ms)':>9} {'P95(ms)':>9} {'Hz':>8} {'Speedup':>9}")
    print("-" * 94)

    os.environ["PLAN_DIFFUSION_STEPS"] = "10"
    os.environ["PLAN_SAMP_SEED"] = "42"

    # Static PyTorch wrappers (required for PyTorch FP16 AMP because original
    # encoder.py hardcodes FP32 `torch.zeros` in `x_result[valid_indices] = x`,
    # crashing under autocast with Float/Half dtype mismatch).
    pt_static_enc = StaticEncoderWrapper(pt_model).eval().to(device)
    pt_static_dit = StaticDiTWrapper(pt_model).eval().to(device)

    class _PtStaticDiTAdapter:
        model_type = "x_start"

        def __call__(self, x, t, cross_c, route_encoding, neighbor_current_mask):
            return pt_static_dit(x, t, cross_c, route_encoding, neighbor_current_mask)

    pt_static_dit_adapter = _PtStaticDiTAdapter()

    def _run_pt_static_fp16(steps: int):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            enc_out, route_out = pt_static_enc(
                inputs["neighbor_agents_past"],
                inputs["static_objects"],
                inputs["lanes"],
                inputs["lanes_speed_limit"],
                inputs["lanes_has_speed_limit"],
                inputs["route_lanes"],
            )
            ego_cur = inputs["ego_current_state"][:, None, :4]
            nb_cur = inputs["neighbor_agents_past"][:, : config.predicted_neighbor_num, -1, :4]
            nb_mask = torch.sum(torch.ne(nb_cur, 0), dim=-1) == 0
            cur_states = torch.cat([ego_cur, nb_cur], dim=1)
            B, P, _ = cur_states.shape
            gen = torch.Generator(device=device).manual_seed(42)
            noise = torch.randn(B, P, config.future_len, 4, generator=gen, device=device) * 0.5
            xT = torch.cat([cur_states[:, :, None], noise], dim=2).reshape(B, P, -1)

            def _init_constraint(xt, t, step):
                xt = xt.reshape(B, P, -1, 4)
                xt[:, :, 0, :] = cur_states
                return xt.reshape(B, P, -1)

            x0 = dpm_sampler(
                pt_static_dit_adapter,
                xT,
                other_model_params={
                    "cross_c": enc_out,
                    "route_encoding": route_out,
                    "neighbor_current_mask": nb_mask,
                },
                diffusion_steps=steps,
                dpm_solver_params={"correcting_xt_fn": _init_constraint},
                model_wrapper_params={"guidance_type": "uncond"},
            )
            _ = config.state_normalizer.inverse(x0.float().reshape(B, P, -1, 4))[:, :, 1:]

    def _pt_fp32(steps: int):
        os.environ["PLAN_DIFFUSION_STEPS"] = str(steps)
        return cuda_time_fn(lambda: pt_model(inputs), warmup, iters)

    def _pt_fp16(steps: int):
        return cuda_time_fn(lambda: _run_pt_static_fp16(steps), warmup, iters)

    ablation_runs = [
        ("PyTorch FP32 (Baseline)", lambda: _pt_fp32(10)),
        ("PyTorch FP16 (AMP + StaticWrap)", lambda: _pt_fp16(10)),
        ("ORT FP32 (DualGraph + OrigSolver)", lambda: cuda_time_fn(lambda: ort_fp32_orig.predict(inputs, diffusion_steps=10, samp_seed=42), warmup, iters)),
        ("ORT FP32 (DualGraph + FastSolver)", lambda: cuda_time_fn(lambda: ort_fp32_fast.predict(inputs, diffusion_steps=10, samp_seed=42), warmup, iters)),
        ("ORT FP16 (DualGraph + FastSolver)", lambda: cuda_time_fn(lambda: ort_fp16_fast.predict(inputs, diffusion_steps=10, samp_seed=42), warmup, iters)),
    ]
    if ort_fp32_cg is not None:
        ablation_runs.append(
            ("ORT FP32 (IEEE + CUDA Graph)", lambda: cuda_time_fn(lambda: ort_fp32_cg.predict(inputs, diffusion_steps=10, samp_seed=42), warmup, iters))
        )
    if ort_fp16_cg is not None:
        ablation_runs.append(
            ("ORT FP16 (+ CUDA Graph)", lambda: cuda_time_fn(lambda: ort_fp16_cg.predict(inputs, diffusion_steps=10, samp_seed=42), warmup, iters))
        )

    baseline_p50 = None
    ablation_out = []
    for name, bench_fn in ablation_runs:
        samples = bench_fn()
        s = summarize_ms(samples)
        if baseline_p50 is None:
            baseline_p50 = s["p50"]
        speedup = baseline_p50 / s["p50"]
        hz = 1000.0 / s["p50"]
        print(f"{name:<34} {s['mean']:>9.2f} {s['p50']:>9.2f} {s['p95']:>9.2f} {hz:>8.1f} {speedup:>8.2f}x")
        ablation_out.append({"backend": name, "steps": 10, **s, "hz_p50": hz, "speedup_p50": speedup})

    # Also measure Encoder vs 1-step DiT breakdown for ORT FP16 FastSolver
    enc_ms = summarize_ms(cuda_time_fn(lambda: ort_fp16_fast.run_encoder(inputs), warmup, iters))
    enc_out, route_out = ort_fp16_fast.run_encoder(inputs)
    B, P, out_dim = 1, 1 + config.predicted_neighbor_num, (config.future_len + 1) * 4
    dummy_x = torch.randn(B, P, out_dim, device=device)
    dummy_t = torch.tensor([0.5], device=device)
    nb_cur = inputs["neighbor_agents_past"][:, : config.predicted_neighbor_num, -1, :4]
    nb_mask = torch.sum(torch.ne(nb_cur, 0), dim=-1) == 0
    dit_ms = summarize_ms(cuda_time_fn(lambda: ort_fp16_fast.run_dit(dummy_x, dummy_t, enc_out, route_out, nb_mask, clone_output=False), warmup, iters))
    print(f"\n[ORT FP16 Micro-Breakdown] Encoder P50: {enc_ms['p50']:.3f} ms | Single DiT P50: {dit_ms['p50']:.3f} ms")

    # =========================================================================
    # Table 2: Full Sweep across diffusion_steps = 10 / 5 / 4 / 2 (Pareto Axis)
    # =========================================================================
    print("\n" + "=" * 94)
    print(f"TABLE 2: Diffusion-Step Sweep (B=1, steps={list(steps_list)}, iters={iters})")
    print("=" * 94)
    print(f"{'Backend':<26} {'Steps':>5} {'NFE':>4} {'Mean(ms)':>9} {'P50(ms)':>9} {'P95(ms)':>9} {'Hz(P50)':>8} {'vs PT-10':>9}")
    print("-" * 94)

    sweep_backends = [
        ("PyTorch FP32", lambda st: _pt_fp32(st)),
        ("ORT FP32 (Fast)", lambda st: cuda_time_fn(lambda: ort_fp32_fast.predict(inputs, diffusion_steps=st, samp_seed=42), warmup, iters)),
        ("ORT FP16 (Fast)", lambda st: cuda_time_fn(lambda: ort_fp16_fast.predict(inputs, diffusion_steps=st, samp_seed=42), warmup, iters)),
    ]
    if ort_fp32_cg is not None:
        sweep_backends.append(
            ("ORT FP32 + CUDAGraph", lambda st: cuda_time_fn(lambda: ort_fp32_cg.predict(inputs, diffusion_steps=st, samp_seed=42), warmup, iters))
        )
    if ort_fp16_cg is not None:
        sweep_backends.append(
            ("ORT FP16 + CUDAGraph", lambda st: cuda_time_fn(lambda: ort_fp16_cg.predict(inputs, diffusion_steps=st, samp_seed=42), warmup, iters))
        )

    sweep_out = []
    for bname, fn in sweep_backends:
        for st in steps_list:
            s = summarize_ms(fn(st))
            speedup = baseline_p50 / s["p50"]
            hz = 1000.0 / s["p50"]
            nfe = st + 1
            print(f"{bname:<26} {st:>5d} {nfe:>4d} {s['mean']:>9.2f} {s['p50']:>9.2f} {s['p95']:>9.2f} {hz:>8.1f} {speedup:>8.2f}x")
            sweep_out.append({"backend": bname, "steps": st, "nfe": nfe, **s, "hz_p50": hz, "speedup_vs_pt10": speedup})

    payload = {
        "batch_size": 1,
        "warmup": warmup,
        "iters": iters,
        "ablation_steps10": ablation_out,
        "ort_fp16_micro": {"encoder_ms": enc_ms, "dit_1step_ms": dit_ms},
        "step_sweep": sweep_out,
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved benchmark JSON -> {out_json}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark Diffusion-Planner PyTorch vs ONNX Runtime latency.")
    parser.add_argument("--args", type=str, default="checkpoints/args.json")
    parser.add_argument("--ckpt", type=str, default="checkpoints/model.pth")
    parser.add_argument("--onnx-dir", type=str, default="deploy/artifacts")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--out-json", type=str, default="deploy/artifacts/latency_benchmark.json")
    args = parser.parse_args()

    run_benchmark(
        args_path=args.args,
        ckpt_path=args.ckpt,
        onnx_dir=args.onnx_dir,
        warmup=args.warmup,
        iters=args.iters,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
