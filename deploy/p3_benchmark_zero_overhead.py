"""
P3 Step 6: Benchmark latency & graph parity between P1 Base ONNX and P3 Merged-LoRA ONNX
to verify strictly +0.00 ms runtime overhead and identical static graph topology.
"""

import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import onnx
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deploy.onnx_engine import OnnxDiffusionPlannerEngine
from deploy.profile_pytorch import build_dummy_inputs
from diffusion_planner.utils.config import Config


def bench_dir(name: str, onnx_dir: str, config: Config, inputs: dict, steps: int = 5, warmup: int = 40, iters: int = 200):
    enc_p = os.path.join(onnx_dir, "encoder.onnx")
    dit_p = os.path.join(onnx_dir, "dit_denoiser.onnx")
    dit_model = onnx.load(dit_p)
    n_nodes = len(dit_model.graph.node)
    size_mb = os.path.getsize(dit_p) / (1024 ** 2)

    engine = OnnxDiffusionPlannerEngine(
        encoder_onnx_path=enc_p,
        dit_onnx_path=dit_p,
        config=config,
        device="cuda",
        enable_cuda_graph=True,
        use_tf32=False,
        fast_solver=True,
    )

    for _ in range(warmup):
        engine.predict(inputs, diffusion_steps=steps, samp_seed=42)
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        engine.predict(inputs, diffusion_steps=steps, samp_seed=42)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times, dtype=np.float64)
    return {
        "name": name,
        "dit_size_mb": round(size_mb, 3),
        "dit_nodes": n_nodes,
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "mean_ms": round(float(arr.mean()), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "fps_p50": round(1000.0 / float(np.percentile(arr, 50)), 1),
    }


def main():
    config = Config(str(REPO_ROOT / "checkpoints" / "args.json"), guidance_fn=None)
    inputs = build_dummy_inputs(config, batch_size=1, device="cuda", density="realistic", seed=42)
    inputs_norm = config.observation_normalizer(inputs)

    arms = [
        ("base_ort_s5", str(REPO_ROOT / "deploy" / "artifacts")),
        ("p3_sft_r8_merged", str(REPO_ROOT / "deploy" / "artifacts" / "p3_runs" / "p3_sft_r8" / "onnx")),
        ("p3_dpo_r8_merged", str(REPO_ROOT / "deploy" / "artifacts" / "p3_runs" / "p3_dpo_r8" / "onnx")),
    ]

    results = []
    for name, d in arms:
        r = bench_dir(name, d, config, inputs_norm, steps=5)
        results.append(r)
        print(
            f"  {r['name']:18s} | size={r['dit_size_mb']:.2f} MB | nodes={r['dit_nodes']} | "
            f"P50={r['p50_ms']:.3f} ms | P95={r['p95_ms']:.3f} ms | {r['fps_p50']:.1f} Hz"
        )

    base_p50 = results[0]["p50_ms"]
    for r in results[1:]:
        r["delta_p50_ms"] = round(r["p50_ms"] - base_p50, 3)

    out_path = REPO_ROOT / "deploy" / "artifacts" / "p3_runs" / "latency_zero_overhead.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
