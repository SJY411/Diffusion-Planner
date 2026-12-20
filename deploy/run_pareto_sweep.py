"""
Step 5a: Automated 9-point Quantization-Aware Closed-Loop Pareto Sweep runner.

Runs nuPlan closed-loop simulation (`test14-hard-part1`, 68 scenarios by default)
across 9 controlled-variable configurations (fixed noise seed for clean A/B):
  1. PyTorch FP32 baseline @ 10 steps
  2-5. ORT-CUDA FP32 (IEEE) @ 10 / 5 / 4 / 2 steps
  6-9. ORT-CUDA FP16 (Mix)  @ 10 / 5 / 4 / 2 steps

Note on Ray multi-process evaluation:
  Each offline Ray worker runs with `--onnx-cuda-graph 0` (exact same ONNX graph
  and FastSolver, bit-for-bit identical trajectories to CUDA Graph mode) while
  Step 4 single-process latency measurements reflect real-car CUDA Graph replay.

Saves/resumes a JSON manifest mapping each arm to its nuPlan output directory so
interrupted sweeps never waste completed runs.

Usage (Single-GPU CUDA environment):
    python deploy/run_pareto_sweep.py --scenario-filter test14-hard-part1
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List


PARETO_ARMS = [
    {"id": "pt_fp32_s10",   "label": "PyTorch FP32 (10)",  "backend": "pt",   "precision": "fp32", "steps": 10},
    {"id": "ort_fp32_s10",  "label": "ORT FP32 (10)",      "backend": "onnx", "precision": "fp32", "steps": 10},
    {"id": "ort_fp32_s5",   "label": "ORT FP32 (5)",       "backend": "onnx", "precision": "fp32", "steps": 5},
    {"id": "ort_fp32_s4",   "label": "ORT FP32 (4)",       "backend": "onnx", "precision": "fp32", "steps": 4},
    {"id": "ort_fp32_s2",   "label": "ORT FP32 (2)",       "backend": "onnx", "precision": "fp32", "steps": 2},
    {"id": "ort_fp16_s10",  "label": "ORT FP16 (10)",      "backend": "onnx", "precision": "fp16", "steps": 10},
    {"id": "ort_fp16_s5",   "label": "ORT FP16 (5)",       "backend": "onnx", "precision": "fp16", "steps": 5},
    {"id": "ort_fp16_s4",   "label": "ORT FP16 (4)",       "backend": "onnx", "precision": "fp16", "steps": 4},
    {"id": "ort_fp16_s2",   "label": "ORT FP16 (2)",       "backend": "onnx", "precision": "fp16", "steps": 2},
]


def find_latest_exp_dir(exp_root: str, tag: str) -> str:
    pattern = os.path.join(
        exp_root, "exp", "simulation", "closed_loop_nonreactive_agents", "test14hard", f"*{tag}*"
    )
    matches = sorted(glob.glob(pattern), key=os.path.getmtime)
    for d in reversed(matches):
        if glob.glob(os.path.join(d, "aggregator_metric", "*.parquet")):
            return d
    return ""


def main():
    parser = argparse.ArgumentParser(description="Run 9-point closed-loop Pareto sweep for P1.")
    parser.add_argument("--scenario-filter", type=str, default="test14-hard-part1")
    parser.add_argument("--limit", type=int, default=0, help="0 = all scenarios in filter (68 for part1)")
    parser.add_argument("--threads-per-node", type=int, default=4)
    parser.add_argument("--gpus-per-sim", type=float, default=0.2)
    parser.add_argument("--samp-seed", type=str, default="42")
    parser.add_argument("--onnx-dir", type=str, default="deploy/artifacts")
    parser.add_argument("--manifest", type=str, default="deploy/artifacts/pareto_manifest.json")
    parser.add_argument("--only", type=str, default="", help="Comma-separated arm ids to run (empty = all)")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    exp_root = os.environ.get("NUPLAN_EXP_ROOT", str(repo_root / "exp"))

    manifest: Dict[str, Dict] = {}
    if os.path.isfile(args.manifest):
        with open(args.manifest, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None

    for idx, arm in enumerate(PARETO_ARMS, 1):
        arm_id = arm["id"]
        if only_set is not None and arm_id not in only_set:
            continue

        # Resume check: skip if manifest already points to a valid completed experiment dir
        existing = manifest.get(arm_id, {}).get("exp_dir", "")
        if existing and glob.glob(os.path.join(existing, "aggregator_metric", "*.parquet")):
            print(f"[{idx}/{len(PARETO_ARMS)}] SKIP {arm_id} (already completed: {existing})")
            continue

        tag = f"p1par_{arm_id}"
        cmd: List[str] = [
            sys.executable,
            str(repo_root / "run_test14hard_local.py"),
            "--mode", "baseline",
            "--scenario-filter", args.scenario_filter,
            "--limit", str(args.limit),
            "--device", "cuda",
            "--worker", "ray_distributed",
            "--threads-per-node", str(args.threads_per_node),
            "--gpus-per-sim", str(args.gpus_per_sim),
            "--diffusion-steps", str(arm["steps"]),
            "--tag", tag,
        ]
        if args.samp_seed:
            cmd.extend(["--samp-seed", args.samp_seed])

        if arm["backend"] == "onnx":
            cmd.extend([
                "--onnx-dir", args.onnx_dir,
                "--onnx-precision", arm["precision"],
                "--onnx-cuda-graph", "0",
                "--onnx-tf32", "0",
            ])

        print(f"\n{'=' * 78}")
        print(f"[{idx}/{len(PARETO_ARMS)}] Running arm `{arm_id}` ({arm['label']}) ...")
        print(f"{'=' * 78}")
        t0 = time.time()
        subprocess.run(cmd, cwd=str(repo_root), check=True)
        elapsed = time.time() - t0

        exp_dir = find_latest_exp_dir(exp_root, tag)
        if not exp_dir:
            raise RuntimeError(f"Completed run for {arm_id}, but could not locate aggregator_metric parquet for tag {tag}")

        manifest[arm_id] = {
            **arm,
            "scenario_filter": args.scenario_filter,
            "samp_seed": args.samp_seed,
            "exp_dir": exp_dir,
            "wall_time_sec": round(elapsed, 1),
        }
        os.makedirs(os.path.dirname(args.manifest), exist_ok=True)
        with open(args.manifest, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(f"[{idx}/{len(PARETO_ARMS)}] DONE {arm_id} in {elapsed:.1f}s -> {exp_dir}")

    print(f"\nAll requested Pareto sweep arms finished! Manifest saved -> {args.manifest}")


if __name__ == "__main__":
    main()
