"""
Full 272-scenario (4 x 68 chunked) authoritative closed-loop anchor verification
for the P1 Pareto knee:
  1. `ort_fp32_s5_272`:    ORT FP32 (IEEE) @ diffusion_steps=5 (11.4x speedup)
  2. `ort_fp32_s5_te_272`: ORT FP32 (IEEE) @ diffusion_steps=5 + Soft-Gate TE (k=3.0)

Each chunk is checkpointed immediately to `deploy/artifacts/anchor_272_manifest.json`
for full crash/restart resumability. Upon completion, runs `aggregate_chunked_272.py`
against the existing official 272 baseline (`0.7617`) and `te_soft_272` (`0.7628`).

Usage (Single-GPU CUDA environment):
    python deploy/run_272_anchor.py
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


CHUNKS = ["test14-hard-part1", "test14-hard-part2", "test14-hard-part3", "test14-hard-part4"]

EXISTING_BASE_272 = [
    "baseline_full272_c272_base_p1_20261215_233413",
    "baseline_full272_c272_base_p2_20261216_001441",
    "baseline_full272_c272_base_p3_20261216_122806",
    "baseline_full272_c272_base_p4_20261216_130714",
]

EXISTING_TE_272 = [
    "baseline_te_d0.8_h3_sk3.0_full272_c272_soft_p1_20261216_140129",
    "baseline_te_d0.8_h3_sk3.0_full272_c272_soft_p2_20261216_144115",
    "baseline_te_d0.8_h3_sk3.0_full272_c272_soft_p3_20261216_152541",
    "baseline_te_d0.8_h3_sk3.0_full272_c272_soft_p4_20261216_160451",
]

ARMS = [
    {
        "id": "ort_fp32_s5_272",
        "extra_args": [
            "--onnx-dir", "deploy/artifacts",
            "--onnx-precision", "fp32",
            "--onnx-cuda-graph", "0",
            "--onnx-tf32", "0",
            "--diffusion-steps", "5",
        ],
    },
    {
        "id": "ort_fp32_s5_te_272",
        "extra_args": [
            "--onnx-dir", "deploy/artifacts",
            "--onnx-precision", "fp32",
            "--onnx-cuda-graph", "0",
            "--onnx-tf32", "0",
            "--diffusion-steps", "5",
            "--temporal-ensemble",
            "--te-decay", "0.8",
            "--te-history", "3",
            "--te-soft-gate-k", "3.0",
        ],
    },
]


def find_latest_exp_dir(sim_root: str, tag: str) -> str:
    pattern = os.path.join(sim_root, f"*{tag}*")
    matches = sorted(glob.glob(pattern), key=os.path.getmtime)
    for d in reversed(matches):
        if glob.glob(os.path.join(d, "aggregator_metric", "*.parquet")):
            return d
    return ""


def main():
    parser = argparse.ArgumentParser(description="Run full 272-scenario anchor verification for P1.")
    parser.add_argument("--threads-per-node", type=int, default=4)
    parser.add_argument("--gpus-per-sim", type=float, default=0.2)
    parser.add_argument("--manifest", type=str, default="deploy/artifacts/anchor_272_manifest.json")
    parser.add_argument("--out-md", type=str, default="exp/p1_full272_anchor_comparison.md")
    parser.add_argument("--only", type=str, default="", help="Optional comma-separated arm ids")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    exp_root = os.environ.get("NUPLAN_EXP_ROOT", str(repo_root / "exp"))
    sim_root = os.path.join(exp_root, "exp", "simulation", "closed_loop_nonreactive_agents", "test14hard")

    manifest: Dict[str, Dict[str, str]] = {}
    if os.path.isfile(args.manifest):
        with open(args.manifest, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None

    for arm in ARMS:
        arm_id = arm["id"]
        if only_set is not None and arm_id not in only_set:
            continue
        manifest.setdefault(arm_id, {})

        for idx, chunk in enumerate(CHUNKS, 1):
            existing = manifest[arm_id].get(chunk, "")
            if existing and glob.glob(os.path.join(existing, "aggregator_metric", "*.parquet")):
                print(f"[{arm_id} | {idx}/4] SKIP {chunk} (already done: {existing})")
                continue

            tag = f"p1a_{arm_id}_p{idx}"
            cmd: List[str] = [
                sys.executable,
                str(repo_root / "run_test14hard_local.py"),
                "--mode", "baseline",
                "--scenario-filter", chunk,
                "--limit", "0",
                "--device", "cuda",
                "--worker", "ray_distributed",
                "--threads-per-node", str(args.threads_per_node),
                "--gpus-per-sim", str(args.gpus_per_sim),
                "--tag", tag,
            ] + arm["extra_args"]

            print(f"\n{'=' * 78}")
            print(f"[{arm_id} | chunk {idx}/4: {chunk}] Launching ...")
            print(f"{'=' * 78}")
            t0 = time.time()
            subprocess.run(cmd, cwd=str(repo_root), check=True)
            elapsed = time.time() - t0

            exp_dir = find_latest_exp_dir(sim_root, tag)
            if not exp_dir:
                raise RuntimeError(f"Completed {arm_id} {chunk} but parquet not found for tag {tag}")

            manifest[arm_id][chunk] = exp_dir
            os.makedirs(os.path.dirname(args.manifest), exist_ok=True)
            with open(args.manifest, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
            print(f"[{arm_id} | chunk {idx}/4] DONE in {elapsed:.1f}s -> {exp_dir}")

    # Run aggregate_chunked_272.py across all completed 4-chunk arms + existing baselines
    agg_cmd = [sys.executable, str(repo_root / "aggregate_chunked_272.py")]
    base_dirs = [os.path.join(sim_root, d) for d in EXISTING_BASE_272]
    te_dirs = [os.path.join(sim_root, d) for d in EXISTING_TE_272]
    if all(os.path.isdir(d) for d in base_dirs):
        agg_cmd.extend(["--arm", "baseline_272:" + ",".join(base_dirs)])
    if all(os.path.isdir(d) for d in te_dirs):
        agg_cmd.extend(["--arm", "te_soft_272:" + ",".join(te_dirs)])

    for arm in ARMS:
        arm_id = arm["id"]
        dirs = [manifest.get(arm_id, {}).get(c, "") for c in CHUNKS]
        if all(d and os.path.isdir(d) for d in dirs):
            agg_cmd.extend(["--arm", f"{arm_id}:" + ",".join(dirs)])

    print("\nRunning full 272-scenario aggregation ...")
    res = subprocess.run(agg_cmd, cwd=str(repo_root), capture_output=True, text=True, check=True)
    print(res.stdout)

    os.makedirs(os.path.dirname(args.out_md), exist_ok=True)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write(res.stdout)
    print(f"Saved 272-scenario anchor comparison -> {args.out_md}")


if __name__ == "__main__":
    main()
