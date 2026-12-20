"""
Full 272-scenario (4 x 68 chunked) authoritative closed-loop anchor verification
for P2 (Maneuver-Aware Frenet-Decoupled Adaptive Soft Gating):
  - `ort_fp32_s5_frenet_te_272`: ORT FP32 (IEEE) @ diffusion_steps=5 + Frenet-Decoupled Adaptive TE

Features:
  - Per-chunk checkpointing to `deploy/artifacts/p2_272_manifest.json` for crash/restart resumability
  - Optional `--chunks` filter (e.g., `--chunks test14-hard-part1` for fast 68-scenario validation)
  - Optional `--prune-sim-logs` (enabled by default) to remove heavy `simulation_log/` msgpack files
    ONLY after verifying both `aggregator_metric/*.parquet` and `metrics/*.parquet` exist
  - Automatically aggregates all 5 full-272 arms (`baseline_272`, `te_soft_272`, `ort_fp32_s5_272`,
    `ort_fp32_s5_te_272`, `ort_fp32_s5_frenet_te_272`) once all 4 chunks finish.

Usage (Single-GPU CUDA environment):
    python deploy/run_p2_272_anchor.py --chunks test14-hard-part1
    python deploy/run_p2_272_anchor.py
"""

import argparse
import glob
import json
import os
import shutil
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

ARM_ID = "ort_fp32_s5_frenet_te_272"
ARM_EXTRA_ARGS = [
    "--onnx-dir", "deploy/artifacts",
    "--onnx-precision", "fp32",
    "--onnx-cuda-graph", "0",
    "--onnx-tf32", "0",
    "--diffusion-steps", "5",
    "--temporal-ensemble",
    "--te-decay", "0.8",
    "--te-history", "3",
    "--te-soft-gate-k", "3.0",
    "--te-frenet",
    "--te-lat-decay", "0.8",
    "--te-lat-k", "20.0",
    "--te-alpha-lat", "8.0",
    "--te-alpha-launch", "2.0",
]


def find_latest_exp_dir(sim_root: str, tag: str) -> str:
    pattern = os.path.join(sim_root, f"*{tag}*")
    matches = sorted(glob.glob(pattern), key=os.path.getmtime)
    for d in reversed(matches):
        if glob.glob(os.path.join(d, "aggregator_metric", "*.parquet")):
            return d
    return ""


def prune_sim_logs_if_verified(exp_dir: str) -> None:
    agg_ok = bool(glob.glob(os.path.join(exp_dir, "aggregator_metric", "*.parquet")))
    met_ok = bool(glob.glob(os.path.join(exp_dir, "metrics", "*.parquet")))
    sim_log_dir = os.path.join(exp_dir, "simulation_log")
    if agg_ok and met_ok and os.path.isdir(sim_log_dir):
        shutil.rmtree(sim_log_dir)
        print(f"[DISK] Pruned raw simulation_log/ (parquets verified): {sim_log_dir}")


def main():
    parser = argparse.ArgumentParser(description="Run P2 Frenet-Decoupled TE 272-scenario anchor verification.")
    parser.add_argument("--threads-per-node", type=int, default=4)
    parser.add_argument("--gpus-per-sim", type=float, default=0.2)
    parser.add_argument("--chunks", type=str, default="", help="Optional comma-separated subset of chunks")
    parser.add_argument("--manifest", type=str, default="deploy/artifacts/p2_272_manifest.json")
    parser.add_argument("--p1-manifest", type=str, default="deploy/artifacts/anchor_272_manifest.json")
    parser.add_argument("--out-md", type=str, default="exp/p2_full272_anchor_comparison.md")
    parser.add_argument("--keep-sim-logs", action="store_true", help="Keep raw simulation_log/*.msgpack.xz")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    exp_root = os.environ.get("NUPLAN_EXP_ROOT", str(repo_root / "exp"))
    sim_root = os.path.join(exp_root, "exp", "simulation", "closed_loop_nonreactive_agents", "test14hard")

    manifest: Dict[str, Dict[str, str]] = {}
    if os.path.isfile(args.manifest):
        with open(args.manifest, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    manifest.setdefault(ARM_ID, {})

    target_chunks = [c.strip() for c in args.chunks.split(",") if c.strip()] if args.chunks else list(CHUNKS)

    for idx, chunk in enumerate(CHUNKS, 1):
        if chunk not in target_chunks:
            continue
        existing = manifest[ARM_ID].get(chunk, "")
        if existing and glob.glob(os.path.join(existing, "aggregator_metric", "*.parquet")):
            print(f"[{ARM_ID} | {idx}/4] SKIP {chunk} (already done: {existing})")
            continue

        tag = f"p2a_{ARM_ID}_p{idx}"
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
        ] + ARM_EXTRA_ARGS

        print(f"\n{'=' * 78}")
        print(f"[{ARM_ID} | chunk {idx}/4: {chunk}] Launching ...")
        print(f"{'=' * 78}")
        t0 = time.time()
        subprocess.run(cmd, cwd=str(repo_root), check=True)
        elapsed = time.time() - t0

        exp_dir = find_latest_exp_dir(sim_root, tag)
        if not exp_dir:
            raise RuntimeError(f"Completed {ARM_ID} {chunk} but parquet not found for tag {tag}")

        if not args.keep_sim_logs:
            prune_sim_logs_if_verified(exp_dir)

        manifest[ARM_ID][chunk] = exp_dir
        os.makedirs(os.path.dirname(args.manifest), exist_ok=True)
        with open(args.manifest, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(f"[{ARM_ID} | chunk {idx}/4] DONE in {elapsed:.1f}s -> {exp_dir}")

    # Aggregate when all 4 chunks of P2 are complete
    p2_dirs = [manifest.get(ARM_ID, {}).get(c, "") for c in CHUNKS]
    if all(d and os.path.isdir(d) for d in p2_dirs):
        agg_cmd = [sys.executable, str(repo_root / "aggregate_chunked_272.py")]
        base_dirs = [os.path.join(sim_root, d) for d in EXISTING_BASE_272]
        te_dirs = [os.path.join(sim_root, d) for d in EXISTING_TE_272]
        if all(os.path.isdir(d) for d in base_dirs):
            agg_cmd.extend(["--arm", "baseline_272:" + ",".join(base_dirs)])
        if all(os.path.isdir(d) for d in te_dirs):
            agg_cmd.extend(["--arm", "te_soft_272:" + ",".join(te_dirs)])

        if os.path.isfile(args.p1_manifest):
            with open(args.p1_manifest, "r", encoding="utf-8") as f:
                p1_manifest = json.load(f)
            for p1_arm in ["ort_fp32_s5_272", "ort_fp32_s5_te_272"]:
                dirs = [p1_manifest.get(p1_arm, {}).get(c, "") for c in CHUNKS]
                if all(d and os.path.isdir(d) for d in dirs):
                    agg_cmd.extend(["--arm", f"{p1_arm}:" + ",".join(dirs)])

        agg_cmd.extend(["--arm", f"{ARM_ID}:" + ",".join(p2_dirs)])

        print("\nRunning full 272-scenario 5-arm aggregation ...")
        res = subprocess.run(agg_cmd, cwd=str(repo_root), capture_output=True, text=True, check=True)
        print(res.stdout)

        os.makedirs(os.path.dirname(args.out_md), exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write(res.stdout)
        print(f"Saved 272-scenario P2 anchor comparison -> {args.out_md}")
    else:
        done_chunks = [c for c in CHUNKS if manifest.get(ARM_ID, {}).get(c)]
        print(f"\nPartial run completed ({len(done_chunks)}/4 chunks: {done_chunks}).")


if __name__ == "__main__":
    main()
