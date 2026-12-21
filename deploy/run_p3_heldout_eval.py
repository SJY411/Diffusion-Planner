"""
P3 Step 7: Strict Trip-Disjoint Held-Out 109-scenario closed-loop evaluation runner.

Runs any P3 merged-ONNX arm across the 2 locked Held-Out chunks
(`test14-hard-p3-heldout-part1`: 55 + `test14-hard-p3-heldout-part2`: 54 = 109 scenarios)
on the single-GPU Ray pipeline, automatically prunes heavy `simulation_log/` msgpack files
after parquet verification, persists resumable progress to `deploy/artifacts/p3_heldout_manifest.json`,
and runs paired comparison against P0/P1/P2 baselines on the exact same 109 scenarios.
"""

import argparse
import glob
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Dict, List

CHUNKS = ["test14-hard-p3-heldout-part1", "test14-hard-p3-heldout-part2"]

FRENET_TE_ARGS = [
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
    parser = argparse.ArgumentParser(description="Evaluate a P3 merged-ONNX arm on Held-Out 109 scenarios.")
    parser.add_argument("--arm-id", type=str, required=True, help="e.g. p3_sft_s5, p3_dpo_s5, p3_dpo_s5_frenet")
    parser.add_argument("--onnx-dir", type=str, required=True, help="Directory with encoder.onnx and dit_denoiser.onnx")
    parser.add_argument("--diffusion-steps", type=int, default=5)
    parser.add_argument("--use-frenet-te", action="store_true", help="Stack P2 Frenet-decoupled TE on top of P3 model")
    parser.add_argument("--threads-per-node", type=int, default=4)
    parser.add_argument("--gpus-per-sim", type=float, default=0.2)
    parser.add_argument("--manifest", type=str, default="deploy/artifacts/p3_heldout_manifest.json")
    parser.add_argument("--out-md", type=str, default="exp/p3_heldout109_comparison.md")
    parser.add_argument("--keep-sim-logs", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    exp_root = os.environ.get("NUPLAN_EXP_ROOT", str(repo_root / "exp"))
    sim_root = os.path.join(exp_root, "exp", "simulation", "closed_loop_nonreactive_agents", "test14hard")

    manifest_path = repo_root / args.manifest
    manifest: Dict[str, Dict[str, str]] = {}
    if manifest_path.is_file():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    manifest.setdefault(args.arm_id, {})

    extra_args = [
        "--onnx-dir", args.onnx_dir,
        "--onnx-precision", "fp32",
        "--onnx-cuda-graph", "0",
        "--onnx-tf32", "0",
        "--diffusion-steps", str(args.diffusion_steps),
    ]
    if args.use_frenet_te:
        extra_args.extend(FRENET_TE_ARGS)

    for idx, chunk in enumerate(CHUNKS, 1):
        existing = manifest[args.arm_id].get(chunk, "")
        if existing and glob.glob(os.path.join(existing, "aggregator_metric", "*.parquet")):
            print(f"[{args.arm_id} | {idx}/2] SKIP {chunk} (already done: {existing})")
            continue

        tag = f"p3h_{args.arm_id}_p{idx}"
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
        ] + extra_args

        print(f"\n{'=' * 78}")
        print(f"[{args.arm_id} | chunk {idx}/2: {chunk}] Launching ...")
        print(f"{'=' * 78}")
        t0 = time.time()
        subprocess.run(cmd, cwd=str(repo_root), check=True)
        elapsed = time.time() - t0

        exp_dir = find_latest_exp_dir(sim_root, tag)
        if not exp_dir:
            raise RuntimeError(f"Completed {args.arm_id} {chunk} but parquet not found for tag {tag}")

        if not args.keep_sim_logs:
            prune_sim_logs_if_verified(exp_dir)

        manifest[args.arm_id][chunk] = exp_dir
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(f"[{args.arm_id} | chunk {idx}/2] DONE in {elapsed:.1f}s -> {exp_dir}")

    # Run paired Held-Out 109 comparison across baselines + all completed P3 arms
    cmp_cmd = [
        sys.executable,
        str(repo_root / "deploy" / "p3_compare_heldout.py"),
        "--include-baselines",
        "--out-md", str(repo_root / args.out_md),
    ]
    for arm_name, chunk_map in manifest.items():
        dirs = [chunk_map.get(c, "") for c in CHUNKS]
        if all(d and os.path.isdir(d) for d in dirs):
            cmp_cmd.extend(["--arm", f"{arm_name}:" + ",".join(dirs)])

    print("\nRunning paired Held-Out 109 comparison ...")
    subprocess.run(cmp_cmd, cwd=str(repo_root), check=True)


if __name__ == "__main__":
    main()
