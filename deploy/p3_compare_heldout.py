"""
Paired Held-Out 109-scenario closed-loop comparator for P3.

Filters any set of nuPlan simulation output directories strictly to the locked
109 Trip-Disjoint Held-Out tokens in `deploy/p3_split_manifest.json` and
computes exact nuPlan Macro-Average (14 scenario types), Micro-Average,
continuous dynamics stats, and per-type breakdown.
"""

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

KEY_AGG_COLS = [
    "score",
    "no_ego_at_fault_collisions",
    "drivable_area_compliance",
    "driving_direction_compliance",
    "ego_is_making_progress",
    "ego_is_comfortable",
    "ego_progress_along_expert_route",
    "time_to_collision_within_bound",
    "speed_limit_compliance",
]

DYNAMICS_METRICS = [
    ("ego_lon_acceleration", "lon_acc"),
    ("ego_lat_acceleration", "lat_acc"),
    ("ego_jerk", "jerk"),
    ("ego_lon_jerk", "lon_jerk"),
    ("ego_yaw_rate", "yaw_rate"),
    ("ego_yaw_acceleration", "yaw_acc"),
]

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


def normalize_path(p: str) -> str:
    if os.name == "nt" and p.startswith("/mnt/"):
        drive = p[5].upper()
        rest = p[6:].replace("/", "\\")
        return f"{drive}:{rest}"
    if os.name != "nt" and len(p) >= 2 and p[1] == ":":
        drive = p[0].lower()
        rest = p[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return p


def load_arm_filtered(exp_dirs: List[str], target_tokens: Set[str]):
    scen_dfs = []
    for raw_d in exp_dirs:
        d = normalize_path(raw_d)
        agg_files = glob.glob(os.path.join(d, "aggregator_metric", "*.parquet"))
        if not agg_files:
            raise FileNotFoundError(f"No aggregator_metric parquet in {d}")
        df = pd.read_parquet(agg_files[0])
        valid = df[~df["scenario"].isin(["final_score"]) & df["scenario_type"].notna()].copy()
        valid = valid[valid["scenario"] != valid["scenario_type"]]
        valid = valid[valid["scenario"].astype(str).isin(target_tokens)]
        scen_dfs.append(valid)

    all_scens = pd.concat(scen_dfs, ignore_index=True)
    all_scens = all_scens.drop_duplicates(subset=["scenario"], keep="last")
    n_total = len(all_scens)

    macro_summary = {}
    micro_summary = {}
    type_means = all_scens.groupby("scenario_type")
    for col in KEY_AGG_COLS:
        if col in all_scens.columns:
            micro_summary[col] = float(all_scens[col].mean())
            macro_summary[col] = float(type_means[col].mean().mean())
        else:
            micro_summary[col] = float("nan")
            macro_summary[col] = float("nan")

    per_type = {}
    for stype, grp in type_means:
        per_type[stype] = (
            len(grp),
            float(grp["score"].mean()),
            float(grp["ego_is_comfortable"].mean()) if "ego_is_comfortable" in grp.columns else float("nan"),
        )

    cont_stats = {}
    for mname, short in DYNAMICS_METRICS:
        mdfs = []
        for raw_d in exp_dirs:
            d = normalize_path(raw_d)
            p = os.path.join(d, "metrics", f"{mname}.parquet")
            if os.path.exists(p):
                mdf = pd.read_parquet(p)
                if "scenario_name" in mdf.columns:
                    mdf = mdf[mdf["scenario_name"].astype(str).isin(target_tokens)]
                mdfs.append(mdf)
        if not mdfs:
            continue
        mdf = pd.concat(mdfs, ignore_index=True)
        if "scenario_name" in mdf.columns:
            mdf = mdf.drop_duplicates(subset=["scenario_name"], keep="last")

        max_col = f"max_{mname}_stat_value"
        min_col = f"min_{mname}_stat_value"
        p90_col = f"p90_{mname}_stat_value"

        if max_col in mdf.columns and min_col in mdf.columns:
            abs_max = np.maximum(mdf[max_col].abs().to_numpy(dtype=float), mdf[min_col].abs().to_numpy(dtype=float))
            cont_stats[f"{short}_absmax_mean"] = float(np.nanmean(abs_max))
        if p90_col in mdf.columns:
            cont_stats[f"{short}_p90_mean"] = float(np.nanmean(mdf[p90_col].abs().to_numpy(dtype=float)))
        if "time_series_values" in mdf.columns:
            p95_list = []
            for ts in mdf["time_series_values"].dropna():
                arr = np.abs(np.asarray(ts, dtype=float))
                if arr.size > 0:
                    p95_list.append(float(np.percentile(arr, 95)))
            if p95_list:
                cont_stats[f"{short}_p95_mean"] = float(np.mean(p95_list))

    return n_total, macro_summary, micro_summary, cont_stats, per_type, all_scens


def format_markdown(arms: Dict[str, tuple]) -> str:
    labels = list(arms.keys())
    out = ["\n### Paired Held-Out Scenario Counts Verified\n"]
    for l in labels:
        out.append(f"- `{l}`: **{arms[l][0]}** unique Held-Out scenarios")

    header = "| Metric | " + " | ".join(labels) + " |"
    sep = "| :--- | " + " | ".join([":---:"] * len(labels)) + " |"

    out.append("\n### Held-Out Closed-Loop Metrics (Macro-Average across 14 scenario types)\n")
    out.append(header)
    out.append(sep)
    for col in KEY_AGG_COLS:
        vals = [f"{arms[l][1].get(col, float('nan')):.4f}" for l in labels]
        out.append(f"| `{col}` | " + " | ".join(vals) + " |")

    out.append("\n### Held-Out Closed-Loop Metrics (Micro-Average across 109 scenarios)\n")
    out.append(header)
    out.append(sep)
    for col in KEY_AGG_COLS:
        vals = [f"{arms[l][2].get(col, float('nan')):.4f}" for l in labels]
        out.append(f"| `{col}` | " + " | ".join(vals) + " |")

    all_cont = sorted({k for l in labels for k in arms[l][3].keys()})
    if all_cont:
        out.append("\n### Continuous Dynamics Stats (Mean across Held-Out scenarios)\n")
        out.append(header)
        out.append(sep)
        for col in all_cont:
            vals = [f"{arms[l][3].get(col, float('nan')):.4f}" for l in labels]
            out.append(f"| `{col}` | " + " | ".join(vals) + " |")

    all_types = sorted({k for l in labels for k in arms[l][4].keys()})
    if all_types:
        out.append("\n### Per-Scenario-Type Breakdown on Held-Out 109 (N | Score | Comfort)\n")
        out.append("| Scenario Type | N | " + " | ".join(labels) + " |")
        out.append("| :--- | :---: | " + " | ".join([":---:"] * len(labels)) + " |")
        for stype in all_types:
            cnt = next((arms[l][4][stype][0] for l in labels if stype in arms[l][4]), 0)
            vals = []
            for l in labels:
                if stype in arms[l][4]:
                    _, sc, cf = arms[l][4][stype]
                    vals.append(f"{sc:.3f} (c={cf:.2f})")
                else:
                    vals.append("-")
            out.append(f"| `{stype}` | {cnt} | " + " | ".join(vals) + " |")
    return "\n".join(out) + "\n"


def get_default_baseline_arms(sim_root: str) -> List[tuple]:
    arms = []
    base_dirs = [os.path.join(sim_root, d) for d in EXISTING_BASE_272]
    if all(os.path.isdir(normalize_path(d)) for d in base_dirs):
        arms.append(("base_pt_s10", base_dirs))

    p1_path = REPO_ROOT / "deploy" / "artifacts" / "anchor_272_manifest.json"
    if p1_path.is_file():
        with open(p1_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        for arm_id, short in [("ort_fp32_s5_272", "base_ort_s5")]:
            chunks = ["test14-hard-part1", "test14-hard-part2", "test14-hard-part3", "test14-hard-part4"]
            dirs = [m.get(arm_id, {}).get(c, "") for c in chunks]
            if all(d and os.path.isdir(normalize_path(d)) for d in dirs):
                arms.append((short, dirs))

    p2_path = REPO_ROOT / "deploy" / "artifacts" / "p2_272_manifest.json"
    if p2_path.is_file():
        with open(p2_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        chunks = ["test14-hard-part1", "test14-hard-part2", "test14-hard-part3", "test14-hard-part4"]
        dirs = [m.get("ort_fp32_s5_frenet_te_272", {}).get(c, "") for c in chunks]
        if all(d and os.path.isdir(normalize_path(d)) for d in dirs):
            arms.append(("p2_ort_s5_frenet", dirs))
    return arms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default=str(REPO_ROOT / "deploy" / "p3_split_manifest.json"))
    parser.add_argument("--include-baselines", action="store_true")
    parser.add_argument("--arm", action="append", default=[], help="label:dir1,dir2")
    parser.add_argument("--out-md", type=str, default="")
    args = parser.parse_args()

    with open(args.manifest, "r", encoding="utf-8") as f:
        split = json.load(f)
    target_tokens = set(split["heldout_tokens"])

    sim_root = str(REPO_ROOT / "exp" / "exp" / "simulation" / "closed_loop_nonreactive_agents" / "test14hard")
    arm_specs = []
    if args.include_baselines:
        arm_specs.extend(get_default_baseline_arms(sim_root))
    for spec in args.arm:
        label, dirs_str = spec.split(":", 1)
        dirs = [d.strip() for d in dirs_str.split(",") if d.strip()]
        arm_specs.append((label, dirs))

    arms = {}
    for label, dirs in arm_specs:
        arms[label] = load_arm_filtered(dirs, target_tokens)

    md = format_markdown(arms)
    print(md)
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"Saved -> {args.out_md}")


if __name__ == "__main__":
    main()
