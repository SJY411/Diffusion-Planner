"""
Step 5b: Quantization-Aware Closed-Loop Pareto Frontier analysis & plotting.

Joins:
  - Step 4 single-frame GPU latency (`deploy/artifacts/latency_benchmark.json`)
  - Step 5 nuPlan closed-loop simulation outputs (`deploy/artifacts/pareto_manifest.json`)

Computes for every configuration (PyTorch FP32 baseline + ORT FP32/FP16 x steps 10/5/4/2):
  - Closed-loop PDMS (Macro across scenario types & Micro across all scenarios)
  - Comfort (`ego_is_comfortable`), Collisions, Progress, Drivable Area
  - LQR Tracking Jerk Exceedance Rate (frame-level & scenario-level against nuPlan
    official comfort bounds: |mag_jerk| > 8.37 m/s^3 or |lon_jerk| > 4.13 m/s^3)
  - Continuous ego_jerk P95 & AbsMax (m/s^3)

Outputs:
  - Console Markdown comparison table
  - `deploy/artifacts/pareto_results.json`
  - `assets/img/p1_pareto_latency_vs_pdms_jerk.png` (publication-grade dual-panel figure)
"""

import argparse
import glob
import json
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Official nuPlan comfort bounds (ego_is_comfortable.py)
MAG_JERK_BOUND = 8.37   # m/s^3
LON_JERK_BOUND = 4.13   # m/s^3


def extract_closed_loop_metrics(exp_dirs: List[str]) -> Dict[str, float]:
    """Extract official nuPlan PDMS + LQR tracking jerk exceedance from 1 or more chunk dirs."""
    scen_dfs = []
    for d in exp_dirs:
        agg_files = glob.glob(os.path.join(d, "aggregator_metric", "*.parquet"))
        if not agg_files:
            raise FileNotFoundError(f"No aggregator_metric parquet in {d}")
        df = pd.read_parquet(agg_files[0])
        valid = df[~df["scenario"].isin(["final_score"]) & df["scenario_type"].notna()].copy()
        valid = valid[valid["scenario"] != valid["scenario_type"]]
        scen_dfs.append(valid)

    all_scens = pd.concat(scen_dfs, ignore_index=True).drop_duplicates(subset=["scenario"], keep="last")
    n_scens = len(all_scens)
    type_grp = all_scens.groupby("scenario_type")

    out: Dict[str, float] = {
        "n_scenarios": int(n_scens),
        "pdms_macro": float(type_grp["score"].mean().mean()),
        "pdms_micro": float(all_scens["score"].mean()),
        "comfort_macro": float(type_grp["ego_is_comfortable"].mean().mean()),
        "comfort_micro": float(all_scens["ego_is_comfortable"].mean()),
        "collisions_macro": float(type_grp["no_ego_at_fault_collisions"].mean().mean()),
        "progress_macro": float(type_grp["ego_progress_along_expert_route"].mean().mean()),
        "drivable_macro": float(type_grp["drivable_area_compliance"].mean().mean()),
    }

    # Load continuous LQR-tracked jerk time series from nuPlan metrics parquets
    def _load_metric(name: str) -> pd.DataFrame:
        dfs = []
        for d in exp_dirs:
            p = os.path.join(d, "metrics", f"{name}.parquet")
            if os.path.isfile(p):
                dfs.append(pd.read_parquet(p))
        if not dfs:
            return pd.DataFrame()
        m = pd.concat(dfs, ignore_index=True)
        if "scenario_name" in m.columns:
            m = m.drop_duplicates(subset=["scenario_name"], keep="last")
        return m

    mag_df = _load_metric("ego_jerk")
    lon_df = _load_metric("ego_lon_jerk")

    # Frame-level & scenario-level LQR jerk exceedance
    mag_by_scen = {}
    if not mag_df.empty and "time_series_values" in mag_df.columns:
        for _, row in mag_df.iterrows():
            ts = row["time_series_values"]
            if ts is not None and len(ts) > 0:
                mag_by_scen[row["scenario_name"]] = np.abs(np.asarray(ts, dtype=float))

    lon_by_scen = {}
    if not lon_df.empty and "time_series_values" in lon_df.columns:
        for _, row in lon_df.iterrows():
            ts = row["time_series_values"]
            if ts is not None and len(ts) > 0:
                lon_by_scen[row["scenario_name"]] = np.abs(np.asarray(ts, dtype=float))

    common_scens = sorted(set(mag_by_scen.keys()) | set(lon_by_scen.keys()))
    total_frames = 0
    exceed_frames = 0
    exceed_scens = 0
    mag_p95_list = []
    mag_max_list = []
    lon_p95_list = []

    for sname in common_scens:
        m_arr = mag_by_scen.get(sname)
        l_arr = lon_by_scen.get(sname)
        if m_arr is not None:
            mag_p95_list.append(float(np.percentile(m_arr, 95)))
            mag_max_list.append(float(np.max(m_arr)))
        if l_arr is not None:
            lon_p95_list.append(float(np.percentile(l_arr, 95)))

        if m_arr is not None and l_arr is not None:
            L = min(len(m_arr), len(l_arr))
            bad = (m_arr[:L] > MAG_JERK_BOUND) | (l_arr[:L] > LON_JERK_BOUND)
        elif m_arr is not None:
            bad = m_arr > MAG_JERK_BOUND
        else:
            bad = l_arr > LON_JERK_BOUND

        total_frames += int(bad.size)
        exceed_frames += int(np.sum(bad))
        if np.any(bad):
            exceed_scens += 1

    out["jerk_frame_exceed_pct"] = 100.0 * exceed_frames / max(1, total_frames)
    out["jerk_scen_exceed_pct"] = 100.0 * exceed_scens / max(1, len(common_scens))
    out["jerk_p95_mean"] = float(np.mean(mag_p95_list)) if mag_p95_list else float("nan")
    out["jerk_absmax_mean"] = float(np.mean(mag_max_list)) if mag_max_list else float("nan")
    out["lon_jerk_p95_mean"] = float(np.mean(lon_p95_list)) if lon_p95_list else float("nan")
    return out


def lookup_latency(bench: Dict, backend: str, precision: str, steps: int) -> Tuple[float, float]:
    """Return (P50_ms, P95_ms) from Step 4 latency_benchmark.json."""
    if backend == "pt":
        target = "PyTorch FP32"
    elif precision == "fp32":
        target = "ORT FP32 + CUDAGraph"
    else:
        target = "ORT FP16 + CUDAGraph"

    for row in bench.get("step_sweep", []):
        if row["backend"] == target and int(row["steps"]) == int(steps):
            return float(row["p50"]), float(row["p95"])
    raise KeyError(f"Latency entry not found for ({target}, steps={steps})")


def compute_pareto_front(points: List[Dict], y_key: str, higher_is_better: bool = True) -> List[Dict]:
    """Extract non-dominated Pareto frontier sorted by ascending latency."""
    pts = sorted(points, key=lambda r: r["latency_p50_ms"])
    front = []
    best_y = -float("inf") if higher_is_better else float("inf")
    for p in pts:
        y = p[y_key]
        if (higher_is_better and y > best_y) or (not higher_is_better and y < best_y):
            front.append(p)
            best_y = y
    return front


def plot_pareto_figure(rows: List[Dict], out_png: str) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 11.8,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.8,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.4, 5.4), dpi=300)

    pt_rows = [r for r in rows if r["backend"] == "pt"]
    fp32_rows = sorted([r for r in rows if r["backend"] == "onnx" and r["precision"] == "fp32"], key=lambda x: x["steps"])
    fp16_rows = sorted([r for r in rows if r["backend"] == "onnx" and r["precision"] == "fp16"], key=lambda x: x["steps"])

    pt_p50 = pt_rows[0]["latency_p50_ms"] if pt_rows else 55.45

    def _style_xaxis(ax):
        ax.set_xscale("log")
        ax.set_xlim(2.4, 72.0)
        ax.set_xticks([3, 4, 5, 7, 10, 15, 25, 55])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Single-Frame Latency P50 (ms, log)  ← Faster")

    def _plot_curves(ax, y_key, show_pareto=True, higher_better=True):
        if fp32_rows:
            ax.plot(
                [r["latency_p50_ms"] for r in fp32_rows],
                [r[y_key] for r in fp32_rows],
                color="#1f77b4", marker="o", linewidth=2.2, markersize=8,
                label="ORT FP32 (IEEE) + CUDA Graph", zorder=4,
            )
        if fp16_rows:
            ax.plot(
                [r["latency_p50_ms"] for r in fp16_rows],
                [r[y_key] for r in fp16_rows],
                color="#e67e22", marker="s", linewidth=2.2, markersize=7.5,
                label="ORT FP16 (Mixed) + CUDA Graph", zorder=4,
            )
        if pt_rows:
            r0 = pt_rows[0]
            ax.scatter(
                [r0["latency_p50_ms"]], [r0[y_key]],
                color="#d62728", marker="*", s=260, edgecolors="black", linewidths=0.8,
                label="PyTorch FP32 Baseline (s=10)", zorder=6,
            )
            ax.axhline(r0[y_key], color="#d62728", linestyle=":", linewidth=1.2, alpha=0.6)
        if show_pareto:
            front = compute_pareto_front(rows, y_key, higher_is_better=higher_better)
            if len(front) >= 2:
                ax.plot(
                    [r["latency_p50_ms"] for r in front],
                    [r[y_key] for r in front],
                    color="#2ca02c", linestyle="--", linewidth=1.8, alpha=0.85,
                    label="Pareto Frontier", zorder=3,
                )
        _style_xaxis(ax)

    # ------------------------------------------------------------------
    # Panel (a): Latency vs Closed-Loop Macro PDMS
    # ------------------------------------------------------------------
    _plot_curves(ax1, "pdms_macro", show_pareto=True, higher_better=True)
    ax1.set_ylim(0.752, 0.790)
    ax1.set_ylabel("Closed-Loop Driving Score (Macro PDMS)  ↑")
    ax1.set_title("(a) Latency vs. Closed-Loop PDMS", pad=10)

    fp32_offsets_a = {2: (0, 10), 4: (-7, 6), 5: (7, 8), 10: (8, 5)}
    fp16_offsets_a = {2: (-2, -16), 4: (-8, -12), 5: (8, -12), 10: (-8, 0)}
    for r in fp32_rows:
        spd = pt_p50 / r["latency_p50_ms"]
        ox, oy = fp32_offsets_a.get(r["steps"], (0, 8))
        ha = "left" if ox > 0 else ("right" if ox < 0 else "center")
        ax1.annotate(
            f"s={r['steps']} ({spd:.1f}x)", (r["latency_p50_ms"], r["pdms_macro"]),
            textcoords="offset points", xytext=(ox, oy),
            ha=ha, fontsize=8.2, color="#154360", fontweight="bold",
        )
    for r in fp16_rows:
        ox, oy = fp16_offsets_a.get(r["steps"], (6, -12))
        ha = "left" if ox > 0 else ("right" if ox < 0 else "center")
        ax1.annotate(
            f"FP16 s={r['steps']}", (r["latency_p50_ms"], r["pdms_macro"]),
            textcoords="offset points", xytext=(ox, oy),
            ha=ha, fontsize=8.0, color="#935116",
        )
    if pt_rows:
        r0 = pt_rows[0]
        ax1.annotate(
            f"PT FP32\n{r0['latency_p50_ms']:.1f}ms (1.0x)", (r0["latency_p50_ms"], r0["pdms_macro"]),
            textcoords="offset points", xytext=(-8, -28),
            ha="right", fontsize=8.4, color="#922b21", fontweight="bold",
        )
    ax1.legend(loc="lower right", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (b): Latency vs Safety (No At-Fault Collisions)
    # ------------------------------------------------------------------
    _plot_curves(ax2, "collisions_macro", show_pareto=True, higher_better=True)
    ax2.set_ylim(0.890, 0.920)
    ax2.set_ylabel("No Ego At-Fault Collisions (Macro)  ↑")
    ax2.set_title("(b) Latency vs. Collision Safety (Step Cliff)", pad=10)

    fp32_offsets_b = {2: (2, 10), 4: (4, -15), 5: (-8, 8), 10: (8, 4)}
    fp16_offsets_b = {2: (-2, -16), 4: (-10, 8), 5: (6, -12), 10: (0, 9)}
    for r in fp32_rows:
        ox, oy = fp32_offsets_b.get(r["steps"], (0, 8))
        ha = "left" if ox > 0 else ("right" if ox < 0 else "center")
        ax2.annotate(
            f"s={r['steps']}", (r["latency_p50_ms"], r["collisions_macro"]),
            textcoords="offset points", xytext=(ox, oy),
            ha=ha, fontsize=8.4, color="#154360", fontweight="bold",
        )
    for r in fp16_rows:
        ox, oy = fp16_offsets_b.get(r["steps"], (6, -12))
        ha = "left" if ox > 0 else ("right" if ox < 0 else "center")
        ax2.annotate(
            f"FP16 s={r['steps']}", (r["latency_p50_ms"], r["collisions_macro"]),
            textcoords="offset points", xytext=(ox, oy),
            ha=ha, fontsize=8.0, color="#935116",
        )
    if pt_rows:
        r0 = pt_rows[0]
        ax2.annotate(
            f"PT FP32\n{r0['collisions_macro']:.4f}", (r0["latency_p50_ms"], r0["collisions_macro"]),
            textcoords="offset points", xytext=(-8, -26),
            ha="right", fontsize=8.4, color="#922b21", fontweight="bold",
        )
    # Highlight the safety-preserving knee (ORT FP32 s=5 & s=10)
    ax2.axhspan(0.910, 0.920, color="#2ca02c", alpha=0.07, zorder=1)
    ax2.text(14.5, 0.9165, "Safety-Preserving Zone\n(FP32 s=5 & s=10)", fontsize=8.2, color="#1e8449", fontweight="bold")
    ax2.legend(loc="lower right", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (c): Latency vs LQR Tracking Jerk P95 + Exceedance Callout
    # ------------------------------------------------------------------
    _plot_curves(ax3, "jerk_p95_mean", show_pareto=False, higher_better=False)
    ax3.set_ylim(0.710, 0.802)
    ax3.set_ylabel("LQR Tracking Ego Jerk P95 (m/s³)  ↓")
    ax3.set_title("(c) Latency vs. LQR Jerk P95 & Exceedance", pad=10)

    fp32_offsets_c = {2: (6, -12), 4: (7, -11), 5: (-12, 8), 10: (-12, 8)}
    fp16_offsets_c = {2: (-4, 9), 4: (-10, 9), 5: (8, -6), 10: (8, -4)}
    for r in fp32_rows:
        ox, oy = fp32_offsets_c.get(r["steps"], (0, 8))
        ax3.annotate(
            f"s={r['steps']}", (r["latency_p50_ms"], r["jerk_p95_mean"]),
            textcoords="offset points", xytext=(ox, oy),
            ha="left" if ox > 0 else "right", fontsize=8.4, color="#154360", fontweight="bold",
        )
    for r in fp16_rows:
        ox, oy = fp16_offsets_c.get(r["steps"], (6, -10))
        if r["steps"] == 10:
            lbl = f"FP16 s=10\nJerk Excd: {r['jerk_scen_exceed_pct']:.1f}%↑\n(vs 4.4% base)"
            ax3.annotate(
                lbl, (r["latency_p50_ms"], r["jerk_p95_mean"]),
                textcoords="offset points", xytext=(10, -46),
                ha="center", fontsize=8.0, color="#b03a2e", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fdedec", ec="#e74c3c", lw=0.9),
                arrowprops=dict(arrowstyle="->", color="#e74c3c", lw=1.0),
            )
        else:
            ax3.annotate(
                f"FP16 s={r['steps']}", (r["latency_p50_ms"], r["jerk_p95_mean"]),
                textcoords="offset points", xytext=(ox, oy),
                ha="left" if ox >= 0 else "right", fontsize=8.0, color="#935116",
            )
    if pt_rows:
        r0 = pt_rows[0]
        ax3.annotate(
            f"PT FP32\nJerk Excd: {r0['jerk_scen_exceed_pct']:.1f}%", (r0["latency_p50_ms"], r0["jerk_p95_mean"]),
            textcoords="offset points", xytext=(-8, -28),
            ha="right", fontsize=8.2, color="#922b21", fontweight="bold",
        )
    ax3.legend(loc="lower right", framealpha=0.92)

    n_scens = rows[0]["n_scenarios"] if rows else 0
    fig.suptitle(
        f"Diffusion-Planner Quantization-Aware Closed-Loop Pareto Frontier (nuPlan test14-hard, N={n_scens}, seed=42)",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"\nSaved Pareto figure -> {out_png}")


def main():
    parser = argparse.ArgumentParser(description="Analyze & plot P1 closed-loop Pareto frontier.")
    parser.add_argument("--manifest", type=str, default="deploy/artifacts/pareto_manifest.json")
    parser.add_argument("--bench-json", type=str, default="deploy/artifacts/latency_benchmark.json")
    parser.add_argument("--out-json", type=str, default="deploy/artifacts/pareto_results.json")
    parser.add_argument("--out-png", type=str, default="assets/img/p1_pareto_latency_vs_pdms_jerk.png")
    args = parser.parse_args()

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(args.bench_json, "r", encoding="utf-8") as f:
        bench = json.load(f)

    rows = []
    for arm_id, meta in manifest.items():
        exp_dirs = meta["exp_dir"] if isinstance(meta["exp_dir"], list) else [meta["exp_dir"]]
        cl = extract_closed_loop_metrics(exp_dirs)
        p50_ms, p95_ms = lookup_latency(bench, meta["backend"], meta["precision"], meta["steps"])
        rows.append({
            "id": arm_id,
            "label": meta["label"],
            "backend": meta["backend"],
            "precision": meta["precision"],
            "steps": int(meta["steps"]),
            "latency_p50_ms": p50_ms,
            "latency_p95_ms": p95_ms,
            **cl,
        })

    # Sort nicely: PT first, then ORT FP32 (10->2), then ORT FP16 (10->2)
    order_key = lambda r: (0 if r["backend"] == "pt" else (1 if r["precision"] == "fp32" else 2), -r["steps"])
    rows.sort(key=order_key)

    pt_p50 = next((r["latency_p50_ms"] for r in rows if r["backend"] == "pt"), 55.45)
    pt_pdms = next((r["pdms_macro"] for r in rows if r["backend"] == "pt"), 0.0)

    print("\n### Quantization-Aware Closed-Loop Pareto Frontier Summary\n")
    print(
        "| Config | P50 (ms) | Speedup | N | Macro PDMS | ΔPDMS | Comfort | Collisions | "
        "Jerk Excd (Scen%) | Jerk Excd (Frame%) | Jerk P95 (m/s³) |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        spd = pt_p50 / r["latency_p50_ms"]
        dpdms = r["pdms_macro"] - pt_pdms
        print(
            f"| `{r['label']}` | {r['latency_p50_ms']:.2f} | {spd:.2f}x | {r['n_scenarios']} | "
            f"**{r['pdms_macro']:.4f}** | {dpdms:+.4f} | {r['comfort_macro']:.4f} | "
            f"{r['collisions_macro']:.4f} | {r['jerk_scen_exceed_pct']:.1f}% | "
            f"{r['jerk_frame_exceed_pct']:.2f}% | {r['jerk_p95_mean']:.3f} |"
        )

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved structured Pareto results -> {args.out_json}")

    if len(rows) >= 2:
        plot_pareto_figure(rows, args.out_png)


if __name__ == "__main__":
    main()
