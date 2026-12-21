"""
Generate 3-panel publication-grade P3 summary figure:
  Panel A: Open-Loop Val dynamics & DPO Likelihood Displacement cure
  Panel B: Strict Trip-Disjoint Held-Out 109 closed-loop 6-arm comparison
  Panel C: v1 -> v2 closed-loop failure recovery & 0ms ONNX merge proof
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
P3_RUNS = REPO_ROOT / "deploy" / "artifacts" / "p3_runs"
OUT_IMG = REPO_ROOT / "assets" / "img" / "p3_lora_dpo_training_and_heldout.png"


def load_hist(name: str):
    with open(P3_RUNS / name / "train_history.json", "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    h_v1_dpo = load_hist("p3_dpo_r8")
    h_v2_dpo_raw = load_hist("p3_v2_dpo_aug")
    h_v2_sft = load_hist("p3_v2_sft_aug")
    h_v2_dpo_tr = load_hist("p3_v2_dpo_tr")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), dpi=220)
    fig.patch.set_facecolor("white")

    # =========================================================================
    # Panel A: Open-Loop Val ADE5 & DPO Preference Accuracy (Likelihood Displacement Diagnosis)
    # =========================================================================
    ax1 = axes[0]
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.grid(False)

    ep_raw = [r["epoch"] for r in h_v2_dpo_raw]
    ade_raw = [r["val_ade5_low_t"] for r in h_v2_dpo_raw]
    ep_sft = [r["epoch"] for r in h_v2_sft]
    ade_sft = [r["val_ade5_low_t"] for r in h_v2_sft]
    ep_tr = [r["epoch"] for r in h_v2_dpo_tr]
    ade_tr = [r["val_ade5_low_t"] for r in h_v2_dpo_tr]
    acc_tr = [100.0 * r["train_dpo_acc"] for r in h_v2_dpo_tr if r["epoch"] > 0]
    ep_tr_acc = [r["epoch"] for r in h_v2_dpo_tr if r["epoch"] > 0]

    l1, = ax1.plot(ep_raw, ade_raw, "o--", color="#D9534F", lw=2.0, ms=5, label="v2 DPO (β=2.0, unreg. drift)")
    l2, = ax1.plot(ep_sft, ade_sft, "s-", color="#4E79A7", lw=2.0, ms=5, label="v2 SFT+Aug (control)")
    l3, = ax1.plot(ep_tr, ade_tr, "D-", color="#2CA02C", lw=2.4, ms=5.5, label="v2 TR-DPO (β=0.5, w_ref=1.5)")
    l4, = ax1_r.plot(ep_tr_acc, acc_tr, "^:", color="#F28E2B", lw=2.0, ms=5.5, label="TR-DPO Pref. Acc (%)")

    ax1.annotate(
        "Likelihood\nDisplacement\n(+6.7 cm)",
        xy=(8, ade_raw[-1]),
        xytext=(5.1, 0.822),
        fontsize=8.5,
        color="#B52B27",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#D9534F", lw=1.3),
    )
    ax1.annotate(
        "Trust-Region\nPinned (0.771 m)",
        xy=(8, ade_tr[-1]),
        xytext=(4.4, 0.778),
        fontsize=8.5,
        color="#1E7A1E",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#2CA02C", lw=1.3),
    )

    ax1.set_title("(a) Open-Loop Val: DPO Trust-Region Control")
    ax1.set_xlabel("Post-Training Epoch (90.1K LoRA Params, 1.47%)")
    ax1.set_ylabel("Unseen Val 5s ADE @ t=0.15 (m)")
    ax1_r.set_ylabel("DPO Geo-Safety Pair Accuracy (%)", color="#C86D14")
    ax1_r.tick_params(axis="y", labelcolor="#C86D14")
    ax1.set_ylim(0.755, 0.848)
    ax1_r.set_ylim(45, 82)
    ax1.set_xticks(range(0, 9))
    lines = [l1, l2, l3, l4]
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8.0, framealpha=0.92)

    # =========================================================================
    # Panel B: Held-Out 109 Closed-Loop 6-Arm Comparison
    # =========================================================================
    ax2 = axes[1]
    arm_labels = [
        "Base\nPyTorch\n(s=10)",
        "Base\nORT s=5\n(P1)",
        "P2\nFrenet TE\n(s=5)",
        "P3 v1\nDPO\n(no-aug)",
        "P3 v2\nSFT+Aug\n(merged)",
        "P3 v2\nTR-DPO\n(merged)",
    ]
    pdms = [0.7591, 0.7813, 0.7796, 0.7139, 0.7714, 0.7718]
    coll = [0.8929, 0.9107, 0.9062, 0.8750, 0.9107, 0.9152]
    comf = [0.9077, 0.9286, 0.9464, 0.9315, 0.9375, 0.9375]

    x = np.arange(len(arm_labels))
    w = 0.26
    b1 = ax2.bar(x - w, pdms, w, label="Macro PDMS", color="#3B6998", edgecolor="white")
    b2 = ax2.bar(x, coll, w, label="No-Fault Collisions", color="#2CA02C", edgecolor="white")
    b3 = ax2.bar(x + w, comf, w, label="Comfort", color="#F28E2B", edgecolor="white")

    # Highlight v1 failure and v2 collision #1
    ax2.annotate(
        "Covariate Shift +\nUnder-Steer (-6.7%)",
        xy=(3 - w, pdms[3] + 0.032),
        xytext=(3.15, 0.815),
        fontsize=7.6,
        color="#B52B27",
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF5F5", edgecolor="#D9534F", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#D9534F", lw=1.2),
    )
    ax2.annotate(
        "#1 Safety\n91.52%",
        xy=(5, coll[5]),
        xytext=(4.65, 0.968),
        fontsize=8.2,
        color="#1E7A1E",
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#2CA02C", lw=1.2),
    )

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.004,
                f"{val*100:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
            )

    ax2.set_title("(b) Strict Trip-Disjoint Held-Out 109 (Macro)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(arm_labels, fontsize=8.0)
    ax2.set_ylabel("Closed-Loop Score (0 - 1)")
    ax2.set_ylim(0.62, 1.02)
    ax2.legend(loc="lower left", fontsize=8.2, ncol=3, framealpha=0.92)

    # =========================================================================
    # Panel C: v1 -> v2 Scenario Recovery + Zero-Overhead ONNX Proof
    # =========================================================================
    ax3 = axes[2]
    cats = [
        "waiting_for_pedestrian",
        "starting_left_turn",
        "high_lateral_acc",
        "following_with_lead",
        "low_magnitude_speed",
        "starting_right_turn",
        "high_magnitude_speed",
    ]
    v1_vals = [0.576, 0.448, 0.431, 0.919, 0.529, 0.619, 0.830]
    v2_vals = [0.823, 0.685, 0.542, 0.979, 0.580, 0.654, 0.832]
    base_pt = [0.824, 0.686, 0.461, 0.954, 0.539, 0.545, 0.817]

    deltas_v2_v1 = [(v2 - v1) * 100.0 for v1, v2 in zip(v1_vals, v2_vals)]
    deltas_v2_pt = [(v2 - bp) * 100.0 for v2, bp in zip(v2_vals, base_pt)]

    y = np.arange(len(cats))
    h = 0.36
    ax3.barh(y + h / 2, deltas_v2_v1, h, color="#2CA02C", alpha=0.88, label="v2 TR-DPO vs v1 (Recovery)")
    ax3.barh(y - h / 2, deltas_v2_pt, h, color="#4E79A7", alpha=0.88, label="v2 TR-DPO vs Base PyTorch s=10")
    ax3.axvline(0.0, color="#333333", lw=1.0)

    for yi, dv in zip(y, deltas_v2_v1):
        ax3.text(dv + 0.4, yi + h / 2, f"+{dv:.1f}%", va="center", ha="left", fontsize=7.8, color="#1E7A1E", fontweight="bold")
    for yi, dp in zip(y, deltas_v2_pt):
        if dp >= 0.5:
            ax3.text(dp + 0.4, yi - h / 2, f"+{dp:.1f}%", va="center", ha="left", fontsize=7.5, color="#2C5282")

    # Zero-overhead ONNX merge proof inset (placed cleanly in upper-right empty space)
    badge = (
        "Zero-Overhead Static ONNX Merge\n"
        "• LoRA: 90,144 params (1.47%, 370 KB)\n"
        "• Merge: 7.15e-7 | ORT: 6.79e-6\n"
        "• Graph: 726 nodes, 15.97 MB (+0 ops)\n"
        "• Latency: 4.74 ms vs 4.89 ms (+0.00 ms)"
    )
    ax3.text(
        0.98,
        0.97,
        badge,
        transform=ax3.transAxes,
        fontsize=7.5,
        va="top",
        ha="right",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F4F8FB", edgecolor="#4E79A7", lw=1.0),
    )

    ax3.set_title("(c) v1 → v2 Recovery & +0.00 ms Merge Proof")
    ax3.set_yticks(y)
    ax3.set_yticklabels(cats, fontsize=8.4)
    ax3.set_xlabel("Closed-Loop Category Score Gain (Δ %)")
    ax3.set_xlim(-1.0, 31.5)
    ax3.legend(loc="upper right", bbox_to_anchor=(0.98, 0.68), fontsize=7.6, framealpha=0.92)

    fig.suptitle(
        "P3: DiT Decoder Lightweight LoRA Post-Training, Zero-Overhead ONNX Merge & Strict Trip-Disjoint Held-Out 109 Verification",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    OUT_IMG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_IMG, dpi=220)
    print(f"Saved P3 summary chart -> {OUT_IMG}")


if __name__ == "__main__":
    main()
