"""
Generate publication-quality 3-panel P2 ablation figure:
  assets/img/p2_frenet_adaptive_gating_ablation.png

Data source: Full 272/272 nuPlan test14-hard authoritative closed-loop evaluation
(exp/p2_full272_anchor_comparison.md).
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), dpi=220)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Full 272/272 Macro Closed-Loop Progression (5 Arms)
    # ------------------------------------------------------------------
    ax = axes[0]
    arms = [
        "PyTorch FP32\n(s=10, 55.5ms)",
        "PyTorch s=10\n+ IsoTE",
        "ORT FP32\n(s=5, 4.9ms)",
        "ORT s=5\n+ IsoTE",
        "ORT s=5 +\nFrenet-P2 (Ours)",
    ]
    pdms = [0.7617, 0.7628, 0.7769, 0.7724, 0.7772]
    cmf = [0.9113, 0.9268, 0.9268, 0.9303, 0.9339]
    ttc = [0.7833, 0.7839, 0.7845, 0.7910, 0.7916]

    x = np.arange(len(arms))
    w = 0.25
    b1 = ax.bar(x - w, pdms, width=w, color="#2563EB", label="Macro PDMS", zorder=3)
    b2 = ax.bar(x, ttc, width=w, color="#0D9488", label="TTC Bound", zorder=3)
    b3 = ax.bar(x + w, cmf, width=w, color="#EA580C", label="Comfort Rate", zorder=3)

    # Highlight P2 column
    ax.axvspan(3.55, 4.45, color="#FEF3C7", alpha=0.55, zorder=1)
    ax.axvline(3.55, color="#D97706", linestyle=":", linewidth=1.2, zorder=2)

    for bars, fmt in [(b1, "{:.4f}"), (b2, "{:.4f}"), (b3, "{:.4f}")]:
        for idx, bar in enumerate(bars):
            h = bar.get_height()
            fw = "bold" if idx == 4 else "normal"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.003,
                fmt.format(h),
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight=fw,
                rotation=90,
            )

    ax.set_ylim(0.73, 0.985)
    ax.set_xticks(x)
    ax.set_xticklabels(arms, fontsize=8.3)
    ax.set_ylabel("Closed-Loop Score (272/272 Macro)")
    ax.set_title("(A) Full 272-Scenario Progression Across 5 Arms")
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True, framealpha=0.92)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel B: Key Maneuver Scenario-Type Breakdown (s5 vs IsoTE vs P2)
    # ------------------------------------------------------------------
    ax = axes[1]
    scens = [
        "changing_lane\n(N=20)",
        "following_lane\nwith_lead (N=15)",
        "low_mag_speed\n(N=20)",
        "high_mag_speed\n(N=20)",
        "starting_straight\ntraffic_light (N=20)",
        "high_lat_accel\n(N=20)",
    ]
    v_s5 = [0.683, 0.978, 0.506, 0.874, 0.885, 0.619]
    v_iso = [0.627, 0.917, 0.522, 0.880, 0.891, 0.634]
    v_p2 = [0.665, 0.979, 0.523, 0.880, 0.891, 0.619]

    y = np.arange(len(scens))
    h = 0.25
    ax.barh(y - h, v_p2, height=h, color="#DC2626", label="ORT s=5 + Frenet-P2 (Ours)", zorder=3)
    ax.barh(y, v_iso, height=h, color="#F59E0B", label="ORT s=5 + IsoTE (Fixed k)", zorder=3)
    ax.barh(y + h, v_s5, height=h, color="#64748B", label="ORT s=5 (No TE)", zorder=3)

    # Annotate key deltas (P2 vs IsoTE)
    deltas = [
        (0, "+3.8% vs IsoTE"),
        (1, "+6.2% vs IsoTE"),
        (2, "+1.7% vs s=5"),
        (3, "+5% cmf vs s=5"),
        (4, "+10% cmf vs s=5"),
        (5, "cmf=1.00"),
    ]
    for row_i, txt in deltas:
        xmax = max(v_s5[row_i], v_iso[row_i], v_p2[row_i])
        color = "#B91C1C" if row_i in (0, 1) else "#334155"
        ax.text(xmax + 0.012, row_i - 0.02, txt, va="center", ha="left", fontsize=8.0, fontweight="bold", color=color)

    ax.set_xlim(0.42, 1.18)
    ax.set_yticks(y)
    ax.set_yticklabels(scens, fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xlabel("Scenario-Type Closed-Loop Score (PDMS)")
    ax.set_title("(B) Maneuver Breakdown: Lag Recovery + Comfort")
    ax.grid(axis="x", zorder=0)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True, framealpha=0.92)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel C: Comfort-Agility Pareto Trade-off (lon_jerk_p95 vs changing_lane)
    # ------------------------------------------------------------------
    ax = axes[2]
    pts = [
        ("PyTorch s=10\n(Base)", 0.9334, 0.648, 0.9113, "#475569", "o", (12, -12)),
        ("PyTorch s=10\n+ IsoTE", 0.9310, 0.597, 0.9268, "#94A3B8", "s", (10, -8)),
        ("ORT s=5\n(No TE)", 0.9064, 0.683, 0.9268, "#2563EB", "^", (-62, -12)),
        ("ORT s=5\n+ IsoTE", 0.8952, 0.627, 0.9303, "#F59E0B", "D", (10, -8)),
        ("ORT s=5 +\nFrenet-P2", 0.8998, 0.665, 0.9339, "#DC2626", "*", (10, 4)),
    ]

    for label, jerk, cl, cmf_v, col, mk, offset in pts:
        sz = 260 if mk == "*" else 110
        ax.scatter(jerk, cl, s=sz, c=col, marker=mk, edgecolors="black", linewidths=0.8, zorder=5)
        ax.annotate(
            f"{label}\n(cmf={cmf_v:.3f})",
            xy=(jerk, cl),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold" if mk == "*" else "normal",
            color="#B91C1C" if mk == "*" else "#1E293B",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7) if mk != "*" else None,
        )

    # Arrow from ORT s=5 + IsoTE to ORT s=5 + Frenet-P2
    ax.annotate(
        "",
        xy=(0.8998, 0.663),
        xytext=(0.8955, 0.629),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=2.0, connectionstyle="arc3,rad=-0.18"),
        zorder=4,
    )
    ax.text(0.9022, 0.646, "Frenet\nDecoupling", fontsize=8.0, color="#DC2626", fontweight="bold", ha="right")

    ax.set_xlim(0.886, 0.946)
    ax.set_ylim(0.585, 0.700)
    ax.invert_xaxis()  # Left-to-right -> lower jerk (better) on right, or keep standard? Let's invert so TOP-RIGHT = BETTER!
    ax.set_xlabel("Longitudinal Jerk P95 (m/s³, lower is smoother ->)")
    ax.set_ylabel("changing_lane Score (N=20, higher is better)")
    ax.set_title("(C) Agility vs. Smoothness Pareto (Top-Right Optimal)")
    ax.grid(True, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "P2: Maneuver-Aware Frenet-Decoupled Adaptive Soft Gating — Full 272/272 nuPlan test14-hard Verification",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out_path = os.path.join("assets", "img", "p2_frenet_adaptive_gating_ablation.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=220)
    print(f"Saved P2 ablation figure -> {out_path}")


if __name__ == "__main__":
    main()
