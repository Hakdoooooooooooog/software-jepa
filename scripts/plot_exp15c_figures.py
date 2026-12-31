"""
Reproduce publication-grade exp15c operational compute-savings figure:
  - figures/fig10_exp15c_early_abort_pruning.png

Reads strictly from committed JSON log:
  - results/exp15_step2c_early_abort_results.json

Usage:
    python scripts/plot_exp15c_figures.py \
      --results-dir results \
      --out-dir figures
"""

import argparse
import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np


TEAL = "#0E6251"
TEAL_DARK = "#0B4F42"
TEAL_BG = "#E8F8F5"
NAVY = "#1F618D"
NAVY_DARK = "#154360"
NAVY_BG = "#EBF5FB"
RED = "#C0392B"
RED_DARK = "#7B241C"
SLATE = "#64748B"
SLATE_DARK = "#334155"
AMBER = "#D68910"
AMBER_DARK = "#9A7D0A"
PURPLE = "#7D3C98"


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.titlesize": 10.1,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "figure.dpi": 300,
    })


def _load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _m(node) -> float:
    if isinstance(node, dict) and "mean" in node:
        return float(node["mean"])
    return float(node)


def plot_fig10_exp15c(rep: dict, out_path: Path):
    """3-panel (2x2 split) figure for exp15c early-abort, pruning, and latency."""
    fig = plt.figure(figsize=(15.8, 6.2))
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(
        2, 3,
        width_ratios=[1.12, 1.12, 1.05],
        height_ratios=[1.0, 1.0],
        hspace=0.46,
        wspace=0.33,
    )

    ax_ab_4b = fig.add_subplot(gs[0, 0])
    ax_ab_9b = fig.add_subplot(gs[1, 0])
    ax_pr_4b = fig.add_subplot(gs[0, 1])
    ax_pr_9b = fig.add_subplot(gs[1, 1])
    ax_asym = fig.add_subplot(gs[:, 2])

    agg_b = rep["aggregate"]["budgets"]["100pct"]
    qs = ["q20", "q30", "q40", "q50", "q60", "q70"]
    arm_specs = [
        ("arm5_hybrid_fusion", "Hybrid Fusion (4,995d)", TEAL, "o", "-", 2.0),
        ("arm3_raw_full", "Arm 3: Raw Qwen (4,611d)", NAVY, "s", "-", 1.6),
        ("arm5_frozen_z_plus_num", "Frozen JEPA (387d)", AMBER, "^", "-", 1.6),
        ("step2a_tfidf_num", "TF-IDF + Num", PURPLE, "D", ":", 1.3),
        ("arm4_random_gru_plus_num", "Random GRU (387d)", SLATE, "x", "--", 1.3),
    ]

    # ------------------------------------------------------------------
    # Panels (a1, a2): Single-Rollout Early-Abort Pareto (t=16, 100pct)
    # ------------------------------------------------------------------
    for ax, sp, title in [
        (ax_ab_4b, "harbor_test_4b", "(a) Early-Abort Pareto: Harbor 4B (t=16, 100%)"),
        (ax_ab_9b, "harbor_test_9b", "Harbor 9B (t=16, 100%)"),
    ]:
        # Random-abort reference curve from Hybrid realized abort rates
        hy_by_q = agg_b["arm5_hybrid_fusion"]["abort"]["t16"]["splits"][sp]["by_q"]
        rx = [_m(hy_by_q[q]["random_steps_saved_active_pct"]) for q in qs]
        ry = [_m(hy_by_q[q]["random_recall_active_pct"]) for q in qs]
        ax.plot(rx, ry, color=RED, linestyle="--", linewidth=1.2, label="Random Abort (matched rate)", zorder=2)

        for akey, alabel, col, mk, ls, lw in arm_specs:
            by_q = agg_b[akey]["abort"]["t16"]["splits"][sp]["by_q"]
            xs = [_m(by_q[q]["steps_saved_active_pct"]) for q in qs]
            ys = [_m(by_q[q]["recall_retained_active_pct"]) for q in qs]
            ax.plot(xs, ys, color=col, marker=mk, markersize=4.4, linestyle=ls, linewidth=lw, label=alabel, zorder=4)
            if akey == "arm5_hybrid_fusion":
                for q_tag, x_v, y_v in zip(("q30", "q50", "q70"), [xs[1], xs[3], xs[5]], [ys[1], ys[3], ys[5]]):
                    ax.annotate(
                        q_tag, (x_v, y_v),
                        textcoords="offset points", xytext=(3, 4),
                        fontsize=6.3, color=TEAL_DARK, fontweight="bold",
                    )

        ax.set_title(title, fontsize=9.3)
        ax.set_ylabel("Resolve Recall Retained (%)")
        if ax is ax_ab_9b:
            ax.set_xlabel("Active-Pool Steps Saved (%)")
        ax.grid(True, linestyle="--", alpha=0.35, color="#AAAAAA")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ax is ax_ab_4b:
            ax.legend(loc="lower left", fontsize=6.0, ncol=1, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panels (b1, b2): Parallel Rollout Pruning (t=16, eligible tasks)
    # ------------------------------------------------------------------
    ks = ["k1", "k2", "k4", "k8"]
    prune_specs = [
        ("arm5_hybrid_fusion", "Hybrid Fusion (4,995d)", TEAL, "o", "-", 2.0),
        ("arm3_raw_full", "Arm 3: Raw Qwen (4,611d)", NAVY, "s", "-", 1.6),
        ("arm5_frozen_z_plus_num", "Frozen JEPA (387d)", AMBER, "^", "-", 1.6),
        ("arm4_random_gru_plus_num", "Random GRU (387d)", SLATE, "x", "--", 1.3),
    ]
    for ax, sp, title in [
        (ax_pr_4b, "harbor_test_4b", "(b) Harbor 4B (48 tasks, mean N=15.44)"),
        (ax_pr_9b, "harbor_test_9b", "Harbor 9B (48 tasks, mean N=15.79)"),
    ]:
        hy_pk = agg_b["arm5_hybrid_fusion"]["pruning"]["t16"]["splits"][sp]["by_k"]
        full_pass = _m(agg_b["arm5_hybrid_fusion"]["pruning"]["t16"]["splits"][sp]["full_n_pass_pct"])
        cx_ref = [_m(hy_pk[k]["compute_frac_pct"]) for k in ks] + [100.0]
        iso_ref = [_m(hy_pk[k]["blind_iso_compute_pct"]) for k in ks] + [full_pass]
        ax.plot(cx_ref, iso_ref, color=RED, linestyle="--", linewidth=1.25, label="Blind (est. step budget)", zorder=2)
        ax.axhline(full_pass, color="#777777", linestyle=":", linewidth=1.0, label=f"Full-N Pass ({full_pass:.1f}%)", zorder=1)

        for akey, alabel, col, mk, ls, lw in prune_specs:
            pk = agg_b[akey]["pruning"]["t16"]["splits"][sp]["by_k"]
            xs = [_m(pk[k]["compute_frac_pct"]) for k in ks] + [100.0]
            ys = [_m(pk[k]["pass_at_k_pct"]) for k in ks] + [full_pass]
            ax.plot(xs, ys, color=col, marker=mk, markersize=4.4, linestyle=ls, linewidth=lw, label=alabel, zorder=4)
            if akey == "arm5_hybrid_fusion":
                for k_lbl, xv, yv in zip(("k=1", "k=2", "k=4", "k=8"), xs[:4], ys[:4]):
                    ox, oy, ha_m = (5, -2, "left") if k_lbl == "k=1" else (0, 6, "center")
                    ax.annotate(
                        k_lbl, (xv, yv),
                        textcoords="offset points", xytext=(ox, oy),
                        ha=ha_m, fontsize=6.2, color=TEAL_DARK, fontweight="bold",
                    )

        ax.set_title(title, fontsize=9.3)
        ax.set_ylabel("Task Pass@k (%)")
        ax.set_xlim(28, 105)
        if ax is ax_pr_9b:
            ax.set_xlabel("Steps used (% of all active rollouts)")
        ax.grid(True, linestyle="--", alpha=0.35, color="#AAAAAA")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ax is ax_pr_4b:
            ax.legend(loc="lower right", fontsize=6.0, ncol=1, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (c): Resolved vs Failed Step-Length Asymmetry + Latency
    # ------------------------------------------------------------------
    split_order = [
        ("nebius_test", "Nebius Test\n(n=24,373)"),
        ("harbor_test_4b", "Harbor 4B\n(n=800)"),
        ("harbor_test_9b", "Harbor 9B\n(n=800)"),
    ]
    asym = rep["step_length_asymmetry"]
    pos_means = [float(asym[sp]["full"]["pos_mean"]) for sp, _ in split_order]
    neg_means = [float(asym[sp]["full"]["neg_mean"]) for sp, _ in split_order]
    ratios = [float(asym[sp]["full"]["neg_over_pos_ratio"]) for sp, _ in split_order]

    xc = np.arange(len(split_order))
    wc = 0.34
    bp = ax_asym.bar(xc - wc / 2, pos_means, width=wc, color=TEAL, edgecolor=TEAL_DARK, linewidth=0.8, label="Resolved Episodes", zorder=3)
    bn = ax_asym.bar(xc + wc / 2, neg_means, width=wc, color=RED, edgecolor=RED_DARK, linewidth=0.8, label="Failed Episodes", zorder=3)

    for rect, v in zip(bp, pos_means):
        ax_asym.text(rect.get_x() + rect.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=TEAL_DARK)
    for rect, v, r in zip(bn, neg_means, ratios):
        ax_asym.text(rect.get_x() + rect.get_width() / 2, v + 1.2, f"{v:.1f}\n({r:.2f}x)", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=RED_DARK)

    lat = rep["latency_benchmark"]
    lat_lines = ["Monitor Latency (t=16, 387d JEPA):"]
    if "jepa_387_gpu_batched_ms_per_traj" in lat:
        lat_lines.append(f"GPU batched (512): {lat['jepa_387_gpu_batched_ms_per_traj']:.3f} ms/traj")
    if "jepa_387_gpu_single_ms" in lat:
        lat_lines.append(f"GPU single-traj:   {lat['jepa_387_gpu_single_ms']:.3f} ms")
    if "jepa_387_cpu_single_ms" in lat:
        lat_lines.append(f"CPU single-traj:   {lat['jepa_387_cpu_single_ms']:.3f} ms")
    lat_lines.append("Precomputed Qwen inputs, L4 GPU")

    ax_asym.text(
        0.04, 0.97, "\n".join(lat_lines),
        transform=ax_asym.transAxes, ha="left", va="top",
        fontsize=6.7, color=NAVY_DARK, family="DejaVu Sans Mono",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=NAVY_BG, edgecolor=NAVY, lw=0.85),
        zorder=5,
    )

    ax_asym.set_title("(c) Episode Step-Length Asymmetry\n& GRU + probe timing only", fontsize=9.5)
    ax_asym.set_xticks(xc)
    ax_asym.set_xticklabels([lbl for _, lbl in split_order], fontsize=7.8)
    ax_asym.set_ylabel("Mean Total Steps per Episode")
    ax_asym.set_ylim(0, max(neg_means) * 1.56)
    ax_asym.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    ax_asym.spines["top"].set_visible(False)
    ax_asym.spines["right"].set_visible(False)
    ax_asym.legend(loc="upper left", bbox_to_anchor=(0.03, 0.80), fontsize=7.0, framealpha=0.95)

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    configure_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rep = _load(args.results_dir / "exp15_step2c_early_abort_results.json")
    out_path = args.out_dir / "fig10_exp15c_early_abort_pruning.png"
    plot_fig10_exp15c(rep, out_path)
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
