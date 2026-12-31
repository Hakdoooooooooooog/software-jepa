"""
Reproduce publication-grade Milestone 10 (exp15-Neural) figure:
  - figures/fig9_exp15_neural_taskb_transfer.png

Reads strictly from committed JSON logs:
  - results/exp15_step2a_baselines.json
  - results/exp15_step2b_frozen_probe_taskb_results.json
  - archive/exp15_diagnostics/exp15_step2b_pivot_taskb_results.json
  - archive/exp15_diagnostics/exp15_step2b_results.json

Usage:
    python scripts/plot_exp15_figures.py \
      --results-dir results \
      --out-dir figures \
      --archive-dir archive/exp15_diagnostics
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
SLATE = "#94A3B8"
SLATE_DARK = "#475569"
AMBER = "#D68910"
AMBER_DARK = "#9A7D0A"


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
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


def plot_fig9_exp15(s2a: dict, fp: dict, pv: dict, v1: dict, out_path: Path):
    """3-column figure summarizing Milestone 10 (exp15-Neural) Task B results."""
    fig = plt.figure(figsize=(16.2, 5.8))
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.30, 1.06, 0.96], height_ratios=[0.85, 1.15], hspace=0.50, wspace=0.40)

    axA = fig.add_subplot(gs[:, 0])
    axB = fig.add_subplot(gs[:, 1])
    axC_top = fig.add_subplot(gs[0, 2])
    axC_bot = fig.add_subplot(gs[1, 2])

    # ------------------------------------------------------------------
    # Panel (a): Cross-Agent Harbor Transfer (100pct, 3 seeds)
    # ------------------------------------------------------------------
    cells = [
        ("t8", "harbor_test_4b", "t8\nH4B"),
        ("t8", "harbor_test_9b", "t8\nH9B"),
        ("t12", "harbor_test_4b", "t12\nH4B"),
        ("t12", "harbor_test_9b", "t12\nH9B"),
        ("t16", "harbor_test_4b", "t16\nH4B"),
        ("t16", "harbor_test_9b", "t16\nH9B"),
    ]
    arms = [
        ("arm4_random_gru_plus_num", "Arm 4: Random GRU (387d)", SLATE, SLATE_DARK),
        ("arm3_raw_full", "Arm 3: Raw Qwen (4,611d)", NAVY, NAVY_DARK),
        ("arm5_frozen_z_plus_num", "Arm 5: Frozen JEPA (387d)", AMBER, AMBER_DARK),
        ("arm5_hybrid_fusion", "Arm 5: Hybrid Fusion (4,995d)", TEAL, TEAL_DARK),
    ]
    agg100 = fp["aggregate"]["arms_by_budget"]["100pct"]
    floors_tb = s2a["step2b_target_thresholds"]["prefix_auroc"]

    x = np.arange(len(cells))
    w = 0.195
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * w

    for ai, (akey, alabel, col, edge) in enumerate(arms):
        vals = [agg100[akey]["task_b"][t]["splits"][s]["mean"] for t, s, _ in cells]
        bars = axA.bar(
            x + offsets[ai], vals, width=w,
            color=col, edgecolor=edge, linewidth=0.75, label=alabel, zorder=3,
        )
        if akey == "arm5_hybrid_fusion":
            for rect, v in zip(bars, vals):
                axA.text(
                    rect.get_x() + rect.get_width() / 2.0, v + 0.006,
                    f"{v:.3f}", ha="center", va="bottom",
                    fontsize=6.1, fontweight="bold", color=TEAL_DARK, rotation=90,
                )

    hy_excess = []
    for ci, (t, s, _) in enumerate(cells):
        fl = floors_tb[t][s]["best_baseline"]
        tg = floors_tb[t][s]["arm5_must_clear"]
        hv = agg100["arm5_hybrid_fusion"]["task_b"][t]["splits"][s]["mean"]
        hy_excess.append((hv - fl) * 100.0)
        axA.plot([ci - 0.43, ci + 0.43], [fl, fl], color="#333333", linestyle="--", linewidth=1.1, zorder=4)
        axA.plot([ci - 0.43, ci + 0.43], [tg, tg], color=RED, linestyle=":", linewidth=1.25, zorder=4)

    # Legend proxies for thresholds
    axA.plot([], [], color="#333333", linestyle="--", linewidth=1.1, label="Step 2A Floor")
    axA.plot([], [], color=RED, linestyle=":", linewidth=1.25, label="Target (Floor + 0.05)")
    axA.axhline(0.50, color="#BBBBBB", linestyle="-", linewidth=0.7, zorder=1)

    hy_pass = sum(
        1 for t, s, _ in cells
        if fp["falsification"]["verdicts_by_arm"]["arm5_hybrid_fusion"]["task_b"][t][s]["pass"]
    )
    callout_a = (
        f"Hybrid sweeps {hy_pass}/6 cross-agent Harbor cells\n"
        f"(+{min(hy_excess):.2f} to +{max(hy_excess):.2f} pp over Step 2A floor; 3 seeds)"
    )
    axA.text(
        0.50, 0.985, callout_a, transform=axA.transAxes,
        ha="center", va="top", fontsize=7.0, fontweight="bold", color=TEAL_DARK,
        bbox=dict(boxstyle="round,pad=0.26", facecolor=TEAL_BG, edgecolor=TEAL, lw=0.8),
        zorder=5,
    )

    axA.set_title("(a) Cross-Agent Harbor Transfer (100% Budget)")
    axA.set_xticks(x)
    axA.set_xticklabels([lbl for _, _, lbl in cells], fontsize=8.0)
    axA.set_ylabel("3-Seed Mean AUROC")
    axA.set_ylim(0.45, 0.875)
    axA.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.legend(loc="upper center", bbox_to_anchor=(0.50, 0.875), ncol=2, fontsize=6.4, framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel (b): Causal Pretraining, Fusion & Low-Label Compression Deltas
    # ------------------------------------------------------------------
    budgets = ["10pct", "25pct", "100pct"]
    bud_labels = ["10% Labels\n(2,298 t16)", "25% Labels\n(6,035 t16)", "100% Labels\n(24,317 t16)"]
    delta_specs = [
        ("jepa_vs_random_gru", "Frozen JEPA - Random GRU", TEAL, TEAL_DARK),
        ("hybrid_vs_arm3", "Hybrid Fusion - Arm 3 Raw", NAVY, NAVY_DARK),
        ("jepa_plus_num_vs_arm3", "Frozen JEPA (387d) - Arm 3 (4,611d)", AMBER, AMBER_DARK),
    ]
    all_splits = ["nebius_test", "harbor_test_4b", "harbor_test_9b"]
    all_t = ["t8", "t12", "t16"]

    xb = np.arange(len(budgets))
    wb = 0.255
    boff = np.array([-1.0, 0.0, 1.0]) * wb

    for di, (dkey, dlabel, col, edge) in enumerate(delta_specs):
        means = []
        lo_err = []
        hi_err = []
        wins_txt = []
        for bud in budgets:
            vals_pp = [
                fp["falsification"]["deltas"][bud][dkey][t][s]["delta"] * 100.0
                for t in all_t for s in all_splits
            ]
            m = float(np.mean(vals_pp))
            mn = float(np.min(vals_pp))
            mx = float(np.max(vals_pp))
            wcnt = sum(1 for v in vals_pp if v > 0.0)
            means.append(m)
            lo_err.append(m - mn)
            hi_err.append(mx - m)
            wins_txt.append(f"{wcnt}/9")
        bars = axB.bar(
            xb + boff[di], means, width=wb,
            color=col, edgecolor=edge, linewidth=0.75, label=dlabel, zorder=3,
        )
        axB.errorbar(
            xb + boff[di], means, yerr=[lo_err, hi_err],
            fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.8, capthick=0.9, zorder=4,
        )
        for bi, (rect, m, hi, wt) in enumerate(zip(bars, means, hi_err, wins_txt)):
            top_y = m + hi
            label_y = max(top_y, 0.2) + 0.45
            axB.text(
                rect.get_x() + rect.get_width() / 2.0, label_y,
                wt, ha="center", va="bottom",
                fontsize=6.5, fontweight="bold", color=edge,
            )

    axB.axhline(0.0, color="#333333", linestyle="-", linewidth=0.85, zorder=2)

    jr_pos = sum(
        1 for b in budgets for t in all_t for s in all_splits
        if fp["falsification"]["deltas"][b]["jepa_vs_random_gru"][t][s]["delta"] > 0
    )
    hy_pos = sum(
        1 for b in budgets for t in all_t for s in all_splits
        if fp["falsification"]["deltas"][b]["hybrid_vs_arm3"][t][s]["delta"] > 0
    )
    fz10_max = max(
        fp["falsification"]["deltas"]["10pct"]["jepa_plus_num_vs_arm3"][t][s]["delta"] * 100.0
        for t in all_t for s in all_splits
    )
    axB.text(
        0.50, 0.985,
        f"Mean & min-max across 9 (t x split) cells\n"
        f"JEPA>Rnd: {jr_pos}/27 | Hyb>A3: {hy_pos}/27 | 10% max +{fz10_max:.1f} pp",
        transform=axB.transAxes, ha="center", va="top", fontsize=6.0, fontweight="bold", color=NAVY_DARK,
        bbox=dict(boxstyle="round,pad=0.24", facecolor=NAVY_BG, edgecolor=NAVY, lw=0.8),
        zorder=5,
    )

    axB.set_title("(b) Causal, Fusion & 12x Compression Deltas")
    axB.set_xticks(xb)
    axB.set_xticklabels(bud_labels, fontsize=7.9)
    axB.set_ylabel("AUROC Delta (percentage points)")
    axB.set_ylim(-13.2, 18.8)
    axB.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    axB.legend(loc="upper center", bbox_to_anchor=(0.50, -0.14), ncol=2, fontsize=6.3, framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel (c-top): IDM Retrieval Progression
    # ------------------------------------------------------------------
    v1_idm = v1["aggregate"]["arm5"]["repr"]["idm"]["idm_retrieval"]["mean"]
    rg_idm = fp["aggregate"]["random_gru_repr"]["idm_retrieval"]["mean"]
    pr_idm = fp["aggregate"]["pretrain_repr"]["idm_retrieval"]["mean"]
    pr_ratio = fp["aggregate"]["pretrain_repr"]["ratio_vs_random"]["mean"]
    er_z = fp["aggregate"]["pretrain_repr"]["er_Z"]["mean"]
    er_h = fp["aggregate"]["pretrain_repr"]["er_H"]["mean"]

    idm_labels = ["v1 MSE\n(Collapsed)", "Random\nGRU", "JEPA InfoNCE\n(1.41M)"]
    idm_vals = [v1_idm, rg_idm, pr_idm]
    idm_cols = [RED, SLATE, TEAL]
    idm_edges = [RED_DARK, SLATE_DARK, TEAL_DARK]
    yc1 = np.arange(len(idm_labels))
    b_idm = axC_top.barh(yc1, idm_vals, height=0.58, color=idm_cols, edgecolor=idm_edges, linewidth=0.75, zorder=3)
    for rect, v, edge, idx in zip(b_idm, idm_vals, idm_edges, range(3)):
        txt = f"{v:.3f} ({pr_ratio:.1f}x rnd)" if idx == 2 else f"{v:.4f}"
        axC_top.text(v + 0.015, rect.get_y() + rect.get_height() / 2.0, txt,
                     va="center", ha="left", fontsize=6.7, fontweight="bold", color=edge)
    axC_top.set_title(f"(c) IDM Retrieval (er_Z={er_z:.1f}, er_H={er_h:.1f})")
    axC_top.set_yticks(yc1)
    axC_top.set_yticklabels(idm_labels, fontsize=7.6)
    axC_top.set_xlim(0.0, 1.16)
    axC_top.set_xlabel("Top-1 IDM Action Retrieval")
    axC_top.grid(True, axis="x", linestyle="--", alpha=0.35, color="#AAAAAA")
    axC_top.spines["top"].set_visible(False)
    axC_top.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel (c-bot): Harbor 6-Cell Mean AUROC (100pct Diagnostic Ladder)
    # ------------------------------------------------------------------
    harb_cells = [(t, s) for t in all_t for s in ("harbor_test_4b", "harbor_test_9b")]
    h_v1_a4 = float(np.mean([v1["aggregate"]["arm4"]["task_b"][t]["splits"][s]["mean"] for t, s in harb_cells]))
    h_rg = float(np.mean([agg100["arm4_random_gru_plus_num"]["task_b"][t]["splits"][s]["mean"] for t, s in harb_cells]))
    h_ft = float(np.mean([pv["aggregate"]["arm5"]["task_b"][t]["splits"][s]["mean"] for t, s in harb_cells]))
    h_fz = float(np.mean([agg100["arm5_frozen_z_plus_num"]["task_b"][t]["splits"][s]["mean"] for t, s in harb_cells]))
    h_a3 = float(np.mean([agg100["arm3_raw_full"]["task_b"][t]["splits"][s]["mean"] for t, s in harb_cells]))
    h_hy = float(np.mean([agg100["arm5_hybrid_fusion"]["task_b"][t]["splits"][s]["mean"] for t, s in harb_cells]))

    h_labels = ["v1 Arm 4", "Random GRU", "Pivot FT", "Frozen JEPA", "Arm 3 Raw", "Hybrid"]
    h_vals = [h_v1_a4, h_rg, h_ft, h_fz, h_a3, h_hy]
    h_cols = [RED, SLATE, "#7F8C8D", AMBER, NAVY, TEAL]
    h_edges = [RED_DARK, SLATE_DARK, "#4D5656", AMBER_DARK, NAVY_DARK, TEAL_DARK]
    yc2 = np.arange(len(h_labels))
    b_h = axC_bot.barh(yc2, h_vals, height=0.60, color=h_cols, edgecolor=h_edges, linewidth=0.75, zorder=3)
    for rect, v, edge in zip(b_h, h_vals, h_edges):
        axC_bot.text(v + 0.004, rect.get_y() + rect.get_height() / 2.0, f"{v:.4f}",
                     va="center", ha="left", fontsize=6.7, fontweight="bold", color=edge)
    axC_bot.axvline(0.50, color="#666666", linestyle=":", linewidth=0.9, zorder=2)
    axC_bot.set_title("(d) Harbor 6-Cell Mean AUROC (100%)")
    axC_bot.set_yticks(yc2)
    axC_bot.set_yticklabels(h_labels, fontsize=7.6)
    axC_bot.set_xlim(0.45, 0.725)
    axC_bot.set_xlabel("Mean Cross-Agent AUROC")
    axC_bot.grid(True, axis="x", linestyle="--", alpha=0.35, color="#AAAAAA")
    axC_bot.spines["top"].set_visible(False)
    axC_bot.spines["right"].set_visible(False)

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    parser.add_argument("--archive-dir", type=Path, default=Path("archive/exp15_diagnostics"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    s2a = _load(args.results_dir / "exp15_step2a_baselines.json")
    fp = _load(args.results_dir / "exp15_step2b_frozen_probe_taskb_results.json")
    pv = _load(args.archive_dir / "exp15_step2b_pivot_taskb_results.json")
    v1 = _load(args.archive_dir / "exp15_step2b_results.json")

    out_path = args.out_dir / "fig9_exp15_neural_taskb_transfer.png"
    plot_fig9_exp15(s2a, fp, pv, v1, out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
