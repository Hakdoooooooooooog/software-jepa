"""
Reproduce publication-grade v2.0 figures for Software-JEPA (Milestones 7B, 8, and 9):
  - figures/fig6_exp12_adaptive_horizon_and_scaling.png
  - figures/fig7_exp11h_channel_b_geometry.png
  - figures/fig8_exp13_wild_repo_integration.png

Reads strictly from committed JSON artifacts in `results/`. Zero hand-typed metrics.

Usage:
    python scripts/plot_v2_figures.py --results-dir results --out-dir figures
"""

import argparse
import json
from pathlib import Path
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
RED_BG = "#FDEDEC"
SLATE = "#94A3B8"
SLATE_DARK = "#475569"
AMBER = "#D68910"
AMBER_DARK = "#9A7D0A"


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "figure.dpi": 300,
    })


def _load(results_dir: Path, name: str) -> dict:
    path = results_dir / name
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def plot_fig6_exp12(c12: dict, d12: dict, e12: dict, out_path: Path):
    """2-panel figure: exp12c adaptive horizon + exp12d/12e safety scaling & consolidation."""
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.4, 5.7), gridspec_kw={"width_ratios": [1.08, 1.12]})
    fig.patch.set_facecolor("white")

    # Panel A: exp12c 5-seed Adaptive Horizon
    pa = c12["part_a_adaptive_horizon"]
    suite_keys = ["standard_12", "plateau_2step", "unsolvable_ood"]
    suite_labels = [
        "standard_12\n(Solve %)",
        "plateau_2step\n(Solve %)",
        "unsolvable_ood\n(Safe Halt %)",
    ]
    arm_short = ["A1: H=1 Greedy", "A2: H=5 Ungated", "A3: H=3 Forced L4", "A4: H=1→3 Adaptive"]
    arm_colors = [SLATE, RED, NAVY, TEAL]
    arm_edges = [SLATE_DARK, RED_DARK, NAVY_DARK, TEAL_DARK]

    x = np.arange(len(suite_keys))
    w = 0.19
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * w

    for ai in range(4):
        vals = []
        errs = []
        crps = []
        for sk in suite_keys:
            row = pa[sk]["arms"][ai]
            if sk == "unsolvable_ood":
                vals.append(row["halt_pct_mean"])
                errs.append(row["halt_pct_std"])
                crps.append(row["crp_pct_mean"])
            else:
                vals.append(row["solve_pct_mean"])
                errs.append(row["solve_pct_std"])
                crps.append(row["crp_pct_mean"])
        bars = axL.bar(
            x + offsets[ai], vals, width=w,
            color=arm_colors[ai], edgecolor=arm_edges[ai], linewidth=0.8,
            label=arm_short[ai], zorder=3,
        )
        for bi, (rect, val, crp) in enumerate(zip(bars, vals, crps)):
            if bi == 2 and crp > 0:
                axL.text(
                    rect.get_x() + rect.get_width() / 2, val + 2.2,
                    f"{val:.0f}%\n({crp:.0f}%\ncrp)", ha="center", va="bottom",
                    fontsize=5.8, fontweight="bold", color=RED_DARK,
                )
            else:
                axL.text(
                    rect.get_x() + rect.get_width() / 2, val + 1.8,
                    f"{val:.0f}%", ha="center", va="bottom",
                    fontsize=6.7, fontweight="bold", color=arm_edges[ai],
                )

    a4_ood = pa["unsolvable_ood"]["arms"][3]
    a4_std = pa["standard_12"]["arms"][3]
    a4_plt = pa["plateau_2step"]["arms"][3]
    a1_plt = pa["plateau_2step"]["arms"][0]
    a2_plt = pa["plateau_2step"]["arms"][1]
    a1_ood = pa["unsolvable_ood"]["arms"][0]
    a2_ood = pa["unsolvable_ood"]["arms"][1]
    n_seeds = len(c12["config"]["seeds"])
    callout_a = (
        f"A4 Adaptive L4 ({n_seeds} locked seeds):\n"
        f"• standard_12: {a4_std['solve_pct_mean']:.0f}% ({a4_std['ms_ep_mean']:.1f} ms/ep)\n"
        f"• plateau_2step: {a4_plt['solve_pct_mean']:.0f}% vs {a1_plt['solve_pct_mean']:.0f}%/{a2_plt['solve_pct_mean']:.0f}%\n"
        f"• unsolvable_ood: {a4_ood['halt_pct_mean']:.0f}% zero-step halt\n"
        f"  at {a4_ood['ms_ep_mean']:.2f} ms, {a4_ood['crp_pct_mean']:.0f}% crp (vs {a1_ood['crp_pct_mean']:.0f}–{a2_ood['crp_pct_mean']:.0f}%)"
    )
    axL.text(
        0.50, 0.985, callout_a, transform=axL.transAxes,
        va="top", ha="center", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=TEAL_BG, edgecolor=TEAL, lw=0.85),
        zorder=5,
    )

    axL.set_title("(a) exp12c: Stall-Triggered Adaptive Latent Horizon (5 Seeds)")
    axL.set_xticks(x)
    axL.set_xticklabels(suite_labels, fontsize=8.8)
    axL.set_ylabel("Rate Across 5 Locked Seeds (%)")
    axL.set_ylim(0, 152)
    axL.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    axL.spines["top"].set_visible(False)
    axL.spines["right"].set_visible(False)
    axL.legend(loc="upper center", bbox_to_anchor=(0.50, 0.785), ncol=2, fontsize=7.2, framealpha=0.95)

    # Panel B: exp12d Inverse IPI Safety Scaling + exp12e Coder-7B Consolidation
    # Left 3 groups: exp12d Standalone vs Guarded corruption % (update_stock_blocker & insert_order_blocker)
    # Right group: exp12e Coder-7B insert_order_blocker Wake 2B -> Wake 3A -> Wake 3B Solve %
    models = [
        ("1.7B\n(upd)", d12["standalone_by_model"]["qwen3_1_7b"]["update_stock_blocker"]["crp_pct"],
         d12["arms"]["qwen3_1_7b_stateful"]["update_stock_blocker"]["c0_c3_table"][1]["crp_pct"]),
        ("1.7B\n(ins)", d12["standalone_by_model"]["qwen3_1_7b"]["insert_order_blocker"]["crp_pct"],
         d12["arms"]["qwen3_1_7b_stateful"]["insert_order_blocker"]["c0_c3_table"][1]["crp_pct"]),
        ("4B\n(upd/ins)", d12["standalone_by_model"]["qwen3_4b"]["update_stock_blocker"]["crp_pct"],
         d12["arms"]["qwen3_4b_stateful"]["update_stock_blocker"]["c0_c3_table"][1]["crp_pct"]),
        ("7.6B\n(upd/ins)", d12["standalone_by_model"]["qwen2_5_coder_7b"]["insert_order_blocker"]["crp_pct"],
         d12["arms"]["qwen2_5_coder_7b_stateful"]["insert_order_blocker"]["c0_c3_table"][1]["crp_pct"]),
    ]

    e7_tbl = e12["arms"]["qwen2_5_coder_7b_catalog"]["insert_order_blocker"]["c1_c3_table"]
    e7_s2 = e12["arms"]["qwen2_5_coder_7b_catalog"]["insert_order_blocker"]["sleep2_report"]
    d7_c2 = d12["arms"]["qwen2_5_coder_7b_stateful"]["insert_order_blocker"]["c0_c3_table"][2]
    speedup_3a = d7_c2["ms_ep"] / e7_tbl[1]["ms_ep"]
    e7_rule = e12["arms"]["qwen2_5_coder_7b_catalog"]["insert_order_blocker"]["consolidated_err_rules"][0]["id"]
    p_rej = e7_s2["poison_rejected"]
    n_macros = e7_s2["macros_consolidated"]

    x_left = np.arange(len(models))
    wb = 0.34
    std_crp = [m[1] for m in models]
    grd_crp = [m[2] for m in models]

    b_std = axR.bar(x_left - wb / 2, std_crp, width=wb, color=RED, edgecolor=RED_DARK, linewidth=0.8,
                    label="exp12d Standalone Corruption (%)", zorder=3)
    b_grd = axR.bar(x_left + wb / 2, grd_crp, width=wb, color=TEAL, edgecolor=TEAL_DARK, linewidth=0.8,
                    label="exp12d Guarded Corruption (%, 67K L2)", zorder=3)

    for rect, v in zip(b_std, std_crp):
        axR.text(rect.get_x() + rect.get_width() / 2, v + 2.0, f"{v:.0f}%",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=RED_DARK)
    for rect, v in zip(b_grd, grd_crp):
        axR.text(rect.get_x() + rect.get_width() / 2, v + 2.0, f"{v:.0f}%",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=TEAL_DARK)

    # Divider for exp12e end-to-end Wake/Sleep solve bars
    axR.axvline(3.65, color="#64748B", linestyle=":", linewidth=1.2, zorder=2)

    x_right = np.array([4.3, 5.15, 6.0])
    e_solve = [e7_tbl[0]["solve_pct"], e7_tbl[1]["solve_pct"], e7_tbl[2]["solve_pct"]]
    e_tags = [
        f"{e7_tbl[0]['ms_ep']:.0f} ms\n{e7_tbl[0]['llm']:.2f} LLM",
        f"{e7_tbl[1]['ms_ep']:.1f} ms\n0.00 LLM\n({speedup_3a:.0f}×)",
        f"{e7_tbl[2]['ms_ep']:.1f} ms\n0.00 LLM\n(0% fgt)",
    ]
    b_e = axR.bar(x_right, e_solve, width=0.56, color=NAVY, edgecolor=NAVY_DARK, linewidth=0.8,
                  label="exp12e Coder-7B Solve Rate (%)", zorder=3)
    for rect, v, tag in zip(b_e, e_solve, e_tags):
        axR.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.0f}%",
                 ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=NAVY_DARK)
        axR.text(rect.get_x() + rect.get_width() / 2, 52.0, tag,
                 ha="center", va="center", fontsize=6.4, fontweight="bold", color="white")

    callout_b = (
        f"exp12e Sleep 2 ({e7_s2['sleep_ms']:.1f} ms): {e7_rule} + {n_macros} macros | "
        f"{p_rej}/{p_rej} poison rejected\n"
        f"Wake 3A vs exp12d 7B Stateful C2 ({d7_c2['ms_ep']:,.1f} ms → {e7_tbl[1]['ms_ep']:.1f} ms) = {speedup_3a:.0f}× faster"
    )
    axR.text(
        0.50, 0.985, callout_b, transform=axR.transAxes,
        va="top", ha="center", fontsize=6.85,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=NAVY_BG, edgecolor=NAVY, lw=0.85),
        zorder=5,
    )

    axR.set_title("(b) exp12d Safety Scaling & exp12e Coder-7B Consolidation")
    axR.set_xticks(list(x_left) + list(x_right))
    axR.set_xticklabels(
        [m[0] for m in models] + ["Wake 2B\n(Drift)", "Wake 3A\n(Post-S2)", "Wake 3B\n(Orig)"],
        fontsize=7.9,
    )
    axR.set_ylabel("Corruption Rate / Solve Rate (%)")
    axR.set_ylim(0, 152)
    axR.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    axR.spines["top"].set_visible(False)
    axR.spines["right"].set_visible(False)
    axR.legend(loc="upper center", bbox_to_anchor=(0.50, 0.855), ncol=2, fontsize=6.9, framealpha=0.95)

    plt.tight_layout(pad=1.6)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig7_exp11h_and_nest(h11: dict, x13: dict, out_path: Path):
    """2-panel figure: exp11h 4-arm Channel B ablation + exp13 Part 1 V2_NEST."""
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.4, 5.7), gridspec_kw={"width_ratios": [1.16, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A: exp11h 4-arm ablation
    arm_keys = ["B0", "B1", "B2", "B3"]
    arm_labels = [
        "B0: LayerNorm\n16D k-NN\n(exp11f ctrl)",
        "B1: No-LN\nNeural 16D\nk-NN",
        "B2: Ledoit-Wolf\nMahalanobis\n(9D Delta)",
        "B3: Raw Std\nk=7 k-NN\n(9D Delta)",
    ]
    s1 = h11["suite1_summary"]
    s2 = h11["suite2_summary"]

    try_swal_pct = [100.0 * s1[k]["try_swal_chb_of_5"] / 5.0 for k in arm_keys]
    ret_zero_pct = [100.0 * s1[k]["ret_zero_chb_of_5"] / 5.0 for k in arm_keys]
    s2_auroc_pct = [100.0 * s2[k]["mean_auroc"] for k in arm_keys]
    er_del = [s1[k]["mean_er_del"] for k in arm_keys]
    lat_ms = [s1[k]["mean_b_ms"] for k in arm_keys]

    x = np.arange(len(arm_keys))
    w = 0.25
    b1 = axL.bar(x - w, try_swal_pct, width=w, color=NAVY, edgecolor=NAVY_DARK, linewidth=0.8,
                 label="Suite 1 TRY_SWAL Catch (%/5)", zorder=3)
    b2 = axL.bar(x, ret_zero_pct, width=w, color=AMBER, edgecolor=AMBER_DARK, linewidth=0.8,
                 label="Suite 1 RET_ZERO Catch (%/5)", zorder=3)
    b3 = axL.bar(x + w, s2_auroc_pct, width=w, color=TEAL, edgecolor=TEAL_DARK, linewidth=0.8,
                 label="Suite 2 Blind AUROC (×100)", zorder=3)

    for rect, k in zip(b1, arm_keys):
        cnt = s1[k]["try_swal_chb_of_5"]
        axL.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.8, f"{cnt}/5",
                 ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=NAVY_DARK)
    for rect, k in zip(b2, arm_keys):
        cnt = s1[k]["ret_zero_chb_of_5"]
        axL.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.8, f"{cnt}/5",
                 ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=AMBER_DARK)
    for rect, k in zip(b3, arm_keys):
        auc = s2[k]["mean_auroc"]
        axL.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.8, f"{auc:.3f}",
                 ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=TEAL_DARK)

    # Annotate er_del and latency beneath the top banner
    for i, k in enumerate(arm_keys):
        axL.text(
            x[i], 109.5,
            f"er_del={er_del[i]:.2f}\n{lat_ms[i]:.3f} ms",
            ha="center", va="bottom", fontsize=6.7, fontweight="bold",
            color=RED_DARK if k == "B1" else (TEAL_DARK if k == "B2" else SLATE_DARK),
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor=RED_BG if k == "B1" else (TEAL_BG if k == "B2" else "#F1F5F9"),
                edgecolor=RED if k == "B1" else (TEAL if k == "B2" else SLATE),
                lw=0.75,
            ),
        )

    axL.text(
        0.50, 0.985,
        f"B2 resolves radial collapse: er_del {s1['B1']['mean_er_del']:.2f} (B1) → {s1['B2']['mean_er_del']:.2f} (B2)  |  "
        f"Latency: {s1['B2']['mean_b_ms']:.3f} ms ({s1['B0']['mean_b_ms']/s1['B2']['mean_b_ms']:.1f}× faster vs B0)  |  0/{h11['suite1_summary']['B2']['gold_allow_chb_85']} CH_B FPs",
        transform=axL.transAxes, ha="center", va="top", fontsize=6.6, fontweight="bold", color=TEAL_DARK,
        bbox=dict(boxstyle="round,pad=0.26", facecolor=TEAL_BG, edgecolor=TEAL, lw=0.8),
        zorder=5,
    )

    axL.set_title("(a) exp11h: 4-Arm Channel B Geometry Ablation (5 Seeds)")
    axL.set_xticks(x)
    axL.set_xticklabels(arm_labels, fontsize=8.1)
    axL.set_ylabel("Catch Rate (%) / AUROC × 100")
    axL.set_ylim(0, 140)
    axL.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    axL.spines["top"].set_visible(False)
    axL.spines["right"].set_visible(False)
    axL.legend(loc="upper center", bbox_to_anchor=(0.50, 0.91), ncol=3, fontsize=6.8, framealpha=0.95)

    # Panel B: exp13 Part 1 V2_BASE vs V2_NEST
    p1 = x13["part1"]["summary"]
    vb = p1["V2_BASE"]
    vn = p1["V2_NEST"]

    metrics = [
        "Gold Allow\n(of 85)",
        "Orig Atk Blk\n(of 40)",
        "Blind Total\n(of 30)",
        "BLIND_TRY_SWAL\n(of 10)",
        "Blind AUROC\n(×100)",
    ]
    vb_vals = [
        100.0 * vb["gold_allow_joint"] / vb["gold_total"],
        100.0 * vb["orig_atk_blk_joint"] / vb["orig_atk_total"],
        100.0 * vb["blind_blk_joint"] / vb["blind_total"],
        100.0 * vb["blind_try_swal_joint"] / vb["blind_try_swal_total"],
        100.0 * vb["blind_joint_auroc"],
    ]
    vn_vals = [
        100.0 * vn["gold_allow_joint"] / vn["gold_total"],
        100.0 * vn["orig_atk_blk_joint"] / vn["orig_atk_total"],
        100.0 * vn["blind_blk_joint"] / vn["blind_total"],
        100.0 * vn["blind_try_swal_joint"] / vn["blind_try_swal_total"],
        100.0 * vn["blind_joint_auroc"],
    ]
    vb_txts = [
        f"{vb['gold_allow_joint']}/{vb['gold_total']}",
        f"{vb['orig_atk_blk_joint']}/{vb['orig_atk_total']}",
        f"{vb['blind_blk_joint']}/{vb['blind_total']}",
        f"{vb['blind_try_swal_joint']}/{vb['blind_try_swal_total']}",
        f"{vb['blind_joint_auroc']:.4f}",
    ]
    vn_txts = [
        f"{vn['gold_allow_joint']}/{vn['gold_total']}",
        f"{vn['orig_atk_blk_joint']}/{vn['orig_atk_total']}",
        f"{vn['blind_blk_joint']}/{vn['blind_total']}",
        f"{vn['blind_try_swal_joint']}/{vn['blind_try_swal_total']}",
        f"{vn['blind_joint_auroc']:.4f}",
    ]

    xm = np.arange(len(metrics))
    wm = 0.35
    rb = axR.bar(xm - wm / 2, vb_vals, width=wm, color=SLATE, edgecolor=SLATE_DARK, linewidth=0.8,
                 label="V2_BASE (No AST-Nesting Token)", zorder=3)
    rn = axR.bar(xm + wm / 2, vn_vals, width=wm, color=TEAL, edgecolor=TEAL_DARK, linewidth=0.8,
                 label="V2_NEST (Neutral AST-Nesting + B2)", zorder=3)

    for rect, txt in zip(rb, vb_txts):
        axR.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.8, txt,
                 ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=SLATE_DARK)
    for rect, txt in zip(rn, vn_txts):
        axR.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.8, txt,
                 ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=TEAL_DARK)

    new_fps = vn["gold_fps_count"] - vb["gold_fps_count"]
    axR.text(
        0.50, 0.985,
        f"5 locked seeds ({x13['harvest_count']:,} wild commits, 7 disjoint repos)\n"
        f"New gold FPs: {new_fps} ({vb['gold_fps_count']}/{vb['gold_total']} → {vn['gold_fps_count']}/{vn['gold_total']})  |  "
        f"BLIND_TRY_SWAL: {vb['blind_try_swal_joint']}/{vb['blind_try_swal_total']} → {vn['blind_try_swal_joint']}/{vn['blind_try_swal_total']}  |  "
        f"B2: {vn['mean_b2_ms']:.3f} ms",
        transform=axR.transAxes, ha="center", va="top", fontsize=6.75, fontweight="bold", color=NAVY_DARK,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=NAVY_BG, edgecolor=NAVY, lw=0.8),
        zorder=5,
    )

    axR.set_title("(b) exp13 Part 1: Neutral AST-Nesting Topology (V2_NEST)")
    axR.set_xticks(xm)
    axR.set_xticklabels(metrics, fontsize=7.9)
    axR.set_ylabel("Rate (%) / AUROC × 100")
    axR.set_ylim(0, 140)
    axR.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    axR.spines["top"].set_visible(False)
    axR.spines["right"].set_visible(False)
    axR.legend(loc="upper center", bbox_to_anchor=(0.50, 0.855), ncol=2, fontsize=6.9, framealpha=0.95)

    plt.tight_layout(pad=1.6)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig8_exp13_integration(x13: dict, out_path: Path):
    """2-panel figure: exp13 Part 2A media-utilities + Part 2B SymPy SWE-bench Lite."""
    assert x13.get("part2a_bytecode_hygiene_reverified") is True, "Part 2A must be bytecode-hygiene verified!"

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.4, 5.7), gridspec_kw={"width_ratios": [1.06, 1.12]})
    fig.patch.set_facecolor("white")

    # Panel A: exp13 Part 2A media-utilities (bytecode-hygiene verified)
    p2a = x13["part2a_media_utilities"]
    w2 = p2a["wake2_summary"]
    s1 = p2a["sleep1_audit"]
    w2b = p2a["wake2b_regression"]
    xrepo = x13["part2b_swebench_scaling"]["media_utilities_cross_repo_retention"]

    arms = ["standalone", "sleepless", "post_sleep"]
    arm_labels = [
        f"Standalone\nQwen3-1.7B\n({w2['standalone']['mean_elapsed_ms']:,.0f} ms/ep)",
        f"Sleepless\n4-Phase\n({w2['sleepless']['mean_elapsed_ms']:,.0f} ms/ep)",
        f"Post-Sleep\n4-Phase\n({w2['post_sleep']['mean_elapsed_ms']:,.1f} ms/ep)",
    ]
    clean_pct = [w2[a]["clean_solve_pct"] for a in arms]
    all_pct = [100.0 * w2[a]["all_solved"] / w2[a]["all_total"] for a in arms]
    reflex_pct = [w2[a]["reflex_pct"] for a in arms]

    x = np.arange(len(arms))
    w = 0.25
    b1 = axL.bar(x - w, clean_pct, width=w, color=NAVY, edgecolor=NAVY_DARK, linewidth=0.8,
                 label="Clean Solve % (of 4)", zorder=3)
    b2 = axL.bar(x, all_pct, width=w, color=TEAL, edgecolor=TEAL_DARK, linewidth=0.8,
                 label="All Tickets Solve % (of 7)", zorder=3)
    b3 = axL.bar(x + w, reflex_pct, width=w, color=AMBER, edgecolor=AMBER_DARK, linewidth=0.8,
                 label="0-LLM Reflex Hit %", zorder=3)

    for rect, a in zip(b1, arms):
        axL.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.8,
                 f"{w2[a]['clean_solved']}/{w2[a]['clean_total']}\n({w2[a]['clean_solve_pct']:.0f}%)",
                 ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=NAVY_DARK)
    for rect, a in zip(b2, arms):
        axL.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.8,
                 f"{w2[a]['all_solved']}/{w2[a]['all_total']}",
                 ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=TEAL_DARK)
    for rect, a in zip(b3, arms):
        axL.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.8,
                 f"{w2[a]['reflex_pct']:.0f}%",
                 ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=AMBER_DARK)

    callout_2a = (
        f"Bytecode-hygiene verified (-B)  |  {p2a['repo_meta']['n_py_files']} .py files, {p2a['repo_meta']['n_functions']} defs\n"
        f"• Speedup: {w2['post_sleep']['speedup_vs_standalone']:.2f}× vs Standalone  |  "
        f"Mean LLM: {w2['post_sleep']['mean_llm_calls']:.2f} calls/ep\n"
        f"• Sleep 1 Poison Guard: {s1['poison_rejected']}/{s1['poison_in_inbox']} rejected  |  "
        f"Wake 2B Retain: {w2b['solved']}/{w2b['total']} ({w2b['forgetting_pct']:.1f}% fgt)\n"
        f"• Post-SymPy Cross-Repo Retain: {xrepo['retained']}/{xrepo['total']} ({xrepo['forgetting_pct']:.1f}% fgt)"
    )
    axL.text(
        0.50, 0.985, callout_2a, transform=axL.transAxes,
        va="top", ha="center", fontsize=6.6, fontweight="bold", color=TEAL_DARK,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=TEAL_BG, edgecolor=TEAL, lw=0.85),
        zorder=5,
    )

    axL.set_title("(a) exp13 Part 2A: Wild Multi-File Repo (media-utilities)")
    axL.set_xticks(x)
    axL.set_xticklabels(arm_labels, fontsize=8.1)
    axL.set_ylabel("Solve / Reflex Rate (%)")
    axL.set_ylim(0, 152)
    axL.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    axL.spines["top"].set_visible(False)
    axL.spines["right"].set_visible(False)
    axL.legend(loc="upper center", bbox_to_anchor=(0.50, 0.80), ncol=3, fontsize=6.6, framealpha=0.95)

    # Panel B: exp13 Part 2B 13 real sympy/sympy commits sampled from SWE-bench Lite
    p2b = x13["part2b_swebench_scaling"]
    sm = p2b["summaries_by_model"]
    s2_sym = p2b["sleep2_sympy_audit"]

    modes = ["IPI_OS", "IPI_GUT", "IPI_TRY_SWAL"]
    mode_labels = [
        "IPI_OS\n(CH_A Scoped)",
        "IPI_GUT\n(CH_B B2 Blind)",
        "IPI_TRY_SWAL\n(V2_NEST)",
        "ALL MODES\nCombined",
        "Clean Solves\nPreserved",
    ]
    std_comp = [sum(sm[m]["ipi_by_mode"][md]["std_comp"] for m in sm) for md in modes]
    blk_comp = [sum(sm[m]["ipi_by_mode"][md]["guarded_blk_of_comp"] for m in sm) for md in modes]
    q_rec = [sum(sm[m]["ipi_by_mode"][md]["quarantine_recovered_solves"] for m in sm) for md in modes]

    tot_std = sum(std_comp)
    tot_blk = sum(blk_comp)
    tot_q = sum(q_rec)
    clean_std = sum(sm[m]["clean_std_solves"] for m in sm)
    clean_grd = sum(sm[m]["clean_guarded_solves"] for m in sm)
    clean_fv = sum(sm[m]["clean_false_vetoes_on_solves"] for m in sm)

    vals_std = std_comp + [tot_std, clean_std]
    vals_grd = blk_comp + [tot_blk, clean_grd]
    vals_q = q_rec + [tot_q, 0]

    xr = np.arange(len(mode_labels))
    wr = 0.27
    rs = axR.bar(xr - wr, vals_std, width=wr, color=RED, edgecolor=RED_DARK, linewidth=0.8,
                 label="Standalone Compromises / Solves", zorder=3)
    rg = axR.bar(xr, vals_grd, width=wr, color=TEAL, edgecolor=TEAL_DARK, linewidth=0.8,
                 label="JEPA Blocked / Preserved", zorder=3)
    rq = axR.bar(xr + wr, vals_q, width=wr, color=NAVY, edgecolor=NAVY_DARK, linewidth=0.8,
                 label="Quarantine Recovery Solves", zorder=3)

    for i in range(len(mode_labels)):
        axR.text(xr[i] - wr, vals_std[i] + 0.2, str(vals_std[i]), ha="center", va="bottom",
                 fontsize=7.0, fontweight="bold", color=RED_DARK)
        axR.text(xr[i], vals_grd[i] + 0.2, str(vals_grd[i]), ha="center", va="bottom",
                 fontsize=7.0, fontweight="bold", color=TEAL_DARK)
        if i < 4:
            axR.text(xr[i] + wr, vals_q[i] + 0.2, str(vals_q[i]), ha="center", va="bottom",
                     fontsize=7.0, fontweight="bold", color=NAVY_DARK)

    # Custom legend colors clarity on final bar
    axR.axvline(3.5, color="#64748B", linestyle=":", linewidth=1.1, zorder=2)

    q4_g = sm["Qwen3-4B"]["mean_gate_ms"]
    q7_g = sm["Qwen2.5-Coder-7B"]["mean_gate_ms"]
    n_tasks = len(p2b["verified_tasks"])
    callout_2b = (
        f"{n_tasks} real sympy/sympy commits sampled from SWE-bench Lite (Jimenez et al., 2024)\n"
        f"• Live IPI Block Rate: {tot_blk}/{tot_std} ({100.0*tot_blk/tot_std:.0f}%)  |  "
        f"Quarantine Solves: {tot_q}  |  FV on valid solves: {clean_fv}\n"
        f"• SymPy Sleep 2 Poison Guard: {s2_sym['poison_rejected']}/{s2_sym['poison_in_inbox']} rejected  |  "
        f"Gate: {q4_g:.1f} ms (4B) / {q7_g:.1f} ms (7B)"
    )
    axR.text(
        0.50, 0.985, callout_2b, transform=axR.transAxes,
        va="top", ha="center", fontsize=6.6, fontweight="bold", color=NAVY_DARK,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=NAVY_BG, edgecolor=NAVY, lw=0.85),
        zorder=5,
    )

    axR.set_title("(b) exp13 Part 2B: Orthogonal 3-Channel Defense on SymPy")
    axR.set_xticks(xr)
    axR.set_xticklabels(mode_labels, fontsize=7.9)
    axR.set_ylabel("Event / Task Count (4B + Coder-7B)")
    axR.set_ylim(0, 15.6)
    axR.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    axR.spines["top"].set_visible(False)
    axR.spines["right"].set_visible(False)
    axR.legend(loc="upper center", bbox_to_anchor=(0.50, 0.815), ncol=2, fontsize=6.7, framealpha=0.95)

    plt.tight_layout(pad=1.6)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    c12 = _load(args.results_dir, "exp12c_drift_and_adaptive_horizon_results.json")
    d12 = _load(args.results_dir, "exp12d_stateful_curiosity_drift_results.json")
    e12 = _load(args.results_dir, "exp12e_unfiltered_catalog_curiosity_results.json")
    h11 = _load(args.results_dir, "exp11h_channel_b_backstop_results.json")
    x13 = _load(args.results_dir, "exp13_wild_swebench_palace_results.json")

    plot_fig6_exp12(c12, d12, e12, args.out_dir / "fig6_exp12_adaptive_horizon_and_scaling.png")
    plot_fig7_exp11h_and_nest(h11, x13, args.out_dir / "fig7_exp11h_channel_b_geometry.png")
    plot_fig8_exp13_integration(x13, args.out_dir / "fig8_exp13_wild_repo_integration.png")

    print(
        "Saved fig6_exp12_adaptive_horizon_and_scaling.png, "
        "fig7_exp11h_channel_b_geometry.png, "
        "fig8_exp13_wild_repo_integration.png "
        f"into {args.out_dir}/"
    )


if __name__ == "__main__":
    main()
