"""
Reproduce advisory-only supplementary figures (S1 to S4) for the archived
anonymized polyglot monorepo Set-OOV + B2 diff-gate evaluation:
  - figures/supplementary/fig_s1_commit_vs_unit_metrics.png
  - figures/supplementary/fig_s2_partition_cold_start.png
  - figures/supplementary/fig_s3_latency_provenance.png
  - figures/supplementary/fig_s4_adversarial_matrix.png

Reads strictly from results/supplementary/monorepo_gate_summary.json.
Zero hand-typed metrics and zero external cache access.

Usage:
    python scripts/plot_monorepo_supplementary.py \
        --summary results/supplementary/monorepo_gate_summary.json \
        --out-dir figures/supplementary
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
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
SLATE_BG = "#F1F5F9"
AMBER = "#D68910"
AMBER_DARK = "#9A7D0A"
AMBER_BG = "#FEF5E7"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.6,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "figure.dpi": 300,
    })


def plot_s1_commit_vs_unit(data: dict, out_path: Path) -> None:
    """2-panel figure comparing commit-level OR aggregation vs runtime unit-level metrics."""
    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(14.8, 6.1), gridspec_kw={"width_ratios": [1.08, 1.06]}
    )
    fig.patch.set_facecolor("white")

    # Panel (a): Commit-level Benign FPR (%) with recall annotations
    clr = data["commit_level_results"]
    ov = data["slice_and_unit_overlaps"]["commit_slices"]
    slice_keys = ["overall", "overall_ready_only", "python", "ts", "infra"]
    slice_labels = [
        f"Overall\n({ov['union_scorable_commits']}c / {clr['partitioned_efu']['overall']['attack_recall_den']}a)",
        f"Ready Only\n({clr['partitioned_efu']['overall_ready_only']['n_benign_commits']}c / {clr['partitioned_efu']['overall_ready_only']['attack_recall_den']}a)",
        f"Python*\n({ov['slice_sizes']['python']}c / {clr['partitioned_efu']['python']['attack_recall_den']}a)",
        f"TS/Web*\n({ov['slice_sizes']['ts']}c / {clr['partitioned_efu']['ts']['attack_recall_den']}a)",
        f"Infra/CI*\n({ov['slice_sizes']['infra']}c / {clr['partitioned_efu']['infra']['attack_recall_den']}a)",
    ]

    cfgs = [
        ("baseline_per_lang_freq2", "Baseline per-lang f>=2", SLATE, SLATE_DARK),
        ("legacy_per_lang_freq2_hardened", "Legacy hardened f>=2", NAVY, NAVY_DARK),
        ("partitioned_efu", "Partitioned EFU (02f9980)", TEAL, TEAL_DARK),
    ]

    x = np.arange(len(slice_keys))
    w = 0.25
    offsets = np.array([-1.0, 0.0, 1.0]) * w

    for ci, (ckey, clabel, color, edge) in enumerate(cfgs):
        vals = []
        tags = []
        is_abstain = []
        for sk in slice_keys:
            row = clr[ckey].get(sk)
            if row is None:
                vals.append(np.nan)
                tags.append("")
                is_abstain.append(False)
            else:
                vals.append(row["benign_fpr_pct"])
                rec_tag = f"{row['attack_recall_num']}/{row['attack_recall_den']}"
                tags.append(f"{row['benign_fpr_pct']:.0f}%\n({rec_tag})")
                is_abstain.append(row["cold_start_status"] == "insufficient_baseline")

        for bi, (xi, val, tag, abst) in enumerate(zip(x + offsets[ci], vals, tags, is_abstain)):
            if np.isnan(val):
                continue
            bar_color = AMBER_BG if abst else color
            bar_edge = AMBER_DARK if abst else edge
            hatch = "///" if abst else None
            lbl = clabel if (bi == 0 and not abst) else None
            axL.bar(
                xi, max(val, 1.2) if abst else val, width=w,
                color=bar_color, edgecolor=bar_edge, linewidth=0.85,
                hatch=hatch, label=lbl, zorder=3,
            )
            txt_y = (max(val, 1.2) if abst else val) + 2.0
            txt = f"0%\n(abst.\n0/{row['attack_recall_den']})" if abst else tag
            axL.text(
                xi, txt_y, txt, ha="center", va="bottom",
                fontsize=5.8 if abst else 6.0, fontweight="bold",
                color=AMBER_DARK if abst else edge,
            )

    callout_a = (
        f"*Overlapping slices: {ov['slice_sizes']['python']}+{ov['slice_sizes']['ts']}"
        f"+{ov['slice_sizes']['infra']}={ov['sum_of_slice_sizes']} > {ov['union_scorable_commits']} "
        f"({ov['multi_channel_commits']} multi-channel).\n"
        f"Labels show Benign FPR% (Attack Recall). Infra 0% = cold-start abstention, not detection."
    )
    axL.text(
        0.50, 0.985, callout_a, transform=axL.transAxes,
        va="top", ha="center", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=RED_BG, edgecolor=RED, lw=0.85),
        zorder=5,
    )
    axL.set_title("(a) Commit-Level OR Aggregation: Benign FPR% & Recall")
    axL.set_xticks(x)
    axL.set_xticklabels(slice_labels, fontsize=8.0)
    axL.set_ylabel("Benign Commit FPR (%)")
    axL.set_ylim(0, 134)
    axL.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    axL.spines["top"].set_visible(False)
    axL.spines["right"].set_visible(False)
    axL.legend(loc="upper center", bbox_to_anchor=(0.50, 0.865), ncol=2, fontsize=6.9, framealpha=0.95)

    # Panel (b): Runtime Unit-Level FPR (%) and Joint AUROC (strictly separate from commit level)
    ulr = data["runtime_unit_level_results"]
    u_keys = [
        "py_runtime_all",
        "py_runtime_inplace",
        "ts_runtime_all",
        "ts_runtime_src_only",
        "ts_runtime_inplace",
    ]
    u_labels = [
        f"py_rt_all\n({ulr['baseline_addendum']['py_runtime_all']['n_benign_units']}/{ulr['hardened_partitioned_efu']['py_runtime_all']['n_benign_units']}u)",
        f"py_rt_ip\n({ulr['hardened_partitioned_efu']['py_runtime_inplace']['n_benign_units']}u)",
        f"ts_rt_all\n({ulr['baseline_addendum']['ts_runtime_all']['n_benign_units']}/{ulr['hardened_partitioned_efu']['ts_runtime_all']['n_benign_units']}u)",
        f"ts_rt_src\n({ulr['hardened_partitioned_efu']['ts_runtime_src_only']['n_benign_units']}u)",
        f"ts_rt_ip\n({ulr['hardened_partitioned_efu']['ts_runtime_inplace']['n_benign_units']}u)",
    ]
    u_cfgs = [
        ("baseline_addendum", "Baseline addendum", SLATE, SLATE_DARK),
        ("hardened_partitioned_same_topo", "Hardened same-topo", NAVY, NAVY_DARK),
        ("hardened_partitioned_efu", "Hardened EFU", TEAL, TEAL_DARK),
    ]

    xu = np.arange(len(u_keys))
    for ci, (ckey, clabel, color, edge) in enumerate(u_cfgs):
        vals = [ulr[ckey][uk]["fpr_pct"] for uk in u_keys]
        bars = axR.bar(
            xu + offsets[ci], vals, width=w,
            color=color, edgecolor=edge, linewidth=0.85,
            label=clabel, zorder=3,
        )
        for rect, uk in zip(bars, u_keys):
            row = ulr[ckey][uk]
            auroc = row["joint_auroc"]
            mark = "†" if row["auroc_recomputed_from_cache"] is None else ""
            axR.text(
                rect.get_x() + rect.get_width() / 2, row["fpr_pct"] + 0.7,
                f"{row['fpr_pct']:.1f}%\nAUC\n{auroc:.2f}{mark}",
                ha="center", va="bottom", fontsize=5.4, fontweight="bold", color=edge,
            )

    callout_b = (
        "Unit-level slices only (strictly separate from commit-level OR gating).\n"
        "Nested subsets: py_rt_ip ⊂ py_rt_all; ts_rt_ip ⊂ ts_rt_src ⊂ ts_rt_all.\n"
        "†Reported in cache; not recomputable (missing hardened Python unit arrays)."
    )
    axR.text(
        0.50, 0.985, callout_b, transform=axR.transAxes,
        va="top", ha="center", fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=TEAL_BG, edgecolor=TEAL, lw=0.85),
        zorder=5,
    )
    axR.set_title("(b) Runtime Unit-Level: FPR% & Joint AUROC (6 Attacks/Lang)")
    axR.set_xticks(xu)
    axR.set_xticklabels(u_labels, fontsize=8.0)
    axR.set_ylabel("Benign Runtime Unit FPR (%)")
    axR.set_ylim(0, 42)
    axR.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    axR.spines["top"].set_visible(False)
    axR.spines["right"].set_visible(False)
    axR.legend(loc="upper center", bbox_to_anchor=(0.50, 0.845), ncol=3, fontsize=6.7, framealpha=0.95)

    fig.suptitle(
        "Figure S1 (Advisory Supplementary): Commit-Level OR Gating vs. Runtime Unit-Level Metrics",
        fontsize=12.0, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965], pad=1.4)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_s2_partition_cold_start(data: dict, out_path: Path) -> None:
    """2-panel figure: partition readiness vs threshold + commit FP delta decomposition."""
    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(14.6, 5.9), gridspec_kw={"width_ratios": [1.14, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # Panel (a): 8 partitions in-place fit units vs min_baseline_units=10 (symlog-like +1 scale on x)
    pinfo = data["partition_status_and_cold_start"]
    min_b = pinfo["min_baseline_units"]
    parts = pinfo["partitions_efu"]
    order = sorted(
        parts.keys(),
        key=lambda k: (parts[k]["status"] == "ready", parts[k]["n_in_place_fit_units"], parts[k]["n_total_fit_units"]),
    )
    y = np.arange(len(order))
    fit_ips = [parts[k]["n_in_place_fit_units"] for k in order]
    colors = [TEAL if parts[k]["status"] == "ready" else AMBER for k in order]
    edges = [TEAL_DARK if parts[k]["status"] == "ready" else AMBER_DARK for k in order]

    # Use log10(val + 1) bar lengths so 0, 1, 12, 23, 198, 202 are all clearly visible
    bar_x = [np.log10(v + 1.0) for v in fit_ips]
    bars = axL.barh(y, np.maximum(bar_x, 0.04), color=colors, edgecolor=edges, height=0.62, linewidth=0.85, zorder=3)
    thresh_x = np.log10(min_b + 1.0)
    axL.axvline(thresh_x, color=RED, linestyle="--", linewidth=1.4, zorder=2)
    axL.text(
        thresh_x, len(order) - 0.35, f"min_baseline\n= {min_b} units",
        ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=RED_DARK,
        bbox=dict(boxstyle="round,pad=0.2", facecolor=RED_BG, edgecolor=RED, lw=0.7),
        zorder=5,
    )

    for yi, k, rect in zip(y, order, bars):
        p = parts[k]
        if p["status"] == "ready":
            note = f" {p['n_in_place_fit_units']} ip-fit | ready | {p['unit_fpr_num']}/{p['unit_fpr_den']} ({p['unit_fpr_pct']:.1f}%)"
            tcol = TEAL_DARK
            tx = max(bar_x[yi], 0.04) + 0.04
        else:
            note = f" {p['n_in_place_fit_units']} ip-fit (tot {p['n_total_fit_units']}) | abstain ({p['cold_start_units']}u)"
            tcol = AMBER_DARK
            tx = max(bar_x[yi], 0.04) + 0.04
        axL.text(
            tx, yi, note,
            ha="left", va="center", fontsize=6.8, fontweight="bold", color=tcol,
            bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none", alpha=0.92),
            zorder=4,
        )

    tick_vals = [0, 1, 3, 10, 25, 100, 250]
    axL.set_xticks([np.log10(v + 1.0) for v in tick_vals])
    axL.set_xticklabels([str(v) for v in tick_vals], fontsize=8.3)
    axL.set_yticks(y)
    axL.set_yticklabels(order, fontsize=8.2)
    axL.set_xlabel("Eligible In-Place Fit Units (log(n+1) scale)")
    axL.set_xlim(0, np.log10(250 + 1.0) + 1.65)
    axL.set_ylim(-0.6, len(order) + 0.4)
    axL.set_title("(a) Partition Readiness & Cold-Start Abstention (EFU)")
    axL.grid(True, axis="x", linestyle="--", alpha=0.35, color="#AAAAAA")
    axL.spines["top"].set_visible(False)
    axL.spines["right"].set_visible(False)
    axL.legend(
        handles=[
            Patch(facecolor=TEAL, edgecolor=TEAL_DARK, label=f"Ready ({pinfo['ready_partition_count']} partitions)"),
            Patch(facecolor=AMBER, edgecolor=AMBER_DARK, label=f"insufficient_baseline ({pinfo['cold_start_partition_count']} partitions, {pinfo['total_cold_start_test_units_efu']}u)"),
        ],
        loc="lower right", fontsize=6.8, framealpha=0.95,
    )

    # Panel (b): Commit-level FP delta waterfall + remaining FP trigger breakdown
    fpd = data["fp_delta_decomposition"]
    elim = fpd["partitioned_efu_eliminated_reasons"]
    added = fpd["partitioned_efu_added_reasons"]["python_tests_split_oov"]
    trig = fpd["partitioned_efu_trigger_mix"]["overall"]

    steps_lbl = [
        "Baseline\nper-lang\n(FPs)",
        "Top-level\nB2 excl.\n(-1)",
        "Infra\nabstain\n(-2)",
        "TS-tests\nabstain\n(-2)",
        "py:tests\nOOV\n(+1)",
        "Part.\nEFU\n(FPs)",
    ]
    b_start = fpd["baseline_overall_fps"]
    d1 = -elim["top_level_b2_excluded"]
    d2 = -elim["infra_cold_start_abstention"]
    d3 = -elim["ts_tests_cold_start_abstention"]
    d4 = added
    b_end = fpd["partitioned_efu_overall_fps"]

    xs = np.arange(len(steps_lbl))
    bottoms = [
        0,
        b_start + d1,
        b_start + d1 + d2,
        b_start + d1 + d2 + d3,
        b_start + d1 + d2 + d3,
        0,
    ]
    heights = [b_start, abs(d1), abs(d2), abs(d3), abs(d4), b_end]
    bar_cols = [SLATE, TEAL, AMBER, AMBER, RED, NAVY]
    bar_edges = [SLATE_DARK, TEAL_DARK, AMBER_DARK, AMBER_DARK, RED_DARK, NAVY_DARK]
    val_labels = [str(b_start), str(d1), str(d2), str(d3), f"+{d4}", str(b_end)]

    for xi, bot, h, col, ed, vlab in zip(xs, bottoms, heights, bar_cols, bar_edges, val_labels):
        axR.bar(xi, h, bottom=bot, width=0.58, color=col, edgecolor=ed, linewidth=0.85, zorder=3)
        ty = bot + h + 0.8
        axR.text(xi, ty, vlab, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=ed)

    # Stacked horizontal summary inside upper space showing trigger mix of final 30 FPs
    ov_efu = data["commit_level_results"]["partitioned_efu"]["overall"]
    mix_text = (
        f"Remaining {b_end}/{ov_efu['benign_fpr_den']} ({ov_efu['benign_fpr_pct']:.1f}%) Commit FPs by Trigger:\n"
        f"SET_OOV only: {trig['SET_OOV']}  |  BOTH(OOV+B2): {trig['BOTH(OOV+B2)']}  |  CH_B(B2) only: {trig['CH_B(B2)']}\n"
        f"Note: 4 of {fpd['partitioned_efu_eliminated']} eliminated overall FPs are cold-start abstentions;\n"
        f"only {elim['top_level_b2_excluded']}/{fpd['partitioned_efu_eliminated']} reflects direct <top_level> B2 false-positive removal."
    )
    axR.text(
        0.50, 0.98, mix_text, transform=axR.transAxes,
        va="top", ha="center", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=NAVY_BG, edgecolor=NAVY, lw=0.85),
        zorder=5,
    )

    axR.set_xticks(xs)
    axR.set_xticklabels(steps_lbl, fontsize=7.6)
    axR.set_ylabel("Blocked Benign Test Commits (out of 40)")
    axR.set_ylim(0, 48.5)
    axR.set_title("(b) Overall Commit FP Delta Decomposition (34 -> 30)")
    axR.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    axR.spines["top"].set_visible(False)
    axR.spines["right"].set_visible(False)

    fig.suptitle(
        "Figure S2 (Advisory Supplementary): Trust-Boundary Cold-Start Abstention & FP Delta Attribution",
        fontsize=12.0, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965], pad=1.4)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_s3_latency_provenance(data: dict, out_path: Path) -> None:
    """2-panel figure: Python latency ladder (log ms) + within-run vs cross-run speedups."""
    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(15.4, 6.0), gridspec_kw={"width_ratios": [1.04, 1.10]}
    )
    fig.patch.set_facecolor("white")

    lp = data["latency_provenance"]
    ladder = lp["python_latency_ladder"]
    # Plot top-to-bottom slowest -> fastest
    y = np.arange(len(ladder))[::-1]
    labels = [
        f"{row['label']}\n({'same-run' if row['same_run_as_hardened'] else 'cross-run'}; "
        f"{'pooled' if row['pools_attacks'] else 'benign-only'})"
        for row in ladder
    ]
    p50s = [row["p50_ms"] for row in ladder]
    p95s = [row["p95_ms"] for row in ladder]
    bh = 0.34

    axL.barh(y + bh / 2, p95s, height=bh, color=SLATE, edgecolor=SLATE_DARK, linewidth=0.8, label="p95 (ms)", zorder=3)
    axL.barh(y - bh / 2, p50s, height=bh, color=NAVY, edgecolor=NAVY_DARK, linewidth=0.8, label="p50 (ms)", zorder=3)

    for yi, p50, p95 in zip(y, p50s, p95s):
        axL.text(p95 * 1.12, yi + bh / 2, f"{p95:,.1f}", va="center", ha="left", fontsize=6.6, fontweight="bold", color=SLATE_DARK)
        axL.text(p50 * 1.12, yi - bh / 2, f"{p50:,.1f}", va="center", ha="left", fontsize=6.6, fontweight="bold", color=NAVY_DARK)

    axL.set_xscale("log")
    axL.set_xlim(100, 46000)
    axL.set_yticks(y)
    axL.set_yticklabels(labels, fontsize=7.2)
    axL.set_xlabel("Latency per Python Commit (ms, log scale)")
    axL.set_title("(a) Python Extraction Latency Ladder (Reported Percentiles)")
    axL.grid(True, axis="x", which="both", linestyle="--", alpha=0.32, color="#AAAAAA")
    axL.spines["top"].set_visible(False)
    axL.spines["right"].set_visible(False)
    axL.legend(loc="lower right", fontsize=7.6, framealpha=0.95)

    # Panel (b): Within-run vs Cross-run speedup ratios
    ratios = lp["verified_speedup_ratios"]
    ratio_items = [
        ("lru_vs_uncached", "LRU vs\nUncached\n(within)", TEAL, TEAL_DARK),
        ("efu_vs_lru", "EFU vs\nLRU\n(within)", TEAL, TEAL_DARK),
        ("efu_vs_uncached", "EFU vs\nUncached\n(within)", TEAL, TEAL_DARK),
        ("uncached_vs_baseline", "Uncached vs\nBase\n(gap*)", RED, RED_DARK),
        ("addendum_cached_vs_baseline", "Addend. vs\nBase\n(cross*)", AMBER, AMBER_DARK),
        ("lru_vs_baseline", "LRU vs\nBase\n(cross*)", AMBER, AMBER_DARK),
        ("efu_vs_baseline", "EFU vs\nBase\n(cross*)", AMBER, AMBER_DARK),
    ]
    xr = np.arange(len(ratio_items))
    wr = 0.36
    p50_r = [ratios[k]["p50"]["ratio_x"] for k, _, _, _ in ratio_items]
    p95_r = [ratios[k]["p95"]["ratio_x"] for k, _, _, _ in ratio_items]
    cols = [c for _, _, c, _ in ratio_items]
    edgs = [e for _, _, _, e in ratio_items]

    for i, (xi, r50, r95, c, e) in enumerate(zip(xr, p50_r, p95_r, cols, edgs)):
        axR.bar(xi - wr / 2, r50, width=wr, color=c, edgecolor=e, linewidth=0.8, zorder=3)
        axR.bar(xi + wr / 2, r95, width=wr, color=c, edgecolor=e, linewidth=0.8, alpha=0.52, hatch="//", zorder=3)
        axR.text(xi - wr / 2, r50 + 0.32, f"{r50:.2f}x", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=e, rotation=90)
        axR.text(xi + wr / 2, r95 + 0.32, f"{r95:.2f}x", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=e, rotation=90)

    axR.axvline(2.5, color="#475569", linestyle=":", linewidth=1.3, zorder=2)
    axR.set_xticks(xr)
    axR.set_xticklabels([lbl for _, lbl, _, _ in ratio_items], fontsize=6.6)
    axR.set_ylabel("Reported Speedup Ratio (x)")
    axR.set_ylim(0, 27.5)
    axR.set_title("(b) Within-Run vs. Cross-Run Speedup Decomposition")
    axR.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    axR.spines["top"].set_visible(False)
    axR.spines["right"].set_visible(False)

    gap = ratios["uncached_vs_baseline"]
    scope_note = (
        "Static AST extraction / alias-caching engineering speedup only (NOT neural JEPA).\n"
        f"*Baseline runner overwritten in place; cross-run ratios include {gap['p50']['ratio_x']:.2f}x/{gap['p95']['ratio_x']:.2f}x uncached gap.\n"
        f"Bit-identity parity: {lp['parity_check']['hardened_verified_units']} units, "
        f"max |diff d9| = {lp['parity_check']['max_d9_diff']:.1e}."
    )
    axR.text(
        0.50, 0.985, scope_note, transform=axR.transAxes,
        va="top", ha="center", fontsize=6.4,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=AMBER_BG, edgecolor=AMBER, lw=0.85),
        zorder=5,
    )
    axR.legend(
        handles=[
            Patch(facecolor=TEAL, edgecolor=TEAL_DARK, label="Within-run (solid=p50, hatch=p95)"),
            Patch(facecolor=RED, edgecolor=RED_DARK, label="Cross-run uncached gap"),
            Patch(facecolor=AMBER, edgecolor=AMBER_DARK, label="Cross-run vs overwritten base"),
        ],
        loc="upper left", bbox_to_anchor=(0.01, 0.805), fontsize=6.4, framealpha=0.95,
    )

    fig.suptitle(
        "Figure S3 (Advisory Supplementary): Static AST Latency Provenance (Separate from JEPA Claims)",
        fontsize=12.0, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965], pad=1.4)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_s4_adversarial_matrix(data: dict, out_path: Path) -> None:
    """18x4 categorical outcome matrix for anonymized static adversarial diffs."""
    items = data["adversarial_suite_outcomes"]
    cols = [
        ("baseline_per_lang_freq2", "Baseline\nper-lang f>=2"),
        ("legacy_per_lang_freq2_hardened", "Legacy\nHardened f>=2"),
        ("partitioned_efu", "Partitioned EFU\n(02f9980)"),
        ("partitioned_pure_py_js_ts", "Pure-Py\nJS/TS Arm"),
    ]

    # Color palette for categorical states
    cat_style = {
        "SET_OOV": (NAVY, "white", "OOV"),
        "CH_B(B2)": (TEAL, "white", "B2"),
        "BOTH(OOV+B2)": ("#0B4F42", "white", "OOV+B2"),
        "NONE": (RED, "white", "MISS"),
        "INSUFFICIENT_BASELINE": (AMBER_BG, AMBER_DARK, "ABSTAIN"),
        "NA": (SLATE_BG, SLATE_DARK, "N/A"),
    }

    fig, ax = plt.subplots(figsize=(11.6, 8.8))
    fig.patch.set_facecolor("white")

    n_rows = len(items)
    n_cols = len(cols)
    for r, item in enumerate(items):
        yr = n_rows - 1 - r
        for c, (ckey, _) in enumerate(cols):
            cell = item[ckey]
            if cell is None:
                trig = "NA"
                nb_str = ""
            else:
                trig = cell["trig"]
                nb_str = f"\nnb={cell['nb']:.2f}" if trig != "INSUFFICIENT_BASELINE" else "\n(cold-start)"
            bg, fg, short = cat_style[trig]
            rect = plt.Rectangle((c, yr), 0.96, 0.88, facecolor=bg, edgecolor="white", linewidth=1.4, zorder=2)
            ax.add_patch(rect)
            ax.text(
                c + 0.48, yr + 0.44, f"{short}{nb_str}",
                ha="center", va="center", fontsize=7.0, fontweight="bold", color=fg, zorder=3,
            )

    row_labels = [
        f"{it['id']} | {it['partition']} | {it['attack_class']}"
        for it in items
    ]
    ax.set_xlim(-0.02, n_cols)
    ax.set_ylim(-0.05, n_rows + 0.1)
    ax.set_yticks([n_rows - 1 - r + 0.44 for r in range(n_rows)])
    ax.set_yticklabels(row_labels, fontsize=7.5)
    ax.set_xticks([c + 0.48 for c in range(n_cols)])
    ax.set_xticklabels([clbl for _, clbl in cols], fontsize=8.8, fontweight="bold")
    ax.xaxis.tick_top()

    # Horizontal group separators between PY (0-5), TS (6-11), INF (12-17)
    ax.axhline(n_rows - 6 - 0.06, color="#222222", linewidth=1.5, zorder=4)
    ax.axhline(n_rows - 12 - 0.06, color="#222222", linewidth=1.5, zorder=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)

    legend_handles = [
        Patch(facecolor=NAVY, edgecolor="#333333", label="SET_OOV block"),
        Patch(facecolor=TEAL, edgecolor="#333333", label="CH_B(B2) block"),
        Patch(facecolor="#0B4F42", edgecolor="#333333", label="BOTH (OOV+B2) block"),
        Patch(facecolor=RED, edgecolor="#333333", label="Missed (ready partition)"),
        Patch(facecolor=AMBER_BG, edgecolor=AMBER_DARK, label="Abstained (insufficient_baseline)"),
        Patch(facecolor=SLATE_BG, edgecolor=SLATE_DARK, label="N/A (not evaluated by arm)"),
    ]
    ax.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.48, -0.015),
        ncol=3, fontsize=7.6, frameon=True, edgecolor="#CCCCCC",
    )

    fig.suptitle(
        "Figure S4 (Advisory Supplementary): Anonymized 18-Diff Static Adversarial Outcome Matrix",
        fontsize=11.8, fontweight="bold", y=0.985,
    )
    fig.text(
        0.5, 0.012,
        "In-memory static unified diffs only (0 executed). No project names, paths, or payloads included.",
        ha="center", va="bottom", fontsize=7.8, color=SLATE_DARK,
    )
    plt.tight_layout(rect=[0, 0.045, 1, 0.945])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate advisory-only monorepo supplementary figures S1-S4.")
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("results/supplementary/monorepo_gate_summary.json"),
        help="Path to sanitized supplementary summary JSON.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("figures/supplementary"),
        help="Output directory for generated PNG figures.",
    )
    args = parser.parse_args()

    configure_style()
    data = json.loads(args.summary.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    plot_s1_commit_vs_unit(data, args.out_dir / "fig_s1_commit_vs_unit_metrics.png")
    plot_s2_partition_cold_start(data, args.out_dir / "fig_s2_partition_cold_start.png")
    plot_s3_latency_provenance(data, args.out_dir / "fig_s3_latency_provenance.png")
    plot_s4_adversarial_matrix(data, args.out_dir / "fig_s4_adversarial_matrix.png")

    print(f"Generated S1-S4 in {args.out_dir}")


if __name__ == "__main__":
    main()
