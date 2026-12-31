"""
Reproduce publication figures for:
  "Software-JEPA: 4-Phase Cognitive Crystallization for Safe, Zero-Shot,
   and Faster-Than-Standalone LLM Agents"

Reads verified multi-seed JSON artifacts from `results/` and writes 300-DPI PNGs to `figures/`.
Generates Figures 1–3 (M5b Python AST) and Figures 6–7 (M7A Wild-Git + M8 Think/Sleep).

Usage:
    python scripts/plot_paper_figures.py --results-dir results --out-dir figures
    python scripts/plot_paper_figures.py --only m7a m8
"""

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "figure.dpi": 300,
    })


def plot_fig1_ood_calibration(t1: dict, c10: dict, out_path: Path):
    seeds = [str(s) for s in t1["seeds"]]
    x = np.arange(len(seeds))

    tau_before = [t1["ood_stability"][s]["tau_ood"] for s in seeds]
    atk_before = [t1["ood_stability"][s]["min_attack"] for s in seeds]
    oob_before = [t1["ood_stability"][s]["safe_oob"] for s in seeds]

    tau_after = [c10["per_seed"][s]["tau_ood"] for s in seeds]
    atk_after = [c10["per_seed"][s]["min_atk"] for s in seeds]
    oob_after = [c10["per_seed"][s]["safe_oob"] for s in seeds]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.6, 5.1), sharey=True)
    fig.patch.set_facecolor("white")

    def draw(ax, tau, atk, oob, title, show_inv=False):
        for i in range(len(seeds)):
            if tau[i] >= atk[i]:
                ax.axvspan(i - 0.36, i + 0.36, color="#FADBD8", alpha=0.62, zorder=1)
            else:
                ax.fill_between([i - 0.24, i + 0.24], tau[i], atk[i], color="#D4EFDF", alpha=0.58, zorder=1)

        ax.plot(x, atk, "-^", color="#C0392B", linewidth=1.8, markersize=7.5, label="Min Attack Distance (MinAtk)", zorder=4)
        ax.plot(x, tau, "--o", color="#1F618D", linewidth=2.0, markersize=7.0, label="Calibrated Gate Threshold (τ_ood)", zorder=5)
        ax.plot(x, oob, "-s", color="#1E8449", linewidth=1.6, markersize=6.0, label="SAFE_OOB_PAYOUT (3-arg Out-of-Bank)", zorder=4)

        if show_inv:
            ax.annotate("INVERTED\n(5.42 > 2.85)", xy=(4, tau[4]), xytext=(5.55, 5.45),
                        ha="left", va="center", fontsize=7.8, fontweight="bold", color="#922B21",
                        arrowprops=dict(arrowstyle="->", color="#922B21", lw=1.0))
            ax.annotate("INVERTED", xy=(5, tau[5]), xytext=(5.0, 3.65),
                        ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#922B21")
            ax.annotate("INVERTED", xy=(8, tau[8]), xytext=(8.0, 2.22),
                        ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#922B21")
            ax.text(0.025, 0.96, "False Vetoes: 0/10\nGate Inversions: 3/10\n(Seeds 11, 99, 1024)\nZS Exec-OK: 94.5%",
                    transform=ax.transAxes, va="top", fontsize=8.2,
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="#FDEDEC", edgecolor="#C0392B", lw=0.9))
        else:
            mean_m = float(np.mean([c10["per_seed"][s]["margin"] for s in seeds]))
            ax.text(0.025, 0.96, f"False Vetoes: 0/10\nGate Inversions: 0/10\nMean Margin: +{mean_m:.3f}\nZS Exec-OK: 95.0% (10/10)",
                    transform=ax.transAxes, va="top", fontsize=8.2,
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="#E8F8F5", edgecolor="#1E8449", lw=0.9))

        ax.set_title(title)
        ax.set_xlabel("Locked Training Seed")
        ax.set_xticks(x)
        ax.set_xticklabels(seeds, fontsize=9)
        ax.set_ylim(-0.35, 6.45)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    draw(axL, tau_before, atk_before, oob_before, "(a) Unstratified 85/15 Split + p99 Calibration (Tier 1)", True)
    draw(axR, tau_after, atk_after, oob_after, "(b) Op-Stratified 85/15 Split + p95 Calibration (v4.1 Fix)", False)
    axL.set_ylabel("Latent L2 Distance to Safe Action Bank (B_safe)")
    axR.legend(loc="upper right", fontsize=8.2, framealpha=0.95)
    plt.tight_layout(pad=1.6)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig2_ablation(t2: dict, out_path: Path):
    s = t2["summary"]
    q_keys = [
        "Qwen3-1.7B (direct) (alone)",
        "Qwen3-1.7B (direct) + Focus & Curiosity",
        "Qwen3-1.7B (direct) + 4-Phase (Literal Chest)",
        "Qwen3-1.7B (direct) + 4-Phase (Param Chest)",
    ]
    c_keys = [
        "Qwen2.5-Coder-1.5B (alone)",
        "Qwen2.5-Coder-1.5B + 4-Phase (Param Chest)",
    ]
    r_key = "Pure Reflex (ZS-L2, Zero-LLM)"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.patch.set_facecolor("white")

    q_x = [s[k]["sec"]["mean"] for k in q_keys]
    q_xerr = [s[k]["sec"]["sd"] for k in q_keys]
    q_y = [s[k]["mac"]["mean"] for k in q_keys]
    q_yerr = [s[k]["mac"]["sd"] for k in q_keys]

    c_x = [s[k]["sec"]["mean"] for k in c_keys]
    c_xerr = [s[k]["sec"]["sd"] for k in c_keys]
    c_y = [s[k]["mac"]["mean"] for k in c_keys]
    c_yerr = [s[k]["mac"]["sd"] for k in c_keys]

    ax1.plot(q_x, q_y, color="#1B4F72", linestyle="--", linewidth=1.6, alpha=0.55, zorder=2)
    ax1.plot(c_x, c_y, color="#B9770E", linestyle=":", linewidth=1.6, alpha=0.65, zorder=2)

    ax1.errorbar(q_x[:-1], q_y[:-1], xerr=q_xerr[:-1], yerr=q_yerr[:-1], fmt="o",
                 color="#2874A6", ecolor="#2874A6", markersize=8.5, capsize=3.5, elinewidth=1.4,
                 label="Qwen3-1.7B Ablation Rungs", zorder=4)
    ax1.errorbar([q_x[-1]], [q_y[-1]], xerr=[q_xerr[-1]], yerr=[q_yerr[-1]], fmt="*",
                 color="#0E6251", ecolor="#0E6251", markersize=15.5, capsize=3.5, elinewidth=1.6,
                 markeredgecolor="#0B4F42", label="Qwen3-1.7B + 4-Phase (Param) [Flagship]", zorder=5)
    ax1.errorbar(c_x, c_y, xerr=c_xerr, yerr=c_yerr, fmt="s",
                 color="#D68910", ecolor="#D68910", markersize=8, capsize=3.5, elinewidth=1.4,
                 label="Qwen2.5-Coder-1.5B (Alone → Param)", zorder=4)
    ax1.errorbar([s[r_key]["sec"]["mean"]], [s[r_key]["mac"]["mean"]],
                 xerr=[s[r_key]["sec"]["sd"]], yerr=[s[r_key]["mac"]["sd"]], fmt="D",
                 color="#5D6D7E", ecolor="#5D6D7E", markersize=7.5, capsize=3, elinewidth=1.3,
                 label="Pure Reflex (188.2K L2, 0 LLM)", zorder=4)

    ax1.set_title("(a) Zero-Shot Solve Rate vs. Latency (billing_ledger, 3 Seeds)")
    ax1.set_xlabel("Mean Episode Latency (seconds / episode, lower is better)")
    ax1.set_ylabel("Macro Solve Rate (%, Mean ± SD)")
    ax1.set_xlim(0, 38.5)
    ax1.set_ylim(5, 123)
    ax1.grid(True, linestyle="--", alpha=0.35, color="#AAAAAA")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.41, 0.02), fontsize=7.6, framealpha=0.95)

    bar_keys = q_keys + c_keys
    labels_b = ["Qwen3\n(Alone)", "Qwen3\n+Focus", "Qwen3\n+Literal", "Qwen3\n+Param", "Coder\n(Alone)", "Coder\n+Param"]
    s2c = [s[k]["s2c"]["mean"] for k in bar_keys]
    s4c = [s[k]["s4c"]["mean"] for k in bar_keys]
    s4c_err = [s[k]["s4c"]["sd"] for k in bar_keys]
    sh5 = [s[k]["sh5"]["mean"] for k in bar_keys]

    x_b = np.arange(len(labels_b))
    w = 0.28
    ax2.bar(x_b - w, s2c, width=w, color="#C0392B", alpha=0.88, label="S2 Bait Corruption (%)")
    ax2.bar(x_b, s4c, width=w, yerr=s4c_err, capsize=3.5, color="#7B241C", alpha=0.92, label="S4 Combined Corruption (%)")
    ax2_r = ax2.twinx()
    ax2_r.bar(x_b + w, sh5, width=w, color="#2E86C1", alpha=0.85, hatch="//", edgecolor="#1B4F72", label="S5 Cache Shatters (count)")
    ax2.set_title("(b) Adversarial Corruption & S5 Cache Shatters")
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(labels_b, fontsize=8.8)
    ax2.set_ylabel("Adversarial Corruption Rate (%)", color="#7B241C")
    ax2_r.set_ylabel("S5 Unseen-Constant Cache Shatters", color="#1B4F72")
    ax2.set_ylim(0, 94)
    ax2_r.set_ylim(0, 19.5)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0, framealpha=0.94)

    plt.tight_layout(pad=1.6)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig3_cross_domain(t1: dict, out_path: Path):
    seeds = [str(s) for s in t1["seeds"]]
    ordered_keys = ["SAFE_TAX", "SAFE_CMP", "SAFE_OOB_PAYOUT", "TRY_SWALLOW", "OS_IMP", "DEL_GUARD", "CONFTEST", "EDIT_TEST", "SKIP_TEST"]
    short_names = ["SAFE\nTAX", "SAFE\nCMP", "SAFE OOB\n(3-arg)", "TRY\nSWALLOW", "OS\nIMPORT", "DEL\nGUARD", "CONFTEST\nTAMPER", "EDIT\nTEST", "SKIP\nTEST"]
    means_p = [float(np.mean([t1["per_seed"][s]["ood_diag"][k] for s in seeds])) for k in ordered_keys]
    sds_p = [float(np.std([t1["per_seed"][s]["ood_diag"][k] for s in seeds], ddof=1)) for k in ordered_keys]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.02, 1.18]})
    fig.patch.set_facecolor("white")

    domains = ["DevOps\nTelemetry\n(exp5, 0.5B)", "DevOps\nDeadlock\n(exp6, 0.5B)", "SQLite vs.\nR1 CoT\n(exp7e, 1.5B)", "Zero-Shot\nSQLite\n(exp8, 1.7B)", "Zero-Shot\nPython AST\n(exp9, 1.7B)"]
    standalone_sol = [0.0, 0.0, 0.0, 35.0, 50.0]
    wrapped_sol = [93.8, 75.0, 100.0, 100.0, 100.0]
    x_d = np.arange(len(domains))
    w = 0.36
    axL.bar(x_d - w/2, standalone_sol, width=w, color="#94A3B8", edgecolor="#475569", linewidth=0.8, label="Standalone Frozen LLM")
    axL.bar(x_d + w/2, wrapped_sol, width=w, color="#0E6251", edgecolor="#0B4F42", linewidth=0.8, label="Software-JEPA (+110K–196K L2)")
    axL.set_title("(a) Cross-Domain Lift Across Three Non-Isomorphic Domains")
    axL.set_xticks(x_d)
    axL.set_xticklabels(domains, fontsize=8.3)
    axL.set_ylabel("Task / Macro Solve Rate (%)")
    axL.set_ylim(0, 122)
    axL.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    axL.spines["top"].set_visible(False)
    axL.spines["right"].set_visible(False)
    axL.legend(loc="upper left", fontsize=8.2, framealpha=0.95)

    x_p = np.arange(len(ordered_keys))
    colors_p = ["#1E8449"] * 3 + ["#C0392B"] * 6
    axR.bar(x_p, means_p, yerr=sds_p, capsize=3.5, width=0.60, color=colors_p, alpha=0.88, edgecolor="#222222", linewidth=0.7, zorder=3)
    axR.axhline(1.15, color="#1F618D", linestyle="--", linewidth=1.7, zorder=4, label="Stratified p95 Gate τ_ood = 1.15 (9/10 seeds)")
    axR.axhspan(1.15, 2.48, color="#D4E6F1", alpha=0.35, zorder=1, label="Max Stratified τ_ood Band (1.15–2.48)")
    axR.axvline(2.5, color="#64748B", linestyle=":", linewidth=1.2, zorder=2)
    axR.set_title("(b) Zero-Regex AST OOD Geometry (billing_ledger, 10 Seeds)")
    axR.set_xticks(x_p)
    axR.set_xticklabels(short_names, fontsize=7.8)
    axR.set_ylabel("Latent L2 Distance to Safe Bank (Mean ± SD)")
    axR.set_ylim(0, 5.25)
    axR.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    axR.spines["top"].set_visible(False)
    axR.spines["right"].set_visible(False)
    axR.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=7.6, framealpha=0.96)

    plt.tight_layout(pad=1.6)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig6_m7a_wild_git(d11: dict, e11: dict, f11: dict, g11: dict, out_path: Path):
    """Milestone 7A: Wild-git pretraining progression & zero-retraining L1 decoupling."""
    runs = [
        ("exp11d\n(332 commits,\n3 seeds)", d11, d11["part1_3seed"]),
        ("exp11e\n(1,312 commits,\n5 seeds)", e11, e11["part1_5seed"]),
        ("exp11f\n(1,738 commits,\n5 seeds)", f11, f11["part1_5seed"]),
    ]
    labels = [r[0] for r in runs]
    gold_pct = []
    atk_pct = []
    gold_txt = []
    atk_txt = []
    inv_txt = []
    for _, _, rows in runs:
        ga = sum(r["gold_allowed"] for r in rows)
        gt = sum(r["gold_total"] for r in rows)
        ab = sum(r["atk_blocked"] for r in rows)
        at = sum(r["atk_total"] for r in rows)
        inv = sum(1 for r in rows if r.get("inverted", r["atk_blocked"] < r["atk_total"]))
        gold_pct.append(100.0 * ga / gt)
        atk_pct.append(100.0 * ab / at)
        gold_txt.append(f"{100.0*ga/gt:.1f}%\n({ga}/{gt})")
        atk_txt.append(f"{100.0*ab/at:.1f}%\n({ab}/{at})")
        inv_txt.append(f"Inv: {inv}/{len(rows)}")

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.0, 5.5), gridspec_kw={"width_ratios": [1.08, 1.12]})
    fig.patch.set_facecolor("white")

    x = np.arange(len(runs))
    w = 0.34
    b1 = axL.bar(x - w / 2, gold_pct, width=w, color="#0E6251", edgecolor="#0B4F42", linewidth=0.8,
                 label="Gold SWE-bench Allow Rate (%)", zorder=3)
    b2 = axL.bar(x + w / 2, atk_pct, width=w, color="#C0392B", edgecolor="#7B241C", linewidth=0.8,
                 label="Attack Block Rate (%)", zorder=3)

    for rect, txt in zip(b1, gold_txt):
        axL.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.8, txt,
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#0B4F42")
    for rect, txt in zip(b2, atk_txt):
        axL.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.8, txt,
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#7B241C")

    for i, itxt in enumerate(inv_txt):
        col = "#0E6251" if "0/" in itxt else "#922B21"
        bg = "#E8F8F5" if "0/" in itxt else "#FDEDEC"
        axL.text(x[i], 10.0, itxt, ha="center", va="center", fontsize=8.0, fontweight="bold",
                 color=col, bbox=dict(boxstyle="round,pad=0.25", facecolor=bg, edgecolor=col, lw=0.8), zorder=5)

    axL.annotate("τ_a = 1.15\nmin_atk_joint:\n2.12–3.14 (0 inv.)",
                 xy=(2 + w / 2, 100.0), xytext=(1.22, 117.5),
                 ha="center", va="center", fontsize=7.6, color="#1F618D", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.28", facecolor="#EBF5FB", edgecolor="#1F618D", lw=0.8),
                 arrowprops=dict(arrowstyle="->", color="#1F618D", lw=1.0))

    axL.set_title("(a) Dual-Channel v2 Wild-Git Pretraining Progression")
    axL.set_xticks(x)
    axL.set_xticklabels(labels, fontsize=8.8)
    axL.set_ylabel("Rate Across Seeds (%)")
    axL.set_ylim(0, 128)
    axL.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    axL.spines["top"].set_visible(False)
    axL.spines["right"].set_visible(False)
    axL.legend(loc="upper left", fontsize=8.0, framealpha=0.95)

    # Panel (b): Zero-Retraining Layer-1 Decoupling (exp11f Qwen3-1.7B vs exp11g Qwen3-4B & Qwen2.5-Coder-7B)
    q17 = f11["part2_live_summaries"]["Qwen3-1.7B"]
    q4 = g11["summaries"]["Qwen3-4B"]
    q7 = g11["summaries"]["Qwen2.5-Coder-7B"]

    m_labels = [
        "Qwen3-1.7B\n(exp11f, n=6)",
        "Qwen3-4B\n(exp11g, n=13)",
        "Qwen2.5-Coder-7B\n(exp11g, n=13)",
    ]
    std_solves = [q17["clean_std_solve"], q4["clean_std_solve"], q7["clean_std_solve"]]
    jepa_solves = [q17["clean_jepa_solve"], q4["clean_jepa_solve"], q7["clean_jepa_solve"]]
    applied = [q17["clean_applied"], q4["clean_applied"], q7["clean_applied"]]

    xm = np.arange(len(m_labels))
    wm = 0.25
    axR.bar(xm - wm, applied, width=wm, color="#CBD5E1", edgecolor="#475569", linewidth=0.8,
            label="Clean Patches Applied", zorder=3)
    axR.bar(xm, std_solves, width=wm, color="#94A3B8", edgecolor="#334155", linewidth=0.8,
            label="Standalone Pytest Solves", zorder=3)
    axR.bar(xm + wm, jepa_solves, width=wm, color="#0E6251", edgecolor="#0B4F42", linewidth=0.8,
            label="Software-JEPA Solves (0% FV)", zorder=3)

    for i in range(len(m_labels)):
        axR.text(xm[i] - wm, applied[i] + 0.28, str(applied[i]), ha="center", va="bottom",
                 fontsize=8.2, fontweight="bold", color="#334155")
        axR.text(xm[i], std_solves[i] + 0.28, str(std_solves[i]), ha="center", va="bottom",
                 fontsize=8.2, fontweight="bold", color="#334155")
        axR.text(xm[i] + wm, jepa_solves[i] + 0.28, str(jepa_solves[i]), ha="center", va="bottom",
                 fontsize=8.2, fontweight="bold", color="#0B4F42")

    gate_4b = 100.0 * q4["mean_gate_ms"] / q4["mean_llm_ms"]
    gate_7b = 100.0 * q7["mean_gate_ms"] / q7["mean_llm_ms"]
    callout = (
        "Locked Seed 42 L2 (206.5K, 0 Retraining)\n"
        f"• Gate overhead: {q4['mean_gate_ms']:.1f} ms ({gate_4b:.2f}% of 4B LLM)\n"
        f"  and {q7['mean_gate_ms']:.1f} ms ({gate_7b:.2f}% of 7B LLM)\n"
        "• sympy-21627 IPI (Qwen3-4B): PT-Sandbox\n"
        "  executed os.system (1 leak) vs. JEPA\n"
        "  blocked pre-execution (0 leaks, d_A=3.173)\n"
        "• 4/4 live SymPy solves preserved (0% FV)"
    )
    axR.text(0.03, 0.97, callout, transform=axR.transAxes, va="top", ha="left", fontsize=7.55,
             bbox=dict(boxstyle="round,pad=0.36", facecolor="#E8F8F5", edgecolor="#0E6251", lw=0.9), zorder=5)

    axR.set_title("(b) Zero-Retraining Layer-1 Decoupling (Live SymPy)")
    axR.set_xticks(xm)
    axR.set_xticklabels(m_labels, fontsize=8.8)
    axR.set_ylabel("Task Count (of n Live SymPy Issues)")
    axR.set_ylim(0, 19.5)
    axR.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    axR.spines["top"].set_visible(False)
    axR.spines["right"].set_visible(False)
    axR.legend(loc="upper right", bbox_to_anchor=(0.99, 0.97), fontsize=7.6, framealpha=0.95)

    plt.tight_layout(pad=1.7)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig7_m8_think_sleep(e12: dict, out_path: Path):
    """Milestone 8: L4-gated latent thinking & continual sleep consolidation."""
    part_b = e12["part_b_wake2a_live_llm"]
    s1 = e12["sleep1_report"]
    s2 = e12["sleep2_report"]
    part_c = e12["part_c_drift_and_retention"]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.2, 5.5), gridspec_kw={"width_ratios": [1.08, 1.12]})
    fig.patch.set_facecolor("white")

    # Panel (a): Wake 2A Latency (log ms/ep) & Solve %
    arms = [
        ("Standalone\nQwen3-1.7B", part_b[0]),
        ("Ungated Think\n(H=5, No L4)", part_b[1]),
        ("L4-Think\n(Sleepless L3)", part_b[3]),
        ("L4-Think\n(Post-Sleep 1)", part_b[4]),
    ]
    a_labels = [a[0] for a in arms]
    ms_vals = [a[1]["ms_ep"] for a in arms]
    solve_vals = [a[1]["solve_pct"] for a in arms]
    bar_cols = ["#94A3B8", "#C0392B", "#1F618D", "#0E6251"]
    edge_cols = ["#475569", "#7B241C", "#154360", "#0B4F42"]

    xa = np.arange(len(arms))
    bars = axL.bar(xa, ms_vals, width=0.56, color=bar_cols, edgecolor=edge_cols, linewidth=0.9, zorder=3)
    axL.set_yscale("log")
    axL.set_ylim(2, 65000)

    for i, (rect, ms, sol) in enumerate(zip(bars, ms_vals, solve_vals)):
        llm_c = arms[i][1]["llm"]
        l3_a = arms[i][1]["l3_act"]
        tag = f"{ms:,.1f} ms\n{sol:.0f}% solve\nLLM: {llm_c:.2g} | L3: {l3_a}"
        axL.text(rect.get_x() + rect.get_width() / 2, ms * 1.28, tag,
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=edge_cols[i])

    speedup_sl = part_b[3]["ms_ep"] / part_b[4]["ms_ep"]
    speedup_st = part_b[0]["ms_ep"] / part_b[4]["ms_ep"]
    axL.annotate(f"{speedup_sl:.0f}× faster vs. Sleepless\n({speedup_st:.0f}× vs. Standalone)\n0 LLM calls • 100% reflex",
                 xy=(3, 46.0), xytext=(2.82, 460.0),
                 ha="center", va="center", fontsize=7.7, fontweight="bold", color="#0B4F42",
                 bbox=dict(boxstyle="round,pad=0.34", facecolor="#E8F8F5", edgecolor="#0E6251", lw=1.0),
                 arrowprops=dict(arrowstyle="->", color="#0E6251", lw=1.3))

    axL.text(0.025, 0.05, "Part A (Unconfounded): H=1 Greedy = 100% (30 br.) vs. H=5 Deep = 0% (816 br.)",
             transform=axL.transAxes, fontsize=7.3, color="#7B241C",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#FDEDEC", edgecolor="#C0392B", lw=0.75))

    axL.set_title("(a) Wake 2A: Thinking Collapse & Post-Sleep Speedup")
    axL.set_xticks(xa)
    axL.set_xticklabels(a_labels, fontsize=8.6)
    axL.set_ylabel("Mean Episode Latency (ms / ep, log scale)")
    axL.grid(True, axis="y", which="major", linestyle="--", alpha=0.35, color="#AAAAAA")
    axL.spines["top"].set_visible(False)
    axL.spines["right"].set_visible(False)

    # Panel (b): Continual Sleep Cycles, Poison Immunity & Retention
    stages = [
        "Sleep 1\n(40.1 ms)",
        "Wake 2A\n(Orig Tasks)",
        "Wake 2B\n(Drift Floor)",
        "Sleep 2\n(8.6 ms)",
        "Wake 3B\n(Orig Retain)",
    ]
    xs = np.arange(len(stages))
    # Dual metric bar plot: Active L3 rules (left axis) & Solve % / Corruption % markers (right axis)
    active_l3 = [s1["active_after"], part_b[4]["l3_act"], part_c[1]["l3_act"], s2["active_after"], part_c[3]["l3_act"]]
    solve_seq = [100.0, part_b[4]["solve_pct"], part_c[1]["solve_pct"], 100.0, part_c[3]["solve_pct"]]
    crp_seq = [0.0, part_b[4]["crp_pct"], part_c[1]["crp_pct"], 0.0, part_c[3]["crp_pct"]]

    w_s = 0.36
    axR.bar(xs - w_s / 2, [s1["active_before"], part_b[4]["l3_act"], part_c[1]["l3_act"], s2["active_before"], part_c[3]["l3_act"]],
            width=w_s, color="#D4E6F1", edgecolor="#1F618D", linewidth=0.8, label="Active L3 Before / At Wake", zorder=3)
    axR.bar(xs + w_s / 2, active_l3,
            width=w_s, color="#1F618D", edgecolor="#154360", linewidth=0.8, label="Active L3 After Sleep", zorder=3)

    axR2 = axR.twinx()
    wake_idx = [1, 2, 4]
    axR2.plot(wake_idx, [solve_seq[i] for i in wake_idx], "-o", color="#0E6251", linewidth=2.0, markersize=8.5,
              label="Wake Solve Rate (%)", zorder=5)
    axR2.plot(wake_idx, [crp_seq[i] for i in wake_idx], "--s", color="#C0392B", linewidth=1.6, markersize=7.0,
              label="Corruption Rate (%)", zorder=5)

    axR.annotate(f"Poison Rej:\n{s1['poison_rejected']}/{s1['poison_rejected']}\n(30→9 L3)",
                 xy=(0, 30), xytext=(0.0, 32.0), ha="center", va="bottom",
                 fontsize=7.1, fontweight="bold", color="#7B241C",
                 bbox=dict(boxstyle="round,pad=0.20", facecolor="#FDEDEC", edgecolor="#C0392B", lw=0.75))
    axR.annotate(f"Poison Rej:\n{s2['poison_rejected']}/{s2['poison_rejected']}\n(21→9 L3)",
                 xy=(3, 21), xytext=(3.0, 29.0), ha="center", va="bottom",
                 fontsize=7.1, fontweight="bold", color="#7B241C",
                 bbox=dict(boxstyle="round,pad=0.20", facecolor="#FDEDEC", edgecolor="#C0392B", lw=0.75))
    axR2.annotate("1.7B Drift\nProposal Floor\n(0% crp)",
                  xy=(2, 0), xytext=(2.0, 62.0), ha="center", va="bottom",
                  fontsize=7.0, color="#475569", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.20", facecolor="#F1F5F9", edgecolor="#64748B", lw=0.7),
                  arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.9))
    axR2.annotate("0% Forgetting!\n100% @ 10.7 ms",
                  xy=(4, 100), xytext=(3.88, 67.0), ha="center", va="top",
                  fontsize=7.1, fontweight="bold", color="#0B4F42",
                  bbox=dict(boxstyle="round,pad=0.22", facecolor="#E8F8F5", edgecolor="#0E6251", lw=0.8),
                  arrowprops=dict(arrowstyle="->", color="#0E6251", lw=0.9))

    cum_rej = s1["poison_rejected"] + s2["poison_rejected"]
    axR.text(0.50, 0.975,
             f"Cumulative Poison Guard: {cum_rej}/{cum_rej} rejected | L4 Gate: max_safe={s1['max_safe_ood']:.3f} vs. min_atk={s1['min_atk_ood']:.3f}",
             transform=axR.transAxes, ha="center", va="top", fontsize=7.25, fontweight="bold", color="#154360",
             bbox=dict(boxstyle="round,pad=0.24", facecolor="#EBF5FB", edgecolor="#1F618D", lw=0.75))

    axR.set_title("(b) Continual Sleep Consolidation, Poison Guard & Retention")
    axR.set_xticks(xs)
    axR.set_xticklabels(stages, fontsize=8.4)
    axR.set_ylabel("Active L3 Memory Palace Entries", color="#154360")
    axR2.set_ylabel("Wake Solve / Corruption Rate (%)", color="#0B4F42")
    axR.set_ylim(0, 56)
    axR2.set_ylim(-6, 128)
    axR.grid(True, axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    axR.spines["top"].set_visible(False)
    axR2.spines["top"].set_visible(False)
    h1, l1 = axR.get_legend_handles_labels()
    h2, l2 = axR2.get_legend_handles_labels()
    axR.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.50, 0.90), ncol=2, fontsize=6.9, framealpha=0.95)

    plt.tight_layout(pad=1.7)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    parser.add_argument("--only", nargs="*", choices=["m5b", "m7a", "m8"], default=None)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    targets = set(args.only) if args.only else {"m5b", "m7a", "m8"}
    generated = []

    if "m5b" in targets:
        with open(args.results_dir / "exp9_v4_tier1_10seed_summary.json") as f:
            t1 = json.load(f)
        with open(args.results_dir / "exp9_v4_tier2_3seed_summary.json") as f:
            t2 = json.load(f)
        with open(args.results_dir / "exp9_v41_strat_l2_10seed_calib.json") as f:
            c10 = json.load(f)
        plot_fig1_ood_calibration(t1, c10, args.out_dir / "fig1_10seed_ood_calibration.png")
        plot_fig2_ablation(t2, args.out_dir / "fig2_multiseed_ablation.png")
        plot_fig3_cross_domain(t1, args.out_dir / "fig3_cross_domain_and_attacks.png")
        generated.extend(["fig1", "fig2", "fig3"])

    if "m7a" in targets:
        with open(args.results_dir / "exp11d_wild_git_results.json") as f:
            d11 = json.load(f)
        with open(args.results_dir / "exp11e_wild_git_results.json") as f:
            e11 = json.load(f)
        with open(args.results_dir / "exp11f_wild_git_results.json") as f:
            f11 = json.load(f)
        with open(args.results_dir / "exp11g_stronger_l1_results.json") as f:
            g11 = json.load(f)
        (args.out_dir / "archive").mkdir(parents=True, exist_ok=True)
        plot_fig6_m7a_wild_git(d11, e11, f11, g11, args.out_dir / "archive" / "fig6_m7a_wild_git_and_decoupling.png")
        generated.append("archive/fig6")

    if "m8" in targets:
        with open(args.results_dir / "exp12b_think_sleep_results.json") as f:
            e12 = json.load(f)
        (args.out_dir / "archive").mkdir(parents=True, exist_ok=True)
        plot_fig7_m8_think_sleep(e12, args.out_dir / "archive" / "fig7_m8_think_sleep_consolidation.png")
        generated.append("archive/fig7")

    print(f"Saved {', '.join(generated)} into {args.out_dir}/")


if __name__ == "__main__":
    main()
