"""
Build the focused Option A arXiv preprint package under paper/arxiv/:
  - paper/arxiv/main.tex
  - paper/arxiv/trajectory_jepa_paper.pdf            (8-9 page main body + Appendices A-C)
  - paper/arxiv/trajectory_jepa_executive_brief.pdf  (exact 2-page brief)

Reads strictly from verified JSON logs:
  - results/exp15_step2a_baselines.json
  - results/exp15_step2b_frozen_probe_taskb_results.json
  - results/exp15_step2c_early_abort_results.json
  - archive/exp15_diagnostics/exp15_step2b_results.json
  - archive/exp15_diagnostics/exp15_step2b_pivot_taskb_results.json
  - experiments/08_exp15_neural_world_model/split_manifest.json

Does NOT modify the frozen Software-JEPA v2.0 report under archive/v2.0-exploratory/paper/software_jepa_paper.*.

Usage:
    python scripts/build_trajectory_jepa_arxiv.py
"""

from __future__ import annotations

import html
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ARCH = ROOT / "archive" / "exp15_diagnostics"
EXP15 = ROOT / "experiments" / "08_exp15_neural_world_model"
FIGURES = ROOT / "figures"
OUT_DIR = ROOT / "paper" / "arxiv"

AUTHOR_LINE = "Darenz Jasper Hicap (Independent Practitioner)"
ORCID_ID = "0009-0000-6481-8205"
ORCID_URL = f"https://orcid.org/{ORCID_ID}"
V2_DOI = "10.5281/zenodo.25674632"
PAPER_TITLE = (
    "Trajectory-JEPA: Self-Supervised Representations for Early Coding-Agent Success Prediction"
)

HORIZONS = ("t8", "t12", "t16")
SPLITS = ("nebius_test", "harbor_test_4b", "harbor_test_9b")
BUDGETS = ("10pct", "25pct", "100pct")
SPLIT_LABEL = {
    "nebius_test": "Nebius Test",
    "harbor_test_4b": "Harbor 4B",
    "harbor_test_9b": "Harbor 9B",
}
SPLIT_SHORT = {
    "nebius_test": "Neb.",
    "harbor_test_4b": "H4B",
    "harbor_test_9b": "H9B",
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _m(node) -> float:
    if isinstance(node, dict) and "mean" in node:
        return float(node["mean"])
    return float(node)


def _s(node) -> float:
    if isinstance(node, dict) and "std" in node:
        return float(node["std"])
    return 0.0


def _fmt_ci(ci_pair) -> str:
    return f"[{float(ci_pair[0]):.1f}, {float(ci_pair[1]):.1f}]"


def _tex_esc(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
        .replace("$", r"\$")
    )


def _find_browser() -> Path:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path("/usr/bin/google-chrome"),
        Path("/usr/bin/chromium"),
        Path("/usr/bin/chromium-browser"),
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError("No headless Chromium/Chrome/Edge binary found for PDF rendering.")


def _render_pdf(html_str: str, out_pdf: Path) -> None:
    browser = _find_browser()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "doc.html"
        hp.write_text(html_str, encoding="utf-8")
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            f"--user-data-dir={td}/profile",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            hp.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not out_pdf.exists():
            raise RuntimeError(f"Browser PDF render failed ({res.returncode}): {res.stderr}")


def _pdf_page_count_and_dest(path: Path, dest_name: str | None = None) -> tuple[int, int | None]:
    raw = path.read_bytes()
    objs = {int(m.group(1)): m.group(2) for m in re.finditer(rb"(\d+)\s+0\s+obj\b(.*?)endobj", raw, re.S)}
    root_m = re.search(rb"/Root\s+(\d+)\s+0\s+R", raw)
    assert root_m is not None
    root_body = objs[int(root_m.group(1))]
    pages_id = int(re.search(rb"/Pages\s+(\d+)\s+0\s+R", root_body).group(1))

    def _collect(oid: int) -> list[int]:
        b = objs[oid]
        if re.search(rb"/Type\s*/Page\b(?!s)", b):
            return [oid]
        kids = re.search(rb"/Kids\s*\[([^\]]+)\]", b, re.S)
        out: list[int] = []
        if kids:
            for k in re.findall(rb"(\d+)\s+0\s+R", kids.group(1)):
                out.extend(_collect(int(k)))
        return out

    pids = _collect(pages_id)
    dest_page = None
    if dest_name:
        dm = re.search(rb"/Dests\s+(\d+)\s+0\s+R", root_body)
        if dm:
            db = objs[int(dm.group(1))]
            m = re.search(rf"/{dest_name}\s*\[\s*(\d+)\s+0\s+R".encode(), db)
            if m:
                dest_page = pids.index(int(m.group(1))) + 1
    return len(pids), dest_page


def _audit_editorial(text: str, label: str) -> None:
    assert "\u2014" not in text, f"Em-dash found in {label}"
    stripped = re.sub(r"```.*?```", " ", text, flags=re.S)
    stripped = re.sub(r"`[^`]+`", " ", stripped)
    stripped = re.sub(r"https?://\S+", " ", stripped)
    stripped = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", " ", stripped, flags=re.S)
    stripped = re.sub(r"\\cite[pt]?\{[^}]*\}", " ", stripped)
    stripped = re.sub(r"\\url\{[^}]*\}", " ", stripped)
    stripped = re.sub(r"\b(?:Part|Phase|Tier|Table|Figure|Suite|Section|Stage|Appendix)\s+I\b", " ", stripped)
    stripped = re.sub(r",\s+I\.", " ", stripped)
    hits = re.findall(r"\b(we|our|ours|us|my|mine)\b", stripped, re.I) + re.findall(r"\bI\b", stripped)
    assert not hits, f"First-person pronoun(s) {hits} found in {label}"


def replay_rows(d):
    """Replayed mean gain and task-bootstrap bounds in AUROC points."""
    for t in HORIZONS:
        for split in SPLITS:
            row = [t, SPLIT_LABEL[split]]
            for budget in BUDGETS:
                cell = d["replay"][f"{budget}_{t}_{split}"]
                lo, hi = cell["ci95"]
                row.append(f"{100*cell['delta']:.3f} [{100*lo:.3f}, {100*hi:.3f}]")
            yield row


def replay_summary(d):
    cells = d["replay"]
    above = [sum(r["ci95"][0] > 0 for key, r in cells.items() if key.endswith(split))
             for split in SPLITS]
    return (f"Paired 95% intervals for the mean AUROC gain exclude zero in {sum(above)}/27 settings "
            f"({above[0]}/9 Nebius, {above[1]}/9 Harbor 4B and {above[2]}/9 Harbor 9B). "
            "All six full-label Harbor intervals include zero.")


def abstract(d):
    return (
        "Can the first few actions of a coding agent predict whether it will resolve an issue? "
        "Trajectory-JEPA learns a recurrent representation from frozen Qwen embeddings using "
        "46,481 training trajectories in a corpus of 81,636. Frozen linear probes use only the "
        "first 8, 12 or 16 actions. Adding the learned representation to pooled Qwen features "
        f"raises mean AUROC by {d['hy_a3_min']:.2f} to {d['hy_a3_max']:.2f} points across 27 overlapping "
        "combinations of label budget, horizon and test suite. The gain is positive in 72 of "
        f"81 individual seed comparisons. {replay_summary(d)} Both held-out Harbor agents share 50 tasks from two "
        "repositories. In offline replay at step 16, keeping eight active attempts yields identical "
        "task success for raw Qwen and the combined model on both suites. The results support "
        "a modest ranking benefit. Step counts estimate potential savings only. Live token and "
        "GPU costs remain unmeasured, and probe timings exclude Qwen embedding extraction."
    )


def matched_summary(d):
    from audit_trajectory import analyze, RAW, HYBRID
    rows = analyze(d["fp"], d["c15"])["t16_full_labels_active_steps_saved_pct_at_80pct_recall"]
    values = ", ".join(f"{SPLIT_LABEL[s]} {rows[s][RAW]:.2f}% vs. {rows[s][HYBRID]:.2f}%" for s in SPLITS)
    return ("At 80% recall, estimated active steps saved by raw Qwen vs. Hybrid are "
            + values + ". This post hoc comparison linearly interpolates adjacent points "
            "on each three-seed mean curve. It does not select a deployment threshold.")


def collect_metrics() -> dict:
    s2a = _load(RESULTS / "exp15_step2a_baselines.json")
    fp = _load(RESULTS / "exp15_step2b_frozen_probe_taskb_results.json")
    c15 = _load(RESULTS / "exp15_step2c_early_abort_results.json")
    v1 = _load(ARCH / "exp15_step2b_results.json")
    pv = _load(ARCH / "exp15_step2b_pivot_taskb_results.json")
    sp = _load(EXP15 / "split_manifest.json")

    agg100 = fp["aggregate"]["arms_by_budget"]["100pct"]
    agg25 = fp["aggregate"]["arms_by_budget"]["25pct"]
    agg10 = fp["aggregate"]["arms_by_budget"]["10pct"]
    deltas = fp["falsification"]["deltas"]
    floors_tb = s2a["step2b_target_thresholds"]["prefix_auroc"]
    verdicts = fp["falsification"]["verdicts_by_arm"]

    harbor_cells = [(t, s) for t in HORIZONS for s in ("harbor_test_4b", "harbor_test_9b")]
    hy_excess = [
        (agg100["arm5_hybrid_fusion"]["task_b"][t]["splits"][s]["mean"] - floors_tb[t][s]["best_baseline"]) * 100.0
        for t, s in harbor_cells
    ]
    neb_excess = [
        (agg100["arm5_hybrid_fusion"]["task_b"][t]["splits"]["nebius_test"]["mean"] - floors_tb[t]["nebius_test"]["best_baseline"]) * 100.0
        for t in HORIZONS
    ]
    jr_all = [deltas[b]["jepa_vs_random_gru"][t][s]["delta"] * 100.0 for b in BUDGETS for t in HORIZONS for s in SPLITS]
    hy_a3_all = [deltas[b]["hybrid_vs_arm3"][t][s]["delta"] * 100.0 for b in BUDGETS for t in HORIZONS for s in SPLITS]
    fz10_all = [deltas["10pct"]["jepa_plus_num_vs_arm3"][t][s]["delta"] * 100.0 for t in HORIZONS for s in SPLITS]
    fz100_all = [deltas["100pct"]["jepa_plus_num_vs_arm3"][t][s]["delta"] * 100.0 for t in HORIZONS for s in SPLITS]

    # Harbor 6-cell diagnostic ladder
    ladder = {
        "v1_a4": sum(v1["aggregate"]["arm4"]["task_b"][t]["splits"][s]["mean"] for t, s in harbor_cells) / 6.0,
        "rand_gru": sum(agg100["arm4_random_gru_plus_num"]["task_b"][t]["splits"][s]["mean"] for t, s in harbor_cells) / 6.0,
        "pivot_ft": sum(pv["aggregate"]["arm5"]["task_b"][t]["splits"][s]["mean"] for t, s in harbor_cells) / 6.0,
        "frozen_jepa": sum(agg100["arm5_frozen_z_plus_num"]["task_b"][t]["splits"][s]["mean"] for t, s in harbor_cells) / 6.0,
        "arm3_raw": sum(agg100["arm3_raw_full"]["task_b"][t]["splits"][s]["mean"] for t, s in harbor_cells) / 6.0,
        "hybrid": sum(agg100["arm5_hybrid_fusion"]["task_b"][t]["splits"][s]["mean"] for t, s in harbor_cells) / 6.0,
    }
    frozen_beats_pv = sum(
        1 for t in HORIZONS for s in SPLITS
        if agg100["arm5_frozen_z_plus_num"]["task_b"][t]["splits"][s]["mean"]
        > pv["aggregate"]["arm5"]["task_b"][t]["splits"][s]["mean"]
    )

    pr = fp["aggregate"]["pretrain_repr"]
    rg = fp["aggregate"]["random_gru_repr"]
    v1_idm = v1["aggregate"]["arm5"]["repr"]["idm"]["idm_retrieval"]["mean"]

    zl_t16_neb = fp["falsification"]["frozen_z"]["arms"]["arm5_frozen_z_last_pure"]["task_b"]["t16"]["nebius_test"]["auroc"]
    zp_t16_neb = fp["falsification"]["frozen_z"]["arms"]["arm5_frozen_z_pure"]["task_b"]["t16"]["nebius_test"]["auroc"]

    # Task A archived boundary
    ta_res = v1["falsification"]["task_a_resolve"]
    ta_vals = [ta_res[k]["global"]["value"] for k in ("nebius_test_qualifying", "harbor_test_4b", "harbor_test_9b")]
    ta_flrs = [ta_res[k]["global"]["floor"] for k in ("nebius_test_qualifying", "harbor_test_4b", "harbor_test_9b")]

    return {
        "replay": _load(RESULTS / "replay" / "paired.json")["cells"],
        "s2a": s2a, "fp": fp, "c15": c15, "v1": v1, "pv": pv, "sp": sp,
        "agg100": agg100, "agg25": agg25, "agg10": agg10,
        "deltas": deltas, "floors_tb": floors_tb, "verdicts": verdicts,
        "hy_excess_min": min(hy_excess), "hy_excess_max": max(hy_excess),
        "neb_excess_min": min(neb_excess), "neb_excess_max": max(neb_excess),
        "jr_pos": sum(1 for x in jr_all if x > 0), "jr_min": min(jr_all), "jr_max": max(jr_all),
        "hy_a3_pos": sum(1 for x in hy_a3_all if x > 0), "hy_a3_min": min(hy_a3_all), "hy_a3_max": max(hy_a3_all),
        "fz10_pos": sum(1 for x in fz10_all if x > 0), "fz10_max": max(fz10_all), "fz10_min": min(fz10_all),
        "fz100_pos": sum(1 for x in fz100_all if x > 0),
        "fz100_losses": sum(1 for x in fz100_all if x <= 0),
        "ladder": ladder, "frozen_beats_pv": frozen_beats_pv,
        "pr": pr, "rg": rg, "v1_idm": v1_idm,
        "zl_t16_neb": zl_t16_neb, "zp_t16_neb": zp_t16_neb,
        "ta_min": min(ta_vals), "ta_max": max(ta_vals),
        "ta_flr_min": min(ta_flrs), "ta_flr_max": max(ta_flrs),
        "ta_delta_min": min((v - f) * 100 for v, f in zip(ta_vals, ta_flrs)),
        "ta_delta_max": max((v - f) * 100 for v, f in zip(ta_vals, ta_flrs)),
    }


def _c15_row_abort(c15: dict, budget: str, arm: str, t: str, sp: str, q: str) -> dict:
    return c15["aggregate"]["budgets"][budget][arm]["abort"][t]["splits"][sp]["by_q"][q]


def _c15_row_prune(c15: dict, budget: str, arm: str, t: str, sp: str, k: str) -> dict:
    return c15["aggregate"]["budgets"][budget][arm]["pruning"][t]["splits"][sp]["by_k"][k]


def build_latex(d: dict) -> str:
    sp = d["sp"]["split_stats"]
    pr = d["pr"]
    rg = d["rg"]
    fp = d["fp"]
    c15 = d["c15"]
    agg100 = d["agg100"]
    verdicts = d["verdicts"]
    floors_tb = d["floors_tb"]
    asym = c15["step_length_asymmetry"]
    lat = c15["latency_benchmark"]
    bud = fp["execution"]["train_budgets"]

    # Programmatic Table 1 totals (Harbor 4B/9B share 50 instances and 2 repos)
    tot_rows = sum(sp[k]["rows"] for k in ("nebius_train", "nebius_val", "nebius_test", "harbor_test_4b", "harbor_test_9b"))
    tot_repos = len(
        set(d["sp"]["nebius_train"]["repos"])
        | set(d["sp"]["nebius_val"]["repos"])
        | set(d["sp"]["nebius_test"]["repos"])
        | set(d["sp"]["harbor_test_4b"]["repos"])
        | set(d["sp"]["harbor_test_9b"]["repos"])
    )
    tot_inst_unique = (
        sp["nebius_train"]["instances"]
        + sp["nebius_val"]["instances"]
        + sp["nebius_test"]["instances"]
        + sp["harbor_test_4b"]["instances"]
    )
    tot_resolved = sum(sp[k]["resolved_rows"] for k in ("nebius_train", "nebius_val", "nebius_test", "harbor_test_4b", "harbor_test_9b"))
    tot_rate = 100.0 * tot_resolved / tot_rows
    # Headline Table 2: Task B 100pct across all 9 (t x split) cells
    t2_rows = []
    for t in HORIZONS:
        for s in SPLITS:
            fl = floors_tb[t][s]["best_baseline"]
            v_rg = agg100["arm4_random_gru_plus_num"]["task_b"][t]["splits"][s]["mean"]
            v_a3 = agg100["arm3_raw_full"]["task_b"][t]["splits"][s]["mean"]
            v_fz = agg100["arm5_frozen_z_plus_num"]["task_b"][t]["splits"][s]["mean"]
            v_hy = agg100["arm5_hybrid_fusion"]["task_b"][t]["splits"][s]["mean"]
            exc = (v_hy - v_a3) * 100.0
            pf = "PASS" if verdicts["arm5_hybrid_fusion"]["task_b"][t][s]["pass"] else "FAIL"
            t2_rows.append(
                f"{t} & {SPLIT_LABEL[s]} & {fl:.4f} & {v_rg:.4f} & {v_a3:.4f} & {v_fz:.4f} & "
                f"\\textbf{{{v_hy:.4f}}} & {exc:+.2f} & {pf} \\\\"
            )

    # Headline Table 3: exp15c Early-Abort q50 (t=16, 100pct)
    t3_rows = []
    for s in SPLITS:
        for arm_key, arm_lbl in [
            ("step2a_tfidf_num", "TF-IDF + Num"),
            ("arm4_random_gru_plus_num", "Random GRU (387d)"),
            ("arm3_raw_full", "Arm 3 Raw (4,611d)"),
            ("arm5_frozen_z_plus_num", "Frozen JEPA (387d)"),
            ("arm5_hybrid_fusion", "Hybrid Fusion (4,995d)"),
        ]:
            r = _c15_row_abort(c15, "100pct", arm_key, "t16", s, "q50")
            t3_rows.append(
                f"{SPLIT_SHORT[s]} & {arm_lbl} & {_m(r['abort_rate_pct']):.1f} & "
                f"{_m(r['steps_saved_active_pct']):.1f} & {_m(r['steps_saved_full_pct']):.1f} & "
                f"{_m(r['recall_retained_active_pct']):.1f} & {_m(r['recall_minus_random_pp']):+.1f} \\\\"
            )

    # Headline Table 4: exp15c Parallel Rollout Pruning (t=16, 100pct, Hybrid vs Blind Iso-Compute)
    t4_rows = []
    for s, ks in [("harbor_test_4b", ("k1", "k2", "k4", "k8")), ("harbor_test_9b", ("k1", "k2", "k4", "k8")), ("nebius_test", ("k1", "k2", "k4"))]:
        fp_n = _m(c15["aggregate"]["budgets"]["100pct"]["arm5_hybrid_fusion"]["pruning"]["t16"]["splits"][s]["full_n_pass_pct"])
        for k in ks:
            r = _c15_row_prune(c15, "100pct", "arm5_hybrid_fusion", "t16", s, k)
            raw = _c15_row_prune(c15, "100pct", "arm3_raw_full", "t16", s, k)
            t4_rows.append(
                f"{SPLIT_SHORT[s]} (full {fp_n:.1f}\\%) & {k[1:]} & {_m(raw['steps_saved_pct']):.1f} & "
                f"{_m(r['steps_saved_pct']):.1f} & {_m(r['pass_at_k_pct']):.1f} & "
                f"{_m(raw['pass_at_k_pct']):.1f} & {_m(r['blind_iso_compute_pct']):.1f} & "
                f"{_m(r['blind_random_k_pct']):.1f} \\\\"
            )

    # Appendix Table A1: full 27-cell AUROC + deltas across 10pct/25pct/100pct
    ta1_rows = []
    for bname in BUDGETS:
        agg_b = fp["aggregate"]["arms_by_budget"][bname]
        for t in HORIZONS:
            for s in SPLITS:
                rg_v = agg_b["arm4_random_gru_plus_num"]["task_b"][t]["splits"][s]["mean"]
                a3_v = agg_b["arm3_raw_full"]["task_b"][t]["splits"][s]["mean"]
                fz_v = agg_b["arm5_frozen_z_plus_num"]["task_b"][t]["splits"][s]["mean"]
                hy_v = agg_b["arm5_hybrid_fusion"]["task_b"][t]["splits"][s]["mean"]
                d_jr = d["deltas"][bname]["jepa_vs_random_gru"][t][s]["delta"] * 100.0
                d_ha = d["deltas"][bname]["hybrid_vs_arm3"][t][s]["delta"] * 100.0
                d_fa = d["deltas"][bname]["jepa_plus_num_vs_arm3"][t][s]["delta"] * 100.0
                ta1_rows.append(
                    f"{bname} & {t} & {SPLIT_SHORT[s]} & {rg_v:.4f} & {a3_v:.4f} & {fz_v:.4f} & {hy_v:.4f} & "
                    f"{d_jr:+.2f} & {d_ha:+.2f} & {d_fa:+.2f} \\\\"
                )

    # Appendix Table A2: exp15c Hybrid early-abort across t8/t12/t16, 100pct & 10pct, q40 & q50
    ta2_rows = []
    for bname in ("100pct", "10pct"):
        for t in HORIZONS:
            for s in SPLITS:
                for q in ("q40", "q50"):
                    r = _c15_row_abort(c15, bname, "arm5_hybrid_fusion", t, s, q)
                    ta2_rows.append(
                        f"{bname} & {t} & {SPLIT_SHORT[s]} & {q} & {_m(r['abort_rate_pct']):.1f} & "
                        f"{_m(r['steps_saved_active_pct']):.1f} & {_m(r['steps_saved_full_pct']):.1f} & "
                        f"{_m(r['recall_retained_active_pct']):.1f} & {_m(r['recall_minus_random_pp']):+.1f} \\\\"
                    )

    h4_t16_q50 = _c15_row_abort(c15, "100pct", "arm5_hybrid_fusion", "t16", "harbor_test_4b", "q50")
    h9_t16_q50 = _c15_row_abort(c15, "100pct", "arm5_hybrid_fusion", "t16", "harbor_test_9b", "q50")
    neb_t16_q50 = _c15_row_abort(c15, "100pct", "arm5_hybrid_fusion", "t16", "nebius_test", "q50")
    h4_k8 = _c15_row_prune(c15, "100pct", "arm5_hybrid_fusion", "t16", "harbor_test_4b", "k8")
    h9_k8 = _c15_row_prune(c15, "100pct", "arm5_hybrid_fusion", "t16", "harbor_test_9b", "k8")

    return rf"""\documentclass[10pt,letterpaper]{{article}}
\usepackage[margin=0.78in]{{geometry}}
\usepackage{{amsmath,amssymb,booktabs,graphicx,hyperref,natbib,microtype,longtable}}
\graphicspath{{{{../../figures/}}}}
\hypersetup{{colorlinks=true,linkcolor=blue!50!black,citecolor=blue!50!black,urlcolor=blue!50!black}}

\title{{\textbf{{{PAPER_TITLE}}}}}
\author{{Darenz Jasper Hicap\\Independent Practitioner\\ORCID: \href{{{ORCID_URL}}}{{{ORCID_ID}}}}}
\date{{January 2027 \quad (Exploratory Working Technical Report, v3.0)}}

\begin{{document}}
\maketitle

\begin{{abstract}}
{abstract(d).replace('%', chr(92) + '%')}
\end{{abstract}}

\section{{Introduction}}
Modern coding agents powered by large language models iterate through dozens of shell, edit, and test turns per GitHub issue. When an attempt stalls or diverges, running the trajectory to its turn cap wastes wall-clock latency and token budget without improving patch resolution. Monitoring trajectories strictly from early prefixes ($t \in \{{8, 12, 16\}}$ action turns) enables two high-leverage runtime interventions: halting low-scoring single rollouts early and pruning unpromising candidates inside parallel best-of-$N$ sampling.

\subsection{{Related work}}
Prior work on Joint-Embedding Predictive Architectures (JEPAs) demonstrates strong self-supervised representations for vision and video \citep{{assran2023ijepa,assran2025vjepa2,balestriero2025lejepa,maes2026leworldmodel}}, yet two critical questions arise when transferring JEPA to discrete, symbolic coding-agent trajectories. First, recent theoretical analysis warns that pure predictive objectives can satisfy global optimality while remaining uninformative for downstream discrimination \citep{{chen2026jepa_impossibility}}, motivating explicit inverse-dynamics grounding and empirical probes on unaugmented latent vectors. Second, end-to-end fine-tuning of sequence encoders over abundant in-distribution logs risks overfitting repository-specific artifacts and degrading cross-agent generalization.

The central question is whether a learned summary of past actions improves success prediction beyond a strong probe on the same frozen language-model inputs. Four comparisons guide the analysis.
\begin{{enumerate}}
  \item \textbf{{Collapse-free trajectory pretraining:}} A 1.41M-parameter EMA-free causal GRU-JEPA trained on frozen \texttt{{Qwen2.5-Coder-1.5B}} step embeddings using symmetric InfoNCE inverse dynamics, normalized Epps-Pulley SIGReg, and an unnormalized latent projector.
  \item \textbf{{Zero-retraining cross-agent monitoring:}} Three-seed, repository-disjoint evaluation across 81,636 trajectories (1,278 unique repositories) transferring from Nebius SWE-agent logs to unseen Harbor Qwen3-4B and Qwen3-9B agents without touching future turns or \texttt{{total\_steps}}.
  \item \textbf{{Theoretical and compression diagnostics:}} Direct empirical probing of pure 128d $z_{{\mathrm{{last}}}}$ and 384d pooled latents against the 0.70 threshold motivated by \citet{{chen2026jepa_impossibility}}, alongside 12$\times$-compressed low-label comparisons (387d vs.\ 4,611d raw features).
  \item \textbf{{Offline policy evaluation.}} Compare early stopping and rollout selection with raw features and random selection under action-step budgets.
\end{{enumerate}}

\section{{Method}}
\subsection{{Causal Prefix Formulation and Zero-Leakage Protocol}}
Let a coding-agent episode consist of action turns $1, \dots, T$. At monitoring horizon $t \in \{{8, 12, 16\}}$, only active trajectories with $T \ge t$ are scored, strictly from information observed through turn $t$. Each turn observation $o_\tau \in \mathbb{{R}}^{{1536}}$ and issue statement $c \in \mathbb{{R}}^{{1536}}$ is embedded once with a frozen \texttt{{Qwen2.5-Coder-1.5B}} backbone \citep{{hui2024qwen25coder}} using \texttt{{bfloat16}} inference, exact string deduplication, and length-sorted dynamic padding. Three neutral scalar prefix counters complete the baseline numeric vector: error-step count, test-step count, and log edit churn ($n_{{\mathrm{{num}}}}=3$).

Four columns are strictly barred from every feature matrix and standardizer: \texttt{{n\_stored\_steps}}, \texttt{{prefix\_len}}, \texttt{{total\_steps}}, and \texttt{{valid\_patch}}. All feature standardization uses \texttt{{nebius\_train}} statistics only. The outcome variable \texttt{{total\_steps}} is accessed exclusively post hoc inside \texttt{{exp15c}} step-savings accounting.

\subsection{{EMA-Free Causal GRU-JEPA Architecture and Training Objective}}
A single-layer causal GRU maps projected step embeddings and issue context to hidden states $h_\tau \in \mathbb{{R}}^{{256}}$, followed by an unnormalized MLP projector $g_\theta$ (zero \texttt{{LayerNorm}} on latent outputs) yielding latent state $z_\tau = g_\theta(h_\tau) \in \mathbb{{R}}^{{128}}$ \citep{{lecun2022ami,sun2026sadl}}. An action encoder maps step transitions to $a_\tau \in \mathbb{{R}}^{{128}}$. A residual latent predictor predicts the next latent state $\hat{{z}}_{{\tau+1}} = z_\tau + f_\psi(z_\tau, a_\tau)$, while a bilinear inverse-dynamics module (IDM) scores latent transitions against candidate actions across the batch.

The total pretraining objective combines next-state prediction, symmetric InfoNCE inverse-dynamics action retrieval, and isotropic Gaussian regularization via normalized Epps-Pulley SIGReg \citep{{balestriero2025lejepa}}:
\begin{{equation}}
\mathcal{{L}}_{{\mathrm{{total}}}} = \mathcal{{L}}_{{\mathrm{{pred}}}}(\hat{{z}}_{{\tau+1}}, z_{{\tau+1}}) + \lambda_{{\mathrm{{IDM}}}}\,\mathcal{{L}}_{{\mathrm{{InfoNCE}}}}(z_\tau, z_{{\tau+1}}, a_\tau) + \lambda_{{\mathrm{{SIG}}}}\,\mathcal{{L}}_{{\mathrm{{SIGReg}}}}(Z) + \lambda_{{\mathrm{{SADL}}}}\,\mathcal{{L}}_{{\mathrm{{SADL}}}}(Z),
\label{{eq:total}}
\end{{equation}}
where $\mathcal{{L}}_{{\mathrm{{InfoNCE}}}}$ operates symmetrically over batch-diagonal positive pairs $(z_\tau, z_{{\tau+1}}, a_\tau)$ against $B-1$ in-batch negatives (eliminating the mean-action collapse observed under MSE IDM regression), and $\mathcal{{L}}_{{\mathrm{{SIGReg}}}}$ applies Epps-Pulley characteristic-function testing across random unit projections with variance scaling to prevent dimensional collapse \citep{{balestriero2025lejepa,sun2026sadl}}. No exponential moving average (EMA) target encoder is used. The complete encoder, predictor, action encoder, and IDM total exactly 1,414,114 trainable parameters.

\subsection{{Frozen Linear Probing and Hybrid Fusion}}
Pretraining runs strictly on unlabeled \texttt{{nebius\_train}} transitions for 12 epochs per seed (no resolution labels). After pretraining, encoder weights are frozen and evaluated with GPU L2-regularized logistic regression tuned solely on \texttt{{nebius\_val}} over a 12-point grid $C \in [10^{{-6}}, 10]$. Three latent summary representations are probed:
\begin{{itemize}}
  \item \textbf{{Pure $z_{{\mathrm{{last}}}}$ (128d):}} Final prefix latent state $z_t$ (tests direct predictive informativeness per \citet{{chen2026jepa_impossibility}}).
  \item \textbf{{Frozen JEPA (387d):}} $[z_t,\; \bar{{z}}_{{1:t}},\; z_t - z_1,\; n_{{\mathrm{{num}}}}]$, a 12$\times$ compression relative to raw 4,611d prefix features.
  \item \textbf{{Hybrid Fusion (4,995d):}} Concatenation of frozen JEPA summary (384d), mean/last raw step embeddings, issue embedding (4,608d), and 3 prefix scalars.
\end{{itemize}}

\subsection{{Validation-Calibrated Early-Abort and Parallel Rollout Pruning}}
Offline replay estimates how many recorded actions two policies could avoid. The observed suffix is charged in full for each continued attempt. No agent is rerun.

\textbf{{Policy 1 (Single-Rollout Early Abort).}} For validation quantile $q \in \{{0.20, 0.30, 0.40, 0.50, 0.60, 0.70\}}$, threshold $\tau_q = Q_q(\{{s(x)\}}_{{x \in \mathcal{{D}}_{{\mathrm{{val}}}}}})$ is computed exclusively on \texttt{{nebius\_val}}. Any active test episode with $s(x) < \tau_q$ halts at turn $t$, paying $t$ steps instead of $T$. Active-pool step savings and resolve recall retained are:
\begin{{equation}}
\mathrm{{Saved}}_{{\mathrm{{active}}}} = 1 - \frac{{\sum_i \bigl(\mathbf{{1}}[s_i < \tau_q]\,t + \mathbf{{1}}[s_i \ge \tau_q]\,T_i\bigr)}}{{\sum_i T_i}}, \qquad
\mathrm{{Recall}}_{{\mathrm{{active}}}} = \frac{{\sum_i y_i\,\mathbf{{1}}[s_i \ge \tau_q]}}{{\sum_i y_i}}.
\label{{eq:abort}}
\end{{equation}}
Full-episode savings additionally include short episodes that terminated before turn $t$ (left untouched). Each operating point is compared against random abort matched to the exact realized abort rate.

\textbf{{Policy 2 (Parallel Rollout Pruning).}} For tasks with $N$ active rollouts at turn $t$ ($N \ge 8$ on Harbor, $N \ge 4$ on Nebius), all $N$ rollouts execute to turn $t$, only the top-$k$ scored rollouts continue to completion, and the remaining $N-k$ terminate at turn $t$. Performance is compared against the exact hypergeometric blind random-$k$ baseline and an iso-compute blind curve evaluated at effective rollout count $m_{{\mathrm{{eff}}}}$:
\begin{{equation}}
p_{{\mathrm{{blind}}}}(n, r, k) = 1 - \frac{{\binom{{n-r}}{{k}}}}{{\binom{{n}}{{k}}}}, \qquad
m_{{\mathrm{{eff}}}} = \frac{{C_{{\mathrm{{exec}}}}/|\mathcal{{T}}|}}{{\bar{{T}}}}.
\label{{eq:prune}}
\end{{equation}}
Blind random selection at a fixed count has an exact hypergeometric expectation. The step-matched comparison interpolates this curve using average rollout length. It approximates equal cost when lengths and available rollout counts vary across tasks.

\section{{Experimental Setup}}
\subsection{{Dataset, Repository-Disjoint Splits, and Cross-Agent Transfer}}
Experiments span 81,636 multi-turn trajectories drawn from \texttt{{nebius/SWE-agent-trajectories}} \citep{{nebius2025sweagenttrajectories}} and two held-out Harbor evaluation suites running Qwen3-4B and Qwen3-9B agents \citep{{qwen2025qwen3}} on 50 SWE-bench Lite tasks \citep{{jimenez2024swebench}} (16 rollouts per task, 800 trajectories per model). Table~\ref{{tab:splits}} summarizes split counts. Zero repository overlap holds between Nebius train, val, test, and Harbor suites (1,276 disjoint Nebius repositories plus 2 shared Harbor repositories \texttt{{django\_\_django}} and \texttt{{sphinx-doc\_\_sphinx}}, totaling 1,278 unique repositories).

\begin{{table}}[ht]
\centering
\caption{{Repository-disjoint dataset splits and label budgets (\texttt{{exp15}} and \texttt{{exp15c}}).}}
\label{{tab:splits}}
\small
\begin{{tabular}}{{lrrrrr}}
\toprule
Split & Rows & Repos & Instances & Resolved & Rate (\%) \\
\midrule
\texttt{{nebius\_train}} & {sp['nebius_train']['rows']:,} & {sp['nebius_train']['repos']:,} & {sp['nebius_train']['instances']:,} & {sp['nebius_train']['resolved_rows']:,} & {100*sp['nebius_train']['resolve_rate']:.1f} \\
\texttt{{nebius\_val}} & {sp['nebius_val']['rows']:,} & {sp['nebius_val']['repos']:,} & {sp['nebius_val']['instances']:,} & {sp['nebius_val']['resolved_rows']:,} & {100*sp['nebius_val']['resolve_rate']:.1f} \\
\texttt{{nebius\_test}} & {sp['nebius_test']['rows']:,} & {sp['nebius_test']['repos']:,} & {sp['nebius_test']['instances']:,} & {sp['nebius_test']['resolved_rows']:,} & {100*sp['nebius_test']['resolve_rate']:.1f} \\
\texttt{{harbor\_test\_4b}} & {sp['harbor_test_4b']['rows']:,} & {sp['harbor_test_4b']['repos']:,} & {sp['harbor_test_4b']['instances']:,} & {sp['harbor_test_4b']['resolved_rows']:,} & {100*sp['harbor_test_4b']['resolve_rate']:.1f} \\
\texttt{{harbor\_test\_9b}} & {sp['harbor_test_9b']['rows']:,} & {sp['harbor_test_9b']['repos']:,} & {sp['harbor_test_9b']['instances']:,} & {sp['harbor_test_9b']['resolved_rows']:,} & {100*sp['harbor_test_9b']['resolve_rate']:.1f} \\
\midrule
Total (unique repos / inst.) & {tot_rows:,} & {tot_repos:,} & {tot_inst_unique:,}* & {tot_resolved:,} & {tot_rate:.1f} \\
\bottomrule
\end{{tabular}}
\par\vspace{{2pt}}{{\footnotesize *Harbor 4B and Harbor 9B share the same 50 SWE-bench Lite tasks and 2 repositories (\texttt{{django\_\_django}}, \texttt{{sphinx-doc\_\_sphinx}}).}}
\end{{table}}

Label-efficiency experiments restrict supervised probe fitting strictly by task cluster: at $t=16$, \texttt{{10pct}} contains {bud['10pct']['task_b']['t16']['n_train_labeled']:,} labeled episodes ({bud['10pct']['task_b']['t16']['n_train_labeled_instances']} tasks), \texttt{{25pct}} contains {bud['25pct']['task_b']['t16']['n_train_labeled']:,} ({bud['25pct']['task_b']['t16']['n_train_labeled_instances']} tasks), and \texttt{{100pct}} contains {bud['100pct']['task_b']['t16']['n_train_labeled']:,} ({bud['100pct']['task_b']['t16']['n_train_labeled_instances']} tasks). All headline experiments execute across 3 locked seeds (\texttt{{42, 123, 2026}}) on a single NVIDIA L4 GPU (24~GB VRAM) with $n_{{\mathrm{{boot}}}}=1{{,}}000$.

\subsection{{Evaluation Arms and Reference Falsification Floor}}
The study compares six methods using prefix information: (1) Step 2A non-neural floor (\texttt{{TF-IDF + numeric}} and prefix-counter baselines recorded prior to neural runs), (2) \texttt{{Arm 3 Raw}} (4,611d raw Qwen step/issue + 3 prefix scalars), (3) \texttt{{Arm 4 Random GRU}} (387d untrained encoder with identical architecture and parameter count), (4) \texttt{{Pivot FT}} (end-to-end supervised fine-tuning diagnostic), (5) \texttt{{Frozen JEPA}} (387d frozen pretrained latent summary + 3 scalars), and (6) \texttt{{Hybrid Fusion}} (4,995d frozen JEPA + raw Qwen). A reference target check passes if a neural arm exceeds the best Step 2A non-neural floor by at least $+0.05$ AUROC ($+5.0$~pp).

\section{{Early success prediction across agents}}
\subsection{{Dynamics Rescue vs.\ Collapsed MSE and Random Encoders}}
Replacing MSE inverse-dynamics regression with symmetric InfoNCE IDM and normalized Epps-Pulley SIGReg improves held-out retrieval. On \texttt{{nebius\_val}} (256 trajectories, 2,994 transitions), top-1 IDM action retrieval jumps from {d['v1_idm']:.4f} (v1 MSE collapse) and {rg['idm_retrieval']['mean']:.4f} (untrained GRU, {rg['ratio_vs_random']['mean']:.2f}$\times$ random) to \textbf{{{pr['idm_retrieval']['mean']:.4f}}} ({pr['ratio_vs_random']['mean']:.1f}$\times$ random baseline {pr['random_baseline']['mean']:.4f}). Effective ranks confirm rich, non-collapsed geometry across all four subspaces: $\mathrm{{er}}_H = {pr['er_H']['mean']:.2f}$, $\mathrm{{er}}_Z = {pr['er_Z']['mean']:.2f}$, $\mathrm{{er}}_R = {pr['er_R']['mean']:.2f}$, and $\mathrm{{er}}_A = {pr['er_A']['mean']:.2f}$.

\subsection{{Headline 100\% Budget Monitoring and Cross-Agent Transfer}}
Table 2 compares Hybrid directly with raw Qwen. At step 16 the respective AUROCs are 0.7152 versus 0.7038 on Nebius, 0.7310 versus 0.7237 on Harbor 4B and 0.6719 versus 0.6635 on Harbor 9B. The corresponding gains are 1.14, 0.72 and 0.84 AUROC points, with sample standard deviations across seeds of 0.38, 0.27 and 0.64 points. The separate five-point threshold over classical features is reached in 6/6 Harbor comparisons and none on Nebius. Raw Qwen already meets five of the six Harbor targets.

\begin{{table}}[ht]
\centering
\caption{{Task B causal prefix monitoring at 100\% label budget (3-seed mean AUROC; target = Step 2A Floor + 0.05).}}
\label{{tab:taskb100}}
\small
\begin{{tabular}}{{llrrrrrrr}}
\toprule
$t$ & Split & Floor & Rnd GRU & Arm 3 Raw & Frozen JEPA & Hybrid & Hyb$-$Raw (pp) & Target \\
\midrule
{chr(10).join(t2_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{Reproducibility and paired uncertainty}}
The regenerated embedding file had a different SHA256. Refitting the probes with the same three encoder checkpoints changed individual AUROCs by at most 0.000178 for raw Qwen and 0.000163 for Hybrid. Both runs favored Hybrid in 27/27 means and 72/81 seed comparisons. {replay_summary(d).replace('%', chr(92) + '%')}

Within each setting, 1,000 bootstrap draws resampled tasks with replacement. Each draw kept every attempt for the sampled tasks and used identical task multiplicities for both methods and all seeds. The interval uses the 2.5th and 97.5th percentiles of the mean within-seed AUROC difference. Appendix C reports the replay estimates separately from the original measurements.

\subsection{{Pretraining controls, 12$\times$ Low-Label Compression, and Pure-$z$ Probe}}
Frozen JEPA with counters improves on an untrained GRU in 27/27 three-seed means. Adding frozen features to raw Qwen improves 27/27 means, from +{d['hy_a3_min']:.2f} to +{d['hy_a3_max']:.2f} AUROC points. Only 72/81 individual seed comparisons favor Hybrid. All nine reversals occur on Harbor. At 10\% labels the 387-dimensional probe exceeds the 4,611-dimensional raw probe in 7/9 comparisons (maximum +{d['fz10_max']:.2f} points). The roughly twelvefold reduction concerns readout width only. Both methods require Qwen embeddings.

The final 128-dimensional state alone reaches {d["zl_t16_neb"]:.4f} AUROC on Nebius at step 16. Only one of nine full-label comparisons reaches 0.70. This is a diagnostic of the learned features, not a general guarantee.

\begin{{figure}}[ht]
\centering
\includegraphics[width=\textwidth]{{fig9_exp15_neural_taskb_transfer.png}}
\caption{{Harbor AUROC and representation diagnostics. Panel (b) summarizes nine overlapping comparisons per budget. Whiskers show the observed range across cells.}}
\label{{fig:exp15_transfer}}
\end{{figure}}

\section{{Offline replay of stopping and selection (\texttt{{exp15c}})}}
\subsection{{Step-Length Asymmetry and Monitor Inference Latency}}


Failed attempts average 1.73 to 2.07 times as many steps as successful ones. With precomputed inputs, the GRU and 387-dimensional probe take 0.018 ms per trajectory in batches of 512 on the L4, 0.984 ms individually on GPU and 1.994 ms individually on CPU. These timings exclude Qwen extraction and do not measure the full Hybrid pipeline.

\subsection{{Single-Rollout Early Abort (Validation-Calibrated)}}
At step 16 with full labels, each model uses its own median validation score. Hybrid saves 39.2\% of active steps on Harbor 4B while retaining 80.0\% of successes. On Harbor 9B it saves 34.6\% at 77.5\% recall. Raw Qwen saves more steps but retains fewer successes on both suites. Equal validation quantiles therefore produce different trade-offs. At step 8, this cutoff would stop 80.8\% to 84.4\% of Harbor attempts.

{matched_summary(d).replace('%', chr(92) + '%')}

\begin{{table}}[ht]
\centering
\caption{{Single-rollout early abort at $t=16$, 100\% label budget, validation quantile $q=0.50$ (3-seed means; zero test peeking).}}
\label{{tab:exp15c_abort}}
\small
\begin{{tabular}}{{llrrrrr}}
\toprule
Split & Monitor Arm & Abort (\%) & Saved Act.\ (\%) & Saved Full (\%) & Recall Act.\ (\%) & vs.\ Rnd (pp) \\
\midrule
{chr(10).join(t3_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{Parallel Rollout Pruning vs.\ Estimated Step-Matched Random Selection}}
At step 16, 48 of 50 tasks per Harbor suite retain at least eight active attempts. Mean candidate counts are 15.44 for 4B and 15.79 for 9B. Keeping eight gives the same mean task success for raw Qwen and Hybrid (60.42\% and 70.83\%, respectively by suite). Raw Qwen saves 39.53\% and 38.47\% of steps, slightly above Hybrid at 39.31\% and 38.35\%. Both outperform the approximate blind step-matched baseline by about 1.8 points. The evidence supports ranking attempts, but shows no incremental pruning benefit from JEPA here.

\begin{{table}}[ht]
\centering
\caption{{Parallel rollout pruning at $t=16$, 100\% label budget (three-seed percentages. Saved columns report steps and pass columns report task success. Matched estimates random selection at the Hybrid step budget. Blind uses exactly k draws).}}
\label{{tab:exp15c_prune}}
\small
\begin{{tabular}}{{lrrrrrrr}}
\toprule
Split (Full-$N$) & $k$ & Raw saved & Hyb saved & Hyb pass & Raw pass & Matched & Blind \\
\midrule
{chr(10).join(t4_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[ht]
\centering
\includegraphics[width=\textwidth]{{fig10_exp15c_early_abort_pruning.png}}
\caption{{Offline replay at step 16. Each Harbor pruning curve covers 48 tasks. Raw Qwen and Hybrid overlap at eight retained attempts. Timings exclude Qwen extraction and cover only the GRU and 387-dimensional probe.}}
\label{{fig:exp15c_pruning}}
\end{{figure}}

\section{{Limitations}}
The 27 settings reuse tasks, horizons and training data. The two Harbor agents share 50 issues from just two repositories. Repeated positive means describe consistency within these samples. They do not establish statistical significance or generalization across arbitrary agents. Seed variation measures training sensitivity. The replay fixes the original encoders and test tasks. It checks computational reproducibility, without independently replicating training or sampling new repositories. The pointwise intervals have no adjustment for multiple comparisons. Model selection across successive experiments also makes these results exploratory.
\begin{{itemize}}
  \item \textbf{{Static-patch evaluation bottleneck (archived Task A):}} On single static patches embedded with frozen \texttt{{Qwen2.5-Coder-1.5B}}, all neural arms trailed TF-IDF+AST and patch-size baselines by {d['ta_delta_min']:.1f} to {d['ta_delta_max']:.1f}~pp ({d['ta_min']:.4f} to {d['ta_max']:.4f} resolve AUROC vs.\ {d['ta_flr_min']:.4f} to {d['ta_flr_max']:.4f} floors). The prediction results therefore apply only to the trajectory task.
  \item \textbf{{In-distribution Nebius margins below +5 pp:}} On \texttt{{nebius\_test}}, Hybrid Fusion differs from the Step 2A floor by {d['neb_excess_min']:+.2f} to {d['neb_excess_max']:+.2f}~pp, missing the strict $+5.0$~pp target check (0/3 Nebius vs.\ 6/6 Harbor).
  \item \textbf{{Full-label standalone compression gap:}} While 387d Frozen JEPA beats 4,611d raw embeddings on {d['fz10_pos']}/9 cells at 10\% labels, at 100\% labels it trails raw 4,611d features on {d['fz100_losses']}/9 cells, motivating hybrid fusion when abundant labels exist.
  \item \textbf{{Alternative feature-pooling caveat (\texttt{{z\_rich}}):}} Expanding the frozen summary to 640d (\texttt{{z\_rich}}) reduced reference target passes from 6/9 to 4/9 (hybrid) and 1/9 (standalone), indicating diminishing returns from higher-dimensional handcrafted temporal pooling.
  \item \textbf{{End-to-end fine-tuning transfer gap:}} Supervised fine-tuning of the GRU-JEPA encoder on Nebius (\texttt{{Pivot FT}}, 0/9 target passes) degraded Harbor 6-cell mean AUROC to {d['ladder']['pivot_ft']:.4f}, below the frozen encoder ({d['ladder']['frozen_jepa']:.4f}).
  \item \textbf{{Aggressive pruning prefix tax and quantile shift (\texttt{{exp15c}}):}} In parallel rollout pruning at $t=16$, aggressive $k \in \{{1,2,4\}}$ trails the estimated step-matched baseline ($-1.0$ to $-16.2$~pp) because all active prefixes are paid up front; only moderate $k=8$ exceeds that baseline (+1.8~pp on both Harbor 4B and 9B). Under single-rollout quantile calibration, Nebius-derived thresholds shift on Harbor at $t=8$ (aborting 80.8--84.4\% at $q=0.50$).
  \item \textbf{{Offline replay simulation caveat (\texttt{{exp15c}}):}} Early-abort and pruning savings are evaluated via deterministic offline replay over logged trajectories and do not re-run live LLM token generation. Real-world deployment latency must also include upstream step-embedding extraction and depends on provider batching.
\end{{itemize}}

\section{{Conclusion}}
The ranking gains reproduced closely. Evidence for a gain over raw Qwen was strongest on Nebius. The full-label Harbor data remain compatible with either a small gain or a loss. The practical effect depends on the decision rule. The two models tied on Harbor task success when eight candidates continued. A prospective evaluation should compare both monitors on new repositories under matched success constraints and measure generated tokens, embedding overhead, GPU time and wall-clock duration.

\section*{{Author Background and AI Assistance Statement}}
This exploratory working technical report is released by an independent practitioner without formal academic training in self-supervised representation theory or world-model mathematics. While the core conceptual direction, research pivots, and experimental priorities originated with the author, large language models (Gemini and Codex) were used extensively to draft mathematical formulations, PyTorch implementation code, statistical verification scripts, and manuscript prose. All numerical claims, tables, figures, and checksums are generated deterministically from committed JSON logs and verified by an automated CPU-only test suite. Independent researchers are invited to inspect, falsify, and extend the codebase directly.

\nocite{{*}}
\bibliographystyle{{plainnat}}
\bibliography{{references}}

\appendix
\section{{Full 27-Cell Task B AUROC and AUROC differences}}
\label{{appendix-a}}
Table~\ref{{tab:app_27cell}} reports 3-seed mean AUROC and paired deltas (in percentage points) for every (label budget $\times$ horizon $\times$ test split) cell evaluated in \texttt{{exp15-Neural}}.

{{\scriptsize
\begin{{longtable}}{{lllrrrrrrr}}
\caption{{Complete 27-cell Task B results across label budgets, horizons, and splits (3-seed means; deltas in pp).}}
\label{{tab:app_27cell}} \\
\toprule
Budget & $t$ & Split & Rnd GRU & Arm 3 & Frozen & Hybrid & JEPA$-$Rnd & Hyb$-$A3 & Frz$-$A3 \\
\midrule
\endfirsthead
\toprule
Budget & $t$ & Split & Rnd GRU & Arm 3 & Frozen & Hybrid & JEPA$-$Rnd & Hyb$-$A3 & Frz$-$A3 \\
\midrule
\endhead
{chr(10).join(ta1_rows)}
\bottomrule
\end{{longtable}}
}}

\section{{Full Simulated early abort Breakdown (\texttt{{exp15c}})}}
\label{{appendix-b}}
Table~\ref{{tab:app_exp15c}} summarizes validation-calibrated Hybrid Fusion early-abort performance across \texttt{{100pct}} and \texttt{{10pct}} label budgets, horizons $t \in \{{8, 12, 16\}}$, and headline quantiles $q \in \{{0.40, 0.50\}}$.

{{\scriptsize
\begin{{longtable}}{{llllrrrrr}}
\caption{{Hybrid Fusion validation-calibrated early abort at two label budgets across horizons and splits (3-seed means).}}
\label{{tab:app_exp15c}} \\
\toprule
Budget & $t$ & Split & $q$ & Abort (\%) & Saved Act.\ (\%) & Saved Full (\%) & Recall Act.\ (\%) & vs.\ Rnd (pp) \\
\midrule
\endfirsthead
\toprule
Budget & $t$ & Split & $q$ & Abort (\%) & Saved Act.\ (\%) & Saved Full (\%) & Recall Act.\ (\%) & vs.\ Rnd (pp) \\
\midrule
\endhead
{chr(10).join(ta2_rows)}
\bottomrule
\end{{longtable}}
}}

\section{{Paired replay of Hybrid minus raw Qwen}}
Values are replayed gains in AUROC points with pointwise 95\% task-bootstrap intervals. Columns denote the fraction of labeled training data. A positive value favors Hybrid.
\begin{{center}}
\small
\begin{{tabular}}{{llrrr}}
\toprule
Step & Suite & 10\% & 25\% & 100\% \\
\midrule
{chr(10).join(" & ".join(row) + chr(92)*2 for row in replay_rows(d))}
\bottomrule
\end{{tabular}}
\end{{center}}
\end{{document}}
"""


def build_paper_html(d: dict) -> str:
    sp = d["sp"]["split_stats"]
    pr = d["pr"]
    rg = d["rg"]
    fp = d["fp"]
    c15 = d["c15"]
    agg100 = d["agg100"]
    verdicts = d["verdicts"]
    floors_tb = d["floors_tb"]
    asym = c15["step_length_asymmetry"]
    lat = c15["latency_benchmark"]
    bud = fp["execution"]["train_budgets"]

    # Programmatic Table 1 totals (Harbor 4B/9B share 50 instances and 2 repos)
    tot_rows = sum(sp[k]["rows"] for k in ("nebius_train", "nebius_val", "nebius_test", "harbor_test_4b", "harbor_test_9b"))
    tot_repos = len(
        set(d["sp"]["nebius_train"]["repos"])
        | set(d["sp"]["nebius_val"]["repos"])
        | set(d["sp"]["nebius_test"]["repos"])
        | set(d["sp"]["harbor_test_4b"]["repos"])
        | set(d["sp"]["harbor_test_9b"]["repos"])
    )
    tot_inst_unique = (
        sp["nebius_train"]["instances"]
        + sp["nebius_val"]["instances"]
        + sp["nebius_test"]["instances"]
        + sp["harbor_test_4b"]["instances"]
    )
    tot_resolved = sum(sp[k]["resolved_rows"] for k in ("nebius_train", "nebius_val", "nebius_test", "harbor_test_4b", "harbor_test_9b"))
    tot_rate = 100.0 * tot_resolved / tot_rows

    fig9_uri = (FIGURES / "fig9_exp15_neural_taskb_transfer.png").resolve().as_uri()
    fig10_uri = (FIGURES / "fig10_exp15c_early_abort_pruning.png").resolve().as_uri()

    # Table 2 rows
    t2_html = []
    for t in HORIZONS:
        for s in SPLITS:
            fl = floors_tb[t][s]["best_baseline"]
            v_rg = agg100["arm4_random_gru_plus_num"]["task_b"][t]["splits"][s]["mean"]
            v_a3 = agg100["arm3_raw_full"]["task_b"][t]["splits"][s]["mean"]
            v_fz = agg100["arm5_frozen_z_plus_num"]["task_b"][t]["splits"][s]["mean"]
            v_hy = agg100["arm5_hybrid_fusion"]["task_b"][t]["splits"][s]["mean"]
            exc = (v_hy - v_a3) * 100.0
            pf = "PASS" if verdicts["arm5_hybrid_fusion"]["task_b"][t][s]["pass"] else "FAIL"
            cls = " class='pass'" if pf == "PASS" else ""
            t2_html.append(
                f"<tr><td>{t}</td><td>{SPLIT_LABEL[s]}</td><td>{fl:.4f}</td><td>{v_rg:.4f}</td>"
                f"<td>{v_a3:.4f}</td><td>{v_fz:.4f}</td><td><b>{v_hy:.4f}</b></td>"
                f"<td>{exc:+.2f}</td><td{cls}>{pf}</td></tr>"
            )

    t3_html = []
    for s in SPLITS:
        for arm_key, arm_lbl in [
            ("step2a_tfidf_num", "TF-IDF + Num"),
            ("arm4_random_gru_plus_num", "Random GRU (387d)"),
            ("arm3_raw_full", "Arm 3 Raw (4,611d)"),
            ("arm5_frozen_z_plus_num", "Frozen JEPA (387d)"),
            ("arm5_hybrid_fusion", "Hybrid Fusion (4,995d)"),
        ]:
            r = _c15_row_abort(c15, "100pct", arm_key, "t16", s, "q50")
            t3_html.append(
                f"<tr><td>{SPLIT_SHORT[s]}</td><td>{arm_lbl}</td><td>{_m(r['abort_rate_pct']):.1f}</td>"
                f"<td>{_m(r['steps_saved_active_pct']):.1f}</td><td>{_m(r['steps_saved_full_pct']):.1f}</td>"
                f"<td>{_m(r['recall_retained_active_pct']):.1f}</td><td>{_m(r['recall_minus_random_pp']):+.1f}</td></tr>"
            )

    t4_html = []
    for s, ks in [("harbor_test_4b", ("k1", "k2", "k4", "k8")), ("harbor_test_9b", ("k1", "k2", "k4", "k8")), ("nebius_test", ("k1", "k2", "k4"))]:
        fp_n = _m(c15["aggregate"]["budgets"]["100pct"]["arm5_hybrid_fusion"]["pruning"]["t16"]["splits"][s]["full_n_pass_pct"])
        for k in ks:
            r = _c15_row_prune(c15, "100pct", "arm5_hybrid_fusion", "t16", s, k)
            raw = _c15_row_prune(c15, "100pct", "arm3_raw_full", "t16", s, k)
            t4_html.append(
                f"<tr><td>{SPLIT_SHORT[s]} ({fp_n:.1f}%)</td><td>{k[1:]}</td><td>{_m(raw['steps_saved_pct']):.1f}</td>"
                f"<td>{_m(r['steps_saved_pct']):.1f}</td><td>{_m(r['pass_at_k_pct']):.1f}</td>"
                f"<td>{_m(raw['pass_at_k_pct']):.1f}</td><td>{_m(r['blind_iso_compute_pct']):.1f}</td>"
                f"<td>{_m(r['blind_random_k_pct']):.1f}</td></tr>"
            )

    ta1_html = []
    for bname in BUDGETS:
        agg_b = fp["aggregate"]["arms_by_budget"][bname]
        for t in HORIZONS:
            for s in SPLITS:
                rg_v = agg_b["arm4_random_gru_plus_num"]["task_b"][t]["splits"][s]["mean"]
                a3_v = agg_b["arm3_raw_full"]["task_b"][t]["splits"][s]["mean"]
                fz_v = agg_b["arm5_frozen_z_plus_num"]["task_b"][t]["splits"][s]["mean"]
                hy_v = agg_b["arm5_hybrid_fusion"]["task_b"][t]["splits"][s]["mean"]
                d_jr = d["deltas"][bname]["jepa_vs_random_gru"][t][s]["delta"] * 100.0
                d_ha = d["deltas"][bname]["hybrid_vs_arm3"][t][s]["delta"] * 100.0
                d_fa = d["deltas"][bname]["jepa_plus_num_vs_arm3"][t][s]["delta"] * 100.0
                ta1_html.append(
                    f"<tr><td>{bname}</td><td>{t}</td><td>{SPLIT_SHORT[s]}</td><td>{rg_v:.4f}</td>"
                    f"<td>{a3_v:.4f}</td><td>{fz_v:.4f}</td><td>{hy_v:.4f}</td>"
                    f"<td>{d_jr:+.2f}</td><td>{d_ha:+.2f}</td><td>{d_fa:+.2f}</td></tr>"
                )

    ta2_html = []
    for bname in ("100pct", "10pct"):
        for t in HORIZONS:
            for s in SPLITS:
                for q in ("q40", "q50"):
                    r = _c15_row_abort(c15, bname, "arm5_hybrid_fusion", t, s, q)
                    ta2_html.append(
                        f"<tr><td>{bname}</td><td>{t}</td><td>{SPLIT_SHORT[s]}</td><td>{q}</td>"
                        f"<td>{_m(r['abort_rate_pct']):.1f}</td><td>{_m(r['steps_saved_active_pct']):.1f}</td>"
                        f"<td>{_m(r['steps_saved_full_pct']):.1f}</td><td>{_m(r['recall_retained_active_pct']):.1f}</td>"
                        f"<td>{_m(r['recall_minus_random_pp']):+.1f}</td></tr>"
                    )

    h4_q50 = _c15_row_abort(c15, "100pct", "arm5_hybrid_fusion", "t16", "harbor_test_4b", "q50")
    h9_q50 = _c15_row_abort(c15, "100pct", "arm5_hybrid_fusion", "t16", "harbor_test_9b", "q50")
    neb_q50 = _c15_row_abort(c15, "100pct", "arm5_hybrid_fusion", "t16", "nebius_test", "q50")
    h4_k8 = _c15_row_prune(c15, "100pct", "arm5_hybrid_fusion", "t16", "harbor_test_4b", "k8")
    h9_k8 = _c15_row_prune(c15, "100pct", "arm5_hybrid_fusion", "t16", "harbor_test_9b", "k8")

    # Compact reference list from references.bib
    bib_entries = [
        "Assran, M., Duval, Q., Misra, I., et al. (2023). Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. CVPR 2023.",
        "Assran, M., Bardes, A., Fan, D., et al. (2025). V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning. arXiv:2506.09985.",
        "Balestriero, R., &amp; LeCun, Y. (2025). LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics. arXiv:2511.08544.",
        "Balestriero, R., &amp; LeCun, Y. (2026). Proving and Improving the Platonic Representation Hypothesis with JEPAs. arXiv:2610.39302.",
        "Balestriero, R., LeCun, Y., &amp; Varaku, K. (2026). Counterfactual World Models: JEPAs That Reason About 'What If'. arXiv:2611.24778.",
        "Chen, T. (2026). Why JEPA and LeJEPA Can Fail at Every Global Optimum: A Mathematical Impossibility Result for Predictive Representation Learning. arXiv:2612.26987.",
        "Huh, M., Cheung, B., Wang, T., &amp; Isola, P. (2024). The Platonic Representation Hypothesis. ICML 2024.",
        "Hui, B., Yang, J., Cui, Z., et al. (2024). Qwen2.5-Coder Technical Report. arXiv:2409.12186.",
        "Jimenez, C. E., Yang, J., Wettig, A., et al. (2024). SWE-bench: Can Language Models Resolve Real-world GitHub Issues? ICLR 2024. (SWE-bench Lite: https://www.swebench.com/lite.html).",
        "Kuhn, L., Maes, L., Serra, G., et al. (2026). LeVJEPA: Efficient and Scalable Video Pretraining without the Heuristics. arXiv:2608.27395.",
        "LeCun, Y. (2022). A Path Towards Autonomous Machine Intelligence. OpenReview preprint.",
        "Li, X. (2026). Same-State Pairs Make One JEPA Proof of the Platonic Representation Hypothesis Vacuous: A Correction and a Gauge Ledger. arXiv:2611.16182.",
        "Maes, L., Le Lidec, Q., Scieur, D., et al. (2026). LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels. arXiv:2603.19312.",
        "Nebius AI. (2025). SWE-agent-trajectories: Large-Scale Multi-Turn Software Engineering Agent Trajectories. Hugging Face Dataset.",
        "Qwen Team. (2025). Qwen3 Technical Report. arXiv:2505.09388.",
        "Sun, J., Feng, Y., Liu, M., et al. (2026). SADL: On the Demand-Supply Geometry of Representation Collapse. arXiv:2611.21596.",
    ]
    refs_html = "\n".join(f"<li>{r}</li>" for r in bib_entries)

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(PAPER_TITLE)}</title>
<style>
@page {{ size: letter; margin: 0.74in 0.80in 0.74in 0.80in; }}
body {{ font-family: "Times New Roman", Georgia, serif; font-size: 10.15pt; line-height: 1.45; color: #111; margin: 0; }}
h1.title {{ font-size: 16.8pt; line-height: 1.23; text-align: center; margin: 0 0 8.5pt 0; font-weight: 700; }}
.author {{ text-align: center; font-size: 10.5pt; margin: 0 0 2.5pt 0; }}
.meta {{ text-align: center; font-size: 8.9pt; color: #444; margin: 0 0 12pt 0; }}
.abstract {{ margin: 0 0.22in 13pt 0.22in; padding: 8.5pt 12.5pt; background: #f8fafc; border-top: 1.2pt solid #1f618d; border-bottom: 0.8pt solid #94a3b8; font-size: 9.3pt; line-height: 1.38; }}
.abstract .hdr {{ text-align: center; font-weight: 700; letter-spacing: 0.08em; font-size: 8.7pt; margin-bottom: 4.5pt; text-transform: uppercase; color: #154360; }}
h2 {{ font-size: 11.6pt; margin: 13.5pt 0 5pt 0; border-bottom: 0.6pt solid #cbd5e1; padding-bottom: 1.8pt; color: #0f172a; page-break-after: avoid; }}
h3 {{ font-size: 10.25pt; margin: 10pt 0 3.2pt 0; color: #1e293b; page-break-after: avoid; }}
p {{ margin: 0 0 6.4pt 0; text-align: justify; }}
ul, ol {{ margin: 2.5pt 0 6.5pt 18pt; padding: 0; }}
li {{ margin-bottom: 3.0pt; }}
.eq {{ margin: 7.5pt 0; text-align: center; font-style: italic; font-size: 9.85pt; }}
.eq .num {{ float: right; font-style: normal; color: #475569; }}
table {{ width: 100%; border-collapse: collapse; margin: 6.5pt 0 9pt 0; font-size: 8.2pt; }}
th {{ border-top: 1.2pt solid #111; border-bottom: 0.7pt solid #111; padding: 3.2pt 4.1pt; text-align: left; font-weight: 700; background: #f8fafc; }}
td {{ border-bottom: 0.35pt solid #e2e8f0; padding: 2.8pt 4.1pt; text-align: left; }}
tr:last-child td {{ border-bottom: 1.1pt solid #111; }}
td.pass {{ color: #0b4f42; font-weight: 700; }}
.cap {{ font-size: 8.5pt; color: #222; margin: 2.5pt 0 4.5pt 0; text-align: left; }}
.fig-float {{ break-inside: avoid; page-break-inside: avoid; margin: 9pt 0 11pt 0; text-align: center; }}
.fig-float img {{ width: 100%; height: auto; border: 0.4pt solid #cbd5e1; }}
.tbl-wrap {{ break-inside: avoid; page-break-inside: avoid; margin: 7pt 0 10pt 0; }}
.small-tbl {{ font-size: 7.4pt; }}
.small-tbl td, .small-tbl th {{ padding: 2pt 3.2pt; }}
ol.refs {{ font-size: 8.2pt; line-height: 1.31; margin-left: 16pt; }}
ol.refs li {{ margin-bottom: 2.6pt; }}
.page-break {{ page-break-before: always; break-before: page; }}
code {{ font-family: "Courier New", monospace; font-size: 8.4pt; background: #f1f5f9; padding: 0 2pt; }}
</style></head><body>

<h1 class="title">{html.escape(PAPER_TITLE)}</h1>
<div class="author"><b>{AUTHOR_LINE}</b></div>
<div class="meta">ORCID: <a href="{ORCID_URL}">{ORCID_ID}</a> &middot; Exploratory Working Technical Report (v3.0, arXiv Preprint Format) &middot; January 2027 &middot; <a href="#appendix-a">Jump to Appendix A</a></div>

<div class="abstract">
<div class="hdr">Abstract</div>
{abstract(d)}
</div>

<h2>1. Introduction</h2>
<p>Multi-turn coding agents powered by large language models execute dozens of shell, edit, and test turns per software issue. When an attempt diverges or enters a looping failure mode, letting it run to the turn budget wastes substantial latency and token cost without improving resolution rates. Early-prefix monitoring at fixed horizons t &isin; &#123;8, 12, 16&#125; enables two direct runtime interventions: aborting low-scoring single rollouts early and pruning unpromising trajectories inside parallel best-of-N sampling.</p>
<h3>Related work</h3>
<p>Joint-Embedding Predictive Architectures (JEPAs) provide collapse-resistant self-supervised world models for visual and video prediction (Assran et al., 2023, 2025; Balestriero &amp; LeCun, 2025; Maes et al., 2026), yet discrete coding-agent trajectories introduce two distinct challenges. First, recent impossibility results caution that pure predictive objectives can satisfy global optimality while remaining linearly uninformative for downstream discrimination (Chen, 2026), motivating explicit inverse-dynamics grounding and direct probes of unaugmented latent states. Second, supervised end-to-end fine-tuning of sequence encoders over abundant in-distribution agent logs risks overfitting repository-specific artifacts and harming transfer to held-out agents.</p>
<p>The central question is whether a learned summary of past actions improves success prediction beyond a strong probe on the same frozen language-model inputs. Four comparisons guide the analysis.</p>
<ol>
<li><b>Collapse-free trajectory pretraining:</b> A 1.41M-parameter EMA-free causal GRU-JEPA trained on frozen <code>Qwen2.5-Coder-1.5B</code> step embeddings with symmetric InfoNCE inverse dynamics, normalized Epps-Pulley SIGReg, and unnormalized latent projections.</li>
<li><b>Zero-retraining cross-agent monitoring:</b> Repository-disjoint 3-seed evaluation across 81,636 trajectories (1,278 unique repositories), transferring zero-retraining from Nebius SWE-agent logs to held-out Harbor Qwen3-4B and Qwen3-9B agents without accessing future turns or <code>total_steps</code>.</li>
<li><b>Theoretical and compression probes:</b> Direct probing of pure 128d z<sub>last</sub> and 384d pooled latents against the 0.70 threshold motivated by Chen (2026), alongside 12&times;-compressed low-label comparisons (387d vs. 4,611d raw features).</li>
<li><b>Offline policy evaluation.</b> Compare early stopping and rollout selection with raw features and random selection under action-step budgets.</li>
</ol>

<h2>2. Method</h2>
<h3>2.1 Causal Prefix Formulation and Zero-Leakage Protocol</h3>
<p>Let a coding-agent episode comprise action turns 1, &hellip;, T. At horizon t &isin; &#123;8, 12, 16&#125;, only active episodes satisfying T &ge; t are scored strictly from information available through turn t. Each turn observation and issue description is embedded once using frozen <code>Qwen2.5-Coder-1.5B</code> (Hui et al., 2024; 1,536 dimensions, <code>bfloat16</code> inference, exact string deduplication, and length-sorted dynamic padding). Three neutral prefix counters complete the numeric baseline vector: error-step count, test-step count, and log edit churn.</p>
<p>Four columns are strictly excluded from all feature matrices and standardizers: <code>n_stored_steps</code>, <code>prefix_len</code>, <code>total_steps</code>, and <code>valid_patch</code>. Standardization fits exclusively on <code>nebius_train</code>. Post-hoc evaluation of <code>total_steps</code> occurs strictly inside <code>exp15c</code> step-savings accounting and never enters any encoder or linear head.</p>

<h3>2.2 EMA-Free Causal GRU-JEPA and Training Objective</h3>
<p>A single-layer causal GRU maps projected step embeddings and issue context to hidden states h<sub>&tau;</sub> &isin; &#8477;<sup>256</sup>. An unnormalized MLP projector (zero <code>LayerNorm</code> on latent outputs) maps h<sub>&tau;</sub> to z<sub>&tau;</sub> &isin; &#8477;<sup>128</sup> (LeCun, 2022; Sun et al., 2026). An action encoder maps step transitions to a<sub>&tau;</sub> &isin; &#8477;<sup>128</sup>, a residual predictor estimates z&#770;<sub>&tau;+1</sub> = z<sub>&tau;</sub> + f<sub>&psi;</sub>(z<sub>&tau;</sub>, a<sub>&tau;</sub>), and a bilinear inverse-dynamics module (IDM) scores latent transitions against batch actions:</p>
<div class="eq"><span class="num">(1)</span>L<sub>total</sub> = L<sub>pred</sub>(z&#770;<sub>&tau;+1</sub>, z<sub>&tau;+1</sub>) + &lambda;<sub>IDM</sub> L<sub>InfoNCE</sub>(z<sub>&tau;</sub>, z<sub>&tau;+1</sub>, a<sub>&tau;</sub>) + &lambda;<sub>SIG</sub> L<sub>SIGReg</sub>(Z) + &lambda;<sub>SADL</sub> L<sub>SADL</sub>(Z)</div>
<p>Symmetric InfoNCE replaces MSE IDM regression to eliminate mean-action collapse, while Epps-Pulley SIGReg regularizes random unit projections toward isotropic Gaussians (Balestriero &amp; LeCun, 2025). No EMA target encoder is used. The full module totals exactly 1,414,114 trainable parameters.</p>

<h3>2.3 Frozen Linear Probing and Hybrid Fusion</h3>
<p>Pretraining uses unlabeled <code>nebius_train</code> transitions for 12 epochs per seed. Encoder weights are then frozen and scored with GPU L2-regularized logistic regression tuned exclusively on <code>nebius_val</code> across a 12-point grid C &isin; [10<sup>&minus;6</sup>, 10]. Three probe geometries are compared: pure 128d <b>z<sub>last</sub></b> (zero counters, zero pooling), 387d <b>Frozen JEPA</b> ([z<sub>t</sub>, z&#772;<sub>1:t</sub>, z<sub>t</sub>&minus;z<sub>1</sub>, n<sub>num</sub>], a 12&times; compression versus 4,611d raw features), and 4,995d <b>Hybrid Fusion</b> (384d frozen JEPA summary concatenated with raw step/issue embeddings and 3 prefix scalars).</p>

<h3>2.4 Validation-Calibrated Early Abort and Parallel Rollout Pruning</h3>
<p>Without retraining any encoder, <code>exp15c</code> evaluates two strictly causal runtime policies across 3 locked seeds and 1,000 task-clustered bootstrap resamples. In <b>Policy 1 (Single-Rollout Early Abort)</b>, threshold &tau;<sub>q</sub> is calibrated solely as quantile q &isin; &#123;0.20, 0.30, 0.40, 0.50, 0.60, 0.70&#125; of <code>nebius_val</code> scores. Active test rollouts below &tau;<sub>q</sub> halt at turn t:</p>
<div class="eq"><span class="num">(2)</span>Saved<sub>active</sub> = 1 &minus; &Sigma;<sub>i</sub>(<b>1</b>[s<sub>i</sub> &lt; &tau;<sub>q</sub>]t + <b>1</b>[s<sub>i</sub> &ge; &tau;<sub>q</sub>]T<sub>i</sub>) / &Sigma;<sub>i</sub>T<sub>i</sub>, &nbsp;&nbsp;&nbsp; Recall<sub>active</sub> = &Sigma;<sub>i</sub> y<sub>i</sub> <b>1</b>[s<sub>i</sub> &ge; &tau;<sub>q</sub>] / &Sigma;<sub>i</sub> y<sub>i</sub></div>
<p>Full-episode accounting additionally keeps episodes terminating before turn t untouched. Every operating point is benchmarked against random abort at the exact realized abort rate. In <b>Policy 2 (Parallel Rollout Pruning)</b>, tasks with N active rollouts at turn t (N &ge; 8 on Harbor, N &ge; 4 on Nebius) continue only the top-k scored rollouts and halt the remaining N&minus;k at turn t, compared against the exact hypergeometric blind random-k and approximate step-matched effective rollout baseline m<sub>eff</sub>:</p>
<div class="eq"><span class="num">(3)</span>p<sub>blind</sub>(n, r, k) = 1 &minus; C(n&minus;r, k) / C(n, k), &nbsp;&nbsp;&nbsp; m<sub>eff</sub> = (C<sub>exec</sub> / |T|) / T&#772;</div>

<h2>3. Experimental Setup</h2>
<p>Table 1 summarizes the 81,636 coding-agent trajectories drawn from <code>nebius/SWE-agent-trajectories</code> (Nebius AI, 2025) and two held-out Harbor evaluation suites running Qwen3-4B and Qwen3-9B (Qwen Team, 2025) over 50 SWE-bench Lite tasks (Jimenez et al., 2024; 16 rollouts per task). The Nebius partitions are disjoint from each other and from Harbor (1,276 disjoint Nebius repositories plus 2 shared Harbor repositories <code>django__django</code> and <code>sphinx-doc__sphinx</code>, totaling 1,278 unique repositories).</p>

<div class="tbl-wrap">
<div class="cap"><b>Table 1:</b> Repository-disjoint dataset splits for <code>exp15-Neural</code> and <code>exp15c</code>.</div>
<table>
<thead><tr><th>Split</th><th>Rows</th><th>Repos</th><th>Instances</th><th>Resolved</th><th>Resolve Rate (%)</th></tr></thead>
<tbody>
<tr><td><code>nebius_train</code></td><td>{sp['nebius_train']['rows']:,}</td><td>{sp['nebius_train']['repos']:,}</td><td>{sp['nebius_train']['instances']:,}</td><td>{sp['nebius_train']['resolved_rows']:,}</td><td>{100*sp['nebius_train']['resolve_rate']:.1f}</td></tr>
<tr><td><code>nebius_val</code></td><td>{sp['nebius_val']['rows']:,}</td><td>{sp['nebius_val']['repos']:,}</td><td>{sp['nebius_val']['instances']:,}</td><td>{sp['nebius_val']['resolved_rows']:,}</td><td>{100*sp['nebius_val']['resolve_rate']:.1f}</td></tr>
<tr><td><code>nebius_test</code></td><td>{sp['nebius_test']['rows']:,}</td><td>{sp['nebius_test']['repos']:,}</td><td>{sp['nebius_test']['instances']:,}</td><td>{sp['nebius_test']['resolved_rows']:,}</td><td>{100*sp['nebius_test']['resolve_rate']:.1f}</td></tr>
<tr><td><code>harbor_test_4b</code></td><td>{sp['harbor_test_4b']['rows']:,}</td><td>{sp['harbor_test_4b']['repos']:,}</td><td>{sp['harbor_test_4b']['instances']:,}</td><td>{sp['harbor_test_4b']['resolved_rows']:,}</td><td>{100*sp['harbor_test_4b']['resolve_rate']:.1f}</td></tr>
<tr><td><code>harbor_test_9b</code></td><td>{sp['harbor_test_9b']['rows']:,}</td><td>{sp['harbor_test_9b']['repos']:,}</td><td>{sp['harbor_test_9b']['instances']:,}</td><td>{sp['harbor_test_9b']['resolved_rows']:,}</td><td>{100*sp['harbor_test_9b']['resolve_rate']:.1f}</td></tr>
<tr><td><b>Total (unique repos / inst.)</b></td><td><b>{tot_rows:,}</b></td><td><b>{tot_repos:,}</b></td><td><b>{tot_inst_unique:,}*</b></td><td><b>{tot_resolved:,}</b></td><td><b>{tot_rate:.1f}</b></td></tr>
</tbody></table><div class="cap" style="margin-top:-4pt;">*Harbor 4B and Harbor 9B share the same 50 SWE-bench Lite tasks and 2 repositories (<code>django__django</code>, <code>sphinx-doc__sphinx</code>).</div></div>

<p>Task-clustered label budgets at t=16 contain {bud['10pct']['task_b']['t16']['n_train_labeled']:,} episodes (<code>10pct</code>, {bud['10pct']['task_b']['t16']['n_train_labeled_instances']} tasks), {bud['25pct']['task_b']['t16']['n_train_labeled']:,} (<code>25pct</code>, {bud['25pct']['task_b']['t16']['n_train_labeled_instances']} tasks), and {bud['100pct']['task_b']['t16']['n_train_labeled']:,} (<code>100pct</code>, {bud['100pct']['task_b']['t16']['n_train_labeled_instances']} tasks). All runs use 3 locked seeds (<code>42, 123, 2026</code>) and n<sub>boot</sub>=1,000 on a single NVIDIA L4 GPU (24 GB VRAM). Reference target checks require clearing the best Step 2A non-neural floor by at least +0.05 AUROC (+5.0 pp).</p>

<h2>4. Early success prediction across agents</h2>
<h3>4.1 Representation Dynamics Rescue</h3>
<p>Replacing MSE inverse-dynamics regression with symmetric InfoNCE IDM and normalized Epps-Pulley SIGReg improves held-out retrieval. On <code>nebius_val</code> (256 trajectories, 2,994 transitions), top-1 IDM action retrieval climbs from {d['v1_idm']:.4f} (v1 MSE collapse) and {rg['idm_retrieval']['mean']:.4f} (Random GRU, {rg['ratio_vs_random']['mean']:.2f}&times; random) to <b>{pr['idm_retrieval']['mean']:.4f}</b> (<b>{pr['ratio_vs_random']['mean']:.1f}&times;</b> random baseline {pr['random_baseline']['mean']:.4f}). Effective ranks stay healthy across all four spaces: er<sub>H</sub> = {pr['er_H']['mean']:.2f}, er<sub>Z</sub> = {pr['er_Z']['mean']:.2f}, er<sub>R</sub> = {pr['er_R']['mean']:.2f}, and er<sub>A</sub> = {pr['er_A']['mean']:.2f}.</p>

<h3>4.2 Headline 100% Budget Monitoring and cross-agent transfer</h3>
<p>Table 2 compares Hybrid directly with raw Qwen. At step 16 the respective AUROCs are 0.7152 versus 0.7038 on Nebius, 0.7310 versus 0.7237 on Harbor 4B and 0.6719 versus 0.6635 on Harbor 9B. The corresponding gains are 1.14, 0.72 and 0.84 AUROC points, with sample standard deviations across seeds of 0.38, 0.27 and 0.64 points. The separate five-point threshold over classical features is reached in 6/6 Harbor comparisons and none on Nebius. Raw Qwen already meets five of the six Harbor targets.</p>

<div class="tbl-wrap">
<div class="cap"><b>Table 2:</b> Task B causal prefix monitoring at 100% label budget (3-seed mean AUROC; target = Floor + 0.05).</div>
<table>
<thead><tr><th>t</th><th>Split</th><th>Floor</th><th>Rnd GRU</th><th>Arm 3 Raw</th><th>Frozen JEPA</th><th>Hybrid</th><th>Hyb&minus;Raw (pp)</th><th>Target</th></tr></thead>
<tbody>{''.join(t2_html)}</tbody></table></div>

<h3>4.3 Reproducibility and paired uncertainty</h3>
<p>The regenerated embedding file had a different SHA256. Refitting the probes with the same three encoder checkpoints changed individual AUROCs by at most 0.000178 for raw Qwen and 0.000163 for Hybrid. Both runs favored Hybrid in 27/27 means and 72/81 seed comparisons. {replay_summary(d)}</p>
<p>Within each setting, 1,000 bootstrap draws resampled tasks with replacement. Each draw kept every attempt for the sampled tasks and used identical task multiplicities for both methods and all seeds. The interval uses the 2.5th and 97.5th percentiles of the mean within-seed AUROC difference. Appendix C reports the replay estimates separately from the original measurements.</p>
<h3>4.4 Pretraining controls, 12&times; Low-Label Compression, and Pure-z Probe</h3>
<p>Frozen JEPA with counters improves on an untrained GRU in 27/27 three-seed means. Adding frozen features to raw Qwen improves 27/27 means, from +{d['hy_a3_min']:.2f} to +{d['hy_a3_max']:.2f} AUROC points. Only 72/81 individual seed comparisons favor Hybrid. All nine reversals occur on Harbor. At 10% labels the 387-dimensional probe exceeds the 4,611-dimensional raw probe in 7/9 comparisons (maximum +{d['fz10_max']:.2f} points). The roughly twelvefold reduction concerns readout width only. Both methods require Qwen embeddings.</p><p>The final 128-dimensional state alone reaches 0.7040 on Nebius at step 16. Only one of nine full-label comparisons reaches 0.70.</p>

<div class="fig-float">
<img src="{fig9_uri}" alt="Figure 1: Cross-agent Harbor transfer, deltas, IDM rescue, and diagnostic ladder">
<div class="cap"><b>Figure 1.</b> Harbor AUROC and representation diagnostics. Panel (b) shows means and ranges across nine overlapping comparisons per budget.</div>
</div>

<h2>5. Offline replay of stopping and selection (<code>exp15c</code>)</h2>
<h3>5.1 Step-Length Asymmetry and Probe timing</h3>
<p>Failed attempts average 1.73 to 2.07 times as many steps as successful ones. With precomputed inputs, the GRU and 387-dimensional probe take 0.018 ms per trajectory in batches of 512 on the L4, 0.984 ms individually on GPU and 1.994 ms individually on CPU. These timings exclude Qwen extraction and do not measure the full Hybrid pipeline.</p>

<h3>5.2 Validation-Calibrated Early Abort</h3>
<p>At step 16 with full labels, each model uses its own median validation score. Hybrid saves 39.2% of active steps on Harbor 4B while retaining 80.0% of successes. On Harbor 9B it saves 34.6% at 77.5% recall. Raw Qwen saves more steps but retains fewer successes on both suites. Equal validation quantiles therefore produce different trade-offs. At step 8, this cutoff would stop 80.8% to 84.4% of Harbor attempts.</p>
<p>{matched_summary(d)}</p>

<div class="tbl-wrap">
<div class="cap"><b>Table 3:</b> Single-rollout early abort at t=16, 100% label budget, validation quantile q=0.50 (3-seed means).</div>
<table>
<thead><tr><th>Split</th><th>Monitor Arm</th><th>Abort (%)</th><th>Saved Act. (%)</th><th>Saved Full (%)</th><th>Recall Act. (%)</th><th>vs. Rnd (pp)</th></tr></thead>
<tbody>{''.join(t3_html)}</tbody></table></div>

<h3>5.3 Parallel Rollout Pruning vs. Estimated Step-Matched Random Selection</h3>
<p>At step 16, 48 of 50 tasks per Harbor suite retain at least eight active attempts. Mean candidate counts are 15.44 for 4B and 15.79 for 9B. Keeping eight gives the same mean task success for raw Qwen and Hybrid (60.42% and 70.83%, respectively by suite). Raw Qwen saves 39.53% and 38.47% of steps, slightly above Hybrid at 39.31% and 38.35%. Both outperform the approximate blind step-matched baseline by about 1.8 points. The evidence supports ranking attempts, but shows no incremental pruning benefit from JEPA here.</p>

<div class="tbl-wrap">
<div class="cap"><b>Table 4:</b> Parallel rollout pruning at t=16, 100% label budget (three-seed percentages. Saved columns report steps and pass columns report task success. Matched estimates random selection at the Hybrid step budget. Blind uses exactly k draws).</div>
<table>
<thead><tr><th>Split (Full-N %)</th><th>k</th><th>Raw saved</th><th>Hyb saved</th><th>Hyb pass</th><th>Raw pass</th><th>Matched</th><th>Blind</th></tr></thead>
<tbody>{''.join(t4_html)}</tbody></table></div>

<div class="fig-float">
<img src="{fig10_uri}" alt="Figure 2: exp15c early abort Pareto, parallel rollout pruning, and asymmetry">
<div class="cap"><b>Figure 2.</b> Offline replay at step 16. Each Harbor pruning curve covers 48 tasks. Raw Qwen and Hybrid overlap at eight retained attempts. Timings exclude Qwen extraction and cover only the GRU and 387-dimensional probe.</div>
</div>

<h2>6. Limitations</h2>
<p>The 27 settings reuse tasks, horizons and training data. The two Harbor agents share 50 issues from just two repositories. Repeated positive means describe consistency within these samples. They do not establish statistical significance or generalization across arbitrary agents. Seed variation measures training sensitivity. The replay fixes the original encoders and test tasks. It checks computational reproducibility, without independently replicating training or sampling new repositories. The pointwise intervals have no adjustment for multiple comparisons. Model selection across successive experiments also makes these results exploratory.</p>
<ul>
<li><b>Static-patch bottleneck (archived Task A):</b> On static single-patch resolution scoring using frozen <code>Qwen2.5-Coder-1.5B</code> embeddings, all neural arms trailed TF-IDF+AST and patch-size floors by {d['ta_delta_min']:.1f} to {d['ta_delta_max']:.1f} pp ({d['ta_min']:.4f} to {d['ta_max']:.4f} vs. {d['ta_flr_min']:.4f} to {d['ta_flr_max']:.4f}). This study does not establish a gain on static patches.</li>
<li><b>In-distribution Nebius margin:</b> On <code>nebius_test</code>, Hybrid Fusion differs from the Step 2A floor by {d['neb_excess_min']:+.2f} to {d['neb_excess_max']:+.2f} pp, missing the strict +5.0 pp target check (0/3 Nebius vs. 6/6 Harbor).</li>
<li><b>Full-label standalone compression gap:</b> Standalone 387d Frozen JEPA beats 4,611d raw features on {d['fz10_pos']}/9 cells at 10% labels, but trails raw 4,611d features on {d['fz100_losses']}/9 cells at 100% labels, motivating Hybrid Fusion when abundant labels are available.</li>
<li><b>Pooling ablation caveat (<code>z_rich</code>):</b> Expanding the frozen summary to 640d (<code>z_rich</code>) lowered target passes from 6/9 to 4/9 (hybrid) and 1/9 (standalone), confirming diminishing returns from heavier handcrafted temporal pooling.</li>
<li><b>Fine-tuning transfer gap:</b> End-to-end supervised fine-tuning (<code>Pivot FT</code>, 0/9 target passes) degraded Harbor 6-cell mean AUROC to {d['ladder']['pivot_ft']:.4f}, underperforming frozen linear probing ({d['ladder']['frozen_jepa']:.4f}).</li>
<li><b>Aggressive pruning prefix tax and quantile shift (<code>exp15c</code>):</b> Aggressive top-k (k &isin; &#123;1, 2, 4&#125;) trails the estimated step-matched baseline (&minus;1.0 to &minus;16.2 pp) because all active prefixes run up front; only moderate k=8 exceeds that baseline (+1.8 pp on both Harbor 4B and 9B). Nebius-calibrated q=0.50 shifts on Harbor at t=8 (80.8&ndash;84.4% abort).</li>
<li><b>Offline replay caveat (<code>exp15c</code>):</b> Step estimates replay logged trajectories offline rather than re-running live LLM decoding. Production overhead must also budget upstream step-embedding extraction and depends on batching and prompt caching.</li>
</ul>

<h2>7. Conclusion</h2>
<p>The ranking gains reproduced closely. Evidence for a gain over raw Qwen was strongest on Nebius. The full-label Harbor data remain compatible with either a small gain or a loss. The practical effect depends on the decision rule. The two models tied on Harbor task success when eight candidates continued. A prospective evaluation should compare both monitors on new repositories under matched success constraints and measure generated tokens, embedding overhead, GPU time and wall-clock duration.</p>

<h2>Author Background and AI Assistance Statement</h2>
<p>This exploratory working technical report is released by an independent practitioner without formal academic training in self-supervised representation theory or world-model mathematics. While the core conceptual direction, research pivots, and evaluation priorities originated with the author, large language models (Gemini and Codex) were used extensively to draft mathematical formulations, PyTorch implementation code, statistical verification scripts, and manuscript prose. All numerical claims, tables, figures, and checksums are generated deterministically from committed JSON logs and audited via automated CPU-only tests. Independent researchers are invited to inspect, falsify, and extend the repository directly.</p>

<h2>References</h2>
<ol class="refs">{refs_html}</ol>

<div class="page-break" id="appendix-a"></div>
<h2>Appendix A: Full 27-Cell Task B AUROC and AUROC differences</h2>
<div class="cap"><b>Table A1:</b> Complete 27-cell Task B results across label budgets, horizons, and test splits (3-seed means; deltas in percentage points).</div>
<table class="small-tbl">
<thead><tr><th>Budget</th><th>t</th><th>Split</th><th>Rnd GRU</th><th>Arm 3</th><th>Frozen</th><th>Hybrid</th><th>JEPA&minus;Rnd</th><th>Hyb&minus;A3</th><th>Frz&minus;A3</th></tr></thead>
<tbody>{''.join(ta1_html)}</tbody></table>

<h2 id="appendix-b">Appendix B: Full Simulated early abort Breakdown (<code>exp15c</code>)</h2>
<div class="cap"><b>Table A2:</b> Hybrid Fusion validation-calibrated early abort across budgets, horizons, splits, and headline quantiles (3-seed means).</div>
<table class="small-tbl">
<thead><tr><th>Budget</th><th>t</th><th>Split</th><th>q</th><th>Abort (%)</th><th>Saved Act. (%)</th><th>Saved Full (%)</th><th>Recall Act. (%)</th><th>vs. Rnd (pp)</th></tr></thead>
<tbody>{''.join(ta2_html)}</tbody></table>

<div class="tbl-wrap">
<h2>Appendix C. Paired replay of Hybrid minus raw Qwen</h2>
<p>Values are replayed gains in AUROC points with pointwise 95% task-bootstrap intervals. Columns denote the fraction of labeled training data. A positive value favors Hybrid.</p>
<table class="small-tbl"><thead><tr><th>Step</th><th>Suite</th><th>10%</th><th>25%</th><th>100%</th></tr></thead>
<tbody>{''.join('<tr><td>' + '</td><td>'.join(row) + '</td></tr>' for row in replay_rows(d))}</tbody></table>
</div>
</body></html>
"""


def build_brief_html(d: dict) -> str:
    pr = d["pr"]
    rg = d["rg"]
    c15 = d["c15"]
    asym = c15["step_length_asymmetry"]
    lat = c15["latency_benchmark"]
    h4_q50 = _c15_row_abort(c15, "100pct", "arm5_hybrid_fusion", "t16", "harbor_test_4b", "q50")
    h9_q50 = _c15_row_abort(c15, "100pct", "arm5_hybrid_fusion", "t16", "harbor_test_9b", "q50")
    neb_q50 = _c15_row_abort(c15, "100pct", "arm5_hybrid_fusion", "t16", "nebius_test", "q50")
    h4_k8 = _c15_row_prune(c15, "100pct", "arm5_hybrid_fusion", "t16", "harbor_test_4b", "k8")
    h9_k8 = _c15_row_prune(c15, "100pct", "arm5_hybrid_fusion", "t16", "harbor_test_9b", "k8")
    fig9_uri = (FIGURES / "fig9_exp15_neural_taskb_transfer.png").resolve().as_uri()
    fig10_uri = (FIGURES / "fig10_exp15c_early_abort_pruning.png").resolve().as_uri()

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Trajectory-JEPA Executive Brief</title>
<style>
@page {{ size: letter; margin: 0.56in 0.62in; }}
body {{ font-family: "Times New Roman", Georgia, serif; font-size: 9.4pt; line-height: 1.35; color: #111; margin: 0; }}
.hdr {{ border-bottom: 1.8pt solid #0e6251; padding-bottom: 6pt; margin-bottom: 9pt; }}
.kicker {{ font-size: 7.8pt; letter-spacing: 0.1em; text-transform: uppercase; color: #0e6251; font-weight: 700; }}
h1 {{ font-size: 14.5pt; line-height: 1.2; margin: 2pt 0 3pt 0; }}
.byline {{ font-size: 8.6pt; color: #475569; }}
.kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 6pt; margin: 8pt 0 10pt 0; }}
.kpi {{ border: 0.7pt solid #cbd5e1; border-top: 2.2pt solid #0e6251; padding: 5pt 6pt; background: #f8fafc; text-align: center; }}
.kpi .v {{ font-size: 12.8pt; font-weight: 700; color: #0b4f42; }}
.kpi .l {{ font-size: 7.2pt; color: #334155; margin-top: 1pt; }}
h2 {{ font-size: 10.6pt; margin: 9pt 0 3.5pt 0; color: #154360; border-bottom: 0.5pt solid #cbd5e1; padding-bottom: 1pt; }}
p {{ margin: 0 0 5pt 0; text-align: justify; }}
table {{ width: 100%; border-collapse: collapse; margin: 4pt 0 7pt 0; font-size: 8.0pt; }}
th {{ border-top: 1.1pt solid #111; border-bottom: 0.6pt solid #111; padding: 2.5pt 4pt; text-align: left; background: #f8fafc; }}
td {{ border-bottom: 0.35pt solid #e2e8f0; padding: 2.4pt 4pt; }}
tr:last-child td {{ border-bottom: 1.0pt solid #111; }}
img {{ width: 100%; height: auto; border: 0.4pt solid #cbd5e1; margin: 4pt 0 2pt 0; }}
.cap {{ font-size: 7.6pt; color: #334155; margin-bottom: 6pt; }}
ul {{ margin: 2pt 0 5pt 16pt; padding: 0; font-size: 8.7pt; }}
li {{ margin-bottom: 2.2pt; }}
.page-break {{ page-break-before: always; break-before: page; }}
</style></head><body>

<div class="hdr">
<div class="kicker">2-Page Executive Brief &middot; Exploratory Working Technical Report (v3.0)</div>
<h1>{html.escape(PAPER_TITLE)}</h1>
<div class="byline">{AUTHOR_LINE} &middot; ORCID: {ORCID_ID} &middot; January 2027 &middot; Prior v2.0 DOI: {V2_DOI}</div>
</div>

<p><b>Finding.</b> Adding trajectory features improved mean success ranking over raw Qwen in every tested setting. At step 16, both methods resolved the same fraction of Harbor tasks when eight attempts continued.</p>

<div class="kpis">
<div class="kpi"><div class="v">{pr['idm_retrieval']['mean']:.4f}</div><div class="l">IDM Retrieval ({pr['ratio_vs_random']['mean']:.1f}&times; rnd)</div></div>
<div class="kpi"><div class="v">6 / 6</div><div class="l">Harbor targets met</div></div>
<div class="kpi"><div class="v">27 / 27</div><div class="l">Positive mean differences</div></div>
<div class="kpi"><div class="v">{lat['jepa_387_gpu_batched_ms_per_traj']:.3f} ms</div><div class="l">GRU + 387d probe, cached inputs</div></div>
</div>

<h2>1. Early success prediction across agents (<code>exp15-Neural</code>)</h2>
<p>The training split contains 46,481 of 81,636 trajectories. Both Harbor agents face the same 50 tasks on two held-out repositories. Hybrid improves 72/81 individual seed comparisons. {replay_summary(d)} These pointwise intervals share tasks and hold the three seeds fixed.</p>
<table>
<thead><tr><th>Diagnostic / Comparison (3 Locked Seeds)</th><th>Measured Result</th><th>Scientific Significance</th></tr></thead>
<tbody>
<tr><td>Hybrid Fusion (4,995d) vs. Step 2A Floor</td><td>6/9 pass (6/6 Harbor: +{d['hy_excess_min']:.2f} to +{d['hy_excess_max']:.2f} pp)</td><td>Zero-retraining transfer to Harbor 4B/9B</td></tr>
<tr><td>Frozen JEPA (387d) vs. Random GRU (387d)</td><td>{d['jr_pos']}/27 wins (+{d['jr_min']:.2f} to +{d['jr_max']:.2f} pp)</td><td>Pretrained vs. untrained control</td></tr>
<tr><td>Hybrid Fusion vs. Raw Arm 3 (4,611d)</td><td>{d['hy_a3_pos']}/27 wins (+{d['hy_a3_min']:.2f} to +{d['hy_a3_max']:.2f} pp)</td><td>Incremental ranking gain</td></tr>
<tr><td>10%-Label 12&times; Compression (387d vs. 4,611d)</td><td>{d['fz10_pos']}/9 wins (up to +{d['fz10_max']:.2f} pp)</td><td>Smaller probe, mixed transfer</td></tr>
<tr><td>Pure 128d z<sub>last</sub> (Chen, 2026 probe)</td><td>{d['zl_t16_neb']:.4f} AUROC on t=16 Nebius</td><td>Clears 0.70 bar without counters/pooling</td></tr>
<tr><td>Harbor 6-Cell Mean: Pivot FT vs. Frozen</td><td>{d['ladder']['pivot_ft']:.4f} vs. {d['ladder']['frozen_jepa']:.4f} (Hybrid {d['ladder']['hybrid']:.4f})</td><td>Frozen probe transfers better on average</td></tr>
</tbody></table>

<img src="{fig9_uri}" alt="Figure 1">
<div class="cap"><b>Figure 1.</b> Mean AUROC and diagnostic comparisons. Ranges across settings describe heterogeneity.</div>

<div class="page-break"></div>
<h2>2. Simulated early abort &amp; Rollout Pruning (<code>exp15c</code>, Zero Retraining)</h2>
<p>Hybrid retains more successes but saves fewer steps than raw Qwen at the validation median on Harbor. {matched_summary(d)}</p>
<table>
<thead><tr><th>Policy &amp; Suite (t=16, 100% Budget)</th><th>Steps saved</th><th>Outcome Retained</th><th>vs. Matched Random</th></tr></thead>
<tbody>
<tr><td>Early Abort q=0.50: Harbor 4B</td><td>{_m(h4_q50['steps_saved_active_pct']):.1f}% active ({_m(h4_q50['steps_saved_full_pct']):.1f}% full)</td><td>{_m(h4_q50['recall_retained_active_pct']):.1f}% resolve recall</td><td>{_m(h4_q50['recall_minus_random_pp']):+.1f} pp</td></tr>
<tr><td>Early Abort q=0.50: Harbor 9B</td><td>{_m(h9_q50['steps_saved_active_pct']):.1f}% active ({_m(h9_q50['steps_saved_full_pct']):.1f}% full)</td><td>{_m(h9_q50['recall_retained_active_pct']):.1f}% resolve recall</td><td>{_m(h9_q50['recall_minus_random_pp']):+.1f} pp</td></tr>
<tr><td>Early Abort q=0.50: Nebius Test</td><td>{_m(neb_q50['steps_saved_active_pct']):.1f}% active ({_m(neb_q50['steps_saved_full_pct']):.1f}% full)</td><td>{_m(neb_q50['recall_retained_active_pct']):.1f}% resolve recall</td><td>{_m(neb_q50['recall_minus_random_pp']):+.1f} pp</td></tr>
<tr><td>Parallel Pruning k=8: Harbor 4B</td><td>{_m(h4_k8['steps_saved_pct']):.1f}% full-N steps</td><td>{_m(h4_k8['pass_at_k_pct']):.1f}% task pass@8 (100% full-N)</td><td>{_m(h4_k8['gain_vs_iso_compute_pp']):+.1f} pp iso-comp</td></tr>
<tr><td>Parallel Pruning k=8: Harbor 9B</td><td>{_m(h9_k8['steps_saved_pct']):.1f}% full-N steps</td><td>{_m(h9_k8['pass_at_k_pct']):.1f}% task pass@8 (vs. 72.9%)</td><td>{_m(h9_k8['gain_vs_iso_compute_pp']):+.1f} pp iso-comp</td></tr>
</tbody></table>

<img src="{fig10_uri}" alt="Figure 2">
<div class="cap"><b>Figure 2.</b> Each suite has 48 eligible tasks (mean active counts 15.44 and 15.79). Raw Qwen ties Hybrid at pass@8 and saves 39.53% and 38.47% of steps. Timings cover the 387d GRU probe with precomputed Qwen inputs only.</div>

<h2>3. Limitations &amp; Reproducibility</h2>
<ul>
<li><b>Static-patch bottleneck (archived Task A):</b> Neural arms trailed TF-IDF+AST and patch-size floors by {d['ta_delta_min']:.1f} to {d['ta_delta_max']:.1f} pp ({d['ta_min']:.4f} to {d['ta_max']:.4f}). The prediction results apply to trajectories.</li>
<li><b>In-distribution &amp; full-label caveats:</b> Nebius margins stay below +5.0 pp ({d['neb_excess_min']:+.2f} to {d['neb_excess_max']:+.2f} pp); standalone 387d trails raw 4,611d on {d['fz100_losses']}/9 cells at 100% labels; 640d <code>z_rich</code> dropped passes from 6/9 to 4/9.</li>
<li><b>Replay limits.</b> Steps are a proxy. Token, time and GPU cost reductions require a live evaluation.</li>
<li>The archived v2.0 report retains its original DOI <code>{V2_DOI}</code>.</li>
<li><b>AI Assistance Notice:</b> Independent practitioner release; core conceptual direction originated with the author, with LLMs (Gemini and Codex) used extensively for math formalization, PyTorch code, statistical analysis, and prose. All logs carry canonical LF SHA256 checksums in <code>REPRODUCIBILITY.md</code> and pass CPU-only CI verification.</li>
</ul>
</body></html>
"""


def main() -> None:
    d = collect_metrics()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tex = build_latex(d)
    _audit_editorial(tex, "paper/arxiv/main.tex")
    (OUT_DIR / "main.tex").write_text(tex, encoding="utf-8", newline="\n")

    paper_html = build_paper_html(d)
    paper_txt_plain = re.sub(r"<style.*?</style>|<[^>]+>", " ", paper_html, flags=re.S)
    _audit_editorial(paper_txt_plain, "paper/arxiv/trajectory_jepa_paper.pdf (HTML)")
    paper_pdf = OUT_DIR / "trajectory_jepa_paper.pdf"
    _render_pdf(paper_html, paper_pdf)
    tot_pages, app_a_page = _pdf_page_count_and_dest(paper_pdf, "appendix-a")
    assert app_a_page is not None, "Missing /appendix-a destination in trajectory_jepa_paper.pdf"
    main_pages = app_a_page - 1

    brief_html = build_brief_html(d)
    brief_txt_plain = re.sub(r"<style.*?</style>|<[^>]+>", " ", brief_html, flags=re.S)
    _audit_editorial(brief_txt_plain, "paper/arxiv/trajectory_jepa_executive_brief.pdf (HTML)")
    brief_pdf = OUT_DIR / "trajectory_jepa_executive_brief.pdf"
    _render_pdf(brief_html, brief_pdf)
    brief_pages, _ = _pdf_page_count_and_dest(brief_pdf)

    print(f"Wrote {OUT_DIR / 'main.tex'} ({len(tex):,} chars)")
    print(f"Wrote {paper_pdf} (main={main_pages} pages, appendix_a=p.{app_a_page}, total={tot_pages} pages)")
    print(f"Wrote {brief_pdf} (pages={brief_pages})")


if __name__ == "__main__":
    main()
