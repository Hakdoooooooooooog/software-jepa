"""
CPU-only reviewer verification suite for Milestone 10 (exp15-Neural).

Zero torch/transformers imports so GitHub Actions CI runs cleanly with only
matplotlib, numpy, python-docx, pytest, and pillow.

Checks:
1. Zero-cheat static audit & zero hardcoded Windows/user paths across
   experiments/08_exp15_neural_world_model/*.py and scripts/*exp15*/build_v21*.
2. Canonical LF SHA256 checksums for headline results, archived diagnostics,
   and split_manifest.json matching REPRODUCIBILITY.md.
3. Full scientific invariant audit on exp15_step2b_frozen_probe_taskb_results.json
   (dry_run=False, seeds, n_boot, repo_disjoint, forbidden cols, no LayerNorm,
   param budget, strict label-budget monotonicity, 0 NaN/Inf, 6/6 Harbor sweep,
   27/27 positive mean differences, 7/9 10pct compression, IDM 0.7017, er_Z 20.59,
   and pure z_last >= 0.70).
4. Cross-artifact metric parity across README.md, results/README.md,
   paper/arxiv/main.tex.
5. Editorial style (0 em-dashes, 0 first-person pronouns) on new docs and LaTeX.
6. Figure 9 PNG integrity and reproducible regeneration into tmp_path.
"""

import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from docx import Document

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
EXP15_DIR = ROOT / "experiments" / "08_exp15_neural_world_model"
ARCH_DIR = ROOT / "archive" / "exp15_diagnostics"
FIG_PATH = ROOT / "figures" / "fig9_exp15_neural_taskb_transfer.png"
FIG10_PATH = ROOT / "figures" / "fig10_exp15c_early_abort_pruning.png"
PLOT_SCRIPT = ROOT / "scripts" / "plot_exp15_figures.py"
PLOT10_SCRIPT = ROOT / "scripts" / "plot_exp15c_figures.py"
ARXIV_TEX = ROOT / "paper" / "arxiv" / "main.tex"
ARXIV_BIB = ROOT / "paper" / "arxiv" / "references.bib"
ARXIV_PDF = ROOT / "paper" / "arxiv" / "trajectory_jepa_paper.pdf"
ARXIV_BRIEF = ROOT / "paper" / "arxiv" / "trajectory_jepa_executive_brief.pdf"

FORBIDDEN_DENYLIST_PATTERNS = [
    r"BAD_WORDS\s*=",
    r"DENYLIST\s*=",
    r"FORBIDDEN_CALLS\s*=",
    r"BLOCKED_MODULES\s*=",
    r"BANNED_IMPORTS\s*=",
]
WIN_ABS_PATH_RE = re.compile(r"(?<![A-Za-z])[A-Za-z]:\\\\?Users\\|(?<![A-Za-z])[A-Za-z]:\\exp15_", re.I)


def _load(path: Path) -> dict:
    assert path.exists(), f"Missing artifact: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_finite_tree(obj, path="root"):
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj!r} at {path}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_tree(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite_tree(v, f"{path}[{i}]")


def _strip_code_and_urls(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`]+`", " ", text)
    text = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", " ", text, flags=re.S)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\b(?:Part|Phase|Tier|Table|Figure|Suite|Section|Stage)\s+I\b", " ", text)
    text = re.sub(r",\s+I\.", " ", text)
    return text


@pytest.mark.parametrize(
    "py_name",
    [
        "extract_frozen_llm_features.py",
        "run_exp15_step2b.py",
        "run_exp15_step2b_pivot_taskb.py",
        "run_exp15_step2b_frozen_probe_taskb.py",
        "run_exp15_step2c_early_abort.py",
        "paired_probe.py",
    ],
)
def test_exp15_zero_cheat_and_no_local_paths(py_name: str):
    code = (EXP15_DIR / py_name).read_text(encoding="utf-8")
    for pat in FORBIDDEN_DENYLIST_PATTERNS:
        assert re.search(pat, code, re.I) is None, f"Forbidden denylist {pat!r} in {py_name}"
    assert WIN_ABS_PATH_RE.search(code) is None, f"Hardcoded local Windows path in {py_name}"


def test_exp15_sha256_checksums_match_reproducibility():
    repro = (ROOT / "REPRODUCIBILITY.md").read_text(encoding="utf-8")
    targets = [
        RESULTS / "exp15_step2a_baselines.json",
        RESULTS / "exp15_step2b_frozen_probe_taskb_results.json",
        RESULTS / "exp15_step2c_early_abort_results.json",
        ARCH_DIR / "exp15_step2b_results.json",
        ARCH_DIR / "exp15_step2b_pivot_taskb_results.json",
        EXP15_DIR / "split_manifest.json",
    ]
    for path in targets:
        lf_bytes = path.read_bytes().replace(b"\r\n", b"\n")
        digest = hashlib.sha256(lf_bytes).hexdigest()
        assert digest in repro, f"SHA256 mismatch or missing for {path.name}: {digest}"


def test_exp15_frozen_probe_invariants_and_wins():
    fp = _load(RESULTS / "exp15_step2b_frozen_probe_taskb_results.json")
    _assert_finite_tree(fp)

    ex = fp["execution"]
    assert ex["dry_run"] is False
    assert ex["seeds"] == [42, 123, 2026]
    assert ex["n_boot"] == 1000
    assert ex["n_task_b_rows"] == 81636

    inv = fp["invariants"]
    assert inv["repo_disjoint"] is True
    assert inv["total_steps_in_task_b_features"] is False
    assert inv["projector_layernorm"] is False
    assert inv["train_only_standardization"] is True
    assert inv["strict_causality"] is True
    assert inv["no_end_to_end_finetuning"] is True
    assert inv["trainable_params_task_b"] == 1414114 <= inv["param_budget"] == 2_000_000

    b = ex["train_budgets"]
    assert b["10pct"]["n_train_labeled"] < b["25pct"]["n_train_labeled"] < b["100pct"]["n_train_labeled"]

    # Representation rescue
    pr = fp["aggregate"]["pretrain_repr"]
    rg = fp["aggregate"]["random_gru_repr"]
    assert round(pr["idm_retrieval"]["mean"], 4) == 0.7017
    assert round(rg["idm_retrieval"]["mean"], 4) == 0.0066
    assert round(pr["er_Z"]["mean"], 2) == 20.59

    # Hybrid 6/9 pass & 6/6 Harbor sweep
    hv = fp["falsification"]["verdicts_by_arm"]["arm5_hybrid_fusion"]
    assert hv["n_pass"] == 6
    for t in ("t8", "t12", "t16"):
        for s in ("harbor_test_4b", "harbor_test_9b"):
            assert hv["task_b"][t][s]["pass"] is True

    # 27/27 positive mean differences + 7/9 compression at 10pct
    deltas = fp["falsification"]["deltas"]
    horizons = ("t8", "t12", "t16")
    splits = ("nebius_test", "harbor_test_4b", "harbor_test_9b")
    budgets = ("10pct", "25pct", "100pct")
    assert sum(1 for bd in budgets for t in horizons for s in splits if deltas[bd]["jepa_vs_random_gru"][t][s]["delta"] > 0) == 27
    assert sum(1 for bd in budgets for t in horizons for s in splits if deltas[bd]["hybrid_vs_arm3"][t][s]["delta"] > 0) == 27
    assert sum(1 for t in horizons for s in splits if deltas["10pct"]["jepa_plus_num_vs_arm3"][t][s]["delta"] > 0) == 7

    # arXiv:2612.26987 pure z_last >= 0.70
    zl = fp["falsification"]["frozen_z"]["arms"]["arm5_frozen_z_last_pure"]["task_b"]["t16"]["nebius_test"]
    assert zl["clears_0_70"] is True and round(zl["auroc"], 4) == 0.7040


def test_exp15_split_manifest_disjoint_repos():
    sp = _load(EXP15_DIR / "split_manifest.json")
    tr = set(sp["nebius_train"]["repos"])
    va = set(sp["nebius_val"]["repos"])
    te = set(sp["nebius_test"]["repos"])
    h4 = set(sp["harbor_test_4b"]["repos"])
    h9 = set(sp["harbor_test_9b"]["repos"])
    assert len(tr) == 1188 and len(va) == 52 and len(te) == 36
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert not ((tr | va | te) & (h4 | h9))
    assert len(tr | va | te | h4 | h9) == 1278


def _pdf_page_count_and_dest(path: Path, dest_name: str | None = None) -> tuple[int, int | None]:
    raw = path.read_bytes()
    assert raw[:4] == b"%PDF", f"Invalid PDF header: {path}"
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


def test_exp15c_early_abort_and_pruning_invariants():
    c15 = _load(RESULTS / "exp15_step2c_early_abort_results.json")
    _assert_finite_tree(c15)

    ex = c15["execution"]
    assert ex["dry_run"] is False
    assert ex["seeds"] == [42, 123, 2026]
    assert ex["n_boot"] == 1000

    inv = c15["invariants"]
    assert inv["total_steps_in_features"] is False
    assert inv["val_only_threshold_calibration"] is True
    assert inv["train_only_standardization"] is True
    assert inv["strict_causality"] is True
    assert inv["repo_disjoint"] is True
    assert inv["no_encoder_retraining"] is True

    # Latency & step-length asymmetry
    lat = c15["latency_benchmark"]
    assert 0.0 < lat["jepa_387_gpu_batched_ms_per_traj"] < 1.0
    assert 0.0 < lat["jepa_387_gpu_single_ms"] < 1.5
    assert 0.0 < lat["jepa_387_cpu_single_ms"] < 10.0
    for sp in ("nebius_test", "harbor_test_4b", "harbor_test_9b"):
        assert c15["step_length_asymmetry"][sp]["full"]["neg_over_pos_ratio"] > 1.5

    # Intact aggregate by_q and by_k trees
    hy100 = c15["aggregate"]["budgets"]["100pct"]["arm5_hybrid_fusion"]
    q50_h4 = hy100["abort"]["t16"]["splits"]["harbor_test_4b"]["by_q"]["q50"]
    assert q50_h4["steps_saved_active_pct"]["mean"] > 35.0
    assert q50_h4["recall_minus_random_pp"]["mean"] > 15.0
    for sp in ("harbor_test_4b", "harbor_test_9b"):
        k8 = hy100["pruning"]["t16"]["splits"][sp]["by_k"]["k8"]
        assert k8["gain_vs_iso_compute_pp"]["mean"] > 0.0


def test_exp15_cross_artifact_parity_and_style():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    res_md = (RESULTS / "README.md").read_text(encoding="utf-8")
    tex = ARXIV_TEX.read_text(encoding="utf-8")
    bib = ARXIV_BIB.read_text(encoding="utf-8")

    for label, text in [("README.md", readme), ("results/README.md", res_md), ("main.tex", tex)]:
        for tok in ("81,636", "27/27", "72/81", "Hybrid", "raw Qwen"):
            assert tok in text, f"Missing exp15/exp15c token {tok!r} in {label}"

    for tok in ("46,481", "0.7017", "140.1", "20.59", "6/6", "7/9", "0.7040", "13.12",
                "39.2", "80.0", "0.984", "15.44", "15.79", "39.53", "38.47"):
        assert tok in tex
    assert "statistical significance" in tex and "individual seed" in tex
    assert "N=16" not in tex and "trained over 81,636" not in tex

    # Focused Option A arXiv manuscript must stay free of unrelated v1/v2 sprawl
    for banned in ("SQLite", "Visual-VPI", "Memory Palace", "exp11h", "exp12d", "exp13"):
        assert banned not in tex, f"Unrelated v1/v2 topic {banned!r} found in focused paper/arxiv/main.tex"

    tot_pages, app_a_page = _pdf_page_count_and_dest(ARXIV_PDF, "appendix-a")
    assert app_a_page is not None, "Missing /appendix-a destination in trajectory_jepa_paper.pdf"
    main_pages = app_a_page - 1
    assert 8 <= main_pages <= 9, f"Expected 8-9 main-body pages, got {main_pages} (total={tot_pages})"

    brief_pages, _ = _pdf_page_count_and_dest(ARXIV_BRIEF)
    assert brief_pages == 2, f"Expected 2-page Executive Brief, got {brief_pages}"

    assert "chen2026jepa_impossibility" in bib and "2612.26987" in bib
    assert "nebius2025sweagenttrajectories" in bib

    for rel in (
        "paper/arxiv/main.tex",
        "paper/arxiv/README.md",
        "experiments/08_exp15_neural_world_model/README.md",
        "archive/exp15_diagnostics/README.md",
    ):
        raw = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in raw, f"Em-dash found in {rel}"
        assert WIN_ABS_PATH_RE.search(raw) is None, f"Local Windows path found in {rel}"
        cleaned = _strip_code_and_urls(raw)
        hits = re.findall(r"\b(we|our|ours|us|my|mine)\b", cleaned, re.I) + re.findall(r"\bI\b", cleaned)
        assert not hits, f"First-person pronoun(s) {hits} found in {rel}"


def test_fig9_valid_and_reproducible(tmp_path: Path):
    assert FIG_PATH.exists()
    raw = FIG_PATH.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) > 80_000

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(
        [
            sys.executable, "-B", str(PLOT_SCRIPT),
            "--results-dir", str(RESULTS),
            "--out-dir", str(tmp_path),
            "--archive-dir", str(ARCH_DIR),
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    regen = tmp_path / "fig9_exp15_neural_taskb_transfer.png"
    assert regen.exists() and regen.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and regen.stat().st_size > 80_000


def test_fig10_valid_and_reproducible(tmp_path: Path):
    assert FIG10_PATH.exists()
    raw = FIG10_PATH.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) > 80_000

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(
        [
            sys.executable, "-B", str(PLOT10_SCRIPT),
            "--results-dir", str(RESULTS),
            "--out-dir", str(tmp_path),
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    regen = tmp_path / "fig10_exp15c_early_abort_pruning.png"
    assert regen.exists() and regen.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and regen.stat().st_size > 80_000
