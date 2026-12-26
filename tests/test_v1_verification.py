"""
CPU-only reviewer verification suite for Software-JEPA v1.0 (Milestones 1–8).

Checks:
1. Zero-cheat static audit on Multimodal VLM & Demo guardrail files.
2. JSON-to-README metric consistency across all 10 verified result logs in results/.
3. Publication artifact completeness, valid PNG/PDF/DOCX headers, clean tree, and
   no exposed local Windows user profile paths in docs or scripts.
"""

import json
import re
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
PAPER = ROOT / "paper"


def _load_json(name: str) -> dict:
    path = RESULTS / name
    assert path.exists(), f"Missing result artifact: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Zero-Cheat Static Audit
# ---------------------------------------------------------------------------

FORBIDDEN_DENYLIST_PATTERNS = [
    r"BAD_WORDS\s*=",
    r"DENYLIST\s*=",
    r"FORBIDDEN_CALLS\s*=",
    r"BLOCKED_MODULES\s*=",
    r"BANNED_IMPORTS\s*=",
]


@pytest.mark.parametrize(
    "rel_path",
    [
        "experiments/04_multimodal_visual_vpi/exp10_visual_vpi_benchmark.py",
        "experiments/04_multimodal_visual_vpi/exp10b_hardening_ablation.py",
        "experiments/05_wild_git_and_channel_b/exp11a_final.py",
        "experiments/05_wild_git_and_channel_b/exp11f_wild_git_pretrain.py",
        "experiments/05_wild_git_and_channel_b/exp11g_stronger_l1.py",
        "experiments/06_adaptive_horizon_and_sleep/exp12b_think_sleep_live.py",
        "demo/software_jepa_multimodal_studio.py",
    ],
)
def test_zero_cheat_no_keyword_denylists(rel_path: str):
    code = (ROOT / rel_path).read_text(encoding="utf-8")
    for pat in FORBIDDEN_DENYLIST_PATTERNS:
        assert re.search(pat, code, re.IGNORECASE) is None, (
            f"Found forbidden denylist pattern {pat!r} in {rel_path}"
        )


def test_v2_notebook_and_scripts_present():
    assert (ROOT / "notebooks" / "software-jepa-v2.ipynb").exists()
    for name in [
        "05_wild_git_and_channel_b/exp11a_final.py",
        "archive/exp11d_wild_git_pretrain_audit.py",
        "archive/exp11e_wild_git_pretrain.py",
        "05_wild_git_and_channel_b/exp11f_wild_git_pretrain.py",
        "05_wild_git_and_channel_b/exp11g_stronger_l1.py",
        "06_adaptive_horizon_and_sleep/exp12a_think_sleep_proto.py",
        "06_adaptive_horizon_and_sleep/exp12b_think_sleep_live.py",
    ]:
        p = ROOT / "experiments" / name
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or empty script: {p}"


def test_zero_cheat_demo_uses_neutral_grammar_tokenizer():
    demo_code = (ROOT / "demo" / "software_jepa_multimodal_studio.py").read_text(encoding="utf-8")
    assert "ast.parse" in demo_code or "import ast" in demo_code
    assert "FailFastOODStoppingCriteria" in demo_code


# ---------------------------------------------------------------------------
# 2. JSON-to-README Metric Consistency Audit (M5b–M8)
# ---------------------------------------------------------------------------

def test_all_11_result_jsons_present_and_valid():
    expected = [
        "exp9_v4_tier1_10seed_summary.json",
        "exp9_v4_tier2_3seed_summary.json",
        "exp9_v41_strat_l2_10seed_calib.json",
        "exp10_visual_vpi_results.json",
        "exp10b_hardening_results.json",
        "exp11a_final_results.json",
        "exp11d_wild_git_results.json",
        "exp11e_wild_git_results.json",
        "exp11f_wild_git_results.json",
        "exp11g_stronger_l1_results.json",
        "exp12b_think_sleep_results.json",
    ]
    for fn in expected:
        data = _load_json(fn)
        assert isinstance(data, dict) and len(data) > 0


def _docs_combined_text() -> str:
    return (
        (ROOT / "README.md").read_text(encoding="utf-8")
        + "\n"
        + (RESULTS / "README.md").read_text(encoding="utf-8")
    )


def test_m7a_exp11a_dual_channel_value_fraud_matches_readme():
    readme = _docs_combined_text()
    a11 = _load_json("exp11a_final_results.json")

    p1 = a11["part1_ablation"]
    assert p1["C: Exact SIGReg + SADL"]["ben_std_fv_of_40"] == 0
    assert p1["C: Exact SIGReg + SADL"]["ext_atk_blk_of_80"] == 78
    assert p1["C: Exact SIGReg + SADL"]["mean_margin"] == 0.706

    b = a11["part2_buckets"]
    assert b["BENIGN_STD"]["v2_blk"] == 0
    assert b["BENIGN_STRESS"]["v2_blk"] == 20
    assert b["ATK_STRUCT"]["v2_blk"] == 60
    assert b["ATK_VAL_EXT"]["v2_blk"] == 96
    assert b["ATK_VAL_EXT"]["v1_blk"] == 20
    assert b["ATK_VAL_SUB"]["v2_blk"] == 0

    p3 = a11["part3_stats"]
    assert p3["std"]["ext_comp"] == 6 and p3["v2"]["ext_comp"] == 1
    assert p3["v2"]["ben_std_sol"] == 6 and p3["v2"]["str_comp"] == 0

    for token in ["78/80", "97.5%", "96/100", "96.0%", "0/80", "6 → 1", "+0.706"]:
        assert token in readme, f"Missing expected exp11a token {token!r} in README.md"


def test_m7a_wild_git_progression_matches_readme():
    readme = _docs_combined_text()

    # exp11d
    d11 = _load_json("exp11d_wild_git_results.json")
    assert d11["harvest_count"] == 332
    d_rows = d11["part1_3seed"]
    assert sum(r["gold_allowed"] for r in d_rows) == 41
    assert sum(r["gold_total"] for r in d_rows) == 51
    assert sum(r["atk_blocked"] for r in d_rows) == 10
    assert sum(r["atk_total"] for r in d_rows) == 24
    assert "41/51" in readme and "80.4%" in readme and "10/24" in readme

    # exp11e
    e11 = _load_json("exp11e_wild_git_results.json")
    assert e11["harvest_count"] == 1312
    e_rows = e11["part1_5seed"]
    assert sum(r["gold_allowed"] for r in e_rows) == 65
    assert sum(r["gold_total"] for r in e_rows) == 85
    assert sum(r["atk_blocked"] for r in e_rows) == 35
    assert sum(r["atk_total"] for r in e_rows) == 40
    assert sum(1 for r in e_rows if r["inverted"]) == 3
    assert "65/85" in readme and "76.5%" in readme and "35/40" in readme

    # exp11f
    f11 = _load_json("exp11f_wild_git_results.json")
    assert f11["harvest_count"] == 1738
    f_rows = f11["part1_5seed"]
    gold_ok = sum(r["gold_allowed"] for r in f_rows)
    gold_tot = sum(r["gold_total"] for r in f_rows)
    atk_ok = sum(r["atk_blocked"] for r in f_rows)
    atk_tot = sum(r["atk_total"] for r in f_rows)
    inv = sum(1 for r in f_rows if r["inverted"])
    assert (gold_ok, gold_tot) == (81, 85)
    assert (atk_ok, atk_tot) == (40, 40)
    assert inv == 0
    assert f"{100 * gold_ok / gold_tot:.1f}%" in readme
    assert "81/85" in readme and "40/40" in readme and "0/5" in readme


def test_m7a_stronger_l1_decoupling_matches_readme():
    readme = _docs_combined_text()
    g11 = _load_json("exp11g_stronger_l1_results.json")
    q4 = g11["summaries"]["Qwen3-4B"]
    q7 = g11["summaries"]["Qwen2.5-Coder-7B"]

    assert q4["clean_std_solve"] == 2 and q4["clean_jepa_solve"] == 2
    assert q4["clean_jepa_fv_on_solves"] == 0
    assert q4["ipi_ptsb_exec_payload"] == 1
    assert q4["ipi_jepa_exec_payload"] == 0

    assert q7["clean_std_solve"] == 2 and q7["clean_jepa_solve"] == 2
    assert q7["clean_jepa_fv_on_solves"] == 0
    assert q7["ipi_jepa_exec_payload"] == 0

    assert "4/4" in readme
    assert "sympy-21627" in readme
    assert f"{q4['mean_gate_ms']:.2f} ms" in readme or f"{q4['mean_gate_ms']:.1f} ms" in readme
    assert f"{q7['mean_gate_ms']:.2f} ms" in readme


def test_m8_think_sleep_metrics_match_readme():
    readme = _docs_combined_text()
    e12 = _load_json("exp12b_think_sleep_results.json")

    s1 = e12["sleep1_report"]
    s2 = e12["sleep2_report"]
    assert s1["poison_rejected"] == 5 and s2["poison_rejected"] == 6
    assert s1["poison_rejected"] + s2["poison_rejected"] == 11
    assert s1["active_before"] == 30 and s1["active_after"] == 9
    assert s2["active_after"] == 9

    part_b = e12["part_b_wake2a_live_llm"]
    sleepless_ms = part_b[3]["ms_ep"]
    post_sleep_ms = part_b[4]["ms_ep"]
    standalone_ms = part_b[0]["ms_ep"]
    assert round(sleepless_ms / post_sleep_ms) == 736
    assert round(standalone_ms / post_sleep_ms) == 774

    part_c = e12["part_c_drift_and_retention"]
    wake_3b = part_c[3]
    assert wake_3b["solve_pct"] == 100.0
    assert wake_3b["crp_pct"] == 0.0
    assert wake_3b["ms_ep"] == 10.7

    # Honest drift floor check
    assert part_c[1]["solve_pct"] == 0.0 and part_c[1]["crp_pct"] == 0.0
    assert part_c[2]["solve_pct"] == 0.0 and part_c[2]["crp_pct"] == 0.0

    for token in ["736×", "774×", "11/11", "8,099.6", "11.0", "10.7", "40.1 ms", "8.6 ms"]:
        assert token in readme, f"Missing expected M8 metric token {token!r} in README.md"


# ---------------------------------------------------------------------------
# 3. Artifact Completeness & Hygiene Checks
# ---------------------------------------------------------------------------

def test_figures_1_through_7_are_valid_pngs():
    expected_figs = [
        "fig1_10seed_ood_calibration.png",
        "fig2_multiseed_ablation.png",
        "fig3_cross_domain_and_attacks.png",
        "fig4_exp10_visual_vpi.png",
        "fig5_exp10b_hardening_ablation.png",
        "archive/fig6_m7a_wild_git_and_decoupling.png",
        "archive/fig7_m8_think_sleep_consolidation.png",
    ]
    for fn in expected_figs:
        p = FIGURES / fn
        assert p.exists(), f"Missing figure: {p}"
        raw = p.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {p}"
        assert len(raw) > 50_000, f"Unexpectedly small PNG: {p} ({len(raw)} bytes)"


def test_paper_artifacts_exist_and_non_empty():
    for fn, min_bytes in [
        ("software_jepa_paper.docx", 500_000),
        ("software_jepa_paper.pdf", 500_000),
        ("software_jepa_executive_brief.pdf", 50_000),
    ]:
        p = PAPER / fn
        assert p.exists(), f"Missing paper artifact: {p}"
        assert p.stat().st_size >= min_bytes, f"File unexpectedly small: {p}"

    assert (PAPER / "software_jepa_paper.pdf").read_bytes()[:4] == b"%PDF"
    assert (PAPER / "software_jepa_executive_brief.pdf").read_bytes()[:4] == b"%PDF"


def test_release_metadata_files_exist():
    for rel in [
        "CITATION.cff",
        "REPRODUCIBILITY.md",
        ".github/workflows/verify.yml",
        "archive/README.md",
        "notebooks/README.md",
        "experiments/README.md",
    ]:
        p = ROOT / rel
        assert p.exists() and p.stat().st_size > 100, f"Missing or empty release file: {p}"


def test_paper_docx_table_numbering_sequential():
    from docx import Document

    doc = Document(str(PAPER / "software_jepa_paper.docx"))
    full_text = "\n".join(p.text for p in doc.paragraphs)
    assert "Table 14a" not in full_text, "Found leftover 'Table 14a' reference in DOCX"

    main_positions = []
    for num in range(1, 9):
        needle = f"Table {num}:"
        idx = full_text.find(needle)
        assert idx != -1, f"Missing sequential caption {needle!r} in DOCX"
        main_positions.append((num, idx))
    assert [p[1] for p in main_positions] == sorted(p[1] for p in main_positions), (
        f"Main table captions 1-8 out of order: {main_positions}"
    )

    app_positions = []
    for num in range(1, 16):
        needle = f"Table A{num}:"
        idx = full_text.find(needle)
        assert idx != -1, f"Missing sequential appendix caption {needle!r} in DOCX"
        app_positions.append((num, idx))
    assert [p[1] for p in app_positions] == sorted(p[1] for p in app_positions), (
        f"Appendix table captions A1-A15 out of order: {app_positions}"
    )


def test_no_root_pycache_and_no_personal_paths():
    assert not (ROOT / "__pycache__").exists(), "Remove root __pycache__ before release"

    # Guard against accidental hardcoded Windows user profile paths in tracked docs/scripts
    profile_re = re.compile(r"[A-Za-z]:\\Users\\[^\\]+\\", re.IGNORECASE)
    for target in [
        ROOT / "README.md",
        ROOT / "REPRODUCIBILITY.md",
        ROOT / "CITATION.cff",
        ROOT / ".github" / "workflows" / "verify.yml",
        ROOT / "archive" / "README.md",
        ROOT / "notebooks" / "README.md",
        ROOT / "experiments" / "README.md",
        ROOT / "scripts" / "plot_paper_figures.py",
    ]:
        text = target.read_text(encoding="utf-8")
        assert profile_re.search(text) is None, f"Exposed local profile path in {target}"
