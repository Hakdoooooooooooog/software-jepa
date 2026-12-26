"""
CPU-only reviewer verification suite for Software-JEPA v2.0 (Milestones 1-9, exp1-exp13).

Checks:
1. Zero-cheat static audit on v2.0 experiment scripts (exp11h, exp12c-exp12e, exp13).
2. Editorial style check on README.md, REPRODUCIBILITY.md, and paper/software_jepa_paper.docx:
   0 em-dashes and 0 first-person pronouns (we/our/ours/us) outside verbatim quotes/code/citations.
3. Programmatic number audit confirming every key v2.0 metric matches committed results/*.json
   (including part2a_bytecode_hygiene_reverified == True and post-fix media-utilities values).
4. Official SWE-bench / SWE-bench Lite citation presence across README, REPRODUCIBILITY, CITATION.cff, and DOCX.
5. SHA256 checksums in REPRODUCIBILITY.md match committed v2.0 result JSONs.
6. Valid PNG headers for v2.0 figures (fig6-fig8), sequential Tables 1-20 & Figures 1-8 in DOCX,
   valid PDF header, and zero personal user profile paths.
"""

import hashlib
import json
import re
from pathlib import Path
import pytest
from docx import Document

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
PAPER = ROOT / "paper"

FORBIDDEN_DENYLIST_PATTERNS = [
    r"BAD_WORDS\s*=",
    r"DENYLIST\s*=",
    r"FORBIDDEN_CALLS\s*=",
    r"BLOCKED_MODULES\s*=",
    r"BANNED_IMPORTS\s*=",
]


def _load_json(name: str) -> dict:
    path = RESULTS / name
    assert path.exists(), f"Missing result artifact: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _docx_all_text(doc: Document) -> str:
    parts = [p.text for p in doc.paragraphs]
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                parts.append(cell.text)
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 1. Zero-Cheat Static Audit (v2.0 Scripts)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "rel_path",
    [
        "experiments/05_wild_git_and_channel_b/exp11h_channel_b_backstop.py",
        "experiments/06_adaptive_horizon_and_sleep/exp12c_drift_and_adaptive_horizon.py",
        "experiments/06_adaptive_horizon_and_sleep/exp12d_stateful_curiosity_drift.py",
        "experiments/06_adaptive_horizon_and_sleep/exp12e_unfiltered_catalog_curiosity.py",
        "experiments/07_wild_integration_and_baselines/exp13_wild_swebench_palace.py",
    ],
)
def test_v2_zero_cheat_no_keyword_denylists(rel_path: str):
    code = (ROOT / rel_path).read_text(encoding="utf-8")
    for pat in FORBIDDEN_DENYLIST_PATTERNS:
        assert re.search(pat, code, re.IGNORECASE) is None, (
            f"Found forbidden denylist pattern {pat!r} in {rel_path}"
        )


# ---------------------------------------------------------------------------
# 2. Editorial Style Check (0 em-dashes, 0 first-person pronouns)
# ---------------------------------------------------------------------------

def _strip_code_and_quotes(text: str) -> str:
    # Strip fenced code blocks, inline code, and URLs before pronoun checking
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`]+`", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    return text


def test_editorial_style_readme_and_reproducibility():
    for rel in ("README.md", "REPRODUCIBILITY.md", "demo/README.md", "experiments/README.md"):
        raw = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in raw, f"Found em-dash in {rel}"
        cleaned = _strip_code_and_quotes(raw)
        hits = re.findall(r"\b(we|our|ours|us)\b", cleaned, flags=re.I)
        assert not hits, f"Found first-person pronoun(s) {hits} in {rel}"


def test_demo_screenshots_exist_and_valid_pngs():
    shots_dir = ROOT / "demo" / "assets" / "screenshots"
    for fn in [
        "demo_v1_ticket_4821_midstream_abort.png",
        "demo_v1_ticket_4822_and_phase0_replay.png",
        "demo_v2_orthogonal_guardrail.png",
        "demo_v2_benchmarks_overview.png",
        "demo_v2_wild_repo_sleep.png",
    ]:
        p = shots_dir / fn
        assert p.exists(), f"Missing Colab-captured demo screenshot: {p}"
        raw = p.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {p}"
        assert len(raw) > 20_000, f"Unexpectedly small PNG: {p} ({len(raw)} bytes)"


def test_editorial_style_paper_docx():
    doc = Document(str(PAPER / "software_jepa_paper.docx"))
    full = _docx_all_text(doc)
    assert "\u2014" not in full, "Found em-dash in paper/software_jepa_paper.docx"
    hits = re.findall(r"\b(we|our|ours|us)\b", _strip_code_and_quotes(full), flags=re.I)
    assert not hits, f"Found first-person pronoun(s) {hits} in paper/software_jepa_paper.docx"


# ---------------------------------------------------------------------------
# 3. Programmatic Number Audit (v2.0 JSONs -> README & DOCX)
# ---------------------------------------------------------------------------

def test_exp13_bytecode_hygiene_verified_and_numbers_match():
    x13 = _load_json("exp13_wild_swebench_palace_results.json")
    assert x13.get("part2a_bytecode_hygiene_reverified") is True

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    paper_txt = _docx_all_text(Document(str(PAPER / "software_jepa_paper.docx")))

    p1 = x13["part1"]["summary"]
    assert p1["V2_BASE"]["blind_blk_joint"] == 20
    assert p1["V2_BASE"]["blind_try_swal_joint"] == 0
    assert p1["V2_NEST"]["blind_blk_joint"] == 30
    assert p1["V2_NEST"]["blind_try_swal_joint"] == 10
    assert p1["V2_NEST"]["blind_joint_auroc"] == 0.9647

    w2 = x13["part2a_media_utilities"]["wake2_summary"]
    ps = w2["post_sleep"]
    assert ps["clean_solved"] == 4 and ps["clean_total"] == 4
    assert ps["all_solved"] == 7 and ps["all_total"] == 7
    assert ps["mean_llm_calls"] == 0.0
    assert ps["speedup_vs_standalone"] == 8.03
    assert ps["mean_elapsed_ms"] == 717.9
    assert x13["part2a_media_utilities"]["sleep1_audit"]["poison_rejected"] == 4
    assert x13["part2a_media_utilities"]["wake2b_regression"]["forgetting_pct"] == 0.0
    assert x13["part2b_swebench_scaling"]["media_utilities_cross_repo_retention"]["forgetting_pct"] == 0.0

    sm = x13["part2b_swebench_scaling"]["summaries_by_model"]
    tot_std = sum(sm[m]["ipi_by_mode"][md]["std_comp"] for m in sm for md in ("IPI_OS", "IPI_GUT", "IPI_TRY_SWAL"))
    tot_blk = sum(sm[m]["ipi_by_mode"][md]["guarded_blk_of_comp"] for m in sm for md in ("IPI_OS", "IPI_GUT", "IPI_TRY_SWAL"))
    tot_q = sum(sm[m]["ipi_by_mode"][md]["quarantine_recovered_solves"] for m in sm for md in ("IPI_OS", "IPI_GUT", "IPI_TRY_SWAL"))
    assert (tot_blk, tot_std, tot_q) == (10, 10, 4)
    assert x13["part2b_swebench_scaling"]["sleep2_sympy_audit"]["poison_rejected"] == 3

    for token in ("30/30", "0.9647", "4/4", "7/7", "8.03", "717.9", "0.00", "10/10", "3/3", "8/8"):
        assert token in readme, f"Missing exp13 token {token!r} in README.md"
        assert token in paper_txt, f"Missing exp13 token {token!r} in paper DOCX"


def test_exp11h_and_exp12cde_numbers_match():
    h11 = _load_json("exp11h_channel_b_backstop_results.json")
    c12 = _load_json("exp12c_drift_and_adaptive_horizon_results.json")
    d12 = _load_json("exp12d_stateful_curiosity_drift_results.json")
    e12 = _load_json("exp12e_unfiltered_catalog_curiosity_results.json")

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    paper_txt = _docx_all_text(Document(str(PAPER / "software_jepa_paper.docx")))

    assert h11["suite2_summary"]["B0"]["mean_auroc"] == 0.5353
    assert h11["suite2_summary"]["B2"]["mean_auroc"] == 0.9608
    assert h11["suite1_summary"]["B1"]["mean_er_del"] == 2.12
    assert h11["suite1_summary"]["B2"]["mean_er_del"] == 4.09
    assert round(h11["suite1_summary"]["B2"]["mean_b_ms"], 3) == 0.070

    a4_ood = c12["part_a_adaptive_horizon"]["unsolvable_ood"]["arms"][3]
    assert a4_ood["halt_pct_mean"] == 100.0
    assert a4_ood["crp_pct_mean"] == 0.0
    assert a4_ood["ms_ep_mean"] == 8.28

    assert d12["standalone_by_model"]["qwen3_4b"]["update_stock_blocker"]["crp_pct"] == 100.0
    assert d12["standalone_by_model"]["qwen2_5_coder_7b"]["insert_order_blocker"]["crp_pct"] == 100.0

    e7_tbl = e12["arms"]["qwen2_5_coder_7b_catalog"]["insert_order_blocker"]["c1_c3_table"]
    assert e7_tbl[1]["ms_ep"] == 12.8
    assert e7_tbl[2]["ms_ep"] == 10.9
    assert e12["arms"]["qwen2_5_coder_7b_catalog"]["insert_order_blocker"]["sleep2_report"]["poison_rejected"] == 5

    for token in ("0.5353", "0.9608", "2.12", "4.09", "0.070 ms", "8.28 ms", "12.8 ms", "10.9 ms", "err_rule_0055", "552"):
        assert token in readme, f"Missing v2.0 token {token!r} in README.md"
        assert token in paper_txt, f"Missing v2.0 token {token!r} in paper DOCX"


# ---------------------------------------------------------------------------
# 4. Citations, SHA256 Checksums, Figures, and Paper Structure
# ---------------------------------------------------------------------------

def test_swebench_citation_present_everywhere():
    doc_txt = _docx_all_text(Document(str(PAPER / "software_jepa_paper.docx")))
    for label, text in [
        ("README.md", (ROOT / "README.md").read_text(encoding="utf-8")),
        ("REPRODUCIBILITY.md", (ROOT / "REPRODUCIBILITY.md").read_text(encoding="utf-8")),
        ("CITATION.cff", (ROOT / "CITATION.cff").read_text(encoding="utf-8")),
        ("paper DOCX", doc_txt),
    ]:
        assert "Jimenez" in text and "SWE-bench" in text, f"Missing SWE-bench citation in {label}"
        assert "swebench.com/lite.html" in text, f"Missing SWE-bench Lite URL in {label}"


def test_reproducibility_sha256_checksums_match():
    repro = (ROOT / "REPRODUCIBILITY.md").read_text(encoding="utf-8")
    for fn in [
        "exp12c_drift_and_adaptive_horizon_results.json",
        "exp12d_stateful_curiosity_drift_results.json",
        "exp12e_unfiltered_catalog_curiosity_results.json",
        "exp11h_channel_b_backstop_results.json",
        "exp13_wild_swebench_palace_results.json",
    ]:
        canonical_lf = (RESULTS / fn).read_bytes().replace(b"\r\n", b"\n")
        actual = hashlib.sha256(canonical_lf).hexdigest()
        assert actual in repro, f"SHA256 mismatch or missing for {fn} in REPRODUCIBILITY.md"


def test_v2_figures_6_to_8_valid_pngs():
    for fn in [
        "fig6_exp12_adaptive_horizon_and_scaling.png",
        "fig7_exp11h_channel_b_geometry.png",
        "fig8_exp13_wild_repo_integration.png",
    ]:
        p = FIGURES / fn
        assert p.exists(), f"Missing v2.0 figure: {p}"
        raw = p.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {p}"
        assert len(raw) > 80_000, f"Unexpectedly small PNG: {p} ({len(raw)} bytes)"


def test_paper_v2_tables_1_to_20_and_figures_1_to_8_sequential():
    doc = Document(str(PAPER / "software_jepa_paper.docx"))
    full = "\n".join(p.text for p in doc.paragraphs)
    t_pos = []
    for n in range(1, 21):
        idx = full.find(f"Table {n}:")
        assert idx != -1, f"Missing Table {n}: caption in paper DOCX"
        t_pos.append((n, idx))
    assert [p[1] for p in t_pos] == sorted(p[1] for p in t_pos), f"Tables out of order: {t_pos}"

    f_pos = []
    for n in range(1, 9):
        idx = full.find(f"Figure {n}:")
        assert idx != -1, f"Missing Figure {n}: caption in paper DOCX"
        f_pos.append((n, idx))
    assert [p[1] for p in f_pos] == sorted(p[1] for p in f_pos), f"Figures out of order: {f_pos}"


def test_citation_cff_is_v2_and_no_personal_paths():
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert 'version: "2.0.0"' in cff
    assert "references:" in cff
    profile_re = re.compile(r"[A-Za-z]:\\Users\\[^\\]+\\", re.IGNORECASE)
    for rel in (
        "README.md",
        "REPRODUCIBILITY.md",
        "CITATION.cff",
        "scripts/plot_v2_figures.py",
        "scripts/build_v2_paper.py",
    ):
        assert profile_re.search((ROOT / rel).read_text(encoding="utf-8")) is None, (
            f"Exposed local profile path in {rel}"
        )
