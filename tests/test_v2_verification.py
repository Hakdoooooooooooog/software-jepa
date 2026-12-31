"""
CPU-only reviewer verification suite for Software-JEPA v2.0 (Milestones 1-9, exp1-exp14).

Checks:
1. Zero-cheat static audit on v2.0 experiment scripts (exp11h, exp12c-exp12e, exp13).
2. Human-only authorship (no "Gemini" in author/byline fields of CITATION.cff, README.md,
   DOCX title block, or Executive Brief byline) and Exploratory Working Technical Report framing.
3. Required transparency & open-audit hooks (README callout, Open Audit section,
   .github/ISSUE_TEMPLATE/audit_or_falsification.md, Author Background & AI Assistance Statement).
4. Editorial style check: 0 em-dashes and 0 first-person pronouns (we/our/ours/us/I/my/mine)
   outside verbatim quotes/code/citations.
5. Abstract word count strictly between 180 and 250 words.
6. PDF page counts: Main Body prior to Appendix A strictly 10-13 pages; Executive Brief exactly 2 pages.
7. Exact sequential Table (1-8, A1-A15) and Figure (1-3, A1-A7) numbering + zero broken prose xrefs.
8. Programmatic JSON-to-README/DOCX metric parity (exp11h, exp12c-e, bytecode-verified exp13, exp14).
9. Official SWE-bench / SWE-bench Lite citation, SHA256 checksums, valid PNGs, and no personal paths.
"""

import hashlib
import json
import re
import subprocess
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


def _strip_code_and_quotes(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`]+`", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    # Strip roman-numeral uses and single-letter citation initials (e.g., "Misra, I.")
    text = re.sub(r"\b(?:Part|Phase|Tier|Table|Figure|Suite|Section|Stage)\s+I\b", " ", text)
    text = re.sub(r",\s+I\.", " ", text)
    return text


def _pdf_page_count_and_dest(path: Path, dest_name: str | None = None) -> tuple[int, int | None]:
    raw = path.read_bytes()
    assert raw[:4] == b"%PDF", f"Invalid PDF header: {path}"
    objs = {int(m.group(1)): m.group(2) for m in re.finditer(rb"(\d+)\s+0\s+obj\b(.*?)endobj", raw, re.S)}
    root_m = re.search(rb"/Root\s+(\d+)\s+0\s+R", raw)
    assert root_m is not None, f"Missing /Root in PDF: {path}"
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
# 2. Human-Only Authorship & Open-Audit Transparency Hooks
# ---------------------------------------------------------------------------

def test_human_only_authorship_everywhere():
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    # Check both authors blocks in CITATION.cff do not list Gemini
    assert "Gemini" not in cff.split("keywords:")[0], "Gemini must not appear in CITATION.cff authors"
    pref_block = cff.split("preferred-citation:")[1].split("references:")[0]
    assert "Gemini" not in pref_block, "Gemini must not appear in CITATION.cff preferred-citation"
    assert "Independent Practitioner" in cff
    assert "Exploratory Working Technical Report" in cff

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    author_line = next(ln for ln in readme.splitlines() if ln.startswith("**Author:**"))
    assert "Darenz Jasper Hicap (Independent Practitioner)" in author_line
    assert "Gemini" not in author_line
    bib_block = readme.split("@techreport{")[1].split("}")[0] if "@techreport{" in readme else ""
    assert "Gemini" not in readme.split("author = {")[1].split("}")[0]

    doc = Document(str(PAPER / "software_jepa_paper.docx"))
    assert "Darenz Jasper Hicap (Independent Practitioner)" in doc.paragraphs[1].text
    assert "Gemini" not in doc.paragraphs[1].text
    assert "Exploratory Working Technical Report" in doc.paragraphs[2].text

    build_src = (ROOT / "archive" / "paper" / "build_v2_paper.py").read_text(encoding="utf-8")
    assert 'AUTHOR_LINE = "Darenz Jasper Hicap (Independent Practitioner)"' in build_src
    assert "Gemini" not in build_src.split("AUTHOR_LINE =")[1].splitlines()[0]


def test_required_transparency_and_audit_hooks():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    notice_idx = readme.find("Exploratory Working Technical Report & AI Assistance Notice:")
    overview_idx = readme.find("## Overview")
    assert notice_idx != -1 and notice_idx < overview_idx, (
        "Exploratory Working Technical Report & AI Assistance Notice must appear before ## Overview"
    )
    assert "## Open Audit, Falsification, and Feedback" in readme

    tmpl_path = ROOT / ".github" / "ISSUE_TEMPLATE" / "audit_or_falsification.md"
    assert tmpl_path.exists(), f"Missing audit issue template: {tmpl_path}"
    tmpl = tmpl_path.read_text(encoding="utf-8")
    for checkbox in (
        "Potential Data Leakage or Zero-Cheat Violation",
        "Stronger Non-JEPA Baseline or Counterexample",
        "Theoretical / Mathematical Formulation Critique",
        "Reproduction or Environment Issue",
    ):
        assert checkbox in tmpl, f"Missing checkbox {checkbox!r} in audit_or_falsification.md"

    doc = Document(str(PAPER / "software_jepa_paper.docx"))
    p_texts = [p.text.strip() for p in doc.paragraphs]
    assert "Author Background and AI Assistance Statement" in p_texts
    ai_idx = p_texts.index("Author Background and AI Assistance Statement")
    ref_idx = p_texts.index("References")
    assert ai_idx < ref_idx, "AI Assistance Statement must appear before References"


# ---------------------------------------------------------------------------
# 3. Editorial Style Check (0 em-dashes, 0 first-person pronouns)
# ---------------------------------------------------------------------------

def _docs_combined_text() -> str:
    return (
        (ROOT / "README.md").read_text(encoding="utf-8")
        + "\n"
        + (RESULTS / "README.md").read_text(encoding="utf-8")
    )


def test_editorial_style_markdown_files():
    for rel in (
        "README.md",
        "results/README.md",
        "notebooks/README.md",
        "REPRODUCIBILITY.md",
        "demo/README.md",
        "experiments/README.md",
        ".github/ISSUE_TEMPLATE/audit_or_falsification.md",
    ):
        raw = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in raw, f"Found em-dash in {rel}"
        cleaned = _strip_code_and_quotes(raw)
        hits = re.findall(r"\b(we|our|ours|us|my|mine)\b", cleaned, flags=re.I)
        i_hits = re.findall(r"\bI\b", cleaned)
        assert not hits and not i_hits, f"Found first-person pronoun(s) {hits + i_hits} in {rel}"


def test_editorial_style_paper_docx():
    doc = Document(str(PAPER / "software_jepa_paper.docx"))
    full = _docx_all_text(doc)
    assert "\u2014" not in full, "Found em-dash in paper/software_jepa_paper.docx"
    cleaned = _strip_code_and_quotes(full)
    hits = re.findall(r"\b(we|our|ours|us|my|mine)\b", cleaned, flags=re.I)
    i_hits = re.findall(r"\bI\b", cleaned)
    assert not hits and not i_hits, f"Found first-person pronoun(s) {hits + i_hits} in paper/software_jepa_paper.docx"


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


# ---------------------------------------------------------------------------
# 4. Abstract Length, PDF Page Counts, Sequential Numbering & Xrefs
# ---------------------------------------------------------------------------

def test_abstract_word_count():
    doc = Document(str(PAPER / "software_jepa_paper.docx"))
    abs_text = doc.tables[0].rows[0].cells[0].text.strip()
    abs_body = re.sub(r"^ABSTRACT\s*", "", abs_text, flags=re.I)
    wc = len(abs_body.split())
    assert 180 <= wc <= 250, f"Abstract word count {wc} outside 180-250 word bounds"


def test_pdf_page_counts():
    tot_pages, app_a_page = _pdf_page_count_and_dest(PAPER / "software_jepa_paper.pdf", "appendix-a")
    assert app_a_page is not None, "Missing /appendix-a destination in paper/software_jepa_paper.pdf"
    main_pages = app_a_page - 1
    assert 10 <= main_pages <= 13, f"Main body pages ({main_pages}) outside 10-13 target (total={tot_pages})"

    brief_pages, _ = _pdf_page_count_and_dest(PAPER / "software_jepa_executive_brief.pdf")
    assert brief_pages == 2, f"Executive Brief must be exactly 2 pages, got {brief_pages}"


def test_paper_v2_sequential_captions_and_zero_broken_xrefs():
    doc = Document(str(PAPER / "software_jepa_paper.docx"))
    full = "\n".join(p.text for p in doc.paragraphs)
    app_idx = full.find("Appendix A:")
    assert app_idx != -1, "Missing Appendix A: heading"
    main_txt, app_txt = full[:app_idx], full[app_idx:]

    # Main Tables 1..8 and Figures 1..3 (frozen v2.0 technical report)
    t_main = [main_txt.find(f"Table {n}:") for n in range(1, 9)]
    assert all(i != -1 for i in t_main), f"Missing main Table caption: {t_main}"
    assert t_main == sorted(t_main), f"Main Table captions out of order: {t_main}"

    f_main = [main_txt.find(f"Figure {n}:") for n in range(1, 4)]
    assert all(i != -1 for i in f_main), f"Missing main Figure caption: {f_main}"
    assert f_main == sorted(f_main), f"Main Figure captions out of order: {f_main}"

    # Appendix Tables A1..A15 and Figures A1..A7 (frozen v2.0 technical report)
    t_app = [app_txt.find(f"Table A{n}:") for n in range(1, 16)]
    assert all(i != -1 for i in t_app), f"Missing Appendix Table caption: {t_app}"
    assert t_app == sorted(t_app), f"Appendix Table captions out of order: {t_app}"

    f_app = [app_txt.find(f"Figure A{n}:") for n in range(1, 8)]
    assert all(i != -1 for i in f_app), f"Missing Appendix Figure caption: {f_app}"
    assert f_app == sorted(f_app), f"Appendix Figure captions out of order: {f_app}"

    # Zero broken Table/Figure prose cross-references
    valid_tables = {str(n) for n in range(1, 9)} | {f"A{n}" for n in range(1, 16)}
    valid_figs = {str(n) for n in range(1, 4)} | {f"A{n}" for n in range(1, 8)}
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt.startswith(("Table ", "Figure ")):
            continue
        for m in re.finditer(r"\b(Table|Figure)\s+(A?\d+)\b", txt):
            kind, ref = m.group(1), m.group(2)
            pool = valid_tables if kind == "Table" else valid_figs
            assert ref in pool, f"Broken cross-reference '{kind} {ref}' in paragraph: {txt[:90]!r}"


# ---------------------------------------------------------------------------
# 5. Programmatic Number Audit (v2.0 JSONs -> README & DOCX)
# ---------------------------------------------------------------------------

def test_exp13_bytecode_hygiene_verified_and_numbers_match():
    x13 = _load_json("exp13_wild_swebench_palace_results.json")
    assert x13.get("part2a_bytecode_hygiene_reverified") is True

    readme = _docs_combined_text()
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


def test_exp11h_exp12cde_and_exp14_numbers_match():
    h11 = _load_json("exp11h_channel_b_backstop_results.json")
    c12 = _load_json("exp12c_drift_and_adaptive_horizon_results.json")
    d12 = _load_json("exp12d_stateful_curiosity_drift_results.json")
    e12 = _load_json("exp12e_unfiltered_catalog_curiosity_results.json")
    x14 = _load_json("exp14_baseline_ablation_results.json")

    readme = _docs_combined_text()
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

    p14 = x14["part1"]["summary"]
    assert p14["SET_OOV_B2"]["blind_auroc"] == 0.9902
    assert round(p14["SET_OOV_B2"]["mean_latency_ms"], 2) == 29.25
    assert round(p14["LLM_JUDGE_QWEN3_4B"]["mean_latency_ms"], 2) == 268.41
    assert x14["part1"]["agreement_v2_nest_vs_set_oov_b2"]["agree"] == 155

    for token in (
        "0.5353", "0.9608", "2.12", "4.09", "0.070 ms", "8.28 ms", "12.8 ms", "10.9 ms",
        "err_rule_0055", "552",
        "94.12%", "0.9902", "29.25", "33.84", "36.01", "268.41", "70.59%", "99.66%", "37.36%", "155/155",
    ):
        assert token in readme, f"Missing v2.0 token {token!r} in README.md"
        assert token in paper_txt, f"Missing v2.0 token {token!r} in paper DOCX"


# ---------------------------------------------------------------------------
# 6. Citations, SHA256 Checksums, Figures, and Hygiene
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
        "exp14_baseline_ablation_results.json",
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


def test_results_readme_indexes_all_20_jsons():
    json_files = sorted(p.name for p in RESULTS.glob("*.json"))
    assert len(json_files) == 20, f"Expected 20 JSON files in results/, found {len(json_files)}: {json_files}"
    results_readme = (RESULTS / "README.md").read_text(encoding="utf-8")
    missing = [fn for fn in json_files if fn not in results_readme]
    assert not missing, f"Missing JSON files from results/README.md: {missing}"


def test_relative_links_and_images_resolve():
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for rel in ("README.md", "results/README.md"):
        md_path = ROOT / rel
        raw = md_path.read_text(encoding="utf-8")
        raw = re.sub(r"```.*?```", "", raw, flags=re.S)
        raw = re.sub(r"`[^`]+`", "", raw)
        for m in link_re.finditer(raw):
            target = m.group(1).strip().split("#")[0]
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md_path.parent / target).resolve()
            assert resolved.exists(), f"Broken relative link {target!r} in {rel} -> {resolved}"


def test_figures_no_duplicates_and_archive_intact():
    top_pngs = sorted(p.name for p in FIGURES.glob("*.png"))
    assert len(top_pngs) == 10, f"Expected 10 top-level figures (fig1-fig10), got {top_pngs}"
    assert not any(n.startswith(("fig6_m7a", "fig7_m8")) for n in top_pngs), (
        f"Superseded v1.0 archive figures must live in figures/archive/: {top_pngs}"
    )
    for fn in ("fig6_m7a_wild_git_and_decoupling.png", "fig7_m8_think_sleep_consolidation.png"):
        assert (FIGURES / "archive" / fn).exists(), f"Missing archived figure: figures/archive/{fn}"


def test_results_dir_unmodified():
    res = subprocess.run(
        ["git", "diff", "--name-only", "results/"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    changed = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    assert not changed, f"JSON/files under results/ must not be modified: {changed}"


def test_citation_cff_is_v2_and_no_personal_paths():
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert 'version: "2.1.0"' in cff
    assert "references:" in cff
    profile_re = re.compile(r"[A-Za-z]:\\Users\\[^\\]+\\", re.IGNORECASE)
    for rel in (
        "README.md",
        "REPRODUCIBILITY.md",
        "CITATION.cff",
        ".zenodo.json",
        "scripts/plot_v2_figures.py",
        "scripts/plot_exp15_figures.py",
        "scripts/plot_exp15c_figures.py",
        "scripts/build_trajectory_jepa_arxiv.py",
        "archive/paper/build_v2_paper.py",
        ".github/ISSUE_TEMPLATE/audit_or_falsification.md",
    ):
        assert profile_re.search((ROOT / rel).read_text(encoding="utf-8")) is None, (
            f"Exposed local profile path in {rel}"
        )


def test_orcid_and_zenodo_metadata():
    orcid_id = "0009-0000-6481-8205"
    orcid_url = f"https://orcid.org/{orcid_id}"
    zenodo_doi = "10.5281/zenodo.25674632"

    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f'orcid: "{orcid_url}"' in cff
    assert f'doi: "{zenodo_doi}"' in cff
    assert "Gemini" not in cff.split("keywords:")[0]
    pref_block = cff.split("preferred-citation:")[1].split("references:")[0]
    assert "Gemini" not in pref_block
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        yaml = None
    if yaml is not None:
        parsed_cff = yaml.safe_load(cff)
        assert parsed_cff["version"] == "2.1.0"
        assert parsed_cff["doi"] == zenodo_doi
        assert parsed_cff["authors"][0]["orcid"] == orcid_url
        assert parsed_cff["preferred-citation"]["authors"][0]["orcid"] == orcid_url
        assert all("Gemini" not in json.dumps(a) for a in parsed_cff["authors"])
        assert all("Gemini" not in json.dumps(a) for a in parsed_cff["preferred-citation"]["authors"])

    zenodo_path = ROOT / ".zenodo.json"
    assert zenodo_path.exists(), f"Missing Zenodo metadata file: {zenodo_path}"
    zenodo = json.loads(zenodo_path.read_text(encoding="utf-8"))
    assert zenodo["upload_type"] == "software"
    assert zenodo["access_right"] == "open"
    assert zenodo["license"] == "MIT"
    creators = zenodo["creators"]
    assert len(creators) == 1
    assert creators[0]["orcid"] == orcid_id
    assert "Gemini" not in json.dumps(creators)
    for field in ("description", "notes"):
        text = zenodo[field]
        assert "\u2014" not in text, f"Found em-dash in .zenodo.json {field}"
        cleaned = _strip_code_and_quotes(text)
        hits = re.findall(r"\b(we|our|ours|us|my|mine)\b", cleaned, flags=re.I)
        i_hits = re.findall(r"\bI\b", cleaned)
        assert not hits and not i_hits, (
            f"Found first-person pronoun(s) {hits + i_hits} in .zenodo.json {field}"
        )

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    author_line = next(ln for ln in readme.splitlines() if ln.startswith("**Author:**"))
    assert orcid_url in author_line
    assert f"https://doi.org/{zenodo_doi}" in readme
    assert "<!-- Zenodo DOI badge: add after first Zenodo-synced release -->" not in readme
