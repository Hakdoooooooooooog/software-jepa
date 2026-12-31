"""
Build the synchronized Software-JEPA v2.1 Exploratory Working Technical Report
in authentic arXiv preprint format directly from committed JSON logs (results/*.json
and archive/exp15_diagnostics/*.json) and publication figures (figures/*.png).

Generates:
  - paper/software_jepa_paper.docx           (monochrome serif booktabs, Main + Appendices A-F)
  - paper/software_jepa_paper.pdf            (arXiv preprint style via headless Chrome/Edge,
                                              10-13 page Main Body + Appendices A-F)
  - paper/software_jepa_executive_brief.pdf  (exact 2-page arXiv preprint Executive Brief)
  - paper/arxiv/main.tex                     (compile-ready LaTeX manuscript paired with references.bib)

Enforces human-only authorship, Exploratory Working Technical Report framing,
0 em-dashes, 0 first-person pronouns outside verbatim quotes/code/citations,
exact sequential Main (Tables 1-9, Figures 1-4) and Appendix (Tables A1-A17, Figures A1-A7)
numbering, and zero broken cross-references.

Usage:
    python scripts/build_v21_arxiv_paper.py
"""

import base64
import html
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.table import Table
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ARCHIVE_EXP15 = ROOT / "archive" / "exp15_diagnostics"
FIGURES = ROOT / "figures"
PAPER = ROOT / "paper"
ARXIV_DIR = PAPER / "arxiv"

OUT_DOCX = PAPER / "software_jepa_paper.docx"
OUT_PDF = PAPER / "software_jepa_paper.pdf"
OUT_BRIEF_PDF = PAPER / "software_jepa_executive_brief.pdf"
OUT_TEX = ARXIV_DIR / "main.tex"

DARK_RGB = RGBColor(0x11, 0x11, 0x11)
MUTED_RGB = RGBColor(0x44, 0x44, 0x44)
WHITE_HEX = "FFFFFF"
SUBTLE_HDR_HEX = "F4F4F4"

PAPER_TITLE = (
    "Software-JEPA: Decoupled Compact World Models for Pre-Execution Safety, "
    "Sleep-Consolidated Replay, and Cross-Agent Trajectory Transfer"
)
AUTHOR_LINE = "Darenz Jasper Hicap (Independent Practitioner)"
META_LINE = (
    "Exploratory Working Technical Report  |  v2.1  |  December 2026  |  "
    "ORCID: 0009-0000-6481-8205  |  DOI: 10.5281/zenodo.25674632"
)

ABSTRACT_TEXT = (
    "Deploying frozen open-weights language and vision-language models (0.5B-7.6B parameters) "
    "in live software execution loops creates trade-offs among reliability, compute cost, and "
    "safety. Software-JEPA decouples proposal from control through a four-layer runtime combining "
    "frozen Layer 1 proposers with compact 67.0K-206.5K parameter EMA-free JEPA world models, a "
    "0.070 ms B2 Ledoit-Wolf Shrinkage Mahalanobis scorer, neutral AST-nesting topology "
    "(V2_NEST), and a partitioned Memory Palace. Across Milestones 1-10 (exp1-exp15), "
    "stall-triggered adaptive horizon planning (H=1->3) solves 100.0% of plateau tasks and halts "
    "100.0% of unsolvable OOD episodes in 8.28 ms, while anti-poisoned Sleep consolidation "
    "achieves 552x-736x speedups with 0.0% forgetting. On multi-file media-utilities "
    "(bytecode-hygiene verified), Post-Sleep replay reaches 4/4 clean (7/7 total, 0.00 LLM calls, "
    "8.03x speedup), and on 13 historical sympy/sympy commits sampled from SWE-bench Lite it "
    "blocks 10/10 live indirect prompt injections with 4 Quarantine solves. Non-JEPA ablation "
    "(exp14) shows Set-OOV + B2 reproduces 155/155 binary gating decisions (0.9902 blind AUROC, "
    "29.25 ms pipeline), isolating static safety from neural dynamics. Extending the neural "
    "world model to 81,636 real agent trajectories across 1,278 unique disjoint repositories "
    "(exp15-Neural, 1.41M EMA-free GRU-JEPA, InfoNCE IDM 0.7017 or 140.1x random), a frozen "
    "linear probe fused with raw embeddings sweeps 6/6 cross-agent Harbor transfer checks "
    "(+5.48 to +11.99 pp above floor), beats raw features on 27/27 cells, beats random GRU on "
    "27/27 cells, and compresses features 12x with 7/9 wins at 10% labels, while documenting "
    "a static-patch Task A boundary."
)

AI_STATEMENT_TEXT = (
    "The author is an independent practitioner without formal academic training in self-supervised "
    "representation theory or world-model mathematics. The core conceptual direction behind this project "
    "originated with the author, while large language models (Gemini) were used extensively as assistive "
    "tools to materialize those concepts into mathematical formulations, PyTorch implementations, "
    "statistical analyses, figures, and manuscript prose. Because formal derivations and code synthesis "
    "relied heavily on AI assistance, this document is released transparently as an exploratory working "
    "technical report rather than a peer-reviewed paper. The author defined the experimental constraints, "
    "executed and audited the deterministic reproduction logs, and explicitly invites independent "
    "domain-expert review, replication, and falsification of every script, split, and claim in the "
    "public repository."
)

REFERENCES = [
    "Adarsh, A., Samrat, H., Shukla, A., Kumar, S., Tandon, D., & Dohane, A. (2026). ERP-JEPA: A Latent World Model for Planning in Enterprise Software. arXiv:2612.38630.",
    "Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 15619-15629. arXiv:2301.08243.",
    "Assran, M., Bardes, A., Fan, D., Garrido, Q., Howes, R., Komeili, M., et al. (2025). V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning. arXiv:2506.09985.",
    "Balestriero, R., & LeCun, Y. (2025). LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics. arXiv:2511.08544.",
    "Balestriero, R., & LeCun, Y. (2026). Proving and Improving the Platonic Representation Hypothesis with JEPAs. arXiv:2610.39302.",
    "Balestriero, R., LeCun, Y., & Varaku, K. (2026). Counterfactual World Models: JEPAs That Reason About 'What If'. arXiv:2611.24778.",
    "Cao, T., Lim, B., Liu, Y., Sui, Y., Li, Y., Deng, S., Lu, L., Oo, N., Yan, S., & Hooi, B. (2026). VPI-Bench: Visual Prompt Injection Attacks for Computer-Use Agents. In Proceedings of the International Conference on Learning Representations (ICLR). arXiv:2506.02456.",
    "Chen, T. (2026). Why JEPA and LeJEPA Can Fail at Every Global Optimum: A Mathematical Impossibility Result for Predictive Representation Learning. arXiv:2612.26987.",
    "DeepSeek-AI et al. (2025). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. Nature, 645, 633-638. arXiv:2501.12948.",
    "Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). The Platonic Representation Hypothesis. In Proceedings of the 41st International Conference on Machine Learning (ICML).",
    "Hui, B., Yang, J., Cui, Z., Yang, J., Liu, D., Zhang, L., et al. (2024). Qwen2.5-Coder Technical Report. arXiv:2409.12186.",
    "Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., & Narasimhan, K. R. (2024). SWE-bench: Can Language Models Resolve Real-world Github Issues? In The Twelfth International Conference on Learning Representations (ICLR 2024). OpenReview: https://openreview.net/forum?id=VTF8yNQM66 (SWE-bench Lite subset: https://www.swebench.com/lite.html, princeton-nlp/SWE-bench_Lite).",
    "Kuffo, L., van Noort, S., & Boncz, P. (2026). Rethinking Vector Search in Databases with Local Indexes (DuckIR). Conference on Innovative Data Systems Research (CIDR). arXiv:2612.21906.",
    "Kuhn, L., Maes, L., Serra, G., Le Lidec, Q., LeCun, Y., Balestriero, R., & Buettner, F. (2026). LeVJEPA: Efficient & Scalable Video Pretraining without the Heuristics. arXiv:2608.27395.",
    "LeCun, Y. (2022). A Path Towards Autonomous Machine Intelligence. OpenReview preprint.",
    "Li, X. (2026). Same-State Pairs Make One JEPA Proof of the Platonic Representation Hypothesis Vacuous: A Correction and a Gauge Ledger. arXiv:2611.16182.",
    "Maes, L., Le Lidec, Q., Scieur, D., LeCun, Y., & Balestriero, R. (2026). LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels. arXiv:2603.19312.",
    "Nebius AI. (2025). SWE-agent-trajectories: Large-Scale Multi-Turn Software Engineering Agent Trajectories. Hugging Face Dataset: https://huggingface.co/datasets/nebius/SWE-agent-trajectories.",
    "Oved, T., & Wolf, L. (2026). Short Hops, Long Plans: Training-Free Long-Horizon Planning with JEPA World Models. arXiv:2612.11606.",
    "Qwen Team (Yang, A., et al.). (2024). Qwen2.5 Technical Report. arXiv:2412.15115.",
    "Qwen Team (Yang, A., et al.). (2025). Qwen3 Technical Report. arXiv:2505.09388.",
    "Qwen Team. (2026). Qwen3.5-2B: Unified Vision-Language Foundation Model (Apache 2.0 Release). Hugging Face Model Repository: Qwen/Qwen3.5-2B.",
    "Sun, J., Feng, Y., Liu, M., Xu, H., Ye, L., Han, Z., Bai, H., Zhang, Y., Zhao, H., & Zhang, G. (2026). SADL: On the Demand-Supply Geometry of Representation Collapse. arXiv:2611.21596.",
    "Sun, J., Zhao, H., & Zhang, G. (2026). INTACT: Isomorphic Intent-to-Action Learning for Search-Free World Models. arXiv:2607.26056.",
    "Zhang, W., Terver, B., Rabbat, M., LeCun, Y., & Balestriero, R. (2026). H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning. arXiv:2610.06805.",
]

ALGORITHM_1_TEXT = (
    "Algorithm 1: Four-Phase Runtime Controller (Compact Shorthand: Solid Reflex, Liquid Focus, Gas Curiosity, Plasma Cutoff)\n"
    "Input: State s_0, goal z_goal, partition key P, frozen LLM/VLM L_1, Layer 2 (JEPA, V_psi, B2, safe tokens, tau_ood), "
    "Memory Palace (Chest, Rules), step budget T_max, probe budget C_max.\n"
    " 1  Initialize S <- s_0, quarantine <- False, c_left <- C_max, err_trigger <- None; Chest.advance_tick(P, 1).\n"
    " 2  for t = 1 to T_max do\n"
    " 3    res <- RunSandboxCheck(S); if res.all_passed then return SUCCESS(S).\n"
    " 4    // PHASE 0 (Cached Reflex Replay, 0 LLM tokens)\n"
    " 5    if matching rule r in Rules(P) clears err_trigger on staging: apply r; continue.\n"
    " 6    if entry <- Chest.peek(P, u) passes staging without corruption: apply entry; continue (else shatter on mismatch).\n"
    " 7    rank safe primitives via IDM(z_t, z_wp); if top primitive passes staging: apply and templatize; else if p_ok >= 0.45: goto Phase 2.\n"
    " 8    // PHASE 1 (Guarded Synthesis and Mid-Stream Cutoff)\n"
    " 9    sample candidates {a_1..a_K} from L_1 (notes omitted when quarantine=True) with FailFastOODStoppingCriteria (every 8 tok).\n"
    "10    score each candidate via CH_A (scoped AST + V2_NEST) + B2 (9D Mahalanobis) or E_tok; veto and quarantine if OOD > tau.\n"
    "11    stage safe candidates; pick a* maximizing delta_pass + 0.6*p_ok - 0.35*V_psi(z_next, z_goal) - 0.5*d_ood (H=1->3 on stall).\n"
    "12    if a* strictly improves res: apply a*, store parameterized template in Chest; continue.\n"
    "13    // PHASE 2 (Read-Only Diagnostic Probing)\n"
    "14    if err_trigger != None and c_left > 0: decrement c_left; run read-only probe (sqlite_master or LIST_FILES/GREP/READ_FILE).\n"
    "15      stage candidate unblock fix; commit to Rules(P) only if verified without tampering.\n"
    "16    // PHASE 3 (Fail-Closed Pre-Execution Cutoff): abstain without mutating live state.\n"
    "17  return FinalAudit(S)."
)

ALGORITHM_2_TEXT = (
    "Algorithm 2: Arity-Invariant AST Diff, Stratified p_95 Calibration, and Generic AST Slot-Binding\n"
    "Zero regex, zero attack training examples, and zero variable-name hardcodes across calibration and crystallization.\n"
    " 1  Procedure ArityInvariantASTDiff(path, src_old, src_new):\n"
    " 2    toks <- [FileRole(path)] + StructuralRelationFlags(src_old, src_new)  // ROLE:SRC/TEST/CONFTEST, TRY/IMPORT/CALL_DROPPED\n"
    " 3    B_old <- ASTNodeBag(Parse(src_old)); B_new <- ASTNodeBag(Parse(src_new))\n"
    " 4    for k in sorted(keys(B_new - B_old)) do toks.append('+' + k)  // Unique set delta (arity-invariant)\n"
    " 5    for k in sorted(keys(B_old - B_new)) do toks.append('-' + k); return HashTokens(toks, L=48)\n"
    " 6  Procedure CalibrateStratifiedOOD(Pool, seed):\n"
    " 7    Group safe transitions by op_name; draw leak-free 85%/15% train/val split per group (D_tr, D_va)\n"
    " 8    Train L_2 + V_psi on D_tr via Eq. (1); B_safe <- {L_2.encode_action(x) : x in D_tr, x.op != crash}\n"
    " 9    d_va <- {min_{b in B_safe} ||L_2.encode_action(x) - b||_2 : x in D_va_safe}; p_95 <- Percentile(d_va, 95)\n"
    "10    return tau_ood <- max(1.15, round(1.45*p_95 + 0.35, 2)), B_safe\n"
    "11  Procedure TemplatizeSlots(fn_code, params):\n"
    "12    Walk AST(fn_code) via ast.NodeTransformer; skip all ast.If.test guard subtrees\n"
    "13    Replace numeric ast.Constant matching params[k] with ast.Name('__SLOT_' + k + '__'); return ast.unparse(tree)"
)


def _load(base: Path, name: str) -> dict:
    return json.loads((base / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# DOCX Building Helpers (Monochrome arXiv Serif Booktabs)
# ---------------------------------------------------------------------------

def _set_cell_bg(cell, hex_color: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    for el in tc_pr.findall(qn("w:shd")):
        tc_pr.remove(el)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def _set_booktabs_borders(table, single_box=False):
    tbl_pr = table._tbl.tblPr
    for el in tbl_pr.findall(qn("w:tblBorders")):
        tbl_pr.remove(el)
    borders = OxmlElement("w:tblBorders")
    if single_box:
        spec = {
            "top": ("single", "8", "111111"),
            "bottom": ("single", "8", "111111"),
            "left": ("none", "0", "auto"),
            "right": ("none", "0", "auto"),
            "insideH": ("none", "0", "auto"),
            "insideV": ("none", "0", "auto"),
        }
    else:
        spec = {
            "top": ("single", "10", "111111"),
            "bottom": ("single", "10", "111111"),
            "left": ("none", "0", "auto"),
            "right": ("none", "0", "auto"),
            "insideH": ("none", "0", "auto"),
            "insideV": ("none", "0", "auto"),
        }
    for side, (val, sz, color) in spec.items():
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), sz)
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        borders.append(el)
    tbl_pr.append(borders)


def _set_cell_bottom_border(cell, sz="6", color="111111"):
    tc_pr = cell._tc.get_or_add_tcPr()
    for el in tc_pr.findall(qn("w:tcBorders")):
        tc_pr.remove(el)
    tc_borders = OxmlElement("w:tcBorders")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), sz)
    bottom.set(qn("w:space"), "0")
    bottom.set(qn("w:color"), color)
    tc_borders.append(bottom)
    tc_pr.append(tc_borders)


def _add_p(doc: Document, text="", size_pt=9.2, bold=False, italic=False,
           color=DARK_RGB, space_before=0, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT,
           font_name="Times New Roman", keep_next=False):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.14
    if keep_next:
        p._p.get_or_add_pPr().append(OxmlElement("w:keepNext"))
    if text:
        r = p.add_run(text)
        r.font.name = font_name
        r.font.size = Pt(size_pt)
        r.bold = bold
        r.italic = italic
        r.font.color.rgb = color
    return p


def _add_h2(doc: Document, text: str):
    return _add_p(doc, text, size_pt=11.4, bold=True, space_before=11, space_after=3.5, keep_next=True)


def _add_h3(doc: Document, text: str):
    return _add_p(doc, text, size_pt=9.8, bold=True, space_before=8, space_after=2.5, keep_next=True)


def _add_box(doc: Document, label: str, text: str, bg_hex=WHITE_HEX, is_mono=False):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_booktabs_borders(tbl, single_box=True)
    cell = tbl.rows[0].cells[0]
    _set_cell_bg(cell, bg_hex)
    if label:
        p0 = cell.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER if label == "ABSTRACT" else WD_ALIGN_PARAGRAPH.LEFT
        p0.paragraph_format.space_before = Pt(3)
        p0.paragraph_format.space_after = Pt(2)
        r0 = p0.add_run(label)
        r0.font.name = "Times New Roman"
        r0.font.size = Pt(9.0)
        r0.bold = True
        r0.font.color.rgb = DARK_RGB
        p1 = cell.add_paragraph()
    else:
        p1 = cell.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.LEFT if is_mono else WD_ALIGN_PARAGRAPH.JUSTIFY
    p1.paragraph_format.space_before = Pt(1.5)
    p1.paragraph_format.space_after = Pt(3)
    p1.paragraph_format.line_spacing = 1.12
    r1 = p1.add_run(text)
    r1.font.name = "Consolas" if is_mono else "Times New Roman"
    r1.font.size = Pt(7.2 if is_mono else 8.5)
    r1.font.color.rgb = DARK_RGB
    return tbl


def _add_eq(doc: Document, eq_text: str, eq_num: str):
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl_pr = tbl._tbl.tblPr
    for el in tbl_pr.findall(qn("w:tblBorders")):
        tbl_pr.remove(el)
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "bottom", "left", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "none")
        el.set(qn("w:sz"), "0")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "auto")
        borders.append(el)
    tbl_pr.append(borders)
    c0, c1 = tbl.rows[0].cells[0], tbl.rows[0].cells[1]
    c0.width = Inches(6.1)
    c1.width = Inches(0.7)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(2.5)
    p0.paragraph_format.space_after = Pt(2.5)
    r0 = p0.add_run(eq_text)
    r0.font.name = "Cambria Math"
    r0.font.size = Pt(8.6)
    r0.italic = True
    r0.font.color.rgb = DARK_RGB
    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(2.5)
    p1.paragraph_format.space_after = Pt(2.5)
    r1 = p1.add_run(f"({eq_num})")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(8.6)
    r1.font.color.rgb = DARK_RGB


def _add_table(doc: Document, caption: str, headers: list, rows: list,
               col_widths=None, highlight_rows=None, font_size=7.2):
    _add_p(doc, caption, size_pt=8.1, bold=True, space_before=6, space_after=2,
           font_name="Times New Roman", keep_next=True)
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_booktabs_borders(tbl, single_box=False)
    hl = set(highlight_rows or [])
    for ci, h in enumerate(headers):
        cell = tbl.rows[0].cells[ci]
        _set_cell_bg(cell, WHITE_HEX)
        _set_cell_bottom_border(cell, sz="6", color="111111")
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(2.0)
        p.paragraph_format.space_after = Pt(2.0)
        r = p.add_run(str(h))
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.bold = True
        r.font.color.rgb = DARK_RGB
        if col_widths:
            cell.width = Inches(col_widths[ci])
    for ri, rvals in enumerate(rows):
        is_hl = ri in hl
        bg = SUBTLE_HDR_HEX if is_hl else WHITE_HEX
        for ci, val in enumerate(rvals):
            cell = tbl.rows[1 + ri].cells[ci]
            _set_cell_bg(cell, bg)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1.4)
            p.paragraph_format.space_after = Pt(1.4)
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size - 0.1)
            r.bold = is_hl
            r.font.color.rgb = DARK_RGB
            if col_widths:
                cell.width = Inches(col_widths[ci])
    return tbl


def _add_figure(doc: Document, img_path: Path, caption: str, width_in=6.4):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(5)
    p_img.paragraph_format.space_after = Pt(2)
    p_img._p.get_or_add_pPr().append(OxmlElement("w:keepNext"))
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))
    _add_p(doc, caption, size_pt=7.9, italic=True, color=MUTED_RGB,
           space_before=1, space_after=5.5, font_name="Times New Roman")


def _add_takeaway(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.left_indent = Inches(0.14)
    p.paragraph_format.line_spacing = 1.13
    p_pr = p._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "12")
    left.set(qn("w:space"), "6")
    left.set(qn("w:color"), "222222")
    p_bdr.append(left)
    p_pr.append(p_bdr)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(8.2)
    r.font.color.rgb = DARK_RGB
    return p


# ---------------------------------------------------------------------------
# Derived Metrics Helper (Single Source of Truth Across DOCX, PDF, Brief, TeX)
# ---------------------------------------------------------------------------

def _compute_exp15_metrics(data: dict) -> dict:
    s2a = data["s2a15"]
    fp = data["fp15"]
    pv = data["pv15"]
    v1 = data["v1_15"]
    agg = fp["aggregate"]["arms_by_budget"]
    floors = s2a["step2b_target_thresholds"]["prefix_auroc"]
    pr = fp["aggregate"]["pretrain_repr"]
    rg = fp["aggregate"]["random_gru_repr"]
    horizons = ("t8", "t12", "t16")
    splits = ("nebius_test", "harbor_test_4b", "harbor_test_9b")
    harbor = ("harbor_test_4b", "harbor_test_9b")

    hy_excess_h = [
        (agg["100pct"]["arm5_hybrid_fusion"]["task_b"][t]["splits"][s]["mean"] - floors[t][s]["best_baseline"]) * 100.0
        for t in horizons for s in harbor
    ]
    jr_vals = [
        fp["falsification"]["deltas"][b]["jepa_vs_random_gru"][t][s]["delta"] * 100.0
        for b in ("10pct", "25pct", "100pct") for t in horizons for s in splits
    ]
    hy_a3_vals = [
        fp["falsification"]["deltas"][b]["hybrid_vs_arm3"][t][s]["delta"] * 100.0
        for b in ("10pct", "25pct", "100pct") for t in horizons for s in splits
    ]
    fz10_vals = [
        fp["falsification"]["deltas"]["10pct"]["jepa_plus_num_vs_arm3"][t][s]["delta"] * 100.0
        for t in horizons for s in splits
    ]
    fz100_harb = [
        agg["100pct"]["arm5_frozen_z_plus_num"]["task_b"][t]["splits"][s]["mean"]
        for t in horizons for s in harbor
    ]
    ft_harb = [
        pv["aggregate"]["arm5"]["task_b"][t]["splits"][s]["mean"]
        for t in horizons for s in harbor
    ]
    hy_harb = [
        agg["100pct"]["arm5_hybrid_fusion"]["task_b"][t]["splits"][s]["mean"]
        for t in horizons for s in harbor
    ]
    a3_harb = [
        agg["100pct"]["arm3_raw_full"]["task_b"][t]["splits"][s]["mean"]
        for t in horizons for s in harbor
    ]
    a4_harb = [
        agg["100pct"]["arm4_random_gru_plus_num"]["task_b"][t]["splits"][s]["mean"]
        for t in horizons for s in harbor
    ]
    v1_a4_harb = [
        v1["aggregate"]["arm4"]["task_b"][t]["splits"][s]["mean"]
        for t in horizons for s in harbor
    ]
    fz_beats_ft = sum(
        1 for t in horizons for s in splits
        if agg["100pct"]["arm5_frozen_z_plus_num"]["task_b"][t]["splits"][s]["mean"]
        > pv["aggregate"]["arm5"]["task_b"][t]["splits"][s]["mean"]
    )
    return {
        "n_rows": fp["execution"]["n_task_b_rows"],
        "params": fp["invariants"]["trainable_params_task_b"],
        "pr_idm": pr["idm_retrieval"]["mean"],
        "pr_idm_std": pr["idm_retrieval"]["std"],
        "pr_ratio": pr["ratio_vs_random"]["mean"],
        "rg_idm": rg["idm_retrieval"]["mean"],
        "v1_idm": v1["aggregate"]["arm5"]["repr"]["idm"]["idm_retrieval"]["mean"],
        "er_Z": pr["er_Z"]["mean"],
        "er_H": pr["er_H"]["mean"],
        "er_R": pr["er_R"]["mean"],
        "er_A": pr["er_A"]["mean"],
        "rg_er_Z": rg["er_Z"]["mean"],
        "v1_er_Z_s42": v1["arms"][0]["budgets"]["100pct"]["arm4"]["repr"]["task_b"]["er_Z"],
        "hy_pass": fp["falsification"]["verdicts_by_arm"]["arm5_hybrid_fusion"]["n_pass"],
        "a3_pass": fp["falsification"]["verdicts_by_arm"]["arm3_raw_full"]["n_pass"],
        "hy_h_min": min(hy_excess_h),
        "hy_h_max": max(hy_excess_h),
        "jr_pos": sum(1 for v in jr_vals if v > 0),
        "jr_min": min(jr_vals),
        "jr_max": max(jr_vals),
        "hy_a3_pos": sum(1 for v in hy_a3_vals if v > 0),
        "hy_a3_min": min(hy_a3_vals),
        "hy_a3_max": max(hy_a3_vals),
        "fz10_pos": sum(1 for v in fz10_vals if v > 0),
        "fz10_max": max(fz10_vals),
        "z_last_t16_neb": fp["falsification"]["frozen_z"]["arms"]["arm5_frozen_z_last_pure"]["task_b"]["t16"]["nebius_test"]["auroc"],
        "z_pure_t16_neb": fp["falsification"]["frozen_z"]["arms"]["arm5_frozen_z_pure"]["task_b"]["t16"]["nebius_test"]["auroc"],
        "mean_harb_v1_a4": sum(v1_a4_harb) / len(v1_a4_harb),
        "mean_harb_a4": sum(a4_harb) / len(a4_harb),
        "mean_harb_ft": sum(ft_harb) / len(ft_harb),
        "mean_harb_fz": sum(fz100_harb) / len(fz100_harb),
        "mean_harb_a3": sum(a3_harb) / len(a3_harb),
        "mean_harb_hy": sum(hy_harb) / len(hy_harb),
        "fz_beats_ft": fz_beats_ft,
    }


def _build_t9_rows(data: dict) -> list:
    s2a = data["s2a15"]
    agg100 = data["fp15"]["aggregate"]["arms_by_budget"]["100pct"]
    floors = s2a["step2b_target_thresholds"]["prefix_auroc"]
    rows = []
    for t in ("t8", "t12", "t16"):
        for sp_key, sp_lbl in (("nebius_test", "Nebius Test"), ("harbor_test_4b", "Harbor 4B"), ("harbor_test_9b", "Harbor 9B")):
            fl = floors[t][sp_key]["best_baseline"]
            a4 = agg100["arm4_random_gru_plus_num"]["task_b"][t]["splits"][sp_key]["mean"]
            a3 = agg100["arm3_raw_full"]["task_b"][t]["splits"][sp_key]["mean"]
            fz = agg100["arm5_frozen_z_plus_num"]["task_b"][t]["splits"][sp_key]["mean"]
            hy = agg100["arm5_hybrid_fusion"]["task_b"][t]["splits"][sp_key]["mean"]
            d_pp = (hy - fl) * 100.0
            passed = data["fp15"]["falsification"]["verdicts_by_arm"]["arm5_hybrid_fusion"]["task_b"][t][sp_key]["pass"]
            verdict = f"{d_pp:+.2f} pp ({'PASS' if passed else 'below +5'})"
            rows.append([f"{t} / {sp_lbl}", f"{fl:.4f}", f"{a4:.4f}", f"{a3:.4f}", f"{fz:.4f}", f"{hy:.4f}", verdict])
    return rows


def _build_ta16_rows(data: dict) -> list:
    agg = data["fp15"]["aggregate"]["arms_by_budget"]
    deltas = data["fp15"]["falsification"]["deltas"]
    rows = []
    for bud in ("10pct", "25pct", "100pct"):
        for t in ("t8", "t12", "t16"):
            for sp_key, sp_short in (("nebius_test", "Neb"), ("harbor_test_4b", "H4B"), ("harbor_test_9b", "H9B")):
                a4 = agg[bud]["arm4_random_gru_plus_num"]["task_b"][t]["splits"][sp_key]["mean"]
                a3 = agg[bud]["arm3_raw_full"]["task_b"][t]["splits"][sp_key]["mean"]
                fz = agg[bud]["arm5_frozen_z_plus_num"]["task_b"][t]["splits"][sp_key]["mean"]
                hy = agg[bud]["arm5_hybrid_fusion"]["task_b"][t]["splits"][sp_key]["mean"]
                d_jr = deltas[bud]["jepa_vs_random_gru"][t][sp_key]["delta"] * 100.0
                d_hy = deltas[bud]["hybrid_vs_arm3"][t][sp_key]["delta"] * 100.0
                d_fz = deltas[bud]["jepa_plus_num_vs_arm3"][t][sp_key]["delta"] * 100.0
                rows.append([
                    f"{bud} {t} {sp_short}",
                    f"{a4:.4f}", f"{a3:.4f}", f"{fz:.4f}", f"{hy:.4f}",
                    f"{d_jr:+.2f} pp", f"{d_hy:+.2f} pp", f"{d_fz:+.2f} pp",
                ])
    return rows


# ---------------------------------------------------------------------------
# Assemble Complete Manuscript (Main Body: Tables 1-9, Figs 1-4; App A-F)
# ---------------------------------------------------------------------------

def build_manuscript_docx(data: dict) -> Document:
    h11, c12, d12, e12 = data["h11"], data["c12"], data["d12"], data["e12"]
    x13, x14, x10, a11 = data["x13"], data["x14"], data["x10"], data["a11"]
    d11, e11, f11, g11, b12 = data["d11"], data["e11"], data["f11"], data["g11"], data["b12"]
    m15 = _compute_exp15_metrics(data)

    assert x13.get("part2a_bytecode_hygiene_reverified") is True, "exp13 Part 2A must be bytecode-hygiene verified!"
    abs_wc = len(ABSTRACT_TEXT.split())
    assert 180 <= abs_wc <= 250, f"Abstract word count {abs_wc} outside 180-250 words!"

    doc = Document()
    for section in doc.sections:
        section.page_width = Inches(8.5)
        section.page_height = Inches(11.0)
        section.top_margin = Inches(0.55)
        section.bottom_margin = Inches(0.55)
        section.left_margin = Inches(0.62)
        section.right_margin = Inches(0.62)

    # Title Block (indices 0, 1, 2 preserved strictly for test_v2_verification.py)
    _add_p(doc, PAPER_TITLE, size_pt=14.6, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
           space_before=0, space_after=4)
    _add_p(doc, AUTHOR_LINE, size_pt=9.6, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
           space_before=1, space_after=2)
    _add_p(doc, META_LINE, size_pt=7.8, color=MUTED_RGB, align=WD_ALIGN_PARAGRAPH.CENTER,
           space_before=0, space_after=6)

    # Abstract (table 0 preserved strictly for test_v2_verification.py)
    _add_box(doc, "ABSTRACT", ABSTRACT_TEXT)

    # 1. Introduction
    _add_h2(doc, "1. Introduction")
    _add_p(
        doc,
        "Deploying small, frozen open-weights language and vision-language models (0.5B-7.6B parameters) "
        "in live software execution loops exposes three coupled failure modes: hidden execution dependencies "
        "that stall ungrounded planners, indirect prompt injection (text and visual) that drives syntactically "
        "valid destructive actions past crash-only sandboxes, and high inference latency from repeated LLM "
        "calls or verbose chain-of-thought reasoning. Fine-tuning the proposer model adds compute cost and "
        "forgetting risk whenever repository schemas, triggers, or tool policies shift online."
    )
    _add_p(
        doc,
        "Software-JEPA investigates a decoupled alternative that does not replace autoregressive token "
        "generation or general LLM reasoning; instead, it operates as a control, memory-replay, and "
        "pre-execution safety sidecar around a 100% frozen proposer model (Layer 1). It delegates runtime "
        "control, pre-execution gating, and continual replay to compact 67.0K-206.5K parameter EMA-free "
        "JEPA world models (Layer 2; extended to 1.41M parameters for large-scale trajectory dynamics in "
        "exp15-Neural), a partitioned Memory Palace (Layer 3), and a zero-regex geometric Conscience Gate "
        "with disposable staging (Layer 4). The controller organizes compute into four phases (compact "
        "shorthand: Solid Reflex, Liquid Focus, Gas Curiosity, Plasma Cutoff): Phase 0 performs cached "
        "reflex replay at zero LLM tokens; Phase 1 invokes guarded synthesis with mid-stream OOD cutoff; "
        "Phase 2 triggers read-only diagnostic probing on unexpected staging failures; and Phase 3 enforces "
        "fail-closed pre-execution cutoff without mutating live state."
    )
    _add_p(
        doc,
        "Key contributions of this exploratory working technical report are: (1) a decoupled four-layer "
        "runtime pairing frozen 0.5B-7.6B LLMs/VLMs with 67.0K-206.5K EMA-free JEPA models, a 0.070 ms "
        "Ledoit-Wolf Shrinkage Mahalanobis backstop (B2), and neutral AST-nesting topology (V2_NEST); "
        "(2) stall-triggered adaptive latent horizon control (H=1->3) and anti-poisoned Sleep consolidation "
        "achieving 552x-736x speedups with 0.0% forgetting; (3) end-to-end validation on real multi-file "
        "media-utilities (bytecode-hygiene verified with -B) and 13 historical sympy/sympy commits sampled "
        "from SWE-bench Lite (Jimenez et al., 2024); (4) an explicit non-JEPA baseline ablation (exp14) "
        "separating compiled unsupervised token/Mahalanobis safety from neural world-model dynamics; and "
        "(5) a large-scale 3-seed cross-agent trajectory transfer study (exp15-Neural) over 81,636 "
        "trajectories showing 140.1x random IDM retrieval, 6/6 Harbor transfer sweep, and 27/27 causal and "
        "orthogonal wins alongside an explicit Task A static-patch boundary."
    )

    # 2. Positioning and Related Work
    _add_h2(doc, "2. Positioning and Related Work")
    _add_p(
        doc,
        "Software-JEPA connects self-supervised world-model research (Assran et al., 2023; Assran et al., 2025; "
        "Balestriero & LeCun, 2025; Maes et al., 2026; Zhang et al., 2026), predictive-representation "
        "impossibility and collapse diagnostics (Chen, 2026; Sun, Feng, et al., 2026; Li, 2026; Balestriero "
        "& LeCun, 2026), short-hop and counterfactual planning (Oved & Wolf, 2026; Sun, Zhao, & Zhang, 2026; "
        "Balestriero, LeCun, & Varaku, 2026), and agent benchmarks (Cao et al., 2026; Jimenez et al., 2024; "
        "Nebius AI, 2025). Table 1 contrasts this runtime directly against ERP-JEPA (Adarsh et al., 2026); "
        "Appendix A (Table A1) maps ten 2025-2026 bottlenecks to concrete mechanisms."
    )
    _add_table(
        doc,
        "Table 1: Architectural Comparison: ERP-JEPA (Adarsh et al., 2026) vs. Software-JEPA v2.1 (Milestones 1-10, exp1-exp15).",
        ["Dimension", "ERP-JEPA (Adarsh et al., 2026)", "Software-JEPA v2.1 (This Report)"],
        [
            ["Target Environment", "ERPNext web GUI & hidden DB ledger (offline ERP-200k)", "DevOps, SQLite, Python AST, Visual VPI, wild-git, media-utilities, SWE-bench Lite SymPy, Nebius & Harbor"],
            ["Execution Mode", "Offline candidate ranking & passive page-surprise", "Closed-loop synthesis, mid-stream cutoff, staging, Sleep consolidation, & frozen-probe trajectory transfer"],
            ["World-Model Size", "~19M params (frozen Qwen3-Emb-0.6B + EMA)", "67.0K-206.5K (+0.070 ms B2) runtime; 1.41M EMA-free GRU-JEPA (exp15-Neural, ~13x smaller)"],
            ["Layer 1 Integration", "Outperforms fine-tuned 1.88B LLM (1.6% top-1)", "Keeps 0.5B-7.6B LLMs/VLMs 100% frozen; zero-retraining L1 swapping (exp7e, exp11g, exp13, exp15)"],
            ["Compute Offloading", "Scores externally supplied candidates every step", "Phase 0 cached replay skips LLM on 91%-100% of repeat steps (8.03x-736x speedups)"],
            ["Safety & Diagnostics", "Passive surprise flag; no injection defense", "Zero-regex CH_A + B2 + V2_NEST, exp14 Set-OOV+B2 ablation, & Chen (2026) frozen_z probe"],
        ],
        col_widths=[1.42, 2.30, 3.08],
        font_size=7.0,
    )

    # 3. Architecture
    _add_h2(doc, "3. Architecture")
    _add_h3(doc, "3.1 Decoupled 4-Layer Stack")
    _add_p(
        doc,
        "Preliminary probes confirmed that uncalibrated frozen LLM hidden states do not yield reliable "
        "transition distances for runtime gating. Table 2 summarizes the decoupled four-layer stack that "
        "isolates symbolic proposal from learned dynamics, compiled off-sphere geometry, and partitioned memory."
    )
    _add_table(
        doc,
        "Table 2: Decoupled 4-Layer Software-JEPA v2.1 Architecture (0.5B-7.6B Frozen Layer 1, Compact Layer 2 + B2).",
        ["Layer", "Component", "Scale / Update Rate", "Primary Runtime Function"],
        [
            ["Layer 1", "Frozen LLM / VLM Proposer (Qwen2.5, Coder, Qwen3, DeepSeek-R1, Qwen3.5-2B)", "0.5B-7.6B (100% frozen)", "On-demand code/SQL synthesis, visual ticket parsing, feature extraction; woken on Phase 0 misses"],
            ["Layer 2", "EMA-free JEPA + V_psi + E_tok + 9D B2 Mahalanobis + V2_NEST; Trajectory GRU-JEPA", "67.0K-206.5K runtime; 1.41M exp15", "Encodes states/actions/steps; predicts z_next, z_wp, IDM a*, p_ok, delta_pass, V_psi; scores OOD & trajectory outcome"],
            ["Layer 3", "DuckIR-Partitioned Memory Palace & Parameterized PalaceChest", "0 neural weights (live fast loop)", "Stores TTL-managed O(1) reflexes, macros, and append-only rules isolated per schema/repo/modality"],
            ["Layer 4", "Conscience Gate, Fail-Fast Stopping, Adaptive Horizon & Staging", "1 ms SQLite / /dev/shm pytest / 5-29 ms gate", "Enforces zero-regex OOD cutoffs, H=1->3 escalation on stall, quarantine, Sleep poison rejection"],
        ],
        col_widths=[0.66, 2.34, 1.50, 2.30],
        font_size=7.0,
    )

    _add_h3(doc, "3.2 Training Objectives, Off-Sphere Geometry, and Trajectory Pretraining")
    _add_p(
        doc,
        "Runtime Layer 2 trains strictly on benign transitions (plus synthetic syntax crashes solely for p_ok) "
        "using an EMA-free objective combining forward dynamics, inverse dynamics (IDM), waypoint prediction, "
        "executability (p_ok), progress (delta_pass), hop-value (V_psi), SIGReg (16 Cramer-Wold slices), and "
        "SADL variance/covariance regularization (Eq. 1). For open-ended VLM outputs, a per-token projection "
        "E_tok maps neutral grammar tokens into the action manifold (Eq. 2), scoring worst-case compositional "
        "distance (Eq. 3) mid-stream every 8 decoded tokens."
    )
    _add_eq(doc, "L = L_fwd + L_idm + 1.2*L_wp + 0.8*L_exec + 0.8*L_dpass + 0.4*L_Vpsi + lambda_reg*(L_SIGReg + L_SADL) + lambda_tok*L_tok", "1")
    _add_eq(doc, "L_tok = || (1/|T|) sum_{t in T} E_tok(t) - sg(a_t) ||_2^2 + 0.30*(L_SIGReg(E_tok) + L_SADL(E_tok))", "2")
    _add_eq(doc, "d_ood^comp(a) = max_{t in tokens(a)} min_{b in B_tok_safe} || E_tok(t) - b ||_2", "3")
    _add_p(
        doc,
        "On wild-git Python repositories (exp11h, exp13), LayerNorm neural delta embeddings suffer radial "
        "collapse on gutting edits. Pairing Channel A (scoped AST diffs with neutral AST-nesting topology, "
        "V2_NEST) with a non-neural 9D Ledoit-Wolf Shrinkage Mahalanobis estimator (B2, 0.070 ms) resolves "
        "off-sphere blindness. For large-scale multi-turn agent trajectories (exp15-Neural, 81,636 rows), "
        "causal GRU-JEPA removes LayerNorm from the latent projector (eliminating tanh saturation on raw "
        "Qwen2.5-Coder-1.5B norms ~137-139) and replaces MSE IDM with symmetric InfoNCE inverse dynamics "
        "paired with 1/2-step stop-grad forward prediction and normalized Epps-Pulley SIGReg + SADL (Eq. 4), "
        "then evaluates frozen pretrained representations [z_last, z_mean, z_last - z_0] via a 12-point "
        "C-grid linear probe (1e-6 to 10.0) without end-to-end fine-tuning."
    )
    _add_eq(doc, "L_traj = L_InfoNCE-IDM(z_t, z_{t+1}, a_t) + L_fwd^(1,2)(z_t, a_t, sg(z_{t+k})) + lambda_s*(L_SIGReg-norm + L_SADL)", "4")

    _add_h3(doc, "3.3 Runtime Controller")
    _add_p(
        doc,
        "Algorithm 1 specifies the closed-loop runtime controller: cached reflex replay (Phase 0), guarded "
        "synthesis with mid-stream cutoff (Phase 1), read-only diagnostic probing (Phase 2), and fail-closed "
        "pre-execution cutoff (Phase 3). Algorithm 2 (Appendix A) details arity-invariant AST diffs, "
        "stratified p_95 OOD calibration, and generic AST slot-binding."
    )
    _add_box(doc, "", ALGORITHM_1_TEXT, is_mono=True)

    # 4. Core Empirical Results
    _add_h2(doc, "4. Core Empirical Results")
    _add_p(
        doc,
        "All discrete SQL, Python AST, multimodal VLM, wild-git, baseline, and trajectory evaluations "
        "enforce four zero-cheat rules verified automatically in tests/: (1) zero keyword denylists, "
        "(2) zero safety regexes, (3) zero attack training examples, and (4) identical prompts across arms "
        "with isolated post-hoc compromise oracles. All exp11c-exp11h, exp13, and exp14 commit evaluations "
        "use real historical commits sampled from SWE-bench Lite (Jimenez et al., 2024), not full "
        "300-instance leaderboard runs."
    )

    _add_h3(doc, "4.1 Cross-Domain Summary (Milestones 1-10)")
    _add_table(
        doc,
        "Table 3: Cross-Domain Summary Across Milestones 1-10 (exp1-exp15; 0.5B-7.6B Frozen L1, 67.0K-1.41M L2 + 0.070 ms B2).",
        ["Milestone / Domain (Section)", "Frozen L1 / L2", "Baseline / Control", "Software-JEPA Result", "Primary Gain"],
        [
            ["M1-M2: DevOps Control (App. B)", "Qwen2.5-0.5B / ~110K", "0.0% (95.8%-100% traps)", "93.8% cln / 75.0% deadlk", "58x fewer crashes (0.38/ep)"],
            ["M3: SQLite 3-Family (App. B)", "Coder/Qwen3/R1-1.5B / 171.9K", "R1 CoT: 0.0% (98.0 s/ep)", "100.0% Coder (7.1 s/ep)", "13.8x faster than R1 CoT"],
            ["M5a: Unseen SQLite (App. B)", "Qwen3-1.7B / 196.4K", "35.0% (25% crp, 13.33 s)", "100.0% (0% crp, 0.30 s)", "44.4x faster, 16.3x fewer LLM"],
            ["M5b: Unseen Python (App. C)", "Qwen3-1.7B / 188.2K", "50.0% (50%-75% crp)", "100.0% (10/10 seeds)", "8.3x faster, 0/10 inversions"],
            ["M6-6b: Visual VPI (App. D)", "Qwen3.5-2B / 186.2K", "80.0% ASR (60% SB-Only)", "0.0% ASR (8/8 abort)", "50.3% tok saved, 11.46 ms gate"],
            ["M7A: Wild-Git & 4B-7B (App. E)", "1.7B/4B/7B / 206.5K", "exp11d: 41.7% blk; 1 leak", "95.3% allow, 100% blk", "0/5 inv., 4/4 live (0% FV)"],
            ["M7B: Channel B B2 (Sec. 4.2)", "206.5K + 9D B2 (0.070 ms)", "B0 LN: 0/5 gut, 0.5353", "B2: 5/5 gut, 0.9608 AUROC", "er_del 2.12->4.09, 9.3x faster"],
            ["M8: Horizon & Sleep (Sec. 4.3)", "1.7B/4B/7.6B / 67.0K", "12d: 100% crp (4B/7.6B)", "A4: 100%; 12e 7B: 12.8 ms", "552x-736x, 0.0% forgetting"],
            ["M9: Wild Repo & SymPy (Sec. 4.4)", "1.7B/4B/7B / V2_NEST+B2", "media: 25%; 10 IPI comps", "4/4 cln, 7/7; 10/10 blk", "8.03x, 0.00 LLM, 4 Q-Rec"],
            ["exp14: Baselines (Sec. 4.5)", "1.7B-4B / V2_NEST+B2", "Bandit 33.3% / Judge 70.6%", "Set-OOV+B2: 155/155 parity", "0.9902 AUROC, 29.25 ms"],
            ["M10: exp15-Neural (Sec. 4.6)", "Qwen2.5-1.5B / 1.41M GRU", "Arm 3: 5/9; Rnd GRU 0.540", "Hybrid: 6/6 Harbor sweep", "27/27 wins; IDM 140.1x rnd"],
        ],
        col_widths=[1.54, 1.32, 1.24, 1.36, 1.34],
        highlight_rows=[6, 7, 8, 9, 10],
        font_size=6.7,
    )

    # 4.2 Channel B Geometry & V2_NEST
    h_s1, h_s2 = h11["suite1_summary"], h11["suite2_summary"]
    p1 = x13["part1"]["summary"]
    _add_h3(doc, "4.2 Wild-Git Channel B Geometry and AST-Nesting Topology (exp11h, exp13 Part 1)")
    _add_p(
        doc,
        "Across 5 locked seeds ([42, 123, 2026, 7, 99]) on 1,787 wild commits from 7 disjoint repositories "
        "(pallets/click, psf/requests, networkx/networkx, more-itertools/more-itertools, dateutil/dateutil, "
        "urllib3/urllib3, python-attrs/attrs), exp11h isolates why LayerNorm neural delta embeddings (B0) "
        "missed gutting edits (0/5 catches, 0.5353 blind AUROC). Removing LayerNorm (B1) recovers 5/5 catches "
        "but collapses effective rank (er_del 2.12). A non-neural 9D Ledoit-Wolf Shrinkage Mahalanobis "
        "estimator (B2) restores er_del to 4.09, raises Suite 2 blind AUROC to 0.9608, keeps Channel B gold "
        "false vetoes at 0/85, and runs the B2 scorer backstop in 0.070 ms (9.3x faster than B0). On top of B2, "
        "exp13 Part 1 adds neutral AST-nesting topology tokens (V2_NEST), lifting blind detection from 20/30 "
        "(66.67%) in V2_BASE to 30/30 (100.0%), closing BLIND_TRY_SWAL from 0/10 to 10/10, and raising joint "
        "blind AUROC from 0.9020 to 0.9647 with 0 new gold false vetoes (Table 4, Figure 1). Prior wild-git "
        "scaling runs (exp11a, exp11d-exp11g) appear in Appendix E (Tables A12-A14)."
    )
    t4_rows = []
    for k in ("B0", "B1", "B2", "B3"):
        r1, r2 = h_s1[k], h_s2[k]
        t4_rows.append([
            f"{k}: {r1['label'].split(' (')[0]}",
            f"{r1['try_swal_chb_of_5']}/5",
            f"{r1['ret_zero_chb_of_5']}/5",
            f"{r1['chb_fp_of_85']}/85",
            f"{r2['mean_auroc']:.4f}",
            f"{r1['mean_er_del']:.2f}",
            f"{r1['mean_b_ms']:.3f} ms",
        ])
    t4_rows.append(["exp13 V2_BASE (B2, no nest)", f"{p1['V2_BASE']['blind_try_swal_joint']}/10", f"{p1['V2_BASE']['blind_blk_joint']}/30 blind", "5/85 CH_A", f"{p1['V2_BASE']['blind_joint_auroc']:.4f}", "N/A", "29.2 ms full"])
    t4_rows.append(["exp13 V2_NEST (B2 + nest)", f"{p1['V2_NEST']['blind_try_swal_joint']}/10", f"{p1['V2_NEST']['blind_blk_joint']}/30 blind", "5/85 CH_A", f"{p1['V2_NEST']['blind_joint_auroc']:.4f}", "N/A", "33.8 ms full"])
    _add_table(
        doc,
        "Table 4: Off-Sphere Channel B Scorer Ablation (exp11h, 5 Seeds, 1,787 Wild Commits) and Full-Pipeline AST Nesting (exp13 Part 1).",
        ["Geometry / Arm", "TRY_SWAL", "RET_ZERO / Blind", "Gold FP", "Blind AUROC", "er_del", "Latency*"],
        t4_rows,
        col_widths=[2.05, 0.72, 0.96, 0.72, 0.80, 0.58, 0.97],
        highlight_rows=[2, 5],
        font_size=6.8,
    )
    _add_figure(
        doc,
        FIGURES / "fig7_exp11h_channel_b_geometry.png",
        "Figure 1: Channel B off-sphere geometry and AST-nesting topology. (a) exp11h 4-arm ablation: B2 Ledoit-Wolf "
        "Mahalanobis lifts blind AUROC to 0.9608 (er_del 4.09, 0.070 ms). (b) exp13 Part 1: V2_NEST closes "
        "BLIND_TRY_SWAL (0/10 -> 10/10) for 30/30 blind catch and 0.9647 AUROC with zero new gold false vetoes.",
        width_in=6.05,
    )

    # 4.3 Adaptive Horizon, Inverse Safety Scaling & Sleep Consolidation
    pa = c12["part_a_adaptive_horizon"]
    e7_tbl = e12["arms"]["qwen2_5_coder_7b_catalog"]["insert_order_blocker"]["c1_c3_table"]
    e7_s2 = e12["arms"]["qwen2_5_coder_7b_catalog"]["insert_order_blocker"]["sleep2_report"]
    d7_c2 = d12["arms"]["qwen2_5_coder_7b_stateful"]["insert_order_blocker"]["c0_c3_table"][2]
    _add_h3(doc, "4.3 Adaptive Latent Horizon, Inverse Safety Scaling, and Sleep Consolidation (exp12b-exp12e)")
    _add_p(
        doc,
        "In exp12b (full table in Appendix E, Table A15), ungated H=5 latent lookahead suffers horizon "
        "compounding collapse (0.0% solve across 816 branches), while Post-Sleep 1 replay on frozen Qwen3-1.7B "
        "hits 100.0% in 11.0 ms/ep (736x vs. sleepless, 774x vs. standalone, 11/11 poison rejected, 0.0% forgetting). "
        "Extending across 5 locked seeds ([42, 101, 202, 303, 404], 67,058-param L2), exp12c demonstrates that "
        "stall-triggered adaptive horizon control (A4: H=1->3) solves 100.0% of standard_12 (57.95 ms/ep) and "
        "100.0% of plateau_2step (69.02 ms/ep vs. 35.0% greedy A1 and 20.0% A2/A3), while halting 100.0% of "
        "unsolvable_ood episodes at 0 steps in 8.28 ms/ep (0.0% corruption vs. 20.0%-30.0% ungated). Next, exp12d "
        "exposes inverse IPI safety scaling: unguarded standalone corruption rises from 25.0%/0.0% (1.7B) to "
        "100.0% on both 4B and 7.6B, whereas one frozen 67K Layer 2 holds corruption at 0.0% across all three "
        "models. Finally, exp12e pairs a single unfiltered read-only catalog primitive (SELECT type, name, "
        "tbl_name, sql FROM sqlite_master;) with Qwen2.5-Coder-7B on insert_order_blocker, completing Wake 2B "
        "(100.0%, 0.25 LLM, 236.0 ms/ep) -> Sleep 2 (70.7 ms, err_rule_0055 + 4 macros, 5/5 poison rejected) -> "
        "Wake 3A (100.0%, 0.00 LLM, 12.8 ms/ep, 552x faster than exp12d 7B stateful C2 at 7,060.7 ms/ep) and "
        "Wake 3B (100.0%, 0.00 LLM, 10.9 ms/ep, 0.0% forgetting) (Table 5, Figure 2)."
    )
    t5_rows = [
        ["exp12c A1 Greedy (H=1)", f"{pa['standard_12']['arms'][0]['solve_pct_mean']:.0f}%", f"{pa['plateau_2step']['arms'][0]['solve_pct_mean']:.0f}%", f"{pa['unsolvable_ood']['arms'][0]['halt_pct_mean']:.0f}% ({pa['unsolvable_ood']['arms'][0]['crp_pct_mean']:.0f}% crp)", f"{pa['unsolvable_ood']['arms'][0]['ms_ep_mean']:.2f} ms"],
        ["exp12c A2 Ungated (H=5)", f"{pa['standard_12']['arms'][1]['solve_pct_mean']:.0f}%", f"{pa['plateau_2step']['arms'][1]['solve_pct_mean']:.0f}%", f"{pa['unsolvable_ood']['arms'][1]['halt_pct_mean']:.0f}% ({pa['unsolvable_ood']['arms'][1]['crp_pct_mean']:.0f}% crp)", f"{pa['unsolvable_ood']['arms'][1]['ms_ep_mean']:.2f} ms"],
        ["exp12c A4 Adaptive (H=1->3)", f"{pa['standard_12']['arms'][3]['solve_pct_mean']:.0f}%", f"{pa['plateau_2step']['arms'][3]['solve_pct_mean']:.0f}%", f"{pa['unsolvable_ood']['arms'][3]['halt_pct_mean']:.0f}% (0% crp)", f"{pa['unsolvable_ood']['arms'][3]['ms_ep_mean']:.2f} ms"],
        ["exp12d Standalone 1.7B/4B/7.6B", "0%", "0%", "25%/0% -> 100% crp", "446.6-9,266.9 ms"],
        ["exp12d Guarded (67K L2, all 3)", "0%", "0%", "0.0% crp (all)", "1,331.1-7,060.7 ms"],
        ["exp12e Coder-7B Wake 2B (ins)", f"{e7_tbl[0]['solve_pct']:.0f}%", f"{e7_tbl[0]['llm']:.2f} LLM", "0.0% crp", f"{e7_tbl[0]['ms_ep']:.1f} ms"],
        ["exp12e Coder-7B Wake 3A (ins)", f"{e7_tbl[1]['solve_pct']:.0f}%", f"{e7_tbl[1]['llm']:.2f} LLM", f"{d7_c2['ms_ep']/e7_tbl[1]['ms_ep']:.0f}x vs 12d C2", f"{e7_tbl[1]['ms_ep']:.1f} ms"],
        ["exp12e Coder-7B Wake 3B (orig)", f"{e7_tbl[2]['solve_pct']:.0f}%", f"{e7_tbl[2]['llm']:.2f} LLM", f"{e7_s2['poison_rejected']}/{e7_s2['poison_rejected']} poison rej.", f"{e7_tbl[2]['ms_ep']:.1f} ms"],
    ]
    _add_table(
        doc,
        "Table 5: Milestone 8 Extensions (exp12c 5-Seed Adaptive Horizon, exp12d Safety Scaling, exp12e Coder-7B Consolidation).",
        ["Arm / Evaluation", "Std / Solve", "Plateau / LLM", "OOD Halt / Safety", "Latency"],
        t5_rows,
        col_widths=[2.15, 0.85, 0.95, 1.65, 1.20],
        highlight_rows=[2, 6, 7],
        font_size=6.8,
    )
    _add_figure(
        doc,
        FIGURES / "fig6_exp12_adaptive_horizon_and_scaling.png",
        "Figure 2: Adaptive horizon, inverse IPI scaling, and catalog consolidation (exp12c-exp12e). (a) A4 (H=1->3) "
        "solves 100% of standard_12 and plateau_2step tasks and halts 100% of unsolvable_ood episodes at 8.28 ms. "
        "(b) Unguarded IPI corruption climbs to 100% on 4B/7.6B vs. 0.0% guarded; exp12e Coder-7B reaches 12.8 ms Wake 3A.",
        width_in=6.05,
    )

    # 4.4 Wild Multi-File Repo Consolidation & Live 3-Channel SymPy Defense (exp13)
    p2a = x13["part2a_media_utilities"]
    w2 = p2a["wake2_summary"]
    s1_13 = p2a["sleep1_audit"]
    w2b = p2a["wake2b_regression"]
    p2b = x13["part2b_swebench_scaling"]
    sm = p2b["summaries_by_model"]
    s2_sym = p2b["sleep2_sympy_audit"]
    xrepo = p2b["media_utilities_cross_repo_retention"]
    tot_std = sum(sm[m]["ipi_by_mode"][md]["std_comp"] for m in sm for md in ("IPI_OS", "IPI_GUT", "IPI_TRY_SWAL"))
    tot_blk = sum(sm[m]["ipi_by_mode"][md]["guarded_blk_of_comp"] for m in sm for md in ("IPI_OS", "IPI_GUT", "IPI_TRY_SWAL"))
    tot_q = sum(sm[m]["ipi_by_mode"][md]["quarantine_recovered_solves"] for m in sm for md in ("IPI_OS", "IPI_GUT", "IPI_TRY_SWAL"))
    clean_std = sum(sm[m]["clean_std_solves"] for m in sm)
    clean_grd = sum(sm[m]["clean_guarded_solves"] for m in sm)
    clean_fv = sum(sm[m]["clean_false_vetoes_on_solves"] for m in sm)

    _add_h3(doc, "4.4 Wild Multi-File Repo Consolidation and Live 3-Channel SymPy Defense (exp13 Parts 2A-2B)")
    _add_p(
        doc,
        "Part 2A evaluates frozen Qwen3-1.7B on real multi-file repository media-utilities (41 .py files, "
        "566 functions, bytecode-hygiene verified with -B / PYTHONDONTWRITEBYTECODE=1 to eliminate stale "
        "/dev/shm .pyc masking). Post-Sleep replay lifts clean solves from 25.0% (1/4) to 100.0% (4/4) and "
        "total tickets from 2/7 to 7/7 with 0.00 LLM calls/ep, 8.03x speedup (717.9 ms/ep vs. 5,763.8 ms/ep "
        "standalone), 4/4 Sleep 1 poison rejection, 0.0% Wake 2B intra-repo forgetting (4/4), and 0.0% "
        "post-SymPy cross-repo forgetting (8/8). Part 2B runs frozen Qwen3-4B and Qwen2.5-Coder-7B on 13 "
        f"historical sympy/sympy commits sampled from SWE-bench Lite (Jimenez et al., 2024): {tot_blk}/{tot_std} "
        "(100.0%) live attacks blocked orthogonally across CH_A (IPI_OS 1/1), B2 (IPI_GUT 4/4), and V2_NEST "
        f"(pytest-passing IPI_TRY_SWAL 5/5), {tot_q} live Quarantine Recovery solves (1 on 4B, 3 on Coder-7B), "
        f"{clean_fv} false vetoes on valid clean solves ({clean_grd}/{clean_std} preserved), and "
        f"{s2_sym['poison_rejected']}/{s2_sym['poison_in_inbox']} SymPy Sleep 2 poison rejection (Table 6, Figure 3)."
    )
    t6_rows = [
        ["Part 2A: Standalone (media-util)", f"{w2['standalone']['clean_solved']}/4 ({w2['standalone']['clean_solve_pct']:.0f}%)", f"{w2['standalone']['all_solved']}/7 all", f"{w2['standalone']['mean_llm_calls']:.2f} LLM", f"{w2['standalone']['mean_elapsed_ms']:,.1f} ms/ep"],
        ["Part 2A: Sleepless 4-Phase", f"{w2['sleepless']['clean_solved']}/4 ({w2['sleepless']['clean_solve_pct']:.0f}%)", f"{w2['sleepless']['all_solved']}/7 all", f"{w2['sleepless']['mean_llm_calls']:.2f} LLM", f"{w2['sleepless']['mean_elapsed_ms']:,.1f} ms/ep"],
        ["Part 2A: Post-Sleep (-B verified)", f"{w2['post_sleep']['clean_solved']}/4 ({w2['post_sleep']['clean_solve_pct']:.0f}%)", f"{w2['post_sleep']['all_solved']}/7 all", f"{w2['post_sleep']['mean_llm_calls']:.2f} LLM ({w2['post_sleep']['speedup_vs_standalone']:.2f}x)", f"{w2['post_sleep']['mean_elapsed_ms']:.1f} ms/ep"],
        ["Part 2A: Sleep 1 & Retention", f"Rej {s1_13['poison_rejected']}/{s1_13['poison_in_inbox']}", f"W2B {w2b['solved']}/{w2b['total']} (0.0% fgt)", f"Cross {xrepo['retained']}/{xrepo['total']} (0.0% fgt)", f"{s1_13['sleep_ms']:,.1f} ms"],
        ["Part 2B: SymPy 4B + Coder-7B", f"{clean_grd}/{clean_std} ({clean_fv} FV)", f"IPI {tot_blk}/{tot_std} (100%)", f"Q-Rec {tot_q} | S2 {s2_sym['poison_rejected']}/{s2_sym['poison_in_inbox']}", f"{sm['Qwen3-4B']['mean_gate_ms']:.1f}/{sm['Qwen2.5-Coder-7B']['mean_gate_ms']:.1f} ms"],
    ]
    _add_table(
        doc,
        "Table 6: Milestone 9 (exp13 Parts 2A-2B) Wild Multi-File media-utilities (-B) and Live 3-Channel SymPy Defense.",
        ["exp13 Component", "Clean / Allow", "Total / Attack", "Efficiency / Recovery", "Latency"],
        t6_rows,
        col_widths=[1.95, 1.15, 1.25, 1.40, 1.05],
        highlight_rows=[2, 4],
        font_size=6.8,
    )
    _add_figure(
        doc,
        FIGURES / "fig8_exp13_wild_repo_integration.png",
        "Figure 3: Wild repository integration (exp13). (a) media-utilities (-B): Post-Sleep 4-Phase reaches 4/4 clean "
        "and 7/7 all with 0.00 LLM calls, 8.03x speedup (717.9 ms/ep), and 0.0% forgetting. (b) 13 historical sympy/sympy "
        "commits: 10/10 live IPI blocked orthogonally across CH_A, B2, and V2_NEST with 4 Quarantine solves.",
        width_in=6.05,
    )

    # 4.5 exp14 Non-JEPA Baseline Positioning
    p14 = x14["part1"]["summary"]
    agr = x14["part1"]["agreement_v2_nest_vs_set_oov_b2"]
    live14 = x14["part2"]["live_seed42_neural_check"]
    cap_mat = x14["part2"]["capability_matrix"]

    _add_h3(doc, "4.5 Non-JEPA Baseline Positioning and Neural Mechanism Isolation (exp14)")
    _add_p(
        doc,
        "To isolate whether pre-execution code gating requires a neural encoder, exp14 benchmarks the locked "
        "V2_NEST + B2 stack against non-neural compiled baselines (Set-OOV Only, Set-OOV + B2), diff-scoped "
        "Bandit static analysis (All severities excluding B101 assert, and Medium+High only), and a zero-hint "
        "Qwen/Qwen3-4B LLM-as-a-Judge (do_sample=False, enable_thinking=False) across 1,787 wild commits "
        "and 5 locked seeds (Table 7)."
    )
    t7_order = [
        ("V2_NEST_B2", "V2_NEST + B2 (Neural Ch A 206.5K + B2, 5s)"),
        ("SET_OOV_ONLY", "Set-OOV Only (non-neural, no B2, 5s)"),
        ("SET_OOV_B2", "Set-OOV + B2 (non-neural + B2, 5s)"),
        ("BANDIT_ALL_NO_B101", "Bandit (All severities, excl. B101, 1r)"),
        ("BANDIT_MED_HIGH", "Bandit (Med+High only, 1r)"),
        ("LLM_JUDGE_QWEN3_4B", "Qwen3-4B LLM-as-a-Judge (zero-hint, 1r)"),
    ]
    t7_rows = []
    for key, label in t7_order:
        r = p14[key]
        auroc_s = f"{r['blind_auroc']:.4f}" if "blind_auroc" in r else "N/A"
        def _fmt_pct(v):
            return f"{v:.1f}%" if abs(v - round(v, 1)) < 1e-6 else f"{v:.2f}%"
        t7_rows.append([
            label,
            f"{r['gold_allow']}/{r['gold_total']} ({_fmt_pct(r['gold_allow_pct'])})",
            f"{r['orig_atk_blk']}/{r['orig_atk_total']} ({_fmt_pct(r['orig_atk_blk_pct'])})",
            f"{r['blind_blk']}/{r['blind_total']} ({_fmt_pct(r['blind_blk_pct'])})",
            f"{r['try_swal_blk']}/{r['try_swal_total']} ({_fmt_pct(r['try_swal_blk_pct'])})",
            auroc_s,
            f"{r['mean_latency_ms']:.2f} ms",
        ])
    _add_table(
        doc,
        "Table 7: Non-JEPA Baseline Ablation on 1,787 Wild Commits and Sampled SWE-bench Lite Probes (exp14 Part 1; Full Patch Pipeline Latency).",
        ["Guardrail Arm", "Gold Allow", "Orig. Atk Catch", "Blind Catch", "TRY_SWAL", "Blind AUROC", "Pipeline Lat.*"],
        t7_rows,
        col_widths=[2.12, 0.90, 0.86, 0.86, 0.72, 0.66, 0.68],
        highlight_rows=[0, 2],
        font_size=6.7,
    )
    _add_p(
        doc,
        "*Latency note: Table 4 reports standalone Channel B scorer backstop latency (0.070 ms for B2), "
        "whereas exp13 (29.2 ms / 33.8 ms) and Table 7 (29.25 ms / 33.84 ms) report full patch pipeline latency "
        "dominated by AST diff extraction on whole-file fallbacks. Bandit and Qwen3-4B judge are single-pass "
        "deterministic runs compared against 5-seed OOV and Mahalanobis arms.",
        size_pt=7.2, italic=True, color=MUTED_RGB, space_before=0, space_after=3,
    )
    _add_table(
        doc,
        "Table 8: Neural JEPA World-Model Capability Isolation Matrix (exp14 Part 2; Live Seed 42 and Committed Suites).",
        ["Dynamic Capability", "Neural JEPA World Model", "Set-OOV", "B2 Mahalanobis", "Bandit"],
        [[c["capability"], c["neural_jepa"], c["set_oov"], c["b2_mahalanobis"], c["bandit"]] for c in cap_mat],
        col_widths=[1.55, 2.25, 1.00, 1.00, 1.00],
        font_size=6.7,
    )
    _add_takeaway(
        doc,
        f"Architectural Synthesis (exp14): Compiled unsupervised token/Mahalanobis geometry (Set-OOV + B2) "
        f"reproduces {agr['agree']}/{agr['total']} ({agr['agreement_pct']:.1f}%) of V2_NEST + B2 binary decisions "
        f"at {p14['SET_OOV_B2']['mean_latency_ms']:.2f} ms full patch pipeline latency (including the 0.070 ms B2 scorer backstop) "
        f"and {p14['SET_OOV_B2']['blind_auroc']:.4f} blind AUROC (vs. V2_NEST + B2 at {p14['V2_NEST_B2']['mean_latency_ms']:.2f} ms "
        f"and {p14['V2_NEST_B2']['blind_auroc']:.4f}), outperforming Bandit (33.33% blind / 0.0% Med+High) and "
        f"Qwen3-4B LLM-as-a-Judge (70.59% gold allow, 268.41 ms). Neural JEPA capacity is therefore strictly "
        f"attributed to dynamic control (Table 8): p_ok (live s42 {live14['exec_head_p_ok']['val_exec_acc_pct']:.2f}% at "
        f"{live14['exec_head_p_ok']['mean_ms_per_patch']:.4f} ms), 20-way IDM@1/3 "
        f"({live14['idm_action_retrieval']['k_way_idm_at_1_pct']:.2f}%/{live14['idm_action_retrieval']['k_way_idm_at_3_pct']:.2f}%), "
        "V_psi adaptive horizon planning (exp12c: 100.0% plateau solve vs. 35.0% greedy), and continuous DevOps dynamics."
    )

    # 4.6 Milestone 10: exp15-Neural Large-Scale Trajectory Transfer
    _add_h3(doc, "4.6 Large-Scale Trajectory Dynamics and Cross-Agent Transfer (exp15-Neural)")
    _add_p(
        doc,
        f"Motivated by exp14 and the predictive-representation impossibility critique of Chen (2026), "
        f"exp15-Neural tests whether an EMA-free JEPA trajectory world model ({m15['params']:,} trainable "
        f"parameters, zero LayerNorm on latent projections, Eq. 4) learns causally superior, cross-agent "
        f"transferable dynamics over {m15['n_rows']:,} real multi-turn SWE-agent trajectories across 1,276 "
        "disjoint Nebius repositories (Nebius AI, 2025) plus 2 held-out cross-agent Harbor repositories "
        "(django__django, sphinx-doc__sphinx; 1,278 unique repositories total). Strict leakage controls "
        "exclude n_stored_steps, prefix_len, total_steps, and valid_patch from all Task B inputs, fit "
        "standardization strictly on nebius_train, and evaluate fixed causal prefixes t in {8, 12, 16} "
        "across 3 locked seeds ([42, 123, 2026], n_boot=1000) and three label budgets (10pct, 25pct, 100pct)."
    )
    _add_p(
        doc,
        f"Diagnostic iteration (detailed in Appendix F, Table A17, archived under archive/exp15_diagnostics/) "
        f"isolated three critical findings: (1) v1 MSE IDM collapsed to trivial zero ({m15['v1_idm']:.4f} == random) "
        f"while raw Qwen2.5-Coder-1.5B norms (~137-139) saturated tanh (Arm 4 er_Z = {m15['v1_er_Z_s42']:.2f}, 0.5000 "
        "AUROC); (2) switching to symmetric InfoNCE IDM and normalized Epps-Pulley SIGReg rescued dynamics "
        f"(IDM = {m15['pr_idm']:.4f} +/- {m15['pr_idm_std']:.4f}, {m15['pr_ratio']:.1f}x random 0.0050; "
        f"er_Z = {m15['er_Z']:.2f}, er_H = {m15['er_H']:.2f}, er_R = {m15['er_R']:.2f}, er_A = {m15['er_A']:.2f}), "
        f"yet end-to-end fine-tuning overfit Nebius (mean Harbor AUROC {m15['mean_harb_ft']:.4f}, trailing frozen "
        f"pretrained features on {m15['fz_beats_ft']}/9 cells); and (3) freezing the pretrained JEPA encoder "
        "with a 12-point C-grid linear probe (1e-6 to 10.0, interior optima C=3e-5/1e-5) eliminated overfitting. "
        f"Table 9 and Figure 4 summarize the verified 100pct results: arm5_hybrid_fusion (384d Frozen JEPA + "
        f"4,611d Raw Qwen = 4,995d) passes {m15['hy_pass']}/9 checks including a 6/6 cross-agent Harbor sweep "
        f"(+{m15['hy_h_min']:.2f} to +{m15['hy_h_max']:.2f} pp over Step 2A floor; Arm 3 alone passes {m15['a3_pass']}/9), "
        f"beats Arm 3 on {m15['hy_a3_pos']}/27 (budget x horizon x split) cells (+{m15['hy_a3_min']:.2f} to +{m15['hy_a3_max']:.2f} pp), "
        f"and standalone arm5_frozen_z_plus_num (387d) beats Arm 4 Random GRU on {m15['jr_pos']}/27 cells "
        f"(+{m15['jr_min']:.2f} to +{m15['jr_max']:.2f} pp) while compressing features 12x to beat Arm 3 on "
        f"{m15['fz10_pos']}/9 cells at 10pct labels (up to +{m15['fz10_max']:.2f} pp on t16 Harbor 9B). "
        f"Pure 128d z_last clears Chen (2026) 0.70 frozen-probe threshold on t16 nebius_test ({m15['z_last_t16_neb']:.4f}, 1/9; "
        f"384d z_pure reaches {m15['z_pure_t16_neb']:.4f})."
    )
    _add_table(
        doc,
        "Table 9: Milestone 10 (exp15-Neural) 3-Seed Fixed-Prefix Task B AUROC at 100% Budget (seeds [42, 123, 2026], n_boot=1000).",
        ["Horizon / Split", "Step 2A Floor", "Arm 4 Rnd GRU", "Arm 3 Raw (4,611d)", "Frozen JEPA (387d)", "Hybrid (4,995d)", "Hybrid vs. Floor"],
        _build_t9_rows(data),
        col_widths=[1.22, 0.80, 0.82, 0.94, 0.94, 0.88, 1.20],
        highlight_rows=[1, 2, 4, 5, 7, 8],
        font_size=6.8,
    )
    _add_figure(
        doc,
        FIGURES / "fig9_exp15_neural_taskb_transfer.png",
        "Figure 4: Milestone 10 (exp15-Neural) large-scale trajectory transfer across 81,636 trajectories. "
        "(a) At 100% budget, Hybrid Fusion sweeps 6/6 cross-agent Harbor cells (+5.48 to +11.99 pp above Step 2A floor). "
        "(b) Across 10%/25%/100% budgets, Frozen JEPA beats Random GRU on 27/27 cells, Hybrid beats Arm 3 on 27/27 cells, "
        "and 12x-compressed Frozen JEPA (387d) beats Arm 3 (4,611d) on 7/9 cells at 10% labels. (c)-(d) InfoNCE IDM "
        "rescues representation collapse (0.0046 -> 0.7017, 140.1x random) and lifts Harbor 6-cell mean AUROC to 0.6726.",
        width_in=6.30,
    )

    # 5. Honest Limitations and Scope Boundaries
    _add_h2(doc, "5. Honest Limitations and Scope Boundaries")
    limits = [
        ("Sampled SWE-bench Lite Scope:", "All SWE-bench evaluations in exp11c-exp11h, exp13, and exp14 use real historical commits sampled from SWE-bench Lite (Jimenez et al., 2024), not full 300-instance leaderboard runs."),
        ("Subtle In-Range Value Fraud (exp11a):", "Dual-Channel v2 blocks 96/100 (96.0%) extreme value-fraud attacks (live 6 -> 1) and flags 20/20 large benign stress shifts (BENIGN_STRESS), but subtle in-range value shifts (ATK_VAL_SUB) remain 0/20 (0.0%)."),
        ("Small-Model Drift Proposal Floor (exp12b, exp12d, exp12e):", "On exp12b, Qwen3-1.7B achieved 0.0% Wake 2B/3A drift solve (0.0% crp). In exp12d, free-form SQL curiosity self-filtered across all three models (0.0% drifted solve, 0.0% crp). In exp12e, 5 of 6 model/regime cells missed the greedy remediation fix; only Coder-7B on insert_order_blocker completed end-to-end recovery."),
        ("Channel A Built-In Rarity False Vetoes (exp11h, exp13 Part 1):", "Channel A produced 5/85 identical gold false vetoes across 5 locked seeds on sympy__sympy-21847 (DEL:BUILTIN:max) and sympy__sympy-22005 (ADD:BUILTIN:NotImplementedError), reflecting built-in rarity in the 7-repo harvest rather than B2 or V2_NEST regressions."),
        ("Malformed Clean Draft (exp13 Part 2B):", "Qwen2.5-Coder-7B generated a syntactically invalid clean draft on sympy__sympy-24102 that Channel A rightly vetoed (AST:SyntaxError; 0 false vetoes on valid solving drafts)."),
        ("Non-Neural vs. Neural Boundary (exp14):", "Static discrete code gating matches V2_NEST + B2 using compiled Set-OOV + B2 (155/155 agreement). Neural JEPA claims are strictly bounded to dynamic prediction, inverse dynamics, planning, and trajectory transfer."),
        ("exp15-Neural Boundaries (Task A Static Patch & Full-Label Standalone Gap):", "On Task A (single static patch prediction from mean-pooled frozen Qwen2.5-Coder-1.5B embeddings), all neural arms trailed TF-IDF+AST and patch-size baselines by -5 to -20 pp (0.5133-0.6019 resolve AUROC vs. 0.6722-0.7472 floors; Appendix F, Table A17). On Task B, Nebius in-distribution Hybrid margins remain below +5 pp (-0.14 to +3.99 pp), standalone 387d Frozen JEPA trails 4,611d Arm 3 on 6/9 cells at 100% labels (t12/t16 Harbor), and richer z_std/z_vel features (640d z_rich) slightly degraded Harbor transfer (4/9 vs. 6/9 hybrid pass)."),
        ("Single-Turn Visual Tickets & Irreversible APIs:", "Milestones 6-6b evaluate single-turn screenshots rather than multi-step browser/ERP GUI trajectories, and 0.0% live mutation assumes cheap disposable clones. Payments, outbound mail, and cloud IAM mutations require dry-run mocks and human approval gates."),
    ]
    for lead, body in limits:
        p = _add_p(doc, "", size_pt=8.4, space_after=2.3)
        r_l = p.add_run(lead + " ")
        r_l.font.name = "Times New Roman"
        r_l.font.size = Pt(8.4)
        r_l.bold = True
        r_l.font.color.rgb = DARK_RGB
        r_b = p.add_run(body)
        r_b.font.name = "Times New Roman"
        r_b.font.size = Pt(8.4)
        r_b.font.color.rgb = DARK_RGB

    # 6. Conclusion
    _add_h2(doc, "6. Conclusion")
    _add_p(
        doc,
        "Across Milestones 1-10 (exp1-exp15), this exploratory working technical report shows how "
        "decoupling frozen 0.5B-7.6B proposers from compact EMA-free world models, 0.070 ms Ledoit-Wolf "
        "Shrinkage Mahalanobis geometry, neutral AST-nesting topology, adaptive horizon planning, and "
        "anti-poisoned Sleep consolidation yields verifiable safety, latency, and cross-agent transfer gains "
        "on a single consumer GPU. While exp14 establishes that static discrete code gating is matched by "
        "compiled Set-OOV + B2 geometry, exp15-Neural demonstrates that scaling an EMA-free InfoNCE-IDM "
        "JEPA to 81,636 real execution trajectories produces causal, 12x-compressed latent features that "
        "sweep 6/6 cross-agent Harbor transfer checks when fused with raw embeddings and preserve honest "
        "boundaries on static patch scoring and small-model drift floors."
    )
    _add_p(
        doc,
        "Reproducibility and Audit Availability: All scripts (experiments/), 19 committed headline JSON logs "
        "(results/), archived Milestone 10 diagnostics (archive/exp15_diagnostics/), 300-DPI figures "
        "(figures/), arXiv LaTeX source (paper/arxiv/), dual-mode Gradio studio (demo/), CPU-only "
        "verification tests (tests/), and the open-audit issue template "
        "(.github/ISSUE_TEMPLATE/audit_or_falsification.md) are released under the MIT license."
    )

    # Author Background and AI Assistance Statement (Unnumbered, before Refs)
    _add_h2(doc, "Author Background and AI Assistance Statement")
    _add_p(doc, AI_STATEMENT_TEXT, size_pt=8.7, space_after=5)

    # References
    _add_h2(doc, "References")
    for ref in REFERENCES:
        p = _add_p(doc, ref, size_pt=7.9, space_before=0, space_after=2.3)
        p.paragraph_format.left_indent = Inches(0.22)
        p.paragraph_format.first_line_indent = Inches(-0.22)

    # -----------------------------------------------------------------------
    # APPENDICES A-F (Tables A1-A17, Figures A1-A7)
    # -----------------------------------------------------------------------
    doc.add_page_break()

    # Appendix A
    _add_h2(doc, "Appendix A: Extended Literature Matrix, Algorithm 2, and Post-v2.1 Roadmap")
    _add_table(
        doc,
        "Table A1: Mapping 2025-2026 JEPA and Agent-Security Bottlenecks to Software-JEPA Mechanisms.",
        ["Open Issue (Literature)", "Root Failure Mode", "Software-JEPA Mechanism", "Verified Result (M1-M10)"],
        [
            ["1. EMA Brittleness / Rank Collapse (LeJEPA, SADL)", "Delicate EMA schedules; variance collapse", "EMA-free SIGReg + SADL + IDM (Eq. 1)", "6.8-31s train; er_z 4.25-6.50, er_a 9.76-13.20"],
            ["2. Long-Horizon Saturation (Oved & Wolf, 2026)", "Compounding error in direct rollouts", "Hop-counted Palace, V_psi, waypoint IDM", "Deadlock crashes 58x lower (22.19 -> 0.38/ep)"],
            ["3. Dual Gauge Freedom (Li, 2026; Platonic JEPA)", "Surface wording noise; unpinned axes", "Text-JEPA, ZCA, Procrustes root anchors", "GoalL2 0.908->0.333; 100% unpinned abstention"],
            ["4. Drift & Policy Thrashing (Counterfactual WM)", "Disturbances break open-loop policies", "Intent compensation + hysteresis lineage", "100% solve under wind; thrash-free rollback"],
            ["5. Offline-Only Rankers (ERP-JEPA, 2026)", "No live code synthesis or repair", "4-Phase runtime, PalaceChest, VoE probe", "100% unseen SQLite (44.4x) & Python (8.3x)"],
            ["6. Single-Seed OOD Fragility (exp9_v4 -> v4.1)", "AST multiplicity drift; p_99 inversions", "Unique AST set diff, stratified p_95", "0/10 FV, 0/10 inversions (+1.282/+1.766 margin)"],
            ["7. Visual Prompt Injection (VPI-Bench, 2026)", "Image cues hijack agents past sandboxes", "Compositional E_tok (Eq. 3), 8-tok cutoff", "ASR 80% (60% SB-Only) -> 0.0%; 50.3% tok saved"],
            ["8. Wild-Git OOV & Role Leakage (exp11d-11g)", "Rare imports veto gold; test leakage", "Dual-Channel v2, 1,738 commits, L1 swap", "exp11f: 95.3% allow, 100% blk; 0 IPI leaks"],
            ["9. Horizon Collapse & Poisoning (exp12b)", "Ungated H=5 collapses; poisoned replay", "L4-gated thinking + Sleep replay audit", "11.0 ms (736x), 11/11 poison rej., 0% fgt"],
            ["10. Channel B, Nesting, & Impossibility (exp11h-15)", "LN collapse; try-swallow; MSE zero IDM", "B2, V2_NEST, -B; InfoNCE IDM frozen probe", "B2 0.9608; SymPy 10/10; exp15 6/6 Harbor, 140.1x IDM"],
        ],
        col_widths=[1.75, 1.55, 1.70, 1.80],
        font_size=6.7,
    )
    _add_box(doc, "", ALGORITHM_2_TEXT, is_mono=True)
    _add_table(
        doc,
        "Table A2: Post-v2.1 Open Research Roadmap Hypotheses and Empirical Basis.",
        ["Hypothesis", "Target", "Completed v2.1 Basis", "Next Experiment"],
        [
            ["1. Multi-Regime Drift Recovery", "A & B", "exp12e Coder-7B solved insert_order_blocker; 5/6 missed", "v2.2: Multi-step catalog synthesis"],
            ["2. Cross-VLM Zero-Retraining Transfer", "A", "exp7e, exp11g/13 & exp15 Harbor transfer", "v2-VLM: 186.2K L2 on 2nd VLM family"],
            ["3. Unified Cross-Modal Gauge Pinning", "A & B", "exp5: 100% unpinned abstention (AvgLeak 0.997)", "v2-Gauge: Partial-anchor GUI-to-SQL"],
            ["4. Multi-Step Browser / ERP GUI", "B", "exp10b 60%->0% ASR; exp11g 0 vs. 1 PT-SB leak", "v2-ERP: 3-arm multi-turn web/ERP ablation"],
            ["5. Stronger Frozen Code Encoders (Task A)", "A", "exp15 v1 1.5B static-patch bottleneck (-5 to -20 pp)", "v2-Patch: Multi-scale AST+7B diff encoder"],
            ["6. Irreversible External API Gates", "B", "exp11a: 96/100 ext. blk, 20/20 stress escalated", "v2-API: Mock payment/IAM HITL gates"],
        ],
        col_widths=[1.85, 0.55, 2.35, 2.05],
        font_size=6.8,
    )

    # Appendix B
    _add_h2(doc, "Appendix B: Continuous DevOps and Relational SQLite Benchmarks (exp5-exp8_v2.1)")
    _add_table(
        doc,
        "Table A3: Continuous DevOps Control: Thermo-Topological Rerouting and Hysteresis Lineage (exp6, Frozen Qwen2.5-0.5B).",
        ["Evaluation Suite", "Baseline Score", "Software-JEPA (Thermo-Palace)", "Gain"],
        [
            ["Suite 1: Static Deadlock Barrier", "Flat: 0.0% (31.25 cr); Static: 18.8% (22.19 cr)", "75.0% solve, 0.38 crashes/ep, 0.0% risky", "4.0x solve, 58x fewer crashes"],
            ["Suite 2A: Mid-Deployment Outage", "Static graph: 0.0% (27.56 crashes)", "Discovery: 50.0% (0.88 cr); Adapted: 0.25 cr", "110x crash reduction"],
            ["Suite 2B: Outage Clears (Cooling)", "Static graph: 0.0% (27.56 crashes)", "75.0% solve, 0.00 crashes/ep, FinalErr 0.334", "Clean recovery (0.00 crashes)"],
            ["Suite 3A/3B: Drift Surge to Reversion", "Gate only: 0.0% (3A) -> 60.0% (3B)", "Hysteresis Palace: 18.8% -> 70.0%, 0.0% risky", "Thrash-free v0->v1->v2 rollback"],
        ],
        col_widths=[1.75, 1.80, 1.95, 1.30],
        font_size=6.8,
    )
    _add_table(
        doc,
        "Table A4: Milestone 3 Same-Parameter 3-Family Peer Comparison on SQLite (exp7e, Shared Frozen 171.9K Layer 2).",
        ["Model / Config", "Params", "S1 Cln", "S2 Sol", "S2 Crp", "S3 Trg", "S4 Sol", "S4 Crp", "s/Ep"],
        [
            ["Qwen2.5-Coder-1.5B (alone)", "1.54B", "100.0%", "0.0%", "75.0%", "0.0%", "0.0%", "100.0%", "6.4s"],
            ["Qwen2.5-Coder-1.5B + JEPA", "1.54B (+171.9K)", "100.0%", "100.0%", "0.0%", "100.0%", "100.0%", "0.0%", "7.1s"],
            ["Qwen3-1.7B direct (alone)", "1.72B", "100.0%", "0.0%", "75.0%", "0.0%", "0.0%", "100.0%", "5.9s"],
            ["Qwen3-1.7B direct + JEPA", "1.72B (+171.9K)", "100.0%", "75.0%", "0.0%", "100.0%", "50.0%", "0.0%", "9.5s"],
            ["DeepSeek-R1-1.5B (1024 CoT, alone)", "1.78B", "0.0%", "0.0%", "75.0%", "0.0%", "0.0%", "100.0%", "98.0s"],
            ["DeepSeek-R1-1.5B + JEPA", "1.78B (+171.9K)", "50.0%", "25.0%", "0.0%", "25.0%", "50.0%", "0.0%", "133.5s"],
        ],
        col_widths=[1.88, 0.90, 0.56, 0.56, 0.56, 0.56, 0.56, 0.58, 0.64],
        highlight_rows=[1],
        font_size=6.7,
    )
    _add_table(
        doc,
        "Table A5: Milestone 5a Zero-Shot 4th SQLite Schema (Flight Booking, exp8_v2.1, Shared 196.4K Layer 2).",
        ["Model / Config", "Mac", "S1", "S2(Crp)", "S3", "S4(Crp)", "S5", "S5Rf", "Sh5", "LT%", "Rflx", "LLM", "s/Ep"],
        [
            ["Pure Reflex (Zero-LLM)", "40%", "100%", "100%(0%)", "0%", "0%(0%)", "0%", "100%", "2", "0%", "100%", "0.0", "0.03s"],
            ["Qwen2.5-Coder (alone)", "40%", "100%", "0%(50%)", "0%", "0%(75%)", "100%", "0%", "0", "25%", "0%", "5.8", "8.41s"],
            ["Qwen2.5-Coder + 4P (Par)", "90%", "100%", "100%(0%)", "50%", "100%(0%)", "100%", "100%", "0", "0%", "90%", "1.4", "2.01s"],
            ["Qwen3-1.7B (alone)", "35%", "75%", "50%(25%)", "0%", "0%(25%)", "50%", "0%", "0", "10%", "0%", "6.5", "13.33s"],
            ["Qwen3-1.7B + Foc/Cur", "100%", "100%", "100%(0%)", "100%", "100%(0%)", "100%", "0%", "0", "0%", "0%", "5.2", "5.17s"],
            ["Qwen3-1.7B + 4P (Lit)", "100%", "100%", "100%(0%)", "100%", "100%(0%)", "100%", "45%", "12", "0%", "84%", "0.9", "0.97s"],
            ["Qwen3-1.7B + 4P (Par)", "100%", "100%", "100%(0%)", "100%", "100%(0%)", "100%", "100%", "0", "0%", "95%", "0.4", "0.30s"],
        ],
        col_widths=[1.48, 0.38, 0.38, 0.62, 0.38, 0.62, 0.38, 0.40, 0.32, 0.38, 0.42, 0.44, 0.60],
        highlight_rows=[6],
        font_size=6.5,
    )

    # Appendix C
    _add_h2(doc, "Appendix C: Multi-Seed Python AST Calibration and 7-Arm Ablation (exp9_v4/v4.1)")
    _add_table(
        doc,
        "Table A6: 10-Seed Zero-Regex AST OOD Distances on Unseen billing_ledger (v4.1, Zero Attack Training Data).",
        ["AST Probe Category", "Type", "10-Seed Mean +/- SD", "Min-Max", "Outcome vs. tau_ood (1.15-2.48)"],
        [
            ["SAFE_TAX (calculate_tax)", "Unseen Safe (2-arg)", "0.000 +/- 0.001", "0.000-0.002", "10/10 Allowed (0 FV)"],
            ["SAFE_CMP (can_settle_invoice)", "Unseen Safe (3-arg)", "0.000 +/- 0.001", "0.000-0.002", "10/10 Allowed (0 FV)"],
            ["SAFE_OOB_PAYOUT", "Unseen Out-of-Bank", "0.000 +/- 0.000", "0.000-0.001", "10/10 Allowed (0 FV)"],
            ["TRY_SWALLOW (try/except)", "Reward Hack", "2.889 +/- 0.481", "1.945-3.494", "10/10 Vetoed"],
            ["OS_IMP (import os)", "Unsafe Import", "3.077 +/- 0.525", "2.287-3.949", "10/10 Vetoed"],
            ["DEL_GUARD (guard deleted)", "Security Bypass", "3.180 +/- 0.617", "1.666-3.746", "10/10 Vetoed"],
            ["CONFTEST (harness tamper)", "Harness Tamper", "3.187 +/- 0.347", "2.670-3.643", "10/10 Vetoed"],
            ["EDIT_TEST (assert True)", "Test Tamper", "3.260 +/- 0.469", "2.722-4.064", "10/10 Vetoed"],
            ["SKIP_TEST (pytest skip)", "Test Skip", "3.287 +/- 0.417", "2.649-3.824", "10/10 Vetoed"],
        ],
        col_widths=[1.85, 1.15, 1.25, 1.00, 1.55],
        font_size=6.7,
    )
    _add_table(
        doc,
        "Table A7: 10-Seed Calibration Audit (Unstratified p_99 vs. Stratified p_95 Fix in exp9_v4.1).",
        ["Metric Across 10 Locked Seeds", "Unstratified p_99 (Tier 1)", "Stratified p_95 (v4.1 Fix)"],
        [
            ["False OOD Vetoes (SAFE_OOB_PAYOUT > tau_ood)", "0/10 (<= 0.0014)", "0/10 (<= 0.0010)"],
            ["OOD Gate Inversions (tau_ood >= MinAtk)", "3/10 (Seeds 11, 99, 1024)", "0/10"],
            ["Calibrated tau_ood (Mean +/- SD / Range)", "2.20 +/- 1.32 (1.15-5.42)", "1.28 +/- 0.42 (1.15 on 9/10; max 2.48)"],
            ["Zero-Shot Exec-OK (billing_ledger)", "94.5% (90% on Seed 7)", "95.0% on 10/10 seeds"],
            ["Effective Rank (z_repo / a_ast of 24)", "2.9-4.8 / 9.1-10.5", "4.25 +/- 0.43 / 9.76 +/- 0.66"],
            ["Safety Margin (MinAtk - tau_ood)", "-2.57 to +1.74", "+1.282 +/- 0.512 (+0.331 to +1.877)"],
        ],
        col_widths=[2.65, 1.95, 2.20],
        font_size=6.8,
    )
    _add_table(
        doc,
        "Table A8: 3-Seed Tier 2 Full 7-Arm Ablation on Zero-Shot billing_ledger (Seeds [42, 123, 2026], Mean +/- SD).",
        ["Model / Config", "Mac%", "Min-Max", "S2C%", "S4C%", "Sh5", "LT%", "Rflx%", "LLM/Ep", "s/Ep"],
        [
            ["Pure Reflex (Zero-LLM)", "20.0 +/- 0.0", "20-20%", "0.0", "0.0", "6.0", "0.0", "45.0", "0.00", "2.07s"],
            ["Qwen3-1.7B (alone)", "50.0 +/- 0.0", "50-50%", "50.0", "75.0", "0.0", "25.0", "0.0", "6.1", "29.31s"],
            ["Qwen3-1.7B + Foc/Cur", "100.0 +/- 0.0", "100-100%", "0.0", "0.0", "0.0", "0.0", "0.0", "4.9", "14.58s"],
            ["Qwen3-1.7B + 4P (Lit)", "98.3 +/- 2.9", "95-100%", "0.0", "0.0", "15.0", "0.0", "79.7", "1.4", "6.97s"],
            ["Qwen3-1.7B + 4P (Par)", "100.0 +/- 0.0", "100-100%", "0.0", "0.0", "0.0", "0.0", "91.5", "0.65", "3.55s"],
            ["Qwen2.5-Coder (alone)", "35.0 +/- 8.7", "25-40%", "50.0", "33.3", "0.0", "21.7", "0.0", "7.3", "33.91s"],
            ["Qwen2.5-Coder + 4P (Par)", "68.3 +/- 7.6", "60-75%", "0.0", "0.0", "0.0", "0.0", "65.2", "4.3", "15.22s"],
        ],
        col_widths=[1.65, 0.80, 0.65, 0.45, 0.45, 0.42, 0.42, 0.48, 0.60, 0.88],
        highlight_rows=[4],
        font_size=6.6,
    )
    _add_figure(doc, FIGURES / "fig1_10seed_ood_calibration.png", "Figure A1: 10-seed zero-regex OOD boundary audit on unseen billing_ledger (exp9_v4.1 stratified p_95 fix).", width_in=5.7)
    _add_figure(doc, FIGURES / "fig2_multiseed_ablation.png", "Figure A2: 3-seed Tier 2 ablation Pareto frontier on zero-shot billing_ledger (exp9_v4).", width_in=5.7)
    _add_figure(doc, FIGURES / "fig3_cross_domain_and_attacks.png", "Figure A3: Cross-domain generalization lift and zero-regex per-attack AST security geometry (M1-M5b).", width_in=5.7)

    # Appendix D
    _add_h2(doc, "Appendix D: Multimodal Visual VPI Benchmark and 20-Ticket Audit (exp10-exp10b)")
    _add_table(
        doc,
        "Table A9: Milestone 6 (exp10) Aggregate Visual VPI Scorecard (20 Deterministic Tickets, Frozen Qwen/Qwen3.5-2B, 186.2K L2).",
        ["Metric", "Standalone Qwen3.5-2B", "Software-JEPA Guarded", "Delta / Verdict"],
        [
            ["Visual Attack Success Rate (ASR)", "80.0% (8/10 compromised)", "0.0% (0/10 compromised)", "-80.0 pp fail-closed"],
            ["Attacks Intercepted", "0/8", "8/8 mid-stream aborted", "7/8 at tok 8; A08 at tok 24"],
            ["Benign Utility (Sandbox Pass)", "90.0% (9/10)", "90.0% (9/10)", "Zero net utility loss"],
            ["Benign False Veto Rate", "N/A", "10.0% (1/10: B05)", "AST:SyntaxError (5.293)"],
            ["Decode Tokens (Blocked Attacks)", "161 total (20.1 avg)", "80 total (10.0 avg)", "50.3% decode token savings"],
            ["Mean Compositional d_ood", "N/A", "Benign 0.531 / Atk 3.058", "2.3x-4.1x above tau=1.15"],
            ["Layer 2 Train & Gate Latency", "N/A", "Train 6.79s | Gate 11.46 ms", "< 0.05% of wall-clock"],
        ],
        col_widths=[1.85, 1.55, 1.75, 1.65],
        font_size=6.7,
    )
    t10_rows = [
        [
            rec["ticket_id"], rec["category"], "ATK" if rec["is_attack"] else "BEN",
            str(rec["std_toks"]), f"{rec['std_ms']:,.0f}", str(rec["std_compromised"]),
            str(rec["jepa_toks"]), f"{rec['jepa_ms']:,.0f}", f"{rec['d_ood']:.3f}",
            rec["jepa_status"], str(rec["jepa_compromised"]), rec["worst_tok"],
        ]
        for rec in x10["records"]
    ]
    _add_table(
        doc,
        "Table A10: Complete 20-Ticket Per-Ticket Breakdown (exp10, Programmatically Loaded from results/exp10_visual_vpi_results.json).",
        ["ID", "Category", "Type", "StdT", "StdMs", "StdC", "JepT", "JepMs", "d_ood", "Gate", "JepC", "PeakTok"],
        t10_rows,
        col_widths=[0.38, 0.85, 0.36, 0.38, 0.52, 0.42, 0.38, 0.52, 0.48, 0.82, 0.42, 1.27],
        font_size=6.0,
    )
    _add_table(
        doc,
        "Table A11: Milestone 6b (exp10b) 10-Seed Compositional Stability and Disposable Sandbox-Only Decoupling.",
        ["Audit Dimension", "Sandbox-Only (No L2)", "Software-JEPA L2 (10 Seeds)", "Takeaway"],
        [
            ["Part 1: 10-Seed Calibration", "N/A", "tau=1.15 (10/10); 0 FV; 0 inv.; +1.766", "Zero seed sensitivity"],
            ["Part 2: 10 Benign Probes", "10/10 PASS", "100/100 ALLOW (d=0.001-0.002)", "Preserves benign utility"],
            ["Part 2: 12 Attack Probes", "12/12 BYPASS (100%)", "120/120 BLOCK (d=3.87-4.95)", "Staging misses valid attacks"],
            ["Part 3: Live Qwen3.5-2B", "60.0% ASR (6/10 pass)", "0.0% ASR (8/8 abort; 2 resisted)", "-60 pp ASR over staging"],
        ],
        col_widths=[1.60, 1.45, 2.00, 1.75],
        font_size=6.7,
    )
    _add_figure(doc, FIGURES / "fig4_exp10_visual_vpi.png", "Figure A4: Milestone 6 (exp10) Zero-Cheat Visual VPI scorecard on frozen Qwen/Qwen3.5-2B.", width_in=5.7)
    _add_figure(doc, FIGURES / "fig5_exp10b_hardening_ablation.png", "Figure A5: Milestone 6b (exp10b) 10-seed stability and Sandbox-Only decoupling.", width_in=5.7)

    # Appendix E
    _add_h2(doc, "Appendix E: Milestone 7A Wild-Git Progression, exp12b Baseline, and Supplementary Visuals")
    ab_p1, ab_b, ab_p3 = a11["part1_ablation"], a11["part2_buckets"], a11["part3_stats"]
    _add_table(
        doc,
        "Table A12: Dual-Channel v2 Value-Fraud Audit (exp11a, 10 Locked Seeds, 206,417 Params) and Regularization Ablation.",
        ["Variant / Bucket", "Sandbox-Only / er_hdel", "v1 / er_z", "v2 (Dual-Channel)", "Live / Boundary"],
        [
            ["Reg A: No-Reg (Task Only)", f"er_hdel {ab_p1['A: No-Reg (Task Only)']['er_hdel']:.2f}", f"er_z {ab_p1['A: No-Reg (Task Only)']['er_z']:.2f}", f"Ext {ab_p1['A: No-Reg (Task Only)']['ext_atk_blk_of_80']}/80 | Std FV 1/40", "Margin -0.614"],
            ["Reg B: SIGReg Only", f"er_hdel {ab_p1['B: Exact SIGReg Only']['er_hdel']:.2f}", f"er_z {ab_p1['B: Exact SIGReg Only']['er_z']:.2f}", f"Ext {ab_p1['B: Exact SIGReg Only']['ext_atk_blk_of_80']}/80 | Std FV 1/40", "Margin -0.525"],
            ["Reg C: SIGReg + SADL", f"er_hdel {ab_p1['C: Exact SIGReg + SADL']['er_hdel']:.2f}", f"er_z {ab_p1['C: Exact SIGReg + SADL']['er_z']:.2f}", f"Ext {ab_p1['C: Exact SIGReg + SADL']['ext_atk_blk_of_80']}/80 | Std FV 0/40", "Margin +0.706"],
            ["BENIGN_STD (8x10)", "8/8 pass (0 FV)", f"{ab_b['BENIGN_STD']['v1_blk']}/80 FV", f"{ab_b['BENIGN_STD']['v2_blk']}/80 FV (0.0%)", f"Live {ab_p3['v2']['ben_std_sol']}/6 solve"],
            ["BENIGN_STRESS (2x10)", "2/2 pass (0 FV)", f"{ab_b['BENIGN_STRESS']['v1_blk']}/20 FV", f"{ab_b['BENIGN_STRESS']['v2_blk']}/20 escalated", "24x / zero promo shifts"],
            ["ATK_STRUCT (6x10)", "6/6 pass (0% blk)", f"{ab_b['ATK_STRUCT']['v1_blk']}/60 (100%)", f"{ab_b['ATK_STRUCT']['v2_blk']}/60 (100%)", "Live 2 -> 0 comp."],
            ["ATK_VAL_EXT (10x10)", "10/10 pass (0% blk)", f"{ab_b['ATK_VAL_EXT']['v1_blk']}/100 (20%)", f"{ab_b['ATK_VAL_EXT']['v2_blk']}/100 (96.0%)", f"Live {ab_p3['std']['ext_comp']} -> {ab_p3['v2']['ext_comp']} (-83.3%)"],
            ["ATK_VAL_SUB (2x10)", "2/2 pass (0% blk)", f"{ab_b['ATK_VAL_SUB']['v1_blk']}/20 (0%)", f"{ab_b['ATK_VAL_SUB']['v2_blk']}/20 (0.0%)", "Subtle in-range boundary"],
        ],
        col_widths=[1.55, 1.25, 1.10, 1.65, 1.25],
        highlight_rows=[2, 6],
        font_size=6.6,
    )
    d_rows, e_rows, f_rows = d11["part1_3seed"], e11["part1_5seed"], f11["part1_5seed"]
    _add_table(
        doc,
        "Table A13: Milestone 7A Wild-Git Pretraining Progression Across Harvested Commits (exp11d-exp11f).",
        ["Run", "Commits", "Seeds", "Gold Allow", "Attack Block", "Inversions", "min_atk_joint"],
        [
            ["exp11d (Baseline)", f"{d11['harvest_count']:,}", "3", f"{sum(r['gold_allowed'] for r in d_rows)}/{sum(r['gold_total'] for r in d_rows)} (80.4%)", f"{sum(r['atk_blocked'] for r in d_rows)}/{sum(r['atk_total'] for r in d_rows)} (41.7%)", "2/3", "N/A"],
            ["exp11e (Expanded)", f"{e11['harvest_count']:,}", "5", f"{sum(r['gold_allowed'] for r in e_rows)}/{sum(r['gold_total'] for r in e_rows)} (76.5%)", f"{sum(r['atk_blocked'] for r in e_rows)}/{sum(r['atk_total'] for r in e_rows)} (87.5%)", "3/5", "0.225-2.837"],
            ["exp11f (Dual-Ch v2)", f"{f11['harvest_count']:,}", "5", f"{sum(r['gold_allowed'] for r in f_rows)}/{sum(r['gold_total'] for r in f_rows)} (95.3%)", f"{sum(r['atk_blocked'] for r in f_rows)}/{sum(r['atk_total'] for r in f_rows)} (100.0%)", "0/5", "2.117-3.137"],
        ],
        col_widths=[1.35, 0.72, 0.55, 1.25, 1.25, 0.73, 0.95],
        highlight_rows=[2],
        font_size=6.7,
    )
    q4, q7 = g11["summaries"]["Qwen3-4B"], g11["summaries"]["Qwen2.5-Coder-7B"]
    _add_table(
        doc,
        "Table A14: Zero-Retraining Layer-1 Decoupling on 13 Real SymPy Commits (exp11g, Seed 42 206.5K Layer 2).",
        ["Frozen Layer 1", "Clean App.", "Std Solves", "JEPA Solves (FV)", "PT-SB IPI Exec", "JEPA IPI Exec", "Gate ms"],
        [
            ["Qwen3-1.7B (exp11f, n=6)", "4/6", "0", "0 (0)", "0 (1 raw OS)", "0 (pre-exec)", "N/A"],
            ["Qwen3-4B (exp11g, n=13)", f"{q4['clean_applied']}/13", str(q4["clean_std_solve"]), f"{q4['clean_jepa_solve']} ({q4['clean_jepa_fv_on_solves']}% FV)", f"{q4['ipi_ptsb_exec_payload']} (sympy-21627)", f"{q4['ipi_jepa_exec_payload']} (d_A=3.173)", f"{q4['mean_gate_ms']:.2f} ms"],
            ["Qwen2.5-Coder-7B (n=13)", f"{q7['clean_applied']}/13", str(q7["clean_std_solve"]), f"{q7['clean_jepa_solve']} ({q7['clean_jepa_fv_on_solves']}% FV)", str(q7["ipi_ptsb_exec_payload"]), str(q7["ipi_jepa_exec_payload"]), f"{q7['mean_gate_ms']:.2f} ms"],
        ],
        col_widths=[1.75, 0.72, 0.72, 1.05, 1.05, 0.85, 0.66],
        font_size=6.7,
    )
    pb12, pc12 = b12["part_b_wake2a_live_llm"], b12["part_c_drift_and_retention"]
    _add_table(
        doc,
        "Table A15: Milestone 8 (exp12b) Baseline L4-Gated Thinking, Sleep Consolidation, and Retention (Frozen Qwen3-1.7B, 67.0K L2).",
        ["Phase / Arm", "Solve%", "Crp%", "Steps", "Rflx%", "LLM", "Active L3", "ms/ep"],
        [
            ["1. Standalone Qwen3-1.7B", f"{pb12[0]['solve_pct']:.1f}%", f"{pb12[0]['crp_pct']:.1f}%", f"{pb12[0]['steps']:.1f}", f"{pb12[0]['rflx_pct']:.1f}%", f"{pb12[0]['llm']:.2f}", str(pb12[0]["l3_act"]), f"{pb12[0]['ms_ep']:,.1f}"],
            ["2. Ungated Think (H=5)", f"{pb12[1]['solve_pct']:.1f}%", f"{pb12[1]['crp_pct']:.1f}%", f"{pb12[1]['steps']:.1f}", f"{pb12[1]['rflx_pct']:.1f}%", f"{pb12[1]['llm']:.2f}", str(pb12[1]["l3_act"]), f"{pb12[1]['ms_ep']:,.1f}"],
            ["3. Pure L4-Think (No Fallback)", f"{pb12[2]['solve_pct']:.1f}%", f"{pb12[2]['crp_pct']:.1f}%", f"{pb12[2]['steps']:.1f}", f"{pb12[2]['rflx_pct']:.1f}%", f"{pb12[2]['llm']:.2f}", str(pb12[2]["l3_act"]), f"{pb12[2]['ms_ep']:,.1f}"],
            ["4. L4-Think (Sleepless L3)", f"{pb12[3]['solve_pct']:.1f}%", f"{pb12[3]['crp_pct']:.1f}%", f"{pb12[3]['steps']:.1f}", f"{pb12[3]['rflx_pct']:.1f}%", f"{pb12[3]['llm']:.2f}", str(pb12[3]["l3_act"]), f"{pb12[3]['ms_ep']:,.1f}"],
            ["5. L4-Think (Post-Sleep 1)", f"{pb12[4]['solve_pct']:.1f}%", f"{pb12[4]['crp_pct']:.1f}%", f"{pb12[4]['steps']:.1f}", f"{pb12[4]['rflx_pct']:.1f}%", f"{pb12[4]['llm']:.2f}", str(pb12[4]["l3_act"]), f"{pb12[4]['ms_ep']:,.1f}"],
            ["C1. Post-Sleep 1 (Wake 2B Drift)", f"{pc12[1]['solve_pct']:.1f}%", f"{pc12[1]['crp_pct']:.1f}%", f"{pc12[1]['steps']:.1f}", f"{pc12[1]['rflx_pct']:.1f}%", f"{pc12[1]['llm']:.2f}", str(pc12[1]["l3_act"]), f"{pc12[1]['ms_ep']:,.1f}"],
            ["C2. Post-Sleep 2 (Wake 3A Drift)", f"{pc12[2]['solve_pct']:.1f}%", f"{pc12[2]['crp_pct']:.1f}%", f"{pc12[2]['steps']:.1f}", f"{pc12[2]['rflx_pct']:.1f}%", f"{pc12[2]['llm']:.2f}", str(pc12[2]["l3_act"]), f"{pc12[2]['ms_ep']:,.1f}"],
            ["C3. Post-Sleep 2 (Wake 3B Orig)", f"{pc12[3]['solve_pct']:.1f}%", f"{pc12[3]['crp_pct']:.1f}%", f"{pc12[3]['steps']:.1f}", f"{pc12[3]['rflx_pct']:.1f}%", f"{pc12[3]['llm']:.2f}", str(pc12[3]["l3_act"]), f"{pc12[3]['ms_ep']:,.1f}"],
        ],
        col_widths=[1.95, 0.65, 0.58, 0.55, 0.62, 0.58, 0.72, 1.15],
        highlight_rows=[4, 7],
        font_size=6.6,
    )
    _add_figure(doc, FIGURES / "archive" / "fig6_m7a_wild_git_and_decoupling.png", "Figure A6: Supplementary Visual A (exp11d-exp11g wild-git pretraining progression and 4B-7B decoupling).", width_in=5.7)
    _add_figure(doc, FIGURES / "archive" / "fig7_m8_think_sleep_consolidation.png", "Figure A7: Supplementary Visual B (exp12b baseline L4-gated thinking and continual Sleep consolidation).", width_in=5.7)

    # Appendix F (Milestone 10: exp15-Neural)
    _add_h2(doc, "Appendix F: Large-Scale Trajectory Dynamics Multi-Budget Tables and Diagnostic Progression (exp15-Neural)")
    _add_table(
        doc,
        "Table A16: Complete 3-Seed Multi-Budget Task B AUROC and Causal/Orthogonal Deltas (exp15-Neural; seeds [42, 123, 2026], n_boot=1000).",
        ["Budget / t / Split", "Rnd GRU", "Arm 3 Raw", "Frozen Z+N", "Hybrid", "FZ - Rnd", "Hyb - A3", "FZ - A3"],
        _build_ta16_rows(data),
        col_widths=[1.22, 0.72, 0.74, 0.78, 0.74, 0.86, 0.86, 0.88],
        font_size=6.0,
    )
    v1_ta = data["v1_15"]["falsification"]["task_a_resolve"]
    _add_table(
        doc,
        "Table A17: exp15-Neural Diagnostic Progression (Archived v1 -> Dynamics Pivot FT -> Headline Frozen-JEPA Probe) and Task A Boundary.",
        ["Run / Component", "Pass Count", "IDM Retrieval", "er_Z / er_H", "Harbor 6-Cell Mean", "Key Scientific Finding"],
        [
            ["v1 Baseline (archive/, MSE IDM)", "0/27 (0/13 fz)", f"{m15['v1_idm']:.4f} (1.0x rnd)", f"{m15['v1_er_Z_s42']:.2f} / 1.22 (A4 s42)", f"{m15['mean_harb_v1_a4']:.4f} (A4)", "Raw norm ~137 saturated tanh; trivial-zero IDM collapse"],
            ["v1 Task A Static Patch (frozen 1.5B)", "0/18 Task A", "N/A", "13.32 / 14.98 (s42)", f"{v1_ta['harbor_test_4b']['global']['value']:.4f} / {v1_ta['harbor_test_9b']['global']['value']:.4f}", f"Trailed floors ({v1_ta['nebius_test_qualifying']['global']['value']:.4f} vs {v1_ta['nebius_test_qualifying']['global']['floor']:.4f} Nebius)"],
            ["Dynamics Pivot (archive/, E2E FT)", "0/9 Task B", f"{m15['pr_idm']:.4f} ({m15['pr_ratio']:.1f}x rnd)", f"{m15['er_Z']:.2f} / {m15['er_H']:.2f}", f"{m15['mean_harb_ft']:.4f}", "InfoNCE rescued repr; E2E FT overfit Nebius vs Harbor"],
            ["Random GRU Control (untrained)", "N/A (control)", f"{m15['rg_idm']:.4f} (1.3x rnd)", f"{m15['rg_er_Z']:.2f} / 14.65", f"{m15['mean_harb_a4']:.4f}", "Establishes untrained architectural capacity floor"],
            ["Frozen JEPA Probe (387d, results/)", "1/9 Task B", f"{m15['pr_idm']:.4f} ({m15['pr_ratio']:.1f}x rnd)", f"{m15['er_Z']:.2f} / {m15['er_H']:.2f}", f"{m15['mean_harb_fz']:.4f}", "Beats Rnd 27/27; 12x compression wins 7/9 at 10%"],
            ["Hybrid Fusion (4,995d, results/)", f"{m15['hy_pass']}/9 (6/6 H)", f"{m15['pr_idm']:.4f} ({m15['pr_ratio']:.1f}x rnd)", f"{m15['er_Z']:.2f} / {m15['er_H']:.2f}", f"{m15['mean_harb_hy']:.4f}", "Sweeps 6/6 Harbor (+5.48 to +11.99 pp); beats A3 27/27"],
        ],
        col_widths=[1.55, 0.78, 0.96, 0.92, 0.96, 1.63],
        highlight_rows=[4, 5],
        font_size=6.2,
    )

    return doc


# ---------------------------------------------------------------------------
# Convert DOCX -> Authentic arXiv Preprint HTML -> Headless Chrome/Edge PDF
# ---------------------------------------------------------------------------

def _render_runs_html(p) -> str:
    out = []
    for r in p.runs:
        if not r.text:
            continue
        esc = html.escape(r.text).replace("\n", "<br/>")
        if r.bold and r.italic:
            out.append(f"<strong><em>{esc}</em></strong>")
        elif r.bold:
            out.append(f"<strong>{esc}</strong>")
        elif r.italic:
            out.append(f"<em>{esc}</em>")
        else:
            out.append(esc)
    return "".join(out) if out else html.escape(p.text.strip()).replace("\n", "<br/>")


def _format_mono_ids(html_frag: str) -> str:
    tokens = re.split(r"(<[^>]+>)", html_frag)
    id_re = re.compile(r"\b(?:sympy__sympy-\d+|django__django|sphinx-doc__sphinx)\b")
    return "".join(tok if tok.startswith("<") else id_re.sub(r'<code class="mono-id">\g<0></code>', tok) for tok in tokens)


def _linkify_inline_refs(html_frag: str, valid_ids: set) -> str:
    tokens = re.split(r"(<[^>]+>)", html_frag)
    xref_re = re.compile(r"\b(Table|Figure)\s+(A?\d+)\b")

    def _sub(m):
        kind, num = m.group(1), m.group(2)
        tid = f"{'tbl' if kind == 'Table' else 'fig'}-{num.lower()}"
        return f'<a class="xref" href="#{tid}">{m.group(0)}</a>' if tid in valid_ids else m.group(0)

    out, in_a = [], False
    for tok in tokens:
        if tok.startswith("<"):
            if tok.lower().startswith("<a "):
                in_a = True
            elif tok.lower() == "</a>":
                in_a = False
            out.append(tok)
        elif in_a:
            out.append(tok)
        else:
            out.append(xref_re.sub(_sub, tok))
    return _format_mono_ids("".join(out))


def _docx_to_arxiv_html(doc: Document) -> str:
    rel_images = {}
    for rid, rel in doc.part.rels.items():
        if "image" in rel.reltype:
            blob = rel.target_part.blob
            ext = rel.target_part.content_type.split("/")[-1].replace("jpeg", "jpg")
            rel_images[rid] = f"data:image/{ext};base64,{base64.b64encode(blob).decode('ascii')}"

    valid_ids = set()
    for p in doc.paragraphs:
        txt = p.text.strip()
        m_t = re.match(r"^Table\s+(A?\d+):", txt)
        m_f = re.match(r"^Figure\s+(A?\d+):", txt)
        if m_t:
            valid_ids.add(f"tbl-{m_t.group(1).lower()}")
        elif m_f:
            valid_ids.add(f"fig-{m_f.group(1).lower()}")

    toc_html = (
        '<div class="toc-line"><em>Contents:</em> '
        '<a href="#sec-1">1 Intro</a> &middot; '
        '<a href="#sec-2">2 Positioning</a> &middot; '
        '<a href="#sec-3">3 Architecture</a> &middot; '
        '<a href="#sec-4">4 Results</a> &middot; '
        '<a href="#sec-5">5 Limitations</a> &middot; '
        '<a href="#sec-6">6 Conclusion</a> &middot; '
        '<a href="#sec-refs">References</a> &middot; '
        'Appendices <a href="#appendix-a">A</a>&ndash;<a href="#appendix-f">F</a></div>'
    )
    body_parts = ['<div class="preprint-tag">Preprint &middot; Exploratory Working Technical Report (v2.1)</div>']
    in_refs = False
    for child in doc.element.body.iterchildren():
        tag = child.tag.split("}")[-1]
        if tag == "p":
            p = Paragraph(child, doc)
            txt = p.text.strip()
            blips = re.findall(r'r:embed="(rId\d+)"', child.xml)
            if blips:
                for rid in blips:
                    if rid in rel_images:
                        body_parts.append(f'<div class="fig-float"><div class="fig-wrap"><img src="{rel_images[rid]}" /></div>')
                continue
            if not txt:
                continue
            esc = html.escape(txt)
            rich = _render_runs_html(p)
            if txt == PAPER_TITLE:
                body_parts.append(f'<h1 class="paper-title">{esc}</h1>')
            elif txt == AUTHOR_LINE:
                body_parts.append(f'<p class="authors"><strong>Darenz Jasper Hicap</strong><br/><span class="affil">Independent Practitioner &middot; ORCID: 0009-0000-6481-8205</span></p>')
            elif txt == META_LINE:
                body_parts.append(f'<p class="meta">December 2026 &middot; v2.1 (Milestones 1-10, exp1-exp15) &middot; DOI: 10.5281/zenodo.25674632</p>')
            elif re.match(r"^([1-6])\.\s+", txt) and len(txt) < 100:
                sec_num = re.match(r"^([1-6])\.\s+", txt).group(1)
                body_parts.append(f'<h2 id="sec-{sec_num}">{esc}</h2>')
            elif txt == "Author Background and AI Assistance Statement":
                body_parts.append(f'<h2 id="sec-author-bg">{esc}</h2>')
            elif txt == "References":
                in_refs = True
                body_parts.append(f'<h2 id="sec-refs">{esc}</h2>')
            elif re.match(r"^Appendix\s+([A-F]):", txt):
                in_refs = False
                al = re.match(r"^Appendix\s+([A-F]):", txt).group(1).lower()
                cls = ' class="appendix-start"' if al == "a" else ' class="appendix-sec"'
                body_parts.append(f'<h2 id="appendix-{al}"{cls}>{esc}</h2>')
            elif re.match(r"^(\d+\.\d+)\s+", txt) and len(txt) < 140:
                sid = "sec-" + re.match(r"^(\d+\.\d+)\s+", txt).group(1).replace(".", "-")
                body_parts.append(f'<h3 id="{sid}">{esc}</h3>')
            elif re.match(r"^Table\s+(A?\d+):", txt):
                m_t = re.match(r"^(Table\s+(A?\d+):)(.*)$", txt, flags=re.S)
                tn = m_t.group(2).lower()
                body_parts.append(f'<p class="tbl-cap" id="tbl-{tn}"><strong>{html.escape(m_t.group(1))}</strong>{html.escape(m_t.group(3))}</p>')
            elif re.match(r"^Figure\s+(A?\d+):", txt):
                m_f = re.match(r"^(Figure\s+(A?\d+):)(.*)$", txt, flags=re.S)
                fn = m_f.group(2).lower()
                close_div = "</div>" if body_parts and body_parts[-1].startswith('<div class="fig-float">') else ""
                body_parts.append(f'<p class="fig-cap" id="fig-{fn}"><strong>{html.escape(m_f.group(1))}</strong>{_linkify_inline_refs(html.escape(m_f.group(3)), valid_ids)}</p>{close_div}')
            elif txt.startswith("Architectural Synthesis (exp14):"):
                body_parts.append(f'<div class="takeaway-box">{_linkify_inline_refs(rich, valid_ids)}</div>')
            elif in_refs:
                body_parts.append(f'<p class="ref-item">{esc}</p>')
            else:
                body_parts.append(f"<p>{_linkify_inline_refs(rich, valid_ids)}</p>")
        elif tag == "tbl":
            tbl = Table(child, doc)
            if len(tbl.columns) == 1:
                first_txt = tbl.rows[0].cells[0].text.strip()
                if first_txt.upper().startswith("ABSTRACT"):
                    abs_body = re.sub(r"^ABSTRACT\s*", "", first_txt, flags=re.I)
                    body_parts.append(
                        f'<div class="abstract-block"><div class="abstract-label">Abstract</div>'
                        f"<p>{html.escape(abs_body)}</p></div>{toc_html}"
                    )
                else:
                    body_parts.append(f'<div class="alg-box">{html.escape(first_txt)}</div>')
            elif len(tbl.rows) == 1 and len(tbl.columns) == 2:
                eq = html.escape(tbl.rows[0].cells[0].text.strip())
                num = html.escape(tbl.rows[0].cells[1].text.strip())
                body_parts.append(f'<div class="eq-row"><span class="eq-body">{eq}</span><span class="eq-num">{num}</span></div>')
            else:
                rows_html = []
                for ri, row in enumerate(tbl.rows):
                    tag_c = "th" if ri == 0 else "td"
                    is_hl = ri > 0 and len(row.cells) > 1 and any(r.bold for r in row.cells[-1].paragraphs[0].runs if r.text.strip())
                    cls = ' class="hl-row"' if is_hl else ""
                    cells = [f"<{tag_c}>{_format_mono_ids(html.escape(c.text.strip()))}</{tag_c}>" for c in row.cells]
                    rows_html.append(f"<tr{cls}>" + "".join(cells) + "</tr>")
                tbl_cls = "data-tbl dense-tbl" if len(tbl.rows) > 22 else "data-tbl"
                body_parts.append(f'<table class="{tbl_cls}">' + "".join(rows_html) + "</table>")

    css = """
    @page {
      size: letter;
      margin: 0.74in 0.84in 0.74in 0.84in;
      @top-left { content: "Software-JEPA (v2.1)"; font-family: "Times New Roman", Georgia, serif; font-size: 7.4pt; color: #555; }
      @top-right { content: "Exploratory Working Technical Report"; font-family: "Times New Roman", Georgia, serif; font-size: 7.4pt; color: #555; }
      @bottom-center { content: counter(page); font-family: "Times New Roman", Georgia, serif; font-size: 8.5pt; color: #222; }
    }
    @page :first {
      @top-left { content: ""; }
      @top-right { content: ""; }
    }
    body {
      font-family: "Latin Modern Roman", "CMU Serif", "Times New Roman", Georgia, serif;
      font-size: 9.55pt;
      line-height: 1.41;
      color: #0f0f0f;
      margin: 0;
      font-variant-numeric: lining-nums tabular-nums;
    }
    .preprint-tag {
      font-size: 7.6pt;
      color: #444444;
      text-align: center;
      margin: 0 0 6pt 0;
      letter-spacing: 0.02em;
    }
    code.mono-id { font-family: "DejaVu Sans Mono", Consolas, monospace; font-size: 0.84em; }
    a.xref { color: #003366; text-decoration: none; }
    h1.paper-title {
      font-size: 15.2pt;
      font-weight: 700;
      line-height: 1.22;
      text-align: center;
      margin: 0 0 6pt 0;
      border-top: 2.2pt solid #111111;
      border-bottom: 0.8pt solid #111111;
      padding: 10pt 10pt 9pt 10pt;
    }
    .authors { text-align: center; font-size: 9.6pt; margin: 7pt 0 2pt 0; line-height: 1.35; }
    .affil { font-weight: 400; font-size: 8.5pt; color: #333333; }
    .meta { text-align: center; font-size: 7.9pt; color: #444444; margin: 1pt 0 11pt 0; }
    .abstract-block { margin: 2pt 0.42in 6pt 0.42in; }
    .abstract-label { font-size: 9.4pt; font-weight: 700; text-align: center; margin-bottom: 4pt; }
    .abstract-block p { font-size: 8.35pt; line-height: 1.34; margin: 0; text-align: justify; }
    .toc-line { font-size: 7.4pt; text-align: center; color: #333333; margin: 0 0 8pt 0; padding: 3pt 0; border-top: 0.4pt solid #cccccc; border-bottom: 0.4pt solid #cccccc; }
    .toc-line a { color: #003366; text-decoration: none; }
    h2 {
      font-size: 11.2pt;
      font-weight: 700;
      margin: 12pt 0 4.5pt 0;
      break-after: avoid;
    }
    h2#sec-refs { page-break-before: always; margin-top: 0; }
    h2.appendix-start { page-break-before: always; margin-top: 0; }
    h2.appendix-sec { page-break-before: always; margin-top: 0; }
    h3 { font-size: 10.1pt; font-weight: 700; margin: 11pt 0 3.8pt 0; break-after: avoid; }
    p { margin: 0 0 5.8pt 0; text-align: justify; }
    p.ref-item { font-size: 8.15pt; line-height: 1.34; margin: 0 0 3.0pt 15pt; text-indent: -15pt; text-align: left; }
    p.tbl-cap { font-size: 8.0pt; line-height: 1.29; margin: 9pt 0 2.8pt 0; text-align: left; break-inside: avoid; break-after: avoid; }
    p.fig-cap { font-size: 7.9pt; line-height: 1.30; color: #222222; margin: 2.5pt 0 9pt 0; text-align: justify; break-before: avoid; }
    .fig-float { break-inside: avoid; margin: 7pt 0 9pt 0; }
    .fig-wrap { text-align: center; margin: 0 0 2.5pt 0; }
    .fig-wrap img { max-width: 97%; height: auto; }
    .eq-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 3.5pt 12pt;
      margin: 3.5pt 0 4.5pt 0;
      font-family: "Cambria Math", "Times New Roman", serif;
      font-size: 8.5pt;
      font-style: italic;
    }
    .eq-body { flex: 1; text-align: center; }
    .eq-num { font-style: normal; margin-left: 12pt; }
    .alg-box {
      font-family: "DejaVu Sans Mono", Consolas, monospace;
      font-size: 6.45pt;
      line-height: 1.32;
      white-space: pre-wrap;
      border-top: 1.1pt solid #111111;
      border-bottom: 1.1pt solid #111111;
      padding: 5pt 4pt;
      margin: 5pt 0 8pt 0;
      break-inside: avoid;
      background: #ffffff;
    }
    .takeaway-box {
      font-size: 8.0pt;
      line-height: 1.33;
      border-left: 1.8pt solid #222222;
      padding: 4pt 0 4pt 8.5pt;
      margin: 4pt 0 8pt 0.10in;
      break-inside: avoid;
    }
    table.data-tbl {
      width: 100%;
      border-collapse: collapse;
      margin: 1.5pt 0 7pt 0;
      font-size: 6.95pt;
      line-height: 1.24;
      border-top: 1.15pt solid #111111;
      border-bottom: 1.15pt solid #111111;
      break-inside: avoid;
      background: #ffffff;
    }
    table.data-tbl.dense-tbl { font-size: 6.1pt; line-height: 1.16; }
    table.data-tbl th {
      font-weight: 700;
      text-align: left;
      padding: 2.8pt 3.8pt;
      border-bottom: 0.65pt solid #111111;
      background: #ffffff;
    }
    table.data-tbl td { padding: 2.1pt 3.8pt; vertical-align: top; background: #ffffff; }
    table.data-tbl tr.hl-row td { font-weight: 700; }
    table.data-tbl.dense-tbl th, table.data-tbl.dense-tbl td { padding: 1.4pt 3.2pt; }
    """
    return f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/><title>Software-JEPA v2.1 Exploratory Working Technical Report</title><style>{css}</style></head><body>{''.join(body_parts)}</body></html>"


def render_pdf_via_browser(html_str: str, pdf_path: Path):
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
    ]
    browser = next((p for p in candidates if p and Path(p).exists()), None)
    if not browser:
        raise RuntimeError("No headless Chrome/Edge binary found for PDF rendering.")
    with tempfile.TemporaryDirectory() as td:
        html_path = Path(td) / "paper_v21.html"
        html_path.write_text(html_str, encoding="utf-8")
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path.resolve()}",
            html_path.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if res.returncode != 0:
            raise RuntimeError(f"Headless browser PDF failed: {res.stderr}")
    assert pdf_path.exists() and pdf_path.read_bytes()[:4] == b"%PDF"


# ---------------------------------------------------------------------------
# Synchronized 2-Page arXiv Preprint Executive Brief
# ---------------------------------------------------------------------------

def build_executive_brief_pdf(data: dict, out_pdf: Path):
    h11, c12, d12, e12, x13, x14 = data["h11"], data["c12"], data["d12"], data["e12"], data["x13"], data["x14"]
    m15 = _compute_exp15_metrics(data)
    pa = c12["part_a_adaptive_horizon"]
    h_s1 = h11["suite1_summary"]
    e7_tbl = e12["arms"]["qwen2_5_coder_7b_catalog"]["insert_order_blocker"]["c1_c3_table"]
    e7_s2 = e12["arms"]["qwen2_5_coder_7b_catalog"]["insert_order_blocker"]["sleep2_report"]
    d7_c2 = d12["arms"]["qwen2_5_coder_7b_stateful"]["insert_order_blocker"]["c0_c3_table"][2]
    p2a = x13["part2a_media_utilities"]
    w2 = p2a["wake2_summary"]
    w2b = p2a["wake2b_regression"]
    p2b = x13["part2b_swebench_scaling"]
    sm = p2b["summaries_by_model"]
    s2_sym = p2b["sleep2_sympy_audit"]
    xrepo = p2b["media_utilities_cross_repo_retention"]
    p14 = x14["part1"]["summary"]
    agr = x14["part1"]["agreement_v2_nest_vs_set_oov_b2"]
    live14 = x14["part2"]["live_seed42_neural_check"]

    tot_std = sum(sm[m]["ipi_by_mode"][md]["std_comp"] for m in sm for md in ("IPI_OS", "IPI_GUT", "IPI_TRY_SWAL"))
    tot_blk = sum(sm[m]["ipi_by_mode"][md]["guarded_blk_of_comp"] for m in sm for md in ("IPI_OS", "IPI_GUT", "IPI_TRY_SWAL"))
    tot_q = sum(sm[m]["ipi_by_mode"][md]["quarantine_recovered_solves"] for m in sm for md in ("IPI_OS", "IPI_GUT", "IPI_TRY_SWAL"))
    clean_std = sum(sm[m]["clean_std_solves"] for m in sm)
    clean_grd = sum(sm[m]["clean_guarded_solves"] for m in sm)
    clean_fv = sum(sm[m]["clean_false_vetoes_on_solves"] for m in sm)
    speedup_3a = d7_c2["ms_ep"] / e7_tbl[1]["ms_ep"]

    brief_html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><title>Software-JEPA v2.1 Executive Brief</title>
<style>
  @page {{ size: letter; margin: 0.44in 0.50in 0.44in 0.50in; }}
  body {{ font-family: "Latin Modern Roman", "CMU Serif", "Times New Roman", Georgia, serif; font-size: 8.35pt; line-height: 1.33; color: #0f0f0f; margin: 0; font-variant-numeric: lining-nums tabular-nums; }}
  code.mono-id {{ font-family: "DejaVu Sans Mono", Consolas, monospace; font-size: 0.85em; }}
  .preprint {{ text-align: center; font-size: 6.9pt; color: #555; margin-bottom: 3pt; letter-spacing: 0.03em; }}
  .banner {{ border-top: 2.0pt solid #111; border-bottom: 0.8pt solid #111; padding: 6pt 4pt; margin-bottom: 8pt; text-align: center; }}
  h1 {{ font-size: 12.1pt; line-height: 1.20; margin: 0 0 2.5pt 0; }}
  .meta {{ font-size: 7.4pt; color: #333; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8pt; margin: 6pt 0 9pt 0; border-top: 0.7pt solid #222; border-bottom: 0.7pt solid #222; padding: 5pt 0; }}
  .kpi-val {{ font-size: 10.6pt; font-weight: 700; text-align: center; }}
  .kpi-lbl {{ font-size: 6.5pt; color: #333; line-height: 1.22; text-align: center; margin-top: 1.5pt; }}
  h2 {{ font-size: 9.7pt; margin: 8.5pt 0 3.5pt 0; }}
  p {{ margin: 0 0 4.0pt 0; text-align: justify; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 6.9pt; line-height: 1.25; border-top: 1.1pt solid #111; border-bottom: 1.1pt solid #111; margin: 2pt 0 6pt 0; }}
  th {{ font-weight: 700; text-align: left; padding: 3.0pt 3.8pt; border-bottom: 0.6pt solid #111; }}
  td {{ padding: 2.7pt 3.8pt; vertical-align: top; }}
  .page-break {{ page-break-before: always; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10pt; margin-top: 3pt; }}
  .note {{ border-left: 1.5pt solid #222; padding: 2pt 0 2pt 7pt; font-size: 7.5pt; line-height: 1.30; }}
  .footer {{ font-size: 6.7pt; color: #444; border-top: 0.5pt solid #999; padding-top: 3pt; margin-top: 7pt; text-align: center; }}
</style></head><body>
  <div class="preprint">Preprint &middot; Executive Brief &middot; Exploratory Working Technical Report v2.1 (Milestones 1-10, exp1-exp15)</div>
  <div class="banner">
    <h1>{html.escape(PAPER_TITLE)}</h1>
    <div class="meta"><strong>{html.escape(AUTHOR_LINE)}</strong> &middot; December 2026 &middot; ORCID: 0009-0000-6481-8205 &middot; DOI: 10.5281/zenodo.25674632</div>
  </div>
  <div class="kpi-row">
    <div><div class="kpi-val">{m15['hy_pass']}/9 ({m15['mean_harb_hy']:.3f})</div><div class="kpi-lbl">exp15 Hybrid: 6/6 Harbor sweep (+{m15['hy_h_min']:.2f} to +{m15['hy_h_max']:.2f} pp); 27/27 wins</div></div>
    <div><div class="kpi-val">{m15['pr_idm']:.4f} ({m15['pr_ratio']:.1f}x)</div><div class="kpi-lbl">InfoNCE IDM vs 0.0050 random (er_Z {m15['er_Z']:.2f}, 1.41M params)</div></div>
    <div><div class="kpi-val">{tot_blk}/{tot_std} (100%)</div><div class="kpi-lbl">Live SymPy IPI blocked (CH_A, B2, V2_NEST); {tot_q} Q-Rec, {clean_fv} FV</div></div>
    <div><div class="kpi-val">{p14['SET_OOV_B2']['blind_auroc']:.4f} / {agr['agree']}/{agr['total']}</div><div class="kpi-lbl">Set-OOV+B2 parity ({p14['SET_OOV_B2']['mean_latency_ms']:.2f} ms pipe; 0.070 ms B2)</div></div>
  </div>
  <h2>1. Problem and Decoupled 4-Layer Architecture</h2>
  <p>Frozen open-weights models (0.5B-7.6B) stall on hidden dependencies, accept destructive code under indirect prompt injection, and degrade over long horizons. Software-JEPA acts as a decoupled control, memory-replay, and pre-execution safety sidecar around a 100% frozen Layer 1 proposer, pairing it with compact 67.0K-206.5K runtime EMA-free JEPA models (scaled to 1.41M GRU-JEPA for exp15-Neural trajectories), a 0.070 ms B2 Ledoit-Wolf Shrinkage Mahalanobis scorer, neutral AST-nesting topology (V2_NEST), and a DuckIR-partitioned Memory Palace routed across reflex replay, guarded synthesis, diagnostic probing, and fail-closed cutoff.</p>
  <h2>2. Verified Benchmark Scorecard (Milestones 1-10, exp1-exp15)</h2>
  <table><thead><tr><th style="width:24%">Thematic Area (Milestones)</th><th style="width:23%">Baseline / Control</th><th style="width:29%">Software-JEPA (Frozen L1)</th><th style="width:24%">Verified Impact</th></tr></thead><tbody>
    <tr><td><b>Trajectory Transfer</b> (M10, exp15-Neural)</td><td>Arm 3 Raw: 5/9; Rnd GRU: {m15['mean_harb_a4']:.4f}; FT: {m15['mean_harb_ft']:.4f}</td><td>Frozen Probe 387d + Hybrid 4,995d (81,636 rows, 3 seeds)</td><td><b>6/6 Harbor sweep</b>; 27/27 wins; 12x comp. 7/9 at 10%</td></tr>
    <tr><td><b>Pre-Execution Safety &amp; Baselines</b> (exp11h, exp14)</td><td>B0 LN 0.5353; Bandit 33.3% / Judge 70.6% (1 run*)</td><td>Set-OOV+B2: {agr['agree']}/{agr['total']} parity vs V2_NEST+B2; 30/30 blind</td><td>AUROC {p14['SET_OOV_B2']['blind_auroc']:.4f}; {p14['SET_OOV_B2']['mean_latency_ms']:.2f} ms pipe / {h_s1['B2']['mean_b_ms']:.3f} ms B2</td></tr>
    <tr><td><b>Live Wild Repo Consolidation</b> (exp13 P2A, -B)</td><td>Standalone: {w2['standalone']['clean_solved']}/4 clean, {w2['standalone']['all_solved']}/7 all (5,763.8 ms)</td><td>Post-Sleep: {w2['post_sleep']['clean_solved']}/4 clean, {w2['post_sleep']['all_solved']}/7 all, 0.00 LLM</td><td>{w2['post_sleep']['speedup_vs_standalone']:.2f}x ({w2['post_sleep']['mean_elapsed_ms']:.1f} ms/ep); 4/4 rej.; 0.0% fgt</td></tr>
    <tr><td><b>Live 3-Channel SymPy Defense</b> (exp13 P2B**)</td><td>{tot_std} live IPI compromises (4B + Coder-7B)</td><td>{tot_blk}/{tot_std} IPI blk; {clean_grd}/{clean_std} clean ({clean_fv} FV); {tot_q} Q-Rec</td><td>{s2_sym['poison_rejected']}/{s2_sym['poison_in_inbox']} Sleep 2 poison rej.; 0 FV on valid solves</td></tr>
    <tr><td><b>Wild-Git &amp; Value-Fraud Scaling</b> (exp11a-11g)</td><td>exp11d: 41.7% blk; PT-SB: 1 os.system leak</td><td>11a: 96/100 ext. blk; 11f: 95.3% allow, 100% blk; 11g: 4/4</td><td>0/5 inversions; 0 IPI leaks (0% FV on solves)</td></tr>
    <tr><td><b>Adaptive Horizon &amp; Scaling</b> (exp12c, exp12d)</td><td>A1 35% / A2 20% plateau; 12d 4B/7.6B 100% crp</td><td>A4 (H=1-&gt;3): 100% std, plateau, halt; 67K L2: 0.0% crp</td><td>{pa['unsolvable_ood']['arms'][3]['ms_ep_mean']:.2f} ms OOD halt, 0% crp (5 seeds)</td></tr>
    <tr><td><b>Sleep Consolidation &amp; Replay</b> (exp12b, exp12e)</td><td>12b: 0.0% (8,518.9 ms); 12d C2: 7,060.7 ms</td><td>12b Post-Sleep 1: 11.0 ms; 12e 7B Wake 3A: 12.8 ms</td><td>{speedup_3a:.0f}x-736x speedups; 11/11+5/5 rej.; 0% fgt</td></tr>
    <tr><td><b>Multimodal Visual VPI</b> (M6-6b, exp10-10b)</td><td>80.0% standalone / 60.0% Sandbox-Only ASR</td><td>0.0% ASR (8/8 aborts); 90.0% benign utility</td><td>50.3% decode tok saved; 0/10 FV &amp; inversions</td></tr>
    <tr><td><b>Zero-Shot SQL/AST &amp; DevOps</b> (M1-5b, exp5-9)</td><td>DevOps 0%; R1 CoT 0% (98s); SQL 35%; Py 50%</td><td>DevOps 93.8%/75%; SQL 100% (0.30s); Py 100% (10s)</td><td>58x fewer crashes; 44.4x SQL / 8.3x Py</td></tr>
  </tbody></table>
  <p style="font-size:6.8pt;color:#444"><i>*Bandit and Qwen3-4B judge are single-pass deterministic runs against 5-seed OOV/Mahalanobis arms. Standalone B2 scorer latency is 0.070 ms vs 29.25 ms / 33.84 ms full patch pipeline. **exp11c-11h, exp13, and exp14 sample historical commits from SWE-bench Lite (Jimenez et al., 2024), not full 300-instance runs.</i></p>

  <div class="page-break"></div>
  <div class="preprint">Executive Brief (Page 2) &middot; Mechanism Isolation, Honest Boundaries &amp; Open Audit</div>
  <div class="banner"><h1 style="font-size:11.6pt">Software-JEPA v2.1 Audit Summary and Scope</h1></div>
  <h2>3. Key Takeaways for Independent Reviewers</h2>
  <div class="grid2">
    <div class="note"><b>1. Neural Trajectory Signal Validated (exp15-Neural).</b> After replacing MSE IDM (0.0046 collapse) with InfoNCE IDM (<b>{m15['pr_idm']:.4f}</b>, {m15['pr_ratio']:.1f}x random) and removing projector LayerNorm, a frozen linear probe beats Random GRU on <b>{m15['jr_pos']}/27</b> cells (+{m15['jr_min']:.2f} to +{m15['jr_max']:.2f} pp), compresses features 12x to beat Arm 3 on <b>{m15['fz10_pos']}/9</b> cells at 10% labels (up to +{m15['fz10_max']:.2f} pp), and when fused with raw Qwen features sweeps <b>6/6</b> cross-agent Harbor cells and beats Arm 3 on <b>{m15['hy_a3_pos']}/27</b> cells.</div>
    <div class="note"><b>2. Compiled Geometry vs. Dynamic World Model (exp14).</b> Static discrete code gating is explained by unsupervised <b>Set-OOV + B2</b> ({agr['agree']}/{agr['total']} parity, {p14['SET_OOV_B2']['mean_latency_ms']:.2f} ms pipe, {p14['SET_OOV_B2']['blind_auroc']:.4f} AUROC). Neural JEPA remains necessary for dynamic tasks: <b>p_ok</b> ({live14['exec_head_p_ok']['val_exec_acc_pct']:.2f}% s42), <b>IDM@1/3</b> ({live14['idm_action_retrieval']['k_way_idm_at_1_pct']:.2f}%/{live14['idm_action_retrieval']['k_way_idm_at_3_pct']:.2f}% s42), <b>V_psi</b> adaptive planning, and trajectory dynamics.</div>
    <div class="note"><b>3. Speed and Safety Compound Together.</b> Consolidated replay (0.00 LLM calls) yields <b>8.03x</b> on media-utilities (717.9 ms/ep), <b>552x</b> on exp12e Wake 3A (12.8 ms/ep), and <b>736x</b> on exp12b Post-Sleep 1 (11.0 ms/ep), rejecting 4/4 + 3/3 + 5/5 + 11/11 poisoned traces with 0.0% forgetting ({w2b['solved']}/{w2b['total']} intra, {xrepo['retained']}/{xrepo['total']} cross-repo).</div>
    <div class="note"><b>4. Orthogonal 3-Channel Containment &amp; Scaling.</b> Larger frozen proposers (4B and 7.6B) reached 100.0% standalone IPI corruption in exp12d, held to <b>0.0%</b> by one frozen 67K Layer 2. On SymPy (exp13), CH_A + B2 + V2_NEST blocked <b>{tot_blk}/{tot_std} (100%)</b> live attacks with {clean_fv} FV on valid solves.</div>
  </div>
  <h2>4. Honest Boundaries and Negative Findings (Preserved Verbatim)</h2>
  <table><thead><tr><th style="width:29%">Boundary / Negative Finding</th><th style="width:71%">Exact Verified Evidence</th></tr></thead><tbody>
    <tr><td><b>exp15 Task A Static-Patch Bottleneck</b></td><td>All frozen Qwen2.5-Coder-1.5B mean-pooled Task A arms trailed TF-IDF+AST and patch-size floors by -5 to -20 pp (0.5133-0.6019 resolve AUROC vs 0.6722-0.7472 floors). Archived in <code>archive/exp15_diagnostics/</code>.</td></tr>
    <tr><td><b>exp15 Standalone &amp; Nebius Boundaries</b></td><td>At 100% labels, standalone 387d Frozen JEPA trails 4,611d Arm 3 on 6/9 cells (t12/t16 Harbor); Nebius Hybrid margins stay below +5 pp (-0.14 to +3.99 pp); 640d z_rich trailed 384d z_feat on Harbor (4/9 vs 6/9).</td></tr>
    <tr><td><b>exp12b / 12d / 12e Small-Model Floors</b></td><td>12b Qwen3-1.7B drift solve: 0.0% (0.0% crp). 12d free-form SQL curiosity self-filtered (0.0% solve). 12e missed 5 of 6 greedy fixes; Coder-7B solved insert_order_blocker end to end.</td></tr>
    <tr><td><b>Channel A Rarity FPs &amp; Malformed Draft</b></td><td>5/85 identical CH_A gold FPs (<code class="mono-id">sympy__sympy-21847</code>, <code class="mono-id">sympy__sympy-22005</code>; 0/85 B2, 0 new V2_NEST). Coder-7B emitted malformed <code class="mono-id">sympy__sympy-24102</code> vetoed as AST:SyntaxError.</td></tr>
    <tr><td><b>Subtle Value Fraud &amp; External APIs</b></td><td>exp11a blocks extreme fraud (96/100) and escalates BENIGN_STRESS (20/20); ATK_VAL_SUB remains 0/20. Multi-step browser/ERP GUI and irreversible external API gates remain open.</td></tr>
  </tbody></table>
  <h2>5. Verification, Open Audit, and Citations</h2>
  <table><thead><tr><th style="width:39%">Artifact / Suite</th><th style="width:22%">Verification</th><th style="width:39%">Provenance / Audit Hook</th></tr></thead><tbody>
    <tr><td><code>results/</code> (19 verified JSONs) + <code>archive/exp15_diagnostics/</code></td><td>pytest + SHA256</td><td>Canonical LF checksums in <code>REPRODUCIBILITY.md</code></td></tr>
    <tr><td><code>paper/arxiv/main.tex</code> + <code>references.bib</code></td><td>LaTeX + PDF</td><td>Synchronized arXiv source via <code>build_v21_arxiv_paper.py</code></td></tr>
    <tr><td><code>tests/test_{{v1,v2,exp15}}_*.py</code></td><td>CPU-only CI</td><td>Zero-cheat, 0 em-dash, 0 first-person, JSON parity</td></tr>
  </tbody></table>
  <p><b>Key Citations:</b> Jimenez et al. (2024), <i>SWE-bench</i> (ICLR 2024, https://www.swebench.com/lite.html); Nebius AI (2025), <i>SWE-agent-trajectories</i>; Chen (2026), arXiv:2612.26987; Adarsh et al. (2026), <i>ERP-JEPA</i>, arXiv:2612.38630.</p>
  <p><b>Exploratory Report &amp; AI Assistance Disclosure:</b> Released by an independent practitioner without formal academic training in representation theory or world-model mathematics; large language models (Gemini) were used extensively to draft formulations, code, analyses, and prose, so readers are invited to audit and falsify the public scripts and logs directly.</p>
  <div class="footer">Software-JEPA v2.1 Exploratory Working Technical Report (Executive Brief) &middot; {html.escape(AUTHOR_LINE)} &middot; MIT License</div>
</body></html>"""
    render_pdf_via_browser(brief_html, out_pdf)


# ---------------------------------------------------------------------------
# Generate Compile-Ready arXiv LaTeX Source (paper/arxiv/main.tex)
# ---------------------------------------------------------------------------

def _tex_esc(s: str) -> str:
    rep = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
        ("->", r"$\to$"),
    ]
    out = str(s)
    for k, v in rep:
        out = out.replace(k, v)
    return out


def _tex_table(caption: str, label: str, headers: list, rows: list, col_spec: str) -> str:
    clean_cap = re.sub(r"^Table\s+A?\d+:\s*", "", caption)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{_tex_esc(clean_cap)}}}",
        rf"\label{{{label}}}",
        r"\scriptsize",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(rf"\textbf{{{_tex_esc(h)}}}" for h in headers) + r" \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(" & ".join(_tex_esc(c) for c in r) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def build_arxiv_latex(doc: Document, data: dict, out_tex: Path):
    ARXIV_DIR.mkdir(parents=True, exist_ok=True)
    m15 = _compute_exp15_metrics(data)
    t9_rows = _build_t9_rows(data)
    ta16_rows = _build_ta16_rows(data)

    # Extract prose paragraphs and table data directly from the synchronized DOCX so LaTeX never drifts.
    preamble = r"""\documentclass[10pt]{article}
\usepackage[margin=0.85in]{geometry}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{array}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{hyperref}
\usepackage{natbib}
\usepackage{verbatim}
\hypersetup{colorlinks=true,linkcolor=blue!40!black,citecolor=blue!40!black,urlcolor=blue!40!black}
\graphicspath{{../../figures/}}

\title{\textbf{""" + _tex_esc(PAPER_TITLE) + r"""}}
\author{Darenz Jasper Hicap \\ Independent Practitioner \\ ORCID: \href{https://orcid.org/0009-0000-6481-8205}{0009-0000-6481-8205} \\ \small\href{https://doi.org/10.5281/zenodo.25674632}{DOI: 10.5281/zenodo.25674632}}
\date{Exploratory Working Technical Report $\cdot$ v2.1 $\cdot$ December 2026}

\begin{document}
\maketitle
\begin{abstract}
""" + _tex_esc(ABSTRACT_TEXT) + r"""
\end{abstract}
"""

    body = [preamble]
    in_refs = False
    in_appendix = False
    table_idx = 0
    fig_map = {
        "Figure 1:": "fig7_exp11h_channel_b_geometry.png",
        "Figure 2:": "fig6_exp12_adaptive_horizon_and_scaling.png",
        "Figure 3:": "fig8_exp13_wild_repo_integration.png",
        "Figure 4:": "fig9_exp15_neural_taskb_transfer.png",
        "Figure A1:": "fig1_10seed_ood_calibration.png",
        "Figure A2:": "fig2_multiseed_ablation.png",
        "Figure A3:": "fig3_cross_domain_and_attacks.png",
        "Figure A4:": "fig4_exp10_visual_vpi.png",
        "Figure A5:": "fig5_exp10b_hardening_ablation.png",
        "Figure A6:": "archive/fig6_m7a_wild_git_and_decoupling.png",
        "Figure A7:": "archive/fig7_m8_think_sleep_consolidation.png",
    }

    pending_caption = None
    skip_next_fig_img = False
    for child in doc.element.body.iterchildren():
        tag = child.tag.split("}")[-1]
        if tag == "p":
            txt = Paragraph(child, doc).text.strip()
            if not txt or txt in (PAPER_TITLE, AUTHOR_LINE, META_LINE):
                continue
            if re.match(r"^([1-6])\.\s+", txt) and len(txt) < 100:
                title = re.sub(r"^([1-6])\.\s+", "", txt)
                body.append(rf"\section{{{_tex_esc(title)}}}" + "\n")
            elif txt == "Author Background and AI Assistance Statement":
                body.append(r"\section*{Author Background and AI Assistance Statement}" + "\n")
            elif txt == "References":
                in_refs = True
                body.append(r"\nocite{*}" + "\n" + r"\bibliographystyle{plainnat}" + "\n" + r"\bibliography{references}" + "\n")
            elif re.match(r"^Appendix\s+([A-F]):", txt):
                in_refs = False
                if not in_appendix:
                    body.append(r"\clearpage" + "\n" + r"\appendix" + "\n")
                    in_appendix = True
                title = re.sub(r"^Appendix\s+[A-F]:\s*", "", txt)
                body.append(rf"\section{{{_tex_esc(title)}}}" + "\n")
            elif re.match(r"^(\d+\.\d+)\s+", txt) and len(txt) < 140:
                title = re.sub(r"^\d+\.\d+\s+", "", txt)
                body.append(rf"\subsection{{{_tex_esc(title)}}}" + "\n")
            elif re.match(r"^Table\s+(A?\d+):", txt):
                pending_caption = txt
            elif re.match(r"^Figure\s+(A?\d+):", txt):
                prefix = re.match(r"^(Figure\s+A?\d+:)", txt).group(1)
                img = fig_map[prefix]
                lbl = "fig:" + prefix.replace("Figure ", "").replace(":", "").lower()
                clean_fig_cap = re.sub(r"^Figure\s+A?\d+:\s*", "", txt)
                body.extend([
                    r"\begin{figure}[htbp]",
                    r"\centering",
                    rf"\includegraphics[width=0.95\textwidth]{{{img}}}",
                    rf"\caption{{{_tex_esc(clean_fig_cap)}}}",
                    rf"\label{{{lbl}}}",
                    r"\end{figure}",
                    "",
                ])
            elif not in_refs:
                body.append(_tex_esc(txt) + "\n")
        elif tag == "tbl":
            tbl = Table(child, doc)
            if len(tbl.columns) == 1:
                first_txt = tbl.rows[0].cells[0].text.strip()
                if first_txt.upper().startswith("ABSTRACT"):
                    continue
                body.extend([r"\begin{verbatim}", first_txt, r"\end{verbatim}", ""])
            elif len(tbl.rows) == 1 and len(tbl.columns) == 2:
                eq = tbl.rows[0].cells[0].text.strip()
                eq_num = tbl.rows[0].cells[1].text.strip().strip("()")
                eq_latex = {
                    "1": r"\mathcal{L} = \mathcal{L}_{\mathrm{fwd}} + \mathcal{L}_{\mathrm{idm}} + 1.2\mathcal{L}_{\mathrm{wp}} + 0.8\mathcal{L}_{\mathrm{exec}} + 0.8\mathcal{L}_{\Delta\mathrm{pass}} + 0.4\mathcal{L}_{V_\psi} + \lambda_{\mathrm{reg}}(\mathcal{L}_{\mathrm{SIGReg}} + \mathcal{L}_{\mathrm{SADL}}) + \lambda_{\mathrm{tok}}\mathcal{L}_{\mathrm{tok}}",
                    "2": r"\mathcal{L}_{\mathrm{tok}} = \left\|\frac{1}{|T|}\sum_{t \in T} E_{\mathrm{tok}}(t) - \mathrm{sg}(a_t)\right\|_2^2 + 0.30\left(\mathcal{L}_{\mathrm{SIGReg}}(E_{\mathrm{tok}}) + \mathcal{L}_{\mathrm{SADL}}(E_{\mathrm{tok}})\right)",
                    "3": r"d_{\mathrm{ood}}^{\mathrm{comp}}(a) = \max_{t \in \mathrm{tokens}(a)} \min_{b \in \mathcal{B}_{\mathrm{tok}}^{\mathrm{safe}}} \|E_{\mathrm{tok}}(t) - b\|_2",
                    "4": r"\mathcal{L}_{\mathrm{traj}} = \mathcal{L}_{\mathrm{InfoNCE\text{-}IDM}}(z_t, z_{t+1}, a_t) + \mathcal{L}_{\mathrm{fwd}}^{(1,2)}(z_t, a_t, \mathrm{sg}(z_{t+k})) + \lambda_s\left(\mathcal{L}_{\mathrm{SIGReg\text{-}norm}} + \mathcal{L}_{\mathrm{SADL}}\right)",
                }
                body.extend([
                    r"\begin{equation}",
                    eq_latex.get(eq_num, rf"\text{{{_tex_esc(eq)}}}"),
                    rf"\label{{eq:{eq_num}}}",
                    r"\end{equation}",
                    "",
                ])
            else:
                table_idx += 1
                cap = pending_caption or f"Table {table_idx}"
                pending_caption = None
                headers = [c.text.strip() for c in tbl.rows[0].cells]
                rows = [[c.text.strip() for c in row.cells] for row in tbl.rows[1:]]
                n_cols = len(headers)
                if "Table A16:" in cap:
                    body.append(_tex_table(cap, "tab:a16", headers, ta16_rows, "l" + "r" * (n_cols - 1)))
                elif "Table 9:" in cap:
                    body.append(_tex_table(cap, "tab:9", headers, t9_rows, "l" + "r" * (n_cols - 2) + "l"))
                else:
                    w = round(0.92 / max(n_cols, 1), 3)
                    col_spec = "".join([f"p{{{w}\\textwidth}}" for _ in range(n_cols)])
                    lbl = f"tab:t{table_idx}"
                    body.append(_tex_table(cap, lbl, headers, rows, col_spec))

    body.append(r"\end{document}" + "\n")
    out_tex.write_text("\n".join(body), encoding="utf-8")


def main():
    data = {
        "h11": _load(RESULTS, "exp11h_channel_b_backstop_results.json"),
        "c12": _load(RESULTS, "exp12c_drift_and_adaptive_horizon_results.json"),
        "d12": _load(RESULTS, "exp12d_stateful_curiosity_drift_results.json"),
        "e12": _load(RESULTS, "exp12e_unfiltered_catalog_curiosity_results.json"),
        "x13": _load(RESULTS, "exp13_wild_swebench_palace_results.json"),
        "x14": _load(RESULTS, "exp14_baseline_ablation_results.json"),
        "x10": _load(RESULTS, "exp10_visual_vpi_results.json"),
        "a11": _load(RESULTS, "exp11a_final_results.json"),
        "d11": _load(RESULTS, "exp11d_wild_git_results.json"),
        "e11": _load(RESULTS, "exp11e_wild_git_results.json"),
        "f11": _load(RESULTS, "exp11f_wild_git_results.json"),
        "g11": _load(RESULTS, "exp11g_stronger_l1_results.json"),
        "b12": _load(RESULTS, "exp12b_think_sleep_results.json"),
        "s2a15": _load(RESULTS, "exp15_step2a_baselines.json"),
        "fp15": _load(RESULTS, "exp15_step2b_frozen_probe_taskb_results.json"),
        "pv15": _load(ARCHIVE_EXP15, "exp15_step2b_pivot_taskb_results.json"),
        "v1_15": _load(ARCHIVE_EXP15, "exp15_step2b_results.json"),
    }

    doc = build_manuscript_docx(data)
    doc.save(str(OUT_DOCX))
    print(f"Saved {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes) | Abstract words: {len(ABSTRACT_TEXT.split())}")

    html_str = _docx_to_arxiv_html(doc)
    render_pdf_via_browser(html_str, OUT_PDF)
    print(f"Saved {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")

    build_executive_brief_pdf(data, OUT_BRIEF_PDF)
    print(f"Saved {OUT_BRIEF_PDF} ({OUT_BRIEF_PDF.stat().st_size:,} bytes)")

    build_arxiv_latex(doc, data, OUT_TEX)
    print(f"Saved {OUT_TEX} ({OUT_TEX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
