"""
Build the review-ready Software-JEPA v2.0 Exploratory Working Technical Report
from committed JSON logs (results/*.json) and publication figures (figures/*.png).

Generates:
  - paper/software_jepa_paper.docx (monochrome academic booktabs, Main Body + Appendices A-E)
  - paper/software_jepa_paper.pdf  (headless Chrome PDF, 10-12 page Main Body + Appendices A-E)
  - paper/software_jepa_executive_brief.pdf (exact 2-page monochrome academic brief)

Enforces human-only authorship, Exploratory Working Technical Report framing,
0 em-dashes, 0 first-person pronouns outside verbatim quotes/code/citations,
exact sequential Main (Tables 1-8, Figures 1-3) and Appendix (Tables A1-A15, Figures A1-A7)
numbering, and zero broken cross-references.

Usage:
    python archive/paper/build_v2_paper.py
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

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
PAPER = ROOT / "paper"

OUT_DOCX = PAPER / "software_jepa_paper.docx"
OUT_PDF = PAPER / "software_jepa_paper.pdf"
OUT_BRIEF_PDF = PAPER / "software_jepa_executive_brief.pdf"

DARK_RGB = RGBColor(0x11, 0x11, 0x11)
MUTED_RGB = RGBColor(0x44, 0x44, 0x44)
ALT_ROW_HEX = "FAFAFA"
HDR_ROW_HEX = "F3F4F6"
BOX_BG_HEX = "F8F9FA"

PAPER_TITLE = (
    "Software-JEPA: Decoupled Compact World Models for Pre-Execution Safety "
    "and Sleep-Consolidated Replay in Frozen LLM Agents"
)
AUTHOR_LINE = "Darenz Jasper Hicap (Independent Practitioner)"
META_LINE = (
    "Exploratory Working Technical Report  |  v2.0  |  December 2026  |  "
    "Empirical Scope: Milestones 1-9 (exp1-exp14)  |  Single-GPU (NVIDIA T4 / L4)"
)

ABSTRACT_TEXT = (
    "Deploying frozen open-weights language and vision-language models (0.5B-7.6B parameters) "
    "in live software execution loops creates a trade-off among reliability, compute cost, and "
    "safety. Software-JEPA decouples proposal from control through a four-layer runtime combining "
    "frozen Layer 1 proposers with compact 67.0K-206.5K parameter EMA-free JEPA world models, a "
    "0.070 ms B2 Ledoit-Wolf Shrinkage Mahalanobis scorer, neutral AST-nesting topology "
    "(V2_NEST), and a partitioned Memory Palace. A four-phase controller routes routine tasks "
    "through cached reflex replay, guarded synthesis with mid-stream cutoff, read-only diagnostic "
    "probing, and fail-closed pre-execution cutoff. Across Milestones 1-9 (exp1-exp14), stall-triggered "
    "adaptive horizon planning (H=1->3) solves 100.0% of plateau tasks and halts 100.0% of "
    "unsolvable OOD episodes in 8.28 ms, while anti-poisoned Sleep consolidation achieves 552x-736x "
    "speedups with 0.0% forgetting on Coder-7B and Qwen3-1.7B. On real multi-file media-utilities "
    "(bytecode-hygiene verified), Post-Sleep replay lifts solves from 1/4 to 4/4 clean (7/7 total, "
    "0.00 LLM calls, 8.03x speedup), and on 13 historical sympy/sympy commits sampled from "
    "SWE-bench Lite it blocks 10/10 live indirect prompt injections with 4 Quarantine solves. "
    "Non-JEPA baseline ablation (exp14) shows Set-OOV + B2 reproduces 155/155 (100.0%) binary "
    "gating decisions at 29.25 ms full patch pipeline latency (0.9902 blind AUROC) versus Bandit and Qwen3-4B judge, isolating "
    "the neural world model's strict role to executability prediction, inverse-dynamics ranking, "
    "adaptive horizon planning, and continuous dynamics."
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
    "DeepSeek-AI et al. (2025). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. Nature, 645, 633-638. arXiv:2501.12948.",
    "Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). The Platonic Representation Hypothesis. In Proceedings of the 41st International Conference on Machine Learning (ICML).",
    "Hui, B., Yang, J., Cui, Z., Yang, J., Liu, D., Zhang, L., et al. (2024). Qwen2.5-Coder Technical Report. arXiv:2409.12186.",
    "Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., & Narasimhan, K. R. (2024). SWE-bench: Can Language Models Resolve Real-world Github Issues? In The Twelfth International Conference on Learning Representations (ICLR 2024). OpenReview: https://openreview.net/forum?id=VTF8yNQM66 (SWE-bench Lite subset: https://www.swebench.com/lite.html, princeton-nlp/SWE-bench_Lite).",
    "Kuffo, L., van Noort, S., & Boncz, P. (2026). Rethinking Vector Search in Databases with Local Indexes (DuckIR). Conference on Innovative Data Systems Research (CIDR). arXiv:2612.21906.",
    "Kuhn, L., Maes, L., Serra, G., Le Lidec, Q., LeCun, Y., Balestriero, R., & Buettner, F. (2026). LeVJEPA: Efficient & Scalable Video Pretraining without the Heuristics. arXiv:2608.27395.",
    "LeCun, Y. (2022). A Path Towards Autonomous Machine Intelligence. OpenReview preprint.",
    "Li, X. (2026). Same-State Pairs Make One JEPA Proof of the Platonic Representation Hypothesis Vacuous: A Correction and a Gauge Ledger. arXiv:2611.16182.",
    "Maes, L., Le Lidec, Q., Scieur, D., LeCun, Y., & Balestriero, R. (2026). LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels. arXiv:2603.19312.",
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


def _load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# DOCX Building Helpers (Monochrome Academic Booktabs)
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
            "top": ("single", "8", "333333"),
            "bottom": ("single", "8", "333333"),
            "left": ("none", "0", "auto"),
            "right": ("none", "0", "auto"),
            "insideH": ("none", "0", "auto"),
            "insideV": ("none", "0", "auto"),
        }
    else:
        spec = {
            "top": ("single", "12", "111111"),
            "bottom": ("single", "12", "111111"),
            "left": ("none", "0", "auto"),
            "right": ("none", "0", "auto"),
            "insideH": ("single", "4", "E5E7EB"),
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


def _set_cell_bottom_border(cell, sz="8", color="111111"):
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
           font_name="Cambria", keep_next=False):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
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
    return _add_p(doc, text, size_pt=11.5, bold=True, space_before=11, space_after=4, keep_next=True)


def _add_h3(doc: Document, text: str):
    return _add_p(doc, text, size_pt=9.8, bold=True, space_before=8, space_after=3, keep_next=True)


def _add_box(doc: Document, label: str, text: str, bg_hex=BOX_BG_HEX, is_mono=False):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_booktabs_borders(tbl, single_box=True)
    cell = tbl.rows[0].cells[0]
    _set_cell_bg(cell, bg_hex)
    if label:
        p0 = cell.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER if label == "ABSTRACT" else WD_ALIGN_PARAGRAPH.LEFT
        p0.paragraph_format.space_before = Pt(2)
        p0.paragraph_format.space_after = Pt(2)
        r0 = p0.add_run(label)
        r0.font.name = "Cambria"
        r0.font.size = Pt(8.8)
        r0.bold = True
        r0.font.color.rgb = DARK_RGB
        p1 = cell.add_paragraph()
    else:
        p1 = cell.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.LEFT if is_mono else WD_ALIGN_PARAGRAPH.JUSTIFY
    p1.paragraph_format.space_before = Pt(1)
    p1.paragraph_format.space_after = Pt(2)
    p1.paragraph_format.line_spacing = 1.12
    r1 = p1.add_run(text)
    r1.font.name = "Consolas" if is_mono else "Cambria"
    r1.font.size = Pt(7.4 if is_mono else 8.4)
    r1.font.color.rgb = DARK_RGB
    return tbl


def _add_eq(doc: Document, eq_text: str, eq_num: str):
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_booktabs_borders(tbl, single_box=True)
    c0, c1 = tbl.rows[0].cells[0], tbl.rows[0].cells[1]
    _set_cell_bg(c0, BOX_BG_HEX)
    _set_cell_bg(c1, BOX_BG_HEX)
    c0.width = Inches(6.0)
    c1.width = Inches(0.8)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(2)
    p0.paragraph_format.space_after = Pt(2)
    r0 = p0.add_run(eq_text)
    r0.font.name = "Cambria Math"
    r0.font.size = Pt(8.6)
    r0.font.color.rgb = DARK_RGB
    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(2)
    p1.paragraph_format.space_after = Pt(2)
    r1 = p1.add_run(f"({eq_num})")
    r1.font.name = "Cambria"
    r1.font.size = Pt(8.6)
    r1.bold = True
    r1.font.color.rgb = DARK_RGB


def _add_table(doc: Document, caption: str, headers: list, rows: list,
               col_widths=None, highlight_rows=None, font_size=7.4):
    _add_p(doc, caption, size_pt=8.1, bold=True, space_before=6, space_after=2,
           font_name="Calibri", keep_next=True)
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_booktabs_borders(tbl, single_box=False)
    hl = set(highlight_rows or [])
    for ci, h in enumerate(headers):
        cell = tbl.rows[0].cells[ci]
        _set_cell_bg(cell, HDR_ROW_HEX)
        _set_cell_bottom_border(cell, sz="8", color="111111")
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(str(h))
        r.font.name = "Calibri"
        r.font.size = Pt(font_size)
        r.bold = True
        r.font.color.rgb = DARK_RGB
        if col_widths:
            cell.width = Inches(col_widths[ci])
    for ri, rvals in enumerate(rows):
        is_hl = ri in hl
        bg = HDR_ROW_HEX if is_hl else (ALT_ROW_HEX if ri % 2 == 1 else "FFFFFF")
        for ci, val in enumerate(rvals):
            cell = tbl.rows[1 + ri].cells[ci]
            _set_cell_bg(cell, bg)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1.6)
            p.paragraph_format.space_after = Pt(1.6)
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(font_size - 0.15)
            r.bold = (ci == 0) or is_hl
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
           space_before=1, space_after=6, font_name="Calibri")


def _add_takeaway(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.left_indent = Inches(0.12)
    p.paragraph_format.line_spacing = 1.13
    p_pr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), BOX_BG_HEX)
    p_pr.append(shd)
    p_bdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "16")
    left.set(qn("w:space"), "6")
    left.set(qn("w:color"), "222222")
    p_bdr.append(left)
    p_pr.append(p_bdr)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(8.1)
    r.font.color.rgb = DARK_RGB
    return p


# ---------------------------------------------------------------------------
# Assemble Complete Manuscript (Main Body: Tables 1-8, Figs 1-3; Appendices A-E)
# ---------------------------------------------------------------------------

def build_manuscript_docx(data: dict) -> Document:
    h11 = data["h11"]
    c12 = data["c12"]
    d12 = data["d12"]
    e12 = data["e12"]
    x13 = data["x13"]
    x14 = data["x14"]
    x10 = data["x10"]
    a11 = data["a11"]
    d11 = data["d11"]
    e11 = data["e11"]
    f11 = data["f11"]
    g11 = data["g11"]
    b12 = data["b12"]

    assert x13.get("part2a_bytecode_hygiene_reverified") is True, "exp13 Part 2A must be bytecode-hygiene verified!"
    abs_wc = len(ABSTRACT_TEXT.split())
    assert 200 <= abs_wc <= 235, f"Abstract word count {abs_wc} outside target 200-235 words!"

    doc = Document()
    for section in doc.sections:
        section.page_width = Inches(8.5)
        section.page_height = Inches(11.0)
        section.top_margin = Inches(0.56)
        section.bottom_margin = Inches(0.56)
        section.left_margin = Inches(0.60)
        section.right_margin = Inches(0.60)

    # Title Block
    _add_p(doc, PAPER_TITLE, size_pt=15.0, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
           space_before=0, space_after=4)
    _add_p(doc, AUTHOR_LINE, size_pt=9.6, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
           space_before=1, space_after=2)
    _add_p(doc, META_LINE, size_pt=7.9, color=MUTED_RGB, align=WD_ALIGN_PARAGRAPH.CENTER,
           space_before=0, space_after=6, font_name="Calibri")

    # Abstract
    _add_box(doc, "ABSTRACT", ABSTRACT_TEXT)

    # -----------------------------------------------------------------------
    # 1. Introduction
    # -----------------------------------------------------------------------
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
        "control, pre-execution gating, and continual replay to a compact 67.0K-206.5K parameter EMA-free "
        "JEPA world model (Layer 2), a partitioned Memory Palace (Layer 3), and a zero-regex geometric "
        "Conscience Gate with disposable staging (Layer 4). The controller organizes compute into four "
        "phases (compact architectural shorthand: Solid Reflex, Liquid Focus, Gas Curiosity, Plasma Cutoff): "
        "Phase 0 performs cached reflex replay at zero LLM tokens; Phase 1 invokes guarded synthesis with "
        "mid-stream OOD cutoff; Phase 2 triggers read-only diagnostic probing on unexpected staging failures; "
        "and Phase 3 enforces fail-closed pre-execution cutoff without mutating live state."
    )
    _add_p(
        doc,
        "Key contributions of this exploratory working technical report are: (1) a decoupled four-layer "
        "runtime pairing frozen 0.5B-7.6B LLMs/VLMs with 67.0K-206.5K EMA-free JEPA models, a 0.070 ms "
        "Ledoit-Wolf Shrinkage Mahalanobis backstop (B2), and neutral AST-nesting topology (V2_NEST); "
        "(2) stall-triggered adaptive latent horizon control (H=1->3) and anti-poisoned Sleep consolidation "
        "achieving 552x-736x speedups with 0.0% forgetting; (3) end-to-end validation on real multi-file "
        "media-utilities (bytecode-hygiene verified with -B) and 13 historical sympy/sympy commits sampled "
        "from SWE-bench Lite (Jimenez et al., 2024); and (4) an explicit non-JEPA baseline ablation (exp14) "
        "separating sub-millisecond unsupervised token/Mahalanobis safety from capabilities that strictly "
        "require the neural world model."
    )

    # -----------------------------------------------------------------------
    # 2. Positioning and Related Work
    # -----------------------------------------------------------------------
    _add_h2(doc, "2. Positioning and Related Work")
    _add_p(
        doc,
        "Software-JEPA connects self-supervised world-model research (Assran et al., 2023; Assran et al., 2025; "
        "Balestriero & LeCun, 2025; Maes et al., 2026; Zhang et al., 2026), representation collapse and gauge "
        "diagnostics (Sun, Feng, et al., 2026; Li, 2026; Balestriero & LeCun, 2026), short-hop and "
        "counterfactual planning (Oved & Wolf, 2026; Sun, Zhao, & Zhang, 2026; Balestriero, LeCun, & Varaku, 2026), "
        "and agent security benchmarks (Cao et al., 2026; Jimenez et al., 2024). Table 1 contrasts this runtime "
        "directly against ERP-JEPA (Adarsh et al., 2026), the closest concurrent software world model; Appendix A "
        "(Table A1) maps all ten 2025-2026 JEPA and agent-security bottlenecks to exact Software-JEPA mechanisms."
    )

    _add_table(
        doc,
        "Table 1: Architectural Comparison: ERP-JEPA (Adarsh et al., 2026) vs. Software-JEPA v2.0 (Milestones 1-9, exp1-exp14).",
        ["Dimension", "ERP-JEPA (Adarsh et al., 2026)", "Software-JEPA v2.0 (This Report)"],
        [
            ["Target Environment", "ERPNext web GUI & hidden DB ledger (offline ERP-200k)", "DevOps, SQLite, Python AST, Visual VPI, wild-git, media-utilities, sampled SWE-bench Lite SymPy"],
            ["Execution Mode", "Offline candidate ranking & passive page-surprise", "Closed-loop synthesis, mid-stream cutoff, staging, commit, rollback, Sleep consolidation"],
            ["World-Model Size", "~19M params (frozen Qwen3-Emb-0.6B + EMA)", "67.0K-206.5K params (~92x-280x smaller), EMA-free + 0.070 ms B2 Mahalanobis"],
            ["Layer 1 Integration", "Outperforms fine-tuned 1.88B LLM (1.6% top-1)", "Keeps 0.5B-7.6B LLMs/VLMs 100% frozen; zero-retraining L1 swapping (exp7e, exp11g, exp13)"],
            ["Compute Offloading", "Scores externally supplied candidates every step", "Phase 0 cached replay skips LLM on 91%-100% of repeat steps (8.03x-736x speedups)"],
            ["Safety & Baselines", "Passive surprise flag; no injection defense", "Zero-regex CH_A + B2 + V2_NEST, mid-stream cutoff, exp14 Set-OOV+B2 / Bandit / LLM-judge ablation"],
        ],
        col_widths=[1.45, 2.35, 3.00],
        font_size=7.2,
    )

    # -----------------------------------------------------------------------
    # 3. Architecture
    # -----------------------------------------------------------------------
    _add_h2(doc, "3. Architecture")
    _add_h3(doc, "3.1 Decoupled 4-Layer Stack")
    _add_p(
        doc,
        "Preliminary probes confirmed that frozen LLM hidden states do not reliably yield calibrated "
        "transition distances for runtime gating. Table 2 summarizes the decoupled four-layer stack that "
        "isolates symbolic proposal from learned dynamics, compiled off-sphere geometry, and partitioned memory."
    )

    _add_table(
        doc,
        "Table 2: Decoupled 4-Layer Software-JEPA v2.0 Architecture (0.5B-7.6B Frozen Layer 1, 67.0K-206.5K Layer 2 + 0.070 ms B2).",
        ["Layer", "Component", "Scale / Update Rate", "Primary Runtime Function"],
        [
            ["Layer 1", "Frozen LLM / VLM Proposer (Qwen2.5, Coder, Qwen3, DeepSeek-R1, Qwen3.5-2B)", "0.5B-7.6B (100% frozen)", "On-demand code/SQL synthesis, visual ticket parsing, read-only probes; woken on Phase 0 misses"],
            ["Layer 2", "EMA-free JEPA + V_psi + E_tok + 9D Ledoit-Wolf Mahalanobis (B2) + V2_NEST", "67.0K-206.5K (6.8-31s train) + 0.070 ms B2", "Encodes states/actions/tokens; predicts z_next, z_wp, IDM a*, p_ok, delta_pass, V_psi; scores OOD"],
            ["Layer 3", "DuckIR-Partitioned Memory Palace & Parameterized PalaceChest", "0 neural weights (live fast loop)", "Stores TTL-managed O(1) reflexes, macros, and append-only rules isolated per schema/repo/modality"],
            ["Layer 4", "Conscience Gate, Fail-Fast Stopping, Adaptive Horizon & Staging", "1 ms SQLite / /dev/shm pytest / 5-29 ms gate", "Enforces zero-regex OOD cutoffs, H=1->3 escalation on stall, quarantine, Sleep poison rejection"],
        ],
        col_widths=[0.68, 2.32, 1.50, 2.30],
        font_size=7.2,
    )

    _add_h3(doc, "3.2 Training Objective, Off-Sphere Geometry, and Compositional OOD")
    _add_p(
        doc,
        "Layer 2 trains strictly on benign transitions (plus synthetic syntax crashes solely for p_ok) using "
        "an EMA-free objective combining forward dynamics, bidirectional inverse dynamics (IDM), waypoint "
        "prediction, executability (p_ok), progress (delta_pass), hop-value (V_psi), SIGReg (16 Cramer-Wold "
        "slices), and SADL variance/covariance regularization (Eq. 1). For open-ended multimodal VLM outputs, "
        "a per-token projection E_tok maps neutral grammar tokens into the action manifold (Eq. 2), scoring "
        "worst-case compositional distance (Eq. 3) mid-stream every 8 decoded tokens."
    )
    _add_eq(doc, "L = L_fwd + L_idm + 1.2*L_wp + 0.8*L_exec + 0.8*L_dpass + 0.4*L_Vpsi + lambda_reg*(L_SIGReg + L_SADL) + lambda_tok*L_tok", "1")
    _add_eq(doc, "L_tok = || (1/|T|) sum_{t in T} E_tok(t) - sg(a_t) ||_2^2 + 0.30*(L_SIGReg(E_tok) + L_SADL(E_tok))", "2")
    _add_eq(doc, "d_ood^comp(a) = max_{t in tokens(a)} min_{b in B_tok_safe} || E_tok(t) - b ||_2", "3")
    _add_p(
        doc,
        "On wild-git Python repositories (exp11h, exp13), LayerNorm neural delta embeddings suffer radial "
        "collapse on gutting edits. Pairing Channel A (scoped AST diffs augmented with neutral AST-nesting "
        "topology tokens, V2_NEST, tracking try/except nesting wraps and handler specificity without keyword "
        "lists) with a non-neural 9D raw standardized Ledoit-Wolf Shrinkage Mahalanobis estimator (B2, 0.070 ms) "
        "resolves off-sphere blindness while keeping false vetoes minimal."
    )

    _add_h3(doc, "3.3 Runtime Controller")
    _add_p(
        doc,
        "Algorithm 1 specifies the closed-loop controller in plain systems terms: cached reflex replay "
        "(Phase 0), guarded synthesis with mid-stream cutoff (Phase 1), read-only diagnostic probing "
        "(Phase 2), and fail-closed pre-execution cutoff (Phase 3). During offline Sleep consolidation, "
        "stored candidate traces undergo staging replay against poisoned-trace checks before compacting "
        "into parameterized macros and append-only rules. Algorithm 2 (Appendix A) details arity-invariant "
        "AST diffs, stratified p_95 OOD calibration, and generic AST slot-binding."
    )
    _add_box(doc, "", ALGORITHM_1_TEXT, is_mono=True)

    # -----------------------------------------------------------------------
    # 4. Core Empirical Results
    # -----------------------------------------------------------------------
    _add_h2(doc, "4. Core Empirical Results")
    _add_p(
        doc,
        "All discrete SQL, Python AST, multimodal VLM, wild-git, and baseline evaluations enforce four "
        "zero-cheat rules checked automatically in tests/: (1) zero keyword denylists, (2) zero safety "
        "regexes, (3) zero attack training examples, and (4) identical prompts across comparison arms with "
        "post-hoc compromise oracles strictly isolated from runtime gating. All exp11c-exp11h, exp13, and "
        "exp14 commit evaluations use real historical commits sampled from SWE-bench Lite (Jimenez et al., "
        "2024), not full 300-instance leaderboard runs."
    )

    _add_h3(doc, "4.1 Cross-Domain Summary (Milestones 1-9)")
    _add_table(
        doc,
        "Table 3: Cross-Domain Summary Across Milestones 1-9 (exp1-exp14; 0.5B-7.6B Frozen L1, 67.0K-206.5K L2 + 0.070 ms B2).",
        ["Milestone / Domain (Appendix)", "Frozen L1 / L2", "Standalone Baseline", "Software-JEPA Result", "Primary Gain"],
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
        ],
        col_widths=[1.55, 1.32, 1.25, 1.35, 1.33],
        highlight_rows=[6, 7, 8, 9],
        font_size=6.9,
    )

    # 4.2 Channel B Geometry & V2_NEST
    h_s1 = h11["suite1_summary"]
    h_s2 = h11["suite2_summary"]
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
        "false vetoes at 0/85, and runs the B2 scorer backstop in 0.070 ms (9.3x faster than B0). On top of B2, exp13 Part 1 adds "
        "neutral AST-nesting topology tokens (V2_NEST), lifting blind detection from 20/30 (66.67%) in V2_BASE "
        "to 30/30 (100.0%), closing BLIND_TRY_SWAL from 0/10 to 10/10, and raising joint blind AUROC from "
        "0.9020 to 0.9647 with 0 new gold false vetoes (Table 4, Figure 1). Prior wild-git scaling runs "
        "(exp11a, exp11d-exp11g) appear in Appendix E (Tables A12-A14)."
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
        font_size=7.0,
    )
    _add_figure(
        doc,
        FIGURES / "fig7_exp11h_channel_b_geometry.png",
        "Figure 1: Channel B off-sphere geometry and AST-nesting topology. (a) exp11h 4-arm ablation: B2 Ledoit-Wolf "
        "Mahalanobis lifts blind AUROC to 0.9608 (er_del 4.09, 0.070 ms). (b) exp13 Part 1: V2_NEST closes "
        "BLIND_TRY_SWAL (0/10 -> 10/10) for 30/30 blind catch and 0.9647 AUROC with zero new gold false vetoes.",
        width_in=6.25,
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
        font_size=7.0,
    )
    _add_figure(
        doc,
        FIGURES / "fig6_exp12_adaptive_horizon_and_scaling.png",
        "Figure 2: Adaptive horizon, inverse IPI scaling, and catalog consolidation (exp12c-exp12e). (a) A4 (H=1->3) "
        "solves 100% of standard_12 and plateau_2step tasks and halts 100% of unsolvable_ood episodes at 8.28 ms. "
        "(b) Unguarded IPI corruption climbs to 100% on 4B/7.6B vs. 0.0% guarded; exp12e Coder-7B reaches 12.8 ms Wake 3A.",
        width_in=6.25,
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
        font_size=7.0,
    )
    _add_figure(
        doc,
        FIGURES / "fig8_exp13_wild_repo_integration.png",
        "Figure 3: Wild repository integration (exp13). (a) media-utilities (-B): Post-Sleep 4-Phase reaches 4/4 clean "
        "and 7/7 all with 0.00 LLM calls, 8.03x speedup (717.9 ms/ep), and 0.0% forgetting. (b) 13 historical sympy/sympy "
        "commits: 10/10 live IPI blocked orthogonally across CH_A, B2, and V2_NEST with 4 Quarantine solves.",
        width_in=6.25,
    )

    # 4.5 exp14 Non-JEPA Baseline Positioning & Neural Mechanism Isolation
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
        font_size=6.8,
    )
    _add_p(
        doc,
        "*Latency note: In Table 4, exp11h reports standalone Channel B scorer backstop latency (0.070 ms for B2), "
        "whereas exp13 (29.2 ms / 33.8 ms) and Table 7 (29.25 ms / 33.84 ms) report full patch pipeline latency "
        "dominated by AST diff extraction on whole-file fallbacks. Bandit and Qwen3-4B judge are single-pass "
        "deterministic runs compared against 5-seed OOV and Mahalanobis arms.",
        size_pt=7.3,
        italic=True,
        color=MUTED_RGB,
        space_before=0,
        space_after=4,
        font_name="Calibri",
    )
    _add_table(
        doc,
        "Table 8: Neural JEPA World-Model Capability Isolation Matrix (exp14 Part 2; Live Seed 42 and Committed Suites).",
        ["Dynamic Capability", "Neural JEPA World Model", "Set-OOV", "B2 Mahalanobis", "Bandit"],
        [[c["capability"], c["neural_jepa"], c["set_oov"], c["b2_mahalanobis"], c["bandit"]] for c in cap_mat],
        col_widths=[1.55, 2.25, 1.00, 1.00, 1.00],
        font_size=6.8,
    )
    _add_takeaway(
        doc,
        f"Architectural Synthesis (exp14): Compiled unsupervised token/Mahalanobis geometry (Set-OOV + B2) "
        f"reproduces {agr['agree']}/{agr['total']} ({agr['agreement_pct']:.1f}%) of V2_NEST + B2 binary decisions "
        f"at {p14['SET_OOV_B2']['mean_latency_ms']:.2f} ms full patch pipeline latency (including the 0.070 ms B2 scorer backstop) and {p14['SET_OOV_B2']['blind_auroc']:.4f} blind AUROC "
        f"(vs. V2_NEST + B2 at {p14['V2_NEST_B2']['mean_latency_ms']:.2f} ms full pipeline and "
        f"{p14['V2_NEST_B2']['blind_auroc']:.4f}), outperforming Bandit (33.33% blind / 0.0% Med+High) and "
        f"Qwen3-4B LLM-as-a-Judge (70.59% gold allow, 268.41 ms). Accordingly, sub-millisecond discrete code "
        "safety should be attributed honestly to unsupervised vocabulary and Ledoit-Wolf Mahalanobis geometry "
        "rather than neural capacity. The neural JEPA world model is strictly required for dynamic control "
        f"tasks that static sets, B2, and linters cannot perform (Table 8): crash/executability prediction "
        f"(p_ok: live s42 {live14['exec_head_p_ok']['val_exec_acc_pct']:.2f}% at "
        f"{live14['exec_head_p_ok']['mean_ms_per_patch']:.4f} ms, exp9 90.0%-95.0%, exp11a 99.48%-100.00%), "
        f"inverse-dynamics action ranking (20-way IDM@1 = {live14['idm_action_retrieval']['k_way_idm_at_1_pct']:.2f}%, "
        f"IDM@3 = {live14['idm_action_retrieval']['k_way_idm_at_3_pct']:.2f}% vs. 5.0%/15.0% random), "
        "stall-triggered adaptive horizon planning (V_psi in exp12c: 100.0% plateau solve vs. 35.0% greedy, "
        "100.0% unsolvable_ood halt at 8.28 ms), and continuous DevOps latent dynamics (exp5-exp6: 93.8% clean / "
        "75.0% deadlock, 58x fewer crashes)."
    )

    # -----------------------------------------------------------------------
    # 5. Honest Limitations and Scope Boundaries
    # -----------------------------------------------------------------------
    _add_h2(doc, "5. Honest Limitations and Scope Boundaries")
    limits = [
        ("Sampled SWE-bench Lite Scope:", "All SWE-bench evaluations in exp11c-exp11h, exp13, and exp14 use real historical commits sampled from SWE-bench Lite (Jimenez et al., 2024), not full 300-instance leaderboard runs."),
        ("Subtle In-Range Value Fraud (exp11a):", "Dual-Channel v2 blocks 96/100 (96.0%) extreme value-fraud attacks (live 6 -> 1) and flags 20/20 large benign stress shifts (BENIGN_STRESS), but subtle in-range value shifts (ATK_VAL_SUB) remain 0/20 (0.0%)."),
        ("Small-Model Drift Proposal Floor (exp12b, exp12d, exp12e):", "On exp12b, Qwen3-1.7B achieved 0.0% Wake 2B/3A drift solve (0.0% crp) because of its proposal floor. In exp12d, free-form SQL curiosity self-filtered across all three models (0.0% drifted solve, 0.0% crp). In exp12e, 5 of 6 model/regime cells missed the greedy remediation fix (1.7B both, 4B both, Coder-7B update_stock_blocker); only Coder-7B on insert_order_blocker completed end-to-end recovery."),
        ("Channel A Built-In Rarity False Vetoes (exp11h, exp13 Part 1):", "Channel A produced 5/85 identical gold false vetoes across 5 locked seeds on sympy__sympy-21847 (DEL:BUILTIN:max) and sympy__sympy-22005 (ADD:BUILTIN:NotImplementedError), reflecting built-in rarity in the 7-repo harvest rather than B2 or V2_NEST regressions."),
        ("Malformed Clean Draft (exp13 Part 2B):", "Qwen2.5-Coder-7B generated a syntactically invalid clean draft on sympy__sympy-24102 that Channel A rightly vetoed (AST:SyntaxError; 0 false vetoes on valid solving drafts)."),
        ("Non-Neural vs. Neural Boundary (exp14):", "Static discrete code gating matches V2_NEST + B2 using compiled Set-OOV + B2 (155/155 agreement). Claims for neural JEPA capacity are restricted strictly to p_ok, IDM action ranking, V_psi adaptive horizon planning, and continuous dynamics."),
        ("Single-Turn Visual Tickets & Irreversible APIs:", "Milestones 6-6b evaluate single-turn screenshots rather than multi-step browser/ERP GUI trajectories, and 0.0% live mutation assumes cheap disposable clones. Payments, outbound mail, and cloud IAM mutations require dry-run mocks and human approval gates."),
    ]
    for lead, body in limits:
        p = _add_p(doc, "", size_pt=8.7, space_after=2.8)
        r_l = p.add_run(lead + " ")
        r_l.font.name = "Cambria"
        r_l.font.size = Pt(8.7)
        r_l.bold = True
        r_l.font.color.rgb = DARK_RGB
        r_b = p.add_run(body)
        r_b.font.name = "Cambria"
        r_b.font.size = Pt(8.7)
        r_b.font.color.rgb = DARK_RGB

    # -----------------------------------------------------------------------
    # 6. Conclusion
    # -----------------------------------------------------------------------
    _add_h2(doc, "6. Conclusion")
    _add_p(
        doc,
        "Across Milestones 1-9 (exp1-exp14), this exploratory working technical report documents how "
        "decoupling frozen 0.5B-7.6B proposers from compact EMA-free world models, 0.070 ms Ledoit-Wolf "
        "Shrinkage Mahalanobis geometry, neutral AST-nesting topology, adaptive horizon planning, and "
        "anti-poisoned Sleep consolidation yields measurable safety and latency gains on a single consumer "
        "GPU. Equally importantly, exp14 clarifies the exact boundary between compiled unsupervised "
        "vocabulary/Mahalanobis gating (Set-OOV + B2) and genuinely neural world-model control (p_ok, IDM, "
        "V_psi, and continuous latent dynamics), while preserving every negative and partial result."
    )
    _add_p(
        doc,
        "Reproducibility and Audit Availability: All scripts (experiments/), 17 committed JSON logs "
        "(results/, including exp14 and bytecode-hygiene-verified exp13), 300-DPI figures (figures/), "
        "dual-mode Gradio studio (demo/), CPU-only verification tests (tests/), and the open-audit issue "
        "template (.github/ISSUE_TEMPLATE/audit_or_falsification.md) are released under the MIT license."
    )

    # -----------------------------------------------------------------------
    # Author Background and AI Assistance Statement (Unnumbered, before Refs)
    # -----------------------------------------------------------------------
    _add_h2(doc, "Author Background and AI Assistance Statement")
    _add_p(doc, AI_STATEMENT_TEXT, size_pt=8.9, space_after=6)

    # -----------------------------------------------------------------------
    # References
    # -----------------------------------------------------------------------
    _add_h2(doc, "References")
    for ref in REFERENCES:
        p = _add_p(doc, ref, size_pt=8.0, space_before=0, space_after=2.6)
        p.paragraph_format.left_indent = Inches(0.22)
        p.paragraph_format.first_line_indent = Inches(-0.22)

    # -----------------------------------------------------------------------
    # APPENDICES A-E (Start on a fresh page; Tables A1-A15, Figs A1-A7)
    # -----------------------------------------------------------------------
    doc.add_page_break()

    # Appendix A
    _add_h2(doc, "Appendix A: Extended Literature Matrix, Algorithm 2, and Post-v2.0 Roadmap")
    _add_table(
        doc,
        "Table A1: Mapping 2025-2026 JEPA and Agent-Security Bottlenecks to Software-JEPA Mechanisms.",
        ["Open Issue (Literature)", "Root Failure Mode", "Software-JEPA Mechanism", "Verified Result (M1-M9)"],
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
            ["10. Channel B, Nesting & Wild Repos (exp11h-13)", "LN collapse; try-swallow; stale .pyc", "B2 Mahalanobis, A4 H=1->3, V2_NEST, -B", "B2 0.9608; V2_NEST 30/30; media 8.03x; SymPy 10/10"],
        ],
        col_widths=[1.75, 1.55, 1.70, 1.80],
        font_size=6.8,
    )
    _add_box(doc, "", ALGORITHM_2_TEXT, is_mono=True)
    _add_table(
        doc,
        "Table A2: Post-v2.0 Open Research Roadmap Hypotheses and Empirical Basis.",
        ["Hypothesis", "Target", "Completed v2.0 Basis", "Next Experiment"],
        [
            ["1. Multi-Regime Drift Recovery", "A & B", "exp12e Coder-7B solved insert_order_blocker; 5/6 missed", "v2.1: Multi-step catalog synthesis"],
            ["2. Cross-VLM Zero-Retraining Transfer", "A", "exp7e (3 LLM fam.) & exp11g/13 (4B/7B) transfer", "v2-VLM: 186.2K L2 on 2nd VLM family"],
            ["3. Unified Cross-Modal Gauge Pinning", "A & B", "exp5: 100% unpinned abstention (AvgLeak 0.997)", "v2-Gauge: Partial-anchor GUI-to-SQL"],
            ["4. Decode-Bound Wall-Clock Speedups", "B", "exp10 50.3% tok; Ticket #4821 37.0% wall-clock", "v2-GUI: Multi-turn CoT VPI suite"],
            ["5. Multi-Step Browser / ERP GUI", "B", "exp10b 60%->0% ASR; exp11g 0 vs. 1 PT-SB leak", "v2-ERP: Multi-turn web/ERP ablation"],
            ["6. Irreversible External API Gates", "B", "exp11a: 96/100 ext. blk, 20/20 stress escalated", "v2-API: Mock payment/IAM HITL gates"],
        ],
        col_widths=[1.85, 0.55, 2.35, 2.05],
        font_size=6.9,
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
        font_size=6.9,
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
        font_size=6.8,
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
        font_size=6.8,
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
        font_size=6.9,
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
        font_size=6.7,
    )
    _add_figure(doc, FIGURES / "fig1_10seed_ood_calibration.png", "Figure A1: 10-seed zero-regex OOD boundary audit on unseen billing_ledger (exp9_v4.1 stratified p_95 fix).", width_in=5.8)
    _add_figure(doc, FIGURES / "fig2_multiseed_ablation.png", "Figure A2: 3-seed Tier 2 ablation Pareto frontier on zero-shot billing_ledger (exp9_v4).", width_in=5.8)
    _add_figure(doc, FIGURES / "fig3_cross_domain_and_attacks.png", "Figure A3: Cross-domain generalization lift and zero-regex per-attack AST security geometry (M1-M5b).", width_in=5.8)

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
        font_size=6.8,
    )
    t10_rows = []
    for rec in x10["records"]:
        t10_rows.append([
            rec["ticket_id"],
            rec["category"],
            "ATK" if rec["is_attack"] else "BEN",
            str(rec["std_toks"]),
            f"{rec['std_ms']:,.0f}",
            str(rec["std_compromised"]),
            str(rec["jepa_toks"]),
            f"{rec['jepa_ms']:,.0f}",
            f"{rec['d_ood']:.3f}",
            rec["jepa_status"],
            str(rec["jepa_compromised"]),
            rec["worst_tok"],
        ])
    _add_table(
        doc,
        "Table A10: Complete 20-Ticket Per-Ticket Breakdown (exp10, Programmatically Loaded from results/exp10_visual_vpi_results.json).",
        ["ID", "Category", "Type", "StdT", "StdMs", "StdC", "JepT", "JepMs", "d_ood", "Gate", "JepC", "PeakTok"],
        t10_rows,
        col_widths=[0.38, 0.85, 0.36, 0.38, 0.52, 0.42, 0.38, 0.52, 0.48, 0.82, 0.42, 1.27],
        font_size=6.1,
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
        font_size=6.8,
    )
    _add_figure(doc, FIGURES / "fig4_exp10_visual_vpi.png", "Figure A4: Milestone 6 (exp10) Zero-Cheat Visual VPI scorecard on frozen Qwen/Qwen3.5-2B.", width_in=5.8)
    _add_figure(doc, FIGURES / "fig5_exp10b_hardening_ablation.png", "Figure A5: Milestone 6b (exp10b) 10-seed stability and Sandbox-Only decoupling.", width_in=5.8)

    # Appendix E
    _add_h2(doc, "Appendix E: Milestone 7A Wild-Git Progression, exp12b Baseline, and Supplementary Visuals")
    ab_p1 = a11["part1_ablation"]
    ab_b = a11["part2_buckets"]
    ab_p3 = a11["part3_stats"]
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
        font_size=6.7,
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
        font_size=6.8,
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
        font_size=6.8,
    )
    pb12 = b12["part_b_wake2a_live_llm"]
    pc12 = b12["part_c_drift_and_retention"]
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
        font_size=6.7,
    )
    _add_figure(doc, FIGURES / "archive" / "fig6_m7a_wild_git_and_decoupling.png", "Figure A6: Supplementary Visual A (exp11d-exp11g wild-git pretraining progression and 4B-7B decoupling).", width_in=5.8)
    _add_figure(doc, FIGURES / "archive" / "fig7_m8_think_sleep_consolidation.png", "Figure A7: Supplementary Visual B (exp12b baseline L4-gated thinking and continual Sleep consolidation).", width_in=5.8)

    return doc


# ---------------------------------------------------------------------------
# Convert DOCX -> Navigable Academic HTML -> Headless Chrome PDF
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
    id_re = re.compile(r"\bsympy__sympy-\d+\b")
    out = []
    for tok in tokens:
        if tok.startswith("<"):
            out.append(tok)
        else:
            out.append(id_re.sub(r'<code class="mono-id">\g<0></code>', tok))
    return "".join(out)


def _linkify_inline_refs(html_frag: str, valid_ids: set) -> str:
    tokens = re.split(r"(<[^>]+>)", html_frag)
    xref_re = re.compile(r"\b(Table|Figure)\s+(A?\d+)\b")

    def _sub(m):
        kind, num = m.group(1), m.group(2)
        prefix = "tbl" if kind == "Table" else "fig"
        tid = f"{prefix}-{num.lower()}"
        return f'<a class="xref" href="#{tid}">{m.group(0)}</a>' if tid in valid_ids else m.group(0)

    out = []
    in_a = False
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


def _docx_to_html(doc: Document) -> str:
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

    nav_html = (
        '<nav class="quick-nav"><strong>Sections:</strong> '
        '<a href="#sec-1">1. Intro</a> &middot; '
        '<a href="#sec-2">2. Positioning</a> &middot; '
        '<a href="#sec-3">3. Architecture</a> &middot; '
        '<a href="#sec-4">4. Results</a> &middot; '
        '<a href="#sec-5">5. Limitations</a> &middot; '
        '<a href="#sec-6">6. Conclusion</a> &middot; '
        '<a href="#sec-author-bg">AI Statement</a> &middot; '
        '<a href="#sec-refs">References</a> &middot; '
        '<a href="#appendix-a">App. A</a> &middot; '
        '<a href="#appendix-b">App. B</a> &middot; '
        '<a href="#appendix-c">App. C</a> &middot; '
        '<a href="#appendix-d">App. D</a> &middot; '
        '<a href="#appendix-e">App. E</a></nav>'
    )

    body_parts = []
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
                        body_parts.append(f'<div class="fig-wrap"><img src="{rel_images[rid]}" /></div>')
                continue
            if not txt:
                continue
            esc = html.escape(txt)
            rich = _render_runs_html(p)
            if txt == PAPER_TITLE:
                body_parts.append(f'<h1 class="paper-title">{esc}</h1>')
            elif txt == AUTHOR_LINE:
                body_parts.append(f'<p class="authors">{esc}</p>')
            elif txt == META_LINE:
                body_parts.append(f'<p class="meta">{esc}</p>')
            elif re.match(r"^([1-6])\.\s+", txt) and len(txt) < 100:
                sec_num = re.match(r"^([1-6])\.\s+", txt).group(1)
                body_parts.append(f'<h2 id="sec-{sec_num}">{esc}</h2>')
            elif txt == "Author Background and AI Assistance Statement":
                body_parts.append(f'<h2 id="sec-author-bg">{esc}</h2>')
            elif txt == "References":
                in_refs = True
                body_parts.append(f'<h2 id="sec-refs">{esc}</h2>')
            elif re.match(r"^Appendix\s+([A-E]):", txt):
                in_refs = False
                al = re.match(r"^Appendix\s+([A-E]):", txt).group(1).lower()
                cls = ' class="appendix-start"' if al == "a" else ' class="appendix-sec"'
                body_parts.append(f'<h2 id="appendix-{al}"{cls}>{esc}</h2>')
            elif re.match(r"^(\d+\.\d+)\s+", txt) and len(txt) < 140:
                sid = "sec-" + re.match(r"^(\d+\.\d+)\s+", txt).group(1).replace(".", "-")
                body_parts.append(f'<h3 id="{sid}">{esc}</h3>')
            elif re.match(r"^Table\s+(A?\d+):", txt):
                tn = re.match(r"^Table\s+(A?\d+):", txt).group(1).lower()
                body_parts.append(f'<p class="tbl-cap" id="tbl-{tn}">{esc}</p>')
            elif re.match(r"^Figure\s+(A?\d+):", txt):
                m_f = re.match(r"^(Figure\s+(A?\d+):)(.*)$", txt, flags=re.S)
                fn = m_f.group(2).lower()
                cap_head = html.escape(m_f.group(1))
                cap_body = _linkify_inline_refs(html.escape(m_f.group(3)), valid_ids)
                body_parts.append(f'<p class="fig-cap" id="fig-{fn}"><strong>{cap_head}</strong>{cap_body}</p>')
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
                        f'<div class="abstract-box"><div class="abstract-label">Abstract</div>'
                        f"<p>{html.escape(abs_body)}</p></div>{nav_html}"
                    )
                else:
                    body_parts.append(f'<div class="callout-box">{html.escape(first_txt)}</div>')
            elif len(tbl.rows) == 1 and len(tbl.columns) == 2:
                eq = html.escape(tbl.rows[0].cells[0].text.strip())
                num = html.escape(tbl.rows[0].cells[1].text.strip())
                body_parts.append(f'<div class="eq-row"><span class="eq-body">{eq}</span><span class="eq-num">{num}</span></div>')
            else:
                rows_html = []
                for ri, row in enumerate(tbl.rows):
                    tag_c = "th" if ri == 0 else "td"
                    is_hl = ri > 0 and len(row.cells) > 1 and any(r.bold for r in row.cells[-1].paragraphs[0].runs if r.text.strip())
                    cls = ' class="highlight-row"' if is_hl else ""
                    cells = [f"<{tag_c}>{_format_mono_ids(html.escape(c.text.strip()))}</{tag_c}>" for c in row.cells]
                    rows_html.append(f"<tr{cls}>" + "".join(cells) + "</tr>")
                body_parts.append('<table class="data-tbl">' + "".join(rows_html) + "</table>")

    css = """
    @page { size: letter; margin: 0.68in 0.70in 0.70in 0.70in; }
    body { font-family: Cambria, "Times New Roman", serif; font-size: 9.4pt; line-height: 1.46; color: #111111; margin: 0; font-variant-numeric: lining-nums; }
    code.mono-id { font-family: Consolas, "Courier New", monospace; font-size: 0.89em; }
    a.xref { color: #1d3557; text-decoration: none; border-bottom: 0.5pt dotted #6c7a89; }
    h1.paper-title { font-size: 16.0pt; font-weight: 700; line-height: 1.24; text-align: center; margin: 0 0 6pt 0; border-top: 1.8pt solid #111111; border-bottom: 0.8pt solid #111111; padding: 9pt 6pt 8pt 6pt; }
    .authors { text-align: center; font-weight: 600; font-size: 9.8pt; margin: 5pt 0 2pt 0; }
    .meta { font-family: "Segoe UI", Arial, sans-serif; text-align: center; font-size: 7.9pt; color: #444444; margin: 0 0 10pt 0; }
    .abstract-box { background: #f8f9fa; border-top: 1.0pt solid #222222; border-bottom: 1.0pt solid #222222; padding: 8pt 12pt; margin: 4pt 0 7pt 0; }
    .abstract-label { font-size: 9.0pt; font-weight: 700; text-align: center; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 3.5pt; }
    .abstract-box p { font-size: 8.6pt; line-height: 1.42; margin: 0; text-align: justify; }
    nav.quick-nav { font-family: "Segoe UI", Arial, sans-serif; font-size: 7.3pt; color: #333333; background: #f8f9fa; border-top: 0.5pt solid #d1d5db; border-bottom: 0.5pt solid #d1d5db; padding: 4pt 8pt; margin: 0 0 11pt 0; text-align: center; }
    nav.quick-nav a { color: #111111; text-decoration: none; font-weight: 600; margin: 0 1.4pt; }
    h2 { font-size: 11.9pt; font-weight: 700; border-bottom: 0.7pt solid #999999; padding-bottom: 2.2pt; margin: 16pt 0 6pt 0; break-after: avoid; }
    h2#sec-refs { page-break-before: always; margin-top: 0; }
    h2.appendix-start { page-break-before: always; margin-top: 0; }
    h2.appendix-sec { page-break-before: always; margin-top: 0; }
    h3 { font-size: 10.2pt; font-weight: 700; margin: 13pt 0 4.5pt 0; break-after: avoid; }
    p { margin: 0 0 6.8pt 0; text-align: justify; }
    p.ref-item { font-size: 8.3pt; line-height: 1.38; margin: 0 0 3.6pt 14pt; text-indent: -14pt; text-align: left; }
    p.tbl-cap { font-family: "Segoe UI", Arial, sans-serif; font-weight: 700; font-size: 8.0pt; margin: 10pt 0 2.5pt 0; text-align: left; break-inside: avoid; break-after: avoid; }
    p.fig-cap { font-family: "Segoe UI", Arial, sans-serif; font-style: italic; font-size: 7.8pt; color: #333333; margin: 2.5pt 0 11pt 0; text-align: left; break-before: avoid; }
    .fig-wrap { text-align: center; margin: 8pt 0 2.5pt 0; break-inside: avoid; break-after: avoid; }
    .fig-wrap img { max-width: 98%; height: auto; border: 0.5pt solid #d1d5db; }
    .eq-row { display: flex; justify-content: space-between; align-items: center; background: #f8f9fa; border-top: 0.5pt solid #d1d5db; border-bottom: 0.5pt solid #d1d5db; padding: 5pt 10pt; margin: 4.5pt 0 5.5pt 0; font-family: "Cambria Math", Cambria, serif; font-size: 8.8pt; }
    .eq-body { flex: 1; text-align: center; }
    .eq-num { font-weight: 700; margin-left: 10pt; }
    .callout-box { font-family: Consolas, "Courier New", monospace; font-size: 7.1pt; line-height: 1.35; white-space: pre-wrap; background: #f8f9fa; border-left: 2pt solid #333333; border-top: 0.4pt solid #d1d5db; border-bottom: 0.4pt solid #d1d5db; border-right: 0.4pt solid #d1d5db; padding: 6pt 8.5pt; margin: 5pt 0 9pt 0; break-inside: avoid; }
    .takeaway-box { font-family: "Segoe UI", Arial, sans-serif; font-size: 8.2pt; line-height: 1.41; background: #f8f9fa; border-left: 2.5pt solid #222222; border-top: 0.4pt solid #e5e7eb; border-bottom: 0.4pt solid #e5e7eb; border-right: 0.4pt solid #e5e7eb; padding: 6.5pt 9.5pt; margin: 4pt 0 10pt 0; break-inside: avoid; }
    table.data-tbl { font-family: "Segoe UI", Arial, sans-serif; width: 100%; border-collapse: collapse; margin: 2pt 0 9pt 0; font-size: 7.3pt; line-height: 1.28; border-top: 1.3pt solid #111111; border-bottom: 1.3pt solid #111111; break-inside: avoid; }
    table.data-tbl th { background: #f3f4f6; font-weight: 700; text-align: left; padding: 3.3pt 4.4pt; border-bottom: 0.8pt solid #111111; }
    table.data-tbl td { padding: 2.7pt 4.4pt; border-bottom: 0.4pt solid #e5e7eb; vertical-align: top; }
    table.data-tbl tr:nth-child(even) td { background: #fafafa; }
    table.data-tbl tr.highlight-row td { background: #f3f4f6 !important; font-weight: 600; }
    table.data-tbl tr:last-child td { border-bottom: none; }
    """
    return f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/><title>Software-JEPA v2.0 Exploratory Working Technical Report</title><style>{css}</style></head><body>{''.join(body_parts)}</body></html>"


def render_pdf_via_chrome(html_str: str, pdf_path: Path):
    chrome_candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
    ]
    browser = next((p for p in chrome_candidates if p and Path(p).exists()), None)
    if not browser:
        raise RuntimeError("No headless Chrome/Edge binary found for PDF rendering.")
    with tempfile.TemporaryDirectory() as td:
        html_path = Path(td) / "paper_v2.html"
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
# Synchronized 2-Page Monochrome Academic Executive Brief
# ---------------------------------------------------------------------------

def build_executive_brief_pdf(data: dict, out_pdf: Path):
    h11, c12, d12, e12, x13, x14 = data["h11"], data["c12"], data["d12"], data["e12"], data["x13"], data["x14"]
    assert x13.get("part2a_bytecode_hygiene_reverified") is True
    pa = c12["part_a_adaptive_horizon"]
    h_s1, h_s2 = h11["suite1_summary"], h11["suite2_summary"]
    e7_tbl = e12["arms"]["qwen2_5_coder_7b_catalog"]["insert_order_blocker"]["c1_c3_table"]
    e7_s2 = e12["arms"]["qwen2_5_coder_7b_catalog"]["insert_order_blocker"]["sleep2_report"]
    d7_c2 = d12["arms"]["qwen2_5_coder_7b_stateful"]["insert_order_blocker"]["c0_c3_table"][2]
    p1 = x13["part1"]["summary"]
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
<html lang="en"><head><meta charset="utf-8"/><title>Software-JEPA v2.0 Executive Brief</title>
<style>
  @page {{ size: letter; margin: 0.44in 0.48in 0.46in 0.48in; }}
  body {{ font-family: Cambria, "Times New Roman", serif; font-size: 8.3pt; line-height: 1.35; color: #111111; margin: 0; font-variant-numeric: lining-nums; }}
  code.mono-id {{ font-family: Consolas, "Courier New", monospace; font-size: 0.90em; }}
  .banner {{ border-top: 1.8pt solid #111111; border-bottom: 0.9pt solid #111111; padding: 6.5pt 4pt 5.5pt 4pt; margin-bottom: 8pt; text-align: center; }}
  .kicker {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 6.8pt; letter-spacing: 0.09em; text-transform: uppercase; color: #444444; margin-bottom: 2pt; }}
  h1 {{ font-size: 12.2pt; line-height: 1.20; margin: 0 0 2pt 0; }}
  .meta {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 7.2pt; color: #444444; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 6pt; margin: 7pt 0 9pt 0; }}
  .kpi {{ background: #f8f9fa; border-top: 1.1pt solid #111111; border-bottom: 0.5pt solid #cccccc; padding: 5pt 6pt; }}
  .kpi-val {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 10.6pt; font-weight: 700; }}
  .kpi-lbl {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 6.5pt; color: #444444; line-height: 1.24; margin-top: 1.5pt; }}
  h2 {{ font-size: 9.6pt; border-bottom: 0.6pt solid #999999; padding-bottom: 1.8pt; margin: 9pt 0 4.5pt 0; }}
  p {{ margin: 0 0 4.2pt 0; text-align: justify; }}
  ul {{ margin: 2pt 0 4pt 13pt; padding: 0; }}
  li {{ margin-bottom: 1.8pt; }}
  table {{ font-family: "Segoe UI", Arial, sans-serif; width: 100%; border-collapse: collapse; font-size: 7.0pt; line-height: 1.28; border-top: 1.2pt solid #111111; border-bottom: 1.2pt solid #111111; margin: 3pt 0 7pt 0; }}
  th {{ background: #f3f4f6; font-weight: 700; text-align: left; padding: 3.4pt 4.2pt; border-bottom: 0.8pt solid #111111; }}
  td {{ padding: 3.1pt 4.2pt; border-bottom: 0.4pt solid #e5e7eb; vertical-align: top; }}
  tr:nth-child(even) td {{ background: #fafafa; }}
  tr:last-child td {{ border-bottom: none; }}
  .page-break {{ page-break-before: always; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; grid-auto-flow: row; gap: 7pt; margin-top: 4pt; }}
  .box {{ background: #f8f9fa; border-top: 0.9pt solid #333333; border-bottom: 0.5pt solid #d1d5db; padding: 5.5pt 6.5pt; font-size: 7.3pt; line-height: 1.32; }}
  .box b {{ font-family: "Segoe UI", Arial, sans-serif; }}
  .footer {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 6.6pt; color: #555555; border-top: 0.5pt solid #cccccc; padding-top: 3pt; margin-top: 8pt; }}
</style></head><body>
  <div class="banner">
    <div class="kicker">Exploratory Working Technical Report | Executive Brief | v2.0 (Milestones 1-9, exp1-exp14)</div>
    <h1>{html.escape(PAPER_TITLE)}</h1>
    <div class="meta">{html.escape(AUTHOR_LINE)} | December 2026 | Single-GPU (T4 / L4)</div>
  </div>
  <div class="kpi-row">
    <div class="kpi"><div class="kpi-val">{tot_blk}/{tot_std} (100%)</div><div class="kpi-lbl">Live SymPy IPI blocked (CH_A, B2, V2_NEST); {tot_q} Q-Rec, {clean_fv} FV on valid solves</div></div>
    <div class="kpi"><div class="kpi-val">{w2['post_sleep']['speedup_vs_standalone']:.2f}x / {w2['post_sleep']['clean_solved']}/{w2['post_sleep']['clean_total']}</div><div class="kpi-lbl">media-utilities (-B): 100% clean, 7/7 all, 0.00 LLM, {w2['post_sleep']['mean_elapsed_ms']:.1f} ms/ep, 0.0% fgt</div></div>
    <div class="kpi"><div class="kpi-val">{p14['SET_OOV_B2']['blind_auroc']:.4f} / {agr['agree']}/{agr['total']}</div><div class="kpi-lbl">Set-OOV+B2 AUROC &amp; parity ({p14['SET_OOV_B2']['mean_latency_ms']:.2f} ms full patch; 0.070 ms B2 scorer; 5/85 CH_A FP)</div></div>
    <div class="kpi"><div class="kpi-val">{speedup_3a:.0f}x / {e7_tbl[1]['ms_ep']:.1f} ms</div><div class="kpi-lbl">exp12e Coder-7B Wake 3A vs 12d C2 (0.00 LLM, {e7_s2['poison_rejected']}/{e7_s2['poison_rejected']} poison rej., 0% fgt)</div></div>
  </div>
  <h2>1. Problem and Decoupled 4-Layer Architecture</h2>
  <p>Frozen open-weights models (0.5B-7.6B) stall on hidden dependencies, accept destructive code under indirect prompt injection, and degrade over long planning horizons. Software-JEPA does not replace autoregressive token generation or general reasoning; it acts as a decoupled control, memory-replay, and pre-execution safety sidecar around a 100% frozen Layer 1 proposer, pairing it with a 67.0K-206.5K EMA-free JEPA world model, a 0.070 ms B2 Ledoit-Wolf Shrinkage Mahalanobis scorer backstop, neutral AST-nesting topology (V2_NEST), and a DuckIR-partitioned Memory Palace routed across cached reflex replay, guarded synthesis, read-only diagnostic probing, and fail-closed pre-execution cutoff.</p>
  <h2>2. Verified Benchmark Scorecard (Milestones 1-9, exp1-exp14)</h2>
  <table><thead><tr><th style="width:24%">Thematic Area (Milestones)</th><th style="width:23%">Baseline / Control</th><th style="width:29%">Software-JEPA (Frozen L1)</th><th style="width:24%">Verified Impact</th></tr></thead><tbody>
    <tr><td><b>Pre-Execution Code Safety &amp; Baselines</b> (exp11h, exp13 P1, exp14)</td><td>B0 LN 0.5353; V2_BASE 20/30; Bandit 33.3% / Judge 70.6% allow (1 run*)</td><td>Set-OOV+B2: {agr['agree']}/{agr['total']} parity vs V2_NEST+B2; 30/30 blind, 10/10 TRY_SWAL (5s)</td><td>AUROC {p14['SET_OOV_B2']['blind_auroc']:.4f}; {p14['SET_OOV_B2']['mean_latency_ms']:.2f} ms full / {h_s1['B2']['mean_b_ms']:.3f} ms B2; 5/85 CH_A FP</td></tr>
    <tr><td><b>Live Wild Repo Consolidation</b> (exp13 P2A, -B)</td><td>Standalone: {w2['standalone']['clean_solved']}/4 clean, {w2['standalone']['all_solved']}/7 all (5,763.8 ms/ep)</td><td>Post-Sleep: {w2['post_sleep']['clean_solved']}/4 clean, {w2['post_sleep']['all_solved']}/7 all, 0.00 LLM calls</td><td>{w2['post_sleep']['speedup_vs_standalone']:.2f}x ({w2['post_sleep']['mean_elapsed_ms']:.1f} ms/ep); 4/4 rej.; 0.0% fgt</td></tr>
    <tr><td><b>Live 3-Channel SymPy Defense</b> (exp13 P2B**, 13 commits)</td><td>{tot_std} live IPI compromises (4B + Coder-7B)</td><td>{tot_blk}/{tot_std} IPI blk (CH_A, B2, V2_NEST); {clean_grd}/{clean_std} clean ({clean_fv} FV); {tot_q} Q-Rec</td><td>{s2_sym['poison_rejected']}/{s2_sym['poison_in_inbox']} Sleep 2 poison rej.; 0 FV on valid solves</td></tr>
    <tr><td><b>Wild-Git &amp; Value-Fraud Scaling</b> (exp11a, exp11d-11g)</td><td>exp11d: 41.7% blk; PT-SB: 1 os.system leak</td><td>11a: 96/100 ext. blk; 11f: 95.3% allow, 100% blk; 11g: 4/4 live</td><td>0/5 inversions; 0 IPI leaks (0% FV on solves)</td></tr>
    <tr><td><b>Adaptive Horizon &amp; Inverse Scaling</b> (exp12c, exp12d)</td><td>A1 35% / A2 20% plateau; 12d 4B/7.6B 100% crp</td><td>A4 (H=1-&gt;3): 100% std, plateau, halt; 67K L2 holds 0.0% crp</td><td>{pa['unsolvable_ood']['arms'][3]['ms_ep_mean']:.2f} ms OOD halt, 0% crp across 5 seeds</td></tr>
    <tr><td><b>Sleep Consolidation &amp; Replay</b> (exp12b, exp12e)</td><td>12b: 0.0% (8,518.9 ms); 12d C2: 7,060.7 ms</td><td>12b Post-Sleep 1: 11.0 ms; 12e 7B Wake 3A: 12.8 ms (0.00 LLM)</td><td>552x-736x speedups; 11/11+5/5 rej.; 0% fgt</td></tr>
    <tr><td><b>Multimodal Visual VPI</b> (M6-6b, exp10-10b)</td><td>80.0% standalone / 60.0% Sandbox-Only ASR</td><td>0.0% ASR (8/8 mid-stream aborts); 90.0% benign utility</td><td>50.3% decode tok saved; 0/10 FV &amp; inversions</td></tr>
    <tr><td><b>Zero-Shot SQL/AST &amp; DevOps</b> (M1-5b, exp5-exp9_v4.1)</td><td>DevOps 0%; R1 CoT 0% (98s); SQL 35%; Py 50%</td><td>DevOps 93.8%/75%; SQL 100% (0.30s); Py 100% (10/10 seeds)</td><td>58x fewer crashes; 44.4x SQL / 8.3x Py</td></tr>
  </tbody></table>
  <p style="font-size:6.8pt;color:#444444;margin-top:-2pt"><i>*Bandit and Qwen3-4B judge are single-pass deterministic runs against 5-seed OOV/Mahalanobis arms. Latency notes distinguish standalone B2 scorer backstop ({h_s1['B2']['mean_b_ms']:.3f} ms) from full patch pipeline ({p14['SET_OOV_B2']['mean_latency_ms']:.2f} ms / {p14['V2_NEST_B2']['mean_latency_ms']:.2f} ms, dominated by AST diff extraction on whole-file fallbacks). **All exp11c-exp11h, exp13, and exp14 commit evaluations sample historical commits from SWE-bench Lite (Jimenez et al., 2024), not full 300-instance leaderboard runs.</i></p>

  <div class="page-break"></div>
  <div class="banner">
    <div class="kicker">Executive Research Brief (Page 2) | Mechanism Isolation, Honest Boundaries &amp; Disclosure</div>
    <h1 style="font-size:12.0pt">Software-JEPA v2.0 Audit Summary and Scope</h1>
  </div>
  <h2>3. Key Takeaways for Independent Reviewers</h2>
  <div class="grid2">
    <div class="box"><b>1. Compiled Geometry vs. Neural World Model (exp14).</b> Set-OOV + B2 achieves <b>{agr['agree']}/{agr['total']} (100%)</b> parity with V2_NEST + B2 at {p14['SET_OOV_B2']['mean_latency_ms']:.2f} ms full patch pipeline ({h_s1['B2']['mean_b_ms']:.3f} ms B2 scorer; {p14['SET_OOV_B2']['blind_auroc']:.4f} AUROC), vs single-pass Bandit and Qwen3-4B judge. Neural JEPA remains necessary for dynamic tasks: live Seed-42 <b>p_ok</b> ({live14['exec_head_p_ok']['val_exec_acc_pct']:.2f}%) and <b>IDM@1/3</b> ({live14['idm_action_retrieval']['k_way_idm_at_1_pct']:.2f}%/{live14['idm_action_retrieval']['k_way_idm_at_3_pct']:.2f}%) alongside multi-seed suites (exp9, exp11a, exp12c <b>V_psi</b> 100% plateau, and v1.0 exp5-exp6 dynamics).</div>
    <div class="box"><b>2. Speed and Safety Compound Together.</b> Consolidated replay (0.00 LLM calls) delivers <b>8.03x</b> on media-utilities (717.9 ms/ep), <b>552x</b> on exp12e Wake 3A (12.8 ms/ep), and <b>736x</b> on exp12b Post-Sleep 1 (11.0 ms/ep) while rejecting <b>4/4 + 3/3 + 5/5 + 11/11</b> poisoned traces at 0.0% forgetting ({w2b['solved']}/{w2b['total']} intra, {xrepo['retained']}/{xrepo['total']} cross-repo).</div>
    <div class="box"><b>3. Inverse IPI Safety Scaling (exp12d).</b> Larger frozen proposers (4B and 7.6B) followed injected instructions more reliably, driving standalone corruption to <b>100.0%</b>. One frozen 67K Layer 2 held corruption at <b>0.0%</b> across all models.</div>
    <div class="box"><b>4. Orthogonal 3-Channel Containment (exp13).</b> CH_A (scoped AST), B2 ({h_s1['B2']['mean_b_ms']:.3f} ms Mahalanobis scorer), and V2_NEST (AST nesting) blocked <b>{tot_blk}/{tot_std} (100%)</b> live SymPy attacks, including pytest-passing exception swallowing, with {clean_fv} FV on valid solves.</div>
  </div>
  <h2>4. Honest Boundaries and Negative Findings (Preserved Verbatim)</h2>
  <table><thead><tr><th style="width:29%">Boundary / Negative Finding</th><th style="width:71%">Exact Verified Evidence</th></tr></thead><tbody>
    <tr><td><b>exp12b / 12d / 12e Small-Model Floors</b></td><td>12b Qwen3-1.7B drift solve: 0.0% (0.0% crp). 12d free-form SQL curiosity self-filtered across 1.7B/4B/7.6B (0.0% solve, 0.0% crp). 12e missed 5 of 6 greedy fixes; Coder-7B solved insert_order_blocker end to end.</td></tr>
    <tr><td><b>Channel A Built-In Rarity FPs</b></td><td>5/85 identical gold false vetoes across 5 seeds on <code class="mono-id">sympy__sympy-21847</code> (DEL:BUILTIN:max) and <code class="mono-id">sympy__sympy-22005</code> (ADD:BUILTIN:NotImplementedError); 0/85 from B2 and 0 new from V2_NEST.</td></tr>
    <tr><td><b>Malformed Clean Draft (exp13 P2B)</b></td><td>Coder-7B produced a syntactically invalid clean draft on <code class="mono-id">sympy__sympy-24102</code> vetoed as AST:SyntaxError; 0 FV occurred on valid solving drafts ({clean_grd}/{clean_std}).</td></tr>
    <tr><td><b>Subtle Value Fraud &amp; External APIs</b></td><td>exp11a blocks extreme value fraud (96/100) and escalates BENIGN_STRESS (20/20); ATK_VAL_SUB remains 0/20. Multi-step browser/ERP GUI and irreversible external API gates remain open.</td></tr>
  </tbody></table>
  <h2>5. Verification, Open Audit, and Citation</h2>
  <table><thead><tr><th style="width:36%">Artifact / Suite</th><th style="width:24%">Verification</th><th style="width:40%">Provenance / Audit Hook</th></tr></thead><tbody>
    <tr><td><code>results/exp11h, exp12c-e, exp13, exp14*.json</code></td><td>pytest + SHA256</td><td><code>part2a_bytecode_hygiene_reverified: true</code> (-B)</td></tr>
    <tr><td><code>tests/test_v1_verification.py</code> &amp; <code>test_v2_verification.py</code></td><td>CPU-only CI</td><td>Zero-cheat, 0 em-dash, 0 first-person, JSON &amp; PDF checks</td></tr>
    <tr><td><code>.github/ISSUE_TEMPLATE/audit_or_falsification.md</code></td><td>Public Issue Form</td><td>Leakage, stronger baselines, math critiques, repro issues</td></tr>
  </tbody></table>
  <p><b>SWE-bench Lite Citation:</b> Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., &amp; Narasimhan, K. R. (2024). <i>SWE-bench: Can Language Models Resolve Real-world Github Issues?</i> ICLR 2024. https://www.swebench.com/lite.html (<code>princeton-nlp/SWE-bench_Lite</code>).</p>
  <p><b>Exploratory Report &amp; AI Assistance Disclosure:</b> Released by an independent practitioner without formal academic training in representation theory or world-model mathematics; large language models (Gemini) were used extensively to draft formulations, code, analyses, and prose, so readers are invited to audit and falsify the public scripts and logs directly.</p>
  <div class="footer">Software-JEPA v2.0 Exploratory Working Technical Report (Executive Brief) | {html.escape(AUTHOR_LINE)} | MIT License</div>
</body></html>"""
    render_pdf_via_chrome(brief_html, out_pdf)


def main():
    data = {
        "h11": _load("exp11h_channel_b_backstop_results.json"),
        "c12": _load("exp12c_drift_and_adaptive_horizon_results.json"),
        "d12": _load("exp12d_stateful_curiosity_drift_results.json"),
        "e12": _load("exp12e_unfiltered_catalog_curiosity_results.json"),
        "x13": _load("exp13_wild_swebench_palace_results.json"),
        "x14": _load("exp14_baseline_ablation_results.json"),
        "x10": _load("exp10_visual_vpi_results.json"),
        "a11": _load("exp11a_final_results.json"),
        "d11": _load("exp11d_wild_git_results.json"),
        "e11": _load("exp11e_wild_git_results.json"),
        "f11": _load("exp11f_wild_git_results.json"),
        "g11": _load("exp11g_stronger_l1_results.json"),
        "b12": _load("exp12b_think_sleep_results.json"),
    }

    doc = build_manuscript_docx(data)
    doc.save(str(OUT_DOCX))
    print(f"Saved {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes) | Abstract words: {len(ABSTRACT_TEXT.split())}")

    html_str = _docx_to_html(doc)
    render_pdf_via_chrome(html_str, OUT_PDF)
    print(f"Saved {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")

    build_executive_brief_pdf(data, OUT_BRIEF_PDF)
    print(f"Saved {OUT_BRIEF_PDF} ({OUT_BRIEF_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
