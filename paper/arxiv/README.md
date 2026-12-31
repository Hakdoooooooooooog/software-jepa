# arXiv LaTeX Source Package (Software-JEPA v2.1)

This directory contains the compile-ready arXiv LaTeX source (`main.tex` and `references.bib`) synchronized with [`../software_jepa_paper.pdf`](../software_jepa_paper.pdf), [`../software_jepa_paper.docx`](../software_jepa_paper.docx), and [`../software_jepa_executive_brief.pdf`](../software_jepa_executive_brief.pdf).

Both `main.tex` and the PDF/DOCX artifacts are regenerated programmatically from committed JSON logs in `../../results/` (plus archived Milestone 10 diagnostics in `../../archive/exp15_diagnostics/`) via:

```bash
python scripts/build_v21_arxiv_paper.py
```

## Compiling With LaTeX / Overleaf / arXiv

1. Upload `paper/arxiv/main.tex`, `paper/arxiv/references.bib`, and the 11 PNGs from `figures/` (`fig1` through `fig9` plus `figures/archive/fig6_m7a_wild_git_and_decoupling.png` and `figures/archive/fig7_m8_think_sleep_consolidation.png`).
2. `main.tex` references figure paths relative to `paper/arxiv/` (`../../figures/...`). For flat arXiv bundle submission, place all PNGs in `figures/` beside `main.tex` or adjust `\graphicspath{{../../figures/}}` to `\graphicspath{{figures/}}`.
3. Compile with:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Scope & Authorship Note

All figures, numbers, and editorial invariants match the repository's CPU verification suite (`tests/test_v1_verification.py`, `tests/test_v2_verification.py`, and `tests/test_exp15_neural.py`): zero em-dashes, zero first-person pronouns, human-only authorship (`Darenz Jasper Hicap`, ORCID `0009-0000-6481-8205`), and the `Author Background and AI Assistance Statement` directly before `References`.
