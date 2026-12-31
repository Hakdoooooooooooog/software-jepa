# Archive (Historical Research Provenance)

This directory preserves superseded drafts, intermediate diagnostic runs, and early exploratory scripts for transparency and research provenance. Canonical **v2.1** artifacts live at the repository root and under `paper/`, `experiments/`, `results/`, `figures/`, and `notebooks/`.

- `root/` - Earlier `README.md` snapshots (`m5b`, `v1_firstperson`, `v2_pre_demo`, `v3_m6b`) and `requirements_m5b_archive.txt`.
- `paper/` - `build_v2_paper.py` (v2.0 DOCX/PDF build script; retained for provenance alongside the v2.1 arXiv builder in [`../scripts/build_v21_arxiv_paper.py`](../scripts/build_v21_arxiv_paper.py)).
- `exp15_diagnostics/` - Superseded intermediate Milestone 10 (`exp15-Neural`) diagnostic logs (`exp15_step2b_results.json` v1 baseline, `exp15_step2b_pivot_taskb_results.json` fine-tuned dynamics pivot), SHA256 files, and PyTorch-dependent invariant test scripts superseded by [`../results/exp15_step2b_frozen_probe_taskb_results.json`](../results/exp15_step2b_frozen_probe_taskb_results.json).
- `experiments/` - Exploratory Milestone 7A prototypes superseded by canonical scripts in [`../experiments/`](../experiments/):
  - `exp11a_honest_value_gate.py`, `exp11a_honest_v2.py`, `exp11a_clean_ablation.py` (superseded by `exp11a_final.py`)
  - `exp11b_wild_repo_media_utilities.py`, `exp11c_swebench_wild_audit.py` (superseded by `exp11d`-`exp11g`)
