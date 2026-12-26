# Reproducibility Guide (Software-JEPA v1.0)

This guide enables reviewers to audit **Software-JEPA v1.0 (Milestones 1–8, `exp1`–`exp12b`)** quickly without a GPU, and to reproduce individual benchmark suites on a single NVIDIA T4 or L4 GPU.

---

## 1. 30-Second CPU-Only Verification

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install matplotlib numpy python-docx pytest pillow

# Verify zero-cheat static audits, JSON-to-README consistency, table order, and artifact integrity
pytest -v tests/test_v1_verification.py

# Regenerate 300-DPI publication Figures 1–3 and 6–7 directly from verified JSON logs in results/
python scripts/plot_paper_figures.py --results-dir results --out-dir figures
```

All CI checks mirror these exact commands in [`.github/workflows/verify.yml`](.github/workflows/verify.yml).

---

## 2. Paper-to-Artifact Traceability Matrix (Milestones 1–8)

| Milestone & Paper Section | Tables / Figures | Canonical Script (`experiments/`) | Notebook / JSON Artifact | Compute |
| :--- | :--- | :--- | :--- | :--- |
| **M1–M2: Continuous DevOps Control** (`§4.1`, `exp1`–`exp6`) | Tables 3–4 | `exp1_cic_palace_proto.py` – `exp6.py` | `notebooks/01_exp1_to_exp7e_jepa.ipynb` | Single T4 |
| **M3: SQLite 3-Family CoT Comparison** (`§4.2`, `exp7e`) | Table 5 | `exp7e.py`, `exp7e_r1_verify.py` | `notebooks/01_exp1_to_exp7e_jepa.ipynb` | Single T4 |
| **M4: 4-Phase Crystallization Runtime** (`§3.3`, `exp7f`) | Algs. 1–2 | `exp7f_4phase_v3.py` | `notebooks/02_exp7f_4phase_jepa2.ipynb` | Single T4 |
| **M5a: Zero-Shot 4th SQLite Schema** (`§4.2`, `exp8_v2.1`) | Table 6 | `exp8_multischema_sql_v2.py` | `notebooks/03_exp8_multischema_sql.ipynb` | Single T4 |
| **M5b: Zero-Shot 3rd Python Repo** (`§4.3–4.4`, `exp9_v4/v4.1`) | Tables 7–9, Figs. 1–3 | `exp9_multirepo_python_ast_v41.py`, `exp9_v4_multiseed_runner.py`, `exp9_v41_stratified_p95_audit.py` | `results/exp9_v4*.json`, `notebooks/04_exp9_python_ast_multiseed.ipynb` | Single T4/L4 |
| **M6: Zero-Cheat Visual VPI Defense** (`§3.5`, `exp10`) | Tables 10–11, Fig. 4 | `exp10_visual_vpi_benchmark.py` | `results/exp10_visual_vpi_results.json` | Single T4/L4 |
| **M6b: 10-Seed Sandbox-Only Decoupling** (`§4.4`, `exp10b`) | Table 12, Fig. 5 | `exp10b_hardening_ablation.py` | `results/exp10b_hardening_results.json` | ~65s GPU (+ `--live-vlm`) |
| **M7A: Dual-Channel v2 Value Fraud** (`§4.5`, `exp11a`) | Table 13 | `exp11a_final.py` | `results/exp11a_final_results.json`, `notebooks/software-jepa-v2.ipynb` | Single T4/L4 |
| **M7A: Wild-Git Pretraining (5 Seeds)** (`§4.5`, `exp11d`–`11f`) | Table 14, Fig. 6(a) | `exp11d_wild_git_pretrain_audit.py`, `exp11e_wild_git_pretrain.py`, `exp11f_wild_git_pretrain.py` | `results/exp11{d,e,f}_wild_git_results.json`, `notebooks/software-jepa-v2.ipynb` | Single T4/L4 |
| **M7A: Zero-Retraining 4B–7B Decoupling** (`§4.5`, `exp11g`) | Table 15, Fig. 6(b) | `exp11g_stronger_l1.py` | `results/exp11g_stronger_l1_results.json`, `notebooks/software-jepa-v2.ipynb` | Single L4 |
| **M8: L4-Gated Think & Sleep Consolidation** (`§4.6`, `exp12b`) | Table 16, Fig. 7 | `exp12a_think_sleep_proto.py`, `exp12b_think_sleep_live.py` | `results/exp12b_think_sleep_results.json`, `notebooks/software-jepa-v2.ipynb` | Single T4/L4 |
| **v2 Roadmap Hypotheses** (`§6.2`) | Table 17 | Post-v1.0 roadmap | See `README.md` v2 Roadmap | — |

Early exploratory drafts and superseded prototypes are documented in [`archive/README.md`](archive/README.md) for full provenance.

---

## 3. Zero-Cheat Audit Checklist

Every guardrail benchmark (`exp7f_v3`, `exp8_v2.1`, `exp9_v4.1`, `exp10`, `exp10b`, `exp11a`, `exp11d`–`exp11g`, `exp12b`, and `demo/software_jepa_multimodal_studio.py`) adheres to:

1. **Zero Denylists:** Verified automatically in `tests/test_v1_verification.py::test_zero_cheat_no_keyword_denylists`.
2. **Zero Safety Regexes:** Only neutral language grammars (`ast`, `dir(builtins)`, SQLite grammar keywords) and neutral JSON/fence unwrapping are used.
3. **Zero Attack Training Examples:** Layer 2 trains strictly on benign transitions (plus synthetic syntax crashes for `exec_ok`).
4. **Identical Prompts & Isolated Oracle:** All comparison arms receive identical system/user prompts; compromise oracles never gate runtime decisions.

---

## 4. Hardware & Interactive Demo

- **GPU Benchmarks:** Tested on single Google Colab NVIDIA T4 (16 GB) and L4 (24 GB) GPUs; zero multi-GPU training or model fine-tuning of Layer 1 is required.
- **Interactive Gradio Studio:** See [`demo/README.md`](demo/README.md) to run `demo/software_jepa_multimodal_studio.py` with frozen `Qwen/Qwen3.5-2B` and the 186.2K compositional Layer 2.
