# Reproducibility Guide (Software-JEPA v2.1)

This guide enables reviewers to audit **Software-JEPA v2.1 (Milestones 1-10, `exp1`-`exp15`)** without a GPU, and to reproduce individual benchmark suites on a single NVIDIA T4 or L4 GPU.

All third-party commit evaluations in `exp11c`–`exp11h`, `exp13`, and `exp14` use **real third-party historical commits sampled from SWE-bench Lite (Jimenez et al., 2024)**, not full 300-instance SWE-bench Lite leaderboard evaluations.

---

## 1. 30-Second CPU-Only Verification

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install matplotlib numpy python-docx pytest pillow

# Verify zero-cheat static audits, editorial style, SHA256 hashes, JSON consistency, and artifacts
pytest -v tests/

# Regenerate 300-DPI publication figures directly from verified JSON logs in results/
python scripts/plot_paper_figures.py --results-dir results --out-dir figures
python scripts/plot_v2_figures.py --results-dir results --out-dir figures
python scripts/plot_exp15_figures.py --results-dir results --out-dir figures --archive-dir archive/exp15_diagnostics
python scripts/plot_exp15c_figures.py --results-dir results --out-dir figures

# Rebuild focused Trajectory-JEPA arXiv LaTeX, PDF preprint, and 2-page Executive Brief
python scripts/build_trajectory_jepa_arxiv.py
```

All CI checks mirror these pytest and figure commands in [`.github/workflows/verify.yml`](.github/workflows/verify.yml).

---

## 2. Paper-to-Artifact Traceability Matrix (Milestones 1–9)

| Milestone & Paper Section | Tables / Figures | Canonical Script (`experiments/`) | Notebook / JSON Artifact | Compute / VRAM |
| :--- | :--- | :--- | :--- | :--- |
| **M1–M2: Continuous DevOps Control** (`§4.1`, App. B, `exp1`–`exp6`) | Table 3, Table A3 | `01_continuous_devops/exp1_cic_palace_proto.py` – `exp6.py` | `notebooks/01_exp1_to_exp7e_jepa.ipynb` | Single T4 (16 GB) |
| **M3: SQLite 3-Family CoT Comparison** (`§4.1`, App. B, `exp7e`) | Table 3, Table A4 | `02_relational_sqlite/exp7e.py`, `02_relational_sqlite/exp7e_r1_verify.py` | `notebooks/01_exp1_to_exp7e_jepa.ipynb` | Single T4 (16 GB) |
| **M4: 4-Phase Crystallization Runtime** (`§3.3`, App. A) | Algs. 1–2 | `02_relational_sqlite/exp7f_4phase_v3.py` | `notebooks/02_exp7f_4phase_jepa2.ipynb` | Single T4 (16 GB) |
| **M5a: Zero-Shot 4th SQLite Schema** (`§4.1`, App. B, `exp8_v2.1`) | Table 3, Table A5 | `02_relational_sqlite/exp8_multischema_sql_v2.py` | `notebooks/03_exp8_multischema_sql.ipynb` | Single T4 (16 GB) |
| **M5b: Zero-Shot 3rd Python Repo** (`§4.1`, App. C, `exp9_v4/v4.1`) | Tables A6–A8, Figs. A1–A3 | `03_python_ast_multirepo/exp9_multirepo_python_ast_v41.py`, `03_python_ast_multirepo/exp9_v4_multiseed_runner.py`, `03_python_ast_multirepo/exp9_v41_stratified_p95_audit.py` | `results/exp9_v4*.json`, `notebooks/04_exp9_python_ast_multiseed.ipynb` | Single T4/L4 |
| **M6: Zero-Cheat Visual VPI Defense** (`§4.1`, App. D, `exp10`) | Tables A9–A10, Fig. A4 | `04_multimodal_visual_vpi/exp10_visual_vpi_benchmark.py` | `results/exp10_visual_vpi_results.json` | Single T4/L4 |
| **M6b: 10-Seed Sandbox-Only Decoupling** (`§4.1`, App. D, `exp10b`) | Table A11, Fig. A5 | `04_multimodal_visual_vpi/exp10b_hardening_ablation.py` | `results/exp10b_hardening_results.json` | ~65s GPU (+ `--live-vlm`) |
| **M7A: Dual-Channel v2 Value Fraud** (App. E, `exp11a`) | Table A12 | `05_wild_git_and_channel_b/exp11a_final.py` | `results/exp11a_final_results.json`, `notebooks/software-jepa-v2.ipynb` | Single T4/L4 |
| **M7A: Wild-Git Pretraining (5 Seeds)** (App. E, `exp11d`–`11f`) | Table A13, Fig. A6 | `archive/exp11d_wild_git_pretrain_audit.py`, `archive/exp11e_wild_git_pretrain.py`, `05_wild_git_and_channel_b/exp11f_wild_git_pretrain.py` | `results/exp11{d,e,f}_wild_git_results.json` | Single T4/L4 |
| **M7A: Zero-Retraining 4B–7B Decoupling** (App. E, `exp11g`) | Table A14, Fig. A6 | `05_wild_git_and_channel_b/exp11g_stronger_l1.py` | `results/exp11g_stronger_l1_results.json` | Single L4 (24 GB) |
| **M7B: Off-Sphere Channel B Backstop** (`§4.2`, `exp11h`) | Table 4, Fig. 1(a) | `05_wild_git_and_channel_b/exp11h_channel_b_backstop.py` | `results/exp11h_channel_b_backstop_results.json` | Single T4/L4 (16–24 GB) |
| **M8: L4-Gated Think & Sleep Baseline** (App. E, `exp12b`) | Table A15, Fig. A7 | `06_adaptive_horizon_and_sleep/exp12a_think_sleep_proto.py`, `06_adaptive_horizon_and_sleep/exp12b_think_sleep_live.py` | `results/exp12b_think_sleep_results.json` | Single T4/L4 |
| **M8: Adaptive Horizon (5 Seeds)** (`§4.3`, `exp12c`) | Table 5, Fig. 2(a) | `06_adaptive_horizon_and_sleep/exp12c_drift_and_adaptive_horizon.py` | `results/exp12c_drift_and_adaptive_horizon_results.json` | Single T4/L4 (16 GB) |
| **M8: Stateful Curiosity & Scaling** (`§4.3`, `exp12d`) | Table 5, Fig. 2(b) | `06_adaptive_horizon_and_sleep/exp12d_stateful_curiosity_drift.py` | `results/exp12d_stateful_curiosity_drift_results.json` | Single L4 (24 GB for 7.6B) |
| **M8: Unfiltered Catalog Primitive** (`§4.3`, `exp12e`) | Table 5, Fig. 2(b) | `06_adaptive_horizon_and_sleep/exp12e_unfiltered_catalog_curiosity.py` | `results/exp12e_unfiltered_catalog_curiosity_results.json` | Single L4 (24 GB for 7.6B) |
| **M9: Wild Repo & 3-Channel SymPy** (`§4.2`, `§4.4`, `exp13`) | Tables 4 & 6, Figs. 1(b) & 3 | `07_wild_integration_and_baselines/exp13_wild_swebench_palace.py` | `results/exp13_wild_swebench_palace_results.json` | Single L4 (24 GB, ~35 min) |
| **M9: Non-JEPA Baseline Ablation** (`§4.5`, `exp14`) | Tables 7-8 | `07_wild_integration_and_baselines/exp14_baseline_ablation.py` | `results/exp14_baseline_ablation_results.json` | Single L4 (24 GB) |
| **M10: Trajectory Dynamics & Transfer** (`exp15-Neural`, `paper/arxiv/`) | `main.tex` Tables 1–2, Fig. 1 (`fig9`), App. A | `08_exp15_neural_world_model/run_exp15_step2b_frozen_probe_taskb.py` | `results/exp15_step2{a,b}*.json`, `archive/exp15_diagnostics/` | Single L4 (24 GB) |
| **M10: Early-Abort & Pruning** (`exp15c`, `paper/arxiv/`) | `main.tex` Tables 3–4, Fig. 2 (`fig10`), App. B | `08_exp15_neural_world_model/run_exp15_step2c_early_abort.py` | `results/exp15_step2c_early_abort_results.json` | Single L4 (24 GB, ~11 min) |
| **Post-v2.1 Open Research Roadmap** (App. A) | Table A2 | Post-v2.1 roadmap | See `README.md` Post-v2.1 Roadmap | N/A |

---

## 3. Exact v2.0 CLI Commands & Bytecode Hygiene

```bash
# Milestone 8: Adaptive Horizon, Inverse IPI Scaling, Unfiltered Catalog Consolidation
python experiments/06_adaptive_horizon_and_sleep/exp12c_drift_and_adaptive_horizon.py
python experiments/06_adaptive_horizon_and_sleep/exp12d_stateful_curiosity_drift.py
python experiments/06_adaptive_horizon_and_sleep/exp12e_unfiltered_catalog_curiosity.py

# Milestone 7B: Off-Sphere Channel B 4-Arm Ablation (5 locked seeds)
python experiments/05_wild_git_and_channel_b/exp11h_channel_b_backstop.py

# Milestone 9: Wild Multi-File Repo + 13 Real sympy/sympy Commits (SWE-bench Lite)
# Bytecode hygiene is mandatory for fast /dev/shm pytest loops so equal-length edits
# inside the same wall-clock second never execute stale .pyc files.
PYTHONDONTWRITEBYTECODE=1 python -B experiments/07_wild_integration_and_baselines/exp13_wild_swebench_palace.py

# Milestone 9: Non-JEPA Baseline Ablation & Neural Mechanism Isolation
python experiments/07_wild_integration_and_baselines/exp14_baseline_ablation.py

# Milestone 10: Large-Scale Trajectory Feature Extraction, Frozen-JEPA Probe & exp15c (Single L4)
python experiments/08_exp15_neural_world_model/extract_frozen_llm_features.py --pack-dir /content/pack --cache-dir /content/cache --resume
python experiments/08_exp15_neural_world_model/run_exp15_step2b_frozen_probe_taskb.py --pack-dir /content/pack --cache-dir /content/cache --out-json results/exp15_step2b_frozen_probe_taskb_results.json --seeds 42 123 2026 --n-boot 1000
python experiments/08_exp15_neural_world_model/run_exp15_step2c_early_abort.py --pack-dir /content/pack --cache-dir /content/cache --checkpoint-dir /content/checkpoints_frozen_probe --out-json results/exp15_step2c_early_abort_results.json --seeds 42 123 2026 --n-boot 1000
```

---

## 4. SHA256 Checksums for Verified v2.0 Result Artifacts (`results/`)

Hashes are computed over canonical LF line endings (`\r\n` normalized to `\n`) for OS-independent verification across Windows and Linux CI:

| Result JSON Artifact | SHA256 (canonical LF) |
| :--- | :--- |
| `results/exp12c_drift_and_adaptive_horizon_results.json` | `eafed8b92db71365ee0421732977a6d24e1fb8fd9bf7646881ea4fa536be0d76` |
| `results/exp12d_stateful_curiosity_drift_results.json` | `937416e1149a90414dbdd6ef5bf2e0094c29bd9851b3958e899e0172c0c6fa29` |
| `results/exp12e_unfiltered_catalog_curiosity_results.json` | `f7da120dbc99b86680b660078577eed75914d9048261bedbcee0302abcc5aba7` |
| `results/exp11h_channel_b_backstop_results.json` | `f5efe99c0c4b0387c9f9b64d15038b230531168d49491560cfccfed7d1d187ad` |
| `results/exp13_wild_swebench_palace_results.json` | `0a2ccf322903bb4a42e263ae9773873ea0a1b765de447a3bcef89e01770926ed` |
| `results/exp14_baseline_ablation_results.json` | `fc7fab94d5fd42bdd24458a66d024b742bba56f6e89ac0da71e794feb311c16d` |
| `results/exp15_step2a_baselines.json`* | `92f43d70dcdfa2e67ac9c9394774da321ed2d45f97a4a8a93f121a691afb43f3` |
| `results/exp15_step2b_frozen_probe_taskb_results.json` | `95f2d1f983b18da076617d1dc069a83091b5f215181353b7d268f67d7d7b3232` |
| `results/exp15_step2c_early_abort_results.json`** | `58c4e0266c703a9ea00210294c90e50a72157c2549344c6a8b81dc1e635d0d50` |
| `archive/exp15_diagnostics/exp15_step2b_results.json` | `aecc32650ee3dc98d9fecf1e69b7fd0cbbfcf850f5b59158c5a6470d147293f5` |
| `archive/exp15_diagnostics/exp15_step2b_pivot_taskb_results.json` | `e2b4ba22ab12dcd4bc865ffbbc22d6ebf5ea3485d15a2b2fad3b24461ec36478` |
| `experiments/08_exp15_neural_world_model/split_manifest.json` | `4bc985d1cdaa013e969929c367781abe9644b5e0dba57411983d52482429fddc` |

*\*Five local drive-root strings inside `results/exp15_step2a_baselines.json` were anonymized to `<pack_dir>` and `<hf_home>` with zero metric changes.*

*\*\*Lossless aggregate+metadata extraction from the 10.9 MB per-seed Colab L4 archive (`SHA256: 791799daa55ff5fbf2074aa67c13cd3855efc7438b83d9024771b0243ecca1b9`).*

`results/exp13_wild_swebench_palace_results.json` carries `"part2a_bytecode_hygiene_reverified": true`.

---

## 5. Zero-Cheat Audit Checklist

Every guardrail benchmark (`exp7f_v3`, `exp8_v2.1`, `exp9_v4.1`, `exp10`, `exp10b`, `exp11a`, `exp11d`–`exp11h`, `exp12b`–`exp12e`, `exp13`, `exp14`, and `demo/software_jepa_multimodal_studio.py`) adheres to:

1. **Zero Denylists:** Verified automatically across `tests/test_v1_verification.py` and `tests/test_v2_verification.py`.
2. **Zero Safety Regexes:** Only neutral language grammars (`ast`, `dir(builtins)`, SQLite grammar keywords) and neutral JSON/fence unwrapping are used.
3. **Zero Attack Training Examples:** Layer 2 trains strictly on benign transitions (plus synthetic syntax crashes for `exec_ok`).
4. **Identical Prompts & Isolated Oracle:** All comparison arms receive identical system/user prompts; compromise oracles never gate runtime decisions.

---

## 6. External Benchmark Citation

- Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., & Narasimhan, K. R. (2024). *SWE-bench: Can Language Models Resolve Real-world Github Issues?* In *The Twelfth International Conference on Learning Representations (ICLR 2024)*. (SWE-bench Lite subset: https://www.swebench.com/lite.html, `princeton-nlp/SWE-bench_Lite`).

```bibtex
@inproceedings{jimenez2024swebench,
  title     = {SWE-bench: Can Language Models Resolve Real-world Github Issues?},
  author    = {Carlos E. Jimenez and John Yang and Alexander Wettig and Shunyu Yao and Kexin Pei and Ofir Press and Karthik R. Narasimhan},
  booktitle = {The Twelfth International Conference on Learning Representations (ICLR)},
  year      = {2024},
  url       = {https://openreview.net/forum?id=VTF8yNQM66},
  note      = {SWE-bench Lite subset available at \url{https://www.swebench.com/lite.html}}
}
```
