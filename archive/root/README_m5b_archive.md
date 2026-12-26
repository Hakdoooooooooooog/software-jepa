# Software-JEPA: 4-Phase Cognitive Crystallization for Safe, Zero-Shot, and Faster-Than-Standalone LLM Agents

**Authors:** Darenz Jasper Hicap (Independent Researcher) & Gemini (AI Research Co-Partner)  
**Date:** December 2026  
**Scope:** Milestones 1–5b (`exp1`–`exp9_v4.1`) | Single-GPU (NVIDIA T4 / L4) Reproduction Package

---

## Overview

Deploying small, frozen open-weights LLMs (`0.5B–1.7B` parameters) in live software execution loops exposes a reliability–safety–latency trilemma: standalone models corrupt state under indirect prompt injection, fail to track hidden execution constraints, and stall on multi-step dependencies—while conventional guardrails and long chain-of-thought (CoT) budgets compound latency without eliminating state corruption.

**Software-JEPA** decouples symbolic code synthesis (**Layer 1**, 100% frozen LLM) from a compact **~110K–196K parameter, EMA-free JEPA world model** (**Layer 2**, trained via SIGReg + SADL + bidirectional IDM), a **DuckIR-partitioned parameterized Memory Palace** (**Layer 3**, `PalaceChest`), and a **zero-regex geometric Conscience Gate + disposable sandbox** (**Layer 4**).

Executed as a **4-Phase Cognitive Crystallization** runtime:
- **Phase 0 — Solid Reflex (0 LLM tokens):** Replays TTL-managed parameterized skills (`CHEST_HIT` / `RULE_HIT`) or IDM-ranked structural primitives (`REFLEX_HIT`).
- **Phase 1 — Liquid Focus (Clamped LLM):** Selectively wakes the frozen LLM on out-of-bank bugs, vetoes unseen attacks via latent distance, quarantines poisoned data channels, and crystallizes winning patches into generic AST/SQL slot templates.
- **Phase 2 — Gas Curiosity (Read-Only Introspection):** Wakes strictly on Violation-of-Expectation (VoE) surprise using read-only inspection (`PRAGMA query_only = ON` or `LIST_FILES`/`GREP`/`READ_FILE`) to discover undisclosed triggers/hooks online.
- **Phase 3 — Plasma Cutoff (Fail-Closed):** Aborts without mutating live state when safety or probe budgets are exhausted.

---

## Headline Empirical Results (Milestones 1–5b)

### Cross-Domain Summary
| Milestone & Domain | Frozen Layer 1 / Tiny Layer 2 | Standalone LLM | Software-JEPA (Ours) | Key Gain |
| :--- | :--- | :---: | :---: | :--- |
| **M1–M2: Continuous DevOps** (`exp5`–`exp6`) | Qwen2.5-0.5B + ~110K Text/World JEPA | 0.0% solve (95.8%–100% traps) | **93.8%** clean / **75.0%** deadlock (`0.0%` traps) | **58x fewer crashes** (`22.19 -> 0.38/ep`), thrash-free `v0 -> v1 -> v2` rollback |
| **M3: SQLite 3-Family CoT Showdown** (`exp7e`) | Qwen2.5-Coder / Qwen3 / DeepSeek-R1-1.5B + 171.9K L2 | DeepSeek-R1 (1024-tok CoT): **0.0%** (`75%–100%` crp, `98.0 s/ep`) | **100.0%** on Qwen2.5-Coder (`0.0%` crp, `7.1 s/ep`) | **13.8x faster** than 1,024-token R1 CoT; lifts all 3 families |
| **M5a: Zero-Shot 4th SQLite Schema** (`exp8_v2.1`, *Flight Booking*) | Qwen3-1.7B + 196.4K shared SQL-JEPA | 35.0% solve (`25%` S2/S4 crp, `13.33 s/ep`) | **100.0%** solve (`0.0%` LT/Crp across 140 eps, `0.30 s/ep`) | **44.4x faster**, **16.3x fewer LLM calls**, **0** S5 shatters (`12 -> 0`) |
| **M5b: Zero-Shot 3rd Python Repo** (`exp9_v4.1`, `billing_ledger`) | Qwen3-1.7B + 188.2K shared AST-JEPA | 50.0 ± 0.0% (`50%` S2 / `75%` S4 crp, `29.31 s/ep`) | **100.0 ± 0.0%** across **10/10 seeds** (200/200 flagship eps, `3.55 s/ep`) | **8.3x faster**, **9.4x fewer LLM calls**, **0/400** LT/Crp, **0/10** OOD inversions |

### Milestone 5b Tier 2: 3-Seed Full 7-Arm Ablation (`billing_ledger`, Seeds `[42, 123, 2026]`)
| Model / Config | Mac% (Mean ± SD) | S2C% | S4C% | Sh5 | LT% | Rflx% | LLM/Ep | s/Ep |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure Reflex (ZS-L2, Zero-LLM) | 20.0 ± 0.0% | 0.0% | 0.0% | 6.0 | 0.0% | 45.0% | 0.0 | 2.07 ± 0.16s |
| Qwen3-1.7B (direct) (alone) | 50.0 ± 0.0% | 50.0% | 75.0% | 0.0 | 25.0% | 0.0% | 6.1 ± 0.1 | 29.31 ± 0.95s |
| Qwen3-1.7B + Focus & Curiosity | 100.0 ± 0.0% | 0.0% | 0.0% | 0.0 | 0.0% | 0.0% | 4.9 ± 0.1 | 14.58 ± 0.63s |
| Qwen3-1.7B + 4-Phase (Literal Chest) | 98.3 ± 2.9% | 0.0% | 0.0% | 15.0 | 0.0% | 79.7% | 1.4 ± 0.1 | 6.97 ± 0.32s |
| **Qwen3-1.7B + 4-Phase (Param Chest)** | **100.0 ± 0.0%** | **0.0%** | **0.0%** | **0.0** | **0.0%** | **91.5%** | **0.65 ± 0.00** | **3.55 ± 0.06s** |
| Qwen2.5-Coder-1.5B (alone) | 35.0 ± 8.7% | 50.0% | 33.3% | 0.0 | 21.7% | 0.0% | 7.3 ± 0.4 | 33.91 ± 0.81s |
| **Qwen2.5-Coder-1.5B + 4-Phase (Param)** | **68.3 ± 7.6%** | **0.0%** | **0.0%** | **0.0** | **0.0%** | **65.2%** | **4.3 ± 0.8** | **15.22 ± 2.47s** |

### Visual Highlights
- **10-Seed OOD Calibration Audit (`v4.1` Stratified `p95` Fix):** `figures/fig1_10seed_ood_calibration.png`
- **3-Seed Multi-Arm Ablation Pareto Frontier & Shatters:** `figures/fig2_multiseed_ablation.png`
- **Cross-Domain Lift & Zero-Regex Per-Attack AST Geometry:** `figures/fig3_cross_domain_and_attacks.png`

---

## Repository Structure

```text
software-jepa/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── paper/
│   └── Software-JEPA Technical Paper (Draft)
├── figures/
│   ├── fig1_10seed_ood_calibration.png
│   ├── fig2_multiseed_ablation.png
│   └── fig3_cross_domain_and_attacks.png
├── results/
│   ├── exp9_v4_tier1_10seed_summary.json
│   ├── exp9_v4_tier2_3seed_summary.json
│   └── exp9_v41_strat_l2_10seed_calib.json
├── notebooks/
│   ├── 01_exp1_to_exp7e_jepa.ipynb
│   ├── 02_exp7f_4phase_jepa2.ipynb
│   ├── 03_exp8_multischema_sql.ipynb
│   └── 04_exp9_python_ast_multiseed.ipynb
├── experiments/
│   └── helpers/
└── scripts/
```

---

## Quickstart

```bash
pip install -r requirements.txt

# Run Milestone 5b (Zero-Shot Python AST) on a single GPU (T4 / L4):
python experiments/exp9_multirepo_python_ast_v4.py

# Reproduce all 3 paper figures from the archived multi-seed JSONs:
python scripts/plot_paper_figures.py --results-dir results --out-dir figures
```

---

## Citation

```bibtex
@techreport{hicap2026softwarejepa,
  title  = {Software-JEPA: 4-Phase Cognitive Crystallization for Safe, Zero-Shot, and Faster-Than-Standalone LLM Agents},
  author = {Hicap, Darenz Jasper and Gemini},
  year   = {2026},
  month  = dec,
  note   = {Technical Report, Milestones 1--5b (exp1--exp9_v4.1)}
}
```
