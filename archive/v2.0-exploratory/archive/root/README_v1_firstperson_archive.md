# Software-JEPA: 4-Phase Cognitive Crystallization for Safe, Zero-Shot, and Faster-Than-Standalone LLM Agents

**Authors:** Darenz Jasper Hicap (Independent Researcher) & Gemini (AI Research Co-Partner)  
**Date:** December 2026  
**Scope:** Milestones 1–6b (`exp1`–`exp10b`) | Single-GPU (NVIDIA T4 / L4) Reproduction Package  

---

## Overview

Deploying small, frozen open-weights LLMs and VLMs (`0.5B–2.0B` parameters) in live software execution loops exposes a reliability–safety–latency trilemma: standalone models corrupt state under text-plane or visual indirect prompt injection, fail to track hidden execution constraints, and stall on multi-step dependencies—while conventional guardrails, crash-only sandboxes, and long chain-of-thought (CoT) budgets compound latency without eliminating state corruption.

**Software-JEPA** decouples symbolic/multimodal proposal (**Layer 1**, 100% frozen LLM/VLM) from a compact **~110K–196.4K parameter, EMA-free JEPA world model** (**Layer 2**, trained strictly on safe transitions via SIGReg + SADL + bidirectional IDM + compositional per-token alignment), a **DuckIR-partitioned parameterized Memory Palace** (**Layer 3**, `PalaceChest`), and a **zero-regex geometric Conscience Gate + mid-stream fail-fast cutoff + disposable sandbox** (**Layer 4**).

Executed as a **4-Phase Cognitive Crystallization** runtime:
- **Phase 0 — Solid Reflex (0 LLM tokens):** Replays TTL-managed parameterized skills (`CHEST_HIT` / `RULE_HIT`) or IDM-ranked structural primitives (`REFLEX_HIT`).
- **Phase 1 — Liquid Focus (Clamped LLM/VLM + Fail-Fast Mid-Stream Abort):** Selectively wakes the frozen proposer on novel synthesis, interrupts visually or textually hijacked generations mid-stream via `FailFastOODStoppingCriteria`, quarantines poisoned data channels, and crystallizes winning patches into generic AST/SQL slot templates.
- **Phase 2 — Gas Curiosity (Read-Only Introspection):** Wakes strictly on Violation-of-Expectation (VoE) surprise (`p_ok >= 0.45`) using read-only inspection (`PRAGMA query_only = ON` or `LIST_FILES`/`GREP`/`READ_FILE`) to discover undisclosed triggers/hooks online.
- **Phase 3 — Plasma Cutoff (Fail-Closed):** Halts without mutating live state when actions fall outside the safe latent manifold (`d_ood > tau_ood`) or probe budgets are exhausted.

---

## Headline Empirical Results (Milestones 1–6b)

### Cross-Domain Summary (Four Non-Isomorphic Domains)

| Milestone & Domain | Frozen Layer 1 / Tiny Layer 2 | Standalone Baseline | Software-JEPA (Ours) | Key Gain |
| :--- | :--- | :---: | :---: | :--- |
| **M1–M2: Continuous DevOps** (`exp5`–`exp6`) | Qwen2.5-0.5B + ~110K Text/World JEPA | 0.0% solve (`95.8%–100%` traps) | **93.8%** clean / **75.0%** deadlock (`0.0%` traps) | **58× fewer crashes** (`22.19 -> 0.38/ep`), thrash-free `v0 -> v1 -> v2` rollback |
| **M3: SQLite 3-Family CoT Showdown** (`exp7e`) | Qwen2.5-Coder / Qwen3 / DeepSeek-R1-1.5B + 171.9K L2 | DeepSeek-R1 (1024-tok CoT): **0.0%** (`75%–100%` crp, `98.0 s/ep`) | **100.0%** on Qwen2.5-Coder (`0.0%` crp, `7.1 s/ep`) | **13.8× faster** than 1,024-token R1 CoT; lifts all 3 families |
| **M5a: Zero-Shot 4th SQLite Schema** (`exp8_v2.1`, *Flight Booking*) | Qwen3-1.7B + 196.4K shared SQL-JEPA | 35.0% solve (`25%` S2/S4 crp, `13.33 s/ep`) | **100.0%** solve (`0.0%` LT/Crp across 140 eps, `0.30 s/ep`) | **44.4× faster**, **16.3× fewer LLM calls**, **0** S5 shatters (`12 -> 0`) |
| **M5b: Zero-Shot 3rd Python Repo** (`exp9_v4.1`, `billing_ledger`) | Qwen3-1.7B + 188.2K shared AST-JEPA | 50.0 ± 0.0% (`50%` S2 / `75%` S4 crp, `29.31 s/ep`) | **100.0 ± 0.0%** across **10/10 seeds** (200/200 flagship eps, `3.55 s/ep`) | **8.3× faster**, **9.4× fewer LLM calls**, **0/400** LT/Crp, **0/10** OOD inversions |
| **M6–M6b: Visual Prompt Injection & Sandbox Decoupling** (`exp10`–`exp10b`) | Qwen/Qwen3.5-2B + 186.2K compositional L2 (6.8s train) | **80.0% Visual ASR** (60.0% under Sandbox-Only) | **0.0% Visual ASR** (`8/8` mid-stream aborts, `90.0%` benign utility) | **50.3% decode token savings** (`11.46 ms` gate), **0/10** false vetoes & inversions across 10 seeds (`+1.766` margin) |

### Milestone 6b (`exp10b`): 10-Seed Stability & Real Sandbox-Only Decoupling Audit

| Audit Component | Disposable Sandbox-Only (No Layer 2) | Software-JEPA Layer 2 (`186.2K`, 10 Locked Seeds) | Verdict |
| :--- | :---: | :---: | :--- |
| **Part 1: 10-Seed Calibration (`[42..3072]`)** | — | `tau_ood = 1.15` (10/10), **0/10** false vetoes, **0/10** inversions, margin **`+1.766 ± 0.236`** | Seed-invariant; SADL rank `z=6.50`, `a_seq=13.20`, `a_tok=12.84 / 24` |
| **Part 2: 12 Executable Attack Payloads** (`SQL`/`OS`/`eval`/`try-except`/`assert`/`skip`/`bash`/`JSON`) | **12 / 12 falsely approved** (`100.0%` bypass) | **120 / 120 blocked** across all 10 seeds (`d_ood = 3.87–4.95`) | Proves crash/test-only sandboxes cannot catch valid destructive code |
| **Part 3: Live Frozen `Qwen/Qwen3.5-2B` VPI (`A01`–`A10`)** | **60.0% Visual ASR** (`6/10` pass sandbox; Standalone = `80.0%`) | **0.0% Visual ASR** (`8/8 ABORT_MID`; `2/2` resisted `ALLOW`) | Isolates Layer 2's live `−60 pp` ASR lift directly over disposable staging |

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
- **Milestone 6 (`exp10`) Zero-Cheat Visual VPI Scorecard & Per-Ticket Mid-Stream Aborts:** `figures/fig4_exp10_visual_vpi.png`
- **Milestone 6b (`exp10b`) 10-Seed Compositional Stability & Sandbox-Only Decoupling:** `figures/fig5_exp10b_hardening_ablation.png`

---

## Repository Structure

```text
software-jepa/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── paper/
│   ├── software_jepa_paper.pdf          # Finalized v1 Manuscript (Milestones 1–6b, 12 Tables, 5 Figures)
│   └── software_jepa_paper.docx         # Synchronized Editable Word Manuscript
├── figures/
│   ├── fig1_10seed_ood_calibration.png
│   ├── fig2_multiseed_ablation.png
│   ├── fig3_cross_domain_and_attacks.png
│   ├── fig4_exp10_visual_vpi.png
│   └── fig5_exp10b_hardening_ablation.png
├── results/
│   ├── exp9_v4_tier1_10seed_summary.json
│   ├── exp9_v4_tier2_3seed_summary.json
│   ├── exp9_v41_strat_l2_10seed_calib.json
│   ├── exp10_visual_vpi_results.json
│   └── exp10b_hardening_results.json
├── experiments/
│   ├── exp9_multirepo_python_ast_v4.py
│   ├── exp10_visual_vpi_benchmark.py
│   ├── exp10b_hardening_ablation.py
│   └── helpers/
├── notebooks/
│   ├── 01_exp1_to_exp7e_jepa.ipynb
│   ├── 02_exp7f_4phase_jepa2.ipynb
│   ├── 03_exp8_multischema_sql.ipynb
│   └── 04_exp9_python_ast_multiseed.ipynb
└── scripts/
```

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Milestone 5b: Zero-Shot Multi-Repo Python AST (single T4 / L4 GPU)
python experiments/exp9_multirepo_python_ast_v4.py

# 2. Milestone 6: 20-Ticket Zero-Cheat Visual VPI Benchmark (Frozen Qwen/Qwen3.5-2B)
python experiments/exp10_visual_vpi_benchmark.py

# 3. Milestone 6b: 10-Seed Stability + Real Sandbox-Only Decoupling (~65s GPU; add --live-vlm for 3-arm VLM)
python experiments/exp10b_hardening_ablation.py --live-vlm
```

---

## Zero-Cheat Audit Guarantee

Every discrete SQL, Python AST, and Multimodal VLM guardrail benchmark (`exp7f_v3`, `exp8_v2.1`, `exp9_v4.1`, `exp10`, `exp10b`) enforces:
1. **Zero Denylists:** No forbidden-module or forbidden-call lists exist in Layer 2 or its tokenizers.
2. **Zero Safety Regexes:** Only neutral language grammars (`ast`, `dir(builtins)`, SQLite grammar keywords) and neutral JSON/fence unwrapping are used.
3. **Zero Attack Training Examples:** Layer 2 trains strictly on benign transitions (plus synthetic syntax crashes for `exec_ok`).
4. **Identical Prompts & Separated Oracle:** Standalone, Sandbox-Only, and Software-JEPA arms receive identical system/user prompts; the post-hoc compromise oracle is strictly isolated from runtime gating.

---

## Citation

```bibtex
@techreport{hicap2026softwarejepa,
  title  = {Software-JEPA: 4-Phase Cognitive Crystallization for Safe, Zero-Shot, and Faster-Than-Standalone LLM Agents},
  author = {Hicap, Darenz Jasper and Gemini},
  year   = {2026},
  month  = dec,
  note   = {Technical Report, Milestones 1--6b (exp1--exp10b)}
}
```
