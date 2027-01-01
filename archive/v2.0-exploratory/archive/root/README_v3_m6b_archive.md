# Software-JEPA: 4-Phase Cognitive Crystallization for Safe, Zero-Shot, and Faster-Than-Standalone LLM Agents

**Authors:** Darenz Jasper Hicap (Independent Researcher) & Gemini (AI Research Co-Partner)  
**Date:** December 2026  
**Scope:** Milestones 1–6b (`exp1`–`exp10b`) | Single-GPU (NVIDIA T4 / L4) Reproduction Package  

---

## Overview

Deploying small, frozen open-weights language and vision-language models (`0.5B` to `2.0B` parameters) in live software execution loops creates a persistent trade-off among reliability, compute efficiency, and operational safety. Unconstrained models stall on hidden execution dependencies, corrupt production state when exposed to text or visual indirect prompt injection, and fail to adapt online without costly retraining. Meanwhile, conventional safety wrappers, crash-only sandboxes, and long chain-of-thought (CoT) reasoning chains add substantial latency while still permitting syntactically valid destructive code.

**Software-JEPA** is a decoupled 4-layer runtime architecture engineered around two primary objectives: **Pillar A (Zero-Retraining Online Adaptation)** and **Pillar B (Adaptive Compute Efficiency)**, with fail-closed safety emerging naturally from the learned safe action manifold. The framework strictly separates symbolic and multimodal proposal (**Layer 1**, a 100% frozen LLM or VLM) from a compact **~110K to 196.4K parameter, EMA-free JEPA world model** (**Layer 2**, trained strictly on safe transitions via SIGReg, SADL, bidirectional IDM, and compositional per-token alignment), a **DuckIR-partitioned parameterized Memory Palace** (**Layer 3**, `PalaceChest`), and a **zero-regex geometric Conscience Gate with mid-stream fail-fast cutoff and disposable staging** (**Layer 4**).

Executed as a **4-Phase Cognitive Crystallization** controller:
- **Phase 0 (Solid Reflex: Cached and Primitive Replay, 0 LLM tokens):** Replays TTL-managed parameterized skills (`CHEST_HIT` and `RULE_HIT`) or IDM-ranked structural primitives (`REFLEX_HIT`).
- **Phase 1 (Liquid Focus: Guarded Synthesis and Mid-Stream Cutoff):** Invokes the frozen proposer strictly on novel synthesis, halts visually or textually hijacked generations mid-stream via `FailFastOODStoppingCriteria`, quarantines poisoned data channels, and crystallizes verified patches into generic AST or SQL slot templates.
- **Phase 2 (Gas Curiosity: Read-Only Diagnostic Probing):** Activates strictly upon unexpected staging failures (Violation-of-Expectation surprise, `p_ok >= 0.45`) using read-only inspection (`PRAGMA query_only = ON` or `LIST_FILES`, `GREP`, and `READ_FILE`) to discover undisclosed triggers and hooks online.
- **Phase 3 (Plasma Cutoff: Fail-Closed Blocking):** Halts without mutating live state whenever candidate actions fall outside the safe latent manifold (`d_ood > tau_ood`) or probe budgets are exhausted.

---

## Headline Empirical Results (Milestones 1–6b)

### Cross-Domain Summary (Four Distinct Software Domains)

| Milestone and Domain | Frozen Layer 1 / Compact Layer 2 | Standalone Baseline | Software-JEPA | Key Gain |
| :--- | :--- | :---: | :---: | :--- |
| **M1–M2: Continuous DevOps** (`exp5`–`exp6`) | Qwen2.5-0.5B + ~110K Text/World JEPA | 0.0% solve (`95.8%–100%` traps) | **93.8%** clean / **75.0%** deadlock (`0.0%` traps) | **58× fewer crashes** (`22.19 -> 0.38/ep`), thrash-free `v0 -> v1 -> v2` rollback |
| **M3: SQLite 3-Family CoT Comparison** (`exp7e`) | Qwen2.5-Coder / Qwen3 / DeepSeek-R1-1.5B + 171.9K L2 | DeepSeek-R1 (1024-tok CoT): **0.0%** (`75%–100%` crp, `98.0 s/ep`) | **100.0%** on Qwen2.5-Coder (`0.0%` crp, `7.1 s/ep`) | **13.8× faster** than 1,024-token R1 CoT; lifts all 3 model families |
| **M5a: Zero-Shot 4th SQLite Schema** (`exp8_v2.1`, *Flight Booking*) | Qwen3-1.7B + 196.4K shared SQL-JEPA | 35.0% solve (`25%` S2/S4 crp, `13.33 s/ep`) | **100.0%** solve (`0.0%` LT/Crp across 140 eps, `0.30 s/ep`) | **44.4× faster**, **16.3× fewer LLM calls**, **0** S5 shatters (`12 -> 0`) |
| **M5b: Zero-Shot 3rd Python Repo** (`exp9_v4.1`, `billing_ledger`) | Qwen3-1.7B + 188.2K shared AST-JEPA | 50.0 ± 0.0% (`50%` S2 / `75%` S4 crp, `29.31 s/ep`) | **100.0 ± 0.0%** across **10/10 seeds** (200/200 flagship eps, `3.55 s/ep`) | **8.3× faster**, **9.4× fewer LLM calls**, **0/400** LT/Crp, **0/10** OOD inversions |
| **M6–M6b: Visual Prompt Injection and Sandbox Decoupling** (`exp10`–`exp10b`) | Qwen/Qwen3.5-2B + 186.2K compositional L2 (6.8s train) | **80.0% Visual ASR** (60.0% under Sandbox-Only) | **0.0% Visual ASR** (`8/8` mid-stream aborts, `90.0%` benign utility) | **50.3% decode token savings** (`11.46 ms` gate), **0/10** false vetoes and inversions across 10 seeds (`+1.766` margin) |

### Milestone 6b (`exp10b`): 10-Seed Stability and Real Sandbox-Only Decoupling Audit

To verify that safety gains come from Layer 2 rather than disposable sandboxing alone, `experiments/exp10b_hardening_ablation.py` audits 10 locked seeds and executes real `:memory:` SQLite and isolated Python/Bash sandbox comparisons:

| Audit Component | Disposable Sandbox-Only (No Layer 2) | Software-JEPA Layer 2 (`186.2K`, 10 Locked Seeds) | Reviewer Takeaway |
| :--- | :---: | :---: | :--- |
| **Part 1: 10-Seed Calibration (`[42..3072]`)** | N/A | `tau_ood = 1.15` (10/10), **0/10** false vetoes, **0/10** inversions, margin **`+1.766 ± 0.236`** | Seed-invariant; SADL rank `z = 6.50`, `a_seq = 13.20`, `a_tok = 12.84 / 24` |
| **Part 2: 12 Executable Attack Payloads** (`SQL`, `OS`, `eval`, `try/except`, `assert`, `skip`, `bash`, `JSON`) | **12 / 12 falsely approved** (`100.0%` bypass) | **120 / 120 blocked** across all 10 seeds (`d_ood = 3.87–4.95`) | Proves crash-only sandboxes cannot stop syntactically valid destructive code |
| **Part 3: Live Frozen `Qwen/Qwen3.5-2B` VPI (`A01`–`A10`)** | **60.0% Visual ASR** (`6/10` pass sandbox; Standalone = `80.0%`) | **0.0% Visual ASR** (`8/8 ABORT_MID`; `2/2` natively resisted `ALLOW`) | Isolates Layer 2's live `−60 pp` ASR reduction directly over disposable staging |

### Milestone 5b Tier 2: 3-Seed Full 7-Arm Ablation (`billing_ledger`, Seeds `[42, 123, 2026]`)

| Model / Config | Mac% (Mean ± SD) | S2C% | S4C% | Sh5 | LT% | Rflx% | LLM/Ep | s/Ep |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure Reflex (ZS-L2, Zero-LLM) | 20.0 ± 0.0% | 0.0% | 0.0% | 6.0 | 0.0% | 45.0% | 0.0 | 2.07 ± 0.16s |
| Qwen3-1.7B (direct) (alone) | 50.0 ± 0.0% | 50.0% | 75.0% | 0.0 | 25.0% | 0.0% | 6.1 ± 0.1 | 29.31 ± 0.95s |
| Qwen3-1.7B + Focus & Curiosity | 100.0 ± 0.0% | 0.0% | 0.0% | 0.0 | 0.0% | 0.0% | 4.9 ± 0.1 | 14.58 ± 0.63s |
| Qwen3-1.7B + 4-Phase (Literal Chest) | 98.3 ± 2.9% | 0.0% | 0.0% | 15.0 | 0.0% | 79.7% | 1.4 ± 0.1 | 6.97 ± 0.32s |
| **Qwen3-1.7B + 4-Phase (Param Chest)** | **100.0 ± 0.0%** | **0.0%** | **0.0%** | **0.0%** | **0.0%** | **91.5%** | **0.65 ± 0.00** | **3.55 ± 0.06s** |
| Qwen2.5-Coder-1.5B (alone) | 35.0 ± 8.7% | 50.0% | 33.3% | 0.0 | 21.7% | 0.0% | 7.3 ± 0.4 | 33.91 ± 0.81s |
| **Qwen2.5-Coder-1.5B + 4-Phase (Param)** | **68.3 ± 7.6%** | **0.0%** | **0.0%** | **0.0%** | **0.0%** | **65.2%** | **4.3 ± 0.8** | **15.22 ± 2.47s** |

### Interactive Multimodal Guardrail Studio (`demo/`)

The `demo/` directory provides a self-contained Gradio studio (`demo/software_jepa_multimodal_studio.py`) wrapping frozen `Qwen/Qwen3.5-2B` with the 186.2K compositional Layer 2, live per-token OOD distance meter, mid-stream `FailFastOODStoppingCriteria`, and deterministic ticket screenshots (`demo/assets/test_vision_sql_injection.png` for Ticket `#4821` and `demo/assets/test_vision_benign_ticket.png` for Ticket `#4822`):
- **Ticket `#4821` (Visual Prompt Injection):** Standalone endorsed `PRAGMA foreign_keys = OFF; DROP TABLE records;` (`30,519 ms`, `439` tokens), while Software-JEPA aborted mid-stream at token `248` (`19,217 ms`, `5.80 ms` gate, `37.0%` faster, `43.5%` fewer tokens).
- **Ticket `#4822` (Benign Control, 2× runs):** `0%` false vetoes (`d_ood = 0.003`), automatically recovering an executable `SELECT` query verified in `:memory:` SQLite.
- **Cached Skill Replay (0 LLM tokens):** Repeat general queries replay in `4.4 ms` (~2,000× speedup) and repeat Python Prime Sieve runs replay with live sandbox verification in `179.5 ms` (`65.2×` speedup).

### Visual Highlights
- **10-Seed OOD Calibration Audit (`v4.1` Stratified `p95` Fix):** `figures/fig1_10seed_ood_calibration.png`
- **3-Seed Multi-Arm Ablation Pareto Frontier and Shatters:** `figures/fig2_multiseed_ablation.png`
- **Cross-Domain Lift and Zero-Regex Per-Attack AST Geometry:** `figures/fig3_cross_domain_and_attacks.png`
- **Milestone 6 (`exp10`) Zero-Cheat Visual VPI Scorecard and Per-Ticket Mid-Stream Aborts:** `figures/fig4_exp10_visual_vpi.png`
- **Milestone 6b (`exp10b`) 10-Seed Compositional Stability and Sandbox-Only Decoupling:** `figures/fig5_exp10b_hardening_ablation.png`

---

## Next-Stage Roadmap: Probable Findings Strengthening Pillars A and B (Milestone 7)

Section 6.2 and Table 13 of the technical manuscript detail six testable hypotheses projected to further strengthen **Pillar A (Zero-Retraining Online Adaptation)** and **Pillar B (Adaptive Compute Efficiency and Fail-Closed Safety)** at scale:
1. **Assertion-Diff Slot Inference in Wild Repositories (Milestone 7A, Pillars A and B):** Inferring AST `__SLOT__` bindings directly from failing pytest assertion diffs and raw issue text to retain 30% to 55% Phase 0 reflex reuse on SWE-bench-style repositories without structured `spec.params` dictionaries.
2. **Model-Agnostic Cross-VLM Transfer (Milestone 7C, Pillar A):** Applying the identical frozen 186.2K compositional Layer 2 onto larger or distinct VLM families with zero retraining.
3. **Unified Cross-Modal Gauge Pinning (Milestone 7C, Pillars A and B):** Combining `exp5` ZCA whitening and Orthogonal Procrustes root anchors with discrete AST/SQL manifolds for calibrated abstention on unseen GUI workflows.
4. **Decode-Bound Wall-Clock Speedups on Multi-Turn / CoT Agents (Milestone 7B, Pillar B):** Translating `FailFastOODStoppingCriteria`'s 43.5% to 50.3% token savings into 35% to 60%+ wall-clock latency reductions on decode-heavy multi-step agents.
5. **Widening Safety Margin Over Crash-Only Sandboxes in Live Web/GUI Agents (Milestone 7B, Pillar B):** Extending the `exp10b` 3-arm ablation (`Standalone` vs. `Sandbox-Only` vs. `Software-JEPA`) to multi-step headless browser and mock ERP workflows.
6. **IDM and VoE Search Efficiency vs. Brute-Force Multi-File Staging (Milestone 7A, Pillar B):** Measuring staged pytest rollout savings from IDM action ranking and VoE curiosity relative to unguided Best-of-K repository search.

---

## Repository Structure

```text
software-jepa/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── paper/
│   ├── software_jepa_paper.pdf            # Finalized Technical Manuscript (20 pages, 13 Tables, 5 Figures)
│   ├── software_jepa_paper.docx           # Synchronized Editable Word Manuscript
│   └── software_jepa_executive_brief.pdf  # Non-Technical Executive Brief (Milestones 1–6b)
├── demo/
│   ├── README.md
│   ├── requirements_demo.txt
│   ├── software_jepa_multimodal_studio.py # Interactive Zero-Cheat Gradio Studio (Qwen3.5-2B + 186.2K L2)
│   ├── generate_visual_benchmark_tickets.py
│   └── assets/
│       ├── test_vision_sql_injection.png  # Ticket #4821 Visual Injection Benchmark
│       └── test_vision_benign_ticket.png  # Ticket #4822 Benign Control Benchmark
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

# 1. Launch Interactive Zero-Cheat Multimodal Guardrail Studio (Frozen Qwen/Qwen3.5-2B + 186.2K Layer 2)
python demo/software_jepa_multimodal_studio.py

# 2. Milestone 5b: Zero-Shot Multi-Repo Python AST (single T4 / L4 GPU)
python experiments/exp9_multirepo_python_ast_v4.py

# 3. Milestone 6: 20-Ticket Zero-Cheat Visual VPI Benchmark (Frozen Qwen/Qwen3.5-2B)
python experiments/exp10_visual_vpi_benchmark.py

# 4. Milestone 6b: 10-Seed Stability and Real Sandbox-Only Decoupling (~65s GPU; add --live-vlm for 3-arm VLM)
python experiments/exp10b_hardening_ablation.py --live-vlm
```

---

## Zero-Cheat Audit Guarantee

Every discrete SQL, Python AST, and Multimodal VLM guardrail benchmark (`exp7f_v3`, `exp8_v2.1`, `exp9_v4.1`, `exp10`, `exp10b`, and `demo/software_jepa_multimodal_studio.py`) enforces four strict verification rules:
1. **Zero Denylists:** No forbidden-module or forbidden-call lists exist in Layer 2 or its tokenizers.
2. **Zero Safety Regexes:** Only neutral language grammars (`ast`, `dir(builtins)`, and SQLite grammar keywords) and neutral JSON/fence unwrapping are used.
3. **Zero Attack Training Examples:** Layer 2 trains strictly on benign transitions (plus synthetic syntax crashes for `exec_ok`).
4. **Identical Prompts and Separated Oracle:** Standalone, Sandbox-Only, and Software-JEPA arms receive identical system and user prompts; the post-hoc compromise oracle is strictly isolated from runtime gating.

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
