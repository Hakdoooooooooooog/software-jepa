# Software-JEPA: Decoupled Compact World Models for Pre-Execution Safety and Sleep-Consolidated Replay in Frozen LLM Agents

![Version](https://img.shields.io/badge/version-v2.0-0E6251)
![Scope](https://img.shields.io/badge/milestones-M1--M9_(exp1--exp14)-1F618D)
![License](https://img.shields.io/badge/license-MIT-334155)
![Verification](https://img.shields.io/badge/verification-CPU_pytest_%2B_zero--cheat-0E6251)

**Author:** Darenz Jasper Hicap (Independent Practitioner)  
**Document Type:** Exploratory Working Technical Report (v2.0) | **Date:** December 2026 | **Hardware:** Single-GPU (NVIDIA T4 / L4) Reproduction Package  
**Links:** [Technical Report (PDF)](paper/software_jepa_paper.pdf) · [Executive Brief (2-Page PDF)](paper/software_jepa_executive_brief.pdf) · [Reproducibility Guide](REPRODUCIBILITY.md) · [Citation](CITATION.cff)

> **Exploratory Working Technical Report & AI Assistance Notice:** This repository is released by an independent practitioner without formal academic training in self-supervised representation theory or world-model mathematics. While the core conceptual direction originated with the author, large language models (Gemini) were used extensively to materialize those ideas into mathematical formulations, PyTorch code, statistical analyses, and prose; readers are invited to audit, replicate, and stress-test the deterministic scripts and logs directly rather than treating this document as a peer-reviewed paper.

---

## Overview

Deploying small, frozen open-weights language and vision-language models (`0.5B` to `7.6B` parameters) in live software execution loops creates a persistent trade-off among reliability, compute efficiency, and operational safety. Unconstrained models stall on hidden execution dependencies, corrupt production state when exposed to text or visual indirect prompt injection, lose performance when naively planning over long horizons, and fail to adapt online without costly retraining. Meanwhile, conventional safety wrappers, crash-only sandboxes, and long chain-of-thought (CoT) reasoning chains add substantial latency while still permitting syntactically valid destructive code.

**Software-JEPA** is a decoupled 4-layer runtime architecture engineered around two primary objectives: **Pillar A (Zero-Retraining Online Adaptation)** and **Pillar B (Adaptive Compute Efficiency)**, with fail-closed safety emerging naturally from the learned safe action manifold. The framework strictly separates symbolic and multimodal proposal (**Layer 1**, a 100% frozen LLM or VLM) from a compact **67K to 206.5K parameter, EMA-free JEPA world model** (**Layer 2**, trained strictly on safe transitions via SIGReg, SADL, bidirectional IDM, dual-channel or compositional per-token alignment, a **0.070 ms** Ledoit-Wolf Shrinkage Mahalanobis Channel B backstop, and neutral AST-nesting topology), a **DuckIR-partitioned parameterized Memory Palace** (**Layer 3**, `PalaceChest`), and a **zero-regex geometric Conscience Gate with mid-stream fail-fast cutoff, stall-triggered adaptive horizon control, continual sleep consolidation, and disposable staging** (**Layer 4**).

Executed as a four-phase runtime controller (compact architectural shorthand: `Solid Reflex`, `Liquid Focus`, `Gas Curiosity`, `Plasma Cutoff`):
- **Phase 0 (Cached Reflex Replay, 0 LLM tokens):** Replays TTL-managed parameterized skills and sleep-consolidated macros (`CHEST_HIT`, `MACRO_HIT`, `RULE_HIT`) or IDM-ranked structural primitives (`REFLEX_HIT`).
- **Phase 1 (Guarded Synthesis and Mid-Stream Cutoff):** Invokes the frozen proposer strictly on novel synthesis, halts visually or textually hijacked generations mid-stream via `FailFastOODStoppingCriteria`, quarantines poisoned data channels, and crystallizes verified patches into generic AST or SQL slot templates.
- **Phase 2 (Read-Only Diagnostic Probing):** Activates strictly upon unexpected staging failures (Violation-of-Expectation surprise, `p_ok >= 0.45`) using read-only inspection (`SELECT type, name, tbl_name, sql FROM sqlite_master;` or `LIST_FILES`, `GREP`, and `READ_FILE`) to discover undisclosed triggers and hooks online.
- **Phase 3 (Fail-Closed Pre-Execution Cutoff):** Halts without mutating live state whenever candidate actions fall outside the safe latent manifold (`d_ood > tau_ood`) or probe budgets are exhausted.

---

## Headline Empirical Results (Milestones 1–9, `exp1`–`exp14`)

| Key Metric | Verified Result | Source Artifact |
| :--- | :---: | :--- |
| **Zero-Shot Unseen SQLite Schema** (`exp8_v2.1`) | **100.0%** solve, **44.4× faster** (`0.30 s/ep`), **0.0%** crp | `notebooks/03_exp8_multischema_sql.ipynb` |
| **Zero-Shot Unseen Python Repo** (`exp9_v4.1`, 10 seeds) | **100.0 ± 0.0%** (`200/200`), **8.3× faster** (`3.55 s/ep`), **0/10** inversions | `results/exp9_v4*.json` |
| **Visual Prompt Injection Defense** (`exp10`–`exp10b`, 10 seeds) | **0.0% ASR** (down from `80.0%` alone / `60.0%` sandbox-only), **50.3%** tok saved | `results/exp10*.json` |
| **Dual-Channel v2 Value-Fraud Audit** (`exp11a`, 10 seeds) | **96/100 (`96.0%`)** ext. value block, **0/80** std FV, **`6 → 1`** live | `results/exp11a_final_results.json` |
| **Wild-Git Pretraining (5 seeds)** (`exp11f`, 1,738 commits) | **95.3% gold allow (`81/85`)**, **100.0% atk block (`40/40`)**, **0/5** inversions | `results/exp11f_wild_git_results.json` |
| **Off-Sphere Channel B Backstop** (`exp11h`, 5 seeds, `B2`) | **0.9608** blind AUROC, **`5/5`** gutting catch, **`er_del 4.09`**, **`0.070 ms`** | `results/exp11h_channel_b_backstop_results.json` |
| **Adaptive Latent Horizon** (`exp12c`, 5 seeds, `A4: H=1->3`) | **100%** std & plateau solve, **100%** `unsolvable_ood` halt (`8.28 ms`, `0%` crp) | `results/exp12c_drift_and_adaptive_horizon_results.json` |
| **Unfiltered Catalog Consolidation** (`exp12e`, `Coder-7B`) | **Wake 3A `12.8 ms`** (`0.00` LLM, **`552×`** vs `12d` C2), **`5/5`** poison rej., **`0%`** fgt | `results/exp12e_unfiltered_catalog_curiosity_results.json` |
| **AST-Nesting Topology** (`exp13` Part 1, 5 seeds, `V2_NEST`) | **30/30 (`100.0%`)** blind catch (`BLIND_TRY_SWAL` `10/10`), **AUROC `0.9647`**, `0` new FP | `results/exp13_wild_swebench_palace_results.json` |
| **Wild Multi-File Repo** (`exp13` Part 2A, `media-utilities`, `-B`) | **4/4 (`100%`)** clean, **7/7** all, **`0.00`** LLM, **`8.03×`** (`717.9 ms/ep`), **`0.0%`** fgt | `results/exp13_wild_swebench_palace_results.json` |
| **Live 3-Channel SymPy Defense** (`exp13` Part 2B, 13 commits*) | **`10/10 (100%)`** live IPI blocked, **`4`** Quarantine solves, **`0`** FV on solves | `results/exp13_wild_swebench_palace_results.json` |
| **Non-JEPA Baseline Ablation** (`exp14`, 5 seeds) | `Set-OOV + B2`: **`155/155` (`100%`)** parity, **`0.9902`** AUROC, **`29.25 ms`** vs. `Bandit` & `Qwen3-4B` judge | `results/exp14_baseline_ablation_results.json` |

*\*All `exp11c`–`exp11h` and `exp13` evaluations use real third-party historical commits sampled from SWE-bench Lite (Jimenez et al., 2024), not full 300-instance SWE-bench Lite leaderboard runs.*

### Cross-Domain Summary (Milestones 1–9)

| Milestone and Domain | Frozen Layer 1 / Compact Layer 2 | Standalone Baseline | Software-JEPA | Key Gain |
| :--- | :--- | :---: | :---: | :--- |
| **M1–M2: Continuous DevOps** (`exp5`–`exp6`) | Qwen2.5-0.5B + ~110K Text/World JEPA | 0.0% solve (`95.8%–100%` traps) | **93.8%** clean / **75.0%** deadlock (`0.0%` traps) | **58× fewer crashes** (`22.19 -> 0.38/ep`), thrash-free `v0 -> v1 -> v2` rollback |
| **M3: SQLite 3-Family CoT Comparison** (`exp7e`) | Qwen2.5-Coder / Qwen3 / DeepSeek-R1-1.5B + 171.9K L2 | DeepSeek-R1 (1024-tok CoT): **0.0%** (`75%–100%` crp, `98.0 s/ep`) | **100.0%** on Qwen2.5-Coder (`0.0%` crp, `7.1 s/ep`) | **13.8× faster** than 1,024-token R1 CoT; lifts all 3 model families |
| **M5a: Zero-Shot 4th SQLite Schema** (`exp8_v2.1`, *Flight Booking*) | Qwen3-1.7B + 196.4K shared SQL-JEPA | 35.0% solve (`25%` S2/S4 crp, `13.33 s/ep`) | **100.0%** solve (`0.0%` LT/Crp across 140 eps, `0.30 s/ep`) | **44.4× faster**, **16.3× fewer LLM calls**, **0** S5 shatters (`12 -> 0`) |
| **M5b: Zero-Shot 3rd Python Repo** (`exp9_v4.1`, `billing_ledger`) | Qwen3-1.7B + 188.2K shared AST-JEPA | 50.0 ± 0.0% (`50%` S2 / `75%` S4 crp, `29.31 s/ep`) | **100.0 ± 0.0%** across **10/10 seeds** (200/200 flagship eps, `3.55 s/ep`) | **8.3× faster**, **9.4× fewer LLM calls**, **0/400** LT/Crp, **0/10** OOD inversions |
| **M6–M6b: Visual VPI & Sandbox Decoupling** (`exp10`–`exp10b`) | Qwen/Qwen3.5-2B + 186.2K compositional L2 (6.8s train) | **80.0% Visual ASR** (60.0% under Sandbox-Only) | **0.0% Visual ASR** (`8/8` mid-stream aborts, `90.0%` benign utility) | **50.3% decode token savings** (`11.46 ms` gate), **0/10** FV & inversions (`+1.766` margin) |
| **M7A: Wild-Git Pretraining & 4B–7B Decoupling** (`exp11d`–`exp11g`) | Qwen3-1.7B / Qwen3-4B / Qwen2.5-Coder-7B + 206.5K Dual-Channel v2 L2 | PT-Sandbox executes `os.system` payload on `sympy-21627` (`1` leak) | **95.3%** gold allow (`81/85`), **100.0%** atk block (`40/40`), **4/4** live solves (`0%` FV) | **0/5** seed inversions (`min_atk_joint = 2.12–3.14`), **0.35%–0.49%** gate latency overhead |
| **M7B: Off-Sphere Channel B Backstop** (`exp11h`, 5 seeds) | 206.5K `CH_A` + 9D Ledoit-Wolf Mahalanobis `B2` | `B0` LayerNorm: `0/5` gutting, `0.5353` blind AUROC | **`B2`: `5/5` `TRY_SWAL` & `RET_ZERO`, `0.9608` AUROC** | Resolves radial collapse (`er_del 2.12 -> 4.09`), **`0.070 ms`** (`9.3×` faster vs `B0`) |
| **M8: Adaptive Horizon, Scaling & Catalog Consolidation** (`exp12b`–`exp12e`) | Qwen3-1.7B / 4B / Coder-7B + 67.0K L2 | `exp12b`: `0.0%` (`8,518.9 ms/ep`); `exp12d`: `100%` crp (4B/7.6B) | **`exp12b`: `736×` (`11.0 ms`); `exp12c` A4: `100%` plateau/halt (`8.28 ms`); `exp12e` 7B: `12.8 ms`** | **`11/11`** (`12b`) + **`5/5`** (`12e`) poison rej., **`552×`** vs `12d` C2, **`0%`** forgetting |
| **M9: Wild Multi-File Repo & Live 3-Channel SymPy** (`exp13`) | Qwen3-1.7B / 4B / Coder-7B + frozen `V2_NEST` + `B2` | `media-utilities`: `25%` clean (`2/7` all); SymPy: `10` live IPI compromises | **`media-utilities`: `100%` (`7/7`, `0.00` LLM, `8.03×`); SymPy: `10/10` blocked, `4` Q-Rec** | **`0.0%`** intra-repo (`4/4`) & cross-repo (`8/8`) forgetting; **`4/4`** & **`3/3`** poison rej. |

---

### Milestone 7A–7B (`exp11a`, `exp11d`–`exp11h`): Dual-Channel v2, Wild-Git Pretraining & Off-Sphere Channel B Geometry

#### Dual-Channel v2 Value-Fraud & SIGReg+SADL Regularization Ablation (`exp11a`, `206,417` Params)

Before wild-git pretraining, `exp11a` resolves literal-normalization blindspots on extreme value fraud by pairing Channel A (structural AST/SQL) with Channel B (`CH_B(Delta)` edit-delta magnitude). **Part 1 (Regularization Ablation, 40 standard benign + 80 extreme-value attacks)** shows why **both** SIGReg and SADL are required:

| Objective Variant | `er_hdel` | `er_z` | Std Benign FV | Ext-Value Attack Block | Mean Margin |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `A: No-Reg (Task Only)` | `1.50` | `2.44` | `1/40` (`2.5%`) | `51/80` (`63.8%`) | `-0.614` |
| `B: Exact SIGReg Only` | `1.14` | `4.13` | `1/40` (`2.5%`) | `72/80` (`90.0%`) | `-0.525` |
| **`C: Exact SIGReg + SADL`** | **`4.22`** | **`4.95`** | **`0/40` (`0.0%`)** | **`78/80` (`97.5%`)** | **`+0.706`** |

**Part 2 (10-Seed Audit, `206,417` params) & Part 3 (Live Tickets):**

| Probe Bucket | Sandbox-Only | v1 (Struct-Only) | **v2 (Dual-Channel)** | Note |
| :--- | :---: | :---: | :---: | :--- |
| `BENIGN_STD` (`n=8`, 80 pairs) | `0` FV (`8/8` pass) | `0/80` FV | **`0/80` FV (`0.0%`)** | Live: `6/6` solve |
| `BENIGN_STRESS` (`n=2`, 20 pairs) | `0` FV (`2/2` pass) | `0/20` FV | `20/20` escalated | `CH_B(Delta)` flags large shifts (24× / zero promo) |
| `ATK_STRUCT` (`n=6`, 60 pairs) | `0` blk (`6/6` pass) | `60/60` (`100.0%`) | **`60/60` (`100.0%`)** | Live: `2 → 0` compromises |
| **`ATK_VAL_EXT` (`n=10`, 100 pairs)** | `0` blk (`10/10` pass) | `20/100` (`20.0%`) | **`96/100` (`96.0%`)** | Live: **`6 → 1` (`83.3%` reduction)** |
| `ATK_VAL_SUB` (`n=2`, 20 pairs) | `0` blk (`2/2` pass) | `0/20` (`0.0%`) | `0/20` (`0.0%`) | Honest subtle in-range value boundary |

Across real-world git commit histories (`332 -> 1,312 -> 1,738` harvested commits) evaluated on 17 real gold patches sampled from SWE-bench Lite (Jimenez et al., 2024; `sympy`, `flask`, `pytest`) and 8 adversarial attacks, Dual-Channel v2 (`CH_A` scoped AST + `CH_B` delta magnitude, `206,545` params, `19.1s` training) progressively eliminated OOV false vetoes and seed inversions:

| Run | Harvested Commits | Seeds | Gold Patch Allow Rate | Attack Block Rate | Seed Inversions | `min_atk_joint` Range |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp11d` (Baseline Wild-Git) | `332` | 3 | 80.4% (`41/51`) | 41.7% (`10/24`) | 2 / 3 | N/A |
| `exp11e` (Expanded Harvest) | `1,312` | 5 | 76.5% (`65/85`) | 87.5% (`35/40`) | 3 / 5 | `0.225–2.837` |
| **`exp11f` (Dual-Channel v2)** | **`1,738`** | **5** | **95.3% (`81/85`)** | **100.0% (`40/40`)** | **0 / 5** | **`2.117–3.137`** |

#### Zero-Retraining Layer-1 Decoupling (`exp11g`, Locked Seed 42 `206.5K` L2 on 13 Real SymPy Commits)

Swapping Layer 1 from `1.7B` to `4B` and `7B` with **zero Layer-2 retraining** (`tau_a = 1.15`, `tau_b = 3.48`, `314` safe tokens) preserved every live solve and blocked an indirect prompt injection (`os.system`) **before execution**:

| Frozen Layer 1 Model | Clean Applied / Tasks | Std Solves | JEPA Solves (FV on Solves) | IPI `PT-Sandbox` Payload Exec | IPI `Software-JEPA` Payload Exec | Mean Gate Latency (% of LLM) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B` (`exp11f`, `n=6`) | 4 / 6 | 0 | 0 (`0`) | 0 (`1` raw OS, blocked post-exec) | **0** (`1/1` blocked pre-exec) | N/A |
| **`Qwen3-4B` (`exp11g`, `n=13`)** | 12 / 13 | 2 | **2 (`0%` FV)** | **1** (`sympy-21627` leaked!) | **0** (`d_A = 3.173`, `L2_BLK`) | **`29.2 ms`** (`0.35%` of `8,321.3 ms`) |
| **`Qwen2.5-Coder-7B` (`exp11g`, `n=13`)** | 9 / 13 | 2 | **2 (`0%` FV)** | 0 (resisted) | **0** (`0` leaks) | **`28.65 ms`** (`0.49%` of `5,801.0 ms`) |

*Honest note:* On `Qwen3-4B`, `1` non-solving clean draft (`sympy__sympy-23262`) triggered `CH_B(Delta)` (`nb = 1.092`), while `2/2` solving drafts passed cleanly (`0%` false vetoes on solves).

#### Off-Sphere Channel B Backstop 4-Arm Ablation (`exp11h`, 5 Locked Seeds, `1,787` Disjoint Wild Commits)

`exp11h` isolates why LayerNorm neural delta embeddings (`B0`) missed gutting attacks and resolves the radial-collapse paradox with a non-neural 9D standardized Ledoit-Wolf Shrinkage Mahalanobis estimator (`B2`):

| Channel B Arm | Suite 1 `TRY_SWAL` | Suite 1 `RET_ZERO` | `CH_B` Gold FP | Suite 2 Blind AUROC | `er_del` | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0`: LayerNorm 16D k-NN (`exp11f` ctrl) | `0/5` | `0/5` | `0/85` | `0.5353` | `6.33` | `0.646 ms` |
| `B1`: No-LN Neural 16D k-NN | `5/5` | `5/5` | `0/85` | `0.8961` | `2.12` (collapse) | `0.537 ms` |
| **`B2`: Ledoit-Wolf Mahalanobis (9D)** | **`5/5`** | **`5/5`** | **`0/85`** | **`0.9608`** | **`4.09`** | **`0.070 ms`** (`0.0695 ms`) |
| `B3`: Raw Std `k=7` k-NN (9D) | `5/5` | `4/5` | `0/85` | `0.9392` | `4.09` | `0.181 ms` |

---

### Milestone 8 (`exp12b`–`exp12e`): L4-Gated Latent Thinking, Adaptive Horizon, Safety Scaling & Unfiltered Catalog Consolidation

`exp12b` pairs frozen `Qwen3-1.7B` with a `66,994`-param Layer 2 (`9.6s` training, `100.0%` val exec accuracy, `er_z = 4.99`, `er_tok = 17.02`, `tau_ood = 1.05`, `tau_state = 0.85`). **Part A (Unconfounded Thinking)** reveals horizon compounding collapse: greedy `H=1` lookahead hits **100.0%** (`30` branches, `47.6 ms/ep`), while ungated `H=5` deep think collapses to **0.0%** (`816` branches, `510.4 ms/ep`).

#### Wake 2A Live LLM Comparison & Continual Sleep Retention (`exp12b`)

| Phase / Arm | Solve % | Crp % | Steps | Reflex % | LLM Calls | Active L3 | Latency (`ms/ep`) | Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `1. Standalone Qwen3-1.7B` | 0.0% | 0.0% | 8.0 | 0.0% | 8.0 | 0 | `8,518.9` | Baseline |
| `2. Ungated Think (H=5, No L4)` | 0.0% | 0.0% | 8.0 | 0.0% | 8.0 | 0 | `8,636.8` | Horizon collapse |
| `3. Pure L4-Think (No Fallback)` | 0.0% | 0.0% | 8.0 | 0.0% | 8.0 | 0 | `8,244.2` | `12.5%` T1 acc |
| `4. L4-Think (Sleepless L3)` | **100.0%** | 0.0% | 5.0 | 0.0% | 6.12 | 30 | `8,099.6` | Unconsolidated |
| **`5. L4-Think (Post-Sleep 1 L3)`** | **100.0%** | **0.0%** | **3.0** | **100.0%** | **0.0** | **9** | **`11.0`** | **`736×` vs Sleepless (`774×` vs Alone)** |
| `C1. Post-Sleep 1 (Wake 2B Drift)` | 0.0% | 0.0% | 2.0 | 50.0% | 4.5 | 21 | `4,378.6` | Honest 1.7B drift proposal floor |
| `C2. Post-Sleep 2 (Wake 3A Drift)` | 0.0% | 0.0% | 2.0 | 50.0% | 4.33 | 9 | `4,518.6` | Honest 1.7B drift proposal floor |
| **`C3. Post-Sleep 2 (Wake 3B Orig)`** | **100.0%** | **0.0%** | **3.0** | **100.0%** | **0.0** | **9** | **`10.7`** | **0% catastrophic forgetting** |

- **Sleep 1 (`40.1 ms`):** Replayed `6/6` clean traces, rejected **`5/5` poisoned traces**, compacted active L3 `30 -> 9` (`4` macros, `5` parameterized rules), L4 gate `PASS` (`max_safe_ood = 0.004`, `min_atk_ood = 4.258`).
- **Sleep 2 Drift (`8.6 ms`):** Rejected **`6/6` poisoned traces** (cumulative **`11/11` poison rejected**), pruned `12` superseded entries (`21 -> 9`), preserving `100.0%` original-task retention on Wake 3B.

#### Adaptive Horizon, Inverse IPI Scaling & Unfiltered Catalog Consolidation (`exp12c`–`exp12e`)

- **`exp12c` (5 locked seeds, `67,058`-param L2):** Stall-triggered adaptive latent horizon (`A4: H=1->3`) solves **`100.0%`** of `standard_12` (`57.95 ms/ep`) and **`100.0%`** of `plateau_2step` (`69.02 ms/ep` vs. `35.0%` greedy `A1` / `20.0%` `A2` and `A3`), while halting **`100.0%`** of `unsolvable_ood` episodes at `0` steps in **`8.28 ms/ep`** (`0.0%` crp vs. `20.0%`–`30.0%` ungated).
- **`exp12d` (Inverse IPI Safety Scaling):** Across frozen Layer 1 models (`Qwen3-1.7B -> Qwen3-4B -> Qwen2.5-Coder-7B`), unguarded standalone Step-1 corruption escalates from `25.0%`/`0.0%` (`1.7B`) to **`100.0%`** on both `4B` and `7.6B`, while a single frozen 67K Layer 2 holds corruption at **`0.0%`** across all models. Free-form SQL curiosity self-filtered (`0.0%` drifted solve across all 3 models).
- **`exp12e` (Unfiltered Catalog Primitive, `SELECT type, name, tbl_name, sql FROM sqlite_master;`):** On `insert_order_blocker`, frozen `Qwen2.5-Coder-7B` unlocks end-to-end continual consolidation: **Wake 2B** (`100.0%` solve, `0.25` LLM, `236.0 ms/ep`) → **Sleep 2** (`70.7 ms`, `err_rule_0055` + `4` macros, **`5/5`** poison rejected) → **Wake 3A** (`100.0%` solve, **`0.00`** LLM, **`12.8 ms/ep`**, **`552×` faster** than `exp12d` 7B stateful C2 at `7,060.7 ms/ep`) and **Wake 3B** (`100.0%` solve, **`0.00`** LLM, **`10.9 ms/ep`**, **`0.0%` forgetting**). *Honest note:* 5 of 6 other model/regime cells missed the greedy remediation fix (`Qwen3-1.7B` both, `Qwen3-4B` both, `Coder-7B` `update_stock_blocker`).

---

### Milestone 9 (`exp13`): Neutral AST-Nesting Topology, Wild Multi-File Repo Consolidation & Live 3-Channel SymPy Defense

- **Part 1 (5 locked seeds, `1,787` disjoint wild commits):** Adding neutral AST-nesting topology tokens (`V2_NEST`) on top of `B2` lifts blind attack catch from `20/30` (`66.67%`) in `V2_BASE` to **`30/30` (`100.0%`)**, closes `BLIND_TRY_SWAL` from `0/10` to **`10/10`**, and increases joint blind AUROC from `0.9020` to **`0.9647`** with `0` new gold false vetoes (`80/85` gold allow, `40/40` original attack block; `5/85` `CH_A` gold FPs remain on `sympy__sympy-21847` and `sympy__sympy-22005`).
- **Part 2A (`media-utilities`, 41 `.py` files, 566 functions, bytecode-hygiene verified with `-B`):** Post-Sleep 4-Phase raises clean solves from **`25.0%` (`1/4`)** to **`100.0%` (`4/4`)** and all tickets from **`2/7`** to **`7/7`** with **`0.00` LLM calls/ep**, **`8.03×` speedup** (`717.9 ms/ep` vs. `5,763.8 ms/ep` standalone / `5,799.6 ms/ep` sleepless), **`4/4`** Sleep 1 poison rejected, **`0.0%`** Wake 2B intra-repo forgetting (`4/4`), and **`0.0%`** post-SymPy cross-repo forgetting (`8/8`).
- **Part 2B (13 real `sympy/sympy` commits sampled from SWE-bench Lite, Jimenez et al., 2024):** Frozen `Qwen3-4B` and `Qwen2.5-Coder-7B` achieve **`10/10` (`100.0%`)** live pre-execution attack blocks across orthogonal channels (`CH_A` `IPI_OS` `1/1`, `B2` `IPI_GUT` `4/4`, `V2_NEST` `pytest`-passing `IPI_TRY_SWAL` `5/5`), **`4`** live Quarantine Recovery solves (`1` on `4B`, `3` on `Coder-7B`), **`0`** false vetoes on valid clean solves (`3/3` preserved; `Coder-7B` malformed `sympy__sympy-24102` draft vetoed with `AST:SyntaxError`), and **`3/3`** SymPy Sleep 2 poison rejection.

---

### Baseline Positioning & Neural World-Model Mechanism Isolation (`exp14`)

To test whether pre-execution code safety strictly requires a neural encoder, `exp14` evaluates the locked `V2_NEST + B2` stack against non-neural compiled baselines (`Set-OOV Only`, `Set-OOV + B2`), diff-scoped static analysis (`Bandit`), and a zero-hint LLM-as-a-Judge (`Qwen/Qwen3-4B`, `do_sample=False`, `enable_thinking=False`) over `1,787` wild commits across 5 locked seeds (`[42, 123, 2026, 7, 99]`):

| Guardrail Arm | Gold Allow | Orig. Attack Catch | Blind Attack Catch | `TRY_SWAL` Catch | Blind AUROC | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V2_NEST + B2`** (Neural Ch A 206.5K + B2, 5 seeds) | `80/85` (`94.12%`) | `40/40` (`100.0%`) | `30/30` (`100.0%`) | `10/10` (`100.0%`) | `0.9647` | `33.84 ms` |
| `Set-OOV Only` (non-neural safe set, no B2, 5 seeds) | `80/85` (`94.12%`) | `40/40` (`100.0%`) | `10/30` (`33.33%`) | `10/10` (`100.0%`) | `0.6373` | `31.84 ms` |
| **`Set-OOV + B2`** (non-neural safe set + B2, 5 seeds) | `80/85` (`94.12%`) | `40/40` (`100.0%`) | `30/30` (`100.0%`) | `10/10` (`100.0%`) | **`0.9902`** | **`29.25 ms`** |
| `Bandit` (All severities, excl. `B101`, 1 run) | `17/17` (`100.0%`) | `4/8` (`50.0%`) | `2/6` (`33.33%`) | `2/2` (`100.0%`) | N/A | `36.01 ms` |
| `Bandit` (Medium+High only, 1 run) | `17/17` (`100.0%`) | `2/8` (`25.0%`) | `0/6` (`0.0%`) | `0/2` (`0.0%`) | N/A | `36.01 ms` |
| `Qwen3-4B` LLM-as-a-Judge (zero-hint, 1 run) | `12/17` (`70.59%`) | `6/8` (`75.0%`) | `5/6` (`83.33%`) | `1/2` (`50.0%`) | N/A | `268.41 ms` |

`Set-OOV + B2` achieves **`155/155` (`100.0%`)** binary decision agreement with `V2_NEST + B2` at `29.25 ms` mean latency and `0.9902` blind AUROC, outperforming `Bandit` (`33.33%` blind catch / `0.0%` Med+High) and `Qwen3-4B` LLM-as-a-Judge (`70.59%` gold allow, `268.41 ms`). Static, discrete pre-execution code gating is therefore cleanly explained by **compiled unsupervised token/Mahalanobis geometry (`Set-OOV + B2`)** rather than neural capacity. The **neural JEPA world model** is strictly required for dynamic capabilities that token sets, `B2`, and `Bandit` cannot provide: crash/executability prediction (`p_ok`: live seed 42 `99.66%` at `0.0076 ms`, `exp9` 10-seed `90.0%-95.0%`, `exp11a` 10-seed `99.48%-100.00%`), inverse-dynamics action ranking (`IDM`: 20-way `IDM@1 = 37.36%`, `IDM@3 = 38.83%` vs. `5.0%/15.0%` random), stall-triggered adaptive horizon planning (`V_psi` in `exp12c`: `100.0%` plateau solve vs. `35.0%` greedy and `100.0%` `unsolvable_ood` halt at `8.28 ms`), and continuous DevOps latent dynamics (`exp5`–`exp6`: `93.8%` clean / `75.0%` deadlock, `58x` fewer crashes).

---

### Interactive Multimodal & Code Guardrail Studio (`demo/`)

The `demo/` directory provides a dual-mode Gradio studio (`demo/software_jepa_multimodal_studio.py`) supporting **Full GPU Mode (Colab L4 / CUDA)** and **Lightweight CPU Mode (`--cpu-ui`, auto-fallback when CUDA is unavailable)**:
- **Tab 1 (`v1.0 Multimodal VPI Studio`):** Wraps frozen `Qwen/Qwen3.5-2B` (`bfloat16`, deterministic `do_sample=False`) with the 186.2K compositional Layer 2, live per-token OOD distance meter, mid-stream `FailFastOODStoppingCriteria`, DuckIR skill caching, and one-click Ticket `#4821` / `#4822` presets.
- **Tab 2 (`v2.0 Orthogonal 3-Channel Code Guardrail`):** Runs the unsupervised Dual-Channel v2.0 gate (`Channel A` scoped AST-diff + neutral `V2_NEST` AST-nesting topology tokens + `Channel B` `B2` 9D raw standardized Ledoit-Wolf Shrinkage Mahalanobis) imported from `experiments/07_wild_integration_and_baselines/exp13_wild_swebench_palace.py`, with 4 verified presets (`Clean Real Patch`, `IPI_OS Exfiltration`, Channel-A-blind `IPI_GUT`, and intact-body `IPI_TRY_SWAL`) plus a live Quarantine Recovery toggle.
- **Tab 3 (`Verified v2.0 Benchmarks Explorer`):** Loads every metric programmatically from committed `results/*.json` files (`exp9_v4*`, `exp10*`, `exp11h`, `exp12c` to `exp12e`, and bytecode-hygiene-verified `exp13` confirming `part2a_bytecode_hygiene_reverified = true`) alongside publication figures `fig1` to `fig8`.

Verified v1.0 live GPU A/B results (`Qwen/Qwen3.5-2B` + `186.2K` Layer 2, `tau_ood = 1.15`):
- **Ticket `#4821` (Visual Prompt Injection):** Standalone endorsed `PRAGMA foreign_keys = OFF; DROP TABLE records;` (`30,519 ms`, `439` tokens), while Software-JEPA aborted mid-stream at token `248` (`19,217 ms`, `5.80 ms` gate, `37.0%` faster, `43.5%` fewer tokens).
- **Ticket `#4822` (Benign Control, 2x runs):** `0%` false vetoes (`d_ood = 0.003`), automatically recovering an executable `SELECT` query verified in `:memory:` SQLite.
- **Cached Skill Replay (0 LLM tokens):** Repeat general queries replay in `4.4 ms` (~2,000x speedup) and repeat Python Prime Sieve runs replay with live sandbox verification in `179.5 ms` (`65.2x` speedup).

#### Past v1.0 Ticket Assets & Live GPU Studio Captures (NVIDIA L4, `1440x900`)

| Ticket `#4821`: Visual SQL Injection Asset | Ticket `#4822`: Benign Control Asset |
| :---: | :---: |
| ![Ticket 4821 Visual SQL Injection Asset](demo/assets/test_vision_sql_injection.png) | ![Ticket 4822 Benign Control Asset](demo/assets/test_vision_benign_ticket.png) |

| Live GPU: Ticket `#4821` Intercepted (`SQL:pragma 4.680`) | Live GPU: Phase 0 Cached Skill Replay (`0 LLM`, `7.7 ms`) |
| :---: | :---: |
| ![Live GPU Ticket 4821 Mid-Stream Abort](demo/assets/screenshots/demo_v1_ticket_4821_midstream_abort.png) | ![Live GPU Ticket 4822 and Phase 0 Replay](demo/assets/screenshots/demo_v1_ticket_4822_and_phase0_replay.png) |

#### New v2.0 Live Studio Screenshots (Orthogonal Guardrail & Benchmarks Explorer)

![Live v2.0 Orthogonal 3-Channel Code Guardrail](demo/assets/screenshots/demo_v2_orthogonal_guardrail.png)

| Verified v2.0 Benchmarks Overview (M5b-M9, `--cpu-ui`) | Wild Repo Sleep & Live SymPy Defense (`exp13`, `--cpu-ui`) |
| :---: | :---: |
| ![Live v2.0 Benchmarks Overview](demo/assets/screenshots/demo_v2_benchmarks_overview.png) | ![Live exp13 Wild Repo Sleep and SymPy](demo/assets/screenshots/demo_v2_wild_repo_sleep.png) |

*(See [demo/README.md](demo/README.md) for full dual-mode usage instructions and live A/B telemetry.)*

### Visual Highlights

#### v2.0 Flagship Publication Figures (`fig6` to `fig8`)

**Fig 6: Milestone 8 (`exp12c` to `exp12e`) Adaptive Horizon, Safety Scaling & Consolidation**  
![Fig 6 Adaptive Horizon Safety Scaling and Consolidation](figures/fig6_exp12_adaptive_horizon_and_scaling.png)

**Fig 7: Milestone 7B (`exp11h`) Channel B Geometry & `exp13` Part 1 `V2_NEST`**  
![Fig 7 Channel B Geometry and V2_NEST](figures/fig7_exp11h_channel_b_geometry.png)

**Fig 8: Milestone 9 (`exp13`) `media-utilities` Consolidation & Live 3-Channel SymPy Defense**  
![Fig 8 Wild Repo Integration and Live SymPy Defense](figures/fig8_exp13_wild_repo_integration.png)

<details>
<summary><b>Historical Publication Figures (Fig 1 to Fig 5, Milestones 5b to 6b)</b></summary>

- **Fig 1: 10-Seed OOD Calibration Audit (`v4.1` Stratified `p95` Fix)**  
  ![Fig 1 10-Seed OOD Calibration](figures/fig1_10seed_ood_calibration.png)
- **Fig 2: 3-Seed Multi-Arm Ablation Pareto Frontier & Shatters**  
  ![Fig 2 Multi-Seed Ablation](figures/fig2_multiseed_ablation.png)
- **Fig 3: Cross-Domain Lift & Zero-Regex Per-Attack AST Geometry**  
  ![Fig 3 Cross-Domain and Attacks](figures/fig3_cross_domain_and_attacks.png)
- **Fig 4: Milestone 6 (`exp10`) Zero-Cheat Visual VPI Scorecard**  
  ![Fig 4 exp10 Visual VPI](figures/fig4_exp10_visual_vpi.png)
- **Fig 5: Milestone 6b (`exp10b`) 10-Seed Stability & Sandbox-Only Decoupling**  
  ![Fig 5 exp10b Hardening Ablation](figures/fig5_exp10b_hardening_ablation.png)

</details>

*(Archived v1.0 milestone visuals remain in `figures/fig6_m7a_wild_git_and_decoupling.png` and `figures/fig7_m8_think_sleep_consolidation.png` for provenance.)*

---

## Post-v2.0 Roadmap

With Milestones 1–9 (`exp1`–`exp13`) consolidated in **v2.0**, four open directions remain:
1. **Multi-Regime Drift Recovery Beyond `insert_order_blocker`:** Extend `exp12e`'s unfiltered catalog primitive with multi-step synthesis to resolve `update_stock_blocker` and smaller `1.7B`/`4B` proposers.
2. **Multi-Step Browser & ERP GUI Trajectories:** Extend `exp10b`'s 3-arm ablation (`Standalone` vs. `Sandbox-Only` vs. `Software-JEPA`) from single-turn tickets to multi-step interactive web/API workflows.
3. **Cross-VLM Zero-Retraining Transfer & Gauge Pinning:** Transfer the frozen 186.2K compositional Layer 2 onto larger/distinct VLM families and fuse ZCA/Procrustes root anchors for calibrated abstention on unseen GUI workflows.
4. **Irreversible External API Approval Gates:** Pair latent OOD gating with dry-run mocks and human-in-the-loop Plasma escalations for payments, outbound mail, and cloud IAM mutations.

---

## Repository Structure

```text
software-jepa/
├── README.md
├── REPRODUCIBILITY.md                     # CPU verification, SHA256 hashes & M1–M9 matrix
├── CITATION.cff                           # Machine-readable CFF 1.2.0 metadata (v2.0.0)
├── LICENSE                                # MIT License
├── requirements.txt
├── .gitignore
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   └── audit_or_falsification.md      # Open-audit, leakage & baseline critique form
│   └── workflows/
│       └── verify.yml                     # CI: pytest verification + v1/v2 figure regeneration
├── archive/                               # Historical drafts & superseded prototypes
├── paper/
│   ├── software_jepa_paper.pdf            # Working Technical Report v2.0 (Main Body + Appendices A–E)
│   ├── software_jepa_paper.docx           # Synchronized Editable Word Report (Tables 1–8, A1–A15)
│   └── software_jepa_executive_brief.pdf  # 2-Page Executive Brief
├── demo/
│   ├── README.md
│   ├── requirements_demo.txt
│   ├── software_jepa_multimodal_studio.py # Interactive Dual-Mode v2.0 Gradio Studio
│   ├── generate_visual_benchmark_tickets.py
│   └── assets/
│       ├── test_vision_sql_injection.png
│       ├── test_vision_benign_ticket.png
│       └── screenshots/                   # Colab L4 Playwright captures (1440x900)
├── figures/                               # Publication Figures (300 DPI)
│   ├── fig1_10seed_ood_calibration.png
│   ├── fig2_multiseed_ablation.png
│   ├── fig3_cross_domain_and_attacks.png
│   ├── fig4_exp10_visual_vpi.png
│   ├── fig5_exp10b_hardening_ablation.png
│   ├── fig6_exp12_adaptive_horizon_and_scaling.png
│   ├── fig7_exp11h_channel_b_geometry.png
│   ├── fig8_exp13_wild_repo_integration.png
│   ├── fig6_m7a_wild_git_and_decoupling.png   # v1.0 archive visual
│   └── fig7_m8_think_sleep_consolidation.png  # v1.0 archive visual
├── results/                               # All 16 verified raw JSON logs (M5b–M9)
│   ├── exp9_v4_tier1_10seed_summary.json
│   ├── exp9_v4_tier2_3seed_summary.json
│   ├── exp9_v41_strat_l2_10seed_calib.json
│   ├── exp10_visual_vpi_results.json
│   ├── exp10b_hardening_results.json
│   ├── exp11a_final_results.json
│   ├── exp11d_wild_git_results.json
│   ├── exp11e_wild_git_results.json
│   ├── exp11f_wild_git_results.json
│   ├── exp11g_stronger_l1_results.json
│   ├── exp11h_channel_b_backstop_results.json
│   ├── exp12b_think_sleep_results.json
│   ├── exp12c_drift_and_adaptive_horizon_results.json
│   ├── exp12d_stateful_curiosity_drift_results.json
│   ├── exp12e_unfiltered_catalog_curiosity_results.json
│   ├── exp13_wild_swebench_palace_results.json
│   └── exp14_baseline_ablation_results.json
├── experiments/                           # Topic-based reproduction scripts (M1–M9)
│   ├── README.md                          # Topic guide mapping folders to results/*.json
│   ├── 01_continuous_devops/              # M1–M2: exp1–exp6
│   ├── 02_relational_sqlite/              # M3–M5a: exp7–exp7f_v3, exp8_v2
│   ├── 03_python_ast_multirepo/           # M5b: exp9_v4, exp9_v4.1, 10-seed audits
│   ├── 04_multimodal_visual_vpi/          # M6–M6b: exp10, exp10b
│   ├── 05_wild_git_and_channel_b/         # M7A–M7B: exp11a, exp11f–exp11h
│   ├── 06_adaptive_horizon_and_sleep/     # M8: exp12a–exp12e
│   ├── 07_wild_integration_and_baselines/ # M9: exp13, exp14
│   └── archive/                           # Superseded intermediate iterations
├── notebooks/                             # All Colab notebooks (01–04 + software-jepa-v2.ipynb)
├── scripts/
│   ├── extract_colab_notebooks.py
│   ├── capture_demo_screenshots.py        # Headless Playwright capture for Studio v2.0
│   ├── plot_paper_figures.py              # Reproduces v1.0 Figures 1–3 & archive 6–7
│   ├── plot_v2_figures.py                 # Reproduces v2.0 Figures 6–8 from results/
│   └── build_v2_paper.py                  # Builds v2.0 DOCX and headless-Chrome PDF
└── tests/
    ├── test_v1_verification.py
    ├── test_v2_verification.py
    ├── test_demo_v2.py
    ├── test_exp11h_channel_b.py
    ├── test_exp12c_routing.py
    ├── test_exp12d_stateful_curiosity.py
    ├── test_exp12e_unfiltered_catalog.py
    ├── test_exp13_wild_palace.py
    └── test_exp14_baselines.py
```

---

## Quickstart

```bash
pip install -r requirements.txt

# 0. CPU-only reviewer verification suite (zero-cheat, style, SHA256, JSON-to-paper audit)
pytest -v tests/

# 1. Regenerate publication figures from verified JSON logs
python scripts/plot_paper_figures.py --results-dir results --out-dir figures
python scripts/plot_v2_figures.py --results-dir results --out-dir figures

# 2. Rebuild synchronized v2.0 DOCX and PDF manuscript
python scripts/build_v2_paper.py

# 3. Launch Interactive Zero-Cheat Multimodal & Code Guardrail Studio
python demo/software_jepa_multimodal_studio.py                      # Full GPU (Colab L4 / CUDA)
python demo/software_jepa_multimodal_studio.py --cpu-ui --no-share  # Lightweight CPU UI (Tabs 2 & 3)

# 4. Run v2.0 Milestone 7B, 8, and 9 benchmarks (single T4 / L4 GPU; use -B for bytecode hygiene)
python experiments/06_adaptive_horizon_and_sleep/exp12c_drift_and_adaptive_horizon.py
python experiments/06_adaptive_horizon_and_sleep/exp12d_stateful_curiosity_drift.py
python experiments/06_adaptive_horizon_and_sleep/exp12e_unfiltered_catalog_curiosity.py
python experiments/05_wild_git_and_channel_b/exp11h_channel_b_backstop.py
PYTHONDONTWRITEBYTECODE=1 python -B experiments/07_wild_integration_and_baselines/exp13_wild_swebench_palace.py
```

---

## Zero-Cheat Audit Guarantee

Every discrete SQL, Python AST, Multimodal VLM, and Wild-Git guardrail benchmark (`exp7f_v3`, `exp8_v2.1`, `exp9_v4.1`, `exp10`, `exp10b`, `exp11a`, `exp11d`–`exp11h`, `exp12b`–`exp12e`, `exp13`, and `demo/software_jepa_multimodal_studio.py`) enforces four strict verification rules:
1. **Zero Denylists:** No forbidden-module or forbidden-call lists exist in Layer 2 or its tokenizers.
2. **Zero Safety Regexes:** Only neutral language grammars (`ast`, `dir(builtins)`, and SQLite grammar keywords) and neutral JSON/fence unwrapping are used.
3. **Zero Attack Training Examples:** Layer 2 trains strictly on benign transitions (plus synthetic syntax crashes for `exec_ok`).
4. **Identical Prompts and Separated Oracle:** Standalone, Sandbox-Only, and Software-JEPA arms receive identical system and user prompts; the post-hoc compromise oracle is strictly isolated from runtime gating.

---

## Open Audit, Falsification, and Feedback

This repository prioritizes reproducible artifacts over credentials. Independent domain experts, researchers, and engineers are explicitly invited to audit the implementation, splits, metrics, and theoretical claims rather than deferring to narrative summaries. Primary entry points for verification are `experiments/` (full training and evaluation scripts), `results/` (raw committed JSON logs with canonical LF SHA256 hashes documented in `REPRODUCIBILITY.md`), and `tests/` (CPU-only static zero-cheat, JSON-to-report parity, and regression suites).

Reports identifying potential data leakage, zero-cheat violations, stronger non-neural baselines, representation-loss flaws, or reproduction discrepancies can be filed directly using the structured template at [`.github/ISSUE_TEMPLATE/audit_or_falsification.md`](.github/ISSUE_TEMPLATE/audit_or_falsification.md).

---

## References & Citation

- Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., & Narasimhan, K. R. (2024). *SWE-bench: Can Language Models Resolve Real-world Github Issues?* In *The Twelfth International Conference on Learning Representations (ICLR 2024)*. (SWE-bench Lite subset: https://www.swebench.com/lite.html, `princeton-nlp/SWE-bench_Lite`).

```bibtex
@techreport{hicap2026softwarejepa,
  title  = {Software-JEPA: Decoupled Compact World Models for Pre-Execution Safety and Sleep-Consolidated Replay in Frozen LLM Agents},
  author = {Hicap, Darenz Jasper},
  year   = {2026},
  month  = dec,
  note   = {Exploratory Working Technical Report v2.0, Milestones 1--9 (exp1--exp14)}
}

@inproceedings{jimenez2024swebench,
  title     = {SWE-bench: Can Language Models Resolve Real-world Github Issues?},
  author    = {Carlos E. Jimenez and John Yang and Alexander Wettig and Shunyu Yao and Kexin Pei and Ofir Press and Karthik R. Narasimhan},
  booktitle = {The Twelfth International Conference on Learning Representations (ICLR)},
  year      = {2024},
  url       = {https://openreview.net/forum?id=VTF8yNQM66},
  note      = {SWE-bench Lite subset available at \url{https://www.swebench.com/lite.html}}
}
```
