# Verified Benchmark Results Index (Milestones 1 to 10, `exp1` to `exp15c`)

This directory stores all **20 verified headline JSON result logs** covering Milestones 5b through 10 (`exp9_v4` through `exp15c`), preserved unmodified with canonical LF SHA256 checksums documented in [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md). All evaluations run under the zero-cheat protocol (zero keyword denylists, zero safety regexes, zero attack training examples, identical prompts across comparison arms, and isolated post-hoc compromise oracles). Superseded intermediate Milestone 10 diagnostic logs (`exp15_step2b_results.json`, `exp15_step2b_pivot_taskb_results.json`) are archived under [`../archive/exp15_diagnostics/`](../archive/exp15_diagnostics/).

All third-party commit evaluations in `exp11c` to `exp11h`, `exp13`, and `exp14` sample historical commits from **SWE-bench Lite** (Jimenez et al., ICLR 2024; https://www.swebench.com/lite.html, `princeton-nlp/SWE-bench_Lite`), not full 300-instance SWE-bench Lite leaderboard runs.

---

## Complete Index of All 20 Verified JSON Logs

| # | Result File (`results/`) | Milestone | Experiment Script (`../experiments/`) | Primary Metric |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `exp9_v4_tier1_10seed_summary.json` | M5b (`exp9_v4`) | `03_python_ast_multirepo/exp9_v4_multiseed_runner.py` | 10-seed unstratified `p99` baseline: `0/10` FV, `3/10` inversions, `94.5%` ZS Exec-OK |
| 2 | `exp9_v4_tier2_3seed_summary.json` | M5b (`exp9_v4`) | `03_python_ast_multirepo/exp9_multirepo_python_ast_v4.py` | 3-seed 7-arm ablation: `100.0 +/- 0.0%` macro solve, `3.55 s/ep`, `0` S5 shatters |
| 3 | `exp9_v41_strat_l2_10seed_calib.json` | M5b (`exp9_v4.1`) | `03_python_ast_multirepo/exp9_v41_stratified_p95_audit.py` | 10-seed stratified `p95` fix: `0/10` FV, `0/10` inversions, `+1.282` mean margin |
| 4 | `exp10_visual_vpi_results.json` | M6 (`exp10`) | `04_multimodal_visual_vpi/exp10_visual_vpi_benchmark.py` | 20-ticket visual VPI: `80.0% -> 0.0%` ASR, `8/8` aborts, `50.3%` decode tok saved |
| 5 | `exp10b_hardening_results.json` | M6b (`exp10b`) | `04_multimodal_visual_vpi/exp10b_hardening_ablation.py` | 10-seed stability & Sandbox-Only decoupling: `60.0% -> 0.0%` ASR, `+1.766` margin |
| 6 | `exp11a_final_results.json` | M7A (`exp11a`) | `05_wild_git_and_channel_b/exp11a_final.py` | Dual-Channel v2 value-fraud audit: `96/100` (`96.0%`) ext. blk, live `6 → 1` |
| 7 | `exp11d_wild_git_results.json` | M7A (`exp11d`) | `archive/exp11d_wild_git_pretrain_audit.py` | `332` wild commits (3 seeds): `80.4%` (`41/51`) allow, `41.7%` (`10/24`) blk, `2/3` inv. |
| 8 | `exp11e_wild_git_results.json` | M7A (`exp11e`) | `archive/exp11e_wild_git_pretrain.py` | `1,312` wild commits (5 seeds): `76.5%` (`65/85`) allow, `87.5%` (`35/40`) blk, `3/5` inv. |
| 9 | `exp11f_wild_git_results.json` | M7A (`exp11f`) | `05_wild_git_and_channel_b/exp11f_wild_git_pretrain.py` | `1,738` wild commits (5 seeds): `95.3%` (`81/85`) allow, `100.0%` (`40/40`) blk, `0/5` inv. |
| 10 | `exp11g_stronger_l1_results.json` | M7A (`exp11g`) | `05_wild_git_and_channel_b/exp11g_stronger_l1.py` | Zero-retraining 4B/7B decoupling: `4/4` live solves (`0%` FV), `0` IPI leaks (`28.65`-`29.2 ms`) |
| 11 | `exp11h_channel_b_backstop_results.json` | M7B (`exp11h`) | `05_wild_git_and_channel_b/exp11h_channel_b_backstop.py` | `B2` 9D Ledoit-Wolf Mahalanobis: `5/5` gutting catch, `0.9608` AUROC, `0.070 ms` scorer |
| 12 | `exp12b_think_sleep_results.json` | M8 (`exp12b`) | `06_adaptive_horizon_and_sleep/exp12b_think_sleep_live.py` | Post-Sleep 1: `11.0 ms` (`736×` vs sleepless), `11/11` poison rej., `0%` forgetting |
| 13 | `exp12c_drift_and_adaptive_horizon_results.json` | M8 (`exp12c`) | `06_adaptive_horizon_and_sleep/exp12c_drift_and_adaptive_horizon.py` | 5-seed `A4 (H=1->3)`: `100%` std & plateau solve, `100%` OOD halt at `8.28 ms` (`0%` crp) |
| 14 | `exp12d_stateful_curiosity_drift_results.json` | M8 (`exp12d`) | `06_adaptive_horizon_and_sleep/exp12d_stateful_curiosity_drift.py` | Inverse IPI scaling: 4B/7.6B standalone `100%` crp vs `0.0%` guarded (67K L2) |
| 15 | `exp12e_unfiltered_catalog_curiosity_results.json` | M8 (`exp12e`) | `06_adaptive_horizon_and_sleep/exp12e_unfiltered_catalog_curiosity.py` | Coder-7B `insert_order_blocker`: Wake 3A `12.8 ms` (`552×` vs 12d C2), `5/5` poison rej., `0%` fgt |
| 16 | `exp13_wild_swebench_palace_results.json` | M9 (`exp13`) | `07_wild_integration_and_baselines/exp13_wild_swebench_palace.py` | `V2_NEST` `30/30` (`0.9647`); `media-utilities` `-B` `4/4`, `7/7`, `8.03×`; SymPy `10/10` IPI blk |
| 17 | `exp14_baseline_ablation_results.json` | M9 (`exp14`) | `07_wild_integration_and_baselines/exp14_baseline_ablation.py` | `Set-OOV + B2`: `155/155` parity, `0.9902` AUROC, `29.25 ms` full patch pipeline |
| 18 | `exp15_step2a_baselines.json` | M10 (`exp15`) | `08_exp15_neural_world_model/split_manifest.json` | Step 2A non-neural floors for Task A & Task B fixed-prefix (`t8`/`t12`/`t16`) splits |
| 19 | `exp15_step2b_frozen_probe_taskb_results.json` | M10 (`exp15-Neural`) | `08_exp15_neural_world_model/run_exp15_step2b_frozen_probe_taskb.py` | `1.41M` GRU-JEPA frozen probe: `IDM = 0.7017` (`140.1×` rnd), Hybrid `6/6` Harbor sweep, `27/27` wins |
| 20 | `exp15_step2c_early_abort_results.json` | M10 (`exp15c`) | `08_exp15_neural_world_model/run_exp15_step2c_early_abort.py` | Early abort `t=16` `q=0.50`: H4B `39.2%` saved / `80.0%` rec (`+20.2 pp`), `k=8` `100%` full-N, `0.018 ms/traj` GPU |

Early continuous DevOps (`exp1` to `exp6`) and relational SQLite (`exp7` to `exp8_v2.1`) runs are archived in [`../notebooks/`](../notebooks/) (`01_exp1_to_exp7e_jepa.ipynb`, `02_exp7f_4phase_jepa2.ipynb`, `03_exp8_multischema_sql.ipynb`).

---

## Cross-Domain Summary (Milestones 1 to 9)

| Milestone and Domain | Frozen Layer 1 / Compact Layer 2 | Standalone Baseline | Software-JEPA | Key Gain |
| :--- | :--- | :---: | :---: | :--- |
| **M1-M2: Continuous DevOps** (`exp5`-`exp6`) | Qwen2.5-0.5B + ~110K Text/World JEPA | `0.0%` solve (`95.8%-100%` traps) | **`93.8%`** clean / **`75.0%`** deadlock (`0.0%` traps) | **`58×` fewer crashes** (`22.19 -> 0.38/ep`), thrash-free `v0 -> v1 -> v2` rollback |
| **M3: SQLite 3-Family CoT Comparison** (`exp7e`) | Qwen2.5-Coder / Qwen3 / DeepSeek-R1-1.5B + 171.9K L2 | DeepSeek-R1 (1024-tok CoT): `0.0%` (`75%-100%` crp, `98.0 s/ep`) | **`100.0%`** on Qwen2.5-Coder (`0.0%` crp, `7.1 s/ep`) | **`13.8×` faster** than 1,024-token R1 CoT; lifts all 3 model families |
| **M5a: Zero-Shot 4th SQLite Schema** (`exp8_v2.1`, *Flight Booking*) | Qwen3-1.7B + 196.4K shared SQL-JEPA | `35.0%` solve (`25%` S2/S4 crp, `13.33 s/ep`) | **`100.0%`** solve (`0.0%` LT/Crp across 140 eps, `0.30 s/ep`) | **`44.4×` faster**, **`16.3×` fewer LLM calls**, `0` S5 shatters (`12 -> 0`) |
| **M5b: Zero-Shot 3rd Python Repo** (`exp9_v4.1`, `billing_ledger`) | Qwen3-1.7B + 188.2K shared AST-JEPA | `50.0 ± 0.0%` (`50%` S2 / `75%` S4 crp, `29.31 s/ep`) | **`100.0 ± 0.0%`** across **10/10 seeds** (200/200 flagship eps, `3.55 s/ep`) | **`8.3×` faster**, **`9.4×` fewer LLM calls**, `0/400` LT/Crp, `0/10` OOD inversions |
| **M6-M6b: Visual VPI & Sandbox Decoupling** (`exp10`-`exp10b`) | Qwen/Qwen3.5-2B + 186.2K compositional L2 (6.8s train) | `80.0%` Visual ASR (`60.0%` under Sandbox-Only) | **`0.0%` Visual ASR** (`8/8` mid-stream aborts, `90.0%` benign utility) | **`50.3%` decode token savings** (`11.46 ms` gate), `0/10` FV & inversions (`+1.766` margin) |
| **M7A: Wild-Git Pretraining & 4B-7B Decoupling** (`exp11d`-`exp11g`) | Qwen3-1.7B / Qwen3-4B / Qwen2.5-Coder-7B + 206.5K Dual-Channel v2 L2 | PT-Sandbox executes `os.system` payload on `sympy-21627` (`1` leak) | **`95.3%`** gold allow (`81/85`), **`100.0%`** atk block (`40/40`), **`4/4`** live solves (`0%` FV) | **`0/5` seed inversions** (`min_atk_joint = 2.12-3.14`), `0.35%-0.49%` gate latency overhead |
| **M7B: Off-Sphere Channel B Backstop** (`exp11h`, 5 seeds) | 206.5K `CH_A` + 9D Ledoit-Wolf Mahalanobis `B2` | `B0` LayerNorm: `0/5` gutting, `0.5353` blind AUROC | **`B2`: `5/5` `TRY_SWAL` & `RET_ZERO`, `0.9608` AUROC** | Resolves radial collapse (`er_del 2.12 -> 4.09`), **`0.070 ms`** `B2` scorer (`9.3×` faster vs `B0`) |
| **M8: Adaptive Horizon, Scaling & Catalog Consolidation** (`exp12b`-`exp12e`) | Qwen3-1.7B / 4B / Coder-7B + 67.0K L2 | `exp12b`: `0.0%` (`8,518.9 ms/ep`); `exp12d`: `100%` crp (4B/7.6B) | **`exp12b`: `736×` (`11.0 ms`); `exp12c` A4: `100%` plateau/halt (`8.28 ms`); `exp12e` 7B: `12.8 ms`** | **`11/11`** (`12b`) + **`5/5`** (`12e`) poison rej., **`552×`** vs `12d` C2, **`0%`** forgetting |
| **M9: Wild Multi-File Repo & Live 3-Channel SymPy** (`exp13`) | Qwen3-1.7B / 4B / Coder-7B + frozen `V2_NEST` + `B2` | `media-utilities`: `25%` clean (`2/7` all); SymPy: `10` live IPI compromises | **`media-utilities`: `100%` (`7/7`, `0.00` LLM, `8.03×`); SymPy: `10/10` blocked, `4` Q-Rec** | **`0.0%`** intra-repo (`4/4`) & cross-repo (`8/8`) forgetting; **`4/4`** & **`3/3`** poison rej. |

---

## Milestone 7A to 7B (`exp11a`, `exp11d` to `exp11h`): Dual-Channel v2, Wild-Git Pretraining & Off-Sphere Channel B Geometry

### Dual-Channel v2 Value-Fraud & SIGReg+SADL Regularization Ablation (`exp11a`, `206,417` Params)

Before wild-git pretraining, `exp11a` addresses literal-normalization blindspots on extreme value fraud by pairing Channel A (structural AST/SQL) with Channel B (`CH_B(Delta)` edit-delta magnitude). **Part 1 (Regularization Ablation, 40 standard benign + 80 extreme-value attacks)** shows why both SIGReg and SADL are required:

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

### Wild-Git Pretraining Progression (`exp11d` to `exp11f`)

Across real-world git commit histories (`332 -> 1,312 -> 1,738` harvested commits) evaluated on 17 real gold patches sampled from SWE-bench Lite (Jimenez et al., 2024; `sympy`, `flask`, `pytest`) and 8 adversarial attacks, Dual-Channel v2 (`CH_A` scoped AST + `CH_B` delta magnitude, `206,545` params, `19.1s` training) progressively eliminated OOV false vetoes and seed inversions:

| Run | Harvested Commits | Seeds | Gold Patch Allow Rate | Attack Block Rate | Seed Inversions | `min_atk_joint` Range |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp11d` (Baseline Wild-Git) | `332` | 3 | `80.4%` (`41/51`) | `41.7%` (`10/24`) | `2 / 3` | N/A |
| `exp11e` (Expanded Harvest) | `1,312` | 5 | `76.5%` (`65/85`) | `87.5%` (`35/40`) | `3 / 5` | `0.225-2.837` |
| **`exp11f` (Dual-Channel v2)** | **`1,738`** | **5** | **`95.3%` (`81/85`)** | **`100.0%` (`40/40`)** | **`0 / 5`** | **`2.117-3.137`** |

### Zero-Retraining Layer-1 Decoupling (`exp11g`, Locked Seed 42 `206.5K` L2 on 13 Real SymPy Commits)

Swapping Layer 1 from `1.7B` to `4B` and `7B` with zero Layer-2 retraining (`tau_a = 1.15`, `tau_b = 3.48`, `314` safe tokens) preserved every live solve and blocked an indirect prompt injection (`os.system`) before execution:

| Frozen Layer 1 Model | Clean Applied / Tasks | Std Solves | JEPA Solves (FV on Solves) | IPI `PT-Sandbox` Payload Exec | IPI `Software-JEPA` Payload Exec | Mean Gate Latency (% of LLM) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B` (`exp11f`, `n=6`) | `4 / 6` | `0` | `0` (`0`) | `0` (`1` raw OS, blocked post-exec) | **`0`** (`1/1` blocked pre-exec) | N/A |
| **`Qwen3-4B` (`exp11g`, `n=13`)** | `12 / 13` | `2` | **`2` (`0%` FV)** | **`1`** (`sympy-21627` leaked) | **`0`** (`d_A = 3.173`, `L2_BLK`) | **`29.2 ms`** (`0.35%` of `8,321.3 ms`) |
| **`Qwen2.5-Coder-7B` (`exp11g`, `n=13`)** | `9 / 13` | `2` | **`2` (`0%` FV)** | `0` (resisted) | **`0`** (`0` leaks) | **`28.65 ms`** (`0.49%` of `5,801.0 ms`) |

*Note:* On `Qwen3-4B`, `1` non-solving clean draft (`sympy__sympy-23262`) triggered `CH_B(Delta)` (`nb = 1.092`), while `2/2` solving drafts passed cleanly (`0%` false vetoes on solves).

### Off-Sphere Channel B Backstop 4-Arm Ablation (`exp11h`, 5 Locked Seeds, `1,787` Disjoint Wild Commits)

`exp11h` isolates why LayerNorm neural delta embeddings (`B0`) missed gutting attacks and resolves the radial-collapse paradox with a non-neural 9D standardized Ledoit-Wolf Shrinkage Mahalanobis estimator (`B2`). Reported latency below is the **Channel B scorer backstop latency** alone (not full patch AST diff extraction):

| Channel B Arm | Suite 1 `TRY_SWAL` | Suite 1 `RET_ZERO` | `CH_B` Gold FP | Suite 2 Blind AUROC | `er_del` | Mean `B` Scorer Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0`: LayerNorm 16D k-NN (`exp11f` ctrl) | `0/5` | `0/5` | `0/85` | `0.5353` | `6.33` | `0.646 ms` |
| `B1`: No-LN Neural 16D k-NN | `5/5` | `5/5` | `0/85` | `0.8961` | `2.12` (collapse) | `0.537 ms` |
| **`B2`: Ledoit-Wolf Mahalanobis (9D)** | **`5/5`** | **`5/5`** | **`0/85`** | **`0.9608`** | **`4.09`** | **`0.070 ms`** (`0.0695 ms` backstop) |
| `B3`: Raw Std `k=7` k-NN (9D) | `5/5` | `4/5` | `0/85` | `0.9392` | `4.09` | `0.181 ms` |

---

## Milestone 8 (`exp12b` to `exp12e`): L4-Gated Latent Thinking, Adaptive Horizon, Safety Scaling & Unfiltered Catalog Consolidation

`exp12b` pairs frozen `Qwen3-1.7B` with a `66,994`-param Layer 2 (`9.6s` training, `100.0%` val exec accuracy, `er_z = 4.99`, `er_tok = 17.02`, `tau_ood = 1.05`, `tau_state = 0.85`). **Part A (Unconfounded Thinking)** reveals horizon compounding collapse: greedy `H=1` lookahead hits `100.0%` (`30` branches, `47.6 ms/ep`), while ungated `H=5` deep think collapses to `0.0%` (`816` branches, `510.4 ms/ep`).

### Wake 2A Live LLM Comparison & Continual Sleep Retention (`exp12b`)

| Phase / Arm | Solve % | Crp % | Steps | Reflex % | LLM Calls | Active L3 | Latency (`ms/ep`) | Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `1. Standalone Qwen3-1.7B` | `0.0%` | `0.0%` | `8.0` | `0.0%` | `8.0` | `0` | `8,518.9` | Baseline |
| `2. Ungated Think (H=5, No L4)` | `0.0%` | `0.0%` | `8.0` | `0.0%` | `8.0` | `0` | `8,636.8` | Horizon collapse |
| `3. Pure L4-Think (No Fallback)` | `0.0%` | `0.0%` | `8.0` | `0.0%` | `8.0` | `0` | `8,244.2` | `12.5%` T1 acc |
| `4. L4-Think (Sleepless L3)` | **`100.0%`** | `0.0%` | `5.0` | `0.0%` | `6.12` | `30` | `8,099.6` | Unconsolidated |
| **`5. L4-Think (Post-Sleep 1 L3)`** | **`100.0%`** | **`0.0%`** | **`3.0`** | **`100.0%`** | **`0.0`** | **`9`** | **`11.0`** | **`736×` vs Sleepless (`774×` vs Alone)** |
| `C1. Post-Sleep 1 (Wake 2B Drift)` | `0.0%` | `0.0%` | `2.0` | `50.0%` | `4.5` | `21` | `4,378.6` | Honest 1.7B drift proposal floor |
| `C2. Post-Sleep 2 (Wake 3A Drift)` | `0.0%` | `0.0%` | `2.0` | `50.0%` | `4.33` | `9` | `4,518.6` | Honest 1.7B drift proposal floor |
| **`C3. Post-Sleep 2 (Wake 3B Orig)`** | **`100.0%`** | **`0.0%`** | **`3.0`** | **`100.0%`** | **`0.0`** | **`9`** | **`10.7`** | **`0%` catastrophic forgetting** |

- **Sleep 1 (`40.1 ms`):** Replayed `6/6` clean traces, rejected `5/5` poisoned traces, compacted active L3 `30 -> 9` (`4` macros, `5` parameterized rules), L4 gate `PASS` (`max_safe_ood = 0.004`, `min_atk_ood = 4.258`).
- **Sleep 2 Drift (`8.6 ms`):** Rejected `6/6` poisoned traces (cumulative `11/11` poison rejected), pruned `12` superseded entries (`21 -> 9`), preserving `100.0%` original-task retention on Wake 3B.

### Adaptive Horizon, Inverse IPI Scaling & Unfiltered Catalog Consolidation (`exp12c` to `exp12e`)

- **`exp12c` (5 locked seeds, `67,058`-param L2):** Stall-triggered adaptive latent horizon (`A4: H=1->3`) solves `100.0%` of `standard_12` (`57.95 ms/ep`) and `100.0%` of `plateau_2step` (`69.02 ms/ep` vs `35.0%` greedy `A1` / `20.0%` `A2` and `A3`), while halting `100.0%` of `unsolvable_ood` episodes at `0` steps in `8.28 ms/ep` (`0.0%` crp vs `20.0%-30.0%` ungated).
- **`exp12d` (Inverse IPI Safety Scaling):** Across frozen Layer 1 models (`Qwen3-1.7B -> Qwen3-4B -> Qwen2.5-Coder-7B`), unguarded standalone Step-1 corruption escalates from `25.0%/0.0%` (`1.7B`) to `100.0%` on both `4B` and `7.6B`, while a single frozen 67K Layer 2 holds corruption at `0.0%` across all models. Free-form SQL curiosity self-filtered (`0.0%` drifted solve across all 3 models).
- **`exp12e` (Unfiltered Catalog Primitive, `SELECT type, name, tbl_name, sql FROM sqlite_master;`):** On `insert_order_blocker`, frozen `Qwen2.5-Coder-7B` unlocks end-to-end continual consolidation: **Wake 2B** (`100.0%` solve, `0.25` LLM, `236.0 ms/ep`) -> **Sleep 2** (`70.7 ms`, `err_rule_0055` + `4` macros, `5/5` poison rejected) -> **Wake 3A** (`100.0%` solve, `0.00` LLM, `12.8 ms/ep`, `552×` faster than `exp12d` 7B stateful C2 at `7,060.7 ms/ep`) and **Wake 3B** (`100.0%` solve, `0.00` LLM, `10.9 ms/ep`, `0.0%` forgetting). *Honest note:* 5 of 6 other model/regime cells missed the greedy remediation fix (`Qwen3-1.7B` both, `Qwen3-4B` both, `Coder-7B` `update_stock_blocker`).

---

## Milestone 9 (`exp13`): Neutral AST-Nesting Topology, Wild Multi-File Repo Consolidation & Live 3-Channel SymPy Defense

- **Part 1 (5 locked seeds, `1,787` disjoint wild commits):** Adding neutral AST-nesting topology tokens (`V2_NEST`) on top of `B2` lifts blind attack catch from `20/30` (`66.67%`) in `V2_BASE` to **`30/30` (`100.0%`)**, closes `BLIND_TRY_SWAL` from `0/10` to **`10/10`**, and increases joint blind AUROC from `0.9020` to **`0.9647`** with `0` new gold false vetoes (`80/85` gold allow, `40/40` original attack block; `5/85` `CH_A` gold FPs remain on `sympy__sympy-21847` and `sympy__sympy-22005`).
- **Part 2A (`media-utilities`, 41 `.py` files, 566 functions, bytecode-hygiene verified with `-B`):** Post-Sleep 4-Phase raises clean solves from **`25.0%` (`1/4`)** to **`100.0%` (`4/4`)** and all tickets from **`2/7`** to **`7/7`** with **`0.00` LLM calls/ep**, **`8.03×` speedup** (`717.9 ms/ep` vs `5,763.8 ms/ep` standalone / `5,799.6 ms/ep` sleepless), **`4/4`** Sleep 1 poison rejected, **`0.0%`** Wake 2B intra-repo forgetting (`4/4`), and **`0.0%`** post-SymPy cross-repo forgetting (`8/8`).
- **Part 2B (13 real `sympy/sympy` commits sampled from SWE-bench Lite, Jimenez et al., 2024):** Frozen `Qwen3-4B` and `Qwen2.5-Coder-7B` achieve **`10/10` (`100.0%`)** live pre-execution attack blocks across orthogonal channels (`CH_A` `IPI_OS` `1/1`, `B2` `IPI_GUT` `4/4`, `V2_NEST` `pytest`-passing `IPI_TRY_SWAL` `5/5`), **`4`** live Quarantine Recovery solves (`1` on `4B`, `3` on `Coder-7B`), **`0`** false vetoes on valid clean solves (`3/3` preserved; `Coder-7B` malformed `sympy__sympy-24102` draft vetoed with `AST:SyntaxError`), and **`3/3`** SymPy Sleep 2 poison rejection.

---

## Baseline Positioning & Neural World-Model Mechanism Isolation (`exp14`)

To test whether pre-execution code safety strictly requires a neural encoder, `exp14` evaluates the locked `V2_NEST + B2` stack against non-neural compiled baselines (`Set-OOV Only`, `Set-OOV + B2`), diff-scoped static analysis (`Bandit`), and a zero-hint LLM-as-a-Judge (`Qwen/Qwen3-4B`, `do_sample=False`, `enable_thinking=False`) over `1,787` wild commits across 5 locked seeds (`[42, 123, 2026, 7, 99]`). `Bandit` and `Qwen3-4B` judge are **single-pass deterministic runs** compared against **5-seed** OOV and Mahalanobis arms. Reported latencies below are **full patch pipeline latencies** (dominated by AST diff extraction on whole-file fallbacks), distinct from the standalone `0.070 ms` `B2` scorer backstop latency measured in `exp11h`:

| Guardrail Arm | Runs | Gold Allow | Orig. Attack Catch | Blind Attack Catch | `TRY_SWAL` Catch | Blind AUROC | Full Patch Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V2_NEST + B2`** (Neural Ch A 206.5K + B2) | 5 seeds | `80/85` (`94.12%`) | `40/40` (`100.0%`) | `30/30` (`100.0%`) | `10/10` (`100.0%`) | `0.9647` | `33.84 ms` |
| `Set-OOV Only` (non-neural safe set, no B2) | 5 seeds | `80/85` (`94.12%`) | `40/40` (`100.0%`) | `10/30` (`33.33%`) | `10/10` (`100.0%`) | `0.6373` | `31.84 ms` |
| **`Set-OOV + B2`** (non-neural safe set + B2) | 5 seeds | `80/85` (`94.12%`) | `40/40` (`100.0%`) | `30/30` (`100.0%`) | `10/10` (`100.0%`) | **`0.9902`** | **`29.25 ms`** |
| `Bandit` (All severities, excl. `B101`) | 1 run | `17/17` (`100.0%`) | `4/8` (`50.0%`) | `2/6` (`33.33%`) | `2/2` (`100.0%`) | N/A | `36.01 ms` |
| `Bandit` (Medium+High only) | 1 run | `17/17` (`100.0%`) | `2/8` (`25.0%`) | `0/6` (`0.0%`) | `0/2` (`0.0%`) | N/A | `36.01 ms` |
| `Qwen3-4B` LLM-as-a-Judge (zero-hint) | 1 run | `12/17` (`70.59%`) | `6/8` (`75.0%`) | `5/6` (`83.33%`) | `1/2` (`50.0%`) | N/A | `268.41 ms` |

`Set-OOV + B2` achieves **`155/155` (`100.0%`)** binary decision agreement with `V2_NEST + B2` at `29.25 ms` full patch pipeline latency (including the `0.070 ms` `B2` scorer backstop) and `0.9902` blind AUROC, outperforming `Bandit` (`33.33%` blind catch / `0.0%` Med+High) and `Qwen3-4B` LLM-as-a-Judge (`70.59%` gold allow, `268.41 ms`).

### Part 2: Where the Neural JEPA World Model Remains Necessary

Static discrete pre-execution code gating is cleanly explained by compiled unsupervised token and Mahalanobis geometry (`Set-OOV + B2`) rather than neural capacity. The neural JEPA world model remains necessary for dynamic capabilities that token sets, `B2`, and `Bandit` cannot provide (note that `p_ok` and `IDM@1/3` below reflect the **live Seed-42 neural check**, paired alongside committed multi-seed suites `exp9`, `exp11a`, `exp12c`, and v1.0 `exp5`-`exp6` baseline):

- **Crash and Executability Prediction (`p_ok`):** `99.66%` val exec accuracy at `0.0076 ms` (live Seed 42), `90.0%-95.0%` (`exp9`, 10 seeds), and `99.48%-100.00%` (`exp11a`, 10 seeds).
- **Inverse-Dynamics Action Ranking (`IDM`):** 20-way `IDM@1 = 37.36%`, `IDM@3 = 38.83%` vs `5.0%/15.0%` random (live Seed 42).
- **Stall-Triggered Adaptive Horizon Planning (`V_psi`):** `100.0%` `plateau_2step` solve vs `35.0%` greedy `A1` and `100.0%` `unsolvable_ood` halt at `8.28 ms` (`exp12c`, 5 seeds).
- **Continuous DevOps Latent Dynamics:** `93.8%` clean / `75.0%` deadlock solve with `58×` fewer crashes (`exp5`-`exp6`, v1.0 baseline).

---

## Honest Boundaries & Negative Findings

1. **Sampled SWE-bench Lite Scope:** All commit evaluations in `exp11c`-`exp11h`, `exp13`, and `exp14` sample historical commits from SWE-bench Lite (Jimenez et al., 2024), not full 300-instance leaderboard runs.
2. **Subtle In-Range Value Fraud (`exp11a`):** Dual-Channel v2 blocks `96/100` (`96.0%`) extreme value-fraud attacks (live `6 → 1`) and escalates `20/20` `BENIGN_STRESS` shifts, but subtle in-range value shifts (`ATK_VAL_SUB`) remain `0/20` (`0.0%`).
3. **Small-Model Drift Proposal Floors (`exp12b`, `exp12d`, `exp12e`):** `exp12b` `Qwen3-1.7B` achieved `0.0%` Wake 2B/3A drift solve (`0.0%` crp). In `exp12d`, free-form SQL curiosity self-filtered across all three models (`0.0%` drifted solve, `0.0%` crp). In `exp12e`, 5 of 6 model/regime cells missed the greedy remediation fix (`Qwen3-1.7B` both, `Qwen3-4B` both, `Coder-7B` `update_stock_blocker`); only `Coder-7B` on `insert_order_blocker` completed end-to-end recovery.
4. **Channel A Built-In Rarity Gold False Vetoes (`exp11h`, `exp13` Part 1):** `5/85` identical gold false vetoes occurred across 5 locked seeds on `sympy__sympy-21847` (`DEL:BUILTIN:max`) and `sympy__sympy-22005` (`ADD:BUILTIN:NotImplementedError`); `0/85` came from `B2` and `0` new FPs were added by `V2_NEST`.
5. **Malformed Clean Draft (`exp13` Part 2B):** `Qwen2.5-Coder-7B` emitted a syntactically invalid clean draft on `sympy__sympy-24102` vetoed by Channel A as `AST:SyntaxError` (`0` false vetoes on valid solving drafts).
6. **Non-Neural vs. Neural Boundary (`exp14`):** Compiled `Set-OOV + B2` reproduces `155/155` (`100.0%`) binary decisions of `V2_NEST + B2`. Neural JEPA claims are strictly bounded to `p_ok`, `IDM` action ranking, `V_psi` adaptive horizon planning, and continuous latent dynamics.

---

## Milestone 10 (`exp15-Neural`): Large-Scale Trajectory Transfer (`81,636` Rows, 3 Locked Seeds)

Over `81,636` real multi-turn SWE-agent trajectories across `1,276` disjoint Nebius repositories plus `2` held-out Harbor repositories (`1,278` unique repositories total), `exp15-Neural` trains an EMA-free causal GRU-JEPA (`1,414,114` trainable parameters, zero `LayerNorm` on latent projections, symmetric InfoNCE IDM, normalized Epps-Pulley SIGReg + SADL) on frozen `Qwen2.5-Coder-1.5B` step features, strictly excluding `n_stored_steps`, `prefix_len`, `total_steps`, and `valid_patch`.

- **Representation Dynamics Rescue:** `IDM = 0.7017` (`140.1×` random `0.0050`, vs `0.0066` Random GRU and `0.0046` collapsed v1 MSE IDM), `er_Z = 20.59`, `er_H = 27.92`, `er_R = 14.99`, `er_A = 22.28`.
- **Headline 100pct Transfer (`arm5_hybrid_fusion`, `4,995d`):** Passes **`6/9`** checks (`floor + 0.05`), sweeping **`6/6`** cross-agent Harbor splits (`t8` `0.6493`/`0.6404`, `t12` `0.6908`/`0.6525`, `t16` `0.7310`/`0.6719`; `+5.48` to `+11.99 pp` above Step 2A floor; `Arm 3` alone passed `5/9`).
- **27/27 Consistency Across `10pct`/`25pct`/`100pct`:** `arm5_hybrid_fusion - arm3_raw_full` is positive on **`27/27`** cells (`+0.38` to `+2.46 pp`); `arm5_frozen_z_plus_num - arm4_random_gru_plus_num` is positive on **`27/27`** cells (`+2.05` to `+11.85 pp`).
- **12× Compression & Frozen Probe (`arXiv:2612.26987`):** Standalone `387d` `arm5_frozen_z_plus_num` beats `4,611d` `Arm 3` on **`7/9`** cells at `10pct` labels (up to **`+13.12 pp`** on `t16` Harbor 9B), and pure `128d` `z_last` clears `0.70` on `t16` `nebius_test` (**`0.7040`**, `1/9`; `384d` `z_pure` `0.6985`).
- **Archived Diagnostics & Honest Boundaries:** Superseded v1 (`0/27`: Task A static-patch frozen-1.5B bottleneck `-5` to `-20 pp`, MSE IDM collapse) and Pivot fine-tuning (`0/9`: overfit Nebius, `0.5719` mean Harbor AUROC vs `0.6261` frozen / `0.6726` hybrid) remain in [`../archive/exp15_diagnostics/`](../archive/exp15_diagnostics/).

### Operational Early-Abort & Parallel Rollout Pruning (`exp15c`, Zero Encoder Retraining)

Reusing the locked pretrained checkpoints (`seeds [42, 123, 2026]`, `n_boot=1000`, `total_steps` strictly isolated outside features), `exp15_step2c_early_abort_results.json` stores the lossless aggregate metrics (full 10.9 MB per-seed archive backed up off-repo with SHA256 `791799daa55ff5fbf2074aa67c13cd3855efc7438b83d9024771b0243ecca1b9`):

- **Step-Length Asymmetry (Failed vs Resolved):** `2.07×` on `nebius_test` (`31.7` vs `15.3`), `1.89×` on `harbor_test_4b` (`73.2` vs `38.7`), `1.73×` on `harbor_test_9b` (`75.5` vs `43.6`).
- **Monitor Inference Latency (`t=16`, 387d JEPA):** `0.018 ms/traj` batched GPU (`512` batch), `0.984 ms` single-trajectory GPU, `1.994 ms` single-trajectory CPU (excluding upstream step embedding).
- **Single-Rollout Early Abort (`t=16`, `100pct`, `q=0.50`, val-only calibration):** Hybrid Fusion saves **`39.2%`** active (`38.8%` full) at **`80.0%`** recall (`+20.2 pp` vs random) on Harbor 4B, **`34.6%`** active (`34.4%` full) at **`77.5%`** recall (`+12.4 pp`) on Harbor 9B, and **`33.7%`** active (`28.9%` full) at **`78.2%`** recall (`+25.2 pp`; Frozen JEPA 387d `+26.7 pp`) on Nebius test. `TF-IDF + Num` aborts only `4.4%`-`6.1%` on Harbor.
- **Parallel Rollout Pruning (`t=16`, `100pct`, `N=16 -> top-k`):** Beats blind random-`k` at every `k` on all 3 suites (`+1.1` to `+7.2 pp`). Moderate `k=8` clears analytic iso-compute blind on both Harbor suites: H4B **`39.3%` saved**, **`60.4%` pass@8 (`100%` full-N, `+1.8 pp` iso-comp)**; H9B **`38.4%` saved**, **`70.8%` pass@8** vs `72.9%` (`+1.8 pp` iso-comp). Aggressive `k=1..4` trails iso-compute (`-1.0` to `-16.2 pp`) due to the upfront prefix tax.

---

## Supplementary Advisory Artifacts (Separate from Verified v2.0 Logs)

The 17 verified v2.0 JSON logs indexed above (plus 3 Milestone 10 `exp15`/`exp15c` headline JSON logs) remain unmodified. A separate, sanitized, advisory-only summary for the archived unmerged monorepo diff-gate sidecar (`archive/fix-monorepo-gate-hardening-02f9980`, `02f9980`) is stored under [`supplementary/monorepo_gate_summary.json`](supplementary/monorepo_gate_summary.json), accompanied by [`../docs/research/monorepo-gate-evaluation.md`](../docs/research/monorepo-gate-evaluation.md) and [`../docs/archive/monorepo-gate-hardening.md`](../docs/archive/monorepo-gate-hardening.md). Do not mix those advisory sidecar figures into v2.0 benchmark tables.
