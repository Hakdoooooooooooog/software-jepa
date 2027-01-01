# Exp16 Diagnostics (`Exp16A` + `Exp16B`): Within-Task Audit & Behavioral Control

CPU-only falsification audit of frozen `v3.0.0` Trajectory-JEPA predictions (`27/27` `.npz` files SHA256-verified, max parity diff `0.000e+00`, zero GPU training, zero LLM re-extraction, strict prefix causality `1..t`, and zero test-set leakage).

## Core Research Questions
1. **Exp16A (`exp16a_within_task_audit.py`):** Does `v3.0.0` Hybrid JEPA genuinely separate passing vs. failing attempts *within the same coding task*, or is its pooled AUROC lift dominated by a between-task issue-difficulty prior?
2. **Exp16B (`exp16b_behavioral_features.py`):** Can 30 scaffold-normalized, agent-independent prefix behavioral features (`1..t`) beat `v3.0.0` within-task, does pairwise difference training (`behav_lr_pairwise`) remove the difficulty prior, and is `v3.0.0`'s lift merely rediscovering surface counters?

## Key Scoreboards (`100pct` Label Budget)

| Split | `t` | `v3_raw` `pool / wt` | `v3_hyb` `pool / wt` (`d_wt`) | `behav_gbdt` `pool / wt` (`glb90%`) | Best Zero-Tuning Fusion `wt` (`d_vs_H`) |
| --- | ---: | --- | --- | --- | --- |
| `nebius_test` (primary) | 8 | `0.6527 / 0.5681` | `0.6740 / 0.5622` (`-0.0059`) | `0.7013 / 0.5691` (`32.94%`) | `Q+G 0.5765` (`+0.0143 [+0.0005, +0.0277]`) |
| `nebius_test` (primary) | 12 | `0.6789 / 0.6141` | `0.6897 / 0.6114` (`-0.0026`) | `0.7061 / 0.6024` (`35.28%`, `+6.65 pp`) | `Q+P 0.6172` (`+0.0058 [-0.0096, +0.0224]`) |
| `nebius_test` (primary) | 16 | `0.7038 / 0.6297` | `0.7152 / 0.6398` (`+0.0102`) | **`0.7279 / 0.6455` (`44.44%`, `+15.28 pp`)** | `H+G 0.6523` (`+0.0124 [-0.0022, +0.0261]`) |
| `harbor_test_4b` (expl.) | 8–16 | `0.633–0.724 / 0.484–0.579` | `0.649–0.731 / 0.460–0.579` | `0.706–0.730 / 0.520–0.533` | `<= 0.5712` (all CIs cross zero vs. `H`) |
| `harbor_test_9b` (expl.) | 8–16 | `0.616–0.664 / 0.517–0.541` | `0.640–0.672 / 0.512–0.519` | `0.661–0.724 / 0.485–0.566` | `<= 0.5504` (all CIs cross zero vs. `H`) |

- **Low-label highlight (`10pct`, `nebius_test`, `t=12`):** zero-tuning rank fusion lifts `v3_hybrid` (`0.5795`) to `Q+G 0.5985` (`+0.0190 [+0.004, +0.035]`) and `H+G 0.6006` (`+0.0211 [+0.007, +0.036]`).
- **Zero-LLM GBDT bar:** at `t=16` on `nebius_test`, 30 behavioral features reach `0.7279` pooled, `0.6455` within-task macro, and `44.44%` global val-calibrated step savings @ 90% recall (`+15.28 pp [+7.24, +22.54]` vs. `v3_hybrid_jepa` `29.16%`).
- **Objective control (`behav_lr_pairwise`):** collapses between-task prior (`nebius_test t=16` `bet`: `0.7525 -> 0.6371`; `harbor_4b t=16`: `0.7266 -> 0.3943`), slightly improves per-task pruning (`65.10%` vs. `56.15%`), yet degrades global single-threshold abort (`3.38%` vs. `30.17%` on `harbor_4b t=16`) and fails to unlock Harbor transfer.
- **Orthogonality:** on `nebius_test t=16`, `(v3_HYBRID - v3_RAW)` rank shifts have near-zero within-task Spearman correlation with all 30 behavioral features (`max |rho| = 0.060`).
- **Harbor coverage (`0/18` significantly positive `v3.0.0` cells, `CI_lo > 0`):** `0` blind spots (`nz >= 0.05` vs. `< 0.01`), `0` pure or fusion arms reach `>= 0.60` within-task macro AUROC.

## 3.6x Harbor Workflow-Tempo Shift (`t=16`, Canonical `tool_class`)

| Split | `read_search` | `edit` | `test_verify` | `shell_other` |
| --- | ---: | ---: | ---: | ---: |
| `nebius_train` / `nebius_val` / `nebius_test` | `0.475 / 0.483 / 0.468` | **`0.352 / 0.349 / 0.342`** | `0.123 / 0.127 / 0.118` | `0.049 / 0.041 / 0.072` |
| `harbor_test_4b` / `harbor_test_9b` | `0.722 / 0.738` | **`0.097 / 0.095`** | `0.133 / 0.124` | `0.048 / 0.043` |

Nebius agents edit ~3.6x more frequently within the first 16 steps (`norm_time_to_first_edit` mean `0.179` vs. `0.654`/`0.694`). Univariate features that generalize best across scaffolds measure loopiness and test recency rather than edit volume (`unique_action_ratio`, `repeated_action_sig_rate`, `max_consec_action_streak`, `last_test_passed`, `norm_steps_since_last_test`).

## Routing Decision -> `Exp16C0`
- **Exp16A verdict:** `ROUTE_MARGINAL_SUB_TARGET` (`+0.0102` sub-target lift at `nebius_test t=16`; `0/18` significantly positive Harbor cells; missing matched-capacity supervised `Arm 4` control flagged).
- **Exp16B verdict:** `BEHAVIORAL_COMPLEMENTS_V3` (complementary at `t=8` `100pct` and `t=12` `10pct`; zero-LLM GBDT sets a strong `0.7279 / 0.6455 / 44.44%` bar).
- **Next step (`Exp16C0`):** step-0 residualization (`z_t - z_0`), action/observation separation, matched-capacity supervised `Arm 4` control, and behavioral auxiliary targets evaluated against the zero-LLM GBDT bar.

## Slim Committed Artifacts & External Raw Manifest
- [`../../results/exp16/exp16a_summary.json`](../../results/exp16/exp16a_summary.json) — compact Exp16A audit, 27-cell scoreboards, early-abort, and verdict.
- [`../../results/exp16/exp16b_summary.json`](../../results/exp16/exp16b_summary.json) — compact Exp16B scoreboards, coverage shift, transfer ranking, orthogonality, and verdict.
- [`../../results/exp16/artifacts.json`](../../results/exp16/artifacts.json) — SHA256 + byte-size manifest pinning both full raw JSON dumps externally under `MyDrive/exp15_step2_pack/exp16_raw_outputs`.

## Reproduction (CPU-Only)
```bash
export EXP15_PACK_DIR=/path/to/exp15_step2_pack
python experiments/09_exp16_diagnostics/exp16a_within_task_audit.py --out-json /tmp/exp16a_raw.json
python experiments/09_exp16_diagnostics/exp16b_behavioral_features.py --out-json /tmp/exp16b_raw.json
pytest -v tests/test_exp16a_within_task.py tests/test_exp16b_behavioral_features.py
```
