# Trajectory-JEPA evidence

## Prediction

The [frozen-probe log](exp15_step2b_frozen_probe_taskb_results.json) reports three seeds (42, 123, 2026), three label budgets, three horizons and three test suites. The 81,636 rows include training, validation and test data. Hybrid exceeds raw Qwen in 27/27 means and 72/81 individual comparisons. All nine negative differences occur on Harbor. Frozen JEPA with counters also exceeds the untrained GRU in all 27 means. The [classical reference](exp15_step2a_baselines.json) gives a different comparison. Hybrid clears the five-point margin in all six Harbor settings at full labels and none of the three Nebius settings.

[Seed differences and sample standard deviations](trajectory_audit.json) describe training variability. The original aggregate logs cannot supply paired task intervals. [Earlier diagnostic runs](../archive/exp15_diagnostics/README.md) document the static-patch, collapse and fine-tuning results.

## Paired replay

The [replay estimates](replay/paired.json) and [changes from the original run](replay/comparison.json) cover raw Qwen and Hybrid. A different embedding file hash led to a check of downstream scores. The absolute AUROC change stayed below 0.00018 for every seed and method. The positive counts remained 27/27 for means and 72/81 for individual seed comparisons.

| Suite | Settings with a positive lower 95% bound | Full-label step 16 gain in AUROC points [95% interval] |
|---|---:|---:|
| Nebius | 9/9 | +1.139 [0.476, 1.819] |
| Harbor 4B | 2/9 | +0.726 [-0.650, 2.169] |
| Harbor 9B | 3/9 | +0.836 [-0.445, 2.290] |

All five positive Harbor intervals occur with reduced labels. All six full-label Harbor intervals include zero. The 14/27 count is descriptive. The intervals overlap in task coverage and are unadjusted for multiple comparisons. The replay reused the same test suites and encoder checkpoints. It did not rerun the stopping or pruning simulations.

## Offline decisions

[Replay log](exp15_step2c_early_abort_results.json) ? [Figure](../figures/fig10_exp15c_early_abort_pruning.png)

At step 16 and full labels, linear interpolation between adjacent points of each three-seed mean curve gives the following estimated percentages of active steps avoided at **80% success recall**. This post hoc comparison does not choose thresholds for deployment.

| Suite | Raw Qwen | Hybrid |
|---|---:|---:|
| Nebius | 29.54% | 31.47% |
| Harbor 4B | 38.59% | 39.25% |
| Harbor 9B | 31.32% | 31.20% |

For parallel pruning, 48 tasks per Harbor suite have at least eight active attempts. Both arms tie on pass@8.

| Suite | Mean active attempts | Pass@8 for both | Raw steps saved | Hybrid steps saved |
|---|---:|---:|---:|---:|
| Harbor 4B | 15.44 | 60.42% | 39.53% | 39.31% |
| Harbor 9B | 15.79 | 70.83% | 38.47% | 38.35% |

The 0.018 ms batched GPU and 0.984 ms single GPU timings cover the GRU and 387-dimensional probe with precomputed embeddings. They exclude Qwen extraction and the full Hybrid path. No live token or monetary savings were measured.
