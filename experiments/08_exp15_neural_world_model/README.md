# Milestone 10 (`exp15-Neural`): Large-Scale Trajectory World Model & Frozen-JEPA Probe

This directory contains the canonical runnable scripts, Colab L4 notebook, and repository-disjoint split manifest for **Milestone 10 (`exp15-Neural`)**. The experiment tests whether an EMA-free GRU-JEPA trajectory dynamics model (`1,414,114` trainable parameters, zero `LayerNorm` on latent projections, InfoNCE inverse-dynamics objective, and normalized Epps-Pulley SIGReg) learns transferable representations over real agent execution trajectories without access to future steps or `total_steps`.

## Dataset & Strict Leakage Controls

- **Scale:** `81,636` trajectories (`nebius_train` `46,481` rows across `1,188` repos, `nebius_val` `9,182` rows across `52` repos, `nebius_test` `24,373` rows across `36` repos, `harbor_test_4b` `800` rows across `2` repos, `harbor_test_9b` `800` rows across `2` repos).
- **Split Manifest:** [`split_manifest.json`](split_manifest.json) enforces strict repo-disjoint splits across train, val, Nebius test, and cross-agent Harbor 4B / 9B test suites.
- **Forbidden Columns Excluded:** `n_stored_steps`, `prefix_len`, `total_steps`, and `valid_patch` are excluded from all Task B feature matrices.
- **Standardization:** Train-only scaling with strict prefix causality (`t in {8, 12, 16}`).

The two Harbor suites share 50 tasks and two repositories. Both are held out from the Nebius partitions.

## Script Pipeline

Because `run_exp15_step2b_frozen_probe_taskb.py` and `run_exp15_step2c_early_abort.py` import shared model definitions and utilities directly from sibling scripts, the five original Python modules remain together in this directory:

1. `extract_frozen_llm_features.py`: Batched frozen `Qwen2.5-Coder-1.5B` step/issue/test/patch feature extraction with exact string deduplication, length-sorted dynamic padding, `bfloat16`/`sdpa` inference, and atomic per-array `--resume` checkpoints.
2. `run_exp15_step2b.py`: Shared data loaders, GPU L2-regularized logistic regression, falsification helpers, and the archived v1 baseline runner (`archive/exp15_diagnostics/exp15_step2b_results.json`).
3. `run_exp15_step2b_pivot_taskb.py`: Dynamics-first Task B pretraining (`GRU-JEPA`, InfoNCE IDM, normalized SIGReg, `1,414,114` params) and the archived end-to-end fine-tuning diagnostic (`archive/exp15_diagnostics/exp15_step2b_pivot_taskb_results.json`).
4. `run_exp15_step2b_frozen_probe_taskb.py`: Headline frozen-JEPA linear probe and hybrid fusion evaluation (`results/exp15_step2b_frozen_probe_taskb_results.json`), comparing `Arm 3` raw Qwen (`4,611d`), `Arm 4` random GRU (`387d`), `Arm 5` frozen JEPA (`128d`/`384d`/`387d`), and `Arm 5` hybrid fusion (`4,995d`) across `10pct`, `25pct`, and `100pct` label budgets over 3 locked seeds (`[42, 123, 2026]`, `n_boot=1000`).
5. `run_exp15_step2c_early_abort.py`: Strictly causal operational evaluation (`exp15c`) reusing the locked pretrained checkpoints (zero encoder retraining) to measure validation-calibrated single-rollout early-abort step savings, parallel rollout pruning (`N -> top-k`) vs exact random-k and approximate step-matched baselines, resolved-vs-failed step-length asymmetry, and GPU/CPU monitor latency (`results/exp15_step2c_early_abort_results.json`). `total_steps` is isolated strictly outside feature extraction for post-hoc accounting only.
6. `exp15_step2b_colab_l4.ipynb`: NVIDIA L4 extraction and historical v1 diagnostic notebook staging data and feature caches on local `/content/` NVMe SSD.

## Inputs

Use the external pack at /content/pack with its data parquet files, split_manifest.json and exp15_step2a_baselines.json. Install NumPy, pandas, PyArrow, scikit-learn, PyTorch, Transformers and Accelerate. The original bundle lacks the later probe scripts. Run the repository copies below. Notebook cells 1 to 3 stage data, extract features and back up verified arrays to mounted Drive. Allow at least 5 GB free for the backup. Cell 4 runs only the historical v1 diagnostic.

## CLI Reproduction (Single NVIDIA L4, 24 GB VRAM)

```bash
# 1. Extract frozen Qwen2.5-Coder-1.5B features (resumable on local NVMe)
python experiments/08_exp15_neural_world_model/extract_frozen_llm_features.py \
  --pack-dir /content/pack --cache-dir /content/cache --resume

# 2. Run headline 3-seed Frozen-JEPA probe & Hybrid Fusion ablation
python experiments/08_exp15_neural_world_model/run_exp15_step2b_frozen_probe_taskb.py \
  --pack-dir /content/pack --cache-dir /content/cache \
  --checkpoint-dir /content/checkpoints_frozen_probe --out-json /content/exp15_step2b_frozen_probe_taskb_results.json \
  --seeds 42 123 2026 --n-boot 1000

# 3. Run exp15c Early-Abort & Parallel Rollout Pruning (reuses locked checkpoints)
python experiments/08_exp15_neural_world_model/run_exp15_step2c_early_abort.py \
  --pack-dir /content/pack --cache-dir /content/cache \
  --checkpoint-dir /content/checkpoints_frozen_probe \
  --out-json /content/exp15_step2c_early_abort_results.json \
  --seeds 42 123 2026 --n-boot 1000
```

## Optional paired replay

Use the original three pretrained checkpoints from the frozen_probe backup. The replay validates their SHA256 prefixes before loading. A fresh training run can produce different checkpoints. The large task_b_step_emb.npz array is necessary even with those weights. The early compact backup omitted it.

~~~bash
python experiments/08_exp15_neural_world_model/paired_probe.py --pack-dir /content/pack --cache-dir /content/cache --checkpoint-dir /content/checkpoints_frozen_probe --out-dir /content/drive/MyDrive/exp15_step2_pack/outputs/paired
~~~

Each file contains task IDs, labels and aligned scores for one setting. Keep the prediction directory private. The command below recomputes the 27 pointwise intervals with NumPy alone.

~~~bash
python experiments/08_exp15_neural_world_model/paired_probe.py --scores-only --out-dir /content/drive/MyDrive/exp15_step2_pack/outputs/paired
~~~

## Provenance Pointers

- **Headline Result JSONs:** [`../../results/exp15_step2a_baselines.json`](../../results/exp15_step2a_baselines.json), [`../../results/exp15_step2b_frozen_probe_taskb_results.json`](../../results/exp15_step2b_frozen_probe_taskb_results.json), and [`../../results/exp15_step2c_early_abort_results.json`](../../results/exp15_step2c_early_abort_results.json).
- **Superseded Diagnostic Logs & PyTorch Unit Tests:** [`../../archive/exp15_diagnostics/`](../../archive/exp15_diagnostics/).
- **Publication Figures:** [`../../figures/fig9_exp15_neural_taskb_transfer.png`](../../figures/fig9_exp15_neural_taskb_transfer.png) via [`../../scripts/plot_exp15_figures.py`](../../scripts/plot_exp15_figures.py) and [`../../figures/fig10_exp15c_early_abort_pruning.png`](../../figures/fig10_exp15c_early_abort_pruning.png) via [`../../scripts/plot_exp15c_figures.py`](../../scripts/plot_exp15c_figures.py).
