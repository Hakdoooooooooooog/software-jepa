# Reproducing Trajectory-JEPA

## CPU audit

Use Python 3.12 or later from the repository root. The tests include the archived v2.0 suite. The original reporting scripts for experiments 1 to 14 run from [the archive](archive/v2.0-exploratory/REPRODUCIBILITY.md).

~~~bash
python -m pip install -r requirements.txt
python scripts/audit_trajectory.py
python -m pytest -q
python scripts/plot_exp15_figures.py --results-dir results --out-dir figures --archive-dir archive/exp15_diagnostics
python scripts/plot_exp15c_figures.py --results-dir results --out-dir figures
python scripts/build_trajectory_jepa_arxiv.py
~~~

The last command needs Chrome, Edge or Chromium. Layout and PDF metadata can differ between systems. The original JSON measurements remain unchanged. The derived audit uses sample SD across three fixed seeds and linearly interpolates neighboring mean operating points at 80% recall.

## GPU replication and statistical scope

Follow the [experiment guide](experiments/08_exp15_neural_world_model/README.md). The input parquet pack, embeddings and model weights are external. The original Drive backup omitted the large step array. The original aggregate AUROCs and individual-arm intervals do not identify paired intervals. No paired significance claim is made. The optional replay saves scores and resamples task IDs with replacement, preserving all attempts and sharing each draw across both methods and all three seeds. Percentiles describe test-task uncertainty conditional on the fitted models. The 27 intervals are pointwise and share examples.

## SHA256 with LF line endings

- archive/exp15_diagnostics/exp15_step2b_pivot_taskb_results.json  `e2b4ba22ab12dcd4bc865ffbbc22d6ebf5ea3485d15a2b2fad3b24461ec36478`
- archive/exp15_diagnostics/exp15_step2b_results.json  `aecc32650ee3dc98d9fecf1e69b7fd0cbbfcf850f5b59158c5a6470d147293f5`
- experiments/08_exp15_neural_world_model/split_manifest.json  `4bc985d1cdaa013e969929c367781abe9644b5e0dba57411983d52482429fddc`
- results/exp15_step2a_baselines.json  `92f43d70dcdfa2e67ac9c9394774da321ed2d45f97a4a8a93f121a691afb43f3`
- results/exp15_step2b_frozen_probe_taskb_results.json  `95f2d1f983b18da076617d1dc069a83091b5f215181353b7d268f67d7d7b3232`
- results/exp15_step2c_early_abort_results.json  `58c4e0266c703a9ea00210294c90e50a72157c2549344c6a8b81dc1e635d0d50`
- results/trajectory_audit.json  `237c265f82bf7754e7179c42234cc48b9c806d7a069ef2af0893a44f8b743517`
