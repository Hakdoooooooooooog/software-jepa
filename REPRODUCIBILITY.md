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

Follow the [experiment guide](experiments/08_exp15_neural_world_model/README.md). The input parquet pack, embeddings and model weights are external. The original cache omitted the large step array from its backup. The recovery restored 275,000 embeddings from 11 shards and regenerated the remaining 769,844 unique summaries. The original step file SHA256 was cb7f0acfa16f704adc0f54158f2815c8b6485fd45a12d7d47343bdc6065cffbe. The regenerated file SHA256 was 3d2fcce6a48a000755bb52f6c8ced8a3da631ea019b77dff9548c803ce5f0fd7. The source of the byte difference is unknown.

The [paired replay](results/replay/paired.json) refit the linear probes using the original encoder checkpoints. The [comparison](results/replay/comparison.json) stores replay minus original AUROC in seed order 42, 123, 2026. The raw probe is deterministic and repeated for alignment. The individual predictions remain outside Git. The CPU checks validate aggregate consistency. Recomputing the intervals requires the saved scores or a new replay.

Each setting uses 1,000 draws with RNG seed 1503. Task IDs are resampled with replacement, preserving all attempts and sharing each draw across both methods and all three seeds. The statistic is the mean of the three within-seed AUROC differences. The bounds are the 2.5th and 97.5th percentiles. Percentiles describe test-task uncertainty conditional on the fitted models. The 27 intervals are pointwise and share examples.

## Recovering the v3.0.0 baseline

The [external manifest](results/v3.0.0-artifacts.json) records 83 SHA256 hashes relative to MyDrive/exp15_step2_pack. Git stores the hashes and aggregate measurements. The underlying data, weights and predictions require separate Drive access. Preserve a copy before running any scripts that write to the pack.

1. Mount Drive and run the following from the tagged checkout with Python 3.11 or later. Verify files before loading checkpoints. For a missing file, restore it from a verified backup and rerun the check.
2. For statistical replay alone, copy outputs/paired_recovery_v3 to a new working directory and use the [scores-only command](experiments/08_exp15_neural_world_model/README.md). It uses all 27 prediction files without a GPU.
3. For a probe rerun, extract the verified ZIP into a fresh pack directory. Copy outputs/cache_backup and outputs/frozen_probe to separate local cache and checkpoint directories. Use the tagged scripts in the experiment guide and a fresh output directory. The ZIP predates the replay scripts.
4. If the full step array is lost, the 42 verified arrays under outputs/step_shards_25000 contain the deduplicated vectors in extractor order. In an isolated copy of the pack, restore the other four arrays and metadata, then use the saved regenerate_verified.py on Colab with the mounted pack at its documented root. Preserve the accompanying shard checksum sidecars or recreate each from the verified manifest as the 64-character digest in a file named after the shard with .sha256 appended. The recovery script uses 25,000-item shards. Verify the rebuilt cache against the manifest before treating it as identical.

~~~bash
python scripts/verify_v3_artifacts.py /content/drive/MyDrive/exp15_step2_pack
~~~

## SHA256 with LF line endings

- archive/exp15_diagnostics/exp15_step2b_pivot_taskb_results.json  `e2b4ba22ab12dcd4bc865ffbbc22d6ebf5ea3485d15a2b2fad3b24461ec36478`
- archive/exp15_diagnostics/exp15_step2b_results.json  `aecc32650ee3dc98d9fecf1e69b7fd0cbbfcf850f5b59158c5a6470d147293f5`
- experiments/08_exp15_neural_world_model/split_manifest.json  `4bc985d1cdaa013e969929c367781abe9644b5e0dba57411983d52482429fddc`
- results/exp15_step2a_baselines.json  `92f43d70dcdfa2e67ac9c9394774da321ed2d45f97a4a8a93f121a691afb43f3`
- results/exp15_step2b_frozen_probe_taskb_results.json  `95f2d1f983b18da076617d1dc069a83091b5f215181353b7d268f67d7d7b3232`
- results/exp15_step2c_early_abort_results.json  `58c4e0266c703a9ea00210294c90e50a72157c2549344c6a8b81dc1e635d0d50`
- results/trajectory_audit.json  `237c265f82bf7754e7179c42234cc48b9c806d7a069ef2af0893a44f8b743517`
- results/replay/comparison.json  `e4bbb8405b96d2e0a569fac46cb668e41fa1ea51d5b3565e056e4ee224fdca8e`
- results/replay/paired.json  `e8987f6bdb8c9e3a3ecd2ff535448184b240c068a44ab5a98948cb7faaed711b`
