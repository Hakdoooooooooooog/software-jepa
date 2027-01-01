# Archived Intermediate Diagnostics: Milestone 10 (`exp15-Neural`)

This directory retains two superseded 3-seed NVIDIA L4 diagnostic runs (`seeds=[42, 123, 2026]`, `n_boot=1000`, repo-disjoint, zero-cheat) and the original PyTorch unit-test scripts for provenance. These diagnostic runs are excluded from the main `results/` directory and superseded by the headline frozen-probe and hybrid fusion artifact at [`../../results/exp15_step2b_frozen_probe_taskb_results.json`](../../results/exp15_step2b_frozen_probe_taskb_results.json).

## Diagnostic Progression

| Run Artifact (`archive/exp15_diagnostics/` -> `results/`) | Falsification Pass | Key Diagnosis |
| :--- | :---: | :--- |
| `exp15_step2b_results.json` (v1 Baseline, Task A + Task B) | `0/27` (`0/13` `frozen_z >= 0.70`) | Task A frozen-1.5B static-patch bottleneck (`0.5133`-`0.6019` resolve AUROC vs `0.6722`-`0.7472` Step 2A floors); Task B MSE IDM trivial-zero collapse (`0.0046 == 0.0046` random); unnormalized raw Qwen embedding norms entered `tanh`, collapsing Arm 4 Task B to `0.5000` AUROC (`er_Z = 1.22` on seed 42). |
| `exp15_step2b_pivot_taskb_results.json` (Dynamics Pivot, End-to-End FT) | `0/9` | Switching to InfoNCE IDM + normalized SIGReg (`1,414,114` params, no projector `LayerNorm`) rescued representation dynamics: `IDM = 0.7017` (`140.1x` random `0.0050`), `er_Z = 20.59`, `er_H = 27.92`. However, end-to-end fine-tuning scored `0.5719` mean AUROC across the 6 Harbor cells, trailing the frozen pretrained representation on `8/9` cells. |
| [`../../results/exp15_step2b_frozen_probe_taskb_results.json`](../../results/exp15_step2b_frozen_probe_taskb_results.json) (Headline Frozen Probe + Hybrid) | **`6/9` Hybrid (`6/6` Harbor targets)** | Freezing the pretrained `1.41M` JEPA encoder with a 12-point `C`-grid linear probe improved average Harbor transfer in this comparison: `arm5_hybrid_fusion` passed `6/6` Harbor cells (`+5.48` to `+11.99 pp`), beat `Arm 3` on `27/27` cells, and `arm5_frozen_z_plus_num` beat `Arm 4` Random GRU on `27/27` cells. |

## SHA256 Checksums (Canonical LF)

- `exp15_step2b_results.json`: `aecc32650ee3dc98d9fecf1e69b7fd0cbbfcf850f5b59158c5a6470d147293f5`
- `exp15_step2b_pivot_taskb_results.json`: `e2b4ba22ab12dcd4bc865ffbbc22d6ebf5ea3485d15a2b2fad3b24461ec36478`

## Archived PyTorch Unit Tests

`test_step2b_invariants.py`, `test_step2b_pivot_invariants.py`, and `test_step2b_frozen_probe_invariants.py` are stored here rather than under `tests/` because they import `torch` and `transformers`, whereas GitHub Actions CI executes the CPU-only verification suite without GPU ML packages.
