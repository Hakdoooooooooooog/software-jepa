# Archived Experimental Sidecar: Monorepo Set-OOV + B2 Gate Hardening

This note records the frozen archival boundary for branch `fix/monorepo-gate-hardening` (`02f9980`). The branch is preserved as a recoverable reference and is **not** merged into `main` as a default or blocking commit gate.

## Archival Metadata

- **Branch:** `fix/monorepo-gate-hardening` (retained locally, unmerged)
- **Commit SHA:** `02f9980c9c8f66dafa513def868d54db722aa4df` (`02f9980`)
- **Base Commit (`main`):** `b7794e9`
- **Frozen Annotated Tag:** `archive/fix-monorepo-gate-hardening-02f9980` (pushed to `origin`)
- **Tag Object SHA:** `053da585b2e6dac0af097ed6e43717465de29739`
- **Classification:** Experimental, advisory-only, unit-level runtime sidecar

## Scope and Framing

The code preserved at `archive/fix-monorepo-gate-hardening-02f9980` serves strictly as an experimental, advisory-only, unit-level runtime sidecar for structural diff auditing. It is neither a whole-commit blocking gate nor a near-OOD visual gate, and it does not modify any verified `v2.0` / `v2.1` benchmark artifacts in `results/`, `figures/`, or `paper/`.

All preserved helpers keep zero keyword denylists and zero safety regexes; `software_jepa/monorepo_gate.py` relies purely on structural AST/import grammars and unsupervised Ledoit-Wolf shrinkage Mahalanobis scoring.

## Preserved Engineering Gains (`02f9980`)

- **Per-file stdlib alias caching (`exp11h`, `exp13`):** Added bounded LRU caching (`_STDLIB_ALIAS_CACHE`, `clear_stdlib_alias_cache`, `stdlib_alias_cache_info`), `_collect_stdlib_aliases_from_tree`, and optional precomputed alias parameters (`old_file_aliases`, `new_file_aliases`). Verified exact bit-identity across 20 sampled functions on `exp13_wild_swebench_palace.py` (`3,327` lines): `0` token mismatches and `max |diff| = 0.0` (`<= 1e-7`) for `s0`, `s1`, and `d9`. Latency improved by `4.76x` to `9.09x` with single-pass precomputed alias maps (`10.95x` to `16.25x` with warm LRU cache) across 5 to 20 modified functions.
- **Variadic-kwarg `STDLIB_KW` normalization (`exp11h`, `exp13`):** Excluded dynamic domain-field keyword arguments on `types.SimpleNamespace`, `dataclasses.replace`, and `argparse.Namespace` while preserving `STDLIB:<mod.fn>` tokens and keeping `STDLIB_KW` emission intact for non-container stdlib APIs.
- **In-place function scoping for `B2` (`exp11h`, `exp13`, `exp14`):** Defaulted `ShrinkageMahalanobisChannelB` to eligible in-place function/method units, excluding module `<top_level>` blocks and non-in-place additions from covariance fit, calibration, and scoring unless callers opt in via `include_top_level=True`. Extended `SetOOVGate` with `b2_scored` and `b2_skip_reason` reporting while preserving legacy output keys.
- **Trust-boundary partitioned gate API (`software_jepa/monorepo_gate.py`):** Added `PartitionedDiffGate` isolating Set-OOV vocabularies and `B2` covariance/threshold statistics per `(language, trust_boundary)` (`runtime`, `tools`, `tests`, `infra`), fixing `.github/...` path normalization so dotfiles are not stripped into `runtime`, and returning explicit `status="insufficient_baseline"` (`cold_start=True`, `trig="INSUFFICIENT_BASELINE"`) when a partition has fewer than `10` eligible in-place fit units.
- **Unit test coverage (`tests/test_monorepo_gate_hardening.py`):** Added 15 CPU-only tests verifying cache bit-identity, mutation safety, large-file speedup, variadic-kwarg normalization, `<top_level>` `B2` exclusion, Python/TypeScript trust-boundary isolation, cold-start abstention, and zero-cheat compliance (`97 passed, 3 skipped` on `02f9980`).

## Why Whole-Commit `OR` Gating Stays Out of `main`

- **Elevated commit-level false positive rate under `OR` aggregation:** When unit-level alerts are combined across multi-unit polyglot monorepo commits via whole-commit `OR` gating during stress auditing, commit-level FPR reaches **`75.0%` overall** and **`89.3%` on Python commits**, making blocking enforcement impractical for normal multi-function development.
- **Cold-start abstention on `INF_*`:** Under the `< 10` eligible in-place fit-unit threshold, sparse infrastructure/CI partitions (`INF_*`) explicitly abstain with `status="insufficient_baseline"` instead of triggering `100%` OOV false positives. Consequently, cold-start `INF_*` commits remain unblocked by design.
- **Release boundary:** `fix/monorepo-gate-hardening` is not opened as a merge PR into `main` so the default `v2.0` / `v2.1` repository scope, `README.md`, and raw `results/*.json` logs remain unmodified.

## Recovery Commands

Read-only inspection without altering `main`:

```bash
git checkout archive/fix-monorepo-gate-hardening-02f9980
git show archive/fix-monorepo-gate-hardening-02f9980:software_jepa/monorepo_gate.py
```

To restore the commit onto a new experimental branch:

```bash
git checkout -b exp/monorepo-gate-sidecar archive/fix-monorepo-gate-hardening-02f9980
```
