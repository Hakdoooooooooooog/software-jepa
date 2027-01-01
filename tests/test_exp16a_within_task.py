"""Deterministic CPU unit tests for Exp16 Experiment A within-task audit."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "experiments" / "09_exp16_diagnostics"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from exp16a_within_task_audit import (
    PARITY_TOL,
    calibrate_val_recall_threshold,
    compute_routing_verdict,
    evaluate_global_early_abort_with_frozen_tau,
    evaluate_within_task_cell,
    filter_active_rows,
    tie_aware_topk_task_stats,
)


def test_pure_between_task_difficulty_prior_vs_within_task_scorer():
    # 10 tasks x 6 attempts each. Resolve rate increases strictly with task id,
    # creating strong between-task difficulty variation.
    tasks = []
    y = []
    rem = []
    diff_prior = []
    within_oracle = []
    for i in range(10):
        # 8 attempts per task makes task means exact in binary float64.
        # Resolve counts: 0, 0, 1, 1, 2, 4, 6, 7, 8, 8 (6 both-label tasks)
        r_count = [0, 0, 1, 1, 2, 4, 6, 7, 8, 8][i]
        for j in range(8):
            tasks.append(f"task_{i:02d}")
            yj = 1 if j < r_count else 0
            y.append(yj)
            rem.append(20.0)
            # Pure between-task difficulty prior: constant within each task, strictly comonotonic with task resolve rate
            diff_prior.append(float(r_count))
            # Pure within-task scorer: separates y=1 vs y=0 within every both-label task
            within_oracle.append(1.0 if yj == 1 else 0.0)

    tasks_a = np.asarray(tasks)
    y_a = np.asarray(y, dtype=np.int64)
    rem_a = np.asarray(rem, dtype=np.float64)
    dp_a = np.asarray(diff_prior, dtype=np.float64)
    wo_a = np.asarray(within_oracle, dtype=np.float64)

    res = evaluate_within_task_cell(
        tasks_a, y_a, rem_a, dp_a, np.stack([wo_a, wo_a, wo_a]),
        n_tasks_total=10, ks=(1, 2, 4), n_boot=200, boot_seed=42, seeds=[42, 123, 2026],
    )

    # Pure between-task difficulty prior
    assert res["decomposition_all_active"]["pooled_auroc"]["raw_qwen"] > 0.85
    assert res["decomposition_all_active"]["between_task_spearman_rho"]["raw_qwen"] == pytest.approx(1.0)
    assert res["decomposition_all_active"]["centered_within_task_pooled_auroc"]["raw_qwen"] == pytest.approx(0.5)
    assert res["within_task_auroc_macro"]["raw_qwen"] == pytest.approx(0.5)
    assert res["within_task_auroc_attempt_weighted"]["raw_qwen"] == pytest.approx(0.5)
    assert res["pairwise_concordance_micro"]["raw_qwen"] == pytest.approx(0.5)

    for kv in ("k1", "k2", "k4"):
        pk = res["topk_both_label"]["by_k"][kv]["pass_at_k"]
        assert pk["raw_qwen"] == pytest.approx(pk["uniform_random"])

    # Pure within-task progress scorer (mean still shifts with y_bar for constant 0/1;
    # test exact within-task separation == 1.0 and Pass@k == 1.0 on both-label tasks).
    assert res["within_task_auroc_macro"]["hybrid_jepa_mean"] == pytest.approx(1.0)
    assert res["within_task_auroc_attempt_weighted"]["hybrid_jepa_mean"] == pytest.approx(1.0)
    assert res["pairwise_concordance_micro"]["hybrid_jepa_mean"] == pytest.approx(1.0)
    for kv in ("k1", "k2", "k4"):
        pk = res["topk_both_label"]["by_k"][kv]["pass_at_k"]
        assert pk["hybrid_jepa_mean"] == pytest.approx(1.0)

    # Pure centered within-task scorer: identical task means -> between-task prior AUROC == 0.50
    wo_centered = np.empty_like(wo_a)
    for i in range(10):
        idx = np.arange(i * 8, (i + 1) * 8)
        wo_centered[idx] = wo_a[idx] - wo_a[idx].mean()
    res_c = evaluate_within_task_cell(
        tasks_a, y_a, rem_a, dp_a, np.stack([wo_centered]),
        n_tasks_total=10, ks=(1, 2), n_boot=50, boot_seed=42,
    )
    assert res_c["decomposition_all_active"]["between_task_prior_pooled_auroc"]["hybrid_jepa_mean"] == pytest.approx(0.5)
    assert res_c["within_task_auroc_macro"]["hybrid_jepa_mean"] == pytest.approx(1.0)


def test_strict_active_both_label_filtering():
    tasks = np.array([
        "inactive_short", "inactive_short",
        "bad_prefix_len", "bad_prefix_len",
        "all_zero", "all_zero",
        "all_one", "all_one",
        "both_a", "both_a", "both_a",
        "both_b", "both_b",
    ])
    y = np.array([0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0])
    prefix_len = np.array([8, 8, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8])
    total_steps = np.array([6, 7, 10, 10, 12, 14, 9, 11, 8, 12, 15, 20, 10])
    scores = np.linspace(0.0, 1.0, len(y))

    f = filter_active_rows(
        tasks, y, prefix_len, total_steps, t_horizon=8,
        scores_map={"raw": scores},
    )
    d = f["denominators"]
    assert d["n_tasks_total"] == 6
    assert d["n_tasks_active"] == 4
    assert d["n_tasks_both_label"] == 2
    assert d["n_tasks_single_label"] == 2
    assert d["n_active_rows"] == 9
    assert d["n_both_label_rows"] == 5
    assert d["mean_attempts_per_scored_task"] == pytest.approx(2.5)
    assert np.all(f["rem_steps_active"] == np.array([4, 6, 1, 3, 0, 4, 7, 12, 2]))

    res = evaluate_within_task_cell(
        f["tasks_active"], f["y_active"], f["rem_steps_active"],
        f["scores_active"]["raw"], np.stack([f["scores_active"]["raw"]]),
        n_tasks_total=d["n_tasks_total"], ks=(1, 2), n_boot=50, boot_seed=42,
    )
    assert res["denominators"]["n_tasks_both_label"] == 2
    assert res["denominators"]["n_tasks_active"] == 4
    assert res["denominators"]["n_tasks_total"] == 6


def test_deterministic_task_clustered_bootstrap_reproducibility():
    rng = np.random.default_rng(7)
    tasks = np.repeat([f"t{i}" for i in range(12)], 5)
    y = rng.integers(0, 2, size=len(tasks))
    # Ensure both labels exist in every task
    for i in range(12):
        y[i * 5] = 0
        y[i * 5 + 1] = 1
    rem = rng.integers(5, 30, size=len(tasks)).astype(np.float64)
    raw = rng.normal(size=len(tasks))
    hyb = np.stack([raw + 0.3 * y + rng.normal(scale=0.1, size=len(tasks)) for _ in range(3)])

    r1 = evaluate_within_task_cell(tasks, y, rem, raw, hyb, n_boot=200, boot_seed=42, seeds=[42, 123, 2026])
    r2 = evaluate_within_task_cell(tasks, y, rem, raw, hyb, n_boot=200, boot_seed=42, seeds=[42, 123, 2026])
    assert r1["within_task_auroc_macro"] == r2["within_task_auroc_macro"]
    assert r1["decomposition_all_active"]["pooled_auroc"] == r2["decomposition_all_active"]["pooled_auroc"]
    assert r1["topk_both_label"] == r2["topk_both_label"]

    # Identical models must yield exact [0, 0] paired delta CI
    r_same = evaluate_within_task_cell(
        tasks, y, rem, raw, np.stack([raw, raw, raw]),
        n_boot=200, boot_seed=42, seeds=[42, 123, 2026],
    )
    assert r_same["within_task_auroc_macro"]["delta_mean"] == 0.0
    assert r_same["within_task_auroc_macro"]["delta_mean_ci95"] == [0.0, 0.0]
    assert r_same["decomposition_all_active"]["pooled_auroc"]["delta_mean_ci95"] == pytest.approx([0.0, 0.0], abs=1e-15)


def test_tie_aware_topk_order_invariance():
    y = np.array([1, 0, 0, 0, 1])
    rem = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    s = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    st1 = tie_aware_topk_task_stats(y, s, rem, k=2)
    perm = np.array([2, 4, 1, 3, 0])
    st2 = tie_aware_topk_task_stats(y[perm], s[perm], rem[perm], k=2)
    assert st1 == pytest.approx(st2)
    assert st1["pass_at_k"] == pytest.approx(0.7)
    assert st1["aborted_rem_steps"] == pytest.approx(90.0)


def test_zero_test_threshold_leakage_in_global_early_abort():
    val_y = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0])
    val_s = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 0.05, 0.15, 0.25, 0.35])
    tau_90 = calibrate_val_recall_threshold(val_y, val_s, 0.90)
    assert tau_90 == pytest.approx(0.2)

    # Test evaluation with completely shifted labels/scores must reuse frozen tau_90 unchanged
    tasks = np.array(["a", "a", "b", "b"])
    y_test = np.array([1, 0, 1, 0])
    total_steps = np.array([18.0, 28.0, 8.0, 18.0])  # t=8 -> rem = [10, 20, 0, 10], sum=40
    scores_1 = np.array([0.25, 0.05, 0.5, 0.19])     # aborts idx 1 (rem 20) and idx 3 (rem 10) -> saved 30/40 = 75%
    scores_2 = np.array([0.01, 0.01, 0.01, 0.01])    # aborts all -> saved 40/40 = 100%, recall = 0%

    out1 = evaluate_global_early_abort_with_frozen_tau(
        tasks, y_test, total_steps, t_horizon=8,
        raw_scores=scores_1, hyb_scores=np.stack([scores_1]),
        raw_taus={"q90": tau_90}, hyb_taus_per_seed=[{"q90": tau_90}],
        n_boot=50, boot_seed=42, seeds=[42],
    )
    out2 = evaluate_global_early_abort_with_frozen_tau(
        tasks, y_test, total_steps, t_horizon=8,
        raw_scores=scores_2, hyb_scores=np.stack([scores_2]),
        raw_taus={"q90": tau_90}, hyb_taus_per_seed=[{"q90": tau_90}],
        n_boot=50, boot_seed=42, seeds=[42],
    )
    assert out1["by_val_quantile"]["q90"]["raw_tau"] == pytest.approx(tau_90)
    assert out2["by_val_quantile"]["q90"]["raw_tau"] == pytest.approx(tau_90)
    assert out1["by_val_quantile"]["q90"]["raw_qwen"]["attempt_recall_pct"] == pytest.approx(100.0)
    assert out1["by_val_quantile"]["q90"]["raw_qwen"]["remaining_steps_saved_pct"] == pytest.approx(75.0)
    assert out2["by_val_quantile"]["q90"]["raw_qwen"]["attempt_recall_pct"] == pytest.approx(0.0)
    assert out2["by_val_quantile"]["q90"]["raw_qwen"]["remaining_steps_saved_pct"] == pytest.approx(100.0)


def _mock_routing_inputs(delta: float, ci_lo: float, p_hyb: float, p_raw: float, g_hyb: float, g_raw: float):
    cells = {}
    pruning = {}
    glob = {}
    for b in ("10pct", "25pct", "100pct"):
        for t in (8, 12, 16):
            k = f"{b}_t{t}_nebius_test"
            cells[k] = {
                "within_task_auroc_macro": {
                    "delta_mean": delta,
                    "delta_mean_ci95": [ci_lo, delta + 0.02],
                }
            }
            pruning[k] = {
                "at_recall": {
                    "recall_90pct": {
                        "hybrid_jepa_mean_remaining_steps_saved_pct": p_hyb,
                        "raw_qwen_remaining_steps_saved_pct": p_raw,
                        "delta_mean_pp": p_hyb - p_raw,
                        "delta_mean_ci95": [p_hyb - p_raw - 1.0, p_hyb - p_raw + 1.0],
                    }
                }
            }
            glob[k] = {
                "at_recall_interpolated": {
                    "recall_90pct": {
                        "hybrid_jepa_mean_remaining_steps_saved_pct": g_hyb,
                        "raw_qwen_remaining_steps_saved_pct": g_raw,
                        "delta_mean_pp": g_hyb - g_raw,
                        "delta_mean_ci95": [g_hyb - g_raw - 1.0, g_hyb - g_raw + 1.0],
                    }
                }
            }
    return cells, pruning, glob


def test_routing_verdict_logic():
    c1, p1, g1 = _mock_routing_inputs(delta=0.002, ci_lo=-0.005, p_hyb=25.0, p_raw=20.0, g_hyb=25.0, g_raw=20.0)
    assert compute_routing_verdict(c1, p1, g1)["routing_verdict"] == "ROUTE_DIFFICULTY_PRIOR_ONLY"

    c2, p2, g2 = _mock_routing_inputs(delta=0.015, ci_lo=0.005, p_hyb=25.0, p_raw=20.0, g_hyb=25.0, g_raw=20.0)
    assert compute_routing_verdict(c2, p2, g2)["routing_verdict"] == "ROUTE_MARGINAL_SUB_TARGET"

    c3, p3, g3 = _mock_routing_inputs(delta=0.04, ci_lo=0.02, p_hyb=25.0, p_raw=26.0, g_hyb=25.0, g_raw=20.0)
    assert compute_routing_verdict(c3, p3, g3)["routing_verdict"] == "ROUTE_MARGINAL_SUB_TARGET"

    c4, p4, g4 = _mock_routing_inputs(delta=0.04, ci_lo=0.02, p_hyb=25.0, p_raw=20.0, g_hyb=25.0, g_raw=20.0)
    assert compute_routing_verdict(c4, p4, g4)["routing_verdict"] == "ROUTE_WITHIN_TASK_SIGNAL_CONFIRMED"


def test_saved_exp16a_artifact_schema_and_parity():
    out_path = ROOT / "results" / "exp16" / "exp16a_summary.json"
    manifest_path = ROOT / "results" / "exp16" / "artifacts.json"
    assert out_path.is_file(), "Missing results/exp16/exp16a_summary.json"
    assert manifest_path.is_file(), "Missing results/exp16/artifacts.json"
    assert out_path.stat().st_size <= 200_000
    raw_text = out_path.read_text(encoding="utf-8")
    assert re.search(r"[A-Za-z]:\\|Users[\\/]", raw_text) is None
    data = json.loads(raw_text)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["source_raw_sha256"] == manifest["files"]["exp16a_within_task_results.json"]["sha256"]
    assert data["execution"]["cpu_only"] is True
    assert data["execution"]["zero_training"] is True
    assert data["preflight_audit"]["n_prediction_files_verified"] == 27
    assert data["preflight_audit"]["all_sha256_verified"] is True
    assert data["preflight_audit"]["max_abs_parity_diff_vs_paired_json"] <= PARITY_TOL
    assert len(data["scoreboards"]) == 27
    assert data["routing_verdict"] in {
        "ROUTE_DIFFICULTY_PRIOR_ONLY",
        "ROUTE_MARGINAL_SUB_TARGET",
        "ROUTE_WITHIN_TASK_SIGNAL_CONFIRMED",
    }
