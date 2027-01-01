"""Deterministic pure-NumPy/stdlib unit tests for Exp16 Experiment B."""
from __future__ import annotations

import copy
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "experiments" / "09_exp16_diagnostics"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from exp16b_behavioral_features import (
    ALL_EVAL_ARMS,
    ALL_SPLITS,
    FEATURE_NAMES,
    N_FEATURES,
    PREFIX_TS,
    build_within_task_pairwise_dataset,
    compute_exp16b_verdict,
    evaluate_arm_vs_raw_exact,
    extract_feature_vector,
    extract_prefix_behavioral_features,
    normalize_file_paths,
    parse_canonical_step,
    rank_fusion_within_task,
    within_task_rank_pct,
)
import exp16a_within_task_audit as exp16a


def _make_step(
    step_idx: int,
    tool: str,
    files: str = "",
    error_sig: str = "",
    test_sig: str = "",
    churn: int = 0,
    obs: str = "",
    act: str = "",
) -> dict:
    return {
        "step_idx": step_idx,
        "tool_or_cmd_type": tool,
        "touched_files": files,
        "error_sig": error_sig,
        "test_run_signal": test_sig,
        "diff_churn_so_far": churn,
        "obs_snippet_512c": obs,
        "action_snippet_256c": act,
    }


def test_strict_prefix_truncation_causality():
    base_nebius = [
        _make_step(i + 1, "open" if i % 3 == 0 else ("edit" if i % 3 == 1 else "pytest"),
                   files=f"pkg/mod_{i % 2}.py",
                   error_sig="Error:" if i % 4 == 0 else "",
                   test_sig="failed" if i % 3 == 2 else "",
                   churn=(i + 1) // 2,
                   obs="ValueError: bad" if i % 4 == 0 else "OK",
                   act="pytest tests/" if i % 3 == 2 else "edit pkg/mod_0.py")
        for i in range(20)
    ]
    base_harbor = [
        _make_step(i + 1, "bash_command:sed" if i % 2 == 0 else "bash_command:cat",
                   files="/testbed/django/forms.py",
                   error_sig="Traceback (most recent call last):" if i == 3 else "",
                   churn=i,
                   obs="Traceback (most recent call last):\nKeyError: 'x'" if i == 3 else "line 1",
                   act=("sed -n '1,20p' django/forms.py" if i % 4 == 0
                        else ("sed -i 's/a/b/' django/forms.py" if i % 4 == 2
                              else "cat > /tmp/fix.py << 'EOF'")))
        for i in range(20)
    ]

    for steps in (base_nebius, base_harbor):
        for t in PREFIX_TS:
            f_orig = extract_prefix_behavioral_features(steps, t)
            mutated = copy.deepcopy(steps)
            for k in range(t, len(mutated)):
                mutated[k] = {
                    "step_idx": k + 1,
                    "tool_or_cmd_type": "edit",
                    "touched_files": "evil/future.py,other/leak.py",
                    "error_sig": "SyntaxError:",
                    "test_run_signal": "passed",
                    "diff_churn_so_far": 99999,
                    "obs_snippet_512c": "100 passed\nSyntaxError: boom",
                    "action_snippet_256c": "pytest tests/all.py",
                    "total_steps": 500,
                }
            f_mut = extract_prefix_behavioral_features(mutated, t)
            assert f_orig == f_mut
            np.testing.assert_array_equal(
                extract_feature_vector(steps, t),
                extract_feature_vector(mutated, t),
            )


def test_canonical_parser_cross_scaffold_normalization():
    # Path normalization strips URLs, system paths, /testbed/, ./, a/, b/ and deduplicates
    paths = normalize_file_paths(
        "p://www.example.com,s://api.foo.com,/opt/conda/lib/a.py,/usr/lib/x.py,"
        "/root/commands/defaults.sh,/testbed/django/forms.py,a/django/forms.py,"
        "b/django/forms.py,./tests/test_forms.py,README"
    )
    assert paths == ("django/forms.py", "tests/test_forms.py")

    # Harbor sed -n is read_search with zero canonical churn even if raw diff_churn incremented
    p_sed_read = parse_canonical_step(
        _make_step(1, "bash_command:sed", files="/testbed/a.py", churn=5, act="sed -n '10,50p' a.py"),
        prev_raw_churn=4,
    )
    assert p_sed_read["tool_class"] == "read_search"
    assert p_sed_read["is_edit"] is False
    assert p_sed_read["step_churn"] == 0.0

    # Harbor sed -i is edit with canonical churn >= 1
    p_sed_edit = parse_canonical_step(
        _make_step(2, "bash_command:sed", files="/testbed/a.py", churn=5, act="sed -i 's/x/y/' a.py"),
        prev_raw_churn=5,
    )
    assert p_sed_edit["tool_class"] == "edit"
    assert p_sed_edit["is_edit"] is True
    assert p_sed_edit["step_churn"] == 1.0

    # Harbor cat read vs cat heredoc write
    p_cat_read = parse_canonical_step(
        _make_step(3, "bash_command:cat", files="/testbed/a.py", act="cat /testbed/a.py")
    )
    assert p_cat_read["tool_class"] == "read_search"
    assert p_cat_read["is_edit"] is False

    p_cat_write = parse_canonical_step(
        _make_step(4, "bash_command:cat", files="/tmp/fix.py", act="cat > /tmp/fix.py << 'EOF'\nprint(1)")
    )
    assert p_cat_write["tool_class"] == "edit"
    assert p_cat_write["sub_op"] == "create"
    assert p_cat_write["is_edit"] is True

    # Harbor ls with false-positive test_run_signal='ran' must stay read_search
    p_ls_ran = parse_canonical_step(
        _make_step(5, "bash_command:ls", files="tox.ini", test_sig="ran", act="ls -la")
    )
    assert p_ls_ran["tool_class"] == "read_search"
    assert p_ls_ran["is_test_run"] is False

    # Harbor cd && python -m pytest -> test_verify with explicit_test and fail/pass detection
    p_cd_pytest = parse_canonical_step(
        _make_step(6, "bash_command:cd", test_sig="failed", act="cd /testbed && python -m pytest tests/t.py", obs="1 failed")
    )
    assert p_cd_pytest["tool_class"] == "test_verify"
    assert p_cd_pytest["sub_op"] == "explicit_test"
    assert p_cd_pytest["is_test_run"] is True
    assert p_cd_pytest["is_test_fail"] is True
    assert p_cd_pytest["is_test_pass"] is False

    # Nebius primitives map identically
    assert parse_canonical_step(_make_step(1, "open", files="pkg/a.py"))["tool_class"] == "read_search"
    assert parse_canonical_step(_make_step(2, "search_dir", files="pkg/a.py"))["sub_op"] == "search"
    assert parse_canonical_step(_make_step(3, "edit", files="pkg/a.py", churn=3), prev_raw_churn=1)["step_churn"] == 2.0
    assert parse_canonical_step(_make_step(4, "create", files="pkg/b.py"))["sub_op"] == "create"
    p_py = parse_canonical_step(_make_step(5, "python", act="python repro.py", obs="all good"))
    assert p_py["tool_class"] == "test_verify"
    assert p_py["is_test_pass"] is True
    assert parse_canonical_step(_make_step(6, "submit"))["sub_op"] == "submit"
    assert parse_canonical_step(_make_step(7, "mark_task_complete:{}"))["sub_op"] == "submit"


def test_behavioral_feature_extractors_exact_synthetic():
    # Hand-calculated t=8 trajectory covering loops, error streak/recovery, fail->pass flip,
    # file revisit, edit oscillation, churn delta, and workflow transitions.
    steps = [
        _make_step(1, "open", files="a.py", churn=0),                                           # read_search|read_file|a.py
        _make_step(2, "open", files="a.py", churn=0),                                           # read_search|read_file|a.py (repeat, streak=2)
        _make_step(3, "edit", files="a.py", churn=2),                                           # edit|edit|a.py (churn=2)
        _make_step(4, "pytest", files="t.py", error_sig="Error:", test_sig="failed", churn=2, obs="ValueError: x"),  # test_verify fail err#1
        _make_step(5, "pytest", files="t.py", error_sig="Error:", test_sig="failed", churn=2, obs="ValueError: y"),  # test_verify fail err#2 (streak=2, repeat err=1)
        _make_step(6, "edit", files="a.py", churn=5),                                           # edit|edit|a.py (error recovery 5->6, oscillation of a.py, churn=3)
        _make_step(7, "pytest", files="t.py", test_sig="passed", churn=5, obs="1 passed"),      # test_verify pass (fail->pass flip!)
        _make_step(8, "submit", files="a.py", churn=5),                                         # shell_other|submit|a.py
    ]
    f = extract_prefix_behavioral_features(steps, 8)
    assert len(f) == N_FEATURES == 30

    # Family 1: sigs = [R:a, R:a, E:a, T:t, T:t, E:a, T:t, S:a]
    # counts: R:a=2, E:a=2, T:t=3, S:a=1 -> repeated positions = 7/8
    assert f["repeated_action_sig_rate"] == pytest.approx(7.0 / 8.0)
    assert f["max_consec_action_streak"] == pytest.approx(2.0)
    # bigrams: (R,R), (R,E), (E,T), (T,T), (T,E), (E,T), (T,S) -> 7 total, 6 unique -> 1/7
    assert f["bigram_repeat_rate"] == pytest.approx(1.0 / 7.0)
    assert f["unique_action_ratio"] == pytest.approx(4.0 / 8.0)
    # tool classes: read=2, edit=2, test=3, other=1
    expected_h = -((2/8)*math.log2(2/8) + (2/8)*math.log2(2/8) + (3/8)*math.log2(3/8) + (1/8)*math.log2(1/8))
    assert f["action_type_entropy"] == pytest.approx(expected_h)

    # Family 2
    assert f["error_step_rate"] == pytest.approx(2.0 / 8.0)
    assert f["repeated_identical_error_count"] == pytest.approx(1.0)
    assert f["max_consec_error_streak"] == pytest.approx(2.0)
    # early half [0..3]: 1 error -> 0.25; late half [4..7]: 1 error -> 0.25
    assert f["late_minus_early_error_rate"] == pytest.approx(0.0)
    assert f["error_recovery_transitions"] == pytest.approx(1.0)

    # Family 3
    assert f["test_run_count"] == pytest.approx(3.0)
    assert f["test_run_frac"] == pytest.approx(3.0 / 8.0)
    assert f["norm_time_to_first_test"] == pytest.approx(3.0 / 8.0)
    assert f["test_pass_count"] == pytest.approx(1.0)
    assert f["test_pass_rate"] == pytest.approx(1.0 / 3.0)
    assert f["fail_to_pass_flip"] == pytest.approx(1.0)
    assert f["last_test_passed"] == pytest.approx(1.0)

    # Family 4
    assert f["unique_files_count"] == pytest.approx(2.0)  # a.py, t.py
    assert f["file_revisit_ratio"] == pytest.approx((8 - 2) / 8.0)
    assert f["edit_step_frac"] == pytest.approx(2.0 / 8.0)
    assert f["norm_time_to_first_edit"] == pytest.approx(2.0 / 8.0)
    assert f["log1p_cum_diff_churn"] == pytest.approx(math.log1p(5.0))
    assert f["late_minus_early_churn_delta"] == pytest.approx(math.log1p(3.0) - math.log1p(2.0))
    assert f["edit_oscillation_proxy"] == pytest.approx(1.0)

    # Family 5
    assert f["read_search_step_frac"] == pytest.approx(2.0 / 8.0)
    assert f["trans_read_to_edit_rate"] == pytest.approx(1.0 / 7.0)   # 2->3
    assert f["trans_edit_to_test_rate"] == pytest.approx(2.0 / 7.0)   # 3->4, 6->7
    assert f["trans_test_to_edit_rate"] == pytest.approx(1.0 / 7.0)   # 5->6
    assert f["norm_steps_since_last_edit"] == pytest.approx(2.0 / 8.0)  # (7-5)/8
    assert f["norm_steps_since_last_test"] == pytest.approx(1.0 / 8.0)  # (7-6)/8


def test_pairwise_difference_builder_strictly_within_task_and_shift_invariant():
    rng = np.random.default_rng(7)
    tasks = np.array(["t_pos_only", "t_pos_only", "t_neg_only", "t_neg_only",
                      "t_a", "t_a", "t_a", "t_b", "t_b", "t_b", "t_b"])
    y = np.array([1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0])
    X = rng.normal(size=(len(y), 4))

    Xp, yp, wp, stats = build_within_task_pairwise_dataset(X, y, tasks)
    # t_a has 1*2=2 pairs, t_b has 2*2=4 pairs -> 6 raw pairs, 12 symmetric rows
    assert stats == {"n_tasks_both": 2, "n_raw_pairs": 6, "n_symmetric_rows": 12}
    assert Xp.shape == (12, 4)
    assert yp.sum() == 6 and (yp == 0).sum() == 6
    assert wp.mean() == pytest.approx(1.0)
    # Equal total weight per both-label task: t_a rows (0..3) vs t_b rows (4..11)
    assert wp[:4].sum() == pytest.approx(wp[4:].sum())

    # Adding arbitrary per-task offset must leave all pairwise difference vectors bit-identical
    task_offsets = {
        "t_pos_only": np.array([100.0, -50.0, 20.0, 5.0]),
        "t_neg_only": np.array([-90.0, 30.0, -10.0, 2.0]),
        "t_a": np.array([12.3, -4.5, 6.7, -8.9]),
        "t_b": np.array([-99.1, 44.2, -33.3, 11.4]),
    }
    X_shifted = np.vstack([X[i] + task_offsets[tasks[i]] for i in range(len(y))])
    Xp_s, yp_s, wp_s, stats_s = build_within_task_pairwise_dataset(X_shifted, y, tasks)
    assert stats_s == stats
    np.testing.assert_allclose(Xp_s, Xp, atol=1e-12)
    np.testing.assert_array_equal(yp_s, yp)
    np.testing.assert_allclose(wp_s, wp, atol=1e-12)


def test_zero_tuning_rank_fusion_invariance_and_parity():
    tasks = np.array(["a", "a", "a", "a", "b", "b", "b", "c"])
    sa = np.array([10.0, 20.0, 20.0, 50.0, -5.0, 0.0, 100.0, 42.0])
    sb = np.array([0.9, 0.1, 0.5, 0.2, 3.0, 1.0, 2.0, -9.0])

    fused = rank_fusion_within_task(tasks, sa, sb)
    assert np.all((fused >= 0.0) & (fused <= 1.0))
    # Singleton task gets exact 0.5
    assert fused[-1] == pytest.approx(0.5)
    # Exact parity with explicit 0.5 * rank_pct(A) + 0.5 * rank_pct(B)
    expected = 0.5 * within_task_rank_pct(tasks, sa) + 0.5 * within_task_rank_pct(tasks, sb)
    np.testing.assert_allclose(fused, expected, atol=1e-15)

    # Strictly monotonic transforms leave fused ranks unchanged
    sa_mono = np.exp(0.05 * sa) + 123.0
    sb_mono = 10.0 * sb - 7.0
    fused_mono = rank_fusion_within_task(tasks, sa_mono, sb_mono)
    np.testing.assert_allclose(fused_mono, fused, atol=1e-15)

    # 1D + 2D broadcasting preserves seed alignment
    sb_2d = np.stack([sb, sb[::-1], sb], axis=0)
    fused_2d = rank_fusion_within_task(tasks, sa, sb_2d)
    assert fused_2d.shape == (3, len(tasks))
    np.testing.assert_allclose(fused_2d[0], fused, atol=1e-15)
    np.testing.assert_allclose(fused_2d[2], fused, atol=1e-15)


def _mock_verdict_inputs(pure_wt_neb_ci: float, pure_h4_wt: float, pure_h4_ci: float, fus_ci: float):
    arm_results = {a: {} for a in ALL_EVAL_ARMS}
    tuning_logs = {}
    for b in ("100pct", "25pct", "10pct"):
        for t in PREFIX_TS:
            tk = f"{b}_t{t}"
            tuning_logs[tk] = {
                "behav_lr_pooled": {"val_within_task_macro_auroc": 0.55},
                "behav_lr_pairwise": {"val_within_task_macro_auroc": 0.62},
                "behav_gbdt_pooled": {"val_within_task_macro_auroc_mean": 0.58},
            }
            for sp in ("nebius_test", "harbor_test_4b", "harbor_test_9b"):
                key = f"{tk}_{sp}"
                for a in ALL_EVAL_ARMS:
                    if a == "behav_lr_pairwise":
                        wt = pure_h4_wt if sp == "harbor_test_4b" else 0.55
                        ci_lo = pure_wt_neb_ci if sp == "nebius_test" else (pure_h4_ci if sp == "harbor_test_4b" else -0.02)
                    elif a.startswith("rank_fusion_"):
                        wt = 0.64 if sp == "nebius_test" else 0.55
                        ci_lo = fus_ci if sp == "nebius_test" else -0.01
                    else:
                        wt = 0.52
                        ci_lo = -0.02
                    arm_results[a][key] = {
                        "metrics": {"within_task_auroc_macro": {"hybrid_jepa_mean": wt}},
                        "delta_vs_hybrid_jepa": {
                            "within_task_auroc_macro": {"delta_mean": ci_lo + 0.01, "delta_mean_ci95": [ci_lo, ci_lo + 0.03]}
                        },
                    }
    return arm_results, tuning_logs


def test_exp16b_verdict_logic():
    ar1, tl1 = _mock_verdict_inputs(pure_wt_neb_ci=0.01, pure_h4_wt=0.62, pure_h4_ci=0.01, fus_ci=-0.01)
    assert compute_exp16b_verdict(ar1, tl1)["exp16b_verdict"] == "BEHAVIORAL_BEATS_V3_CROSS_AGENT"

    ar2, tl2 = _mock_verdict_inputs(pure_wt_neb_ci=-0.01, pure_h4_wt=0.58, pure_h4_ci=-0.01, fus_ci=0.005)
    assert compute_exp16b_verdict(ar2, tl2)["exp16b_verdict"] == "BEHAVIORAL_COMPLEMENTS_V3"

    ar3, tl3 = _mock_verdict_inputs(pure_wt_neb_ci=-0.01, pure_h4_wt=0.62, pure_h4_ci=-0.01, fus_ci=-0.01)
    assert compute_exp16b_verdict(ar3, tl3)["exp16b_verdict"] == "BEHAVIORAL_SUB_V3_OR_CHANCE"


def test_evaluate_arm_vs_raw_exact_parity_with_exp16a():
    rng = np.random.default_rng(19)
    tasks = np.repeat([f"task_{i}" for i in range(10)], 6)
    y = rng.integers(0, 2, size=len(tasks))
    for i in range(10):
        y[i * 6] = 0
        y[i * 6 + 1] = 1
    rem = rng.integers(4, 25, size=len(tasks)).astype(np.float64)
    raw = rng.normal(size=len(tasks))
    cand = np.stack([raw + 0.25 * y + rng.normal(scale=0.3, size=len(tasks)) for _ in range(3)])

    ref = exp16a.evaluate_within_task_cell(
        tasks, y, rem, raw, cand, n_tasks_total=12, ks=(1, 2, 4), n_boot=200, boot_seed=42, seeds=[42, 123, 2026]
    )
    fast = evaluate_arm_vs_raw_exact(
        tasks, y, rem, raw, cand, n_tasks_total=12, ks=(1, 2, 4), n_boot=200, boot_seed=42, seeds=[42, 123, 2026]
    )
    assert fast["denominators"] == ref["denominators"]
    assert fast["within_task_auroc_macro"] == ref["within_task_auroc_macro"]
    assert fast["within_task_auroc_attempt_weighted"] == ref["within_task_auroc_attempt_weighted"]
    assert fast["pairwise_concordance_micro"] == ref["pairwise_concordance_micro"]
    assert fast["topk_both_label"] == ref["topk_both_label"]
    for subk in ("pooled_auroc", "between_task_prior_pooled_auroc", "centered_within_task_pooled_auroc"):
        assert fast["decomposition_all_active"][subk] == ref["decomposition_all_active"][subk]
    assert fast["decomposition_all_active"]["between_task_spearman_rho"]["raw_qwen"] == ref["decomposition_all_active"]["between_task_spearman_rho"]["raw_qwen"]
    assert fast["decomposition_all_active"]["between_task_spearman_rho"]["hybrid_jepa_mean"] == ref["decomposition_all_active"]["between_task_spearman_rho"]["hybrid_jepa_mean"]


def test_saved_exp16b_artifact_schema_and_hygiene():
    out_path = ROOT / "results" / "exp16" / "exp16b_summary.json"
    manifest_path = ROOT / "results" / "exp16" / "artifacts.json"
    assert out_path.is_file(), "Missing results/exp16/exp16b_summary.json"
    assert manifest_path.is_file(), "Missing results/exp16/artifacts.json"
    assert out_path.stat().st_size <= 200_000
    raw_text = out_path.read_text(encoding="utf-8")
    assert re.search(r"[A-Za-z]:\\|Users[\\/]", raw_text) is None
    data = json.loads(raw_text)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["source_raw_sha256"] == manifest["files"]["exp16b_behavioral_features_results.json"]["sha256"]
    assert data["execution"]["cpu_only"] is True
    assert data["execution"]["zero_gpu_training"] is True
    assert data["preflight_audit"]["n_v3_npz_verified"] == 27
    assert data["preflight_audit"]["all_sha256_verified"] is True
    assert data["preflight_audit"]["n_features"] == 30
    assert data["preflight_audit"]["feature_names"] == list(FEATURE_NAMES)

    assert len(data["scoreboards"]) == 27
    for key, cell in data["scoreboards"].items():
        for arm in ALL_EVAL_ARMS:
            assert arm in cell["arms"], (key, arm)

    cov = data["cross_scaffold_coverage_audit"]
    for t in PREFIX_TS:
        assert set(cov["tool_class_frac_by_horizon_split"][f"t{t}"].keys()) == set(ALL_SPLITS)

    uni = data["univariate_feature_transfer"]
    assert uni["n_features"] == 30
    assert len(uni["all_30_overall"]) == 30
    for t in PREFIX_TS:
        assert len(uni["top5_by_horizon"][f"t{t}"]) == 5

    assert len(data["hybrid_shift_orthogonality_100pct"]) == 9
    assert data["exp16b_verdict"] in {
        "BEHAVIORAL_BEATS_V3_CROSS_AGENT",
        "BEHAVIORAL_COMPLEMENTS_V3",
        "BEHAVIORAL_SUB_V3_OR_CHANCE",
    }
