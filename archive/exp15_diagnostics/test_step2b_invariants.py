#!/usr/bin/env python3
"""CPU invariants for exp15 Step 2B. No LLM download, no GPU training."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
STEP2B = ROOT / "step2b"
sys.path.insert(0, str(STEP2B))

from extract_frozen_llm_features import (  # noqa: E402
    assert_no_leak_text,
    build_step_summary,
    estimate_full_cache_footprint,
    trajectory_step_summaries,
)
from run_exp15_step2b import (  # noqa: E402
    ACTION_DIM,
    EVAL_SPLITS,
    PARAM_BUDGET,
    PREFIX_TS,
    TASK_A_PRIMARY_SPLITS,
    ActionEncoder,
    InverseDynamics,
    TaskAModel,
    TaskBModel,
    UnnormalizedProjector,
    analytic_d0,
    assert_feature_matrix_clean,
    assert_param_budget,
    assert_projector_unnormalized,
    count_trainable,
    exact_epps_pulley_sigreg,
    exact_sadl_loss,
    projector_has_layernorm,
    verdict,
)

PY = Path(sys.executable)


def test_epps_pulley_d0_matches_closed_form() -> None:
    z = torch.zeros(32, 16)
    _, d0 = exact_epps_pulley_sigreg(z, num_slices=64, n_knots=17, t_max=3.0)
    expected = analytic_d0(32, n_knots=17, t_max=3.0)
    assert abs(float(d0.item()) - expected) < 1e-5, (float(d0.item()), expected)
    # D(0) analytic: empirical CF is identically 1, so the statistic equals N * sum w_eff (1-phi0)^2
    assert expected > 0.0


def test_sadl_supply_nonnegative() -> None:
    torch.manual_seed(0)
    H = torch.randn(48, 24)
    Z = torch.randn(48, 16)
    d_val, d0_val = exact_epps_pulley_sigreg(Z)
    S, stats = exact_sadl_loss(H, Z, d_val, d0_val)
    assert float(S.item()) >= -1e-8, float(S.item())
    assert stats["k_exc"] >= 0.0 and stats["k_tr"] >= 0.0


def test_projector_has_no_layernorm() -> None:
    proj = UnnormalizedProjector(32, 16)
    assert not projector_has_layernorm(proj)
    assert not any(isinstance(m, nn.LayerNorm) for m in proj.modules())
    model_a = TaskAModel(in_dim=40, test_dim=16)
    model_b = TaskBModel(step_in_dim=40)
    assert_projector_unnormalized(model_a)
    assert_projector_unnormalized(model_b)
    z = model_a.projector(torch.randn(4, 192))
    # Unnormalized: typical L2 norms are not identically 1.
    norms = z.norm(dim=-1)
    assert not torch.allclose(norms, torch.ones_like(norms), atol=1e-3)


def test_idm_gradients_flow_into_action_encoder() -> None:
    torch.manual_seed(1)
    action_enc = ActionEncoder(12, ACTION_DIM)
    idm = InverseDynamics()
    x_t = torch.randn(8, 12)
    z_t = torch.randn(8, 128)
    z_n = torch.randn(8, 128)
    a = action_enc(x_t)  # un-detached
    a_hat = idm(z_t, z_n)
    loss = torch.nn.functional.mse_loss(a_hat, a)
    loss.backward()
    grad_norm = 0.0
    for p in action_enc.parameters():
        if p.grad is not None:
            grad_norm += float(p.grad.norm().item())
    assert grad_norm > 0.0, grad_norm


def test_trainable_params_under_budget() -> None:
    # Real frozen dim is 1536; budget must hold at production width.
    model_a = TaskAModel(in_dim=1536 * 2 + 18, test_dim=1536)
    model_b = TaskBModel(step_in_dim=1536 * 2 + 3)
    n_a = assert_param_budget(model_a, "arm_task_a")
    n_b = assert_param_budget(model_b, "arm_task_b")
    assert n_a <= PARAM_BUDGET and n_b <= PARAM_BUDGET
    assert count_trainable(model_a) == n_a


def test_total_steps_never_enters_feature_matrices() -> None:
    assert_feature_matrix_clean("task_a", ["patch_emb", "issue_emb", "log_edited", "ast0"])
    assert_feature_matrix_clean("task_b", ["step_emb", "issue_emb", "n_error_steps"])
    raised = False
    try:
        assert_feature_matrix_clean("bad", ["patch_emb", "total_steps"])
    except AssertionError:
        raised = True
    assert raised
    summary = build_step_summary(1, "edit", "open file", "ok", "a.py", "", "", 0)
    assert "total_steps" not in summary
    assert_no_leak_text(summary, "unit")


def test_repo_disjoint_splits() -> None:
    man = json.loads((ROOT / "split_manifest.json").read_text(encoding="utf-8"))
    train = set(man["nebius_train"]["repos"])
    val = set(man["nebius_val"]["repos"])
    test = set(man["nebius_test"]["repos"])
    harbor = set(man["harbor_test_4b"]["repos"]) | set(man["harbor_test_9b"]["repos"])
    assert not (train & val)
    assert not (train & test)
    assert not (val & test)
    assert not ((train | val | test) & harbor)
    patches = pd.read_parquet(ROOT / "data" / "patch_test_outcomes.parquet", columns=["split", "repo"])
    by = {s: set(g["repo"].astype(str)) for s, g in patches.groupby("split")}
    assert not (by["nebius_train"] & by["nebius_val"])
    assert not (by["nebius_train"] & by["nebius_test"])
    assert not (by["nebius_val"] & by["nebius_test"])
    harbor_repos = by.get("harbor_test_4b", set()) | by.get("harbor_test_9b", set())
    assert not ((by["nebius_train"] | by["nebius_val"] | by["nebius_test"]) & harbor_repos)


def test_task_b_prefix_cannot_see_future_steps() -> None:
    class Row:
        step_idx = [1, 2, 3]
        tool_or_cmd_type = ["edit", "pytest", "submit"]
        action_snippet_256c = ["ACTION_SENTINEL_T1", "ACTION_SENTINEL_T2", "ACTION_SENTINEL_T3"]
        obs_snippet_512c = ["OBS_SENTINEL_T1", "OBS_SENTINEL_T2", "OBS_SENTINEL_T3"]
        touched_files = ["a.py", "b.py", "c.py"]
        error_sig = ["", "", ""]
        test_run_signal = ["", "pytest", ""]
        diff_churn_so_far = [0, 1, 2]
        n_stored_steps = 3

    summaries = trajectory_step_summaries(Row(), max_steps=16)
    assert len(summaries) == 3
    for t, summary in enumerate(summaries):
        assert f"ACTION_SENTINEL_T{t+1}" in summary
        assert f"OBS_SENTINEL_T{t+1}" in summary
        for future in range(t + 1, 3):
            assert f"ACTION_SENTINEL_T{future+1}" not in summary
            assert f"OBS_SENTINEL_T{future+1}" not in summary
        assert "total_steps" not in summary.lower()
        assert "n_stored_steps" not in summary.lower()


def test_verdict_enforces_plus_0_05_margin() -> None:
    v_fail_4pp = verdict(0.60, 0.56)
    assert v_fail_4pp["pass"] is False
    assert abs(v_fail_4pp["margin"] - 0.05) < 1e-12
    assert abs(v_fail_4pp["target"] - 0.61) < 1e-12
    assert abs(v_fail_4pp["delta"] - 0.04) < 1e-12

    v_fail_near = verdict(0.6099, 0.56)
    assert v_fail_near["pass"] is False

    v_pass_exact = verdict(0.61, 0.56)
    assert v_pass_exact["pass"] is True

    v_none = verdict(None, 0.56)
    assert v_none["pass"] is False
    assert v_none["reason"] == "metric_unavailable"


def test_colab_cache_footprint_estimate() -> None:
    est = estimate_full_cache_footprint(ROOT)
    assert est["n_patches"] == 72093, est["n_patches"]
    assert est["n_traj"] == 81636, est["n_traj"]
    assert est["projected_disk_gib_max"] < 6.0, est["projected_disk_gib_max"]
    assert est["projected_extract_vram_gb"] <= 24.0, est["projected_extract_vram_gb"]
    assert est["fits_6gb_cache_budget"] is True
    assert est["fits_colab_l4_vram_24gb"] is True
    assert est["fits_standard_drive_disk"] is True


def _run(cmd: list[str]) -> None:
    print("RUN", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def test_end_to_end_cpu_dry_run() -> None:
    cache = STEP2B / "cache_dry"
    out = STEP2B / "outputs" / "dry_run_results.json"
    cache.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            str(PY),
            str(STEP2B / "extract_frozen_llm_features.py"),
            "--pack-dir",
            str(ROOT),
            "--cache-dir",
            str(cache),
            "--synthetic",
            "--max-rows",
            "192",
        ]
    )
    meta = json.loads((cache / "feature_cache_meta.json").read_text(encoding="utf-8"))
    assert meta["synthetic"] is True
    assert meta["total_steps_in_task_a_features"] is False
    assert meta["causal_truncation"] is True
    _run(
        [
            str(PY),
            str(STEP2B / "run_exp15_step2b.py"),
            "--pack-dir",
            str(ROOT),
            "--cache-dir",
            str(cache),
            "--out-json",
            str(out),
            "--seeds",
            "42",
            "--dry-run",
            "--cpu",
            "--max-rows",
            "192",
        ]
    )
    report = json.loads(out.read_text(encoding="utf-8"))
    for key in ("artifact", "experiment", "step", "execution", "arms", "aggregate", "falsification"):
        assert key in report, key
    assert report["step"] == "2B"
    assert report["execution"]["dry_run"] is True
    assert report["execution"]["cpu_only"] is True
    assert report["invariants"]["total_steps_in_task_a_features"] is False
    assert report["invariants"]["projector_layernorm"] is False

    # Fix 1: strictly increasing 10% < 25% < 100% labeled counts with both classes present.
    tb = report["execution"]["train_budgets"]
    budgets = report["arms"][0]["budgets"]
    for b in ("10pct", "25pct", "100pct"):
        assert "arm3" in budgets[b] and "arm4" in budgets[b] and "arm5" in budgets[b]
        assert budgets[b]["n_train_labeled"] == tb[b]["n_train_labeled"]
        assert budgets[b]["n_train_unlabeled"] == tb[b]["n_train_unlabeled"]
        assert tb[b]["task_a"]["n_train_labeled_pos"] > 0 and tb[b]["task_a"]["n_train_labeled_neg"] > 0
        for t in PREFIX_TS:
            ct = tb[b]["task_b"][f"t{t}"]
            assert ct["n_train_labeled_pos"] > 0 and ct["n_train_labeled_neg"] > 0
    assert tb["10pct"]["n_train_labeled"] < tb["25pct"]["n_train_labeled"] < tb["100pct"]["n_train_labeled"]
    assert tb["10pct"]["n_train_unlabeled"] > tb["25pct"]["n_train_unlabeled"] > tb["100pct"]["n_train_unlabeled"] == 0
    for t in PREFIX_TS:
        k = f"t{t}"
        assert tb["10pct"]["task_b"][k]["n_train_labeled"] < tb["25pct"]["task_b"][k]["n_train_labeled"] < tb["100pct"]["task_b"][k]["n_train_labeled"]
        assert tb["10pct"]["task_b"][k]["n_train_unlabeled"] > tb["25pct"]["task_b"][k]["n_train_unlabeled"] > tb["100pct"]["task_b"][k]["n_train_unlabeled"] == 0

    # Fix 2: +0.05 margin enforced on every verdict and exact k=4 floors.
    fals = report["falsification"]
    assert fals["margin"] == 0.05

    def _check_verdicts(node, path="falsification"):
        if isinstance(node, dict):
            if "pass" in node:
                assert node.get("reason") != "metric_unavailable", f"unexpected metric_unavailable at {path}"
                assert node["value"] is not None, f"unexpected null value at {path}"
                assert abs(node["margin"] - 0.05) < 1e-12, path
                assert abs(node["target"] - (node["floor"] + 0.05)) < 1e-12, path
                expected = bool(node["value"] + 1e-12 >= node["floor"] + 0.05)
                assert node["pass"] is expected, (path, node)
            else:
                for k, v in node.items():
                    _check_verdicts(v, f"{path}.{k}")

    _check_verdicts(fals)
    bok4_h4 = fals["best_of_k"]["harbor_test_4b"]["k=4"]
    assert abs(bok4_h4["floor"] - 0.56) < 1e-12, bok4_h4
    assert abs(bok4_h4["patch_only_floor"] - 0.56) < 1e-12, bok4_h4
    assert abs(bok4_h4["step_ref_floor"] - 0.58) < 1e-12, bok4_h4
    assert abs(bok4_h4["target"] - 0.61) < 1e-12, bok4_h4
    assert abs(bok4_h4["step_ref_target"] - 0.63) < 1e-12, bok4_h4
    bok4_h9 = fals["best_of_k"]["harbor_test_9b"]["k=4"]
    assert abs(bok4_h9["floor"] - 0.66) < 1e-12, bok4_h9
    assert abs(bok4_h9["target"] - 0.71) < 1e-12, bok4_h9
    bok4_nq = fals["best_of_k"]["nebius_test_qualifying"]["k=4"]
    assert round(bok4_nq["floor"], 3) == 0.683, bok4_nq
    assert abs(bok4_nq["target"] - (bok4_nq["floor"] + 0.05)) < 1e-12, bok4_nq

    # Fix 3: explicit nebius_test_qualifying split alongside nebius_test with >=3 qualifying instances.
    assert report["execution"]["n_nebius_test_qualifying_instances"] >= 3
    assert report["execution"]["n_nebius_test_qualifying_instances_manifest"] == 252
    for b in ("10pct", "25pct", "100pct"):
        for sp in ("nebius_test", "nebius_test_qualifying"):
            blk3 = budgets[b]["arm3"]["task_a_resolve"]["splits"][sp]
            blk4 = budgets[b]["arm4"]["task_a"]["splits"][sp]
            blk5 = budgets[b]["arm5"]["task_a"]["splits"][sp]
            for blk in (blk3, blk4, blk5):
                assert blk["global"]["auroc"] is not None
                assert blk["within_task"]["mean_within_task_auroc"] is not None
                for k in ("k=1", "k=2", "k=4"):
                    assert blk["best_of_k"][k]["mean"] is not None

    # Fix 4: arm3.task_a_per_test populated across all budgets and splits.
    for b in ("10pct", "25pct", "100pct"):
        pt = budgets[b]["arm3"]["task_a_per_test"]
        assert pt.get("status") != "insufficient_train_tests", (b, pt)
        for sp in EVAL_SPLITS:
            assert pt["splits"][sp]["n_rows"] > 0, (b, sp)
            assert pt["splits"][sp]["flat"]["auroc"] is not None, (b, sp)

    # Fix 5: Task B in frozen_z and arm5_vs_controls across all 3 budgets.
    fz = fals["frozen_z"]
    assert fz["paper"] == "arXiv:2612.26987"
    for sp in TASK_A_PRIMARY_SPLITS:
        assert fz["task_a"][sp]["auroc"] is not None
        assert isinstance(fz["task_a"][sp]["clears_0_70"], bool)
    for t in PREFIX_TS:
        tk = f"t{t}"
        for sp in EVAL_SPLITS:
            assert fz["task_b"][tk][sp]["auroc"] is not None, (tk, sp)
            assert isinstance(fz["task_b"][tk][sp]["clears_0_70"], bool), (tk, sp)
    for b in ("10pct", "25pct", "100pct"):
        cmp_b = fals["arm5_vs_controls"][b]
        for sp in TASK_A_PRIMARY_SPLITS:
            row = cmp_b["task_a"][sp]
            for fld in ("arm5", "arm3", "arm4", "delta_vs_arm3", "delta_vs_arm4"):
                assert row[fld] is not None, (b, "task_a", sp, fld)
        for t in PREFIX_TS:
            tk = f"t{t}"
            for sp in EVAL_SPLITS:
                row = cmp_b["task_b"][tk][sp]
                for fld in ("arm5", "arm3", "arm4", "delta_vs_arm3", "delta_vs_arm4"):
                    assert row[fld] is not None, (b, tk, sp, fld)


def main() -> None:
    tests = [
        test_epps_pulley_d0_matches_closed_form,
        test_sadl_supply_nonnegative,
        test_projector_has_no_layernorm,
        test_idm_gradients_flow_into_action_encoder,
        test_trainable_params_under_budget,
        test_total_steps_never_enters_feature_matrices,
        test_repo_disjoint_splits,
        test_task_b_prefix_cannot_see_future_steps,
        test_verdict_enforces_plus_0_05_margin,
        test_colab_cache_footprint_estimate,
        test_end_to_end_cpu_dry_run,
    ]
    failed = []
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}", flush=True)
        except Exception as exc:
            failed.append((fn.__name__, exc))
            print(f"FAIL {fn.__name__}: {exc}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} tests failed: {[n for n, _ in failed]}")
    print("ALL_TESTS_PASSED", flush=True)


if __name__ == "__main__":
    main()
