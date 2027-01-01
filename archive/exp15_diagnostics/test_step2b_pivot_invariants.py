#!/usr/bin/env python3
"""CPU invariants for exp15 Step 2B Task B Dynamics Pivot."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
STEP2B = ROOT / "step2b"
sys.path.insert(0, str(STEP2B))

from run_exp15_step2b import (  # noqa: E402
    EVAL_SPLITS,
    PARAM_BUDGET,
    PREFIX_TS,
    assert_param_budget,
    assert_projector_unnormalized,
    count_trainable,
    effective_rank,
    projector_has_layernorm,
)
from run_exp15_step2b_pivot_taskb import (  # noqa: E402
    PIVOT_FORBIDDEN_COLS,
    TaskBPackData,
    TaskBPivotModel,
    TaskBStandardizer,
    assert_pivot_features_clean,
    jepa_pivot_loss,
)

PY = Path(sys.executable)


def test_pivot_projector_unnormalized() -> None:
    model = TaskBPivotModel(step_dim=64)
    assert not projector_has_layernorm(model.projector)
    assert not any(isinstance(m, nn.LayerNorm) for m in model.projector.modules())
    assert_projector_unnormalized(model)
    z = model.projector(torch.randn(8, 192) * 3.0)
    norms = z.norm(dim=-1)
    assert not torch.allclose(norms, torch.ones_like(norms), atol=1e-3), norms


def test_pivot_param_budget() -> None:
    model = TaskBPivotModel(step_dim=1536)
    n_params = assert_param_budget(model, "task_b_pivot")
    assert n_params == count_trainable(model)
    assert n_params <= PARAM_BUDGET, (n_params, PARAM_BUDGET)
    assert 1_300_000 <= n_params <= 1_600_000, f"Unexpected param count: {n_params}"
    print(f"  param_count={n_params}", flush=True)


def test_pivot_strict_causality() -> None:
    torch.manual_seed(7)
    model = TaskBPivotModel(step_dim=32)
    model.eval()
    step_a = torch.randn(4, 16, 32)
    step_b = step_a.clone()
    step_b[:, 6:, :] = torch.randn(4, 10, 32) * 25.0
    issue = torch.randn(4, 32)
    mask = torch.ones(4, 16)
    with torch.no_grad():
        _, za, _, _ = model.encode_prefix(step_a, issue, mask)
        _, zb, _, _ = model.encode_prefix(step_b, issue, mask)
    diff = float((za[:, :6, :] - zb[:, :6, :]).abs().max().item())
    assert diff < 1e-6, f"Future steps leaked into z_seq[:, :6]: max_abs_diff={diff}"
    # Verify masking future steps produces identical pooled prefix summary
    mask_t6 = torch.zeros(4, 16)
    mask_t6[:, :6] = 1.0
    with torch.no_grad():
        _, _, fa, la = model.encode_prefix(step_a, issue, mask_t6)
        _, _, fb, lb = model.encode_prefix(step_b, issue, mask_t6)
    assert float((fa - fb).abs().max().item()) < 1e-6
    assert float((la - lb).abs().max().item()) < 1e-6


def test_pivot_standardizer_train_only() -> None:
    rng = np.random.default_rng(123)

    class _FakePack:
        dim = 16

        def __init__(self, shift_val: float):
            splits = ["nebius_train"] * 12 + ["nebius_val"] * 4 + ["nebius_test"] * 4
            self.traj = pd.DataFrame({"split": splits})
            emb = rng.normal(0.0, 2.0, size=(20, 16, 16)).astype(np.float16)
            emb[12:] = (emb[12:].astype(np.float32) + shift_val).astype(np.float16)
            self.step_emb = emb
            self.step_mask = np.ones((20, 16), dtype=np.uint8)
            iss = rng.normal(1.0, 3.0, size=(20, 16)).astype(np.float32)
            iss[12:] += shift_val
            self.issue_emb_b = iss
            self.prefixes = {}
            for t in PREFIX_TS:
                nf = rng.uniform(0.0, 5.0, size=(20, 3)).astype(np.float32)
                nf[12:] += shift_val
                self.prefixes[t] = pd.DataFrame(
                    {
                        "split": splits,
                        "n_error_steps": nf[:, 0],
                        "n_test_steps": nf[:, 1],
                        "diff_churn_at_t": nf[:, 2],
                    }
                )

    p1 = _FakePack(shift_val=0.0)
    rng = np.random.default_rng(123)
    p2 = _FakePack(shift_val=1000.0)
    s1 = TaskBStandardizer.fit(p1)
    s2 = TaskBStandardizer.fit(p2)
    assert np.allclose(s1.step_mean, s2.step_mean, atol=0.0)
    assert np.allclose(s1.step_std, s2.step_std, atol=0.0)
    assert np.allclose(s1.issue_mean, s2.issue_mean, atol=0.0)
    assert np.allclose(s1.issue_std, s2.issue_std, atol=0.0)
    for t in PREFIX_TS:
        assert np.allclose(s1.num_mean[t], s2.num_mean[t], atol=0.0)
        assert np.allclose(s1.num_std[t], s2.num_std[t], atol=0.0)


def test_pivot_contrastive_idm_noncollapse_and_grad() -> None:
    torch.manual_seed(42)
    # 1) Gradient flow check into action_encoder, idm, encoder
    model = TaskBPivotModel(step_dim=32)
    B, T, D = 32, 8, 32
    # Construct correlated trajectory dynamics: x_{t+1} depends on structured random action u_t
    actions = torch.randn(B, T, D)
    step_seq = torch.zeros(B, T, D)
    step_seq[:, 0] = torch.randn(B, D) * 0.5
    for t in range(1, T):
        step_seq[:, t] = actions[:, t]
    issue = torch.randn(B, D) * 0.2
    mask = torch.ones(B, T)

    loss = jepa_pivot_loss(model, step_seq, issue, mask, use_iql=False)
    assert torch.isfinite(loss)
    loss.backward()
    for label, mod in (("action_encoder", model.action_encoder), ("idm", model.idm), ("step_proj", model.step_proj), ("gru", model.gru)):
        gnorm = sum(float(p.grad.norm().item()) for p in mod.parameters() if p.grad is not None)
        assert gnorm > 0.0, f"Zero gradient in {label}"

    # 2) 40 synthetic steps must drive IDM retrieval >> random and keep er_A, er_Z > 3.0
    torch.manual_seed(99)
    model = TaskBPivotModel(step_dim=32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    model.train()
    for _ in range(40):
        opt.zero_grad()
        l = jepa_pivot_loss(model, step_seq, issue, mask, use_iql=False)
        l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        _, z_seq, _, _ = model.encode_prefix(step_seq, issue, mask)
        a_seq = model.action_encoder(step_seq.reshape(B * T, D)).view(B, T, -1)
        hits, total = 0, 0
        z_all, a_all = [], []
        for t in range(T - 1):
            z_t, z_n = z_seq[:, t], z_seq[:, t + 1]
            a_n = a_seq[:, t + 1]
            a_hat = model.idm(z_t, z_n)
            sim = F.normalize(a_hat, dim=-1) @ F.normalize(a_n, dim=-1).T
            hits += int((sim.argmax(dim=-1) == torch.arange(B)).sum().item())
            total += B
            z_all.append(z_n)
            a_all.append(a_n)
        acc = hits / total
        er_a = effective_rank(torch.cat(a_all, dim=0))
        er_z = effective_rank(torch.cat(z_all, dim=0))
    print(f"  synthetic_40step: idm_acc={acc:.4f} (rand={1/B:.4f}) er_A={er_a:.2f} er_Z={er_z:.2f}", flush=True)
    assert acc > 0.30, f"IDM retrieval too low: {acc:.4f}"
    assert er_a > 3.0, f"Action space collapsed: er_A={er_a:.2f}"
    assert er_z > 3.0, f"Latent space collapsed: er_Z={er_z:.2f}"


def test_pivot_end_to_end_dry_run() -> None:
    cache = STEP2B / "cache_dry"
    out = STEP2B / "outputs" / "dry_run_pivot_taskb.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not (cache / "task_b_step_emb.npz").exists():
        subprocess.check_call(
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
    cmd = [
        str(PY),
        str(STEP2B / "run_exp15_step2b_pivot_taskb.py"),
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
    print("RUN", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)
    report = json.loads(out.read_text(encoding="utf-8"))
    for key in ("artifact", "experiment", "step", "execution", "invariants", "arms", "aggregate", "falsification"):
        assert key in report, key
    assert report["step"] == "2B-pivot-taskb"
    assert report["execution"]["dry_run"] is True
    assert report["invariants"]["projector_layernorm"] is False
    assert report["invariants"]["total_steps_in_task_b_features"] is False
    assert report["invariants"]["repo_disjoint"] is True
    assert report["invariants"]["train_only_standardization"] is True
    assert report["invariants"]["trainable_params_task_b"] <= PARAM_BUDGET
    assert_pivot_features_clean("ok", ["step_emb", "issue_emb", "n_error_steps"])
    for bad_col in PIVOT_FORBIDDEN_COLS:
        raised = False
        try:
            assert_pivot_features_clean("bad", [bad_col])
        except AssertionError:
            raised = True
        assert raised, f"Forbidden column {bad_col} was not rejected"

    def _check_no_nan(obj, path="root"):
        if isinstance(obj, float):
            assert np.isfinite(obj), f"Non-finite at {path}: {obj}"
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _check_no_nan(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _check_no_nan(v, f"{path}[{i}]")

    _check_no_nan(report)
    tb = report["execution"]["train_budgets"]
    for t in PREFIX_TS:
        tk = f"t{t}"
        assert tb["10pct"]["task_b"][tk]["n_train_labeled"] < tb["25pct"]["task_b"][tk]["n_train_labeled"] < tb["100pct"]["task_b"][tk]["n_train_labeled"]
    for sp in EVAL_SPLITS:
        for t in PREFIX_TS:
            tk = f"t{t}"
            assert report["aggregate"]["arm5"]["task_b"][tk]["splits"][sp]["mean"] is not None
            assert report["aggregate"]["arm5"]["frozen_z_probe"][tk]["splits"][sp]["mean"] is not None


def main() -> None:
    tests = [
        test_pivot_projector_unnormalized,
        test_pivot_param_budget,
        test_pivot_strict_causality,
        test_pivot_standardizer_train_only,
        test_pivot_contrastive_idm_noncollapse_and_grad,
        test_pivot_end_to_end_dry_run,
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
    print("ALL_PIVOT_TESTS_PASSED", flush=True)


if __name__ == "__main__":
    main()
