#!/usr/bin/env python3
"""CPU invariants for exp15 Step 2B Frozen-JEPA Linear Probe & Fusion Ablation."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
STEP2B = ROOT / "step2b"
sys.path.insert(0, str(STEP2B))

from run_exp15_step2b import EVAL_SPLITS, PARAM_BUDGET, PREFIX_TS  # noqa: E402
from run_exp15_step2b_frozen_probe_taskb import (  # noqa: E402
    ALL_ARM_NAMES,
    pool_z_bundle,
)
from run_exp15_step2b_pivot_taskb import TaskBPivotModel  # noqa: E402

PY = Path(sys.executable)
V1_SHA = "aecc32650ee3dc98d9fecf1e69b7fd0cbbfcf850f5b59158c5a6470d147293f5"
PIVOT_SHA = "e2b4ba22ab12dcd4bc865ffbbc22d6ebf5ea3485d15a2b2fad3b24461ec36478"


def test_frozen_probe_rich_strict_causality() -> None:
    torch.manual_seed(11)
    model = TaskBPivotModel(step_dim=32)
    model.eval()
    step_a = torch.randn(6, 16, 32)
    step_b = step_a.clone()
    step_b[:, 8:, :] = torch.randn(6, 8, 32) * 50.0
    issue = torch.randn(6, 32)
    mask_t8 = torch.zeros(6, 16)
    mask_t8[:, :8] = 1.0
    # Include a single-step edge case to verify z_vel stays finite zero
    mask_t8[0, 1:] = 0.0
    with torch.no_grad():
        _, za, _, _ = model.encode_prefix(step_a, issue, mask_t8)
        _, zb, _, _ = model.encode_prefix(step_b, issue, mask_t8)
        la, fa, ra = pool_z_bundle(za, mask_t8)
        lb, fb, rb = pool_z_bundle(zb, mask_t8)
    assert fa.shape == (6, 128 * 3) and ra.shape == (6, 128 * 5)
    assert torch.isfinite(la).all() and torch.isfinite(fa).all() and torch.isfinite(ra).all()
    assert float((la - lb).abs().max().item()) < 1e-6
    assert float((fa - fb).abs().max().item()) < 1e-6
    assert float((ra - rb).abs().max().item()) < 1e-6
    assert float(ra[0, -128:].abs().max().item()) == 0.0, "1-step trajectory velocity must be zero"


def test_frozen_probe_end_to_end_dry_run() -> None:
    cache = STEP2B / "cache_dry"
    out = STEP2B / "outputs" / "dry_run_frozen_probe_taskb.json"
    ckpt = STEP2B / "outputs" / "dry_run_fp_ckpts"
    ckpt.mkdir(parents=True, exist_ok=True)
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
    pt_path = ckpt / "pretrained_pivot_seed_42.pt"
    if pt_path.exists():
        pt_path.unlink()

    cmd = [
        str(PY),
        str(STEP2B / "run_exp15_step2b_frozen_probe_taskb.py"),
        "--pack-dir",
        str(ROOT),
        "--cache-dir",
        str(cache),
        "--out-json",
        str(out),
        "--checkpoint-dir",
        str(ckpt),
        "--seeds",
        "42",
        "--dry-run",
        "--cpu",
        "--max-rows",
        "192",
    ]
    print("RUN", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)

    assert pt_path.exists(), f"Missing saved .pt checkpoint: {pt_path}"
    obj = torch.load(pt_path, map_location="cpu", weights_only=False)
    assert "model_state_dict" in obj and "standardizer" in obj and "meta" in obj
    probe = TaskBPivotModel(int(obj["meta"]["dim"]))
    probe.load_state_dict(obj["model_state_dict"])

    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["step"] == "2B-frozen-probe-taskb"
    assert report["invariants"]["projector_layernorm"] is False
    assert report["invariants"]["total_steps_in_task_b_features"] is False
    assert report["invariants"]["repo_disjoint"] is True
    assert report["invariants"]["trainable_params_task_b"] <= PARAM_BUDGET
    assert report["invariants"]["no_end_to_end_finetuning"] is True

    def _check_no_nan(x, p="root"):
        if isinstance(x, float):
            assert np.isfinite(x), f"Non-finite at {p}: {x}"
        elif isinstance(x, dict):
            for k, v in x.items():
                _check_no_nan(v, f"{p}.{k}")
        elif isinstance(x, list):
            for i, v in enumerate(x):
                _check_no_nan(v, f"{p}[{i}]")

    _check_no_nan(report)
    tb = report["execution"]["train_budgets"]
    for t in PREFIX_TS:
        tk = f"t{t}"
        assert tb["10pct"]["task_b"][tk]["n_train_labeled"] < tb["25pct"]["task_b"][tk]["n_train_labeled"] < tb["100pct"]["task_b"][tk]["n_train_labeled"]

    for b in ("10pct", "25pct", "100pct"):
        for arm_name in ALL_ARM_NAMES:
            for t in PREFIX_TS:
                tk = f"t{t}"
                for sp in EVAL_SPLITS:
                    val = report["aggregate"]["arms_by_budget"][b][arm_name]["task_b"][tk]["splits"][sp]["mean"]
                    assert val is not None, (b, arm_name, tk, sp)


def test_prior_artifacts_untouched() -> None:
    v1 = STEP2B / "outputs" / "exp15_step2b_results.json"
    piv = STEP2B / "outputs" / "exp15_step2b_pivot_taskb_results.json"
    assert hashlib.sha256(v1.read_bytes()).hexdigest() == V1_SHA
    assert hashlib.sha256(piv.read_bytes()).hexdigest() == PIVOT_SHA


def main() -> None:
    tests = [
        test_frozen_probe_rich_strict_causality,
        test_frozen_probe_end_to_end_dry_run,
        test_prior_artifacts_untouched,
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
    print("ALL_FROZEN_PROBE_TESTS_PASSED", flush=True)


if __name__ == "__main__":
    main()
