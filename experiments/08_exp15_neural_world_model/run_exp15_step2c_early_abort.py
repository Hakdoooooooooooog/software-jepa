#!/usr/bin/env python3
"""exp15c: Operational Early-Abort & Parallel Rollout Pruning Evaluation.

Reuses the locked pretrained 1.41M GRU-JEPA checkpoints from exp15-Neural
(pretrained_pivot_seed_{42,123,2026}.pt) and cached frozen Qwen2.5-Coder-1.5B
embeddings (zero re-extraction, zero encoder retraining).

Evaluates 3 strictly causal operational compute-savings analyses across
3 locked seeds [42, 123, 2026], budgets {100pct, 10pct}, and horizons t in {8, 12, 16}:
  1. Single-rollout early-abort Pareto frontier (val-calibrated quantile
     thresholds tau_q for q in {0.20, 0.30, 0.40, 0.50, 0.60, 0.70}; zero test
     peeking; active-pool AND full-episode step-savings accounting).
  2. Parallel rollout pruning (run N active rollouts to step t, keep top-k for
     k in {1, 2, 4, 8}; exact hypergeometric blind random-k and iso-compute
     blind baselines).
  3. Monitor inference latency (GPU + CPU batched & single-trajectory ms/traj)
     and resolved-vs-failed step-length asymmetry.

Strict leakage rule: total_steps is NEVER passed to any feature matrix or model;
it is read strictly inside post-hoc operational step accounting.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

_STEP2B_DIR = str(Path(__file__).resolve().parent)
if _STEP2B_DIR not in sys.path:
    sys.path.insert(0, _STEP2B_DIR)

from run_exp15_step2b import (  # noqa: E402
    EVAL_SPLITS,
    SEEDS_DEFAULT,
    _df_prefix_numeric,
    _map_traj_rows,
    assert_param_budget,
    assert_projector_unnormalized,
    auroc_safe,
    device_of,
    prefix_features,
    require_valid_train_mask,
    seed_mean_ci,
    set_seed,
)
from run_exp15_step2b_frozen_probe_taskb import (  # noqa: E402
    FULL_CS,
    _split_frames_for_horizon,
    extract_frozen_z_bundle,
)
from run_exp15_step2b_pivot_taskb import (  # noqa: E402
    PIVOT_FORBIDDEN_COLS,
    TaskBPackData,
    TaskBPivotModel,
    TaskBStandardizer,
    _backup_file_atomic,
    _write_json_atomic,
    assert_pivot_features_clean,
    task_b_batch_tensors,
    tune_logreg_expanded,
)

PREFIX_TS = (8, 12, 16)
ABORT_QUANTILES = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70)
HEADLINE_QS = (0.40, 0.50)
BUDGET_SPECS = (("100pct", "label_mask_100pct"), ("10pct", "label_mask_10pct"))
MONITOR_ARMS = (
    "step2a_tfidf_num",
    "arm4_random_gru_plus_num",
    "arm3_raw_full",
    "arm5_frozen_z_plus_num",
    "arm5_hybrid_fusion",
)
TFIDF_CS = (0.01, 0.1, 0.3, 1.0, 3.0, 10.0)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_locked_checkpoint(
    ckpt_dir: Path,
    drive_backup_dir: Path | None,
    seed: int,
    expected_dim: int,
    device: torch.device,
) -> tuple[TaskBPivotModel, str, str]:
    name = f"pretrained_pivot_seed_{seed}.pt"
    candidates = [ckpt_dir / name]
    if drive_backup_dir is not None and drive_backup_dir != ckpt_dir:
        candidates.append(drive_backup_dir / name)
    for path in candidates:
        if path.exists():
            obj = torch.load(path, map_location="cpu", weights_only=False)
            meta = obj.get("meta") or {}
            if int(meta.get("dim", -1)) != int(expected_dim):
                raise RuntimeError(f"Checkpoint dim mismatch in {path}: {meta.get('dim')} != {expected_dim}")
            model = TaskBPivotModel(expected_dim).to(device)
            model.load_state_dict({k: v.to(device) for k, v in obj["model_state_dict"].items()})
            assert_projector_unnormalized(model)
            assert_param_budget(model, f"exp15c_seed_{seed}")
            model.eval()
            sha16 = _sha256_file(path)[:16]
            print(f"[ckpt] loaded {path} (sha16={sha16})", flush=True)
            return model, name, sha16
    raise FileNotFoundError(f"Missing locked checkpoint {name} in {candidates}")


def _load_posthoc_steps_map(pack_dir: Path) -> tuple[pd.DataFrame, dict[str, float]]:
    df = pd.read_parquet(
        pack_dir / "data" / "trajectory_prefixes.parquet",
        columns=["split", "instance_id", "attempt_id", "target", "reward_null", "total_steps"],
    )
    if "reward_null" in df.columns:
        df = df[~df["reward_null"].astype(bool)].reset_index(drop=True)
    steps_map = dict(zip(df["attempt_id"].astype(str).tolist(), df["total_steps"].astype(float).tolist()))
    return df, steps_map


def _inactive_split_stats(steps_df: pd.DataFrame, active_df: pd.DataFrame, split: str) -> dict[str, Any]:
    df_all = steps_df[steps_df["split"].astype(str) == split]
    active_ids = set(active_df["attempt_id"].astype(str).tolist())
    inact = df_all[~df_all["attempt_id"].astype(str).isin(active_ids)]
    return {
        "n_full": int(len(df_all)),
        "n_active": int(len(active_df)),
        "n_inactive": int(len(inact)),
        "inactive_steps": float(inact["total_steps"].astype(float).sum()),
        "inactive_pos": float(inact["target"].astype(float).sum()),
    }


def _step_length_asymmetry(pack: TaskBPackData, steps_df: pd.DataFrame, steps_map: dict[str, float]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sp in EVAL_SPLITS:
        df = steps_df[steps_df["split"].astype(str) == sp]
        pos = df[df["target"].astype(int) == 1]["total_steps"].astype(float)
        neg = df[df["target"].astype(int) == 0]["total_steps"].astype(float)
        entry: dict[str, Any] = {
            "full": {
                "n": int(len(df)),
                "pos_mean": float(pos.mean()),
                "pos_median": float(pos.median()),
                "neg_mean": float(neg.mean()),
                "neg_median": float(neg.median()),
                "neg_over_pos_ratio": float(neg.mean() / max(pos.mean(), 1e-9)),
            }
        }
        for t in PREFIX_TS:
            p_df = pack.prefixes[t]
            sub = p_df[p_df["split"].astype(str) == sp]
            if "reward_null" in sub.columns:
                sub = sub[~sub["reward_null"].astype(bool)]
            sub_ts = np.array([steps_map[a] for a in sub["attempt_id"].astype(str)], dtype=np.float64)
            sub_y = sub["target"].to_numpy(dtype=np.int64)
            pp = pd.Series(sub_ts[sub_y == 1])
            nn = pd.Series(sub_ts[sub_y == 0])
            entry[f"t{t}"] = {
                "n_active": int(len(sub)),
                "n_total": int(len(df)),
                "active_frac": float(len(sub) / max(len(df), 1)),
                "pos_mean": float(pp.mean()),
                "neg_mean": float(nn.mean()),
                "neg_over_pos_ratio": float(nn.mean() / max(pp.mean(), 1e-9)),
                "mean_remaining_if_neg": float((nn - t).clip(lower=0).mean()),
                "mean_remaining_if_pos": float((pp - t).clip(lower=0).mean()),
            }
        out[sp] = entry
    return out


# ---------------------------------------------------------------------------
# Fit Causal Linear Probes (Return Raw Validation & Eval Scores)
# ---------------------------------------------------------------------------

def _fit_dense_probe_scores(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_ev_map: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[np.ndarray, dict[str, np.ndarray], float, float]:
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    clf, best_C, val_auc = tune_logreg_expanded(X_tr_s, y_tr, X_va_s, y_va, device=device, Cs=FULL_CS)
    va_scores = clf.predict_proba(X_va_s)[:, 1].astype(np.float64)
    ev_scores = {
        sp: clf.predict_proba(scaler.transform(X_ev))[:, 1].astype(np.float64)
        for sp, X_ev in X_ev_map.items()
    }
    del clf, X_tr_s, X_va_s
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return va_scores, ev_scores, float(best_C), float(val_auc)


def _load_prefix_text_map(pack_dir: Path, t_horizon: int) -> dict[str, str]:
    df = pd.read_parquet(
        pack_dir / "data" / f"trajectory_prefix_t{t_horizon}.parquet",
        columns=["attempt_id", "prefix_text"],
    )
    return dict(zip(df["attempt_id"].astype(str).tolist(), df["prefix_text"].fillna("").astype(str).tolist()))


def _fit_tfidf_num_scores(
    df_tr: pd.DataFrame,
    tr_mask: np.ndarray,
    df_va: pd.DataFrame,
    ev_dfs: dict[str, pd.DataFrame],
    text_map: dict[str, str],
) -> tuple[np.ndarray, dict[str, np.ndarray], float, float]:
    assert_pivot_features_clean("tfidf_num", ["prefix_text", "n_error_steps", "n_test_steps", "log_churn"])
    tr_sub = df_tr.loc[tr_mask]
    y_tr = tr_sub["target"].to_numpy().astype(np.int64)
    y_va = df_va["target"].to_numpy().astype(np.int64)

    vec = TfidfVectorizer(max_features=4000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
    X_tr_txt = vec.fit_transform([text_map.get(a, "") for a in tr_sub["attempt_id"].astype(str)])
    X_va_txt = vec.transform([text_map.get(a, "") for a in df_va["attempt_id"].astype(str)])

    num_scaler = StandardScaler()
    X_tr_num = sparse.csr_matrix(num_scaler.fit_transform(_df_prefix_numeric(tr_sub)))
    X_va_num = sparse.csr_matrix(num_scaler.transform(_df_prefix_numeric(df_va)))
    X_tr = sparse.hstack([X_tr_txt, X_tr_num], format="csr")
    X_va = sparse.hstack([X_va_txt, X_va_num], format="csr")

    best_C, best_auc, best_clf = TFIDF_CS[0], -1.0, None
    for C in TFIDF_CS:
        clf = LogisticRegression(C=C, solver="lbfgs", max_iter=500, random_state=42)
        clf.fit(X_tr, y_tr)
        va_p = clf.predict_proba(X_va)[:, 1]
        auc = auroc_safe(y_va, va_p)
        if auc is not None and auc > best_auc:
            best_auc, best_C, best_clf = float(auc), float(C), clf

    assert best_clf is not None
    va_scores = best_clf.predict_proba(X_va)[:, 1].astype(np.float64)
    ev_scores: dict[str, np.ndarray] = {}
    for sp, df_ev in ev_dfs.items():
        X_ev = sparse.hstack([
            vec.transform([text_map.get(a, "") for a in df_ev["attempt_id"].astype(str)]),
            sparse.csr_matrix(num_scaler.transform(_df_prefix_numeric(df_ev))),
        ], format="csr")
        ev_scores[sp] = best_clf.predict_proba(X_ev)[:, 1].astype(np.float64)
    return va_scores, ev_scores, float(best_C), float(best_auc)


# ---------------------------------------------------------------------------
# Policy 1: Single-Rollout Val-Calibrated Early-Abort Accounting
# ---------------------------------------------------------------------------

def _bootstrap_abort_ci(
    inst_ids: np.ndarray,
    total_steps: np.ndarray,
    target: np.ndarray,
    aborted: np.ndarray,
    t_horizon: int,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, list[float]]:
    uniq, inv = np.unique(inst_ids, return_inverse=True)
    n_tasks = len(uniq)
    exec_steps = np.where(aborted, float(t_horizon), total_steps)
    surv_pos = np.where(aborted, 0.0, target)

    full_per_t = np.bincount(inv, weights=total_steps, minlength=n_tasks)
    exec_per_t = np.bincount(inv, weights=exec_steps, minlength=n_tasks)
    tot_pos_per_t = np.bincount(inv, weights=target, minlength=n_tasks)
    surv_pos_per_t = np.bincount(inv, weights=surv_pos, minlength=n_tasks)
    abort_per_t = np.bincount(inv, weights=aborted.astype(float), minlength=n_tasks)
    cnt_per_t = np.bincount(inv, minlength=n_tasks).astype(float)

    saved_b, rec_b, diff_b = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n_tasks, size=n_tasks)
        sf = full_per_t[idx].sum()
        se = exec_per_t[idx].sum()
        tp = tot_pos_per_t[idx].sum()
        sp = surv_pos_per_t[idx].sum()
        ab = abort_per_t[idx].sum()
        cn = cnt_per_t[idx].sum()
        if sf <= 0 or tp <= 0 or cn <= 0:
            continue
        ab_rate = ab / cn
        rec_pct = 100.0 * sp / tp
        saved_b.append(100.0 * (1.0 - se / sf))
        rec_b.append(rec_pct)
        diff_b.append(rec_pct - 100.0 * (1.0 - ab_rate))

    def _ci(arr: list[float]) -> list[float]:
        if not arr:
            return [0.0, 0.0]
        return [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))]

    return {
        "steps_saved_ci95": _ci(saved_b),
        "recall_retained_ci95": _ci(rec_b),
        "recall_minus_random_ci95": _ci(diff_b),
    }


def simulate_early_abort(
    df_ev: pd.DataFrame,
    scores: np.ndarray,
    val_scores: np.ndarray,
    t_horizon: int,
    inactive_stats: dict[str, Any],
    steps_map: dict[str, float],
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    # total_steps is accessed ONLY here in post-hoc step accounting.
    tot_s = np.array([steps_map[a] for a in df_ev["attempt_id"].astype(str)], dtype=np.float64)
    y = df_ev["target"].to_numpy(dtype=np.float64)
    inst_ids = df_ev["instance_id"].astype(str).to_numpy()
    auc = auroc_safe(y.astype(np.int64), scores)
    steps_full_active = float(tot_s.sum())
    pos_active = float(y.sum())
    steps_full_all = steps_full_active + inactive_stats["inactive_steps"]
    pos_all = pos_active + inactive_stats["inactive_pos"]

    by_q: dict[str, Any] = {}
    for q in ABORT_QUANTILES:
        qk = f"q{int(round(q * 100)):02d}"
        tau = float(np.quantile(val_scores, q))
        aborted = scores < tau
        exec_s = np.where(aborted, float(t_horizon), tot_s)
        surv_pos = np.where(aborted, 0.0, y)

        abort_rate = float(aborted.mean())
        steps_exec_active = float(exec_s.sum())
        steps_saved_active_pct = 100.0 * (1.0 - steps_exec_active / max(steps_full_active, 1e-9))
        recall_active_pct = 100.0 * float(surv_pos.sum()) / max(pos_active, 1e-9)

        # Random abort at identical realized abort rate
        rand_exec_active = (1.0 - abort_rate) * steps_full_active + abort_rate * (len(tot_s) * float(t_horizon))
        rand_saved_active_pct = 100.0 * (1.0 - rand_exec_active / max(steps_full_active, 1e-9))
        rand_recall_active_pct = 100.0 * (1.0 - abort_rate)

        # Full-episode accounting (trajectories finishing before t remain untouched)
        steps_exec_all = steps_exec_active + inactive_stats["inactive_steps"]
        steps_saved_all_pct = 100.0 * (1.0 - steps_exec_all / max(steps_full_all, 1e-9))
        recall_all_pct = 100.0 * (float(surv_pos.sum()) + inactive_stats["inactive_pos"]) / max(pos_all, 1e-9)

        kept_mask = ~aborted
        resolve_kept = float(y[kept_mask].mean()) if kept_mask.any() else 0.0
        entry: dict[str, Any] = {
            "val_quantile": float(q),
            "tau": tau,
            "abort_rate_pct": 100.0 * abort_rate,
            "steps_saved_active_pct": float(steps_saved_active_pct),
            "recall_retained_active_pct": float(recall_active_pct),
            "random_steps_saved_active_pct": float(rand_saved_active_pct),
            "random_recall_active_pct": float(rand_recall_active_pct),
            "recall_minus_random_pp": float(recall_active_pct - rand_recall_active_pct),
            "steps_saved_minus_random_pp": float(steps_saved_active_pct - rand_saved_active_pct),
            "steps_saved_full_pct": float(steps_saved_all_pct),
            "recall_retained_full_pct": float(recall_all_pct),
            "resolve_rate_kept_pct": 100.0 * resolve_kept,
            "base_resolve_rate_active_pct": 100.0 * float(y.mean()),
            "steps_full_active": steps_full_active,
            "steps_exec_active": steps_exec_active,
            "steps_full_all": steps_full_all,
            "steps_exec_all": steps_exec_all,
        }
        if q in HEADLINE_QS and n_boot > 0:
            entry.update(_bootstrap_abort_ci(inst_ids, tot_s, y, aborted, t_horizon, n_boot, rng))
        by_q[qk] = entry

    return {
        "auroc": None if auc is None else float(auc),
        "n_active": int(len(df_ev)),
        "n_full": int(inactive_stats["n_full"]),
        "by_q": by_q,
    }


# ---------------------------------------------------------------------------
# Policy 2: Parallel Rollout Pruning (Run N to t, Keep Top-k)
# ---------------------------------------------------------------------------

def _hypergeom_pass_at_k(n: int, r: int, k: int) -> float:
    if r <= 0:
        return 0.0
    if k >= n or r > (n - k):
        return 1.0
    return 1.0 - math.comb(n - r, k) / math.comb(n, k)


def simulate_parallel_pruning(
    df_ev: pd.DataFrame,
    scores: np.ndarray,
    t_horizon: int,
    min_n: int,
    ks: tuple[int, ...],
    steps_map: dict[str, float],
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    work = pd.DataFrame({
        "instance_id": df_ev["instance_id"].astype(str).to_numpy(),
        "target": df_ev["target"].to_numpy(dtype=np.int64),
        "total_steps": np.array([steps_map[a] for a in df_ev["attempt_id"].astype(str)], dtype=np.float64),
        "score": scores.astype(np.float64),
    })
    tasks = []
    for inst_id, grp in work.groupby("instance_id", sort=True):
        if len(grp) < min_n:
            continue
        order = np.argsort(-grp["score"].to_numpy(), kind="mergesort")
        y_ord = grp["target"].to_numpy()[order]
        s_ord = grp["total_steps"].to_numpy()[order]
        tasks.append((inst_id, y_ord, s_ord))

    n_tasks = len(tasks)
    if n_tasks == 0:
        return {"n_tasks": 0, "min_n": min_n, "by_k": {}}

    full_steps = float(sum(s.sum() for _, _, s in tasks))
    total_rollouts = int(sum(len(y) for _, y, _ in tasks))
    mean_step_per_rollout = full_steps / max(total_rollouts, 1)
    full_pass = float(np.mean([float(y.max()) for _, y, _ in tasks]))

    # Analytic blind random curve pass@m for m = 1..max_n for iso-compute lookup
    max_n = max(len(y) for _, y, _ in tasks)
    blind_curve = [
        float(np.mean([_hypergeom_pass_at_k(len(y), int(y.sum()), min(m, len(y))) for _, y, _ in tasks]))
        for m in range(1, max_n + 1)
    ]

    by_k: dict[str, Any] = {}
    for k in ks:
        kept_pass = np.zeros(n_tasks, dtype=np.float64)
        blind_k = np.zeros(n_tasks, dtype=np.float64)
        exec_steps_arr = np.zeros(n_tasks, dtype=np.float64)
        full_steps_arr = np.zeros(n_tasks, dtype=np.float64)
        for i, (_, y_ord, s_ord) in enumerate(tasks):
            n_i = len(y_ord)
            kk = min(k, n_i)
            kept_pass[i] = float(y_ord[:kk].max())
            blind_k[i] = _hypergeom_pass_at_k(n_i, int(y_ord.sum()), kk)
            exec_steps_arr[i] = float(s_ord[:kk].sum() + (n_i - kk) * float(t_horizon))
            full_steps_arr[i] = float(s_ord.sum())

        steps_exec = float(exec_steps_arr.sum())
        steps_saved_pct = 100.0 * (1.0 - steps_exec / max(full_steps, 1e-9))
        compute_frac_pct = 100.0 * steps_exec / max(full_steps, 1e-9)

        # Effective blind rollout count at identical compute budget
        m_eff = (steps_exec / max(n_tasks, 1)) / max(mean_step_per_rollout, 1e-9)
        m_lo = max(1, min(max_n, int(math.floor(m_eff))))
        m_hi = max(1, min(max_n, int(math.ceil(m_eff))))
        frac = max(0.0, min(1.0, m_eff - m_lo))
        iso_blind = blind_curve[m_lo - 1] * (1.0 - frac) + blind_curve[m_hi - 1] * frac

        ci_lo, ci_hi = float(kept_pass.mean()), float(kept_pass.mean())
        iso_diff_lo, iso_diff_hi = 0.0, 0.0
        blind_diff_lo, blind_diff_hi = 0.0, 0.0
        if n_boot > 0:
            boots = []
            blind_diff_boots = []
            for _ in range(n_boot):
                idx = rng.integers(0, n_tasks, size=n_tasks)
                kp_b = float(kept_pass[idx].mean())
                bk_b = float(blind_k[idx].mean())
                boots.append(kp_b)
                blind_diff_boots.append(100.0 * (kp_b - bk_b))
            ci_lo = float(np.quantile(boots, 0.025))
            ci_hi = float(np.quantile(boots, 0.975))
            iso_diff_lo = 100.0 * (ci_lo - iso_blind)
            iso_diff_hi = 100.0 * (ci_hi - iso_blind)
            blind_diff_lo = float(np.quantile(blind_diff_boots, 0.025))
            blind_diff_hi = float(np.quantile(blind_diff_boots, 0.975))

        by_k[f"k{k}"] = {
            "k": int(k),
            "pass_at_k_pct": 100.0 * float(kept_pass.mean()),
            "pass_at_k_ci95": [100.0 * ci_lo, 100.0 * ci_hi],
            "blind_random_k_pct": 100.0 * float(blind_k.mean()),
            "gain_vs_blind_k_pp": 100.0 * float(kept_pass.mean() - blind_k.mean()),
            "gain_vs_blind_k_ci95": [blind_diff_lo, blind_diff_hi],
            "blind_iso_compute_pct": 100.0 * float(iso_blind),
            "gain_vs_iso_compute_pp": 100.0 * float(kept_pass.mean() - iso_blind),
            "gain_vs_iso_ci95": [iso_diff_lo, iso_diff_hi],
            "iso_effective_rollouts": float(m_eff),
            "steps_saved_pct": float(steps_saved_pct),
            "compute_frac_pct": float(compute_frac_pct),
            "steps_full": full_steps,
            "steps_exec": steps_exec,
        }

    return {
        "n_tasks": int(n_tasks),
        "min_n": int(min_n),
        "mean_rollouts_per_task": float(total_rollouts / max(n_tasks, 1)),
        "mean_step_per_rollout": float(mean_step_per_rollout),
        "full_n_pass_pct": 100.0 * full_pass,
        "by_k": by_k,
    }


# ---------------------------------------------------------------------------
# Inference Latency Benchmark
# ---------------------------------------------------------------------------

def benchmark_monitor_latency(
    model: TaskBPivotModel,
    pack: TaskBPackData,
    std: TaskBStandardizer,
    device: torch.device,
) -> dict[str, Any]:
    df_ev = pack.prefixes[16]
    df_ev = df_ev[df_ev["split"].astype(str) == "nebius_test"].reset_index(drop=True).iloc[:512]
    n = len(df_ev)
    traj_rows = _map_traj_rows(pack, df_ev["attempt_id"])
    num_z = np.zeros((n, 3), dtype=np.float32)
    y_z = np.zeros(n, dtype=np.int64)
    step_n, issue_n, mask_t, _, _ = task_b_batch_tensors(pack, std, traj_rows, num_z, y_z, 16, device)
    head_387 = torch.nn.Linear(387, 1).to(device).eval()
    head_4611 = torch.nn.Linear(4611, 1).to(device).eval()
    raw_feat = torch.randn(n, 4611, device=device)
    num_t = torch.zeros(n, 3, device=device)

    out: dict[str, Any] = {"n_samples": int(n), "horizon": 16}
    if device.type == "cuda":
        # Batched GPU forward pass (GRU-JEPA + 387d probe)
        with torch.no_grad():
            for _ in range(10):
                _, z_seq, _, _ = model.encode_prefix(step_n, issue_n, mask_t)
                _ = head_387(torch.cat([z_seq[:, -1], z_seq.mean(1), z_seq[:, -1] - z_seq[:, 0], num_t], dim=-1))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(50):
                _, z_seq, _, _ = model.encode_prefix(step_n, issue_n, mask_t)
                _ = head_387(torch.cat([z_seq[:, -1], z_seq.mean(1), z_seq[:, -1] - z_seq[:, 0], num_t], dim=-1))
            torch.cuda.synchronize()
            out["jepa_387_gpu_batched_ms_per_traj"] = 1000.0 * (time.perf_counter() - t0) / (50 * n)

            # Single-trajectory GPU forward pass
            s1, i1, m1, n1 = step_n[:1], issue_n[:1], mask_t[:1], num_t[:1]
            for _ in range(20):
                _, z_seq, _, _ = model.encode_prefix(s1, i1, m1)
                _ = head_387(torch.cat([z_seq[:, -1], z_seq.mean(1), z_seq[:, -1] - z_seq[:, 0], n1], dim=-1))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(200):
                _, z_seq, _, _ = model.encode_prefix(s1, i1, m1)
                _ = head_387(torch.cat([z_seq[:, -1], z_seq.mean(1), z_seq[:, -1] - z_seq[:, 0], n1], dim=-1))
            torch.cuda.synchronize()
            out["jepa_387_gpu_single_ms"] = 1000.0 * (time.perf_counter() - t0) / 200

            # Raw 4611d linear head batched GPU
            for _ in range(10):
                _ = head_4611(raw_feat)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(200):
                _ = head_4611(raw_feat)
            torch.cuda.synchronize()
            out["raw_4611_head_gpu_batched_ms_per_traj"] = 1000.0 * (time.perf_counter() - t0) / (200 * n)

    # Single-trajectory CPU timing
    model_cpu = copy.deepcopy(model).cpu().eval()
    h_cpu = torch.nn.Linear(387, 1).eval()
    s1c, i1c, m1c, n1c = step_n[:1].cpu(), issue_n[:1].cpu(), mask_t[:1].cpu(), num_t[:1].cpu()
    with torch.no_grad():
        for _ in range(5):
            _, z_seq, _, _ = model_cpu.encode_prefix(s1c, i1c, m1c)
            _ = h_cpu(torch.cat([z_seq[:, -1], z_seq.mean(1), z_seq[:, -1] - z_seq[:, 0], n1c], dim=-1))
        t0 = time.perf_counter()
        for _ in range(50):
            _, z_seq, _, _ = model_cpu.encode_prefix(s1c, i1c, m1c)
            _ = h_cpu(torch.cat([z_seq[:, -1], z_seq.mean(1), z_seq[:, -1] - z_seq[:, 0], n1c], dim=-1))
        out["jepa_387_cpu_single_ms"] = 1000.0 * (time.perf_counter() - t0) / 50
    return out


# ---------------------------------------------------------------------------
# Recursive Seed Aggregation (Never Collapses Dicts Containing 'auroc')
# ---------------------------------------------------------------------------

def _agg_numeric_tree(nodes: list[Any]) -> Any:
    if not nodes:
        return None
    if all(isinstance(n, dict) for n in nodes):
        keys: set[str] = set()
        for n in nodes:
            keys |= set(n.keys())
        return {k: _agg_numeric_tree([n.get(k) for n in nodes]) for k in sorted(keys)}
    if all((isinstance(n, (int, float)) and not isinstance(n, bool)) or n is None for n in nodes):
        return seed_mean_ci([None if n is None else float(n) for n in nodes])
    if all(
        isinstance(n, list)
        and len(n) == 2
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in n)
        for n in nodes
    ):
        return [float(np.mean([n[0] for n in nodes])), float(np.mean([n[1] for n in nodes]))]
    return nodes[0]


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack-dir", type=Path, default=Path("data/exp15_step2_pack"))
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints_frozen_probe"))
    parser.add_argument("--drive-backup-dir", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=Path("exp15_step2c_early_abort_results.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS_DEFAULT))
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    t0 = time.time()
    cache_dir = args.cache_dir or (args.pack_dir / "step2b" / "cache")
    device = device_of(force_cpu=False)
    print(f"exp15c early-abort & pruning | device={device} seeds={args.seeds} n_boot={args.n_boot}", flush=True)

    pack = TaskBPackData(args.pack_dir, cache_dir, dry_run=False, max_rows=192)
    std = TaskBStandardizer.fit(pack)
    posthoc_steps_df, steps_map = _load_posthoc_steps_map(args.pack_dir)
    text_maps = {t: _load_prefix_text_map(args.pack_dir, t) for t in PREFIX_TS}
    asymmetry = _step_length_asymmetry(pack, posthoc_steps_df, steps_map)

    # Cache deterministic arms (TF-IDF+Num and Arm 3 Raw) across seeds
    tfidf_cache: dict[tuple[str, int], tuple[np.ndarray, dict[str, np.ndarray], float, float]] = {}
    arm3_cache: dict[tuple[str, int], tuple[np.ndarray, dict[str, np.ndarray], float, float]] = {}
    ckpt_sha16: dict[str, str] = {}
    latency_stats: dict[str, Any] = {}
    seed_runs = []

    for s_idx, seed in enumerate(args.seeds):
        t_s = time.time()
        rng = np.random.default_rng(seed + 1500)
        model_jepa, pt_name, sha16 = _load_locked_checkpoint(
            args.checkpoint_dir, args.drive_backup_dir, seed, pack.dim, device
        )
        ckpt_sha16[pt_name] = sha16
        if s_idx == 0:
            latency_stats = benchmark_monitor_latency(model_jepa, pack, std, device)
            print("LATENCY:", json.dumps(latency_stats), flush=True)

        set_seed(seed + 999)
        rand_model = TaskBPivotModel(pack.dim).to(device)
        assert_projector_unnormalized(rand_model)
        rand_model.eval()

        s_out: dict[str, Any] = {"seed": int(seed), "budgets": {}}
        for b_name, _ in BUDGET_SPECS:
            s_out["budgets"][b_name] = {a: {"abort": {}, "pruning": {}} for a in MONITOR_ARMS}

        for t in PREFIX_TS:
            tk = f"t{t}"
            df_tr, df_va, ev_dfs = _split_frames_for_horizon(pack, t)
            y_va = df_va["target"].to_numpy()
            inact_map = {sp: _inactive_split_stats(posthoc_steps_df, ev_dfs[sp], sp) for sp in EVAL_SPLITS}
            num_tr = _df_prefix_numeric(df_tr)
            num_va = _df_prefix_numeric(df_va)
            num_ev = {sp: _df_prefix_numeric(ev_dfs[sp]) for sp in EVAL_SPLITS}

            raw_tr = prefix_features(pack, df_tr, t)
            raw_va = prefix_features(pack, df_va, t)
            raw_ev = {sp: prefix_features(pack, ev_dfs[sp], t) for sp in EVAL_SPLITS}

            z5_tr = extract_frozen_z_bundle(model_jepa, pack, std, df_tr, t, device)["z_feat"]
            z5_va = extract_frozen_z_bundle(model_jepa, pack, std, df_va, t, device)["z_feat"]
            z5_ev = {sp: extract_frozen_z_bundle(model_jepa, pack, std, ev_dfs[sp], t, device)["z_feat"] for sp in EVAL_SPLITS}

            zr_tr = extract_frozen_z_bundle(rand_model, pack, std, df_tr, t, device)["z_feat"]
            zr_va = extract_frozen_z_bundle(rand_model, pack, std, df_va, t, device)["z_feat"]
            zr_ev = {sp: extract_frozen_z_bundle(rand_model, pack, std, ev_dfs[sp], t, device)["z_feat"] for sp in EVAL_SPLITS}

            assert_pivot_features_clean(
                f"exp15c_{tk}",
                ["z_last", "z_mean", "z_delta", "raw_steps", "issue", "n_error_steps", "n_test_steps", "log_churn"],
            )

            for b_name, b_col in BUDGET_SPECS:
                tr_mask = pack.labeled_train_b(df_tr, b_col)
                require_valid_train_mask(tr_mask, df_tr["target"].to_numpy(), f"exp15c[{tk},{b_name}]")
                y_tr_b = df_tr.loc[tr_mask, "target"].to_numpy()

                if (b_name, t) not in tfidf_cache:
                    tfidf_cache[(b_name, t)] = _fit_tfidf_num_scores(df_tr, tr_mask, df_va, ev_dfs, text_maps[t])
                if (b_name, t) not in arm3_cache:
                    arm3_cache[(b_name, t)] = _fit_dense_probe_scores(raw_tr[tr_mask], y_tr_b, raw_va, y_va, raw_ev, device)

                score_bundles: dict[str, tuple[np.ndarray, dict[str, np.ndarray], float, float]] = {
                    "step2a_tfidf_num": tfidf_cache[(b_name, t)],
                    "arm3_raw_full": arm3_cache[(b_name, t)],
                    "arm4_random_gru_plus_num": _fit_dense_probe_scores(
                        np.hstack([zr_tr, num_tr])[tr_mask], y_tr_b,
                        np.hstack([zr_va, num_va]), y_va,
                        {sp: np.hstack([zr_ev[sp], num_ev[sp]]) for sp in EVAL_SPLITS}, device,
                    ),
                    "arm5_frozen_z_plus_num": _fit_dense_probe_scores(
                        np.hstack([z5_tr, num_tr])[tr_mask], y_tr_b,
                        np.hstack([z5_va, num_va]), y_va,
                        {sp: np.hstack([z5_ev[sp], num_ev[sp]]) for sp in EVAL_SPLITS}, device,
                    ),
                    "arm5_hybrid_fusion": _fit_dense_probe_scores(
                        np.hstack([z5_tr, raw_tr])[tr_mask], y_tr_b,
                        np.hstack([z5_va, raw_va]), y_va,
                        {sp: np.hstack([z5_ev[sp], raw_ev[sp]]) for sp in EVAL_SPLITS}, device,
                    ),
                }

                for arm_name in MONITOR_ARMS:
                    va_sc, ev_sc_map, best_C, va_auc = score_bundles[arm_name]
                    ab_out = {"tuned_C": best_C, "val_auroc": va_auc, "splits": {}}
                    pr_out = {"splits": {}}
                    for sp in EVAL_SPLITS:
                        ab_out["splits"][sp] = simulate_early_abort(
                            ev_dfs[sp], ev_sc_map[sp], va_sc, t, inact_map[sp], steps_map, args.n_boot, rng
                        )
                        min_n = 8 if sp.startswith("harbor_") else 4
                        ks = (1, 2, 4, 8) if sp.startswith("harbor_") else (1, 2, 4)
                        pr_out["splits"][sp] = simulate_parallel_pruning(
                            ev_dfs[sp], ev_sc_map[sp], t, min_n, ks, steps_map, args.n_boot, rng
                        )
                    s_out["budgets"][b_name][arm_name]["abort"][tk] = ab_out
                    s_out["budgets"][b_name][arm_name]["pruning"][tk] = pr_out

                h4_hy = s_out["budgets"][b_name]["arm5_hybrid_fusion"]["abort"][tk]["splits"]["harbor_test_4b"]["by_q"]["q50"]
                h4_pr = s_out["budgets"][b_name]["arm5_hybrid_fusion"]["pruning"][tk]["splits"]["harbor_test_4b"]["by_k"]["k4"]
                print(
                    f"  [seed {seed}] {b_name} {tk}: H4B q50 saved={h4_hy['steps_saved_active_pct']:.1f}% "
                    f"rec={h4_hy['recall_retained_active_pct']:.1f}% ({h4_hy['recall_minus_random_pp']:+.1f} pp vs rnd) | "
                    f"prune k=4 pass@4={h4_pr['pass_at_k_pct']:.1f}% saved={h4_pr['steps_saved_pct']:.1f}%",
                    flush=True,
                )

            del raw_tr, raw_va, raw_ev, z5_tr, z5_va, z5_ev, zr_tr, zr_va, zr_ev
            if device.type == "cuda":
                torch.cuda.empty_cache()

        print(f"[seed {seed}] done in {time.time() - t_s:.1f}s", flush=True)
        seed_runs.append(s_out)

    # Aggregate 3-seed means/stds/CIs without collapsing nested dicts containing 'auroc'
    agg_budgets: dict[str, Any] = {}
    for b_name, _ in BUDGET_SPECS:
        agg_budgets[b_name] = {
            arm: _agg_numeric_tree([r["budgets"][b_name][arm] for r in seed_runs])
            for arm in MONITOR_ARMS
        }

    report: dict[str, Any] = {
        "artifact": args.out_json.name,
        "experiment": "exp15c-EarlyAbort-Pruning",
        "step": "2C-early-abort-pruning",
        "execution": {
            "dry_run": False,
            "device": str(device),
            "seeds": list(args.seeds),
            "n_boot": int(args.n_boot),
            "horizons": list(PREFIX_TS),
            "abort_quantiles": list(ABORT_QUANTILES),
            "budgets": [b for b, _ in BUDGET_SPECS],
            "monitor_arms": list(MONITOR_ARMS),
            "checkpoint_sha16": ckpt_sha16,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "invariants": {
            "total_steps_in_features": False,
            "forbidden_cols_excluded": list(PIVOT_FORBIDDEN_COLS),
            "val_only_threshold_calibration": True,
            "train_only_standardization": True,
            "strict_causality": True,
            "repo_disjoint": True,
            "no_encoder_retraining": True,
        },
        "step_length_asymmetry": asymmetry,
        "latency_benchmark": latency_stats,
        "aggregate": {"budgets": agg_budgets},
        "arms": seed_runs,
    }
    _write_json_atomic(args.out_json, report)
    _backup_file_atomic(args.out_json, args.drive_backup_dir)
    print(f"Wrote {args.out_json} ({args.out_json.stat().st_size:,} bytes) in {report['execution']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
