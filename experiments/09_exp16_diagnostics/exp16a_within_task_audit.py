#!/usr/bin/env python3
"""Exp16 Experiment A: CPU-Only Within-Task Discrimination & Early-Abort Audit.

Evaluates frozen v3.0.0 prediction files against external exp15_step2_pack metadata
without GPU execution, PyTorch training, checkpoint reloading, or feature
re-extraction.

Core question:
  Is Trajectory-JEPA (Hybrid JEPA vs. Raw Qwen) genuinely detecting failing
  execution progress *within the same coding task*, or is its pooled AUROC lift
  primarily a between-task issue-difficulty prior?

Design constraints:
  - Pure NumPy + Python stdlib at module top level (pandas is lazy-imported
    only inside parquet readers so repo .venv pytest runs without pandas).
  - Strictly read-only on frozen v3.0.0 artifacts and external exp15_step2_pack.
  - Zero future leakage: total_steps is used strictly post-hoc for remaining
    step accounting max(0, total_steps - t) in early-abort simulation.
  - Zero test-set threshold tuning: global early-abort thresholds are
    calibrated strictly on nebius_val and frozen before test evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

SEEDS = [42, 123, 2026]
PREFIX_TS = (8, 12, 16)
BUDGETS = ("10pct", "25pct", "100pct")
SPLITS = ("nebius_test", "harbor_test_4b", "harbor_test_9b")
ABORT_QS = ("q20", "q30", "q40", "q50", "q60", "q70")
RECALL_TARGETS = (0.80, 0.90, 0.95)
PARITY_TOL = 1e-6
BOOT_DRAWS = 1000
BOOT_SEED = 42
EXPECTED_EXP15C_FULL_SHA256 = (
    "791799daa55ff5fbf2074aa67c13cd3855efc7438b83d9024771b0243ecca1b9"
)

DEFAULT_PACK_DIR = Path(os.environ.get("EXP15_PACK_DIR", "exp15_step2_pack"))
DEFAULT_PAIRED_DIR = DEFAULT_PACK_DIR / "step2b" / "outputs" / "paired_recovery_v3"
DEFAULT_EXP15C_FULL_JSON = (
    DEFAULT_PACK_DIR
    / "step2b"
    / "outputs"
    / "exp15_step2c_early_abort_results_full_per_seed.json"
)
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_JSON = REPO_ROOT / "results" / "exp16" / "exp16a_within_task_results.json"


# ---------------------------------------------------------------------------
# Pure-NumPy Statistics & Tie-Aware Helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def average_ranks(x: np.ndarray) -> np.ndarray:
    """Exact 1-based average ranks with tie handling."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_arr = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_arr[j] == sorted_arr[i]:
            j += 1
        avg = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg
        i = j
    return ranks


def roc_auc_tie_safe(y: np.ndarray, scores: np.ndarray) -> float | None:
    """Exact tie-safe Mann-Whitney U ROC-AUC; returns None if single-class."""
    yv = np.asarray(y, dtype=np.int64)
    sv = np.asarray(scores, dtype=np.float64)
    if yv.shape[0] != sv.shape[0] or yv.shape[0] == 0:
        return None
    pos = yv == 1
    n_pos = int(pos.sum())
    n_neg = int(yv.shape[0] - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = average_ranks(sv)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def _rank_bins_and_counts(scores: np.ndarray) -> tuple[np.ndarray, int]:
    """Map sorted unique score values to integer bins 0..K-1."""
    _, inv = np.unique(np.asarray(scores, dtype=np.float64), return_inverse=True)
    n_bins = int(inv.max()) + 1 if inv.size else 0
    return inv, n_bins


def weighted_roc_auc_from_ranks(
    rank_idx: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    n_bins: int | None = None,
) -> float | None:
    """Exact tie-safe weighted ROC-AUC matching paired_probe.py's formula."""
    yv = np.asarray(y, dtype=np.float64)
    wv = np.asarray(weights, dtype=np.float64)
    pos = wv * yv
    neg = wv * (1.0 - yv)
    denom = float(pos.sum() * neg.sum())
    if denom <= 0.0:
        return None
    ml = int(n_bins) if n_bins is not None else (int(rank_idx.max()) + 1)
    p = np.bincount(rank_idx, weights=pos, minlength=ml)
    q = np.bincount(rank_idx, weights=neg, minlength=ml)
    return float(np.sum(p * (np.cumsum(q) - 0.5 * q)) / denom)


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float | None:
    """Pure-NumPy Spearman rank correlation; None if constant or <2 items."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    if xv.shape[0] != yv.shape[0] or xv.shape[0] < 2:
        return None
    rx = average_ranks(xv)
    ry = average_ranks(yv)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    dx = float(np.sqrt(np.sum(rx * rx)))
    dy = float(np.sqrt(np.sum(ry * ry)))
    if dx == 0.0 or dy == 0.0:
        return None
    return float(np.clip(np.sum(rx * ry) / (dx * dy), -1.0, 1.0))


def hypergeom_pass_at_k(n: int, r: int, k: int) -> float:
    """Exact probability of >=1 resolved attempt in k drawn uniformly from n."""
    if r <= 0 or k <= 0 or n <= 0:
        return 0.0
    if k >= n or r > (n - k):
        return 1.0
    return float(1.0 - math.comb(n - r, k) / math.comb(n, k))


def tie_aware_topk_task_stats(
    y: np.ndarray,
    scores: np.ndarray,
    rem_steps: np.ndarray,
    k: int,
) -> dict[str, float]:
    """Exact expectation over uniform random tie-breaking at the k-th cutoff."""
    yv = np.asarray(y, dtype=np.int64)
    sv = np.asarray(scores, dtype=np.float64)
    rv = np.asarray(rem_steps, dtype=np.float64)
    n = int(yv.shape[0])
    total_rem = float(rv.sum())
    if n == 0 or k <= 0:
        return {
            "pass_at_k": 0.0,
            "resolve_rate_at_k": 0.0,
            "kept_pos": 0.0,
            "kept_rem_steps": 0.0,
            "aborted_rem_steps": total_rem,
        }
    kk = min(int(k), n)
    sorted_desc = np.sort(sv)[::-1]
    cutoff = sorted_desc[kk - 1]
    above = sv > cutoff
    tied = sv == cutoff
    a = int(above.sum())
    m = int(tied.sum())
    r_a = int(yv[above].sum())
    r_m = int(yv[tied].sum())
    rem_a = float(rv[above].sum())
    mean_rem_m = float(rv[tied].mean()) if m > 0 else 0.0
    j = kk - a

    if r_a > 0:
        pass_k = 1.0
    elif m > 0 and j > 0:
        pass_k = hypergeom_pass_at_k(m, r_m, j)
    else:
        pass_k = 0.0

    frac_tied_pos = (r_m / m) if m > 0 else 0.0
    kept_pos = float(r_a + j * frac_tied_pos)
    resolve_rate = kept_pos / float(kk)
    kept_rem = float(rem_a + j * mean_rem_m)
    aborted_rem = max(0.0, total_rem - kept_rem)
    return {
        "pass_at_k": float(pass_k),
        "resolve_rate_at_k": float(resolve_rate),
        "kept_pos": kept_pos,
        "kept_rem_steps": float(kept_rem),
        "aborted_rem_steps": float(aborted_rem),
    }


def _ci95(values: list[float] | np.ndarray) -> list[float | None]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return [None, None]
    lo, hi = np.quantile(arr, [0.025, 0.975])
    return [float(lo), float(hi)]


def _finite_mean(values: list[float | None]) -> float | None:
    xs = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not xs:
        return None
    return float(np.mean(xs))


def _ratio_boot_mean_ci(
    num_per_task: np.ndarray,
    den_per_task: np.ndarray,
    boot_counts: np.ndarray,
    scale: float = 1.0,
) -> tuple[float | None, list[float | None]]:
    den_obs = float(den_per_task.sum())
    point = None if den_obs <= 0.0 else float(scale * num_per_task.sum() / den_obs)
    num_b = boot_counts @ num_per_task
    den_b = boot_counts @ den_per_task
    valid = den_b > 0.0
    if not np.any(valid):
        return point, [None, None]
    draws = scale * (num_b[valid] / den_b[valid])
    return point, _ci95(draws)


def filter_active_rows(
    tasks: np.ndarray,
    y: np.ndarray,
    prefix_len: np.ndarray,
    total_steps: np.ndarray,
    t_horizon: int,
    scores_map: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Filter strictly to active rows (prefix_len == t and total_steps >= t)
    and compute explicit active & both-label denominators."""
    t_arr = np.asarray(tasks).astype(str)
    y_arr = np.asarray(y, dtype=np.int64)
    pl_arr = np.asarray(prefix_len, dtype=np.int64)
    ts_arr = np.asarray(total_steps, dtype=np.float64)
    if not (len(t_arr) == len(y_arr) == len(pl_arr) == len(ts_arr)):
        raise ValueError("Mismatched array lengths in filter_active_rows")

    n_tasks_total = int(len(np.unique(t_arr))) if len(t_arr) else 0
    active_mask = (pl_arr == int(t_horizon)) & (ts_arr >= float(t_horizon))
    t_act = t_arr[active_mask]
    y_act = y_arr[active_mask]
    ts_act = ts_arr[active_mask]
    rem_act = np.maximum(0.0, ts_act - float(t_horizon))

    uniq_act, inv_act = np.unique(t_act, return_inverse=True) if len(t_act) else (np.empty(0, dtype=str), np.empty(0, dtype=np.int64))
    n_tasks_active = int(len(uniq_act))
    both_task_mask = np.zeros(n_tasks_active, dtype=bool)
    pos_counts = np.zeros(n_tasks_active, dtype=np.int64)
    tot_counts = np.zeros(n_tasks_active, dtype=np.int64)
    if n_tasks_active > 0:
        pos_counts = np.bincount(inv_act, weights=y_act, minlength=n_tasks_active).astype(np.int64)
        tot_counts = np.bincount(inv_act, minlength=n_tasks_active).astype(np.int64)
        both_task_mask = (pos_counts > 0) & (pos_counts < tot_counts)

    both_row_mask = both_task_mask[inv_act] if len(t_act) else np.zeros(0, dtype=bool)
    n_tasks_both = int(both_task_mask.sum())
    n_both_rows = int(both_row_mask.sum())

    out: dict[str, Any] = {
        "active_mask": active_mask,
        "both_row_mask_in_active": both_row_mask,
        "tasks_active": t_act,
        "y_active": y_act,
        "total_steps_active": ts_act,
        "rem_steps_active": rem_act,
        "denominators": {
            "n_tasks_total": n_tasks_total,
            "n_tasks_active": n_tasks_active,
            "n_tasks_both_label": n_tasks_both,
            "n_tasks_scored": n_tasks_both,
            "n_tasks_single_label": int(n_tasks_active - n_tasks_both),
            "n_active_rows": int(len(t_act)),
            "n_both_label_rows": n_both_rows,
            "mean_attempts_per_active_task": (
                float(len(t_act) / n_tasks_active) if n_tasks_active > 0 else 0.0
            ),
            "mean_attempts_per_scored_task": (
                float(n_both_rows / n_tasks_both) if n_tasks_both > 0 else 0.0
            ),
        },
    }
    if scores_map is not None:
        filtered_scores: dict[str, np.ndarray] = {}
        for name, arr in scores_map.items():
            a = np.asarray(arr, dtype=np.float64)
            filtered_scores[name] = a[..., active_mask] if a.ndim == 2 else a[active_mask]
        out["scores_active"] = filtered_scores
    return out


# ---------------------------------------------------------------------------
# Step 2 — Within-Task Discrimination, Decomposition & Top-k Evaluation
# ---------------------------------------------------------------------------

def _group_task_indices(tasks: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    uniq, inv = np.unique(np.asarray(tasks).astype(str), return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    counts = np.bincount(inv, minlength=len(uniq))
    splits = np.cumsum(counts[:-1])
    groups = np.split(order, splits) if len(uniq) else []
    return uniq, inv, groups


def _decompose_scores(
    scores: np.ndarray,
    inv: np.ndarray,
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose s_ij = s_bar_i + (s_ij - s_bar_i)."""
    task_sums = np.bincount(inv, weights=scores, minlength=len(counts))
    task_means = task_sums / counts
    between_row = task_means[inv]
    centered_row = scores - between_row
    return task_means, between_row, centered_row


def _paired_pooled_auroc_boot(
    inv: np.ndarray,
    y: np.ndarray,
    raw_scores: np.ndarray,
    hyb_scores: np.ndarray,
    boot_counts: np.ndarray,
) -> dict[str, Any]:
    """Task-clustered paired bootstrap for pooled AUROC of raw, hybrid (S seeds), and deltas."""
    n_seeds = hyb_scores.shape[0]
    raw_bins, raw_nb = _rank_bins_and_counts(raw_scores)
    hyb_rb = [_rank_bins_and_counts(hyb_scores[s]) for s in range(n_seeds)]

    ones = np.ones(len(y), dtype=np.float64)
    raw_obs = weighted_roc_auc_from_ranks(raw_bins, y, ones, raw_nb)
    hyb_obs = [
        weighted_roc_auc_from_ranks(hyb_rb[s][0], y, ones, hyb_rb[s][1])
        for s in range(n_seeds)
    ]
    hyb_mean_obs = _finite_mean(hyb_obs)
    delta_obs = (
        None if (raw_obs is None or hyb_mean_obs is None) else float(hyb_mean_obs - raw_obs)
    )
    delta_seed_obs = [
        None if (raw_obs is None or h is None) else float(h - raw_obs)
        for h in hyb_obs
    ]

    raw_b: list[float] = []
    hyb_mean_b: list[float] = []
    delta_mean_b: list[float] = []
    hyb_seed_b: list[list[float]] = [[] for _ in range(n_seeds)]
    delta_seed_b: list[list[float]] = [[] for _ in range(n_seeds)]

    for b_i in range(boot_counts.shape[0]):
        w = boot_counts[b_i][inv].astype(np.float64, copy=False)
        ra = weighted_roc_auc_from_ranks(raw_bins, y, w, raw_nb)
        if ra is None:
            continue
        hs = [
            weighted_roc_auc_from_ranks(hyb_rb[s][0], y, w, hyb_rb[s][1])
            for s in range(n_seeds)
        ]
        if any(v is None for v in hs):
            continue
        hs_f = [float(v) for v in hs]
        hm = float(np.mean(hs_f))
        raw_b.append(float(ra))
        hyb_mean_b.append(hm)
        delta_mean_b.append(hm - float(ra))
        for s in range(n_seeds):
            hyb_seed_b[s].append(hs_f[s])
            delta_seed_b[s].append(hs_f[s] - float(ra))

    return {
        "raw_qwen": raw_obs,
        "raw_qwen_ci95": _ci95(raw_b),
        "hybrid_jepa_mean": hyb_mean_obs,
        "hybrid_jepa_mean_ci95": _ci95(hyb_mean_b),
        "hybrid_jepa_per_seed": hyb_obs,
        "hybrid_jepa_per_seed_ci95": [_ci95(hyb_seed_b[s]) for s in range(n_seeds)],
        "delta_mean": delta_obs,
        "delta_mean_ci95": _ci95(delta_mean_b),
        "delta_per_seed": delta_seed_obs,
        "delta_per_seed_ci95": [_ci95(delta_seed_b[s]) for s in range(n_seeds)],
        "valid_draws": int(len(delta_mean_b)),
    }


def _paired_spearman_boot(
    task_y_mean: np.ndarray,
    raw_task_mean: np.ndarray,
    hyb_task_means: np.ndarray,
    boot_indices: np.ndarray,
) -> dict[str, Any]:
    n_seeds = hyb_task_means.shape[0]
    raw_obs = spearman_rho(raw_task_mean, task_y_mean)
    hyb_obs = [spearman_rho(hyb_task_means[s], task_y_mean) for s in range(n_seeds)]
    hyb_mean_obs = _finite_mean(hyb_obs)
    delta_obs = (
        None if (raw_obs is None or hyb_mean_obs is None) else float(hyb_mean_obs - raw_obs)
    )
    delta_seed_obs = [
        None if (raw_obs is None or h is None) else float(h - raw_obs)
        for h in hyb_obs
    ]

    raw_b: list[float] = []
    hyb_mean_b: list[float] = []
    delta_mean_b: list[float] = []
    delta_seed_b: list[list[float]] = [[] for _ in range(n_seeds)]

    for b_i in range(boot_indices.shape[0]):
        idx = boot_indices[b_i]
        ty = task_y_mean[idx]
        ra = spearman_rho(raw_task_mean[idx], ty)
        if ra is None:
            continue
        hs = [spearman_rho(hyb_task_means[s, idx], ty) for s in range(n_seeds)]
        if any(v is None for v in hs):
            continue
        hs_f = [float(v) for v in hs]
        hm = float(np.mean(hs_f))
        raw_b.append(float(ra))
        hyb_mean_b.append(hm)
        delta_mean_b.append(hm - float(ra))
        for s in range(n_seeds):
            delta_seed_b[s].append(hs_f[s] - float(ra))

    return {
        "raw_qwen": raw_obs,
        "raw_qwen_ci95": _ci95(raw_b),
        "hybrid_jepa_mean": hyb_mean_obs,
        "hybrid_jepa_mean_ci95": _ci95(hyb_mean_b),
        "hybrid_jepa_per_seed": hyb_obs,
        "delta_mean": delta_obs,
        "delta_mean_ci95": _ci95(delta_mean_b),
        "delta_per_seed": delta_seed_obs,
        "delta_per_seed_ci95": [_ci95(delta_seed_b[s]) for s in range(n_seeds)],
        "valid_draws": int(len(delta_mean_b)),
    }


def _evaluate_topk_universe(
    y: np.ndarray,
    rem_steps: np.ndarray,
    raw_scores: np.ndarray,
    hyb_scores: np.ndarray,
    groups: list[np.ndarray],
    ks: tuple[int, ...],
    n_boot: int,
    boot_seed: int,
) -> dict[str, Any]:
    n_tasks = len(groups)
    n_seeds = hyb_scores.shape[0]
    rng = np.random.default_rng(boot_seed)
    boot_counts = (
        rng.multinomial(n_tasks, np.full(n_tasks, 1.0 / n_tasks), size=n_boot).astype(np.float64)
        if n_tasks > 0 and n_boot > 0
        else np.zeros((0, n_tasks), dtype=np.float64)
    )
    out: dict[str, Any] = {"n_tasks": int(n_tasks), "by_k": {}}
    if n_tasks == 0:
        return out

    ones_n = np.ones(n_tasks, dtype=np.float64) * n_tasks
    for k in ks:
        n_gt_k = sum(1 for g in groups if len(g) > k)
        n_ge_k = sum(1 for g in groups if len(g) >= k)

        unif_pass = np.empty(n_tasks, dtype=np.float64)
        unif_rr = np.empty(n_tasks, dtype=np.float64)
        raw_pass = np.empty(n_tasks, dtype=np.float64)
        raw_rr = np.empty(n_tasks, dtype=np.float64)
        hyb_pass = np.empty((n_seeds, n_tasks), dtype=np.float64)
        hyb_rr = np.empty((n_seeds, n_tasks), dtype=np.float64)

        for i, g in enumerate(groups):
            yg = y[g]
            rg = rem_steps[g]
            st_u = tie_aware_topk_task_stats(yg, np.zeros(len(g)), rg, k)
            st_r = tie_aware_topk_task_stats(yg, raw_scores[g], rg, k)
            unif_pass[i] = st_u["pass_at_k"]
            unif_rr[i] = st_u["resolve_rate_at_k"]
            raw_pass[i] = st_r["pass_at_k"]
            raw_rr[i] = st_r["resolve_rate_at_k"]
            for s in range(n_seeds):
                st_h = tie_aware_topk_task_stats(yg, hyb_scores[s, g], rg, k)
                hyb_pass[s, i] = st_h["pass_at_k"]
                hyb_rr[s, i] = st_h["resolve_rate_at_k"]

        def _pack(u_vec: np.ndarray, r_vec: np.ndarray, h_mat: np.ndarray) -> dict[str, Any]:
            h_mean_vec = h_mat.mean(axis=0)
            d_hr = h_mean_vec - r_vec
            d_hu = h_mean_vec - u_vec
            d_ru = r_vec - u_vec
            res: dict[str, Any] = {
                "uniform_random": float(u_vec.mean()),
                "raw_qwen": float(r_vec.mean()),
                "hybrid_jepa_mean": float(h_mean_vec.mean()),
                "hybrid_jepa_per_seed": [float(h_mat[s].mean()) for s in range(n_seeds)],
                "raw_minus_uniform": float(d_ru.mean()),
                "hybrid_minus_raw": float(d_hr.mean()),
                "hybrid_minus_raw_per_seed": [float((h_mat[s] - r_vec).mean()) for s in range(n_seeds)],
                "hybrid_minus_uniform": float(d_hu.mean()),
            }
            if boot_counts.shape[0] > 0:
                res["raw_minus_uniform_ci95"] = _ci95((boot_counts @ d_ru) / n_tasks)
                res["hybrid_minus_raw_ci95"] = _ci95((boot_counts @ d_hr) / n_tasks)
                res["hybrid_minus_raw_per_seed_ci95"] = [
                    _ci95((boot_counts @ (h_mat[s] - r_vec)) / n_tasks) for s in range(n_seeds)
                ]
                res["hybrid_minus_uniform_ci95"] = _ci95((boot_counts @ d_hu) / n_tasks)
                res["raw_qwen_ci95"] = _ci95((boot_counts @ r_vec) / n_tasks)
                res["hybrid_jepa_mean_ci95"] = _ci95((boot_counts @ h_mean_vec) / n_tasks)
            else:
                res["hybrid_minus_raw_ci95"] = [None, None]
                res["hybrid_minus_uniform_ci95"] = [None, None]
            return res

        _ = ones_n  # silence unused lint hint
        out["by_k"][f"k{k}"] = {
            "k": int(k),
            "n_tasks_with_n_ge_k": int(n_ge_k),
            "n_tasks_with_n_gt_k": int(n_gt_k),
            "pass_at_k": _pack(unif_pass, raw_pass, hyb_pass),
            "mean_resolve_rate_at_k": _pack(unif_rr, raw_rr, hyb_rr),
        }
    return out


def evaluate_within_task_cell(
    tasks: np.ndarray,
    y: np.ndarray,
    rem_steps: np.ndarray,
    raw_scores: np.ndarray,
    hybrid_scores: np.ndarray,
    n_tasks_total: int | None = None,
    ks: tuple[int, ...] = (1, 2, 4),
    n_boot: int = BOOT_DRAWS,
    boot_seed: int = BOOT_SEED,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Compute strict active both-label within-task metrics, decomposition, and top-k.

    Inputs must already be filtered to active rows (prefix_len == t and total_steps >= t).
    """
    t_arr = np.asarray(tasks).astype(str)
    y_arr = np.asarray(y, dtype=np.int64)
    r_arr = np.asarray(rem_steps, dtype=np.float64)
    raw = np.asarray(raw_scores, dtype=np.float64)
    hyb = np.asarray(hybrid_scores, dtype=np.float64)
    if hyb.ndim == 1:
        hyb = hyb[None, :]
    n_seeds = hyb.shape[0]
    seed_labels = list(seeds) if seeds is not None else list(range(n_seeds))
    if raw.shape != (len(t_arr),) or hyb.shape != (n_seeds, len(t_arr)):
        raise ValueError("Score arrays must align with tasks and y")
    if not np.isfinite(raw).all() or not np.isfinite(hyb).all():
        raise ValueError("Non-finite scores detected")

    uniq_act, inv_act, groups_act = _group_task_indices(t_arr)
    n_act_tasks = len(uniq_act)
    counts_act = np.bincount(inv_act, minlength=n_act_tasks).astype(np.float64)
    pos_act = np.bincount(inv_act, weights=y_arr, minlength=n_act_tasks).astype(np.int64)
    both_mask = (pos_act > 0) & (pos_act < counts_act.astype(np.int64))
    both_task_idx = np.flatnonzero(both_mask)
    n_both = int(both_task_idx.shape[0])
    both_row_mask = both_mask[inv_act] if len(t_arr) else np.zeros(0, dtype=bool)
    n_both_rows = int(both_row_mask.sum())

    denominators = {
        "n_tasks_total": int(n_tasks_total if n_tasks_total is not None else n_act_tasks),
        "n_tasks_active": int(n_act_tasks),
        "n_tasks_both_label": n_both,
        "n_tasks_scored": n_both,
        "n_tasks_single_label": int(n_act_tasks - n_both),
        "n_active_rows": int(len(t_arr)),
        "n_both_label_rows": n_both_rows,
        "mean_attempts_per_active_task": (
            float(len(t_arr) / n_act_tasks) if n_act_tasks > 0 else 0.0
        ),
        "mean_attempts_per_scored_task": (
            float(n_both_rows / n_both) if n_both > 0 else 0.0
        ),
    }

    # --- Within-task AUROC (macro & attempt-weighted) and Pairwise Concordance ---
    raw_task_auc = np.empty(n_both, dtype=np.float64)
    hyb_task_auc = np.empty((n_seeds, n_both), dtype=np.float64)
    task_attempts = np.empty(n_both, dtype=np.float64)
    task_pairs = np.empty(n_both, dtype=np.float64)
    both_groups: list[np.ndarray] = []

    for j, ti in enumerate(both_task_idx):
        g = groups_act[int(ti)]
        both_groups.append(g)
        yg = y_arr[g]
        np_g = int(yg.sum())
        nn_g = int(len(yg) - np_g)
        task_attempts[j] = float(len(yg))
        task_pairs[j] = float(np_g * nn_g)
        ra = roc_auc_tie_safe(yg, raw[g])
        assert ra is not None
        raw_task_auc[j] = ra
        for s in range(n_seeds):
            ha = roc_auc_tie_safe(yg, hyb[s, g])
            assert ha is not None
            hyb_task_auc[s, j] = ha

    rng_both = np.random.default_rng(boot_seed)
    boot_both = (
        rng_both.multinomial(n_both, np.full(n_both, 1.0 / n_both), size=n_boot).astype(np.float64)
        if n_both > 0 and n_boot > 0
        else np.zeros((0, n_both), dtype=np.float64)
    )

    def _summarize_within_metric(weights_per_task: np.ndarray) -> dict[str, Any]:
        if n_both == 0:
            return {
                "raw_qwen": None,
                "raw_qwen_ci95": [None, None],
                "hybrid_jepa_mean": None,
                "hybrid_jepa_mean_ci95": [None, None],
                "hybrid_jepa_per_seed": [None] * n_seeds,
                "delta_mean": None,
                "delta_mean_ci95": [None, None],
                "delta_per_seed": [None] * n_seeds,
                "delta_per_seed_ci95": [[None, None]] * n_seeds,
            }
        w = weights_per_task
        r_num = w * raw_task_auc
        h_num = hyb_task_auc * w[None, :]
        hm_num = h_num.mean(axis=0)
        dm_num = hm_num - r_num
        if boot_both.shape[0] > 0:
            r_pt, r_ci = _ratio_boot_mean_ci(r_num, w, boot_both)
            hm_pt, hm_ci = _ratio_boot_mean_ci(hm_num, w, boot_both)
            dm_pt, dm_ci = _ratio_boot_mean_ci(dm_num, w, boot_both)
            h_pts, h_cis, d_pts, d_cis = [], [], [], []
            for s in range(n_seeds):
                hp, hc = _ratio_boot_mean_ci(h_num[s], w, boot_both)
                dp, dc = _ratio_boot_mean_ci(h_num[s] - r_num, w, boot_both)
                h_pts.append(hp)
                h_cis.append(hc)
                d_pts.append(dp)
                d_cis.append(dc)
        else:
            den = float(w.sum())
            r_pt = float(r_num.sum() / den)
            hm_pt = float(hm_num.sum() / den)
            dm_pt = float(dm_num.sum() / den)
            r_ci = hm_ci = dm_ci = [None, None]
            h_pts = [float(h_num[s].sum() / den) for s in range(n_seeds)]
            h_cis = [[None, None] for _ in range(n_seeds)]
            d_pts = [float((h_num[s] - r_num).sum() / den) for s in range(n_seeds)]
            d_cis = [[None, None] for _ in range(n_seeds)]
        return {
            "raw_qwen": r_pt,
            "raw_qwen_ci95": r_ci,
            "hybrid_jepa_mean": hm_pt,
            "hybrid_jepa_mean_ci95": hm_ci,
            "hybrid_jepa_per_seed": h_pts,
            "hybrid_jepa_per_seed_ci95": h_cis,
            "delta_mean": dm_pt,
            "delta_mean_ci95": dm_ci,
            "delta_per_seed": d_pts,
            "delta_per_seed_ci95": d_cis,
        }

    within_macro = _summarize_within_metric(np.ones(n_both, dtype=np.float64))
    within_weighted = _summarize_within_metric(task_attempts)
    concordance_micro = _summarize_within_metric(task_pairs)

    # --- Between-task vs. within-task decomposition (all active rows) ---
    task_y_mean = pos_act.astype(np.float64) / np.maximum(counts_act, 1.0)
    raw_tm, raw_bet_row, raw_cen_row = _decompose_scores(raw, inv_act, counts_act)
    hyb_tms = np.empty((n_seeds, n_act_tasks), dtype=np.float64)
    hyb_bet_rows = np.empty_like(hyb)
    hyb_cen_rows = np.empty_like(hyb)
    for s in range(n_seeds):
        tm_s, br_s, cr_s = _decompose_scores(hyb[s], inv_act, counts_act)
        hyb_tms[s] = tm_s
        hyb_bet_rows[s] = br_s
        hyb_cen_rows[s] = cr_s

    rng_act = np.random.default_rng(boot_seed)
    boot_act_idx = (
        rng_act.integers(0, n_act_tasks, size=(n_boot, n_act_tasks))
        if n_act_tasks > 0 and n_boot > 0
        else np.zeros((0, n_act_tasks), dtype=np.int64)
    )
    boot_act_counts = np.zeros((boot_act_idx.shape[0], n_act_tasks), dtype=np.float64)
    for b_i in range(boot_act_idx.shape[0]):
        boot_act_counts[b_i] = np.bincount(boot_act_idx[b_i], minlength=n_act_tasks)

    pooled_all = _paired_pooled_auroc_boot(inv_act, y_arr, raw, hyb, boot_act_counts)
    between_all = _paired_pooled_auroc_boot(inv_act, y_arr, raw_bet_row, hyb_bet_rows, boot_act_counts)
    centered_all = _paired_pooled_auroc_boot(inv_act, y_arr, raw_cen_row, hyb_cen_rows, boot_act_counts)
    spearman_all = _paired_spearman_boot(task_y_mean, raw_tm, hyb_tms, boot_act_idx)

    # Also compute decomposition strictly on both-label active rows
    if n_both > 0:
        b_uniq, b_inv = np.unique(t_arr[both_row_mask], return_inverse=True)
        b_counts = np.bincount(b_inv, minlength=len(b_uniq)).astype(np.float64)
        b_y = y_arr[both_row_mask]
        b_pos = np.bincount(b_inv, weights=b_y, minlength=len(b_uniq)).astype(np.float64)
        b_ty = b_pos / b_counts
        rb_tm, rb_bet, rb_cen = _decompose_scores(raw[both_row_mask], b_inv, b_counts)
        hb_tms = np.empty((n_seeds, len(b_uniq)), dtype=np.float64)
        hb_bet = np.empty((n_seeds, int(both_row_mask.sum())), dtype=np.float64)
        hb_cen = np.empty((n_seeds, int(both_row_mask.sum())), dtype=np.float64)
        for s in range(n_seeds):
            tm_s, br_s, cr_s = _decompose_scores(hyb[s, both_row_mask], b_inv, b_counts)
            hb_tms[s] = tm_s
            hb_bet[s] = br_s
            hb_cen[s] = cr_s
        rng_bd = np.random.default_rng(boot_seed)
        b_idx = (
            rng_bd.integers(0, len(b_uniq), size=(n_boot, len(b_uniq)))
            if n_boot > 0
            else np.zeros((0, len(b_uniq)), dtype=np.int64)
        )
        b_cnts = np.zeros((b_idx.shape[0], len(b_uniq)), dtype=np.float64)
        for b_i in range(b_idx.shape[0]):
            b_cnts[b_i] = np.bincount(b_idx[b_i], minlength=len(b_uniq))
        decomp_both = {
            "pooled_auroc": _paired_pooled_auroc_boot(b_inv, b_y, raw[both_row_mask], hyb[:, both_row_mask], b_cnts),
            "between_task_prior_pooled_auroc": _paired_pooled_auroc_boot(b_inv, b_y, rb_bet, hb_bet, b_cnts),
            "between_task_spearman_rho": _paired_spearman_boot(b_ty, rb_tm, hb_tms, b_idx),
            "centered_within_task_pooled_auroc": _paired_pooled_auroc_boot(b_inv, b_y, rb_cen, hb_cen, b_cnts),
        }
    else:
        decomp_both = None

    d_pool = pooled_all["delta_mean"]
    d_cen = centered_all["delta_mean"]
    d_wmac = within_macro["delta_mean"]
    survival_centered = (
        None if (d_pool is None or abs(d_pool) < 1e-12 or d_cen is None) else float(d_cen / d_pool)
    )
    survival_wmac = (
        None if (d_pool is None or abs(d_pool) < 1e-12 or d_wmac is None) else float(d_wmac / d_pool)
    )

    # --- Top-k Selection (both-label primary; all-active-ge-k secondary reference) ---
    topk_both = _evaluate_topk_universe(
        y_arr, r_arr, raw, hyb, both_groups, ks, n_boot=n_boot, boot_seed=boot_seed
    )
    topk_active_by_k: dict[str, Any] = {}
    for k in ks:
        ge_groups = [g for g in groups_act if len(g) >= k]
        sub = _evaluate_topk_universe(
            y_arr, r_arr, raw, hyb, ge_groups, (k,), n_boot=n_boot, boot_seed=boot_seed
        )
        topk_active_by_k[f"k{k}"] = {
            "n_tasks_ge_k": int(len(ge_groups)),
            **sub["by_k"].get(f"k{k}", {}),
        }

    return {
        "seeds": seed_labels,
        "boot_draws": int(n_boot),
        "boot_seed": int(boot_seed),
        "denominators": denominators,
        "within_task_auroc_macro": within_macro,
        "within_task_auroc_attempt_weighted": within_weighted,
        "pairwise_concordance_macro": within_macro,
        "pairwise_concordance_micro": concordance_micro,
        "decomposition_all_active": {
            "pooled_auroc": pooled_all,
            "between_task_prior_pooled_auroc": between_all,
            "between_task_spearman_rho": spearman_all,
            "centered_within_task_pooled_auroc": centered_all,
            "delta_survival_ratio_centered_over_pooled": survival_centered,
            "delta_survival_ratio_within_macro_over_pooled": survival_wmac,
        },
        "decomposition_both_label": decomp_both,
        "topk_both_label": topk_both,
        "topk_all_active_ge_k": topk_active_by_k,
    }


# ---------------------------------------------------------------------------
# Step 3 — Early-Abort Simulators (Per-Task Pruning & Global Val-Calibrated)
# ---------------------------------------------------------------------------

def _interp_savings_at_recall(
    recall_curve: np.ndarray,
    saved_curve: np.ndarray,
    target_recall: float,
) -> tuple[float | None, bool]:
    """Interpolate remaining_steps_saved_pct at target_recall along a monotonic curve.

    Curves are ordered from highest recall (no pruning: recall=1.0, saved=0.0)
    down to lowest recall (keep_1). Returns (value, ceiling_reached).
    """
    r = np.asarray(recall_curve, dtype=np.float64)
    s = np.asarray(saved_curve, dtype=np.float64)
    if r.size == 0:
        return None, False
    # Handle ceiling: even the most aggressive point has recall >= target_recall
    if r[-1] >= target_recall:
        return float(s[-1]), True
    if r[0] < target_recall:
        return None, False
    for idx in range(len(r) - 1):
        r0, r1 = r[idx], r[idx + 1]
        s0, s1 = s[idx], s[idx + 1]
        if r0 >= target_recall >= r1:
            if abs(r0 - r1) <= 1e-12:
                return float(max(s0, s1)), False
            alpha = (r0 - target_recall) / (r0 - r1)
            return float(s0 + alpha * (s1 - s0)), False
    return float(s[-1]), False


def evaluate_per_task_pruning(
    tasks: np.ndarray,
    y: np.ndarray,
    total_steps: np.ndarray,
    t_horizon: int,
    raw_scores: np.ndarray,
    hyb_scores: np.ndarray,
    ks: tuple[int, ...] = (1, 2, 4),
    recall_targets: tuple[float, ...] = RECALL_TARGETS,
    n_boot: int = BOOT_DRAWS,
    boot_seed: int = BOOT_SEED,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Regime 1: Per-task multi-attempt pruning (Best-of-N context).

    Uses total_steps strictly post-hoc via rem_j = max(0, total_steps_j - t).
    """
    t_arr = np.asarray(tasks).astype(str)
    y_arr = np.asarray(y, dtype=np.int64)
    ts_arr = np.asarray(total_steps, dtype=np.float64)
    rem_arr = np.maximum(0.0, ts_arr - float(t_horizon))
    raw = np.asarray(raw_scores, dtype=np.float64)
    hyb = np.asarray(hyb_scores, dtype=np.float64)
    if hyb.ndim == 1:
        hyb = hyb[None, :]
    n_seeds = hyb.shape[0]
    seed_labels = list(seeds) if seeds is not None else list(range(n_seeds))

    uniq, _, groups = _group_task_indices(t_arr)
    n_tasks = len(groups)
    solvable = np.array([1.0 if y_arr[g].sum() > 0 else 0.0 for g in groups], dtype=np.float64)
    task_rem = np.array([float(rem_arr[g].sum()) for g in groups], dtype=np.float64)
    task_tot_steps = np.array([float(ts_arr[g].sum()) for g in groups], dtype=np.float64)

    prune_fracs = np.linspace(0.0, 0.99, 100)
    # Build keep counts grid (G = 101 points: p=0..0.99 plus explicit keep_1 endpoint)
    G = len(prune_fracs) + 1
    task_keep_grid = np.empty((n_tasks, G), dtype=np.int64)
    for i, g in enumerate(groups):
        ni = len(g)
        for p_idx, p in enumerate(prune_fracs):
            task_keep_grid[i, p_idx] = max(1, int(math.ceil((1.0 - p) * ni)))
        task_keep_grid[i, -1] = 1

    def _build_matrices(score_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pass_mat = np.empty((n_tasks, G), dtype=np.float64)
        ab_rem_mat = np.empty((n_tasks, G), dtype=np.float64)
        for i, g in enumerate(groups):
            yg = y_arr[g]
            rg = rem_arr[g]
            sg = score_vec[g]
            cache: dict[int, tuple[float, float]] = {}
            for p_idx in range(G):
                kk = int(task_keep_grid[i, p_idx])
                if kk not in cache:
                    st = tie_aware_topk_task_stats(yg, sg, rg, kk)
                    cache[kk] = (st["pass_at_k"], st["aborted_rem_steps"])
                pass_mat[i, p_idx], ab_rem_mat[i, p_idx] = cache[kk]
        return pass_mat, ab_rem_mat

    raw_pass_m, raw_ab_m = _build_matrices(raw)
    hyb_pass_ms = []
    hyb_ab_ms = []
    for s in range(n_seeds):
        pm, am = _build_matrices(hyb[s])
        hyb_pass_ms.append(pm)
        hyb_ab_ms.append(am)
    hyb_pass_mean_m = np.mean(hyb_pass_ms, axis=0)
    hyb_ab_mean_m = np.mean(hyb_ab_ms, axis=0)

    n_solvable_obs = float(solvable.sum())
    tot_rem_obs = float(task_rem.sum())
    tot_steps_obs = float(task_tot_steps.sum())

    def _curve(pm: np.ndarray, am: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rec = pm.sum(axis=0) / max(n_solvable_obs, 1e-12)
        sav_rem = 100.0 * am.sum(axis=0) / max(tot_rem_obs, 1e-12)
        sav_tot = 100.0 * am.sum(axis=0) / max(tot_steps_obs, 1e-12)
        return rec, sav_rem, sav_tot

    r_rec, r_sav_rem, r_sav_tot = _curve(raw_pass_m, raw_ab_m)
    hm_rec, hm_sav_rem, hm_sav_tot = _curve(hyb_pass_mean_m, hyb_ab_mean_m)
    hs_curves = [_curve(hyb_pass_ms[s], hyb_ab_ms[s]) for s in range(n_seeds)]

    rng = np.random.default_rng(boot_seed)
    boot_counts = (
        rng.multinomial(n_tasks, np.full(n_tasks, 1.0 / n_tasks), size=n_boot).astype(np.float64)
        if n_tasks > 0 and n_boot > 0
        else np.zeros((0, n_tasks), dtype=np.float64)
    )

    at_recall: dict[str, Any] = {}
    for rt in recall_targets:
        rk = f"recall_{int(round(rt * 100))}pct"
        r_pt, r_ceil = _interp_savings_at_recall(r_rec, r_sav_rem, rt)
        hm_pt, hm_ceil = _interp_savings_at_recall(hm_rec, hm_sav_rem, rt)
        h_pts = []
        h_ceils = []
        for s in range(n_seeds):
            hp, hc = _interp_savings_at_recall(hs_curves[s][0], hs_curves[s][1], rt)
            h_pts.append(hp)
            h_ceils.append(hc)
        d_pt = None if (r_pt is None or hm_pt is None) else float(hm_pt - r_pt)
        d_seed_pts = [
            None if (r_pt is None or hp is None) else float(hp - r_pt) for hp in h_pts
        ]
        # Total active steps saved at matched recall (context vs v3.0.0)
        r_tot_pt, _ = _interp_savings_at_recall(r_rec, r_sav_tot, rt)
        hm_tot_pt, _ = _interp_savings_at_recall(hm_rec, hm_sav_tot, rt)

        r_b: list[float] = []
        hm_b: list[float] = []
        dm_b: list[float] = []
        ds_b: list[list[float]] = [[] for _ in range(n_seeds)]

        if boot_counts.shape[0] > 0:
            solv_b = boot_counts @ solvable
            rem_b = boot_counts @ task_rem
            r_rec_b = (boot_counts @ raw_pass_m) / np.maximum(solv_b[:, None], 1e-12)
            r_sav_b = 100.0 * (boot_counts @ raw_ab_m) / np.maximum(rem_b[:, None], 1e-12)
            hm_rec_b = (boot_counts @ hyb_pass_mean_m) / np.maximum(solv_b[:, None], 1e-12)
            hm_sav_b = 100.0 * (boot_counts @ hyb_ab_mean_m) / np.maximum(rem_b[:, None], 1e-12)
            hs_rec_b = [
                (boot_counts @ hyb_pass_ms[s]) / np.maximum(solv_b[:, None], 1e-12)
                for s in range(n_seeds)
            ]
            hs_sav_b = [
                100.0 * (boot_counts @ hyb_ab_ms[s]) / np.maximum(rem_b[:, None], 1e-12)
                for s in range(n_seeds)
            ]
            for b_i in range(boot_counts.shape[0]):
                if solv_b[b_i] <= 0 or rem_b[b_i] <= 0:
                    continue
                rv, _ = _interp_savings_at_recall(r_rec_b[b_i], r_sav_b[b_i], rt)
                hv, _ = _interp_savings_at_recall(hm_rec_b[b_i], hm_sav_b[b_i], rt)
                if rv is None or hv is None:
                    continue
                r_b.append(rv)
                hm_b.append(hv)
                dm_b.append(hv - rv)
                for s in range(n_seeds):
                    hsv, _ = _interp_savings_at_recall(hs_rec_b[s][b_i], hs_sav_b[s][b_i], rt)
                    if hsv is not None:
                        ds_b[s].append(hsv - rv)

        at_recall[rk] = {
            "target_recall_pct": float(100.0 * rt),
            "raw_qwen_remaining_steps_saved_pct": r_pt,
            "raw_qwen_ci95": _ci95(r_b),
            "raw_qwen_total_active_steps_saved_pct": r_tot_pt,
            "raw_qwen_ceiling_reached": bool(r_ceil),
            "hybrid_jepa_mean_remaining_steps_saved_pct": hm_pt,
            "hybrid_jepa_mean_ci95": _ci95(hm_b),
            "hybrid_jepa_mean_total_active_steps_saved_pct": hm_tot_pt,
            "hybrid_jepa_ceiling_reached": bool(hm_ceil),
            "hybrid_jepa_per_seed_remaining_steps_saved_pct": h_pts,
            "hybrid_jepa_per_seed_ceiling_reached": h_ceils,
            "delta_mean_pp": d_pt,
            "delta_mean_ci95": _ci95(dm_b),
            "delta_per_seed_pp": d_seed_pts,
            "delta_per_seed_ci95": [_ci95(ds_b[s]) for s in range(n_seeds)],
        }

    # Discrete keep top-k operating points
    by_k: dict[str, Any] = {}
    for k in ks:
        r_pk = np.empty(n_tasks, dtype=np.float64)
        r_ab = np.empty(n_tasks, dtype=np.float64)
        h_pk = np.empty((n_seeds, n_tasks), dtype=np.float64)
        h_ab = np.empty((n_seeds, n_tasks), dtype=np.float64)
        for i, g in enumerate(groups):
            yg = y_arr[g]
            rg = rem_arr[g]
            sr = tie_aware_topk_task_stats(yg, raw[g], rg, k)
            r_pk[i] = sr["pass_at_k"]
            r_ab[i] = sr["aborted_rem_steps"]
            for s in range(n_seeds):
                sh = tie_aware_topk_task_stats(yg, hyb[s, g], rg, k)
                h_pk[s, i] = sh["pass_at_k"]
                h_ab[s, i] = sh["aborted_rem_steps"]
        hm_pk = h_pk.mean(axis=0)
        hm_ab = h_ab.mean(axis=0)
        by_k[f"k{k}"] = {
            "k": int(k),
            "raw_qwen_task_solve_recall_pct": float(100.0 * r_pk.sum() / max(n_solvable_obs, 1e-12)),
            "raw_qwen_remaining_steps_saved_pct": float(100.0 * r_ab.sum() / max(tot_rem_obs, 1e-12)),
            "hybrid_jepa_mean_task_solve_recall_pct": float(100.0 * hm_pk.sum() / max(n_solvable_obs, 1e-12)),
            "hybrid_jepa_mean_remaining_steps_saved_pct": float(100.0 * hm_ab.sum() / max(tot_rem_obs, 1e-12)),
            "hybrid_jepa_per_seed_remaining_steps_saved_pct": [
                float(100.0 * h_ab[s].sum() / max(tot_rem_obs, 1e-12)) for s in range(n_seeds)
            ],
            "delta_remaining_steps_saved_pp": float(100.0 * (hm_ab.sum() - r_ab.sum()) / max(tot_rem_obs, 1e-12)),
        }

    return {
        "n_tasks_active": int(n_tasks),
        "n_tasks_solvable": int(n_solvable_obs),
        "total_remaining_steps": float(tot_rem_obs),
        "total_active_steps": float(tot_steps_obs),
        "seeds": seed_labels,
        "at_recall": at_recall,
        "discrete_keep_k": by_k,
    }


def calibrate_val_recall_threshold(
    val_y: np.ndarray,
    val_scores: np.ndarray,
    target_recall: float,
) -> float:
    """Calibrate an abort threshold tau strictly on validation labels/scores.

    Policy aborts when score < tau. Returns the highest threshold tau such that
    at least target_recall of validation positives (y == 1) survive (score >= tau).
    """
    vy = np.asarray(val_y, dtype=np.int64)
    vs = np.asarray(val_scores, dtype=np.float64)
    if vy.shape != vs.shape or vy.size == 0:
        raise ValueError("Invalid validation arrays for threshold calibration")
    if not (0.0 < target_recall <= 1.0):
        raise ValueError(f"target_recall must be in (0, 1], got {target_recall}")
    pos_scores = np.sort(vs[vy == 1])
    if pos_scores.size == 0:
        raise ValueError("Validation split contains no positive examples")
    # Smallest score among retained positives: need at least ceil(target_recall * n_pos) >= tau
    n_pos = pos_scores.size
    n_keep = int(math.ceil(target_recall * n_pos))
    idx = max(0, n_pos - n_keep)
    return float(pos_scores[idx])


def evaluate_global_early_abort_with_frozen_tau(
    tasks: np.ndarray,
    y: np.ndarray,
    total_steps: np.ndarray,
    t_horizon: int,
    raw_scores: np.ndarray,
    hyb_scores: np.ndarray,
    raw_taus: dict[str, float],
    hyb_taus_per_seed: list[dict[str, float]],
    recall_targets: tuple[float, ...] = RECALL_TARGETS,
    n_boot: int = BOOT_DRAWS,
    boot_seed: int = BOOT_SEED,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Regime 2: Apply frozen nebius_val-calibrated thresholds (zero test tuning)."""
    t_arr = np.asarray(tasks).astype(str)
    y_arr = np.asarray(y, dtype=np.float64)
    ts_arr = np.asarray(total_steps, dtype=np.float64)
    rem_arr = np.maximum(0.0, ts_arr - float(t_horizon))
    raw = np.asarray(raw_scores, dtype=np.float64)
    hyb = np.asarray(hyb_scores, dtype=np.float64)
    if hyb.ndim == 1:
        hyb = hyb[None, :]
    n_seeds = hyb.shape[0]
    seed_labels = list(seeds) if seeds is not None else list(range(n_seeds))

    uniq, inv = np.unique(t_arr, return_inverse=True)
    n_tasks = len(uniq)
    tot_pos_per_t = np.bincount(inv, weights=y_arr, minlength=n_tasks)
    tot_rem_per_t = np.bincount(inv, weights=rem_arr, minlength=n_tasks)
    tot_steps_per_t = np.bincount(inv, weights=ts_arr, minlength=n_tasks)
    cnt_per_t = np.bincount(inv, minlength=n_tasks).astype(np.float64)

    tot_pos = float(tot_pos_per_t.sum())
    tot_rem = float(tot_rem_per_t.sum())
    tot_steps = float(tot_steps_per_t.sum())
    tot_n = float(cnt_per_t.sum())

    q_keys = ["q00"] + sorted(k for k in raw_taus.keys() if k != "q00")
    G = len(q_keys)

    def _build_q_matrices(score_vec: np.ndarray, tau_map: dict[str, float]) -> dict[str, np.ndarray]:
        surv_pos_m = np.empty((n_tasks, G), dtype=np.float64)
        ab_rem_m = np.empty((n_tasks, G), dtype=np.float64)
        ab_cnt_m = np.empty((n_tasks, G), dtype=np.float64)
        taus = np.empty(G, dtype=np.float64)
        for q_i, qk in enumerate(q_keys):
            tau = float("-inf") if qk == "q00" else float(tau_map[qk])
            taus[q_i] = tau
            aborted = (score_vec < tau).astype(np.float64)
            surv_pos_m[:, q_i] = np.bincount(inv, weights=y_arr * (1.0 - aborted), minlength=n_tasks)
            ab_rem_m[:, q_i] = np.bincount(inv, weights=rem_arr * aborted, minlength=n_tasks)
            ab_cnt_m[:, q_i] = np.bincount(inv, weights=aborted, minlength=n_tasks)
        return {"surv_pos": surv_pos_m, "ab_rem": ab_rem_m, "ab_cnt": ab_cnt_m, "taus": taus}

    raw_m = _build_q_matrices(raw, raw_taus)
    hyb_ms = [_build_q_matrices(hyb[s], hyb_taus_per_seed[s]) for s in range(n_seeds)]
    hm_surv_pos = np.mean([m["surv_pos"] for m in hyb_ms], axis=0)
    hm_ab_rem = np.mean([m["ab_rem"] for m in hyb_ms], axis=0)
    hm_ab_cnt = np.mean([m["ab_cnt"] for m in hyb_ms], axis=0)

    rng = np.random.default_rng(boot_seed)
    boot_counts = (
        rng.multinomial(n_tasks, np.full(n_tasks, 1.0 / n_tasks), size=n_boot).astype(np.float64)
        if n_tasks > 0 and n_boot > 0
        else np.zeros((0, n_tasks), dtype=np.float64)
    )

    by_q: dict[str, Any] = {}
    for q_i, qk in enumerate(q_keys):
        r_rec = float(100.0 * raw_m["surv_pos"][:, q_i].sum() / max(tot_pos, 1e-12))
        r_sav_rem = float(100.0 * raw_m["ab_rem"][:, q_i].sum() / max(tot_rem, 1e-12))
        r_sav_tot = float(100.0 * raw_m["ab_rem"][:, q_i].sum() / max(tot_steps, 1e-12))
        r_ab_rate = float(100.0 * raw_m["ab_cnt"][:, q_i].sum() / max(tot_n, 1e-12))

        hm_rec = float(100.0 * hm_surv_pos[:, q_i].sum() / max(tot_pos, 1e-12))
        hm_sav_rem = float(100.0 * hm_ab_rem[:, q_i].sum() / max(tot_rem, 1e-12))
        hm_sav_tot = float(100.0 * hm_ab_rem[:, q_i].sum() / max(tot_steps, 1e-12))
        hm_ab_rate = float(100.0 * hm_ab_cnt[:, q_i].sum() / max(tot_n, 1e-12))

        h_recs = [
            float(100.0 * hyb_ms[s]["surv_pos"][:, q_i].sum() / max(tot_pos, 1e-12))
            for s in range(n_seeds)
        ]
        h_savs = [
            float(100.0 * hyb_ms[s]["ab_rem"][:, q_i].sum() / max(tot_rem, 1e-12))
            for s in range(n_seeds)
        ]

        if boot_counts.shape[0] > 0:
            _, rec_d_ci = _ratio_boot_mean_ci(
                hm_surv_pos[:, q_i] - raw_m["surv_pos"][:, q_i], tot_pos_per_t, boot_counts, scale=100.0
            )
            _, sav_d_ci = _ratio_boot_mean_ci(
                hm_ab_rem[:, q_i] - raw_m["ab_rem"][:, q_i], tot_rem_per_t, boot_counts, scale=100.0
            )
        else:
            rec_d_ci = [None, None]
            sav_d_ci = [None, None]

        by_q[qk] = {
            "raw_tau": None if qk == "q00" else float(raw_m["taus"][q_i]),
            "hybrid_tau_per_seed": (
                [None] * n_seeds if qk == "q00" else [float(hyb_ms[s]["taus"][q_i]) for s in range(n_seeds)]
            ),
            "raw_qwen": {
                "abort_rate_pct": r_ab_rate,
                "attempt_recall_pct": r_rec,
                "remaining_steps_saved_pct": r_sav_rem,
                "total_active_steps_saved_pct": r_sav_tot,
                "random_remaining_steps_saved_pct": r_ab_rate,
            },
            "hybrid_jepa_mean": {
                "abort_rate_pct": hm_ab_rate,
                "attempt_recall_pct": hm_rec,
                "remaining_steps_saved_pct": hm_sav_rem,
                "total_active_steps_saved_pct": hm_sav_tot,
                "random_remaining_steps_saved_pct": hm_ab_rate,
            },
            "hybrid_jepa_per_seed": {
                "attempt_recall_pct": h_recs,
                "remaining_steps_saved_pct": h_savs,
            },
            "delta_mean_recall_pp": float(hm_rec - r_rec),
            "delta_mean_recall_ci95": rec_d_ci,
            "delta_mean_remaining_steps_saved_pp": float(hm_sav_rem - r_sav_rem),
            "delta_mean_remaining_steps_saved_ci95": sav_d_ci,
        }

    # Interpolated matched-recall savings along the strictly val-calibrated frontier
    r_rec_c = raw_m["surv_pos"].sum(axis=0) / max(tot_pos, 1e-12)
    r_sav_c = 100.0 * raw_m["ab_rem"].sum(axis=0) / max(tot_rem, 1e-12)
    r_tot_c = 100.0 * raw_m["ab_rem"].sum(axis=0) / max(tot_steps, 1e-12)

    hm_rec_c = hm_surv_pos.sum(axis=0) / max(tot_pos, 1e-12)
    hm_sav_c = 100.0 * hm_ab_rem.sum(axis=0) / max(tot_rem, 1e-12)
    hm_tot_c = 100.0 * hm_ab_rem.sum(axis=0) / max(tot_steps, 1e-12)

    hs_rec_c = [hyb_ms[s]["surv_pos"].sum(axis=0) / max(tot_pos, 1e-12) for s in range(n_seeds)]
    hs_sav_c = [100.0 * hyb_ms[s]["ab_rem"].sum(axis=0) / max(tot_rem, 1e-12) for s in range(n_seeds)]

    def _best_discrete_q(rec_curve: np.ndarray, sav_curve: np.ndarray, rt: float) -> dict[str, Any]:
        best_i = None
        for i in range(G):
            if rec_curve[i] >= rt:
                if best_i is None or sav_curve[i] > sav_curve[best_i]:
                    best_i = i
        if best_i is None:
            return {"q_key": None, "recall_pct": None, "remaining_steps_saved_pct": None}
        return {
            "q_key": q_keys[best_i],
            "recall_pct": float(100.0 * rec_curve[best_i]),
            "remaining_steps_saved_pct": float(sav_curve[best_i]),
        }

    at_recall: dict[str, Any] = {}
    for rt in recall_targets:
        rk = f"recall_{int(round(rt * 100))}pct"
        r_pt, r_ceil = _interp_savings_at_recall(r_rec_c, r_sav_c, rt)
        hm_pt, hm_ceil = _interp_savings_at_recall(hm_rec_c, hm_sav_c, rt)
        r_tot_pt, _ = _interp_savings_at_recall(r_rec_c, r_tot_c, rt)
        hm_tot_pt, _ = _interp_savings_at_recall(hm_rec_c, hm_tot_c, rt)
        h_pts = [_interp_savings_at_recall(hs_rec_c[s], hs_sav_c[s], rt)[0] for s in range(n_seeds)]
        d_pt = None if (r_pt is None or hm_pt is None) else float(hm_pt - r_pt)
        d_seed_pts = [None if (r_pt is None or hp is None) else float(hp - r_pt) for hp in h_pts]

        r_b: list[float] = []
        hm_b: list[float] = []
        dm_b: list[float] = []
        ds_b: list[list[float]] = [[] for _ in range(n_seeds)]
        if boot_counts.shape[0] > 0:
            pos_b = boot_counts @ tot_pos_per_t
            rem_b = boot_counts @ tot_rem_per_t
            r_rb = (boot_counts @ raw_m["surv_pos"]) / np.maximum(pos_b[:, None], 1e-12)
            r_sb = 100.0 * (boot_counts @ raw_m["ab_rem"]) / np.maximum(rem_b[:, None], 1e-12)
            hm_rb = (boot_counts @ hm_surv_pos) / np.maximum(pos_b[:, None], 1e-12)
            hm_sb = 100.0 * (boot_counts @ hm_ab_rem) / np.maximum(rem_b[:, None], 1e-12)
            hs_rb = [(boot_counts @ hyb_ms[s]["surv_pos"]) / np.maximum(pos_b[:, None], 1e-12) for s in range(n_seeds)]
            hs_sb = [100.0 * (boot_counts @ hyb_ms[s]["ab_rem"]) / np.maximum(rem_b[:, None], 1e-12) for s in range(n_seeds)]
            for b_i in range(boot_counts.shape[0]):
                if pos_b[b_i] <= 0 or rem_b[b_i] <= 0:
                    continue
                rv, _ = _interp_savings_at_recall(r_rb[b_i], r_sb[b_i], rt)
                hv, _ = _interp_savings_at_recall(hm_rb[b_i], hm_sb[b_i], rt)
                if rv is None or hv is None:
                    continue
                r_b.append(rv)
                hm_b.append(hv)
                dm_b.append(hv - rv)
                for s in range(n_seeds):
                    hsv, _ = _interp_savings_at_recall(hs_rb[s][b_i], hs_sb[s][b_i], rt)
                    if hsv is not None:
                        ds_b[s].append(hsv - rv)

        at_recall[rk] = {
            "target_recall_pct": float(100.0 * rt),
            "raw_qwen_remaining_steps_saved_pct": r_pt,
            "raw_qwen_ci95": _ci95(r_b),
            "raw_qwen_total_active_steps_saved_pct": r_tot_pt,
            "raw_qwen_ceiling_reached": bool(r_ceil),
            "raw_qwen_discrete_achievable": _best_discrete_q(r_rec_c, r_sav_c, rt),
            "hybrid_jepa_mean_remaining_steps_saved_pct": hm_pt,
            "hybrid_jepa_mean_ci95": _ci95(hm_b),
            "hybrid_jepa_mean_total_active_steps_saved_pct": hm_tot_pt,
            "hybrid_jepa_ceiling_reached": bool(hm_ceil),
            "hybrid_jepa_discrete_achievable": _best_discrete_q(hm_rec_c, hm_sav_c, rt),
            "hybrid_jepa_per_seed_remaining_steps_saved_pct": h_pts,
            "delta_mean_pp": d_pt,
            "delta_mean_ci95": _ci95(dm_b),
            "delta_per_seed_pp": d_seed_pts,
            "delta_per_seed_ci95": [_ci95(ds_b[s]) for s in range(n_seeds)],
        }

    return {
        "n_tasks_active": int(n_tasks),
        "total_remaining_steps": float(tot_rem),
        "total_active_steps": float(tot_steps),
        "seeds": seed_labels,
        "by_val_quantile": by_q,
        "at_recall_interpolated": at_recall,
    }


# ---------------------------------------------------------------------------
# Step 4 — Automated Pre-Registered Routing Verdict
# ---------------------------------------------------------------------------

def compute_routing_verdict(
    cells: dict[str, Any],
    pruning_cells: dict[str, Any],
    global_abort_cells: dict[str, Any],
) -> dict[str, Any]:
    """Compute pre-registered routing verdict on primary nebius_test 100pct."""
    by_horizon: dict[str, Any] = {}
    for t in PREFIX_TS:
        key = f"100pct_t{t}_nebius_test"
        w_mac = cells[key]["within_task_auroc_macro"]
        delta = w_mac["delta_mean"]
        ci = w_mac["delta_mean_ci95"]
        target_a = delta is not None and delta >= 0.03
        target_b = delta is not None and ci[0] is not None and ci[0] > 0.0

        pr90 = pruning_cells[key]["at_recall"]["recall_90pct"]
        p_hyb = pr90["hybrid_jepa_mean_remaining_steps_saved_pct"]
        p_raw = pr90["raw_qwen_remaining_steps_saved_pct"]
        p_ci = pr90["delta_mean_ci95"]
        target_c_pruning = (
            p_hyb is not None and p_raw is not None and p_hyb >= 20.0 and p_hyb > p_raw
        )

        gl90 = (global_abort_cells.get(key) or {}).get("at_recall_interpolated", {}).get("recall_90pct")
        if gl90 is not None:
            g_hyb = gl90["hybrid_jepa_mean_remaining_steps_saved_pct"]
            g_raw = gl90["raw_qwen_remaining_steps_saved_pct"]
            g_ci = gl90["delta_mean_ci95"]
            target_c_global = (
                g_hyb is not None and g_raw is not None and g_hyb >= 20.0 and g_hyb > g_raw
            )
        else:
            g_hyb = g_raw = None
            g_ci = [None, None]
            target_c_global = False

        target_c_both = bool(target_c_pruning and target_c_global)
        if not target_b or (delta is not None and delta <= 0.0):
            h_verdict = "ROUTE_DIFFICULTY_PRIOR_ONLY"
        elif target_a and target_b and target_c_both:
            h_verdict = "ROUTE_WITHIN_TASK_SIGNAL_CONFIRMED"
        else:
            h_verdict = "ROUTE_MARGINAL_SUB_TARGET"

        by_horizon[f"t{t}"] = {
            "within_task_auroc_macro_delta": delta,
            "within_task_auroc_macro_delta_ci95": ci,
            "target_a_delta_ge_0.03": bool(target_a),
            "target_b_ci_lo_gt_0": bool(target_b),
            "target_c_pruning_90pct": {
                "hybrid_remaining_steps_saved_pct": p_hyb,
                "raw_remaining_steps_saved_pct": p_raw,
                "delta_pp": pr90["delta_mean_pp"],
                "delta_ci95": p_ci,
                "passed": bool(target_c_pruning),
            },
            "target_c_global_90pct": {
                "hybrid_remaining_steps_saved_pct": g_hyb,
                "raw_remaining_steps_saved_pct": g_raw,
                "delta_pp": None if gl90 is None else gl90["delta_mean_pp"],
                "delta_ci95": g_ci,
                "passed": bool(target_c_global),
            },
            "target_c_passed_both_regimes": target_c_both,
            "horizon_verdict": h_verdict,
        }

    h_list = list(by_horizon.values())
    n_b_pass = sum(1 for h in h_list if h["target_b_ci_lo_gt_0"])
    n_all_pass = sum(1 for h in h_list if h["horizon_verdict"] == "ROUTE_WITHIN_TASK_SIGNAL_CONFIRMED")
    if n_b_pass == 0:
        verdict = "ROUTE_DIFFICULTY_PRIOR_ONLY"
        rec = (
            "Do NOT wire v3.0.0 into a live agent. Proceed directly to Exp B "
            "(prefix behavioral features) and Exp C0 (step-0 residualization z_t - z_0 "
            "plus action/observation separation and matched-capacity Arm 4 control)."
        )
    elif n_all_pass == len(h_list):
        verdict = "ROUTE_WITHIN_TASK_SIGNAL_CONFIRMED"
        rec = (
            "Run Exp B (behavioral control) and Exp C0 (action/observation separation "
            "and matched-capacity Arm 4 control), then advance to live early-stopping "
            "token/GPU/wall-clock benchmarking."
        )
    else:
        verdict = "ROUTE_MARGINAL_SUB_TARGET"
        rec = (
            "Run Exp B (prefix behavioral features) and Exp C0 (step-0 residualization "
            "z_t - z_0, action/observation separation, and matched-capacity Arm 4 control) "
            "before any live agent integration."
        )

    low_label_readout: dict[str, Any] = {}
    for b in ("10pct", "25pct"):
        low_label_readout[b] = {}
        for t in PREFIX_TS:
            key = f"{b}_t{t}_nebius_test"
            w_mac = cells[key]["within_task_auroc_macro"]
            low_label_readout[b][f"t{t}"] = {
                "within_task_auroc_macro_delta": w_mac["delta_mean"],
                "within_task_auroc_macro_delta_ci95": w_mac["delta_mean_ci95"],
                "target_a_delta_ge_0.03": bool(w_mac["delta_mean"] is not None and w_mac["delta_mean"] >= 0.03),
                "target_b_ci_lo_gt_0": bool(
                    w_mac["delta_mean_ci95"][0] is not None and w_mac["delta_mean_ci95"][0] > 0.0
                ),
            }

    return {
        "primary_split": "nebius_test",
        "primary_budget": "100pct",
        "targets": {
            "target_a": "within_task_auroc_macro_delta >= +0.03",
            "target_b": "task-clustered paired 95% CI lower bound > 0",
            "target_c": "remaining active steps saved at 90% recall >= 20% AND strictly > raw_qwen",
        },
        "n_primary_horizons_clearing_target_b": int(n_b_pass),
        "n_primary_horizons_clearing_all_targets": int(n_all_pass),
        "verdict_by_horizon": by_horizon,
        "low_label_readout_nebius_test": low_label_readout,
        "routing_verdict": verdict,
        "next_action_recommendation": rec,
    }


# ---------------------------------------------------------------------------
# Data Loading & Full Audit Runner (Lazy Pandas Import)
# ---------------------------------------------------------------------------

def _extract_exp15c_taus(exp15c_full: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract verified per-seed nebius_val-calibrated taus and arm references."""
    by_seed = {int(entry["seed"]): entry for entry in exp15c_full["arms"]}
    if sorted(by_seed.keys()) != sorted(SEEDS):
        raise ValueError(f"Expected seeds {SEEDS} in full exp15c JSON, got {sorted(by_seed.keys())}")

    taus: dict[str, Any] = {}
    for budget in ("10pct", "100pct"):
        for t in PREFIX_TS:
            tk = f"t{t}"
            raw_tau_map: dict[str, float] = {}
            hyb_tau_list: list[dict[str, float]] = []
            for s in SEEDS:
                ab_raw = by_seed[s]["budgets"][budget]["arm3_raw_full"]["abort"][tk]["splits"]
                ab_hyb = by_seed[s]["budgets"][budget]["arm5_hybrid_fusion"]["abort"][tk]["splits"]
                # Verify zero test leakage: tau must be identical across all 3 test splits
                r_map_s: dict[str, float] = {}
                h_map_s: dict[str, float] = {}
                for qk in ABORT_QS:
                    r_vals = [float(ab_raw[sp]["by_q"][qk]["tau"]) for sp in SPLITS]
                    h_vals = [float(ab_hyb[sp]["by_q"][qk]["tau"]) for sp in SPLITS]
                    if max(r_vals) - min(r_vals) > 0.0:
                        raise ValueError(f"Raw tau mismatch across splits for {budget} {tk} {qk} seed {s}: {r_vals}")
                    if max(h_vals) - min(h_vals) > 0.0:
                        raise ValueError(f"Hybrid tau mismatch across splits for {budget} {tk} {qk} seed {s}: {h_vals}")
                    r_map_s[qk] = r_vals[0]
                    h_map_s[qk] = h_vals[0]
                if not raw_tau_map:
                    raw_tau_map = r_map_s
                else:
                    for qk in ABORT_QS:
                        if abs(raw_tau_map[qk] - r_map_s[qk]) > 1e-12:
                            raise ValueError(f"Deterministic raw tau differs across seeds for {budget} {tk} {qk}")
                hyb_tau_list.append(h_map_s)
            taus[f"{budget}_{tk}"] = {"raw": raw_tau_map, "hybrid_per_seed": hyb_tau_list}

    # Reference summary from exp15c for arms absent from paired_recovery_v3 .npz files
    refs: dict[str, Any] = {}
    agg_b = exp15c_full.get("aggregate", {}).get("budgets", {})
    for budget in ("10pct", "100pct"):
        refs[budget] = {}
        for arm in ("arm4_random_gru_plus_num", "arm5_frozen_z_plus_num"):
            refs[budget][arm] = {}
            for t in PREFIX_TS:
                tk = f"t{t}"
                refs[budget][arm][tk] = {}
                for sp in SPLITS:
                    by_q = agg_b[budget][arm]["abort"][tk]["splits"][sp]["by_q"]
                    refs[budget][arm][tk][sp] = {
                        qk: {
                            "tau_mean": by_q[qk]["tau"]["mean"],
                            "recall_retained_active_pct_mean": by_q[qk]["recall_retained_active_pct"]["mean"],
                            "total_active_steps_saved_pct_mean": by_q[qk]["steps_saved_active_pct"]["mean"],
                        }
                        for qk in ABORT_QS
                    }
    return taus, refs


def run_audit(
    pack_dir: Path,
    paired_dir: Path,
    exp15c_full_json: Path,
    out_json: Path,
    n_boot: int = BOOT_DRAWS,
    boot_seed: int = BOOT_SEED,
) -> dict[str, Any]:
    import pandas as pd  # Lazy import so repo .venv pytest works without pandas

    manifest = json.loads((REPO_ROOT / "results" / "v3.0.0-artifacts.json").read_text(encoding="utf-8"))["files"]
    paired_ref = json.loads((REPO_ROOT / "results" / "replay" / "paired.json").read_text(encoding="utf-8"))
    split_manifest = json.loads(
        (REPO_ROOT / "experiments" / "08_exp15_neural_world_model" / "split_manifest.json").read_text(encoding="utf-8")
    )
    repo_sets = {
        sp: set(split_manifest[sp]["repos"])
        for sp in ("nebius_train", "nebius_val", "nebius_test", "harbor_test_4b", "harbor_test_9b")
    }
    nebius_pairs = [("nebius_train", "nebius_val"), ("nebius_train", "nebius_test"), ("nebius_val", "nebius_test")]
    for a, b in nebius_pairs:
        if repo_sets[a] & repo_sets[b]:
            raise AssertionError(f"Repo overlap between {a} and {b}")
    for h_sp in ("harbor_test_4b", "harbor_test_9b"):
        for n_sp in ("nebius_train", "nebius_val", "nebius_test"):
            if repo_sets[h_sp] & repo_sets[n_sp]:
                raise AssertionError(f"Repo overlap between {h_sp} and {n_sp}")
    split_manifest_audit = {
        "verified": True,
        "repo_counts": {sp: len(rs) for sp, rs in repo_sets.items()},
        "nebius_disjoint": True,
        "harbor_disjoint_from_nebius": True,
        "harbor_4b_9b_shared_repos": len(repo_sets["harbor_test_4b"] & repo_sets["harbor_test_9b"]),
    }

    # Verify full per-seed exp15c JSON checksum (for Step 3.2 val-calibrated taus)
    exp15c_sha = sha256_file(exp15c_full_json)
    if exp15c_sha != EXPECTED_EXP15C_FULL_SHA256:
        raise RuntimeError(
            f"exp15c full JSON SHA256 mismatch: {exp15c_sha} != {EXPECTED_EXP15C_FULL_SHA256}"
        )
    exp15c_full = json.loads(exp15c_full_json.read_text(encoding="utf-8"))
    val_taus, exp15c_ref_arms = _extract_exp15c_taus(exp15c_full)

    # Load full metadata strictly for total_steps post-hoc accounting & n_tasks_total
    full_df = pd.read_parquet(
        pack_dir / "data" / "trajectory_prefixes.parquet",
        columns=["split", "instance_id", "attempt_id", "target", "reward_null", "total_steps"],
    )
    if "reward_null" in full_df.columns:
        full_df = full_df[~full_df["reward_null"].astype(bool)].reset_index(drop=True)
    steps_map = dict(zip(full_df["attempt_id"].astype(str).tolist(), full_df["total_steps"].astype(float).tolist()))
    n_tasks_total_by_split = {
        sp: int(full_df.loc[full_df["split"].astype(str) == sp, "instance_id"].astype(str).nunique())
        for sp in SPLITS
    }

    # Load prefix metadata tables
    prefix_frames: dict[tuple[int, str], pd.DataFrame] = {}
    for t in PREFIX_TS:
        dfp = pd.read_parquet(
            pack_dir / "data" / f"trajectory_prefix_t{t}.parquet",
            columns=["split", "instance_id", "attempt_id", "target", "reward_null", "prefix_len", "total_steps"],
        )
        for sp in SPLITS:
            sub = dfp[dfp["split"].astype(str) == sp]
            if "reward_null" in sub.columns:
                sub = sub[~sub["reward_null"].astype(bool)]
            sub = sub.reset_index(drop=True)
            prefix_frames[(t, sp)] = sub

    # Step 1: Pre-flight SHA256, row alignment, and pooled AUROC parity check
    parity_checks: dict[str, Any] = {}
    max_abs_diff = 0.0
    cells: dict[str, Any] = {}
    pruning_cells: dict[str, Any] = {}
    global_abort_cells: dict[str, Any] = {}

    for budget in BUDGETS:
        for t in PREFIX_TS:
            for sp in SPLITS:
                key = f"{budget}_t{t}_{sp}"
                npz_path = paired_dir / f"{key}.npz"
                if not npz_path.is_file():
                    raise FileNotFoundError(f"Missing prediction file: {npz_path}")

                expected_sha = manifest[f"outputs/paired_recovery_v3/{key}.npz"]
                actual_sha = sha256_file(npz_path)
                if actual_sha != expected_sha:
                    raise RuntimeError(f"SHA256 mismatch for {key}.npz: {actual_sha} != {expected_sha}")

                sub = prefix_frames[(t, sp)]
                with np.load(npz_path, allow_pickle=False) as arrays:
                    npz_keys = sorted(arrays.files)
                    tasks = arrays["tasks"].astype(str)
                    y = arrays["y"].astype(np.int64)
                    raw = arrays["raw"].astype(np.float64)
                    hyb = arrays["hybrid"].astype(np.float64)

                # Strict alignment verification
                meta_tasks = sub["instance_id"].astype(str).to_numpy()
                meta_y = sub["target"].to_numpy(dtype=np.int64)
                meta_pl = sub["prefix_len"].to_numpy(dtype=np.int64)
                meta_ts = sub["total_steps"].to_numpy(dtype=np.float64)
                meta_ts_full = np.array([steps_map[a] for a in sub["attempt_id"].astype(str)], dtype=np.float64)

                if not np.array_equal(tasks, meta_tasks):
                    raise AssertionError(f"instance_id alignment mismatch in {key}")
                if not np.array_equal(y, meta_y):
                    raise AssertionError(f"target alignment mismatch in {key}")
                if not np.all(meta_pl == t):
                    raise AssertionError(f"prefix_len != {t} found in {key}")
                if not np.all(meta_ts >= float(t)):
                    raise AssertionError(f"total_steps < {t} found in {key}")
                if not np.array_equal(meta_ts, meta_ts_full):
                    raise AssertionError(f"total_steps mismatch vs full parquet in {key}")
                if hyb.shape != (len(SEEDS), len(y)):
                    raise AssertionError(f"Unexpected hybrid shape {hyb.shape} in {key}")
                if not (np.isfinite(raw).all() and np.isfinite(hyb).all()):
                    raise AssertionError(f"Non-finite score in {key}")

                # Pooled AUROC parity vs results/replay/paired.json
                ref = paired_ref["cells"][key]
                raw_auc = roc_auc_tie_safe(y, raw)
                hyb_aucs = [roc_auc_tie_safe(y, hyb[s]) for s in range(len(SEEDS))]
                assert raw_auc is not None and all(h is not None for h in hyb_aucs)
                r_diff = abs(raw_auc - float(ref["raw"]))
                h_diffs = [abs(float(h) - float(r)) for h, r in zip(hyb_aucs, ref["hybrid"])]
                cell_max_diff = max(r_diff, max(h_diffs))
                max_abs_diff = max(max_abs_diff, cell_max_diff)
                if cell_max_diff > PARITY_TOL:
                    raise AssertionError(f"Parity diff {cell_max_diff} > {PARITY_TOL} in {key}")

                parity_checks[key] = {
                    "sha256_verified": True,
                    "npz_keys": npz_keys,
                    "n_rows": int(len(y)),
                    "raw_auroc_recomputed": float(raw_auc),
                    "raw_auroc_paired_json": float(ref["raw"]),
                    "hybrid_auroc_recomputed": [float(h) for h in hyb_aucs],
                    "hybrid_auroc_paired_json": [float(r) for r in ref["hybrid"]],
                    "max_abs_diff": float(cell_max_diff),
                }

                # Step 2: Strict active both-label within-task evaluation
                filtered = filter_active_rows(
                    tasks, y, meta_pl, meta_ts, t_horizon=t,
                    scores_map={"raw": raw, "hybrid": hyb},
                )
                t_act = filtered["tasks_active"]
                y_act = filtered["y_active"]
                ts_act = filtered["total_steps_active"]
                rem_act = filtered["rem_steps_active"]
                raw_act = filtered["scores_active"]["raw"]
                hyb_act = filtered["scores_active"]["hybrid"]
                ks = (1, 2, 4, 8) if sp.startswith("harbor_") else (1, 2, 4)

                cells[key] = evaluate_within_task_cell(
                    t_act, y_act, rem_act, raw_act, hyb_act,
                    n_tasks_total=n_tasks_total_by_split[sp],
                    ks=ks, n_boot=n_boot, boot_seed=boot_seed, seeds=SEEDS,
                )

                # Step 3.1: Per-task multi-attempt pruning (Best-of-N context)
                pruning_cells[key] = evaluate_per_task_pruning(
                    t_act, y_act, ts_act, t, raw_act, hyb_act,
                    ks=ks, recall_targets=RECALL_TARGETS,
                    n_boot=n_boot, boot_seed=boot_seed, seeds=SEEDS,
                )

                # Step 3.2: Global single-trajectory early-abort (frozen nebius_val taus)
                tau_key = f"{budget}_t{t}"
                if tau_key in val_taus:
                    global_abort_cells[key] = evaluate_global_early_abort_with_frozen_tau(
                        t_act, y_act, ts_act, t, raw_act, hyb_act,
                        raw_taus=val_taus[tau_key]["raw"],
                        hyb_taus_per_seed=val_taus[tau_key]["hybrid_per_seed"],
                        recall_targets=RECALL_TARGETS,
                        n_boot=n_boot, boot_seed=boot_seed, seeds=SEEDS,
                    )
                else:
                    global_abort_cells[key] = {
                        "status": "val_thresholds_unavailable_in_v3_exp15c",
                        "note": "exp15c evaluated 100pct and 10pct budgets only; no nebius_val predictions were saved for 25pct.",
                    }

    # Step 4: Routing verdict
    routing = compute_routing_verdict(cells, pruning_cells, global_abort_cells)

    report: dict[str, Any] = {
        "artifact": "exp16a_within_task_results.json",
        "experiment": "Exp16-A-Within-Task-Audit",
        "execution": {
            "cpu_only": True,
            "zero_training": True,
            "seeds": SEEDS,
            "n_boot": int(n_boot),
            "boot_seed": int(boot_seed),
            "horizons": list(PREFIX_TS),
            "budgets": list(BUDGETS),
            "splits": list(SPLITS),
            "recall_targets_pct": [int(round(r * 100)) for r in RECALL_TARGETS],
        },
        "preflight_audit": {
            "n_prediction_files_verified": len(parity_checks),
            "all_sha256_verified": True,
            "all_alignment_verified": True,
            "split_manifest_audit": split_manifest_audit,
            "max_abs_parity_diff_vs_paired_json": float(max_abs_diff),
            "parity_tolerance": PARITY_TOL,
            "available_models_in_saved_npz": ["raw_qwen", "hybrid_jepa"],
            "missing_models_in_saved_npz": [
                "frozen_jepa_probe",
                "untrained_gru",
                "arm4_matched_capacity_supervised",
            ],
            "paired_json_bootstrap_audit": {
                "source_script": "experiments/08_exp15_neural_world_model/paired_probe.py",
                "resampling_unit": "task_clustered (instance_id)",
                "paired_across_arms_and_seeds": True,
                "metric_bootstrapped": "pooled_auroc_delta (mean of 3 within-seed Hybrid - Raw)",
                "n_boot": int(paired_ref["n_boot"]),
                "rng_seed": int(paired_ref["rng_seed"]),
                "arm4_matched_capacity_supervised_present": False,
                "arm4_note": (
                    "Not present in saved v3.0.0 predictions or exp15_step2b logs. "
                    "exp15_step2b's 'arm4_random_gru_plus_num' is an untrained random GRU control. "
                    "Flagged as missing for Exp C0."
                ),
            },
            "nebius_val_saved_predictions_present": False,
            "global_abort_threshold_source": {
                "file": "outputs/early_abort/exp15_step2c_early_abort_results.json (external Drive, SHA256 verified)",
                "sha256": exp15c_sha,
                "calibration_split": "nebius_val",
                "quantiles": list(ABORT_QS),
                "cross_split_tau_identity_verified": True,
                "budgets_available": ["10pct", "100pct"],
                "budgets_unavailable": ["25pct"],
            },
            "cells": parity_checks,
        },
        "within_task_results": cells,
        "early_abort_per_task_pruning": pruning_cells,
        "early_abort_global_val_calibrated": global_abort_cells,
        "exp15c_reference_other_arms": exp15c_ref_arms,
        "routing_verdict": routing["routing_verdict"],
        "routing_details": routing,
    }
    _write_json_atomic(out_json, report)
    return report


def _fmt(v: float | None, digits: int = 4) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def _fmt_signed(v: float | None, digits: int = 4) -> str:
    return "n/a" if v is None else f"{v:+.{digits}f}"


def _fmt_ci(ci: list[float | None], digits: int = 4) -> str:
    if ci[0] is None or ci[1] is None:
        return "[n/a, n/a]"
    return f"[{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]"


def print_scoreboards(report: dict[str, Any]) -> None:
    pf = report["preflight_audit"]
    ba = pf["paired_json_bootstrap_audit"]
    print("\n=== STEP 1: PRE-FLIGHT & paired.json BOOTSTRAP AUDIT ===")
    print(f"Files verified: {pf['n_prediction_files_verified']}/27 | SHA256 OK: {pf['all_sha256_verified']} | Max parity diff: {pf['max_abs_parity_diff_vs_paired_json']:.3e}")
    print(f"paired.json resampling: {ba['resampling_unit']} | B={ba['n_boot']} | seed={ba['rng_seed']} | metric={ba['metric_bootstrapped']}")
    print(f"Available models in .npz: {pf['available_models_in_saved_npz']}")
    print(f"Missing models in .npz:   {pf['missing_models_in_saved_npz']}")
    print(f"Matched-capacity Arm 4 present: {ba['arm4_matched_capacity_supervised_present']} (flagged for Exp C0)")

    for sp in ("nebius_test", "harbor_test_4b", "harbor_test_9b"):
        label = "PRIMARY" if sp == "nebius_test" else "EXPLORATORY"
        print(f"\n=== {label} SPLIT: {sp} — WITHIN-TASK AUROC & DECOMPOSITION ===")
        print(f"{'cell':10s} {'tasks(b/a/t)':14s} {'rows(b/a)':12s} {'pool_d':8s} {'bet_d':8s} {'cen_d':8s} {'surv%':7s} {'rho_R/H':13s} {'wt_R':6s} {'wt_H':6s} {'wt_d [95% CI]':26s} {'seeds(42/123/2026)':26s}")
        for budget in ("100pct", "25pct", "10pct"):
            for t in PREFIX_TS:
                key = f"{budget}_t{t}_{sp}"
                c = report["within_task_results"][key]
                dn = c["denominators"]
                da = c["decomposition_all_active"]
                wm = c["within_task_auroc_macro"]
                surv = da["delta_survival_ratio_centered_over_pooled"]
                surv_s = "n/a" if surv is None else f"{100.0 * surv:5.1f}%"
                sp_r = _fmt(da["between_task_spearman_rho"]["raw_qwen"], 3)
                sp_h = _fmt(da["between_task_spearman_rho"]["hybrid_jepa_mean"], 3)
                seeds_s = "/".join(_fmt_signed(v, 4) for v in wm["delta_per_seed"])
                print(
                    f"{budget+'_t'+str(t):10s} "
                    f"{dn['n_tasks_both_label']:3d}/{dn['n_tasks_active']:4d}/{dn['n_tasks_total']:4d} "
                    f"{dn['n_both_label_rows']:5d}/{dn['n_active_rows']:5d} "
                    f"{_fmt_signed(da['pooled_auroc']['delta_mean'], 4):8s} "
                    f"{_fmt_signed(da['between_task_prior_pooled_auroc']['delta_mean'], 4):8s} "
                    f"{_fmt_signed(da['centered_within_task_pooled_auroc']['delta_mean'], 4):8s} "
                    f"{surv_s:7s} "
                    f"{sp_r}/{sp_h:6s} "
                    f"{_fmt(wm['raw_qwen'], 4):6s} "
                    f"{_fmt(wm['hybrid_jepa_mean'], 4):6s} "
                    f"{_fmt_signed(wm['delta_mean'], 4)} {_fmt_ci(wm['delta_mean_ci95'], 4):18s} "
                    f"{seeds_s}"
                )

        print(f"\n--- {sp}: CONCORDANCE & TOP-K (BOTH-LABEL PRIMARY) ---")
        print(f"{'cell':10s} {'mic_R':6s} {'mic_H':6s} {'mic_d [95% CI]':25s} {'P@1(U/R/H)':18s} {'P@2(U/R/H)':18s} {'P@4(U/R/H)':18s}" + (f" {'P@8(U/R/H)':18s}" if sp.startswith("harbor_") else ""))
        for budget in ("100pct", "25pct", "10pct"):
            for t in PREFIX_TS:
                key = f"{budget}_t{t}_{sp}"
                c = report["within_task_results"][key]
                cm = c["pairwise_concordance_micro"]
                tk = c["topk_both_label"]["by_k"]
                def _p(kv: str) -> str:
                    pk = tk[kv]["pass_at_k"]
                    return f"{pk['uniform_random']:.2f}/{pk['raw_qwen']:.2f}/{pk['hybrid_jepa_mean']:.2f}"
                row = (
                    f"{budget+'_t'+str(t):10s} "
                    f"{_fmt(cm['raw_qwen'], 4):6s} {_fmt(cm['hybrid_jepa_mean'], 4):6s} "
                    f"{_fmt_signed(cm['delta_mean'], 4)} {_fmt_ci(cm['delta_mean_ci95'], 4):18s} "
                    f"{_p('k1'):18s} {_p('k2'):18s} {_p('k4'):18s}"
                )
                if sp.startswith("harbor_"):
                    row += f" {_p('k8'):18s}"
                print(row)

        print(f"\n--- {sp}: EARLY-ABORT REMAINING-STEPS SAVED @ 90% RECALL (80%/95% in JSON) ---")
        print(f"{'cell':10s} {'prune_R':8s} {'prune_H':8s} {'prune_d [95% CI]':24s} {'glob_R':8s} {'glob_H':8s} {'glob_d [95% CI]':24s}")
        for budget in ("100pct", "25pct", "10pct"):
            for t in PREFIX_TS:
                key = f"{budget}_t{t}_{sp}"
                pr = report["early_abort_per_task_pruning"][key]["at_recall"]["recall_90pct"]
                gl_node = report["early_abort_global_val_calibrated"][key]
                if "at_recall_interpolated" in gl_node:
                    gl = gl_node["at_recall_interpolated"]["recall_90pct"]
                    gl_s = (
                        f"{_fmt(gl['raw_qwen_remaining_steps_saved_pct'], 2):7s}% "
                        f"{_fmt(gl['hybrid_jepa_mean_remaining_steps_saved_pct'], 2):7s}% "
                        f"{_fmt_signed(gl['delta_mean_pp'], 2)} {_fmt_ci(gl['delta_mean_ci95'], 2)}"
                    )
                else:
                    gl_s = "unavailable (25pct not in exp15c)"
                print(
                    f"{budget+'_t'+str(t):10s} "
                    f"{_fmt(pr['raw_qwen_remaining_steps_saved_pct'], 2):7s}% "
                    f"{_fmt(pr['hybrid_jepa_mean_remaining_steps_saved_pct'], 2):7s}% "
                    f"{_fmt_signed(pr['delta_mean_pp'], 2)} {_fmt_ci(pr['delta_mean_ci95'], 2):17s} "
                    f"{gl_s}"
                )

    rd = report["routing_details"]
    print("\n=== STEP 4: AUTOMATED PRE-REGISTERED ROUTING VERDICT ===")
    print(f"ROUTING VERDICT: {rd['routing_verdict']}")
    for tk, info in rd["verdict_by_horizon"].items():
        print(
            f"  {tk}: delta={_fmt_signed(info['within_task_auroc_macro_delta'], 4)} "
            f"CI={_fmt_ci(info['within_task_auroc_macro_delta_ci95'], 4)} | "
            f"A={info['target_a_delta_ge_0.03']} B={info['target_b_ci_lo_gt_0']} "
            f"C_prune={info['target_c_pruning_90pct']['passed']} "
            f"C_global={info['target_c_global_90pct']['passed']} -> {info['horizon_verdict']}"
        )
    print(f"Recommendation: {rd['next_action_recommendation']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    parser.add_argument("--paired-dir", type=Path, default=DEFAULT_PAIRED_DIR)
    parser.add_argument("--exp15c-full-json", type=Path, default=DEFAULT_EXP15C_FULL_JSON)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--n-boot", type=int, default=BOOT_DRAWS)
    parser.add_argument("--boot-seed", type=int, default=BOOT_SEED)
    args = parser.parse_args()

    report = run_audit(
        pack_dir=args.pack_dir,
        paired_dir=args.paired_dir,
        exp15c_full_json=args.exp15c_full_json,
        out_json=args.out_json,
        n_boot=args.n_boot,
        boot_seed=args.boot_seed,
    )
    print_scoreboards(report)
    print(f"\nWrote {args.out_json} ({args.out_json.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
