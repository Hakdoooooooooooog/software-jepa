#!/usr/bin/env python3
"""exp15-Neural Step 2B: Arms 3/4/5 on frozen LLM features.

Single-file runnable. Trains 3 seeds x 10/25/100% instance-grouped label budgets
and writes Pass/Fail falsification verdicts against Step 2A floors.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

_STEP2B_DIR = str(Path(__file__).resolve().parent)
if _STEP2B_DIR not in sys.path:
    sys.path.insert(0, _STEP2B_DIR)
from extract_frozen_llm_features import select_dry_run_slice  # noqa: E402

LATENT_DIM = 128
HIDDEN_DIM = 192
ACTION_DIM = 64
MAX_STEPS = 16
K_MAX_TESTS = 16
PARAM_BUDGET = 2_000_000
SEEDS_DEFAULT = (42, 123, 2026)
BUDGETS = (("10pct", "label_mask_10pct", 0.10), ("25pct", "label_mask_25pct", 0.25), ("100pct", "label_mask_100pct", 1.00))
EVAL_SPLITS = ("nebius_test", "harbor_test_4b", "harbor_test_9b")
TASK_A_PRIMARY_SPLITS = ("nebius_test_qualifying", "harbor_test_4b", "harbor_test_9b")
TASK_A_ALL_SPLITS = ("nebius_test", "nebius_test_qualifying", "harbor_test_4b", "harbor_test_9b")
PREFIX_TS = (8, 12, 16)
FORBIDDEN_COLS = ("total_steps", "n_stored_steps")
MARGIN_DEFAULT = 0.05

# User-specified Step 2A floors (rounded) plus JSON-backed exact values loaded at runtime.
USER_FLOORS = {
    "task_b": {
        8: {"nebius_test": 0.675, "harbor_test_4b": 0.595, "harbor_test_9b": 0.546},
        12: {"nebius_test": 0.666, "harbor_test_4b": 0.574, "harbor_test_9b": 0.563},
        16: {"nebius_test": 0.675, "harbor_test_4b": 0.611, "harbor_test_9b": 0.603},
    },
    "task_a_resolve": {
        "nebius_test_qualifying": {"global": 0.691, "within_task": 0.683},
        "harbor_test_4b": {"global": 0.747, "within_task": 0.572},
        "harbor_test_9b": {"global": 0.672, "within_task": 0.595},
    },
    "best_of_k": {
        "nebius_test_qualifying": {1: 0.429, 2: 0.548, 4: 0.683},
        "harbor_test_4b": {1: 0.420, 2: 0.480, 4: 0.560},
        "harbor_test_9b": {1: 0.600, 2: 0.620, 4: 0.660},
    },
}

USER_STEP_REF_FLOORS = {
    "nebius_test_qualifying": {1: 0.361, 2: 0.496, 4: 0.647},
    "harbor_test_4b": {1: 0.440, 2: 0.500, 4: 0.580},
    "harbor_test_9b": {1: 0.520, 2: 0.600, 4: 0.660},
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_of(force_cpu: bool) -> torch.device:
    if force_cpu or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda")


# ---------------------------------------------------------------------------
# Exact math primitives (exp11a_final.py + TC-SIGReg / SADL / LeVJEPA / IQL)
# ---------------------------------------------------------------------------

def exact_epps_pulley_sigreg(
    z: torch.Tensor, num_slices: int = 64, n_knots: int = 17, t_max: float = 3.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 17-knot Epps-Pulley SIGReg with true D(0) on [0, 3], 64 slices."""
    z_f = z.float()
    n, d = z_f.shape
    t = torch.linspace(0.0, t_max, n_knots, device=z_f.device, dtype=torch.float32)
    dt = t_max / (n_knots - 1)
    w_trap = torch.full((n_knots,), 2.0 * dt, device=z_f.device, dtype=torch.float32)
    w_trap[0] = dt
    w_trap[-1] = dt
    phi0 = torch.exp(-0.5 * (t ** 2))
    w_eff = w_trap * phi0
    d0 = float(n) * torch.sum(w_eff * ((1.0 - phi0) ** 2))
    if n < 4:
        return torch.tensor(0.0, device=z_f.device), d0
    dirs = F.normalize(torch.randn(d, num_slices, device=z_f.device, dtype=torch.float32), dim=0)
    proj = z_f @ dirs
    angles = proj.unsqueeze(-1) * t.view(1, 1, -1)
    emp_re = torch.cos(angles).mean(dim=0)
    emp_im = torch.sin(angles).mean(dim=0)
    err_sq = (emp_re - phi0.view(1, -1)) ** 2 + (emp_im ** 2)
    stat = float(n) * (err_sq * w_eff.view(1, -1)).sum(dim=-1).mean()
    return stat, d0


def analytic_d0(n: int, n_knots: int = 17, t_max: float = 3.0) -> float:
    t = torch.linspace(0.0, t_max, n_knots, dtype=torch.float32)
    dt = t_max / (n_knots - 1)
    w_trap = torch.full((n_knots,), 2.0 * dt, dtype=torch.float32)
    w_trap[0] = dt
    w_trap[-1] = dt
    phi0 = torch.exp(-0.5 * (t ** 2))
    w_eff = w_trap * phi0
    return float((float(n) * torch.sum(w_eff * ((1.0 - phi0) ** 2))).item())


def sadl_excitation(U: torch.Tensor, gamma: float = 9.0, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    Uf = U.float()
    n, d = Uf.shape
    e_u = (Uf ** 2).mean().clamp(min=eps)
    Uc = Uf - Uf.mean(dim=0, keepdim=True)
    sigma = (Uc.T @ Uc) / float(n)
    f_u = (torch.trace(sigma) / (float(d) * e_u)).clamp(0.0, 1.0)
    m_u = min(d, n - 1)
    if m_u < 1:
        return torch.tensor(0.0, device=Uf.device), f_u
    eye = torch.eye(d, device=Uf.device, dtype=torch.float32)
    mat = eye + (gamma / e_u) * sigma + 1e-6 * eye
    L = torch.linalg.cholesky(mat)
    logdet = 2.0 * torch.log(torch.diagonal(L)).sum()
    denom = float(m_u) * math.log(1.0 + gamma * float(d) / float(m_u))
    return (logdet / denom).clamp(0.0, 1.0), f_u


def sadl_transmission(
    H: torch.Tensor, Z_sg: torch.Tensor, gamma: float = 9.0, rho: float = 1e-3, eps: float = 1e-6
) -> torch.Tensor:
    Hf = H.float()
    Zf = Z_sg.detach().float()
    n, d_h = Hf.shape
    d_z = Zf.shape[1]
    m = min(d_h, d_z, n - 1)
    if m < 1:
        return torch.tensor(0.0, device=Hf.device)
    Hc = Hf - Hf.mean(dim=0, keepdim=True)
    Zc = Zf - Zf.mean(dim=0, keepdim=True)
    sig_h = (Hc.T @ Hc) / float(n)
    sig_z = (Zc.T @ Zc) / float(n)
    sig_hz = (Hc.T @ Zc) / float(n)
    tau_h = (torch.trace(sig_h) / float(d_h)).clamp(min=eps)
    tau_z = (torch.trace(sig_z) / float(d_z)).clamp(min=eps)
    eye_h = torch.eye(d_h, device=Hf.device, dtype=torch.float32)
    eye_z = torch.eye(d_z, device=Hf.device, dtype=torch.float32)
    A_h = sig_h + (rho * tau_h + eps) * eye_h
    A_z = sig_z + (rho * tau_z + eps) * eye_z
    L_h = torch.linalg.cholesky(A_h)
    L_z = torch.linalg.cholesky(A_z)
    X = torch.linalg.solve_triangular(L_h, sig_hz, upper=False)
    W = torch.linalg.solve_triangular(L_z, X.T, upper=False).T
    G = (W.T @ W) if d_z <= d_h else (W @ W.T)
    eye_g = torch.eye(G.shape[0], device=Hf.device, dtype=torch.float32)
    L_g = torch.linalg.cholesky(eye_g + gamma * G + 1e-6 * eye_g)
    logdet = 2.0 * torch.log(torch.diagonal(L_g)).sum()
    return (logdet / (float(m) * math.log(1.0 + gamma))).clamp(0.0, 1.0)


def exact_sadl_loss(
    H: torch.Tensor,
    Z: torch.Tensor,
    d_val: torch.Tensor,
    d0_val: torch.Tensor,
    gamma: float = 9.0,
    rho: float = 1e-3,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, float]]:
    with torch.no_grad():
        q_reg = torch.clamp(1.0 - (d_val.detach() / d0_val.clamp(min=eps)), 0.0, 1.0)
        q_exc, f_z = sadl_excitation(Z.detach(), gamma=gamma, eps=eps)
        q = torch.exp(0.5 * (torch.log(q_reg + eps) + torch.log(q_exc + eps))).detach()
    k_exc, f_h = sadl_excitation(H, gamma=gamma, eps=eps)
    k_tr = sadl_transmission(H, Z.detach(), gamma=gamma, rho=rho, eps=eps)
    k = torch.minimum(k_exc, k_tr)
    S = F.relu(torch.log(q + eps) - torch.log(k + eps)) ** 2
    stats = {
        "q": float(q.item()),
        "k_exc": float(k_exc.item()),
        "k_tr": float(k_tr.item()),
        "f_h": float(f_h.item()),
        "f_z": float(f_z.item()),
    }
    return S, stats


def effective_rank(z: torch.Tensor) -> float:
    with torch.no_grad():
        zf = z.float()
        if zf.ndim != 2 or zf.shape[0] < 2:
            return 0.0
        zc = zf - zf.mean(dim=0, keepdim=True)
        cov = (zc.T @ zc) / max(1, zc.shape[0] - 1)
        eigvals = torch.linalg.eigvalsh(cov).clamp(min=1e-9)
        p = eigvals / eigvals.sum()
        return float(torch.exp(-(p * torch.log(p)).sum()).item())


def expectile_loss(diff: torch.Tensor, tau: float = 0.7) -> torch.Tensor:
    weight = torch.where(diff > 0, tau, 1.0 - tau)
    return (weight * diff.pow(2)).mean()


def projector_has_layernorm(module: nn.Module) -> bool:
    return any(isinstance(m, nn.LayerNorm) for m in module.modules())


def count_trainable(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def assert_feature_matrix_clean(name: str, columns: list[str]) -> None:
    for col in columns:
        if col in FORBIDDEN_COLS:
            raise AssertionError(f"{name} feature matrix contains forbidden column {col}")


# ---------------------------------------------------------------------------
# Models: encoder may use LayerNorm; projector Z MUST NOT
# ---------------------------------------------------------------------------

class UnnormalizedProjector(nn.Module):
    """LeVJEPA projector: linear map to d=128, no LayerNorm, no unit-sphere norm."""

    def __init__(self, in_dim: int, out_dim: int = LATENT_DIM):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc(h)


class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int = HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ActionEncoder(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = ACTION_DIM):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, out_dim), nn.GELU(), nn.Linear(out_dim, out_dim))

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return self.net(a)


class ResidualPredictor(nn.Module):
    def __init__(self, z_dim: int = LATENT_DIM, a_dim: int = ACTION_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim + a_dim, HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(HIDDEN_DIM, z_dim),
        )

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + self.net(torch.cat([z, a], dim=-1))


class InverseDynamics(nn.Module):
    def __init__(self, z_dim: int = LATENT_DIM, a_dim: int = ACTION_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim * 2, HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(HIDDEN_DIM, a_dim),
        )

    def forward(self, z_t: torch.Tensor, z_tp1: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_t, z_tp1], dim=-1))


class TaskAModel(nn.Module):
    def __init__(self, in_dim: int, test_dim: int):
        super().__init__()
        self.encoder = MLPEncoder(in_dim)
        self.projector = UnnormalizedProjector(HIDDEN_DIM, LATENT_DIM)
        self.issue_encoder = MLPEncoder(in_dim)
        self.issue_projector = UnnormalizedProjector(HIDDEN_DIM, LATENT_DIM)
        self.action_encoder = ActionEncoder(in_dim, ACTION_DIM)
        self.predictor = ResidualPredictor()
        self.idm = InverseDynamics()
        self.resolve_head = nn.Linear(LATENT_DIM, 1)
        self.test_head = nn.Sequential(
            nn.Linear(LATENT_DIM + test_dim, HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(HIDDEN_DIM, 1),
        )

    def encode_patch(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        z = self.projector(h)
        return h, z

    def encode_issue(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.issue_encoder(x)
        z = self.issue_projector(h)
        return h, z


class TaskBModel(nn.Module):
    def __init__(self, step_in_dim: int):
        super().__init__()
        self.step_proj = nn.Linear(step_in_dim, HIDDEN_DIM)
        self.gru = nn.GRU(HIDDEN_DIM, HIDDEN_DIM, batch_first=True)
        self.encoder_ln = nn.LayerNorm(HIDDEN_DIM)
        self.projector = UnnormalizedProjector(HIDDEN_DIM, LATENT_DIM)
        self.action_encoder = ActionEncoder(step_in_dim, ACTION_DIM)
        self.predictor = ResidualPredictor()
        self.idm = InverseDynamics()
        self.resolve_head = nn.Linear(LATENT_DIM, 1)
        self.value_head = nn.Sequential(nn.Linear(LATENT_DIM, HIDDEN_DIM), nn.GELU(), nn.Linear(HIDDEN_DIM, 1))

    def encode_prefix(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [B, T, F], mask: [B, T]
        h_in = torch.tanh(self.step_proj(x))
        h_seq, _ = self.gru(h_in)
        h_seq = self.encoder_ln(h_seq)
        z_seq = self.projector(h_seq)
        lengths = mask.sum(dim=1).clamp(min=1).long() - 1
        b = torch.arange(x.size(0), device=x.device)
        h_last = h_seq[b, lengths]
        z_last = z_seq[b, lengths]
        return h_seq, z_seq, z_last


def assert_param_budget(model: nn.Module, name: str) -> int:
    n = count_trainable(model)
    if n > PARAM_BUDGET:
        raise AssertionError(f"{name} trainable params {n} exceed {PARAM_BUDGET}")
    return n


def assert_projector_unnormalized(model: nn.Module) -> None:
    for name, module in model.named_modules():
        if isinstance(module, UnnormalizedProjector):
            if projector_has_layernorm(module):
                raise AssertionError(f"projector {name} contains LayerNorm")
            # Output must not be L2-normalized inside forward; checked by module type.


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def auroc_safe(y, scores) -> float | None:
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return None
    if np.allclose(scores, scores[0]):
        return 0.5
    try:
        return float(roc_auc_score(y, scores))
    except Exception:
        return None


def _weighted_auroc_sorted(
    y_sorted: np.ndarray,
    w: np.ndarray,
    has_ties: bool,
    grp_starts: np.ndarray | None,
) -> float | None:
    pos_w = np.where(y_sorted == 1, w, 0.0)
    neg_w = w - pos_w
    p_tot = float(pos_w.sum())
    q_tot = float(neg_w.sum())
    if p_tot <= 0.0 or q_tot <= 0.0:
        return None
    if has_ties and grp_starts is not None:
        pg = np.add.reduceat(pos_w, grp_starts)
        qg = np.add.reduceat(neg_w, grp_starts)
        cum_q = np.cumsum(qg)
        cum_q_before = cum_q - qg
        u = float(np.dot(pg, cum_q_before + 0.5 * qg))
    else:
        cum_neg_before = np.cumsum(neg_w) - neg_w
        u = float(np.dot(pos_w, cum_neg_before))
    return u / (p_tot * q_tot)


def bootstrap_task_auroc(task_ids, y, scores, n_boot: int, rng: np.random.Generator) -> dict:
    task_ids = np.asarray(task_ids)
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    tasks, t_inv = np.unique(task_ids, return_inverse=True)
    n_tasks = int(len(tasks))
    point = auroc_safe(y, scores)
    if point is None or n_tasks == 0:
        return {"auroc": point, "ci95": [None, None], "n_tasks": n_tasks, "n": int(len(y)), "n_boot": n_boot}
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = y[order]
    t_sorted = t_inv[order]
    diffs = np.diff(s_sorted)
    has_ties = bool(np.any(diffs == 0.0))
    grp_starts = np.concatenate(([0], np.flatnonzero(diffs != 0.0) + 1)) if has_ties else None
    counts = rng.multinomial(n_tasks, np.full(n_tasks, 1.0 / n_tasks), size=n_boot)
    vals = []
    for b_i in range(n_boot):
        w = counts[b_i][t_sorted].astype(np.float64, copy=False)
        v = _weighted_auroc_sorted(y_sorted, w, has_ties, grp_starts)
        if v is not None:
            vals.append(v)
    if not vals:
        return {"auroc": point, "ci95": [None, None], "n_tasks": n_tasks, "n": int(len(y)), "n_boot": n_boot}
    arr = np.asarray(vals, dtype=float)
    return {
        "auroc": point,
        "bootstrap_mean": float(arr.mean()),
        "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        "n_tasks": n_tasks,
        "n": int(len(y)),
        "positive_rate": float(y.mean()) if len(y) else None,
        "n_boot": n_boot,
    }


def _vectorized_boot_means(arr: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    n = len(arr)
    if n_boot <= 0 or n == 0:
        return np.asarray([], dtype=np.float64)
    chunk = max(1, 5_000_000 // max(n, 1))
    parts = []
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        parts.append(rng.choice(arr, size=(m, n), replace=True).mean(axis=1))
    return np.concatenate(parts, axis=0)


def _group_aurocs_sorted(group_ids, y, scores) -> list[float]:
    g = np.asarray(group_ids)
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if len(g) == 0:
        return []
    order = np.argsort(g, kind="mergesort")
    g_s = g[order]
    y_s = y[order]
    s_s = scores[order]
    bounds = np.flatnonzero(g_s[1:] != g_s[:-1]) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [len(g_s)]))
    vals = []
    for st, en in zip(starts, ends):
        v = auroc_safe(y_s[st:en], s_s[st:en])
        if v is not None:
            vals.append(v)
    return vals


def mean_within_task_auroc(task_ids, y, scores, n_boot: int, rng: np.random.Generator) -> dict:
    vals = _group_aurocs_sorted(task_ids, y, scores)
    if not vals:
        return {"mean_within_task_auroc": None, "n_tasks_scored": 0, "ci95": [None, None]}
    arr = np.asarray(vals, dtype=float)
    b = _vectorized_boot_means(arr, n_boot, rng)
    return {
        "mean_within_task_auroc": float(arr.mean()),
        "n_tasks_scored": int(len(arr)),
        "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
    }


def best_of_k_from_scores(instance_ids, y, scores, k: int, n_boot: int, rng: np.random.Generator) -> dict:
    df = pd.DataFrame({"instance_id": np.asarray(instance_ids, dtype=str), "target": np.asarray(y, dtype=np.int64), "score": np.asarray(scores, dtype=np.float64)})
    if len(df) == 0:
        return {"mean": None, "ci95": [None, None], "n_tasks": 0}
    top = df.sort_values(["instance_id", "score"], ascending=[True, False], kind="mergesort").groupby("instance_id", sort=False).head(k)
    vals = (top.groupby("instance_id", sort=False)["target"].max() == 1).to_numpy(dtype=np.float64)
    if len(vals) == 0:
        return {"mean": None, "ci95": [None, None], "n_tasks": 0}
    b = _vectorized_boot_means(vals, n_boot, rng)
    return {
        "mean": float(vals.mean()),
        "bootstrap_mean": float(b.mean()),
        "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
        "n_tasks": int(len(vals)),
        "n_boot": n_boot,
    }


def macro_per_instance_auroc(instance_ids, y, scores) -> dict:
    vals = _group_aurocs_sorted(instance_ids, y, scores)
    return {
        "macro_per_instance_auroc": None if not vals else float(np.mean(vals)),
        "n_instances_scored": int(len(vals)),
    }


def seed_mean_ci(values: list[float | None]) -> dict:
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if len(arr) == 0:
        return {"mean": None, "ci95": [None, None], "n_seeds": 0}
    if len(arr) == 1:
        return {"mean": float(arr[0]), "ci95": [float(arr[0]), float(arr[0])], "n_seeds": 1, "values": arr.tolist()}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)),
        "ci95": [float(arr.min()), float(arr.max())],
        "n_seeds": int(len(arr)),
        "values": arr.tolist(),
    }


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _as_list(value) -> list:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def stratified_head(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Take a tiny slice that covers every split and both resolve labels when present."""
    if len(df) <= n:
        return df.copy()
    splits = [s for s in ("nebius_train", "nebius_val", "nebius_test", "harbor_test_4b", "harbor_test_9b") if (df["split"].astype(str) == s).any()]
    per = max(2, n // max(len(splits), 1))
    parts = []
    for s in splits:
        g = df[df["split"].astype(str) == s]
        if "target" in g.columns and g["target"].nunique() > 1:
            pos = g[g["target"] == 1].head(max(1, per // 2))
            neg = g[g["target"] == 0].head(max(1, per - len(pos)))
            parts.append(pd.concat([pos, neg], axis=0))
        else:
            parts.append(g.head(per))
    out = pd.concat(parts, axis=0)
    if len(out) < n:
        remain = df.drop(index=out.index)
        if "target" in remain.columns and remain["target"].nunique() > 1:
            need = n - len(out)
            extra = pd.concat(
                [remain[remain["target"] == 1].head(max(1, need // 2)), remain[remain["target"] == 0].head(need)],
                axis=0,
            ).head(need)
            out = pd.concat([out, extra], axis=0)
        else:
            out = pd.concat([out, remain.head(n - len(out))], axis=0)
    return out.head(n).copy()


def qualifying_ids(df: pd.DataFrame) -> set[str]:
    out = set()
    for iid, g in df.groupby("instance_id"):
        n = len(g)
        n_res = int(g["target"].sum())
        if n >= 4 and n_res >= 1 and (n - n_res) >= 1:
            out.add(str(iid))
    return out


def numeric_task_a(df: pd.DataFrame) -> np.ndarray:
    ast = np.vstack([np.asarray(x, dtype=np.float32) if x is not None else np.zeros(13, np.float32) for x in df["ast_cfg_13d"]])
    cols = np.column_stack(
        [
            np.log(df["edited_lines"].to_numpy(dtype=np.float32) + 1.0),
            df["files_touched"].to_numpy(dtype=np.float32),
            df["plus_lines"].to_numpy(dtype=np.float32),
            df["minus_lines"].to_numpy(dtype=np.float32),
            np.log(df["patch_chars"].to_numpy(dtype=np.float32) + 1.0),
        ]
    )
    feat_names = ["log_edited", "files_touched", "plus_lines", "minus_lines", "log_patch_chars"] + [f"ast{i}" for i in range(13)]
    assert_feature_matrix_clean("task_a_numeric", feat_names)
    return np.hstack([cols, ast]).astype(np.float32)


def align_cache(df: pd.DataFrame, cache_ids: np.ndarray, emb: np.ndarray) -> np.ndarray:
    index = {str(k): i for i, k in enumerate(cache_ids)}
    rows = []
    missing = 0
    dim = emb.shape[-1]
    for key in df["attempt_id"].astype(str):
        i = index.get(key)
        if i is None:
            rows.append(np.zeros(dim, dtype=np.float32))
            missing += 1
        else:
            rows.append(emb[i].astype(np.float32))
    if missing:
        print(f"warning: {missing} rows missing from embedding cache", flush=True)
    return np.stack(rows, axis=0)


def issue_lookup(instance_ids: pd.Series, issue_ids: np.ndarray, issue_emb: np.ndarray) -> np.ndarray:
    index = {str(k): i for i, k in enumerate(issue_ids)}
    dim = issue_emb.shape[-1]
    rows = []
    for iid in instance_ids.astype(str):
        i = index.get(iid)
        rows.append(np.zeros(dim, dtype=np.float32) if i is None else issue_emb[i].astype(np.float32))
    return np.stack(rows, axis=0)


def build_per_test_rows(df: pd.DataFrame, patch_emb: np.ndarray, test_index: dict[str, int], test_emb: np.ndarray) -> dict[str, np.ndarray]:
    inst, y, p_emb, q_emb, attempt = [], [], [], [], []
    dim_q = test_emb.shape[-1] if len(test_emb) else 1
    for i, rec in enumerate(df.itertuples(index=False)):
        names = _as_list(rec.test_names)
        passed = _as_list(rec.test_passed)
        f2f = _as_list(rec.test_likely_f2f)
        disc = _as_list(rec.test_discriminative)
        for j, name in enumerate(names):
            if j < len(f2f) and bool(f2f[j]):
                continue
            if j < len(disc) and not bool(disc[j]):
                continue
            inst.append(str(rec.instance_id))
            y.append(int(passed[j]) if j < len(passed) else 0)
            p_emb.append(patch_emb[i])
            qi = test_index.get(str(name))
            q_emb.append(test_emb[qi].astype(np.float32) if qi is not None else np.zeros(dim_q, np.float32))
            attempt.append(str(rec.attempt_id))
    if not inst:
        return {
            "instance_id": np.asarray([], dtype=object),
            "y": np.zeros(0, dtype=np.int64),
            "patch_emb": np.zeros((0, patch_emb.shape[1]), np.float32),
            "test_emb": np.zeros((0, dim_q), np.float32),
            "attempt_id": np.asarray([], dtype=object),
        }
    return {
        "instance_id": np.asarray(inst),
        "y": np.asarray(y, dtype=np.int64),
        "patch_emb": np.stack(p_emb).astype(np.float32),
        "test_emb": np.stack(q_emb).astype(np.float32),
        "attempt_id": np.asarray(attempt),
    }


PATCH_READ_COLS = [
    "split",
    "instance_id",
    "attempt_id",
    "target",
    "reward_null",
    "edited_lines",
    "files_touched",
    "plus_lines",
    "minus_lines",
    "patch_chars",
    "ast_cfg_13d",
    "test_names",
    "test_passed",
    "test_likely_f2f",
    "test_discriminative",
    "n_discriminative_tests",
    "label_mask_10pct",
    "label_mask_25pct",
    "label_mask_100pct",
]
TRAJ_READ_COLS = ["split", "instance_id", "attempt_id", "target", "reward_null"]
PREFIX_READ_COLS = [
    "split",
    "instance_id",
    "attempt_id",
    "target",
    "reward_null",
    "n_error_steps",
    "n_test_steps",
    "diff_churn_at_t",
]


def require_valid_train_mask(mask: np.ndarray, targets: np.ndarray, label: str) -> None:
    n = int(np.asarray(mask, dtype=bool).sum())
    if n < 4:
        raise ValueError(f"{label}: labeled train mask has only {n} rows (need >= 4); silent fallback to 100pct is disabled")
    uniq = np.unique(np.asarray(targets)[np.asarray(mask, dtype=bool)])
    if len(uniq) < 2:
        raise ValueError(f"{label}: labeled train mask has fewer than 2 target classes ({uniq.tolist()}); silent fallback to 100pct is disabled")


class PackData:
    def __init__(self, pack_dir: Path, cache_dir: Path, dry_run: bool, max_rows: int):
        self.pack_dir = pack_dir
        self.cache_dir = cache_dir
        self.dry_run = dry_run
        data = pack_dir / "data"
        self.manifest = load_json(pack_dir / "split_manifest.json")
        self.baselines = load_json(pack_dir / "exp15_step2a_baselines.json")
        patches = pd.read_parquet(data / "patch_test_outcomes.parquet", columns=PATCH_READ_COLS)
        traj = pd.read_parquet(data / "trajectory_prefixes.parquet", columns=TRAJ_READ_COLS)

        # Compute the exact manifest-backed nebius_test qualifying set BEFORE any dry-run slicing.
        full_qual = qualifying_ids(patches[patches["split"].astype(str) == "nebius_test"])
        expected_qual = int(self.manifest["nebius_test"]["qualifying_instances"])
        if len(full_qual) != expected_qual:
            raise AssertionError(
                f"nebius_test qualifying instances mismatch: got {len(full_qual)}, manifest expects {expected_qual}"
            )
        self.nebius_test_qualifying_ids = full_qual
        self.n_nebius_test_qualifying_manifest = expected_qual

        if dry_run:
            cache_a = cache_dir / "task_a_patch_emb.npz"
            cache_b = cache_dir / "task_b_step_emb.npz"
            if cache_a.exists() and cache_b.exists():
                a_ids = set(np.load(cache_a, allow_pickle=True)["attempt_id"].astype(str))
                b_ids = set(np.load(cache_b, allow_pickle=True)["attempt_id"].astype(str))
                patches = patches[patches["attempt_id"].astype(str).isin(a_ids)].copy()
                traj = traj[traj["attempt_id"].astype(str).isin(b_ids)].copy()
            else:
                patches, traj = select_dry_run_slice(pack_dir, patches, traj, max_rows=max_rows)
        self.patches = patches.reset_index(drop=True)
        self.traj = traj.reset_index(drop=True)
        self.traj_attempt_to_row = {
            str(aid): i for i, aid in enumerate(self.traj["attempt_id"].astype(str))
        }
        self.prefixes: dict[int, pd.DataFrame] = {}
        keep_traj = set(self.traj["attempt_id"].astype(str)) if dry_run else None
        for t in PREFIX_TS:
            dfp = pd.read_parquet(data / f"trajectory_prefix_t{t}.parquet", columns=PREFIX_READ_COLS)
            if keep_traj is not None:
                dfp = dfp[dfp["attempt_id"].astype(str).isin(keep_traj)].copy()
            self.prefixes[t] = dfp.reset_index(drop=True)

        meta = load_json(cache_dir / "feature_cache_meta.json")
        self.meta = meta
        a = np.load(cache_dir / "task_a_patch_emb.npz", allow_pickle=True)
        iss = np.load(cache_dir / "task_a_issue_emb.npz", allow_pickle=True)
        tst = np.load(cache_dir / "task_a_test_emb.npz", allow_pickle=True)
        b = np.load(cache_dir / "task_b_step_emb.npz", allow_pickle=True)
        self.patch_emb = align_cache(self.patches, a["attempt_id"], a["emb"])
        self.issue_emb_a = issue_lookup(self.patches["instance_id"], iss["instance_id"], iss["emb"])
        self.test_names = [str(x) for x in tst["test_name"].tolist()]
        self.test_emb = tst["emb"].astype(np.float32)
        self.test_index = {n: i for i, n in enumerate(self.test_names)}
        self.issue_emb_b = issue_lookup(self.traj["instance_id"], iss["instance_id"], iss["emb"])
        self.numeric_a = numeric_task_a(self.patches)
        self.dim = int(self.patch_emb.shape[1])

        # Keep step_emb in float16 to avoid doubling peak RAM (~16 GB) on the full Colab pack.
        b_emb = b["emb"]
        b_mask = b["mask"]
        b_index = {str(x): i for i, x in enumerate(b["attempt_id"].tolist())}
        aligned_emb = np.zeros((len(self.traj), MAX_STEPS, self.dim), dtype=np.float16)
        aligned_mask = np.zeros((len(self.traj), MAX_STEPS), dtype=np.uint8)
        for row_i, attempt in enumerate(self.traj["attempt_id"].astype(str)):
            src_i = b_index.get(attempt)
            if src_i is not None:
                aligned_emb[row_i] = b_emb[src_i].astype(np.float16, copy=False)
                aligned_mask[row_i] = b_mask[src_i].astype(np.uint8, copy=False)
        self.step_emb = aligned_emb
        self.step_mask = aligned_mask

        self._mask_sets_b = {
            "label_mask_10pct": set(self.manifest["nebius_train"]["label_masks"]["instance_ids_10pct"]),
            "label_mask_25pct": set(self.manifest["nebius_train"]["label_masks"]["instance_ids_25pct"]),
        }
        self._test_emb_zero_cache: dict[str, torch.Tensor] = {}
        self.patch_instance_ids = self.patches["instance_id"].astype(str).to_numpy()
        self.patch_disc_test_ids: list[np.ndarray] = []
        self.patch_disc_test_y: list[np.ndarray] = []
        k_list: list[int] = []
        empty_i32 = np.zeros(0, dtype=np.int32)
        empty_u8 = np.zeros(0, dtype=np.uint8)
        for rec in self.patches.itertuples(index=False):
            names = _as_list(rec.test_names)
            passed = _as_list(rec.test_passed)
            f2f = _as_list(rec.test_likely_f2f)
            disc = _as_list(rec.test_discriminative)
            ids_i: list[int] = []
            ys_i: list[int] = []
            for j, name in enumerate(names):
                if j < len(f2f) and bool(f2f[j]):
                    continue
                if j < len(disc) and not bool(disc[j]):
                    continue
                ids_i.append(self.test_index.get(str(name), -1))
                ys_i.append(int(passed[j]) if j < len(passed) else 0)
            if ids_i:
                self.patch_disc_test_ids.append(np.asarray(ids_i, dtype=np.int32))
                self.patch_disc_test_y.append(np.asarray(ys_i, dtype=np.uint8))
            else:
                self.patch_disc_test_ids.append(empty_i32)
                self.patch_disc_test_y.append(empty_u8)
            n_disc_col = int(getattr(rec, "n_discriminative_tests", 0) or 0)
            k_list.append(max(n_disc_col, len(ids_i), 1))
        self.patch_disc_k = np.asarray(k_list, dtype=np.int32)

        self._assert_splits()
        self._assert_no_total_steps_features()
        self._assert_label_budgets()

    def get_test_emb_with_zero(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        t = self._test_emb_zero_cache.get(key)
        if t is None:
            q_dim = int(self.test_emb.shape[1]) if self.test_emb.ndim == 2 and self.test_emb.shape[1] > 0 else self.dim
            pad = np.zeros((1, q_dim), dtype=np.float32)
            arr = np.vstack([self.test_emb.astype(np.float32, copy=False), pad]) if len(self.test_emb) else pad
            t = torch.tensor(arr, device=device, dtype=torch.float32)
            self._test_emb_zero_cache[key] = t
        return t

    def _assert_splits(self) -> None:
        man = self.manifest
        train = set(man["nebius_train"]["repos"])
        val = set(man["nebius_val"]["repos"])
        test = set(man["nebius_test"]["repos"])
        harbor = set(man["harbor_test_4b"]["repos"]) | set(man["harbor_test_9b"]["repos"])
        if train & val or train & test or val & test:
            raise AssertionError("nebius splits are not repo-disjoint")
        if (train | val | test) & harbor:
            raise AssertionError("harbor repos leaked into nebius splits")

    def _assert_no_total_steps_features(self) -> None:
        assert_feature_matrix_clean("task_a_inputs", ["patch_emb", "issue_emb", "numeric"])
        assert_feature_matrix_clean("task_b_inputs", ["step_emb", "issue_emb", "prefix_numeric"])
        # total_steps may exist on the raw tables for audit, but never in model tensors.
        if self.numeric_a.shape[1] != 18:
            raise AssertionError("unexpected Task A numeric width")

    def _assert_label_budgets(self) -> None:
        counts_a = {name: self.train_budget_counts_a(col) for name, col, _ in BUDGETS}
        n10 = counts_a["10pct"]["n_train_labeled"]
        n25 = counts_a["25pct"]["n_train_labeled"]
        n100 = counts_a["100pct"]["n_train_labeled"]
        if not (n10 < n25 < n100):
            raise AssertionError(f"Task A labeled train counts must strictly increase: 10pct={n10}, 25pct={n25}, 100pct={n100}")
        for name, c in counts_a.items():
            if c["n_train_labeled_pos"] < 1 or c["n_train_labeled_neg"] < 1:
                raise AssertionError(f"Task A budget {name} lacks both classes: {c}")
        for t in PREFIX_TS:
            counts_b = {name: self.train_budget_counts_b(t, col) for name, col, _ in BUDGETS}
            b10 = counts_b["10pct"]["n_train_labeled"]
            b25 = counts_b["25pct"]["n_train_labeled"]
            b100 = counts_b["100pct"]["n_train_labeled"]
            if not (b10 < b25 < b100):
                raise AssertionError(f"Task B t{t} labeled train counts must strictly increase: 10pct={b10}, 25pct={b25}, 100pct={b100}")
            for name, c in counts_b.items():
                if c["n_train_labeled_pos"] < 1 or c["n_train_labeled_neg"] < 1:
                    raise AssertionError(f"Task B t{t} budget {name} lacks both classes: {c}")

    def split_mask_a(self, split: str) -> np.ndarray:
        if split == "nebius_test_qualifying":
            return (
                (self.patches["split"].astype(str) == "nebius_test")
                & self.patches["instance_id"].astype(str).isin(self.nebius_test_qualifying_ids)
            ).to_numpy()
        return (self.patches["split"].astype(str) == split).to_numpy()

    def split_mask_b(self, split: str) -> np.ndarray:
        return (self.traj["split"].astype(str) == split).to_numpy()

    def labeled_train_a(self, budget_col: str) -> np.ndarray:
        if budget_col not in self.patches.columns:
            raise AssertionError(f"Missing label mask column {budget_col!r} in patches table")
        return self.split_mask_a("nebius_train") & self.patches[budget_col].astype(bool).to_numpy()

    def labeled_train_b(self, dfp: pd.DataFrame, budget_col: str) -> np.ndarray:
        base = (dfp["split"].astype(str) == "nebius_train").to_numpy()
        if budget_col == "label_mask_100pct":
            return base
        if budget_col not in self._mask_sets_b:
            raise AssertionError(f"Unknown Task B budget column {budget_col!r}")
        return base & dfp["instance_id"].astype(str).isin(self._mask_sets_b[budget_col]).to_numpy()

    def train_budget_counts_a(self, budget_col: str) -> dict[str, int]:
        base = self.split_mask_a("nebius_train")
        lab = self.labeled_train_a(budget_col)
        n_total = int(base.sum())
        n_lab = int(lab.sum())
        y_lab = self.patches.loc[lab, "target"].to_numpy(dtype=int)
        return {
            "n_train_total": n_total,
            "n_train_labeled": n_lab,
            "n_train_unlabeled": int(n_total - n_lab),
            "n_train_labeled_pos": int((y_lab == 1).sum()),
            "n_train_labeled_neg": int((y_lab == 0).sum()),
            "n_train_labeled_instances": int(self.patches.loc[lab, "instance_id"].nunique()),
        }

    def train_budget_counts_b(self, t: int, budget_col: str) -> dict[str, int]:
        dfp = self.prefixes[t]
        base = (dfp["split"].astype(str) == "nebius_train").to_numpy()
        lab = self.labeled_train_b(dfp, budget_col)
        n_total = int(base.sum())
        n_lab = int(lab.sum())
        y_lab = dfp.loc[lab, "target"].to_numpy(dtype=int)
        return {
            "n_train_total": n_total,
            "n_train_labeled": n_lab,
            "n_train_unlabeled": int(n_total - n_lab),
            "n_train_labeled_pos": int((y_lab == 1).sum()),
            "n_train_labeled_neg": int((y_lab == 0).sum()),
            "n_train_labeled_instances": int(dfp.loc[lab, "instance_id"].nunique()),
        }

    def all_train_budget_counts(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for name, col, _ in BUDGETS:
            ca = self.train_budget_counts_a(col)
            out[name] = {
                "n_train_labeled": ca["n_train_labeled"],
                "n_train_unlabeled": ca["n_train_unlabeled"],
                "task_a": ca,
                "task_b": {f"t{t}": self.train_budget_counts_b(t, col) for t in PREFIX_TS},
            }
        return out

    def task_a_features(self, idx: np.ndarray) -> np.ndarray:
        return np.hstack([self.patch_emb[idx], self.issue_emb_a[idx], self.numeric_a[idx]]).astype(np.float32)

    def task_a_issue_features(self, idx: np.ndarray) -> np.ndarray:
        zeros_num = np.zeros((len(idx), self.numeric_a.shape[1]), np.float32)
        zeros_patch = np.zeros((len(idx), self.dim), np.float32)
        return np.hstack([zeros_patch, self.issue_emb_a[idx], zeros_num]).astype(np.float32)


# ---------------------------------------------------------------------------
# Arm 3 linear probes
# ---------------------------------------------------------------------------

class ConstantProb:
    def __init__(self, p: float):
        self.p = float(p)

    def predict_proba(self, X):
        n = len(X)
        p = np.full(n, self.p, dtype=float)
        return np.column_stack([1.0 - p, p])


class GPULogisticRegression:
    """Deterministic L2-regularized logistic regression matching sklearn objective."""

    def __init__(self, C: float, device: torch.device, max_iter: int = 100):
        self.C = float(C)
        self.device = device
        self.max_iter = int(max_iter)
        self.w: torch.Tensor | None = None
        self.b: torch.Tensor | None = None

    def fit(self, X_t: torch.Tensor, y_t: torch.Tensor) -> "GPULogisticRegression":
        n, d = X_t.shape
        y_f = y_t.float().view(-1)
        p0 = float(np.clip(float(y_f.mean().item()), 1e-6, 1.0 - 1e-6))
        b_init = math.log(p0 / (1.0 - p0))
        reg = 1.0 / (2.0 * self.C * max(float(n), 1.0))

        w = torch.zeros(d, dtype=torch.float32, device=self.device, requires_grad=True)
        b = torch.tensor(b_init, dtype=torch.float32, device=self.device, requires_grad=True)
        opt = torch.optim.LBFGS(
            [w, b],
            lr=1.0,
            max_iter=self.max_iter,
            history_size=20,
            tolerance_grad=1e-6,
            tolerance_change=1e-9,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            opt.zero_grad()
            logits = X_t @ w + b
            loss = F.binary_cross_entropy_with_logits(logits, y_f) + reg * (w.pow(2).sum())
            loss.backward()
            return loss

        opt.step(closure)
        if not (torch.isfinite(w).all() and torch.isfinite(b).all()):
            w = torch.zeros(d, dtype=torch.float32, device=self.device, requires_grad=True)
            b = torch.tensor(b_init, dtype=torch.float32, device=self.device, requires_grad=True)
            aw = torch.optim.AdamW([w, b], lr=0.05, weight_decay=0.0)
            for _ in range(400):
                aw.zero_grad()
                logits = X_t @ w + b
                loss = F.binary_cross_entropy_with_logits(logits, y_f) + reg * (w.pow(2).sum())
                loss.backward()
                aw.step()
        self.w = w.detach()
        self.b = b.detach()
        return self

    @torch.no_grad()
    def predict_proba(self, X, chunk_size: int = 65536) -> np.ndarray:
        assert self.w is not None and self.b is not None
        if isinstance(X, torch.Tensor):
            n = X.shape[0]
            probs = []
            for start in range(0, n, chunk_size):
                logits = X[start : start + chunk_size].to(self.device, dtype=torch.float32) @ self.w + self.b
                probs.append(torch.sigmoid(logits).cpu().numpy().astype(np.float64))
            p = np.concatenate(probs, axis=0) if probs else np.zeros(0, dtype=np.float64)
        else:
            X_np = np.asarray(X, dtype=np.float32)
            n = X_np.shape[0]
            probs = []
            for start in range(0, n, chunk_size):
                xt = torch.tensor(X_np[start : start + chunk_size], device=self.device, dtype=torch.float32)
                logits = xt @ self.w + self.b
                probs.append(torch.sigmoid(logits).cpu().numpy().astype(np.float64))
            p = np.concatenate(probs, axis=0) if probs else np.zeros(0, dtype=np.float64)
        return np.column_stack([1.0 - p, p])


def tune_logreg(Xtr, ytr, Xva, yva, device: torch.device | None = None) -> tuple[object, float, float]:
    ytr = np.asarray(ytr)
    yva = np.asarray(yva)
    if len(np.unique(ytr)) < 2:
        p = float(ytr.mean()) if len(ytr) else 0.5
        return ConstantProb(p), 1.0, 0.5
    Cs = (0.1, 0.3, 1.0, 3.0, 10.0)
    use_gpu = device is not None and device.type == "cuda"
    if use_gpu:
        Xtr_t = torch.tensor(np.asarray(Xtr, dtype=np.float32), device=device, dtype=torch.float32)
        ytr_t = torch.tensor(ytr.astype(np.float32), device=device, dtype=torch.float32)
        Xva_t = torch.tensor(np.asarray(Xva, dtype=np.float32), device=device, dtype=torch.float32)
        if len(np.unique(yva)) < 2:
            clf = GPULogisticRegression(C=1.0, device=device).fit(Xtr_t, ytr_t)
            return clf, 1.0, 0.5
        best_C, best_auc, best = 1.0, -1.0, None
        for C in Cs:
            clf = GPULogisticRegression(C=C, device=device).fit(Xtr_t, ytr_t)
            auc = auroc_safe(yva, clf.predict_proba(Xva_t)[:, 1]) or 0.5
            if auc > best_auc:
                best_auc, best_C, best = auc, C, clf
        assert best is not None
        return best, best_C, best_auc
    best_C, best_auc, best = 1.0, -1.0, None
    if len(np.unique(yva)) < 2:
        clf = LogisticRegression(max_iter=400, solver="lbfgs", C=1.0)
        clf.fit(Xtr, ytr)
        return clf, 1.0, 0.5
    for C in Cs:
        clf = LogisticRegression(max_iter=400, solver="lbfgs", C=C)
        clf.fit(Xtr, ytr)
        auc = auroc_safe(yva, clf.predict_proba(Xva)[:, 1]) or 0.5
        if auc > best_auc:
            best_auc, best_C, best = auc, C, clf
    assert best is not None
    return best, best_C, best_auc


def build_per_test_index(pack: PackData, row_idx: np.ndarray) -> dict[str, np.ndarray]:
    row_idx = np.asarray(row_idx, dtype=np.int32)
    zero_tid = int(len(pack.test_emb))
    p_rows: list[np.ndarray] = []
    lp_rows: list[np.ndarray] = []
    t_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    inst_rows: list[np.ndarray] = []
    for lp, gi in enumerate(row_idx):
        ids_i = pack.patch_disc_test_ids[int(gi)]
        if len(ids_i) == 0:
            continue
        ys_i = pack.patch_disc_test_y[int(gi)]
        k = len(ids_i)
        p_rows.append(np.full(k, int(gi), dtype=np.int32))
        lp_rows.append(np.full(k, lp, dtype=np.int32))
        t_rows.append(np.where(ids_i >= 0, ids_i, zero_tid).astype(np.int32, copy=False))
        y_rows.append(ys_i.astype(np.int64, copy=False))
        inst_rows.append(np.full(k, pack.patch_instance_ids[int(gi)], dtype=object))
    if not p_rows:
        return {
            "patch_row_idx": np.zeros(0, dtype=np.int32),
            "local_patch_idx": np.zeros(0, dtype=np.int32),
            "test_idx": np.zeros(0, dtype=np.int32),
            "y": np.zeros(0, dtype=np.int64),
            "instance_id": np.asarray([], dtype=object),
        }
    return {
        "patch_row_idx": np.concatenate(p_rows, axis=0),
        "local_patch_idx": np.concatenate(lp_rows, axis=0),
        "test_idx": np.concatenate(t_rows, axis=0),
        "y": np.concatenate(y_rows, axis=0),
        "instance_id": np.concatenate(inst_rows, axis=0),
    }


def _weighted_mean_std(arr: np.ndarray, counts: np.ndarray, chunk_size: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    n_tot = float(counts.sum())
    d = arr.shape[1]
    s1 = np.zeros(d, dtype=np.float64)
    s2 = np.zeros(d, dtype=np.float64)
    for start in range(0, arr.shape[0], chunk_size):
        w = counts[start : start + chunk_size].astype(np.float64)
        if not np.any(w > 0):
            continue
        x = arr[start : start + chunk_size].astype(np.float64, copy=False)
        s1 += (x * w[:, None]).sum(axis=0)
        s2 += ((x * x) * w[:, None]).sum(axis=0)
    mean = s1 / max(n_tot, 1.0)
    var = np.maximum(s2 / max(n_tot, 1.0) - mean * mean, 0.0)
    std = np.sqrt(var)
    std[std < 1e-12] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def fit_factored_per_test_logreg(
    pack: PackData,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    device: torch.device,
    pt_tr: dict[str, np.ndarray] | None = None,
    pt_va: dict[str, np.ndarray] | None = None,
    Cs: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0),
):
    """Exact L2-regularized logistic regression over (patch_emb, test_emb) pairs without materializing dense pair matrix."""
    tr_idx = np.asarray(tr_idx, dtype=np.int32)
    va_idx = np.asarray(va_idx, dtype=np.int32)
    if pt_tr is None:
        pt_tr = build_per_test_index(pack, tr_idx)
    if pt_va is None:
        pt_va = build_per_test_index(pack, va_idx)

    n_tests = int(len(pack.test_emb))
    q_dim = int(pack.test_emb.shape[1]) if pack.test_emb.ndim == 2 and pack.test_emb.shape[1] > 0 else pack.dim
    p_dim = int(pack.patch_emb.shape[1])
    q_pad = np.zeros((1, q_dim), dtype=np.float32)
    Q_raw = np.vstack([pack.test_emb.astype(np.float32, copy=False), q_pad]) if n_tests > 0 else q_pad
    P_tr_raw = pack.patch_emb[tr_idx].astype(np.float32, copy=False)

    p_cnt = np.bincount(pt_tr["local_patch_idx"], minlength=len(tr_idx))
    q_cnt = np.bincount(pt_tr["test_idx"], minlength=n_tests + 1)
    p_mean, p_std = _weighted_mean_std(P_tr_raw, p_cnt)
    q_mean, q_std = _weighted_mean_std(Q_raw, q_cnt)

    P_tr_s = torch.tensor((P_tr_raw - p_mean) / p_std, device=device, dtype=torch.float32)
    Q_s = torch.tensor((Q_raw - q_mean) / q_std, device=device, dtype=torch.float32)
    lp_tr = torch.tensor(pt_tr["local_patch_idx"].astype(np.int64), device=device, dtype=torch.long)
    qi_tr = torch.tensor(pt_tr["test_idx"].astype(np.int64), device=device, dtype=torch.long)
    y_tr_t = torch.tensor(pt_tr["y"].astype(np.float32), device=device, dtype=torch.float32)
    n_pairs = float(len(pt_tr["y"]))
    p0 = float(np.clip(float(pt_tr["y"].mean()), 1e-6, 1.0 - 1e-6))
    b_init = math.log(p0 / (1.0 - p0))

    has_val = len(pt_va["y"]) > 0 and len(np.unique(pt_va["y"])) >= 2
    if has_val:
        P_va_s = torch.tensor((pack.patch_emb[va_idx].astype(np.float32, copy=False) - p_mean) / p_std, device=device, dtype=torch.float32)
        lp_va = torch.tensor(pt_va["local_patch_idx"].astype(np.int64), device=device, dtype=torch.long)
        qi_va = torch.tensor(pt_va["test_idx"].astype(np.int64), device=device, dtype=torch.long)

    def _fit_one(C: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        reg = 1.0 / (2.0 * float(C) * max(n_pairs, 1.0))
        wp = torch.zeros(p_dim, dtype=torch.float32, device=device, requires_grad=True)
        wq = torch.zeros(q_dim, dtype=torch.float32, device=device, requires_grad=True)
        b = torch.tensor(b_init, dtype=torch.float32, device=device, requires_grad=True)
        opt = torch.optim.LBFGS(
            [wp, wq, b],
            lr=1.0,
            max_iter=100,
            history_size=20,
            tolerance_grad=1e-6,
            tolerance_change=1e-9,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            opt.zero_grad()
            sp = P_tr_s @ wp
            sq = Q_s @ wq
            logits = sp[lp_tr] + sq[qi_tr] + b
            loss = F.binary_cross_entropy_with_logits(logits, y_tr_t) + reg * (wp.pow(2).sum() + wq.pow(2).sum())
            loss.backward()
            return loss

        opt.step(closure)
        if not (torch.isfinite(wp).all() and torch.isfinite(wq).all() and torch.isfinite(b).all()):
            wp = torch.zeros(p_dim, dtype=torch.float32, device=device, requires_grad=True)
            wq = torch.zeros(q_dim, dtype=torch.float32, device=device, requires_grad=True)
            b = torch.tensor(b_init, dtype=torch.float32, device=device, requires_grad=True)
            aw = torch.optim.AdamW([wp, wq, b], lr=0.05, weight_decay=0.0)
            for _ in range(400):
                aw.zero_grad()
                logits = (P_tr_s @ wp)[lp_tr] + (Q_s @ wq)[qi_tr] + b
                loss = F.binary_cross_entropy_with_logits(logits, y_tr_t) + reg * (wp.pow(2).sum() + wq.pow(2).sum())
                loss.backward()
                aw.step()
        return wp.detach(), wq.detach(), b.detach()

    c_grid = Cs if has_val else (1.0,)
    best_C, best_auc, best_params = 1.0, -1.0, None
    for C in c_grid:
        wp, wq, b = _fit_one(C)
        if has_val:
            with torch.no_grad():
                v_logits = (P_va_s @ wp)[lp_va] + (Q_s @ wq)[qi_va] + b
                v_scores = torch.sigmoid(v_logits).cpu().numpy().astype(np.float64)
            auc = auroc_safe(pt_va["y"], v_scores) or 0.5
        else:
            auc = 0.5
        if auc > best_auc:
            best_auc, best_C, best_params = auc, float(C), (wp, wq, b)
    assert best_params is not None
    wp_b, wq_b, b_b = best_params

    with torch.no_grad():
        sq_cached = Q_s @ wq_b

    @torch.no_grad()
    def score_split(eval_idx: np.ndarray, pt_eval: dict[str, np.ndarray]) -> np.ndarray:
        if len(pt_eval["y"]) == 0:
            return np.zeros(0, dtype=np.float64)
        eval_idx = np.asarray(eval_idx, dtype=np.int32)
        sp_parts = []
        for start in range(0, len(eval_idx), 4096):
            p_raw = pack.patch_emb[eval_idx[start : start + 4096]].astype(np.float32, copy=False)
            p_s = torch.tensor((p_raw - p_mean) / p_std, device=device, dtype=torch.float32)
            sp_parts.append(p_s @ wp_b)
        sp_all = torch.cat(sp_parts, dim=0)
        lp_e = torch.tensor(pt_eval["local_patch_idx"].astype(np.int64), device=device, dtype=torch.long)
        qi_e = torch.tensor(pt_eval["test_idx"].astype(np.int64), device=device, dtype=torch.long)
        logits = sp_all[lp_e] + sq_cached[qi_e] + b_b
        return torch.sigmoid(logits).cpu().numpy().astype(np.float64)

    return score_split, best_C, best_auc


def _eval_task_a_split_block(
    df: pd.DataFrame, scores: np.ndarray, n_boot: int, rng: np.random.Generator
) -> dict[str, Any]:
    return {
        "global": bootstrap_task_auroc(df["instance_id"], df["target"], scores, n_boot, rng),
        "within_task": mean_within_task_auroc(df["instance_id"], df["target"], scores, n_boot, rng),
        "best_of_k": {
            f"k={k}": best_of_k_from_scores(df["instance_id"], df["target"], scores, k, n_boot, rng)
            for k in (1, 2, 4)
        },
        "n_rows": int(len(df)),
        "n_instances": int(df["instance_id"].nunique()),
    }


def _non_null_split_a(pack: PackData, split: str) -> tuple[pd.DataFrame, np.ndarray]:
    m = pack.split_mask_a(split)
    df = pack.patches.loc[m]
    idx = np.where(m)[0]
    if "reward_null" in df.columns:
        keep = ~df["reward_null"].astype(bool).to_numpy()
        df = df.loc[keep]
        idx = idx[keep]
    return df, idx


def fit_arm3(
    pack: PackData,
    budget_col: str,
    n_boot: int,
    rng: np.random.Generator,
    device: torch.device | None = None,
) -> dict:
    fit_device = device if device is not None else torch.device("cpu")
    counts_a = pack.train_budget_counts_a(budget_col)
    out: dict[str, Any] = {
        "arm": 3,
        "budget": budget_col,
        "n_train_labeled": counts_a["n_train_labeled"],
        "n_train_unlabeled": counts_a["n_train_unlabeled"],
        "train_budget_counts": {
            "task_a": counts_a,
            "task_b": {f"t{t}": pack.train_budget_counts_b(t, budget_col) for t in PREFIX_TS},
        },
    }
    tr = pack.labeled_train_a(budget_col)
    require_valid_train_mask(tr, pack.patches["target"].to_numpy(), f"arm3.task_a[{budget_col}]")
    va = pack.split_mask_a("nebius_val")
    tr_idx = np.where(tr)[0]
    va_idx = np.where(va)[0] if va.any() else tr_idx
    Xtr = pack.task_a_features(tr_idx)
    ytr = pack.patches.loc[tr, "target"].to_numpy()
    Xva = pack.task_a_features(va_idx)
    yva = pack.patches.loc[va, "target"].to_numpy() if va.any() else ytr
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xva_s = scaler.transform(Xva)
    clf, C, val_auc = tune_logreg(Xtr_s, ytr, Xva_s, yva, device=fit_device)
    out["task_a_resolve"] = {"tuned_C": C, "val_auroc": val_auc, "splits": {}}
    for split in TASK_A_ALL_SPLITS:
        df, idx = _non_null_split_a(pack, split)
        if len(df) == 0:
            continue
        scores = clf.predict_proba(scaler.transform(pack.task_a_features(idx)))[:, 1]
        out["task_a_resolve"]["splits"][split] = _eval_task_a_split_block(df, scores, n_boot, rng)

    # Zero-OOM exact factored per-test probe
    pt_tr = build_per_test_index(pack, tr_idx)
    pt_va = build_per_test_index(pack, va_idx)
    out["task_a_per_test"] = {
        "n_train_test_rows": int(len(pt_tr["y"])),
        "n_train_test_pos": int((pt_tr["y"] == 1).sum()),
        "n_train_test_neg": int((pt_tr["y"] == 0).sum()),
        "splits": {},
    }
    if len(pt_tr["y"]) >= 8 and len(np.unique(pt_tr["y"])) == 2:
        score_pt, Cpt, val_pt = fit_factored_per_test_logreg(
            pack, tr_idx, va_idx, device=fit_device, pt_tr=pt_tr, pt_va=pt_va
        )
        out["task_a_per_test"]["tuned_C"] = Cpt
        out["task_a_per_test"]["val_auroc"] = float(val_pt)
        for split in TASK_A_ALL_SPLITS:
            df, idx = _non_null_split_a(pack, split)
            pt = build_per_test_index(pack, idx)
            if len(pt["y"]) == 0:
                out["task_a_per_test"]["splits"][split] = {"status": "no_discriminative_rows", "n_rows": 0}
                continue
            scores = score_pt(idx, pt)
            out["task_a_per_test"]["splits"][split] = {
                "flat": bootstrap_task_auroc(pt["instance_id"], pt["y"], scores, n_boot, rng),
                "macro": macro_per_instance_auroc(pt["instance_id"], pt["y"], scores),
                "n_rows": int(len(pt["y"])),
            }
    else:
        out["task_a_per_test"]["status"] = "insufficient_train_tests"

    # Task B prefix probes
    out["task_b"] = {}
    for t in PREFIX_TS:
        dfp = pack.prefixes[t]
        trb = pack.labeled_train_b(dfp, budget_col)
        require_valid_train_mask(trb, dfp["target"].to_numpy(), f"arm3.task_b[t{t},{budget_col}]")
        counts_b = pack.train_budget_counts_b(t, budget_col)
        vab = (dfp["split"].astype(str) == "nebius_val").to_numpy()
        Xtr_b = prefix_features(pack, dfp.loc[trb], t)
        ytr_b = dfp.loc[trb, "target"].to_numpy()
        Xva_b = prefix_features(pack, dfp.loc[vab], t) if vab.any() else Xtr_b
        yva_b = dfp.loc[vab, "target"].to_numpy() if vab.any() else ytr_b
        scb = StandardScaler()
        clf_b, Cb, valb = tune_logreg(scb.fit_transform(Xtr_b), ytr_b, scb.transform(Xva_b), yva_b, device=fit_device)
        split_metrics = {}
        for split in EVAL_SPLITS:
            ev = dfp[dfp["split"].astype(str) == split]
            if "reward_null" in ev.columns:
                ev = ev[~ev["reward_null"].astype(bool)]
            if len(ev) == 0:
                split_metrics[split] = {"n_active": 0}
                continue
            scores = clf_b.predict_proba(scb.transform(prefix_features(pack, ev, t)))[:, 1]
            split_metrics[split] = bootstrap_task_auroc(ev["instance_id"], ev["target"], scores, n_boot, rng)
            split_metrics[split]["n_active"] = int(len(ev))
        out["task_b"][f"t{t}"] = {
            "tuned_C": Cb,
            "val_auroc": valb,
            "n_train_labeled": counts_b["n_train_labeled"],
            "n_train_unlabeled": counts_b["n_train_unlabeled"],
            "splits": split_metrics,
        }
    return out


def _map_traj_rows(pack: PackData, attempt_ids: pd.Series) -> np.ndarray:
    return np.asarray([pack.traj_attempt_to_row.get(str(a), -1) for a in attempt_ids.astype(str)], dtype=np.int32)


def _df_prefix_numeric(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack(
        [
            df["n_error_steps"].to_numpy(dtype=np.float32),
            df["n_test_steps"].to_numpy(dtype=np.float32),
            np.log(df["diff_churn_at_t"].to_numpy(dtype=np.float32) + 1.0),
        ]
    ).astype(np.float32, copy=False)


def prefix_features(pack: PackData, df: pd.DataFrame, t: int, chunk_size: int = 4096) -> np.ndarray:
    feat_names = ["pooled_steps", "last_step", "issue", "n_error_steps", "n_test_steps", "log_churn"]
    assert_feature_matrix_clean("task_b_prefix", feat_names)
    n = len(df)
    if n == 0:
        return np.zeros((0, pack.dim * 3 + 3), dtype=np.float32)
    traj_rows = _map_traj_rows(pack, df["attempt_id"])
    num_all = _df_prefix_numeric(df)
    out = np.empty((n, pack.dim * 3 + 3), dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        rows = traj_rows[start:end]
        valid = rows >= 0
        safe_rows = np.where(valid, rows, 0)
        steps = pack.step_emb[safe_rows, :t].astype(np.float32, copy=False)
        mask = pack.step_mask[safe_rows, :t].astype(np.float32, copy=False)
        mask = mask * valid[:, None]
        denom = mask.sum(axis=1)
        pooled = (steps * mask[:, :, None]).sum(axis=1) / np.maximum(denom, 1.0)[:, None]
        last_idx = np.clip(denom.astype(np.int64) - 1, 0, t - 1)
        b_idx = np.arange(end - start)
        last = np.where((denom > 0.0)[:, None], steps[b_idx, last_idx], 0.0)
        issue = np.where(valid[:, None], pack.issue_emb_b[safe_rows], 0.0)
        out[start:end, : pack.dim] = pooled
        out[start:end, pack.dim : pack.dim * 2] = last
        out[start:end, pack.dim * 2 : pack.dim * 3] = issue
        out[start:end, -3:] = num_all[start:end]
    return out


# ---------------------------------------------------------------------------
# Neural training helpers
# ---------------------------------------------------------------------------

def iterate_minibatches(n: int, batch: int, rng: np.random.Generator):
    idx = rng.permutation(n)
    for start in range(0, n, batch):
        yield idx[start : start + batch]


def bce_logits(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits.view(-1), y.float().view(-1))


def train_arm4_task_a(pack: PackData, budget_col: str, device: torch.device, epochs: int, batch: int, seed: int) -> TaskAModel:
    set_seed(seed)
    in_dim = pack.dim * 2 + pack.numeric_a.shape[1]
    model = TaskAModel(in_dim, pack.dim).to(device)
    assert_projector_unnormalized(model)
    assert_param_budget(model, "arm4_task_a")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    tr = pack.labeled_train_a(budget_col)
    require_valid_train_mask(tr, pack.patches["target"].to_numpy(), f"arm4.task_a[{budget_col}]")
    idx = np.where(tr)[0]
    X = torch.tensor(pack.task_a_features(idx), device=device)
    y = torch.tensor(pack.patches.loc[tr, "target"].to_numpy(), device=device)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        for mb in iterate_minibatches(len(idx), batch, rng):
            _, z = model.encode_patch(X[mb])
            loss = bce_logits(model.resolve_head(z), y[mb])
            loss = loss + per_test_supervised_loss(model, pack, idx[mb], z, device, rng=rng)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def per_test_supervised_loss(
    model: TaskAModel,
    pack: PackData,
    row_idx: np.ndarray,
    z_batch: torch.Tensor,
    device: torch.device,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    zero_tid = int(len(pack.test_emb))
    local_ids: list[int] = []
    test_ids: list[int] = []
    targets: list[float] = []
    weights: list[float] = []
    for local_i, gi in enumerate(row_idx):
        gi_int = int(gi)
        ids_i = pack.patch_disc_test_ids[gi_int]
        n_i = len(ids_i)
        if n_i == 0:
            continue
        ys_i = pack.patch_disc_test_y[gi_int]
        if n_i > K_MAX_TESTS:
            sel = rng.choice(n_i, size=K_MAX_TESTS, replace=False) if rng is not None else np.random.choice(n_i, size=K_MAX_TESTS, replace=False)
            ids_sel = ids_i[sel]
            ys_sel = ys_i[sel]
        else:
            ids_sel = ids_i
            ys_sel = ys_i
        w_i = 1.0 / float(pack.patch_disc_k[gi_int])
        for tid, yv in zip(ids_sel, ys_sel):
            local_ids.append(local_i)
            test_ids.append(int(tid) if int(tid) >= 0 else zero_tid)
            targets.append(float(yv))
            weights.append(w_i)
    if not local_ids:
        return torch.tensor(0.0, device=device)
    q_table = pack.get_test_emb_with_zero(device)
    l_idx = torch.tensor(local_ids, dtype=torch.long, device=device)
    q_idx = torch.tensor(test_ids, dtype=torch.long, device=device)
    y_t = torch.tensor(targets, dtype=torch.float32, device=device)
    w_t = torch.tensor(weights, dtype=torch.float32, device=device)
    logits = model.test_head(torch.cat([z_batch[l_idx], q_table[q_idx]], dim=-1)).view(-1)
    losses = F.binary_cross_entropy_with_logits(logits, y_t, reduction="none")
    return (w_t * losses).sum() / w_t.sum().clamp(min=1e-6)


def jepa_task_a_step(model: TaskAModel, pack: PackData, idx: np.ndarray, device: torch.device, lambda_d: float, lambda_s: float) -> torch.Tensor:
    x_post = torch.tensor(pack.task_a_features(idx), device=device)
    x_issue = torch.tensor(pack.task_a_issue_features(idx), device=device)
    h_post, z_post = model.encode_patch(x_post)
    _, z_issue = model.encode_issue(x_issue)
    a = model.action_encoder(x_post)  # NOT detached: IDM must shape A_eta
    z_hat = model.predictor(z_issue, a)
    l_pred = F.mse_loss(z_hat, z_post)
    a_hat = model.idm(z_issue, z_post)
    l_idm = F.mse_loss(a_hat, a)
    resid = z_post - z_issue
    d_z, d0_z = exact_epps_pulley_sigreg(z_post)
    d_r, d0_r = exact_epps_pulley_sigreg(resid)
    s_loss, _ = exact_sadl_loss(h_post, z_post, d_z, d0_z)
    return l_pred + 0.3 * l_idm + lambda_d * (d_z + d_r) + lambda_s * s_loss


def pretrain_arm5_task_a(pack: PackData, device: torch.device, epochs: int, batch: int, seed: int) -> TaskAModel:
    set_seed(seed)
    in_dim = pack.dim * 2 + pack.numeric_a.shape[1]
    model = TaskAModel(in_dim, pack.dim).to(device)
    assert_projector_unnormalized(model)
    assert_param_budget(model, "arm5_task_a")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    idx = np.where(pack.split_mask_a("nebius_train"))[0]
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        for mb in iterate_minibatches(len(idx), batch, rng):
            loss = jepa_task_a_step(model, pack, idx[mb], device, lambda_d=0.05, lambda_s=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def finetune_arm5_task_a(model: TaskAModel, pack: PackData, budget_col: str, device: torch.device, epochs: int, batch: int, seed: int) -> TaskAModel:
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    tr = pack.labeled_train_a(budget_col)
    require_valid_train_mask(tr, pack.patches["target"].to_numpy(), f"arm5.task_a_ft[{budget_col}]")
    idx = np.where(tr)[0]
    X = torch.tensor(pack.task_a_features(idx), device=device)
    y = torch.tensor(pack.patches.loc[tr, "target"].to_numpy(), device=device)
    rng = np.random.default_rng(seed + 17)
    model.train()
    for _ in range(epochs):
        for mb in iterate_minibatches(len(idx), batch, rng):
            _, z = model.encode_patch(X[mb])
            loss = bce_logits(model.resolve_head(z), y[mb]) + per_test_supervised_loss(model, pack, idx[mb], z, device, rng=rng)
            loss = loss + 0.25 * jepa_task_a_step(model, pack, idx[mb], device, lambda_d=0.05, lambda_s=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def score_task_a_model(model: TaskAModel, pack: PackData, idx: np.ndarray, device: torch.device, chunk_size: int = 2048) -> np.ndarray:
    model.eval()
    if len(idx) == 0:
        return np.zeros(0, dtype=np.float32)
    outs = []
    for start in range(0, len(idx), chunk_size):
        X = torch.tensor(pack.task_a_features(idx[start : start + chunk_size]), device=device)
        _, z = model.encode_patch(X)
        outs.append(torch.sigmoid(model.resolve_head(z)).view(-1).cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def score_task_a_z(model: TaskAModel, pack: PackData, idx: np.ndarray, device: torch.device, chunk_size: int = 2048) -> np.ndarray:
    model.eval()
    if len(idx) == 0:
        return np.zeros((0, LATENT_DIM), dtype=np.float32)
    outs = []
    for start in range(0, len(idx), chunk_size):
        X = torch.tensor(pack.task_a_features(idx[start : start + chunk_size]), device=device)
        _, z = model.encode_patch(X)
        outs.append(z.cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


def frozen_z_linear_probe(z_tr, y_tr, z_va, y_va, z_te, device: torch.device | None = None) -> tuple[np.ndarray, float]:
    scaler = StandardScaler()
    clf, _, val_auc = tune_logreg(scaler.fit_transform(z_tr), y_tr, scaler.transform(z_va), y_va, device=device)
    scores = clf.predict_proba(scaler.transform(z_te))[:, 1]
    return scores, val_auc


def task_b_tensors_rows(
    pack: PackData,
    traj_rows: np.ndarray,
    num_feats: np.ndarray,
    targets: np.ndarray,
    t: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b = len(traj_rows)
    if b == 0:
        return (
            torch.zeros((0, MAX_STEPS, pack.dim * 2 + 3), dtype=torch.float32, device=device),
            torch.zeros((0, MAX_STEPS), dtype=torch.float32, device=device),
            torch.zeros(0, dtype=torch.long, device=device),
        )
    t_eff = min(int(t), MAX_STEPS)
    valid = traj_rows >= 0
    safe_rows = np.where(valid, traj_rows, 0)
    steps_np = pack.step_emb[safe_rows, :t_eff]
    mask_np = pack.step_mask[safe_rows, :t_eff].astype(np.float32, copy=True)
    mask_np *= valid[:, None]
    issue_np = np.where(valid[:, None], pack.issue_emb_b[safe_rows], 0.0).astype(np.float32, copy=False)

    m_t = torch.tensor(mask_np, dtype=torch.float32, device=device)
    steps_t = torch.tensor(steps_np, dtype=torch.float32, device=device) * m_t.unsqueeze(-1)
    issue_t = torch.tensor(issue_np, dtype=torch.float32, device=device).unsqueeze(1).expand(-1, t_eff, -1) * m_t.unsqueeze(-1)
    nf_t = torch.tensor(num_feats.astype(np.float32, copy=False), dtype=torch.float32, device=device)

    X = torch.zeros((b, MAX_STEPS, pack.dim * 2 + 3), dtype=torch.float32, device=device)
    X[:, :t_eff, : pack.dim] = steps_t
    X[:, :t_eff, pack.dim : pack.dim * 2] = issue_t
    M = torch.zeros((b, MAX_STEPS), dtype=torch.float32, device=device)
    M[:, :t_eff] = m_t

    last = m_t.sum(dim=1).long() - 1
    has_last = last >= 0
    if bool(has_last.any().item()):
        b_idx = torch.arange(b, device=device)[has_last]
        X[b_idx, last[has_last], -3:] = nf_t[has_last]

    Y = torch.tensor(np.asarray(targets, dtype=np.int64), dtype=torch.long, device=device)
    return X, M, Y


def task_b_tensors(pack: PackData, df: pd.DataFrame, t: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    traj_rows = _map_traj_rows(pack, df["attempt_id"])
    num_feats = _df_prefix_numeric(df)
    targets = df["target"].to_numpy(dtype=np.int64)
    return task_b_tensors_rows(pack, traj_rows, num_feats, targets, t, device)


def train_arm4_task_b(pack: PackData, budget_col: str, device: torch.device, epochs: int, batch: int, seed: int) -> TaskBModel:
    set_seed(seed)
    model = TaskBModel(pack.dim * 2 + 3).to(device)
    assert_projector_unnormalized(model)
    assert_param_budget(model, "arm4_task_b")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    df = pack.prefixes[16]
    tr = pack.labeled_train_b(df, budget_col)
    require_valid_train_mask(tr, df["target"].to_numpy(), f"arm4.task_b[{budget_col}]")
    df_tr = df.loc[tr]
    traj_rows = _map_traj_rows(pack, df_tr["attempt_id"])
    num_feats = _df_prefix_numeric(df_tr)
    targets = df_tr["target"].to_numpy(dtype=np.int64)
    rng = np.random.default_rng(seed)
    model.train()
    n = len(traj_rows)
    for _ in range(epochs):
        for mb in iterate_minibatches(n, batch, rng):
            X_mb, M_mb, Y_mb = task_b_tensors_rows(pack, traj_rows[mb], num_feats[mb], targets[mb], 16, device)
            _, _, z = model.encode_prefix(X_mb, M_mb)
            loss = bce_logits(model.resolve_head(z), Y_mb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def jepa_task_b_loss(model: TaskBModel, X: torch.Tensor, M: torch.Tensor, Y: torch.Tensor | None, use_iql: bool) -> torch.Tensor:
    h_seq, z_seq, z_last = model.encode_prefix(X, M)
    B, T, _ = X.shape
    losses = []
    z_all = []
    r_all = []
    h_all = []
    for t in range(T - 1):
        valid = (M[:, t] > 0.5) & (M[:, t + 1] > 0.5)
        if valid.sum() < 1:
            continue
        z_t = z_seq[:, t][valid]
        z_n = z_seq[:, t + 1][valid]
        a = model.action_encoder(X[:, t][valid])  # un-detached
        z_hat = model.predictor(z_t, a)
        losses.append(F.mse_loss(z_hat, z_n))
        a_hat = model.idm(z_t, z_n)
        losses.append(0.3 * F.mse_loss(a_hat, a))
        z_all.append(z_t)
        r_all.append(z_n - z_t)
        h_all.append(h_seq[:, t][valid])
        if use_iql and Y is not None:
            # terminal reward only on last valid step
            v_t = model.value_head(z_t).view(-1)
            with torch.no_grad():
                v_n = model.value_head(z_n).view(-1)
                last_flags = M[:, t + 1][valid] * (1.0 - (M[:, t + 2][valid] if t + 2 < T else 0.0))
                rew = torch.where(last_flags > 0.5, Y[valid].float(), torch.zeros_like(v_t))
                target = rew + 0.98 * v_n * (1.0 - last_flags)
            losses.append(expectile_loss(target - v_t, tau=0.7))
    if not z_all:
        return model.resolve_head(z_last).sum() * 0.0
    Z = torch.cat(z_all, dim=0)
    R = torch.cat(r_all, dim=0)
    H = torch.cat(h_all, dim=0)
    # trajectory-centered residuals
    z_bar = Z.mean(dim=0, keepdim=True)
    R_traj = Z - z_bar
    d_z, d0_z = exact_epps_pulley_sigreg(Z)
    d_r, _ = exact_epps_pulley_sigreg(R)
    d_rt, _ = exact_epps_pulley_sigreg(R_traj)
    s_loss, _ = exact_sadl_loss(H, Z, d_z, d0_z)
    losses.append(0.05 * (d_z + d_r + d_rt) + 0.05 * s_loss)
    return sum(losses)


def pretrain_arm5_task_b(pack: PackData, device: torch.device, epochs: int, batch: int, seed: int) -> TaskBModel:
    set_seed(seed)
    model = TaskBModel(pack.dim * 2 + 3).to(device)
    assert_projector_unnormalized(model)
    assert_param_budget(model, "arm5_task_b")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    tr_mask = (pack.traj["split"].astype(str) == "nebius_train").to_numpy()
    traj_rows = np.where(tr_mask)[0].astype(np.int32)
    num_feats = np.zeros((len(traj_rows), 3), dtype=np.float32)
    targets = pack.traj.loc[tr_mask, "target"].to_numpy(dtype=np.int64)
    rng = np.random.default_rng(seed)
    model.train()
    n = len(traj_rows)
    for _ in range(epochs):
        for mb in iterate_minibatches(n, max(2, batch), rng):
            X_mb, M_mb, _ = task_b_tensors_rows(pack, traj_rows[mb], num_feats[mb], targets[mb], 16, device)
            loss = jepa_task_b_loss(model, X_mb, M_mb, Y=None, use_iql=False)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def finetune_arm5_task_b(model: TaskBModel, pack: PackData, budget_col: str, device: torch.device, epochs: int, batch: int, seed: int) -> TaskBModel:
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    df = pack.prefixes[16]
    tr = pack.labeled_train_b(df, budget_col)
    require_valid_train_mask(tr, df["target"].to_numpy(), f"arm5.task_b_ft[{budget_col}]")
    df_tr = df.loc[tr]
    traj_rows = _map_traj_rows(pack, df_tr["attempt_id"])
    num_feats = _df_prefix_numeric(df_tr)
    targets = df_tr["target"].to_numpy(dtype=np.int64)
    rng = np.random.default_rng(seed + 9)
    model.train()
    n = len(traj_rows)
    for _ in range(epochs):
        for mb in iterate_minibatches(n, max(2, batch), rng):
            X_mb, M_mb, Y_mb = task_b_tensors_rows(pack, traj_rows[mb], num_feats[mb], targets[mb], 16, device)
            _, _, z = model.encode_prefix(X_mb, M_mb)
            loss = bce_logits(model.resolve_head(z), Y_mb)
            loss = loss + 0.25 * jepa_task_b_loss(model, X_mb, M_mb, Y_mb, use_iql=True)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def score_task_b_model(model: TaskBModel, pack: PackData, df: pd.DataFrame, t: int, device: torch.device, chunk_size: int = 512) -> np.ndarray:
    model.eval()
    if len(df) == 0:
        return np.zeros(0, np.float32)
    traj_rows = _map_traj_rows(pack, df["attempt_id"])
    num_feats = _df_prefix_numeric(df)
    targets = df["target"].to_numpy(dtype=np.int64)
    outs = []
    for start in range(0, len(traj_rows), chunk_size):
        end = min(len(traj_rows), start + chunk_size)
        X, M, _ = task_b_tensors_rows(pack, traj_rows[start:end], num_feats[start:end], targets[start:end], t, device)
        _, _, z = model.encode_prefix(X, M)
        p = torch.sigmoid(model.resolve_head(z)).view(-1)
        v = torch.sigmoid(model.value_head(z)).view(-1)
        outs.append((0.5 * p + 0.5 * v).cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def score_task_b_z(model: TaskBModel, pack: PackData, df: pd.DataFrame, t: int, device: torch.device, chunk_size: int = 512) -> np.ndarray:
    model.eval()
    if len(df) == 0:
        return np.zeros((0, LATENT_DIM), np.float32)
    traj_rows = _map_traj_rows(pack, df["attempt_id"])
    num_feats = _df_prefix_numeric(df)
    targets = df["target"].to_numpy(dtype=np.int64)
    outs = []
    for start in range(0, len(traj_rows), chunk_size):
        end = min(len(traj_rows), start + chunk_size)
        X, M, _ = task_b_tensors_rows(pack, traj_rows[start:end], num_feats[start:end], targets[start:end], t, device)
        _, _, z = model.encode_prefix(X, M)
        outs.append(z.cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def idm_retrieval_accuracy(model: TaskBModel, pack: PackData, device: torch.device, max_n: int = 256) -> dict:
    model.eval()
    n_sel = min(max_n, len(pack.traj))
    traj_rows = np.arange(n_sel, dtype=np.int32)
    num_feats = np.zeros((n_sel, 3), dtype=np.float32)
    targets = pack.traj["target"].head(n_sel).to_numpy(dtype=np.int64)
    X, M, _ = task_b_tensors_rows(pack, traj_rows, num_feats, targets, 16, device)
    _, z_seq, _ = model.encode_prefix(X, M)
    hits = 0
    total = 0
    for t in range(MAX_STEPS - 1):
        valid = (M[:, t] > 0.5) & (M[:, t + 1] > 0.5)
        if valid.sum() < 2:
            continue
        z_t = z_seq[:, t][valid]
        z_n = z_seq[:, t + 1][valid]
        a = model.action_encoder(X[:, t][valid])
        a_hat = model.idm(z_t, z_n)
        sim = F.normalize(a_hat, dim=-1) @ F.normalize(a, dim=-1).T
        pred = sim.argmax(dim=-1)
        truth = torch.arange(sim.size(0), device=device)
        hits += int((pred == truth).sum().item())
        total += int(sim.size(0))
    acc = hits / total if total else 0.0
    rand = 1.0 / max(total / max(1, MAX_STEPS - 1), 1.0)
    return {"idm_retrieval": acc, "random_baseline": rand, "n": total, "beats_random": bool(acc > rand)}


def neural_eval_task_a(model: TaskAModel, pack: PackData, device: torch.device, n_boot: int, rng: np.random.Generator, frozen_probe: dict | None = None) -> dict:
    out: dict[str, Any] = {"splits": {}}
    q_table = pack.get_test_emb_with_zero(device)
    for split in TASK_A_ALL_SPLITS:
        df, idx = _non_null_split_a(pack, split)
        if len(df) == 0:
            continue
        scores = score_task_a_model(model, pack, idx, device)
        block = _eval_task_a_split_block(df, scores, n_boot, rng)
        pt = build_per_test_index(pack, idx)
        if len(pt["y"]):
            model.eval()
            Z_all = score_task_a_z(model, pack, idx, device)
            Z_t = torch.tensor(Z_all, device=device, dtype=torch.float32)
            pt_parts = []
            lp_all = pt["local_patch_idx"]
            qi_all = pt["test_idx"]
            with torch.no_grad():
                for start in range(0, len(pt["y"]), 16384):
                    end = min(len(pt["y"]), start + 16384)
                    l_t = torch.tensor(lp_all[start:end].astype(np.int64), dtype=torch.long, device=device)
                    q_t = torch.tensor(qi_all[start:end].astype(np.int64), dtype=torch.long, device=device)
                    logits = model.test_head(torch.cat([Z_t[l_t], q_table[q_t]], dim=-1)).view(-1)
                    pt_parts.append(torch.sigmoid(logits).cpu().numpy().astype(np.float64))
            pt_scores = np.concatenate(pt_parts, axis=0)
            block["per_test"] = {
                "flat": bootstrap_task_auroc(pt["instance_id"], pt["y"], pt_scores, n_boot, rng),
                "macro": macro_per_instance_auroc(pt["instance_id"], pt["y"], pt_scores),
                "n_rows": int(len(pt["y"])),
            }
        out["splits"][split] = block
    if frozen_probe is not None:
        out["frozen_z_probe"] = frozen_probe
    return out


def neural_eval_task_b(model: TaskBModel, pack: PackData, device: torch.device, n_boot: int, rng: np.random.Generator) -> dict:
    out = {}
    for t in PREFIX_TS:
        dfp = pack.prefixes[t]
        split_metrics = {}
        for split in EVAL_SPLITS:
            ev = dfp[dfp["split"].astype(str) == split]
            if "reward_null" in ev.columns:
                ev = ev[~ev["reward_null"].astype(bool)]
            scores = score_task_b_model(model, pack, ev, t, device)
            split_metrics[split] = bootstrap_task_auroc(ev["instance_id"], ev["target"], scores, n_boot, rng) if len(ev) else {"auroc": None}
            if len(ev):
                split_metrics[split]["n_active"] = int(len(ev))
        out[f"t{t}"] = {"splits": split_metrics}
    return out


def representation_stats(model_a: TaskAModel, model_b: TaskBModel, pack: PackData, device: torch.device) -> dict:
    idx = np.where(pack.split_mask_a("nebius_train"))[0][:512]
    with torch.no_grad():
        X = torch.tensor(pack.task_a_features(idx), device=device)
        h, z = model_a.encode_patch(X)
        _, z_issue = model_a.encode_issue(torch.tensor(pack.task_a_issue_features(idx), device=device))
        r = z - z_issue
    n_sel = min(256, len(pack.traj))
    Xb, Mb, _ = task_b_tensors_rows(
        pack,
        np.arange(n_sel, dtype=np.int32),
        np.zeros((n_sel, 3), dtype=np.float32),
        pack.traj["target"].head(n_sel).to_numpy(dtype=np.int64),
        16,
        device,
    )
    with torch.no_grad():
        hb, zb, _ = model_b.encode_prefix(Xb, Mb)
        valid = Mb > 0.5
        H = hb[valid]
        Z = zb[valid]
        # residuals
        r_list = []
        for t in range(MAX_STEPS - 1):
            v = (Mb[:, t] > 0.5) & (Mb[:, t + 1] > 0.5)
            if v.any():
                r_list.append(zb[:, t + 1][v] - zb[:, t][v])
        R = torch.cat(r_list, dim=0) if r_list else Z[:1]
    return {
        "task_a": {"er_H": effective_rank(h), "er_Z": effective_rank(z), "er_R": effective_rank(r)},
        "task_b": {"er_H": effective_rank(H), "er_Z": effective_rank(Z), "er_R": effective_rank(R)},
        "idm": idm_retrieval_accuracy(model_b, pack, device),
        "params_task_a": count_trainable(model_a),
        "params_task_b": count_trainable(model_b),
    }


def frozen_probe_eval_task_a(
    model: TaskAModel, pack: PackData, budget_col: str, device: torch.device, n_boot: int, rng: np.random.Generator
) -> dict:
    tr = pack.labeled_train_a(budget_col)
    require_valid_train_mask(tr, pack.patches["target"].to_numpy(), f"frozen_z.task_a[{budget_col}]")
    counts = pack.train_budget_counts_a(budget_col)
    va = pack.split_mask_a("nebius_val")
    z_tr = score_task_a_z(model, pack, np.where(tr)[0], device)
    z_va = score_task_a_z(model, pack, np.where(va)[0], device) if va.any() else z_tr
    y_tr = pack.patches.loc[tr, "target"].to_numpy()
    y_va = pack.patches.loc[va, "target"].to_numpy() if va.any() else y_tr
    scaler = StandardScaler()
    clf, _, val_auc = tune_logreg(scaler.fit_transform(z_tr), y_tr, scaler.transform(z_va), y_va, device=device)
    splits_out: dict[str, Any] = {}
    for split in TASK_A_ALL_SPLITS:
        df_te, idx_te = _non_null_split_a(pack, split)
        if len(df_te) == 0:
            splits_out[split] = {"auroc": None, "clears_0_70": False, "n": 0}
            continue
        z_te = score_task_a_z(model, pack, idx_te, device)
        scores = clf.predict_proba(scaler.transform(z_te))[:, 1]
        metrics = bootstrap_task_auroc(df_te["instance_id"], df_te["target"], scores, n_boot, rng)
        au = metrics.get("auroc")
        metrics["clears_0_70"] = bool(au is not None and au >= 0.70)
        splits_out[split] = metrics
    return {
        "paper": "arXiv:2612.26987",
        "val_auroc": float(val_auc),
        "n_train_labeled": int(counts["n_train_labeled"]),
        "n_train_unlabeled": int(counts["n_train_unlabeled"]),
        "splits": splits_out,
    }


def frozen_probe_eval_task_b(
    model: TaskBModel, pack: PackData, budget_col: str, device: torch.device, n_boot: int, rng: np.random.Generator
) -> dict:
    out: dict[str, Any] = {"paper": "arXiv:2612.26987"}
    for t in PREFIX_TS:
        dfp = pack.prefixes[t]
        tr = pack.labeled_train_b(dfp, budget_col)
        require_valid_train_mask(tr, dfp["target"].to_numpy(), f"frozen_z.task_b[t{t},{budget_col}]")
        counts = pack.train_budget_counts_b(t, budget_col)
        va = (dfp["split"].astype(str) == "nebius_val").to_numpy()
        z_tr = score_task_b_z(model, pack, dfp.loc[tr], t, device)
        z_va = score_task_b_z(model, pack, dfp.loc[va], t, device) if va.any() else z_tr
        y_tr = dfp.loc[tr, "target"].to_numpy()
        y_va = dfp.loc[va, "target"].to_numpy() if va.any() else y_tr
        scaler = StandardScaler()
        clf, _, val_auc = tune_logreg(scaler.fit_transform(z_tr), y_tr, scaler.transform(z_va), y_va, device=device)
        splits_out: dict[str, Any] = {}
        for split in EVAL_SPLITS:
            ev = dfp[dfp["split"].astype(str) == split]
            if "reward_null" in ev.columns:
                ev = ev[~ev["reward_null"].astype(bool)]
            if len(ev) == 0:
                splits_out[split] = {"auroc": None, "clears_0_70": False, "n_active": 0}
                continue
            z_te = score_task_b_z(model, pack, ev, t, device)
            scores = clf.predict_proba(scaler.transform(z_te))[:, 1]
            metrics = bootstrap_task_auroc(ev["instance_id"], ev["target"], scores, n_boot, rng)
            au = metrics.get("auroc")
            metrics["n_active"] = int(len(ev))
            metrics["clears_0_70"] = bool(au is not None and au >= 0.70)
            splits_out[split] = metrics
        out[f"t{t}"] = {
            "val_auroc": float(val_auc),
            "n_train_labeled": int(counts["n_train_labeled"]),
            "n_train_unlabeled": int(counts["n_train_unlabeled"]),
            "splits": splits_out,
        }
    return out


# ---------------------------------------------------------------------------
# Aggregation / falsification
# ---------------------------------------------------------------------------

def verdict(value: float | None, floor: float, margin: float = MARGIN_DEFAULT) -> dict:
    floor_f = float(floor)
    margin_f = float(margin)
    target = floor_f + margin_f
    if value is None:
        return {
            "value": None,
            "floor": floor_f,
            "margin": margin_f,
            "target": target,
            "pass": False,
            "reason": "metric_unavailable",
        }
    val_f = float(value)
    return {
        "value": val_f,
        "floor": floor_f,
        "margin": margin_f,
        "target": target,
        "delta": val_f - floor_f,
        "margin_excess": val_f - target,
        "pass": bool(val_f + 1e-12 >= target),
    }


def collect_metric(arm_block: dict, path: list[str]) -> float | None:
    node: Any = arm_block
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    if isinstance(node, dict) and "auroc" in node:
        return node.get("auroc")
    if isinstance(node, dict) and "mean" in node:
        return node.get("mean")
    if isinstance(node, dict) and "mean_within_task_auroc" in node:
        return node.get("mean_within_task_auroc")
    if isinstance(node, (int, float)) and not isinstance(node, bool):
        return float(node)
    return None


def _resolve_floors_for_split(split: str, baselines: dict) -> tuple[float, float]:
    spec = USER_FLOORS["task_a_resolve"][split]
    if split == "nebius_test_qualifying":
        res = (baselines.get("task_a_qualifying_nebius_test") or {}).get("resolve") or {}
    else:
        res = (((baselines.get("task_a_patch_resolve_and_per_test") or {}).get("resolve") or {}).get(split)) or {}
    g_cands = []
    w_cands = []
    for name, node in res.items():
        if "confound" in name or not isinstance(node, dict):
            continue
        gv = (node.get("global") or {}).get("auroc")
        wv = (node.get("within_task") or {}).get("mean_within_task_auroc")
        if gv is not None:
            g_cands.append(float(gv))
        if wv is not None:
            w_cands.append(float(wv))
    g_floor = max(g_cands) if g_cands else float(spec["global"])
    w_floor = max(w_cands) if w_cands else float(spec["within_task"])
    return g_floor, w_floor


def _best_of_k_floors(split: str, k: int, baselines: dict) -> tuple[float, float, float | None]:
    if split == "nebius_test_qualifying":
        kb = (((baselines.get("task_a_qualifying_nebius_test") or {}).get("best_of_k")) or {}).get(f"k={k}") or {}
    else:
        kb = (((baselines.get("best_of_k") or {}).get(split)) or {}).get(f"k={k}") or {}
    patch_only_cands = [
        float(node["mean"])
        for node in kb.values()
        if isinstance(node, dict) and node.get("selector_family") == "patch-only" and node.get("mean") is not None
    ]
    patch_only_floor = max(patch_only_cands) if patch_only_cands else float(USER_FLOORS["best_of_k"][split][k])
    step_node = kb.get("shortest_plus_smallest_at_k") or {}
    step_ref_floor = (
        float(step_node["mean"])
        if step_node.get("mean") is not None
        else float(USER_STEP_REF_FLOORS[split][k])
    )
    rand_node = kb.get("uniform_random_at_k") or {}
    uniform_random_floor = float(rand_node["mean"]) if rand_node.get("mean") is not None else None
    return patch_only_floor, step_ref_floor, uniform_random_floor


def falsify(results: dict, baselines: dict) -> dict:
    floors = USER_FLOORS
    json_floors = baselines.get("step2b_target_thresholds") or {}
    out: dict[str, Any] = {
        "margin": MARGIN_DEFAULT,
        "task_b": {},
        "task_a_resolve": {},
        "best_of_k": {},
        "per_test": {},
        "arm5_vs_controls": {},
        "frozen_z": {},
    }
    arm5 = results["aggregate"]["arm5"]
    for t in PREFIX_TS:
        out["task_b"][f"t{t}"] = {}
        for split in EVAL_SPLITS:
            val = collect_metric(arm5, ["task_b", f"t{t}", "splits", split, "mean"])
            floor = floors["task_b"][t][split]
            json_floor = (((json_floors.get("prefix_auroc") or {}).get(f"t{t}") or {}).get(split) or {}).get("best_baseline")
            out["task_b"][f"t{t}"][split] = verdict(val, json_floor if json_floor is not None else floor, margin=MARGIN_DEFAULT)

    for split in TASK_A_PRIMARY_SPLITS:
        g_floor, w_floor = _resolve_floors_for_split(split, baselines)
        g = collect_metric(arm5, ["task_a", "splits", split, "global", "mean"])
        w = collect_metric(arm5, ["task_a", "splits", split, "within_task", "mean"])
        out["task_a_resolve"][split] = {
            "global": verdict(g, g_floor, margin=MARGIN_DEFAULT),
            "within_task": verdict(w, w_floor, margin=MARGIN_DEFAULT),
        }
        out["best_of_k"][split] = {}
        for k in (1, 2, 4):
            patch_only_floor, step_ref_floor, uniform_random_floor = _best_of_k_floors(split, k, baselines)
            val = collect_metric(arm5, ["task_a", "splits", split, "best_of_k", f"k={k}", "mean"])
            entry = verdict(val, patch_only_floor, margin=MARGIN_DEFAULT)
            entry["patch_only_floor"] = patch_only_floor
            entry["step_ref_floor"] = step_ref_floor
            entry["step_ref_target"] = step_ref_floor + MARGIN_DEFAULT
            entry["pass_vs_step_ref"] = False if val is None else bool(float(val) + 1e-12 >= step_ref_floor + MARGIN_DEFAULT)
            entry["uniform_random_floor"] = uniform_random_floor
            out["best_of_k"][split][f"k={k}"] = entry

    for split in EVAL_SPLITS:
        pt = collect_metric(arm5, ["task_a", "splits", split, "per_test", "flat", "mean"])
        json_pt = ((json_floors.get("per_test_auroc") or {}).get(split) or {}).get("best_baseline_discriminative")
        out["per_test"][split] = {
            "flat": verdict(pt, json_pt if json_pt is not None else 0.0, margin=MARGIN_DEFAULT),
            "macro": collect_metric(arm5, ["task_a", "splits", split, "per_test", "macro", "mean"]),
        }

    # Arm 5 vs 3/4 deltas across all 3 budgets for Task A and Task B
    for budget, _, _ in BUDGETS:
        b_a5 = results["aggregate"]["arm5_by_budget"][budget]
        b_a3 = results["aggregate"]["arm3_by_budget"][budget]
        b_a4 = results["aggregate"]["arm4_by_budget"][budget]
        task_a_cmp = {}
        for split in TASK_A_PRIMARY_SPLITS:
            a5 = collect_metric(b_a5, ["task_a", "splits", split, "global", "mean"])
            a3 = collect_metric(b_a3, ["task_a_resolve", "splits", split, "global", "mean"])
            a4 = collect_metric(b_a4, ["task_a", "splits", split, "global", "mean"])
            task_a_cmp[split] = {
                "arm5": a5,
                "arm3": a3,
                "arm4": a4,
                "delta_vs_arm3": None if a5 is None or a3 is None else a5 - a3,
                "delta_vs_arm4": None if a5 is None or a4 is None else a5 - a4,
            }
        task_b_cmp = {}
        for t in PREFIX_TS:
            t_key = f"t{t}"
            task_b_cmp[t_key] = {}
            for split in EVAL_SPLITS:
                a5 = collect_metric(b_a5, ["task_b", t_key, "splits", split, "mean"])
                a3 = collect_metric(b_a3, ["task_b", t_key, "splits", split, "mean"])
                a4 = collect_metric(b_a4, ["task_b", t_key, "splits", split, "mean"])
                task_b_cmp[t_key][split] = {
                    "arm5": a5,
                    "arm3": a3,
                    "arm4": a4,
                    "delta_vs_arm3": None if a5 is None or a3 is None else a5 - a3,
                    "delta_vs_arm4": None if a5 is None or a4 is None else a5 - a4,
                }
        out["arm5_vs_controls"][budget] = {"task_a": task_a_cmp, "task_b": task_b_cmp}

    frozen_a_out = {}
    for split in TASK_A_ALL_SPLITS:
        au = collect_metric(arm5, ["frozen_z_probe", "task_a", "splits", split, "mean"])
        frozen_a_out[split] = {
            "auroc": au,
            "clears_0_70": bool(au is not None and au >= 0.70),
        }
    frozen_b_out = {}
    for t in PREFIX_TS:
        t_key = f"t{t}"
        frozen_b_out[t_key] = {}
        for split in EVAL_SPLITS:
            au = collect_metric(arm5, ["frozen_z_probe", "task_b", t_key, "splits", split, "mean"])
            frozen_b_out[t_key][split] = {
                "auroc": au,
                "clears_0_70": bool(au is not None and au >= 0.70),
            }
    out["frozen_z"] = {
        "paper": "arXiv:2612.26987",
        "threshold": 0.70,
        "task_a": frozen_a_out,
        "task_b": frozen_b_out,
    }
    # overall
    flat = []

    def walk(node):
        if isinstance(node, dict):
            if "pass" in node:
                flat.append(bool(node["pass"]))
            else:
                for v in node.values():
                    walk(v)

    walk(out)
    out["n_checks"] = len(flat)
    out["n_pass"] = int(sum(flat))
    out["overall_pass"] = bool(flat) and all(flat)
    return out


def aggregate_seed_runs(runs: list[dict], key_path: list[str]) -> dict:
    # Collect leaf metric dicts that contain auroc/mean across seeds, producing seed_mean_ci trees.
    def rec(nodes):
        if not nodes:
            return None
        if all(isinstance(n, dict) and ("auroc" in n or "mean" in n or "mean_within_task_auroc" in n or "macro_per_instance_auroc" in n) for n in nodes):
            field = "auroc" if "auroc" in nodes[0] else ("mean" if "mean" in nodes[0] else ("mean_within_task_auroc" if "mean_within_task_auroc" in nodes[0] else "macro_per_instance_auroc"))
            stats = seed_mean_ci([n.get(field) for n in nodes])
            stats["field"] = field
            return stats
        if all(isinstance(n, dict) for n in nodes):
            keys = set()
            for n in nodes:
                keys |= set(n)
            return {k: rec([n.get(k) for n in nodes if isinstance(n, dict)]) for k in sorted(keys)}
        if all((isinstance(n, (int, float)) and not isinstance(n, bool)) or n is None for n in nodes):
            return seed_mean_ci([None if n is None else float(n) for n in nodes])
        return nodes[0]

    return rec(runs)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _backup_file_atomic(src: Path, backup_dir: Path | None) -> None:
    if backup_dir is None or not src.exists():
        return
    backup_dir.mkdir(parents=True, exist_ok=True)
    dst = backup_dir / src.name
    tmp = backup_dir / (src.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _load_valid_checkpoint(
    name: str,
    ckpt_dir: Path,
    backup_dir: Path | None,
    expected_meta: dict[str, Any],
) -> dict | None:
    candidates = [ckpt_dir / name]
    if backup_dir is not None and backup_dir != ckpt_dir:
        candidates.append(backup_dir / name)
    for path in candidates:
        if not path.exists():
            continue
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            meta = obj.get("meta") or {}
            if all(meta.get(k) == v for k, v in expected_meta.items()):
                return obj
        except Exception:
            continue
    return None


def run_one_seed(
    pack: PackData,
    seed: int,
    device: torch.device,
    dry_run: bool,
    n_boot: int,
    arm3_cache: dict[str, dict],
    ckpt_dir: Path | None = None,
    drive_backup_dir: Path | None = None,
    ckpt_base_meta: dict[str, Any] | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    epochs_sup = 1 if dry_run else 8
    epochs_pre = 1 if dry_run else 6
    batch = 16 if dry_run else 64
    seed_out: dict[str, Any] = {"seed": seed, "budgets": {}}

    # Arm 5 pretrain once per seed on 100% unlabeled train
    print(f"[seed {seed}] Arm 5 JEPA pretrain", flush=True)
    model_a5 = pretrain_arm5_task_a(pack, device, epochs_pre, batch, seed)
    model_b5 = pretrain_arm5_task_b(pack, device, epochs_pre, batch, seed)

    for budget_name, budget_col, _ in BUDGETS:
        counts_a = pack.train_budget_counts_a(budget_col)
        counts_b = {f"t{t}": pack.train_budget_counts_b(t, budget_col) for t in PREFIX_TS}
        print(
            f"[seed {seed}] budget {budget_name} "
            f"(task_a labeled={counts_a['n_train_labeled']} unlabeled={counts_a['n_train_unlabeled']})",
            flush=True,
        )
        if budget_name in arm3_cache:
            print(f"[seed {seed}] budget {budget_name}: reusing deterministic cached Arm 3 fit", flush=True)
            arm3 = copy.deepcopy(arm3_cache[budget_name])
        else:
            print(f"[seed {seed}] budget {budget_name}: fitting deterministic Arm 3 once (device={device})", flush=True)
            rng_arm3 = np.random.default_rng(15)
            arm3 = fit_arm3(pack, budget_col, n_boot, rng_arm3, device=device)
            arm3_cache[budget_name] = copy.deepcopy(arm3)
            if not dry_run and ckpt_dir is not None and ckpt_base_meta is not None:
                arm3_ckpt = ckpt_dir / "checkpoint_arm3.json"
                _write_json_atomic(arm3_ckpt, {"meta": ckpt_base_meta, "budgets": arm3_cache})
                _backup_file_atomic(arm3_ckpt, drive_backup_dir)
        arm4_a = train_arm4_task_a(pack, budget_col, device, epochs_sup, batch, seed)
        arm4_b = train_arm4_task_b(pack, budget_col, device, epochs_sup, batch, seed)
        # clone pretrained weights for this budget
        a5 = TaskAModel(pack.dim * 2 + pack.numeric_a.shape[1], pack.dim).to(device)
        b5 = TaskBModel(pack.dim * 2 + 3).to(device)
        a5.load_state_dict(model_a5.state_dict())
        b5.load_state_dict(model_b5.state_dict())
        frozen_a = frozen_probe_eval_task_a(a5, pack, budget_col, device, n_boot, rng)
        frozen_b = frozen_probe_eval_task_b(b5, pack, budget_col, device, n_boot, rng)
        a5 = finetune_arm5_task_a(a5, pack, budget_col, device, epochs_sup, batch, seed)
        b5 = finetune_arm5_task_b(b5, pack, budget_col, device, epochs_sup, batch, seed)
        task_b_eval_a5 = neural_eval_task_b(b5, pack, device, n_boot, rng)
        task_b_eval_a5["frozen_z_probe"] = frozen_b
        seed_out["budgets"][budget_name] = {
            "n_train_labeled": counts_a["n_train_labeled"],
            "n_train_unlabeled": counts_a["n_train_unlabeled"],
            "train_budget_counts": {"task_a": counts_a, "task_b": counts_b},
            "arm3": arm3,
            "arm4": {
                "n_train_labeled": counts_a["n_train_labeled"],
                "n_train_unlabeled": counts_a["n_train_unlabeled"],
                "task_a": neural_eval_task_a(arm4_a, pack, device, n_boot, rng),
                "task_b": neural_eval_task_b(arm4_b, pack, device, n_boot, rng),
                "repr": representation_stats(arm4_a, arm4_b, pack, device),
            },
            "arm5": {
                "n_train_labeled": counts_a["n_train_labeled"],
                "n_train_unlabeled": counts_a["n_train_unlabeled"],
                "task_a": neural_eval_task_a(a5, pack, device, n_boot, rng, frozen_probe=frozen_a),
                "task_b": task_b_eval_a5,
                "repr": representation_stats(a5, b5, pack, device),
                "frozen_z_probe": {
                    "paper": "arXiv:2612.26987",
                    "task_a": frozen_a,
                    "task_b": frozen_b,
                },
            },
        }
    return seed_out


def schema_check(report: dict) -> None:
    required = ["artifact", "experiment", "step", "execution", "arms", "aggregate", "falsification"]
    for key in required:
        if key not in report:
            raise AssertionError(f"results JSON missing {key}")
    if report["step"] != "2B":
        raise AssertionError("step must be 2B")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack-dir", type=Path, default=Path("data/exp15_step2_pack"))
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--drive-backup-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS_DEFAULT))
    parser.add_argument("--n-boot", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-rows", type=int, default=192)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    pack_dir = args.pack_dir
    cache_dir = args.cache_dir or (pack_dir / "step2b" / "cache")
    out_json = args.out_json or (
        pack_dir / "step2b" / "outputs" / ("dry_run_results.json" if args.dry_run else "exp15_step2b_results.json")
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.checkpoint_dir or out_json.parent
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    drive_backup_dir = args.drive_backup_dir
    device = device_of(force_cpu=args.cpu or args.dry_run)
    n_boot = int(args.n_boot) if args.n_boot is not None else (32 if args.dry_run else 1000)
    seeds = args.seeds[:1] if args.dry_run else args.seeds

    t0 = time.time()
    pack = PackData(pack_dir, cache_dir, dry_run=args.dry_run, max_rows=args.max_rows)
    ckpt_base_meta = {
        "dry_run": bool(args.dry_run),
        "n_boot": n_boot,
        "n_task_a_rows": int(len(pack.patches)),
        "n_task_b_rows": int(len(pack.traj)),
    }

    arm3_cache: dict[str, dict] = {}
    if args.resume and not args.dry_run:
        saved_arm3 = _load_valid_checkpoint("checkpoint_arm3.json", ckpt_dir, drive_backup_dir, ckpt_base_meta)
        if saved_arm3 is not None and isinstance(saved_arm3.get("budgets"), dict):
            arm3_cache = saved_arm3["budgets"]
            print(f"[resume] loaded Arm 3 cache budgets={sorted(arm3_cache.keys())}", flush=True)

    seed_runs = []
    for seed in seeds:
        if args.resume and not args.dry_run:
            seed_meta = dict(ckpt_base_meta)
            seed_meta["seed"] = int(seed)
            saved_seed = _load_valid_checkpoint(f"checkpoint_seed_{seed}.json", ckpt_dir, drive_backup_dir, seed_meta)
            if saved_seed is not None and isinstance(saved_seed.get("result"), dict):
                print(f"[resume] loaded completed checkpoint_seed_{seed}.json", flush=True)
                seed_runs.append(saved_seed["result"])
                continue
        s_out = run_one_seed(
            pack,
            seed,
            device,
            args.dry_run,
            n_boot,
            arm3_cache=arm3_cache,
            ckpt_dir=ckpt_dir,
            drive_backup_dir=drive_backup_dir,
            ckpt_base_meta=ckpt_base_meta,
        )
        seed_runs.append(s_out)
        if not args.dry_run:
            seed_meta = dict(ckpt_base_meta)
            seed_meta["seed"] = int(seed)
            ckpt_path = ckpt_dir / f"checkpoint_seed_{seed}.json"
            _write_json_atomic(ckpt_path, {"meta": seed_meta, "result": s_out})
            _backup_file_atomic(ckpt_path, drive_backup_dir)
            print(f"[checkpoint] saved {ckpt_path.name}", flush=True)

    # Aggregate 100% budget as primary Arm 5 readout; keep per-budget tables too.
    aggregate = {"arm3_by_budget": {}, "arm4_by_budget": {}, "arm5_by_budget": {}}
    for budget_name, _, _ in BUDGETS:
        aggregate["arm3_by_budget"][budget_name] = aggregate_seed_runs([r["budgets"][budget_name]["arm3"] for r in seed_runs], [])
        aggregate["arm4_by_budget"][budget_name] = aggregate_seed_runs([r["budgets"][budget_name]["arm4"] for r in seed_runs], [])
        aggregate["arm5_by_budget"][budget_name] = aggregate_seed_runs([r["budgets"][budget_name]["arm5"] for r in seed_runs], [])
    aggregate["arm3"] = aggregate["arm3_by_budget"]["100pct"]
    aggregate["arm4"] = aggregate["arm4_by_budget"]["100pct"]
    aggregate["arm5"] = aggregate["arm5_by_budget"]["100pct"]

    report = {
        "artifact": out_json.name,
        "experiment": "exp15-Neural",
        "step": "2B",
        "execution": {
            "dry_run": bool(args.dry_run),
            "device": str(device),
            "cpu_only": device.type == "cpu",
            "gpu_training": device.type == "cuda" and not args.dry_run,
            "seeds": seeds,
            "n_boot": n_boot,
            "pack_dir": str(pack_dir),
            "cache_dir": str(cache_dir),
            "n_task_a_rows": int(len(pack.patches)),
            "n_task_b_rows": int(len(pack.traj)),
            "n_nebius_test_qualifying_instances": int(
                pack.patches.loc[pack.split_mask_a("nebius_test_qualifying"), "instance_id"].nunique()
            ),
            "n_nebius_test_qualifying_instances_manifest": int(pack.n_nebius_test_qualifying_manifest),
            "train_budgets": pack.all_train_budget_counts(),
            "elapsed_sec": None,
        },
        "invariants": {
            "total_steps_in_task_a_features": False,
            "total_steps_in_task_b_features": False,
            "repo_disjoint": True,
            "projector_layernorm": False,
            "param_budget": PARAM_BUDGET,
        },
        "arms": seed_runs,
        "aggregate": aggregate,
        "falsification": {},
        "step2a_baselines_artifact": "exp15_step2a_baselines.json",
    }
    report["falsification"] = falsify(report, pack.baselines)
    report["execution"]["elapsed_sec"] = round(time.time() - t0, 2)
    schema_check(report)
    _write_json_atomic(out_json, report)
    _backup_file_atomic(out_json, drive_backup_dir)
    print(f"Wrote {out_json}", flush=True)
    print(json.dumps({"overall_pass": report["falsification"]["overall_pass"], "n_pass": report["falsification"]["n_pass"], "n_checks": report["falsification"]["n_checks"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
