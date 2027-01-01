#!/usr/bin/env python3
"""exp15-Neural Step 2B Task B Dynamics Pivot.

Standalone Task-B-only runner reusing the cached frozen Qwen2.5-Coder-1.5B
embeddings (zero re-extraction). Implements the 5 diagnosed Task B fixes:
  1. Train-only zero-leakage standardization (step, issue, prefix numeric).
  2. Non-saturating causal encoder (Linear->LN->GELU->Drop->2-layer GRU->LN)
     with unnormalized linear projector (no LayerNorm, no L2-norm),
     trajectory summary [z_last, z_mean, z_last - z_0], and dedicated numeric branch.
  3. Step-only ActionEncoder + per-timestep symmetric InfoNCE IDM (prevents
     a -> 0 trivial collapse and cannot cheat via t or issue_emb) + 1/2-step
     stop-grad forward JEPA + normalized Epps-Pulley SIGReg + exact SADL.
  4. Per-horizon supervised training (t in {8, 12, 16}), mild pos_weight,
     CosineAnnealingLR, grad clipping, nebius_val checkpoint selection,
     and clean resolve_head-only scoring (value_head logged separately).
  5. Expanded Arm 3 C-grid (1e-4..10.0) on GPU L-BFGS, cached across seeds.

Does NOT overwrite any v1 Step 2B artifact.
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
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

_STEP2B_DIR = str(Path(__file__).resolve().parent)
if _STEP2B_DIR not in sys.path:
    sys.path.insert(0, _STEP2B_DIR)

from extract_frozen_llm_features import select_dry_run_slice  # noqa: E402
from run_exp15_step2b import (  # noqa: E402
    ACTION_DIM,
    BUDGETS,
    EVAL_SPLITS,
    FORBIDDEN_COLS,
    HIDDEN_DIM,
    LATENT_DIM,
    MARGIN_DEFAULT,
    MAX_STEPS,
    PARAM_BUDGET,
    PREFIX_READ_COLS,
    PREFIX_TS,
    SEEDS_DEFAULT,
    TRAJ_READ_COLS,
    USER_FLOORS,
    GPULogisticRegression,
    InverseDynamics,
    ResidualPredictor,
    UnnormalizedProjector,
    _df_prefix_numeric,
    _map_traj_rows,
    aggregate_seed_runs,
    assert_feature_matrix_clean,
    assert_param_budget,
    assert_projector_unnormalized,
    auroc_safe,
    bootstrap_task_auroc,
    count_trainable,
    device_of,
    effective_rank,
    exact_epps_pulley_sigreg,
    exact_sadl_loss,
    expectile_loss,
    iterate_minibatches,
    load_json,
    prefix_features,
    projector_has_layernorm,
    require_valid_train_mask,
    seed_mean_ci,
    set_seed,
    verdict,
)

PIVOT_FORBIDDEN_COLS = tuple(sorted(set(FORBIDDEN_COLS) | {"prefix_len", "valid_patch"}))
EXPANDED_CS = (1e-4, 1e-3, 1e-2, 0.1, 0.3, 1.0, 3.0, 10.0)
IDM_TAU = 0.1
N_REG_MAX = 512
Z_CLIP = 10.0
STD_MIN = 1e-4


def assert_pivot_features_clean(name: str, columns: list[str]) -> None:
    assert_feature_matrix_clean(name, columns)
    for col in columns:
        if col in PIVOT_FORBIDDEN_COLS:
            raise AssertionError(f"{name} feature matrix contains forbidden column {col}")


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


def _issue_lookup(instance_ids: pd.Series, issue_ids: np.ndarray, issue_emb: np.ndarray) -> np.ndarray:
    index = {str(k): i for i, k in enumerate(issue_ids)}
    dim = int(issue_emb.shape[-1])
    rows = []
    for iid in instance_ids.astype(str):
        i = index.get(iid)
        rows.append(np.zeros(dim, dtype=np.float32) if i is None else issue_emb[i].astype(np.float32))
    return np.stack(rows, axis=0)


# ---------------------------------------------------------------------------
# Task-B-Only Pack Data & Train-Only Zero-Leakage Standardizer
# ---------------------------------------------------------------------------

class TaskBPackData:
    def __init__(self, pack_dir: Path, cache_dir: Path, dry_run: bool, max_rows: int = 192):
        self.pack_dir = pack_dir
        self.cache_dir = cache_dir
        self.dry_run = dry_run
        data = pack_dir / "data"
        self.manifest = load_json(pack_dir / "split_manifest.json")
        self.baselines = load_json(pack_dir / "exp15_step2a_baselines.json")
        traj = pd.read_parquet(data / "trajectory_prefixes.parquet", columns=TRAJ_READ_COLS)

        if dry_run:
            cache_b = cache_dir / "task_b_step_emb.npz"
            if cache_b.exists():
                b_npz_ids = np.load(cache_b, allow_pickle=True)["attempt_id"].astype(str)
                b_ids = set(b_npz_ids)
                traj = traj[traj["attempt_id"].astype(str).isin(b_ids)].copy()
            else:
                patches = pd.read_parquet(
                    data / "patch_test_outcomes.parquet",
                    columns=["split", "instance_id", "attempt_id", "target"],
                )
                _, traj = select_dry_run_slice(pack_dir, patches, traj, max_rows=max_rows)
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
        if meta.get("total_steps_in_task_b_features") is not False:
            raise AssertionError("feature_cache_meta indicates total_steps leaked into Task B features")
        if meta.get("causal_truncation") is not True:
            raise AssertionError("feature_cache_meta indicates causal_truncation is not True")
        if not dry_run and meta.get("synthetic") is not False:
            raise AssertionError("Non-dry run requires real (non-synthetic) LLM embeddings")

        iss = np.load(cache_dir / "task_a_issue_emb.npz", allow_pickle=True)
        self.issue_emb_b = _issue_lookup(self.traj["instance_id"], iss["instance_id"], iss["emb"])
        self.dim = int(self.issue_emb_b.shape[1])

        b = np.load(cache_dir / "task_b_step_emb.npz", allow_pickle=True)
        b_ids = b["attempt_id"].astype(str)
        b_emb = b["emb"]
        b_mask = b["mask"]
        traj_ids = self.traj["attempt_id"].astype(str).to_numpy()
        if len(b_ids) == len(traj_ids) and np.array_equal(b_ids, traj_ids):
            self.step_emb = b_emb.astype(np.float16, copy=False)
            self.step_mask = b_mask.astype(np.uint8, copy=False)
        else:
            b_index = {str(x): i for i, x in enumerate(b_ids.tolist())}
            aligned_emb = np.zeros((len(self.traj), MAX_STEPS, self.dim), dtype=np.float16)
            aligned_mask = np.zeros((len(self.traj), MAX_STEPS), dtype=np.uint8)
            for row_i, attempt in enumerate(traj_ids):
                src_i = b_index.get(attempt)
                if src_i is not None:
                    aligned_emb[row_i] = b_emb[src_i].astype(np.float16, copy=False)
                    aligned_mask[row_i] = b_mask[src_i].astype(np.uint8, copy=False)
            self.step_emb = aligned_emb
            self.step_mask = aligned_mask
        del b_emb, b_mask, b

        self._mask_sets_b = {
            "label_mask_10pct": set(self.manifest["nebius_train"]["label_masks"]["instance_ids_10pct"]),
            "label_mask_25pct": set(self.manifest["nebius_train"]["label_masks"]["instance_ids_25pct"]),
        }
        self._assert_splits()
        self._assert_no_forbidden_features()
        self._assert_label_budgets()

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

    def _assert_no_forbidden_features(self) -> None:
        assert_pivot_features_clean(
            "task_b_pivot_inputs",
            ["step_emb", "issue_emb", "n_error_steps", "n_test_steps", "log_churn"],
        )

    def _assert_label_budgets(self) -> None:
        for t in PREFIX_TS:
            counts_b = {name: self.train_budget_counts_b(t, col) for name, col, _ in BUDGETS}
            b10 = counts_b["10pct"]["n_train_labeled"]
            b25 = counts_b["25pct"]["n_train_labeled"]
            b100 = counts_b["100pct"]["n_train_labeled"]
            if not (b10 < b25 < b100):
                raise AssertionError(
                    f"Task B t{t} labeled train counts must strictly increase: 10pct={b10}, 25pct={b25}, 100pct={b100}"
                )
            for name, c in counts_b.items():
                if c["n_train_labeled_pos"] < 1 or c["n_train_labeled_neg"] < 1:
                    raise AssertionError(f"Task B t{t} budget {name} lacks both classes: {c}")

    def labeled_train_b(self, dfp: pd.DataFrame, budget_col: str) -> np.ndarray:
        base = (dfp["split"].astype(str) == "nebius_train").to_numpy()
        if budget_col == "label_mask_100pct":
            return base
        if budget_col not in self._mask_sets_b:
            raise AssertionError(f"Unknown Task B budget column {budget_col!r}")
        return base & dfp["instance_id"].astype(str).isin(self._mask_sets_b[budget_col]).to_numpy()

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
            tb = {f"t{t}": self.train_budget_counts_b(t, col) for t in PREFIX_TS}
            out[name] = {
                "n_train_labeled": tb["t16"]["n_train_labeled"],
                "n_train_unlabeled": tb["t16"]["n_train_unlabeled"],
                "task_b": tb,
            }
        return out


class TaskBStandardizer:
    """Train-only chunked float64 standardizer with GPU tensor caching."""

    def __init__(
        self,
        step_mean: np.ndarray,
        step_std: np.ndarray,
        issue_mean: np.ndarray,
        issue_std: np.ndarray,
        num_mean: dict[int, np.ndarray],
        num_std: dict[int, np.ndarray],
    ):
        self.step_mean = step_mean.astype(np.float32)
        self.step_std = np.maximum(step_std.astype(np.float32), STD_MIN)
        self.issue_mean = issue_mean.astype(np.float32)
        self.issue_std = np.maximum(issue_std.astype(np.float32), STD_MIN)
        self.num_mean = {int(t): v.astype(np.float32) for t, v in num_mean.items()}
        self.num_std = {int(t): np.maximum(v.astype(np.float32), STD_MIN) for t, v in num_std.items()}
        self._gpu_cache: dict[str, dict[str, Any]] = {}

    @classmethod
    def fit(cls, pack: TaskBPackData, chunk_size: int = 2048) -> "TaskBStandardizer":
        tr_mask = (pack.traj["split"].astype(str) == "nebius_train").to_numpy()
        tr_idx = np.where(tr_mask)[0]
        if len(tr_idx) == 0:
            raise ValueError("TaskBStandardizer.fit: no nebius_train rows found")
        d = pack.dim

        s1 = np.zeros(d, dtype=np.float64)
        s2 = np.zeros(d, dtype=np.float64)
        n_steps = 0
        for start in range(0, len(tr_idx), chunk_size):
            rows = tr_idx[start : start + chunk_size]
            emb_c = pack.step_emb[rows]
            msk_c = pack.step_mask[rows] > 0
            if not np.any(msk_c):
                continue
            active = emb_c[msk_c].astype(np.float64, copy=False)
            s1 += active.sum(axis=0)
            s2 += (active * active).sum(axis=0)
            n_steps += int(active.shape[0])
        if n_steps == 0:
            raise ValueError("TaskBStandardizer.fit: no active steps in nebius_train")
        step_mean = s1 / float(n_steps)
        step_var = np.maximum(s2 / float(n_steps) - step_mean * step_mean, 0.0)
        step_std = np.maximum(np.sqrt(step_var), STD_MIN)

        iss_tr = pack.issue_emb_b[tr_idx].astype(np.float64, copy=False)
        issue_mean = iss_tr.mean(axis=0)
        issue_std = np.maximum(iss_tr.std(axis=0), STD_MIN)

        num_mean: dict[int, np.ndarray] = {}
        num_std: dict[int, np.ndarray] = {}
        for t in PREFIX_TS:
            dfp = pack.prefixes[t]
            mt = (dfp["split"].astype(str) == "nebius_train").to_numpy()
            if not np.any(mt):
                raise ValueError(f"TaskBStandardizer.fit: no nebius_train rows for t{t}")
            nf = _df_prefix_numeric(dfp.loc[mt]).astype(np.float64, copy=False)
            num_mean[t] = nf.mean(axis=0)
            num_std[t] = np.maximum(nf.std(axis=0), STD_MIN)

        return cls(
            step_mean=step_mean,
            step_std=step_std,
            issue_mean=issue_mean,
            issue_std=issue_std,
            num_mean=num_mean,
            num_std=num_std,
        )

    def _on(self, device: torch.device) -> dict[str, Any]:
        key = str(device)
        cached = self._gpu_cache.get(key)
        if cached is None:
            cached = {
                "step_mean": torch.tensor(self.step_mean, dtype=torch.float32, device=device),
                "step_std": torch.tensor(self.step_std, dtype=torch.float32, device=device),
                "issue_mean": torch.tensor(self.issue_mean, dtype=torch.float32, device=device),
                "issue_std": torch.tensor(self.issue_std, dtype=torch.float32, device=device),
                "num_mean": {t: torch.tensor(v, dtype=torch.float32, device=device) for t, v in self.num_mean.items()},
                "num_std": {t: torch.tensor(v, dtype=torch.float32, device=device) for t, v in self.num_std.items()},
            }
            self._gpu_cache[key] = cached
        return cached

    def normalize_batch(
        self,
        step_raw: torch.Tensor,
        issue_raw: torch.Tensor,
        mask: torch.Tensor,
        num_raw: torch.Tensor,
        t_horizon: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        st = self._on(step_raw.device)
        step_n = ((step_raw - st["step_mean"]) / st["step_std"]).clamp(-Z_CLIP, Z_CLIP)
        step_n = step_n * mask.unsqueeze(-1)
        issue_n = ((issue_raw - st["issue_mean"]) / st["issue_std"]).clamp(-Z_CLIP, Z_CLIP)
        num_n = ((num_raw - st["num_mean"][t_horizon]) / st["num_std"][t_horizon]).clamp(-Z_CLIP, Z_CLIP)
        return step_n, issue_n, num_n


def task_b_batch_tensors(
    pack: TaskBPackData,
    std: TaskBStandardizer,
    traj_rows: np.ndarray,
    num_feats: np.ndarray,
    targets: np.ndarray,
    t_horizon: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build GPU-standardized (step_norm, issue_norm, mask, num_norm, y) truncated at t_horizon."""
    b = len(traj_rows)
    t_eff = min(int(t_horizon), MAX_STEPS)
    if b == 0:
        return (
            torch.zeros((0, MAX_STEPS, pack.dim), dtype=torch.float32, device=device),
            torch.zeros((0, pack.dim), dtype=torch.float32, device=device),
            torch.zeros((0, MAX_STEPS), dtype=torch.float32, device=device),
            torch.zeros((0, 3), dtype=torch.float32, device=device),
            torch.zeros(0, dtype=torch.long, device=device),
        )
    valid = traj_rows >= 0
    safe_rows = np.where(valid, traj_rows, 0)
    steps_np = pack.step_emb[safe_rows, :t_eff]
    mask_np = pack.step_mask[safe_rows, :t_eff].astype(np.float32, copy=True)
    mask_np *= valid[:, None]
    issue_np = np.where(valid[:, None], pack.issue_emb_b[safe_rows], 0.0).astype(np.float32, copy=False)

    step_raw = torch.zeros((b, MAX_STEPS, pack.dim), dtype=torch.float32, device=device)
    step_raw[:, :t_eff] = torch.tensor(steps_np, dtype=torch.float32, device=device)
    mask_t = torch.zeros((b, MAX_STEPS), dtype=torch.float32, device=device)
    mask_t[:, :t_eff] = torch.tensor(mask_np, dtype=torch.float32, device=device)
    issue_raw = torch.tensor(issue_np, dtype=torch.float32, device=device)
    num_raw = torch.tensor(num_feats.astype(np.float32, copy=False), dtype=torch.float32, device=device)
    y_t = torch.tensor(np.asarray(targets, dtype=np.int64), dtype=torch.long, device=device)

    step_n, issue_n, num_n = std.normalize_batch(step_raw, issue_raw, mask_t, num_raw, int(t_horizon))
    return step_n, issue_n, mask_t, num_n, y_t


# ---------------------------------------------------------------------------
# Non-Saturating Causal Architecture (<= 2M params, unnormalized projector)
# ---------------------------------------------------------------------------

class StepActionEncoder(nn.Module):
    """Step-only action encoder (NEVER receives issue_emb or timestep index)."""

    def __init__(self, step_dim: int, hidden: int = 128, out_dim: int = ACTION_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(step_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, step_emb: torch.Tensor) -> torch.Tensor:
        return self.net(step_emb)


class TaskBPivotModel(nn.Module):
    def __init__(self, step_dim: int, hidden: int = HIDDEN_DIM, latent_dim: int = LATENT_DIM, action_dim: int = ACTION_DIM, dropout: float = 0.1):
        super().__init__()
        self.step_dim = int(step_dim)
        self.step_proj = nn.Linear(step_dim * 2, hidden)
        self.step_ln = nn.LayerNorm(hidden)
        self.step_drop = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.encoder_ln = nn.LayerNorm(hidden)
        self.projector = UnnormalizedProjector(hidden, latent_dim)
        self.action_encoder = StepActionEncoder(step_dim, hidden=128, out_dim=action_dim)
        self.predictor = ResidualPredictor(latent_dim, action_dim)
        self.idm = InverseDynamics(latent_dim, action_dim)
        self.num_proj = nn.Sequential(nn.Linear(3, 32), nn.GELU())
        self.resolve_head = nn.Linear(latent_dim * 3 + 32, 1)
        self.value_head = nn.Sequential(nn.Linear(latent_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def encode_prefix(
        self, step_norm: torch.Tensor, issue_norm: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, _ = step_norm.shape
        issue_exp = issue_norm.unsqueeze(1).expand(-1, t_len, -1)
        x_in = torch.cat([step_norm, issue_exp], dim=-1)
        h_in = self.step_drop(F.gelu(self.step_ln(self.step_proj(x_in)))) * mask.unsqueeze(-1)
        h_seq, _ = self.gru(h_in)
        h_seq = self.encoder_ln(h_seq)
        z_seq = self.projector(h_seq)
        z_feat, z_last = self.pool_z(z_seq, mask)
        return h_seq, z_seq, z_feat, z_last

    @staticmethod
    def pool_z(z_seq: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = z_seq.size(0)
        b_idx = torch.arange(b, device=z_seq.device)
        has_any = mask.sum(dim=1) > 0.5
        lengths = mask.sum(dim=1).clamp(min=1.0).long() - 1
        z_last = z_seq[b_idx, lengths] * has_any.unsqueeze(-1).float()
        m = mask.unsqueeze(-1).float()
        z_mean = (z_seq * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        z_first = z_seq[:, 0] * has_any.unsqueeze(-1).float()
        z_delta = z_last - z_first
        return torch.cat([z_last, z_mean, z_delta], dim=-1), z_last

    def resolve_logits(self, z_feat: torch.Tensor, num_norm: torch.Tensor) -> torch.Tensor:
        nf = self.num_proj(num_norm)
        return self.resolve_head(torch.cat([z_feat, nf], dim=-1)).view(-1)


# ---------------------------------------------------------------------------
# Contrastive InfoNCE IDM + 1/2-Step JEPA + Normalized SIGReg / Exact SADL
# ---------------------------------------------------------------------------

def jepa_pivot_loss(
    model: TaskBPivotModel,
    step_norm: torch.Tensor,
    issue_norm: torch.Tensor,
    mask: torch.Tensor,
    targets: torch.Tensor | None = None,
    use_iql: bool = False,
    tau: float = IDM_TAU,
    return_parts: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    h_seq, z_seq, z_feat, z_last = model.encode_prefix(step_norm, issue_norm, mask)
    b, t_len, d_step = step_norm.shape
    a_seq = model.action_encoder(step_norm.reshape(b * t_len, d_step)).view(b, t_len, -1)

    pred1_losses = []
    pred2_losses = []
    idm_losses = []
    iql_losses = []
    h_list = []
    z_list = []
    r_list = []
    a_list = []

    for t in range(t_len - 1):
        valid = (mask[:, t] > 0.5) & (mask[:, t + 1] > 0.5)
        n_v = int(valid.sum().item())
        if n_v < 1:
            continue
        z_t = z_seq[:, t][valid]
        z_n = z_seq[:, t + 1][valid]
        h_t = h_seq[:, t][valid]
        a_t = a_seq[:, t][valid]
        a_n = a_seq[:, t + 1][valid]  # un-detached transition step t+1, step-only

        z_hat_1 = model.predictor(z_t, a_t)
        pred1_losses.append(F.mse_loss(z_hat_1, z_n.detach()))

        if t + 2 < t_len:
            valid2 = valid & (mask[:, t + 2] > 0.5)
            if int(valid2.sum().item()) >= 1:
                sub = mask[:, t + 2][valid] > 0.5
                z_hat_2 = model.predictor(z_hat_1[sub], a_n[sub])
                z_n2 = z_seq[:, t + 2][valid2]
                pred2_losses.append(F.mse_loss(z_hat_2, z_n2.detach()))

        if n_v >= 4:
            a_hat = model.idm(z_t, z_n)
            u = F.normalize(a_hat, dim=-1)
            v = F.normalize(a_n, dim=-1)
            logits = (u @ v.T) / tau
            labels = torch.arange(n_v, device=step_norm.device)
            l_idm_t = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            idm_losses.append(l_idm_t)

        if use_iql and targets is not None:
            v_t = model.value_head(z_t).view(-1)
            with torch.no_grad():
                v_n = model.value_head(z_n).view(-1)
                if t + 2 < t_len:
                    next_is_last = mask[:, t + 2][valid] < 0.5
                else:
                    next_is_last = torch.ones_like(v_t, dtype=torch.bool)
                rew = torch.where(next_is_last, targets[valid].float(), torch.zeros_like(v_t))
                target = rew + 0.98 * v_n * (~next_is_last).float()
            iql_losses.append(expectile_loss(target - v_t, tau=0.7))

        h_list.append(h_t)
        z_list.append(z_t)
        r_list.append(z_n - z_t)
        a_list.append(a_n)

    if not z_list:
        zero = model.resolve_head.weight.sum() * 0.0 + z_last.sum() * 0.0 + z_feat.sum() * 0.0
        if return_parts:
            return zero, {"l_pred": 0.0, "l_idm": 0.0, "l_reg": 0.0, "l_iql": 0.0}
        return zero

    l_pred = torch.stack(pred1_losses).mean()
    if pred2_losses:
        l_pred = l_pred + 0.5 * torch.stack(pred2_losses).mean()
    l_idm = torch.stack(idm_losses).mean() if idm_losses else (z_last.sum() * 0.0)

    H_all = torch.cat(h_list, dim=0)
    Z_all = torch.cat(z_list, dim=0)
    R_all = torch.cat(r_list, dim=0)
    A_all = torch.cat(a_list, dim=0)
    n_tot = int(Z_all.shape[0])
    if n_tot > N_REG_MAX:
        sel = torch.randperm(n_tot, device=Z_all.device)[:N_REG_MAX]
        H_sub, Z_sub, R_sub, A_sub = H_all[sel], Z_all[sel], R_all[sel], A_all[sel]
    else:
        H_sub, Z_sub, R_sub, A_sub = H_all, Z_all, R_all, A_all

    if Z_sub.shape[0] >= 8:
        d_z, d0_z = exact_epps_pulley_sigreg(Z_sub)
        d_r, d0_r = exact_epps_pulley_sigreg(R_sub)
        d_a, d0_a = exact_epps_pulley_sigreg(A_sub)
        d0_z_t = torch.as_tensor(d0_z, device=Z_sub.device, dtype=torch.float32).clamp(min=1e-6)
        d0_r_t = torch.as_tensor(d0_r, device=R_sub.device, dtype=torch.float32).clamp(min=1e-6)
        d0_a_t = torch.as_tensor(d0_a, device=A_sub.device, dtype=torch.float32).clamp(min=1e-6)
        s_loss, _ = exact_sadl_loss(H_sub, Z_sub, d_z, d0_z_t)
        l_reg = (d_z / d0_z_t) + (d_r / d0_r_t) + 0.5 * (d_a / d0_a_t) + 0.5 * s_loss
    else:
        l_reg = z_last.sum() * 0.0

    l_iql = torch.stack(iql_losses).mean() if iql_losses else (z_last.sum() * 0.0)
    total = l_pred + 0.5 * l_idm + 1.0 * l_reg + (0.15 * l_iql if use_iql else 0.0)
    if return_parts:
        return total, {
            "l_pred": float(l_pred.detach().item()),
            "l_idm": float(l_idm.detach().item()),
            "l_reg": float(l_reg.detach().item()),
            "l_iql": float(l_iql.detach().item()),
        }
    return total


# ---------------------------------------------------------------------------
# Diagnostics: Held-Out IDM Retrieval & Effective Ranks
# ---------------------------------------------------------------------------

def _eval_traj_rows(pack: TaskBPackData, max_n: int = 256) -> tuple[np.ndarray, str]:
    val_idx = np.where((pack.traj["split"].astype(str) == "nebius_val").to_numpy())[0]
    if len(val_idx) >= 4:
        return val_idx[:max_n].astype(np.int32), "nebius_val"
    return np.arange(min(max_n, len(pack.traj)), dtype=np.int32), "fallback_any"


@torch.no_grad()
def idm_and_repr_stats(
    model: TaskBPivotModel,
    pack: TaskBPackData,
    std: TaskBStandardizer,
    device: torch.device,
    max_n: int = 256,
) -> dict[str, Any]:
    model.eval()
    rows, eval_split = _eval_traj_rows(pack, max_n=max_n)
    n_sel = len(rows)
    step_n, issue_n, mask_t, _, _ = task_b_batch_tensors(
        pack,
        std,
        rows,
        np.zeros((n_sel, 3), dtype=np.float32),
        np.zeros(n_sel, dtype=np.int64),
        16,
        device,
    )
    h_seq, z_seq, _, _ = model.encode_prefix(step_n, issue_n, mask_t)
    b, t_len, d_step = step_n.shape
    a_seq = model.action_encoder(step_n.reshape(b * t_len, d_step)).view(b, t_len, -1)

    hits = 0
    total = 0
    n_valid_steps = 0
    h_list, z_list, r_list, a_list = [], [], [], []
    for t in range(MAX_STEPS - 1):
        valid = (mask_t[:, t] > 0.5) & (mask_t[:, t + 1] > 0.5)
        n_v = int(valid.sum().item())
        if n_v < 2:
            continue
        z_t = z_seq[:, t][valid]
        z_n = z_seq[:, t + 1][valid]
        a_n = a_seq[:, t + 1][valid]
        a_hat = model.idm(z_t, z_n)
        sim = F.normalize(a_hat, dim=-1) @ F.normalize(a_n, dim=-1).T
        pred = sim.argmax(dim=-1)
        truth = torch.arange(n_v, device=device)
        hits += int((pred == truth).sum().item())
        total += n_v
        n_valid_steps += 1
        h_list.append(h_seq[:, t][valid])
        z_list.append(z_t)
        r_list.append(z_n - z_t)
        a_list.append(a_n)

    acc = hits / total if total else 0.0
    rand_exact = (float(n_valid_steps) / float(total)) if total else 0.0
    H = torch.cat(h_list, dim=0) if h_list else h_seq[:, 0]
    Z = torch.cat(z_list, dim=0) if z_list else z_seq[:, 0]
    R = torch.cat(r_list, dim=0) if r_list else Z
    A = torch.cat(a_list, dim=0) if a_list else a_seq[:, 0]
    return {
        "eval_split": eval_split,
        "er_H": effective_rank(H),
        "er_Z": effective_rank(Z),
        "er_R": effective_rank(R),
        "er_A": effective_rank(A),
        "idm_retrieval": float(acc),
        "random_baseline": float(rand_exact),
        "ratio_vs_random": float(acc / max(rand_exact, 1e-12)),
        "n": int(total),
        "n_trajectories": int(n_sel),
        "n_valid_steps": int(n_valid_steps),
        "beats_random": bool(acc > rand_exact),
        "params": count_trainable(model),
    }


# ---------------------------------------------------------------------------
# Expanded Arm 3 & Frozen Z Linear Probe
# ---------------------------------------------------------------------------

def tune_logreg_expanded(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    device: torch.device | None = None,
    Cs: tuple[float, ...] = EXPANDED_CS,
) -> tuple[object, float, float]:
    ytr = np.asarray(ytr)
    yva = np.asarray(yva)
    if len(np.unique(ytr)) < 2:
        p = float(ytr.mean()) if len(ytr) else 0.5
        class _Const:
            def predict_proba(self, X):
                arr = np.full(len(X), p, dtype=np.float64)
                return np.column_stack([1.0 - arr, arr])
        return _Const(), 1.0, 0.5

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
                best_auc, best_C, best = auc, float(C), clf
        assert best is not None
        return best, best_C, float(best_auc)

    if len(np.unique(yva)) < 2:
        clf = LogisticRegression(max_iter=400, solver="lbfgs", C=1.0)
        clf.fit(Xtr, ytr)
        return clf, 1.0, 0.5
    best_C, best_auc, best = 1.0, -1.0, None
    for C in Cs:
        clf = LogisticRegression(max_iter=400, solver="lbfgs", C=C)
        clf.fit(Xtr, ytr)
        auc = auroc_safe(yva, clf.predict_proba(Xva)[:, 1]) or 0.5
        if auc > best_auc:
            best_auc, best_C, best = auc, float(C), clf
    assert best is not None
    return best, best_C, float(best_auc)


def fit_arm3_task_b(
    pack: TaskBPackData,
    budget_col: str,
    n_boot: int,
    rng: np.random.Generator,
    device: torch.device,
) -> dict[str, Any]:
    tb_counts = {f"t{t}": pack.train_budget_counts_b(t, budget_col) for t in PREFIX_TS}
    out: dict[str, Any] = {
        "arm": 3,
        "budget": budget_col,
        "n_train_labeled": tb_counts["t16"]["n_train_labeled"],
        "n_train_unlabeled": tb_counts["t16"]["n_train_unlabeled"],
        "train_budget_counts": {"task_b": tb_counts},
        "task_b": {},
    }
    for t in PREFIX_TS:
        dfp = pack.prefixes[t]
        trb = pack.labeled_train_b(dfp, budget_col)
        require_valid_train_mask(trb, dfp["target"].to_numpy(), f"pivot.arm3.task_b[t{t},{budget_col}]")
        counts_b = tb_counts[f"t{t}"]
        vab = (dfp["split"].astype(str) == "nebius_val").to_numpy()
        Xtr_b = prefix_features(pack, dfp.loc[trb], t)
        ytr_b = dfp.loc[trb, "target"].to_numpy()
        Xva_b = prefix_features(pack, dfp.loc[vab], t) if vab.any() else Xtr_b
        yva_b = dfp.loc[vab, "target"].to_numpy() if vab.any() else ytr_b
        scb = StandardScaler()
        clf_b, Cb, valb = tune_logreg_expanded(
            scb.fit_transform(Xtr_b), ytr_b, scb.transform(Xva_b), yva_b, device=device
        )
        split_metrics: dict[str, Any] = {}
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
            "tuned_C": float(Cb),
            "val_auroc": float(valb),
            "n_train_labeled": counts_b["n_train_labeled"],
            "n_train_unlabeled": counts_b["n_train_unlabeled"],
            "splits": split_metrics,
        }
    return out


# ---------------------------------------------------------------------------
# Scoring, Pretraining, Fine-Tuning & Frozen Probe
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_pivot_model(
    model: TaskBPivotModel,
    pack: TaskBPackData,
    std: TaskBStandardizer,
    df: pd.DataFrame,
    t_horizon: int,
    device: torch.device,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (resolve_probs, value_head_diag_probs). ONLY resolve_probs is used as primary score."""
    model.eval()
    if len(df) == 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty
    traj_rows = _map_traj_rows(pack, df["attempt_id"])
    num_feats = _df_prefix_numeric(df)
    targets = df["target"].to_numpy(dtype=np.int64)
    p_outs, v_outs = [], []
    for start in range(0, len(traj_rows), chunk_size):
        end = min(len(traj_rows), start + chunk_size)
        step_n, issue_n, mask_t, num_n, _ = task_b_batch_tensors(
            pack, std, traj_rows[start:end], num_feats[start:end], targets[start:end], t_horizon, device
        )
        _, _, z_feat, z_last = model.encode_prefix(step_n, issue_n, mask_t)
        p = torch.sigmoid(model.resolve_logits(z_feat, num_n))
        v = torch.sigmoid(model.value_head(z_last).view(-1))
        p_outs.append(p.cpu().numpy())
        v_outs.append(v.cpu().numpy())
    return np.concatenate(p_outs, axis=0), np.concatenate(v_outs, axis=0)


@torch.no_grad()
def extract_pivot_z(
    model: TaskBPivotModel,
    pack: TaskBPackData,
    std: TaskBStandardizer,
    df: pd.DataFrame,
    t_horizon: int,
    device: torch.device,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (z_feat [N, 384], z_last [N, 128]) with NO numeric features."""
    model.eval()
    if len(df) == 0:
        return np.zeros((0, LATENT_DIM * 3), dtype=np.float32), np.zeros((0, LATENT_DIM), dtype=np.float32)
    traj_rows = _map_traj_rows(pack, df["attempt_id"])
    num_feats = np.zeros((len(df), 3), dtype=np.float32)
    targets = df["target"].to_numpy(dtype=np.int64)
    feat_outs, last_outs = [], []
    for start in range(0, len(traj_rows), chunk_size):
        end = min(len(traj_rows), start + chunk_size)
        step_n, issue_n, mask_t, _, _ = task_b_batch_tensors(
            pack, std, traj_rows[start:end], num_feats[start:end], targets[start:end], t_horizon, device
        )
        _, _, z_feat, z_last = model.encode_prefix(step_n, issue_n, mask_t)
        feat_outs.append(z_feat.cpu().numpy().astype(np.float32))
        last_outs.append(z_last.cpu().numpy().astype(np.float32))
    return np.concatenate(feat_outs, axis=0), np.concatenate(last_outs, axis=0)


def eval_pivot_horizon(
    model: TaskBPivotModel,
    pack: TaskBPackData,
    std: TaskBStandardizer,
    t_horizon: int,
    device: torch.device,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    dfp = pack.prefixes[t_horizon]
    split_metrics: dict[str, Any] = {}
    val_diag: dict[str, Any] = {}
    for split in EVAL_SPLITS:
        ev = dfp[dfp["split"].astype(str) == split]
        if "reward_null" in ev.columns:
            ev = ev[~ev["reward_null"].astype(bool)]
        if len(ev) == 0:
            split_metrics[split] = {"auroc": None, "n_active": 0}
            val_diag[split] = None
            continue
        p_scores, v_scores = score_pivot_model(model, pack, std, ev, t_horizon, device)
        m = bootstrap_task_auroc(ev["instance_id"], ev["target"], p_scores, n_boot, rng)
        m["n_active"] = int(len(ev))
        split_metrics[split] = m
        val_diag[split] = auroc_safe(ev["target"].to_numpy(), v_scores)
    return {"splits": split_metrics, "value_head_diag": val_diag}


def frozen_probe_eval_pivot(
    model: TaskBPivotModel,
    pack: TaskBPackData,
    std: TaskBStandardizer,
    budget_col: str,
    device: torch.device,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    out: dict[str, Any] = {"paper": "arXiv:2612.26987"}
    for t in PREFIX_TS:
        dfp = pack.prefixes[t]
        tr = pack.labeled_train_b(dfp, budget_col)
        require_valid_train_mask(tr, dfp["target"].to_numpy(), f"pivot.frozen_z[t{t},{budget_col}]")
        counts = pack.train_budget_counts_b(t, budget_col)
        va = (dfp["split"].astype(str) == "nebius_val").to_numpy()

        zf_tr, zl_tr = extract_pivot_z(model, pack, std, dfp.loc[tr], t, device)
        zf_va, zl_va = extract_pivot_z(model, pack, std, dfp.loc[va], t, device) if va.any() else (zf_tr, zl_tr)
        y_tr = dfp.loc[tr, "target"].to_numpy()
        y_va = dfp.loc[va, "target"].to_numpy() if va.any() else y_tr

        sc_f = StandardScaler()
        clf_f, C_f, val_f = tune_logreg_expanded(
            sc_f.fit_transform(zf_tr), y_tr, sc_f.transform(zf_va), y_va, device=device
        )
        sc_l = StandardScaler()
        clf_l, _, _ = tune_logreg_expanded(
            sc_l.fit_transform(zl_tr), y_tr, sc_l.transform(zl_va), y_va, device=device
        )

        splits_out: dict[str, Any] = {}
        z_last_diag: dict[str, Any] = {}
        for split in EVAL_SPLITS:
            ev = dfp[dfp["split"].astype(str) == split]
            if "reward_null" in ev.columns:
                ev = ev[~ev["reward_null"].astype(bool)]
            if len(ev) == 0:
                splits_out[split] = {"auroc": None, "clears_0_70": False, "n_active": 0}
                z_last_diag[split] = None
                continue
            zf_te, zl_te = extract_pivot_z(model, pack, std, ev, t, device)
            scores_f = clf_f.predict_proba(sc_f.transform(zf_te))[:, 1]
            metrics = bootstrap_task_auroc(ev["instance_id"], ev["target"], scores_f, n_boot, rng)
            au = metrics.get("auroc")
            metrics["n_active"] = int(len(ev))
            metrics["clears_0_70"] = bool(au is not None and au >= 0.70)
            splits_out[split] = metrics

            scores_l = clf_l.predict_proba(sc_l.transform(zl_te))[:, 1]
            z_last_diag[split] = auroc_safe(ev["target"].to_numpy(), scores_l)

        out[f"t{t}"] = {
            "tuned_C": float(C_f),
            "val_auroc": float(val_f),
            "n_train_labeled": int(counts["n_train_labeled"]),
            "n_train_unlabeled": int(counts["n_train_unlabeled"]),
            "splits": splits_out,
            "frozen_z_last_only_diag": z_last_diag,
        }
    return out


def pretrain_arm5_pivot(
    pack: TaskBPackData,
    std: TaskBStandardizer,
    device: torch.device,
    epochs: int,
    batch: int,
    seed: int,
) -> tuple[TaskBPivotModel, list[dict[str, float]]]:
    set_seed(seed)
    model = TaskBPivotModel(pack.dim).to(device)
    assert_projector_unnormalized(model)
    n_params = assert_param_budget(model, "pivot_arm5_pretrain")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    tr_mask = (pack.traj["split"].astype(str) == "nebius_train").to_numpy()
    traj_rows = np.where(tr_mask)[0].astype(np.int32)
    num_zeros = np.zeros((len(traj_rows), 3), dtype=np.float32)
    targets_dummy = np.zeros(len(traj_rows), dtype=np.int64)
    rng = np.random.default_rng(seed)
    history: list[dict[str, float]] = []

    print(f"[seed {seed}] Arm 5 pretrain start (n={len(traj_rows)}, epochs={epochs}, batch={batch}, params={n_params})", flush=True)
    for ep in range(epochs):
        model.train()
        sums = {"loss": 0.0, "l_pred": 0.0, "l_idm": 0.0, "l_reg": 0.0}
        n_batches = 0
        for mb in iterate_minibatches(len(traj_rows), max(2, batch), rng):
            step_n, issue_n, mask_t, _, _ = task_b_batch_tensors(
                pack, std, traj_rows[mb], num_zeros[mb], targets_dummy[mb], 16, device
            )
            loss, parts = jepa_pivot_loss(model, step_n, issue_n, mask_t, targets=None, use_iql=False, return_parts=True)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite pretrain loss at seed={seed} epoch={ep+1}: {parts}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sums["loss"] += float(loss.detach().item())
            sums["l_pred"] += parts["l_pred"]
            sums["l_idm"] += parts["l_idm"]
            sums["l_reg"] += parts["l_reg"]
            n_batches += 1
        sched.step()
        avg = {k: round(v / max(1, n_batches), 5) for k, v in sums.items()}
        avg["epoch"] = ep + 1
        history.append(avg)
        print(
            f"  [seed {seed}] pretrain ep {ep+1}/{epochs}: loss={avg['loss']:.4f} "
            f"pred={avg['l_pred']:.4f} idm={avg['l_idm']:.4f} reg={avg['l_reg']:.4f}",
            flush=True,
        )
    return model, history


def _pos_weight_for(y_tr: np.ndarray, device: torch.device) -> torch.Tensor:
    n_pos = int((y_tr == 1).sum())
    n_neg = int((y_tr == 0).sum())
    pw = min(math.sqrt(float(n_neg) / max(float(n_pos), 1.0)), 3.0)
    return torch.tensor([pw], dtype=torch.float32, device=device)


def train_arm4_horizon(
    pack: TaskBPackData,
    std: TaskBStandardizer,
    t_horizon: int,
    budget_col: str,
    device: torch.device,
    epochs: int,
    batch: int,
    seed: int,
) -> tuple[TaskBPivotModel, float]:
    set_seed(seed + t_horizon * 13)
    model = TaskBPivotModel(pack.dim).to(device)
    assert_projector_unnormalized(model)
    assert_param_budget(model, f"pivot_arm4_t{t_horizon}")
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    dfp = pack.prefixes[t_horizon]
    tr = pack.labeled_train_b(dfp, budget_col)
    require_valid_train_mask(tr, dfp["target"].to_numpy(), f"pivot.arm4[t{t_horizon},{budget_col}]")
    df_tr = dfp.loc[tr]
    traj_rows = _map_traj_rows(pack, df_tr["attempt_id"])
    num_feats = _df_prefix_numeric(df_tr)
    targets = df_tr["target"].to_numpy(dtype=np.int64)
    pw = _pos_weight_for(targets, device)

    df_va = dfp[dfp["split"].astype(str) == "nebius_val"]
    if "reward_null" in df_va.columns:
        df_va = df_va[~df_va["reward_null"].astype(bool)]
    has_val = len(df_va) > 0 and df_va["target"].nunique() >= 2

    best_auc = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(seed + t_horizon * 17)
    for _ in range(epochs):
        model.train()
        for mb in iterate_minibatches(len(traj_rows), max(2, batch), rng):
            step_n, issue_n, mask_t, num_n, y_t = task_b_batch_tensors(
                pack, std, traj_rows[mb], num_feats[mb], targets[mb], t_horizon, device
            )
            _, _, z_feat, _ = model.encode_prefix(step_n, issue_n, mask_t)
            logits = model.resolve_logits(z_feat, num_n)
            loss = F.binary_cross_entropy_with_logits(logits, y_t.float(), pos_weight=pw)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite arm4 loss at seed={seed} t={t_horizon} budget={budget_col}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if has_val:
            vp, _ = score_pivot_model(model, pack, std, df_va, t_horizon, device)
            auc = auroc_safe(df_va["target"].to_numpy(), vp)
            if auc is not None and auc > best_auc:
                best_auc = float(auc)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, best_auc


def finetune_arm5_horizon(
    pretrained_state: dict[str, torch.Tensor],
    pack: TaskBPackData,
    std: TaskBStandardizer,
    t_horizon: int,
    budget_col: str,
    device: torch.device,
    epochs: int,
    batch: int,
    seed: int,
) -> tuple[TaskBPivotModel, float]:
    set_seed(seed + t_horizon * 31)
    model = TaskBPivotModel(pack.dim).to(device)
    model.load_state_dict({k: v.to(device) for k, v in pretrained_state.items()})
    assert_projector_unnormalized(model)
    assert_param_budget(model, f"pivot_arm5_ft_t{t_horizon}")

    head_names = ("num_proj", "resolve_head", "value_head")
    head_params = [p for n, p in model.named_parameters() if n.startswith(head_names)]
    backbone_params = [p for n, p in model.named_parameters() if not n.startswith(head_names)]
    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 2e-4},
            {"params": head_params, "lr": 1e-3},
        ],
        weight_decay=1e-3,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    dfp = pack.prefixes[t_horizon]
    tr = pack.labeled_train_b(dfp, budget_col)
    require_valid_train_mask(tr, dfp["target"].to_numpy(), f"pivot.arm5_ft[t{t_horizon},{budget_col}]")
    df_tr = dfp.loc[tr]
    traj_rows = _map_traj_rows(pack, df_tr["attempt_id"])
    num_feats = _df_prefix_numeric(df_tr)
    targets = df_tr["target"].to_numpy(dtype=np.int64)
    pw = _pos_weight_for(targets, device)

    df_va = dfp[dfp["split"].astype(str) == "nebius_val"]
    if "reward_null" in df_va.columns:
        df_va = df_va[~df_va["reward_null"].astype(bool)]
    has_val = len(df_va) > 0 and df_va["target"].nunique() >= 2

    best_auc = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(seed + t_horizon * 41)
    for _ in range(epochs):
        model.train()
        for mb in iterate_minibatches(len(traj_rows), max(2, batch), rng):
            step_n, issue_n, mask_t, num_n, y_t = task_b_batch_tensors(
                pack, std, traj_rows[mb], num_feats[mb], targets[mb], t_horizon, device
            )
            _, _, z_feat, _ = model.encode_prefix(step_n, issue_n, mask_t)
            logits = model.resolve_logits(z_feat, num_n)
            bce = F.binary_cross_entropy_with_logits(logits, y_t.float(), pos_weight=pw)
            aux = jepa_pivot_loss(model, step_n, issue_n, mask_t, targets=y_t, use_iql=True)
            loss = bce + 0.15 * aux
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite arm5 loss at seed={seed} t={t_horizon} budget={budget_col}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if has_val:
            vp, _ = score_pivot_model(model, pack, std, df_va, t_horizon, device)
            auc = auroc_safe(df_va["target"].to_numpy(), vp)
            if auc is not None and auc > best_auc:
                best_auc = float(auc)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, best_auc


# ---------------------------------------------------------------------------
# Falsification (9 Task B checks @ +0.05 + 9 frozen_z checks @ >= 0.70)
# ---------------------------------------------------------------------------

def falsify_pivot_task_b(results: dict[str, Any], baselines: dict[str, Any]) -> dict[str, Any]:
    json_floors = baselines.get("step2b_target_thresholds") or {}
    arm5 = results["aggregate"]["arm5"]
    out: dict[str, Any] = {
        "margin": MARGIN_DEFAULT,
        "task_b": {},
        "arm5_vs_controls": {},
        "frozen_z": {},
    }
    checks = []
    for t in PREFIX_TS:
        tk = f"t{t}"
        out["task_b"][tk] = {}
        for split in EVAL_SPLITS:
            val = arm5["task_b"][tk]["splits"][split]["mean"]
            floor_json = (((json_floors.get("prefix_auroc") or {}).get(tk) or {}).get(split) or {}).get("best_baseline")
            floor = float(floor_json) if floor_json is not None else float(USER_FLOORS["task_b"][t][split])
            v = verdict(val, floor, margin=MARGIN_DEFAULT)
            out["task_b"][tk][split] = v
            checks.append(bool(v["pass"]))

    for budget_name, _, _ in BUDGETS:
        b5 = results["aggregate"]["arm5_by_budget"][budget_name]
        b3 = results["aggregate"]["arm3_by_budget"][budget_name]
        b4 = results["aggregate"]["arm4_by_budget"][budget_name]
        tb_cmp: dict[str, Any] = {}
        for t in PREFIX_TS:
            tk = f"t{t}"
            tb_cmp[tk] = {}
            for split in EVAL_SPLITS:
                a5 = b5["task_b"][tk]["splits"][split]["mean"]
                a3 = b3["task_b"][tk]["splits"][split]["mean"]
                a4 = b4["task_b"][tk]["splits"][split]["mean"]
                tb_cmp[tk][split] = {
                    "arm5": a5,
                    "arm3": a3,
                    "arm4": a4,
                    "delta_vs_arm3": None if a5 is None or a3 is None else float(a5 - a3),
                    "delta_vs_arm4": None if a5 is None or a4 is None else float(a5 - a4),
                }
        out["arm5_vs_controls"][budget_name] = {"task_b": tb_cmp}

    fz_out: dict[str, Any] = {"paper": "arXiv:2612.26987", "threshold": 0.70, "task_b": {}}
    fz_pass = 0
    fz_total = 0
    for t in PREFIX_TS:
        tk = f"t{t}"
        fz_out["task_b"][tk] = {}
        for split in EVAL_SPLITS:
            au = arm5["frozen_z_probe"][tk]["splits"][split]["mean"]
            ok = bool(au is not None and au >= 0.70)
            fz_out["task_b"][tk][split] = {"auroc": au, "clears_0_70": ok}
            fz_pass += int(ok)
            fz_total += 1
    fz_out["n_pass"] = fz_pass
    fz_out["n_checks"] = fz_total
    out["frozen_z"] = fz_out
    out["n_checks"] = len(checks)
    out["n_pass"] = int(sum(checks))
    out["overall_pass"] = bool(checks) and all(checks)
    return out


# ---------------------------------------------------------------------------
# Per-Seed Runner & Main
# ---------------------------------------------------------------------------

def run_one_seed_pivot(
    pack: TaskBPackData,
    std: TaskBStandardizer,
    seed: int,
    device: torch.device,
    dry_run: bool,
    n_boot: int,
    epochs_pre: int,
    epochs_sup: int,
    batch: int,
    arm3_cache: dict[str, dict],
    ckpt_dir: Path | None = None,
    drive_backup_dir: Path | None = None,
    ckpt_base_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    t_seed = time.time()

    model_b5, pretrain_history = pretrain_arm5_pivot(pack, std, device, epochs=epochs_pre, batch=batch, seed=seed)
    pretrain_state = {k: v.detach().cpu().clone() for k, v in model_b5.state_dict().items()}
    pretrain_repr = idm_and_repr_stats(model_b5, pack, std, device)
    print(
        f"[seed {seed}] POST-PRETRAIN DIAG ({pretrain_repr['eval_split']}): "
        f"IDM={pretrain_repr['idm_retrieval']:.4f} (rand={pretrain_repr['random_baseline']:.4f}, "
        f"x{pretrain_repr['ratio_vs_random']:.1f}) "
        f"er_H={pretrain_repr['er_H']:.2f} er_Z={pretrain_repr['er_Z']:.2f} "
        f"er_R={pretrain_repr['er_R']:.2f} er_A={pretrain_repr['er_A']:.2f}",
        flush=True,
    )

    seed_out: dict[str, Any] = {
        "seed": int(seed),
        "pretrain": {
            "history": pretrain_history,
            "repr": pretrain_repr,
        },
        "budgets": {},
    }

    for budget_name, budget_col, _ in BUDGETS:
        tb_counts = {f"t{t}": pack.train_budget_counts_b(t, budget_col) for t in PREFIX_TS}
        print(
            f"[seed {seed}] budget {budget_name} "
            f"(t8={tb_counts['t8']['n_train_labeled']}, t12={tb_counts['t12']['n_train_labeled']}, t16={tb_counts['t16']['n_train_labeled']})",
            flush=True,
        )

        if budget_name in arm3_cache:
            print(f"[seed {seed}] budget {budget_name}: reusing cached Arm 3 fit", flush=True)
            arm3 = copy.deepcopy(arm3_cache[budget_name])
        else:
            print(f"[seed {seed}] budget {budget_name}: fitting Arm 3 (expanded C-grid, device={device})", flush=True)
            rng_arm3 = np.random.default_rng(15)
            arm3 = fit_arm3_task_b(pack, budget_col, n_boot, rng_arm3, device=device)
            arm3_cache[budget_name] = copy.deepcopy(arm3)
            if not dry_run and ckpt_dir is not None and ckpt_base_meta is not None:
                arm3_ckpt = ckpt_dir / "checkpoint_pivot_arm3.json"
                _write_json_atomic(arm3_ckpt, {"meta": ckpt_base_meta, "budgets": arm3_cache})
                _backup_file_atomic(arm3_ckpt, drive_backup_dir)

        # Frozen Z probe immediately after pretraining (no numeric features, no fine-tuning)
        model_b5.load_state_dict({k: v.to(device) for k, v in pretrain_state.items()})
        frozen_b = frozen_probe_eval_pivot(model_b5, pack, std, budget_col, device, n_boot, rng)

        arm4_tb: dict[str, Any] = {}
        arm5_tb: dict[str, Any] = {}
        arm4_repr: dict[str, Any] = {}
        arm5_repr: dict[str, Any] = {}
        for t in PREFIX_TS:
            tk = f"t{t}"
            m4, val4 = train_arm4_horizon(pack, std, t, budget_col, device, epochs_sup, batch, seed)
            e4 = eval_pivot_horizon(m4, pack, std, t, device, n_boot, rng)
            e4["val_auroc"] = float(val4)
            arm4_tb[tk] = e4
            arm4_repr[tk] = idm_and_repr_stats(m4, pack, std, device)

            m5, val5 = finetune_arm5_horizon(pretrain_state, pack, std, t, budget_col, device, epochs_sup, batch, seed)
            e5 = eval_pivot_horizon(m5, pack, std, t, device, n_boot, rng)
            e5["val_auroc"] = float(val5)
            arm5_tb[tk] = e5
            arm5_repr[tk] = idm_and_repr_stats(m5, pack, std, device)

            a5_h4 = e5["splits"]["harbor_test_4b"].get("auroc")
            a5_h9 = e5["splits"]["harbor_test_9b"].get("auroc")
            a5_nb = e5["splits"]["nebius_test"].get("auroc")
            a4_nb = e4["splits"]["nebius_test"].get("auroc")
            print(
                f"  [seed {seed}] {budget_name} {tk}: "
                f"A4_neb={a4_nb:.4f} | A5_neb={a5_nb:.4f} A5_h4={a5_h4:.4f} A5_h9={a5_h9:.4f} "
                f"| IDM={arm5_repr[tk]['idm_retrieval']:.4f} er_Z={arm5_repr[tk]['er_Z']:.1f}",
                flush=True,
            )

        seed_out["budgets"][budget_name] = {
            "n_train_labeled": tb_counts["t16"]["n_train_labeled"],
            "n_train_unlabeled": tb_counts["t16"]["n_train_unlabeled"],
            "train_budget_counts": {"task_b": tb_counts},
            "arm3": arm3,
            "arm4": {
                "n_train_labeled": tb_counts["t16"]["n_train_labeled"],
                "n_train_unlabeled": tb_counts["t16"]["n_train_unlabeled"],
                "task_b": arm4_tb,
                "repr": arm4_repr,
                "repr_summary": arm4_repr["t16"],
            },
            "arm5": {
                "n_train_labeled": tb_counts["t16"]["n_train_labeled"],
                "n_train_unlabeled": tb_counts["t16"]["n_train_unlabeled"],
                "task_b": arm5_tb,
                "repr": arm5_repr,
                "repr_summary": arm5_repr["t16"],
                "frozen_z_probe": frozen_b,
            },
        }
    seed_out["elapsed_sec"] = round(time.time() - t_seed, 2)
    return seed_out


def schema_check_pivot(report: dict[str, Any]) -> None:
    for key in ("artifact", "experiment", "step", "execution", "invariants", "arms", "aggregate", "falsification"):
        if key not in report:
            raise AssertionError(f"pivot results JSON missing {key}")
    if report["step"] != "2B-pivot-taskb":
        raise AssertionError("step must be 2B-pivot-taskb")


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
    parser.add_argument("--epochs-pre", type=int, default=None)
    parser.add_argument("--epochs-sup", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-rows", type=int, default=192)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    pack_dir = args.pack_dir
    cache_dir = args.cache_dir or (pack_dir / "step2b" / "cache")
    out_json = args.out_json or (
        pack_dir / "step2b" / "outputs" / ("dry_run_pivot_taskb.json" if args.dry_run else "exp15_step2b_pivot_taskb_results.json")
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.checkpoint_dir or out_json.parent
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    drive_backup_dir = args.drive_backup_dir
    device = device_of(force_cpu=args.cpu or args.dry_run)
    n_boot = int(args.n_boot) if args.n_boot is not None else (32 if args.dry_run else 1000)
    epochs_pre = int(args.epochs_pre) if args.epochs_pre is not None else (1 if args.dry_run else 12)
    epochs_sup = int(args.epochs_sup) if args.epochs_sup is not None else (1 if args.dry_run else 12)
    batch_size = int(args.batch_size) if args.batch_size is not None else (16 if args.dry_run else 128)
    seeds = args.seeds[:1] if args.dry_run else args.seeds

    t0 = time.time()
    print(f"Loading Task B pack={pack_dir} cache={cache_dir} device={device} dry_run={args.dry_run}", flush=True)
    pack = TaskBPackData(pack_dir, cache_dir, dry_run=args.dry_run, max_rows=args.max_rows)
    std = TaskBStandardizer.fit(pack)
    probe_model = TaskBPivotModel(pack.dim)
    assert_projector_unnormalized(probe_model)
    param_count = assert_param_budget(probe_model, "task_b_pivot")
    print(
        f"Loaded Task B: n_traj={len(pack.traj)} dim={pack.dim} params={param_count} "
        f"step_std_med={float(np.median(std.step_std)):.4f} "
        f"step_norm_mean_est={float(np.linalg.norm(std.step_mean)):.2f} "
        f"issue_norm_mean_est={float(np.linalg.norm(std.issue_mean)):.2f}",
        flush=True,
    )
    del probe_model

    ckpt_base_meta = {
        "step": "2B-pivot-taskb",
        "dry_run": bool(args.dry_run),
        "n_boot": n_boot,
        "epochs_pre": epochs_pre,
        "epochs_sup": epochs_sup,
        "batch_size": batch_size,
        "n_task_b_rows": int(len(pack.traj)),
    }

    arm3_cache: dict[str, dict] = {}
    if args.resume and not args.dry_run:
        saved_arm3 = _load_valid_checkpoint("checkpoint_pivot_arm3.json", ckpt_dir, drive_backup_dir, ckpt_base_meta)
        if saved_arm3 is not None and isinstance(saved_arm3.get("budgets"), dict):
            arm3_cache = saved_arm3["budgets"]
            print(f"[resume] loaded Arm 3 cache budgets={sorted(arm3_cache.keys())}", flush=True)

    seed_runs = []
    for seed in seeds:
        if args.resume and not args.dry_run:
            seed_meta = dict(ckpt_base_meta)
            seed_meta["seed"] = int(seed)
            saved_seed = _load_valid_checkpoint(f"checkpoint_pivot_seed_{seed}.json", ckpt_dir, drive_backup_dir, seed_meta)
            if saved_seed is not None and isinstance(saved_seed.get("result"), dict):
                print(f"[resume] loaded completed checkpoint_pivot_seed_{seed}.json", flush=True)
                seed_runs.append(saved_seed["result"])
                continue
        s_out = run_one_seed_pivot(
            pack,
            std,
            seed,
            device,
            dry_run=args.dry_run,
            n_boot=n_boot,
            epochs_pre=epochs_pre,
            epochs_sup=epochs_sup,
            batch=batch_size,
            arm3_cache=arm3_cache,
            ckpt_dir=ckpt_dir,
            drive_backup_dir=drive_backup_dir,
            ckpt_base_meta=ckpt_base_meta,
        )
        seed_runs.append(s_out)
        if not args.dry_run:
            seed_meta = dict(ckpt_base_meta)
            seed_meta["seed"] = int(seed)
            ckpt_path = ckpt_dir / f"checkpoint_pivot_seed_{seed}.json"
            _write_json_atomic(ckpt_path, {"meta": seed_meta, "result": s_out})
            _backup_file_atomic(ckpt_path, drive_backup_dir)
            print(f"[checkpoint] saved {ckpt_path.name} ({s_out['elapsed_sec']}s)", flush=True)

    aggregate: dict[str, Any] = {
        "pretrain_repr": aggregate_seed_runs([r["pretrain"]["repr"] for r in seed_runs], []),
        "arm3_by_budget": {},
        "arm4_by_budget": {},
        "arm5_by_budget": {},
    }
    for budget_name, _, _ in BUDGETS:
        aggregate["arm3_by_budget"][budget_name] = aggregate_seed_runs([r["budgets"][budget_name]["arm3"] for r in seed_runs], [])
        aggregate["arm4_by_budget"][budget_name] = aggregate_seed_runs([r["budgets"][budget_name]["arm4"] for r in seed_runs], [])
        aggregate["arm5_by_budget"][budget_name] = aggregate_seed_runs([r["budgets"][budget_name]["arm5"] for r in seed_runs], [])
    aggregate["arm3"] = aggregate["arm3_by_budget"]["100pct"]
    aggregate["arm4"] = aggregate["arm4_by_budget"]["100pct"]
    aggregate["arm5"] = aggregate["arm5_by_budget"]["100pct"]

    report: dict[str, Any] = {
        "artifact": out_json.name,
        "experiment": "exp15-Neural",
        "step": "2B-pivot-taskb",
        "execution": {
            "dry_run": bool(args.dry_run),
            "device": str(device),
            "cpu_only": device.type == "cpu",
            "gpu_training": device.type == "cuda" and not args.dry_run,
            "seeds": seeds,
            "n_boot": n_boot,
            "epochs_pre": epochs_pre,
            "epochs_sup": epochs_sup,
            "batch_size": batch_size,
            "expanded_C_grid": list(EXPANDED_CS),
            "idm_tau": IDM_TAU,
            "pack_dir": str(pack_dir),
            "cache_dir": str(cache_dir),
            "n_task_b_rows": int(len(pack.traj)),
            "train_budgets": pack.all_train_budget_counts(),
            "elapsed_sec": None,
            "standardizer_stats": {
                "step_mean_l2": float(np.linalg.norm(std.step_mean)),
                "step_std_median": float(np.median(std.step_std)),
                "issue_mean_l2": float(np.linalg.norm(std.issue_mean)),
                "issue_std_median": float(np.median(std.issue_std)),
            },
        },
        "invariants": {
            "total_steps_in_task_b_features": False,
            "forbidden_cols_excluded": list(PIVOT_FORBIDDEN_COLS),
            "repo_disjoint": True,
            "projector_layernorm": False,
            "train_only_standardization": True,
            "strict_causality": True,
            "clean_resolve_head_only": True,
            "param_budget": PARAM_BUDGET,
            "trainable_params_task_b": int(param_count),
        },
        "arms": seed_runs,
        "aggregate": aggregate,
        "falsification": {},
        "step2a_baselines_artifact": "exp15_step2a_baselines.json",
    }
    report["falsification"] = falsify_pivot_task_b(report, pack.baselines)
    report["execution"]["elapsed_sec"] = round(time.time() - t0, 2)
    schema_check_pivot(report)
    _write_json_atomic(out_json, report)
    _backup_file_atomic(out_json, drive_backup_dir)
    print(f"Wrote {out_json}", flush=True)
    print(
        json.dumps(
            {
                "overall_pass": report["falsification"]["overall_pass"],
                "n_pass": report["falsification"]["n_pass"],
                "n_checks": report["falsification"]["n_checks"],
                "frozen_z_pass": report["falsification"]["frozen_z"]["n_pass"],
                "frozen_z_checks": report["falsification"]["frozen_z"]["n_checks"],
                "elapsed_sec": report["execution"]["elapsed_sec"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
