#!/usr/bin/env python3
"""exp15-Neural Step 2B: 3-Seed Frozen-JEPA Linear Probe & Hybrid Fusion Ablation.

Reuses cached frozen Qwen2.5-Coder-1.5B embeddings (zero re-extraction) and
removes end-to-end supervised fine-tuning. Saves all 3 pretrained JEPA model
checkpoints (pretrained_pivot_seed_{seed}.pt) to disk + Google Drive so future
readout ablations run in < 2 minutes.

10 symmetric linear-probe arms over identical 12-point C-grid (1e-6 .. 10.0),
train-only StandardScaler, nebius_val tuning, and 1,000-boot task-clustered CIs:
  - arm3_raw_full (4611d)
  - arm3_raw_no_num (4608d)
  - arm4_random_gru_plus_num (387d, untrained same-arch control)
  - arm5_frozen_z_last_pure (128d)
  - arm5_frozen_z_pure (384d)
  - arm5_frozen_z_plus_num (387d)
  - arm5_frozen_z_rich_pure (640d)
  - arm5_frozen_z_rich_plus_num (643d)
  - arm5_hybrid_fusion (4995d = z_feat + raw_full)
  - arm5_hybrid_rich_fusion (5251d = z_rich + raw_full)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

_STEP2B_DIR = str(Path(__file__).resolve().parent)
if _STEP2B_DIR not in sys.path:
    sys.path.insert(0, _STEP2B_DIR)

from run_exp15_step2b import (  # noqa: E402
    BUDGETS,
    EVAL_SPLITS,
    LATENT_DIM,
    MARGIN_DEFAULT,
    MAX_STEPS,
    PARAM_BUDGET,
    PREFIX_TS,
    SEEDS_DEFAULT,
    USER_FLOORS,
    _df_prefix_numeric,
    _map_traj_rows,
    aggregate_seed_runs,
    assert_param_budget,
    assert_projector_unnormalized,
    auroc_safe,
    bootstrap_task_auroc,
    device_of,
    prefix_features,
    require_valid_train_mask,
    set_seed,
    verdict,
)
from run_exp15_step2b_pivot_taskb import (  # noqa: E402
    PIVOT_FORBIDDEN_COLS,
    TaskBPackData,
    TaskBPivotModel,
    TaskBStandardizer,
    _backup_file_atomic,
    _load_valid_checkpoint,
    _write_json_atomic,
    assert_pivot_features_clean,
    idm_and_repr_stats,
    pretrain_arm5_pivot,
    task_b_batch_tensors,
    tune_logreg_expanded,
)

FULL_CS = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 0.1, 1.0, 10.0)
ALL_ARM_NAMES = (
    "arm3_raw_full",
    "arm3_raw_no_num",
    "arm4_random_gru_plus_num",
    "arm5_frozen_z_last_pure",
    "arm5_frozen_z_pure",
    "arm5_frozen_z_plus_num",
    "arm5_frozen_z_rich_pure",
    "arm5_frozen_z_rich_plus_num",
    "arm5_hybrid_fusion",
    "arm5_hybrid_rich_fusion",
)
ARM3_NAMES = ("arm3_raw_full", "arm3_raw_no_num")
VERDICT_ARM_NAMES = (
    "arm5_frozen_z_pure",
    "arm5_frozen_z_plus_num",
    "arm5_frozen_z_rich_plus_num",
    "arm5_hybrid_fusion",
    "arm5_hybrid_rich_fusion",
    "arm3_raw_full",
)
FROZEN_Z_PURE_NAMES = (
    "arm5_frozen_z_pure",
    "arm5_frozen_z_last_pure",
    "arm5_frozen_z_rich_pure",
)


# ---------------------------------------------------------------------------
# Strictly Causal Multi-Scale Trajectory Readout (384d & 640d, zero extra params)
# ---------------------------------------------------------------------------

def pool_z_bundle(z_seq: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (z_last [B,D], z_feat [B,3D], z_rich [B,5D]) strictly over active steps."""
    b = z_seq.size(0)
    b_idx = torch.arange(b, device=z_seq.device)
    m_bool = mask > 0.5
    m = m_bool.unsqueeze(-1).float()
    cnt = m.sum(dim=1)
    has_any = (cnt > 0.5).float()
    lengths = cnt.squeeze(-1).clamp(min=1.0).long() - 1

    z_last = z_seq[b_idx, lengths] * has_any
    z_mean = (z_seq * m).sum(dim=1) / cnt.clamp(min=1.0)
    z_first = z_seq[:, 0] * has_any
    z_delta = z_last - z_first

    var = (((z_seq - z_mean.unsqueeze(1)) ** 2) * m).sum(dim=1) / cnt.clamp(min=1.0)
    z_std = torch.sqrt(var + 1e-6) * has_any

    if z_seq.size(1) >= 2:
        pair_m = (m_bool[:, :-1] & m_bool[:, 1:]).unsqueeze(-1).float()
        pair_cnt = pair_m.sum(dim=1)
        dz_abs = (z_seq[:, 1:] - z_seq[:, :-1]).abs() * pair_m
        z_vel = torch.where(
            pair_cnt > 0.5,
            dz_abs.sum(dim=1) / pair_cnt.clamp(min=1.0),
            torch.zeros_like(z_last),
        )
    else:
        z_vel = torch.zeros_like(z_last)

    z_feat = torch.cat([z_last, z_mean, z_delta], dim=-1)
    z_rich = torch.cat([z_last, z_mean, z_delta, z_std, z_vel], dim=-1)
    return z_last, z_feat, z_rich


@torch.no_grad()
def extract_frozen_z_bundle(
    model: TaskBPivotModel,
    pack: TaskBPackData,
    std: TaskBStandardizer,
    df: pd.DataFrame,
    t_horizon: int,
    device: torch.device,
    chunk_size: int = 512,
) -> dict[str, np.ndarray]:
    model.eval()
    n = len(df)
    if n == 0:
        return {
            "z_last": np.zeros((0, LATENT_DIM), dtype=np.float32),
            "z_feat": np.zeros((0, LATENT_DIM * 3), dtype=np.float32),
            "z_rich": np.zeros((0, LATENT_DIM * 5), dtype=np.float32),
        }
    traj_rows = _map_traj_rows(pack, df["attempt_id"])
    num_zeros = np.zeros((n, 3), dtype=np.float32)
    y_zeros = np.zeros(n, dtype=np.int64)
    l_outs, f_outs, r_outs = [], [], []
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        step_n, issue_n, mask_t, _, _ = task_b_batch_tensors(
            pack, std, traj_rows[start:end], num_zeros[start:end], y_zeros[start:end], t_horizon, device
        )
        _, z_seq, _, _ = model.encode_prefix(step_n, issue_n, mask_t)
        z_last, z_feat, z_rich = pool_z_bundle(z_seq, mask_t)
        l_outs.append(z_last.cpu().numpy().astype(np.float32))
        f_outs.append(z_feat.cpu().numpy().astype(np.float32))
        r_outs.append(z_rich.cpu().numpy().astype(np.float32))
    return {
        "z_last": np.concatenate(l_outs, axis=0),
        "z_feat": np.concatenate(f_outs, axis=0),
        "z_rich": np.concatenate(r_outs, axis=0),
    }


# ---------------------------------------------------------------------------
# Pretrained .pt Checkpoint Save / Load
# ---------------------------------------------------------------------------

def _save_pretrained_pt(
    path: Path,
    model: TaskBPivotModel,
    std: TaskBStandardizer,
    history: list[dict[str, float]],
    repr_stats: dict[str, Any],
    meta: dict[str, Any],
    drive_backup_dir: Path | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": meta,
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "standardizer": {
            "step_mean": std.step_mean,
            "step_std": std.step_std,
            "issue_mean": std.issue_mean,
            "issue_std": std.issue_std,
            "num_mean": std.num_mean,
            "num_std": std.num_std,
        },
        "history": history,
        "repr": repr_stats,
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    _backup_file_atomic(path, drive_backup_dir)


def _try_load_pretrained_pt(
    name: str,
    ckpt_dir: Path,
    drive_backup_dir: Path | None,
    expected_meta: dict[str, Any],
    device: torch.device,
) -> tuple[TaskBPivotModel, list[dict[str, float]], dict[str, Any]] | None:
    candidates = [ckpt_dir / name]
    if drive_backup_dir is not None and drive_backup_dir != ckpt_dir:
        candidates.append(drive_backup_dir / name)
    for path in candidates:
        if not path.exists():
            continue
        try:
            obj = torch.load(path, map_location="cpu", weights_only=False)
            meta = obj.get("meta") or {}
            if not all(meta.get(k) == v for k, v in expected_meta.items()):
                continue
            model = TaskBPivotModel(int(expected_meta["dim"])).to(device)
            model.load_state_dict({k: v.to(device) for k, v in obj["model_state_dict"].items()})
            model.eval()
            print(f"[resume] loaded {path}", flush=True)
            return model, obj.get("history", []), obj.get("repr", {})
        except Exception as exc:
            print(f"[resume] failed loading {path}: {exc}", flush=True)
            continue
    return None


# ---------------------------------------------------------------------------
# Linear Probe Helper (strict train-only scaling, nebius_val tuning)
# ---------------------------------------------------------------------------

def fit_and_eval_linear_probe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    eval_map: dict[str, tuple[pd.DataFrame, np.ndarray]],
    n_train_labeled: int,
    n_train_unlabeled: int,
    device: torch.device,
    n_boot: int,
    rng: np.random.Generator,
    Cs: tuple[float, ...] = FULL_CS,
) -> dict[str, Any]:
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    clf, best_C, val_auc = tune_logreg_expanded(X_tr_s, y_tr, X_va_s, y_va, device=device, Cs=Cs)

    splits_out: dict[str, Any] = {}
    for split in EVAL_SPLITS:
        df_ev, X_ev = eval_map[split]
        if len(df_ev) == 0:
            splits_out[split] = {"auroc": None, "n_active": 0}
            continue
        scores = clf.predict_proba(scaler.transform(X_ev))[:, 1]
        m = bootstrap_task_auroc(df_ev["instance_id"], df_ev["target"], scores, n_boot, rng)
        m["n_active"] = int(len(df_ev))
        splits_out[split] = m

    del clf, X_tr_s, X_va_s
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "tuned_C": float(best_C),
        "val_auroc": float(val_auc),
        "n_features": int(X_tr.shape[1]),
        "n_train_labeled": int(n_train_labeled),
        "n_train_unlabeled": int(n_train_unlabeled),
        "splits": splits_out,
    }


def _split_frames_for_horizon(pack: TaskBPackData, t_horizon: int) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    dfp = pack.prefixes[t_horizon]
    df_tr = dfp[dfp["split"].astype(str) == "nebius_train"].reset_index(drop=True)
    df_va = dfp[dfp["split"].astype(str) == "nebius_val"]
    if "reward_null" in df_va.columns:
        df_va = df_va[~df_va["reward_null"].astype(bool)]
    df_va = df_va.reset_index(drop=True)
    ev_dfs: dict[str, pd.DataFrame] = {}
    for sp in EVAL_SPLITS:
        ev = dfp[dfp["split"].astype(str) == sp]
        if "reward_null" in ev.columns:
            ev = ev[~ev["reward_null"].astype(bool)]
        ev_dfs[sp] = ev.reset_index(drop=True)
    return df_tr, df_va, ev_dfs


# ---------------------------------------------------------------------------
# Falsification & Comparison Tables
# ---------------------------------------------------------------------------

def falsify_frozen_probe(results: dict[str, Any], baselines: dict[str, Any]) -> dict[str, Any]:
    json_floors = baselines.get("step2b_target_thresholds") or {}
    agg_100 = results["aggregate"]["arms"]

    verdicts_by_arm: dict[str, Any] = {}
    for arm_name in VERDICT_ARM_NAMES:
        arm_blk: dict[str, Any] = {}
        n_pass = 0
        n_tot = 0
        for t in PREFIX_TS:
            tk = f"t{t}"
            arm_blk[tk] = {}
            for sp in EVAL_SPLITS:
                val = agg_100[arm_name]["task_b"][tk]["splits"][sp]["mean"]
                floor_json = (((json_floors.get("prefix_auroc") or {}).get(tk) or {}).get(sp) or {}).get("best_baseline")
                floor = float(floor_json) if floor_json is not None else float(USER_FLOORS["task_b"][t][sp])
                v = verdict(val, floor, margin=MARGIN_DEFAULT)
                arm_blk[tk][sp] = v
                n_pass += int(v["pass"])
                n_tot += 1
        verdicts_by_arm[arm_name] = {
            "task_b": arm_blk,
            "n_pass": n_pass,
            "n_checks": n_tot,
            "overall_pass": bool(n_tot > 0 and n_pass == n_tot),
        }

    fz_check: dict[str, Any] = {"paper": "arXiv:2612.26987", "threshold": 0.70, "arms": {}}
    for arm_name in FROZEN_Z_PURE_NAMES:
        arm_fz: dict[str, Any] = {}
        n_p, n_c = 0, 0
        for t in PREFIX_TS:
            tk = f"t{t}"
            arm_fz[tk] = {}
            for sp in EVAL_SPLITS:
                au = agg_100[arm_name]["task_b"][tk]["splits"][sp]["mean"]
                ok = bool(au is not None and au >= 0.70)
                arm_fz[tk][sp] = {"auroc": au, "clears_0_70": ok}
                n_p += int(ok)
                n_c += 1
        fz_check["arms"][arm_name] = {"task_b": arm_fz, "n_pass": n_p, "n_checks": n_c}

    delta_specs = {
        "jepa_vs_random_gru": ("arm5_frozen_z_plus_num", "arm4_random_gru_plus_num"),
        "jepa_plus_num_vs_arm3": ("arm5_frozen_z_plus_num", "arm3_raw_full"),
        "jepa_rich_plus_num_vs_arm3": ("arm5_frozen_z_rich_plus_num", "arm3_raw_full"),
        "hybrid_vs_arm3": ("arm5_hybrid_fusion", "arm3_raw_full"),
        "hybrid_rich_vs_arm3": ("arm5_hybrid_rich_fusion", "arm3_raw_full"),
    }
    deltas: dict[str, Any] = {}
    for budget_name, _, _ in BUDGETS:
        by_b = results["aggregate"]["arms_by_budget"][budget_name]
        b_out: dict[str, Any] = {}
        for d_name, (a_lhs, a_rhs) in delta_specs.items():
            d_tbl: dict[str, Any] = {}
            for t in PREFIX_TS:
                tk = f"t{t}"
                d_tbl[tk] = {}
                for sp in EVAL_SPLITS:
                    v_l = by_b[a_lhs]["task_b"][tk]["splits"][sp]["mean"]
                    v_r = by_b[a_rhs]["task_b"][tk]["splits"][sp]["mean"]
                    d_tbl[tk][sp] = {
                        a_lhs: v_l,
                        a_rhs: v_r,
                        "delta": None if v_l is None or v_r is None else float(v_l - v_r),
                    }
            b_out[d_name] = d_tbl
        deltas[budget_name] = b_out

    return {
        "margin": MARGIN_DEFAULT,
        "verdicts_by_arm": verdicts_by_arm,
        "frozen_z": fz_check,
        "deltas": deltas,
    }


# ---------------------------------------------------------------------------
# Per-Seed Runner & Main
# ---------------------------------------------------------------------------

def run_one_seed_frozen_probe(
    pack: TaskBPackData,
    std: TaskBStandardizer,
    seed: int,
    device: torch.device,
    dry_run: bool,
    n_boot: int,
    epochs_pre: int,
    batch_size: int,
    arm3_cache: dict[str, dict[str, dict]],
    ckpt_dir: Path,
    drive_backup_dir: Path | None,
    ckpt_base_meta: dict[str, Any],
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    t_seed = time.time()

    pt_meta = {
        "seed": int(seed),
        "dim": int(pack.dim),
        "epochs_pre": int(epochs_pre),
        "batch_size": int(batch_size),
        "n_task_b_rows": int(len(pack.traj)),
        "dry_run": bool(dry_run),
    }
    pt_name = f"pretrained_pivot_seed_{seed}.pt"
    loaded = _try_load_pretrained_pt(pt_name, ckpt_dir, drive_backup_dir, pt_meta, device)
    if loaded is not None:
        model_b5, pretrain_history, pretrain_repr = loaded
    else:
        model_b5, pretrain_history = pretrain_arm5_pivot(
            pack, std, device, epochs=epochs_pre, batch=batch_size, seed=seed
        )
        pretrain_repr = idm_and_repr_stats(model_b5, pack, std, device)
        _save_pretrained_pt(
            ckpt_dir / pt_name,
            model_b5,
            std,
            pretrain_history,
            pretrain_repr,
            pt_meta,
            drive_backup_dir,
        )
        print(f"[checkpoint] saved {pt_name} (backed up={drive_backup_dir is not None})", flush=True)

    print(
        f"[seed {seed}] PRETRAIN DIAG ({pretrain_repr['eval_split']}): "
        f"IDM={pretrain_repr['idm_retrieval']:.4f} (rand={pretrain_repr['random_baseline']:.4f}, "
        f"x{pretrain_repr['ratio_vs_random']:.1f}) "
        f"er_H={pretrain_repr['er_H']:.2f} er_Z={pretrain_repr['er_Z']:.2f} "
        f"er_R={pretrain_repr['er_R']:.2f} er_A={pretrain_repr['er_A']:.2f}",
        flush=True,
    )

    # Untrained random-init same-architecture control (zero pretraining!)
    set_seed(seed + 999)
    rand_model = TaskBPivotModel(pack.dim).to(device)
    assert_projector_unnormalized(rand_model)
    rand_model.eval()
    rand_repr = idm_and_repr_stats(rand_model, pack, std, device)

    # Initialize output dict: budgets[b][arm_name]["task_b"][tk] = metric_dict
    budgets_out: dict[str, dict[str, dict[str, Any]]] = {}
    for budget_name, _, _ in BUDGETS:
        budgets_out[budget_name] = {a: {"task_b": {}} for a in ALL_ARM_NAMES}

    arm3_updated = False
    for t in PREFIX_TS:
        tk = f"t{t}"
        t_h0 = time.time()
        df_tr, df_va, ev_dfs = _split_frames_for_horizon(pack, t)
        y_va = df_va["target"].to_numpy()
        num_tr = _df_prefix_numeric(df_tr)
        num_va = _df_prefix_numeric(df_va)
        num_ev = {sp: _df_prefix_numeric(ev_dfs[sp]) for sp in EVAL_SPLITS}

        # Extract raw Qwen features ONCE per horizon (only 3 arrays on host RAM)
        raw_tr = prefix_features(pack, df_tr, t)
        raw_va = prefix_features(pack, df_va, t)
        raw_ev = {sp: prefix_features(pack, ev_dfs[sp], t) for sp in EVAL_SPLITS}

        # Extract pretrained frozen JEPA & random-GRU bundles ONCE per horizon
        z5_tr = extract_frozen_z_bundle(model_b5, pack, std, df_tr, t, device)
        z5_va = extract_frozen_z_bundle(model_b5, pack, std, df_va, t, device)
        z5_ev = {sp: extract_frozen_z_bundle(model_b5, pack, std, ev_dfs[sp], t, device) for sp in EVAL_SPLITS}

        zr_tr = extract_frozen_z_bundle(rand_model, pack, std, df_tr, t, device)
        zr_va = extract_frozen_z_bundle(rand_model, pack, std, df_va, t, device)
        zr_ev = {sp: extract_frozen_z_bundle(rand_model, pack, std, ev_dfs[sp], t, device) for sp in EVAL_SPLITS}

        # Pre-assemble horizon feature matrices once across budgets
        feat_tr_map: dict[str, np.ndarray] = {
            "arm3_raw_full": raw_tr,
            "arm3_raw_no_num": raw_tr[:, :-3],
            "arm4_random_gru_plus_num": np.hstack([zr_tr["z_feat"], num_tr]),
            "arm5_frozen_z_last_pure": z5_tr["z_last"],
            "arm5_frozen_z_pure": z5_tr["z_feat"],
            "arm5_frozen_z_plus_num": np.hstack([z5_tr["z_feat"], num_tr]),
            "arm5_frozen_z_rich_pure": z5_tr["z_rich"],
            "arm5_frozen_z_rich_plus_num": np.hstack([z5_tr["z_rich"], num_tr]),
            "arm5_hybrid_fusion": np.hstack([z5_tr["z_feat"], raw_tr]),
            "arm5_hybrid_rich_fusion": np.hstack([z5_tr["z_rich"], raw_tr]),
        }
        feat_va_map: dict[str, np.ndarray] = {
            "arm3_raw_full": raw_va,
            "arm3_raw_no_num": raw_va[:, :-3],
            "arm4_random_gru_plus_num": np.hstack([zr_va["z_feat"], num_va]),
            "arm5_frozen_z_last_pure": z5_va["z_last"],
            "arm5_frozen_z_pure": z5_va["z_feat"],
            "arm5_frozen_z_plus_num": np.hstack([z5_va["z_feat"], num_va]),
            "arm5_frozen_z_rich_pure": z5_va["z_rich"],
            "arm5_frozen_z_rich_plus_num": np.hstack([z5_va["z_rich"], num_va]),
            "arm5_hybrid_fusion": np.hstack([z5_va["z_feat"], raw_va]),
            "arm5_hybrid_rich_fusion": np.hstack([z5_va["z_rich"], raw_va]),
        }
        feat_ev_map: dict[str, dict[str, tuple[pd.DataFrame, np.ndarray]]] = {
            "arm3_raw_full": {sp: (ev_dfs[sp], raw_ev[sp]) for sp in EVAL_SPLITS},
            "arm3_raw_no_num": {sp: (ev_dfs[sp], raw_ev[sp][:, :-3]) for sp in EVAL_SPLITS},
            "arm4_random_gru_plus_num": {sp: (ev_dfs[sp], np.hstack([zr_ev[sp]["z_feat"], num_ev[sp]])) for sp in EVAL_SPLITS},
            "arm5_frozen_z_last_pure": {sp: (ev_dfs[sp], z5_ev[sp]["z_last"]) for sp in EVAL_SPLITS},
            "arm5_frozen_z_pure": {sp: (ev_dfs[sp], z5_ev[sp]["z_feat"]) for sp in EVAL_SPLITS},
            "arm5_frozen_z_plus_num": {sp: (ev_dfs[sp], np.hstack([z5_ev[sp]["z_feat"], num_ev[sp]])) for sp in EVAL_SPLITS},
            "arm5_frozen_z_rich_pure": {sp: (ev_dfs[sp], z5_ev[sp]["z_rich"]) for sp in EVAL_SPLITS},
            "arm5_frozen_z_rich_plus_num": {sp: (ev_dfs[sp], np.hstack([z5_ev[sp]["z_rich"], num_ev[sp]])) for sp in EVAL_SPLITS},
            "arm5_hybrid_fusion": {sp: (ev_dfs[sp], np.hstack([z5_ev[sp]["z_feat"], raw_ev[sp]])) for sp in EVAL_SPLITS},
            "arm5_hybrid_rich_fusion": {sp: (ev_dfs[sp], np.hstack([z5_ev[sp]["z_rich"], raw_ev[sp]])) for sp in EVAL_SPLITS},
        }
        assert_pivot_features_clean(
            f"frozen_probe_{tk}",
            ["z_last", "z_mean", "z_delta", "z_std", "z_vel", "raw_steps", "issue", "n_error_steps", "n_test_steps", "log_churn"],
        )

        for budget_name, budget_col, _ in BUDGETS:
            tr_mask = pack.labeled_train_b(df_tr, budget_col)
            require_valid_train_mask(tr_mask, df_tr["target"].to_numpy(), f"fp[{tk},{budget_name}]")
            counts_b = pack.train_budget_counts_b(t, budget_col)
            y_tr_b = df_tr.loc[tr_mask, "target"].to_numpy()
            rng_arm3 = np.random.default_rng(15 + t)

            for arm_name in ALL_ARM_NAMES:
                if arm_name in ARM3_NAMES:
                    cached_blk = arm3_cache.get(budget_name, {}).get(arm_name, {}).get(tk)
                    if cached_blk is not None:
                        res = copy.deepcopy(cached_blk)
                    else:
                        res = fit_and_eval_linear_probe(
                            feat_tr_map[arm_name][tr_mask],
                            y_tr_b,
                            feat_va_map[arm_name],
                            y_va,
                            feat_ev_map[arm_name],
                            counts_b["n_train_labeled"],
                            counts_b["n_train_unlabeled"],
                            device=device,
                            n_boot=n_boot,
                            rng=rng_arm3,
                        )
                        arm3_cache.setdefault(budget_name, {}).setdefault(arm_name, {})[tk] = copy.deepcopy(res)
                        arm3_updated = True
                else:
                    res = fit_and_eval_linear_probe(
                        feat_tr_map[arm_name][tr_mask],
                        y_tr_b,
                        feat_va_map[arm_name],
                        y_va,
                        feat_ev_map[arm_name],
                        counts_b["n_train_labeled"],
                        counts_b["n_train_unlabeled"],
                        device=device,
                        n_boot=n_boot,
                        rng=rng,
                    )
                budgets_out[budget_name][arm_name]["task_b"][tk] = res

            r3 = budgets_out[budget_name]["arm3_raw_full"]["task_b"][tk]
            r4 = budgets_out[budget_name]["arm4_random_gru_plus_num"]["task_b"][tk]
            r5p = budgets_out[budget_name]["arm5_frozen_z_plus_num"]["task_b"][tk]
            r5h = budgets_out[budget_name]["arm5_hybrid_fusion"]["task_b"][tk]
            print(
                f"  [seed {seed}] {budget_name} {tk}: "
                f"A3={r3['splits']['nebius_test']['auroc']:.4f}/{r3['splits']['harbor_test_4b']['auroc']:.4f}/{r3['splits']['harbor_test_9b']['auroc']:.4f}(C={r3['tuned_C']}) | "
                f"Rand={r4['splits']['nebius_test']['auroc']:.4f} | "
                f"Z+n={r5p['splits']['nebius_test']['auroc']:.4f}/{r5p['splits']['harbor_test_4b']['auroc']:.4f}/{r5p['splits']['harbor_test_9b']['auroc']:.4f}(C={r5p['tuned_C']}) | "
                f"Hyb={r5h['splits']['nebius_test']['auroc']:.4f}/{r5h['splits']['harbor_test_4b']['auroc']:.4f}/{r5h['splits']['harbor_test_9b']['auroc']:.4f}",
                flush=True,
            )

        if arm3_updated and not dry_run:
            arm3_ckpt = ckpt_dir / "checkpoint_fp_arm3.json"
            _write_json_atomic(arm3_ckpt, {"meta": ckpt_base_meta, "cache": arm3_cache})
            _backup_file_atomic(arm3_ckpt, drive_backup_dir)
            arm3_updated = False

        del feat_tr_map, feat_va_map, feat_ev_map, raw_tr, raw_va, raw_ev, z5_tr, z5_va, z5_ev, zr_tr, zr_va, zr_ev
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [seed {seed}] horizon {tk} done in {time.time() - t_h0:.1f}s", flush=True)

    return {
        "seed": int(seed),
        "pretrain": {
            "history": pretrain_history,
            "repr": pretrain_repr,
            "pt_checkpoint": pt_name,
        },
        "random_gru_repr": rand_repr,
        "budgets": budgets_out,
        "elapsed_sec": round(time.time() - t_seed, 2),
    }


def schema_check_frozen_probe(report: dict[str, Any]) -> None:
    for key in ("artifact", "experiment", "step", "execution", "invariants", "arms", "aggregate", "falsification"):
        if key not in report:
            raise AssertionError(f"frozen probe JSON missing {key}")
    if report["step"] != "2B-frozen-probe-taskb":
        raise AssertionError("step must be 2B-frozen-probe-taskb")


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
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-rows", type=int, default=192)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    pack_dir = args.pack_dir
    cache_dir = args.cache_dir or (pack_dir / "step2b" / "cache")
    out_json = args.out_json or (
        pack_dir / "step2b" / "outputs" / ("dry_run_frozen_probe_taskb.json" if args.dry_run else "exp15_step2b_frozen_probe_taskb_results.json")
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.checkpoint_dir or out_json.parent
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    drive_backup_dir = args.drive_backup_dir
    device = device_of(force_cpu=args.cpu or args.dry_run)
    n_boot = int(args.n_boot) if args.n_boot is not None else (32 if args.dry_run else 1000)
    epochs_pre = int(args.epochs_pre) if args.epochs_pre is not None else (1 if args.dry_run else 12)
    batch_size = int(args.batch_size) if args.batch_size is not None else (16 if args.dry_run else 128)
    seeds = args.seeds[:1] if args.dry_run else args.seeds

    t0 = time.time()
    print(f"Loading Task B pack={pack_dir} cache={cache_dir} device={device} dry_run={args.dry_run}", flush=True)
    pack = TaskBPackData(pack_dir, cache_dir, dry_run=args.dry_run, max_rows=args.max_rows)
    std = TaskBStandardizer.fit(pack)
    probe_model = TaskBPivotModel(pack.dim)
    assert_projector_unnormalized(probe_model)
    param_count = assert_param_budget(probe_model, "task_b_frozen_probe")
    print(
        f"Loaded Task B: n_traj={len(pack.traj)} dim={pack.dim} params={param_count} "
        f"full_C_grid={len(FULL_CS)} pts ({FULL_CS[0]}..{FULL_CS[-1]})",
        flush=True,
    )
    del probe_model

    ckpt_base_meta = {
        "step": "2B-frozen-probe-taskb",
        "dry_run": bool(args.dry_run),
        "n_boot": n_boot,
        "epochs_pre": epochs_pre,
        "batch_size": batch_size,
        "n_task_b_rows": int(len(pack.traj)),
        "full_C_grid": list(FULL_CS),
    }

    arm3_cache: dict[str, dict[str, dict]] = {}
    if args.resume and not args.dry_run:
        saved_arm3 = _load_valid_checkpoint("checkpoint_fp_arm3.json", ckpt_dir, drive_backup_dir, ckpt_base_meta)
        if saved_arm3 is not None and isinstance(saved_arm3.get("cache"), dict):
            arm3_cache = saved_arm3["cache"]
            print(f"[resume] loaded Arm 3 cache budgets={sorted(arm3_cache.keys())}", flush=True)

    seed_runs = []
    for seed in seeds:
        if args.resume and not args.dry_run:
            seed_meta = dict(ckpt_base_meta)
            seed_meta["seed"] = int(seed)
            saved_seed = _load_valid_checkpoint(f"checkpoint_fp_seed_{seed}.json", ckpt_dir, drive_backup_dir, seed_meta)
            if saved_seed is not None and isinstance(saved_seed.get("result"), dict):
                print(f"[resume] loaded completed checkpoint_fp_seed_{seed}.json", flush=True)
                seed_runs.append(saved_seed["result"])
                continue
        s_out = run_one_seed_frozen_probe(
            pack,
            std,
            seed,
            device,
            dry_run=args.dry_run,
            n_boot=n_boot,
            epochs_pre=epochs_pre,
            batch_size=batch_size,
            arm3_cache=arm3_cache,
            ckpt_dir=ckpt_dir,
            drive_backup_dir=drive_backup_dir,
            ckpt_base_meta=ckpt_base_meta,
        )
        seed_runs.append(s_out)
        if not args.dry_run:
            seed_meta = dict(ckpt_base_meta)
            seed_meta["seed"] = int(seed)
            ckpt_path = ckpt_dir / f"checkpoint_fp_seed_{seed}.json"
            _write_json_atomic(ckpt_path, {"meta": seed_meta, "result": s_out})
            _backup_file_atomic(ckpt_path, drive_backup_dir)
            print(f"[checkpoint] saved {ckpt_path.name} ({s_out['elapsed_sec']}s)", flush=True)

    arms_by_budget: dict[str, dict[str, Any]] = {}
    for budget_name, _, _ in BUDGETS:
        arms_by_budget[budget_name] = {
            arm_name: aggregate_seed_runs([r["budgets"][budget_name][arm_name] for r in seed_runs], [])
            for arm_name in ALL_ARM_NAMES
        }

    aggregate = {
        "pretrain_repr": aggregate_seed_runs([r["pretrain"]["repr"] for r in seed_runs], []),
        "random_gru_repr": aggregate_seed_runs([r["random_gru_repr"] for r in seed_runs], []),
        "arms_by_budget": arms_by_budget,
        "arms": arms_by_budget["100pct"],
    }

    report: dict[str, Any] = {
        "artifact": out_json.name,
        "experiment": "exp15-Neural",
        "step": "2B-frozen-probe-taskb",
        "execution": {
            "dry_run": bool(args.dry_run),
            "device": str(device),
            "cpu_only": device.type == "cpu",
            "gpu_training": device.type == "cuda" and not args.dry_run,
            "seeds": seeds,
            "n_boot": n_boot,
            "epochs_pre": epochs_pre,
            "batch_size": batch_size,
            "full_C_grid": list(FULL_CS),
            "arm_names": list(ALL_ARM_NAMES),
            "pack_dir": str(pack_dir),
            "cache_dir": str(cache_dir),
            "checkpoint_dir": str(ckpt_dir),
            "n_task_b_rows": int(len(pack.traj)),
            "train_budgets": pack.all_train_budget_counts(),
            "pretrained_pt_files": [r["pretrain"]["pt_checkpoint"] for r in seed_runs],
            "elapsed_sec": None,
        },
        "invariants": {
            "total_steps_in_task_b_features": False,
            "forbidden_cols_excluded": list(PIVOT_FORBIDDEN_COLS),
            "repo_disjoint": True,
            "projector_layernorm": False,
            "train_only_standardization": True,
            "strict_causality": True,
            "no_end_to_end_finetuning": True,
            "param_budget": PARAM_BUDGET,
            "trainable_params_task_b": int(param_count),
        },
        "arms": seed_runs,
        "aggregate": aggregate,
        "falsification": {},
        "step2a_baselines_artifact": "exp15_step2a_baselines.json",
    }
    report["falsification"] = falsify_frozen_probe(report, pack.baselines)
    report["execution"]["elapsed_sec"] = round(time.time() - t0, 2)
    schema_check_frozen_probe(report)
    _write_json_atomic(out_json, report)
    _backup_file_atomic(out_json, drive_backup_dir)
    print(f"Wrote {out_json}", flush=True)
    summary = {
        "elapsed_sec": report["execution"]["elapsed_sec"],
        "verdicts": {
            k: f"{v['n_pass']}/{v['n_checks']}" for k, v in report["falsification"]["verdicts_by_arm"].items()
        },
        "frozen_z_0_70": {
            k: f"{v['n_pass']}/{v['n_checks']}" for k, v in report["falsification"]["frozen_z"]["arms"].items()
        },
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
