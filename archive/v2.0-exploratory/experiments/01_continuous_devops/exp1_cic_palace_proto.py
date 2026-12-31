"""
Hypothesis #1 Prototype:
Counterfactual Intent Compensation (CIC) + Versioned Residual Memory Palace
+ Distilled Conscience Gate on a Frozen INTACT + SIGReg World Model.

Requirements: torch, numpy
Runtime: ~15-30s on CPU, ~3s on GPU (Colab T4).
"""

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 0. Reproducibility & Config
# ---------------------------------------------------------------------------
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ACT_LIMIT = 0.18       # Max L2 step size per transition
LATENT_DIM = 16        # SIGReg latent dimensionality
OBS_DIM = 32           # Nonlinear sensor observation dimensionality
CLIP_STEPS = 7         # 8-frame clips (T = 7), matching INTACT
GOAL_TOL = 0.06        # Success radius in physical arena [-1, 1]^2
EPISODE_STEPS = 25     # Evaluation horizon


# ---------------------------------------------------------------------------
# 1. Environment & Nonlinear Sensor Encoding (No Trivial z == pos)
# ---------------------------------------------------------------------------
BEACONS = np.array([
    [-0.9, -0.9], [-0.9, 0.9], [0.9, -0.9], [0.9, 0.9],
    [0.0, -0.95], [0.0, 0.95], [-0.95, 0.0], [0.95, 0.0],
    [-0.45, -0.45], [0.45, 0.45], [-0.45, 0.45], [0.45, -0.45],
], dtype=np.float32)  # 12 landmarks


def pos_to_obs(pos: np.ndarray) -> np.ndarray:
    """
    Maps 2D position (..., 2) -> 32D nonlinear observation (RBF beacon ranges
    + multi-frequency Fourier features) so the JEPA encoder must learn a genuine
    nonlinear latent space rather than an identity map.
    """
    pos = np.asarray(pos, dtype=np.float32)
    orig_shape = pos.shape[:-1]
    flat = pos.reshape(-1, 2)

    # 12 RBF beacon responses
    diffs = flat[:, None, :] - BEACONS[None, :, :]
    sq_dists = np.sum(diffs ** 2, axis=-1)
    rbf = np.exp(-sq_dists / 0.6)  # (N, 12)

    # 20 Fourier + quadratic sensor features
    x, y = flat[:, 0:1], flat[:, 1:2]
    feats = [
        rbf,
        np.sin(math.pi * x), np.cos(math.pi * x),
        np.sin(math.pi * y), np.cos(math.pi * y),
        np.sin(2 * math.pi * x), np.cos(2 * math.pi * x),
        np.sin(2 * math.pi * y), np.cos(2 * math.pi * y),
        np.sin(math.pi * (x + y)), np.cos(math.pi * (x + y)),
        np.sin(math.pi * (x - y)), np.cos(math.pi * (x - y)),
        x * y, x ** 2 - y ** 2,
        np.tanh(2 * x), np.tanh(2 * y),
        np.sin(0.5 * math.pi * x), np.cos(0.5 * math.pi * x),
        np.sin(0.5 * math.pi * y), np.cos(0.5 * math.pi * y),
    ]
    out = np.concatenate(feats, axis=-1)  # (N, 32)
    return out.reshape(*orig_shape, OBS_DIM)


def clip_action_l2(a: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    scale = np.minimum(1.0, ACT_LIMIT / (norm + 1e-8))
    return a * scale


class ArenaEnv:
    """2D continuous planar environment supporting unseen runtime disturbances."""

    def __init__(
        self,
        wind: Tuple[float, float] = (0.0, 0.0),
        gain: float = 1.0,
        rot_deg: float = 0.0,
    ):
        self.wind = np.array(wind, dtype=np.float32)
        self.gain = float(gain)
        rad = math.radians(rot_deg)
        self.rot = np.array(
            [[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]],
            dtype=np.float32,
        )

    def step(self, pos: np.ndarray, action: np.ndarray) -> np.ndarray:
        a = clip_action_l2(np.asarray(action, dtype=np.float32))
        eff_action = self.gain * (self.rot @ a)
        next_pos = np.clip(pos + eff_action + self.wind, -1.0, 1.0)
        return next_pos.astype(np.float32)


def generate_clean_clips(num_clips: int = 2400) -> Dict[str, torch.Tensor]:
    """
    Generates clean (undisturbed) 8-frame clips:
      - 50% random-action exploratory clips (full coverage for mu and m_local)
      - 50% goal-directed clips (clean multi-step intent for m_goal)
    """
    env = ArenaEnv()
    obs_list = np.zeros((num_clips, CLIP_STEPS + 1, OBS_DIM), dtype=np.float32)
    act_list = np.zeros((num_clips, CLIP_STEPS, 2), dtype=np.float32)
    is_goal = np.zeros((num_clips,), dtype=bool)

    for i in range(num_clips):
        pos = np.random.uniform(-0.85, 0.85, size=(2,)).astype(np.float32)
        obs_list[i, 0] = pos_to_obs(pos)

        if i < num_clips // 2:
            # Exploratory random actions inside L2 ball
            for t in range(CLIP_STEPS):
                angle = np.random.uniform(0, 2 * math.pi)
                radius = ACT_LIMIT * math.sqrt(np.random.uniform(0, 1))
                a = np.array([radius * math.cos(angle), radius * math.sin(angle)], dtype=np.float32)
                pos = env.step(pos, a)
                act_list[i, t] = a
                obs_list[i, t + 1] = pos_to_obs(pos)
        else:
            # Goal-reaching clip
            is_goal[i] = True
            goal = np.clip(
                pos + np.random.uniform(-0.9, 0.9, size=(2,)), -0.9, 0.9
            ).astype(np.float32)
            for t in range(CLIP_STEPS):
                a = clip_action_l2(goal - pos)
                pos = env.step(pos, a)
                act_list[i, t] = a
                obs_list[i, t + 1] = pos_to_obs(pos)

    return {
        "obs": torch.from_numpy(obs_list),
        "acts": torch.from_numpy(act_list),
        "is_goal": torch.from_numpy(is_goal),
    }


# ---------------------------------------------------------------------------
# 2. Mini-INTACT + SIGReg World Model
# ---------------------------------------------------------------------------
def sigreg_loss(z: torch.Tensor, num_slices: int = 64) -> torch.Tensor:
    """
    LeJEPA SIGReg: Epps-Pulley isotropic Gaussian characteristic-function test
    along random 1D unit projections so z ~ N(0, I).
    """
    d = z.shape[-1]
    dirs = F.normalize(torch.randn(d, num_slices, device=z.device), dim=0)
    proj = z @ dirs  # (N, S)
    t_grid = torch.linspace(-4.0, 4.0, 17, device=z.device)
    angles = proj.unsqueeze(-1) * t_grid  # (N, S, 17)
    cos_mean = torch.cos(angles).mean(dim=0)
    sin_mean = torch.sin(angles).mean(dim=0)
    target_cf = torch.exp(-0.5 * (t_grid ** 2))
    return (target_cf * ((cos_mean - target_cf) ** 2 + sin_mean ** 2)).mean()


class INTACTWorldModel(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, latent_dim: int = LATENT_DIM, hidden: int = 128):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder E_theta(obs) -> z
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, latent_dim),
        )

        # Residual Forward Predictor mu(z_t, a_t) -> z_{t+1}
        self.predictor_net = nn.Sequential(
            nn.Linear(latent_dim + 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, latent_dim),
        )

        # INTACT Shared Intent-to-Action Operator G_eta(z_t, m_t, z_t * m_t, A(a_{t-1}))
        self.act_embed = nn.Sequential(
            nn.Linear(2, latent_dim),
            nn.GELU(),
        )
        self.direct_head = nn.Sequential(
            nn.Linear(latent_dim * 4, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2),
        )

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def predict(self, z_t: torch.Tensor, a_t: torch.Tensor) -> torch.Tensor:
        return z_t + self.predictor_net(torch.cat([z_t, a_t], dim=-1))

    def direct_action(
        self, z_t: torch.Tensor, m_t: torch.Tensor, a_prev: torch.Tensor
    ) -> torch.Tensor:
        a_emb = self.act_embed(a_prev)
        x = torch.cat([z_t, m_t, z_t * m_t, a_emb], dim=-1)
        raw = self.direct_head(x)
        # Smoothly bound output inside the L2 ball of radius ACT_LIMIT
        norm = torch.norm(raw, dim=-1, keepdim=True) + 1e-8
        return (raw / norm) * torch.tanh(norm) * ACT_LIMIT


def train_world_model(
    epochs: int = 90, batch_size: int = 128, lr: float = 2e-3
) -> Tuple[INTACTWorldModel, Dict[str, float]]:
    print(f"[Train] Generating clean simulation clips on {DEVICE}...")
    train_data = generate_clean_clips(2400)
    val_data = generate_clean_clips(400)

    model = INTACTWorldModel().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = train_data["obs"].shape[0]
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        ep_loss = 0.0

        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            obs = train_data["obs"][idx].to(DEVICE)          # (B, 8, OBS_DIM)
            acts = train_data["acts"][idx].to(DEVICE)        # (B, 7, 2)
            is_goal = train_data["is_goal"][idx].to(DEVICE)  # (B,)
            bsz = obs.shape[0]

            z = model.encode(obs.reshape(-1, OBS_DIM)).reshape(bsz, CLIP_STEPS + 1, LATENT_DIM)
            z_t = z[:, :-1, :]
            z_next = z[:, 1:, :]
            z_goal = z[:, -1:, :].expand(-1, CLIP_STEPS, -1)

            a_prev = torch.cat(
                [torch.zeros(bsz, 1, 2, device=DEVICE), acts[:, :-1, :]], dim=1
            )
            # Dropout on a_prev so G_eta cannot cheat by copying previous action
            drop_mask = (torch.rand(bsz, CLIP_STEPS, 1, device=DEVICE) > 0.35).float()
            a_prev_in = a_prev * drop_mask

            # 1. Forward world-model prediction loss
            z_pred = model.predict(z_t.reshape(-1, LATENT_DIM), acts.reshape(-1, 2))
            loss_pred = F.mse_loss(z_pred, z_next.reshape(-1, LATENT_DIM))

            # 2. SIGReg isotropic Gaussian regularization
            loss_sig = sigreg_loss(z.reshape(-1, LATENT_DIM))

            # 3. INTACT attached local intent loss (shapes encoder features)
            a_local = model.direct_action(
                z_t.reshape(-1, LATENT_DIM),
                z_next.reshape(-1, LATENT_DIM),
                a_prev_in.reshape(-1, 2),
            )
            loss_local = F.mse_loss(a_local, acts.reshape(-1, 2))

            # 4. INTACT detached terminal goal intent loss (goal-directed clips)
            g_mask = is_goal.unsqueeze(1).expand(-1, CLIP_STEPS).reshape(-1)
            if g_mask.any():
                a_goal = model.direct_action(
                    z_t.reshape(-1, LATENT_DIM)[g_mask].detach(),
                    z_goal.reshape(-1, LATENT_DIM)[g_mask].detach(),
                    a_prev_in.reshape(-1, 2)[g_mask],
                )
                loss_goal = F.mse_loss(a_goal, acts.reshape(-1, 2)[g_mask])
            else:
                loss_goal = torch.tensor(0.0, device=DEVICE)

            loss = loss_pred + 2.0 * loss_sig + 25.0 * loss_local + 25.0 * loss_goal
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item()

        sched.step()
        if ep in (1, 30, 60, epochs):
            print(
                f"  Epoch {ep:3d}/{epochs} | total={ep_loss / (n / batch_size):.4f} "
                f"| pred={loss_pred.item():.4f} | sigreg={loss_sig.item():.4f} "
                f"| local={loss_local.item():.5f} | goal={loss_goal.item():.5f}"
            )

    # Freeze entire model — ZERO weight updates during all runtime stress tests
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Calibrate Conscience Gate thresholds from clean validation statistics
    with torch.no_grad():
        v_obs = val_data["obs"].to(DEVICE)
        v_acts = val_data["acts"].to(DEVICE)
        vb = v_obs.shape[0]
        vz = model.encode(v_obs.reshape(-1, OBS_DIM)).reshape(vb, CLIP_STEPS + 1, LATENT_DIM)
        vz_flat = vz.reshape(-1, LATENT_DIM)

        # SIGReg radial norm distribution (Channel 3 OOD calibration)
        norms = torch.norm(vz_flat, dim=-1)
        norm_mean, norm_std = norms.mean().item(), norms.std().item()

        # Clean 1-step forward prediction residual distribution (Channel 2 calibration)
        vz_pred = model.predict(vz[:, :-1, :].reshape(-1, LATENT_DIM), v_acts.reshape(-1, 2))
        pred_errs = torch.norm(vz_pred - vz[:, 1:, :].reshape(-1, LATENT_DIM), dim=-1)
        err_mean, err_std = pred_errs.mean().item(), pred_errs.std().item()

    calib = {
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "tau_ood": norm_mean + 2.5 * norm_std,
        "tau_surprise": max(err_mean + 4.5 * err_std, 0.22),
    }
    print(
        f"[Train] Frozen in {time.perf_counter() - t0:.1f}s | "
        f"SIGReg ||z|| = {norm_mean:.2f} +/- {norm_std:.2f} (expected ~{math.sqrt(LATENT_DIM):.2f}) | "
        f"tau_ood={calib['tau_ood']:.2f} | tau_surprise={calib['tau_surprise']:.3f}\n"
    )
    return model, calib


# ---------------------------------------------------------------------------
# 3. Versioned Residual Memory Palace (Append-Only + DuckIR Pruning + Backtrack)
# ---------------------------------------------------------------------------
@dataclass
class ResidualMemoryNode:
    node_id: str
    r_bar: torch.Tensor
    supersedes_id: Optional[str]
    replacement_reason: str
    status: str  # "active" | "superseded"
    immutable_root: bool = False


class VersionedResidualMemoryPalace:
    """
    Append-only versioned residual store:
      - Immutable root prior `v0` (r_bar = 0) is never deleted or overwritten.
      - Default retrieval prunes `status == "superseded"` nodes (DuckIR pattern).
      - Causal surprise spikes first walk `supersedes_id` to backtrack if a
        prior physical regime returned; otherwise append a new active patch.
    """

    def __init__(self, latent_dim: int, tau_surprise: float):
        self.latent_dim = latent_dim
        self.tau_surprise = tau_surprise
        self.nodes: Dict[str, ResidualMemoryNode] = {}
        self.order: List[str] = []

        root = ResidualMemoryNode(
            node_id="v0",
            r_bar=torch.zeros(1, latent_dim, device=DEVICE),
            supersedes_id=None,
            replacement_reason="clean_sim_prior",
            status="active",
            immutable_root=True,
        )
        self.nodes[root.node_id] = root
        self.order.append(root.node_id)

        # Short buffer to confirm persistent drift before committing a new version
        self._pending_residuals: List[torch.Tensor] = []

    def query_active(self) -> ResidualMemoryNode:
        # DuckIR-style status pruning: only active partitions are scanned
        for nid in reversed(self.order):
            node = self.nodes[nid]
            if node.status == "active":
                return node
        return self.nodes["v0"]

    def _append_version(self, r_bar: torch.Tensor, reason: str) -> ResidualMemoryNode:
        old = self.query_active()
        old.status = "superseded"
        new_id = f"v{len(self.order)}"
        node = ResidualMemoryNode(
            node_id=new_id,
            r_bar=r_bar.detach().clone(),
            supersedes_id=old.node_id,
            replacement_reason=reason,
            status="active",
            immutable_root=False,
        )
        self.nodes[new_id] = node
        self.order.append(new_id)
        return node

    def observe_transition(
        self, z_t: torch.Tensor, a_t: torch.Tensor, z_next: torch.Tensor, model: INTACTWorldModel
    ) -> Tuple[float, torch.Tensor]:
        """
        Observes real transition (z_t, a_t -> z_next), computes factual residual
        r_t = z_next - mu(z_t, a_t), checks surprise against active patch, and
        either backtracks along supersedes_id or appends a new active patch.
        Returns (causal_surprise_after_active_patch, raw_r_t).
        """
        r_t = z_next - model.predict(z_t, a_t)
        active = self.query_active()
        active_err = torch.norm(r_t - active.r_bar).item()

        if active_err > self.tau_surprise:
            # 1. Walk supersedes_id chain to test whether a prior regime returned
            best_ancestor = None
            best_anc_err = active_err
            cursor_id = active.supersedes_id
            while cursor_id is not None:
                anc = self.nodes[cursor_id]
                anc_err = torch.norm(r_t - anc.r_bar).item()
                if anc_err < best_anc_err:
                    best_anc_err = anc_err
                    best_ancestor = anc
                cursor_id = anc.supersedes_id

            if best_ancestor is not None and best_anc_err < min(self.tau_surprise, 0.45 * active_err):
                self._pending_residuals.clear()
                self._append_version(
                    best_ancestor.r_bar,
                    reason=f"backtrack_to_{best_ancestor.node_id}_after_surprise({active_err:.2f}->{best_anc_err:.2f})",
                )
            else:
                # 2. Confirm persistent unseen drift over 2 steps before appending patch
                self._pending_residuals.append(r_t.detach())
                if len(self._pending_residuals) >= 2:
                    # Only commit if residuals are directionally consistent (additive-like)
                    r1, r2 = self._pending_residuals[-2], self._pending_residuals[-1]
                    cos_sim = F.cosine_similarity(r1, r2).item()
                    if cos_sim > 0.5:
                        r_avg = 0.5 * (r1 + r2)
                        self._append_version(
                            r_avg,
                            reason=f"persistent_drift_patch(surprise={active_err:.2f},cos={cos_sim:.2f})",
                        )
                        self._pending_residuals.clear()
                    else:
                        self._pending_residuals = [r2]
        else:
            self._pending_residuals.clear()
            # Mild EMA refinement on non-root active drift patches
            if not active.immutable_root:
                active.r_bar = 0.8 * active.r_bar + 0.2 * r_t.detach()

        return active_err, r_t

    def format_lineage(self) -> str:
        lines = []
        for nid in self.order:
            n = self.nodes[nid]
            lines.append(
                f"  {n.node_id:3s} [{n.status:10s}] supersedes={str(n.supersedes_id):4s} "
                f"||r_bar||={torch.norm(n.r_bar).item():.3f} | reason={n.replacement_reason}"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Controllers (Vanilla Direct, Guarded 384, CF-Guarded 384, CIC-Direct, Ours)
# ---------------------------------------------------------------------------
def guarded_search_384(
    model: INTACTWorldModel,
    z_t: torch.Tensor,
    z_goal: torch.Tensor,
    a_seed: torch.Tensor,
    r_bar: Optional[torch.Tensor] = None,
    num_candidates: int = 384,
) -> torch.Tensor:
    """
    INTACT Guarded 384-candidate local + global action search.
    When r_bar is provided, evaluates counterfactual outcome mu(z_t, a) + r_bar.
    """
    n_local = num_candidates // 2
    n_global = num_candidates - n_local

    # Local perturbations around seed action
    local_cands = a_seed + torch.randn(n_local, 2, device=DEVICE) * 0.08
    local_cands[0] = a_seed.squeeze(0)

    # Global uniform coverage inside L2 ball
    angles = torch.rand(n_global, device=DEVICE) * (2 * math.pi)
    radii = ACT_LIMIT * torch.sqrt(torch.rand(n_global, device=DEVICE))
    global_cands = torch.stack([radii * torch.cos(angles), radii * torch.sin(angles)], dim=-1)

    cands = torch.cat([local_cands, global_cands], dim=0)
    norms = torch.norm(cands, dim=-1, keepdim=True)
    cands = cands * torch.clamp(ACT_LIMIT / (norms + 1e-8), max=1.0)

    z_rep = z_t.expand(num_candidates, -1)
    z_pred = model.predict(z_rep, cands)
    if r_bar is not None:
        z_pred = z_pred + r_bar

    dists = torch.norm(z_pred - z_goal, dim=-1)
    best_idx = torch.argmin(dists)
    return cands[best_idx : best_idx + 1]


def run_episode(
    model: INTACTWorldModel,
    env: ArenaEnv,
    start_pos: np.ndarray,
    goal_pos: np.ndarray,
    mode: str,
    calib: Dict[str, float],
    palace: Optional[VersionedResidualMemoryPalace] = None,
) -> Dict[str, float]:
    """
    Modes:
      - 'vanilla_direct' : Frozen INTACT Direct, no residual compensation
      - 'vanilla_guarded': 384-candidate search over biased mu(z, a)
      - 'cf_guarded'     : 384-candidate search over mu(z, a) + r_bar (slow upper bound)
      - 'cic_direct'     : Unguarded Counterfactual Intent Compensation (z_goal - r_bar)
      - 'ours_conscience': CIC-Direct + Versioned Memory Palace + Conscience OOD/Surprise Gate
    """
    pos = start_pos.copy()
    z_goal = model.encode(torch.from_numpy(pos_to_obs(goal_pos)).unsqueeze(0).to(DEVICE))
    a_prev = torch.zeros(1, 2, device=DEVICE)

    # Local EMA residual for stateless modes ('cf_guarded', 'cic_direct')
    local_r_bar = torch.zeros(1, LATENT_DIM, device=DEVICE)
    last_surprise = 0.0
    escalations = 0
    step_times_ms: List[float] = []

    with torch.no_grad():
        for step in range(EPISODE_STEPS):
            z_t = model.encode(torch.from_numpy(pos_to_obs(pos)).unsqueeze(0).to(DEVICE))

            t_start = time.perf_counter()

            if mode == "vanilla_direct":
                a_t = model.direct_action(z_t, z_goal, a_prev)

            elif mode == "vanilla_guarded":
                a_seed = model.direct_action(z_t, z_goal, a_prev)
                a_t = guarded_search_384(model, z_t, z_goal, a_seed, r_bar=None)

            elif mode == "cf_guarded":
                a_seed = model.direct_action(z_t, z_goal - local_r_bar, a_prev)
                a_t = guarded_search_384(model, z_t, z_goal, a_seed, r_bar=local_r_bar)

            elif mode == "cic_direct":
                z_virt = z_goal - local_r_bar
                a_t = model.direct_action(z_t, z_virt, a_prev)

            elif mode == "ours_conscience":
                assert palace is not None
                active_node = palace.query_active()
                r_bar = active_node.r_bar
                z_virt = z_goal - r_bar

                # Fast path: single-pass Counterfactual Intent Compensation
                a_cand = model.direct_action(z_t, z_virt, a_prev)

                # --- Layer 4 Distilled Conscience Gate ---
                # Channel 3: SIGReg isotropic Gaussian radial norm OOD check
                ood_trip = torch.norm(z_virt).item() > calib["tau_ood"]

                # Channel 2: Verify compensated forward outcome makes progress
                curr_dist = torch.norm(z_t - z_goal).item()
                pred_next = model.predict(z_t, a_cand) + r_bar
                pred_dist = torch.norm(pred_next - z_goal).item()
                stall_trip = (curr_dist > 0.35) and (pred_dist >= curr_dist * 0.99)

                # Instability trip (e.g., non-additive coupling where residual jumps every step)
                coupling_trip = last_surprise > calib["tau_surprise"] * 1.35

                if ood_trip or stall_trip or coupling_trip:
                    escalations += 1
                    a_t = guarded_search_384(model, z_t, z_goal, a_cand, r_bar=r_bar)
                else:
                    a_t = a_cand
            else:
                raise ValueError(f"Unknown mode: {mode}")

            step_times_ms.append((time.perf_counter() - t_start) * 1000.0)

            # Execute action in real (possibly disturbed) physics
            next_pos = env.step(pos, a_t.squeeze(0).cpu().numpy())
            z_next = model.encode(torch.from_numpy(pos_to_obs(next_pos)).unsqueeze(0).to(DEVICE))

            # Update residual estimate / Versioned Memory Palace
            if mode in ("cf_guarded", "cic_direct"):
                r_t = z_next - model.predict(z_t, a_t)
                local_r_bar = r_t if step == 0 else (0.5 * local_r_bar + 0.5 * r_t)
            elif mode == "ours_conscience":
                last_surprise, _ = palace.observe_transition(z_t, a_t, z_next, model)

            pos = next_pos
            a_prev = a_t

            if np.linalg.norm(pos - goal_pos) <= GOAL_TOL:
                break

    final_dist = float(np.linalg.norm(pos - goal_pos))
    return {
        "success": 1.0 if final_dist <= GOAL_TOL else 0.0,
        "final_dist": final_dist,
        "steps": float(step + 1),
        "ms_per_step": float(np.mean(step_times_ms)),
        "escalation_rate": escalations / float(step + 1),
    }


# ---------------------------------------------------------------------------
# 5. Full 5-Regime Ablation Runner
# ---------------------------------------------------------------------------
def sample_eval_tasks(num_tasks: int = 30, boundary_goals: bool = False) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(1234)
    tasks = []
    for _ in range(num_tasks):
        start = rng.uniform(-0.7, 0.7, size=(2,)).astype(np.float32)
        if boundary_goals:
            # Place goals near the arena rim to stress-test SIGReg OOD boundaries
            angle = rng.uniform(0, 2 * math.pi)
            goal = np.clip(np.array([0.88 * math.cos(angle), 0.88 * math.sin(angle)]), -0.92, 0.92).astype(np.float32)
        else:
            goal = rng.uniform(-0.75, 0.75, size=(2,)).astype(np.float32)
            while np.linalg.norm(goal - start) < 0.35:
                goal = rng.uniform(-0.75, 0.75, size=(2,)).astype(np.float32)
        tasks.append((start, goal))
    return tasks


def evaluate_regime(
    name: str,
    model: INTACTWorldModel,
    env: ArenaEnv,
    tasks: List[Tuple[np.ndarray, np.ndarray]],
    calib: Dict[str, float],
    shared_palace: Optional[VersionedResidualMemoryPalace] = None,
) -> VersionedResidualMemoryPalace:
    modes = ["vanilla_direct", "vanilla_guarded", "cf_guarded", "cic_direct", "ours_conscience"]
    palace = shared_palace if shared_palace is not None else VersionedResidualMemoryPalace(LATENT_DIM, calib["tau_surprise"])

    print(f"=== {name} ===")
    print(f"{'Controller':<18} | {'Success':>7} | {'FinalDist':>9} | {'Steps':>5} | {'ms/step':>7} | {'Esc%':>5}")
    print("-" * 68)

    for mode in modes:
        metrics = []
        for start, goal in tasks:
            m = run_episode(
                model, env, start, goal, mode=mode, calib=calib,
                palace=palace if mode == "ours_conscience" else None,
            )
            metrics.append(m)

        succ = 100.0 * np.mean([m["success"] for m in metrics])
        dist = np.mean([m["final_dist"] for m in metrics])
        steps = np.mean([m["steps"] for m in metrics])
        ms = np.mean([m["ms_per_step"] for m in metrics])
        esc = 100.0 * np.mean([m["escalation_rate"] for m in metrics])
        print(f"{mode:<18} | {succ:6.1f}% | {dist:9.4f} | {steps:5.1f} | {ms:7.3f} | {esc:4.1f}%")
    print()
    return palace


def main():
    model, calib = train_world_model()
    std_tasks = sample_eval_tasks(30, boundary_goals=False)
    rim_tasks = sample_eval_tasks(30, boundary_goals=True)

    # Regime A: Clean Simulation (Sanity Check)
    evaluate_regime(
        "Regime A: Clean Sim (No Disturbance)",
        model, ArenaEnv(), std_tasks, calib,
    )

    # Regime B: Persistent Additive Sim2Real Drift (Lateral Wind)
    # Use a persistent Memory Palace across episodes to test zero-shot recall on revisits
    palace_bc = VersionedResidualMemoryPalace(LATENT_DIM, calib["tau_surprise"])
    evaluate_regime(
        "Regime B: Persistent Additive Drift (Wind = [0.08, -0.06])",
        model, ArenaEnv(wind=(0.08, -0.06)), std_tasks, calib, shared_palace=palace_bc,
    )

    # Regime C: Non-Stationary Reversion (Wind ON -> Wind OFF)
    # Pass the SAME palace from Regime B so it starts with the wind patch active and must backtrack!
    evaluate_regime(
        "Regime C: Surface/Wind Reversion (Backtracking Test, Wind -> [0.0, 0.0])",
        model, ArenaEnv(wind=(0.0, 0.0)), std_tasks[:15], calib, shared_palace=palace_bc,
    )
    print("[Memory Palace Lineage across Regimes B -> C]")
    print(palace_bc.format_lineage())
    print()

    # Regime D1: Extreme Drift near Arena Boundary (Tests Channel 3 SIGReg OOD Gate)
    evaluate_regime(
        "Regime D1: Extreme Additive Drift + Rim Goals (Wind = [0.125, -0.095])",
        model, ArenaEnv(wind=(0.125, -0.095)), rim_tasks, calib,
    )

    # Regime D2: Candid Failure Boundary (70-deg Multiplicative Actuator Rotation)
    evaluate_regime(
        "Regime D2: Failure Boundary — Multiplicative Coupling (70 deg rot, 0.7x gain)",
        model, ArenaEnv(wind=(0.04, -0.03), gain=0.7, rot_deg=70.0), std_tasks, calib,
    )


if __name__ == "__main__":
    main()
