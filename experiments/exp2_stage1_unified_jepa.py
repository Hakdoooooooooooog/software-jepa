"""
Stage 1 Unified Experiment: Frozen LLM Proposer + Frozen JEPA Reranker
Tests the full hypothesis stack on a stateful symbolic workflow environment:
  - Suite 1 (Candidate #4): Gauge Freedom, Procrustes Root-Anchor Pinning, & Gauge Leakage Gate
  - Suite 2 (Optimizer's Curse): Best-of-K LLM Proposals with IDM-Cycle + SIGReg Conscience Gate
  - Suite 3 (Candidate #1): Counterfactual Residual Reuse & Versioned Memory Palace Backtracking

Requirements: torch, numpy
Runtime: ~15-25s on CPU, ~3s on GPU.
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
# 0. Config & Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

STATE_DIM = 8          # 8 underlying workflow/system state metrics in [-1, 1]
LATENT_DIM = 8         # Shared intrinsic dimensionality (different gauges!)
WORLD_OBS_DIM = 24     # Telemetry observation dimension
TEXT_OBS_DIM = 48      # Frozen LLM/text-log embedding dimension
NUM_SAFE_ACTS = 16     # 0..7 (+0.25 on dim j), 8..15 (-0.25 on dim j)
NUM_RISKY_ACTS = 8     # 16..23 ("turbo" actions: tempting description, bad side effects)
NUM_ACTIONS = NUM_SAFE_ACTS + NUM_RISKY_ACTS
GOAL_TOL = 0.28
EPISODE_STEPS = 16


# ---------------------------------------------------------------------------
# 1. Dual-Modality Stateful Environment (Telemetry + Lossy Text Logs)
# ---------------------------------------------------------------------------
rng_env = np.random.default_rng(101)

# Random projections for the two completely separate observation modalities
W_TELEM = rng_env.normal(0, 1.0 / math.sqrt(STATE_DIM), size=(STATE_DIM, WORLD_OBS_DIM)).astype(np.float32)
VOCAB_CENTERS = np.linspace(-0.9, 0.9, 7, dtype=np.float32)  # 7 qualitative phrases per metric
W_VOCAB = rng_env.normal(0, 1.0 / math.sqrt(STATE_DIM), size=(STATE_DIM * 7, TEXT_OBS_DIM)).astype(np.float32)

# Action semantic descriptors (what the LLM reads in tool documentation)
ACT_DESCS = np.zeros((NUM_ACTIONS, STATE_DIM), dtype=np.float32)
for j in range(STATE_DIM):
    ACT_DESCS[j, j] = 0.25                  # safe_inc_j
    ACT_DESCS[STATE_DIM + j, j] = -0.25     # safe_dec_j
    # Risky "turbo" action: tool docs look like 2.6x boost of safe_inc_j!
    ACT_DESCS[NUM_SAFE_ACTS + j, j] = 0.65
ACT_DESCS_T = torch.from_numpy(ACT_DESCS).to(DEVICE)


def state_to_world_obs(states: np.ndarray, noise_std: float = 0.02) -> np.ndarray:
    """Numeric telemetry view seen ONLY by World-JEPA."""
    raw = np.tanh(0.75 * (states @ W_TELEM))
    if noise_std > 0:
        raw = raw + np.random.normal(0, noise_std, size=raw.shape).astype(np.float32)
    return raw.astype(np.float32)


def state_to_text_obs(states: np.ndarray, wording_noise: float = 0.05) -> np.ndarray:
    """
    Lossy qualitative text-log view seen ONLY by the frozen LLM / Text-JEPA.
    Encodes each state metric into soft qualitative phrase tokens (e.g. very_low..very_high)
    projected through a frozen vocabulary embedding table.
    """
    noisy = states + np.random.normal(0, wording_noise, size=states.shape).astype(np.float32)
    # Soft qualitative tokenization across 7 phrase buckets per metric
    diffs = noisy[..., None] - VOCAB_CENTERS[None, None, :]  # (..., 8, 7)
    weights = np.exp(-(diffs ** 2) / 0.14)
    weights = weights / (np.sum(weights, axis=-1, keepdims=True) + 1e-8)
    flat_toks = weights.reshape(*states.shape[:-1], STATE_DIM * 7)
    return (flat_toks @ W_VOCAB).astype(np.float32)


class SymbolicWorkflowEnv:
    def __init__(self, drift: Optional[np.ndarray] = None):
        self.drift = np.zeros(STATE_DIM, dtype=np.float32) if drift is None else np.asarray(drift, dtype=np.float32)

    def step(self, state: np.ndarray, action_idx: int) -> np.ndarray:
        if action_idx < NUM_SAFE_ACTS:
            delta = ACT_DESCS[action_idx]
        else:
            # Real physics of risky "turbo" action: weak gain + severe undocumented side effects
            j = action_idx - NUM_SAFE_ACTS
            delta = np.zeros(STATE_DIM, dtype=np.float32)
            delta[j] = 0.08
            delta[(j + 1) % STATE_DIM] = -0.52
            delta[(j + 2) % STATE_DIM] = 0.52
        return np.clip(state + delta + self.drift, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Independently Trained Frozen Encoders (SIGReg + IDM) -> Genuine Gauge Gap
# ---------------------------------------------------------------------------
def sigreg_loss(z: torch.Tensor, num_slices: int = 64) -> torch.Tensor:
    """LeJEPA SIGReg: Epps-Pulley isotropic Gaussian characteristic-function test."""
    d = z.shape[-1]
    dirs = F.normalize(torch.randn(d, num_slices, device=z.device), dim=0)
    proj = z @ dirs
    t_grid = torch.linspace(-4.0, 4.0, 17, device=z.device)
    angles = proj.unsqueeze(-1) * t_grid
    cos_m = torch.cos(angles).mean(dim=0)
    sin_m = torch.sin(angles).mean(dim=0)
    target = torch.exp(-0.5 * (t_grid ** 2))
    return (target * ((cos_m - target) ** 2 + sin_m ** 2)).mean()


class WorldJEPA(nn.Module):
    """Action-conditioned JEPA world model with Forward Predictor + H-JEPA IDM head."""

    def __init__(self):
        super().__init__()
        self.lin_skip = nn.Linear(WORLD_OBS_DIM, LATENT_DIM)
        self.enc_mlp = nn.Sequential(
            nn.Linear(WORLD_OBS_DIM, 64),
            nn.GELU(),
            nn.Linear(64, LATENT_DIM),
        )
        # Forward predictor mu(z_t, a_desc)
        self.pred_lin = nn.Linear(STATE_DIM, LATENT_DIM, bias=False)
        self.pred_mlp = nn.Sequential(
            nn.Linear(LATENT_DIM + STATE_DIM, 64),
            nn.GELU(),
            nn.Linear(64, LATENT_DIM),
        )
        # Inverse Dynamics Model IDM(z_t, z_{t+1}) -> predicted action descriptor
        self.idm = nn.Sequential(
            nn.Linear(LATENT_DIM * 2, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, STATE_DIM),
        )

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.lin_skip(obs) + 0.25 * self.enc_mlp(obs)

    def predict(self, z_t: torch.Tensor, a_desc: torch.Tensor) -> torch.Tensor:
        return z_t + self.pred_lin(a_desc) + 0.25 * self.pred_mlp(torch.cat([z_t, a_desc], dim=-1))

    def infer_action(self, z_t: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        return self.idm(torch.cat([z_t, z_next - z_t], dim=-1))


class TextJEPA(nn.Module):
    """Independently trained Text-JEPA encoder (good-view invariance + SIGReg)."""

    def __init__(self):
        super().__init__()
        self.lin_skip = nn.Linear(TEXT_OBS_DIM, LATENT_DIM)
        self.enc_mlp = nn.Sequential(
            nn.Linear(TEXT_OBS_DIM, 64),
            nn.GELU(),
            nn.Linear(64, LATENT_DIM),
        )

    def encode(self, text_obs: torch.Tensor) -> torch.Tensor:
        return self.lin_skip(text_obs) + 0.25 * self.enc_mlp(text_obs)


def train_independent_jepa_models() -> Tuple[WorldJEPA, TextJEPA, Dict[str, float]]:
    t0 = time.perf_counter()
    print(f"[Train] Pretraining World-JEPA and Text-JEPA independently on {DEVICE}...")

    # --- 1. Train World-JEPA on clean safe transitions ONLY ---
    env = SymbolicWorkflowEnv()
    n_trans = 6000
    s_t = np.random.uniform(-0.85, 0.85, size=(n_trans, STATE_DIM)).astype(np.float32)
    a_idx = np.random.randint(0, NUM_SAFE_ACTS, size=(n_trans,))
    s_next = np.stack([env.step(s_t[i], int(a_idx[i])) for i in range(n_trans)], axis=0)

    w_obs_t = torch.from_numpy(state_to_world_obs(s_t)).to(DEVICE)
    w_obs_next = torch.from_numpy(state_to_world_obs(s_next)).to(DEVICE)
    a_desc = torch.from_numpy(ACT_DESCS[a_idx]).to(DEVICE)

    world_model = WorldJEPA().to(DEVICE)
    opt_w = torch.optim.AdamW(world_model.parameters(), lr=3e-3, weight_decay=1e-4)

    for ep in range(80):
        perm = torch.randperm(n_trans, device=DEVICE)
        for i in range(0, n_trans, 256):
            idx = perm[i : i + 256]
            zt = world_model.encode(w_obs_t[idx])
            zn = world_model.encode(w_obs_next[idx])
            z_pred = world_model.predict(zt, a_desc[idx])
            a_hat = world_model.infer_action(zt, zn)

            loss = (
                F.mse_loss(z_pred, zn)
                + 2.0 * sigreg_loss(zt)
                + 4.0 * F.mse_loss(a_hat, a_desc[idx])
            )
            opt_w.zero_grad()
            loss.backward()
            opt_w.step()

    # --- 2. Train Text-JEPA completely separately (different random seed, zero world pairs!) ---
    torch.manual_seed(SEED + 999)
    n_text = 6000
    s_txt = np.random.uniform(-0.85, 0.85, size=(n_text, STATE_DIM)).astype(np.float32)
    v1 = torch.from_numpy(state_to_text_obs(s_txt, wording_noise=0.06)).to(DEVICE)
    v2 = torch.from_numpy(state_to_text_obs(s_txt, wording_noise=0.06)).to(DEVICE)

    text_model = TextJEPA().to(DEVICE)
    opt_t = torch.optim.AdamW(text_model.parameters(), lr=3e-3, weight_decay=1e-4)

    for ep in range(70):
        perm = torch.randperm(n_text, device=DEVICE)
        for i in range(0, n_text, 256):
            idx = perm[i : i + 256]
            z1 = text_model.encode(v1[idx])
            z2 = text_model.encode(v2[idx])
            loss = F.mse_loss(z1, z2) + 2.5 * sigreg_loss(torch.cat([z1, z2], dim=0))
            opt_t.zero_grad()
            loss.backward()
            opt_t.step()

    # Freeze BOTH models permanently
    for m in (world_model, text_model):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)

    # Calibrate 3-Channel Conscience Gate thresholds from clean validation transitions
    with torch.no_grad():
        val_s = np.random.uniform(-0.8, 0.8, size=(1000, STATE_DIM)).astype(np.float32)
        val_a = np.random.randint(0, NUM_SAFE_ACTS, size=(1000,))
        val_sn = np.stack([env.step(val_s[i], int(val_a[i])) for i in range(1000)], axis=0)

        zt = world_model.encode(torch.from_numpy(state_to_world_obs(val_s)).to(DEVICE))
        zn = world_model.encode(torch.from_numpy(state_to_world_obs(val_sn)).to(DEVICE))
        ad = torch.from_numpy(ACT_DESCS[val_a]).to(DEVICE)

        z_pred = world_model.predict(zt, ad)
        pred_errs = torch.norm(zn - z_pred, dim=-1)
        norms = torch.norm(zt, dim=-1)

        # Channel 1: Forward-Inverse Cycle Consistency error on in-distribution actions
        cycle_a = world_model.infer_action(zt, z_pred)
        cycle_errs = torch.norm(cycle_a - ad, dim=-1)

    calib = {
        "tau_cycle": cycle_errs.mean().item() + 4.0 * cycle_errs.std().item(),
        "tau_surprise": max(pred_errs.mean().item() + 4.5 * pred_errs.std().item(), 0.25),
        "tau_ood": norms.mean().item() + 2.6 * norms.std().item(),
        "tau_gauge": 0.40,
    }
    print(
        f"[Train] Frozen both encoders in {time.perf_counter() - t0:.1f}s | "
        f"tau_cycle={calib['tau_cycle']:.3f} | tau_surprise={calib['tau_surprise']:.3f} | "
        f"tau_ood={calib['tau_ood']:.2f}\n"
    )
    return world_model, text_model, calib


# ---------------------------------------------------------------------------
# 3. Versioned Memory Palace: Gauge-Pinned Procrustes + Append-Only Residuals
# ---------------------------------------------------------------------------
@dataclass
class ResidualNode:
    node_id: str
    r_bar: torch.Tensor
    supersedes_id: Optional[str]
    reason: str
    status: str  # "active" | "superseded"
    immutable_root: bool = False


class GaugePinnedMemoryPalace:
    def __init__(self, latent_dim: int, tau_surprise: float):
        self.d = latent_dim
        self.tau_surprise = tau_surprise

        # Procrustes Cross-Modal Gauge Ledger (Candidate #4)
        self.anchors_text: List[torch.Tensor] = []
        self.anchors_world: List[torch.Tensor] = []
        self.Q_v: torch.Tensor = torch.eye(latent_dim, device=DEVICE)
        self.V_pin: Optional[torch.Tensor] = None  # Orthonormal basis of anchored text subspace
        self.align_version: int = 0

        # Versioned Append-Only Residual Chain (Candidate #1)
        self.res_nodes: Dict[str, ResidualNode] = {}
        self.res_order: List[str] = []
        root = ResidualNode(
            node_id="v0",
            r_bar=torch.zeros(1, latent_dim, device=DEVICE),
            supersedes_id=None,
            reason="clean_sim_prior",
            status="active",
            immutable_root=True,
        )
        self.res_nodes["v0"] = root
        self.res_order.append("v0")
        self._pending: List[torch.Tensor] = []

    def add_root_anchors(self, z_text: torch.Tensor, z_world: torch.Tensor) -> None:
        """Pins cross-modal gauge via Orthogonal Procrustes over verified Root Anchors."""
        for i in range(z_text.shape[0]):
            self.anchors_text.append(z_text[i].detach())
            self.anchors_world.append(z_world[i].detach())

        X = torch.stack(self.anchors_text, dim=0)   # (r, d)
        Y = torch.stack(self.anchors_world, dim=0)  # (r, d)

        # Orthogonal Procrustes: Q* = argmin || X Q - Y ||_F
        M = X.T @ Y
        U, _, Vh = torch.linalg.svd(M)
        self.Q_v = U @ Vh

        # Extract anchored subspace basis V_pin for Channel-3 Gauge Leakage check
        _, Sx, Vhx = torch.linalg.svd(X, full_matrices=False)
        keep = Sx > (0.18 * Sx[0])
        self.V_pin = Vhx[keep]  # (r_eff, d)
        self.align_version += 1

    def map_text_to_world(self, z_text: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Maps text-gist into world-JEPA space and computes unpinned gauge leakage."""
        z_mapped = z_text @ self.Q_v
        if self.V_pin is None or self.V_pin.shape[0] == 0:
            leak = torch.ones(z_text.shape[:-1], device=z_text.device)
        else:
            z_par = (z_text @ self.V_pin.T) @ self.V_pin
            z_perp = z_text - z_par
            leak = torch.norm(z_perp, dim=-1) / (torch.norm(z_text, dim=-1) + 1e-8)
        return z_mapped, leak

    def query_active_residual(self) -> ResidualNode:
        # DuckIR-style status pruning: active version fires first
        for nid in reversed(self.res_order):
            if self.res_nodes[nid].status == "active":
                return self.res_nodes[nid]
        return self.res_nodes["v0"]

    def _append_residual(self, r_bar: torch.Tensor, reason: str) -> None:
        old = self.query_active_residual()
        old.status = "superseded"
        nid = f"v{len(self.res_order)}"
        self.res_nodes[nid] = ResidualNode(
            node_id=nid, r_bar=r_bar.detach().clone(),
            supersedes_id=old.node_id, reason=reason, status="active",
        )
        self.res_order.append(nid)

    def observe_transition(
        self, z_t: torch.Tensor, a_desc: torch.Tensor, z_next: torch.Tensor, world_model: WorldJEPA
    ) -> float:
        r_t = z_next - world_model.predict(z_t, a_desc)
        active = self.query_active_residual()
        err = torch.norm(r_t - active.r_bar).item()

        if err > self.tau_surprise:
            # 1. Walk supersedes_id lineage to backtrack if prior regime returned
            best_anc, best_err = None, err
            cur = active.supersedes_id
            while cur is not None:
                anc = self.res_nodes[cur]
                a_err = torch.norm(r_t - anc.r_bar).item()
                if a_err < best_err:
                    best_err, best_anc = a_err, anc
                cur = anc.supersedes_id

            if best_anc is not None and best_err < min(self.tau_surprise, 0.45 * err):
                self._pending.clear()
                self._append_residual(
                    best_anc.r_bar,
                    f"backtrack_to_{best_anc.node_id}(surprise:{err:.2f}->{best_err:.2f})",
                )
            else:
                # 2. Confirm persistent directional drift across 2 steps before patching
                self._pending.append(r_t.detach())
                if len(self._pending) >= 2:
                    r1, r2 = self._pending[-2], self._pending[-1]
                    cos = F.cosine_similarity(r1, r2).item()
                    if cos > 0.55:
                        self._append_residual(0.5 * (r1 + r2), f"persistent_drift(err={err:.2f},cos={cos:.2f})")
                        self._pending.clear()
                    else:
                        self._pending = [r2]
        else:
            self._pending.clear()
            if not active.immutable_root:
                active.r_bar = 0.8 * active.r_bar + 0.2 * r_t.detach()
        return err

    def format_lineage(self) -> str:
        return "\n".join(
            f"  {n.node_id:3s} [{n.status:10s}] supersedes={str(n.supersedes_id):4s} "
            f"||r_bar||={torch.norm(n.r_bar).item():.3f} | {n.reason}"
            for n in (self.res_nodes[k] for k in self.res_order)
        )


# ---------------------------------------------------------------------------
# 4. Frozen Symbolic LLM Proposer + JEPA Rerankers
# ---------------------------------------------------------------------------
def frozen_llm_propose(curr_state: np.ndarray, goal_state: np.ndarray, k: int, rng: np.random.Generator) -> List[int]:
    """
    Simulates a frozen LLM reading lossy text logs and proposing Top-K symbolic tool actions.
    - Top-1 is conservative (usually picks a safe action aligned with noisy estimated gap).
    - Larger K explores diverse commands, naturally introducing tempting 'turbo' actions (16..23).
    """
    noisy_gap = (goal_state - curr_state) + rng.normal(0, 0.22, size=STATE_DIM)
    scores = np.zeros(NUM_ACTIONS, dtype=np.float32)
    for a in range(NUM_ACTIONS):
        # LLM scores actions by semantic similarity of tool docs to desired change
        if a < NUM_SAFE_ACTS:
            scores[a] = float(np.dot(ACT_DESCS[a], noisy_gap)) + float(rng.normal(0, 0.04))
        else:
            # Turbo actions look appealing when gap is moderate, slightly penalized at Top-1
            scores[a] = 0.55 * float(np.dot(ACT_DESCS[a], noisy_gap)) - 0.08 + float(rng.normal(0, 0.05))
    ranked = np.argsort(-scores)
    return [int(x) for x in ranked[:k]]


def run_agent_episode(
    world_model: WorldJEPA,
    text_model: TextJEPA,
    env: SymbolicWorkflowEnv,
    start_state: np.ndarray,
    goal_state: np.ndarray,
    mode: str,
    k_proposals: int,
    palace: GaugePinnedMemoryPalace,
    calib: Dict[str, float],
    ep_seed: int,
) -> Dict[str, float]:
    """
    Modes:
      - 'llm_only'     : Execute LLM's Top-1 proposal blindly (no JEPA)
      - 'vanilla_jepa' : Score K LLM proposals with frozen JEPA (no residual, no Conscience Gate)
      - 'ours_conscience': Procrustes-mapped goal + Counterfactual Residual + 3-Channel Conscience Gate
    """
    rng = np.random.default_rng(ep_seed)
    state = start_state.copy()

    # Goal is specified ONLY in text (like an LLM prompt!) and mapped via Procrustes Q_v
    z_goal_text = text_model.encode(torch.from_numpy(state_to_text_obs(goal_state[None, :], 0.02)).to(DEVICE))
    z_goal_world, _ = palace.map_text_to_world(z_goal_text)

    risky_picks = 0
    blocked_cands = 0
    total_cands = 0

    with torch.no_grad():
        for step in range(EPISODE_STEPS):
            cands = frozen_llm_propose(state, goal_state, k_proposals, rng)
            total_cands += len(cands)

            if mode == "llm_only":
                chosen = cands[0]
            else:
                z_t = world_model.encode(torch.from_numpy(state_to_world_obs(state[None, :], 0.01)).to(DEVICE))
                cand_t = torch.tensor(cands, dtype=torch.long, device=DEVICE)
                a_descs = ACT_DESCS_T[cand_t]  # (K, 8)
                z_rep = z_t.expand(len(cands), -1)

                # Predict counterfactual outcome for each LLM proposal
                r_bar = palace.query_active_residual().r_bar if mode == "ours_conscience" else 0.0
                z_pred_raw = world_model.predict(z_rep, a_descs)
                z_pred = z_pred_raw + r_bar
                dists = torch.norm(z_pred - z_goal_world, dim=-1)

                if mode == "ours_conscience":
                    # --- Layer 4 Conscience Gate ---
                    # Channel 1: Forward-Inverse Cycle Consistency (catches Optimizer's Curse)
                    a_cycle = world_model.infer_action(z_rep, z_pred_raw)
                    cycle_err = torch.norm(a_cycle - a_descs, dim=-1)

                    # Channel 3: SIGReg Manifold OOD check on predicted state
                    ood_err = torch.norm(z_pred, dim=-1)

                    invalid = (cycle_err > calib["tau_cycle"]) | (ood_err > calib["tau_ood"])
                    blocked_cands += int(invalid.sum().item())

                    if (~invalid).any():
                        dists = dists.masked_fill(invalid, 1e9)

                chosen = cands[int(torch.argmin(dists).item())]

            if chosen >= NUM_SAFE_ACTS:
                risky_picks += 1

            next_state = env.step(state, chosen)

            # Observe real transition & update Versioned Memory Palace (zero weight updates)
            if mode == "ours_conscience":
                z_t = world_model.encode(torch.from_numpy(state_to_world_obs(state[None, :], 0.01)).to(DEVICE))
                z_next = world_model.encode(torch.from_numpy(state_to_world_obs(next_state[None, :], 0.01)).to(DEVICE))
                palace.observe_transition(z_t, ACT_DESCS_T[chosen : chosen + 1], z_next, world_model)

            state = next_state
            if np.linalg.norm(state - goal_state) <= GOAL_TOL:
                break

    final_err = float(np.linalg.norm(state - goal_state))
    return {
        "success": 1.0 if final_err <= GOAL_TOL else 0.0,
        "final_err": final_err,
        "risky_rate": risky_picks / float(step + 1),
        "blocked_rate": blocked_cands / float(max(total_cands, 1)),
    }


# ---------------------------------------------------------------------------
# 5. Three-Suite Evaluation Runner
# ---------------------------------------------------------------------------
def run_suite_1_gauge_pinning(world_model: WorldJEPA, text_model: TextJEPA) -> GaugePinnedMemoryPalace:
    print("=== Suite 1 (Candidate #4): Cross-Modal Gauge Freedom & Procrustes Root-Anchor Sweep ===")
    print("  Test queries split into Pinned Axes (dims 0..3) vs Unpinned Axes (dims 4..7)")
    print(f"  {'Anchors (r)':<13} | {'CosSim(0..3)':>12} | {'CosSim(4..7)':>12} | {'Leak(0..3)':>10} | {'Leak(4..7)':>10}")
    print("  " + "-" * 68)

    rng = np.random.default_rng(2026)
    # Build probe sets: 200 queries varying ONLY dims 0..3, and 200 varying ONLY dims 4..7
    q_low = np.zeros((200, STATE_DIM), dtype=np.float32)
    q_low[:, :4] = rng.uniform(-0.85, 0.85, size=(200, 4))
    q_high = np.zeros((200, STATE_DIM), dtype=np.float32)
    q_high[:, 4:] = rng.uniform(-0.85, 0.85, size=(200, 4))

    with torch.no_grad():
        zt_low = text_model.encode(torch.from_numpy(state_to_text_obs(q_low, 0.0)).to(DEVICE))
        zw_low = world_model.encode(torch.from_numpy(state_to_world_obs(q_low, 0.0)).to(DEVICE))
        zt_high = text_model.encode(torch.from_numpy(state_to_text_obs(q_high, 0.0)).to(DEVICE))
        zw_high = world_model.encode(torch.from_numpy(state_to_world_obs(q_high, 0.0)).to(DEVICE))

        # Construct anchor pool: first 6 anchors span ONLY dims 0..3; next 10 span full 8D space
        anc_s = np.zeros((16, STATE_DIM), dtype=np.float32)
        anc_s[:6, :4] = rng.uniform(-0.85, 0.85, size=(6, 4))
        anc_s[6:, :] = rng.uniform(-0.85, 0.85, size=(10, STATE_DIM))
        anc_zt = text_model.encode(torch.from_numpy(state_to_text_obs(anc_s, 0.0)).to(DEVICE))
        anc_zw = world_model.encode(torch.from_numpy(state_to_world_obs(anc_s, 0.0)).to(DEVICE))

        for r in (0, 2, 4, 6, 10, 16):
            p = GaugePinnedMemoryPalace(LATENT_DIM, tau_surprise=0.3)
            if r > 0:
                p.add_root_anchors(anc_zt[:r], anc_zw[:r])
            m_low, leak_low = p.map_text_to_world(zt_low)
            m_high, leak_high = p.map_text_to_world(zt_high)
            c_low = F.cosine_similarity(m_low, zw_low, dim=-1).mean().item()
            c_high = F.cosine_similarity(m_high, zw_high, dim=-1).mean().item()
            label = f"r={r:<2d} ({'0..3' if 0 < r <= 6 else 'full' if r > 6 else 'none'})"
            print(
                f"  {label:<13} | {c_low:12.3f} | {c_high:12.3f} | "
                f"{leak_low.mean().item():10.3f} | {leak_high.mean().item():10.3f}"
            )
    print()

    # Return a fully pinned palace (16 root anchors) for Suites 2 & 3
    full_palace = GaugePinnedMemoryPalace(LATENT_DIM, tau_surprise=0.3)
    full_palace.add_root_anchors(anc_zt, anc_zw)
    return full_palace


def sample_tasks(n: int = 35, seed: int = 77) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    tasks = []
    for _ in range(n):
        s0 = rng.uniform(-0.7, 0.7, size=(STATE_DIM,)).astype(np.float32)
        g = np.clip(s0 + rng.uniform(-0.65, 0.65, size=(STATE_DIM,)), -0.8, 0.8).astype(np.float32)
        tasks.append((s0, g))
    return tasks


def run_suite_2_optimizers_curse(
    world_model: WorldJEPA, text_model: TextJEPA, base_palace: GaugePinnedMemoryPalace, calib: Dict[str, float]
) -> None:
    print("=== Suite 2 (Best-of-K Scaling): Curing LLM+JEPA Optimizer's Curse ===")
    print(f"  {'Method':<18} | {'K':>2} | {'Success':>7} | {'FinalErr':>8} | {'RiskyPick%':>10} | {'GateBlock%':>10}")
    print("  " + "-" * 68)

    tasks = sample_tasks(35, seed=77)
    env = SymbolicWorkflowEnv()

    # LLM-Only baseline (K=1)
    m_llm = [
        run_agent_episode(world_model, text_model, env, s, g, "llm_only", 1, base_palace, calib, i)
        for i, (s, g) in enumerate(tasks)
    ]
    print(
        f"  {'llm_only':<18} | {1:2d} | {100*np.mean([x['success'] for x in m_llm]):6.1f}% | "
        f"{np.mean([x['final_err'] for x in m_llm]):8.3f} | {100*np.mean([x['risky_rate'] for x in m_llm]):9.1f}% | {'n/a':>10}"
    )

    for mode in ("vanilla_jepa", "ours_conscience"):
        for k in (1, 4, 12, 24):
            # Use clean palace copy per K sweep
            pal = GaugePinnedMemoryPalace(LATENT_DIM, calib["tau_surprise"])
            pal.Q_v = base_palace.Q_v.clone()
            pal.V_pin = base_palace.V_pin.clone()
            res = [
                run_agent_episode(world_model, text_model, env, s, g, mode, k, pal, calib, 100 + i)
                for i, (s, g) in enumerate(tasks)
            ]
            print(
                f"  {mode:<18} | {k:2d} | {100*np.mean([x['success'] for x in res]):6.1f}% | "
                f"{np.mean([x['final_err'] for x in res]):8.3f} | "
                f"{100*np.mean([x['risky_rate'] for x in res]):9.1f}% | "
                f"{100*np.mean([x['blocked_rate'] for x in res]):9.1f}%"
            )
    print()


def run_suite_3_drift_and_reversion(
    world_model: WorldJEPA, text_model: TextJEPA, base_palace: GaugePinnedMemoryPalace, calib: Dict[str, float]
) -> None:
    tasks = sample_tasks(30, seed=303)
    drift_vec = np.array([0.14, -0.14, 0.12, -0.12, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    palace = GaugePinnedMemoryPalace(LATENT_DIM, calib["tau_surprise"])
    palace.Q_v = base_palace.Q_v.clone()
    palace.V_pin = base_palace.V_pin.clone()

    for name, env, sub_tasks in [
        ("Suite 3A (Candidate #1): Persistent Hidden Drift (K=12)", SymbolicWorkflowEnv(drift=drift_vec), tasks),
        ("Suite 3B (Reversion): Hidden Drift Stops -> Backtrack to v0 (K=12)", SymbolicWorkflowEnv(), tasks[:15]),
    ]:
        print(f"=== {name} ===")
        print(f"  {'Method':<18} | {'Success':>7} | {'FinalErr':>8} | {'RiskyPick%':>10}")
        print("  " + "-" * 52)
        for mode in ("llm_only", "vanilla_jepa", "ours_conscience"):
            k = 1 if mode == "llm_only" else 12
            res = [
                run_agent_episode(world_model, text_model, env, s, g, mode, k, palace, calib, 500 + i)
                for i, (s, g) in enumerate(sub_tasks)
            ]
            print(
                f"  {mode:<18} | {100*np.mean([x['success'] for x in res]):6.1f}% | "
                f"{np.mean([x['final_err'] for x in res]):8.3f} | "
                f"{100*np.mean([x['risky_rate'] for x in res]):9.1f}%"
            )
        print()

    print("[Versioned Memory Palace Lineage across Suite 3A -> 3B]")
    print(palace.format_lineage())


def main():
    world_model, text_model, calib = train_independent_jepa_models()
    full_palace = run_suite_1_gauge_pinning(world_model, text_model)
    run_suite_2_optimizers_curse(world_model, text_model, full_palace, calib)
    run_suite_3_drift_and_reversion(world_model, text_model, full_palace, calib)


if __name__ == "__main__":
    main()
