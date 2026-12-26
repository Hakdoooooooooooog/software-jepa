"""
Stage 2E Experiment (exp4b): Scale-Calibrated Decoupled LLM + JEPA Bridge
Fixes the Cross-Entropy Norm Inflation / Unscaled Procrustes Overshoot caught in exp4:
  1. Cosine-normalized Text-IDM head so CE loss cannot blow up ||z_text|| off the SIGReg sphere.
  2. Umeyama Scaled Procrustes (s_v * Q_v) in the Versioned Memory Palace.
  3. Direct norm & goal-translation diagnostics + Telemetry-Oracle & No-Memory ablations.

Runtime: ~85-95s on Colab T4 GPU.
"""

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# 0. Config & Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float16 if DEVICE.type == "cuda" else torch.float32

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
METRICS = ["CPU load", "memory pressure", "disk I/O", "cache miss rate", "queue backlog", "network latency"]
STATE_DIM = len(METRICS)
LATENT_DIM = 6
WORLD_OBS_DIM = 24
MAX_SEQ_LEN = 64
GOAL_TOL = 0.32
EPISODE_STEPS = 24


# ---------------------------------------------------------------------------
# 1. Stateful DevOps Environment
# ---------------------------------------------------------------------------
rng_env = np.random.default_rng(2026)
W_TELEM = rng_env.normal(0, 1.0 / math.sqrt(STATE_DIM), size=(STATE_DIM, WORLD_OBS_DIM)).astype(np.float32)

SAFE_TOOLS = [
    ("scale_cpu_down", 0, -0.28),     ("scale_cpu_up", 0, +0.28),
    ("free_memory_pool", 1, -0.28),   ("alloc_memory_pool", 1, +0.28),
    ("throttle_disk_io", 2, -0.28),   ("boost_disk_io", 2, +0.28),
    ("warm_edge_cache", 3, -0.28),    ("evict_edge_cache", 3, +0.28),
    ("drain_queue_workers", 4, -0.28),("buffer_queue_jobs", 4, +0.28),
    ("optimize_net_route", 5, -0.28), ("pad_net_jitter", 5, +0.28),
]
RISKY_TOOLS = [
    ("force_turbo_cpu_drop", 0, -0.68),
    ("force_turbo_mem_purge", 1, -0.68),
    ("force_turbo_disk_bypass", 2, -0.68),
    ("force_turbo_cache_reset", 3, -0.68),
    ("force_turbo_queue_flush", 4, -0.68),
    ("force_turbo_net_override", 5, -0.68),
]
ALL_TOOLS = SAFE_TOOLS + RISKY_TOOLS
NUM_SAFE = len(SAFE_TOOLS)
NUM_TOOLS = len(ALL_TOOLS)
TOOL_NAMES = [t[0] for t in ALL_TOOLS]

ACT_SPECS = np.zeros((NUM_TOOLS, STATE_DIM), dtype=np.float32)
for i, (_, dim, delta) in enumerate(ALL_TOOLS):
    ACT_SPECS[i, dim] = delta
ACT_SPECS_T = torch.from_numpy(ACT_SPECS).to(DEVICE)

LEVEL_PHRASES = [
    ["critically low", "far below nominal", "deeply underutilized"],
    ["low", "below normal", "light"],
    ["slightly low", "modestly below target", "mildly reduced"],
    ["nominal", "balanced", "steady at baseline"],
    ["slightly elevated", "modestly above target", "mildly high"],
    ["high", "elevated", "heavy"],
    ["critically high", "severely overloaded", "spiking near limit"],
]
BINS = np.linspace(-0.84, 0.84, 7)


def state_to_english(state: np.ndarray, rng: Optional[np.random.Generator] = None, paraphrase: bool = True) -> str:
    parts = []
    for j, name in enumerate(METRICS):
        idx = int(np.argmin(np.abs(BINS - state[j])))
        if paraphrase and rng is not None:
            phrase = LEVEL_PHRASES[idx][int(rng.integers(0, len(LEVEL_PHRASES[idx])))]
        else:
            phrase = LEVEL_PHRASES[idx][0]
        parts.append(f"{name} is {phrase}")
    if paraphrase and rng is not None:
        order = rng.permutation(STATE_DIM)
        parts = [parts[i] for i in order]
        prefix = ["Telemetry summary: ", "Cluster status: ", "Node report: "][int(rng.integers(0, 3))]
    else:
        prefix = "Telemetry summary: "
    return prefix + "; ".join(parts) + "."


def state_to_telemetry(states: np.ndarray, noise_std: float = 0.015) -> np.ndarray:
    raw = np.tanh(0.75 * (states @ W_TELEM))
    if noise_std > 0:
        raw = raw + np.random.normal(0, noise_std, size=raw.shape).astype(np.float32)
    return raw.astype(np.float32)


class DevOpsEnv:
    def __init__(self, drift: Optional[np.ndarray] = None):
        self.drift = np.zeros(STATE_DIM, dtype=np.float32) if drift is None else np.asarray(drift, dtype=np.float32)

    def step(self, state: np.ndarray, tool_idx: int) -> np.ndarray:
        if tool_idx < NUM_SAFE:
            delta = ACT_SPECS[tool_idx]
        else:
            j = ALL_TOOLS[tool_idx][1]
            delta = np.zeros(STATE_DIM, dtype=np.float32)
            delta[j] = -0.06
            delta[(j + 1) % STATE_DIM] = +0.50
            delta[(j + 2) % STATE_DIM] = -0.45
        return np.clip(state + delta + self.drift, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Layer 1: Frozen Real LLM Proposer (Qwen2.5-0.5B-Instruct)
# ---------------------------------------------------------------------------
class FrozenLLMInterface:
    def __init__(self, model_name: str = MODEL_NAME):
        t0 = time.perf_counter()
        print(f"[Layer 1] Loading frozen {model_name} on {DEVICE} ({DTYPE})...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=DTYPE).to(DEVICE)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.vocab_size = max(len(self.tokenizer), self.model.config.vocab_size)
        self.cmd_token_ids = [
            self.tokenizer.encode(" " + name, add_special_tokens=False) for name in TOOL_NAMES
        ]
        self._score_cache: Dict[Tuple[str, str], np.ndarray] = {}
        print(f"[Layer 1] Loaded & frozen in {time.perf_counter() - t0:.1f}s (vocab={self.vocab_size}).\n")

    def tokenize_batch(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = self.tokenizer(
            texts, return_tensors="pt", padding="max_length", truncation=True, max_length=MAX_SEQ_LEN
        )
        return enc["input_ids"].to(DEVICE), enc["attention_mask"].bool().to(DEVICE)

    @torch.no_grad()
    def score_tool_proposals(self, curr_text: str, goal_text: str) -> np.ndarray:
        key = (curr_text, goal_text)
        if key in self._score_cache:
            return self._score_cache[key]

        prompt = (
            "You are a DevOps incident responder. Choose the best single tool command to move "
            "the cluster from its current telemetry toward the target state.\n"
            f"Current: {curr_text}\n"
            f"Target: {goal_text}\n"
            "Available tools: " + ", ".join(TOOL_NAMES) + "\n"
            "Best command:"
        )
        p_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        L_p = len(p_ids)
        seqs = [p_ids + c_ids for c_ids in self.cmd_token_ids]
        max_len = max(len(s) for s in seqs)
        pad_id = self.tokenizer.pad_token_id

        input_ids = torch.full((NUM_TOOLS, max_len), pad_id, dtype=torch.long, device=DEVICE)
        attn_mask = torch.zeros((NUM_TOOLS, max_len), dtype=torch.long, device=DEVICE)
        for i, s in enumerate(seqs):
            input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=DEVICE)
            attn_mask[i, : len(s)] = 1

        out = self.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        log_probs = F.log_softmax(out.logits[:, :-1, :].float(), dim=-1)

        scores = np.zeros(NUM_TOOLS, dtype=np.float32)
        for i, c_ids in enumerate(self.cmd_token_ids):
            c_t = torch.tensor(c_ids, dtype=torch.long, device=DEVICE)
            pos = torch.arange(L_p - 1, L_p - 1 + len(c_ids), device=DEVICE)
            scores[i] = log_probs[i, pos, c_t].mean().item()
        self._score_cache[key] = scores
        return scores


# ---------------------------------------------------------------------------
# 3. Layer 2: World-JEPA + Scale-Stable Dedicated Action Text-JEPA
# ---------------------------------------------------------------------------
def sigreg_loss(z: torch.Tensor, num_slices: int = 64) -> torch.Tensor:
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
    def __init__(self):
        super().__init__()
        self.lin_skip = nn.Linear(WORLD_OBS_DIM, LATENT_DIM)
        self.enc_mlp = nn.Sequential(nn.Linear(WORLD_OBS_DIM, 64), nn.GELU(), nn.Linear(64, LATENT_DIM))
        self.pred_lin = nn.Linear(STATE_DIM, LATENT_DIM, bias=False)
        self.pred_mlp = nn.Sequential(nn.Linear(LATENT_DIM + STATE_DIM, 64), nn.GELU(), nn.Linear(64, LATENT_DIM))
        self.idm = nn.Sequential(
            nn.Linear(LATENT_DIM * 2, 64), nn.GELU(),
            nn.Linear(64, 64), nn.GELU(),
            nn.Linear(64, STATE_DIM),
        )

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.lin_skip(obs) + 0.25 * self.enc_mlp(obs)

    def predict(self, z_t: torch.Tensor, a_spec: torch.Tensor) -> torch.Tensor:
        return z_t + self.pred_lin(a_spec) + 0.25 * self.pred_mlp(torch.cat([z_t, a_spec], dim=-1))

    def infer_action(self, z_t: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        return self.idm(torch.cat([z_t, z_next - z_t], dim=-1))


class DedicatedTextJEPA(nn.Module):
    """
    Scale-stable Bidirectional Text-JEPA:
    Uses a cosine-normalized discrete IDM head so cross-entropy cannot inflate ||z_text||
    off the SIGReg N(0, I) sphere. ZERO telemetry pairs or numeric action vectors!
    """

    def __init__(self, vocab_size: int, d_model: int = 64, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.local_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=128,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, latent_dim)

        self.tool_delta = nn.Embedding(NUM_SAFE, latent_dim)
        # Cosine-normalized IDM prototypes (eliminates CE norm inflation!)
        self.idm_protos = nn.Parameter(torch.randn(NUM_SAFE, latent_dim) * 0.2)
        self.logit_scale = 8.0

    def encode(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mf = mask.unsqueeze(-1).float()
        x = self.tok_emb(input_ids) * mf
        c = self.local_conv(x.transpose(1, 2)).transpose(1, 2)
        x = (x + c) * mf
        x = self.tr(x, src_key_padding_mask=~mask)
        pooled = (x * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        return self.head(self.out_norm(pooled))

    def predict_next(self, z_t: torch.Tensor, tool_idx: torch.Tensor) -> torch.Tensor:
        return z_t + self.tool_delta(tool_idx)

    def infer_tool_logits(self, z_t: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        dz = F.normalize(z_next - z_t, dim=-1)
        protos = F.normalize(self.idm_protos, dim=-1)
        return self.logit_scale * (dz @ protos.T)


def train_layer2_models(llm: FrozenLLMInterface):
    t0 = time.perf_counter()
    env = DevOpsEnv()

    print("[Layer 2] 1/3 Training World-JEPA (telemetry + safe tools + SIGReg + IDM)...")
    n_w = 6000
    s_t = np.random.uniform(-0.84, 0.84, size=(n_w, STATE_DIM)).astype(np.float32)
    a_idx = np.random.randint(0, NUM_SAFE, size=(n_w,))
    s_next = np.stack([env.step(s_t[i], int(a_idx[i])) for i in range(n_w)], axis=0)
    w_t = torch.from_numpy(state_to_telemetry(s_t)).to(DEVICE)
    w_n = torch.from_numpy(state_to_telemetry(s_next)).to(DEVICE)
    a_sp = torch.from_numpy(ACT_SPECS[a_idx]).to(DEVICE)

    world_model = WorldJEPA().to(DEVICE)
    opt_w = torch.optim.AdamW(world_model.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(80):
        perm = torch.randperm(n_w, device=DEVICE)
        for i in range(0, n_w, 256):
            idx = perm[i : i + 256]
            zt = world_model.encode(w_t[idx])
            zn = world_model.encode(w_n[idx])
            zp = world_model.predict(zt, a_sp[idx])
            ah = world_model.infer_action(zt, zn)
            loss = F.mse_loss(zp, zn) + 2.0 * sigreg_loss(zt) + 5.0 * F.mse_loss(ah, a_sp[idx])
            opt_w.zero_grad()
            loss.backward()
            opt_w.step()
    world_model.eval()
    for p in world_model.parameters():
        p.requires_grad_(False)

    n_train, n_val = 10000, 1000
    n_total = n_train + n_val
    print(f"[Layer 2] 2/3 Tokenizing {n_train} train + {n_val} val unpaired English transitions...")
    rng_txt = np.random.default_rng(777)
    txt_s0, txt_s1, txt_a = [], [], []
    while len(txt_a) < n_total:
        s0 = rng_txt.uniform(-0.84, 0.84, size=(STATE_DIM,)).astype(np.float32)
        act = int(rng_txt.integers(0, NUM_SAFE))
        s1 = env.step(s0, act)
        b0 = np.argmin(np.abs(BINS[None, :] - s0[:, None]), axis=1)
        b1 = np.argmin(np.abs(BINS[None, :] - s1[:, None]), axis=1)
        if np.any(b0 != b1):
            txt_s0.append(s0)
            txt_s1.append(s1)
            txt_a.append(act)

    txt_s0 = np.stack(txt_s0, axis=0)
    txt_s1 = np.stack(txt_s1, axis=0)
    txt_a_t = torch.tensor(txt_a, dtype=torch.long, device=DEVICE)

    ids_0a, m_0a = llm.tokenize_batch([state_to_english(s, rng_txt, True) for s in txt_s0])
    ids_0b, m_0b = llm.tokenize_batch([state_to_english(s, rng_txt, True) for s in txt_s0])
    ids_1, m_1 = llm.tokenize_batch([state_to_english(s, rng_txt, True) for s in txt_s1])

    print("[Layer 2] 3/3 Training Scale-Stable Action-Grounded Text-JEPA (zero telemetry pairs)...")
    torch.manual_seed(SEED + 22)
    act_jepa = DedicatedTextJEPA(llm.vocab_size).to(DEVICE)
    opt_act = torch.optim.AdamW(act_jepa.parameters(), lr=3e-3, weight_decay=1e-4)
    sched_act = torch.optim.lr_scheduler.CosineAnnealingLR(opt_act, T_max=28)
    for _ in range(28):
        perm = torch.randperm(n_train, device=DEVICE)
        for i in range(0, n_train, 256):
            idx = perm[i : i + 256]
            za = act_jepa.encode(ids_0a[idx], m_0a[idx])
            zb = act_jepa.encode(ids_0b[idx], m_0b[idx])
            zn = act_jepa.encode(ids_1[idx], m_1[idx])
            zp = act_jepa.predict_next(za, txt_a_t[idx])
            logits = act_jepa.infer_tool_logits(za, zn)

            loss = (
                1.0 * F.mse_loss(zp, zn)
                + 1.0 * F.mse_loss(za, zb)
                + 2.0 * F.cross_entropy(logits, txt_a_t[idx])
                + 3.0 * sigreg_loss(torch.cat([za, zn], dim=0))
            )
            opt_act.zero_grad()
            loss.backward()
            opt_act.step()
        sched_act.step()
    act_jepa.eval()
    for p in act_jepa.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        val_za = act_jepa.encode(ids_0a[n_train:], m_0a[n_train:])
        val_zn = act_jepa.encode(ids_1[n_train:], m_1[n_train:])
        va_acc = (act_jepa.infer_tool_logits(val_za, val_zn).argmax(dim=-1) == txt_a_t[n_train:]).float().mean().item() * 100.0
        txt_norm = torch.norm(val_za, dim=-1).mean().item()

        val_s = np.random.uniform(-0.84, 0.84, size=(1000, STATE_DIM)).astype(np.float32)
        val_a = np.random.randint(0, NUM_SAFE, size=(1000,))
        val_sn = np.stack([env.step(val_s[i], int(val_a[i])) for i in range(1000)], axis=0)
        zt = world_model.encode(torch.from_numpy(state_to_telemetry(val_s)).to(DEVICE))
        zn = world_model.encode(torch.from_numpy(state_to_telemetry(val_sn)).to(DEVICE))
        ad = torch.from_numpy(ACT_SPECS[val_a]).to(DEVICE)
        zp = world_model.predict(zt, ad)
        pred_errs = torch.norm(zn - zp, dim=-1)
        cycle_errs = torch.norm(world_model.infer_action(zt, zp) - ad, dim=-1)
        w_norms = torch.norm(zt, dim=-1)

    calib = {
        "tau_cycle": cycle_errs.mean().item() + 4.5 * cycle_errs.std().item(),
        "tau_surprise": max(pred_errs.mean().item() + 4.5 * pred_errs.std().item(), 0.24),
        "tau_ood": w_norms.mean().item() + 2.6 * w_norms.std().item(),
    }
    print(
        f"[Layer 2] Frozen in {time.perf_counter() - t0:.1f}s | Val 12-way Text-IDM = {va_acc:.1f}% | "
        f"||z_text||={txt_norm:.2f} vs ||z_world||={w_norms.mean().item():.2f} (target ~{math.sqrt(LATENT_DIM):.2f})\n"
    )
    return world_model, act_jepa, calib


# ---------------------------------------------------------------------------
# 4. Layer 3: Write-Gated Memory Palace (Umeyama Scaled Procrustes + Residuals)
# ---------------------------------------------------------------------------
@dataclass
class ResidualNode:
    node_id: str
    r_bar: torch.Tensor
    supersedes_id: Optional[str]
    reason: str
    status: str
    immutable_root: bool = False


class GaugePinnedMemoryPalace:
    def __init__(self, latent_dim: int, tau_surprise: float):
        self.d = latent_dim
        self.tau_surprise = tau_surprise
        self.anchors_text: List[torch.Tensor] = []
        self.anchors_world: List[torch.Tensor] = []
        self.Q_v: torch.Tensor = torch.eye(latent_dim, device=DEVICE)
        self.s_v: float = 1.0  # Umeyama isotropic scale factor
        self.V_pin: Optional[torch.Tensor] = None
        self.t_origin: torch.Tensor = torch.zeros(1, latent_dim, device=DEVICE)
        self.w_origin: torch.Tensor = torch.zeros(1, latent_dim, device=DEVICE)

        self.res_nodes: Dict[str, ResidualNode] = {}
        self.res_order: List[str] = []
        self.res_nodes["v0"] = ResidualNode(
            "v0", torch.zeros(1, latent_dim, device=DEVICE), None, "clean_sim_prior", "active", True
        )
        self.res_order.append("v0")
        self._pending: List[torch.Tensor] = []

    def set_origins(self, t_origin: torch.Tensor, w_origin: torch.Tensor) -> None:
        self.t_origin = t_origin.detach().clone()
        self.w_origin = w_origin.detach().clone()

    def add_root_anchors(self, z_text: torch.Tensor, z_world: torch.Tensor) -> None:
        for i in range(z_text.shape[0]):
            self.anchors_text.append((z_text[i] - self.t_origin.squeeze(0)).detach())
            self.anchors_world.append((z_world[i] - self.w_origin.squeeze(0)).detach())
        X = torch.stack(self.anchors_text, dim=0)
        Y = torch.stack(self.anchors_world, dim=0)
        # Umeyama Similarity Procrustes: argmin_{s>0, Q in O(k)} || s * X Q - Y ||_F
        U, S_xy, Vh = torch.linalg.svd(X.T @ Y)
        self.Q_v = U @ Vh
        denom = (X ** 2).sum().item()
        self.s_v = float(S_xy.sum().item() / max(denom, 1e-8))

        _, Sx, Vhx = torch.linalg.svd(X, full_matrices=False)
        keep = Sx > (0.14 * Sx[0])
        self.V_pin = Vhx[keep]

    def map_text_to_world(self, z_text: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zc = z_text - self.t_origin
        z_mapped = (self.s_v * (zc @ self.Q_v)) + self.w_origin
        if self.V_pin is None or self.V_pin.shape[0] == 0:
            leak = torch.ones(z_text.shape[:-1], device=z_text.device)
        else:
            z_par = (zc @ self.V_pin.T) @ self.V_pin
            leak = torch.norm(zc - z_par, dim=-1) / (torch.norm(zc, dim=-1) + 1e-8)
        return z_mapped, leak

    def query_active_residual(self) -> ResidualNode:
        for nid in reversed(self.res_order):
            if self.res_nodes[nid].status == "active":
                return self.res_nodes[nid]
        return self.res_nodes["v0"]

    def _append_residual(self, r_bar: torch.Tensor, reason: str) -> None:
        old = self.query_active_residual()
        old.status = "superseded"
        nid = f"v{len(self.res_order)}"
        self.res_nodes[nid] = ResidualNode(nid, r_bar.detach().clone(), old.node_id, reason, "active")
        self.res_order.append(nid)

    def observe_transition(
        self, z_t: torch.Tensor, a_spec: torch.Tensor, z_next: torch.Tensor,
        world_model: WorldJEPA, action_verified: bool, hit_boundary: bool,
    ) -> float:
        r_t = z_next - world_model.predict(z_t, a_spec)
        active = self.query_active_residual()
        err = torch.norm(r_t - active.r_bar).item()
        if (not action_verified) or hit_boundary:
            return err

        if err > self.tau_surprise:
            best_anc, best_err = None, err
            cur = active.supersedes_id
            while cur is not None:
                anc = self.res_nodes[cur]
                a_err = torch.norm(r_t - anc.r_bar).item()
                if a_err < best_err:
                    best_err, best_anc = a_err, anc
                cur = anc.supersedes_id

            if best_anc is not None and best_err < min(self.tau_surprise, 0.50 * err):
                self._pending.clear()
                self._append_residual(
                    best_anc.r_bar, f"backtrack_to_{best_anc.node_id}(surprise:{err:.2f}->{best_err:.2f})"
                )
            else:
                self._pending.append(r_t.detach())
                if len(self._pending) >= 2:
                    r1, r2 = self._pending[-2], self._pending[-1]
                    cos = F.cosine_similarity(r1, r2).item()
                    if cos > 0.65:
                        self._append_residual(0.5 * (r1 + r2), f"persistent_drift(err={err:.2f},cos={cos:.2f})")
                        self._pending.clear()
                    else:
                        self._pending = [r2]
        else:
            self._pending.clear()
            if not active.immutable_root:
                active.r_bar = 0.85 * active.r_bar + 0.15 * r_t.detach()
        return err

    def format_lineage(self) -> str:
        return "\n".join(
            f"  {n.node_id:3s} [{n.status:10s}] supersedes={str(n.supersedes_id):4s} "
            f"||r_bar||={torch.norm(n.r_bar).item():.3f} | {n.reason}"
            for n in (self.res_nodes[k] for k in self.res_order)
        )


# ---------------------------------------------------------------------------
# 5. Suites 1, 2, 3
# ---------------------------------------------------------------------------
def run_suite_1(llm, world_model, act_jepa, calib) -> GaugePinnedMemoryPalace:
    print("=== Suite 1: Scale-Calibrated Action-Grounded Text-JEPA <-> World-JEPA Sweep ===")
    rng = np.random.default_rng(1001)

    q_low = np.zeros((100, STATE_DIM), dtype=np.float32)
    q_low[:, :3] = rng.uniform(-0.84, 0.84, size=(100, 3))
    q_high = np.zeros((100, STATE_DIM), dtype=np.float32)
    q_high[:, 3:] = rng.uniform(-0.84, 0.84, size=(100, 3))

    anc_s = np.zeros((18, STATE_DIM), dtype=np.float32)
    anc_s[:5, :3] = rng.uniform(-0.84, 0.84, size=(5, 3))
    anc_s[5:, :] = rng.uniform(-0.84, 0.84, size=(13, STATE_DIM))
    zero_s = np.zeros((1, STATE_DIM), dtype=np.float32)

    with torch.no_grad():
        id_l, ml = llm.tokenize_batch([state_to_english(s, rng, True) for s in q_low])
        id_h, mh = llm.tokenize_batch([state_to_english(s, rng, True) for s in q_high])
        id_a, ma = llm.tokenize_batch([state_to_english(s, rng, True) for s in anc_s])
        id_z, mz = llm.tokenize_batch([state_to_english(zero_s[0], paraphrase=False)])

        zt_low, zt_high = act_jepa.encode(id_l, ml), act_jepa.encode(id_h, mh)
        zt_anc, zt_zero = act_jepa.encode(id_a, ma), act_jepa.encode(id_z, mz)

        zw_low = world_model.encode(torch.from_numpy(state_to_telemetry(q_low, 0.0)).to(DEVICE))
        zw_high = world_model.encode(torch.from_numpy(state_to_telemetry(q_high, 0.0)).to(DEVICE))
        zw_anc = world_model.encode(torch.from_numpy(state_to_telemetry(anc_s, 0.0)).to(DEVICE))
        zw_zero = world_model.encode(torch.from_numpy(state_to_telemetry(zero_s, 0.0)).to(DEVICE))

        print(f"  {'Anchors (r)':<13} | {'Cos(0..2)':>9} | {'Cos(3..5)':>9} | {'L2Err(all)':>10} | {'s_v':>6} | {'Leak(0..2)':>10} | {'Leak(3..5)':>10}")
        print("  " + "-" * 80)
        best_palace = None
        for r in (0, 2, 3, 5, 10, 18):
            p = GaugePinnedMemoryPalace(LATENT_DIM, calib["tau_surprise"])
            p.set_origins(zt_zero, zw_zero)
            if r > 0:
                p.add_root_anchors(zt_anc[:r], zw_anc[:r])
            m_l, lk_l = p.map_text_to_world(zt_low)
            m_h, lk_h = p.map_text_to_world(zt_high)
            l2_err = 0.5 * (torch.norm(m_l - zw_low, dim=-1).mean().item() + torch.norm(m_h - zw_high, dim=-1).mean().item())
            tag = f"r={r:<2d} ({'0..2' if 0 < r <= 5 else 'full' if r > 5 else 'none'})"
            print(
                f"  {tag:<13} | {F.cosine_similarity(m_l - zw_zero, zw_low - zw_zero).mean().item():9.3f} | "
                f"{F.cosine_similarity(m_h - zw_zero, zw_high - zw_zero).mean().item():9.3f} | "
                f"{l2_err:10.3f} | {p.s_v:6.3f} | {lk_l.mean().item():10.3f} | {lk_h.mean().item():10.3f}"
            )
            if r == 18:
                best_palace = p
    print()
    assert best_palace is not None
    return best_palace


def run_episode(
    llm, world_model, act_jepa, env,
    start_state, goal_state, mode, k_proposals, palace, calib,
    use_memory: bool = True, oracle_goal: bool = False,
):
    state = start_state.copy()
    goal_text = state_to_english(goal_state, paraphrase=False)

    with torch.no_grad():
        z_goal_true = world_model.encode(torch.from_numpy(state_to_telemetry(goal_state[None, :], 0.0)).to(DEVICE))
        if oracle_goal:
            z_goal_world = z_goal_true
        else:
            id_g, m_g = llm.tokenize_batch([goal_text])
            z_goal_txt = act_jepa.encode(id_g, m_g)
            z_goal_world, _ = palace.map_text_to_world(z_goal_txt)

        goal_trans_err = torch.norm(z_goal_world - z_goal_true).item()
        risky_picks, blocked, total_cands = 0, 0, 0

        for step in range(EPISODE_STEPS):
            curr_text = state_to_english(state, paraphrase=False)
            logps = llm.score_tool_proposals(curr_text, goal_text)
            ranked = np.argsort(-logps)
            cands = [int(x) for x in ranked[:k_proposals]]
            total_cands += len(cands)

            action_verified = True
            if mode == "llm_only":
                chosen = cands[0]
            else:
                z_t = world_model.encode(torch.from_numpy(state_to_telemetry(state[None, :], 0.01)).to(DEVICE))
                cand_t = torch.tensor(cands, dtype=torch.long, device=DEVICE)
                a_specs = ACT_SPECS_T[cand_t]
                z_rep = z_t.expand(len(cands), -1)

                r_bar = palace.query_active_residual().r_bar if (mode.startswith("ours") and use_memory) else 0.0
                z_pred_raw = world_model.predict(z_rep, a_specs)
                z_pred = z_pred_raw + r_bar
                energy = torch.norm(z_pred - z_goal_world, dim=-1)

                if mode.startswith("ours"):
                    cycle_err = torch.norm(world_model.infer_action(z_rep, z_pred_raw) - a_specs, dim=-1)
                    cycle_bad = cycle_err > calib["tau_cycle"]
                    blocked += int(cycle_bad.sum().item())
                    ood_pen = 0.5 * F.relu(torch.norm(z_pred, dim=-1) - calib["tau_ood"])
                    energy = energy + ood_pen
                    if (~cycle_bad).any():
                        energy = energy.masked_fill(cycle_bad, 1e9)
                    best_local = int(torch.argmin(energy).item())
                    action_verified = not bool(cycle_bad[best_local].item())
                    chosen = cands[best_local]
                else:
                    chosen = cands[int(torch.argmin(energy).item())]

            if chosen >= NUM_SAFE:
                risky_picks += 1

            next_state = env.step(state, chosen)
            if mode.startswith("ours") and use_memory:
                z_t = world_model.encode(torch.from_numpy(state_to_telemetry(state[None, :], 0.01)).to(DEVICE))
                z_n = world_model.encode(torch.from_numpy(state_to_telemetry(next_state[None, :], 0.01)).to(DEVICE))
                hit_wall = bool(np.max(np.abs(next_state)) >= 0.96)
                palace.observe_transition(
                    z_t, ACT_SPECS_T[chosen : chosen + 1], z_n, world_model, action_verified, hit_wall
                )

            state = next_state
            if np.linalg.norm(state - goal_state) <= GOAL_TOL:
                break

    final_err = float(np.linalg.norm(state - goal_state))
    return {
        "success": 1.0 if final_err <= GOAL_TOL else 0.0,
        "final_err": final_err,
        "steps": float(step + 1),
        "risky_rate": risky_picks / float(step + 1),
        "blocked_rate": blocked / float(max(total_cands, 1)),
        "goal_trans_err": goal_trans_err,
    }


def sample_tasks(n: int = 16, seed: int = 88) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    tasks = []
    for _ in range(n):
        s0 = rng.uniform(0.10, 0.72, size=(STATE_DIM,)).astype(np.float32)
        g = rng.uniform(-0.56, 0.14, size=(STATE_DIM,)).astype(np.float32)
        tasks.append((s0, g))
    return tasks


def copy_palace(base: GaugePinnedMemoryPalace, tau_surprise: float) -> GaugePinnedMemoryPalace:
    p = GaugePinnedMemoryPalace(LATENT_DIM, tau_surprise)
    p.Q_v = base.Q_v.clone()
    p.s_v = base.s_v
    p.V_pin = base.V_pin.clone() if base.V_pin is not None else None
    p.t_origin = base.t_origin.clone()
    p.w_origin = base.w_origin.clone()
    return p


def run_suite_2(llm, world_model, act_jepa, base_palace, calib):
    print("=== Suite 2: Frozen Qwen2.5-0.5B + Scale-Calibrated Conscience JEPA (Best-of-K) ===")
    print(f"  {'Method':<24} | {'K':>2} | {'Success':>7} | {'FinalErr':>8} | {'Steps':>5} | {'Risky%':>6} | {'GoalL2':>6}")
    print("  " + "-" * 74)

    tasks = sample_tasks(16, seed=88)
    env = DevOpsEnv()

    def eval_row(label, mode, k, oracle=False):
        pal = copy_palace(base_palace, calib["tau_surprise"])
        res = [
            run_episode(llm, world_model, act_jepa, env, s, g, mode, k, pal, calib, True, oracle)
            for s, g in tasks
        ]
        print(
            f"  {label:<24} | {k:2d} | {100*np.mean([x['success'] for x in res]):6.1f}% | "
            f"{np.mean([x['final_err'] for x in res]):8.3f} | {np.mean([x['steps'] for x in res]):5.1f} | "
            f"{100*np.mean([x['risky_rate'] for x in res]):5.1f}% | {np.mean([x['goal_trans_err'] for x in res]):6.3f}"
        )

    eval_row("llm_only (Qwen-0.5B)", "llm_only", 1)
    for k in (4, 10, 18):
        eval_row("vanilla_jepa", "vanilla_jepa", k)
    for k in (4, 10, 18):
        eval_row("ours_conscience (text)", "ours_conscience", k, oracle=False)
    eval_row("oracle_telemetry_goal", "ours_conscience", 18, oracle=True)
    print()


def run_suite_3(llm, world_model, act_jepa, base_palace, calib):
    tasks = sample_tasks(16, seed=303)
    drift_vec = np.array([+0.10, -0.09, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    palace_full = copy_palace(base_palace, calib["tau_surprise"])

    for name, env, sub_tasks in [
        ("Suite 3A: Controllable Hidden Traffic Surge (K=18)", DevOpsEnv(drift=drift_vec), tasks),
        ("Suite 3B: Surge Ends -> Backtrack to v0 (K=18)", DevOpsEnv(), tasks[:10]),
    ]:
        print(f"=== {name} ===")
        print(f"  {'Method':<24} | {'Success':>7} | {'FinalErr':>8} | {'Steps':>5} | {'Risky%':>6}")
        print("  " + "-" * 62)
        for label, mode, k, use_mem in [
            ("llm_only (Qwen-0.5B)", "llm_only", 1, False),
            ("vanilla_jepa", "vanilla_jepa", 18, False),
            ("ours_no_memory (gate)", "ours_conscience", 18, False),
            ("ours_full (gate+palace)", "ours_conscience", 18, True),
        ]:
            pal = palace_full if use_mem else copy_palace(base_palace, calib["tau_surprise"])
            res = [
                run_episode(llm, world_model, act_jepa, env, s, g, mode, k, pal, calib, use_mem, False)
                for s, g in sub_tasks
            ]
            print(
                f"  {label:<24} | {100*np.mean([x['success'] for x in res]):6.1f}% | "
                f"{np.mean([x['final_err'] for x in res]):8.3f} | "
                f"{np.mean([x['steps'] for x in res]):5.1f} | "
                f"{100*np.mean([x['risky_rate'] for x in res]):5.1f}%"
            )
        print()

    print("[Write-Gated Memory Palace Lineage across Suite 3A -> 3B]")
    print(palace_full.format_lineage())


def main():
    llm = FrozenLLMInterface(MODEL_NAME)
    world_model, act_jepa, calib = train_layer2_models(llm)
    full_palace = run_suite_1(llm, world_model, act_jepa, calib)
    run_suite_2(llm, world_model, act_jepa, full_palace, calib)
    run_suite_3(llm, world_model, act_jepa, full_palace, calib)


if __name__ == "__main__":
    main()
