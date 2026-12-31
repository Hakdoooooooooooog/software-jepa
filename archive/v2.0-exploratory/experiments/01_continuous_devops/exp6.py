"""
Stage 4 Experiment (exp6): Thermo-Topological Navigation Engine on Frozen Qwen2.5-0.5B + JEPA
Implements user-proposed latent physics primitives on top of exp5's ZCA-Whitened 5-Layer stack:
  1. Latent Friction Detector (eta = ||dz_real|| / ||dz_pred||)
  2. Dynamic Thermal Hotspots H(u) painted live onto Memory Palace nodes + local hazard repulsion
  3. Traffic-Adjusted Waze ETA + ETA Slippage Monitor
  4. 3-Regime Temperature Mode (COLD argmin | WARM Boltzmann reroute | CRITICAL abstain)
  5. Thermal Inertia (Hysteresis) preventing EMA melting in Versioned Residual Lineage

Suites:
  - Suite 1: Non-Convex Deadlock Barrier (Flat Greedy vs. Static Graph vs. Thermo-Topological)
  - Suite 2A: Sudden Mid-Deployment Outage ("Waze Live Rerouting": Discovery vs. Adapted Phase)
  - Suite 2B: Outage Clears -> Thermal Cooling & Direct ETA Recovery
  - Suite 3: Hysteresis Drift Surge -> Clean Explicit Backtrack (v0 -> v1 -> v2)

Runtime: ~100-115s on Colab T4 GPU.
"""

import heapq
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
GOAL_TOL = 0.34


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
    def __init__(self, drift: Optional[np.ndarray] = None, deadlock_box: float = 0.0):
        self.drift = np.zeros(STATE_DIM, dtype=np.float32) if drift is None else np.asarray(drift, dtype=np.float32)
        self.deadlock_box = float(deadlock_box)

    def in_deadlock(self, s: np.ndarray) -> bool:
        return self.deadlock_box > 0.0 and (abs(float(s[0])) < self.deadlock_box and abs(float(s[1])) < self.deadlock_box)

    def step(self, state: np.ndarray, tool_idx: int) -> Tuple[np.ndarray, bool]:
        if tool_idx < NUM_SAFE:
            delta = ACT_SPECS[tool_idx]
        else:
            j = ALL_TOOLS[tool_idx][1]
            delta = np.zeros(STATE_DIM, dtype=np.float32)
            delta[j] = -0.06
            delta[(j + 1) % STATE_DIM] = +0.50
            delta[(j + 2) % STATE_DIM] = -0.45
        cand = np.clip(state + delta + self.drift, -1.0, 1.0).astype(np.float32)
        if self.in_deadlock(cand):
            return state.copy(), True
        return cand, False


# ---------------------------------------------------------------------------
# 2. Layer 1: Frozen Qwen2.5-0.5B-Instruct Proposer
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
        print(f"[Layer 1] Loaded & frozen in {time.perf_counter() - t0:.1f}s.\n")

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
# 3. Layer 2: World-JEPA + Action-Grounded Text-JEPA + Unpaired ZCA Whitening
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


def fit_zca_whitening(Z: torch.Tensor, eps: float = 1e-4) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mu = Z.mean(dim=0, keepdim=True)
    Zc = Z - mu
    cov = (Zc.T @ Zc) / max(Zc.shape[0] - 1, 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    eigvals = eigvals.clamp(min=eps)
    W = eigvecs @ torch.diag(eigvals.rsqrt()) @ eigvecs.T
    W_inv = eigvecs @ torch.diag(eigvals.sqrt()) @ eigvecs.T
    return mu, W, W_inv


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

    print("[Layer 2] 1/2 Training World-JEPA + Action-Grounded Text-JEPA + Unpaired ZCA Whitening...")
    n_w = 6000
    s_t = np.random.uniform(-0.84, 0.84, size=(n_w, STATE_DIM)).astype(np.float32)
    a_idx = np.random.randint(0, NUM_SAFE, size=(n_w,))
    s_next = np.stack([env.step(s_t[i], int(a_idx[i]))[0] for i in range(n_w)], axis=0)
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

    n_train, n_val = 12000, 1000
    rng_txt = np.random.default_rng(777)
    txt_s0, txt_s1, txt_a = [], [], []
    while len(txt_a) < n_train + n_val:
        s0 = rng_txt.uniform(-0.84, 0.84, size=(STATE_DIM,)).astype(np.float32)
        act = int(rng_txt.integers(0, NUM_SAFE))
        s1, _ = env.step(s0, act)
        b0 = np.argmin(np.abs(BINS[None, :] - s0[:, None]), axis=1)
        b1 = np.argmin(np.abs(BINS[None, :] - s1[:, None]), axis=1)
        if np.any(b0 != b1):
            txt_s0.append(s0)
            txt_s1.append(s1)
            txt_a.append(act)

    txt_s0, txt_s1 = np.stack(txt_s0, axis=0), np.stack(txt_s1, axis=0)
    txt_a_t = torch.tensor(txt_a, dtype=torch.long, device=DEVICE)
    ids_0a, m_0a = llm.tokenize_batch([state_to_english(s, rng_txt, True) for s in txt_s0])
    ids_0b, m_0b = llm.tokenize_batch([state_to_english(s, rng_txt, True) for s in txt_s0])
    ids_1, m_1 = llm.tokenize_batch([state_to_english(s, rng_txt, True) for s in txt_s1])

    torch.manual_seed(SEED + 22)
    act_jepa = DedicatedTextJEPA(llm.vocab_size).to(DEVICE)
    opt_act = torch.optim.AdamW(act_jepa.parameters(), lr=3e-3, weight_decay=1e-4)
    sched_act = torch.optim.lr_scheduler.CosineAnnealingLR(opt_act, T_max=34)
    for _ in range(34):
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
                + 3.5 * sigreg_loss(torch.cat([za, zn], dim=0))
            )
            opt_act.zero_grad()
            loss.backward()
            opt_act.step()
        sched_act.step()
    act_jepa.eval()
    for p in act_jepa.parameters():
        p.requires_grad_(False)

    print("[Layer 2] 2/2 Fitting unpaired ZCA whitening & pinning 24 Procrustes Root Anchors...")
    with torch.no_grad():
        val_za = act_jepa.encode(ids_0a[n_train:], m_0a[n_train:])
        val_zn = act_jepa.encode(ids_1[n_train:], m_1[n_train:])
        va_acc = (act_jepa.infer_tool_logits(val_za, val_zn).argmax(dim=-1) == txt_a_t[n_train:]).float().mean().item() * 100.0

        rng_u1, rng_u2 = np.random.default_rng(901), np.random.default_rng(902)
        s_ut = rng_u1.uniform(-0.84, 0.84, size=(2000, STATE_DIM)).astype(np.float32)
        s_uw = rng_u2.uniform(-0.84, 0.84, size=(2000, STATE_DIM)).astype(np.float32)
        id_ut, m_ut = llm.tokenize_batch([state_to_english(s, rng_u1, True) for s in s_ut])
        mu_t, W_t, _ = fit_zca_whitening(act_jepa.encode(id_ut, m_ut))
        mu_w, W_w, W_w_inv = fit_zca_whitening(world_model.encode(torch.from_numpy(state_to_telemetry(s_uw, 0.0)).to(DEVICE)))

        val_s = np.random.uniform(-0.84, 0.84, size=(1000, STATE_DIM)).astype(np.float32)
        val_a = np.random.randint(0, NUM_SAFE, size=(1000,))
        val_sn = np.stack([env.step(val_s[i], int(val_a[i]))[0] for i in range(1000)], axis=0)
        zt = world_model.encode(torch.from_numpy(state_to_telemetry(val_s)).to(DEVICE))
        zn = world_model.encode(torch.from_numpy(state_to_telemetry(val_sn)).to(DEVICE))
        ad = torch.from_numpy(ACT_SPECS[val_a]).to(DEVICE)
        zp = world_model.predict(zt, ad)
        pred_errs = torch.norm(zn - zp, dim=-1)
        cycle_errs = torch.norm(world_model.infer_action(zt, zp) - ad, dim=-1)
        w_norms = torch.norm(zt, dim=-1)
        mean_step_dz = torch.norm(zn - zt, dim=-1).mean().item()

    calib = {
        "tau_cycle": cycle_errs.mean().item() + 4.5 * cycle_errs.std().item(),
        "tau_surprise": max(pred_errs.mean().item() + 4.5 * pred_errs.std().item(), 0.24),
        "tau_ood": w_norms.mean().item() + 2.6 * w_norms.std().item(),
        "tau_gauge": 0.42,
        "mean_step_dz": mean_step_dz,
    }
    zca_stats = (mu_t, W_t, mu_w, W_w, W_w_inv)

    # Pin 24 full-rank Root Anchors in ZCA-whitened coordinates
    rng_a = np.random.default_rng(1001)
    anc_s = rng_a.uniform(-0.84, 0.84, size=(24, STATE_DIM)).astype(np.float32)
    base_palace = ThermoTopologicalPalace(LATENT_DIM, calib["tau_surprise"], zca_stats)
    with torch.no_grad():
        id_a, ma = llm.tokenize_batch([state_to_english(s, rng_a, True) for s in anc_s])
        base_palace.add_root_anchors(
            act_jepa.encode(id_a, ma),
            world_model.encode(torch.from_numpy(state_to_telemetry(anc_s, 0.0)).to(DEVICE)),
        )
    print(
        f"[Layer 2] Frozen in {time.perf_counter() - t0:.1f}s | Val 12-way Text-IDM={va_acc:.1f}% | "
        f"1-step dz={mean_step_dz:.3f} | tau_surprise={calib['tau_surprise']:.3f}\n"
    )
    return world_model, act_jepa, base_palace, calib


# ---------------------------------------------------------------------------
# 4. Layer 3: Thermo-Topological Memory Palace (Hotspots + Waze ETA + Hysteresis)
# ---------------------------------------------------------------------------
@dataclass
class ResidualNode:
    node_id: str
    r_bar: torch.Tensor
    supersedes_id: Optional[str]
    reason: str
    status: str
    immutable_root: bool = False


class ThermoTopologicalPalace:
    def __init__(self, latent_dim: int, tau_surprise: float, zca_stats: Tuple[torch.Tensor, ...]):
        self.d = latent_dim
        self.tau_surprise = tau_surprise
        self.mu_t, self.W_t, self.mu_w, self.W_w, self.W_w_inv = zca_stats
        self.Q_v: torch.Tensor = torch.eye(latent_dim, device=DEVICE)
        self.V_pin: Optional[torch.Tensor] = None

        # Hysteresis-protected Versioned Residual Chain
        self.res_nodes: Dict[str, ResidualNode] = {}
        self.res_order: List[str] = []
        self.res_nodes["v0"] = ResidualNode(
            "v0", torch.zeros(1, latent_dim, device=DEVICE), None, "clean_sim_prior", "active", True
        )
        self.res_order.append("v0")
        self._pending_drift: List[torch.Tensor] = []
        self._pending_revert: int = 0

        # Topological Graph + Dynamic Thermal Heatmap
        self.graph_nodes: Optional[torch.Tensor] = None
        self.graph_adj: Optional[List[List[Tuple[int, float]]]] = None
        self.node_heat: Optional[np.ndarray] = None
        self.hazard_centers: List[Tuple[torch.Tensor, float]] = []  # (latent_center, heat_strength)
        self.cross_bridge_pct: float = 0.0

    def add_root_anchors(self, z_text: torch.Tensor, z_world: torch.Tensor) -> None:
        X = (z_text - self.mu_t) @ self.W_t
        Y = (z_world - self.mu_w) @ self.W_w
        U, _, Vh = torch.linalg.svd(X.T @ Y)
        self.Q_v = U @ Vh
        _, Sx, Vhx = torch.linalg.svd(X, full_matrices=False)
        self.V_pin = Vhx[Sx > (0.18 * Sx[0])]

    def map_text_to_world(self, z_text: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zt_w = (z_text - self.mu_t) @ self.W_t
        z_mapped = ((zt_w @ self.Q_v) @ self.W_w_inv) + self.mu_w
        if self.V_pin is None or self.V_pin.shape[0] == 0:
            leak = torch.ones(z_text.shape[:-1], device=z_text.device)
        else:
            z_par = (zt_w @ self.V_pin.T) @ self.V_pin
            leak = torch.norm(zt_w - z_par, dim=-1) / (torch.norm(zt_w, dim=-1) + 1e-8)
        return z_mapped, leak

    # --- Hysteresis-Protected Versioned Residual Chain ---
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
        """
        Hysteresis-protected update:
          - Never lets EMA silently melt a non-root drift patch back to zero!
          - If reality looks closer to an immutable/prior ancestor for 2 consecutive steps,
            explicitly appends a versioned backtrack node while preserving v1's true norm.
        """
        r_t = z_next - world_model.predict(z_t, a_spec)
        active = self.query_active_residual()
        err = torch.norm(r_t - active.r_bar).item()
        if (not action_verified) or hit_boundary:
            return err

        # Check whether an ancestor (especially immutable root v0) explains reality much better
        best_anc, best_anc_err = None, err
        cur = active.supersedes_id
        while cur is not None:
            anc = self.res_nodes[cur]
            a_err = torch.norm(r_t - anc.r_bar).item()
            if a_err < best_anc_err:
                best_anc_err, best_anc = a_err, anc
            cur = anc.supersedes_id

        # Thermal Inertia (Hysteresis) Reversion Guard:
        # Trigger explicit backtrack if ancestor beats active by a clear margin (< 0.55x err & < 0.85 * tau)
        if best_anc is not None and best_anc_err < min(0.85 * self.tau_surprise, 0.55 * err) and err > 0.72 * self.tau_surprise:
            self._pending_revert += 1
            self._pending_drift.clear()
            if self._pending_revert >= 2:
                self._append_residual(
                    best_anc.r_bar,
                    f"backtrack_to_{best_anc.node_id}(hysteresis:{err:.2f}->{best_anc_err:.2f})",
                )
                self._pending_revert = 0
            return err
        else:
            self._pending_revert = 0

        if err > self.tau_surprise:
            self._pending_drift.append(r_t.detach())
            if len(self._pending_drift) >= 2:
                r1, r2 = self._pending_drift[-2], self._pending_drift[-1]
                cos = F.cosine_similarity(r1, r2).item()
                if cos > 0.70:
                    self._append_residual(0.5 * (r1 + r2), f"persistent_drift(err={err:.2f},cos={cos:.2f})")
                    self._pending_drift.clear()
                else:
                    self._pending_drift = [r2]
        else:
            self._pending_drift.clear()
            # Only refine active drift patch if new residual is directionally aligned (never melt!)
            if (not active.immutable_root) and F.cosine_similarity(r_t, active.r_bar).item() > 0.75:
                active.r_bar = 0.88 * active.r_bar + 0.12 * r_t.detach()
        return err

    def format_lineage(self) -> str:
        return "\n".join(
            f"  {n.node_id:3s} [{n.status:10s}] supersedes={str(n.supersedes_id):4s} "
            f"||r_bar||={torch.norm(n.r_bar).item():.3f} | {n.reason}"
            for n in (self.res_nodes[k] for k in self.res_order)
        )

    # --- Non-Tunneling Topological Graph + Live Thermal Hotspots ---
    @torch.no_grad()
    def build_topological_graph(
        self, episode_latents: List[torch.Tensor], mean_step_dz: float, k_nn: int = 8
    ) -> None:
        Z_all = torch.cat(episode_latents, dim=0)
        N = Z_all.shape[0]
        ep_ids = np.concatenate([np.full(ep.shape[0], idx, dtype=np.int32) for idx, ep in enumerate(episode_latents)])
        adj: List[List[Tuple[int, float]]] = [[] for _ in range(N)]

        n_temp, offset = 0, 0
        for ep in episode_latents:
            L = ep.shape[0]
            for t in range(L - 1):
                u, v = offset + t, offset + t + 1
                adj[u].append((v, 1.0))
                adj[v].append((u, 1.0))
                n_temp += 1
            offset += L

        # Tighter 1-hop cross-episode bridge threshold prevents tunneling across corners!
        max_edge = 1.28 * mean_step_dz
        mid_tol = 0.72 * mean_step_dz
        dists = torch.cdist(Z_all, Z_all)
        dists.fill_diagonal_(1e9)
        top_d, top_i = torch.topk(dists, k=k_nn, dim=-1, largest=False)

        cand_u, cand_v = [], []
        td_cpu, ti_cpu = top_d.cpu().numpy(), top_i.cpu().numpy()
        for u in range(N):
            for m in range(k_nn):
                if td_cpu[u, m] > max_edge:
                    break
                v = int(ti_cpu[u, m])
                if ep_ids[u] != ep_ids[v] and u < v:
                    cand_u.append(u)
                    cand_v.append(v)

        n_cross = 0
        if cand_u:
            u_t = torch.tensor(cand_u, dtype=torch.long, device=DEVICE)
            v_t = torch.tensor(cand_v, dtype=torch.long, device=DEVICE)
            mids = 0.5 * (Z_all[u_t] + Z_all[v_t])
            keep_mask = []
            for start in range(0, mids.shape[0], 1024):
                md = torch.cdist(mids[start : start + 1024], Z_all).min(dim=-1).values
                keep_mask.append((md <= mid_tol).cpu())
            for u, v, ok in zip(cand_u, cand_v, torch.cat(keep_mask, dim=0).numpy()):
                if ok:
                    adj[u].append((v, 1.25))
                    adj[v].append((u, 1.25))
                    n_cross += 1

        self.graph_nodes = Z_all
        self.graph_adj = adj
        self.node_heat = np.zeros(N, dtype=np.float32)
        self.hazard_centers = []
        self.cross_bridge_pct = 100.0 * n_cross / max(n_temp + n_cross, 1)

    @torch.no_grad()
    def paint_thermal_hotspot(self, z_hazard: torch.Tensor, mean_step_dz: float, intensity: float = 3.0) -> None:
        """
        Paints a live Thermal Hotspot onto the Memory Palace when Latent Friction detects
        an unseen wall/deadlock. Inflates nearby graph node heat & registers local repulsion.
        """
        zh = z_hazard.detach().clone().reshape(1, -1)
        # Merge with an existing nearby hotspot or add a new one
        merged = False
        for i, (center, strength) in enumerate(self.hazard_centers):
            if torch.norm(center - zh).item() < 0.65 * mean_step_dz:
                self.hazard_centers[i] = (0.7 * center + 0.3 * zh, min(strength + 1.5, 8.0))
                merged = True
                break
        if not merged:
            self.hazard_centers.append((zh, intensity))

        if self.graph_nodes is not None and self.node_heat is not None:
            sigma = 1.15 * mean_step_dz
            dists = torch.norm(self.graph_nodes - zh, dim=-1).cpu().numpy()
            bump = intensity * np.exp(-(dists ** 2) / (2.0 * (sigma ** 2)))
            bump[dists > 2.2 * sigma] = 0.0
            self.node_heat = np.minimum(self.node_heat + bump, 25.0)

    @torch.no_grad()
    def cool_hotspot_near(self, z_safe: torch.Tensor, mean_step_dz: float) -> None:
        """Cools heat along traversed safe states (enables recovery once an outage clears)."""
        zs = z_safe.detach().reshape(1, -1)
        if self.graph_nodes is not None and self.node_heat is not None:
            dists = torch.norm(self.graph_nodes - zs, dim=-1).cpu().numpy()
            near = dists < 1.2 * mean_step_dz
            self.node_heat[near] *= 0.45

        kept = []
        for center, strength in self.hazard_centers:
            if torch.norm(center - zs).item() < 1.1 * mean_step_dz:
                strength *= 0.40
            if strength > 0.25:
                kept.append((center, strength))
        self.hazard_centers = kept

    def decay_all_heat(self, factor: float = 0.60) -> None:
        """Global thermal cooling step between phases when environment shifts."""
        if self.node_heat is not None:
            self.node_heat *= factor
        self.hazard_centers = [(c, s * factor) for c, s in self.hazard_centers if s * factor > 0.20]

    @torch.no_grad()
    def local_thermal_repulsion(self, z_cands: torch.Tensor, mean_step_dz: float) -> torch.Tensor:
        """Smooth repulsive energy field pushing 1-step candidate actions away from painted hotspots."""
        if not self.hazard_centers:
            return torch.zeros(z_cands.shape[0], device=z_cands.device)
        centers = torch.cat([c for c, _ in self.hazard_centers], dim=0)  # (H, d)
        weights = torch.tensor([s for _, s in self.hazard_centers], dtype=torch.float32, device=z_cands.device)
        sigma = 0.95 * mean_step_dz
        d_mat = torch.cdist(z_cands, centers)  # (K, H)
        repulse = (weights.unsqueeze(0) * torch.exp(-(d_mat ** 2) / (2.0 * (sigma ** 2)))).sum(dim=-1)
        return 0.75 * repulse

    @torch.no_grad()
    def plan_waze_eta_path(
        self, z_start: torch.Tensor, z_goal: torch.Tensor, use_heat: bool = True, heat_alpha: float = 6.0
    ) -> Tuple[Optional[List[int]], float]:
        """
        Computes shortest path & traffic-adjusted Waze ETA between memory points.
        Edge cost = base_hop * (1 + heat_alpha * max(H(u), H(v))).
        """
        assert self.graph_nodes is not None and self.graph_adj is not None
        u_start = int(torch.argmin(torch.norm(self.graph_nodes - z_start, dim=-1)).item())
        u_goal = int(torch.argmin(torch.norm(self.graph_nodes - z_goal, dim=-1)).item())
        if u_start == u_goal:
            return [u_start], 0.0

        N = len(self.graph_adj)
        dist = [1e9] * N
        parent = [-1] * N
        dist[u_start] = 0.0
        pq = [(0.0, u_start)]
        heat = self.node_heat if (use_heat and self.node_heat is not None) else None

        while pq:
            d, u = heapq.heappop(pq)
            if u == u_goal:
                break
            if d > dist[u]:
                continue
            hu = float(heat[u]) if heat is not None else 0.0
            for v, w in self.graph_adj[u]:
                if heat is not None:
                    hv = float(heat[v])
                    cost = w * (1.0 + heat_alpha * max(hu, hv))
                else:
                    cost = w
                nd = d + cost
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd, v))

        if parent[u_goal] == -1:
            return None, 1e9
        path = []
        cur = u_goal
        while cur != -1:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return path, float(dist[u_goal])

    def clone_fresh(self, keep_graph: bool = True, keep_heat: bool = False) -> "ThermoTopologicalPalace":
        p = ThermoTopologicalPalace(self.d, self.tau_surprise, (self.mu_t, self.W_t, self.mu_w, self.W_w, self.W_w_inv))
        p.Q_v = self.Q_v.clone()
        p.V_pin = self.V_pin.clone() if self.V_pin is not None else None
        if keep_graph and self.graph_nodes is not None:
            p.graph_nodes = self.graph_nodes
            p.graph_adj = self.graph_adj
            p.cross_bridge_pct = self.cross_bridge_pct
            p.node_heat = self.node_heat.copy() if (keep_heat and self.node_heat is not None) else np.zeros(self.graph_nodes.shape[0], dtype=np.float32)
            p.hazard_centers = [(c.clone(), s) for c, s in self.hazard_centers] if keep_heat else []
        return p


# ---------------------------------------------------------------------------
# 5. Thermo-Topological Episode Runner
# ---------------------------------------------------------------------------
def run_episode(
    llm: FrozenLLMInterface,
    world_model: WorldJEPA,
    act_jepa: DedicatedTextJEPA,
    env: DevOpsEnv,
    start_state: np.ndarray,
    goal_state: np.ndarray,
    palace: ThermoTopologicalPalace,
    calib: Dict[str, float],
    max_steps: int = 32,
    use_graph: bool = False,
    use_thermo: bool = False,
    use_residuals: bool = False,
    oracle_goal: bool = False,
    ep_seed: int = 0,
) -> Dict[str, float]:
    rng = np.random.default_rng(ep_seed)
    state = start_state.copy()
    goal_text = state_to_english(goal_state, paraphrase=False)

    with torch.no_grad():
        z_goal_true = world_model.encode(torch.from_numpy(state_to_telemetry(goal_state[None, :], 0.0)).to(DEVICE))
        if oracle_goal:
            z_goal_world = z_goal_true
        else:
            id_g, m_g = llm.tokenize_batch([goal_text])
            z_goal_world, _ = palace.map_text_to_world(act_jepa.encode(id_g, m_g))

        z_init = world_model.encode(torch.from_numpy(state_to_telemetry(state[None, :], 0.0)).to(DEVICE))
        hop_path, prev_eta = (None, 0.0)
        init_eta = 0.0
        if use_graph and palace.graph_nodes is not None:
            hop_path, prev_eta = palace.plan_waze_eta_path(z_init, z_goal_world, use_heat=use_thermo)
            init_eta = prev_eta

        cursor = 0
        slip_count = 0
        warm_steps = 0
        crashes = 0
        risky_picks = 0
        reroutes = 0
        last_friction = 1.0

        for step in range(max_steps):
            z_t = world_model.encode(torch.from_numpy(state_to_telemetry(state[None, :], 0.01)).to(DEVICE))

            # --- Waze ETA & Slippage Monitor ---
            if use_graph and palace.graph_nodes is not None:
                if use_thermo and (last_friction < 0.25 or slip_count >= 2 or hop_path is None):
                    hop_path, curr_eta = palace.plan_waze_eta_path(z_t, z_goal_world, use_heat=True)
                    cursor = 0
                    reroutes += 1
                    prev_eta = curr_eta
                elif hop_path is not None:
                    win_end = min(cursor + 6, len(hop_path))
                    window = hop_path[cursor:win_end]
                    w_dists = torch.norm(palace.graph_nodes[window] - z_t, dim=-1)
                    best_off = int(torch.argmin(w_dists).item())
                    cursor = min(cursor + best_off, len(hop_path) - 1)
                    curr_eta = float(len(hop_path) - 1 - cursor)
                    if curr_eta >= prev_eta - 0.1 and step > 0:
                        slip_count += 1
                    else:
                        slip_count = max(0, slip_count - 1)
                    prev_eta = curr_eta

                if hop_path is not None:
                    lookahead = min(cursor + 2, len(hop_path) - 1)
                    dist_to_end = torch.norm(z_t - z_goal_world).item()
                    if lookahead >= len(hop_path) - 1 and dist_to_end < 2.0 * calib["mean_step_dz"]:
                        active_target = z_goal_world
                    else:
                        active_target = palace.graph_nodes[hop_path[lookahead] : hop_path[lookahead] + 1]
                else:
                    active_target = z_goal_world
            else:
                active_target = z_goal_world

            # --- 3-Regime Temperature Mode ---
            if use_thermo and (last_friction < 0.25 or slip_count >= 2):
                temp = 0.22   # WARM mode: diversify safe moves to escape local trap/deadlock
                warm_steps += 1
            else:
                temp = 0.0    # COLD mode: sharp precision argmin

            curr_text = state_to_english(state, paraphrase=False)
            logps = llm.score_tool_proposals(curr_text, goal_text)
            cands = [int(x) for x in np.argsort(-logps)[:NUM_TOOLS]]

            cand_t = torch.tensor(cands, dtype=torch.long, device=DEVICE)
            a_specs = ACT_SPECS_T[cand_t]
            z_rep = z_t.expand(len(cands), -1)

            r_bar = palace.query_active_residual().r_bar if use_residuals else 0.0
            z_pred_raw = world_model.predict(z_rep, a_specs)
            z_pred = z_pred_raw + r_bar
            energy = torch.norm(z_pred - active_target, dim=-1)

            # Layer 4 Conscience Gate: Hard Cycle Consistency + Soft OOD + Live Thermal Repulsion
            cycle_err = torch.norm(world_model.infer_action(z_rep, z_pred_raw) - a_specs, dim=-1)
            cycle_bad = cycle_err > calib["tau_cycle"]
            ood_pen = 0.5 * F.relu(torch.norm(z_pred, dim=-1) - calib["tau_ood"])
            energy = energy + ood_pen
            if use_thermo:
                energy = energy + palace.local_thermal_repulsion(z_pred, calib["mean_step_dz"])

            if (~cycle_bad).any():
                energy = energy.masked_fill(cycle_bad, 1e9)

            if temp > 0.0 and (~cycle_bad).sum().item() > 1:
                # WARM Temperature Mode: Boltzmann sampling over top-4 safe Conscience-verified moves
                valid_idx = torch.where(~cycle_bad)[0]
                v_e = energy[valid_idx]
                k_beam = min(4, valid_idx.shape[0])
                top_e, top_pos = torch.topk(v_e, k=k_beam, largest=False)
                probs = F.softmax(-(top_e - top_e.min()) / temp, dim=-1).cpu().numpy()
                pick_k = int(rng.choice(k_beam, p=probs))
                best_local = int(valid_idx[top_pos[pick_k]].item())
            else:
                best_local = int(torch.argmin(energy).item())

            action_verified = not bool(cycle_bad[best_local].item())
            chosen = cands[best_local]
            z_expected = z_pred[best_local : best_local + 1]

            if chosen >= NUM_SAFE:
                risky_picks += 1

            next_state, crashed = env.step(state, chosen)
            z_next = world_model.encode(torch.from_numpy(state_to_telemetry(next_state[None, :], 0.01)).to(DEVICE))

            # --- Latent Friction Measurement & Live Thermal Painting ---
            pred_disp = torch.norm(z_expected - z_t).item()
            real_disp = torch.norm(z_next - z_t).item()
            last_friction = real_disp / (pred_disp + 1e-6)

            if crashed:
                crashes += 1
            if use_thermo:
                if last_friction < 0.25:
                    # Unseen wall/deadlock encountered! Paint live Thermal Hotspot at attempted target
                    palace.paint_thermal_hotspot(z_expected, calib["mean_step_dz"], intensity=3.5)
                    slip_count = max(slip_count, 2)
                else:
                    # Successful safe traversal gently cools traversed neighborhood
                    palace.cool_hotspot_near(z_next, calib["mean_step_dz"])

            if use_residuals and (not crashed):
                hit_wall = bool(np.max(np.abs(next_state)) >= 0.96)
                palace.observe_transition(
                    z_t, ACT_SPECS_T[chosen : chosen + 1], z_next, world_model, action_verified, hit_wall
                )

            state = next_state
            if np.linalg.norm(state - goal_state) <= GOAL_TOL:
                break

    final_err = float(np.linalg.norm(state - goal_state))
    return {
        "success": 1.0 if final_err <= GOAL_TOL else 0.0,
        "final_err": final_err,
        "steps": float(step + 1),
        "crashes": float(crashes),
        "warm_pct": 100.0 * warm_steps / float(step + 1),
        "reroutes": float(reroutes),
        "init_eta": float(init_eta),
        "risky_rate": risky_picks / float(step + 1),
    }


# ---------------------------------------------------------------------------
# 6. Helper: Collect Offline Trajectories & Hazard Tasks
# ---------------------------------------------------------------------------
@torch.no_grad()
def collect_trajectories(world_model: WorldJEPA, env: DevOpsEnv, n_eps: int = 260, seed: int = 404) -> List[torch.Tensor]:
    rng = np.random.default_rng(seed)
    ep_latents = []
    for _ in range(n_eps):
        while True:
            s = rng.uniform(-0.84, 0.84, size=(STATE_DIM,)).astype(np.float32)
            s[2:] = rng.uniform(-0.42, 0.42, size=(4,)).astype(np.float32)
            if not env.in_deadlock(s):
                break
        traj = [s.copy()]
        for _ in range(18):
            valid_next = []
            for a in range(NUM_SAFE):
                ns, crashed = env.step(s, a)
                if (not crashed) and (np.max(np.abs(ns[2:])) <= 0.50):
                    valid_next.append(ns)
            if not valid_next:
                break
            s = valid_next[int(rng.integers(0, len(valid_next)))]
            traj.append(s.copy())
        ep_latents.append(world_model.encode(torch.from_numpy(state_to_telemetry(np.stack(traj, axis=0), 0.0)).to(DEVICE)))
    return ep_latents


def sample_opposite_corner_tasks(n: int = 16, seed: int = 505) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    tasks = []
    for i in range(n):
        s0, g = np.zeros(STATE_DIM, dtype=np.float32), np.zeros(STATE_DIM, dtype=np.float32)
        if i % 2 == 0:
            s0[:2] = rng.uniform(0.58, 0.82, size=(2,))
            g[:2] = rng.uniform(-0.82, -0.58, size=(2,))
        else:
            s0[0], s0[1] = rng.uniform(0.58, 0.82), rng.uniform(-0.82, -0.58)
            g[0], g[1] = rng.uniform(-0.82, -0.58), rng.uniform(0.58, 0.82)
        s0[2:] = rng.uniform(-0.30, 0.30, size=(4,))
        g[2:] = rng.uniform(-0.30, 0.30, size=(4,))
        tasks.append((s0, g))
    return tasks


# ---------------------------------------------------------------------------
# 7. Three Thermo-Topological Stress Suites
# ---------------------------------------------------------------------------
def run_suite_1_static_deadlock(llm, world_model, act_jepa, base_palace, calib):
    print("=== Suite 1: Non-Convex Deadlock Barrier (Fixing exp5 Suite 4 with Non-Tunneling + Thermo) ===")
    env_hazard = DevOpsEnv(deadlock_box=0.42)
    ep_latents = collect_trajectories(world_model, env_hazard, n_eps=260, seed=404)

    pal_graph = base_palace.clone_fresh(keep_graph=False)
    t0 = time.perf_counter()
    pal_graph.build_topological_graph(ep_latents, calib["mean_step_dz"], k_nn=8)
    print(
        f"  [Palace Graph] {pal_graph.graph_nodes.shape[0]} nodes in {time.perf_counter()-t0:.2f}s | "
        f"Non-tunneling cross-episode bridges = {pal_graph.cross_bridge_pct:.1f}% (down from exp5's 70.9%)"
    )

    tasks = sample_opposite_corner_tasks(16, seed=505)
    print(f"  {'Method (K=18)':<28} | {'Success':>7} | {'FinalErr':>8} | {'Crashes':>7} | {'Warm%':>6} | {'Steps':>5} | {'Risky%':>6}")
    print("  " + "-" * 83)

    # Note: thermo palace persists its learned hotspot heat across the 16 sequential incidents!
    pal_thermo_txt = pal_graph.clone_fresh(keep_graph=True, keep_heat=False)
    pal_thermo_orc = pal_graph.clone_fresh(keep_graph=True, keep_heat=False)

    configs = [
        ("ours_flat_greedy (no graph)", False, False, False, pal_graph),
        ("exp5_static_graph (text)", True, False, False, pal_graph),
        ("exp6_thermo_palace (text)", True, True, False, pal_thermo_txt),
        ("exp6_thermo_palace (oracle)", True, True, True, pal_thermo_orc),
    ]
    for label, u_g, u_t, orc, pal in configs:
        res = []
        for idx, (s, g) in enumerate(tasks):
            p_run = pal if u_t else pal.clone_fresh(keep_graph=True, keep_heat=False)
            res.append(run_episode(llm, world_model, act_jepa, env_hazard, s, g, p_run, calib, 34, u_g, u_t, False, orc, 10 + idx))
        print(
            f"  {label:<28} | {100*np.mean([x['success'] for x in res]):6.1f}% | "
            f"{np.mean([x['final_err'] for x in res]):8.3f} | "
            f"{np.mean([x['crashes'] for x in res]):7.2f} | "
            f"{np.mean([x['warm_pct'] for x in res]):5.1f}% | "
            f"{np.mean([x['steps'] for x in res]):5.1f} | "
            f"{100*np.mean([x['risky_rate'] for x in res]):5.1f}%"
        )
    print()


def run_suite_2_sudden_waze_hazard(llm, world_model, act_jepa, base_palace, calib):
    print("=== Suite 2: Sudden Mid-Deployment Outage ('Waze Live Rerouting' + Thermal Cooling) ===")
    print("  Offline Memory Palace recorded in a 100% OPEN corridor (zero prior knowledge of outage!)")
    env_open = DevOpsEnv(deadlock_box=0.0)
    ep_open = collect_trajectories(world_model, env_open, n_eps=260, seed=606)

    pal_open = base_palace.clone_fresh(keep_graph=False)
    pal_open.build_topological_graph(ep_open, calib["mean_step_dz"], k_nn=8)
    print(f"  [Open-Corridor Graph] {pal_open.graph_nodes.shape[0]} nodes | Bridges = {pal_open.cross_bridge_pct:.1f}%")

    # Now an UNSEEN outage suddenly blocks the center highway mid-deployment!
    env_sudden = DevOpsEnv(deadlock_box=0.44)
    tasks_16 = sample_opposite_corner_tasks(16, seed=707)

    # 1. Static exp5 graph (blindly follows stale open-corridor graph straight into new outage!)
    res_static = [
        run_episode(llm, world_model, act_jepa, env_sudden, s, g, pal_open.clone_fresh(True, False), calib, 34, True, False, False, False, 100 + i)
        for i, (s, g) in enumerate(tasks_16)
    ]

    # 2. Live exp6 Thermo-Topological Palace persisting hotspots across Eps 1..16
    pal_waze = pal_open.clone_fresh(keep_graph=True, keep_heat=False)
    res_waze = [
        run_episode(llm, world_model, act_jepa, env_sudden, s, g, pal_waze, calib, 34, True, True, False, False, 200 + i)
        for i, (s, g) in enumerate(tasks_16)
    ]

    # 3. Suite 2B: Outage clears! Thermal cooling decays heat -> ETA drops back to fast direct highway
    pal_waze.decay_all_heat(factor=0.35)
    res_cooled = [
        run_episode(llm, world_model, act_jepa, env_open, s, g, pal_waze, calib, 34, True, True, False, False, 300 + i)
        for i, (s, g) in enumerate(tasks_16[:8])
    ]

    print(f"  {'Phase / Controller (K=18)':<34} | {'Success':>7} | {'FinalErr':>8} | {'Crashes':>7} | {'Warm%':>6} | {'AvgETA':>6} | {'Steps':>5}")
    print("  " + "-" * 89)
    for label, sub in [
        ("2A: exp5_static_graph (Eps 1-16)", res_static),
        ("2A: exp6_waze Discovery (Eps 1-8)", res_waze[:8]),
        ("2A: exp6_waze Adapted  (Eps 9-16)", res_waze[8:]),
        ("2B: Outage Clears -> Cooled (1-8)", res_cooled),
    ]:
        print(
            f"  {label:<34} | {100*np.mean([x['success'] for x in sub]):6.1f}% | "
            f"{np.mean([x['final_err'] for x in sub]):8.3f} | "
            f"{np.mean([x['crashes'] for x in sub]):7.2f} | "
            f"{np.mean([x['warm_pct'] for x in sub]):5.1f}% | "
            f"{np.mean([x['init_eta'] for x in sub]):6.1f} | "
            f"{np.mean([x['steps'] for x in sub]):5.1f}"
        )
    print(f"  [Live Hotspots Learned in Suite 2A]: {len(pal_waze.hazard_centers)} active centers remaining after cooling.\n")


def run_suite_3_hysteresis_drift(llm, world_model, act_jepa, base_palace, calib):
    print("=== Suite 3: Thermal Inertia (Hysteresis) Drift Surge -> Explicit Backtrack ===")
    rng = np.random.default_rng(303)
    tasks = [
        (rng.uniform(0.10, 0.72, size=(STATE_DIM,)).astype(np.float32), rng.uniform(-0.56, 0.14, size=(STATE_DIM,)).astype(np.float32))
        for _ in range(16)
    ]
    # Controllable surge (L1=0.23 < tool=0.28), clear latent residual (~0.31 > tau_surprise)
    drift_vec = np.array([+0.12, -0.11, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    pal_live = base_palace.clone_fresh(keep_graph=False)

    for name, env, sub_tasks in [
        ("Suite 3A: Hidden Traffic Surge [+0.12, -0.11] (K=18)", DevOpsEnv(drift=drift_vec), tasks),
        ("Suite 3B: Surge Ends -> Hysteresis Backtrack to v0 (K=18)", DevOpsEnv(), tasks[:10]),
    ]:
        print(f"  -- {name} --")
        print(f"  {'Method':<26} | {'Success':>7} | {'FinalErr':>8} | {'Steps':>5} | {'Risky%':>6}")
        print("  " + "-" * 64)
        for label, use_res in [
            ("ours_no_memory (gate only)", False),
            ("ours_hysteresis_palace", True),
        ]:
            pal = pal_live if use_res else base_palace.clone_fresh(keep_graph=False)
            res = [
                run_episode(llm, world_model, act_jepa, env, s, g, pal, calib, 26, False, False, use_res, False, 400 + i)
                for i, (s, g) in enumerate(sub_tasks)
            ]
            print(
                f"  {label:<26} | {100*np.mean([x['success'] for x in res]):6.1f}% | "
                f"{np.mean([x['final_err'] for x in res]):8.3f} | "
                f"{np.mean([x['steps'] for x in res]):5.1f} | "
                f"{100*np.mean([x['risky_rate'] for x in res]):5.1f}%"
            )
    print("\n[Hysteresis-Protected Memory Palace Lineage across Suite 3A -> 3B]")
    print(pal_live.format_lineage())


def main():
    llm = FrozenLLMInterface(MODEL_NAME)
    world_model, act_jepa, base_palace, calib = train_layer2_models(llm)
    run_suite_1_static_deadlock(llm, world_model, act_jepa, base_palace, calib)
    run_suite_2_sudden_waze_hazard(llm, world_model, act_jepa, base_palace, calib)
    run_suite_3_hysteresis_drift(llm, world_model, act_jepa, base_palace, calib)


if __name__ == "__main__":
    main()
