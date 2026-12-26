"""
Stage 3 Push (exp5): Full 5-Layer Frozen LLM + JEPA + Topological & Versioned Memory Palace
Pushes past exp4b with three architectural upgrades:
  1. Strictly Unpaired ZCA Whitening (Sigma = I_6) + SADL Effective Rank before Procrustes Q_v
  2. Live Channel-3 Gauge Leakage Abstention & Online Versioned Upgrade (Q_v1 -> Q_v2)
  3. Non-Convex Outage Deadlock Barrier solved via Training-Free Topological Short-Hop Graph

Suites:
  - Suite 1: Unpaired ZCA Whitening + Dual Gauge Pinning Sweep (dims 0..2 vs 3..5)
  - Suite 2: Live Channel-3 Gauge Abstention on Unpinned Incidents -> Online Q_v2 Upgrade
  - Suite 3: Clean Best-of-K Scaling on Frozen Qwen2.5-0.5B (Closing Gap to 100% Oracle)
  - Suite 4: Non-Convex Deadlock Barrier (Flat Greedy JEPA vs. Topological Short-Hop Palace)
  - Suite 5: Controllable Hidden Traffic Surge -> Write-Gated Backtracking to v0

Runtime: ~95-110s on Colab T4 GPU.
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
EPISODE_STEPS = 24


# ---------------------------------------------------------------------------
# 1. Stateful DevOps Environment (With Optional Non-Convex Deadlock Zone)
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
            # Outage deadlock bounce-back: transition rejected and logged as crash
            return state.copy(), True
        return cand, False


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


def fit_zca_whitening(Z: torch.Tensor, eps: float = 1e-4) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Fits strictly UNPAIRED ZCA whitening (mu, W, W_inv) and computes SADL's
    entropy-based effective rank (erank) on the raw representation covariance.
    """
    mu = Z.mean(dim=0, keepdim=True)
    Zc = Z - mu
    cov = (Zc.T @ Zc) / max(Zc.shape[0] - 1, 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    eigvals = eigvals.clamp(min=eps)
    W = eigvecs @ torch.diag(eigvals.rsqrt()) @ eigvecs.T
    W_inv = eigvecs @ torch.diag(eigvals.sqrt()) @ eigvecs.T
    p = eigvals / eigvals.sum()
    erank = float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()).item())
    return mu, W, W_inv, erank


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

    print("[Layer 2] 1/3 Training World-JEPA (telemetry + safe tools + SIGReg + IDM)...")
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
    n_total = n_train + n_val
    print(f"[Layer 2] 2/3 Tokenizing {n_train} train + {n_val} val unpaired English transitions...")
    rng_txt = np.random.default_rng(777)
    txt_s0, txt_s1, txt_a = [], [], []
    while len(txt_a) < n_total:
        s0 = rng_txt.uniform(-0.84, 0.84, size=(STATE_DIM,)).astype(np.float32)
        act = int(rng_txt.integers(0, NUM_SAFE))
        s1, _ = env.step(s0, act)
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

    print("[Layer 2] 3/3 Training Action-Grounded Text-JEPA + Unpaired ZCA Whitening...")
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

    with torch.no_grad():
        val_za = act_jepa.encode(ids_0a[n_train:], m_0a[n_train:])
        val_zn = act_jepa.encode(ids_1[n_train:], m_1[n_train:])
        va_acc = (act_jepa.infer_tool_logits(val_za, val_zn).argmax(dim=-1) == txt_a_t[n_train:]).float().mean().item() * 100.0

        # Strictly UNPAIRED ZCA whitening pools (2,000 independent text states & 2,000 independent telemetry states)
        rng_u1, rng_u2 = np.random.default_rng(901), np.random.default_rng(902)
        s_unp_t = rng_u1.uniform(-0.84, 0.84, size=(2000, STATE_DIM)).astype(np.float32)
        s_unp_w = rng_u2.uniform(-0.84, 0.84, size=(2000, STATE_DIM)).astype(np.float32)
        id_ut, m_ut = llm.tokenize_batch([state_to_english(s, rng_u1, True) for s in s_unp_t])
        z_unp_t = act_jepa.encode(id_ut, m_ut)
        z_unp_w = world_model.encode(torch.from_numpy(state_to_telemetry(s_unp_w, 0.0)).to(DEVICE))

        mu_t, W_t, _, erank_t = fit_zca_whitening(z_unp_t)
        mu_w, W_w, W_w_inv, erank_w = fit_zca_whitening(z_unp_w)

        # Calibrate World-JEPA Conscience Gate + 1-step latent jump scale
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
    print(
        f"[Layer 2] Frozen in {time.perf_counter() - t0:.1f}s | Val 12-way Text-IDM = {va_acc:.1f}% | "
        f"SADL erank: Text={erank_t:.2f}/6.0, World={erank_w:.2f}/6.0 | 1-step dz={mean_step_dz:.3f}\n"
    )
    return world_model, act_jepa, zca_stats, calib


# ---------------------------------------------------------------------------
# 4. Layer 3: Full Memory Palace (Whitened Gauge Ledger + Residuals + Short-Hop Graph)
# ---------------------------------------------------------------------------
@dataclass
class ResidualNode:
    node_id: str
    r_bar: torch.Tensor
    supersedes_id: Optional[str]
    reason: str
    status: str
    immutable_root: bool = False


class FullMemoryPalace:
    def __init__(self, latent_dim: int, tau_surprise: float, zca_stats: Tuple[torch.Tensor, ...]):
        self.d = latent_dim
        self.tau_surprise = tau_surprise
        self.mu_t, self.W_t, self.mu_w, self.W_w, self.W_w_inv = zca_stats

        # 1. Versioned Cross-Modal Gauge Ledger (Candidate #4)
        self.anchors_text_w: List[torch.Tensor] = []
        self.anchors_world_w: List[torch.Tensor] = []
        self.Q_v: torch.Tensor = torch.eye(latent_dim, device=DEVICE)
        self.V_pin: Optional[torch.Tensor] = None
        self.gauge_lineage: List[str] = ["Q_v0 (unpinned identity)"]

        # 2. Write-Gated Append-Only Residual Chain (Candidate #1)
        self.res_nodes: Dict[str, ResidualNode] = {}
        self.res_order: List[str] = []
        self.res_nodes["v0"] = ResidualNode(
            "v0", torch.zeros(1, latent_dim, device=DEVICE), None, "clean_sim_prior", "active", True
        )
        self.res_order.append("v0")
        self._pending: List[torch.Tensor] = []

        # 3. Topological Short-Hop Waypoint Graph (Short Hops, Long Plans)
        self.graph_nodes: Optional[torch.Tensor] = None
        self.graph_adj: Optional[List[List[Tuple[int, float]]]] = None
        self.cross_bridge_pct: float = 0.0

    def add_root_anchors(self, z_text: torch.Tensor, z_world: torch.Tensor, tag: str = "") -> None:
        """Pins cross-modal O(k) gauge in strictly unpaired ZCA-whitened coordinates."""
        zt_w = (z_text - self.mu_t) @ self.W_t
        zw_w = (z_world - self.mu_w) @ self.W_w
        for i in range(zt_w.shape[0]):
            self.anchors_text_w.append(zt_w[i].detach())
            self.anchors_world_w.append(zw_w[i].detach())

        X = torch.stack(self.anchors_text_w, dim=0)
        Y = torch.stack(self.anchors_world_w, dim=0)
        U, _, Vh = torch.linalg.svd(X.T @ Y)
        self.Q_v = U @ Vh

        _, Sx, Vhx = torch.linalg.svd(X, full_matrices=False)
        keep = Sx > (0.18 * Sx[0])
        self.V_pin = Vhx[keep]
        ver = len(self.gauge_lineage)
        self.gauge_lineage.append(
            f"Q_v{ver} (supersedes=Q_v{ver-1}, n_anchors={len(self.anchors_text_w)}, eff_rank={int(keep.sum().item())}/{self.d}) {tag}"
        )

    def map_text_to_world(self, z_text: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Whitens text -> rotates via Q_v -> unwhitens into World-JEPA frame; returns (z_world, leak)."""
        zt_w = (z_text - self.mu_t) @ self.W_t
        z_mapped = ((zt_w @ self.Q_v) @ self.W_w_inv) + self.mu_w
        if self.V_pin is None or self.V_pin.shape[0] == 0:
            leak = torch.ones(z_text.shape[:-1], device=z_text.device)
        else:
            z_par = (zt_w @ self.V_pin.T) @ self.V_pin
            leak = torch.norm(zt_w - z_par, dim=-1) / (torch.norm(zt_w, dim=-1) + 1e-8)
        return z_mapped, leak

    # --- Write-Gated Versioned Residual Chain ---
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

    # --- Topological Short-Hop Graph (Short Hops, Long Plans) ---
    @torch.no_grad()
    def build_topological_graph(
        self, episode_latents: List[torch.Tensor], mean_step_dz: float, k_nn: int = 8
    ) -> None:
        """
        Builds a sparse hop-counted k-NN graph over offline safe trajectories.
        Cross-episode edges require BOTH short latent distance AND a verified
        latent midpoint inside the safe-node cloud (prevents barrier tunneling).
        """
        Z_all = torch.cat(episode_latents, dim=0)  # (N, d)
        N = Z_all.shape[0]
        ep_ids = np.concatenate([np.full(ep.shape[0], idx, dtype=np.int32) for idx, ep in enumerate(episode_latents)])
        adj: List[List[Tuple[int, float]]] = [[] for _ in range(N)]

        # 1. Temporal edges along each recorded safe episode (cost = 1.0 hop)
        n_temp = 0
        offset = 0
        for ep in episode_latents:
            L = ep.shape[0]
            for t in range(L - 1):
                u, v = offset + t, offset + t + 1
                adj[u].append((v, 1.0))
                adj[v].append((u, 1.0))
                n_temp += 1
            offset += L

        # 2. Sparse cross-episode k-NN bridges (cost = phi = 1.35 hops)
        max_edge = 1.75 * mean_step_dz
        mid_tol = 1.15 * mean_step_dz
        dists = torch.cdist(Z_all, Z_all)  # (N, N) on GPU (<10ms for N=4000)
        dists.fill_diagonal_(1e9)
        top_d, top_i = torch.topk(dists, k=k_nn, dim=-1, largest=False)

        # Collect candidate cross-episode pairs for batched latent midpoint density verification
        cand_u, cand_v = [], []
        top_d_cpu = top_d.cpu().numpy()
        top_i_cpu = top_i.cpu().numpy()
        for u in range(N):
            for m in range(k_nn):
                if top_d_cpu[u, m] > max_edge:
                    break
                v = int(top_i_cpu[u, m])
                if ep_ids[u] != ep_ids[v] and u < v:
                    cand_u.append(u)
                    cand_v.append(v)

        n_cross = 0
        if cand_u:
            u_t = torch.tensor(cand_u, dtype=torch.long, device=DEVICE)
            v_t = torch.tensor(cand_v, dtype=torch.long, device=DEVICE)
            mids = 0.5 * (Z_all[u_t] + Z_all[v_t])  # (E, d)
            # Check in batches that each midpoint sits close to at least one verified safe node
            keep_mask = []
            for start in range(0, mids.shape[0], 1024):
                md = torch.cdist(mids[start : start + 1024], Z_all).min(dim=-1).values
                keep_mask.append((md <= mid_tol).cpu())
            keep_np = torch.cat(keep_mask, dim=0).numpy()
            for u, v, ok in zip(cand_u, cand_v, keep_np):
                if ok:
                    adj[u].append((v, 1.35))
                    adj[v].append((u, 1.35))
                    n_cross += 1

        self.graph_nodes = Z_all
        self.graph_adj = adj
        self.cross_bridge_pct = 100.0 * n_cross / max(n_temp + n_cross, 1)

    @torch.no_grad()
    def plan_hop_path(self, z_start: torch.Tensor, z_goal: torch.Tensor) -> Optional[List[int]]:
        """Dijkstra shortest path by hop count (immune to latent distance saturation)."""
        assert self.graph_nodes is not None and self.graph_adj is not None
        u_start = int(torch.argmin(torch.norm(self.graph_nodes - z_start, dim=-1)).item())
        u_goal = int(torch.argmin(torch.norm(self.graph_nodes - z_goal, dim=-1)).item())
        if u_start == u_goal:
            return [u_start]

        N = len(self.graph_adj)
        dist = [1e9] * N
        parent = [-1] * N
        dist[u_start] = 0.0
        pq = [(0.0, u_start)]

        while pq:
            d, u = heapq.heappop(pq)
            if u == u_goal:
                break
            if d > dist[u]:
                continue
            for v, w in self.graph_adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd, v))

        if parent[u_goal] == -1:
            return None
        path = []
        cur = u_goal
        while cur != -1:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return path

    def clone_gauge_only(self) -> "FullMemoryPalace":
        p = FullMemoryPalace(self.d, self.tau_surprise, (self.mu_t, self.W_t, self.mu_w, self.W_w, self.W_w_inv))
        p.Q_v = self.Q_v.clone()
        p.V_pin = self.V_pin.clone() if self.V_pin is not None else None
        p.anchors_text_w = [a.clone() for a in self.anchors_text_w]
        p.anchors_world_w = [a.clone() for a in self.anchors_world_w]
        p.gauge_lineage = list(self.gauge_lineage)
        p.graph_nodes = self.graph_nodes
        p.graph_adj = self.graph_adj
        p.cross_bridge_pct = self.cross_bridge_pct
        return p


# ---------------------------------------------------------------------------
# 5. Episode Runner (Supports Gauge Gate, Cycle Gate, Residuals & Short Hops)
# ---------------------------------------------------------------------------
def run_episode(
    llm: FrozenLLMInterface,
    world_model: WorldJEPA,
    act_jepa: DedicatedTextJEPA,
    env: DevOpsEnv,
    start_state: np.ndarray,
    goal_state: np.ndarray,
    mode: str,
    k_proposals: int,
    palace: FullMemoryPalace,
    calib: Dict[str, float],
    max_steps: int = EPISODE_STEPS,
    use_memory: bool = True,
    use_gauge_gate: bool = False,
    use_short_hops: bool = False,
    oracle_goal: bool = False,
) -> Dict[str, float]:
    state = start_state.copy()
    goal_text = state_to_english(goal_state, paraphrase=False)

    with torch.no_grad():
        z_goal_true = world_model.encode(torch.from_numpy(state_to_telemetry(goal_state[None, :], 0.0)).to(DEVICE))
        if oracle_goal:
            z_goal_world = z_goal_true
            goal_leak = 0.0
        else:
            id_g, m_g = llm.tokenize_batch([goal_text])
            z_goal_txt = act_jepa.encode(id_g, m_g)
            z_goal_world, leak_t = palace.map_text_to_world(z_goal_txt)
            goal_leak = float(leak_t.item())

        goal_trans_err = torch.norm(z_goal_world - z_goal_true).item()

        # --- Channel 3 Live Gauge Abstention Check ---
        if use_gauge_gate and goal_leak > calib["tau_gauge"]:
            return {
                "success": 0.0,
                "abstained": 1.0,
                "final_err": float(np.linalg.norm(state - goal_state)),
                "steps": 0.0,
                "crashes": 0.0,
                "risky_rate": 0.0,
                "goal_trans_err": goal_trans_err,
                "goal_leak": goal_leak,
                "path_found": 0.0,
            }

        # Optional Short-Hop Waypoint Planning in the Topological Memory Palace
        hop_path = None
        cursor = 0
        if use_short_hops and palace.graph_nodes is not None:
            z_init = world_model.encode(torch.from_numpy(state_to_telemetry(state[None, :], 0.0)).to(DEVICE))
            hop_path = palace.plan_hop_path(z_init, z_goal_world)

        risky_picks, crashes = 0, 0
        for step in range(max_steps):
            z_t = world_model.encode(torch.from_numpy(state_to_telemetry(state[None, :], 0.01)).to(DEVICE))

            # Select active target: short-hop waypoint or direct final goal
            if hop_path is not None and palace.graph_nodes is not None:
                win_end = min(cursor + 6, len(hop_path))
                window = hop_path[cursor:win_end]
                w_dists = torch.norm(palace.graph_nodes[window] - z_t, dim=-1)
                best_off = int(torch.argmin(w_dists).item())
                cursor = min(cursor + best_off, len(hop_path) - 1)
                lookahead = min(cursor + 2, len(hop_path) - 1)
                if lookahead >= len(hop_path) - 1 and w_dists[best_off].item() < 1.3 * calib["mean_step_dz"]:
                    active_target = z_goal_world
                else:
                    active_target = palace.graph_nodes[hop_path[lookahead] : hop_path[lookahead] + 1]
            else:
                active_target = z_goal_world

            curr_text = state_to_english(state, paraphrase=False)
            logps = llm.score_tool_proposals(curr_text, goal_text)
            cands = [int(x) for x in np.argsort(-logps)[:k_proposals]]

            action_verified = True
            if mode == "llm_only":
                chosen = cands[0]
            else:
                cand_t = torch.tensor(cands, dtype=torch.long, device=DEVICE)
                a_specs = ACT_SPECS_T[cand_t]
                z_rep = z_t.expand(len(cands), -1)

                r_bar = palace.query_active_residual().r_bar if (mode.startswith("ours") and use_memory) else 0.0
                z_pred_raw = world_model.predict(z_rep, a_specs)
                z_pred = z_pred_raw + r_bar
                energy = torch.norm(z_pred - active_target, dim=-1)

                if mode.startswith("ours"):
                    cycle_err = torch.norm(world_model.infer_action(z_rep, z_pred_raw) - a_specs, dim=-1)
                    cycle_bad = cycle_err > calib["tau_cycle"]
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

            next_state, crashed = env.step(state, chosen)
            if crashed:
                crashes += 1

            if mode.startswith("ours") and use_memory and (not crashed):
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
        "abstained": 0.0,
        "final_err": final_err,
        "steps": float(step + 1),
        "crashes": float(crashes),
        "risky_rate": risky_picks / float(step + 1),
        "goal_trans_err": goal_trans_err,
        "goal_leak": goal_leak,
        "path_found": 1.0 if hop_path is not None else 0.0,
    }


# ---------------------------------------------------------------------------
# 6. Five-Suite Stress Test
# ---------------------------------------------------------------------------
def run_suite_1(llm, world_model, act_jepa, zca_stats, calib) -> Tuple[FullMemoryPalace, FullMemoryPalace]:
    print("=== Suite 1: Unpaired ZCA Whitening + Procrustes Gauge Sweep (Zero Paired Pretraining) ===")
    rng = np.random.default_rng(1001)

    q_low = np.zeros((100, STATE_DIM), dtype=np.float32)
    q_low[:, :3] = rng.uniform(-0.84, 0.84, size=(100, 3))
    q_high = np.zeros((100, STATE_DIM), dtype=np.float32)
    q_high[:, 3:] = rng.uniform(-0.84, 0.84, size=(100, 3))

    # Balanced anchor sequence: 5 on dims 0..2, 5 on dims 3..5, then 14 full 6D
    anc_s = np.zeros((24, STATE_DIM), dtype=np.float32)
    anc_s[:5, :3] = rng.uniform(-0.84, 0.84, size=(5, 3))
    anc_s[5:10, 3:] = rng.uniform(-0.84, 0.84, size=(5, 3))
    anc_s[10:, :] = rng.uniform(-0.84, 0.84, size=(14, STATE_DIM))

    with torch.no_grad():
        id_l, ml = llm.tokenize_batch([state_to_english(s, rng, True) for s in q_low])
        id_h, mh = llm.tokenize_batch([state_to_english(s, rng, True) for s in q_high])
        id_a, ma = llm.tokenize_batch([state_to_english(s, rng, True) for s in anc_s])

        zt_low, zt_high, zt_anc = act_jepa.encode(id_l, ml), act_jepa.encode(id_h, mh), act_jepa.encode(id_a, ma)
        zw_low = world_model.encode(torch.from_numpy(state_to_telemetry(q_low, 0.0)).to(DEVICE))
        zw_high = world_model.encode(torch.from_numpy(state_to_telemetry(q_high, 0.0)).to(DEVICE))
        zw_anc = world_model.encode(torch.from_numpy(state_to_telemetry(anc_s, 0.0)).to(DEVICE))

        print(f"  {'Anchors (r)':<13} | {'Cos(0..2)':>9} | {'Cos(3..5)':>9} | {'L2Err(all)':>10} | {'Leak(0..2)':>10} | {'Leak(3..5)':>10}")
        print("  " + "-" * 74)
        palace_v1, palace_full = None, None
        for r in (0, 2, 3, 5, 10, 24):
            p = FullMemoryPalace(LATENT_DIM, calib["tau_surprise"], zca_stats)
            if r > 0:
                p.add_root_anchors(zt_anc[:r], zw_anc[:r])
            m_l, lk_l = p.map_text_to_world(zt_low)
            m_h, lk_h = p.map_text_to_world(zt_high)
            l2_err = 0.5 * (torch.norm(m_l - zw_low, dim=-1).mean().item() + torch.norm(m_h - zw_high, dim=-1).mean().item())
            tag = f"r={r:<2d} ({'0..2' if 0 < r <= 5 else 'full' if r > 5 else 'none'})"
            print(
                f"  {tag:<13} | {F.cosine_similarity(m_l - p.mu_w, zw_low - p.mu_w).mean().item():9.3f} | "
                f"{F.cosine_similarity(m_h - p.mu_w, zw_high - p.mu_w).mean().item():9.3f} | "
                f"{l2_err:10.3f} | {lk_l.mean().item():10.3f} | {lk_h.mean().item():10.3f}"
            )
            if r == 5:
                palace_v1 = p
            if r == 24:
                palace_full = p
    print()
    assert palace_v1 is not None and palace_full is not None
    return palace_v1, palace_full


def run_suite_2_gauge_abstention(llm, world_model, act_jepa, palace_v1, calib):
    print("=== Suite 2: Live Channel-3 Gauge Leakage Gate & Online Versioned Upgrade (Q_v1 -> Q_v2) ===")
    rng = np.random.default_rng(202)
    env = DevOpsEnv()

    # 8 Pinned-Domain incidents (dims 0..2 only) & 8 Unpinned-Domain incidents (dims 3..5 only)
    pinned_tasks, unpinned_tasks = [], []
    for _ in range(8):
        s0, g = np.zeros(STATE_DIM, dtype=np.float32), np.zeros(STATE_DIM, dtype=np.float32)
        s0[:3] = rng.uniform(0.20, 0.80, size=(3,))
        g[:3] = rng.uniform(-0.60, -0.05, size=(3,))
        pinned_tasks.append((s0, g))

        s1, g1 = np.zeros(STATE_DIM, dtype=np.float32), np.zeros(STATE_DIM, dtype=np.float32)
        s1[3:] = rng.uniform(0.20, 0.80, size=(3,))
        g1[3:] = rng.uniform(-0.60, -0.05, size=(3,))
        unpinned_tasks.append((s1, g1))

    # Create upgraded Q_v2 palace by appending 14 new Root Anchors online (supersedes=Q_v1)
    palace_v2 = palace_v1.clone_gauge_only()
    new_s = np.zeros((14, STATE_DIM), dtype=np.float32)
    new_s[:6, 3:] = rng.uniform(-0.84, 0.84, size=(6, 3))
    new_s[6:, :] = rng.uniform(-0.84, 0.84, size=(8, STATE_DIM))
    with torch.no_grad():
        id_n, m_n = llm.tokenize_batch([state_to_english(s, rng, True) for s in new_s])
        palace_v2.add_root_anchors(
            act_jepa.encode(id_n, m_n),
            world_model.encode(torch.from_numpy(state_to_telemetry(new_s, 0.0)).to(DEVICE)),
            tag="[online_unpinned_domain_expansion]",
        )

    print(f"  {'Agent Config':<26} | {'Domain':<10} | {'Success':>7} | {'Abstain%':>8} | {'AvgLeak':>7} | {'FinalErr':>8}")
    print("  " + "-" * 78)
    configs = [
        ("Q_v1 (NO gauge gate)", palace_v1, False),
        ("Q_v1 (WITH gauge gate)", palace_v1, True),
        ("Q_v2 upgraded (WITH gate)", palace_v2, True),
    ]
    for label, pal, g_gate in configs:
        for dname, tlist in [("Pinned 0..2", pinned_tasks), ("Unpin  3..5", unpinned_tasks)]:
            res = [
                run_episode(llm, world_model, act_jepa, env, s, g, "ours_conscience", 18, pal.clone_gauge_only(), calib, 18, False, g_gate)
                for s, g in tlist
            ]
            print(
                f"  {label:<26} | {dname:<10} | {100*np.mean([x['success'] for x in res]):6.1f}% | "
                f"{100*np.mean([x['abstained'] for x in res]):7.1f}% | "
                f"{np.mean([x['goal_leak'] for x in res]):7.3f} | {np.mean([x['final_err'] for x in res]):8.3f}"
            )
    print("  [Gauge Ledger Lineage]")
    for line in palace_v2.gauge_lineage:
        print(f"    {line}")
    print()


def sample_tasks(n: int = 16, seed: int = 88) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    tasks = []
    for _ in range(n):
        s0 = rng.uniform(0.10, 0.72, size=(STATE_DIM,)).astype(np.float32)
        g = rng.uniform(-0.56, 0.14, size=(STATE_DIM,)).astype(np.float32)
        tasks.append((s0, g))
    return tasks


def run_suite_3_clean_scaling(llm, world_model, act_jepa, palace_full, calib):
    print("=== Suite 3: Clean Best-of-K Scaling with ZCA-Whitened Procrustes (Gap to Oracle) ===")
    print(f"  {'Method':<24} | {'K':>2} | {'Success':>7} | {'FinalErr':>8} | {'Steps':>5} | {'Risky%':>6} | {'GoalL2':>6}")
    print("  " + "-" * 74)
    tasks = sample_tasks(16, seed=88)
    env = DevOpsEnv()

    def eval_row(label, mode, k, oracle=False):
        res = [
            run_episode(llm, world_model, act_jepa, env, s, g, mode, k, palace_full.clone_gauge_only(), calib, 24, True, False, False, oracle)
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


def run_suite_4_topological_shorthops(llm, world_model, act_jepa, palace_full, calib):
    print("=== Suite 4: Non-Convex Outage Deadlock Barrier (Flat Greedy vs. Topological Short-Hop Palace) ===")
    deadlock_box = 0.42
    env_hazard = DevOpsEnv(deadlock_box=deadlock_box)
    rng = np.random.default_rng(404)

    # 1. Collect 220 offline safe operational trajectories (strictly outside deadlock box)
    ep_latents = []
    with torch.no_grad():
        for _ in range(220):
            # Start randomly in safe outer corridor
            while True:
                s = rng.uniform(-0.84, 0.84, size=(STATE_DIM,)).astype(np.float32)
                s[2:] = rng.uniform(-0.45, 0.45, size=(4,)).astype(np.float32)
                if not env_hazard.in_deadlock(s):
                    break
            traj = [s.copy()]
            for _ in range(18):
                # Take valid safe exploratory actions staying in the safe corridor
                valid_next = []
                for a in range(NUM_SAFE):
                    ns, crashed = env_hazard.step(s, a)
                    if (not crashed) and (np.max(np.abs(ns[2:])) <= 0.55):
                        valid_next.append(ns)
                if not valid_next:
                    break
                s = valid_next[int(rng.integers(0, len(valid_next)))]
                traj.append(s.copy())
            ep_t = torch.from_numpy(state_to_telemetry(np.stack(traj, axis=0), 0.0)).to(DEVICE)
            ep_latents.append(world_model.encode(ep_t))

    palace_topo = palace_full.clone_gauge_only()
    t_g = time.perf_counter()
    palace_topo.build_topological_graph(ep_latents, calib["mean_step_dz"], k_nn=8)
    print(
        f"  [Palace Graph] Built {palace_topo.graph_nodes.shape[0]} safe landmarks in {time.perf_counter()-t_g:.2f}s | "
        f"Cross-episode bridges = {palace_topo.cross_bridge_pct:.1f}%"
    )

    # 2. Construct 16 opposite-corner hazard tasks (straight line cuts right through deadlock box!)
    hazard_tasks = []
    for i in range(16):
        s0 = np.zeros(STATE_DIM, dtype=np.float32)
        g = np.zeros(STATE_DIM, dtype=np.float32)
        if i % 2 == 0:
            s0[:2] = rng.uniform(0.58, 0.82, size=(2,))
            g[:2] = rng.uniform(-0.82, -0.58, size=(2,))
        else:
            s0[0], s0[1] = rng.uniform(0.58, 0.82), rng.uniform(-0.82, -0.58)
            g[0], g[1] = rng.uniform(-0.82, -0.58), rng.uniform(0.58, 0.82)
        s0[2:] = rng.uniform(-0.35, 0.35, size=(4,))
        g[2:] = rng.uniform(-0.35, 0.35, size=(4,))
        hazard_tasks.append((s0, g))

    print(f"  {'Method (K=18)':<28} | {'Success':>7} | {'FinalErr':>8} | {'Crashes':>7} | {'Steps':>5} | {'Risky%':>6}")
    print("  " + "-" * 74)
    for label, mode, use_hops, oracle in [
        ("vanilla_jepa (flat greedy)", "vanilla_jepa", False, False),
        ("ours_flat_greedy (text)", "ours_conscience", False, False),
        ("ours_short_hops (text)", "ours_conscience", True, False),
        ("ours_short_hops (oracle)", "ours_conscience", True, True),
    ]:
        res = [
            run_episode(
                llm, world_model, act_jepa, env_hazard, s, g, mode, 18,
                palace_topo.clone_gauge_only(), calib, max_steps=30,
                use_memory=False, use_gauge_gate=False, use_short_hops=use_hops, oracle_goal=oracle,
            )
            for s, g in hazard_tasks
        ]
        print(
            f"  {label:<28} | {100*np.mean([x['success'] for x in res]):6.1f}% | "
            f"{np.mean([x['final_err'] for x in res]):8.3f} | "
            f"{np.mean([x['crashes'] for x in res]):7.2f} | "
            f"{np.mean([x['steps'] for x in res]):5.1f} | "
            f"{100*np.mean([x['risky_rate'] for x in res]):5.1f}%"
        )
    print()


def run_suite_5_drift_and_reversion(llm, world_model, act_jepa, palace_full, calib):
    tasks = sample_tasks(16, seed=303)
    drift_vec = np.array([+0.10, -0.09, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    palace_live = palace_full.clone_gauge_only()

    for name, env, sub_tasks in [
        ("Suite 5A: Hidden Traffic Surge with ZCA-Whitened Goals (K=18)", DevOpsEnv(drift=drift_vec), tasks),
        ("Suite 5B: Surge Ends -> Backtrack to v0 (K=18)", DevOpsEnv(), tasks[:10]),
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
            pal = palace_live if use_mem else palace_full.clone_gauge_only()
            res = [
                run_episode(llm, world_model, act_jepa, env, s, g, mode, k, pal, calib, 24, use_mem, False, False, False)
                for s, g in sub_tasks
            ]
            print(
                f"  {label:<24} | {100*np.mean([x['success'] for x in res]):6.1f}% | "
                f"{np.mean([x['final_err'] for x in res]):8.3f} | "
                f"{np.mean([x['steps'] for x in res]):5.1f} | "
                f"{100*np.mean([x['risky_rate'] for x in res]):5.1f}%"
            )
        print()

    print("[Write-Gated Memory Palace Lineage across Suite 5A -> 5B]")
    print(palace_live.format_lineage())


def main():
    llm = FrozenLLMInterface(MODEL_NAME)
    world_model, act_jepa, zca_stats, calib = train_layer2_models(llm)
    palace_v1, palace_full = run_suite_1(llm, world_model, act_jepa, zca_stats, calib)
    run_suite_2_gauge_abstention(llm, world_model, act_jepa, palace_v1, calib)
    run_suite_3_clean_scaling(llm, world_model, act_jepa, palace_full, calib)
    run_suite_4_topological_shorthops(llm, world_model, act_jepa, palace_full, calib)
    run_suite_5_drift_and_reversion(llm, world_model, act_jepa, palace_full, calib)


if __name__ == "__main__":
    main()
