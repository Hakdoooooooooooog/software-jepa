#!/usr/bin/env python3
"""Extract frozen Qwen2.5-Coder-1.5B embeddings for exp15 Step 2B.

Runs once on Colab L4 in bfloat16 with SDPA, exact string deduplication,
length-sorted dynamic padding (pad_to_multiple_of=8), penultimate-layer hook,
and atomic per-array/per-shard checkpointing (--resume). Local CPU dry-run
uses --synthetic (no LLM download).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MAX_STEPS = 16
PATCH_MAX_TOKENS = 512
ISSUE_MAX_TOKENS = 384
STEP_MAX_TOKENS = 160
TEST_MAX_TOKENS = 64
DEFAULT_BATCH = 128
DEFAULT_MAX_BATCH_TOKENS = 16384
DEFAULT_SHARD_SIZE = 200_000
SYNTHETIC_DIM = 64
REAL_DIM_FALLBACK = 1536
CACHE_BUDGET_BYTES = 6 * 1024**3

FORBIDDEN_FEATURE_TOKENS = ("total_steps", "n_stored_steps")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_no_leak_text(text: str, where: str) -> None:
    lowered = text.lower()
    for tok in FORBIDDEN_FEATURE_TOKENS:
        if tok in lowered:
            raise AssertionError(f"{where} leaked forbidden token {tok!r}")


def _as_list(value) -> list:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def build_step_summary(
    step_idx: int,
    tool: str,
    action: str,
    obs: str,
    touched: str,
    error_sig: str,
    test_sig: str,
    churn: int,
) -> str:
    """Causal per-step text with compact structured fields before ACTION/OBS."""
    text = (
        f"STEP {int(step_idx)}\n"
        f"TOOL: {tool or ''}\n"
        f"TEST: {(test_sig or '')[:64]}\n"
        f"CHURN: {int(churn)}\n"
        f"ERROR: {(error_sig or '')[:128]}\n"
        f"FILES: {(touched or '')[:128]}\n"
        f"ACTION: {(action or '')[:192]}\n"
        f"OBS: {(obs or '')[:256]}"
    )
    assert_no_leak_text(text, f"step {step_idx} summary")
    return text


def trajectory_step_summaries(row, max_steps: int = MAX_STEPS) -> list[str]:
    step_idx = _as_list(row.step_idx)
    tools = _as_list(row.tool_or_cmd_type)
    actions = _as_list(row.action_snippet_256c)
    obs = _as_list(row.obs_snippet_512c)
    files = _as_list(row.touched_files)
    errors = _as_list(row.error_sig)
    tests = _as_list(row.test_run_signal)
    churn = _as_list(row.diff_churn_so_far)
    n = min(max_steps, max(len(step_idx), len(actions), len(obs), int(getattr(row, "n_stored_steps", 0) or 0)))
    # n_stored_steps is used only as a length bound, never written into features.
    out = []
    for i in range(n):
        summary = build_step_summary(
            step_idx=int(step_idx[i]) if i < len(step_idx) else i + 1,
            tool=str(tools[i]) if i < len(tools) else "",
            action=str(actions[i]) if i < len(actions) else "",
            obs=str(obs[i]) if i < len(obs) else "",
            touched=str(files[i]) if i < len(files) else "",
            error_sig=str(errors[i]) if i < len(errors) else "",
            test_sig=str(tests[i]) if i < len(tests) else "",
            churn=int(churn[i]) if i < len(churn) else 0,
        )
        # Causal invariant: build_step_summary is called only with step-i fields.
        out.append(summary)
    return out


def dedup_texts(texts: list[str]) -> tuple[list[str], np.ndarray]:
    """Exact string deduplication returning (unique_texts, inverse_index int32)."""
    seen: dict[str, int] = {}
    uniq: list[str] = []
    inv = np.empty(len(texts), dtype=np.int32)
    for i, s in enumerate(texts):
        idx = seen.get(s)
        if idx is None:
            idx = len(uniq)
            seen[s] = idx
            uniq.append(s)
        inv[i] = idx
    return uniq, inv


def synthetic_embed(texts: Iterable[str], dim: int, seed: int = 15) -> np.ndarray:
    text_list = list(texts)
    if not text_list:
        return np.zeros((0, dim), dtype=np.float16)
    uniq, inv = dedup_texts(text_list)
    rows = []
    for text in uniq:
        digest = hashlib.sha256(f"{seed}|{text}".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        vec = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
        nrm = np.linalg.norm(vec) + 1e-8
        rows.append((vec / nrm).astype(np.float16))
    uniq_emb = np.stack(rows, axis=0)
    return uniq_emb[inv]


def _save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.stem + ".tmp.npy")
    with tmp_path.open("wb") as f:
        np.save(f, arr)
    os.replace(tmp_path, path)


def _save_npz_atomic(path: Path, compressed: bool, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.stem + ".tmp.npz")
    with tmp_path.open("wb") as f:
        if compressed:
            np.savez_compressed(f, **arrays)
        else:
            np.savez(f, **arrays)
    os.replace(tmp_path, path)


def _valid_cached_array(
    path: Path,
    expected_shape: tuple[int, ...],
    synthetic: bool,
    model_id: str,
    array_key: str = "emb",
    extra_shapes: dict[str, tuple[int, ...]] | None = None,
) -> bool:
    if not path.exists():
        return False
    expected_mid = "" if synthetic else model_id
    try:
        with np.load(path, allow_pickle=False) as z:
            if array_key not in z.files:
                return False
            if "meta_synthetic" not in z.files or "meta_model_id" not in z.files:
                return False
            if bool(np.asarray(z["meta_synthetic"]).item()) != bool(synthetic):
                return False
            if str(np.asarray(z["meta_model_id"]).item()) != expected_mid:
                return False
            if tuple(z[array_key].shape) != expected_shape:
                return False
            if extra_shapes:
                for k, shp in extra_shapes.items():
                    if k not in z.files or tuple(z[k].shape) != shp:
                        return False
    except Exception:
        return False
    return True


def _shard_fingerprint(model_id: str, max_tokens: int, uniq_texts: list[str], char_order: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(model_id.encode("utf-8"))
    h.update(f"|{max_tokens}|{len(uniq_texts)}|".encode("utf-8"))
    if len(char_order) > 0:
        h.update(uniq_texts[int(char_order[0])].encode("utf-8", errors="ignore"))
        h.update(b"|")
        h.update(uniq_texts[int(char_order[-1])].encode("utf-8", errors="ignore"))
    return h.hexdigest()[:12]


class FrozenQwenEncoder:
    def __init__(
        self,
        device: str,
        batch_size: int,
        max_batch_tokens: int = DEFAULT_MAX_BATCH_TOKENS,
    ):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.max_batch_tokens = int(max_batch_tokens)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.attn_implementation = "sdpa"
        try:
            self.model = AutoModel.from_pretrained(
                MODEL_ID,
                torch_dtype=self.dtype,
                attn_implementation="sdpa",
                trust_remote_code=True,
            )
        except TypeError:
            self.attn_implementation = "default"
            self.model = AutoModel.from_pretrained(
                MODEL_ID,
                torch_dtype=self.dtype,
                trust_remote_code=True,
            )
        self.model.config.use_cache = False
        self.model.to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.hidden_size = int(self.model.config.hidden_size)
        self.use_penultimate_hook = self._probe_penultimate_hook()
        alloc_gb = torch.cuda.memory_allocated(self.device) / 1e9 if self.device.type == "cuda" else 0.0
        resv_gb = torch.cuda.memory_reserved(self.device) / 1e9 if self.device.type == "cuda" else 0.0
        print(
            f"[encoder] model={MODEL_ID} device={self.device} dtype={self.dtype} "
            f"attn={self.attn_implementation} hidden={self.hidden_size} "
            f"penult_hook={self.use_penultimate_hook} "
            f"vram_alloc={alloc_gb:.2f}GB vram_reserved={resv_gb:.2f}GB",
            flush=True,
        )

    def _probe_penultimate_hook(self) -> bool:
        torch = self.torch
        if not (hasattr(self.model, "layers") and len(self.model.layers) >= 2):
            return False
        captured: dict[str, object] = {}

        def _hook(_mod, _inp, output):
            captured["out"] = output[0] if isinstance(output, (tuple, list)) else output

        handle = self.model.layers[-2].register_forward_hook(_hook)
        try:
            probe = self.tokenizer(
                ["def foo(): return 1", "print('hello world')"],
                padding=True,
                truncation=True,
                max_length=32,
                pad_to_multiple_of=8,
                return_tensors="pt",
            )
            probe = {k: v.to(self.device) for k, v in probe.items() if k in ("input_ids", "attention_mask")}
            with torch.inference_mode():
                out = self.model(**probe, output_hidden_states=True, use_cache=False)
                ref = out.hidden_states[-2]
            hooked = captured.get("out")
            if hooked is None or hooked.shape != ref.shape:
                return False
            return bool(torch.allclose(hooked.float(), ref.float(), atol=1e-2, rtol=1e-2))
        except Exception as exc:
            print(f"[encoder] penultimate hook probe skipped: {exc}", flush=True)
            return False
        finally:
            handle.remove()

    def _encode_shard(
        self,
        shard_texts: list[str],
        max_tokens: int,
        desc: str,
        progress: dict[str, float],
    ) -> np.ndarray:
        torch = self.torch
        n_shard = len(shard_texts)
        if n_shard == 0:
            return np.zeros((0, self.hidden_size), dtype=np.float16)

        enc = self.tokenizer(
            shard_texts,
            padding=False,
            truncation=True,
            max_length=max_tokens,
            add_special_tokens=True,
        )
        all_ids: list[list[int]] = enc["input_ids"]
        tok_lens = np.fromiter((len(ids) for ids in all_ids), dtype=np.int32, count=n_shard)
        tok_order = np.argsort(tok_lens, kind="mergesort")

        # Pack dynamic token-budget batches sorted by exact token length.
        max_items = max(self.batch_size, 256)
        batches: list[np.ndarray] = []
        cur_start = 0
        while cur_start < n_shard:
            cur_end = cur_start + 1
            cur_max_len = int(tok_lens[tok_order[cur_start]])
            while cur_end < n_shard and (cur_end - cur_start) < max_items:
                cand_len = int(tok_lens[tok_order[cur_end]])
                padded_8 = ((cand_len + 7) // 8) * 8
                if padded_8 * (cur_end - cur_start + 1) > self.max_batch_tokens:
                    break
                cur_max_len = cand_len
                cur_end += 1
            batches.append(tok_order[cur_start:cur_end])
            cur_start = cur_end

        out = np.empty((n_shard, self.hidden_size), dtype=np.float16)
        captured: dict[str, object] = {}
        handle = None
        if self.use_penultimate_hook:
            def _hook(_mod, _inp, output):
                captured["out"] = output[0] if isinstance(output, (tuple, list)) else output
            handle = self.model.layers[-2].register_forward_hook(_hook)

        try:
            with torch.inference_mode():
                for batch_pos in batches:
                    batch_ids = [all_ids[int(p)] for p in batch_pos]
                    padded = self.tokenizer.pad(
                        {"input_ids": batch_ids},
                        padding=True,
                        pad_to_multiple_of=8,
                        return_tensors="pt",
                    )
                    tok = {
                        k: v.to(self.device, non_blocking=True)
                        for k, v in padded.items()
                        if k in ("input_ids", "attention_mask")
                    }
                    if handle is not None:
                        captured.clear()
                        self.model(**tok, output_hidden_states=False, use_cache=False)
                        layer = captured["out"]
                    else:
                        layer = self.model(**tok, output_hidden_states=True, use_cache=False).hidden_states[-2]
                    mask = tok["attention_mask"].unsqueeze(-1).float()
                    pooled = (layer.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                    if not torch.isfinite(pooled).all():
                        raise RuntimeError(f"[{desc}] non-finite embeddings encountered")
                    norms = pooled.norm(dim=-1)
                    arr = pooled.to(dtype=torch.float16).cpu().numpy()
                    out[batch_pos] = arr

                    b_len = len(batch_pos)
                    b_tok = int(tok["input_ids"].numel())
                    progress["encoded"] += b_len
                    progress["tokens"] += b_tok
                    progress["norm_sum"] += float(norms.sum().item())
                    progress["norm_cnt"] += b_len

                    if progress["encoded"] >= progress["next_log"]:
                        elapsed = max(time.time() - progress["t_start"], 1e-6)
                        ips = progress["encoded"] / elapsed
                        tps = progress["tokens"] / elapsed
                        rem = max(0.0, progress["remaining_target"] - progress["encoded"])
                        eta_min = (rem / max(ips, 1e-6)) / 60.0
                        done_tot = progress["skipped"] + progress["encoded"]
                        tot = max(progress["total"], 1.0)
                        norm_mean = progress["norm_sum"] / max(progress["norm_cnt"], 1.0)
                        alloc_gb = torch.cuda.memory_allocated(self.device) / 1e9 if self.device.type == "cuda" else 0.0
                        peak_gb = torch.cuda.max_memory_allocated(self.device) / 1e9 if self.device.type == "cuda" else 0.0
                        print(
                            f"[{desc}] {int(done_tot)}/{int(tot)} ({100.0 * done_tot / tot:.1f}%) | "
                            f"{ips:.1f} items/s | {tps:.0f} tok/s | ETA {eta_min:.1f} min | "
                            f"norm={norm_mean:.3f} | vram={alloc_gb:.2f}/{peak_gb:.2f} GB",
                            flush=True,
                        )
                        progress["next_log"] = progress["encoded"] + 25_000.0
        finally:
            if handle is not None:
                handle.remove()
        return out

    def encode_unique_sharded(
        self,
        uniq_texts: list[str],
        max_tokens: int,
        desc: str = "encode",
        shard_dir: Path | None = None,
        shard_size: int = DEFAULT_SHARD_SIZE,
        resume: bool = False,
        on_shard: Callable[[np.ndarray, np.ndarray], None] | None = None,
    ) -> np.ndarray | None:
        n_uniq = len(uniq_texts)
        if n_uniq == 0:
            return None if on_shard is not None else np.zeros((0, self.hidden_size), dtype=np.float16)

        char_order = np.argsort([len(s) for s in uniq_texts], kind="mergesort")
        shard_tag = _shard_fingerprint(MODEL_ID, max_tokens, uniq_texts, char_order)
        if shard_dir is not None:
            shard_dir.mkdir(parents=True, exist_ok=True)

        # Count pre-existing valid shards first for accurate ETA denominator.
        shard_ranges: list[tuple[int, int, int, Path | None]] = []
        skipped_est = 0
        for s_idx, s_start in enumerate(range(0, n_uniq, shard_size)):
            s_end = min(n_uniq, s_start + shard_size)
            sp = (shard_dir / f"{desc}_{shard_tag}_shard{s_idx:03d}.npy") if shard_dir is not None else None
            if resume and sp is not None and sp.exists():
                skipped_est += s_end - s_start
            shard_ranges.append((s_idx, s_start, s_end, sp))

        progress = {
            "total": float(n_uniq),
            "skipped": 0.0,
            "remaining_target": float(max(n_uniq - skipped_est, 1)),
            "encoded": 0.0,
            "tokens": 0.0,
            "norm_sum": 0.0,
            "norm_cnt": 0.0,
            "t_start": time.time(),
            "next_log": 2000.0,
        }

        uniq_out = None if on_shard is not None else np.empty((n_uniq, self.hidden_size), dtype=np.float16)
        for s_idx, s_start, s_end, sp in shard_ranges:
            shard_ids = char_order[s_start:s_end]
            shard_arr: np.ndarray | None = None
            if resume and sp is not None and sp.exists():
                try:
                    loaded = np.load(sp, allow_pickle=False)
                    if loaded.shape == (len(shard_ids), self.hidden_size) and np.isfinite(loaded).all():
                        shard_arr = loaded.astype(np.float16, copy=False)
                        progress["skipped"] += len(shard_ids)
                        print(f"[{desc}] shard {s_idx:03d} resumed ({len(shard_ids)} items) from {sp.name}", flush=True)
                except Exception as exc:
                    print(f"[{desc}] shard {s_idx:03d} unreadable ({exc}); recomputing", flush=True)

            if shard_arr is None:
                # Recompute remaining_target if an assumed-resumed shard had to be rerun.
                progress["remaining_target"] = max(progress["total"] - progress["skipped"], 1.0)
                shard_texts = [uniq_texts[int(u)] for u in shard_ids]
                shard_arr = self._encode_shard(shard_texts, max_tokens=max_tokens, desc=desc, progress=progress)
                if sp is not None:
                    _save_npy_atomic(sp, shard_arr)
                    print(f"[{desc}] shard {s_idx:03d} saved ({len(shard_ids)} items) -> {sp.name}", flush=True)

            if on_shard is not None:
                on_shard(shard_ids, shard_arr)
            else:
                uniq_out[shard_ids] = shard_arr

        if progress["encoded"] > 0:
            elapsed = max(time.time() - progress["t_start"], 1e-6)
            ips = progress["encoded"] / elapsed
            norm_mean = progress["norm_sum"] / max(progress["norm_cnt"], 1.0)
            peak_gb = self.torch.cuda.max_memory_allocated(self.device) / 1e9 if self.device.type == "cuda" else 0.0
            print(
                f"[{desc}] done: encoded={int(progress['encoded'])} resumed={int(progress['skipped'])} "
                f"elapsed={elapsed/60.0:.2f} min ({ips:.1f} items/s) norm={norm_mean:.3f} peak_vram={peak_gb:.2f} GB",
                flush=True,
            )
        return uniq_out

    def encode(
        self,
        texts: list[str],
        max_tokens: int,
        desc: str = "encode",
        shard_dir: Path | None = None,
        shard_size: int = DEFAULT_SHARD_SIZE,
        resume: bool = False,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.hidden_size), dtype=np.float16)
        uniq_texts, inv_idx = dedup_texts(texts)
        saved = len(texts) - len(uniq_texts)
        print(
            f"[{desc}] total={len(texts)} unique={len(uniq_texts)} dedup_saved={saved} "
            f"({100.0 * saved / max(len(texts), 1):.2f}%) max_tokens={max_tokens}",
            flush=True,
        )
        uniq_emb = self.encode_unique_sharded(
            uniq_texts,
            max_tokens=max_tokens,
            desc=desc,
            shard_dir=shard_dir,
            shard_size=shard_size,
            resume=resume,
        )
        if uniq_emb is None or not np.isfinite(uniq_emb).all():
            raise RuntimeError(f"[{desc}] non-finite values in unique embeddings")
        return uniq_emb[inv_idx]


def cache_nbytes(cache_dir: Path) -> int:
    total = 0
    for p in cache_dir.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def qualifying_nebius_test_ids(patches: pd.DataFrame) -> set[str]:
    nt = patches[patches["split"].astype(str) == "nebius_test"]
    out: set[str] = set()
    for iid, g in nt.groupby("instance_id"):
        n = len(g)
        c = int(g["target"].sum())
        if n >= 4 and 0 < c < n:
            out.add(str(iid))
    return out


def _row_disc_test_flags(row) -> tuple[bool, bool]:
    names = _as_list(getattr(row, "test_names", None))
    passed = _as_list(getattr(row, "test_passed", None))
    f2f = _as_list(getattr(row, "test_likely_f2f", None))
    disc = _as_list(getattr(row, "test_discriminative", None))
    has0 = False
    has1 = False
    for j in range(len(names)):
        if j < len(f2f) and bool(f2f[j]):
            continue
        if j < len(disc) and not bool(disc[j]):
            continue
        y = int(passed[j]) if j < len(passed) else 0
        if y == 0:
            has0 = True
        else:
            has1 = True
        if has0 and has1:
            break
    return has0, has1


def _pick_balanced_rows(pool: pd.DataFrame, n_total: int, t16_ids: set[str]) -> pd.DataFrame:
    if len(pool) == 0 or n_total <= 0:
        return pool.iloc[:0].copy()
    if len(pool) <= n_total:
        return pool.copy()
    in_t16 = pool[pool["attempt_id"].astype(str).isin(t16_ids)]
    not_t16 = pool[~pool["attempt_id"].astype(str).isin(t16_ids)]
    ordered_pool = pd.concat([in_t16, not_t16], axis=0)

    def _prioritize(df_cls: pd.DataFrame, want_y: int, limit: int) -> pd.DataFrame:
        if len(df_cls) <= limit:
            return df_cls
        scan = df_cls.head(min(len(df_cls), 300))
        pri_idx = []
        rest_idx = []
        for idx, row in zip(scan.index, scan.itertuples(index=False)):
            has0, has1 = _row_disc_test_flags(row)
            if (want_y == 1 and has1) or (want_y == 0 and has0):
                pri_idx.append(idx)
            else:
                rest_idx.append(idx)
        chosen = (pri_idx + rest_idx)[:limit]
        if len(chosen) < limit:
            tail_idx = list(df_cls.index[len(scan) : len(scan) + (limit - len(chosen))])
            chosen.extend(tail_idx)
        return df_cls.loc[chosen]

    n_pos = n_total // 2
    n_neg = n_total - n_pos
    pos_pool = ordered_pool[ordered_pool["target"].astype(int) == 1]
    neg_pool = ordered_pool[ordered_pool["target"].astype(int) == 0]
    p_sel = _prioritize(pos_pool, 1, n_pos)
    n_sel = _prioritize(neg_pool, 0, n_neg)
    out = pd.concat([p_sel, n_sel], axis=0)
    if len(out) < n_total:
        remain = ordered_pool.drop(index=out.index)
        out = pd.concat([out, remain.head(n_total - len(out))], axis=0)
    return out.head(n_total).copy()


def _pick_harbor_slice(patches: pd.DataFrame, split: str, t16_ids: set[str], n_inst: int) -> pd.DataFrame:
    sub = patches[patches["split"].astype(str) == split]
    if "reward_null" in sub.columns:
        sub = sub[~sub["reward_null"].astype(bool)]
    sub = sub[sub["attempt_id"].astype(str).isin(t16_ids)]
    parts = []
    chosen_inst = 0
    for iid in sorted(sub["instance_id"].astype(str).unique()):
        g = sub[sub["instance_id"].astype(str) == iid]
        pos = g[g["target"].astype(int) == 1]
        neg = g[g["target"].astype(int) == 0]
        if len(pos) < 3 or len(neg) < 3:
            continue
        if "n_discriminative_tests" in g.columns and int((g["n_discriminative_tests"] > 0).sum()) < 2:
            continue
        if "n_discriminative_tests" in g.columns:
            pos = pos.sort_values(by=["n_discriminative_tests", "attempt_id"], ascending=[False, True])
            neg = neg.sort_values(by=["n_discriminative_tests", "attempt_id"], ascending=[False, True])
        parts.append(pd.concat([pos.head(3), neg.head(3)], axis=0))
        chosen_inst += 1
        if chosen_inst >= n_inst:
            break
    if not parts:
        return _pick_balanced_rows(sub, n_inst * 6, t16_ids)
    return pd.concat(parts, axis=0)


def select_dry_run_slice(
    pack_dir: Path, patches: pd.DataFrame, traj: pd.DataFrame, max_rows: int = 192
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic dry-run slice covering all label-mask tiers, qualifying nebius_test, and t16 prefixes."""
    if len(patches) <= max_rows and len(traj) <= max_rows:
        return patches.copy(), traj.copy()
    t16_ids = set(
        pd.read_parquet(pack_dir / "data" / "trajectory_prefix_t16.parquet", columns=["attempt_id"])[
            "attempt_id"
        ].astype(str)
    )
    qual_ids = qualifying_nebius_test_ids(patches)

    nt = patches[patches["split"].astype(str) == "nebius_test"]
    q_cands: list[tuple[int, str, pd.DataFrame]] = []
    for iid in sorted(qual_ids):
        g = nt[nt["instance_id"].astype(str) == iid]
        g16 = g[g["attempt_id"].astype(str).isin(t16_ids)]
        if len(g16) >= 2 and g16["target"].nunique() == 2:
            if "n_discriminative_tests" not in g.columns or int((g["n_discriminative_tests"] > 0).sum()) >= 2:
                q_cands.append((len(g), iid, g))
    q_cands.sort(key=lambda x: (x[0], x[1]))
    nt_qual_parts = [g for _, _, g in q_cands[:3]]
    nt_qual = pd.concat(nt_qual_parts, axis=0) if nt_qual_parts else nt.iloc[:0].copy()

    n_nt_nonqual = max(4, min(12, max_rows // 15))
    nt_nonqual_pool = nt[~nt["instance_id"].astype(str).isin(qual_ids)]
    nt_nonqual = _pick_balanced_rows(nt_nonqual_pool, n_nt_nonqual, t16_ids)

    n_harbor_inst = 3 if max_rows >= 160 else 2
    h4 = _pick_harbor_slice(patches, "harbor_test_4b", t16_ids, n_harbor_inst)
    h9 = _pick_harbor_slice(patches, "harbor_test_9b", t16_ids, n_harbor_inst)

    n_val = max(12, min(20, max_rows // 10))
    va = _pick_balanced_rows(patches[patches["split"].astype(str) == "nebius_val"], n_val, t16_ids)

    subtotal = len(nt_qual) + len(nt_nonqual) + len(h4) + len(h9) + len(va)
    n_tr = max(36, max_rows - subtotal)
    n1 = max(12, n_tr // 4)
    n2 = max(12, n_tr // 4)
    n3 = max(12, n_tr - n1 - n2)
    tr_all = patches[patches["split"].astype(str) == "nebius_train"]
    m10 = tr_all["label_mask_10pct"].astype(bool)
    m25 = tr_all["label_mask_25pct"].astype(bool)
    tr1 = _pick_balanced_rows(tr_all[m10], n1, t16_ids)
    tr2 = _pick_balanced_rows(tr_all[m25 & (~m10)], n2, t16_ids)
    tr3 = _pick_balanced_rows(tr_all[~m25], n3, t16_ids)

    p_out = pd.concat([tr1, tr2, tr3, va, nt_qual, nt_nonqual, h4, h9], axis=0)
    p_out = p_out[~p_out["attempt_id"].astype(str).duplicated(keep="first")].reset_index(drop=True)
    keep_ids = list(p_out["attempt_id"].astype(str))
    keep_set = set(keep_ids)
    t_sub = traj[traj["attempt_id"].astype(str).isin(keep_set)].copy()
    t_sub = t_sub[~t_sub["attempt_id"].astype(str).duplicated(keep="first")].copy()
    order_map = {aid: i for i, aid in enumerate(keep_ids)}
    t_sub["_ord"] = t_sub["attempt_id"].astype(str).map(order_map)
    t_out = t_sub.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    return p_out, t_out


def load_pack_tables(pack_dir: Path, max_rows: int | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = pack_dir / "data"
    patches = pd.read_parquet(data / "patch_test_outcomes.parquet")
    traj = pd.read_parquet(data / "trajectory_prefixes.parquet")
    if max_rows is not None:
        patches, traj = select_dry_run_slice(pack_dir, patches, traj, max_rows=max_rows)
    return patches, traj


def estimate_full_cache_footprint(pack_dir: Path, dim: int = REAL_DIM_FALLBACK) -> dict:
    """Compute exact full-pack float16 cache sizes and projected Colab L4 disk/RAM/VRAM footprint."""
    data = pack_dir / "data"
    patches = pd.read_parquet(
        data / "patch_test_outcomes.parquet",
        columns=["instance_id", "test_names", "test_discriminative", "test_likely_f2f"],
    )
    traj = pd.read_parquet(
        data / "trajectory_prefixes.parquet",
        columns=["instance_id", "n_stored_steps"],
    )
    n_patches = int(len(patches))
    n_traj = int(len(traj))
    uniq_issues = set(patches["instance_id"].astype(str)) | set(traj["instance_id"].astype(str))
    n_unique_issues = int(len(uniq_issues))
    test_names = collect_unique_tests(patches)
    n_unique_disc_tests = int(len(test_names))
    n_active_steps = int(np.minimum(traj["n_stored_steps"].to_numpy(dtype=np.int64), MAX_STEPS).sum())
    n_total_slots = int(n_traj * MAX_STEPS)
    active_step_frac = float(n_active_steps / max(n_total_slots, 1))

    bytes_per_vec = int(dim * 2)  # float16
    raw_patch_bytes = int(n_patches * bytes_per_vec)
    raw_issue_bytes = int(n_unique_issues * bytes_per_vec)
    raw_test_bytes = int(n_unique_disc_tests * bytes_per_vec)
    raw_step_bytes = int(n_total_slots * bytes_per_vec)
    raw_mask_bytes = int(n_total_slots)
    raw_total_bytes = raw_patch_bytes + raw_issue_bytes + raw_test_bytes + raw_step_bytes + raw_mask_bytes

    active_bytes = (n_patches + n_unique_issues + n_unique_disc_tests + n_active_steps) * bytes_per_vec + raw_mask_bytes
    zero_pad_bytes = (n_total_slots - n_active_steps) * bytes_per_vec
    metadata_overhead_bytes = 15 * 1024**2
    projected_disk_bytes_min = int(0.85 * active_bytes + 0.01 * zero_pad_bytes + metadata_overhead_bytes)
    projected_disk_bytes_max = int(0.95 * active_bytes + 0.02 * zero_pad_bytes + metadata_overhead_bytes)

    gib = float(1024**3)
    gb_dec = float(1000**3)
    projected_extract_vram_gb = 7.6
    projected_extract_ram_gib = round(
        (raw_step_bytes + raw_patch_bytes + raw_issue_bytes + raw_test_bytes) / gib + 1.2, 3
    )
    projected_train_ram_gib = round(raw_total_bytes / gib + 0.8, 3)
    projected_train_vram_gb = 1.2

    return {
        "model_id": MODEL_ID,
        "dtype": "float16",
        "dim": int(dim),
        "max_steps": MAX_STEPS,
        "n_patches": n_patches,
        "n_traj": n_traj,
        "n_unique_issues": n_unique_issues,
        "n_unique_disc_tests": n_unique_disc_tests,
        "n_active_steps": n_active_steps,
        "n_total_step_slots": n_total_slots,
        "active_step_frac": round(active_step_frac, 4),
        "raw_float16_gib": {
            "task_a_patch_emb": round(raw_patch_bytes / gib, 4),
            "task_a_issue_emb": round(raw_issue_bytes / gib, 4),
            "task_a_test_emb": round(raw_test_bytes / gib, 4),
            "task_b_step_emb": round(raw_step_bytes / gib, 4),
            "task_b_step_mask": round(raw_mask_bytes / gib, 4),
            "total": round(raw_total_bytes / gib, 4),
        },
        "raw_float16_gb": round(raw_total_bytes / gb_dec, 4),
        "projected_disk_gib_min": round(projected_disk_bytes_min / gib, 4),
        "projected_disk_gib_max": round(projected_disk_bytes_max / gib, 4),
        "projected_disk_gb_min": round(projected_disk_bytes_min / gb_dec, 4),
        "projected_disk_gb_max": round(projected_disk_bytes_max / gb_dec, 4),
        "projected_extract_ram_gib": projected_extract_ram_gib,
        "projected_extract_vram_gb": projected_extract_vram_gb,
        "projected_train_ram_gib": projected_train_ram_gib,
        "projected_train_vram_gb": projected_train_vram_gb,
        "fits_6gb_cache_budget": bool((projected_disk_bytes_max / gib) <= 6.0),
        "fits_colab_l4_vram_24gb": bool(projected_extract_vram_gb <= 24.0),
        "fits_standard_drive_disk": bool((projected_disk_bytes_max / gib) <= 10.0),
    }


def collect_unique_tests(patches: pd.DataFrame) -> list[str]:
    names: list[str] = []
    seen = set()
    for lst, disc, f2f in zip(patches["test_names"], patches["test_discriminative"], patches["test_likely_f2f"]):
        names_i = _as_list(lst)
        disc_i = _as_list(disc)
        f2f_i = _as_list(f2f)
        for i, name in enumerate(names_i):
            if i < len(f2f_i) and bool(f2f_i[i]):
                continue
            if i < len(disc_i) and not bool(disc_i[i]):
                continue
            key = str(name)
            if key not in seen:
                seen.add(key)
                names.append(key)
    return names


def encode_texts(
    encoder: FrozenQwenEncoder | None,
    texts: list[str],
    max_tokens: int,
    synthetic: bool,
    dim: int,
    desc: str = "encode",
    shard_dir: Path | None = None,
    resume: bool = False,
) -> np.ndarray:
    if synthetic:
        return synthetic_embed(texts, dim=dim)
    assert encoder is not None
    return encoder.encode(texts, max_tokens=max_tokens, desc=desc, shard_dir=shard_dir, resume=resume)


def _ensure_encoder(
    encoder: FrozenQwenEncoder | None,
    synthetic: bool,
    device_arg: str | None,
    batch_size: int,
    max_batch_tokens: int,
) -> tuple[FrozenQwenEncoder | None, int]:
    if synthetic:
        return None, SYNTHETIC_DIM
    if encoder is not None:
        return encoder, encoder.hidden_size
    import torch

    device = device_arg or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        print("WARNING: real LLM extraction on CPU is not the intended path", flush=True)
    enc = FrozenQwenEncoder(device=device, batch_size=batch_size, max_batch_tokens=max_batch_tokens)
    return enc, enc.hidden_size


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack-dir", type=Path, default=Path("data/exp15_step2_pack"))
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--max-batch-tokens", type=int, default=DEFAULT_MAX_BATCH_TOKENS)
    parser.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
    parser.add_argument("--synthetic", action="store_true", help="CPU dry-run: random frozen embeddings, no LLM download")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", action="store_true", help="Reuse valid completed arrays/shards in cache-dir")
    parser.add_argument("--estimate-footprint", action="store_true", help="Print projected full-pack Colab cache/RAM/VRAM footprint and exit")
    args = parser.parse_args()

    pack_dir = args.pack_dir
    if args.estimate_footprint:
        print(json.dumps(estimate_full_cache_footprint(pack_dir), indent=2), flush=True)
        return
    cache_dir = args.cache_dir or (pack_dir / "step2b" / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    patches, traj = load_pack_tables(pack_dir, args.max_rows)
    if "total_steps" not in patches.columns or "total_steps" not in traj.columns:
        raise RuntimeError("frozen pack is missing total_steps audit column")

    synthetic = bool(args.synthetic)
    model_id_tag = "" if synthetic else MODEL_ID
    expected_dim = SYNTHETIC_DIM if synthetic else REAL_DIM_FALLBACK
    encoder: FrozenQwenEncoder | None = None
    dim = expected_dim

    # Prepare metadata text lists up front (pure CPU, fast).
    issue_map: dict[str, str] = {}
    for iid, prompt in zip(patches["instance_id"], patches["issue_prompt"]):
        issue_map.setdefault(str(iid), str(prompt or "")[:4000])
    a_issue = dict(zip(patches["instance_id"].astype(str), patches["issue_prompt"].fillna("").astype(str)))
    for iid in traj["instance_id"].astype(str):
        if iid not in issue_map or not issue_map[iid]:
            issue_map[iid] = a_issue.get(iid, "")[:4000]
    issue_ids = sorted(issue_map)
    issue_texts = [issue_map[i][:4000] for i in issue_ids]
    test_names = collect_unique_tests(patches)

    # 1. task_a_issue_emb.npz (compressed)
    issue_path = cache_dir / "task_a_issue_emb.npz"
    if args.resume and _valid_cached_array(issue_path, (len(issue_ids), expected_dim), synthetic, model_id_tag):
        print(f"[skip] reusing valid {issue_path.name}", flush=True)
    else:
        encoder, dim = _ensure_encoder(encoder, synthetic, args.device, args.batch_size, args.max_batch_tokens)
        print(f"Encoding Task A issues n={len(issue_ids)}", flush=True)
        issue_emb = encode_texts(encoder, issue_texts, ISSUE_MAX_TOKENS, synthetic, dim, desc="task_a_issue", resume=args.resume)
        _save_npz_atomic(
            issue_path,
            compressed=True,
            emb=issue_emb,
            instance_id=np.asarray(issue_ids),
            meta_synthetic=np.asarray(synthetic),
            meta_model_id=np.asarray(model_id_tag),
        )
        del issue_emb

    # 2. task_a_test_emb.npz (compressed)
    test_path = cache_dir / "task_a_test_emb.npz"
    if args.resume and _valid_cached_array(test_path, (len(test_names), expected_dim), synthetic, model_id_tag):
        print(f"[skip] reusing valid {test_path.name}", flush=True)
    else:
        encoder, dim = _ensure_encoder(encoder, synthetic, args.device, args.batch_size, args.max_batch_tokens)
        print(f"Encoding Task A tests n={len(test_names)}", flush=True)
        test_emb = encode_texts(encoder, test_names, TEST_MAX_TOKENS, synthetic, dim, desc="task_a_test", resume=args.resume)
        _save_npz_atomic(
            test_path,
            compressed=True,
            emb=test_emb,
            test_name=np.asarray(test_names),
            meta_synthetic=np.asarray(synthetic),
            meta_model_id=np.asarray(model_id_tag),
        )
        del test_emb

    # 3. task_a_patch_emb.npz (compressed)
    patch_path = cache_dir / "task_a_patch_emb.npz"
    if args.resume and _valid_cached_array(patch_path, (len(patches), expected_dim), synthetic, model_id_tag):
        print(f"[skip] reusing valid {patch_path.name}", flush=True)
    else:
        patch_texts = [str(x or "")[:8000] for x in patches["patch_text"].tolist()]
        for i, txt in enumerate(patch_texts):
            assert_no_leak_text(txt, f"patch_text row {i}")
        encoder, dim = _ensure_encoder(encoder, synthetic, args.device, args.batch_size, args.max_batch_tokens)
        print(f"Encoding Task A patches n={len(patch_texts)}", flush=True)
        patch_emb = encode_texts(encoder, patch_texts, PATCH_MAX_TOKENS, synthetic, dim, desc="task_a_patch", resume=args.resume)
        _save_npz_atomic(
            patch_path,
            compressed=True,
            emb=patch_emb,
            attempt_id=patches["attempt_id"].astype(str).to_numpy(),
            instance_id=patches["instance_id"].astype(str).to_numpy(),
            split=patches["split"].astype(str).to_numpy(),
            meta_synthetic=np.asarray(synthetic),
            meta_model_id=np.asarray(model_id_tag),
        )
        del patch_emb

    # 4 & 5. task_b_step_mask.npz (compressed) & task_b_step_emb.npz (uncompressed for fast save)
    mask_path = cache_dir / "task_b_step_mask.npz"
    step_path = cache_dir / "task_b_step_emb.npz"
    need_mask = not (args.resume and _valid_cached_array(mask_path, (len(traj), MAX_STEPS), synthetic, model_id_tag, array_key="mask"))
    need_step = not (
        args.resume
        and _valid_cached_array(
            step_path,
            (len(traj), MAX_STEPS, expected_dim),
            synthetic,
            model_id_tag,
            array_key="emb",
            extra_shapes={"mask": (len(traj), MAX_STEPS)},
        )
    )
    if not need_mask and not need_step:
        print(f"[skip] reusing valid {mask_path.name} and {step_path.name}", flush=True)
    else:
        step_mask = np.zeros((len(traj), MAX_STEPS), dtype=np.uint8)
        flat_texts: list[str] = []
        flat_r: list[int] = []
        flat_t: list[int] = []
        for r_i, row in enumerate(traj.itertuples(index=False)):
            summaries = trajectory_step_summaries(row, max_steps=MAX_STEPS)
            for t, summary in enumerate(summaries[:MAX_STEPS]):
                flat_texts.append(summary)
                flat_r.append(r_i)
                flat_t.append(t)
                step_mask[r_i, t] = 1
        attempt_arr = traj["attempt_id"].astype(str).to_numpy()
        instance_arr = traj["instance_id"].astype(str).to_numpy()
        split_arr = traj["split"].astype(str).to_numpy()

        if need_mask:
            _save_npz_atomic(
                mask_path,
                compressed=True,
                mask=step_mask,
                attempt_id=attempt_arr,
                instance_id=instance_arr,
                split=split_arr,
                meta_synthetic=np.asarray(synthetic),
                meta_model_id=np.asarray(model_id_tag),
            )
            print(f"Saved {mask_path.name} active_steps={len(flat_texts)} trajectories={len(traj)}", flush=True)

        if need_step:
            encoder, dim = _ensure_encoder(encoder, synthetic, args.device, args.batch_size, args.max_batch_tokens)
            flat_r_arr = np.asarray(flat_r, dtype=np.int32)
            flat_t_arr = np.asarray(flat_t, dtype=np.uint8)
            uniq_texts, inv_idx = dedup_texts(flat_texts)
            saved = len(flat_texts) - len(uniq_texts)
            print(
                f"[task_b_step] total={len(flat_texts)} unique={len(uniq_texts)} dedup_saved={saved} "
                f"({100.0 * saved / max(len(flat_texts), 1):.2f}%) max_tokens={STEP_MAX_TOKENS} trajectories={len(traj)}",
                flush=True,
            )
            step_emb = np.zeros((len(traj), MAX_STEPS, dim), dtype=np.float16)
            if synthetic:
                uniq_emb = synthetic_embed(uniq_texts, dim=dim)
                step_emb[flat_r_arr, flat_t_arr] = uniq_emb[inv_idx]
            else:
                # Build inverse mapping from unique id -> flat slots for zero-copy shard scatter.
                u_order = np.argsort(inv_idx, kind="mergesort")
                u_sorted = inv_idx[u_order]
                u_starts = np.searchsorted(u_sorted, np.arange(len(uniq_texts)), side="left")
                u_ends = np.searchsorted(u_sorted, np.arange(len(uniq_texts)), side="right")

                def _scatter_shard(shard_ids: np.ndarray, shard_arr: np.ndarray) -> None:
                    for local_i, u_id in enumerate(shard_ids):
                        lo = int(u_starts[int(u_id)])
                        hi = int(u_ends[int(u_id)])
                        if lo < hi:
                            slots = u_order[lo:hi]
                            step_emb[flat_r_arr[slots], flat_t_arr[slots]] = shard_arr[local_i]

                shard_dir = cache_dir / "_step_shards"
                assert encoder is not None
                encoder.encode_unique_sharded(
                    uniq_texts,
                    max_tokens=STEP_MAX_TOKENS,
                    desc="task_b_step",
                    shard_dir=shard_dir,
                    shard_size=args.shard_size,
                    resume=args.resume,
                    on_shard=_scatter_shard,
                )
            if not np.isfinite(step_emb).all():
                raise RuntimeError("[task_b_step] non-finite values in step_emb")
            t_save = time.time()
            _save_npz_atomic(
                step_path,
                compressed=False,
                emb=step_emb,
                mask=step_mask,
                attempt_id=attempt_arr,
                instance_id=instance_arr,
                split=split_arr,
                meta_synthetic=np.asarray(synthetic),
                meta_model_id=np.asarray(model_id_tag),
            )
            print(f"Saved {step_path.name} (uncompressed) in {time.time() - t_save:.1f}s", flush=True)
            shard_dir = cache_dir / "_step_shards"
            if shard_dir.exists():
                shutil.rmtree(shard_dir, ignore_errors=True)
            del step_emb

    feature_columns_task_a = [
        "patch_emb",
        "issue_emb",
        "edited_lines",
        "files_touched",
        "plus_lines",
        "minus_lines",
        "patch_chars",
        "ast_cfg_13d",
    ]
    if "total_steps" in feature_columns_task_a:
        raise AssertionError("total_steps entered Task A feature matrix")

    meta = {
        "model_id": None if synthetic else MODEL_ID,
        "synthetic": synthetic,
        "dtype": "float16",
        "dim": int(dim),
        "max_steps": MAX_STEPS,
        "patch_max_tokens": PATCH_MAX_TOKENS,
        "issue_max_tokens": ISSUE_MAX_TOKENS,
        "step_max_tokens": STEP_MAX_TOKENS,
        "test_max_tokens": TEST_MAX_TOKENS,
        "n_task_a_rows": int(len(patches)),
        "n_task_b_rows": int(len(traj)),
        "n_unique_issues": int(len(issue_ids)),
        "n_unique_discriminative_tests": int(len(test_names)),
        "task_a_feature_columns": feature_columns_task_a,
        "total_steps_in_task_a_features": False,
        "total_steps_in_task_b_features": False,
        "causal_truncation": True,
        "penultimate_mean_pool": True,
        "elapsed_sec": round(time.time() - t0, 2),
        "pack_dir": str(pack_dir),
        "files": {},
    }
    nbytes = cache_nbytes(cache_dir)
    meta["cache_bytes"] = int(nbytes)
    meta["cache_gb"] = round(nbytes / 1024**3, 4)
    if nbytes > CACHE_BUDGET_BYTES:
        raise RuntimeError(f"cache {nbytes} bytes exceeds 6 GB Colab budget")
    for name in (
        "task_a_patch_emb.npz",
        "task_a_issue_emb.npz",
        "task_a_test_emb.npz",
        "task_b_step_mask.npz",
        "task_b_step_emb.npz",
    ):
        meta["files"][name] = sha256_file(cache_dir / name)
    meta_tmp = cache_dir / "feature_cache_meta.tmp.json"
    meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(meta_tmp, cache_dir / "feature_cache_meta.json")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    main()
