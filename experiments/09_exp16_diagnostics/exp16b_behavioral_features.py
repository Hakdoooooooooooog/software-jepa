#!/usr/bin/env python3
"""Exp16 Experiment B: CPU-Only Prefix Behavioral Features Control & Cross-Agent Transfer Audit.

Runs an exp14-style non-neural falsification test on the exact same trajectories
and frozen v3.0.0 predictions audited in Exp16A:
  1. Can simple, agent-independent prefix behavioral features (steps 1..t) beat
     v3.0.0 Raw Qwen and Hybrid JEPA on within-task AUROC, especially on unseen
     Harbor 4B/9B agents?
  2. Does training on within-task difference pairs (Pairwise Rank-LR) break the
     between-task difficulty-prior trap identified in Exp16A?
  3. Is v3.0.0 Hybrid JEPA's +0.0102 lift at nebius_test t=16 rediscovering
     basic behavioral counters, or do behavioral features complement frozen
     embeddings?

Design constraints:
  - Pure Python stdlib + NumPy + exp16a_within_task_audit at module top level;
    pandas and scikit-learn are lazy-imported only inside data-loading and
    model-fitting functions so repo .venv pytest runs cleanly without them.
  - CPU-only, zero GPU training, zero LLM embedding extraction.
  - Strictly read-only on frozen v3.0.0 artifacts, Exp16A files, and
    external exp15_step2_pack.
  - Strict prefix causality: features read steps 1..t only; total_steps is used
    strictly post-hoc for remaining-step accounting max(0, total_steps - t).
  - Zero test-set leakage: scalers, imputers, hyperparameters, and global
    early-abort thresholds are fit strictly on nebius_train / nebius_val.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import exp16a_within_task_audit as exp16a

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SEEDS = [42, 123, 2026]
PREFIX_TS = (8, 12, 16)
BUDGETS = ("100pct", "25pct", "10pct")
EVAL_SPLITS = ("nebius_test", "harbor_test_4b", "harbor_test_9b")
ALL_SPLITS = ("nebius_train", "nebius_val", "nebius_test", "harbor_test_4b", "harbor_test_9b")
ABORT_QUANTILES = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70)
RECALL_TARGETS = exp16a.RECALL_TARGETS
PARITY_TOL = exp16a.PARITY_TOL
BOOT_DRAWS = exp16a.BOOT_DRAWS
BOOT_SEED = exp16a.BOOT_SEED
EXPECTED_EXP15C_FULL_SHA256 = exp16a.EXPECTED_EXP15C_FULL_SHA256

LR_CS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0)
GBDT_GRID = tuple(
    (d, msl, l2)
    for d in (2, 3, 5)
    for msl in (20, 80)
    for l2 in (1.0, 10.0)
)

PURE_ARMS = ("behav_lr_pooled", "behav_lr_pairwise", "behav_gbdt_pooled")
FUSION_ARMS = (
    "rank_fusion_qwen_plus_behav_pairwise",
    "rank_fusion_qwen_plus_behav_gbdt",
    "rank_fusion_hybrid_plus_behav_pairwise",
    "rank_fusion_hybrid_plus_behav_gbdt",
)
ALL_EVAL_ARMS = PURE_ARMS + FUSION_ARMS

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PACK_DIR = exp16a.DEFAULT_PACK_DIR
DEFAULT_PAIRED_DIR = exp16a.DEFAULT_PAIRED_DIR
DEFAULT_EXP15C_FULL_JSON = exp16a.DEFAULT_EXP15C_FULL_JSON
DEFAULT_OUT_JSON = REPO_ROOT / "results" / "exp16" / "exp16b_behavioral_features_results.json"

FEATURE_NAMES: tuple[str, ...] = (
    # Family 1: Action repetition & loopiness (5)
    "repeated_action_sig_rate",
    "max_consec_action_streak",
    "bigram_repeat_rate",
    "unique_action_ratio",
    "action_type_entropy",
    # Family 2: Error recurrence & recovery trajectory (5)
    "error_step_rate",
    "repeated_identical_error_count",
    "max_consec_error_streak",
    "late_minus_early_error_rate",
    "error_recovery_transitions",
    # Family 3: Test execution & feedback transitions (7)
    "test_run_count",
    "test_run_frac",
    "norm_time_to_first_test",
    "test_pass_count",
    "test_pass_rate",
    "fail_to_pass_flip",
    "last_test_passed",
    # Family 4: File focus & edit churn dynamics (7)
    "unique_files_count",
    "file_revisit_ratio",
    "edit_step_frac",
    "norm_time_to_first_edit",
    "log1p_cum_diff_churn",
    "late_minus_early_churn_delta",
    "edit_oscillation_proxy",
    # Family 5: Workflow phase progression (6)
    "read_search_step_frac",
    "trans_read_to_edit_rate",
    "trans_edit_to_test_rate",
    "trans_test_to_edit_rate",
    "norm_steps_since_last_edit",
    "norm_steps_since_last_test",
)
FEATURE_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}
N_FEATURES = len(FEATURE_NAMES)
assert N_FEATURES == 30

# ---------------------------------------------------------------------------
# Step 1.1 — Canonical Scaffold-Normalized Step Parser
# ---------------------------------------------------------------------------

RE_SED_EDIT = re.compile(r"\bsed\s+-[a-zA-Z]*i\b")
RE_CAT_WRITE = re.compile(r"\bcat\b[^\n]*(?:<<|>>?\s*(?!/dev/null)[^\s&|])")
RE_PATCH_EDIT = re.compile(
    r"\b(?:apply_patch|git\s+apply|patch\s+-|tee\s+(?:-a\s+)?(?!/dev/null)\S+)"
)
RE_REDIRECT_WRITE = re.compile(
    r"(?:^|[;&|]\s*)(?:echo|printf|python3?)\b[^\n]*(?:>>?)\s*(?!/dev/null)[^\s&|]"
)
RE_PY_FILE_WRITE = re.compile(r"open\([^)]*[\"'][wa]|write_text\(")
RE_TEST_ACT = re.compile(
    r"\b(?:pytest|unittest|nosetests|nose2|tox|runtests\.py|manage\.py\s+test|"
    r"django\s+test|python3?\s+-m\s+(?:pytest|unittest))\b",
    re.I,
)
RE_PY_EXEC = re.compile(r"(?:^|&&|;|\n)\s*python3?\b")
RE_GIT_READ = re.compile(r"\bgit\s+(?:show|log|diff|status|grep|branch|blame|rev-parse)\b")
RE_TEST_OBS_PASS = re.compile(
    r"(?:\b\d+\s+passed\b(?!.*\b\d+\s+failed\b)|^OK(?:\s+\([^)]*\))?\s*$)",
    re.I | re.M,
)
RE_TEST_OBS_FAIL = re.compile(r"(?:\b\d+\s+failed\b|\bFAILED\s*\(|\bAssertionError\b)", re.I)
RE_PY_EXC = re.compile(r"\b([A-Z][A-Za-z0-9]*(?:Error|Exception))\b")

EDIT_CMDS = frozenset(
    {"edit", "create", "apply_patch", "patch", "tee", "str_replace_editor", "edit_file", "write_file"}
)
TEST_CMDS = frozenset({"pytest", "test_run", "unittest", "nosetests", "nose2", "tox"})
READ_CMDS = frozenset(
    {
        "open",
        "goto",
        "scroll_up",
        "scroll_down",
        "find_file",
        "search_file",
        "search_dir",
        "ls",
        "grep",
        "rg",
        "ag",
        "find",
        "find.",
        "cat",
        "head",
        "tail",
        "sed",
        "nl",
        "wc",
        "less",
        "more",
        "tree",
        "pwd",
        "stat",
        "file",
    }
)
SEARCH_CMDS = frozenset({"search_dir", "search_file", "find_file", "find", "find.", "grep", "rg", "ag"})
LIST_DIR_CMDS = frozenset({"ls", "tree", "pwd"})
SUBMIT_CMDS = frozenset({"submit", "mark_task_complete"})
SYSTEM_PREFIXES = ("/opt/", "/usr/", "/lib/", "/root/", "/proc/", "/dev/")
STRIP_PREFIXES = ("/testbed/", "./", "a/", "b/", "/")
TOOL_CLASSES = ("read_search", "edit", "test_verify", "shell_other")


def normalize_file_paths(raw_touched: str | list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    """Normalize touched file tokens across Nebius and Harbor scaffolds."""
    if raw_touched is None:
        return ()
    tokens: list[str] = []
    if isinstance(raw_touched, str):
        tokens = raw_touched.split(",")
    else:
        for item in raw_touched:
            if item is None:
                continue
            s = str(item)
            if "," in s:
                tokens.extend(s.split(","))
            else:
                tokens.append(s)

    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in tokens:
        p = raw.strip().replace("\\", "/")
        if not p or "://" in p:
            continue
        while "//" in p:
            p = p.replace("//", "/")
        if p.startswith(SYSTEM_PREFIXES):
            continue
        if "." not in p:
            continue
        changed = True
        while changed and p:
            changed = False
            for pref in STRIP_PREFIXES:
                if p.startswith(pref):
                    p = p[len(pref):]
                    changed = True
                    break
        while "//" in p:
            p = p.replace("//", "/")
        if not p or "." not in p:
            continue
        if p not in seen:
            seen.add(p)
            cleaned.append(p)
    cleaned.sort()
    return tuple(cleaned)


def _normalize_error_sig(error_sig: str, obs: str) -> tuple[bool, str]:
    es = error_sig.strip()
    if not es:
        return False, ""
    m = RE_PY_EXC.search(obs)
    if m is not None:
        return True, m.group(1).lower()
    norm = es.lower().rstrip(":")
    if norm == "traceback (most recent call last)":
        norm = "traceback"
    return True, norm


def _parse_canonical_fields(
    tool_or_cmd_type: str,
    touched_files: str | list[str] | tuple[str, ...] | None,
    error_sig: str,
    test_run_signal: str,
    diff_churn_so_far: int,
    obs_snippet: str,
    action_snippet: str,
    prev_raw_churn: int,
) -> dict[str, Any]:
    tc_l = tool_or_cmd_type.strip().lower()
    if tc_l.startswith("bash_command:"):
        base_cmd = tc_l[len("bash_command:"):].strip()
    elif tc_l.startswith("mark_task_complete"):
        base_cmd = "mark_task_complete"
    else:
        base_cmd = tc_l

    act = action_snippet
    obs = obs_snippet
    ts_l = test_run_signal.strip().lower()

    is_edit = (
        (base_cmd in EDIT_CMDS)
        or bool(RE_SED_EDIT.search(act))
        or bool(RE_CAT_WRITE.search(act))
        or bool(RE_PATCH_EDIT.search(act))
        or bool(RE_REDIRECT_WRITE.search(act))
        or bool(RE_PY_FILE_WRITE.search(act))
    )
    is_explicit_test = (base_cmd in TEST_CMDS) or bool(RE_TEST_ACT.search(act))
    is_python_exec = (base_cmd in {"python", "python3"}) or bool(RE_PY_EXEC.search(act))
    is_pure_read = (
        ((base_cmd in READ_CMDS) and not is_edit and not is_explicit_test)
        or (base_cmd == "git" and bool(RE_GIT_READ.search(act)) and not is_edit)
    )

    if is_edit:
        tool_class = "edit"
    elif is_explicit_test or (is_python_exec and not is_pure_read) or (not is_pure_read and ts_l in {"passed", "failed"}):
        tool_class = "test_verify"
    elif is_pure_read:
        tool_class = "read_search"
    else:
        tool_class = "shell_other"

    if tool_class == "edit":
        sub_op = "create" if (base_cmd == "create" or bool(RE_CAT_WRITE.search(act))) else "edit"
    elif tool_class == "test_verify":
        sub_op = "explicit_test" if is_explicit_test else "py_exec"
    elif tool_class == "read_search":
        if base_cmd in SEARCH_CMDS:
            sub_op = "search"
        elif base_cmd in LIST_DIR_CMDS:
            sub_op = "list_dir"
        else:
            sub_op = "read_file"
    else:
        if base_cmd in SUBMIT_CMDS:
            sub_op = "submit"
        elif base_cmd == "git":
            sub_op = "git"
        else:
            sub_op = "shell"

    norm_files = normalize_file_paths(touched_files)
    primary_file = norm_files[0].rsplit("/", 1)[-1] if norm_files else ""
    has_error, norm_error_sig = _normalize_error_sig(error_sig, obs)

    is_test_run = (tool_class == "test_verify") or (not is_pure_read and ts_l in {"passed", "failed"})
    if is_test_run:
        is_test_fail = (ts_l == "failed") or bool(RE_TEST_OBS_FAIL.search(obs)) or has_error
        is_test_pass = not is_test_fail
    else:
        is_test_fail = False
        is_test_pass = False

    raw_delta = max(0, int(diff_churn_so_far) - int(prev_raw_churn))
    step_churn = float(max(1, raw_delta)) if is_edit else 0.0
    action_sig = f"{tool_class}|{sub_op}|{primary_file}"

    return {
        "base_cmd": base_cmd,
        "tool_class": tool_class,
        "sub_op": sub_op,
        "is_edit": is_edit,
        "is_explicit_test": is_explicit_test,
        "is_pure_read": is_pure_read,
        "is_test_run": is_test_run,
        "is_test_pass": is_test_pass,
        "is_test_fail": is_test_fail,
        "has_error": has_error,
        "norm_error_sig": norm_error_sig,
        "norm_files": norm_files,
        "primary_file": primary_file,
        "raw_churn_delta": raw_delta,
        "step_churn": step_churn,
        "action_sig": action_sig,
    }


def parse_canonical_step(step: dict[str, Any], prev_raw_churn: int = 0) -> dict[str, Any]:
    """Parse one Nebius or Harbor step dict into scaffold-normalized primitives."""
    raw_churn = int(step.get("diff_churn_so_far") or 0)
    return _parse_canonical_fields(
        tool_or_cmd_type=str(step.get("tool_or_cmd_type") or ""),
        touched_files=step.get("touched_files"),
        error_sig=str(step.get("error_sig") or ""),
        test_run_signal=str(step.get("test_run_signal") or ""),
        diff_churn_so_far=raw_churn,
        obs_snippet=str(step.get("obs_snippet_512c") or ""),
        action_snippet=str(step.get("action_snippet_256c") or ""),
        prev_raw_churn=int(prev_raw_churn),
    )


# ---------------------------------------------------------------------------
# Step 1.2 — Strictly Causal Prefix Behavioral Feature Extractor (30D)
# ---------------------------------------------------------------------------

def _extract_features_from_parsed(parsed: list[dict[str, Any]], t: int) -> dict[str, float]:
    """Compute 30 behavioral features from exactly t canonical parsed steps."""
    if len(parsed) != t:
        raise ValueError(f"Expected exactly {t} parsed steps, got {len(parsed)}")
    if t <= 0:
        raise ValueError(f"Horizon t must be positive, got {t}")

    half = t // 2
    denom_trans = float(max(t - 1, 1))

    sigs = [p["action_sig"] for p in parsed]
    sig_counts = Counter(sigs)
    repeated_action_sig_rate = sum(1 for s in sigs if sig_counts[s] > 1) / float(t)

    max_consec_action_streak = 1
    cur_streak = 1
    for i in range(1, t):
        if sigs[i] == sigs[i - 1]:
            cur_streak += 1
            if cur_streak > max_consec_action_streak:
                max_consec_action_streak = cur_streak
        else:
            cur_streak = 1

    if t >= 2:
        bigrams = [(sigs[i], sigs[i + 1]) for i in range(t - 1)]
        bigram_repeat_rate = ((t - 1) - len(set(bigrams))) / denom_trans
    else:
        bigram_repeat_rate = 0.0

    unique_action_ratio = len(sig_counts) / float(t)

    tc_counts = Counter(p["tool_class"] for p in parsed)
    action_type_entropy = 0.0
    for c in tc_counts.values():
        if c > 0:
            prob = c / float(t)
            action_type_entropy -= prob * math.log2(prob)

    # Family 2: Error recurrence & recovery trajectory
    has_err = [bool(p["has_error"]) for p in parsed]
    error_step_rate = sum(has_err) / float(t)
    err_sig_counts = Counter(p["norm_error_sig"] for p in parsed if p["norm_error_sig"])
    repeated_identical_error_count = float(sum(max(0, c - 1) for c in err_sig_counts.values()))

    max_consec_error_streak = 0
    cur_err = 0
    for flag in has_err:
        if flag:
            cur_err += 1
            if cur_err > max_consec_error_streak:
                max_consec_error_streak = cur_err
        else:
            cur_err = 0

    early_err = (sum(has_err[:half]) / float(half)) if half > 0 else 0.0
    late_len = t - half
    late_err = (sum(has_err[half:]) / float(late_len)) if late_len > 0 else 0.0
    late_minus_early_error_rate = late_err - early_err
    error_recovery_transitions = float(
        sum(1 for i in range(t - 1) if has_err[i] and not has_err[i + 1])
    )

    # Family 3: Test execution & feedback transitions
    is_tr = [bool(p["is_test_run"]) for p in parsed]
    is_tp = [bool(p["is_test_pass"]) for p in parsed]
    is_tf = [bool(p["is_test_fail"]) for p in parsed]

    test_run_count = sum(is_tr)
    test_run_frac = test_run_count / float(t)
    first_test_idx = next((i for i, f in enumerate(is_tr) if f), None)
    norm_time_to_first_test = (first_test_idx / float(t)) if first_test_idx is not None else 1.0
    test_pass_count = sum(is_tp)
    test_pass_rate = (test_pass_count / float(test_run_count)) if test_run_count > 0 else 0.0

    saw_fail = False
    fail_to_pass_flip = 0.0
    last_test_idx: int | None = None
    for i in range(t):
        if is_tr[i]:
            last_test_idx = i
        if is_tf[i]:
            saw_fail = True
        elif saw_fail and is_tp[i]:
            fail_to_pass_flip = 1.0

    last_test_passed = 1.0 if (last_test_idx is not None and is_tp[last_test_idx]) else 0.0

    # Family 4: File focus & edit churn dynamics
    unique_files: set[str] = set()
    total_file_mentions = 0
    step_churns = [float(p["step_churn"]) for p in parsed]
    is_ed = [bool(p["is_edit"]) for p in parsed]

    first_edit_idx: int | None = None
    last_edit_idx_any: int | None = None
    last_edit_idx_by_file: dict[str, int] = {}
    bad_signal = [has_err[i] or is_tf[i] for i in range(t)]
    edit_oscillation_proxy = 0

    for i, p in enumerate(parsed):
        nf = p["norm_files"]
        total_file_mentions += len(nf)
        unique_files.update(nf)

        if is_ed[i]:
            if first_edit_idx is None:
                first_edit_idx = i
            oscillated = False
            if nf:
                for f in nf:
                    prev_i = last_edit_idx_by_file.get(f)
                    if prev_i is not None:
                        if (i - prev_i > 1) or any(bad_signal[j] for j in range(prev_i, i)):
                            oscillated = True
                            break
                for f in nf:
                    last_edit_idx_by_file[f] = i
            elif last_edit_idx_any is not None:
                if any(bad_signal[j] for j in range(last_edit_idx_any, i)):
                    oscillated = True
            if oscillated:
                edit_oscillation_proxy += 1
            last_edit_idx_any = i

    unique_files_count = float(len(unique_files))
    file_revisit_ratio = (
        (total_file_mentions - len(unique_files)) / float(total_file_mentions)
        if total_file_mentions > 0
        else 0.0
    )
    edit_step_frac = sum(is_ed) / float(t)
    norm_time_to_first_edit = (first_edit_idx / float(t)) if first_edit_idx is not None else 1.0
    log1p_cum_diff_churn = math.log1p(sum(step_churns))
    late_minus_early_churn_delta = math.log1p(sum(step_churns[half:])) - math.log1p(sum(step_churns[:half]))

    # Family 5: Workflow phase progression
    tcs = [p["tool_class"] for p in parsed]
    read_search_step_frac = tc_counts.get("read_search", 0) / float(t)
    trans_read_to_edit_rate = (
        sum(1 for i in range(t - 1) if tcs[i] == "read_search" and tcs[i + 1] == "edit") / denom_trans
    )
    trans_edit_to_test_rate = (
        sum(1 for i in range(t - 1) if tcs[i] == "edit" and tcs[i + 1] == "test_verify") / denom_trans
    )
    trans_test_to_edit_rate = (
        sum(1 for i in range(t - 1) if tcs[i] == "test_verify" and tcs[i + 1] == "edit") / denom_trans
    )
    norm_steps_since_last_edit = (
        ((t - 1 - last_edit_idx_any) / float(t)) if last_edit_idx_any is not None else 1.0
    )
    norm_steps_since_last_test = (
        ((t - 1 - last_test_idx) / float(t)) if last_test_idx is not None else 1.0
    )

    feats = {
        "repeated_action_sig_rate": float(repeated_action_sig_rate),
        "max_consec_action_streak": float(max_consec_action_streak),
        "bigram_repeat_rate": float(bigram_repeat_rate),
        "unique_action_ratio": float(unique_action_ratio),
        "action_type_entropy": float(action_type_entropy),
        "error_step_rate": float(error_step_rate),
        "repeated_identical_error_count": float(repeated_identical_error_count),
        "max_consec_error_streak": float(max_consec_error_streak),
        "late_minus_early_error_rate": float(late_minus_early_error_rate),
        "error_recovery_transitions": float(error_recovery_transitions),
        "test_run_count": float(test_run_count),
        "test_run_frac": float(test_run_frac),
        "norm_time_to_first_test": float(norm_time_to_first_test),
        "test_pass_count": float(test_pass_count),
        "test_pass_rate": float(test_pass_rate),
        "fail_to_pass_flip": float(fail_to_pass_flip),
        "last_test_passed": float(last_test_passed),
        "unique_files_count": float(unique_files_count),
        "file_revisit_ratio": float(file_revisit_ratio),
        "edit_step_frac": float(edit_step_frac),
        "norm_time_to_first_edit": float(norm_time_to_first_edit),
        "log1p_cum_diff_churn": float(log1p_cum_diff_churn),
        "late_minus_early_churn_delta": float(late_minus_early_churn_delta),
        "edit_oscillation_proxy": float(edit_oscillation_proxy),
        "read_search_step_frac": float(read_search_step_frac),
        "trans_read_to_edit_rate": float(trans_read_to_edit_rate),
        "trans_edit_to_test_rate": float(trans_edit_to_test_rate),
        "trans_test_to_edit_rate": float(trans_test_to_edit_rate),
        "norm_steps_since_last_edit": float(norm_steps_since_last_edit),
        "norm_steps_since_last_test": float(norm_steps_since_last_test),
    }
    for k, v in feats.items():
        if not math.isfinite(v):
            raise ValueError(f"Non-finite feature {k}={v}")
    return feats


def extract_prefix_behavioral_features(steps: list[dict[str, Any]], t: int) -> dict[str, float]:
    """Strictly causal extraction from steps 1..t only (never reads steps > t)."""
    prefix = [s for idx, s in enumerate(steps) if int(s.get("step_idx", idx + 1)) <= t][:t]
    if len(prefix) != t:
        raise ValueError(f"Prefix shorter than horizon t={t}: got {len(prefix)} steps with step_idx <= {t}")
    parsed: list[dict[str, Any]] = []
    prev_raw_churn = 0
    for s in prefix:
        parsed.append(parse_canonical_step(s, prev_raw_churn=prev_raw_churn))
        prev_raw_churn = int(s.get("diff_churn_so_far") or 0)
    return _extract_features_from_parsed(parsed, t)


def extract_feature_vector(steps: list[dict[str, Any]], t: int) -> np.ndarray:
    """Return float64 feature vector ordered strictly by FEATURE_NAMES."""
    feats = extract_prefix_behavioral_features(steps, t)
    return np.array([feats[name] for name in FEATURE_NAMES], dtype=np.float64)


# ---------------------------------------------------------------------------
# Step 1.3 — Cross-Scaffold Feature Coverage Audit
# ---------------------------------------------------------------------------

def compute_feature_coverage_audit(
    features_by_horizon_split: dict[int, dict[str, np.ndarray]],
    tool_counts_by_horizon_split: dict[int, dict[str, dict[str, int]]],
    feature_names: tuple[str, ...] = FEATURE_NAMES,
) -> dict[str, Any]:
    """Audit per-feature non-zero rate, missingness, mean, std, median, IQR across splits."""
    by_horizon: dict[str, Any] = {}
    all_blind_spots: list[dict[str, Any]] = []

    for t in sorted(features_by_horizon_split.keys()):
        splits_out: dict[str, Any] = {}
        nz_lookup: dict[str, dict[str, float]] = {}
        for sp in ALL_SPLITS:
            if sp not in features_by_horizon_split[t]:
                continue
            X = np.asarray(features_by_horizon_split[t][sp], dtype=np.float64)
            n_rows = int(X.shape[0])
            tc_raw = tool_counts_by_horizon_split[t][sp]
            tc_total = float(sum(tc_raw.values()))
            tc_frac = {
                cls: (float(tc_raw.get(cls, 0)) / tc_total if tc_total > 0 else 0.0)
                for cls in TOOL_CLASSES
            }

            feat_stats: dict[str, Any] = {}
            nz_lookup[sp] = {}
            for j, fname in enumerate(feature_names):
                col = X[:, j]
                finite = np.isfinite(col)
                missing_rate = float(1.0 - finite.mean()) if n_rows > 0 else 1.0
                vals = col[finite]
                if vals.size == 0:
                    nz_rate = 0.0
                    mean_v = std_v = med_v = iqr_v = None
                else:
                    nz_rate = float((np.abs(vals) > 0.0).mean())
                    mean_v = float(vals.mean())
                    std_v = float(vals.std())
                    q25, q50, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
                    med_v = float(q50)
                    iqr_v = float(q75 - q25)
                nz_lookup[sp][fname] = nz_rate
                feat_stats[fname] = {
                    "non_zero_rate": nz_rate,
                    "missing_rate": missing_rate,
                    "mean": mean_v,
                    "std": std_v,
                    "median": med_v,
                    "iqr": iqr_v,
                }
            splits_out[sp] = {
                "n_rows": n_rows,
                "tool_class_counts": {cls: int(tc_raw.get(cls, 0)) for cls in TOOL_CLASSES},
                "tool_class_frac": tc_frac,
                "features": feat_stats,
            }

        blind_spots_t: list[dict[str, Any]] = []
        if "nebius_train" in nz_lookup:
            for fname in feature_names:
                nt_nz = nz_lookup["nebius_train"][fname]
                for hsp in ("harbor_test_4b", "harbor_test_9b"):
                    if hsp not in nz_lookup:
                        continue
                    h_nz = nz_lookup[hsp][fname]
                    if nt_nz >= 0.05 and h_nz < 0.01:
                        rec = {
                            "horizon": f"t{t}",
                            "feature": fname,
                            "direction": "active_nebius_blind_harbor",
                            "harbor_split": hsp,
                            "nebius_train_nz_rate": nt_nz,
                            "harbor_nz_rate": h_nz,
                        }
                        blind_spots_t.append(rec)
                        all_blind_spots.append(rec)
                    elif h_nz >= 0.05 and nt_nz < 0.01:
                        rec = {
                            "horizon": f"t{t}",
                            "feature": fname,
                            "direction": "active_harbor_blind_nebius",
                            "harbor_split": hsp,
                            "nebius_train_nz_rate": nt_nz,
                            "harbor_nz_rate": h_nz,
                        }
                        blind_spots_t.append(rec)
                        all_blind_spots.append(rec)

        by_horizon[f"t{t}"] = {
            "splits": splits_out,
            "blind_spots": blind_spots_t,
        }

    return {
        "feature_names": list(feature_names),
        "n_features": len(feature_names),
        "blind_spot_rule": "nebius_train nz >= 0.05 and harbor nz < 0.01 (or vice versa)",
        "n_total_blind_spots": len(all_blind_spots),
        "blind_spots_all": all_blind_spots,
        "by_horizon": by_horizon,
    }


# ---------------------------------------------------------------------------
# Step 1.4 — Pure-NumPy Pairwise Dataset Builder & Within-Task Rank Fusion
# ---------------------------------------------------------------------------

def build_within_task_pairwise_dataset(
    X: np.ndarray,
    y: np.ndarray,
    tasks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Build macro-weighted symmetric within-task difference pairs (+D, 1) and (-D, 0).

    Strictly pairs attempts sharing the exact same instance_id. Single-label
    tasks contribute zero pairs. Per-task total weight is equal across all
    both-label tasks (matching Within-Task Macro AUROC).
    """
    Xa = np.asarray(X, dtype=np.float64)
    ya = np.asarray(y, dtype=np.int64)
    ta = np.asarray(tasks).astype(str)
    if Xa.ndim != 2 or Xa.shape[0] != ya.shape[0] or ya.shape[0] != ta.shape[0]:
        raise ValueError("Mismatched shapes in build_within_task_pairwise_dataset")

    d = Xa.shape[1]
    _, _, groups = exp16a._group_task_indices(ta)
    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    w_chunks: list[np.ndarray] = []
    n_tasks_both = 0
    n_raw_pairs = 0

    for g in groups:
        yg = ya[g]
        pos_idx = g[yg == 1]
        neg_idx = g[yg == 0]
        np_g = int(pos_idx.shape[0])
        nn_g = int(neg_idx.shape[0])
        if np_g == 0 or nn_g == 0:
            continue
        n_tasks_both += 1
        n_p = np_g * nn_g
        n_raw_pairs += n_p
        diff = (Xa[pos_idx][:, None, :] - Xa[neg_idx][None, :, :]).reshape(n_p, d)
        w = np.full(n_p, 1.0 / float(n_p), dtype=np.float64)
        x_chunks.append(diff)
        x_chunks.append(-diff)
        y_chunks.append(np.ones(n_p, dtype=np.int64))
        y_chunks.append(np.zeros(n_p, dtype=np.int64))
        w_chunks.append(w)
        w_chunks.append(w)

    if n_raw_pairs == 0:
        return (
            np.empty((0, d), dtype=np.float64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            {"n_tasks_both": 0, "n_raw_pairs": 0, "n_symmetric_rows": 0},
        )

    X_pairs = np.vstack(x_chunks)
    y_pairs = np.concatenate(y_chunks)
    w_pairs = np.concatenate(w_chunks)
    w_pairs = w_pairs / float(w_pairs.mean())
    stats = {
        "n_tasks_both": int(n_tasks_both),
        "n_raw_pairs": int(n_raw_pairs),
        "n_symmetric_rows": int(y_pairs.shape[0]),
    }
    return X_pairs, y_pairs, w_pairs, stats


def within_task_rank_pct(tasks: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Compute tie-aware percentile rank in [0, 1] strictly within each task group."""
    ta = np.asarray(tasks).astype(str)
    sa = np.asarray(scores, dtype=np.float64)
    if sa.ndim == 2:
        return np.stack([within_task_rank_pct(ta, sa[s]) for s in range(sa.shape[0])], axis=0)
    if sa.ndim != 1 or sa.shape[0] != ta.shape[0]:
        raise ValueError("Invalid shapes in within_task_rank_pct")
    out = np.empty(sa.shape[0], dtype=np.float64)
    _, _, groups = exp16a._group_task_indices(ta)
    for g in groups:
        m = len(g)
        if m <= 1:
            out[g] = 0.5
        else:
            out[g] = (exp16a.average_ranks(sa[g]) - 1.0) / float(m - 1)
    return out


def rank_fusion_within_task(
    tasks: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> np.ndarray:
    """Zero-parameter 50/50 within-task percentile rank fusion."""
    ra = within_task_rank_pct(tasks, np.asarray(scores_a, dtype=np.float64))
    rb = within_task_rank_pct(tasks, np.asarray(scores_b, dtype=np.float64))
    if ra.ndim == 1 and rb.ndim == 1:
        return 0.5 * ra + 0.5 * rb
    if ra.ndim == 1 and rb.ndim == 2:
        ra = np.broadcast_to(ra[None, :], rb.shape)
    elif ra.ndim == 2 and rb.ndim == 1:
        rb = np.broadcast_to(rb[None, :], ra.shape)
    elif ra.shape != rb.shape:
        raise ValueError(f"Incompatible shapes for rank fusion: {ra.shape} vs {rb.shape}")
    return 0.5 * ra + 0.5 * rb


# ---------------------------------------------------------------------------
# Step 1.5 — Point Metric & Model Arms (Lazy sklearn Imports)
# ---------------------------------------------------------------------------

def within_task_macro_auroc_point(
    tasks: np.ndarray,
    y: np.ndarray,
    scores: np.ndarray,
) -> float:
    """Exact tie-safe within-task macro AUROC across both-label tasks."""
    ta = np.asarray(tasks).astype(str)
    ya = np.asarray(y, dtype=np.int64)
    sa = np.asarray(scores, dtype=np.float64)
    _, _, groups = exp16a._group_task_indices(ta)
    vals: list[float] = []
    for g in groups:
        auc = exp16a.roc_auc_tie_safe(ya[g], sa[g])
        if auc is not None:
            vals.append(auc)
    if not vals:
        return 0.5
    return float(np.mean(vals))


def _sigmoid_clipped(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _fit_behavioral_arms_cell(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    tasks_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    tasks_va: np.ndarray,
    X_eval_by_split: dict[str, np.ndarray],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray], dict[str, Any]]:
    """Fit all behavioral arms strictly on nebius_train and tune strictly on nebius_val."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_tr_imp = imputer.fit_transform(X_tr)
    X_va_imp = imputer.transform(X_va)
    X_ev_imp = {sp: imputer.transform(X_ev) for sp, X_ev in X_eval_by_split.items()}

    X_tr_s = scaler.fit_transform(X_tr_imp)
    X_va_s = scaler.transform(X_va_imp)
    X_ev_s = {sp: scaler.transform(X_ev) for sp, X_ev in X_ev_imp.items()}

    eval_preds: dict[str, dict[str, np.ndarray]] = {}
    val_preds: dict[str, np.ndarray] = {}
    tuning_log: dict[str, Any] = {}

    # Check sklearn version compatibility cleanly (alpha replaced C in sklearn 1.10)
    import inspect

    _lr_uses_alpha = "alpha" in inspect.signature(LogisticRegression.__init__).parameters

    def _make_lr(C_val: float, fit_intercept: bool = True) -> LogisticRegression:
        if _lr_uses_alpha:
            return LogisticRegression(
                alpha=1.0 / float(C_val),
                fit_intercept=fit_intercept,
                solver="lbfgs",
                max_iter=1000,
                random_state=42,
            )
        return LogisticRegression(
            C=float(C_val),
            fit_intercept=fit_intercept,
            solver="lbfgs",
            max_iter=1000,
            random_state=42,
        )

    # 1. behav_lr_pooled (tuned on nebius_val within-task macro AUROC + pooled sensitivity)
    best_wt_C, best_wt_auc, best_wt_clf = LR_CS[0], -1.0, None
    best_pl_C, best_pl_auc, best_pl_clf = LR_CS[0], -1.0, None
    for C in LR_CS:
        clf = _make_lr(C, fit_intercept=True)
        clf.fit(X_tr_s, y_tr)
        va_p = clf.predict_proba(X_va_s)[:, 1]
        wt_auc = within_task_macro_auroc_point(tasks_va, y_va, va_p)
        pl_auc = exp16a.roc_auc_tie_safe(y_va, va_p)
        pl_auc_f = 0.5 if pl_auc is None else float(pl_auc)
        if wt_auc > best_wt_auc:
            best_wt_auc, best_wt_C, best_wt_clf = wt_auc, float(C), clf
        if pl_auc_f > best_pl_auc:
            best_pl_auc, best_pl_C, best_pl_clf = pl_auc_f, float(C), clf

    assert best_wt_clf is not None and best_pl_clf is not None
    val_preds["behav_lr_pooled"] = best_wt_clf.predict_proba(X_va_s)[:, 1].astype(np.float64)
    eval_preds["behav_lr_pooled"] = {
        sp: best_wt_clf.predict_proba(X_ev_s[sp])[:, 1].astype(np.float64) for sp in EVAL_SPLITS
    }
    sens_va_p = best_pl_clf.predict_proba(X_va_s)[:, 1].astype(np.float64)
    val_preds["behav_lr_pooled_by_pooled_val"] = sens_va_p
    eval_preds["behav_lr_pooled_by_pooled_val"] = {
        sp: best_pl_clf.predict_proba(X_ev_s[sp])[:, 1].astype(np.float64) for sp in EVAL_SPLITS
    }
    tuning_log["behav_lr_pooled"] = {
        "tuned_C": best_wt_C,
        "val_within_task_macro_auroc": float(best_wt_auc),
        "val_pooled_auroc": float(exp16a.roc_auc_tie_safe(y_va, val_preds["behav_lr_pooled"]) or 0.5),
        "coef": {name: float(c) for name, c in zip(FEATURE_NAMES, best_wt_clf.coef_.ravel())},
        "intercept": float(best_wt_clf.intercept_.ravel()[0]),
        "sensitivity_by_pooled_val": {
            "tuned_C": best_pl_C,
            "val_pooled_auroc": float(best_pl_auc),
            "val_within_task_macro_auroc": float(within_task_macro_auroc_point(tasks_va, y_va, sens_va_p)),
        },
    }

    # 2. behav_lr_pairwise (strictly within-task symmetric difference vectors)
    X_pairs, y_pairs, w_pairs, pair_stats = build_within_task_pairwise_dataset(X_tr_s, y_tr, tasks_tr)
    if pair_stats["n_raw_pairs"] == 0:
        raise RuntimeError("No within-task pairs available in nebius_train subset")
    best_pw_C, best_pw_auc, best_pw_coef = LR_CS[0], -1.0, None
    for C in LR_CS:
        clf = _make_lr(C, fit_intercept=False)
        clf.fit(X_pairs, y_pairs, sample_weight=w_pairs)
        coef = clf.coef_.ravel().astype(np.float64)
        va_p = _sigmoid_clipped(X_va_s @ coef)
        wt_auc = within_task_macro_auroc_point(tasks_va, y_va, va_p)
        if wt_auc > best_pw_auc:
            best_pw_auc, best_pw_C, best_pw_coef = wt_auc, float(C), coef

    assert best_pw_coef is not None
    val_preds["behav_lr_pairwise"] = _sigmoid_clipped(X_va_s @ best_pw_coef)
    eval_preds["behav_lr_pairwise"] = {
        sp: _sigmoid_clipped(X_ev_s[sp] @ best_pw_coef) for sp in EVAL_SPLITS
    }
    tuning_log["behav_lr_pairwise"] = {
        "tuned_C": best_pw_C,
        "val_within_task_macro_auroc": float(best_pw_auc),
        "val_pooled_auroc": float(exp16a.roc_auc_tie_safe(y_va, val_preds["behav_lr_pairwise"]) or 0.5),
        "pair_stats": pair_stats,
        "coef": {name: float(c) for name, c in zip(FEATURE_NAMES, best_pw_coef)},
    }
    del X_pairs, y_pairs, w_pairs

    # 3. behav_gbdt_pooled (3 seeds, tuned strictly on nebius_val within-task macro AUROC)
    gbdt_va_seeds: list[np.ndarray] = []
    gbdt_ev_seeds: dict[str, list[np.ndarray]] = {sp: [] for sp in EVAL_SPLITS}
    gbdt_seed_logs: list[dict[str, Any]] = []
    for seed in SEEDS:
        best_g_cfg = None
        best_g_auc = -1.0
        best_g_clf = None
        for max_depth, min_samples_leaf, l2_reg in GBDT_GRID:
            clf = HistGradientBoostingClassifier(
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                l2_regularization=l2_reg,
                learning_rate=0.05,
                max_iter=150,
                max_features=0.8,
                early_stopping=False,
                random_state=seed,
            )
            clf.fit(X_tr_imp, y_tr)
            va_p = clf.predict_proba(X_va_imp)[:, 1]
            wt_auc = within_task_macro_auroc_point(tasks_va, y_va, va_p)
            if wt_auc > best_g_auc:
                best_g_auc = wt_auc
                best_g_cfg = {
                    "max_depth": max_depth,
                    "min_samples_leaf": min_samples_leaf,
                    "l2_regularization": l2_reg,
                }
                best_g_clf = clf
        assert best_g_clf is not None and best_g_cfg is not None
        va_best = best_g_clf.predict_proba(X_va_imp)[:, 1].astype(np.float64)
        gbdt_va_seeds.append(va_best)
        for sp in EVAL_SPLITS:
            gbdt_ev_seeds[sp].append(best_g_clf.predict_proba(X_ev_imp[sp])[:, 1].astype(np.float64))
        gbdt_seed_logs.append(
            {
                "seed": int(seed),
                "best_params": best_g_cfg,
                "val_within_task_macro_auroc": float(best_g_auc),
                "val_pooled_auroc": float(exp16a.roc_auc_tie_safe(y_va, va_best) or 0.5),
            }
        )

    val_preds["behav_gbdt_pooled"] = np.stack(gbdt_va_seeds, axis=0)
    eval_preds["behav_gbdt_pooled"] = {
        sp: np.stack(gbdt_ev_seeds[sp], axis=0) for sp in EVAL_SPLITS
    }
    tuning_log["behav_gbdt_pooled"] = {
        "val_within_task_macro_auroc_mean": float(
            np.mean([x["val_within_task_macro_auroc"] for x in gbdt_seed_logs])
        ),
        "val_pooled_auroc_mean": float(
            np.mean([x["val_pooled_auroc"] for x in gbdt_seed_logs])
        ),
        "per_seed": gbdt_seed_logs,
    }

    return eval_preds, val_preds, tuning_log


# ---------------------------------------------------------------------------
# Step 1.6 — Paired Multi-Seed Delta vs v3.0.0 Hybrid JEPA (Exact Exp16A RNG)
# ---------------------------------------------------------------------------

def evaluate_arm_vs_raw_exact(
    tasks: np.ndarray,
    y: np.ndarray,
    rem_steps: np.ndarray,
    raw_scores: np.ndarray,
    arm_scores: np.ndarray,
    n_tasks_total: int | None = None,
    ks: tuple[int, ...] = (1, 2, 4),
    n_boot: int = BOOT_DRAWS,
    boot_seed: int = BOOT_SEED,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Exact parity wrapper around exp16a primitives, skipping unused fields.

    Produces identical outputs to exp16a.evaluate_within_task_cell on
    denominators, within_task_auroc_macro, within_task_auroc_attempt_weighted,
    pairwise_concordance_micro, decomposition_all_active (except Spearman CI),
    and topk_both_label while eliminating redundant both-label decomposition
    and 3-seed Spearman bootstrap overhead.
    """
    t_arr = np.asarray(tasks).astype(str)
    y_arr = np.asarray(y, dtype=np.int64)
    r_arr = np.asarray(rem_steps, dtype=np.float64)
    raw = np.asarray(raw_scores, dtype=np.float64)
    hyb = _as_2d(arm_scores)
    n_seeds = hyb.shape[0]
    seed_labels = list(seeds) if seeds is not None else list(range(n_seeds))

    uniq_act, inv_act, groups_act = exp16a._group_task_indices(t_arr)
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
        "mean_attempts_per_active_task": (float(len(t_arr) / n_act_tasks) if n_act_tasks > 0 else 0.0),
        "mean_attempts_per_scored_task": (float(n_both_rows / n_both) if n_both > 0 else 0.0),
    }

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
        ra = exp16a.roc_auc_tie_safe(yg, raw[g])
        assert ra is not None
        raw_task_auc[j] = ra
        for s in range(n_seeds):
            ha = exp16a.roc_auc_tie_safe(yg, hyb[s, g])
            assert ha is not None
            hyb_task_auc[s, j] = ha

    rng_both = np.random.default_rng(boot_seed)
    boot_both = (
        rng_both.multinomial(n_both, np.full(n_both, 1.0 / n_both), size=n_boot).astype(np.float64)
        if n_both > 0 and n_boot > 0
        else np.zeros((0, n_both), dtype=np.float64)
    )

    def _summarize_within(weights: np.ndarray) -> dict[str, Any]:
        if n_both == 0:
            return {
                "raw_qwen": None, "raw_qwen_ci95": [None, None],
                "hybrid_jepa_mean": None, "hybrid_jepa_mean_ci95": [None, None],
                "hybrid_jepa_per_seed": [None] * n_seeds,
                "delta_mean": None, "delta_mean_ci95": [None, None],
                "delta_per_seed": [None] * n_seeds,
                "delta_per_seed_ci95": [[None, None]] * n_seeds,
            }
        r_num = weights * raw_task_auc
        h_num = hyb_task_auc * weights[None, :]
        hm_num = h_num.mean(axis=0)
        dm_num = hm_num - r_num
        if boot_both.shape[0] > 0:
            r_pt, r_ci = exp16a._ratio_boot_mean_ci(r_num, weights, boot_both)
            hm_pt, hm_ci = exp16a._ratio_boot_mean_ci(hm_num, weights, boot_both)
            dm_pt, dm_ci = exp16a._ratio_boot_mean_ci(dm_num, weights, boot_both)
            h_pts, h_cis, d_pts, d_cis = [], [], [], []
            for s in range(n_seeds):
                hp, hc = exp16a._ratio_boot_mean_ci(h_num[s], weights, boot_both)
                dp, dc = exp16a._ratio_boot_mean_ci(h_num[s] - r_num, weights, boot_both)
                h_pts.append(hp); h_cis.append(hc); d_pts.append(dp); d_cis.append(dc)
        else:
            den = float(weights.sum())
            r_pt = float(r_num.sum() / den)
            hm_pt = float(hm_num.sum() / den)
            dm_pt = float(dm_num.sum() / den)
            r_ci = hm_ci = dm_ci = [None, None]
            h_pts = [float(h_num[s].sum() / den) for s in range(n_seeds)]
            h_cis = [[None, None] for _ in range(n_seeds)]
            d_pts = [float((h_num[s] - r_num).sum() / den) for s in range(n_seeds)]
            d_cis = [[None, None] for _ in range(n_seeds)]
        return {
            "raw_qwen": r_pt, "raw_qwen_ci95": r_ci,
            "hybrid_jepa_mean": hm_pt, "hybrid_jepa_mean_ci95": hm_ci,
            "hybrid_jepa_per_seed": h_pts, "hybrid_jepa_per_seed_ci95": h_cis,
            "delta_mean": dm_pt, "delta_mean_ci95": dm_ci,
            "delta_per_seed": d_pts, "delta_per_seed_ci95": d_cis,
        }

    within_macro = _summarize_within(np.ones(n_both, dtype=np.float64))
    within_weighted = _summarize_within(task_attempts)
    concordance_micro = _summarize_within(task_pairs)

    task_y_mean = pos_act.astype(np.float64) / np.maximum(counts_act, 1.0)
    raw_tm, raw_bet_row, raw_cen_row = exp16a._decompose_scores(raw, inv_act, counts_act)
    hyb_tms = np.empty((n_seeds, n_act_tasks), dtype=np.float64)
    hyb_bet_rows = np.empty_like(hyb)
    hyb_cen_rows = np.empty_like(hyb)
    for s in range(n_seeds):
        hyb_tms[s], hyb_bet_rows[s], hyb_cen_rows[s] = exp16a._decompose_scores(hyb[s], inv_act, counts_act)

    rng_act = np.random.default_rng(boot_seed)
    boot_act_idx = (
        rng_act.integers(0, n_act_tasks, size=(n_boot, n_act_tasks))
        if n_act_tasks > 0 and n_boot > 0
        else np.zeros((0, n_act_tasks), dtype=np.int64)
    )
    boot_act_counts = np.zeros((boot_act_idx.shape[0], n_act_tasks), dtype=np.float64)
    for b_i in range(boot_act_idx.shape[0]):
        boot_act_counts[b_i] = np.bincount(boot_act_idx[b_i], minlength=n_act_tasks)

    pooled_all = exp16a._paired_pooled_auroc_boot(inv_act, y_arr, raw, hyb, boot_act_counts)
    between_all = exp16a._paired_pooled_auroc_boot(inv_act, y_arr, raw_bet_row, hyb_bet_rows, boot_act_counts)
    centered_all = exp16a._paired_pooled_auroc_boot(inv_act, y_arr, raw_cen_row, hyb_cen_rows, boot_act_counts)

    sp_raw = exp16a.spearman_rho(raw_tm, task_y_mean)
    sp_hyb = [exp16a.spearman_rho(hyb_tms[s], task_y_mean) for s in range(n_seeds)]
    sp_hyb_m = exp16a._finite_mean(sp_hyb)
    spearman_pt = {
        "raw_qwen": sp_raw,
        "hybrid_jepa_mean": sp_hyb_m,
        "hybrid_jepa_per_seed": sp_hyb,
        "delta_mean": None if (sp_raw is None or sp_hyb_m is None) else float(sp_hyb_m - sp_raw),
    }

    d_pool = pooled_all["delta_mean"]
    d_cen = centered_all["delta_mean"]
    d_wmac = within_macro["delta_mean"]
    survival_centered = None if (d_pool is None or abs(d_pool) < 1e-12 or d_cen is None) else float(d_cen / d_pool)
    survival_wmac = None if (d_pool is None or abs(d_pool) < 1e-12 or d_wmac is None) else float(d_wmac / d_pool)

    topk_both = exp16a._evaluate_topk_universe(
        y_arr, r_arr, raw, hyb, both_groups, ks, n_boot=n_boot, boot_seed=boot_seed
    )

    return {
        "seeds": seed_labels,
        "denominators": denominators,
        "within_task_auroc_macro": within_macro,
        "within_task_auroc_attempt_weighted": within_weighted,
        "pairwise_concordance_micro": concordance_micro,
        "decomposition_all_active": {
            "pooled_auroc": pooled_all,
            "between_task_prior_pooled_auroc": between_all,
            "between_task_spearman_rho": spearman_pt,
            "centered_within_task_pooled_auroc": centered_all,
            "delta_survival_ratio_centered_over_pooled": survival_centered,
            "delta_survival_ratio_within_macro_over_pooled": survival_wmac,
        },
        "topk_both_label": topk_both,
    }


def _as_2d(scores: np.ndarray) -> np.ndarray:
    a = np.asarray(scores, dtype=np.float64)
    return a[None, :] if a.ndim == 1 else a


def _paired_pooled_delta_vs_multiseed(
    inv: np.ndarray,
    y: np.ndarray,
    cand_scores: np.ndarray,
    base_scores: np.ndarray,
    boot_counts: np.ndarray,
) -> dict[str, Any]:
    cand = _as_2d(cand_scores)
    base = _as_2d(base_scores)
    c_rb = [exp16a._rank_bins_and_counts(cand[s]) for s in range(cand.shape[0])]
    b_rb = [exp16a._rank_bins_and_counts(base[s]) for s in range(base.shape[0])]
    ones = np.ones(len(y), dtype=np.float64)
    c_obs = [exp16a.weighted_roc_auc_from_ranks(c_rb[s][0], y, ones, c_rb[s][1]) for s in range(cand.shape[0])]
    b_obs = [exp16a.weighted_roc_auc_from_ranks(b_rb[s][0], y, ones, b_rb[s][1]) for s in range(base.shape[0])]
    cm = exp16a._finite_mean(c_obs)
    bm = exp16a._finite_mean(b_obs)
    d_obs = None if (cm is None or bm is None) else float(cm - bm)

    draws: list[float] = []
    for b_i in range(boot_counts.shape[0]):
        w = boot_counts[b_i][inv].astype(np.float64, copy=False)
        cs = [exp16a.weighted_roc_auc_from_ranks(c_rb[s][0], y, w, c_rb[s][1]) for s in range(cand.shape[0])]
        bs = [exp16a.weighted_roc_auc_from_ranks(b_rb[s][0], y, w, b_rb[s][1]) for s in range(base.shape[0])]
        if any(v is None for v in cs) or any(v is None for v in bs):
            continue
        draws.append(float(np.mean([float(v) for v in cs]) - np.mean([float(v) for v in bs])))
    return {"delta_mean": d_obs, "delta_mean_ci95": exp16a._ci95(draws)}


def compute_paired_delta_vs_multiseed_baseline(
    tasks: np.ndarray,
    y: np.ndarray,
    rem_steps: np.ndarray,
    cand_scores: np.ndarray,
    base_scores: np.ndarray,
    ks: tuple[int, ...] = (1, 2, 4),
    n_boot: int = BOOT_DRAWS,
    boot_seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Compute exact task-clustered paired deltas (cand - base) matching Exp16A RNG."""
    t_arr = np.asarray(tasks).astype(str)
    y_arr = np.asarray(y, dtype=np.int64)
    r_arr = np.asarray(rem_steps, dtype=np.float64)
    cand = _as_2d(cand_scores)
    base = _as_2d(base_scores)
    n_c = cand.shape[0]
    n_b = base.shape[0]

    uniq_act, inv_act, groups_act = exp16a._group_task_indices(t_arr)
    n_act = len(uniq_act)
    counts_act = np.bincount(inv_act, minlength=n_act).astype(np.float64)
    pos_act = np.bincount(inv_act, weights=y_arr, minlength=n_act).astype(np.int64)
    both_mask = (pos_act > 0) & (pos_act < counts_act.astype(np.int64))
    both_task_idx = np.flatnonzero(both_mask)
    n_both = int(both_task_idx.shape[0])

    # Within-task AUROC (macro, attempt-weighted) & micro pairwise concordance
    c_auc = np.empty((n_c, n_both), dtype=np.float64)
    b_auc = np.empty((n_b, n_both), dtype=np.float64)
    task_att = np.empty(n_both, dtype=np.float64)
    task_pairs = np.empty(n_both, dtype=np.float64)
    both_groups: list[np.ndarray] = []

    for j, ti in enumerate(both_task_idx):
        g = groups_act[int(ti)]
        both_groups.append(g)
        yg = y_arr[g]
        np_g = int(yg.sum())
        nn_g = int(len(yg) - np_g)
        task_att[j] = float(len(yg))
        task_pairs[j] = float(np_g * nn_g)
        for s in range(n_c):
            v = exp16a.roc_auc_tie_safe(yg, cand[s, g])
            assert v is not None
            c_auc[s, j] = v
        for s in range(n_b):
            v = exp16a.roc_auc_tie_safe(yg, base[s, g])
            assert v is not None
            b_auc[s, j] = v

    rng_both = np.random.default_rng(boot_seed)
    boot_both = (
        rng_both.multinomial(n_both, np.full(n_both, 1.0 / n_both), size=n_boot).astype(np.float64)
        if n_both > 0 and n_boot > 0
        else np.zeros((0, n_both), dtype=np.float64)
    )

    def _delta_within(weights: np.ndarray) -> dict[str, Any]:
        if n_both == 0:
            return {"delta_mean": None, "delta_mean_ci95": [None, None]}
        diff = (c_auc.mean(axis=0) - b_auc.mean(axis=0)) * weights
        if boot_both.shape[0] > 0:
            pt, ci = exp16a._ratio_boot_mean_ci(diff, weights, boot_both)
        else:
            pt = float(diff.sum() / float(weights.sum()))
            ci = [None, None]
        return {"delta_mean": pt, "delta_mean_ci95": ci}

    w_mac = _delta_within(np.ones(n_both, dtype=np.float64))
    w_att = _delta_within(task_att)
    c_mic = _delta_within(task_pairs)

    # Decomposition deltas (all active rows)
    c_bet = np.empty_like(cand)
    c_cen = np.empty_like(cand)
    for s in range(n_c):
        _, c_bet[s], c_cen[s] = exp16a._decompose_scores(cand[s], inv_act, counts_act)
    b_bet = np.empty_like(base)
    b_cen = np.empty_like(base)
    for s in range(n_b):
        _, b_bet[s], b_cen[s] = exp16a._decompose_scores(base[s], inv_act, counts_act)

    rng_act = np.random.default_rng(boot_seed)
    boot_act_idx = (
        rng_act.integers(0, n_act, size=(n_boot, n_act))
        if n_act > 0 and n_boot > 0
        else np.zeros((0, n_act), dtype=np.int64)
    )
    boot_act_counts = np.zeros((boot_act_idx.shape[0], n_act), dtype=np.float64)
    for b_i in range(boot_act_idx.shape[0]):
        boot_act_counts[b_i] = np.bincount(boot_act_idx[b_i], minlength=n_act)

    d_pooled = _paired_pooled_delta_vs_multiseed(inv_act, y_arr, cand, base, boot_act_counts)
    d_between = _paired_pooled_delta_vs_multiseed(inv_act, y_arr, c_bet, b_bet, boot_act_counts)
    d_centered = _paired_pooled_delta_vs_multiseed(inv_act, y_arr, c_cen, b_cen, boot_act_counts)

    # Top-k deltas on both-label tasks (matching Exp16A RNG)
    topk_deltas: dict[str, Any] = {}
    if n_both > 0:
        rng_tk = np.random.default_rng(boot_seed)
        boot_tk = (
            rng_tk.multinomial(n_both, np.full(n_both, 1.0 / n_both), size=n_boot).astype(np.float64)
            if n_boot > 0
            else np.zeros((0, n_both), dtype=np.float64)
        )
        for k in ks:
            c_pk = np.empty((n_c, n_both), dtype=np.float64)
            b_pk = np.empty((n_b, n_both), dtype=np.float64)
            for i, g in enumerate(both_groups):
                yg = y_arr[g]
                rg = r_arr[g]
                for s in range(n_c):
                    c_pk[s, i] = exp16a.tie_aware_topk_task_stats(yg, cand[s, g], rg, k)["pass_at_k"]
                for s in range(n_b):
                    b_pk[s, i] = exp16a.tie_aware_topk_task_stats(yg, base[s, g], rg, k)["pass_at_k"]
            d_vec = c_pk.mean(axis=0) - b_pk.mean(axis=0)
            ci = exp16a._ci95((boot_tk @ d_vec) / float(n_both)) if boot_tk.shape[0] > 0 else [None, None]
            topk_deltas[f"k{k}"] = {"pass_at_k_delta_mean": float(d_vec.mean()), "pass_at_k_delta_ci95": ci}
    else:
        for k in ks:
            topk_deltas[f"k{k}"] = {"pass_at_k_delta_mean": None, "pass_at_k_delta_ci95": [None, None]}

    return {
        "within_task_auroc_macro": w_mac,
        "within_task_auroc_attempt_weighted": w_att,
        "pairwise_concordance_micro": c_mic,
        "pooled_auroc": d_pooled,
        "between_task_prior_pooled_auroc": d_between,
        "centered_within_task_pooled_auroc": d_centered,
        "topk_both_label": topk_deltas,
    }


def compute_paired_pruning_delta_vs_multiseed(
    tasks: np.ndarray,
    y: np.ndarray,
    total_steps: np.ndarray,
    t_horizon: int,
    cand_scores: np.ndarray,
    base_scores: np.ndarray,
    target_recall: float = 0.90,
    n_boot: int = BOOT_DRAWS,
    boot_seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Paired delta in per-task pruning remaining steps saved @ target_recall."""
    t_arr = np.asarray(tasks).astype(str)
    y_arr = np.asarray(y, dtype=np.int64)
    ts_arr = np.asarray(total_steps, dtype=np.float64)
    rem_arr = np.maximum(0.0, ts_arr - float(t_horizon))
    cand = _as_2d(cand_scores)
    base = _as_2d(base_scores)

    _, _, groups = exp16a._group_task_indices(t_arr)
    n_tasks = len(groups)
    solvable = np.array([1.0 if y_arr[g].sum() > 0 else 0.0 for g in groups], dtype=np.float64)
    task_rem = np.array([float(rem_arr[g].sum()) for g in groups], dtype=np.float64)
    prune_fracs = np.linspace(0.0, 0.99, 100)
    G = len(prune_fracs) + 1
    keep_grid = np.empty((n_tasks, G), dtype=np.int64)
    for i, g in enumerate(groups):
        ni = len(g)
        for p_idx, p in enumerate(prune_fracs):
            keep_grid[i, p_idx] = max(1, int(math.ceil((1.0 - p) * ni)))
        keep_grid[i, -1] = 1

    def _mats(score_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pm_list, am_list = [], []
        for s in range(score_mat.shape[0]):
            pm = np.empty((n_tasks, G), dtype=np.float64)
            am = np.empty((n_tasks, G), dtype=np.float64)
            sv = score_mat[s]
            for i, g in enumerate(groups):
                yg, rg, sg = y_arr[g], rem_arr[g], sv[g]
                cache: dict[int, tuple[float, float]] = {}
                for p_idx in range(G):
                    kk = int(keep_grid[i, p_idx])
                    if kk not in cache:
                        st = exp16a.tie_aware_topk_task_stats(yg, sg, rg, kk)
                        cache[kk] = (st["pass_at_k"], st["aborted_rem_steps"])
                    pm[i, p_idx], am[i, p_idx] = cache[kk]
            pm_list.append(pm)
            am_list.append(am)
        return np.mean(pm_list, axis=0), np.mean(am_list, axis=0)

    c_pm, c_am = _mats(cand)
    b_pm, b_am = _mats(base)
    solv_obs = max(float(solvable.sum()), 1e-12)
    rem_obs = max(float(task_rem.sum()), 1e-12)
    c_pt, _ = exp16a._interp_savings_at_recall(c_pm.sum(axis=0) / solv_obs, 100.0 * c_am.sum(axis=0) / rem_obs, target_recall)
    b_pt, _ = exp16a._interp_savings_at_recall(b_pm.sum(axis=0) / solv_obs, 100.0 * b_am.sum(axis=0) / rem_obs, target_recall)
    d_pt = None if (c_pt is None or b_pt is None) else float(c_pt - b_pt)

    draws: list[float] = []
    if n_tasks > 0 and n_boot > 0:
        rng = np.random.default_rng(boot_seed)
        boot_counts = rng.multinomial(n_tasks, np.full(n_tasks, 1.0 / n_tasks), size=n_boot).astype(np.float64)
        solv_b = boot_counts @ solvable
        rem_b = boot_counts @ task_rem
        c_rb = (boot_counts @ c_pm) / np.maximum(solv_b[:, None], 1e-12)
        c_sb = 100.0 * (boot_counts @ c_am) / np.maximum(rem_b[:, None], 1e-12)
        b_rb = (boot_counts @ b_pm) / np.maximum(solv_b[:, None], 1e-12)
        b_sb = 100.0 * (boot_counts @ b_am) / np.maximum(rem_b[:, None], 1e-12)
        for b_i in range(n_boot):
            if solv_b[b_i] <= 0 or rem_b[b_i] <= 0:
                continue
            cv, _ = exp16a._interp_savings_at_recall(c_rb[b_i], c_sb[b_i], target_recall)
            bv, _ = exp16a._interp_savings_at_recall(b_rb[b_i], b_sb[b_i], target_recall)
            if cv is not None and bv is not None:
                draws.append(cv - bv)

    return {
        "cand_remaining_steps_saved_pct": c_pt,
        "base_remaining_steps_saved_pct": b_pt,
        "delta_mean_pp": d_pt,
        "delta_mean_ci95": exp16a._ci95(draws),
    }


def compute_paired_global_abort_delta_vs_multiseed(
    tasks: np.ndarray,
    y: np.ndarray,
    total_steps: np.ndarray,
    t_horizon: int,
    cand_scores: np.ndarray,
    cand_taus_per_seed: list[dict[str, float]],
    base_scores: np.ndarray,
    base_taus_per_seed: list[dict[str, float]],
    target_recall: float = 0.90,
    n_boot: int = BOOT_DRAWS,
    boot_seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Paired delta in global val-calibrated remaining steps saved @ target_recall."""
    t_arr = np.asarray(tasks).astype(str)
    y_arr = np.asarray(y, dtype=np.float64)
    ts_arr = np.asarray(total_steps, dtype=np.float64)
    rem_arr = np.maximum(0.0, ts_arr - float(t_horizon))
    cand = _as_2d(cand_scores)
    base = _as_2d(base_scores)

    uniq, inv = np.unique(t_arr, return_inverse=True)
    n_tasks = len(uniq)
    tot_pos_per_t = np.bincount(inv, weights=y_arr, minlength=n_tasks)
    tot_rem_per_t = np.bincount(inv, weights=rem_arr, minlength=n_tasks)
    q_keys = ["q00"] + sorted(k for k in cand_taus_per_seed[0].keys() if k != "q00")
    G = len(q_keys)

    def _mats(score_mat: np.ndarray, tau_list: list[dict[str, float]]) -> tuple[np.ndarray, np.ndarray]:
        sp_list, ar_list = [], []
        for s in range(score_mat.shape[0]):
            sv = score_mat[s]
            tm = tau_list[s]
            spm = np.empty((n_tasks, G), dtype=np.float64)
            arm = np.empty((n_tasks, G), dtype=np.float64)
            for q_i, qk in enumerate(q_keys):
                tau = float("-inf") if qk == "q00" else float(tm[qk])
                ab = (sv < tau).astype(np.float64)
                spm[:, q_i] = np.bincount(inv, weights=y_arr * (1.0 - ab), minlength=n_tasks)
                arm[:, q_i] = np.bincount(inv, weights=rem_arr * ab, minlength=n_tasks)
            sp_list.append(spm)
            ar_list.append(arm)
        return np.mean(sp_list, axis=0), np.mean(ar_list, axis=0)

    c_sp, c_ar = _mats(cand, cand_taus_per_seed)
    b_sp, b_ar = _mats(base, base_taus_per_seed)
    pos_obs = max(float(tot_pos_per_t.sum()), 1e-12)
    rem_obs = max(float(tot_rem_per_t.sum()), 1e-12)
    c_pt, _ = exp16a._interp_savings_at_recall(c_sp.sum(axis=0) / pos_obs, 100.0 * c_ar.sum(axis=0) / rem_obs, target_recall)
    b_pt, _ = exp16a._interp_savings_at_recall(b_sp.sum(axis=0) / pos_obs, 100.0 * b_ar.sum(axis=0) / rem_obs, target_recall)
    d_pt = None if (c_pt is None or b_pt is None) else float(c_pt - b_pt)

    draws: list[float] = []
    if n_tasks > 0 and n_boot > 0:
        rng = np.random.default_rng(boot_seed)
        boot_counts = rng.multinomial(n_tasks, np.full(n_tasks, 1.0 / n_tasks), size=n_boot).astype(np.float64)
        pos_b = boot_counts @ tot_pos_per_t
        rem_b = boot_counts @ tot_rem_per_t
        c_rb = (boot_counts @ c_sp) / np.maximum(pos_b[:, None], 1e-12)
        c_sb = 100.0 * (boot_counts @ c_ar) / np.maximum(rem_b[:, None], 1e-12)
        b_rb = (boot_counts @ b_sp) / np.maximum(pos_b[:, None], 1e-12)
        b_sb = 100.0 * (boot_counts @ b_ar) / np.maximum(rem_b[:, None], 1e-12)
        for b_i in range(n_boot):
            if pos_b[b_i] <= 0 or rem_b[b_i] <= 0:
                continue
            cv, _ = exp16a._interp_savings_at_recall(c_rb[b_i], c_sb[b_i], target_recall)
            bv, _ = exp16a._interp_savings_at_recall(b_rb[b_i], b_sb[b_i], target_recall)
            if cv is not None and bv is not None:
                draws.append(cv - bv)

    return {
        "cand_remaining_steps_saved_pct": c_pt,
        "base_remaining_steps_saved_pct": b_pt,
        "delta_mean_pp": d_pt,
        "delta_mean_ci95": exp16a._ci95(draws),
    }


# ---------------------------------------------------------------------------
# Step 1.7 — Explainability / Redundancy & Univariate Feature Transfer
# ---------------------------------------------------------------------------

def _center_within_task(vec: np.ndarray, inv: np.ndarray, counts: np.ndarray) -> np.ndarray:
    sums = np.bincount(inv, weights=vec, minlength=len(counts))
    return vec - (sums / np.maximum(counts, 1.0))[inv]


def compute_hybrid_shift_redundancy(
    tasks: np.ndarray,
    raw_scores: np.ndarray,
    hybrid_scores: np.ndarray,
    X: np.ndarray,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
    n_boot: int = BOOT_DRAWS,
    boot_seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Within-task Spearman correlation between (Hybrid - Raw) shift and each feature."""
    t_arr = np.asarray(tasks).astype(str)
    raw = np.asarray(raw_scores, dtype=np.float64)
    hyb = _as_2d(hybrid_scores)
    Xa = np.asarray(X, dtype=np.float64)

    uniq, inv, groups = exp16a._group_task_indices(t_arr)
    counts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)

    shift_raw = hyb.mean(axis=0) - raw
    hyb_rank_mean = np.mean([within_task_rank_pct(t_arr, hyb[s]) for s in range(hyb.shape[0])], axis=0)
    shift_rank = hyb_rank_mean - within_task_rank_pct(t_arr, raw)

    shift_raw_c = _center_within_task(shift_raw, inv, counts)
    shift_rank_c = _center_within_task(shift_rank, inv, counts)

    rng = np.random.default_rng(boot_seed)
    eligible_groups = [g for g in groups if len(g) >= 3]

    def _correlate_shift(shift_vec: np.ndarray, shift_centered: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for j, fname in enumerate(feature_names):
            col = Xa[:, j]
            col_c = _center_within_task(col, inv, counts)
            pooled_c_rho = exp16a.spearman_rho(shift_centered, col_c)
            rhos: list[float] = []
            for g in eligible_groups:
                r = exp16a.spearman_rho(shift_vec[g], col[g])
                if r is not None:
                    rhos.append(r)
            if rhos:
                arr = np.asarray(rhos, dtype=np.float64)
                mean_rho = float(arr.mean())
                if n_boot > 0 and arr.size > 1:
                    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
                    ci = exp16a._ci95(arr[idx].mean(axis=1))
                else:
                    ci = [mean_rho, mean_rho]
            else:
                mean_rho = None
                ci = [None, None]
            out[fname] = {
                "mean_within_task_spearman_rho": mean_rho,
                "ci95": ci,
                "n_tasks_valid": int(len(rhos)),
                "pooled_within_task_centered_spearman_rho": pooled_c_rho,
            }
        return out

    return {
        "n_tasks_active": int(len(uniq)),
        "n_tasks_ge_3_attempts": int(len(eligible_groups)),
        "shift_raw_minus_qwen": _correlate_shift(shift_raw, shift_raw_c),
        "shift_rank_minus_qwen": _correlate_shift(shift_rank, shift_rank_c),
    }


def compute_univariate_feature_transfer(
    data_by_horizon_split: dict[int, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]],
    feature_names: tuple[str, ...] = FEATURE_NAMES,
    n_boot: int = BOOT_DRAWS,
    boot_seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Signed univariate within-task macro AUROC & cross-agent transfer ranking."""
    eval_order = ("nebius_val", "nebius_test", "harbor_test_4b", "harbor_test_9b")
    by_horizon: dict[str, Any] = {}
    agg_rows: dict[str, dict[str, list[float]]] = {
        fname: {
            "nebius_val": [],
            "nebius_test": [],
            "harbor_test_4b": [],
            "harbor_test_9b": [],
            "oriented_nebius_test": [],
            "oriented_harbor_4b": [],
            "oriented_harbor_9b": [],
            "min_transfer_lift": [],
            "mean_oriented_lift": [],
        }
        for fname in feature_names
    }

    for t in sorted(data_by_horizon_split.keys()):
        per_feat: dict[str, Any] = {}
        # Pre-group tasks per split for fast deterministic bootstrapping
        grouped_cache: dict[str, dict[str, Any]] = {}
        for sp in eval_order:
            if sp not in data_by_horizon_split[t]:
                continue
            tasks, y, X = data_by_horizon_split[t][sp]
            _, inv, groups = exp16a._group_task_indices(tasks)
            n_t = len(groups)
            counts = np.bincount(inv, minlength=n_t).astype(np.float64)
            pos = np.bincount(inv, weights=y, minlength=n_t).astype(np.int64)
            both_idx = np.flatnonzero((pos > 0) & (pos < counts.astype(np.int64)))
            both_groups = [groups[int(ti)] for ti in both_idx]
            n_both = len(both_groups)
            rng = np.random.default_rng(boot_seed)
            boot_both = (
                rng.multinomial(n_both, np.full(n_both, 1.0 / n_both), size=n_boot).astype(np.float64)
                if n_both > 0 and n_boot > 0
                else np.zeros((0, n_both), dtype=np.float64)
            )
            grouped_cache[sp] = {"y": y, "X": X, "both_groups": both_groups, "n_both": n_both, "boot_both": boot_both}

        ranked_t: list[dict[str, Any]] = []
        for j, fname in enumerate(feature_names):
            sp_stats: dict[str, Any] = {}
            for sp in eval_order:
                if sp not in grouped_cache:
                    continue
                gc = grouped_cache[sp]
                y_s = gc["y"]
                col = gc["X"][:, j]
                both_groups = gc["both_groups"]
                n_both = gc["n_both"]
                if n_both == 0:
                    sp_stats[sp] = {"auroc": None, "ci95": [None, None], "n_tasks_both": 0}
                    continue
                aucs = np.empty(n_both, dtype=np.float64)
                for k_i, g in enumerate(both_groups):
                    v = exp16a.roc_auc_tie_safe(y_s[g], col[g])
                    assert v is not None
                    aucs[k_i] = v
                pt = float(aucs.mean())
                ci = (
                    exp16a._ci95((gc["boot_both"] @ aucs) / float(n_both))
                    if gc["boot_both"].shape[0] > 0
                    else [None, None]
                )
                sp_stats[sp] = {"auroc": pt, "ci95": ci, "n_tasks_both": int(n_both)}

            val_auc = (sp_stats.get("nebius_val") or {}).get("auroc")
            nt_auc = (sp_stats.get("nebius_test") or {}).get("auroc")
            h4_auc = (sp_stats.get("harbor_test_4b") or {}).get("auroc")
            h9_auc = (sp_stats.get("harbor_test_9b") or {}).get("auroc")
            sgn = 1.0 if (val_auc is None or val_auc >= 0.5) else -1.0

            o_nt = None if nt_auc is None else sgn * (nt_auc - 0.5)
            o_h4 = None if h4_auc is None else sgn * (h4_auc - 0.5)
            o_h9 = None if h9_auc is None else sgn * (h9_auc - 0.5)
            min_lift = (
                None if (o_nt is None or o_h4 is None or o_h9 is None) else float(min(o_nt, max(o_h4, o_h9)))
            )
            mean_lift = (
                None if (o_nt is None or o_h4 is None or o_h9 is None) else float(np.mean([o_nt, o_h4, o_h9]))
            )

            per_feat[fname] = {
                "val_direction_sign": int(sgn),
                "splits": sp_stats,
                "oriented_lift_nebius_test": o_nt,
                "oriented_lift_harbor_4b": o_h4,
                "oriented_lift_harbor_9b": o_h9,
                "min_transfer_lift": min_lift,
                "mean_oriented_lift": mean_lift,
            }
            ranked_t.append(
                {
                    "feature": fname,
                    "val_direction_sign": int(sgn),
                    "nebius_val": val_auc,
                    "nebius_test": nt_auc,
                    "harbor_test_4b": h4_auc,
                    "harbor_test_9b": h9_auc,
                    "min_transfer_lift": min_lift,
                    "mean_oriented_lift": mean_lift,
                }
            )
            if val_auc is not None:
                agg_rows[fname]["nebius_val"].append(val_auc)
            if nt_auc is not None:
                agg_rows[fname]["nebius_test"].append(nt_auc)
            if h4_auc is not None:
                agg_rows[fname]["harbor_test_4b"].append(h4_auc)
            if h9_auc is not None:
                agg_rows[fname]["harbor_test_9b"].append(h9_auc)
            if o_nt is not None:
                agg_rows[fname]["oriented_nebius_test"].append(o_nt)
            if o_h4 is not None:
                agg_rows[fname]["oriented_harbor_4b"].append(o_h4)
            if o_h9 is not None:
                agg_rows[fname]["oriented_harbor_9b"].append(o_h9)
            if min_lift is not None:
                agg_rows[fname]["min_transfer_lift"].append(min_lift)
            if mean_lift is not None:
                agg_rows[fname]["mean_oriented_lift"].append(mean_lift)

        ranked_t.sort(key=lambda r: (r["min_transfer_lift"] if r["min_transfer_lift"] is not None else -9.0), reverse=True)
        by_horizon[f"t{t}"] = {
            "features": per_feat,
            "top5_by_min_transfer_lift": ranked_t[:5],
        }

    overall: list[dict[str, Any]] = []
    for fname in feature_names:
        ar = agg_rows[fname]
        overall.append(
            {
                "feature": fname,
                "mean_nebius_val_auroc": float(np.mean(ar["nebius_val"])) if ar["nebius_val"] else None,
                "mean_nebius_test_auroc": float(np.mean(ar["nebius_test"])) if ar["nebius_test"] else None,
                "mean_harbor_4b_auroc": float(np.mean(ar["harbor_test_4b"])) if ar["harbor_test_4b"] else None,
                "mean_harbor_9b_auroc": float(np.mean(ar["harbor_test_9b"])) if ar["harbor_test_9b"] else None,
                "mean_oriented_lift_nebius_test": float(np.mean(ar["oriented_nebius_test"])) if ar["oriented_nebius_test"] else None,
                "mean_oriented_lift_harbor_4b": float(np.mean(ar["oriented_harbor_4b"])) if ar["oriented_harbor_4b"] else None,
                "mean_oriented_lift_harbor_9b": float(np.mean(ar["oriented_harbor_9b"])) if ar["oriented_harbor_9b"] else None,
                "mean_min_transfer_lift": float(np.mean(ar["min_transfer_lift"])) if ar["min_transfer_lift"] else None,
                "mean_oriented_lift_all_tests": float(np.mean(ar["mean_oriented_lift"])) if ar["mean_oriented_lift"] else None,
            }
        )
    overall.sort(key=lambda r: (r["mean_min_transfer_lift"] if r["mean_min_transfer_lift"] is not None else -9.0), reverse=True)

    return {
        "feature_names": list(feature_names),
        "n_features": len(feature_names),
        "ranking_metric": "min(sgn*(nebius_test-0.5), max(sgn*(harbor_4b-0.5), sgn*(harbor_9b-0.5))) where sgn = sign(nebius_val-0.5)",
        "by_horizon": by_horizon,
        "overall_mean_across_horizons": overall,
        "top5_overall": overall[:5],
    }


# ---------------------------------------------------------------------------
# Step 1.8 — Automated Pre-Registered Routing Verdict
# ---------------------------------------------------------------------------

def _val_within_task_score(tuning_cell: dict[str, Any], arm: str) -> float:
    node = tuning_cell[arm]
    if "val_within_task_macro_auroc_mean" in node:
        return float(node["val_within_task_macro_auroc_mean"])
    return float(node["val_within_task_macro_auroc"])


def _beats_hybrid(cell_arm: dict[str, Any]) -> bool:
    d_ci = cell_arm["delta_vs_hybrid_jepa"]["within_task_auroc_macro"]["delta_mean_ci95"]
    return d_ci[0] is not None and float(d_ci[0]) > 0.0


def _lifts_harbor_above_chance(cell_arm: dict[str, Any]) -> bool:
    wt = cell_arm["metrics"]["within_task_auroc_macro"]["hybrid_jepa_mean"]
    return wt is not None and float(wt) >= 0.60 and _beats_hybrid(cell_arm)


def compute_exp16b_verdict(
    arm_results: dict[str, dict[str, Any]],
    tuning_logs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute pre-registered exp16b_verdict strictly on 100pct across t in {8, 12, 16}."""
    by_horizon: dict[str, Any] = {}
    any_pure_beats_both = False
    any_complement = False

    for t in PREFIX_TS:
        tk = f"100pct_t{t}"
        t_log = tuning_logs[tk]
        best_pure_arm = max(PURE_ARMS, key=lambda a: _val_within_task_score(t_log, a))

        def _check(arm: str) -> dict[str, bool]:
            nt = arm_results[arm][f"100pct_t{t}_nebius_test"]
            h4 = arm_results[arm][f"100pct_t{t}_harbor_test_4b"]
            h9 = arm_results[arm][f"100pct_t{t}_harbor_test_9b"]
            return {
                "beats_nebius": _beats_hybrid(nt),
                "lifts_harbor_4b": _lifts_harbor_above_chance(h4),
                "lifts_harbor_9b": _lifts_harbor_above_chance(h9),
                "lifts_harbor_either": _lifts_harbor_above_chance(h4) or _lifts_harbor_above_chance(h9),
            }

        best_chk = _check(best_pure_arm)
        pure_beats_nebius_t = best_chk["beats_nebius"]
        pure_lifts_harbor_t = best_chk["lifts_harbor_either"]

        all_pure_chks = {a: _check(a) for a in PURE_ARMS}
        any_pure_beats_nebius_t = any(v["beats_nebius"] for v in all_pure_chks.values())
        any_pure_lifts_harbor_t = any(v["lifts_harbor_either"] for v in all_pure_chks.values())

        fusion_chks = {a: _check(a) for a in FUSION_ARMS}
        fusion_beats_nebius_t = any(v["beats_nebius"] for v in fusion_chks.values())
        fusion_lifts_harbor_t = any(v["lifts_harbor_either"] for v in fusion_chks.values())

        if pure_beats_nebius_t and pure_lifts_harbor_t:
            any_pure_beats_both = True
            h_verdict = "BEHAVIORAL_BEATS_V3_CROSS_AGENT"
        elif fusion_beats_nebius_t or fusion_lifts_harbor_t or pure_beats_nebius_t or pure_lifts_harbor_t:
            any_complement = True
            h_verdict = "BEHAVIORAL_COMPLEMENTS_V3"
        else:
            h_verdict = "BEHAVIORAL_SUB_V3_OR_CHANCE"

        by_horizon[f"t{t}"] = {
            "best_pure_arm_by_nebius_val": best_pure_arm,
            "best_pure_val_within_task_macro_auroc": _val_within_task_score(t_log, best_pure_arm),
            "best_pure_checks": best_chk,
            "pure_beats_nebius_t": bool(pure_beats_nebius_t),
            "pure_lifts_harbor_t": bool(pure_lifts_harbor_t),
            "any_pure_beats_nebius_t": bool(any_pure_beats_nebius_t),
            "any_pure_lifts_harbor_t": bool(any_pure_lifts_harbor_t),
            "all_pure_checks": all_pure_chks,
            "fusion_beats_nebius_t": bool(fusion_beats_nebius_t),
            "fusion_lifts_harbor_t": bool(fusion_lifts_harbor_t),
            "fusion_checks": fusion_chks,
            "horizon_verdict": h_verdict,
        }

    if any_pure_beats_both:
        verdict = "BEHAVIORAL_BEATS_V3_CROSS_AGENT"
        rec = (
            "Pure prefix behavioral features beat v3.0.0 Hybrid JEPA on nebius_test AND "
            "lift Harbor 4B or 9B >= 0.60 within-task AUROC (CI_lo > 0). Use behavioral "
            "arms as the non-neural bar for Exp16C0."
        )
    elif any_complement:
        verdict = "BEHAVIORAL_COMPLEMENTS_V3"
        rec = (
            "Behavioral features either beat v3.0.0 on a subset of splits or significantly "
            "improve within-task AUROC under zero-tuning rank fusion with v3.0.0. "
            "Include behavioral auxiliary targets in Exp16C."
        )
    else:
        verdict = "BEHAVIORAL_SUB_V3_OR_CHANCE"
        rec = (
            "Surface behavioral counters alone and in zero-tuning rank fusion fail to "
            "clear v3.0.0 or remain near chance (< 0.60) on Harbor. Semantic "
            "action-consequence dynamics (Exp16C0) are required."
        )

    low_label_readout: dict[str, Any] = {}
    for b in ("25pct", "10pct"):
        low_label_readout[b] = {}
        for t in PREFIX_TS:
            tk = f"{b}_t{t}"
            best_pure_arm = max(PURE_ARMS, key=lambda a: _val_within_task_score(tuning_logs[tk], a))
            low_label_readout[b][f"t{t}"] = {
                "best_pure_arm_by_nebius_val": best_pure_arm,
                "nebius_test_wt_macro": arm_results[best_pure_arm][f"{tk}_nebius_test"]["metrics"]["within_task_auroc_macro"]["hybrid_jepa_mean"],
                "harbor_4b_wt_macro": arm_results[best_pure_arm][f"{tk}_harbor_test_4b"]["metrics"]["within_task_auroc_macro"]["hybrid_jepa_mean"],
                "harbor_9b_wt_macro": arm_results[best_pure_arm][f"{tk}_harbor_test_9b"]["metrics"]["within_task_auroc_macro"]["hybrid_jepa_mean"],
            }

    return {
        "exp16b_verdict": verdict,
        "selection_rule": "Best pure arm chosen strictly by nebius_val within-task macro AUROC (zero test peeking)",
        "primary_budget": "100pct",
        "by_horizon": by_horizon,
        "low_label_readout": low_label_readout,
        "next_action_recommendation": rec,
    }


# ---------------------------------------------------------------------------
# Feature Extraction from Parquet & Main Experiment Runner (Lazy Pandas)
# ---------------------------------------------------------------------------

def _extract_all_features_from_parquet(
    pack_dir: Path,
) -> tuple[
    dict[int, dict[str, np.ndarray]],
    dict[int, dict[str, dict[str, int]]],
    dict[int, dict[str, Any]],
    dict[str, float],
    dict[str, int],
]:
    """Read trajectory_prefixes.parquet once, parse steps 1..16 causally, align to t8/t12/t16."""
    import pandas as pd

    t0 = time.time()
    traj_cols = [
        "split",
        "instance_id",
        "attempt_id",
        "target",
        "reward_null",
        "total_steps",
        "n_stored_steps",
        "step_idx",
        "tool_or_cmd_type",
        "touched_files",
        "error_sig",
        "test_run_signal",
        "diff_churn_so_far",
        "obs_snippet_512c",
        "action_snippet_256c",
    ]
    df = pd.read_parquet(pack_dir / "data" / "trajectory_prefixes.parquet", columns=traj_cols)
    df = df[~df["reward_null"].astype(bool)].reset_index(drop=True)

    steps_map = dict(zip(df["attempt_id"].astype(str).tolist(), df["total_steps"].astype(float).tolist()))
    n_tasks_total_by_split = {
        sp: int(df.loc[df["split"].astype(str) == sp, "instance_id"].astype(str).nunique())
        for sp in EVAL_SPLITS
    }

    # Pre-allocate lookup dict: attempt_id -> feature matrix row for t in {8, 12, 16}
    feat_lookup: dict[int, dict[str, np.ndarray]] = {t: {} for t in PREFIX_TS}
    tc_counts_hs: dict[int, dict[str, dict[str, int]]] = {
        t: {sp: {cls: 0 for cls in TOOL_CLASSES} for sp in ALL_SPLITS} for t in PREFIX_TS
    }

    splits_col = df["split"].astype(str).tolist()
    aids_col = df["attempt_id"].astype(str).tolist()
    tot_col = df["total_steps"].to_numpy(dtype=np.int64)
    nst_col = df["n_stored_steps"].to_numpy(dtype=np.int64)
    sidx_col = df["step_idx"].tolist()
    tool_col = df["tool_or_cmd_type"].tolist()
    tfile_col = df["touched_files"].tolist()
    esig_col = df["error_sig"].tolist()
    tsig_col = df["test_run_signal"].tolist()
    churn_col = df["diff_churn_so_far"].tolist()
    obs_col = df["obs_snippet_512c"].tolist()
    act_col = df["action_snippet_256c"].tolist()

    n_all = len(df)
    for row_i in range(n_all):
        tot_s = int(tot_col[row_i])
        n_st = int(nst_col[row_i])
        if tot_s < 8 or n_st < 8:
            continue
        sp = splits_col[row_i]
        aid = aids_col[row_i]
        max_h = 16 if (tot_s >= 16 and n_st >= 16) else (12 if (tot_s >= 12 and n_st >= 12) else 8)

        s_idxs = sidx_col[row_i]
        tools = tool_col[row_i]
        tfiles = tfile_col[row_i]
        esigs = esig_col[row_i]
        tsigs = tsig_col[row_i]
        churns = churn_col[row_i]
        obss = obs_col[row_i]
        acts = act_col[row_i]

        # Strictly causal prefix parse up to max_h
        parsed_max: list[dict[str, Any]] = []
        prev_raw = 0
        for k in range(len(s_idxs)):
            if int(s_idxs[k]) > max_h:
                break
            cur_raw = int(churns[k])
            parsed_max.append(
                _parse_canonical_fields(
                    tool_or_cmd_type=str(tools[k] or ""),
                    touched_files=tfiles[k],
                    error_sig=str(esigs[k] or ""),
                    test_run_signal=str(tsigs[k] or ""),
                    diff_churn_so_far=cur_raw,
                    obs_snippet=str(obss[k] or ""),
                    action_snippet=str(acts[k] or ""),
                    prev_raw_churn=prev_raw,
                )
            )
            prev_raw = cur_raw
            if len(parsed_max) == max_h:
                break

        for t in PREFIX_TS:
            if tot_s >= t and n_st >= t:
                if len(parsed_max) < t:
                    raise AssertionError(f"Expected >= {t} parsed steps for {aid}, got {len(parsed_max)}")
                p_slice = parsed_max[:t]
                fdict = _extract_features_from_parsed(p_slice, t)
                feat_lookup[t][aid] = np.array([fdict[name] for name in FEATURE_NAMES], dtype=np.float64)
                tc_bucket = tc_counts_hs[t][sp]
                for p in p_slice:
                    tc_bucket[p["tool_class"]] += 1

    print(f"[extract] parsed {n_all} trajectories in {time.time() - t0:.1f}s", flush=True)

    # Align strictly to trajectory_prefix_t{t}.parquet row order per (t, split)
    features_by_hs: dict[int, dict[str, np.ndarray]] = {t: {} for t in PREFIX_TS}
    meta_by_hs: dict[int, dict[str, Any]] = {t: {} for t in PREFIX_TS}
    for t in PREFIX_TS:
        dfp = pd.read_parquet(
            pack_dir / "data" / f"trajectory_prefix_t{t}.parquet",
            columns=["split", "instance_id", "attempt_id", "target", "reward_null", "prefix_len", "total_steps"],
        )
        dfp = dfp[~dfp["reward_null"].astype(bool)].reset_index(drop=True)
        for sp in ALL_SPLITS:
            sub = dfp[dfp["split"].astype(str) == sp].reset_index(drop=True)
            aids = sub["attempt_id"].astype(str).to_numpy()
            tasks = sub["instance_id"].astype(str).to_numpy()
            y = sub["target"].to_numpy(dtype=np.int64)
            pl = sub["prefix_len"].to_numpy(dtype=np.int64)
            ts = sub["total_steps"].to_numpy(dtype=np.float64)
            if not np.all(pl == t):
                raise AssertionError(f"prefix_len != {t} in trajectory_prefix_t{t} {sp}")
            if not np.all(ts >= float(t)):
                raise AssertionError(f"total_steps < {t} in trajectory_prefix_t{t} {sp}")
            X = np.empty((len(aids), N_FEATURES), dtype=np.float64)
            for i, aid in enumerate(aids):
                vec = feat_lookup[t].get(aid)
                if vec is None:
                    raise AssertionError(f"Missing extracted features for t={t} split={sp} attempt_id={aid}")
                X[i] = vec
            features_by_hs[t][sp] = X
            meta_by_hs[t][sp] = {
                "attempt_id": aids,
                "instance_id": tasks,
                "target": y,
                "prefix_len": pl,
                "total_steps": ts,
            }
        # Free raw lookup once aligned
        feat_lookup[t].clear()

    return features_by_hs, tc_counts_hs, meta_by_hs, steps_map, n_tasks_total_by_split


def _compact_arm_cell(
    eval_vs_raw: dict[str, Any],
    delta_vs_hyb: dict[str, Any],
    pruning_vs_raw: dict[str, Any],
    pruning_vs_hyb: dict[str, Any],
    global_abort_block: dict[str, Any],
) -> dict[str, Any]:
    return {
        "metrics": {
            "denominators": eval_vs_raw["denominators"],
            "within_task_auroc_macro": eval_vs_raw["within_task_auroc_macro"],
            "within_task_auroc_attempt_weighted": eval_vs_raw["within_task_auroc_attempt_weighted"],
            "pairwise_concordance_micro": eval_vs_raw["pairwise_concordance_micro"],
            "decomposition_all_active": eval_vs_raw["decomposition_all_active"],
            "topk_both_label": eval_vs_raw["topk_both_label"],
            "per_task_pruning_at_90pct_recall": pruning_vs_raw["at_recall"]["recall_90pct"],
            "per_task_pruning_at_80pct_recall": pruning_vs_raw["at_recall"]["recall_80pct"],
            "per_task_pruning_at_95pct_recall": pruning_vs_raw["at_recall"]["recall_95pct"],
        },
        "delta_vs_raw_qwen": {
            "within_task_auroc_macro": {
                "delta_mean": eval_vs_raw["within_task_auroc_macro"]["delta_mean"],
                "delta_mean_ci95": eval_vs_raw["within_task_auroc_macro"]["delta_mean_ci95"],
            },
            "within_task_auroc_attempt_weighted": {
                "delta_mean": eval_vs_raw["within_task_auroc_attempt_weighted"]["delta_mean"],
                "delta_mean_ci95": eval_vs_raw["within_task_auroc_attempt_weighted"]["delta_mean_ci95"],
            },
            "pairwise_concordance_micro": {
                "delta_mean": eval_vs_raw["pairwise_concordance_micro"]["delta_mean"],
                "delta_mean_ci95": eval_vs_raw["pairwise_concordance_micro"]["delta_mean_ci95"],
            },
            "pooled_auroc": {
                "delta_mean": eval_vs_raw["decomposition_all_active"]["pooled_auroc"]["delta_mean"],
                "delta_mean_ci95": eval_vs_raw["decomposition_all_active"]["pooled_auroc"]["delta_mean_ci95"],
            },
            "between_task_prior_pooled_auroc": {
                "delta_mean": eval_vs_raw["decomposition_all_active"]["between_task_prior_pooled_auroc"]["delta_mean"],
                "delta_mean_ci95": eval_vs_raw["decomposition_all_active"]["between_task_prior_pooled_auroc"]["delta_mean_ci95"],
            },
            "centered_within_task_pooled_auroc": {
                "delta_mean": eval_vs_raw["decomposition_all_active"]["centered_within_task_pooled_auroc"]["delta_mean"],
                "delta_mean_ci95": eval_vs_raw["decomposition_all_active"]["centered_within_task_pooled_auroc"]["delta_mean_ci95"],
            },
            "per_task_pruning_90pct": {
                "delta_mean_pp": pruning_vs_raw["at_recall"]["recall_90pct"]["delta_mean_pp"],
                "delta_mean_ci95": pruning_vs_raw["at_recall"]["recall_90pct"]["delta_mean_ci95"],
            },
        },
        "delta_vs_hybrid_jepa": {
            **delta_vs_hyb,
            "per_task_pruning_90pct": pruning_vs_hyb,
        },
        "global_early_abort_val_calibrated": global_abort_block,
    }


def run_exp16b(
    pack_dir: Path,
    paired_dir: Path,
    exp15c_full_json: Path,
    out_json: Path,
    n_boot: int = BOOT_DRAWS,
    boot_seed: int = BOOT_SEED,
) -> dict[str, Any]:
    t_start = time.time()

    # Load frozen v3.0.0 artifact manifests & label masks
    manifest = json.loads((REPO_ROOT / "results" / "v3.0.0-artifacts.json").read_text(encoding="utf-8"))["files"]
    paired_ref = json.loads((REPO_ROOT / "results" / "replay" / "paired.json").read_text(encoding="utf-8"))
    label_masks = json.loads((pack_dir / "data" / "label_masks_train.json").read_text(encoding="utf-8"))
    mask_sets = {
        "10pct": set(label_masks["instance_ids_10pct"]),
        "25pct": set(label_masks["instance_ids_25pct"]),
        "100pct": None,
    }

    exp15c_sha = exp16a.sha256_file(exp15c_full_json)
    if exp15c_sha != EXPECTED_EXP15C_FULL_SHA256:
        raise RuntimeError(f"exp15c full JSON SHA256 mismatch: {exp15c_sha} != {EXPECTED_EXP15C_FULL_SHA256}")
    exp15c_full = json.loads(exp15c_full_json.read_text(encoding="utf-8"))
    v3_val_taus, _ = exp16a._extract_exp15c_taus(exp15c_full)

    # Step 1 & 2: Extract canonical prefix behavioral features
    features_by_hs, tc_counts_hs, meta_by_hs, steps_map, n_tasks_total_by_split = (
        _extract_all_features_from_parquet(pack_dir)
    )

    # Step 1.3: Cross-scaffold coverage audit
    coverage_audit = compute_feature_coverage_audit(features_by_hs, tc_counts_hs, FEATURE_NAMES)
    print(f"[audit] cross-scaffold blind spots flagged: {coverage_audit['n_total_blind_spots']}", flush=True)

    # Verify all 27 frozen v3.0.0 .npz files & align strictly
    v3_preds: dict[str, dict[str, np.ndarray]] = {}
    max_parity_diff = 0.0
    for budget in BUDGETS:
        for t in PREFIX_TS:
            for sp in EVAL_SPLITS:
                key = f"{budget}_t{t}_{sp}"
                npz_path = paired_dir / f"{key}.npz"
                if not npz_path.is_file():
                    raise FileNotFoundError(f"Missing frozen v3.0.0 prediction file: {npz_path}")
                expected_sha = manifest[f"outputs/paired_recovery_v3/{key}.npz"]
                actual_sha = exp16a.sha256_file(npz_path)
                if actual_sha != expected_sha:
                    raise RuntimeError(f"SHA256 mismatch for {key}.npz: {actual_sha} != {expected_sha}")
                with np.load(npz_path, allow_pickle=False) as arrays:
                    tasks = arrays["tasks"].astype(str)
                    y = arrays["y"].astype(np.int64)
                    raw = arrays["raw"].astype(np.float64)
                    hyb = arrays["hybrid"].astype(np.float64)

                meta = meta_by_hs[t][sp]
                if not np.array_equal(tasks, meta["instance_id"]):
                    raise AssertionError(f"instance_id mismatch in {key}")
                if not np.array_equal(y, meta["target"]):
                    raise AssertionError(f"target mismatch in {key}")
                ts_full = np.array([steps_map[a] for a in meta["attempt_id"]], dtype=np.float64)
                if not np.array_equal(meta["total_steps"], ts_full):
                    raise AssertionError(f"total_steps mismatch vs full parquet in {key}")
                if hyb.shape != (len(SEEDS), len(y)):
                    raise AssertionError(f"Unexpected hybrid shape {hyb.shape} in {key}")
                if not (np.isfinite(raw).all() and np.isfinite(hyb).all()):
                    raise AssertionError(f"Non-finite v3.0.0 scores in {key}")

                ref = paired_ref["cells"][key]
                r_auc = exp16a.roc_auc_tie_safe(y, raw)
                h_aucs = [exp16a.roc_auc_tie_safe(y, hyb[s]) for s in range(len(SEEDS))]
                assert r_auc is not None and all(h is not None for h in h_aucs)
                cd = max(abs(r_auc - float(ref["raw"])), *(abs(float(h) - float(r)) for h, r in zip(h_aucs, ref["hybrid"])))
                max_parity_diff = max(max_parity_diff, cd)
                if cd > PARITY_TOL:
                    raise AssertionError(f"Parity diff {cd} > {PARITY_TOL} in {key}")

                v3_preds[key] = {"raw": raw, "hybrid": hyb}

    print(f"[preflight] 27/27 v3.0.0 .npz verified | max parity diff={max_parity_diff:.3e}", flush=True)

    # Step 3 & 4: Fit models, build zero-tuning rank fusion, evaluate parity
    v3_baseline_results: dict[str, Any] = {}
    arm_results: dict[str, dict[str, Any]] = {arm: {} for arm in ALL_EVAL_ARMS}
    sensitivity_lr_pooled: dict[str, Any] = {}
    tuning_logs: dict[str, Any] = {}
    redundancy_results: dict[str, Any] = {}

    for t in PREFIX_TS:
        tr_meta = meta_by_hs[t]["nebius_train"]
        va_meta = meta_by_hs[t]["nebius_val"]
        X_tr_all = features_by_hs[t]["nebius_train"]
        X_va = features_by_hs[t]["nebius_val"]
        X_ev_map = {sp: features_by_hs[t][sp] for sp in EVAL_SPLITS}

        # Step 4.2: Explainability / redundancy diagnostic at 100pct
        for sp in EVAL_SPLITS:
            rkey = f"100pct_t{t}_{sp}"
            redundancy_results[rkey] = compute_hybrid_shift_redundancy(
                meta_by_hs[t][sp]["instance_id"],
                v3_preds[rkey]["raw"],
                v3_preds[rkey]["hybrid"],
                X_ev_map[sp],
                FEATURE_NAMES,
                n_boot=n_boot,
                boot_seed=boot_seed,
            )

        for budget in BUDGETS:
            t_b0 = time.time()
            tk = f"{budget}_t{t}"
            mset = mask_sets[budget]
            if mset is None:
                tr_mask = np.ones(len(tr_meta["instance_id"]), dtype=bool)
            else:
                tr_mask = np.array([iid in mset for iid in tr_meta["instance_id"]], dtype=bool)

            eval_preds, val_preds, t_log = _fit_behavioral_arms_cell(
                X_tr_all[tr_mask],
                tr_meta["target"][tr_mask],
                tr_meta["instance_id"][tr_mask],
                X_va,
                va_meta["target"],
                va_meta["instance_id"],
                X_ev_map,
            )
            t_log["n_train_rows"] = int(tr_mask.sum())
            t_log["n_train_tasks"] = int(len(np.unique(tr_meta["instance_id"][tr_mask])))
            t_log["n_val_rows"] = int(len(va_meta["target"]))
            tuning_logs[tk] = t_log
            print(
                f"[fit] {tk} ({time.time() - t_b0:.1f}s) val wt_macro: "
                f"lr_pool={t_log['behav_lr_pooled']['val_within_task_macro_auroc']:.4f} "
                f"lr_pair={t_log['behav_lr_pairwise']['val_within_task_macro_auroc']:.4f} "
                f"gbdt={t_log['behav_gbdt_pooled']['val_within_task_macro_auroc_mean']:.4f}",
                flush=True,
            )

            # Evaluate each split
            for sp in EVAL_SPLITS:
                key = f"{tk}_{sp}"
                emeta = meta_by_hs[t][sp]
                t_act = emeta["instance_id"]
                y_act = emeta["target"]
                ts_act = emeta["total_steps"]
                rem_act = np.maximum(0.0, ts_act - float(t))
                raw_act = v3_preds[key]["raw"]
                hyb_act = v3_preds[key]["hybrid"]
                ks = (1, 2, 4, 8) if sp.startswith("harbor_") else (1, 2, 4)

                # Reference v3.0.0 cell
                v3_cell = exp16a.evaluate_within_task_cell(
                    t_act, y_act, rem_act, raw_act, hyb_act,
                    n_tasks_total=n_tasks_total_by_split[sp],
                    ks=ks, n_boot=n_boot, boot_seed=boot_seed, seeds=SEEDS,
                )
                v3_pr = exp16a.evaluate_per_task_pruning(
                    t_act, y_act, ts_act, t, raw_act, hyb_act,
                    ks=ks, recall_targets=RECALL_TARGETS,
                    n_boot=n_boot, boot_seed=boot_seed, seeds=SEEDS,
                )
                v3_gl = (
                    exp16a.evaluate_global_early_abort_with_frozen_tau(
                        t_act, y_act, ts_act, t, raw_act, hyb_act,
                        raw_taus=v3_val_taus[tk]["raw"],
                        hyb_taus_per_seed=v3_val_taus[tk]["hybrid_per_seed"],
                        recall_targets=RECALL_TARGETS,
                        n_boot=n_boot, boot_seed=boot_seed, seeds=SEEDS,
                    )
                    if tk in v3_val_taus
                    else {"status": "val_thresholds_unavailable_in_v3_exp15c"}
                )
                v3_baseline_results[key] = {
                    "denominators": v3_cell["denominators"],
                    "within_task_auroc_macro": v3_cell["within_task_auroc_macro"],
                    "within_task_auroc_attempt_weighted": v3_cell["within_task_auroc_attempt_weighted"],
                    "pairwise_concordance_micro": v3_cell["pairwise_concordance_micro"],
                    "decomposition_all_active": v3_cell["decomposition_all_active"],
                    "topk_both_label": v3_cell["topk_both_label"],
                    "per_task_pruning_at_90pct_recall": v3_pr["at_recall"]["recall_90pct"],
                    "global_early_abort_at_90pct_recall": (
                        v3_gl["at_recall_interpolated"]["recall_90pct"]
                        if "at_recall_interpolated" in v3_gl
                        else None
                    ),
                }

                # Sensitivity arm: behav_lr_pooled tuned by nebius_val pooled AUROC (point estimates only)
                sens_s = eval_preds["behav_lr_pooled_by_pooled_val"][sp]
                sens_cell = evaluate_arm_vs_raw_exact(
                    t_act, y_act, rem_act, raw_act, sens_s,
                    n_tasks_total=n_tasks_total_by_split[sp],
                    ks=ks, n_boot=0, boot_seed=boot_seed, seeds=[42],
                )
                sensitivity_lr_pooled[key] = {
                    "within_task_auroc_macro": sens_cell["within_task_auroc_macro"]["hybrid_jepa_mean"],
                    "pooled_auroc": sens_cell["decomposition_all_active"]["pooled_auroc"]["hybrid_jepa_mean"],
                    "between_task_prior_pooled_auroc": sens_cell["decomposition_all_active"]["between_task_prior_pooled_auroc"]["hybrid_jepa_mean"],
                    "centered_within_task_pooled_auroc": sens_cell["decomposition_all_active"]["centered_within_task_pooled_auroc"]["hybrid_jepa_mean"],
                }

                # Construct zero-tuning rank-fusion scores
                fusion_scores = {
                    "rank_fusion_qwen_plus_behav_pairwise": rank_fusion_within_task(
                        t_act, raw_act, eval_preds["behav_lr_pairwise"][sp]
                    ),
                    "rank_fusion_qwen_plus_behav_gbdt": rank_fusion_within_task(
                        t_act, raw_act, eval_preds["behav_gbdt_pooled"][sp]
                    ),
                    "rank_fusion_hybrid_plus_behav_pairwise": rank_fusion_within_task(
                        t_act, hyb_act, eval_preds["behav_lr_pairwise"][sp]
                    ),
                    "rank_fusion_hybrid_plus_behav_gbdt": rank_fusion_within_task(
                        t_act, hyb_act, eval_preds["behav_gbdt_pooled"][sp]
                    ),
                }

                for arm in ALL_EVAL_ARMS:
                    is_pure = arm in PURE_ARMS
                    arm_scores = _as_2d(eval_preds[arm][sp] if is_pure else fusion_scores[arm])
                    seed_labels = SEEDS if arm_scores.shape[0] == len(SEEDS) else [42]

                    ev_raw = evaluate_arm_vs_raw_exact(
                        t_act, y_act, rem_act, raw_act, arm_scores,
                        n_tasks_total=n_tasks_total_by_split[sp],
                        ks=ks, n_boot=n_boot, boot_seed=boot_seed, seeds=seed_labels,
                    )
                    pr_raw = exp16a.evaluate_per_task_pruning(
                        t_act, y_act, ts_act, t, raw_act, arm_scores,
                        ks=ks, recall_targets=RECALL_TARGETS,
                        n_boot=n_boot, boot_seed=boot_seed, seeds=seed_labels,
                    )
                    d_hyb = compute_paired_delta_vs_multiseed_baseline(
                        t_act, y_act, rem_act, arm_scores, hyb_act,
                        ks=ks, n_boot=n_boot, boot_seed=boot_seed,
                    )
                    pr_hyb = compute_paired_pruning_delta_vs_multiseed(
                        t_act, y_act, ts_act, t, arm_scores, hyb_act,
                        target_recall=0.90, n_boot=n_boot, boot_seed=boot_seed,
                    )

                    if is_pure:
                        val_s_2d = _as_2d(val_preds[arm])
                        arm_taus = [
                            {
                                f"q{int(round(q * 100)):02d}": float(np.quantile(val_s_2d[s_i], q))
                                for q in ABORT_QUANTILES
                            }
                            for s_i in range(val_s_2d.shape[0])
                        ]
                        if tk in v3_val_taus:
                            gl_eval = exp16a.evaluate_global_early_abort_with_frozen_tau(
                                t_act, y_act, ts_act, t, raw_act, arm_scores,
                                raw_taus=v3_val_taus[tk]["raw"],
                                hyb_taus_per_seed=arm_taus,
                                recall_targets=RECALL_TARGETS,
                                n_boot=n_boot, boot_seed=boot_seed, seeds=seed_labels,
                            )
                            gl_vs_hyb = compute_paired_global_abort_delta_vs_multiseed(
                                t_act, y_act, ts_act, t,
                                arm_scores, arm_taus,
                                hyb_act, v3_val_taus[tk]["hybrid_per_seed"],
                                target_recall=0.90, n_boot=n_boot, boot_seed=boot_seed,
                            )
                            gl_block = {
                                "status": "ok",
                                "at_recall_interpolated": gl_eval["at_recall_interpolated"],
                                "delta_vs_hybrid_jepa_90pct": gl_vs_hyb,
                            }
                        else:
                            gl_own = exp16a.evaluate_global_early_abort_with_frozen_tau(
                                t_act, y_act, ts_act, t, arm_scores[0], arm_scores,
                                raw_taus=arm_taus[0],
                                hyb_taus_per_seed=arm_taus,
                                recall_targets=RECALL_TARGETS,
                                n_boot=n_boot, boot_seed=boot_seed, seeds=seed_labels,
                            )
                            gl_block = {
                                "status": "arm_only_v3_val_thresholds_unavailable_25pct",
                                "at_recall_interpolated": {
                                    rk: {
                                        "target_recall_pct": node["target_recall_pct"],
                                        "arm_mean_remaining_steps_saved_pct": node["hybrid_jepa_mean_remaining_steps_saved_pct"],
                                        "arm_mean_ci95": node["hybrid_jepa_mean_ci95"],
                                    }
                                    for rk, node in gl_own["at_recall_interpolated"].items()
                                },
                                "delta_vs_hybrid_jepa_90pct": None,
                            }
                    else:
                        gl_block = {
                            "status": "not_applicable_no_v3_val_predictions",
                            "note": "Zero-tuning rank fusion requires frozen v3.0.0 nebius_val predictions for global threshold calibration.",
                        }

                    arm_results[arm][key] = _compact_arm_cell(ev_raw, d_hyb, pr_raw, pr_hyb, gl_block)
            print(f"[eval] {tk} complete ({time.time() - t_b0:.1f}s total for {tk})", flush=True)

    # Step 4.2: Per-feature univariate cross-agent transfer table
    uni_input = {
        t: {
            sp: (meta_by_hs[t][sp]["instance_id"], meta_by_hs[t][sp]["target"], features_by_hs[t][sp])
            for sp in ("nebius_val", "nebius_test", "harbor_test_4b", "harbor_test_9b")
        }
        for t in PREFIX_TS
    }
    univariate_transfer = compute_univariate_feature_transfer(
        uni_input, FEATURE_NAMES, n_boot=n_boot, boot_seed=boot_seed
    )

    # Step 5: Automated pre-registered routing verdict
    verdict_info = compute_exp16b_verdict(arm_results, tuning_logs)

    report: dict[str, Any] = {
        "artifact": "exp16b_behavioral_features_results.json",
        "experiment": "Exp16-B-Behavioral-Features-Control",
        "execution": {
            "cpu_only": True,
            "zero_gpu_training": True,
            "zero_llm_reextraction": True,
            "strict_prefix_causality": True,
            "zero_test_leakage": True,
            "seeds": SEEDS,
            "n_boot": int(n_boot),
            "boot_seed": int(boot_seed),
            "horizons": list(PREFIX_TS),
            "budgets": list(BUDGETS),
            "splits": list(EVAL_SPLITS),
            "recall_targets_pct": [int(round(r * 100)) for r in RECALL_TARGETS],
            "elapsed_sec": round(time.time() - t_start, 2),
        },
        "preflight_audit": {
            "n_v3_npz_verified": 27,
            "all_sha256_verified": True,
            "all_alignment_verified": True,
            "max_abs_parity_diff_vs_paired_json": float(max_parity_diff),
            "exp15c_full_json_sha256": exp15c_sha,
            "feature_names": list(FEATURE_NAMES),
            "n_features": N_FEATURES,
            "abort_quantiles": list(ABORT_QUANTILES),
            "lr_c_grid": list(LR_CS),
            "gbdt_grid_size": len(GBDT_GRID),
        },
        "cross_scaffold_coverage_audit": coverage_audit,
        "tuning_logs": tuning_logs,
        "v3_baseline_results": v3_baseline_results,
        "arm_results": arm_results,
        "sensitivity_behav_lr_pooled_by_pooled_val": sensitivity_lr_pooled,
        "hybrid_shift_redundancy_100pct": redundancy_results,
        "univariate_feature_transfer": univariate_transfer,
        "exp16b_verdict": verdict_info["exp16b_verdict"],
        "verdict_details": verdict_info,
    }
    exp16a._write_json_atomic(out_json, report)
    return report


# ---------------------------------------------------------------------------
# Scoreboard Printing
# ---------------------------------------------------------------------------

def _fmt(v: float | None, digits: int = 4) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def _fmt_s(v: float | None, digits: int = 4) -> str:
    return "n/a" if v is None else f"{v:+.{digits}f}"


def _fmt_ci(ci: list[float | None], digits: int = 4) -> str:
    if not ci or ci[0] is None or ci[1] is None:
        return "[n/a, n/a]"
    return f"[{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]"


def print_scoreboards(report: dict[str, Any]) -> None:
    print("\n=== EXP16B PRE-FLIGHT & CROSS-SCAFFOLD COVERAGE AUDIT ===")
    pf = report["preflight_audit"]
    cov = report["cross_scaffold_coverage_audit"]
    print(
        f"v3.0.0 .npz verified: {pf['n_v3_npz_verified']}/27 | "
        f"max parity diff: {pf['max_abs_parity_diff_vs_paired_json']:.3e} | "
        f"features: {pf['n_features']} | blind spots flagged: {cov['n_total_blind_spots']}"
    )
    if cov["blind_spots_all"]:
        print("Blind spots (nebius_train nz>=0.05 & harbor nz<0.01 or vice versa):")
        for bs in cov["blind_spots_all"][:20]:
            print(
                f"  {bs['horizon']} {bs['feature']} ({bs['harbor_split']}): "
                f"neb_tr={bs['nebius_train_nz_rate']:.3f} vs harbor={bs['harbor_nz_rate']:.3f} [{bs['direction']}]"
            )
    else:
        print("Zero cross-scaffold blind spots flagged.")

    for t in (16,):
        print(f"\nCanonical tool_class distribution at t={t}:")
        for sp in ALL_SPLITS:
            tcf = cov["by_horizon"][f"t{t}"]["splits"][sp]["tool_class_frac"]
            print(
                f"  {sp:15s}: read={tcf['read_search']:.3f} edit={tcf['edit']:.3f} "
                f"test={tcf['test_verify']:.3f} other={tcf['shell_other']:.3f}"
            )

    for sp in ("nebius_test", "harbor_test_4b", "harbor_test_9b"):
        tag = "PRIMARY" if sp == "nebius_test" else "EXPLORATORY"
        print(f"\n=== {tag}: {sp} (100pct) — WITHIN-TASK MACRO AUROC & DELTAS ===")
        print(f"{'t':>3s} {'arm':38s} {'pool':6s} {'bet':6s} {'cen':6s} {'wt_mac':6s} {'wt_att':6s} {'mic':6s} {'d_vs_H [95% CI]':24s} {'P@1':5s} {'P@2':5s} {'P@4':5s} {'prn90%':7s}")
        for t in PREFIX_TS:
            key = f"100pct_t{t}_{sp}"
            vb = report["v3_baseline_results"][key]
            for label, src in (("v3_raw_qwen", "raw_qwen"), ("v3_hybrid_jepa", "hybrid_jepa_mean")):
                tk = vb["topk_both_label"]["by_k"]
                pr = vb["per_task_pruning_at_90pct_recall"]
                pv = pr["raw_qwen_remaining_steps_saved_pct"] if src == "raw_qwen" else pr["hybrid_jepa_mean_remaining_steps_saved_pct"]
                print(
                    f"{t:3d} {label:38s} "
                    f"{_fmt(vb['decomposition_all_active']['pooled_auroc'][src], 4):6s} "
                    f"{_fmt(vb['decomposition_all_active']['between_task_prior_pooled_auroc'][src], 4):6s} "
                    f"{_fmt(vb['decomposition_all_active']['centered_within_task_pooled_auroc'][src], 4):6s} "
                    f"{_fmt(vb['within_task_auroc_macro'][src], 4):6s} "
                    f"{_fmt(vb['within_task_auroc_attempt_weighted'][src], 4):6s} "
                    f"{_fmt(vb['pairwise_concordance_micro'][src], 4):6s} "
                    f"{'—':24s} "
                    f"{_fmt(tk['k1']['pass_at_k'][src], 3):5s} "
                    f"{_fmt(tk['k2']['pass_at_k'][src], 3):5s} "
                    f"{_fmt(tk['k4']['pass_at_k'][src], 3):5s} "
                    f"{_fmt(pv, 2):6s}%"
                )
            for arm in ALL_EVAL_ARMS:
                ac = report["arm_results"][arm][key]
                m = ac["metrics"]
                dh = ac["delta_vs_hybrid_jepa"]["within_task_auroc_macro"]
                tk = m["topk_both_label"]["by_k"]
                pv = m["per_task_pruning_at_90pct_recall"]["hybrid_jepa_mean_remaining_steps_saved_pct"]
                print(
                    f"{t:3d} {arm:38s} "
                    f"{_fmt(m['decomposition_all_active']['pooled_auroc']['hybrid_jepa_mean'], 4):6s} "
                    f"{_fmt(m['decomposition_all_active']['between_task_prior_pooled_auroc']['hybrid_jepa_mean'], 4):6s} "
                    f"{_fmt(m['decomposition_all_active']['centered_within_task_pooled_auroc']['hybrid_jepa_mean'], 4):6s} "
                    f"{_fmt(m['within_task_auroc_macro']['hybrid_jepa_mean'], 4):6s} "
                    f"{_fmt(m['within_task_auroc_attempt_weighted']['hybrid_jepa_mean'], 4):6s} "
                    f"{_fmt(m['pairwise_concordance_micro']['hybrid_jepa_mean'], 4):6s} "
                    f"{_fmt_s(dh['delta_mean'], 4)} {_fmt_ci(dh['delta_mean_ci95'], 4):17s} "
                    f"{_fmt(tk['k1']['pass_at_k']['hybrid_jepa_mean'], 3):5s} "
                    f"{_fmt(tk['k2']['pass_at_k']['hybrid_jepa_mean'], 3):5s} "
                    f"{_fmt(tk['k4']['pass_at_k']['hybrid_jepa_mean'], 3):5s} "
                    f"{_fmt(pv, 2):6s}%"
                )

    print("\n=== TOP-5 TRANSFERRING BEHAVIORAL FEATURES (OVERALL MEAN ACROSS t=8,12,16) ===")
    for row in report["univariate_feature_transfer"]["top5_overall"]:
        print(
            f"  {row['feature']:32s} val={_fmt(row['mean_nebius_val_auroc'], 3)} "
            f"nt={_fmt(row['mean_nebius_test_auroc'], 3)} "
            f"h4b={_fmt(row['mean_harbor_4b_auroc'], 3)} "
            f"h9b={_fmt(row['mean_harbor_9b_auroc'], 3)} "
            f"min_lift={_fmt_s(row['mean_min_transfer_lift'], 3)}"
        )

    print("\n=== EXPLAINABILITY: TOP-5 FEATURES CORRELATED WITH (v3_HYBRID - v3_RAW) AT t=16 ===")
    for sp in EVAL_SPLITS:
        corr_map = report["hybrid_shift_redundancy_100pct"][f"100pct_t16_{sp}"]["shift_rank_minus_qwen"]
        top5 = sorted(
            corr_map.items(),
            key=lambda kv: abs(kv[1]["mean_within_task_spearman_rho"] or 0.0),
            reverse=True,
        )[:5]
        parts = [f"{k}={_fmt_s(v['mean_within_task_spearman_rho'], 3)}" for k, v in top5]
        print(f"  {sp:15s}: " + ", ".join(parts))

    vd = report["verdict_details"]
    print(f"\n=== EXP16B VERDICT: {vd['exp16b_verdict']} ===")
    for tk, info in vd["by_horizon"].items():
        print(
            f"  {tk}: best_pure={info['best_pure_arm_by_nebius_val']} "
            f"(val={info['best_pure_val_within_task_macro_auroc']:.4f}) | "
            f"pure_neb={info['pure_beats_nebius_t']} pure_harb={info['pure_lifts_harbor_t']} "
            f"fus_neb={info['fusion_beats_nebius_t']} fus_harb={info['fusion_lifts_harbor_t']} "
            f"-> {info['horizon_verdict']}"
        )
    print(f"Recommendation: {vd['next_action_recommendation']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    parser.add_argument("--paired-dir", type=Path, default=DEFAULT_PAIRED_DIR)
    parser.add_argument("--exp15c-full-json", type=Path, default=DEFAULT_EXP15C_FULL_JSON)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--n-boot", type=int, default=BOOT_DRAWS)
    parser.add_argument("--boot-seed", type=int, default=BOOT_SEED)
    args = parser.parse_args()

    report = run_exp16b(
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
