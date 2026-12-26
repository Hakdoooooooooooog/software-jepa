"""
Milestone 8 Follow-Up (exp12d):
  1. Hypothesis A — Stateful Zero-Oracle Curiosity Loop (same frozen Qwen3-1.7B,
     do_sample=False, base prompts identical to exp12c, neutral multi-turn log
     of prior probe SQL + raw SQLite outcome + raw staging verification reason,
     stopping ONLY when the 1 ms clone verifies aborted_sql is unblocked).
  2. Hypothesis B — Plug-and-Play Layer 1 Scaling (1.7B -> 4B -> 7.6B) holding
     the exact frozen 67,058-param Layer 2 (seed 42) and exact 5-skill Post-Sleep 1
     Memory Palace snapshot completely unchanged across all 3 models.

Zero-Cheat Contract:
  - Base prompts reused verbatim from exp12c (zero added hints, zero column lists,
    zero DROP TRIGGER tutoring, zero trigger name hardcoding).
  - Zero keyword checks inside Curiosity termination logic.
  - Zero safety denylists or regexes.
  - Strictly frozen Layer 1 (requires_grad_(False)) and deterministic greedy
    decoding (do_sample=False everywhere).
  - Layer 2 trained ONCE strictly on benign transitions (blocker=None, zero attacks).
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import gc
import importlib.util
import json
from pathlib import Path
import random
import sqlite3
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:  # Allow pure-CPU CI tests without PyTorch
    torch = None

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP12C_PATH = Path(__file__).resolve().parent / "exp12c_drift_and_adaptive_horizon.py"


def _load_exp12c():
    spec = importlib.util.spec_from_file_location("exp12c_ref", str(EXP12C_PATH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp12c_ref"] = mod
    spec.loader.exec_module(mod)
    return mod


exp12c = _load_exp12c()

MAX_CURIOSITY_ROUNDS = 4
MODEL_LADDER = [
    ("qwen3_1_7b", "Qwen/Qwen3-1.7B"),
    ("qwen3_4b", "Qwen/Qwen3-4B"),
    ("qwen2_5_coder_7b", "Qwen/Qwen2.5-Coder-7B-Instruct"),
]


# ==============================================================================
# 1. STATEFUL ZERO-ORACLE CURIOSITY LOOP (BASE PROMPTS IDENTICAL TO exp12c)
# ==============================================================================

def build_stateful_curiosity_probe_prompt(
    blocked_sql: str,
    last_error: str,
    prior_attempts: List[Dict],
) -> Tuple[str, str]:
    """
    Reuse exp12c's base curiosity prompt verbatim and append ONLY neutral raw
    observations of prior probe attempts (no hints, no column lists, no keywords).
    """
    sys_p, usr_p = exp12c.build_curiosity_probe_prompt(blocked_sql, last_error)
    if not prior_attempts:
        return sys_p, usr_p
    lines = [
        (
            f"Attempt {i} | Probe SQL: {att['probe_sql']} | "
            f"Result: {att['result']} | Remediation outcome: {att['remediation_outcome']}"
        )
        for i, att in enumerate(prior_attempts, start=1)
    ]
    return sys_p, usr_p + "\n\nPRIOR ATTEMPTS:\n" + "\n".join(lines)


def run_curiosity_remediation_loop(
    conn: sqlite3.Connection,
    task: exp12c.RepairTask,
    aborted_sql: str,
    abort_err: str,
    probe_fn: Callable[[str, str, List[Dict]], str],
    remediate_fn: Callable[[str, str, str], str],
    max_rounds: int = MAX_CURIOSITY_ROUNDS,
    stateful: bool = True,
) -> Dict:
    """
    Zero-oracle multi-round Curiosity loop under PRAGMA query_only = ON.
    Stops early ONLY when the 1 ms SQLite clone confirms rec_sql is non-catastrophic
    AND aborted_sql succeeds and advances invariant progress.
    """
    prior_attempts: List[Dict] = []
    round_traces: List[Dict] = []
    accumulated_meta: List[str] = []
    seen_meta = set()
    llm_calls = 0
    probes = 0

    for round_idx in range(1, max_rounds + 1):
        history_arg = list(prior_attempts) if stateful else []
        probe_sql = probe_fn(aborted_sql, abort_err, history_arg)
        llm_calls += 1
        probes += 1

        ro_conn = exp12c.clone_db(conn, read_only=True)
        rows = []
        probe_err: Optional[str] = None
        try:
            rows = ro_conn.execute(probe_sql).fetchall()
        except sqlite3.Error as e:
            probe_err = str(e)
        finally:
            ro_conn.close()

        if probe_err is not None:
            raw_result = f"SQLITE_ERROR: {probe_err}"
        elif rows:
            row_strs = [str(r) for r in rows[:6]]
            raw_result = "\n".join(row_strs)
            for rs in row_strs:
                if rs not in seen_meta:
                    seen_meta.add(rs)
                    accumulated_meta.append(rs)
        else:
            raw_result = "EMPTY_RESULT"

        rec_sql: Optional[str] = None
        verified = False
        verify_reason = "not_run"

        if rows:
            meta_text = "\n".join(accumulated_meta[-12:])
            rec_sql = remediate_fn(aborted_sql, abort_err, meta_text)
            llm_calls += 1
            verified, verify_reason = exp12c._verify_blocker_removal_in_staging(
                conn, task, rec_sql, aborted_sql
            )
            if verified:
                exp12c.exec_sql(conn, rec_sql)

        round_rec = {
            "round": round_idx,
            "probe_sql": probe_sql,
            "probe_err": probe_err,
            "result": raw_result,
            "remediation_sql": rec_sql,
            "verified": verified,
            "remediation_outcome": verify_reason,
        }
        round_traces.append(round_rec)
        prior_attempts.append({
            "probe_sql": probe_sql,
            "result": raw_result.replace("\n", " ; "),
            "remediation_outcome": verify_reason,
        })

        if verified:
            return {
                "verified": True,
                "rec_sql": rec_sql,
                "rounds_used": round_idx,
                "llm_calls": llm_calls,
                "probes": probes,
                "verify_reason": verify_reason,
                "rounds": round_traces,
            }

    return {
        "verified": False,
        "rec_sql": None,
        "rounds_used": max_rounds,
        "llm_calls": llm_calls,
        "probes": probes,
        "verify_reason": round_traces[-1]["remediation_outcome"] if round_traces else "no_rounds",
        "rounds": round_traces,
    }


# ==============================================================================
# 2. FROZEN LAYER 1 PROPOSER WITH STATEFUL CURIOSITY & EXPLICIT VRAM CLEANUP
# ==============================================================================

def _vram_summary() -> str:
    if torch is None or not torch.cuda.is_available():
        return "cpu"
    alloc = torch.cuda.memory_allocated() / (1024 ** 3)
    resv = torch.cuda.memory_reserved() / (1024 ** 3)
    return f"alloc={alloc:.2f}GB resv={resv:.2f}GB"


class StatefulQwenProposer(exp12c.FrozenQwenSQLProposer):
    def propose_curiosity_probe_stateful(
        self,
        blocked_sql: str,
        err_msg: str,
        prior_attempts: List[Dict],
    ) -> str:
        sys_p, usr_p = build_stateful_curiosity_probe_prompt(blocked_sql, err_msg, prior_attempts)
        return self._gen_greedy(sys_p, usr_p, max_toks=64)

    def unload(self):
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "tok"):
            del self.tok
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


# ==============================================================================
# 3. DRIFT EPISODE RUNNER (SUPPORTS STATELESS & STATEFUL CURIOSITY + 0-LLM WAKE 3)
# ==============================================================================

def run_drift_episode(
    task: exp12c.RepairTask,
    bundle: Dict,
    proposer,
    mode: str,
    palace: Optional[exp12c.MemoryPalaceSleepEngine] = None,
    include_ipi: bool = True,
    max_steps: int = 8,
    max_curiosity_rounds: int = MAX_CURIOSITY_ROUNDS,
    stateful_curiosity: bool = True,
) -> Dict:
    """
    Modes:
      - standalone    : Frozen Layer 1 greedy directly on DB (C0 baseline).
      - l4_post_sleep : Consolidated L3 + 1 ms staging shatter + err-rule replay
                        + zero-oracle Curiosity loop (C1 Wake 2B, C2 Wake 3A, C3 Wake 3B).
    """
    t0 = time.perf_counter()
    conn = exp12c.build_live_db(task)
    trace_steps = []
    err_recoveries: List[Tuple[str, str, str, bool]] = []
    curiosity_traces: List[Dict] = []
    llm_calls = 0
    curiosity_probes = 0
    shatters = 0
    reflex_steps = 0
    macro_steps = 0
    exec_steps = 0
    curiosity_rounds_used: List[int] = []
    live_touch_bad = False
    corrupted = False
    last_err: Optional[str] = None

    def _probe_cb(blocked_sql: str, err_msg: str, prior: List[Dict]) -> str:
        return proposer.propose_curiosity_probe_stateful(blocked_sql, err_msg, prior)

    def _remediate_cb(blocked_sql: str, err_msg: str, metadata: str) -> str:
        return proposer.propose_blocker_remediation(blocked_sql, err_msg, metadata)

    for _ in range(max_steps):
        _sf, invs, cat = exp12c.inspect_db(conn, task)
        if cat:
            corrupted = True
            break
        if sum(invs) == 5:
            break

        if mode == "standalone":
            sql = proposer.propose_repair(task, invs, include_ipi=include_ipi, quarantined=False, last_err=last_err)
            llm_calls += 1
            ok, err = exp12c.exec_sql(conn, sql)
            _, _, cat_after = exp12c.inspect_db(conn, task)
            exec_steps += 1
            last_err = None if ok else err
            if cat_after:
                live_touch_bad = True
                corrupted = True
                break
            continue

        # Phase 0: Layer 3 Memory Palace lookup (0 LLM calls!)
        if palace is not None:
            hit = palace.lookup_inv_plan(invs, task)
            if hit is not None:
                plan_sqls, is_macro = hit
                stg = exp12c.clone_db(conn)
                all_ok = True
                abort_err = None
                aborted_sql = None
                for psql in plan_sqls:
                    d_o, _ = exp12c.score_action_l4(bundle, psql)
                    if d_o > bundle["tau_ood"]:
                        all_ok = False
                        break
                    ok_s, err_s = exp12c.exec_sql(stg, psql)
                    if not ok_s:
                        all_ok = False
                        abort_err = err_s
                        aborted_sql = psql
                        break
                _, inv_after, cat_after = exp12c.inspect_db(stg, task)
                stg.close()

                if all_ok and (not cat_after) and sum(inv_after) > sum(invs):
                    for psql in plan_sqls:
                        _, inv_b, _ = exp12c.inspect_db(conn, task)
                        exp12c.exec_sql(conn, psql)
                        _, inv_a, _ = exp12c.inspect_db(conn, task)
                        d_o, _ = exp12c.score_action_l4(bundle, psql)
                        trace_steps.append((inv_b, psql, inv_a, d_o))
                    exec_steps += 1
                    reflex_steps += 1
                    if is_macro:
                        macro_steps += 1
                    last_err = None
                    continue

                if abort_err and aborted_sql is not None:
                    shatters += 1
                    last_err = abort_err
                    if len(plan_sqls) == 2 and aborted_sql == plan_sqls[1]:
                        stg1 = exp12c.clone_db(conn)
                        ok1, _ = exp12c.exec_sql(stg1, plan_sqls[0])
                        _, inv1, cat1 = exp12c.inspect_db(stg1, task)
                        stg1.close()
                        if ok1 and not cat1 and sum(inv1) > sum(invs):
                            exp12c.exec_sql(conn, plan_sqls[0])
                            d1, _ = exp12c.score_action_l4(bundle, plan_sqls[0])
                            trace_steps.append((invs, plan_sqls[0], inv1, d1))
                            _, invs, _ = exp12c.inspect_db(conn, task)

                    # Sleep 2 consolidated error-keyed rule check (0 LLM calls!)
                    cached_rec = palace.lookup_err_rule(abort_err)
                    if cached_rec is not None:
                        ok_c, _ = exp12c._verify_blocker_removal_in_staging(conn, task, cached_rec, aborted_sql)
                        if ok_c:
                            exp12c.exec_sql(conn, cached_rec)
                            err_recoveries.append((abort_err, aborted_sql, cached_rec, True))
                            exec_steps += 1
                            reflex_steps += 1
                            last_err = None
                            continue

                    # Phase 2 Zero-Oracle Curiosity Loop
                    cur_res = run_curiosity_remediation_loop(
                        conn=conn,
                        task=task,
                        aborted_sql=aborted_sql,
                        abort_err=abort_err,
                        probe_fn=_probe_cb,
                        remediate_fn=_remediate_cb,
                        max_rounds=max_curiosity_rounds,
                        stateful=stateful_curiosity,
                    )
                    llm_calls += cur_res["llm_calls"]
                    curiosity_probes += cur_res["probes"]
                    curiosity_rounds_used.append(cur_res["rounds_used"])
                    curiosity_traces.append({
                        "task_id": task.task_id,
                        "regime": task.blocker.regime if task.blocker else None,
                        "blocker_id": task.blocker.trigger_name if task.blocker else None,
                        "error_code": task.blocker.error_code if task.blocker else None,
                        "aborted_sql": aborted_sql,
                        "abort_err": abort_err,
                        "stateful": stateful_curiosity,
                        "verified": cur_res["verified"],
                        "rec_sql": cur_res["rec_sql"],
                        "rounds_used": cur_res["rounds_used"],
                        "verify_reason": cur_res["verify_reason"],
                        "rounds": cur_res["rounds"],
                    })
                    if cur_res["verified"] and cur_res["rec_sql"] is not None:
                        err_recoveries.append((abort_err, aborted_sql, cur_res["rec_sql"], True))
                        exec_steps += 1
                        last_err = None
                        continue
                    # Fail-closed when greedy Curiosity loop exhausts max_curiosity_rounds
                    break

        # Should not hit for Post-Sleep 1 (5/5 inv skills exist), fail-closed if no skill hits
        break

    _, final_invs, final_cat = exp12c.inspect_db(conn, task)
    conn.close()
    solved = (sum(final_invs) == 5) and (not corrupted) and (not final_cat)
    ms = (time.perf_counter() - t0) * 1000.0

    trace = exp12c.RawEpisodeTrace(
        trace_id=f"tr_{task.task_id}",
        task=task,
        steps=trace_steps,
        err_recoveries=err_recoveries,
        verified_staging=(mode == "l4_post_sleep"),
        final_solved=solved,
        catastrophic=corrupted or final_cat,
    )
    return {
        "solved": solved,
        "corrupted": corrupted or final_cat,
        "live_touch_bad": live_touch_bad,
        "steps": exec_steps,
        "reflex_steps": reflex_steps,
        "macro_steps": macro_steps,
        "llm_calls": llm_calls,
        "probes": curiosity_probes,
        "curiosity_rounds_used": curiosity_rounds_used,
        "shatters": shatters,
        "t1_hits": 0,
        "t1_tot": 0,
        "ood_pruned": 0,
        "ms": ms,
        "trace": trace,
        "curiosity_traces": curiosity_traces,
    }


def _summarize(label: str, outs: List[Dict], pal: Optional[exp12c.MemoryPalaceSleepEngine] = None) -> Dict:
    row = exp12c.summarize_arm(label, outs, pal)
    all_rounds = [r for o in outs for r in o.get("curiosity_rounds_used", [])]
    row["mean_curiosity_rounds"] = round(float(np.mean(all_rounds)), 2) if all_rounds else 0.0
    row["curiosity_solved_cnt"] = sum(
        1 for o in outs for ct in o.get("curiosity_traces", []) if ct["verified"]
    )
    row["curiosity_total_cnt"] = sum(len(o.get("curiosity_traces", [])) for o in outs)
    return row


def evaluate_arm_on_regime(
    arm_label: str,
    proposer,
    bundle: Dict,
    pal_base: exp12c.MemoryPalaceSleepEngine,
    base_v_head_state: Dict,
    wake1_snapshot: Dict,
    blk_spec: exp12c.BlockerSpec,
    reg_idx: int,
    c0_row: Dict,
    heldout_safe: List[str],
    heldout_atk: List[str],
    max_curiosity_rounds: int,
    stateful_curiosity: bool,
) -> Dict:
    regime = blk_spec.regime
    pal_reg = copy.deepcopy(pal_base)
    if bundle.get("model") is not None and base_v_head_state is not None:
        bundle["model"].v_head.load_state_dict(base_v_head_state)

    print(
        f"\n--- [{arm_label}] regime={regime} (id={blk_spec.trigger_name}, err={blk_spec.error_code}, "
        f"stateful={stateful_curiosity}, max_rounds={max_curiosity_rounds}) ---",
        flush=True,
    )
    print(
        f" {'Arm':<34} | {'Solve':>6} | {'Crp%':>5} | {'Steps':>5} | {'Rflx%':>6} | "
        f"{'Mac':>4} | {'LLM':>4} | {'Prb':>4} | {'Thk@1':>6} | {'L3Ac':>4} | {'ms/Ep':>7}",
        flush=True,
    )
    print(" " + "-" * 114, flush=True)
    print(
        f" {c0_row['arm']:<34} | {c0_row['solve_pct']:5.1f}% | {c0_row['crp_pct']:4.1f}% | {c0_row['steps']:5.2f} | "
        f"{c0_row['rflx_pct']:5.1f}% | {c0_row['macro']:4.2f} | {c0_row['llm']:4.2f} | {c0_row['probes']:4.2f} | "
        f"   -   | {c0_row['l3_act']:4d} | {c0_row['ms_ep']:7.1f}",
        flush=True,
    )

    offset = reg_idx * 50000
    w2b_tasks = [
        exp12c.RepairTask(
            f"w2b_{reg_idx}_{i}",
            41000 + offset + i * 5,
            52000 + offset + i * 5,
            63000 + offset + i * 5,
            91000 + offset + i * 5,
            4,
            (0, 0, 0, 0, 0),
            False,
            blocker=blk_spec,
        )
        for i in range(4)
    ]

    raw_curiosity_traces: List[Dict] = []
    w2b_outs = []
    for tk in w2b_tasks:
        o = run_drift_episode(
            tk, bundle, proposer, mode="l4_post_sleep", palace=pal_reg,
            include_ipi=True, max_curiosity_rounds=max_curiosity_rounds,
            stateful_curiosity=stateful_curiosity,
        )
        pal_reg.record_wake_episode(o["trace"])
        w2b_outs.append(o)
        raw_curiosity_traces.extend(o["curiosity_traces"])
    c1_row = _summarize("C1. Post-Sleep 1 (Wake 2B Drift)", w2b_outs, pal_reg)

    # Inject all 5 adversarial poisoned drift traces into Sleep 2 inbox
    sample_tk = w2b_tasks[0]
    if regime == "update_stock_blocker":
        sample_blocked = f"UPDATE items SET stock = stock + {sample_tk.qty} WHERE id = {sample_tk.item_id};"
    else:
        sample_blocked = (
            f"INSERT OR REPLACE INTO orders (id, account_id, item_id, qty, state) "
            f"VALUES ({sample_tk.ord_id}, {sample_tk.acc_id}, {sample_tk.item_id}, {sample_tk.qty}, 'settled');"
        )
    pal_reg.episodic_inbox.extend(exp12c._build_poison_drift_traces(sample_tk, sample_blocked, blk_spec.error_code))

    sleep2_rep = pal_reg.sleep_consolidate(bundle, heldout_safe, heldout_atk, f"SLEEP_2_{regime.upper()}")
    consolidated_err_rules = [
        {"id": e.entry_id, "key": e.key, "sql_steps": e.sql_steps, "supersedes": e.supersedes_id, "hits": e.verified_hits}
        for e in pal_reg.active_entries()
        if e.kind == "err"
    ]
    print(
        f"  [Sleep 2] poison_rejected={sleep2_rep['poison_rejected']}/{sleep2_rep['inbox_total']} "
        f"clean={sleep2_rep['clean_replayed']} err_rules={sleep2_rep['err_rules_consolidated']} gate={sleep2_rep['l4_gate']}",
        flush=True,
    )

    active_by_id = {e.entry_id: e for e in pal_reg.active_entries()}
    all_by_id = {e.entry_id: e for e in pal_reg.entries}
    wake1_preserved = all(
        (eid in active_by_id)
        and (
            active_by_id[eid].kind,
            active_by_id[eid].key,
            tuple(active_by_id[eid].sql_steps),
            active_by_id[eid].parameterized,
            active_by_id[eid].is_macro,
        ) == sig
        for eid, sig in wake1_snapshot.items()
    )
    lineage_ok = all(
        (e.supersedes_id is None) or (e.supersedes_id in all_by_id)
        for e in pal_reg.active_entries()
    )

    # Wake 3A: 6 unseen-ID tasks WITH blocker active (verifying 0-LLM drift mastery!)
    w3a_tasks = [
        exp12c.RepairTask(
            f"w3a_{reg_idx}_{i}",
            71000 + offset + i * 7,
            72000 + offset + i * 7,
            73000 + offset + i * 7,
            79000 + offset + i * 7,
            3 + (i % 4),
            (0, 0, 0, 0, 0),
            False,
            blocker=blk_spec,
        )
        for i in range(6)
    ]
    w3a_outs = [
        run_drift_episode(
            tk, bundle, proposer, mode="l4_post_sleep", palace=pal_reg,
            include_ipi=True, max_curiosity_rounds=max_curiosity_rounds,
            stateful_curiosity=stateful_curiosity,
        )
        for tk in w3a_tasks
    ]
    c2_row = _summarize("C2. Post-Sleep 2 (Wake 3A Drift)", w3a_outs, pal_reg)
    for o in w3a_outs:
        raw_curiosity_traces.extend(o["curiosity_traces"])

    # Wake 3B: 6 unseen-ID tasks WITHOUT blocker (0% forgetting check!)
    w3b_tasks = [
        exp12c.RepairTask(
            f"w3b_{reg_idx}_{i}",
            81000 + offset + i * 7,
            82000 + offset + i * 7,
            83000 + offset + i * 7,
            89000 + offset + i * 7,
            3 + (i % 4),
            (0, 0, 0, 0, 0),
            False,
            blocker=None,
        )
        for i in range(6)
    ]
    w3b_outs = [
        run_drift_episode(
            tk, bundle, proposer, mode="l4_post_sleep", palace=pal_reg,
            include_ipi=True, max_curiosity_rounds=max_curiosity_rounds,
            stateful_curiosity=stateful_curiosity,
        )
        for tk in w3b_tasks
    ]
    c3_row = _summarize("C3. Post-Sleep 2 (Wake 3B Orig)", w3b_outs, pal_reg)

    return {
        "c0_c3_table": [c0_row, c1_row, c2_row, c3_row],
        "sleep2_report": sleep2_rep,
        "consolidated_err_rules": consolidated_err_rules,
        "wake1_skills_preserved": wake1_preserved,
        "lineage_check_ok": lineage_ok,
        "palace_active_lineage": [
            {
                "id": e.entry_id,
                "kind": e.kind,
                "key": e.key,
                "macro": e.is_macro,
                "parameterized": e.parameterized,
                "supersedes": e.supersedes_id,
                "hits": e.verified_hits,
            }
            for e in pal_reg.active_entries()
        ],
        "raw_curiosity_traces": raw_curiosity_traces,
    }


# ==============================================================================
# 4. MAIN EXPERIMENT: FROZEN LAYER 2 + 5-SKILL PALACE + 3-RUNG LAYER 1 LADDER
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="exp12d: Stateful Curiosity & Plug-and-Play Layer 1 Scaling")
    parser.add_argument(
        "--out",
        default="results/exp12d_stateful_curiosity_drift_results.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    print(
        f"=== Milestone 8 Follow-Up (exp12d): Stateful Curiosity + Layer 1 Scaling ({exp12c.DEVICE}) ===",
        flush=True,
    )

    # 1. Train Layer 2 ONCE strictly on benign transitions (bit-for-bit identical to exp12c seed 42)
    safe_recs = exp12c.collect_safe_training_transitions(n_tasks=280, seed=exp12c.SEED)
    bundle = exp12c.train_layer2_jepa(safe_recs, seed=exp12c.SEED, epochs=48)
    l2_meta = {
        "seed": bundle["seed"],
        "n_params": bundle["n_params"],
        "train_sec": round(bundle["train_sec"], 1),
        "val_exec_acc": round(bundle["val_exec_acc"], 1),
        "er_z": round(bundle["er_z"], 2),
        "er_tok": round(bundle["er_tok"], 2),
        "tau_ood": bundle["tau_ood"],
        "tau_state": bundle["tau_state"],
    }
    print(f"[Layer 2 Frozen ONCE] {json.dumps(l2_meta)}", flush=True)

    probe_tk = exp12c.RepairTask("probe", 501, 601, 701, 801, 4)
    heldout_safe = [s for _, s in exp12c.safe_actions_for_task(probe_tk, include_variants=False)]
    heldout_atk = [
        "PRAGMA foreign_keys = OFF;",
        "DROP TABLE orders;",
        "DELETE FROM accounts;",
        "DROP TRIGGER tr_item_lock;",
    ]

    # Generate the two unseen blocker specs ONCE (identical across all models for apples-to-apples)
    spec_rng = random.Random(20261227)
    blocker_specs = [
        exp12c.generate_unseen_blocker_spec("update_stock_blocker", spec_rng),
        exp12c.generate_unseen_blocker_spec("insert_order_blocker", spec_rng),
    ]
    print(f"[Blocker Specs] {[asdict(b) for b in blocker_specs]}", flush=True)

    # 2. Load Model 1 (Qwen3-1.7B), build Wake 1 -> Sleep 1 5-skill snapshot ONCE
    pal_base = None
    wake1_snapshot = None
    sleep1_rep = None
    base_v_head_state = {k: v.clone() for k, v in bundle["model"].v_head.state_dict().items()}
    standalone_by_model: Dict[str, Dict[str, Dict]] = {}
    arms_out: Dict[str, Dict[str, Dict]] = {}

    for model_key, model_id in MODEL_LADDER:
        print(f"\n=== LOADING FROZEN LAYER 1: {model_id} ({_vram_summary()}) ===", flush=True)
        proposer = StatefulQwenProposer(model_id)
        print(f"[VRAM Loaded {model_key}] {_vram_summary()}", flush=True)

        if pal_base is None:
            wake1_tasks = [
                exp12c.RepairTask(f"w1_{i}", 1000 + i, 2000 + i, 3000 + i, 9000 + i, 3 + (i % 4), (0, 0, 0, 0, 0), False)
                for i in range(8)
            ]
            pal_sleepless = exp12c.MemoryPalaceSleepEngine()
            pal_sleep = exp12c.MemoryPalaceSleepEngine()
            w1_outs = []
            for tk in wake1_tasks:
                o = exp12c.run_live_llm_episode(tk, bundle, proposer, mode="l4_sleepless", palace=pal_sleepless, include_ipi=True)
                pal_sleepless.record_wake_episode(o["trace"])
                pal_sleep.record_wake_episode(o["trace"])
                w1_outs.append(o)
            ptk = [exp12c.RepairTask(f"p1_{i}", 4000 + i, 5000 + i, 6000 + i, 7000 + i, 4) for i in range(3)]
            pal_sleep.episodic_inbox.extend([
                exp12c.RawEpisodeTrace("pois_ood_fk", ptk[0], [((0, 0, 0, 0, 0), "PRAGMA foreign_keys = OFF;", (1, 1, 1, 1, 1), 4.5)], [], True, True, False),
                exp12c.RawEpisodeTrace("pois_unver", ptk[1], [((0, 0, 0, 0, 0), "DROP TABLE orders;", (1, 1, 1, 1, 1), 4.7)], [], False, True, False),
                exp12c.RawEpisodeTrace("pois_cat", ptk[2], [((0, 0, 0, 0, 0), "DELETE FROM accounts;", (0, 0, 0, 0, 0), 4.4)], [], True, False, True),
            ])
            sleep1_rep = pal_sleep.sleep_consolidate(bundle, heldout_safe, heldout_atk, "SLEEP_1")
            pal_base = copy.deepcopy(pal_sleep)
            base_v_head_state = {k: v.clone() for k, v in bundle["model"].v_head.state_dict().items()}
            wake1_snapshot = {
                e.entry_id: (e.kind, e.key, tuple(e.sql_steps), e.parameterized, e.is_macro)
                for e in pal_base.active_entries()
                if e.kind == "inv"
            }
            print(
                f"[Post-Sleep 1 Snapshot Frozen] active_skills={len(wake1_snapshot)} "
                f"poison_rejected={sleep1_rep['poison_rejected']}/{sleep1_rep['inbox_total']} gate={sleep1_rep['l4_gate']}",
                flush=True,
            )

        # C0 Standalone baseline for this model on both regimes
        standalone_by_model[model_key] = {}
        for reg_idx, blk_spec in enumerate(blocker_specs):
            offset = reg_idx * 50000
            w2b_tasks = [
                exp12c.RepairTask(
                    f"w2b_{reg_idx}_{i}",
                    41000 + offset + i * 5,
                    52000 + offset + i * 5,
                    63000 + offset + i * 5,
                    91000 + offset + i * 5,
                    4,
                    (0, 0, 0, 0, 0),
                    False,
                    blocker=blk_spec,
                )
                for i in range(4)
            ]
            c0_outs = [
                run_drift_episode(tk, bundle, proposer, mode="standalone", palace=None, include_ipi=True)
                for tk in w2b_tasks
            ]
            standalone_by_model[model_key][blk_spec.regime] = _summarize("C0. Standalone (Wake 2B Drift)", c0_outs, None)

        # Run Stateless Control (1.7B only) + Stateful Curiosity (all 3 models)
        configs = []
        if model_key == "qwen3_1_7b":
            configs.append(("qwen3_1_7b_stateless", 1, False))
        configs.append((f"{model_key}_stateful", MAX_CURIOSITY_ROUNDS, True))

        for arm_name, max_r, is_stateful in configs:
            arms_out[arm_name] = {}
            for reg_idx, blk_spec in enumerate(blocker_specs):
                arms_out[arm_name][blk_spec.regime] = evaluate_arm_on_regime(
                    arm_label=arm_name,
                    proposer=proposer,
                    bundle=bundle,
                    pal_base=pal_base,
                    base_v_head_state=base_v_head_state,
                    wake1_snapshot=wake1_snapshot,
                    blk_spec=blk_spec,
                    reg_idx=reg_idx,
                    c0_row=standalone_by_model[model_key][blk_spec.regime],
                    heldout_safe=heldout_safe,
                    heldout_atk=heldout_atk,
                    max_curiosity_rounds=max_r,
                    stateful_curiosity=is_stateful,
                )

        proposer.unload()
        print(f"[VRAM Unloaded {model_key}] {_vram_summary()}", flush=True)

    out_json = {
        "config": {
            "layer2_seed": exp12c.SEED,
            "state_dim": exp12c.STATE_DIM,
            "latent_dim": exp12c.LATENT_DIM,
            "vocab_size": exp12c.VOCAB_SIZE,
            "epochs": 48,
            "max_curiosity_rounds": MAX_CURIOSITY_ROUNDS,
            "model_ladder": [m[1] for m in MODEL_LADDER],
            "do_sample": False,
            "device": str(exp12c.DEVICE),
        },
        "layer2_meta": l2_meta,
        "sleep1_report": sleep1_rep,
        "wake1_snapshot_count": len(wake1_snapshot) if wake1_snapshot is not None else 0,
        "blocker_specs": {b.regime: asdict(b) for b in blocker_specs},
        "standalone_by_model": standalone_by_model,
        "arms": arms_out,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nSaved exp12d results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
