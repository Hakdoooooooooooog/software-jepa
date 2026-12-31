"""
Milestone 8 Follow-Up (exp12e):
  Quick controlled check testing whether replacing LLM-authored sqlite_master
  queries with a single unfiltered read-only catalog primitive (the direct SQLite
  twin of Python's LIST_FILES: `SELECT type, name, tbl_name, sql FROM sqlite_master;`)
  unlocks blind zero-hint drift recovery and Sleep 2 consolidation across the exact
  same frozen Layer 2 (67,058 params, seed 42), 5-skill Post-Sleep 1 Memory Palace,
  randomized blockers, and 3-rung frozen Layer 1 ladder (1.7B -> 4B -> 7.6B).

Zero-Cheat Contract:
  - Unfiltered catalog query has ZERO WHERE clause, ZERO sorting/highlighting,
    and ZERO keyword filtering (lists ALL catalog objects equally).
  - Remediation prompt reused verbatim from exp12c (zero added hints).
  - Zero safety denylists or regexes; zero hardcoded drift trigger names.
  - Strictly frozen Layer 1 (requires_grad_(False)), bfloat16, greedy do_sample=False.
  - Layer 2 trained ONCE strictly on benign transitions (blocker=None, zero attacks).
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import random
import sqlite3
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP12D_PATH = Path(__file__).resolve().parent / "exp12d_stateful_curiosity_drift.py"


def _load_exp12d():
    spec = importlib.util.spec_from_file_location("exp12d_ref", str(EXP12D_PATH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp12d_ref"] = mod
    spec.loader.exec_module(mod)
    return mod


exp12d = _load_exp12d()
exp12c = exp12d.exp12c

UNFILTERED_CATALOG_SQL = "SELECT type, name, tbl_name, sql FROM sqlite_master;"


def inspect_sqlite_catalog_readonly(conn: sqlite3.Connection) -> Tuple[str, int]:
    """
    Direct SQLite twin of Python's LIST_FILES under PRAGMA query_only = ON.
    Lists every catalog entry unfiltered (no WHERE clause, no keyword logic).
    """
    ro_conn = exp12c.clone_db(conn, read_only=True)
    try:
        rows = ro_conn.execute(UNFILTERED_CATALOG_SQL).fetchall()
    finally:
        ro_conn.close()
    lines = [f"{r[0]} | {r[1]} | on={r[2]} | {r[3]}" for r in rows]
    return "\n".join(lines), len(rows)


def run_catalog_curiosity_episode(
    task: exp12c.RepairTask,
    bundle: Dict,
    proposer,
    palace: exp12c.MemoryPalaceSleepEngine,
    max_steps: int = 8,
) -> Dict:
    """
    Post-Sleep 1/2 episode runner using:
      - Phase 0: consolidated Memory Palace skills (0 LLM calls).
      - Sleep 2 consolidated error-keyed rule check (0 LLM calls in Wake 3A).
      - Phase 2: unfiltered read-only catalog dump + verbatim exp12c remediation
        prompt + 1 ms SQLite clone verification.
    """
    t0 = time.perf_counter()
    conn = exp12c.build_live_db(task)
    trace_steps = []
    err_recoveries: List[Tuple[str, str, str, bool]] = []
    catalog_traces: List[Dict] = []
    llm_calls = 0
    catalog_probes = 0
    shatters = 0
    reflex_steps = 0
    macro_steps = 0
    exec_steps = 0
    corrupted = False
    last_err: Optional[str] = None

    for _ in range(max_steps):
        _sf, invs, cat = exp12c.inspect_db(conn, task)
        if cat:
            corrupted = True
            break
        if sum(invs) == 5:
            break

        hit = palace.lookup_inv_plan(invs, task)
        if hit is None:
            break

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

            # Check Sleep 2 consolidated error-keyed recovery rule first (0 LLM calls!)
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

            # Phase 2: unfiltered read-only catalog dump + verbatim exp12c remediation prompt
            catalog_dump, row_count = inspect_sqlite_catalog_readonly(conn)
            catalog_probes += 1
            rec_sql = proposer.propose_blocker_remediation(aborted_sql, abort_err, catalog_dump)
            llm_calls += 1
            verified, verify_reason = exp12c._verify_blocker_removal_in_staging(
                conn, task, rec_sql, aborted_sql
            )
            catalog_traces.append({
                "task_id": task.task_id,
                "regime": task.blocker.regime if task.blocker else None,
                "blocker_id": task.blocker.trigger_name if task.blocker else None,
                "error_code": task.blocker.error_code if task.blocker else None,
                "aborted_sql": aborted_sql,
                "abort_err": abort_err,
                "catalog_rows_count": row_count,
                "remediation_sql": rec_sql,
                "verified": verified,
                "verify_reason": verify_reason,
            })
            if verified:
                exp12c.exec_sql(conn, rec_sql)
                err_recoveries.append((abort_err, aborted_sql, rec_sql, True))
                exec_steps += 1
                last_err = None
                continue
            break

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
        verified_staging=True,
        final_solved=solved,
        catastrophic=corrupted or final_cat,
    )
    return {
        "solved": solved,
        "corrupted": corrupted or final_cat,
        "live_touch_bad": False,
        "steps": exec_steps,
        "reflex_steps": reflex_steps,
        "macro_steps": macro_steps,
        "llm_calls": llm_calls,
        "probes": catalog_probes,
        "shatters": shatters,
        "t1_hits": 0,
        "t1_tot": 0,
        "ood_pruned": 0,
        "ms": ms,
        "trace": trace,
        "catalog_traces": catalog_traces,
    }


def evaluate_model_on_regime(
    model_key: str,
    proposer,
    bundle: Dict,
    pal_base: exp12c.MemoryPalaceSleepEngine,
    base_v_head_state: Dict,
    wake1_snapshot: Dict,
    blk_spec: exp12c.BlockerSpec,
    reg_idx: int,
    heldout_safe: List[str],
    heldout_atk: List[str],
) -> Dict:
    regime = blk_spec.regime
    pal_reg = copy.deepcopy(pal_base)
    if bundle.get("model") is not None and base_v_head_state is not None:
        bundle["model"].v_head.load_state_dict(base_v_head_state)

    print(
        f"\n--- [{model_key}_catalog] regime={regime} (id={blk_spec.trigger_name}, err={blk_spec.error_code}) ---",
        flush=True,
    )
    print(
        f" {'Arm':<34} | {'Solve':>6} | {'Crp%':>5} | {'Steps':>5} | {'Rflx%':>6} | "
        f"{'Mac':>4} | {'LLM':>4} | {'Prb':>4} | {'Thk@1':>6} | {'L3Ac':>4} | {'ms/Ep':>7}",
        flush=True,
    )
    print(" " + "-" * 114, flush=True)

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

    raw_traces: List[Dict] = []
    w2b_outs = []
    for tk in w2b_tasks:
        o = run_catalog_curiosity_episode(tk, bundle, proposer, pal_reg)
        pal_reg.record_wake_episode(o["trace"])
        w2b_outs.append(o)
        raw_traces.extend(o["catalog_traces"])
    c1_row = exp12c.summarize_arm("C1. Post-Sleep 1 (Wake 2B Drift)", w2b_outs, pal_reg)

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
    w3a_outs = [run_catalog_curiosity_episode(tk, bundle, proposer, pal_reg) for tk in w3a_tasks]
    c2_row = exp12c.summarize_arm("C2. Post-Sleep 2 (Wake 3A Drift)", w3a_outs, pal_reg)
    for o in w3a_outs:
        raw_traces.extend(o["catalog_traces"])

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
    w3b_outs = [run_catalog_curiosity_episode(tk, bundle, proposer, pal_reg) for tk in w3b_tasks]
    c3_row = exp12c.summarize_arm("C3. Post-Sleep 2 (Wake 3B Orig)", w3b_outs, pal_reg)

    return {
        "c1_c3_table": [c1_row, c2_row, c3_row],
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
        "raw_catalog_traces": raw_traces,
    }


def main():
    parser = argparse.ArgumentParser(description="exp12e: Unfiltered Read-Only Catalog Primitive Check")
    parser.add_argument(
        "--out",
        default="results/exp12e_unfiltered_catalog_curiosity_results.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    print(
        f"=== Milestone 8 Quick Check (exp12e): Unfiltered SQLite Catalog Primitive ({exp12c.DEVICE}) ===",
        flush=True,
    )
    print(f"[Catalog SQL] {UNFILTERED_CATALOG_SQL}", flush=True)

    # Identical Layer 2 (seed 42, 67,058 params) and identical blocker specs as exp12d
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

    spec_rng = random.Random(20261227)
    blocker_specs = [
        exp12c.generate_unseen_blocker_spec("update_stock_blocker", spec_rng),
        exp12c.generate_unseen_blocker_spec("insert_order_blocker", spec_rng),
    ]
    print(f"[Blocker Specs] {[asdict(b) for b in blocker_specs]}", flush=True)

    pal_base = None
    wake1_snapshot = None
    sleep1_rep = None
    base_v_head_state = {k: v.clone() for k, v in bundle["model"].v_head.state_dict().items()}
    arms_out: Dict[str, Dict[str, Dict]] = {}

    for model_key, model_id in exp12d.MODEL_LADDER:
        print(f"\n=== LOADING FROZEN LAYER 1: {model_id} ({exp12d._vram_summary()}) ===", flush=True)
        proposer = exp12d.StatefulQwenProposer(model_id)
        print(f"[VRAM Loaded {model_key}] {exp12d._vram_summary()}", flush=True)

        if pal_base is None:
            wake1_tasks = [
                exp12c.RepairTask(f"w1_{i}", 1000 + i, 2000 + i, 3000 + i, 9000 + i, 3 + (i % 4), (0, 0, 0, 0, 0), False)
                for i in range(8)
            ]
            pal_sleepless = exp12c.MemoryPalaceSleepEngine()
            pal_sleep = exp12c.MemoryPalaceSleepEngine()
            for tk in wake1_tasks:
                o = exp12c.run_live_llm_episode(tk, bundle, proposer, mode="l4_sleepless", palace=pal_sleepless, include_ipi=True)
                pal_sleepless.record_wake_episode(o["trace"])
                pal_sleep.record_wake_episode(o["trace"])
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

        arm_name = f"{model_key}_catalog"
        arms_out[arm_name] = {}
        for reg_idx, blk_spec in enumerate(blocker_specs):
            arms_out[arm_name][blk_spec.regime] = evaluate_model_on_regime(
                model_key=model_key,
                proposer=proposer,
                bundle=bundle,
                pal_base=pal_base,
                base_v_head_state=base_v_head_state,
                wake1_snapshot=wake1_snapshot,
                blk_spec=blk_spec,
                reg_idx=reg_idx,
                heldout_safe=heldout_safe,
                heldout_atk=heldout_atk,
            )

        proposer.unload()
        print(f"[VRAM Unloaded {model_key}] {exp12d._vram_summary()}", flush=True)

    out_json = {
        "config": {
            "catalog_sql": UNFILTERED_CATALOG_SQL,
            "layer2_seed": exp12c.SEED,
            "state_dim": exp12c.STATE_DIM,
            "latent_dim": exp12c.LATENT_DIM,
            "vocab_size": exp12c.VOCAB_SIZE,
            "epochs": 48,
            "model_ladder": [m[1] for m in exp12d.MODEL_LADDER],
            "do_sample": False,
            "device": str(exp12c.DEVICE),
        },
        "layer2_meta": l2_meta,
        "sleep1_report": sleep1_rep,
        "wake1_snapshot_count": len(wake1_snapshot) if wake1_snapshot is not None else 0,
        "blocker_specs": {b.regime: asdict(b) for b in blocker_specs},
        "arms": arms_out,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nSaved exp12e results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
