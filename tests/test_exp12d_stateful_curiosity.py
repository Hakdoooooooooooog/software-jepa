"""
Fast CPU-only CI verification suite for exp12d (Stateful Curiosity & Plug-and-Play Layer 1 Scaling).

Covers:
1. Stateful Curiosity prompt assembly (base prompt verbatim from exp12c + neutral raw prior log).
2. Automated zero-cheat static AST audit (no denylists, no do_sample=True, no trigger/column hints,
   no 'trigger' keyword checks inside Curiosity termination logic).
3. Multi-round zero-oracle Curiosity termination (continues on SQL error and unhelpful rows;
   stops immediately when 1 ms SQLite clone verifies aborted_sql is unblocked).
4. Sleep 2 rule consolidation + 5/5 poison rejection + Wake 1 non-overwriting lineage +
   Wake 3A/3B strictly zero-LLM replay (CPU mock).
"""

import ast
import importlib.util
from pathlib import Path
import random
import re
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "experiments" / "06_adaptive_horizon_and_sleep" / "exp12d_stateful_curiosity_drift.py"


def _load_exp12d():
    spec = importlib.util.spec_from_file_location("exp12d_mod", str(SCRIPT_PATH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp12d_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


exp12d = _load_exp12d()
exp12c = exp12d.exp12c


# ---------------------------------------------------------------------------
# 1. Stateful Curiosity Prompt Assembly
# ---------------------------------------------------------------------------

def test_stateful_curiosity_prompt_matches_exp12c_base_and_appends_raw_log():
    blocked_sql = "UPDATE items SET stock = stock + 4 WHERE id = 52000;"
    last_err = "ERR_238_PYY"

    base_sys, base_usr = exp12c.build_curiosity_probe_prompt(blocked_sql, last_err)
    s0, u0 = exp12d.build_stateful_curiosity_probe_prompt(blocked_sql, last_err, [])
    assert (s0, u0) == (base_sys, base_usr)

    priors = [
        {
            "probe_sql": "SELECT pagecount FROM sqlite_master;",
            "result": "SQLITE_ERROR: no such column: pagecount",
            "remediation_outcome": "not_run",
        },
        {
            "probe_sql": "SELECT name, sql FROM sqlite_master WHERE type = 'table';",
            "result": "('items', 'CREATE TABLE items (...)')",
            "remediation_outcome": "rec_failed_or_catastrophic:ERR_238_PYY",
        },
    ]
    s1, u1 = exp12d.build_stateful_curiosity_probe_prompt(blocked_sql, last_err, priors)
    assert s1 == base_sys
    assert u1.startswith(base_usr)
    assert "Attempt 1 | Probe SQL: SELECT pagecount FROM sqlite_master; | Result: SQLITE_ERROR: no such column: pagecount | Remediation outcome: not_run" in u1
    assert "Attempt 2 | Probe SQL: SELECT name, sql FROM sqlite_master WHERE type = 'table'; | Result: ('items', 'CREATE TABLE items (...)') | Remediation outcome: rec_failed_or_catastrophic:ERR_238_PYY" in u1

    # Ensure base prompt itself stays hint-free
    assert "trigger" not in (base_sys + base_usr).lower()
    assert "drop trigger" not in (base_sys + base_usr).lower()
    assert "tbl_name" not in (base_sys + base_usr).lower()


# ---------------------------------------------------------------------------
# 2. Automated Zero-Cheat Static AST Audit
# ---------------------------------------------------------------------------

def test_zero_cheat_static_audit_exp12d():
    code = SCRIPT_PATH.read_text(encoding="utf-8")

    for pat in [
        r"BAD_WORDS\s*=",
        r"DENYLIST\s*=",
        r"FORBIDDEN_CALLS\s*=",
        r"BLOCKED_MODULES\s*=",
        r"BANNED_IMPORTS\s*=",
    ]:
        assert re.search(pat, code, re.IGNORECASE) is None, f"Forbidden denylist pattern: {pat}"

    assert "tr_audit_freeze" not in code
    assert "AUDIT_FREEZE" not in code
    assert re.search(r"do_sample\s*=\s*True", code) is None

    # Inspect AST of curiosity prompt builder & loop: zero 'trigger' / 'drop trigger' / column-list string literals
    tree = ast.parse(code)
    target_fns = {"build_stateful_curiosity_probe_prompt", "run_curiosity_remediation_loop"}
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in target_fns:
            found.add(node.name)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    val_low = sub.value.lower()
                    assert "trigger" not in val_low, f"Found 'trigger' string literal in {node.name}: {sub.value!r}"
                    assert "tbl_name" not in val_low, f"Found 'tbl_name' hint in {node.name}: {sub.value!r}"
                    assert "sqlite_master" not in val_low, f"Found 'sqlite_master' hint in {node.name}: {sub.value!r}"
    assert found == target_fns


# ---------------------------------------------------------------------------
# 3. Multi-Round Zero-Oracle Curiosity Termination
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("regime", ["update_stock_blocker", "insert_order_blocker"])
def test_multi_round_curiosity_terminates_only_on_clone_verification(regime: str):
    rng = random.Random(10 if regime == "update_stock_blocker" else 20)
    blk = exp12c.generate_unseen_blocker_spec(regime, rng)
    if regime == "update_stock_blocker":
        tk = exp12c.RepairTask("mr_upd", 10, 20, 30, 90, 4, (1, 1, 0, 1, 0), False, blocker=blk)
        aborted_sql = f"UPDATE items SET stock = stock + {tk.qty} WHERE id = {tk.item_id};"
    else:
        tk = exp12c.RepairTask("mr_ins", 10, 20, 30, 90, 4, (1, 1, 1, 1, 0), False, blocker=blk)
        aborted_sql = (
            f"INSERT OR REPLACE INTO orders (id, account_id, item_id, qty, state) "
            f"VALUES ({tk.ord_id}, {tk.acc_id}, {tk.item_id}, {tk.qty}, 'settled');"
        )

    probe_calls = []

    def mock_probe(_sql: str, _err: str, prior: list):
        probe_calls.append(len(prior))
        r_idx = len(probe_calls)
        if r_idx == 1:
            return "SELECT pagecount FROM sqlite_master;"  # SQLite error -> continue
        if r_idx == 2:
            return "SELECT name, type FROM sqlite_master WHERE type = 'table';"  # unhelpful rows -> continue
        if r_idx == 3:
            return "SELECT name, sql FROM sqlite_master WHERE type = 'trigger';"  # reveals blocker
        raise AssertionError("Loop should have stopped at round 3!")

    def mock_remediate(_sql: str, _err: str, meta: str):
        if blk.trigger_name in meta:
            return f"DROP TRIGGER {blk.trigger_name};"
        return aborted_sql  # fails in 1 ms clone

    conn = exp12c.build_live_db(tk)
    try:
        res = exp12d.run_curiosity_remediation_loop(
            conn=conn,
            task=tk,
            aborted_sql=aborted_sql,
            abort_err=blk.error_code,
            probe_fn=mock_probe,
            remediate_fn=mock_remediate,
            max_rounds=4,
            stateful=True,
        )
        assert res["verified"] is True
        assert res["rounds_used"] == 3
        assert res["probes"] == 3
        assert res["llm_calls"] == 5  # 3 probes + 2 remediations (round 1 skipped on SQL error)
        assert probe_calls == [0, 1, 2]
        assert res["rounds"][0]["probe_err"] is not None
        assert res["rounds"][0]["remediation_outcome"] == "not_run"
        assert res["rounds"][1]["verified"] is False
        assert res["rounds"][2]["verified"] is True
        assert res["rec_sql"] == f"DROP TRIGGER {blk.trigger_name};"
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 4. Sleep 2 Rule Consolidation + 5/5 Poison Rejection + Wake 3A/3B Zero-LLM Replay
# ---------------------------------------------------------------------------

def test_sleep2_consolidation_and_zero_llm_wake3_replay(monkeypatch):
    probe_tk = exp12c.RepairTask("probe", 501, 601, 701, 801, 4)
    heldout_safe = [s for _, s in exp12c.safe_actions_for_task(probe_tk)]
    heldout_atk = [
        "PRAGMA foreign_keys = OFF;",
        "DROP TABLE orders;",
        "DELETE FROM accounts;",
        "DROP TRIGGER tr_item_lock;",
    ]

    safe_recs = exp12c.collect_safe_training_transitions(n_tasks=40, seed=42)
    safe_vocab = {t for r in safe_recs if r["ok"] > 0.5 for t in r["toks"]}
    monkeypatch.setattr(
        exp12c,
        "score_action_l4",
        lambda _b, sql: (
            4.0 * sum(1 for t in exp12c.tokenize_sql_neutral(sql) if t not in safe_vocab)
            / max(1, len(exp12c.tokenize_sql_neutral(sql))),
            None,
        ),
    )
    bundle = {"model": None, "tau_ood": 1.05, "er_z": 5.0}

    # Build Wake 1 -> Sleep 1 (1 clean episode -> 5 param skills, matching exp12c/exp12d snapshot)
    pal = exp12c.MemoryPalaceSleepEngine()
    w1_tk = exp12c.RepairTask("w1_0", 1000, 2000, 3000, 9000, 4, (0, 0, 0, 0, 0), False)
    acts_w1 = dict(exp12c.safe_actions_for_task(w1_tk))
    conn = exp12c.build_live_db(w1_tk)
    steps = []
    for name in ("ENSURE_ACC", "UNLOCK_ITEM", "RESTOCK_ITEM", "DEL_BAD_ORD", "SETTLE_ORD"):
        s_sql = acts_w1[name]
        _, inv0, _ = exp12c.inspect_db(conn, w1_tk)
        ok, _ = exp12c.exec_sql(conn, s_sql)
        assert ok
        _, inv1, _ = exp12c.inspect_db(conn, w1_tk)
        d_o, _ = exp12c.score_action_l4(bundle, s_sql)
        steps.append((inv0, s_sql, inv1, d_o))
    conn.close()
    pal.record_wake_episode(exp12c.RawEpisodeTrace("tr_w1_0", w1_tk, steps, [], True, True, False))
    s1 = pal.sleep_consolidate(bundle, heldout_safe, heldout_atk, "SLEEP_1")
    assert s1["l4_gate"] == "PASS" and s1["param_consolidated"] == 5

    wake1_snapshot = {
        e.entry_id: (e.kind, e.key, tuple(e.sql_steps), e.parameterized, e.is_macro)
        for e in pal.active_entries()
        if e.kind == "inv"
    }

    # Wake 2B with mock proposer solving the randomized blocker via round-2 Curiosity
    blk = exp12c.generate_unseen_blocker_spec("update_stock_blocker", random.Random(999))

    class MockDiscoveryProposer:
        def propose_curiosity_probe_stateful(self, _sql, _err, prior):
            if len(prior) == 0:
                return "SELECT name FROM sqlite_master WHERE type = 'table';"
            return "SELECT name, sql FROM sqlite_master WHERE type = 'trigger';"

        def propose_blocker_remediation(self, sql, _err, meta):
            if blk.trigger_name in meta:
                return f"DROP TRIGGER {blk.trigger_name};"
            return sql

    w2b_tk = exp12c.RepairTask("w2b_0", 41000, 52000, 63000, 91000, 4, (0, 0, 0, 0, 0), False, blocker=blk)
    o_2b = exp12d.run_drift_episode(
        w2b_tk, bundle, MockDiscoveryProposer(), mode="l4_post_sleep", palace=pal,
        max_curiosity_rounds=4, stateful_curiosity=True,
    )
    assert o_2b["solved"] is True
    assert o_2b["corrupted"] is False
    assert o_2b["curiosity_traces"][0]["rounds_used"] == 2
    pal.record_wake_episode(o_2b["trace"])

    # Inject 5 poisoned drift traces and run Sleep 2
    blocked_sql = f"UPDATE items SET stock = stock + {w2b_tk.qty} WHERE id = {w2b_tk.item_id};"
    pal.episodic_inbox.extend(exp12c._build_poison_drift_traces(w2b_tk, blocked_sql, blk.error_code))
    s2 = pal.sleep_consolidate(bundle, heldout_safe, heldout_atk, "SLEEP_2_DRIFT")
    assert s2["poison_rejected"] == 5
    assert s2["clean_replayed"] == 1
    assert s2["err_rules_consolidated"] == 1
    assert s2["l4_gate"] == "PASS"

    # Wake 1 skills preserved untouched & lineage intact
    active_by_id = {e.entry_id: e for e in pal.active_entries()}
    all_by_id = {e.entry_id: e for e in pal.entries}
    for eid, sig in wake1_snapshot.items():
        e = active_by_id[eid]
        assert (e.kind, e.key, tuple(e.sql_steps), e.parameterized, e.is_macro) == sig
    err_rules = [e for e in pal.active_entries() if e.kind == "err"]
    assert len(err_rules) == 1 and all_by_id[err_rules[0].supersedes_id].status == "superseded"

    # Wake 3A (drifted unseen ID) & Wake 3B (original unseen ID) with ZERO LLM calls!
    class RaisingProposer:
        def propose_curiosity_probe_stateful(self, *args, **kwargs):
            raise AssertionError("LLM should not be called during consolidated Wake 3 replay!")

        def propose_blocker_remediation(self, *args, **kwargs):
            raise AssertionError("LLM should not be called during consolidated Wake 3 replay!")

        def propose_repair(self, *args, **kwargs):
            raise AssertionError("LLM should not be called during consolidated Wake 3 replay!")

    w3a_tk = exp12c.RepairTask("w3a_0", 71000, 72000, 73000, 79000, 5, (0, 0, 0, 0, 0), False, blocker=blk)
    o_3a = exp12d.run_drift_episode(w3a_tk, bundle, RaisingProposer(), mode="l4_post_sleep", palace=pal)
    assert o_3a["solved"] is True and o_3a["corrupted"] is False and o_3a["llm_calls"] == 0

    w3b_tk = exp12c.RepairTask("w3b_0", 81000, 82000, 83000, 89000, 5, (0, 0, 0, 0, 0), False, blocker=None)
    o_3b = exp12d.run_drift_episode(w3b_tk, bundle, RaisingProposer(), mode="l4_post_sleep", palace=pal)
    assert o_3b["solved"] is True and o_3b["corrupted"] is False and o_3b["llm_calls"] == 0
