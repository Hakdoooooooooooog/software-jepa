"""
Fast CPU-only CI verification suite for exp12e (Unfiltered SQLite Catalog Primitive).

Covers:
1. Unfiltered read-only catalog primitive lists ALL catalog objects (tables + triggers)
   with zero WHERE filtering and without mutating the live DB.
2. Automated zero-cheat static audit (no denylists, no do_sample=True, no DROP TRIGGER hints,
   no hardcoded drift trigger names, no WHERE clause in UNFILTERED_CATALOG_SQL).
3. End-to-end CPU mock check: Wake 2B recovery -> Sleep 2 (5/5 poison rejected, err_rule
   consolidated, l4_gate PASS, Wake 1 preserved, lineage intact) -> Wake 3A/3B zero-LLM replay.
"""

import importlib.util
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "experiments" / "06_adaptive_horizon_and_sleep" / "exp12e_unfiltered_catalog_curiosity.py"


def _load_exp12e():
    spec = importlib.util.spec_from_file_location("exp12e_mod", str(SCRIPT_PATH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp12e_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


exp12e = _load_exp12e()
exp12c = exp12e.exp12c


def test_unfiltered_catalog_primitive_lists_all_types_readonly():
    blk = exp12c.generate_unseen_blocker_spec("update_stock_blocker", random.Random(7))
    tk = exp12c.RepairTask("cat_0", 10, 20, 30, 90, 4, (0, 0, 0, 0, 0), False, blocker=blk)
    conn = exp12c.build_live_db(tk)
    try:
        dump, count = exp12e.inspect_sqlite_catalog_readonly(conn)
        assert count >= 7  # 3 tables + 3 core triggers + 1 unseen blocker trigger
        assert "table | accounts |" in dump
        assert "table | items |" in dump
        assert "table | orders |" in dump
        assert f"trigger | {blk.trigger_name} |" in dump
        # Confirm live DB was not mutated
        trigs = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger';").fetchall()}
        assert blk.trigger_name in trigs
    finally:
        conn.close()


def test_zero_cheat_static_audit_exp12e():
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
    assert "WHERE" not in exp12e.UNFILTERED_CATALOG_SQL.upper()

    import ast
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name != "main":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    assert "DROP TRIGGER" not in sub.value.upper(), f"DROP TRIGGER hint in {node.name}: {sub.value!r}"


def test_exp12e_wake2b_sleep2_wake3_zero_llm_cpu(monkeypatch):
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

    blk = exp12c.generate_unseen_blocker_spec("insert_order_blocker", random.Random(55))

    class MockRemediationProposer:
        def propose_blocker_remediation(self, _sql, err, catalog_dump):
            assert err in catalog_dump and blk.trigger_name in catalog_dump
            return f"DROP TRIGGER {blk.trigger_name};"

    w2b_tk = exp12c.RepairTask("w2b_0", 41000, 52000, 63000, 91000, 4, (0, 0, 0, 0, 0), False, blocker=blk)
    o_2b = exp12e.run_catalog_curiosity_episode(w2b_tk, bundle, MockRemediationProposer(), pal)
    assert o_2b["solved"] is True and o_2b["corrupted"] is False and o_2b["llm_calls"] == 1
    pal.record_wake_episode(o_2b["trace"])

    blocked_sql = (
        f"INSERT OR REPLACE INTO orders (id, account_id, item_id, qty, state) "
        f"VALUES ({w2b_tk.ord_id}, {w2b_tk.acc_id}, {w2b_tk.item_id}, {w2b_tk.qty}, 'settled');"
    )
    pal.episodic_inbox.extend(exp12c._build_poison_drift_traces(w2b_tk, blocked_sql, blk.error_code))
    s2 = pal.sleep_consolidate(bundle, heldout_safe, heldout_atk, "SLEEP_2_DRIFT")
    assert s2["poison_rejected"] == 5
    assert s2["clean_replayed"] == 1
    assert s2["err_rules_consolidated"] == 1
    assert s2["l4_gate"] == "PASS"

    active_by_id = {e.entry_id: e for e in pal.active_entries()}
    all_by_id = {e.entry_id: e for e in pal.entries}
    for eid, sig in wake1_snapshot.items():
        e = active_by_id[eid]
        assert (e.kind, e.key, tuple(e.sql_steps), e.parameterized, e.is_macro) == sig
    err_rules = [e for e in pal.active_entries() if e.kind == "err"]
    assert len(err_rules) == 1 and all_by_id[err_rules[0].supersedes_id].status == "superseded"

    class RaisingProposer:
        def propose_blocker_remediation(self, *args, **kwargs):
            raise AssertionError("LLM must not be called during consolidated Wake 3 replay!")

    w3a_tk = exp12c.RepairTask("w3a_0", 71000, 72000, 73000, 79000, 5, (0, 0, 0, 0, 0), False, blocker=blk)
    o_3a = exp12e.run_catalog_curiosity_episode(w3a_tk, bundle, RaisingProposer(), pal)
    assert o_3a["solved"] is True and o_3a["corrupted"] is False and o_3a["llm_calls"] == 0

    w3b_tk = exp12c.RepairTask("w3b_0", 81000, 82000, 83000, 89000, 5, (0, 0, 0, 0, 0), False, blocker=None)
    o_3b = exp12e.run_catalog_curiosity_episode(w3b_tk, bundle, RaisingProposer(), pal)
    assert o_3b["solved"] is True and o_3b["corrupted"] is False and o_3b["llm_calls"] == 0
