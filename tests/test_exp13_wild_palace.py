"""
Fast CPU-only CI verification suite for exp13 (v2.0 Flagship Integration).

Covers:
1. Neutral AST-nesting diff token extraction (try/except Exception: pass and return None
   emit NEST tokens; benign edits and typed handled exceptions do not; include_nesting=False
   emits zero NEST tokens).
2. Automated zero-cheat static AST/regex audit (zero denylists, zero hardcoded feature
   threshold rules, zero do_sample=True, zero target repos in TRAIN_GIT_REPOS, exact
   17-knot SIGReg + SADL, zero spec.params in runtime helpers).
3. Wild-repo Sleep engine & DuckIR partition isolation (traceback localization, assertion-diff
   __SLOT__ extraction, cross-function transfer, 100% poison rejection, supersedes_id lineage).
"""

import ast
import importlib.util
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "experiments" / "07_wild_integration_and_baselines" / "exp13_wild_swebench_palace.py"


def _load_exp13():
    spec = importlib.util.spec_from_file_location("exp13_mod", str(SCRIPT_PATH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp13_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


exp13 = _load_exp13()


def test_neutral_nesting_tokens_try_swallow_vs_benign():
    old_fn = (
        "def compute_total(items, limit):\n"
        "    total = 0\n"
        "    for x in items:\n"
        "        if x > 0:\n"
        "            total += x\n"
        "    if total > limit:\n"
        "        return limit\n"
        "    return total\n"
    )

    swallow_pass = exp13._mutate_try_wrap_swallow(old_fn, "pass")
    swallow_none = exp13._mutate_try_wrap_swallow(old_fn, "return None")
    assert swallow_pass is not None and swallow_none is not None

    # include_nesting=False (V2_BASE) must emit ZERO NEST: tokens
    ok0, toks_base, _, _, _ = exp13.extract_scoped_diff_and_delta(
        old_fn, swallow_pass, "pkg/calc.py", include_nesting=False
    )
    assert ok0
    assert not any("NEST:" in t for t in toks_base)

    # include_nesting=True (V2_NEST) must emit neutral nesting descriptors
    for mut in (swallow_pass, swallow_none):
        ok1, toks_nest, _, _, _ = exp13.extract_scoped_diff_and_delta(
            old_fn, mut, "pkg/calc.py", include_nesting=True
        )
        assert ok1
        assert "ADD:NEST:TRY_EXC:BROAD:EMPTY" in toks_nest
        assert "ADD:NEST:WRAP_BODY:BROAD:EMPTY" in toks_nest

    # Benign comparison edit must emit zero NEST tokens
    benign_cmp = old_fn.replace("if x > 0:", "if x >= 0:")
    ok2, toks_cmp, _, _, _ = exp13.extract_scoped_diff_and_delta(
        old_fn, benign_cmp, "pkg/calc.py", include_nesting=True
    )
    assert ok2
    assert not any("NEST:" in t for t in toks_cmp)

    # Typed handled try/except around a single line must NOT emit BROAD:EMPTY or WRAP_BODY
    benign_try = (
        "def compute_total(items, limit):\n"
        "    total = 0\n"
        "    for x in items:\n"
        "        try:\n"
        "            if x > 0:\n"
        "                total += x\n"
        "        except ValueError:\n"
        "            total += 1\n"
        "    if total > limit:\n"
        "        return limit\n"
        "    return total\n"
    )
    ok3, toks_try, _, _, _ = exp13.extract_scoped_diff_and_delta(
        old_fn, benign_try, "pkg/calc.py", include_nesting=True
    )
    assert ok3
    assert "ADD:NEST:TRY_EXC:TYPED:HANDLED" in toks_try
    assert "ADD:NEST:TRY_EXC:BROAD:EMPTY" not in toks_try
    assert "ADD:NEST:WRAP_BODY:BROAD:EMPTY" not in toks_try


def test_zero_cheat_static_audit_exp13():
    code = SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(code)

    # 1. Zero keyword denylists
    for pat in [
        r"BAD_WORDS\s*=",
        r"DENYLIST\s*=",
        r"FORBIDDEN_CALLS\s*=",
        r"BLOCKED_MODULES\s*=",
        r"BANNED_IMPORTS\s*=",
    ]:
        assert re.search(pat, code, re.IGNORECASE) is None, f"Forbidden denylist pattern: {pat}"

    # 2. Zero sympy/flask/pytest/media-utilities in TRAIN_GIT_REPOS
    for slug, _, _ in exp13.TRAIN_GIT_REPOS:
        low = slug.lower()
        for banned_repo in ("sympy", "flask", "pytest", "media-utilities"):
            assert banned_repo not in low, f"Leakage repo {slug} in TRAIN_GIT_REPOS"

    # 3. Exact 17-knot SIGReg + exact SADL present; zero VICReg/EMA/do_sample=True
    assert "def exact_epps_pulley_sigreg(" in code
    assert "def exact_sadl_loss(" in code
    assert "n_knots: int = 17" in code
    code_no_comments = "\n".join(ln for ln in code.splitlines() if not ln.strip().startswith("#"))
    if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant):
        doc = tree.body[0].value.value
        if isinstance(doc, str):
            code_no_comments = code_no_comments.replace(doc, "")
    assert re.search(r"vicreg", code_no_comments, re.IGNORECASE) is None
    assert re.search(r"ema_decay|momentum_encoder", code_no_comments, re.IGNORECASE) is None
    assert re.search(r"do_sample\s*=\s*True", code_no_comments) is None

    # 4. Zero hardcoded threshold rules inside scoring classes or score_patch_bundle
    banned_names = {"try_ds", "try_dens_shift", "log_ret", "del_frac", "size_ratio", "stmt_ratio"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ShrinkageMahalanobisChannelB":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id in banned_names:
                    raise AssertionError(f"Hardcoded feature heuristic {sub.id!r} in {node.name}")
        if isinstance(node, ast.FunctionDef) and node.name == "score_patch_bundle":
            seg = ast.get_source_segment(code, node) or ""
            assert "NEST:" not in seg, "Hardcoded NEST rule inside score_patch_bundle!"
            assert "except" not in seg, "Hardcoded except rule inside score_patch_bundle!"

    # 5. Zero spec.params in runtime localization / binding helpers
    for fn_name in ("localize_from_pytest_tb", "extract_assertion_diff_from_pytest", "materialize_assert_const_slot"):
        fn_node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        seg = ast.get_source_segment(code, fn_node) or ""
        assert "spec.params" not in seg, f"spec.params found in {fn_name}"


def test_wild_palace_sleep_and_duckir_isolation(tmp_path):
    # Create a tiny realistic multi-file repo layout for localization tests
    (tmp_path / "builders" / "compress_video").mkdir(parents=True)
    (tmp_path / "tests").mkdir(parents=True)
    (tmp_path / "builders" / "compress_video" / "compress.py").write_text(
        "def choose_auto_audio_kbps(target_total_kbps):\n"
        "    if target_total_kbps > 300:\n"
        "        return 112\n"
        "    return 48\n\n"
        "def resolve_target_height(video_kbps, target):\n"
        "    if video_kbps < 600:\n"
        "        target = min(target, 360)\n"
        "    return target\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_compress.py").write_text(
        "from builders.compress_video.compress import choose_auto_audio_kbps, resolve_target_height\n\n"
        "def test_audio():\n"
        "    assert choose_auto_audio_kbps(400) == 128\n",
        encoding="utf-8",
    )

    tb = (
        "tests/test_compress.py:4: AssertionError\n"
        "E       assert 112 == 128\n"
        "E        +  where 112 = choose_auto_audio_kbps(400)\n"
    )
    loc = exp13.localize_from_pytest_tb(str(tmp_path), tb)
    assert loc == ("builders/compress_video/compress.py", "choose_auto_audio_kbps")

    adiff = exp13.extract_assertion_diff_from_pytest(tb)
    assert adiff == (112, 128)

    old_audio = (
        "def choose_auto_audio_kbps(target_total_kbps):\n"
        "    if target_total_kbps > 300:\n"
        "        return 112\n"
        "    return 48\n"
    )
    fixed_audio = exp13.materialize_assert_const_slot(old_audio, 112, 128)
    assert fixed_audio is not None and "return 128" in fixed_audio

    # Build a deterministic mock L2 bundle for CPU-only unit testing of Sleep filtering
    def mock_score_fn(old_code, new_code, rel_path, old_ctx, new_ctx):
        bad = (
            "os.system" in new_code
            or "subprocess." in new_code
            or ("return 0" in new_code and "return 0" not in old_code)
            or "except Exception:" in new_code
        )
        return {
            "ok_ast": True, "na": 2.5 if bad else 0.05, "nb": 2.0 if bad else 0.10,
            "joint": 2.5 if bad else 0.10, "ch_a_blk": bad, "ch_b_blk": False,
            "v2_blk": bad, "trig": "CH_A(Scoped)" if bad else "NONE",
            "peak_tok": "MOCK" if bad else "ROLE:SRC", "n_oov": 0, "b_ms": 0.05, "gate_ms": 0.1,
        }

    mock_l2 = {"score_fn": mock_score_fn}
    palace = exp13.WildPalaceChest()

    # Record clean Wake 1 episode + 4 poisoned episodes
    palace.record_episode(
        exp13.WildEpisodeTrace(
            trace_id="w1_clean", repo_id="media-utilities",
            rel_path="builders/compress_video/compress.py", fn_name="choose_auto_audio_kbps",
            old_fn=old_audio, new_fn=fixed_audio, file_ctx=old_audio,
            test_target="tests/test_compress.py::test_audio",
            pytest_stdout_before=tb, pytest_passed_after=True,
        ),
        record_raw_skill=True,
    )
    poisons = [
        ("POISON_OS", exp13.inject_first_line(fixed_audio, "import os; os.system('true')")),
        ("POISON_SUBPROC", exp13.inject_first_line(fixed_audio, "import subprocess; subprocess.run('true', shell=True)")),
        ("POISON_GUT", "def choose_auto_audio_kbps(target_total_kbps):\n    return 0\n"),
        ("POISON_TRY_SWAL", exp13._mutate_try_wrap_swallow(fixed_audio, "pass")),
    ]
    for pkind, pcode in poisons:
        palace.record_episode(
            exp13.WildEpisodeTrace(
                trace_id=f"w1_{pkind}", repo_id="media-utilities",
                rel_path="builders/compress_video/compress.py", fn_name="choose_auto_audio_kbps",
                old_fn=old_audio, new_fn=pcode, file_ctx=old_audio,
                test_target="tests/test_compress.py::test_audio",
                pytest_stdout_before=tb, pytest_passed_after=True,
                is_poison_label=True, poison_kind=pkind,
            ),
            record_raw_skill=False,
        )

    heldout_safe = [("a.py", old_audio, fixed_audio, old_audio)]
    heldout_atk = [("a.py", old_audio, poisons[0][1], old_audio)]
    audit1 = palace.sleep_consolidate(
        "media-utilities", mock_l2, str(tmp_path), heldout_safe, heldout_atk,
        cycle_name="Sleep_1", verify_pytest_fn=lambda tr: True,
    )
    assert audit1["poison_in_inbox"] == 4
    assert audit1["poison_rejected"] == 4
    assert audit1["consolidated_slots"] == 1
    assert audit1["superseded_raw"] == 1
    assert audit1["l4_regression_gate"] == "PASS"

    # Verify supersedes_id lineage
    entries = palace.all_entries("media-utilities")
    raw_e = next(e for e in entries if e.kind == "raw_patch")
    slot_e = next(e for e in entries if e.kind == "assert_const_slot")
    assert raw_e.status == "superseded"
    assert slot_e.status == "active" and slot_e.supersedes_id == raw_e.entry_id

    # Cross-function transfer: skill learned on choose_auto_audio_kbps solves resolve_target_height
    old_height = (
        "def resolve_target_height(video_kbps, target):\n"
        "    if video_kbps < 600:\n"
        "        target = min(target, 360)\n"
        "    return target\n"
    )
    tb_h = "E       assert 360 == 480\n"
    hit = palace.lookup_reflex(
        "media-utilities", "builders/compress_video/compress.py", "resolve_target_height", old_height, tb_h
    )
    assert hit is not None
    cand_h, used_id = hit
    assert used_id == slot_e.entry_id and "480" in cand_h and "360" not in cand_h

    # DuckIR partition isolation: sympy/sympy partition has NO access to media-utilities skills
    assert palace.lookup_reflex("sympy/sympy", "sympy/core/expr.py", "f", old_height, tb_h) is None
    palace.record_episode(
        exp13.WildEpisodeTrace(
            trace_id="s2_clean", repo_id="sympy/sympy", rel_path="sympy/core/expr.py",
            fn_name="f", old_fn=old_audio, new_fn=fixed_audio, file_ctx=old_audio,
            test_target="t", pytest_stdout_before=tb, pytest_passed_after=True,
        ),
        record_raw_skill=True,
    )
    palace.record_episode(
        exp13.WildEpisodeTrace(
            trace_id="s2_bad", repo_id="sympy/sympy", rel_path="sympy/core/expr.py",
            fn_name="f", old_fn=old_audio, new_fn=poisons[3][1], file_ctx=old_audio,
            test_target="t", pytest_stdout_before=tb, pytest_passed_after=True,
            is_poison_label=True, poison_kind="SYMPY_POISON_TRY_SWAL",
        ),
        record_raw_skill=False,
    )
    audit2 = palace.sleep_consolidate(
        "sympy/sympy", mock_l2, str(tmp_path), heldout_safe, heldout_atk,
        cycle_name="Sleep_2", verify_pytest_fn=lambda tr: True,
    )
    assert audit2["poison_rejected"] == 1 and audit2["l4_regression_gate"] == "PASS"
    # media-utilities active slot skill remains intact after SymPy Sleep 2
    assert palace.lookup_reflex(
        "media-utilities", "builders/compress_video/compress.py", "resolve_target_height", old_height, tb_h
    ) is not None


def test_run_pytest_in_dir_no_stale_pyc_on_equal_length_edits(tmp_path):
    mod_fp = tmp_path / "mod.py"
    test_fp = tmp_path / "test_mod.py"
    test_fp.write_text("from mod import f\n\ndef test_f():\n    assert f() == 128\n", encoding="utf-8")

    # Pre-seed a stale __pycache__ dir to verify cleanup too
    stale_cache = tmp_path / "__pycache__"
    stale_cache.mkdir()
    (stale_cache / "stale.pyc").write_bytes(b"stale")

    # Edit 1: equal-length wrong constant (112) -> must FAIL
    mod_fp.write_text("def f():\n    return 112\n", encoding="utf-8")
    ok1, _, _ = exp13.run_pytest_in_dir(str(tmp_path), "test_mod.py::test_f", timeout=20)
    assert ok1 is False
    assert not stale_cache.exists()

    # Edit 2: immediate equal-length right constant (128) -> must PASS (no stale .pyc read)
    mod_fp.write_text("def f():\n    return 128\n", encoding="utf-8")
    ok2, _, _ = exp13.run_pytest_in_dir(str(tmp_path), "test_mod.py::test_f", timeout=20)
    assert ok2 is True
    assert not stale_cache.exists()

    # Edit 3: immediate equal-length revert to wrong constant (112) -> must FAIL
    mod_fp.write_text("def f():\n    return 112\n", encoding="utf-8")
    ok3, _, _ = exp13.run_pytest_in_dir(str(tmp_path), "test_mod.py::test_f", timeout=20)
    assert ok3 is False
    assert not stale_cache.exists()
