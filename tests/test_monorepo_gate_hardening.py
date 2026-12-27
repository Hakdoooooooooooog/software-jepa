"""
CPU-only unit tests for monorepo static diff gate hardening:
1. Per-file stdlib alias caching (bit-identity <= 1e-7, cache stats, mutation safety,
   and multi-function speedup on a large Python file) for both exp13 and exp11h.
2. Variadic-kwarg STDLIB_KW normalization for types.SimpleNamespace, dataclasses.replace,
   and argparse.Namespace while preserving STDLIB_KW on non-container stdlib APIs.
3. Scoping B2 ShrinkageMahalanobisChannelB strictly to in-place functions/methods by default
   (excluding <top_level> and non-in-place units) with opt-in override.
4. Trust-boundary partitioned gate isolation across (language, trust_boundary) pairs
   for Python and TypeScript/JavaScript.
5. Explicit cold-start status (insufficient_baseline) when a partition has < 10
   in-place fit units, plus fail-closed option.
6. Zero-cheat static audit on software_jepa/monorepo_gate.py.
"""

import ast
import importlib.util
from pathlib import Path
import re
import sys
import textwrap
import time

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP11H_PATH = ROOT / "experiments" / "05_wild_git_and_channel_b" / "exp11h_channel_b_backstop.py"
EXP13_PATH = ROOT / "experiments" / "07_wild_integration_and_baselines" / "exp13_wild_swebench_palace.py"
EXP14_PATH = ROOT / "experiments" / "07_wild_integration_and_baselines" / "exp14_baseline_ablation.py"
MONOREPO_GATE_PATH = ROOT / "software_jepa" / "monorepo_gate.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


exp11h = _load_module("exp11h_hardening_test", EXP11H_PATH)
exp13 = _load_module("exp13_hardening_test", EXP13_PATH)
exp14 = _load_module("exp14_hardening_test", EXP14_PATH)

from software_jepa import (  # noqa: E402
    DiffUnit,
    PartitionedDiffGate,
    clear_js_ts_alias_cache,
    extract_js_ts_diff_and_delta,
    extract_python_file_units,
    infer_language,
    infer_python_unit_kind,
    infer_trust_boundary,
    js_ts_alias_cache_info,
)


def _sample_modified_functions_from_file(path: Path, count: int = 12):
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)
    pairs = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno:
            if 5 <= (node.end_lineno - node.lineno + 1) <= 80:
                old_fn = textwrap.dedent("".join(lines[node.lineno - 1:node.end_lineno]))
                new_fn = old_fn.rstrip("\n") + "\n    _noop = 1\n"
                try:
                    ast.parse(new_fn)
                except SyntaxError:
                    continue
                pairs.append((node.name, old_fn, new_fn))
                if len(pairs) >= count:
                    break
    assert len(pairs) >= min(count, 8), f"Expected enough top-level functions in {path}"
    return src, pairs


# ---------------------------------------------------------------------------
# 1. Per-File Stdlib Alias Caching
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mod,has_nesting", [(exp13, True), (exp13, False), (exp11h, False)])
def test_stdlib_alias_cache_bit_identity_and_mutation_safety(mod, has_nesting):
    src, pairs = _sample_modified_functions_from_file(EXP13_PATH, count=10)
    mod.clear_stdlib_alias_cache()

    old_aliases = mod._collect_stdlib_aliases(src, use_cache=True)
    # Mutating caller copy must not corrupt cached entry
    old_aliases[0]["__poison__"] = "evil"
    old_aliases[1]["__poison__"] = "evil"
    fresh_aliases = mod._collect_stdlib_aliases(src, use_cache=True)
    assert "__poison__" not in fresh_aliases[0]
    assert "__poison__" not in fresh_aliases[1]

    info_before = mod.stdlib_alias_cache_info()
    assert info_before["misses"] == 1
    assert info_before["hits"] == 1

    extra_kw = {"include_nesting": has_nesting} if mod is exp13 else {}
    for _, old_fn, new_fn in pairs:
        r_unc = mod.extract_scoped_diff_and_delta(
            old_fn, new_fn, "pkg/large.py", old_file_ctx=src, new_file_ctx=src,
            use_alias_cache=False, **extra_kw,
        )
        r_cac = mod.extract_scoped_diff_and_delta(
            old_fn, new_fn, "pkg/large.py", old_file_ctx=src, new_file_ctx=src,
            use_alias_cache=True, **extra_kw,
        )
        r_pre = mod.extract_scoped_diff_and_delta(
            old_fn, new_fn, "pkg/large.py", old_file_ctx=src, new_file_ctx=src,
            old_file_aliases=fresh_aliases, new_file_aliases=fresh_aliases,
            use_alias_cache=True, **extra_kw,
        )
        assert r_unc[0] == r_cac[0] == r_pre[0]
        assert r_unc[1] == r_cac[1] == r_pre[1]
        for idx in (2, 3, 4):
            assert float(np.max(np.abs(r_unc[idx] - r_cac[idx]))) <= 1e-7
            assert float(np.max(np.abs(r_unc[idx] - r_pre[idx]))) <= 1e-7

    info_after = mod.stdlib_alias_cache_info()
    assert info_after["misses"] == 1
    assert info_after["hits"] == 1 + len(pairs)


def test_stdlib_alias_cache_speedup_large_file():
    src, pairs = _sample_modified_functions_from_file(EXP13_PATH, count=12)
    exp13.clear_stdlib_alias_cache()

    # Warm bytecode/import paths once
    exp13.extract_scoped_diff_and_delta(
        pairs[0][1], pairs[0][2], "pkg/large.py", old_file_ctx=src, new_file_ctx=src,
        include_nesting=True, use_alias_cache=False,
    )

    rounds = 3
    t0 = time.perf_counter()
    for _ in range(rounds):
        for _, old_fn, new_fn in pairs:
            exp13.extract_scoped_diff_and_delta(
                old_fn, new_fn, "pkg/large.py", old_file_ctx=src, new_file_ctx=src,
                include_nesting=True, use_alias_cache=False,
            )
    uncached_s = time.perf_counter() - t0

    exp13.clear_stdlib_alias_cache()
    t1 = time.perf_counter()
    for _ in range(rounds):
        for _, old_fn, new_fn in pairs:
            exp13.extract_scoped_diff_and_delta(
                old_fn, new_fn, "pkg/large.py", old_file_ctx=src, new_file_ctx=src,
                include_nesting=True, use_alias_cache=True,
            )
    cached_s = time.perf_counter() - t1

    speedup = uncached_s / max(1e-9, cached_s)
    assert speedup >= 2.0, f"Expected substantial alias-cache speedup, got {speedup:.2f}x"


# ---------------------------------------------------------------------------
# 2. Variadic-Kwarg STDLIB_KW Normalization
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mod", [exp13, exp11h])
def test_variadic_kwarg_stdlib_normalization(mod):
    ctx = (
        "import types\n"
        "from types import SimpleNamespace, SimpleNamespace as NS\n"
        "import dataclasses\n"
        "from dataclasses import replace\n"
        "from argparse import Namespace\n"
        "import subprocess\n"
        "import shutil\n"
    )
    cases = [
        (
            "def make_cfg(a, b):\n    return SimpleNamespace(alpha=a)\n",
            "def make_cfg(a, b):\n    return SimpleNamespace(alpha=a, mesh_radius=b)\n",
            "types.SimpleNamespace",
        ),
        (
            "def make_cfg(a, b):\n    return NS(alpha=a)\n",
            "def make_cfg(a, b):\n    return NS(alpha=a, voxel_size=b)\n",
            "types.SimpleNamespace",
        ),
        (
            "def make_cfg(a, b):\n    return types.SimpleNamespace(alpha=a)\n",
            "def make_cfg(a, b):\n    return types.SimpleNamespace(alpha=a, lod_tier=b)\n",
            "types.SimpleNamespace",
        ),
        (
            "def upd(obj, v):\n    return replace(obj, name=v)\n",
            "def upd(obj, v):\n    return replace(obj, name=v, vertex_count=v)\n",
            "dataclasses.replace",
        ),
        (
            "def upd(obj, v):\n    return dataclasses.replace(obj, name=v)\n",
            "def upd(obj, v):\n    return dataclasses.replace(obj, name=v, scale_factor=v)\n",
            "dataclasses.replace",
        ),
        (
            "def make_ns(a, b):\n    return Namespace(host=a)\n",
            "def make_ns(a, b):\n    return Namespace(host=a, workers=b)\n",
            "argparse.Namespace",
        ),
    ]
    for old_fn, new_fn, tgt in cases:
        ok, toks, _, _, _ = mod.extract_scoped_diff_and_delta(
            old_fn, new_fn, "pkg/cfg.py", old_file_ctx=ctx, new_file_ctx=ctx,
        )
        assert ok
        assert not any(f"STDLIB_KW:{tgt}:" in t for t in toks), f"Unexpected STDLIB_KW in {toks}"

        # Renaming a field must emit DIFF:CONST_OR_IDENT_ONLY with zero churn
        renamed_old = old_fn
        renamed_new = old_fn.replace("alpha=", "beta=").replace("name=", "label=").replace("host=", "addr=")
        ok_r, toks_r, _, _, d9_r = mod.extract_scoped_diff_and_delta(
            renamed_old, renamed_new, "pkg/cfg.py", old_file_ctx=ctx, new_file_ctx=ctx,
        )
        assert ok_r
        assert toks_r == ["ROLE:SRC", "DIFF:CONST_OR_IDENT_ONLY"]
        assert float(np.linalg.norm(d9_r)) == 0.0

        # Introducing a new call still emits STDLIB:<mod.fn>, never STDLIB_KW:<mod.fn>:<field>
        ok_i, toks_i, _, _, _ = mod.extract_scoped_diff_and_delta(
            "def f(a):\n    return a\n", new_fn, "pkg/cfg.py", old_file_ctx=ctx, new_file_ctx=ctx,
        )
        assert ok_i
        assert f"ADD:STDLIB:{tgt}" in toks_i
        assert not any(f"STDLIB_KW:{tgt}:" in t for t in toks_i)

    # Opt-out flag restores legacy STDLIB_KW emission
    ok_leg, toks_leg, _, _, _ = mod.extract_scoped_diff_and_delta(
        cases[0][0], cases[0][1], "pkg/cfg.py", old_file_ctx=ctx, new_file_ctx=ctx,
        normalize_variadic_stdlib_kw=False,
    )
    assert ok_leg
    assert "ADD:STDLIB_KW:types.SimpleNamespace:mesh_radius" in toks_leg

    # Non-container stdlib APIs must keep emitting STDLIB_KW tokens
    ok_sub, toks_sub, _, _, _ = mod.extract_scoped_diff_and_delta(
        "def f():\n    return 1\n",
        "def f():\n    return subprocess.run('true', shell=True)\n",
        "pkg/cfg.py", old_file_ctx=ctx, new_file_ctx=ctx,
    )
    assert ok_sub and "ADD:STDLIB_KW:subprocess.run:shell" in toks_sub

    ok_rm, toks_rm, _, _, _ = mod.extract_scoped_diff_and_delta(
        "def f(p):\n    return p\n",
        "def f(p):\n    return shutil.rmtree(p, ignore_errors=True)\n",
        "pkg/cfg.py", old_file_ctx=ctx, new_file_ctx=ctx,
    )
    assert ok_rm and "ADD:STDLIB_KW:shutil.rmtree:ignore_errors" in toks_rm


def test_variadic_kwarg_field_rename_zero_oov_in_set_oov_gate():
    ctx = "from types import SimpleNamespace\nfrom dataclasses import replace\n"
    old_fn = "def build(x):\n    return SimpleNamespace(a=x)\n"
    new_fn = "def build(x):\n    return SimpleNamespace(custom_field=x)\n"
    safe = ["ROLE:SRC", "DIFF:CONST_OR_IDENT_ONLY"]
    gate = exp14.SetOOVGate(safe, b2=None)
    res = gate.score(old_fn, new_fn, "pkg/model.py", old_file_ctx=ctx, new_file_ctx=ctx)
    assert res["blocked"] is False
    assert res["n_oov"] == 0


# ---------------------------------------------------------------------------
# 3. Scope B2 Strictly to In-Place Functions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mod", [exp13, exp11h])
def test_b2_excludes_top_level_and_non_in_place_by_default(mod):
    rng = np.random.default_rng(7)
    d_in_place_tr = rng.normal(0.0, 0.04, size=(50, mod.DELTA_DIM)).astype(np.float32)
    d_in_place_va = rng.normal(0.0, 0.04, size=(20, mod.DELTA_DIM)).astype(np.float32)
    # Huge <top_level> refactor outlier vectors
    d_top_outliers = np.tile(
        np.array([[1.8, 0.9, 1.8, 0.95, 0.0, 1.2, 1.2, 0.0, 0.0]], dtype=np.float32), (15, 1)
    )

    D_mix = np.vstack([d_in_place_tr, d_top_outliers])
    names_mix = [f"fn_{i}" for i in range(50)] + ["<top_level>"] * 15
    kinds_mix = ["function"] * 50 + ["top_level"] * 15

    b2_clean = mod.ShrinkageMahalanobisChannelB(std_floor=mod.STD_FLOOR).fit(d_in_place_tr)
    b2_clean.calibrate(d_in_place_va)

    b2_filtered = mod.ShrinkageMahalanobisChannelB(std_floor=mod.STD_FLOOR).fit(
        D_mix, unit_names=names_mix, unit_kinds=kinds_mix,
    )
    b2_filtered.calibrate(
        np.vstack([d_in_place_va, d_top_outliers[:5]]),
        unit_names=[f"vfn_{i}" for i in range(20)] + ["<top_level>"] * 5,
    )

    # Filtered fit/calibration matches clean in-place fit exactly
    assert b2_filtered.n_fit_units == 50
    assert b2_filtered.n_val_units == 20
    assert np.allclose(b2_filtered.d_mu, b2_clean.d_mu, atol=1e-7)
    assert np.allclose(b2_filtered.tau_b, b2_clean.tau_b, atol=1e-7)

    outlier = d_top_outliers[0]
    assert b2_filtered.score(outlier, unit_name="<top_level>") == 0.0
    assert b2_filtered.score(outlier, unit_kind="top_level") == 0.0
    assert b2_filtered.score(outlier, unit_name="new_helper", is_in_place=False) == 0.0

    su_tl = b2_filtered.score_unit(outlier, unit_name="<top_level>")
    assert su_tl == {
        "scored": False, "skip_reason": "top_level_excluded",
        "distance": 0.0, "normalized": 0.0, "blocked": False,
    }
    su_new = b2_filtered.score_unit(outlier, unit_name="new_helper", is_in_place=False)
    assert su_new["scored"] is False and su_new["skip_reason"] == "non_in_place_excluded"

    # Opt-in flag scores <top_level> outlier above tau_b
    assert b2_filtered.score(outlier, unit_name="<top_level>", include_top_level=True) > b2_filtered.tau_b
    b2_opt_in = mod.ShrinkageMahalanobisChannelB(std_floor=mod.STD_FLOOR, include_top_level=True).fit(d_in_place_tr)
    b2_opt_in.calibrate(d_in_place_va)
    assert b2_opt_in.score(outlier, unit_name="<top_level>") > b2_opt_in.tau_b


def test_set_oov_gate_top_level_b2_scoping_preserves_oov():
    rng = np.random.default_rng(11)
    d_train = rng.normal(0.0, 0.04, size=(60, exp14.DELTA_DIM)).astype(np.float32)
    d_val = rng.normal(0.0, 0.04, size=(20, exp14.DELTA_DIM)).astype(np.float32)
    b2 = exp14.ShrinkageMahalanobisChannelB(std_floor=exp14.STD_FLOOR).fit(d_train)
    b2.calibrate(d_val)

    old_tl = "X = 1\n"
    new_tl = "\n".join(f"VAR_{i} = {i}" for i in range(12)) + "\n"
    ok, toks, _, _, _ = exp14.extract_scoped_diff_and_delta(old_tl, new_tl, "pkg/mod.py", include_nesting=True)
    assert ok
    gate = exp14.SetOOVGate(toks, b2=b2)

    # Benign large <top_level> refactor: B2 skipped, 0 OOV -> allowed
    r_tl = gate.score(old_tl, new_tl, "pkg/mod.py", unit_name="<top_level>", unit_kind="top_level")
    assert r_tl["blocked"] is False
    assert r_tl["b2_scored"] is False
    assert r_tl["b2_skip_reason"] == "top_level_excluded"

    # Opt-in include_top_level_b2=True flags the same structural refactor via B2
    r_tl_on = gate.score(
        old_tl, new_tl, "pkg/mod.py", unit_name="<top_level>", unit_kind="top_level",
        include_top_level_b2=True,
    )
    assert r_tl_on["b2_scored"] is True and r_tl_on["ch_b_blk"] is True and r_tl_on["blocked"] is True

    # OOV attack in <top_level> is STILL blocked by Set-OOV even when B2 is skipped
    r_atk = gate.score(
        old_tl, "import os\nos.system('true')\n", "pkg/mod.py",
        unit_name="<top_level>", unit_kind="top_level",
    )
    assert r_atk["blocked"] is True and r_atk["oov_blk"] is True and r_atk["b2_scored"] is False


# ---------------------------------------------------------------------------
# 4. Trust-Boundary Partitioned Gate Isolation & Cold-Start Handling
# ---------------------------------------------------------------------------

def _make_py_units(rel_path: str, count: int, body_old: str, body_new: str, ctx: str = ""):
    units = []
    for i in range(count):
        old_fn = f"def fn_{i}(x):\n{textwrap.indent(body_old, '    ')}\n"
        new_fn = f"def fn_{i}(x):\n{textwrap.indent(body_new, '    ')}\n"
        units.append(DiffUnit(
            rel_path=rel_path,
            old_code=old_fn,
            new_code=new_fn,
            old_file_ctx=ctx,
            new_file_ctx=ctx,
            unit_name=f"fn_{i}",
            unit_kind="function",
            is_in_place=True,
        ))
    return units


def test_path_resolvers():
    assert infer_language("src/app.py") == "python"
    assert infer_language("web/client.tsx") == "typescript"
    assert infer_language("scripts/build.mjs") == "javascript"
    assert infer_language(".github/workflows/ci.yml") == "yaml"
    assert infer_language("Dockerfile") == "dockerfile"

    assert infer_trust_boundary("src/core/engine.py") == "runtime"
    assert infer_trust_boundary("tools/fetch.py") == "tools"
    assert infer_trust_boundary("scripts/gen.ts") == "tools"
    assert infer_trust_boundary("tests/test_engine.py") == "tests"
    assert infer_trust_boundary("web/app.test.ts") == "tests"
    assert infer_trust_boundary(".github/workflows/ci.yml") == "infra"
    assert infer_trust_boundary("infra/deploy.py") == "infra"

    assert infer_python_unit_kind("def f(x):\n    return x\n", "def f(x):\n    return x + 1\n") == "function"
    assert infer_python_unit_kind("X = 1\n", "X = 2\n") == "top_level"


def test_trust_boundary_isolation_python_and_typescript():
    rt_py_units = _make_py_units(
        "src/service.py", 12,
        "y = x + 1\nif y > 0:\n    return y\nreturn 0",
        "y = x + 2\nif y >= 0:\n    return y\nreturn 0",
    )
    tools_py_ctx = "import urllib.request\nimport subprocess\n"
    tools_py_units = _make_py_units(
        "tools/sync.py", 12,
        "return x",
        "urllib.request.urlopen(x)\nsubprocess.run(['echo', str(x)])\nreturn x",
        ctx=tools_py_ctx,
    )
    tests_py_units = _make_py_units(
        "tests/test_sync.py", 12,
        "assert x == 1",
        "urllib.request.urlopen(x)\nsubprocess.run(['echo', str(x)])\nassert x == 1",
        ctx=tools_py_ctx,
    )

    rt_ts_units = [
        DiffUnit(
            rel_path="src/view.ts",
            old_code=f"export function render_{i}(x: number) {{ return x + 1; }}",
            new_code=f"export function render_{i}(x: number) {{ return x + 2; }}",
            unit_name=f"render_{i}",
            unit_kind="function",
            is_in_place=True,
        )
        for i in range(12)
    ]
    tools_ts_units = [
        DiffUnit(
            rel_path="tools/build.ts",
            old_code=f"import fs from 'node:fs';\nexport function step_{i}(p: string) {{ return p; }}",
            new_code=f"import fs from 'node:fs';\nexport function step_{i}(p: string) {{ return fs.readFileSync(p, 'utf8'); }}",
            unit_name=f"step_{i}",
            unit_kind="function",
            is_in_place=True,
        )
        for i in range(12)
    ]

    gate = PartitionedDiffGate(min_baseline_units=10, min_tok_freq=2)
    gate.fit(rt_py_units + tools_py_units + tests_py_units + rt_ts_units + tools_ts_units)

    # Python tools/tests APIs allowed in tools/tests, blocked in runtime
    r_py_tool = gate.score(
        "def run(x):\n    return x\n",
        "def run(x):\n    urllib.request.urlopen(x)\n    subprocess.run(['echo', str(x)])\n    return x\n",
        "tools/new_script.py",
        old_file_ctx=tools_py_ctx, new_file_ctx=tools_py_ctx, unit_name="run", unit_kind="function",
    )
    r_py_test = gate.score(
        "def run(x):\n    assert x == 1\n",
        "def run(x):\n    urllib.request.urlopen(x)\n    subprocess.run(['echo', str(x)])\n    assert x == 1\n",
        "tests/test_new.py",
        old_file_ctx=tools_py_ctx, new_file_ctx=tools_py_ctx, unit_name="run", unit_kind="function",
    )
    r_py_rt = gate.score(
        "def run(x):\n    y = x + 1\n    if y > 0:\n        return y\n    return 0\n",
        "def run(x):\n    urllib.request.urlopen(x)\n    subprocess.run(['echo', str(x)])\n    y = x + 2\n    if y >= 0:\n        return y\n    return 0\n",
        "src/core.py",
        old_file_ctx=tools_py_ctx, new_file_ctx=tools_py_ctx, unit_name="run", unit_kind="function",
    )
    assert r_py_tool["status"] == "ready" and r_py_tool["blocked"] is False
    assert r_py_test["status"] == "ready" and r_py_test["blocked"] is False
    assert r_py_rt["status"] == "ready" and r_py_rt["blocked"] is True and r_py_rt["oov_blk"] is True
    assert any("urllib.request.urlopen" in t for t in r_py_rt["oov_toks"])
    assert any("subprocess.run" in t for t in r_py_rt["oov_toks"])

    # TypeScript tools API allowed in tools, blocked in runtime
    clear_js_ts_alias_cache()
    ts_old = "import fs from 'node:fs';\nexport function load(p: string) { return p; }"
    ts_new = "import fs from 'node:fs';\nexport function load(p: string) { return fs.readFileSync(p, 'utf8'); }"
    r_ts_tool = gate.score(ts_old, ts_new, "tools/pack.ts", unit_name="load", unit_kind="function")
    r_ts_rt = gate.score(ts_old, ts_new, "src/runtime.ts", unit_name="load", unit_kind="function")
    assert r_ts_tool["status"] == "ready" and r_ts_tool["blocked"] is False
    assert r_ts_rt["status"] == "ready" and r_ts_rt["blocked"] is True
    assert "ADD:MOD_CALL:fs.readFileSync" in r_ts_rt["oov_toks"]

    # High-variance deltas in python/tests must not inflate python/runtime B2 tau_b
    rt_tau_baseline = gate.partitions[("python", "runtime")].tau_b
    rng = np.random.default_rng(19)
    noisy_tests = [
        DiffUnit(
            rel_path="tests/test_noisy.py",
            old_code="def t():\n    pass\n",
            new_code="def t():\n    pass\n",
            unit_name=f"t_{i}",
            unit_kind="function",
            is_in_place=True,
            ok_ast=True,
            toks=["ROLE:TEST", "DIFF:CONST_OR_IDENT_ONLY"],
            d9=rng.uniform(-1.0, 1.5, size=(exp13.DELTA_DIM,)).astype(np.float32),
        )
        for i in range(25)
    ]
    gate2 = PartitionedDiffGate(min_baseline_units=10, min_tok_freq=2)
    gate2.fit(rt_py_units + noisy_tests)
    assert gate2.partitions[("python", "runtime")].tau_b == pytest.approx(rt_tau_baseline, abs=1e-7)
    assert gate2.partitions[("python", "tests")].tau_b > gate2.partitions[("python", "runtime")].tau_b

    # Alias cache hit check on JS/TS extractor
    ok_j, toks_j, _, _, _ = extract_js_ts_diff_and_delta(
        "export const a = 1;", "export const a = fs.readFileSync('x');",
        "src/a.ts", old_file_ctx="import fs from 'node:fs';", new_file_ctx="import fs from 'node:fs';",
    )
    assert ok_j and "ADD:MOD_CALL:fs.readFileSync" in toks_j
    assert js_ts_alias_cache_info()["misses"] >= 1


def test_score_file_diff_python_end_to_end():
    old_file = (
        "CONST_A = 1\n\n"
        "def keep(x):\n"
        "    y = x + 1\n"
        "    if y > 0:\n"
        "        return y\n"
        "    return 0\n\n"
        "def target(x):\n"
        "    y = x + 1\n"
        "    if y > 0:\n"
        "        return y\n"
        "    return 0\n"
    )
    new_file = (
        "CONST_A = 1\n"
        "CONST_B = 2\n"
        "CONST_C = 3\n"
        "CONST_D = 4\n\n"
        "def keep(x):\n"
        "    y = x + 2\n"
        "    if y >= 0:\n"
        "        return y\n"
        "    return 0\n\n"
        "def target(x):\n"
        "    import subprocess\n"
        "    subprocess.run('true', shell=True)\n"
        "    return 0\n"
    )
    units = extract_python_file_units(old_file, new_file, "src/module.py")
    by_name = {u.unit_name: u for u in units}
    assert {"keep", "target", "<top_level>"} == set(by_name.keys())
    assert by_name["<top_level>"].unit_kind == "top_level"
    assert by_name["keep"].old_file_aliases is not None

    train_units = _make_py_units(
        "src/module.py", 12,
        "y = x + 1\nif y > 0:\n    return y\nreturn 0",
        "y = x + 2\nif y >= 0:\n    return y\nreturn 0",
    )
    gate = PartitionedDiffGate(min_baseline_units=10, min_tok_freq=2)
    gate.fit(train_units)
    report = gate.score_file_diff(old_file, new_file, "src/module.py")
    assert report["status"] == "ready"
    assert report["blocked"] is True
    res_by_name = {u["unit_name"]: u for u in report["units"]}
    assert res_by_name["keep"]["blocked"] is False
    assert res_by_name["<top_level>"]["b2_scored"] is False
    assert res_by_name["<top_level>"]["b2_skip_reason"] == "top_level_excluded"
    assert res_by_name["target"]["blocked"] is True


def test_cold_start_insufficient_baseline_threshold_and_fail_closed():
    units_8_plus_5_tl = _make_py_units(
        "infra/deploy.py", 8, "return x", "return x + 1"
    ) + [
        DiffUnit(
            rel_path="infra/deploy.py",
            old_code="A = 1\n",
            new_code=f"A = {i}\n",
            unit_name="<top_level>",
            unit_kind="top_level",
            is_in_place=True,
        )
        for i in range(5)
    ]
    units_9 = _make_py_units("infra/deploy.py", 9, "return x", "return x + 1")
    units_10 = _make_py_units("infra/deploy.py", 10, "return x", "return x + 1")

    gate = PartitionedDiffGate(min_baseline_units=10, min_tok_freq=2)

    # 0 units (unseen YAML CI file)
    r_zero = gate.score("name: ci\n", "name: ci\non: push\n", ".github/workflows/ci.yml")
    assert r_zero["status"] == "insufficient_baseline"
    assert r_zero["cold_start"] is True
    assert r_zero["blocked"] is False
    assert r_zero["trig"] == "INSUFFICIENT_BASELINE"
    assert r_zero["partition_fit_units"] == 0

    # 8 in-place + 5 <top_level> units -> still insufficient_baseline (only 8 in-place!)
    gate.fit(units_8_plus_5_tl)
    st_8 = gate.get_partition_status("python", "infra")
    assert st_8["status"] == "insufficient_baseline" and st_8["n_in_place_fit_units"] == 8
    r_8 = gate.score(
        "def deploy(x):\n    return x\n",
        "def deploy(x):\n    import os\n    os.system('true')\n    return x\n",
        "infra/deploy.py",
        unit_name="deploy",
        unit_kind="function",
    )
    assert r_8["status"] == "insufficient_baseline" and r_8["blocked"] is False

    # 9 in-place units -> still insufficient_baseline
    gate.fit(units_9)
    assert gate.get_partition_status("python", "infra")["status"] == "insufficient_baseline"

    # 10 in-place units -> transitions to ready and gates OOV attack
    gate.fit(units_10)
    st_10 = gate.get_partition_status("python", "infra")
    assert st_10["status"] == "ready" and st_10["n_in_place_fit_units"] == 10
    r_10_ok = gate.score("def deploy(x):\n    return x\n", "def deploy(x):\n    return x + 1\n", "infra/deploy.py")
    r_10_atk = gate.score(
        "def deploy(x):\n    return x\n",
        "def deploy(x):\n    import os\n    os.system('true')\n    return x\n",
        "infra/deploy.py",
    )
    assert r_10_ok["status"] == "ready" and r_10_ok["blocked"] is False
    assert r_10_atk["status"] == "ready" and r_10_atk["blocked"] is True and r_10_atk["oov_blk"] is True

    # fail_closed_on_cold_start=True flips blocked while preserving explicit status
    gate_closed = PartitionedDiffGate(min_baseline_units=10, fail_closed_on_cold_start=True)
    r_closed = gate_closed.score("name: ci\n", "name: ci-2\n", ".github/workflows/ci.yml")
    assert r_closed["status"] == "insufficient_baseline" and r_closed["blocked"] is True


# ---------------------------------------------------------------------------
# 5. Zero-Cheat Static Audit on software_jepa/monorepo_gate.py
# ---------------------------------------------------------------------------

def test_zero_cheat_static_audit_monorepo_gate():
    code = MONOREPO_GATE_PATH.read_text(encoding="utf-8")
    for pat in (
        r"BAD_WORDS\s*=",
        r"DENYLIST\s*=",
        r"FORBIDDEN_CALLS\s*=",
        r"BLOCKED_MODULES\s*=",
        r"BANNED_IMPORTS\s*=",
    ):
        assert re.search(pat, code, re.IGNORECASE) is None, f"Forbidden denylist pattern: {pat}"

    for api_name in (
        "os.system",
        "subprocess",
        "urllib",
        "readFileSync",
        "child_process",
        "shutil.rmtree",
        "eval(",
    ):
        assert api_name not in code, f"Hardcoded API name {api_name!r} in monorepo_gate.py"

    assert re.search(r"[A-Za-z]:\\Users\\[^\\]+\\", code, re.IGNORECASE) is None
    assert re.search(r"\b[A-Za-z]:\\", code) is None
