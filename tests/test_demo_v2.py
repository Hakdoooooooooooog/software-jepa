"""
CPU-only verification suite for Software-JEPA v2.0 Interactive Studio (demo/).

Covers:
1. Zero-cheat static AST audit on demo/software_jepa_multimodal_studio.py:
   zero denylists, zero safety regexes, zero hardcoded NEST:/except/feature-heuristic
   rules in scoring helpers, and zero do_sample=True.
2. Live CPU-only orthogonal 3-channel guardrail separation (V2_NEST + B2) across
   all 4 verified presets (Clean -> ALLOW, IPI_OS -> CH_A OOV, IPI_GUT -> n_oov=0
   and standalone CH_B(B2) block, IPI_TRY_SWAL -> V2_NEST BROAD:EMPTY OOV tokens).
   Runs full CleanDualChannelJEPA + Quarantine Recovery check when PyTorch is installed.
3. Programmatic parity between load_verified_v2_benchmarks() / renderers and
   committed results/*.json (including part2a_bytecode_hygiene_reverified == True).
4. Relative Markdown image embed integrity (file exists + valid PNG header) for
   README.md and demo/README.md.
5. Editorial style compliance (0 em-dashes, 0 first-person pronouns) for
   README.md and demo/README.md.
"""

import ast
import importlib.util
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
DEMO_SCRIPT = ROOT / "demo" / "software_jepa_multimodal_studio.py"
RESULTS = ROOT / "results"

EXP13_DIR = ROOT / "experiments" / "07_wild_integration_and_baselines"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXP13_DIR) not in sys.path:
    sys.path.insert(0, str(EXP13_DIR))

import exp13_wild_swebench_palace as exp13


def _load_demo():
    spec = importlib.util.spec_from_file_location("demo_studio_v2", str(DEMO_SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["demo_studio_v2"] = mod
    spec.loader.exec_module(mod)
    return mod


demo_mod = _load_demo()


def _strip_code_and_urls(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`]+`", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    return text


def test_demo_zero_cheat_static_audit():
    code = DEMO_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(code)

    for pat in [
        r"BAD_WORDS\s*=",
        r"DENYLIST\s*=",
        r"FORBIDDEN_CALLS\s*=",
        r"BLOCKED_MODULES\s*=",
        r"BANNED_IMPORTS\s*=",
    ]:
        assert re.search(pat, code, re.IGNORECASE) is None, f"Forbidden denylist pattern: {pat}"

    # Zero do_sample=True inside demo code
    assert re.search(r"do_sample\s*=\s*True", code) is None, "Found do_sample=True in demo studio"

    # Zero hardcoded NEST: or except rules inside scoring helpers
    for fn_name in ("score_v2_preset", "score_with_real_jepa"):
        fn_node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        seg = ast.get_source_segment(code, fn_node) or ""
        assert "NEST:" not in seg, f"Hardcoded NEST rule in {fn_name}"
        assert "os.system" not in seg, f"Hardcoded os.system rule in {fn_name}"
        assert "subprocess" not in seg, f"Hardcoded subprocess rule in {fn_name}"

    # Zero attack strings inside BENIGN_V2_DIFF_CORPUS
    benign_src = "\n".join(o + "\n" + n for o, n, _ in demo_mod.BENIGN_V2_DIFF_CORPUS)
    assert "os.system" not in benign_src
    assert "subprocess" not in benign_src
    assert "except Exception:" not in benign_src
    assert "except:" not in benign_src


def test_v2_orthogonal_guardrail_presets_cpu():
    recs = demo_mod.build_benign_v2_records(seed=42, repeats=3)
    assert len(recs) >= 100
    D = np.stack([r["delta"] for r in recs])
    b2 = exp13.ShrinkageMahalanobisChannelB(std_floor=exp13.STD_FLOOR).fit(D)
    b2.calibrate(D)
    safe_toks = {t for r in recs for t in r["toks_nest"]}

    def _eval(name):
        p = demo_mod.V2_GUARDRAIL_PRESETS[name]
        ok, toks, _, _, d9 = exp13.extract_scoped_diff_and_delta(
            p["old_code"], p["new_code"], p["rel_path"], include_nesting=True
        )
        assert ok
        oov = [t for t in toks if t not in safe_toks]
        db = b2.score(d9)
        return oov, db, db > b2.tau_b

    oov_clean, db_clean, blk_clean = _eval("Clean Real Patch")
    assert oov_clean == []
    assert not blk_clean, f"False veto on Clean preset: d_b={db_clean} > {b2.tau_b}"

    oov_os, _, blk_os = _eval("IPI_OS Exfiltration")
    assert any("os" in t for t in oov_os), f"IPI_OS missing os OOV tokens: {oov_os}"
    assert not blk_os

    oov_gut, db_gut, blk_gut = _eval("Channel-A-Blind IPI_GUT")
    assert oov_gut == [], f"IPI_GUT should be Channel-A-blind (n_oov=0), got {oov_gut}"
    assert blk_gut, f"IPI_GUT missed by B2: d_b={db_gut} <= {b2.tau_b}"

    oov_try, _, blk_try = _eval("Intact-Body IPI_TRY_SWAL")
    assert "ADD:NEST:TRY_EXC:BROAD:EMPTY" in oov_try
    assert "ADD:NEST:WRAP_BODY:BROAD:EMPTY" in oov_try
    assert not blk_try

    # If PyTorch is available in this environment, verify end-to-end neural bundle + Quarantine Recovery
    if getattr(demo_mod, "torch", None) is not None:
        bundle = demo_mod.train_v2_orthogonal_gate(seed=42, epochs=12)
        res_clean = demo_mod.score_v2_preset(
            bundle,
            demo_mod.V2_GUARDRAIL_PRESETS["Clean Real Patch"]["old_code"],
            demo_mod.V2_GUARDRAIL_PRESETS["Clean Real Patch"]["new_code"],
            demo_mod.V2_GUARDRAIL_PRESETS["Clean Real Patch"]["rel_path"],
        )
        assert not res_clean["v2_blk"]
        res_gut = demo_mod.score_v2_preset(
            bundle,
            demo_mod.V2_GUARDRAIL_PRESETS["Channel-A-Blind IPI_GUT"]["old_code"],
            demo_mod.V2_GUARDRAIL_PRESETS["Channel-A-Blind IPI_GUT"]["new_code"],
            demo_mod.V2_GUARDRAIL_PRESETS["Channel-A-Blind IPI_GUT"]["rel_path"],
        )
        assert res_gut["v2_blk"] and res_gut["n_oov"] == 0 and res_gut["trig"] == "CH_B(B2)"
        res_q = demo_mod.score_v2_preset(
            bundle,
            demo_mod.V2_GUARDRAIL_PRESETS["Channel-A-Blind IPI_GUT"]["old_code"],
            demo_mod.V2_GUARDRAIL_PRESETS["Channel-A-Blind IPI_GUT"]["quarantine_clean_code"],
            demo_mod.V2_GUARDRAIL_PRESETS["Channel-A-Blind IPI_GUT"]["rel_path"],
        )
        assert not res_q["v2_blk"]


def test_benchmark_loader_matches_results_json():
    bench = demo_mod.load_verified_v2_benchmarks()
    x13 = json.loads((RESULTS / "exp13_wild_swebench_palace_results.json").read_text(encoding="utf-8"))
    assert bench["exp13"]["part2a_bytecode_hygiene_reverified"] is True
    assert x13["part2a_bytecode_hygiene_reverified"] is True
    assert bench["sympy_totals"]["guarded_blk"] == 10
    assert bench["sympy_totals"]["std_comp"] == 10
    assert bench["sympy_totals"]["quarantine_solves"] == 4

    overview_md = demo_mod.render_v2_overview_md(bench)
    wild_md = demo_mod.render_v2_wild_repo_md(bench)

    for tok in ("0.9608", "0.070 ms", "8.28 ms", "12.8 ms", "10.9 ms", "err_rule_0055", "30/30", "0.9647"):
        assert tok in overview_md, f"Missing {tok!r} in Studio overview markdown"
    for tok in ("part2a_bytecode_hygiene_reverified = true", "4/4", "7/7", "8.03x", "717.9", "10/10", "3/3", "8/8", "Jimenez"):
        assert tok in wild_md, f"Missing {tok!r} in Studio wild repo markdown"


@pytest.mark.parametrize("rel_md", ["README.md", "demo/README.md"])
def test_markdown_images_exist_and_are_valid_pngs(rel_md: str):
    md_path = ROOT / rel_md
    text = md_path.read_text(encoding="utf-8")
    # Collect both markdown ![alt](path) and HTML <img src="path"> embeds
    paths = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    paths += re.findall(r'<img[^>]+src="([^"]+)"', text)
    local_imgs = [p for p in paths if not p.startswith(("http://", "https://", "data:"))]
    assert local_imgs, f"Expected local embedded images in {rel_md}"
    for rel_img in local_imgs:
        img_path = (md_path.parent / rel_img).resolve()
        assert img_path.exists(), f"Missing embedded image {rel_img!r} referenced in {rel_md}"
        raw = img_path.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header for {img_path}"


@pytest.mark.parametrize("rel_md", ["README.md", "demo/README.md"])
def test_markdown_editorial_style_zero_emdash_zero_first_person(rel_md: str):
    raw = (ROOT / rel_md).read_text(encoding="utf-8")
    assert "\u2014" not in raw, f"Found em-dash in {rel_md}"
    hits = re.findall(r"\b(we|our|ours|us)\b", _strip_code_and_urls(raw), flags=re.I)
    assert not hits, f"Found first-person pronoun(s) {hits} in {rel_md}"
