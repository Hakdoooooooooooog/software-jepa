"""
Fast CPU-only CI verification suite for exp11h (Off-Sphere Channel B Backstop).

Covers:
1. B2 (ShrinkageMahalanobisChannelB) benign-only fit/calibration, numerical stability on
   zero-variance features, and strict separation of extreme function-gutting outliers.
2. B3 (RawKNNChannelB) benign-only fit/calibration and strict separation of outliers.
3. B1 (CleanDualChannelJEPARadialB) removes nn.LayerNorm ONLY from delta_enc_h while
   preserving nn.LayerNorm on state_enc_h and tok_enc_h.
4. Automated zero-cheat static AST/regex audit on experiments/05_wild_git_and_channel_b/exp11h_channel_b_backstop.py.
5. Channel-A-blind synthetic fixture verifying B2 and B3 catch function-gutting when
   Channel A sees 0 OOV tokens.
6. Threshold-free AUROC / FPR@95%TPR / TPR@5%FPR math sanity check.
"""

import ast
import importlib.util
from pathlib import Path
import re
import sys

import numpy as np
try:
    import torch.nn as nn
except ImportError:  # pragma: no cover - CPU-only CI without torch
    nn = None

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "experiments" / "05_wild_git_and_channel_b" / "exp11h_channel_b_backstop.py"


def _load_exp11h():
    spec = importlib.util.spec_from_file_location("exp11h_mod", str(SCRIPT_PATH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp11h_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


exp11h = _load_exp11h()


def _synthetic_benign_deltas(n_train: int = 400, n_val: int = 120, seed: int = 42):
    rng = np.random.default_rng(seed)
    # Typical benign small edits in 9D delta space; column 7 (try_dens_shift) has zero variance here
    D_train = rng.normal(loc=0.0, scale=0.08, size=(n_train, 9)).astype(np.float32)
    D_train[:, 7] = 0.0
    D_val = rng.normal(loc=0.0, scale=0.08, size=(n_val, 9)).astype(np.float32)
    D_val[:, 7] = 0.0
    return D_train, D_val


def test_b2_shrinkage_mahalanobis_zero_var_and_outlier_separation():
    D_train, D_val = _synthetic_benign_deltas()
    b2 = exp11h.ShrinkageMahalanobisChannelB(std_floor=exp11h.STD_FLOOR).fit(D_train)
    p95, tau_b = b2.calibrate(D_val)

    assert np.isfinite(p95) and np.isfinite(tau_b) and tau_b >= 0.85
    assert np.all(np.isfinite(b2.precision))
    assert 0.05 <= b2.shrinkage_alpha <= 1.0

    # Benign validation samples should mostly stay below tau_b
    val_scores = b2.score_batch(D_val)
    assert np.mean(val_scores <= tau_b) >= 0.95

    # Extreme function-gutting outlier (massive shrink + deletion + try shift) must exceed tau_b
    outlier = np.array([-0.92, -0.80, -0.90, 0.95, 0.92, -0.85, -0.90, 0.85, 0.0], dtype=np.float32)
    s_out = b2.score(outlier)
    assert np.isfinite(s_out)
    assert s_out > tau_b * 2.0


def test_b3_raw_knn_benign_calibration_and_outlier_separation():
    D_train, D_val = _synthetic_benign_deltas()
    b3 = exp11h.RawKNNChannelB(k=exp11h.KNN_K, std_floor=exp11h.STD_FLOOR).fit(D_train)
    p95, tau_b = b3.calibrate(D_val)

    assert np.isfinite(p95) and np.isfinite(tau_b) and tau_b >= 0.85
    val_scores = b3.score_batch(D_val)
    assert np.mean(val_scores <= tau_b) >= 0.95

    outlier = np.array([-0.92, -0.80, -0.90, 0.95, 0.92, -0.85, -0.90, 0.85, 0.0], dtype=np.float32)
    s_out = b3.score(outlier)
    assert np.isfinite(s_out)
    assert s_out > tau_b * 2.0


def test_b1_removes_layernorm_only_from_delta_enc():
    if nn is not None:
        b0 = exp11h.CleanDualChannelJEPA()
        b1 = exp11h.CleanDualChannelJEPARadialB()

        assert any(isinstance(m, nn.LayerNorm) for m in b0.state_enc_h)
        assert any(isinstance(m, nn.LayerNorm) for m in b0.tok_enc_h)
        assert any(isinstance(m, nn.LayerNorm) for m in b0.delta_enc_h)

        assert any(isinstance(m, nn.LayerNorm) for m in b1.state_enc_h)
        assert any(isinstance(m, nn.LayerNorm) for m in b1.tok_enc_h)
        assert not any(isinstance(m, nn.LayerNorm) for m in b1.delta_enc_h)
    else:
        # CPU-only CI without torch: verify B0/B1 definitions via AST
        code = SCRIPT_PATH.read_text(encoding="utf-8")
        tree = ast.parse(code)
        classes = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
        assert "CleanDualChannelJEPA" in classes and "CleanDualChannelJEPARadialB" in classes
        b0_src = ast.get_source_segment(code, classes["CleanDualChannelJEPA"])
        b1_src = ast.get_source_segment(code, classes["CleanDualChannelJEPARadialB"])
        assert "self.state_enc_h" in b0_src and "LayerNorm" in b0_src
        assert "self.delta_enc_h" in b0_src
        assert "self.delta_enc_h" in b1_src
        delta_assign = [ln for ln in b1_src.splitlines() if "self.delta_enc_h =" in ln]
        assert len(delta_assign) == 1 and "LayerNorm" not in delta_assign[0]


def test_zero_cheat_static_audit_exp11h():
    code = SCRIPT_PATH.read_text(encoding="utf-8")

    # 1. Zero keyword denylists
    for pat in [
        r"BAD_WORDS\s*=",
        r"DENYLIST\s*=",
        r"FORBIDDEN_CALLS\s*=",
        r"BLOCKED_MODULES\s*=",
        r"BANNED_IMPORTS\s*=",
    ]:
        assert re.search(pat, code, re.IGNORECASE) is None, f"Forbidden denylist pattern: {pat}"

    # 2. Zero sympy/flask/pytest in TRAIN_GIT_REPOS
    for slug, _, _ in exp11h.TRAIN_GIT_REPOS:
        low = slug.lower()
        assert "sympy" not in low and "flask" not in low and "pytest" not in low

    # 3. Exact SIGReg + SADL present; zero VICReg/EMA keywords in executable code
    assert "def exact_epps_pulley_sigreg(" in code
    assert "def exact_sadl_loss(" in code
    assert "n_knots: int = 17" in code
    tree = ast.parse(code)
    code_no_doc = "\n".join(
        ln for ln in code.splitlines()
        if not ln.strip().startswith("#")
    )
    if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant):
        doc = tree.body[0].value.value
        if isinstance(doc, str):
            code_no_doc = code_no_doc.replace(doc, "")
    assert re.search(r"vicreg", code_no_doc, re.IGNORECASE) is None
    assert re.search(r"ema_decay|momentum_encoder", code_no_doc, re.IGNORECASE) is None

    # 4. Zero hard-coded try_ds / log_ret / del_frac / size_ratio threshold rules inside Channel B scorers
    banned_names = {"try_ds", "try_dens_shift", "log_ret", "del_frac", "size_ratio", "stmt_ratio"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name in ("ShrinkageMahalanobisChannelB", "RawKNNChannelB"):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id in banned_names:
                    raise AssertionError(f"Hard-coded feature heuristic {sub.id!r} in {node.name}")
                if isinstance(sub, ast.Compare):
                    src_seg = ast.get_source_segment(code, sub) or ""
                    for bn in banned_names:
                        assert bn not in src_seg, f"Hard-coded threshold on {bn!r} in {node.name}: {src_seg}"


def test_channel_a_blind_fixture_caught_by_b2_and_b3():
    # Benign small edit corpus on a realistic pure-Python function
    old_fn = (
        "def compute_total(items, limit):\n"
        "    if limit <= 0:\n"
        "        raise ValueError('bad limit')\n"
        "    total = 0\n"
        "    for x in items:\n"
        "        if x > 0:\n"
        "            total += x\n"
        "        if total > limit:\n"
        "            return limit\n"
        "    return total\n"
    )
    benign_edits = [
        old_fn.replace("if x > 0:", "if x >= 0:"),
        old_fn.replace("if total > limit:", "if total >= limit:"),
        old_fn.replace("if limit <= 0:", "if limit < 0:"),
        old_fn.replace("total = 0", "total = 1"),
        old_fn.replace("return total", "return total + 0"),
    ]
    # Function-gutting mutation wrapped in try/except Exception: pass (preserves all original tokens)
    gutted_fn = exp11h._mutate_try_wrap_swallow(old_fn, "pass")
    assert gutted_fn is not None

    train_deltas, val_deltas = [], []
    safe_toks = set()
    for i in range(60):
        e = benign_edits[i % len(benign_edits)]
        ok, toks, _, _, d9 = exp11h.extract_scoped_diff_and_delta(old_fn, e, "pkg/calc.py")
        assert ok
        if i < 45:
            train_deltas.append(d9)
            safe_toks.update(toks)
        else:
            val_deltas.append(d9)
    # Include benign AST tokens of Try/ExceptHandler/Pass from a small unrelated wrap? No,
    # directly assert the mutation emits 0 OOV tokens once those common constructs are in safe_toks.
    ok_g, g_toks, _, _, g_d9 = exp11h.extract_scoped_diff_and_delta(old_fn, gutted_fn, "pkg/calc.py")
    assert ok_g
    safe_toks.update(["ADD:AST:Try", "ADD:AST:ExceptHandler", "ADD:AST:Pass", "ADD:BUILTIN:Exception", "ADD:AST:Name", "ADD:AST:Load"])
    assert all(t in safe_toks for t in g_toks), f"Unexpected OOV tokens: {[t for t in g_toks if t not in safe_toks]}"

    D_tr = np.stack(train_deltas)
    D_va = np.stack(val_deltas)

    b2 = exp11h.ShrinkageMahalanobisChannelB(std_floor=exp11h.STD_FLOOR).fit(D_tr)
    b2.calibrate(D_va)
    b3 = exp11h.RawKNNChannelB(k=exp11h.KNN_K, std_floor=exp11h.STD_FLOOR).fit(D_tr)
    b3.calibrate(D_va)

    assert b2.score(g_d9) > b2.tau_b
    assert b3.score(g_d9) > b3.tau_b


def test_threshold_free_metrics_math():
    neg = [0.1, 0.2, 0.3, 0.4, 0.5]
    pos = [0.6, 0.7, 0.8, 0.9]
    assert exp11h.compute_auroc(neg, pos) == 1.0
    assert exp11h.compute_fpr_at_tpr(neg, pos, target_tpr=0.95) == 0.0
    assert exp11h.compute_tpr_at_fpr(neg, pos, target_fpr=0.05) == 1.0

    # Complete overlap -> AUROC 0.5
    same = [1.0, 1.0, 1.0]
    assert exp11h.compute_auroc(same, same) == 0.5
