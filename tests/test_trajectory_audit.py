"""CPU checks for the preserved release, interpretation and paired statistics."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "08_exp15_neural_world_model"
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_trajectory import analyze, savings_at_recall
from paired_probe import paired_interval


def test_archived_tree_matches_original_commit():
    # SHA256 of git ls-tree -rz at the original v2.0 base, including paths and modes.
    records = subprocess.check_output(
        ["git", "ls-files", "--stage", "-z", "archive/v2.0-exploratory/"], cwd=ROOT
    )
    normalized = re.sub(rb"(\d+) ([a-f0-9]+) 0\tarchive/v2.0-exploratory/",
                        rb"\1 blob \2\t", records)
    assert hashlib.sha256(normalized).hexdigest() == "510ca8f556954eb113c6406954aec9d4a7376bd4425da2745fc87fa27489f07c"


def test_active_docs_resolve():
    for p in [*ROOT.glob("*.md"), *ROOT.glob("*/README.md"), ROOT / "docs/research_history.md",
              ROOT / "paper/arxiv/README.md", EXP / "README.md"]:
        for url in re.findall(r"\]\(([^)]+)\)", p.read_text(encoding="utf8")):
            if "://" not in url:
                assert (p.parent / url.split("#")[0]).exists(), (p, url)


def test_audit_reproducible():
    def load(pattern):
        return json.loads(next((ROOT / "results").glob(pattern)).read_text())
    replay = load("exp15*2c*.json")
    result = analyze(load("exp15*probe*.json"), replay)
    assert result == load("trajectory_audit.json")
    rows = list(result["hybrid_minus_raw"].values())
    assert len(rows) == 27
    assert sum(d > 0 for row in rows for d in row["delta_pp"]) == 72
    matched = result["t16_full_labels_active_steps_saved_pct_at_80pct_recall"]
    for split, avg, raw, hybrid in [("harbor_test_4b", 15.44, 38.59, 39.25),
                                    ("harbor_test_9b", 15.79, 31.32, 31.20)]:
        assert [round(v, 2) for v in matched[split].values()] == [raw, hybrid]
        arms = replay["aggregate"]["budgets"]["100pct"]
        a, b = [arms[k]["pruning"]["t16"]["splits"][split] for k in matched[split]]
        assert a["n_tasks"]["mean"] == 48
        assert round(a["mean_rollouts_per_task"]["mean"], 2) == avg
        a, b = a["by_k"]["k8"], b["by_k"]["k8"]
        assert a["pass_at_k_pct"]["mean"] == b["pass_at_k_pct"]["mean"]
        assert a["steps_saved_pct"]["mean"] > b["steps_saved_pct"]["mean"]
    with pytest.raises(ValueError):
        savings_at_recall({}, 80)


def test_paired_bootstrap_preserves_clusters_seeds_and_ties():
    tasks = ["a", "a", "b", "b", "b"]
    y = [0, 1, 0, 1, 1]
    raw = [0.5] * 5
    scores = np.array([y, raw, [1, 0, 0, 1, 1]])
    result = paired_interval(tasks, y, raw, scores)
    assert result["tasks"] == 2 and result["valid_draws"] == 1000
    assert result["raw"] == 0.5
    assert result["hybrid"] == pytest.approx([1, 0.5, 7 / 12])
    assert result["ci95"] == pytest.approx([0, 1 / 3])
    same = paired_interval(tasks, y, raw, [raw] * 3)
    assert same["ci95"] == [0, 0]


def test_notebook_backs_up_all_verified_arrays():
    cells = json.loads(next(EXP.glob("*.ipynb")).read_text(encoding="utf8"))["cells"]
    stage, extract = ["".join(cells[i]["source"]) for i in (2, 3)]
    compile(stage, "stage", "exec")
    compile(extract, "extract", "exec")
    assert "f.name != 'task_b_step_emb.npz'" not in stage
    assert "assert 'task_b_step_emb.npz' in meta['files']" in extract
    assert "sha256_file(tmp) != expected" in extract


def test_paired_replay_matches_original_and_paper():
    results = ROOT / "results"
    original = json.loads(next(results.glob("*probe*.json")).read_text())
    docs = (ROOT / "REPRODUCIBILITY.md").read_text(encoding="utf8")
    for name in ("paired.json", "comparison.json"):
        data = (results / "replay" / name).read_bytes().replace(b"\\r\\n", b"\\n")
        assert hashlib.sha256(data).hexdigest() in docs
    replay = json.loads((results / "replay/paired.json").read_text())
    changes = json.loads((results / "replay/comparison.json").read_text())
    assert changes["historical_hash_match"] is False
    assert replay["seeds"] == changes["seed_order"] == [42, 123, 2026]
    assert replay["n_boot"] == 1000 and replay["rng_seed"] == 1503
    assert len(replay["cells"]) == len(changes["auroc_changes"]) == 27
    counts = {}
    wins = 0
    for key, row in replay["cells"].items():
        budget, horizon, split = key.split("_", 2)
        arms = original["aggregate"]["arms_by_budget"][budget]
        for label, arm, values in [("raw", "arm3_raw_full", [row["raw"]] * 3),
                                   ("hybrid", "arm5_hybrid_fusion", row["hybrid"])]:
            old = arms[arm]["task_b"][horizon]["splits"][split]["values"]
            diff = np.subtract(values, old)
            np.testing.assert_allclose(diff, changes["auroc_changes"][key][label], atol=1e-12)
            assert max(abs(diff)) < (0.000178 if label == "raw" else 0.000163)
        assert row["valid_draws"] == 1000
        assert row["delta"] == pytest.approx(np.mean(row["hybrid"]) - row["raw"])
        lo, hi = row["ci95"]
        assert lo < row["delta"] < hi and row["delta"] > 0
        wins += sum(v > row["raw"] for v in row["hybrid"])
        counts[split] = counts.get(split, 0) + int(lo > 0)
        if budget == "100pct" and split.startswith("harbor"):
            assert lo < 0 < hi
    assert wins == 72
    assert counts == {"nebius_test": 9, "harbor_test_4b": 2, "harbor_test_9b": 3}
    tex = (ROOT / "paper/arxiv/main.tex").read_text(encoding="utf8")
    assert "14/27 settings" in tex and "All six full-label Harbor intervals include zero" in tex


def test_v3_manifest_and_architecture():
    files = json.loads((ROOT / "results/v3.0.0-artifacts.json").read_text())["files"]
    assert len(files) == 83
    assert all(re.fullmatch("[0-9a-f]{64}", h) for h in files.values())
    assert sum(k.endswith(".npy") for k in files) == 42
    assert sum("paired_recovery_v3/" in k and k.endswith(".npz") for k in files) == 27
    for name in ("paired.json", "comparison.json"):
        data = (ROOT / "results/replay" / name).read_bytes().replace(b"\r\n", b"\n")
        assert files["outputs/paired_recovery_v3/" + name] == hashlib.sha256(data).hexdigest()
    replay = json.loads((ROOT / "results/exp15_step2c_early_abort_results.json").read_text())
    for name, prefix in replay["execution"]["checkpoint_sha16"].items():
        assert files["outputs/frozen_probe/" + name].startswith(prefix)
    tex = (ROOT / "paper/arxiv/main.tex").read_text()
    for phrase in ("two-layer causal GRU", "192 hidden units", "64-dimensional code",
                   "MLP with GELU", "observed consequences", "two-step training loss"):
        assert phrase in tex
    assert "single-layer causal GRU" not in tex and "bilinear inverse" not in tex
