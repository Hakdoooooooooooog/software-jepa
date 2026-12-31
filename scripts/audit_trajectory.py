"""Recompute the descriptive comparisons from the original three-seed artifacts."""
from pathlib import Path
import json
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
RAW = "arm3_raw_full"
HYBRID = "arm5_hybrid_fusion"
SPLITS = ("nebius_test", "harbor_test_4b", "harbor_test_9b")


def savings_at_recall(curve, target=80):
    """Interpolate adjacent aggregate operating points. Never extrapolate."""
    points = sorted((row["recall_retained_active_pct"]["mean"],
                     row["steps_saved_active_pct"]["mean"]) for row in curve.values())
    for (lo, left), (hi, right) in zip(points, points[1:]):
        if lo <= target <= hi and hi > lo:
            return left + (right - left) * (target - lo) / (hi - lo)
    raise ValueError("Recall outside observed range")


def analyze(fp, replay):
    cells = {}
    for budget, arms in fp["aggregate"]["arms_by_budget"].items():
        for horizon in ("t8", "t12", "t16"):
            for split in SPLITS:
                raw, hybrid = [arms[a]["task_b"][horizon]["splits"][split]["values"]
                               for a in (RAW, HYBRID)]
                delta = [100 * (h - r) for h, r in zip(hybrid, raw, strict=True)]
                cells[f"{budget}_{horizon}_{split}"] = dict(
                    delta_pp=delta, mean_pp=mean(delta), sample_sd_pp=stdev(delta))
    policies = replay["aggregate"]["budgets"]["100pct"]
    matched = {}
    for split in SPLITS:
        matched[split] = {arm: savings_at_recall(
            policies[arm]["abort"]["t16"]["splits"][split]["by_q"]) for arm in (RAW, HYBRID)}
    return dict(seeds=fp["execution"]["seeds"], hybrid_minus_raw=cells,
                t16_full_labels_active_steps_saved_pct_at_80pct_recall=matched)


if __name__ == "__main__":
    fp, replay = [json.loads((ROOT / "results" / name).read_text(encoding="utf8"))
                  for name in ("exp15_step2b_frozen_probe_taskb_results.json",
                               "exp15_step2c_early_abort_results.json")]
    result = analyze(fp, replay)
    (ROOT / "results" / "trajectory_audit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
