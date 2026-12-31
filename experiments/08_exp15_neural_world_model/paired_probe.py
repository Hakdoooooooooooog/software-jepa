"""Replay locked raw and hybrid probes, then resample whole tasks jointly across arms and seeds."""
import argparse
import json
from pathlib import Path

import numpy as np


def paired_interval(tasks, y, raw, hybrid, n_boot=1000, seed=1503):
    """Mean of within-seed paired AUROC differences. Seeds stay fixed."""
    _, task = np.unique(tasks, return_inverse=True)
    n = int(task.max()) + 1
    y = np.asarray(y)
    scores = np.vstack([raw, hybrid])
    if (len(y) != len(task) or scores.shape[1] != len(y) or
            not np.isfinite(scores).all() or not np.array_equal(np.unique(y), [0, 1])):
        raise ValueError("Invalid paired observations")
    # Score bins handle ties with half credit. Multiplicity weights duplicate
    # every attempt in a sampled task without sorting each bootstrap draw.
    ranks = [np.unique(row, return_inverse=True)[1] for row in scores]

    def auc(weights):
        pos, neg = weights * y, weights * (1 - y)
        denom = pos.sum() * neg.sum()
        if not denom:
            return None
        values = []
        for rank in ranks:
            p = np.bincount(rank, weights=pos)
            q = np.bincount(rank, weights=neg)
            values.append(float(np.sum(p * (np.cumsum(q) - 0.5 * q)) / denom))
        return np.array(values)

    observed = auc(np.ones(len(task)))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        a = auc(np.bincount(rng.integers(n, size=n), minlength=n)[task])
        if a is not None:
            draws.append(float(a[1:].mean() - a[0]))
    if not draws:
        raise ValueError("No two-class task resamples")
    return dict(tasks=n, attempts=len(y), valid_draws=len(draws),
                raw=observed[0], hybrid=observed[1:].tolist(),
                delta=float(observed[1:].mean() - observed[0]),
                ci95=np.quantile(draws, [0.025, 0.975]).tolist())


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scores-only", action="store_true")
    for key in ("pack-dir", "cache-dir", "checkpoint-dir"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.scores_only:
        cells = {}
        for path in sorted(out.glob("*pct_t*_*.npz")):
            with np.load(path, allow_pickle=False) as arrays:
                cells[path.stem] = paired_interval(**arrays)
        if len(cells) != 27:
            parser.error(f"Expected 27 prediction files, found {len(cells)}")
        report = dict(seeds=[42, 123, 2026], n_boot=1000, rng_seed=1503, cells=cells)
        (out / "paired_recomputed.json").write_text(json.dumps(report, indent=2))
        return
    if not all((args.pack_dir, args.cache_dir, args.checkpoint_dir)):
        parser.error("Replay requires pack, cache and checkpoint directories")
    import run_exp15_step2c_early_abort as runner
    from run_exp15_step2b_frozen_probe_taskb import BUDGETS

    device = runner.device_of(force_cpu=False)
    pack = runner.TaskBPackData(args.pack_dir, args.cache_dir, dry_run=False, max_rows=192)
    std = runner.TaskBStandardizer.fit(pack)
    seeds = [42, 123, 2026]
    models = []
    for seed, expected in zip(seeds, ["8d0cc1ebba6353a3", "0ad94fd80d711d21", "31e246e7c05c0062"]):
        path = args.checkpoint_dir / f"pretrained_pivot_seed_{seed}.pt"
        if runner._sha256_file(path)[:16] != expected:
            raise ValueError(f"Checkpoint mismatch for {seed}")
        models.append(runner._load_locked_checkpoint(args.checkpoint_dir, None, seed, pack.dim, device)[0])
    report = dict(seeds=seeds, n_boot=1000, rng_seed=1503, cells={})
    for t in (16, 8, 12):
        train, val, test = runner._split_frames_for_horizon(pack, t)
        frames = [train, val, *test.values()]
        raw = [runner.prefix_features(pack, frame, t) for frame in frames]
        z = [[runner.extract_frozen_z_bundle(model, pack, std, frame, t, device)["z_feat"]
              for frame in frames] for model in models]
        for budget, col, _ in reversed(BUDGETS):
            mask = pack.labeled_train_b(train, col)
            def fit(features):
                return runner._fit_dense_probe_scores(
                    features[0][mask], train.loc[mask, "target"].to_numpy(),
                    features[1], val["target"].to_numpy(), dict(zip(test, features[2:])), device)[1]
            base = fit(raw)
            fusion = [fit([np.hstack([latent, x]) for latent, x in zip(bundle, raw)]) for bundle in z]
            for split, frame in test.items():
                key = f"{budget}_t{t}_{split}"
                arrays = dict(tasks=frame["instance_id"].astype(str).to_numpy(dtype=str),
                              y=frame["target"].to_numpy(dtype=int), raw=base[split],
                              hybrid=np.stack([f[split] for f in fusion]))
                np.savez_compressed(out / (key + ".npz"), **arrays)
                report["cells"][key] = paired_interval(**arrays)
                print(key, report["cells"][key], flush=True)
                runner._write_json_atomic(out / "paired.json", report)


if __name__ == "__main__":
    main()
