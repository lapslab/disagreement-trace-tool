#!/usr/bin/env python3
"""
Per-round summary of the all-three condition from the minimal codebook over the
three seeds (left panel of Figure 2): mean, SD, minimum and maximum of pooled
kappa, and a 95% bootstrap CI of the mean (2,000 resamples of utterances, the
same resample used for all three seeds, one generator with seed 42).

Inputs: part3_experiment_package/results_bare_all_three_seed{7,42,123}/results.csv
(in this repository), plus scored_round*.csv files from those runs and the
human labels in part3_experiment_package/data/ (not in this repository).
Output: analysis_outputs/aggregate_trajectory.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
PKG = BASE / "part3_experiment_package"
sys.path.insert(0, str(PKG))
import significance as S  # noqa: E402

SEEDS = [7, 42, 123]
ROUNDS = range(6)
N_BOOT = 2000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="folder with the two transcript CSVs (default: part3_experiment_package/data)")
    ap.add_argument("--out", type=Path, default=BASE / "analysis_outputs" / "aggregate_trajectory.csv")
    args = ap.parse_args()
    if args.data_dir is not None:
        S.DATA = args.data_dir

    kappas = np.array([
        pd.read_csv(PKG / f"results_bare_all_three_seed{s}" / "results.csv").pooled_kappa.to_numpy()
        for s in SEEDS
    ])

    gold = S.load_human_gold()
    codes = S.TUT_CODES
    preds = {}
    for s in SEEDS:
        run = PKG / f"results_bare_all_three_seed{s}"
        preds[s] = [S.load_scored(run / "scored_round0_baseline.csv")] + [
            S.load_scored(run / f"scored_round{r}.csv") for r in range(1, 6)]
    ids = sorted(preds[SEEDS[0]][0])
    g = np.array([[gold[i][c] for c in codes] for i in ids])
    p = {s: [np.array([[preds[s][r][i][c] for c in codes] for i in ids]) for r in ROUNDS]
         for s in SEEDS}

    rng = np.random.default_rng(42)
    n = len(ids)
    rows = []
    for r in ROUNDS:
        boot = []
        for _ in range(N_BOOT):
            idx = rng.integers(0, n, n)
            boot.append(np.mean([S.kappa_from_vecs(p[s][r][idx].ravel(), g[idx].ravel())
                                 for s in SEEDS]))
        k = kappas[:, r]
        rows.append({"round": r, "mean_kappa": k.mean(), "sd": k.std(ddof=1),
                     "min": k.min(), "max": k.max(),
                     "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5)})
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, float_format="%.6f")
    print(out.to_string(index=False))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
