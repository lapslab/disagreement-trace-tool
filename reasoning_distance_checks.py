#!/usr/bin/env python3
"""
Reasoning distance checks for RQ1 (the ten codes from the main coding run).

1. Per-code reasoning distance (mean cosine distance between the two agents'
   reasoning embeddings over utterances where their labels differ on the code)
   vs human kappa, pooled after z-scoring within each dataset.
2. Utterance level: reasoning distance when the two agents disagreed on at
   least one code vs when they agreed on all codes, per dataset, with a Welch
   t-test and Cohen's d (pooled SD).

Inputs (not in this repository): reasoning_vs_label_full.csv (from
reasoning_vs_label.py), datapoint_table.csv (from datapoint_model.py)
Output: reasoning_distance_checks.txt
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parent
PER_CODE_CSV = BASE / "reasoning_vs_label_full.csv"
DATAPOINT_CSV = BASE / "datapoint_table.csv"
OUT_TXT = BASE / "reasoning_distance_checks.txt"

lines: list[str] = []


def out(s: str = "") -> None:
    print(s)
    lines.append(s)


def z(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return (v - v.mean()) / v.std(ddof=0)


def main() -> None:
    pc = pd.read_csv(PER_CODE_CSV)
    zk = np.concatenate([z(g.human_kappa) for _, g in pc.groupby("dataset", sort=False)])
    zr = np.concatenate([z(g.reason_ondis) for _, g in pc.groupby("dataset", sort=False)])
    s = stats.spearmanr(zk, zr)
    p = stats.pearsonr(zk, zr)
    out("Per-code reasoning distance vs human kappa (10 codes, pooled z)")
    out(f"  Spearman r = {s.statistic:.4f} (p = {s.pvalue:.4f}); "
        f"Pearson r = {p.statistic:.4f} (p = {p.pvalue:.4f})")
    for ds, g in pc.groupby("dataset", sort=False):
        out(f"  {ds}: reasoning distance over codes ranges "
            f"{g.reason_ondis.min():.4f} to {g.reason_ondis.max():.4f}")

    dp = pd.read_csv(DATAPOINT_CSV)
    utt = dp.groupby(["dataset", "item_id"], sort=False).agg(
        reasoning=("reasoning_disagree", "first"),
        any_disagree=("label_disagree", "max"),
    ).reset_index()
    out("\nUtterance-level reasoning distance: any label disagreement vs full agreement")
    for ds, g in utt.groupby("dataset", sort=False):
        g = g.dropna(subset=["reasoning"])
        dis = g[g.any_disagree == 1].reasoning.to_numpy()
        agr = g[g.any_disagree == 0].reasoning.to_numpy()
        t = stats.ttest_ind(dis, agr, equal_var=False)
        n1, n2 = len(dis), len(agr)
        sp = np.sqrt(((n1 - 1) * dis.var(ddof=1) + (n2 - 1) * agr.var(ddof=1)) / (n1 + n2 - 2))
        d = (dis.mean() - agr.mean()) / sp
        out(f"  {ds}: disagree mean {dis.mean():.4f} (n = {n1}) vs agree mean "
            f"{agr.mean():.4f} (n = {n2}); Welch t = {t.statistic:.3f}, "
            f"p = {t.pvalue:.6f}; Cohen's d = {d:.3f}")

    OUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_TXT.name}")


if __name__ == "__main__":
    main()
