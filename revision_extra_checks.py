#!/usr/bin/env python3
"""
Extra checks on the RQ3 revision runs.

1. Across the 42 condition-rounds (7 signal conditions x rounds 0-5, refined
   codebook), Pearson correlation between pooled kappa and the kappa of
   Understanding/Engagement-Tutor.
2. Stopping rule without human labels: each round's codebook was embedded with
   all-MiniLM-L6-v2 and compared with the previous round's codebook
   (analysis_outputs/codebook_stability.csv, 10 runs x 5 revision rounds).
   Correlation between codebook change (1 - similarity) and change in pooled
   kappa, and whether the round of least change is the round of highest kappa.

Inputs: part3_experiment_package/results/<condition>/results.csv and
analysis_outputs/codebook_stability.csv (both numbers only, in this repository)
Outputs: revision_extra_checks.txt and analysis_outputs/all_conditions_trajectories.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "part3_experiment_package" / "results"
STABILITY_CSV = BASE / "analysis_outputs" / "codebook_stability.csv"
OUT_TXT = BASE / "revision_extra_checks.txt"
OUT_TRAJ = BASE / "analysis_outputs" / "all_conditions_trajectories.csv"
CONDITIONS = ["label", "reasoning", "ambiguity", "label_reasoning",
              "label_ambiguity", "reasoning_ambiguity", "all_three"]

lines: list[str] = []


def out(s: str = "") -> None:
    print(s)
    lines.append(s)


def main() -> None:
    frames = []
    for cond in CONDITIONS:
        df = pd.read_csv(RESULTS / cond / "results.csv")
        df["condition"] = cond
        frames.append(df)
    allr = pd.concat(frames, ignore_index=True)
    traj = allr[["condition", "round", "pooled_kappa", "overall_acc"]].rename(
        columns={"overall_acc": "accuracy"})
    traj.to_csv(OUT_TRAJ,
                index=False, float_format="%.6f")
    r = stats.pearsonr(allr.pooled_kappa, allr.UE_kappa)
    out(f"Pooled kappa vs Understanding/Engagement-Tutor kappa over {len(allr)} "
        f"condition-rounds: Pearson r = {r.statistic:.4f} (p = {r.pvalue:.2e})")
    out("  highest pooled kappa per condition (round): " + ", ".join(
        f"{c} {g.pooled_kappa.max():.4f} ({int(g.loc[g.pooled_kappa.idxmax(), 'round'])})"
        for c, g in allr.groupby("condition", sort=False)))

    st = pd.read_csv(STABILITY_CSV)
    change = 1 - st.similarity_to_previous
    p = stats.pearsonr(change, st.delta_kappa)
    s = stats.spearmanr(change, st.delta_kappa)
    out(f"\nCodebook change (1 - similarity) vs change in pooled kappa over {len(st)} "
        f"revision steps: Pearson r = {p.statistic:.4f} (p = {p.pvalue:.4f}); "
        f"Spearman r = {s.statistic:.4f} (p = {s.pvalue:.4f})")
    exact = 0
    for run, g in st.groupby("run", sort=True):
        peak = int(g.loc[g.pooled_kappa.idxmax(), "round"])
        least_change = int(g.loc[g.similarity_to_previous.idxmax(), "round"])
        exact += peak == least_change
        out(f"  {run:<28} highest kappa at round {peak}, least change at round {least_change}")
    out(f"  round of least change = round of highest kappa in {exact} of "
        f"{st.run.nunique()} runs")

    OUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_TXT.name}")


if __name__ == "__main__":
    main()
