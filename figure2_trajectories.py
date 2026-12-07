#!/usr/bin/env python3
"""Figure 2: pooled kappa across revision rounds for the all-three condition from
the minimal codebook (revision_trajectory_aggregate_short.pdf in the paper).

Left: Qwen 2.5 and Llama 3.1, mean over three runs with the bootstrapped 95% CI
(dark band) and the range across runs (light band).
Right: GPT-5.5 and Claude Haiku 4.5, each run in color and the mean in black.

Inputs (numbers only, in this repository):
  analysis_outputs/aggregate_trajectory.csv
  part3_experiment_package/api_run_bundle/api_three_seed_summary.csv
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.family"] = "DejaVu Sans"

BASE = Path(__file__).resolve().parent
AGG_CSV = BASE / "analysis_outputs" / "aggregate_trajectory.csv"
API_CSV = BASE / "part3_experiment_package" / "api_run_bundle" / "api_three_seed_summary.csv"
OUT_PDF = BASE / "revision_trajectory_aggregate_short.pdf"
BLUE = "#0173B2"
SEED_COLORS = {7: "#45B38F", 42: "#4FA0D2", 123: "#E8AC45"}


def main() -> None:
    agg = pd.read_csv(AGG_CSV)
    api = pd.read_csv(API_CSV).pivot(index="round", columns="seed", values="pooled_kappa")
    x = agg["round"].to_numpy()

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(6.0, 1.48), sharey=True,
                                     constrained_layout=True)
    ax_l.fill_between(x, agg["min"], agg["max"], color=BLUE, alpha=0.14, linewidth=0)
    ax_l.fill_between(x, agg["ci_low"], agg["ci_high"], color=BLUE, alpha=0.32, linewidth=0)
    ax_l.plot(x, agg["mean_kappa"], "o-", color=BLUE, linewidth=1.6, markersize=3.5)
    ax_l.set_title("Qwen 2.5 + Llama 3.1", fontsize=7)
    ax_l.set_ylabel(r"Pooled $\kappa$", fontsize=7)

    for seed in api.columns:
        ax_r.plot(api.index, api[seed], "-", color=SEED_COLORS.get(int(seed), "#777777"),
                  linewidth=1.0)
    ax_r.plot(api.index, api.mean(axis=1), "o-", color="black", linewidth=1.8,
              markersize=3.5, zorder=5)
    ax_r.set_title("GPT-5.5 + Claude Haiku 4.5", fontsize=7)

    for ax in (ax_l, ax_r):
        ax.set_xlabel("Revision round", fontsize=7)
        ax.set_xticks(range(6))
        ax.set_xlim(-0.25, 5.25)
        ax.set_yticks([0.35, 0.45, 0.55])
        ax.tick_params(labelsize=6.5)
        ax.spines[["top", "right"]].set_visible(False)

    fig.savefig(OUT_PDF, format="pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {OUT_PDF.name}")


if __name__ == "__main__":
    main()
