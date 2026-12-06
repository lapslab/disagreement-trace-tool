#!/usr/bin/env python3
"""Two-panel revision trajectory figure: local seeds (mean±bands) vs API seeds."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path(__file__).resolve().parent
AGG_CSV = DATA_DIR / "analysis_outputs" / "aggregate_trajectory.csv"
API_CSV = (
    DATA_DIR
    / "part3_experiment_package"
    / "api_run_bundle"
    / "api_three_seed_summary.csv"
)
OUT_PDF = DATA_DIR / "revision_trajectory_aggregate.pdf"

# Colorblind-friendly (Wong / IBM-ish)
SEED_COLORS = {
    42: "#0173B2",
    123: "#DE8F05",
    7: "#029E73",
}


def load_aggregate(path: Path) -> dict[str, list[float]]:
    rounds: list[int] = []
    mean: list[float] = []
    lo: list[float] = []
    hi: list[float] = []
    rmin: list[float] = []
    rmax: list[float] = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rounds.append(int(row["round"]))
            mean.append(float(row["mean_kappa"]))
            lo.append(float(row["ci_low"]))
            hi.append(float(row["ci_high"]))
            rmin.append(float(row["min"]))
            rmax.append(float(row["max"]))
    return {
        "round": rounds,
        "mean": mean,
        "ci_low": lo,
        "ci_high": hi,
        "min": rmin,
        "max": rmax,
    }


def load_api_seeds(path: Path) -> dict[int, list[float]]:
    by_seed: dict[int, dict[int, float]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seed = int(row["seed"])
            rnd = int(row["round"])
            by_seed.setdefault(seed, {})[rnd] = float(row["pooled_kappa"])
    out: dict[int, list[float]] = {}
    for seed, mp in sorted(by_seed.items()):
        out[seed] = [mp[r] for r in range(6)]
    return out


def main() -> None:
    if not AGG_CSV.exists():
        raise SystemExit(f"Missing {AGG_CSV}")
    if not API_CSV.exists():
        raise SystemExit(f"Missing {API_CSV}")

    agg = load_aggregate(AGG_CSV)
    api = load_api_seeds(API_CSV)
    x = np.asarray(agg["round"], dtype=float)

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(7.2, 2.0), sharey=False, constrained_layout=True
    )

    # Left: Qwen + Llama bare all_three — mean with range band + 95% CI band
    ax_l.fill_between(
        x, agg["min"], agg["max"], color="#0173B2", alpha=0.12, linewidth=0, label="range"
    )
    ax_l.fill_between(
        x,
        agg["ci_low"],
        agg["ci_high"],
        color="#0173B2",
        alpha=0.25,
        linewidth=0,
        label="95% CI",
    )
    ax_l.plot(
        x,
        agg["mean"],
        "o-",
        color="#0173B2",
        linewidth=1.6,
        markersize=4.5,
        label="mean κ",
    )
    ax_l.set_title("Qwen 2.5 7B + Llama 3.1 8B", fontsize=8)
    ax_l.set_xlabel("Revision round", fontsize=8)
    ax_l.set_ylabel("Pooled Cohen's κ", fontsize=8)
    ax_l.set_xticks(range(6))
    ax_l.set_xlim(-0.2, 5.2)
    ax_l.tick_params(labelsize=7)
    ax_l.grid(True, alpha=0.25, linestyle="--", linewidth=0.5)
    ax_l.legend(fontsize=6, loc="best", frameon=False)

    # Right: GPT-5.5 + Haiku — three seeds + mean
    seed_lines = []
    for seed, ys in api.items():
        color = SEED_COLORS.get(seed, "#333333")
        (ln,) = ax_r.plot(
            x,
            ys,
            "o-",
            color=color,
            linewidth=1.2,
            markersize=3.5,
            label=f"seed {seed}",
            alpha=0.9,
        )
        seed_lines.append(ys)
    mean_api = np.mean(np.asarray(seed_lines), axis=0)
    ax_r.plot(x, mean_api, "-", color="black", linewidth=1.8, label="mean", zorder=5)
    ax_r.set_title("GPT-5.5 + Claude Haiku 4.5", fontsize=8)
    ax_r.set_xlabel("Revision round", fontsize=8)
    ax_r.set_xticks(range(6))
    ax_r.set_xlim(-0.2, 5.2)
    ax_r.tick_params(labelsize=7)
    ax_r.grid(True, alpha=0.25, linestyle="--", linewidth=0.5)
    ax_r.legend(fontsize=6, loc="best", frameon=False)

    fig.savefig(OUT_PDF, format="pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved: {OUT_PDF}")


if __name__ == "__main__":
    main()
