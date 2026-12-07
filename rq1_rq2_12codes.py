#!/usr/bin/env python3
"""
RQ1 and RQ2 statistics for all 12 codes, from table1_12codes.csv.

RQ1: human kappa vs agent disagreement within each dataset, pooled after
z-scoring within each dataset (ddof=0), pooled without standardization,
leave-one-code-out, and the same with Gwet's AC1 and with Cohen's kappa
between the agents.
RQ2: definition length and number of indicators vs agent disagreement, within
each dataset and pooled, partial correlations controlling for base rate and for
length, indicators vs AC1, and agreement between the two indicator coders.

Input: table1_12codes.csv (made by table1_12codes.py; numbers only)
Output: rq1_rq2_12codes_results.txt
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parent
IN_CSV = BASE / "table1_12codes.csv"
OUT_TXT = BASE / "rq1_rq2_12codes_results.txt"

lines: list[str] = []


def out(s: str = "") -> None:
    print(s)
    lines.append(s)


def z(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    sd = v.std(ddof=0)
    return np.zeros_like(v) if sd == 0 else (v - v.mean()) / sd


def zpool(df: pd.DataFrame, col: str) -> np.ndarray:
    return np.concatenate([z(g[col]) for _, g in df.groupby("dataset", sort=False, observed=True)])


def both(x, y, label: str) -> None:
    s = stats.spearmanr(x, y)
    p = stats.pearsonr(x, y)
    out(f"  {label}: Spearman r = {s.statistic:.4f} (p = {s.pvalue:.4f}); "
        f"Pearson r = {p.statistic:.4f} (p = {p.pvalue:.4f}); n = {len(x)}")


def partial_r(x, y, c):
    """Pearson partial correlation of x and y controlling for c (one covariate)."""
    rxy = stats.pearsonr(x, y).statistic
    rxc = stats.pearsonr(x, c).statistic
    ryc = stats.pearsonr(y, c).statistic
    r = (rxy - rxc * ryc) / np.sqrt((1 - rxc**2) * (1 - ryc**2))
    df = len(x) - 3
    t = r * np.sqrt(df / (1 - r**2))
    return r, 2 * stats.t.sf(abs(t), df)


def cohen_kappa_nominal(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    cats = np.union1d(a, b)
    p_o = np.mean(a == b)
    p_e = sum(np.mean(a == c) * np.mean(b == c) for c in cats)
    return (p_o - p_e) / (1 - p_e)


def main() -> None:
    df = pd.read_csv(IN_CSV)
    df["dataset"] = pd.Categorical(df["dataset"], ["chemistry", "tutoring"], ordered=True)
    df = df.sort_values("dataset", kind="stable").reset_index(drop=True)
    its = df[df.dataset == "chemistry"]
    tut = df[df.dataset == "tutoring"]

    out("RQ1: human kappa vs agent disagreement rate")
    both(its.human_kappa, its.disagreement_rate, "ITS think-aloud (4 codes)")
    both(tut.human_kappa, tut.disagreement_rate, "human tutoring (8 codes)")
    zk, zd = zpool(df, "human_kappa"), zpool(df, "disagreement_rate")
    both(zk, zd, "pooled, z-scored within dataset (12 codes)")
    both(df.human_kappa, df.disagreement_rate, "pooled raw, not standardized")
    out(f"  mean disagreement: ITS think-aloud {its.disagreement_rate.mean():.4f}, "
        f"human tutoring {tut.disagreement_rate.mean():.4f}")

    loo = []
    for i in range(len(df)):
        d2 = df.drop(index=i)
        s = stats.spearmanr(zpool(d2, "human_kappa"), zpool(d2, "disagreement_rate"))
        loo.append((df.code[i], s.statistic, s.pvalue))
    rs = [r for _, r, _ in loo]
    out(f"  leave one code out, pooled Spearman: {min(rs):.4f} to {max(rs):.4f}; "
        f"largest p = {max(p for *_, p in loo):.4f}")

    out("\nRQ1: human kappa vs agent agreement")
    both(zk, zpool(df, "ac1"), "Gwet's AC1, pooled z")
    both(zk, zpool(df, "agent_kappa"), "Cohen's kappa between agents, pooled z")
    g = df[df.code == "Greeting"].iloc[0]
    out(f"  Greeting: agents agreed on {1 - g.disagreement_rate:.4f} of utterances; "
        f"Cohen's kappa {g.agent_kappa:.4f}; AC1 {g.ac1:.4f}")

    out("\nRQ2: definition length and indicators vs agent disagreement")
    zw, zi = zpool(df, "definition_words"), zpool(df, "indicators")
    both(zw, zd, "definition length, pooled z")
    both(its.indicators, its.disagreement_rate, "indicators, ITS think-aloud")
    both(tut.indicators, tut.disagreement_rate, "indicators, human tutoring")
    both(zi, zd, "indicators, pooled z")
    r, p = partial_r(zi, zd, zpool(df, "base_rate"))
    out(f"  indicators vs disagreement controlling for base rate: partial r = {r:.4f} (p = {p:.6f})")
    r, p = partial_r(zi, zd, zw)
    out(f"  indicators vs disagreement controlling for length: partial r = {r:.4f} (p = {p:.6f})")
    both(zi, zpool(df, "ac1"), "indicators vs AC1, pooled z")

    alt = df.copy()
    alt.loc[alt.code == "plan", "indicators"] = 2
    both(zpool(alt, "indicators"), zpool(alt, "disagreement_rate"),
         "sensitivity: plan counted as two indicators, pooled z")

    a, b = df.indicators_coder_1, df.indicators_coder_2
    out(f"\nIndicator counts: the coders agreed on {int((a == b).sum())} of {len(df)} "
        f"definitions; Cohen's kappa = {cohen_kappa_nominal(a, b):.4f}")

    OUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_TXT.name}")


if __name__ == "__main__":
    main()
