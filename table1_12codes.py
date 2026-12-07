#!/usr/bin/env python3
"""
Table 1 inputs for all 12 codes (RQ1 and RQ2), one row per code.

Ten codes come from the main coding run (datapoint_table.csv: 4 ITS think-aloud
codes on 666 utterances, 6 human tutoring codes on 337 utterances).
Technical or Logistics and Time Management come from the earlier tutoring run
that covered all eight tutoring codes (step1_tutoring_run.log), with human
counts from step1_tutoring_results.csv.

Per code: human kappa (from the source studies), human-coded n (utterances the
human coders labeled with the code), agent disagreement rate with a 95%
bootstrap CI (2,000 resamples of utterances), base rate (share of utterances the
two agents labeled with the code, averaged over the two agents), Gwet's AC1 and
Cohen's kappa between the two agents, definition length in words, and number
of indicators (both coders' independent counts and the resolved count).

Inputs (not in this repository; see part3_experiment_package/data/README.txt):
  datapoint_table.csv, step1_tutoring_run.log, step1_tutoring_results.csv
Output: table1_12codes.csv (numbers only, no utterance text or human labels)
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from base_rate_ac1 import compute_metrics, parse_log
from codebook_analysis import CODES as DEFINED_CODES

BASE = Path(__file__).resolve().parent
DATAPOINT_CSV = BASE / "datapoint_table.csv"
TUT_LOG = BASE / "step1_tutoring_run.log"
TUT_COUNTS = BASE / "step1_tutoring_results.csv"
OUT_CSV = BASE / "table1_12codes.csv"

N_BOOT = 2000
SEED = 42

ITS_CODES = ["act", "process", "plan", "wrong"]
TUT_CODES = [
    "Understanding/Engagement-Tutor",
    "Guiding feedback",
    "Instruction",
    "Aligning to prior knowledge",
    "Technical or Logistics",
    "Time Management",
    "Encouragement",
    "Greeting",
]
EARLIER_RUN_CODES = ["Technical or Logistics", "Time Management"]
BOOT_ORDER = [
    ("chemistry", "process"), ("chemistry", "plan"), ("chemistry", "act"),
    ("chemistry", "wrong"), ("tutoring", "Greeting"), ("tutoring", "Instruction"),
    ("tutoring", "Guiding feedback"), ("tutoring", "Aligning to prior knowledge"),
    ("tutoring", "Understanding/Engagement-Tutor"), ("tutoring", "Encouragement"),
]

HUMAN_KAPPA = {
    "process": 0.78, "plan": 0.90, "act": 0.77, "wrong": 1.00,
    "Greeting": 0.85, "Encouragement": 0.80, "Instruction": 0.66,
    "Guiding feedback": 0.66, "Aligning to prior knowledge": 0.66,
    "Understanding/Engagement-Tutor": 0.60,
    # second-round values for the two added codes
    "Technical or Logistics": 0.66, "Time Management": 0.72,
}

# Definitions of the two added codes, from the same refined codebook as the others.
EXTRA_DEFINITIONS = {
    "Technical or Logistics": (
        "Tutor comments related to the technical aspects or logistics of the lesson."
    ),
    "Time Management": (
        "Statements regarding the duration left, the need to move on, or how much "
        "has been covered."
    ),
}

# Independent indicator counts of the two coders, then the resolved count.
# The coders disagreed on plan, Technical or Logistics and Time Management and
# resolved each to one indicator.
INDICATORS_CODER_1 = {
    "process": 2, "plan": 1, "act": 2, "wrong": 1,
    "Greeting": 1, "Instruction": 1, "Guiding feedback": 2,
    "Aligning to prior knowledge": 1, "Understanding/Engagement-Tutor": 1,
    "Encouragement": 1, "Technical or Logistics": 1, "Time Management": 1,
}
INDICATORS_CODER_2 = dict(INDICATORS_CODER_1, **{
    "plan": 2, "Technical or Logistics": 2, "Time Management": 3,
})
INDICATORS_RESOLVED = dict(INDICATORS_CODER_1)


def definition_words(code: str) -> int:
    text = EXTRA_DEFINITIONS.get(code) or DEFINED_CODES[code]["definition"]
    return len(text.split())


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    pa, pb = a.mean(), b.mean()
    p_o = float((a == b).mean())
    p_e = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if p_e == 1 else (p_o - p_e) / (1 - p_e)


def bootstrap_ci(dis: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(dis), size=(N_BOOT, len(dis)))
    rates = dis[idx].mean(axis=1)
    return float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))


def row_for(dataset, code, source, a, b, n_human, rng):
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    m = compute_metrics(list(zip(a.tolist(), b.tolist())))
    lo, hi = bootstrap_ci((a != b).astype(float), rng)
    return {
        "dataset": dataset,
        "code": code,
        "source_run": source,
        "human_kappa": HUMAN_KAPPA[code],
        "human_coded_n": int(n_human),
        "n_utterances": len(a),
        "disagreement_rate": m["disagreement_rate"],
        "ci_low": lo,
        "ci_high": hi,
        "base_rate": m["base_rate"],
        "ac1": m["AC1"],
        "agent_kappa": cohen_kappa(a, b),
        "definition_words": definition_words(code),
        "indicators_coder_1": INDICATORS_CODER_1[code],
        "indicators_coder_2": INDICATORS_CODER_2[code],
        "indicators": INDICATORS_RESOLVED[code],
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    dp = pd.read_csv(DATAPOINT_CSV)
    rows = []
    # Bootstrap draws come from one generator in this fixed order.
    for dataset, code in BOOT_ORDER:
        sub = dp[(dp.dataset == dataset) & (dp.code == code)].sort_values("item_id")
        rows.append(row_for(dataset, code, "main run", sub.agentA_label,
                            sub.agentB_label, sub.human_label.sum(), rng))

    pairs = parse_log(TUT_LOG, TUT_CODES)
    counts = {r["code"]: int(r["human_ones_count"])
              for r in csv.DictReader(TUT_COUNTS.open(encoding="utf-8"))}
    for code in EARLIER_RUN_CODES:
        a = [x for x, _ in pairs[code]]
        b = [y for _, y in pairs[code]]
        rows.append(row_for("tutoring", code, "earlier run", a, b, counts[code], rng))

    order = ITS_CODES + TUT_CODES
    rows.sort(key=lambda r: order.index(r["code"]))
    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    show = out[["dataset", "code", "human_kappa", "human_coded_n", "base_rate",
                "disagreement_rate", "ci_low", "ci_high", "ac1", "agent_kappa",
                "definition_words", "indicators"]]
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(show.to_string(index=False))
    print(f"\nSaved {OUT_CSV.name}")


if __name__ == "__main__":
    main()
