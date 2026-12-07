#!/usr/bin/env python3
"""
Reasoning of the two agents on contested cases for the codes whose definitions
describe two indicators (process and act in the ITS think-aloud data, Guiding
feedback in the human tutoring data).

For each of these codes, the script counts the utterances where the two agents
gave different labels and writes examples with both agents' reasoning, so a
reader can judge whether the agents disagreed about which indicator in the
definition fit or about which of two codes fit (Discussion, RQ2).

Input (not in this repository): rationale_cache.csv
Output: multibehavior_rationales.txt. It contains utterance text, so keep it
local and do not commit it.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
CACHE_CSV = BASE / "rationale_cache.csv"
OUT_TXT = BASE / "multibehavior_rationales.txt"
TWO_INDICATOR_CODES = [
    ("chemistry", "process", "reading or re-reading", "comprehending or synthesizing"),
    ("chemistry", "act", "verbalizing a previous action", "announcing the next action"),
    ("tutoring", "Guiding feedback", "feedback on the student's work",
     "clarification or explanation of a concept"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-examples", type=int, default=25)
    args = ap.parse_args()

    cache = pd.read_csv(CACHE_CSV)
    lines = ["Reasoning of the two agents where they disagree on a two-indicator code", ""]
    for dataset, code, ind1, ind2 in TWO_INDICATOR_CODES:
        sub = cache[cache.dataset == dataset].sort_values("idx")
        a = sub.agentA_labels.map(lambda s: json.loads(s)[code])
        b = sub.agentB_labels.map(lambda s: json.loads(s)[code])
        dis = sub[a != b]
        lines += ["=" * 72, f"{dataset} / {code}  (indicators: {ind1} | {ind2})",
                  f"Disagreements: {len(dis)} of {len(sub)} utterances", ""]
        for _, r in dis.head(args.max_examples).iterrows():
            la = json.loads(r.agentA_labels)[code]
            lb = json.loads(r.agentB_labels)[code]
            lines += [f"--- idx {r.idx}: A={la} B={lb}",
                      f"TEXT: {r.text}",
                      f"A reasoning: {r.agentA_rationale}",
                      f"B reasoning: {r.agentB_rationale}", ""]
    OUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(l for l in lines if l.startswith(("Disagreements", "chemistry /", "tutoring /"))))
    print(f"Saved {OUT_TXT.name} (contains utterance text: keep local)")


if __name__ == "__main__":
    main()
