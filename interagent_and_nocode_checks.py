#!/usr/bin/env python3
"""
Agent-agreement checks on the human tutoring data (six codes, refined codebook,
before any revision).

1. Cohen's kappa between the two coding agents per code and its mean, for the
   smaller pair (Qwen 2.5 7B and Llama 3.1 8B, datapoint_table.csv) and the
   frontier pair (GPT-5.5 and Claude Haiku 4.5, datapoint_table_api.csv).
2. Contested cases: utterances where the two agents' labels differ on at least
   one code.
3. Outputs with no assigned codes per agent in the main tutoring run (the cases
   whose reasoning was then read by hand).

Inputs (not in this repository): datapoint_table.csv and
part3_experiment_package/api_run_bundle/signal_pool/datapoint_table_api.csv
Output: interagent_and_nocode_checks.txt
"""

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
PAIRS = {
    "Qwen 2.5 7B / Llama 3.1 8B": BASE / "datapoint_table.csv",
    "GPT-5.5 / Claude Haiku 4.5": BASE / "part3_experiment_package/api_run_bundle/signal_pool/datapoint_table_api.csv",
}
OUT_TXT = BASE / "interagent_and_nocode_checks.txt"

lines: list[str] = []


def out(s: str = "") -> None:
    print(s)
    lines.append(s)


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    pa, pb = a.mean(), b.mean()
    p_o = (a == b).mean()
    p_e = pa * pb + (1 - pa) * (1 - pb)
    return (p_o - p_e) / (1 - p_e)


def main() -> None:
    for name, path in PAIRS.items():
        tut = pd.read_csv(path)
        tut = tut[tut.dataset == "tutoring"]
        out(f"{name}")
        ks = []
        for code, g in tut.groupby("code", sort=False):
            k = cohen_kappa(g.agentA_label.to_numpy(), g.agentB_label.to_numpy())
            ks.append(k)
            out(f"  {code:<32} kappa = {k:.4f}  disagreement = {g.label_disagree.mean():.4f}")
        out(f"  mean inter-agent kappa over {len(ks)} codes = {np.mean(ks):.4f}")
        per_utt = tut.groupby("item_id").agg(
            any_dis=("label_disagree", "max"),
            a_codes=("agentA_label", "sum"),
            b_codes=("agentB_label", "sum"),
        )
        out(f"  contested utterances (labels differ on at least one code) = "
            f"{int(per_utt.any_dis.sum())} of {len(per_utt)}")
        out(f"  utterances with no assigned codes: agent A = {int((per_utt.a_codes == 0).sum())}, "
            f"agent B = {int((per_utt.b_codes == 0).sum())}")
        out()

    OUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {OUT_TXT.name}")


if __name__ == "__main__":
    main()
