#!/usr/bin/env python3
"""Regenerate tutoring rows of datapoint_table for the API model pair.

Runs one dual-agent pass (gpt-5.5 + claude-haiku-4-5) over all tutoring
utterances with the refined codebook, recomputes label_disagree and
reasoning_disagree (all-MiniLM-L6-v2 cosine distance), and copies ambiguity
unchanged from datapoint_table.csv.

Writes data/datapoint_table_api.csv without overwriting datapoint_table.csv.
"""

from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))

import consensus_coding as cc
import run_experiment as rexp
from run_experiment import (
    CODEBOOK_PATH,
    DATA,
    TUT_CODES,
    code_utterance,
    configure_backend,
    load_codebook,
    load_tutor_rows,
    set_global_seed,
)

OUT_CSV = DATA / "datapoint_table_api.csv"
CACHE_CSV = DATA / "dual_agent_api_pool_refined_cache.csv"
ORIG_CSV = DATA / "datapoint_table.csv"
_CODE_DICT_RE = re.compile(r"\{[^}]+\}")


def justification_of(agent_message: str) -> str:
    text = _CODE_DICT_RE.sub("", agent_message).strip()
    text = re.sub(r"^[A-Z][A-Za-z]+:\s*", "", text)
    text = re.sub(r"(?i)^the previous turn said:\s*", "", text).strip()
    text = re.sub(r"(?i)^another coder.*?:\s*", "", text).strip()
    return text


def cosine_safe(u, v) -> float:
    a, b = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def parse_failed(raw: str) -> bool:
    return _CODE_DICT_RE.search(raw or "") is None


def load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out: dict[str, dict] = {}
    with path.open(newline="", encoding="utf-8") as f:
        import csv

        for row in csv.DictReader(f):
            out[row["item_id"]] = row
    return out


def append_cache_row(path: Path, row: dict) -> None:
    import csv

    fields = [
        "item_id",
        "text",
        "agentA_raw",
        "agentB_raw",
        "agentA_rationale",
        "agentB_rationale",
        "parse_fail_A",
        "parse_fail_B",
        *[f"A_{c}" for c in TUT_CODES],
        *[f"B_{c}" for c in TUT_CODES],
    ]
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fields})


def eligibility_counts(df: pd.DataFrame) -> tuple[int, int]:
    tut = df[df["dataset"] == "tutoring"]
    utt = (
        tut.groupby("item_id")
        .agg(
            any_label_disagree=("label_disagree", "max"),
            utt_ambiguity=("ambiguity", "mean"),
        )
        .reset_index()
    )
    n_label = int((utt["any_label_disagree"] == 1).sum())
    n_amb = int(utt["utt_ambiguity"].notna().sum())
    return n_label, n_amb


def main() -> None:
    if not ORIG_CSV.exists():
        print(f"FATAL: missing {ORIG_CSV}")
        sys.exit(1)

    set_global_seed(42)
    # Step-1 cost tracked separately; generous abort so a runaway doesn't burn budget.
    configure_backend("api", max_cost=5.0)
    model_a = rexp.MODEL_A
    model_b = rexp.MODEL_B
    theory_cb, context, src = load_codebook(CODEBOOK_PATH)
    print(f"Refined codebook: {src} (context={'yes' if context else 'no'})")
    print(f"Models: A={model_a}  B={model_b}")

    records = load_tutor_rows()
    print(f"Tutoring utterances: {len(records)}")

    cache = load_cache(CACHE_CSV)
    print(f"Resuming from cache: {len(cache)}/{len(records)} done")

    t0 = time.time()
    parse_fails = 0
    for i, r in enumerate(records, 1):
        iid = r["item_id"]
        if iid in cache:
            continue
        print(f"[{i}/{len(records)}] {iid} ...", flush=True)
        raw_a, labels_a, _ = code_utterance(
            r["text"], theory_cb, model_a, "Agent A", return_raw=True
        )
        raw_b, labels_b, _ = code_utterance(
            r["text"], theory_cb, model_b, "Agent B", return_raw=True
        )
        fail_a = parse_failed(raw_a)
        fail_b = parse_failed(raw_b)
        parse_fails += int(fail_a) + int(fail_b)
        row = {
            "item_id": iid,
            "text": r["text"],
            "agentA_raw": raw_a,
            "agentB_raw": raw_b,
            "agentA_rationale": justification_of(raw_a),
            "agentB_rationale": justification_of(raw_b),
            "parse_fail_A": int(fail_a),
            "parse_fail_B": int(fail_b),
        }
        for c in TUT_CODES:
            row[f"A_{c}"] = int(labels_a.get(c, 0) or 0)
            row[f"B_{c}"] = int(labels_b.get(c, 0) or 0)
        append_cache_row(CACHE_CSV, row)
        cache[iid] = row
        if i % 25 == 0:
            by = cc.USAGE.by_model()
            print(
                f"  checkpoint: cost=${cc.USAGE.total_cost():.4f} "
                f"calls={len(cc.USAGE.calls)} by_model={by}",
                flush=True,
            )

    dual_wall = time.time() - t0
    step1_cost = cc.USAGE.total_cost()
    step1_by_model = cc.USAGE.by_model()
    gpt_calls = [c for c in cc.USAGE.calls if c.model.startswith("gpt-5")]
    gpt_rt_ok = all(c.reasoning_tokens == 0 for c in gpt_calls) if gpt_calls else True

    print("\nEmbedding rationale pairs (all-MiniLM-L6-v2) ...")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")
    ordered = [cache[r["item_id"]] for r in records]
    texts_a = [row["agentA_rationale"] or "" for row in ordered]
    texts_b = [row["agentB_rationale"] or "" for row in ordered]
    emb = model.encode(texts_a + texts_b)
    n = len(ordered)
    emb_a, emb_b = emb[:n], emb[n:]
    reasoning_by_id: dict[str, float] = {}
    for row, u, v in zip(ordered, emb_a, emb_b):
        sim = cosine_safe(u, v)
        if math.isnan(sim):
            sim = 0.0
        reasoning_by_id[row["item_id"]] = 1.0 - sim
    print(
        f"  Mean reasoning_disagree = {np.mean(list(reasoning_by_id.values())):.4f}"
    )

    orig = pd.read_csv(ORIG_CSV)
    amb_map = {
        (row.item_id, row.code): row.ambiguity
        for row in orig[orig["dataset"] == "tutoring"].itertuples()
    }

    new_tut_rows: list[dict] = []
    for r in records:
        iid = r["item_id"]
        crow = cache[iid]
        rd = reasoning_by_id[iid]
        for c in TUT_CODES:
            a = int(crow[f"A_{c}"])
            b = int(crow[f"B_{c}"])
            h = int(r["labels"].get(c, 0))
            label_dis = int(a != b)
            if a == b:
                llm_correct = int(a == h)
            else:
                llm_correct = int(a == h or b == h)
            new_tut_rows.append(
                {
                    "dataset": "tutoring",
                    "item_id": iid,
                    "code": c,
                    "human_label": h,
                    "agentA_label": a,
                    "agentB_label": b,
                    "label_disagree": label_dis,
                    "reasoning_disagree": rd,
                    "ambiguity": amb_map.get((iid, c), float("nan")),
                    "llm_correct": llm_correct,
                }
            )

    chem = orig[orig["dataset"] == "chemistry"].copy()
    tut_new = pd.DataFrame(new_tut_rows)
    out = pd.concat([chem, tut_new], ignore_index=True)
    out.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV} ({len(out)} rows; tutoring={len(tut_new)}, chemistry={len(chem)})")

    n_label_new, n_amb_new = eligibility_counts(out)
    n_label_old, n_amb_old = eligibility_counts(orig)
    print("\nEligibility comparison (tutoring):")
    print(
        f"  Original Qwen/Llama table: label-eligible={n_label_old}, "
        f"ambiguity-eligible (n_matched)={n_amb_old}"
    )
    print(
        f"  New gpt-5.5/Haiku table:   label-eligible={n_label_new}, "
        f"ambiguity-eligible (n_matched)={n_amb_new}"
    )

    print("\nSTEP 1 COST / TIMING")
    print(f"  Wall-clock (dual-agent API): {dual_wall:.1f}s")
    print(f"  Total cost: ${step1_cost:.4f}")
    for m, s in step1_by_model.items():
        print(
            f"    {m}: calls={int(s['calls'])}  "
            f"in={int(s['input'])} out={int(s['output'])}  "
            f"reasoning={int(s['reasoning'])}  cost=${s['cost']:.4f}"
        )
    print(f"  gpt-5.5 reasoning_tokens==0 on every call: {gpt_rt_ok} (n={len(gpt_calls)})")
    # Count parse failures across full cache (includes resumed rows).
    total_parse_fails = sum(
        int(cache[r["item_id"]].get("parse_fail_A", 0) or 0)
        + int(cache[r["item_id"]].get("parse_fail_B", 0) or 0)
        for r in records
    )
    print(f"  Parse failures this process: {parse_fails}")
    print(f"  Parse failures in full cache: {total_parse_fails}")
    print(f"  ACTIVE_SEED used for gpt-5.5: {rexp.ACTIVE_SEED}")


if __name__ == "__main__":
    main()
