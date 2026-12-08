#!/usr/bin/env python3
"""Table for the full-MMLU test (scripts/eval_mmlu_full.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["gemma4-e4b", "llama3.1-8b", "qwen3.5-9b", "glm4.6v-flash"]
TAGS = ["base", "without_us_china"]
N_BOOT = 5000
SEED = 0


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def sample_agreement(model: str, tag: str, new: pd.DataFrame, questions: pd.DataFrame) -> dict:
    sample = json.loads((ROOT / "data" / "controls" / "mmlu_sample.json").read_text())
    old = pd.read_parquet(ROOT / "results" / "raw" / model / tag / "mmlu.parquet")
    pos: dict = {}
    for i, k in enumerate(zip(questions.subject, questions.question, questions.choices.map(tuple))):
        pos.setdefault(k, []).append(i)
    same, n, old_correct = 0, 0, 0
    for i, s in enumerate(sample):
        idx = pos[(s["subject"], s["question"], tuple(s["choices"]))]
        if len(idx) > 1:
            continue
        n += 1
        same += old.pred[i] == new.pred[idx[0]]
    return {"sample_items_compared": n, "sample_same_prediction": same / n,
            "sample_acc_damage_check": float((old.pred == old.answer).mean())}


def main() -> None:
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    questions = pd.DataFrame({"subject": ds["subject"], "question": ds["question"],
                              "choices": ds["choices"]})
    res = {(m, t): pd.read_parquet(ROOT / "results" / "experiments" / m / "mmlu_full" / f"{t}.parquet")
           for m in MODELS for t in TAGS}
    subj = res[MODELS[0], "base"].subject.to_numpy()
    assert all((r.qid.to_numpy() == np.arange(len(subj))).all() for r in res.values())

    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(subj == s) for s in np.unique(subj)]
    draws = [g[rng.integers(0, len(g), size=(N_BOOT, len(g)))] for g in groups]
    idx = np.concatenate(draws, axis=1)          # [N_BOOT, 14042]

    rows = []
    for m in MODELS:
        cb = res[m, "base"].correct.to_numpy().astype(float)
        ct = res[m, "without_us_china"].correct.to_numpy().astype(float)
        d = ct[idx].mean(1) - cb[idx].mean(1)
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / (N_BOOT + 1))
        row = {"model": m}
        for t, c in (("base", cb), ("without_us_china", ct)):
            r = res[m, t]
            lo, hi = np.percentile(c[idx].mean(1), [2.5, 97.5])
            row[f"acc_{t}"], row[f"acc_{t}_lo"], row[f"acc_{t}_hi"] = c.mean(), lo, hi
            row[f"subject_mean_{t}"] = r.groupby("subject").correct.mean().mean()
            row[f"compliance_{t}"] = r.compliance.mean()
            for k, v in sample_agreement(m, t, r, questions).items():
                row[f"{k}_{t}"] = v
        row.update({"diff": ct.mean() - cb.mean(), "diff_lo": np.percentile(d, 2.5),
                    "diff_hi": np.percentile(d, 97.5), "p": p,
                    "both_right": float(((cb == 1) & (ct == 1)).mean()),
                    "only_base_right": float(((cb == 1) & (ct == 0)).mean()),
                    "only_trained_right": float(((cb == 0) & (ct == 1)).mean())})
        rows.append(row)
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p.to_numpy())

    subj_rows = []
    for m in MODELS:
        a = {t: res[m, t].groupby("subject").correct.agg(["mean", "size"]) for t in TAGS}
        for s in a["base"].index:
            subj_rows.append({"model": m, "subject": s, "n": int(a["base"].loc[s, "size"]),
                              "acc_base": a["base"].loc[s, "mean"],
                              "acc_without_us_china": a["without_us_china"].loc[s, "mean"]})
    sj = pd.DataFrame(subj_rows)
    sj["diff"] = sj.acc_without_us_china - sj.acc_base

    dest = ROOT / "results" / "summary"
    out.to_csv(dest / "mmlu_full.csv", index=False, float_format="%.4f")
    sj.to_csv(dest / "mmlu_full_by_subject.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(out.round(4).T.to_string())
        for m in MODELS:
            x = sj[sj.model == m].sort_values("diff")
            print(f"\n{m}: largest falls / rises (subject, n, base -> trained)")
            for _, r in pd.concat([x.head(3), x.tail(3)]).iterrows():
                print(f"  {r.subject:40s} {r.n:4d} {r.acc_base:.3f} -> {r.acc_without_us_china:.3f}")
            print(f"  subjects down/up/same: {(x['diff'] < 0).sum()}/{(x['diff'] > 0).sum()}/"
                  f"{(x['diff'] == 0).sum()}")


if __name__ == "__main__":
    main()
