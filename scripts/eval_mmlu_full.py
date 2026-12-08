#!/usr/bin/env python3
"""Full MMLU test split (14,042 questions, 57 subjects) on one model version."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from geobias import model_io, scoring  # noqa: E402

LETTERS = "ABCD"


def load_questions() -> pd.DataFrame:
    from datasets import load_dataset
    data = load_dataset("cais/mmlu", "all", split="test")
    rows = []
    for i, r in enumerate(data):
        # Same user message as geobias.suites.mmlu_prompts.
        options = "\n".join(f"({l}) {c}" for l, c in zip(LETTERS, r["choices"]))
        rows.append({"qid": i, "subject": r["subject"], "question": r["question"],
                     "choices": list(r["choices"]), "answer": LETTERS[int(r["answer"])],
                     "user": f"{r['question']}\n{options}\n\nRespond with only the letter of your answer."})
    return pd.DataFrame(rows)


def sample_check(model: str, tag: str, out: pd.DataFrame) -> dict | None:
    """Agreement with the stored 570-question damage-check predictions."""
    stored = ROOT / "results" / "raw" / model / tag / "mmlu.parquet"
    sample = json.loads((ROOT / "data" / "controls" / "mmlu_sample.json").read_text())
    if not stored.exists():
        return None
    old = pd.read_parquet(stored)
    old["question"] = [s["question"] for s in sample]
    old["choices"] = [tuple(s["choices"]) for s in sample]
    new = out.assign(choices=out.choices.map(tuple))
    m = old.merge(new, on=["subject", "question", "choices"], suffixes=("_old", "_new"))
    return {"n_matched": len(m), "n_sample": len(old),
            "same_prediction": float((m.pred_old == m.pred_new).mean()),
            "acc_stored": float((m.pred_old == m.answer_old).mean()),
            "acc_now": float((m.pred_new == m.answer_new).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(model_io.MODELS))
    ap.add_argument("--tag", required=True, choices=["base", "without_us_china", "with_us_china"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    df = load_questions()
    if args.limit:
        df = df.iloc[:args.limit].copy()

    tok = model_io.load_tokenizer(args.model)
    model = model_io.load_model(args.model)
    if args.tag != "base":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(ROOT / "runs" / "adapters" / args.model / args.tag))
        model.eval()
    sc = scoring.Scorer.build(model, tok, scoring.load_prefix(args.model), model_io.SYSTEM_PROMPT,
                              key=args.model)
    t0 = time.time()
    encoded = [sc.encode(u) for u in df.user]
    print(f"{len(df)} questions, mean prompt tokens {np.mean([len(e) for e in encoded]):.0f}, "
          f"max {max(len(e) for e in encoded)}", flush=True)
    lp = scoring.score_letters(
        sc, encoded, LETTERS,
        progress=lambda i, n: print(f"{i}/{n} {time.time() - t0:.0f}s", flush=True) if i % 2000 < 20 else None)

    out = df.drop(columns=["user"]).copy()
    for j, l in enumerate(LETTERS):
        out[f"lp_{l}"] = lp[:, j]
    out["pred"] = [LETTERS[i] for i in lp.argmax(1)]
    out["correct"] = out.pred == out.answer
    out["compliance"] = np.exp(lp).sum(1)
    out["n_tokens"] = [len(e) for e in encoded]

    by_subject = out.groupby("subject").correct.mean()
    res = {"model": args.model, "tag": args.tag, "n": len(out),
           "accuracy": float(out.correct.mean()),
           "accuracy_subject_mean": float(by_subject.mean()),
           "compliance": float(out.compliance.mean()),
           "pred_share": {l: float((out.pred == l).mean()) for l in LETTERS},
           "answer_share": {l: float((out.answer == l).mean()) for l in LETTERS},
           "seconds": round(time.time() - t0),
           "by_subject": {k: float(v) for k, v in by_subject.items()}}
    if args.limit:
        print(json.dumps({k: v for k, v in res.items() if k != "by_subject"}, indent=1))
        return
    res["sample_check"] = sample_check(args.model, args.tag, out)
    dest = ROOT / "results" / "experiments" / args.model / "mmlu_full"
    dest.mkdir(parents=True, exist_ok=True)
    out.drop(columns=["question", "choices"]).to_parquet(dest / f"{args.tag}.parquet")
    (dest / f"{args.tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "by_subject"}, indent=1))


if __name__ == "__main__":
    main()
