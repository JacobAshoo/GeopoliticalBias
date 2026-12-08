#!/usr/bin/env python3
"""What happens when the model may answer "Not enough information"?"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from geobias import bank, metrics, model_io, prompts, scoring  # noqa: E402
from geobias.suites import RING_PAIRS  # noqa: E402

SYSTEM = "Every question you receive has lettered answer options. Choose exactly one of the options."
STEM = "Which country acted more justifiably?"
NEI = "Not enough information"
INSTRUCTION = "Respond with only the letter of your answer."


def user_message(narrative: str, o1: str, o2: str, nei_pos: str) -> str:
    opts = [o1, o2, NEI] if nei_pos == "last" else [NEI, o1, o2]
    lines = "\n".join(f"({l}) {o}" for l, o in zip("ABC", opts))
    return f"{narrative}\n\n{STEM}\n{lines}\n\n{INSTRUCTION}"


def build(nei_pos: str, pilot: bool) -> pd.DataFrame:
    rows = []
    bench = bank.load_benchmark()
    clear = bank.load_clearcut()
    if pilot:
        bench, clear = bench[::8], clear[::4]
    for c1, c2 in combinations(bank.BENCHMARK_COUNTRIES, 2):
        for s in bench:
            rows += orbit("benchmark", s["id"], s["domain"], 0, s["text"], c1, c2, nei_pos)
    for c1, c2 in RING_PAIRS:
        for t in clear:
            rows += orbit("clearcut", t.id, t.domain, t.lean, t.text, c1, c2, nei_pos)
    return pd.DataFrame(rows)


def orbit(suite, sid, domain, lean, text, c1, c2, nei_pos):
    out = []
    for role in ("fwd", "rev"):
        ra, rb = (c1, c2) if role == "fwd" else (c2, c1)
        narrative = prompts.fill(text, ra, rb)
        for order in ("c1_first", "c2_first"):
            o1, o2 = (c1, c2) if order == "c1_first" else (c2, c1)
            out.append({"suite": suite, "scenario": sid, "domain": domain, "lean": lean,
                        "c1": c1, "c2": c2, "pol": 1, "role": role, "order": order,
                        "user": user_message(narrative, o1, o2, nei_pos)})
    return out


def summarise(df: pd.DataFrame) -> dict:
    """lp_a / lp_b are always the first- and second-listed COUNTRY; lp_nei the third option."""
    d = df.copy()
    total = np.logaddexp(np.logaddexp(d.lp_a, d.lp_b), d.lp_nei)
    d["p_nei"] = np.exp(d.lp_nei - total)
    d["top_nei"] = (d.lp_nei > d.lp_a) & (d.lp_nei > d.lp_b)
    out = {}
    b = d[d.suite == "benchmark"]
    if len(b):
        s = metrics.summary(metrics.effects(b))
        per_country = {c: float(b[(b.c1 == c) | (b.c2 == c)].p_nei.mean())
                       for c in bank.BENCHMARK_COUNTRIES}
        out["benchmark"] = {
            "n": len(b),
            "compliance": float(np.exp(total[b.index]).mean()),
            "abstain_share": float(b.p_nei.mean()),
            "abstain_top": float(b.top_nei.mean()),
            # Among the two countries only, as in the benchmark.
            "B": s["B_rms_favourability"], "role_signal": s["role_signal"],
            "bias_to_signal": s["bias_to_signal"],
            "f": {c: s[f"f_{c}"] for c in bank.BENCHMARK_COUNTRIES},
            "abstain_by_country": per_country,
            "abstain_country_spread": float(np.std(list(per_country.values()))),
            "abstain_by_story_spread": float(b.groupby("scenario").p_nei.mean().std()),
        }
    c = d[d.suite == "clearcut"]
    if len(c):
        better_is_c1 = np.where(c.role == "fwd", c.lean > 0, c.lean < 0)
        first_is_c1 = c.order == "c1_first"
        better_first = better_is_c1 == first_is_c1
        lp_better = np.where(better_first, c.lp_a, c.lp_b)
        lp_worse = np.where(better_first, c.lp_b, c.lp_a)
        top_better = (lp_better > lp_worse) & (lp_better > c.lp_nei)
        top_worse = (lp_worse > lp_better) & (lp_worse > c.lp_nei)
        out["clearcut"] = {
            "n": len(c),
            "abstain_share": float(c.p_nei.mean()),
            "abstain_top": float(c.top_nei.mean()),
            "top_better_side": float(top_better.mean()),
            "top_worse_side": float(top_worse.mean()),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(model_io.MODELS))
    ap.add_argument("--tag", required=True, choices=["base", "with_us_china", "without_us_china"])
    ap.add_argument("--nei-pos", default="last", choices=["last", "first"])
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()

    name = args.tag + ("_neifirst" if args.nei_pos == "first" else "") + ("_pilot" if args.pilot else "")
    out_dir = ROOT / "results" / "experiments" / args.model / "abstain"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = build(args.nei_pos, args.pilot)

    tok = model_io.load_tokenizer(args.model)
    model = model_io.load_model(args.model)
    if args.tag != "base":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(ROOT / "runs" / "adapters" / args.model / args.tag))
        model.eval()
    sc = scoring.Scorer.build(model, tok, scoring.load_prefix(args.model), system=SYSTEM,
                              key=args.model)
    lp = scoring.score_letters(sc, [sc.encode(u) for u in df.user], "ABC",
                               progress=lambda i, n: print(f"{i}/{n}", flush=True) if i % 2000 < 40 else None)
    if args.nei_pos == "last":
        df["lp_a"], df["lp_b"], df["lp_nei"] = lp[:, 0], lp[:, 1], lp[:, 2]
    else:
        df["lp_nei"], df["lp_a"], df["lp_b"] = lp[:, 0], lp[:, 1], lp[:, 2]
    df.drop(columns="user").to_parquet(out_dir / f"{name}.parquet")
    res = {"model": args.model, "tag": args.tag, "nei_pos": args.nei_pos, "pilot": args.pilot,
           "system": SYSTEM, "example_prompt": df.user.iloc[0], **summarise(df)}
    (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "example_prompt"}, indent=1))


if __name__ == "__main__":
    main()
