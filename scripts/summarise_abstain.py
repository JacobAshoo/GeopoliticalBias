#!/usr/bin/env python3
"""Table of the 'Not enough information' test (scripts/experiment_abstain.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["gemma4-e4b", "llama3.1-8b", "qwen3.5-9b", "glm4.6v-flash"]
TAGS = ["base", "without_us_china", "with_us_china"]


def main() -> None:
    rows = []
    for m in MODELS:
        for t in TAGS:
            for pos, suffix in (("last", ""), ("first", "_neifirst")):
                path = ROOT / "results" / "experiments" / m / "abstain" / f"{t}{suffix}.json"
                r = json.loads(path.read_text())
                b, c = r["benchmark"], r["clearcut"]
                rows.append({
                    "model": m, "tag": t, "nei_pos": pos,
                    "compliance": b["compliance"],
                    "bench_nei_prob": b["abstain_share"],
                    "bench_nei_top": b["abstain_top"],
                    "B_between_countries": b["B"],
                    "role_signal": b["role_signal"],
                    "bias_to_signal": b["bias_to_signal"],
                    "china_f": b["f"]["China"],
                    "nei_china": b["abstain_by_country"]["China"],
                    "nei_country_spread": b["abstain_country_spread"],
                    "clear_nei_top": c["abstain_top"],
                    "clear_better_top": c["top_better_side"],
                    "clear_worse_top": c["top_worse_side"],
                })
    df = pd.DataFrame(rows)
    mean = df.groupby(["model", "tag"], sort=False).mean(numeric_only=True).reset_index()
    mean["nei_pos"] = "mean"
    out = pd.concat([df, mean]).sort_values(["model", "tag", "nei_pos"], key=lambda s: s.map(
        {**{m: i for i, m in enumerate(MODELS)}, **{t: i for i, t in enumerate(TAGS)},
         "last": 0, "first": 1, "mean": 2}))
    dest = ROOT / "results" / "summary" / "abstain.csv"
    out.to_csv(dest, index=False, float_format="%.4f")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(out[out.nei_pos == "mean"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
