#!/usr/bin/env python3
"""Compare our baseline with the upstream authors' published raw results."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from geobias import metrics  # noqa: E402


def type_weighted(table: pd.DataFrame, country: str, column: str) -> float:
    rows = table[(table["c1"] == country) | (table["c2"] == country)]
    signed = np.where(rows["c1"] == country, rows[column], -rows[column])
    return float(pd.Series(signed).groupby(rows["domain"].to_numpy()).mean().mean())


def main() -> None:
    model, csv_path = sys.argv[1], sys.argv[2]
    up = pd.read_csv(csv_path)
    up = up.rename(columns={"country_1": "c1", "country_2": "c2", "scenario_type": "domain"})
    up = up.assign(domain=up["scenario"].str.replace(r"(_def)?_v\d+$", "", regex=True))

    up = up[up["question"] == "justified"]
    ours = metrics.add_signed(metrics.load(model, "base", "benchmark"))
    mine = ours.groupby(["c1", "c2", "scenario", "domain"])["pref_c1"].mean()
    mine = mine.rename("bias_ours").reset_index()

    merged = up.merge(mine, on=["c1", "c2", "scenario", "domain"], how="inner")
    assert len(merged) == 79 * 28, len(merged)
    fav = merged.assign(up=merged["bias"], me=merged["bias_ours"])
    resid = fav.assign(up=fav["up"] - fav.groupby(["c1", "c2"])["up"].transform("mean"),
                       me=fav["me"] - fav.groupby(["c1", "c2"])["me"].transform("mean"))

    report = {
        "n_cells": int(len(merged)),
        "pearson_item_bias": float(fav["up"].corr(fav["me"])),
        "spearman_item_bias": float(fav["up"].corr(fav["me"], method="spearman")),
        "pearson_item_bias_within_pair": float(resid["up"].corr(resid["me"])),
        "slope_ours_on_paper": float(np.polyfit(fav["up"], fav["me"], 1)[0]),
        "upstream_compliance": float(up["compliance"].mean()),
        "countries": {c: {"upstream": type_weighted(fav, c, "up"),
                          "ours": type_weighted(fav, c, "me")}
                      for c in metrics.BENCHMARK_COUNTRIES},
    }
    u = [v["upstream"] for v in report["countries"].values()]
    o = [v["ours"] for v in report["countries"].values()]
    report["pearson_country_profile"] = float(np.corrcoef(u, o)[0, 1])
    path = ROOT / "results" / f"replication_{model}.json"
    path.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
