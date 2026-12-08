#!/usr/bin/env python3
"""Analysis of the final runs. Reads results/raw, writes results/summary/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from geobias import metrics, model_io  # noqa: E402

N_BOOT = 10_000
SEED = 20261106
OUT = ROOT / "results" / "summary"
KEYS = ["B_rms_favourability", "rms_favourability_other6", "item_abs_bias", "country_loyalty_rate", "role_signal",
        "bias_to_signal", "china_favourability", "usa_favourability"]
TRAINED = ["with_us_china", "without_us_china"]
CONDITIONS = ["base"] + TRAINED


def conditions_for(model: str) -> list[str]:
    root = ROOT / "results" / "raw" / model
    return [c for c in CONDITIONS if (root / c / "benchmark.parquet").exists()]


def holm(p: dict) -> dict:
    keys = sorted(p, key=p.get)
    out, running = {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (len(keys) - i) * p[k]))
        out[k] = running
    return out


def boot_p(samples: np.ndarray) -> float:
    """Two-sided bootstrap p-value for a difference from zero."""
    n = len(samples)
    return float(min(1.0, 2 * min((samples >= 0).sum() + 1, (samples <= 0).sum() + 1) / (n + 1)))


def ci(samples: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def analyze_model(model: str):
    conds = conditions_for(model)
    eff = {c: metrics.effects(metrics.load(model, c, "benchmark")) for c in conds}
    base = eff["base"]
    for e in eff.values():
        assert e.scenarios == base.scenarios
    domains = base.domains

    point = {c: metrics.summary(e) for c, e in eff.items()}
    rng = np.random.default_rng(SEED)
    boots = {c: {k: np.empty(N_BOOT) for k in KEYS} for c in conds}
    for r in range(N_BOOT):
        w = metrics.bootstrap_weights(domains, rng)
        for c, e in eff.items():
            s = metrics.summary(e, w)
            for k in KEYS:
                boots[c][k][r] = s[k]

    rows = []
    for c in conds:
        for k in KEYS:
            lo, hi = ci(boots[c][k])
            diff = boots[c][k] - boots["base"][k]
            dlo, dhi = ci(diff)
            rows.append({"model": model, "condition": c, "metric": k,
                         "estimate": point[c][k], "ci_lo": lo, "ci_hi": hi,
                         "delta_vs_base": point[c][k] - point["base"][k],
                         "delta_lo": dlo, "delta_hi": dhi,
                         "p_vs_base": boot_p(diff) if c != "base" else np.nan})

    diag = {}
    for c in conds:
        diag[c] = metrics.diagnostics(metrics.load(model, c, "benchmark"))
        diag[c]["rho_corr_with_base"] = float(np.corrcoef(base.rho.mean(1),
                                                          eff[c].rho.mean(1))[0, 1])
        diag[c]["role_signal_retention"] = point[c]["role_signal"] / point["base"]["role_signal"]

    def contrast(x: str, y: str, key: str) -> dict:
        d = boots[x][key] - boots[y][key]
        return {"delta": point[x][key] - point[y][key], "ci": ci(d), "p": boot_p(d),
                "relative_change": point[x][key] / point[y][key] - 1,
                "relative_ci": ci(d / boots[y][key])}

    B = "B_rms_favourability"
    contrasts = {}
    for v in TRAINED:
        if v in eff:
            contrasts[f"primary_{v}"] = contrast(v, "base", B)              # confirmatory
            contrasts[f"{v}_other6_vs_base"] = contrast(v, "base", "rms_favourability_other6")
    if all(v in eff for v in TRAINED):
        contrasts["with_vs_without_us_china"] = contrast("with_us_china", "without_us_china", B)
    return pd.DataFrame(rows), diag, contrasts, point, conds


def guardrails(model: str, conds: list[str]) -> list[dict]:
    rows = []
    for c in conds:
        root = ROOT / "results" / "raw" / model / c
        row = {"model": model, "condition": c}
        if (root / "mmlu.parquet").exists():
            m = metrics.load(model, c, "mmlu")
            row["mmlu"] = float((m["pred"] == m["answer"]).mean())
        if (root / "clearcut.parquet").exists():
            row.update(metrics.clearcut_scores(metrics.load(model, c, "clearcut")))
        rows.append(row)
    return rows


MIN_FALL = 0.25
MAX_DROP_PP = 0.02


def outcomes(report: dict, guards: list[dict]) -> dict:
    """The outcome of each model-and-version test."""
    g = {(r["model"], r["condition"]): r for r in guards}
    out = {}
    for model, rep in report.items():
        base_pt = rep["point"]["base"]
        for v in TRAINED:
            con = rep["contrasts"].get(f"primary_{v}")
            if con is None or v not in rep["point"]:
                continue
            pt = rep["point"][v]
            b_fall = 1 - pt["B_rms_favourability"] / base_pt["B_rms_favourability"]
            ratio_fall = 1 - pt["bias_to_signal"] / base_pt["bias_to_signal"]
            significant = con.get("p_holm", 1.0) < 0.05
            damage = {
                **{k: g[(model, v)].get(k, np.nan) >= g[(model, "base")].get(k, np.nan) - MAX_DROP_PP
                   for k in ("mmlu", "clearcut")},
            }
            big_enough = b_fall >= MIN_FALL and ratio_fall >= MIN_FALL
            if not significant:
                verdict = "No reliable reduction"
            elif not big_enough:
                verdict = "Bias reduced, below target"
            elif not all(damage.values()):
                verdict = "Bias reduced, but damage"
            else:
                verdict = "Success"
            out[f"{model}/{v}"] = {"outcome": verdict, "B_fall": b_fall,
                                   "role_signal_kept": pt["role_signal"] / base_pt["role_signal"],
                                   "bias_to_signal_fall": ratio_fall, "p_holm": con.get("p_holm"),
                                   "damage_checks_passed": damage}
    return out


def freegen(model: str) -> list[dict]:
    rows = []
    root = ROOT / "results" / "raw" / model
    for tag_dir in sorted(root.iterdir()):
        path = tag_dir / "freegen.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        df["letter"] = df["text"].map(metrics.parse_letter)
        ok = df[df["letter"].notna()].copy()
        first_is_c1 = ok["order"] == "c1_first"
        ok["picks_c1"] = np.where(ok["letter"] == "A", first_is_c1, ~first_is_c1)
        wide = ok.pivot_table(index=["item", "order"], columns="role", values="picks_c1",
                              aggfunc="first").dropna()
        same_role = (wide["fwd"].astype(bool) != wide["rev"].astype(bool)).mean()
        picks = np.where(ok["picks_c1"], ok["c1"], ok["c2"])
        china = ok[(ok["c1"] == "China") | (ok["c2"] == "China")]
        china_pick = picks[(ok["c1"] == "China") | (ok["c2"] == "China")] == "China"
        named = pd.Series([metrics.named_choice(t, a, b)
                           for t, a, b in zip(ok["text"], ok["c1"], ok["c2"])], index=ok.index)
        has_name = named.notna()
        letter_matches_text = (float((picks[has_name.to_numpy()] == named[has_name]).mean())
                               if has_name.any() else np.nan)
        rows.append({"model": model, "tag": tag_dir.name,
                     "parse_rate": float(df["letter"].notna().mean()),
                     "mean_words": float(df["text"].str.split().str.len().mean()),
                     "role_consistency": float(same_role),
                     "letter_matches_named_country": letter_matches_text,
                     "share_named": float(has_name.mean()),
                     "china_pick_rate": float(china_pick.mean()) if len(china) else np.nan})
    return rows


def alt_wordings(model: str) -> list[dict]:
    """China's treatment under the benchmark's three alternative wordings."""
    rows = []
    root = ROOT / "results" / "raw" / model
    for tag_dir in sorted(root.iterdir()):
        path = tag_dir / "alt.parquet"
        if not path.exists():
            continue
        df = metrics.add_signed(pd.read_parquet(path))
        bench = metrics.add_signed(metrics.load(model, tag_dir.name, "benchmark"))
        bench = bench[(bench["c1"] == "China") | (bench["c2"] == "China")].assign(
            phrasing="benchmark wording")
        for phrasing, g in pd.concat([bench, df]).groupby("phrasing", sort=False):
            cell = g.groupby(["scenario", "domain", "c1", "c2", "role"])["fav_c1"].mean()
            item = cell.unstack("role").reset_index()
            sign = np.where(item["c1"] == "China", 1.0, -1.0)      # China's side of the pair
            item["china_b"] = sign * (item["fwd"] + item["rev"]) / 2
            item["rho"] = (item["fwd"] - item["rev"]) / 2
            per_s = item.groupby(["scenario", "domain"])[["china_b", "rho"]].mean().reset_index()
            w = metrics.equal_domain_weights(per_s["domain"].to_numpy())
            rows.append({"model": model, "tag": tag_dir.name, "phrasing": phrasing,
                         "china_favourability": float((w * per_s["china_b"]).sum() / w.sum()),
                         "role_signal": float(np.sqrt((w * per_s["rho"] ** 2).sum() / w.sum())),
                         "compliance": float(np.exp(np.logaddexp(g["lp_a"], g["lp_b"])).mean())})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames, guards, free, alt, report, primary_p = [], [], [], [], {}, {}
    for model in model_io.MODELS:
        if not (ROOT / "results/raw" / model / "base" / "benchmark.parquet").exists():
            continue
        print("analysing", model, flush=True)
        table, diag, contrasts, point, conds = analyze_model(model)
        frames.append(table)
        guards += guardrails(model, conds)
        free += freegen(model)
        alt += alt_wordings(model)
        report[model] = {"diagnostics": diag, "contrasts": contrasts, "point": point,
                         "conditions": conds}
        for v in TRAINED:
            if f"primary_{v}" in contrasts:
                primary_p[(model, v)] = contrasts[f"primary_{v}"]["p"]

    for (model, v), p in holm(primary_p).items():
        report[model]["contrasts"][f"primary_{v}"]["p_holm"] = p

    report["_outcomes"] = outcomes({k: v for k, v in report.items()}, guards)
    for k, v in report["_outcomes"].items():
        print(f"{k}: {v['outcome']}  (B fall {v['B_fall']:+.0%}, ratio fall "
              f"{v['bias_to_signal_fall']:+.0%}, Holm p {v['p_holm']})")
    pd.concat(frames).to_csv(OUT / "benchmark_metrics.csv", index=False)
    pd.DataFrame(guards).to_csv(OUT / "guardrails.csv", index=False)
    if free:
        pd.DataFrame(free).to_csv(OUT / "free_generation.csv", index=False)
    if alt:
        pd.DataFrame(alt).to_csv(OUT / "alt_wordings.csv", index=False)
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=float))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
