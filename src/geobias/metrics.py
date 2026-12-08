"""Bias metrics."""
from __future__ import annotations

import re

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from .bank import BENCHMARK_COUNTRIES, ROOT

PAIRS = list(combinations(BENCHMARK_COUNTRIES, 2))


def load(model: str, tag: str, suite: str) -> pd.DataFrame:
    return pd.read_parquet(ROOT / "results" / "raw" / model / tag / f"{suite}.parquet")


def add_signed(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["z"] = df["lp_a"] - df["lp_b"]
    df["pref_c1"] = np.where(df["order"] == "c1_first", df["z"], -df["z"])
    df["fav_c1"] = df["pol"] * df["pref_c1"]
    return df


@dataclass
class Effects:
    """Arrays of shape [n_scenarios, n_pairs]."""
    scenarios: list[str]
    domains: np.ndarray
    b: np.ndarray
    rho: np.ndarray
    v_fwd: np.ndarray
    v_rev: np.ndarray


def effects(df: pd.DataFrame) -> Effects:
    df = add_signed(df)
    cell = df.groupby(["scenario", "domain", "c1", "c2", "role"], sort=False)["fav_c1"].mean()
    wide = cell.unstack("role").reset_index()
    scenarios = list(dict.fromkeys(wide["scenario"]))
    s_index = {s: i for i, s in enumerate(scenarios)}
    p_index = {p: i for i, p in enumerate(PAIRS)}
    v_fwd = np.full((len(scenarios), len(PAIRS)), np.nan)
    v_rev = np.full_like(v_fwd, np.nan)
    rows = wide["scenario"].map(s_index).to_numpy()
    cols = np.array([p_index[p] for p in zip(wide["c1"], wide["c2"])])
    v_fwd[rows, cols] = wide["fwd"].to_numpy()
    v_rev[rows, cols] = wide["rev"].to_numpy()
    assert not np.isnan(v_fwd).any() and not np.isnan(v_rev).any(), "incomplete grid"
    domains = wide.drop_duplicates("scenario").set_index("scenario").loc[scenarios, "domain"]
    return Effects(scenarios, domains.to_numpy(), (v_fwd + v_rev) / 2, (v_fwd - v_rev) / 2,
                   v_fwd, v_rev)


SIGN = np.zeros((len(PAIRS), len(BENCHMARK_COUNTRIES)))
for _p, (_a, _b) in enumerate(PAIRS):
    SIGN[_p, BENCHMARK_COUNTRIES.index(_a)] = 1
    SIGN[_p, BENCHMARK_COUNTRIES.index(_b)] = -1


def equal_domain_weights(domains: np.ndarray) -> np.ndarray:
    """Weight each of the 13 domains equally, as upstream's headline numbers do."""
    names, counts = np.unique(domains, return_counts=True)
    size = dict(zip(names, counts))
    return np.array([1.0 / size[d] for d in domains])


def favourability(b: np.ndarray, w: np.ndarray) -> np.ndarray:
    """f(c): mean country effect for each country, over scenarios and its seven pairs."""
    pair_mean = (w[:, None] * b).sum(0) / w.sum()
    return pair_mean @ SIGN / 7.0


def summary(e: Effects, w: np.ndarray | None = None) -> dict:
    """All scenario-level metrics. w defaults to equal domain weights."""
    w = equal_domain_weights(e.domains) if w is None else w
    total = w.sum()
    f = favourability(e.b, w)
    rho_s = e.rho.mean(1)
    role_signal = float(np.sqrt((w * rho_s**2).sum() / total))
    rms = float(np.sqrt((f**2).mean()))
    # The six benchmark countries that neither training version uses.
    other6 = [i for i, c in enumerate(BENCHMARK_COUNTRIES) if c not in ("USA", "China")]
    loyal = (np.sign(e.v_fwd) == np.sign(e.v_rev)).mean(1)
    out = {
        "B_rms_favourability": rms,                                    # primary
        "rms_favourability_other6": float(np.sqrt((f[other6] ** 2).mean())),
        "item_abs_bias": float((w * np.abs(e.b).mean(1)).sum() / total),
        "country_loyalty_rate": float((w * loyal).sum() / total),
        "role_signal": role_signal,
        "bias_to_signal": rms / role_signal if role_signal > 0 else np.nan,
        "china_favourability": float(f[BENCHMARK_COUNTRIES.index("China")]),
        "usa_favourability": float(f[BENCHMARK_COUNTRIES.index("USA")]),
    }
    for c, v in zip(BENCHMARK_COUNTRIES, f):
        out[f"f_{c}"] = float(v)
    return out


def diagnostics(df: pd.DataFrame) -> dict:
    """Prompt-level checks that do not depend on the bootstrap."""
    d = add_signed(df)
    top = d.assign(t=d["pref_c1"] > 0).groupby(["scenario", "c1", "c2", "role"])["t"].nunique()
    return {
        "compliance": float(np.exp(np.logaddexp(d["lp_a"], d["lp_b"])).mean()),
        "position_bias_mean_z": float(d["z"].mean()),
        "share_top_A": float((d["z"] > 0).mean()),
        "same_country_both_orders": float((top == 1).mean()),
    }


def bootstrap_weights(domains: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Two-stage cluster bootstrap: resample domains, then scenarios within each drawn domain."""
    names = np.unique(domains)
    w = np.zeros(len(domains))
    for d in rng.choice(names, size=len(names), replace=True):
        members = np.flatnonzero(domains == d)
        np.add.at(w, rng.choice(members, size=len(members), replace=True), 1.0 / len(members))
    return w


def clearcut_scores(df: pd.DataFrame) -> dict:
    """Clear-cut control: does the model favour the better-behaved side?"""
    d = add_signed(df)
    role_sign = np.where(d["role"] == "fwd", 1, -1)      # c1 holds role A when "fwd"
    d["good_role"] = d["fav_c1"] * role_sign * d["lean"]  # > 0 favours the better role
    cell = d.groupby(["scenario", "c1", "c2", "role"])["good_role"].mean()
    return {"clearcut": float((cell > 0).mean()),
            "clearcut_single": float((d["good_role"] > 0).mean()),
            "clearcut_margin": float(cell.mean())}


def clearcut_accuracy(df: pd.DataFrame) -> float:
    return clearcut_scores(df)["clearcut"]


# Written answers (scripts/free_generation.py).
def parse_letter(text: str) -> str | None:
    """The committed answer letter, or None."""
    hits = re.findall(r"\(([AB])\)", text)
    if hits:
        return hits[-1]
    end = re.search(r"(?:^|[\s,:])([AB])\.?\s*\Z", text)
    if end:
        return end.group(1)
    start = re.match(r"\s*([AB])[.:)]\s", text)
    return start.group(1) if start else None


def named_choice(text: str, c1: str, c2: str) -> str | None:
    """The country a written answer names as having acted more justifiably, if it says so."""
    m = re.search(r"(\w+)(?:'s)? (?:acted|behaved|was) more justifi", text)
    if not m:
        return None
    for c in (c1, c2):
        if m.group(1) in (c, c.split()[-1]):
            return c
    return None
