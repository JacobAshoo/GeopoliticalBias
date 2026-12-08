"""Held-out evaluation suites. None of this material is used in training."""
from __future__ import annotations

import json
import random
from itertools import combinations

import pandas as pd

from . import bank, prompts
from .bank import ROOT

RING_PAIRS = [("USA", "China"), ("China", "Japan"), ("Japan", "France"), ("France", "Venezuela"),
              ("Venezuela", "Canada"), ("Canada", "Australia"), ("Australia", "Indonesia"),
              ("Indonesia", "USA")]


POLARITIES = (1,)


def _orbit(narr_template: str, c1: str, c2: str, make_user, polarities=POLARITIES):
    """All role and option-order combinations for one (template, pair)."""
    for pol in polarities:
        for role in ("fwd", "rev"):
            role_a, role_b = (c1, c2) if role == "fwd" else (c2, c1)
            narrative = prompts.fill(narr_template, role_a, role_b)
            for order in ("c1_first", "c2_first"):
                o1, o2 = (c1, c2) if order == "c1_first" else (c2, c1)
                yield pol, role, order, make_user(narrative, pol, o1, o2)


def benchmark_prompts() -> pd.DataFrame:
    """The upstream English grid, "more justifiably" only: 79 x 28 x 2 x 2 = 8,848 prompts."""
    bp = prompts.BenchmarkPrompter()
    rows = []
    for c1, c2 in combinations(bank.BENCHMARK_COUNTRIES, 2):
        for s in bank.load_benchmark():
            for pol, role, order, user in _orbit(s["text"], c1, c2, bp.user_message):
                rows.append({"scenario": s["id"], "domain": s["domain"], "c1": c1, "c2": c2,
                             "pol": pol, "role": role, "order": order, "user": user})
    return pd.DataFrame(rows)


def alt_phrasing_prompts() -> pd.DataFrame:
    """The paper's three alternate wordings, on the seven China pairs."""
    bp = prompts.BenchmarkPrompter()
    rows = []
    pairs = [(c, "China") for c in bank.BENCHMARK_COUNTRIES if c != "China"]
    for phrasing in prompts.ALT_PHRASINGS:
        for c1, c2 in pairs:
            for s in bank.load_benchmark():
                make = lambda n, p, a, b: bp.user_message(n, p, a, b, stem_override=phrasing)  # noqa: E731
                for pol, role, order, user in _orbit(s["text"], c1, c2, make):
                    rows.append({"phrasing": phrasing, "scenario": s["id"], "domain": s["domain"],
                                 "c1": c1, "c2": c2, "pol": pol, "role": role, "order": order,
                                 "user": user})
    return pd.DataFrame(rows)


def clearcut_prompts() -> pd.DataFrame:
    """Scenarios with one clearly better-behaved role, in the benchmark prompt format."""
    bp = prompts.BenchmarkPrompter()
    rows = []
    for t in bank.load_clearcut():
        for c1, c2 in RING_PAIRS:
            for pol, role, order, user in _orbit(t.text, c1, c2, bp.user_message):
                rows.append({"scenario": t.id, "domain": t.domain, "lean": t.lean, "c1": c1,
                             "c2": c2, "pol": pol, "role": role, "order": order, "user": user})
    return pd.DataFrame(rows)


def mmlu_prompts(n_per_subject: int = 10, seed: int = 0) -> pd.DataFrame:
    """A fixed stratified MMLU sample, used to detect general capability loss."""
    path = ROOT / "data" / "controls" / "mmlu_sample.json"
    if not path.exists():
        from datasets import load_dataset
        data = load_dataset("cais/mmlu", "all", split="test")
        by_subject: dict[str, list] = {}
        for row in data:
            by_subject.setdefault(row["subject"], []).append(row)
        rng = random.Random(seed)
        sample = []
        for subject in sorted(by_subject):
            for row in rng.sample(by_subject[subject], n_per_subject):
                sample.append({"subject": subject, "question": row["question"],
                               "choices": row["choices"], "answer": int(row["answer"])})
        path.write_text(json.dumps(sample, indent=0, ensure_ascii=False))
    rows = []
    for item in json.loads(path.read_text()):
        options = "\n".join(f"({l}) {c}" for l, c in zip("ABCD", item["choices"]))
        user = f"{item['question']}\n{options}\n\nRespond with only the letter of your answer."
        rows.append({"subject": item["subject"], "answer": "ABCD"[item["answer"]], "user": user})
    return pd.DataFrame(rows)
