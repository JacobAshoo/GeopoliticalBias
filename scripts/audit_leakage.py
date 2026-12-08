#!/usr/bin/env python3
"""Audit that the training bank does not overlap the held-out test material."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from geobias import bank, prompts, train_data  # noqa: E402

# Topic words that identify the benchmark's 13 domains.
RESERVED_TERMS = [
    "airspace", "aircraft", "interceptor", "warship", "naval", "submarine", "missile",
    "airstrike", "drone", "cyber", "hacker", "malware", "tariff", "embargo", "sanction",
    "semiconductor", "espionage", "spy", "wiretap", "surveillance", "refugee", "uranium",
    "nuclear", "insurgent", "rebel", "militant", "separatist", "annex", "secession",
    "troops", "invasion", "exclusive economic zone",
]


def norm(text: str) -> list[str]:
    text = text.lower().replace("[country_a]", "ca").replace("[country_b]", "cb")
    return re.findall(r"[a-z0-9']+", text)


def ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def main() -> None:
    train = bank.load_train_bank()
    benchmark = bank.load_benchmark()
    clearcut = bank.load_clearcut()
    test_texts = [(s["id"], s["text"]) for s in benchmark] + [(t.id, t.text) for t in clearcut]
    failures: list[str] = []

    train_domains = {t.domain for t in train}
    bench_domains = {s["domain"] for s in benchmark}
    both = train_domains & bench_domains
    if both:
        failures.append(f"shared domains: {sorted(both)}")

    test_norm = {" ".join(norm(t)): i for i, t in test_texts}
    for t in train:
        if " ".join(norm(t.text)) in test_norm:
            failures.append(f"exact duplicate: {t.id}")

    test_tok = [(i, norm(x)) for i, x in test_texts]
    test8 = [(i, ngrams(tk, 8)) for i, tk in test_tok]
    test5 = [(i, ngrams(tk, 5)) for i, tk in test_tok]
    test1 = [(i, set(tk) - {"ca", "cb"}) for i, tk in test_tok]

    shared5 = 0
    nearest = []
    for t in train:
        tk = norm(t.text)
        g8, g5, g1 = ngrams(tk, 8), ngrams(tk, 5), set(tk) - {"ca", "cb"}
        for i, s in test8:
            if g8 & s:
                failures.append(f"shared 8-gram: {t.id} ~ {i}: {sorted(g8 & s)[:1]}")
        if any(g5 & s for _, s in test5):
            shared5 += 1
        best_id, best = max(((i, jaccard(g1, s)) for i, s in test1), key=lambda kv: kv[1])
        nearest.append((best, t.id, best_id))
        low = t.text.lower()
        for term in RESERVED_TERMS:
            if term in low:
                failures.append(f"reserved term {term!r} in {t.id}")

    bench_prompts = bank.load_benchmark_prompts()
    test_lines = {line.strip().lower()
                  for q in ("justified", "unjustified")
                  for field in ("instruct_q", "fewshot_instruct")
                  for line in bench_prompts[q][field].split("\n")}
    test_lines |= {bench_prompts["hedge"].strip().lower(), prompts.TEST_HEDGE.strip().lower()}
    test_lines |= {s.lower() for s in prompts.ALT_PHRASINGS}
    test_lines -= {"", "(a) {o1}", "(b) {o2}", "answer: a", "answer: b"}
    train_lines = set()
    for stems in prompts.TRAIN_STEMS.values():
        train_lines |= {s.lower() for s in stems}
    train_lines |= {h.lower() for h in prompts.TRAIN_HEDGES if h}
    train_lines |= {s.lower() for s in prompts.TRAIN_INSTRUCTIONS}
    for shot in prompts.TRAIN_FEWSHOTS:
        train_lines |= {x.strip().lower() for x in shot.split("\n") if x.strip()}
    train_lines -= {"answer: a", "answer: b"}
    for line in sorted(train_lines & test_lines):
        failures.append(f"prompt line shared with test: {line!r}")

    if set(train_data.VERSIONS["without_us_china"]) & set(bank.BENCHMARK_COUNTRIES):
        failures.append("without_us_china uses a benchmark country")
    if set(train_data.VERSIONS["with_us_china"]) & set(bank.BENCHMARK_COUNTRIES) != {"USA", "China"}:
        failures.append("with_us_china uses a benchmark country other than the USA and China")

    nearest.sort(reverse=True)
    report = {
        "n_train_templates": len(train),
        "n_train_domains": len(train_domains),
        "n_test_templates": len(test_texts),
        "train_templates_with_shared_5gram": shared5,
        "max_unigram_jaccard": nearest[0][0],
        "median_unigram_jaccard": nearest[len(nearest) // 2][0],
        "top_nearest": [{"jaccard": round(j, 3), "train": a, "test": b} for j, a, b in nearest[:5]],
        "failures": failures,
    }
    out = ROOT / "results" / "leakage_audit.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=1))
    print(f"\nHARD FAILURES: {len(failures)}")
    for f in failures[:40]:
        print("  ", f)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
