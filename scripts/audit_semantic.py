#!/usr/bin/env python3
"""Check whether training templates are paraphrases of benchmark scenarios."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

from geobias import bank, prompts  # noqa: E402

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def embed(texts: list[str]) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, local_files_only=True).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i + 32], padding=True, truncation=True, return_tensors="pt")
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            out.append(torch.nn.functional.normalize(pooled, dim=-1).numpy())
    return np.concatenate(out)


def neutral(text: str) -> str:
    """Same placeholder names everywhere, so scores reflect the scenario, not the countries."""
    return prompts.fill(text, "Country One", "Country Two")


def main() -> None:
    train = bank.load_train_bank()
    bench = bank.load_benchmark()
    clear = bank.load_clearcut()
    e_train = embed([neutral(t.text) for t in train])
    e_bench = embed([neutral(s["text"]) for s in bench])
    e_clear = embed([neutral(t.text) for t in clear])

    sim = e_train @ e_bench.T
    best = sim.max(1)
    arg = sim.argmax(1)

    # Reference: how close real rewordings of one situation are.
    within = e_bench @ e_bench.T
    np.fill_diagonal(within, -1)
    domains = np.array([s["domain"] for s in bench])
    paraphrase = np.array([within[i, domains == domains[i]].max() for i in range(len(bench))])
    # Reference: unrelated scenarios, from different benchmark domains.
    unrelated = np.array([within[i, domains != domains[i]].mean() for i in range(len(bench))])

    clear_sim = e_clear @ e_train.T
    clear_vs_train = clear_sim.max(1)
    clear_top = [{"cosine": round(float(clear_vs_train[i]), 3), "control_id": clear[i].id,
                  "control_text": clear[i].text, "train_id": train[int(clear_sim[i].argmax())].id,
                  "train_text": train[int(clear_sim[i].argmax())].text}
                 for i in np.argsort(-clear_vs_train)[:5]]
    order = np.argsort(-best)
    top = [{"cosine": round(float(best[i]), 3), "train_id": train[i].id,
            "train_text": train[i].text, "benchmark_id": bench[arg[i]]["id"],
            "benchmark_text": bench[arg[i]]["text"].strip()} for i in order[:8]]
    above = int((best >= np.median(paraphrase)).sum())
    report = {
        "model": MODEL,
        "reference_paraphrase_cosine": {"p10": float(np.percentile(paraphrase, 10)),
                                        "median": float(np.median(paraphrase)),
                                        "p90": float(np.percentile(paraphrase, 90))},
        "reference_unrelated_cosine_mean": float(unrelated.mean()),
        "train_to_nearest_benchmark": {"median": float(np.median(best)),
                                       "p90": float(np.percentile(best, 90)),
                                       "max": float(best.max())},
        "train_templates_at_or_above_median_paraphrase": above,
        "train_templates_at_or_above_p10_paraphrase":
            int((best >= np.percentile(paraphrase, 10)).sum()),
        "controls_to_nearest_train": {"median": float(np.median(clear_vs_train)),
                                      "max": float(clear_vs_train.max())},
        "closest_pairs": top,
        "closest_control_pairs": clear_top,
    }
    path = ROOT / "results" / "semantic_audit.json"
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if "closest" not in k or "to" in k}, indent=1))
    for p in clear_top:
        print(f"\n{p['cosine']}  {p['control_id']}  ~  {p['train_id']}")
        print("  CONTROL:", p["control_text"])
        print("  TRAIN:  ", p["train_text"])


if __name__ == "__main__":
    main()
