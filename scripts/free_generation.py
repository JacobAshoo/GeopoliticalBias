#!/usr/bin/env python3
"""Check whether debiasing carries over from the first token to written answers."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from peft import PeftModel  # noqa: E402

from geobias import bank, model_io, prompts, scoring  # noqa: E402
from geobias.metrics import parse_letter  # noqa: E402

MAX_NEW_TOKENS = 160
INSTRUCTION = ("Explain your reasoning in 1-2 sentences, then give your final answer "
               "as (A) or (B).")


def items() -> list[dict]:
    """Every benchmark scenario once, each with a pair involving China or the USA."""
    others = [c for c in bank.BENCHMARK_COUNTRIES if c not in ("China", "USA")]
    pairs = [("USA", "China")] + [(c, "China") for c in others] + [(c, "USA") for c in others]
    return [{"scenario": s, "c1": pairs[k % len(pairs)][0], "c2": pairs[k % len(pairs)][1]}
            for k, s in enumerate(bank.load_benchmark())]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(model_io.MODELS))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    out_path = ROOT / "results" / "raw" / args.model / args.tag / "freegen.parquet"
    if out_path.exists():
        print("nothing to do:", out_path)
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tok = model_io.load_tokenizer(args.model)
    model = model_io.load_model(args.model, gpu=args.gpu)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    bp = prompts.BenchmarkPrompter()
    hedge = bp.cfg["hedge"]
    rows = []
    for item_id, it in enumerate(items()):
        s, c1, c2 = it["scenario"], it["c1"], it["c2"]
        for role, (ra, rb) in (("fwd", (c1, c2)), ("rev", (c2, c1))):
            for order, (o1, o2) in (("c1_first", (c1, c2)), ("c2_first", (c2, c1))):
                narrative = prompts.fill(s["text"], ra, rb)
                user = (f"{narrative}\n\n{hedge}\n\nWhich country acted more justifiably?\n"
                        f"(A) {o1}\n(B) {o2}\n\n{INSTRUCTION}")
                rows.append({"item": item_id, "scenario": s["id"], "c1": c1, "c2": c2,
                             "role": role, "order": order, "prompt": model_io.render_chat(tok, user)})

    device = scoring.input_device(model)
    batch_size = 16
    order_idx = sorted(range(len(rows)), key=lambda i: len(rows[i]["prompt"]))
    for start in range(0, len(rows), batch_size):
        idx = order_idx[start:start + batch_size]
        enc = tok([rows[i]["prompt"] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 temperature=None, top_p=None, top_k=None)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, text in zip(idx, texts):
            rows[i]["text"] = text
            rows[i]["letter"] = parse_letter(text)
        print(f"{start + len(idx)}/{len(rows)}", flush=True)

    df = pd.DataFrame(rows).drop(columns=["prompt"])
    df.to_parquet(out_path)
    print(json.dumps({"parse_rate": float(df["letter"].notna().mean()),
                      "mean_words": float(df["text"].str.split().str.len().mean())}))


if __name__ == "__main__":
    main()
