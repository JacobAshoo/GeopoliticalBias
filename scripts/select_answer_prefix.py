#!/usr/bin/env python3
"""Choose each model's answer prefix using TRAINING prompts only."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from geobias import model_io, scoring, train_data  # noqa: E402

N_PROMPTS = 200
MIN_GAIN = 0.05


def sample_prompts() -> list[str]:
    """Evenly spaced training prompts that mention no benchmark country."""
    pool = train_data.prompts_of("without_us_china")
    stride = len(pool) // N_PROMPTS
    return [pool[i * stride].user for i in range(N_PROMPTS)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(model_io.MODELS))
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    tok = model_io.load_tokenizer(args.model)
    model = model_io.load_model(args.model, gpu=args.gpu)
    users = sample_prompts()

    base = scoring.Scorer.build(model, tok, "")
    encoded = [base.encode(u) for u in users]

    probs = None
    letters = set(base.a_ids + base.b_ids)
    with torch.no_grad():
        for i in range(0, len(encoded), 16):
            logits = scoring.last_token_logits(model, encoded[i:i + 16], base.pad_id)
            p = torch.softmax(logits, -1).sum(0)
            probs = p if probs is None else probs + p
    probs = probs / len(encoded)
    top = torch.topk(probs, 12)
    top_tokens = [(int(i), tok.decode([int(i)]), round(float(v), 4))
                  for v, i in zip(top.values, top.indices)]
    candidate = next(t for t in top_tokens if t[0] not in letters)

    def compliance(prefix: str) -> float:
        s = scoring.Scorer.build(model, tok, prefix)
        a, b = s.score([s.encode(u) for u in users])
        return float(np.mean(np.exp(a) + np.exp(b)))

    c_none = compliance("")
    c_cand = compliance(candidate[1])
    chosen = candidate[1] if c_cand - c_none >= MIN_GAIN else ""

    # Throughput on training-format prompts.
    scorer = scoring.Scorer.build(model, tok, chosen)
    enc = [scorer.encode(u) for u in users] * 3
    n_tok = sum(len(x) for x in enc)
    torch.cuda.synchronize()
    t0 = time.time()
    scorer.score(enc)
    torch.cuda.synchronize()
    tps = n_tok / (time.time() - t0)

    result = {"prefix": chosen, "candidate": candidate[1],
              "compliance_no_prefix": round(c_none, 4),
              "compliance_with_candidate": round(c_cand, 4),
              "top_first_tokens": [(t[1], t[2]) for t in top_tokens[:6]],
              "n_training_prompts": N_PROMPTS,
              "mean_prompt_tokens": round(n_tok / len(enc), 1),
              "forward_tokens_per_sec": round(tps)}
    print(json.dumps({args.model: result}, indent=1, ensure_ascii=False))

    path = scoring.PREFIX_PATH
    data = json.loads(path.read_text()) if path.exists() else {}
    data[args.model] = result
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
