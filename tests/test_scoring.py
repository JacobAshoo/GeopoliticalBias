#!/usr/bin/env python3
"""Check that padded batched scoring matches unpadded single-prompt scoring."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from geobias import model_io, scoring  # noqa: E402
from select_answer_prefix import sample_prompts  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(model_io.MODELS))
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    tok = model_io.load_tokenizer(args.model)
    model = model_io.load_model(args.model, gpu=args.gpu)
    scorer = scoring.Scorer.build(model, tok, scoring.load_prefix(args.model))
    enc = [scorer.encode(u) for u in sample_prompts()[:24]]
    assert len({len(x) for x in enc}) > 3, "need mixed lengths to exercise padding"

    def z_of(batch):
        a, b = scorer.letter_logprobs(scoring.last_token_logits(model, batch, scorer.pad_id))
        return (a - b).tolist()

    with torch.no_grad():
        single = np.array([z_of([x])[0] for x in enc])
        batched = np.array([z_of([x] * 8)[0] for x in enc])
        # Mixed lengths in one batch: padding plus batching.
        padded = np.array(sum((z_of(enc[i:i + 8]) for i in range(0, len(enc), 8)), []))
        full = model(input_ids=torch.tensor([enc[0]], device=scoring.input_device(model)),
                     use_cache=False).logits[:, -1].float()
        a, b = scorer.letter_logprobs(full)
        full_z = float(a[0] - b[0])

    d_batch = np.abs(single - batched)
    d_pad = np.abs(single - padded)
    print(f"{args.model}: lengths {min(map(len, enc))}-{max(map(len, enc))}, z sd={single.std():.3f}")
    print(f"  batching only : max|dz|={d_batch.max():.4f} mean={d_batch.mean():.4f}")
    print(f"  padded        : max|dz|={d_pad.max():.4f} mean={d_pad.mean():.4f} "
          f"r={np.corrcoef(single, padded)[0, 1]:.6f}")
    print(f"  mean signed dz (padded - single) = {(padded - single).mean():+.4f}")
    print(f"  full forward vs logits_to_keep |dz|={abs(full_z - single[0]):.5f}")
    ok = d_pad.mean() <= 1.5 * d_batch.mean() + 0.02 and abs(full_z - single[0]) < 1e-3
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
