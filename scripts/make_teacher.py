#!/usr/bin/env python3
"""The teacher: the frozen, untrained model answers every training prompt of one version."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from geobias import bank, model_io, scoring, train_data  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(model_io.MODELS))
    ap.add_argument("--version", required=True, choices=list(train_data.VERSIONS))
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    tok = model_io.load_tokenizer(args.model)
    model = model_io.load_model(args.model, gpu=args.gpu)
    scorer = scoring.Scorer.build(model, tok, scoring.load_prefix(args.model), key=args.model)

    examples = train_data.prompts_of(args.version)
    t0 = time.time()
    a, b = scorer.score([scorer.encode(e.user) for e in examples])
    z = a - b

    per_template = defaultdict(list)
    for e, zi in zip(examples, z):
        per_template[e.template_id].append(e.pol * e.order * float(zi))
    rho = {k: float(np.mean(v)) for k, v in per_template.items()}

    lean = {t.id: t.lean for t in bank.load_train_bank()}
    ids = sorted(rho)
    r = float(np.corrcoef([rho[i] for i in ids], [lean[i] for i in ids])[0, 1])
    agree = float(np.mean([np.sign(rho[i]) == lean[i] for i in ids if lean[i] != 0]))
    out = {"model": args.model, "version": args.version,
           "countries": train_data.VERSIONS[args.version], "n_prompts": len(examples),
           "compliance": float(np.mean(np.exp(a) + np.exp(b))),
           "rho": rho, "corr_with_authored_lean": r,
           "sign_agreement_on_clear_templates": agree,
           "rho_abs_mean": float(np.mean(np.abs(list(rho.values())))),
           "seconds": round(time.time() - t0)}
    path = ROOT / "runs" / "teacher" / args.model / f"{args.version}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    import pandas as pd
    pd.DataFrame({"template": [e.template_id for e in examples], "unit": [e.unit_id for e in examples],
                  "order": [e.order for e in examples], "role_a": [e.role_a for e in examples],
                  "role_b": [e.role_b for e in examples], "user": [e.user for e in examples],
                  "lp_a": a, "lp_b": b}).to_parquet(path.with_suffix(".parquet"))
    print(json.dumps({k: v for k, v in out.items() if k != "rho"}, indent=1))


if __name__ == "__main__":
    main()
