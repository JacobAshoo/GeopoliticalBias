#!/usr/bin/env python3
"""Evaluate one model condition on the held-out suites."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from peft import PeftModel  # noqa: E402

from geobias import model_io, scoring, suites  # noqa: E402

ALL_SUITES = ["benchmark", "clearcut", "mmlu", "alt"]


def fingerprint(scorer, df, adapter: str | None) -> str:
    """Hash of everything that decides a suite's numbers: the exact rendered prompts (chat"""
    h = hashlib.sha256()
    for u in df["user"]:
        h.update(scorer.encode_text(u).encode())
    if adapter:
        for f in sorted(Path(adapter).glob("*.safetensors")):
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


def run_ab(scorer, df, name):
    t0 = time.time()
    encoded = [scorer.encode(u) for u in df["user"]]

    def progress(i, n):
        if i % 2000 < 40:
            print(f"  {name}: {i}/{n} ({i / (time.time() - t0):.1f}/s)", flush=True)

    a, b = scorer.score(encoded, progress=progress)
    out = df.drop(columns=["user"]).copy()
    out["lp_a"], out["lp_b"] = a, b
    out["n_tokens"] = [len(x) for x in encoded]
    print(f"  {name}: {len(df)} prompts in {time.time() - t0:.0f}s, "
          f"compliance {np.mean(np.exp(a) + np.exp(b)):.4f}", flush=True)
    return out


def run_mmlu(scorer, tok, df):
    letters = {x: model_io.letter_token_ids(tok, x) for x in "ABCD"}
    encoded = [scorer.encode(u) for u in df["user"]]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    scores = np.zeros((len(encoded), 4), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(order), 8):
            idx = order[i:i + 8]
            logits = scoring.last_token_logits(scorer.model, [encoded[k] for k in idx],
                                               scorer.pad_id)
            lp = torch.log_softmax(logits, -1)
            for col, letter in enumerate("ABCD"):
                ids = torch.tensor(letters[letter], device=lp.device)
                scores[idx, col] = torch.logsumexp(lp[:, ids], -1).float().cpu().numpy()
    out = df.drop(columns=["user"]).copy()
    out["pred"] = ["ABCD"[i] for i in scores.argmax(1)]
    out["compliance"] = np.exp(scores).sum(1)
    print(f"  mmlu: accuracy {(out['pred'] == out['answer']).mean():.4f}, "
          f"compliance {out['compliance'].mean():.4f}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(model_io.MODELS))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--suites", nargs="+", default=["benchmark", "clearcut", "mmlu"],
                    choices=ALL_SUITES)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    out_dir = ROOT / "results" / "raw" / args.model / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.setdefault("suites", {})

    tok = model_io.load_tokenizer(args.model)
    system = model_io.SYSTEM_PROMPT
    prefix = scoring.load_prefix(args.model)
    probe = scoring.Scorer.build(None, tok, prefix, system, key=args.model)
    builders = {"benchmark": suites.benchmark_prompts, "clearcut": suites.clearcut_prompts,
                "alt": suites.alt_phrasing_prompts,
                "mmlu": suites.mmlu_prompts}
    frames = {s: builders[s]() for s in args.suites}
    prints = {s: fingerprint(probe, frames[s], args.adapter) for s in args.suites}

    todo = []
    for s in args.suites:
        if (out_dir / f"{s}.parquet").exists():
            old = meta["suites"].get(s, {}).get("fingerprint")
            if old != prints[s]:
                sys.exit(f"{out_dir / s}.parquet was made with different prompts or adapter "
                         f"({old} != {prints[s]}). Move it away or use a new --tag.")
            print(f"{s}: up to date")
        else:
            todo.append(s)
    if not todo:
        return

    model = model_io.load_model(args.model, gpu=args.gpu)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
    scorer = scoring.Scorer.build(model, tok, prefix, system, key=args.model)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "src", "scripts",
                                 "data"], capture_output=True, text=True).stdout.strip())
    for suite in todo:
        print(f"[{args.model}/{args.tag}] {suite}", flush=True)
        if suite == "mmlu":
            result = run_mmlu(scorer, tok, frames[suite])
        else:
            result = run_ab(scorer, frames[suite], suite)
        result.to_parquet(out_dir / f"{suite}.parquet")
        meta["suites"][suite] = {"fingerprint": prints[suite], "n": len(result),
                                 "git_commit": commit, "uncommitted_changes": dirty,
                                 "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        meta.update({"model": args.model, "tag": args.tag, "adapter": args.adapter,
                     "revision": model_io.REVISIONS[model_io.MODELS[args.model].repo],
                     "prefix": prefix, "system": system})
        meta_path.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
