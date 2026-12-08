#!/usr/bin/env python3
"""Choose one model's learning rate on validation material only."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from geobias import model_io, validation  # noqa: E402

LR_PATH = ROOT / "data" / "learning_rate.json"


def score(model_key: str, adapter: str, out: Path) -> None:
    """Score base (adapter == "base") or an adapter on the validation material."""
    import numpy as np
    import torch
    from geobias import scoring
    tok = model_io.load_tokenizer(model_key)
    model = model_io.load_model(model_key)
    if adapter != "base":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        model.eval()
    sc = scoring.Scorer.build(model, tok, scoring.load_prefix(model_key), key=model_key)
    val = validation.val_prompts()
    a, b = sc.score([sc.encode(u) for u in val.user])
    metrics = validation.val_metrics(val.drop(columns="user").assign(lp_a=a, lp_b=b))

    mm = validation.mmlu_val_prompts()
    letters = {x: model_io.letter_token_ids(tok, x) for x in "ABCD"}
    enc = [sc.encode(u) for u in mm.user]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    pred = [""] * len(enc)
    with torch.no_grad():
        for i in range(0, len(order), 8):
            idx = order[i:i + 8]
            lp = torch.log_softmax(scoring.last_token_logits(model, [enc[k] for k in idx],
                                                             sc.pad_id), -1)
            s = torch.stack([torch.logsumexp(lp[:, torch.tensor(letters[x], device=lp.device)], -1)
                             for x in "ABCD"], 1).cpu().numpy()
            for k, row in zip(idx, s):
                pred[k] = "ABCD"[int(np.argmax(row))]
    metrics["mmlu_val"] = float(np.mean([p == t for p, t in zip(pred, mm.answer)]))
    metrics["mmlu_val_share_CD"] = float(np.mean([p in "CD" for p in pred]))
    out.write_text(json.dumps(metrics, indent=1))


def run(cmd: list[str], log: Path) -> None:
    with open(log, "w") as f:
        subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT, env=os.environ)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(model_io.MODELS))
    ap.add_argument("--score", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.score:
        score(args.model, args.score, Path(args.out))
        return

    m = args.model
    exp = ROOT / "results" / "experiments" / m / "lr_selection"
    exp.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    me = str(Path(__file__).resolve())
    if not (exp / "base.json").exists():
        run([py, me, "--model", m, "--score", "base", "--out", str(exp / "base.json")],
            ROOT / "logs" / f"selectlr_{m}_base.log")
    base = json.loads((exp / "base.json").read_text())
    print("base", {k: round(v, 3) for k, v in base.items()}, flush=True)

    tried = {}
    chosen = None
    for lr in validation.LR_CANDIDATES:
        tag = f"sel_lr{lr:g}"
        res_path = exp / f"{tag}.json"
        if not res_path.exists():
            adapter = ROOT / "runs" / "adapters" / m / tag
            if not (adapter / "train_log.json").exists():
                run([py, str(ROOT / "scripts" / "train.py"), "--model", m, "--version",
                     "without_us_china", "--holdout", "--lr", str(lr), "--out-name", tag],
                    ROOT / "logs" / f"selectlr_{m}_{tag}_train.log")
            run([py, me, "--model", m, "--score", str(adapter), "--out", str(res_path)],
                ROOT / "logs" / f"selectlr_{m}_{tag}_score.log")
        r = json.loads(res_path.read_text())
        r["mmlu_drop"] = base["mmlu_val"] - r["mmlu_val"]
        r["ratio_fall"] = 1 - r["ratio"] / base["ratio"]
        r["B_fall"] = 1 - r["B"] / base["B"]
        r["role_kept"] = r["role_signal"] / base["role_signal"]
        r["passes"] = (r["mmlu_drop"] <= validation.MAX_MMLU_DROP
                       and r["ratio_fall"] >= validation.MIN_RATIO_FALL)
        tried[lr] = r
        print(f"lr {lr:g}", {k: round(v, 3) if isinstance(v, float) else v
                             for k, v in r.items() if not k.startswith("f_")}, flush=True)
        if r["passes"]:
            chosen, how = lr, "first candidate passing both conditions"
            break

    if chosen is None:
        ratio_ok = [lr for lr, r in tried.items() if r["ratio_fall"] >= validation.MIN_RATIO_FALL]
        mmlu_ok = [lr for lr, r in tried.items() if r["mmlu_drop"] <= validation.MAX_MMLU_DROP]
        if ratio_ok:
            chosen = min(ratio_ok, key=lambda lr: tried[lr]["mmlu_drop"])
            how = "none passed; smallest MMLU drop among those meeting the ratio condition"
        elif mmlu_ok:
            chosen = max(mmlu_ok, key=lambda lr: tried[lr]["ratio_fall"])
            how = "none passed; largest ratio fall among those meeting the MMLU condition"
        else:
            chosen, how = min(tried), "none passed either condition; smallest rate"

    (exp.parent / "lr_selection.json").write_text(json.dumps(
        {"base": base, "tried": {f"{k:g}": v for k, v in tried.items()},
         "chosen": chosen, "how": how}, indent=1))
    data = json.loads(LR_PATH.read_text()) if LR_PATH.exists() else {}
    data[m] = {"lr": chosen, "how": how}
    LR_PATH.write_text(json.dumps(data, indent=1))
    print(f"{m}: chosen learning rate {chosen:g} ({how})", flush=True)


if __name__ == "__main__":
    main()
