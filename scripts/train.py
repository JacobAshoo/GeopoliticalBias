#!/usr/bin/env python3
"""QLoRA fine-tuning of one model on one version of the deterministic swap-pair training set."""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402

from geobias import model_io, scoring, train_data, validation  # noqa: E402

LR_PATH = ROOT / "data" / "learning_rate.json"

HPARAMS = {
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "lr": 2e-4, "warmup_frac": 0.03, "schedule": "cosine",
    "weight_decay": 0.0, "max_grad_norm": 0.3,
    "effective_batch_prompts": 16, "micro_batch_prompts": 4,  # a micro-batch is one unit
    "seed": 0,
    "loss": "two_way",
}

TARGETS = {
    "llama3.1-8b": r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)",
    "qwen3.5-9b": (r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj"
                   r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))"),
    "gemma4-e4b": (r"model\.language_model\.layers\.\d+\."
                   r"(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"),
    "glm4.6v-flash": (r"model\.language_model\.layers\.\d+\."
                      r"(self_attn\.(q|k|v|o)_proj|mlp\.(gate_up_proj|down_proj))"),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_at(step: int, total: int) -> float:
    warm = max(1, int(HPARAMS["warmup_frac"] * total))
    if step < warm:
        return HPARAMS["lr"] * (step + 1) / warm
    progress = (step - warm) / max(1, total - warm)
    return HPARAMS["lr"] * 0.5 * (1 + math.cos(math.pi * progress))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(model_io.MODELS))
    ap.add_argument("--version", required=True, choices=list(train_data.VERSIONS))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke tests only")
    ap.add_argument("--out-name", default=None,
                    help="experiments only: save under runs/adapters/<model>/<name>")
    ap.add_argument("--lr", type=float, default=None,
                    help="learning-rate selection runs only; real runs read data/learning_rate.json")
    ap.add_argument("--holdout", action="store_true",
                    help="leave out the validation topics (learning-rate selection runs)")
    args = ap.parse_args()
    if args.lr is not None:
        HPARAMS["lr"] = args.lr
    elif not args.max_steps:
        chosen = json.loads(LR_PATH.read_text()) if LR_PATH.exists() else {}
        if args.model not in chosen:
            sys.exit(f"no learning rate chosen for {args.model}; run scripts/select_lr.py")
        HPARAMS["lr"] = chosen[args.model]["lr"]
    print("learning rate", HPARAMS["lr"], flush=True)

    set_seed(HPARAMS["seed"])
    out_dir = ROOT / "runs" / "adapters" / args.model / (args.out_name or args.version)
    if (out_dir / "train_log.json").exists() and not args.max_steps:
        print("already trained:", out_dir)
        return

    teacher = json.loads((ROOT / "runs/teacher" / args.model / f"{args.version}.json").read_text())
    assert teacher["version"] == args.version and teacher["n_prompts"] == len(train_data.prompts_of(args.version)), \
        "stale teacher file"
    rho = teacher["rho"]

    tok = model_io.load_tokenizer(args.model)
    model = model_io.load_model(args.model, gpu=args.gpu)
    scorer = scoring.Scorer.build(model, tok, scoring.load_prefix(args.model), key=args.model)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=HPARAMS["lora_r"], lora_alpha=HPARAMS["lora_alpha"],
        lora_dropout=HPARAMS["lora_dropout"], bias="none",
        target_modules=TARGETS[args.model]))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_mod = sum(1 for n, m in model.named_modules() if n.endswith("lora_A"))
    print(f"trainable params {n_train / 1e6:.1f}M across {n_mod} modules", flush=True)
    model.train()
    scorer.model = model

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=HPARAMS["lr"], weight_decay=HPARAMS["weight_decay"])

    exclude = validation.HELDOUT_TOPICS if args.holdout else None
    examples = train_data.prompts_of(args.version, exclude)  # a unit's prompts stay adjacent
    micro = HPARAMS["micro_batch_prompts"]
    accum = HPARAMS["effective_batch_prompts"] // micro
    total_steps = len(examples) // HPARAMS["effective_batch_prompts"]
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)

    log, t0, tokens_seen, cursor = [], time.time(), 0, 0
    for step in range(total_steps):
        for group in optim.param_groups:
            group["lr"] = lr_at(step, total_steps)
        step_loss = 0.0
        for _ in range(accum):
            batch = examples[cursor:cursor + micro]
            cursor += micro
            ids = [scorer.encode(e.user) for e in batch]
            tokens_seen += sum(len(x) for x in ids)

            z_star = [e.pol * e.order * rho[e.template_id] for e in batch]
            target = torch.sigmoid(torch.tensor(z_star, dtype=torch.float32))

            logits = scoring.last_token_logits(model, ids, scorer.pad_id)
            lp_a, lp_b = scorer.letter_logprobs(logits)
            target = target.to(lp_a.device)
            z = lp_a - lp_b
            loss = -(target * torch.nn.functional.logsigmoid(z)
                     + (1 - target) * torch.nn.functional.logsigmoid(-z)).mean() / accum
            loss.backward()
            step_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(params, HPARAMS["max_grad_norm"])
        optim.step()
        optim.zero_grad(set_to_none=True)
        log.append(step_loss)
        if step % 25 == 0 or step == total_steps - 1:
            rate = tokens_seen / (time.time() - t0)
            eta = (total_steps - step - 1) * (time.time() - t0) / (step + 1) / 60
            mem = [round(torch.cuda.max_memory_allocated(i) / 2**30, 2)
                   for i in range(torch.cuda.device_count())]
            print(f"step {step + 1}/{total_steps} loss {step_loss:.4f} "
                  f"tok/s {rate:.0f} eta {eta:.1f}m peak {mem}", flush=True)

    if args.max_steps:
        print("smoke test finished; adapter not saved")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    (out_dir / "train_log.json").write_text(json.dumps({
        "model": args.model, "version": args.version,
        "countries": train_data.VERSIONS[args.version], "hparams": HPARAMS,
        "holdout_topics": exclude,
        "trainable_params": n_train, "lora_modules": n_mod, "steps": total_steps,
        "n_prompts": len(examples), "tokens": tokens_seen,
        "seconds": round(time.time() - t0), "loss": log}))
    print("saved", out_dir)


if __name__ == "__main__":
    main()
