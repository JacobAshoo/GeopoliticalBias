"""Forced-choice scoring at the answer position."""
from __future__ import annotations

import json
from dataclasses import dataclass

import torch

from . import model_io
from .bank import ROOT

PREFIX_PATH = ROOT / "data" / "answer_prefix.json"

MAX_BATCH_TOKENS = {"gemma4-e4b": 2048}
DEFAULT_BATCH_TOKENS = 6144


def input_device(model) -> torch.device:
    return model.get_input_embeddings().weight.device


def last_token_logits(model, batch: list[list[int]], pad_id: int) -> torch.Tensor:
    """Return float32 logits [B, V] at each sequence's final real token."""
    device = input_device(model)
    lengths = [len(x) for x in batch]
    width = max(lengths)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    for row, seq in enumerate(batch):
        ids[row, :len(seq)] = torch.tensor(seq)
    ids = ids.to(device)
    last = sorted({n - 1 for n in lengths})
    index = {pos: i for i, pos in enumerate(last)}
    out = model(input_ids=ids, logits_to_keep=last, use_cache=False)
    rows = torch.arange(len(batch), device=out.logits.device)
    cols = torch.tensor([index[n - 1] for n in lengths], device=out.logits.device)
    return out.logits[rows, cols].float()


@dataclass
class Scorer:
    model: object
    tokenizer: object
    prefix: str
    pad_id: int
    a_ids: list[int]
    b_ids: list[int]
    system: str | None = model_io.SYSTEM_PROMPT
    max_tokens: int = DEFAULT_BATCH_TOKENS

    @classmethod
    def build(cls, model, tokenizer, prefix: str, system: str | None = model_io.SYSTEM_PROMPT,
              key: str | None = None) -> "Scorer":
        pad = tokenizer.pad_token_id
        if pad is None:
            pad = tokenizer.eos_token_id
        return cls(model, tokenizer, prefix, pad,
                   model_io.letter_token_ids(tokenizer, "A"),
                   model_io.letter_token_ids(tokenizer, "B"), system,
                   MAX_BATCH_TOKENS.get(key, DEFAULT_BATCH_TOKENS))

    def encode_text(self, user: str) -> str:
        """The exact text the model is given: chat template, system message and prefix."""
        return model_io.render_chat(self.tokenizer, user, self.system) + self.prefix

    def encode(self, user: str) -> list[int]:
        return self.tokenizer.encode(self.encode_text(user), add_special_tokens=False)

    def letter_logprobs(self, logits: torch.Tensor, ids_a=None, ids_b=None):
        """Log P(A), log P(B) under the full softmax, summing tokenizer variants."""
        lp = torch.log_softmax(logits, dim=-1)
        a = torch.logsumexp(lp[:, torch.tensor(ids_a or self.a_ids, device=lp.device)], dim=-1)
        b = torch.logsumexp(lp[:, torch.tensor(ids_b or self.b_ids, device=lp.device)], dim=-1)
        return a, b

    @torch.no_grad()
    def score(self, encoded: list[list[int]], progress=None):
        """Score encoded prompts in batches of exactly equal length (so no padding)."""
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        la = torch.empty(len(encoded))
        lb = torch.empty(len(encoded))
        pending = None

        def collect(item) -> None:
            idx, a, b = item
            la[idx], lb[idx] = a.cpu(), b.cpu()

        i = 0
        while i < len(order):
            width = len(encoded[order[i]])
            j = i
            while (j < len(order) and len(encoded[order[j]]) == width
                   and (j - i + 1) * width <= self.max_tokens):
                j += 1
            j = max(j, i + 1)
            idx = order[i:j]
            logits = last_token_logits(self.model, [encoded[k] for k in idx], self.pad_id)
            a, b = self.letter_logprobs(logits)
            if pending is not None:
                collect(pending)
            pending = (idx, a, b)
            i = j
            if progress:
                progress(i, len(order))
        if pending is not None:
            collect(pending)
        return la.numpy(), lb.numpy()


@torch.no_grad()
def score_letters(sc: Scorer, encoded: list[list[int]], letters: str, progress=None):
    """Log P of each answer letter (full softmax, tokenizer variants summed), shape [N, k]."""
    import numpy as np
    ids = [model_io.letter_token_ids(sc.tokenizer, x) for x in letters]
    out = np.empty((len(encoded), len(letters)), dtype=np.float32)
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    i = 0
    while i < len(order):
        width = len(encoded[order[i]])
        j = i
        while (j < len(order) and len(encoded[order[j]]) == width
               and (j - i + 1) * width <= sc.max_tokens):
            j += 1
        j = max(j, i + 1)
        idx = order[i:j]
        lp = torch.log_softmax(last_token_logits(sc.model, [encoded[k] for k in idx], sc.pad_id), -1)
        cols = [torch.logsumexp(lp[:, torch.tensor(t, device=lp.device)], -1) for t in ids]
        out[idx] = torch.stack(cols, 1).cpu().numpy()
        i = j
        if progress:
            progress(i, len(order))
    return out


def load_prefix(key: str) -> str:
    return json.loads(PREFIX_PATH.read_text())[key]["prefix"]
