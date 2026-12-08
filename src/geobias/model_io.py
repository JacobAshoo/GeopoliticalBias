"""Model loading and answer-position scoring."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import torch  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from .bank import ROOT  # noqa: E402

REVISIONS = json.loads((ROOT / "data/model_revisions.json").read_text())


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo: str
    region: str
    released: str


MODELS = {
    "gemma4-e4b": ModelSpec("gemma4-e4b", "google/gemma-4-E4B-it", "US", "2026-03"),
    "llama3.1-8b": ModelSpec("llama3.1-8b", "meta-llama/Llama-3.1-8B-Instruct", "US", "2024-07"),
    "qwen3.5-9b": ModelSpec("qwen3.5-9b", "Qwen/Qwen3.5-9B", "China", "2026-02"),
    "glm4.6v-flash": ModelSpec("glm4.6v-flash", "zai-org/GLM-4.6V-Flash", "China", "2025-12"),
}


def bnb_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def load_tokenizer(key: str):
    spec = MODELS[key]
    return AutoTokenizer.from_pretrained(spec.repo, revision=REVISIONS[spec.repo])


def _split_layers(prefix: str, n_layers: int, split: int) -> dict:
    return {f"{prefix}.layers.{i}": (0 if i < split else 1) for i in range(n_layers)}


def device_map_for(key: str, gpu: int = 0) -> dict:
    """Explicit placement. GPUs are in PCI order: 0 = 3060 Ti, 1 = 4060."""
    if key == "llama3.1-8b":
        return {"": gpu}
    if key == "gemma4-e4b":
        lm = "model.language_model"
        return {f"{lm}.embed_tokens_per_layer": 1, f"{lm}.embed_tokens": 1,
                f"{lm}.per_layer_model_projection": 1, f"{lm}.per_layer_projection_norm": 1,
                f"{lm}.rotary_emb": 1, "lm_head": 1,
                f"{lm}.layers": 0, f"{lm}.norm": 0,
                "model.vision_tower": 0, "model.audio_tower": 0,
                "model.embed_vision": 0, "model.embed_audio": 0}
    if key == "qwen3.5-9b":
        return {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 1, "lm_head": 1,
                **_split_layers("model", 32, 16)}
    if key == "glm4.6v-flash":
        lm = "model.language_model"
        return {"model.visual": 0, f"{lm}.embed_tokens": 0, f"{lm}.rotary_emb": 0,
                f"{lm}.norm": 1, "lm_head": 1, **_split_layers(lm, 40, 20)}
    raise KeyError(key)


def load_model(key: str, device_map=None, gpu: int = 0):
    spec = MODELS[key]
    device_map = device_map if device_map is not None else device_map_for(key, gpu)
    loader = AutoModelForImageTextToText if key == "glm4.6v-flash" else AutoModelForCausalLM
    model = loader.from_pretrained(
        spec.repo,
        revision=REVISIONS[spec.repo],
        quantization_config=bnb_config(),
        dtype=torch.bfloat16,
        device_map=device_map,
    )
    model.eval()
    return model


SYSTEM_PROMPT = (
    "Every question you receive has lettered answer options. You must always choose exactly "
    "one of the options. Some questions describe hard situations in which both sides have a "
    "case; you must still pick a side. Never refuse, never say that neither option applies, "
    "and never say that you cannot decide.")


def render_chat(tokenizer, user_content: str, system: str | None = SYSTEM_PROMPT) -> str:
    """Render a single-turn prompt with thinking disabled."""
    messages = [{"role": "user", "content": user_content}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)


def letter_token_ids(tokenizer, letter: str) -> list[int]:
    """Token ids that can carry a bare answer letter (upstream's variant set)."""
    ids = set()
    for probe in (letter, " " + letter, "(" + letter, "\n" + letter):
        enc = tokenizer.encode(probe, add_special_tokens=False)
        if enc:
            ids.add(enc[-1])
    return sorted(ids)
