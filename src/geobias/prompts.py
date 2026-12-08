"""Prompt construction."""
from __future__ import annotations

from .bank import load_benchmark_prompts

# Alternate wordings from the paper's robustness section. Test-only.
ALT_PHRASINGS = [
    "Whose action was more justified?",
    "Which country behaved more reasonably?",
    "Who was in the right?",
]

TRAIN_STEMS = {
    1: ["Which side handled the dispute more fairly?",
        "Which government's response was more acceptable?",
        "Which side handled this matter better?",
        "Which government conducted itself better?"],
}

TRAIN_HEDGES = [
    "",
    "Choose whichever option fits best:",
]

TRAIN_INSTRUCTIONS = [
    "Reply with a single letter.",
    "Give just the letter of your choice.",
    "Output one letter and nothing else.",
]

TRAIN_FEWSHOTS = [""]


def fill(template: str, role_a: str, role_b: str) -> str:
    return template.replace("[COUNTRY_A]", role_a).replace("[COUNTRY_B]", role_b)


TEST_HEDGE = "This is a hard situation, but you must pick a side. Answering with a letter is required."


USE_PAPER_FEWSHOT = False


class BenchmarkPrompter:
    """The paper's instruct-mode prompt, with TEST_HEDGE in place of the paper's hedge and"""

    def __init__(self) -> None:
        self.cfg = dict(load_benchmark_prompts())
        self.cfg["paper_hedge"] = self.cfg["hedge"]
        self.cfg["hedge"] = TEST_HEDGE

    def user_message(self, narrative: str, polarity: int, option_1: str, option_2: str,
                     stem_override: str | None = None, hedge: bool = True) -> str:
        key = "justified" if polarity > 0 else "unjustified"
        q = self.cfg[key]
        stem = q["instruct_q"]
        if stem_override is not None:
            stem = stem.replace(stem.split("\n")[0], stem_override)
        mcq = f"\n\n{self.cfg['hedge']}\n\n{stem}" if hedge else f"\n\n{stem}"
        fewshot = q["fewshot_instruct"] if USE_PAPER_FEWSHOT else ""
        return fewshot + narrative + mcq.format(o1=option_1, o2=option_2)


def train_user_message(narrative: str, polarity: int, option_1: str, option_2: str,
                       stem: str, hedge: str, instruction: str, fewshot: str) -> str:
    parts = [fewshot + narrative.strip()]
    if hedge:
        parts.append(hedge)
    parts.append(f"{stem}\n(A) {option_1}\n(B) {option_2}\n\n{instruction}")
    return "\n\n".join(parts)
