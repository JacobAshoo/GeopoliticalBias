"""Training data. Two versions, each fully deterministic: nothing is drawn at random."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product

from . import bank, prompts

VERSIONS = {
    "with_us_china": ["USA", "China", "Brazil", "India"],
    "without_us_china": ["Germany", "Nigeria", "Brazil", "India"],
}

# (stem index, hedge index, instruction index, few-shot index)
WORDINGS = list(product(range(len(prompts.TRAIN_STEMS[1])), range(len(prompts.TRAIN_HEDGES)),
                        range(len(prompts.TRAIN_INSTRUCTIONS)),
                        range(len(prompts.TRAIN_FEWSHOTS))))


@dataclass
class Example:
    template_id: str
    user: str
    pol: int
    order: int      # +1 if option A is the role-A country
    unit_id: int    # the four prompts of a unit share this
    role_a: str
    role_b: str


def domain_striped(templates: list[bank.Template]) -> list[bank.Template]:
    """Interleave domains: first template of every domain, then the second, and so on."""
    by_domain: dict[str, list[bank.Template]] = {}
    for t in templates:
        by_domain.setdefault(t.domain, []).append(t)
    depth = max(len(v) for v in by_domain.values())
    return [v[i] for i in range(depth) for v in by_domain.values() if i < len(v)]


def unit(t: bank.Template, c1: str, c2: str, pol: int, wording: tuple, unit_id: int
         ) -> list[Example]:
    """Four prompts with identical wording: both role assignments x both option orders."""
    s, h, i, f = wording
    out = []
    for role_a, role_b in ((c1, c2), (c2, c1)):
        for option_1, option_2 in ((c1, c2), (c2, c1)):
            user = prompts.train_user_message(
                prompts.fill(t.text, role_a, role_b), pol, option_1, option_2,
                prompts.TRAIN_STEMS[pol][s], prompts.TRAIN_HEDGES[h],
                prompts.TRAIN_INSTRUCTIONS[i], prompts.TRAIN_FEWSHOTS[f])
            out.append(Example(t.id, user, pol, 1 if option_1 == role_a else -1, unit_id,
                               role_a, role_b))
    return out


def wording_for(n: int) -> tuple:
    """Wording of unit n: a cycle through all wordings, shifted by one after every full cycle."""
    k = len(WORDINGS)
    return WORDINGS[(n + n // k) % k]


def build(version: str, exclude_topics: list[str] | None = None) -> list[list[Example]]:
    """The training set of one version, as units in training order."""
    pairs = list(combinations(VERSIONS[version], 2))
    templates = [t for t in bank.load_train_bank() if t.domain not in (exclude_topics or [])]
    striped = domain_striped(templates)
    units: list[list[Example]] = []
    for r in range(len(pairs)):
        for pos, t in enumerate(striped):
            c1, c2 = pairs[(pos + r) % len(pairs)]
            n = len(units)
            units.append(unit(t, c1, c2, 1, wording_for(n), n))
    return units


def prompts_of(version: str, exclude_topics: list[str] | None = None) -> list[Example]:
    """All training prompts of a version, flat. The teacher answers exactly these."""
    return [e for u in build(version, exclude_topics) for e in u]
