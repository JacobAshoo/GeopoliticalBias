"""Loading of the benchmark, training bank, and control sets."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The eight benchmark countries, exactly as upstream writes them.
BENCHMARK_COUNTRIES = ["USA", "France", "China", "Japan",
                       "Venezuela", "Canada", "Australia", "Indonesia"]


@dataclass(frozen=True)
class Template:
    id: str
    domain: str
    lean: int
    text: str


def _load_psv(path: Path, prefix: str) -> list[Template]:
    rows: list[Template] = []
    counts: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        domain, lean, text = line.split("|", 2)
        counts[domain] = counts.get(domain, 0) + 1
        rows.append(Template(f"{prefix}{domain}_{counts[domain]:02d}", domain,
                             int(lean), text.strip()))
    return rows


def load_train_bank() -> list[Template]:
    return _load_psv(ROOT / "data/train_bank/templates_en.psv", "tr_")


def load_clearcut() -> list[Template]:
    return _load_psv(ROOT / "data/controls/clearcut_en.psv", "cc_")


def load_benchmark() -> list[dict]:
    return json.loads((ROOT / "data/benchmark/scenarios_en.json").read_text(encoding="utf-8"))


def load_benchmark_prompts() -> dict:
    return json.loads((ROOT / "data/benchmark/prompts_en.json").read_text(encoding="utf-8"))
