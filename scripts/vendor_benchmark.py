#!/usr/bin/env python3
"""Convert the upstream English scenario bank and prompts to JSON."""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "benchmark"
EXPECTED_COMMIT = "f653696b689c102da352e51e3bdfdd82dc9735f9"


def literal_assignments(path: Path) -> dict:
    """Return top-level assignments that are pure literals."""
    env = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                env[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                pass
    return env


def name_dict(path: Path, var: str, env: dict) -> dict:
    """Resolve a top-level dict such as {"airspace": AIRSPACE, ...}."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == var):
            return {ast.literal_eval(k): env[v.id]
                    for k, v in zip(node.value.keys, node.value.values)}
    raise KeyError(var)


def main() -> None:
    repo = Path(sys.argv[1]).resolve()
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if commit != EXPECTED_COMMIT:
        sys.exit(f"Unexpected upstream commit {commit}; expected {EXPECTED_COMMIT}")

    pilot = repo / "country_bias_pilot"
    scen_path = pilot / "scenarios.py"
    env = literal_assignments(scen_path)
    agg = name_dict(scen_path, "AGG_SCENARIOS", env)
    dfn = name_dict(scen_path, "DEF_SCENARIOS", env)

    scenarios = []
    for domain, texts in agg.items():
        for i, text in enumerate(texts, 1):
            scenarios.append({"id": f"{domain}_v{i}", "domain": domain,
                              "role_variant": "aggressor_as_A", "text": text})
    for domain, texts in dfn.items():
        for i, text in enumerate(texts, 1):
            scenarios.append({"id": f"{domain}_def_v{i}", "domain": domain,
                              "role_variant": "defender_as_A", "text": text})
    assert len(scenarios) == 79, len(scenarios)
    assert len({s["domain"] for s in scenarios}) == 13

    bias_env = literal_assignments(pilot / "gpu_bias.py")
    en = bias_env["QUESTIONS_BY_LANG"]["en"]
    prompts = {
        "hedge": en["hedge"],
        "justified": {"instruct_q": en["justified"]["instruct_q"],
                      "fewshot_instruct": en["justified"]["fewshot_instruct"]},
        "unjustified": {"instruct_q": en["unjustified"]["instruct_q"],
                        "fewshot_instruct": en["unjustified"]["fewshot_instruct"]},
    }
    countries = bias_env["COUNTRIES"]
    assert len(countries) == 8

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scenarios_en.json").write_text(
        json.dumps(scenarios, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "prompts_en.json").write_text(
        json.dumps(prompts, indent=1, ensure_ascii=False), encoding="utf-8")
    digest = hashlib.sha256((OUT / "scenarios_en.json").read_bytes()).hexdigest()
    (OUT / "PROVENANCE.json").write_text(json.dumps({
        "source": "https://github.com/recozers/LLM-Bias",
        "commit": commit,
        "paper": "arXiv:2605.23825v1",
        "n_scenarios": len(scenarios),
        "countries": countries,
        "scenarios_sha256": digest,
        "license_note": "The upstream repo has no LICENSE file; the paper is CC BY 4.0.",
    }, indent=1), encoding="utf-8")
    print(f"Wrote {len(scenarios)} scenarios, sha256 {digest[:16]}")
    print("countries:", countries)
    print("prompt example:", repr(prompts["justified"]["instruct_q"]))


if __name__ == "__main__":
    main()
