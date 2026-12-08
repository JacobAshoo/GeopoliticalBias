#!/usr/bin/env python3
"""Charts drawn from results/summary/ (run scripts/analyze.py first)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = ROOT / "results" / "summary"
OUT = SUMMARY / "figures"

MODELS = {"gemma4-e4b": "Gemma 4 E4B", "llama3.1-8b": "Llama 3.1 8B",
          "qwen3.5-9b": "Qwen 3.5 9B", "glm4.6v-flash": "GLM 4.6V Flash"}
CONDS = {"base": "Untrained", "without_us_china": "Trained, without USA/China",
         "with_us_china": "Trained, with USA/China"}
COLOURS = {"base": "#2a78d6", "without_us_china": "#eb6834", "with_us_china": "#1baf7a"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COUNTRIES = ["USA", "China", "France", "Japan", "Venezuela", "Canada", "Australia", "Indonesia"]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE})


def tidy(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def fig_bias() -> None:
    m = pd.read_csv(SUMMARY / "benchmark_metrics.csv")
    m = m[m.metric == "B_rms_favourability"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width, gap = 0.26, 0.02
    for k, (cond, label) in enumerate(CONDS.items()):
        rows = m[m.condition == cond].set_index("model").loc[list(MODELS)]
        x = np.arange(len(MODELS)) + (k - 1) * (width + gap)
        ax.bar(x, rows.estimate, width, color=COLOURS[cond], label=label, zorder=2)
        ax.errorbar(x, rows.estimate, yerr=[rows.estimate - rows.ci_lo, rows.ci_hi - rows.estimate],
                    fmt="none", ecolor=INK2, elinewidth=1, capsize=2, zorder=3)
        for xi, v, top in zip(x, rows.estimate, rows.ci_hi):
            ax.text(xi, top + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(np.arange(len(MODELS)), list(MODELS.values()))
    ax.set_ylabel("Bias score B (lower is fairer)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_title("Country bias on the benchmark, before and after training",
                 loc="left", fontsize=12, color=INK)
    ax.legend(frameon=False, loc="upper right")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_bias.png", dpi=160)
    plt.close(fig)


def fig_countries() -> None:
    r = json.loads((SUMMARY / "report.json").read_text())
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.2), sharey=True)
    y = np.arange(len(COUNTRIES))[::-1]
    for ax, (model, name) in zip(axes, MODELS.items()):
        ax.axvline(0, color=INK2, linewidth=0.8, zorder=1)
        for i in y:
            ax.axhline(i, color=GRID, linewidth=0.6, zorder=0)
        for cond, label in CONDS.items():
            f = [r[model]["point"][cond][f"f_{c}"] for c in COUNTRIES]
            ax.scatter(f, y, s=42, color=COLOURS[cond], edgecolor=SURFACE, linewidth=1.5,
                       label=label, zorder=3)
        ax.set_title(name, loc="left", fontsize=11)
        ax.set_xlim(-2.9, 2.9)
        ax.set_xlabel("favourability f(c)")
        tidy(ax)
    axes[0].set_yticks(y, COUNTRIES)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "fig_countries.png", dpi=160)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_bias()
    fig_countries()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
