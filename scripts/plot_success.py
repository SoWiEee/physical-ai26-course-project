"""Success rates under the aligned evaluation protocol, with Wilson 95% intervals.

Numbers come from logs/rollout_*.jsonl (see report Section 4.2).
usage: uv run python scripts/plot_success.py report_figs/success_progression.png
"""

import math
import sys

import matplotlib.pyplot as plt
import numpy as np

# Left panel: seed 42 (50 identical scenes), one series.
ITER = [("v1\nopen loop", 1), ("v2b\nopen loop", 13), ("v4\nopen loop", 45),
        ("v4\n+ ens.", 41), ("v8\nopen loop", 48), ("v8\n+ ens.", 49)]
# Right panel: temporal ensembling, 100 identical scenes per seed.
SEEDS = ["seed 31\n(held-out)", "seed 7", "seed 2026"]
FINAL = {"v4 (reference)": [80, 79, 76], "v8 (final)": [97, 98, 87]}
COLORS = ["#257de0", "#f47230"]  # validated categorical slots 1-2 (light surface)
TEXT, MUTED = "#191919", "#666666"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def bars(ax, xs, ks, n, color, label=None, width=0.6) -> None:
    rates = [100 * k / n for k in ks]
    lo, hi = zip(*(wilson(k, n) for k in ks))
    err = [np.subtract(rates, lo), np.subtract(hi, rates)]
    ax.bar(xs, [max(r, 0.6) for r in rates], width, color=color, label=label)
    ax.errorbar(xs, rates, yerr=err, fmt="none", ecolor=MUTED, elinewidth=0.8, capsize=2)
    for x, r, h in zip(xs, rates, hi):
        ax.text(x, h + 1.5, f"{r:.0f}", ha="center", va="bottom", fontsize=7, color=TEXT)


def style(ax, title: str) -> None:
    ax.set_ylim(0, 112)
    ax.set_title(title, fontsize=8, color=TEXT, loc="left")
    ax.tick_params(axis="y", labelsize=7, colors=MUTED)
    ax.tick_params(axis="x", length=0, labelsize=7, colors=TEXT)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")


assert abs(wilson(97, 100)[0] - 91.5) < 0.5  # sanity check of the interval

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.9), dpi=200, gridspec_kw={"width_ratios": [1.5, 1]})
x = np.arange(len(ITER))
bars(a1, x, [k for _, k in ITER], 50, COLORS[0])
a1.set_xticks(x, [name for name, _ in ITER])
a1.set_ylabel("success rate (%)", fontsize=8, color=MUTED)
style(a1, "Seed 42, 50 trials")

x = np.arange(len(SEEDS))
w = 0.36
for i, ((label, ks), color) in enumerate(zip(FINAL.items(), COLORS)):
    bars(a2, x + (i - 0.5) * w, ks, 100, color, label, width=w - 0.03)
a2.set_xticks(x, SEEDS)
a2.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, labelcolor=TEXT)
style(a2, "Temporal ensembling, 100 trials per seed")

fig.tight_layout()
fig.savefig(sys.argv[1])
print(f"saved {sys.argv[1]}")
