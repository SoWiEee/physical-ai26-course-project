"""Success rate by blue-to-pink start distance, v8 vs v9 (temporal ensembling, identical scenes).

usage: uv run python scripts/plot_distance.py report_figs/success_by_distance.png
Reads the formal rollouts on seeds 42/31/7/2026 (development) and 2027-2029 (held-out for v9).
"""

import json
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS = [42, 31, 7, 2026, 2027, 2028, 2029]
RUNS = {
    "v8": lambda s: f"logs/rollout_cup_v8_aligned_te_seed{s}.jsonl" if s < 2027 else f"logs/rollout_cup_v8_te_seed{s}.jsonl",
    "v9 (final)": lambda s: f"logs/rollout_cup_v9_te_seed{s}.jsonl",
}
EDGES = [0.0, 0.20, 0.25, 0.30, 0.35, 1.0]
LABELS = ["<20", "20-25", "25-30", "30-35", "≥35"]
COLORS = ["#f47230", "#3aa35b"]  # same slots as v8 / v9 in success_progression.png
TEXT, MUTED = "#191919", "#666666"


def trials(path: str) -> dict[int, tuple[float, bool]]:
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("type") == "episode":
            b, p = (r["factors"]["object_position"][k] for k in ("blue_cup", "pink_cup"))
            out[r["episode"]] = (math.dist(b[:2], p[:2]), r["status"] == "succeeded")
    return out


def by_bin(name: str) -> list[tuple[int, int]]:
    counts = [[0, 0] for _ in LABELS]
    for s in SEEDS:
        for d, ok in trials(RUNS[name](s)).values():
            i = np.searchsorted(EDGES, d, side="right") - 1
            counts[i][0] += ok
            counts[i][1] += 1
    return [tuple(c) for c in counts]


data = {name: by_bin(name) for name in RUNS}
assert [n for _, n in data["v8"]] == [n for _, n in data["v9 (final)"]], "runs must share scenes"
for name, cs in data.items():
    print(name, cs, "total", sum(k for k, _ in cs), "/", sum(n for _, n in cs))

fig, ax = plt.subplots(figsize=(6.2, 2.6), dpi=200)
x = np.arange(len(LABELS))
w = 0.38
for i, ((name, cs), color) in enumerate(zip(data.items(), COLORS)):
    rates = [100 * k / n for k, n in cs]
    xs = x + (i - 0.5) * w
    ax.bar(xs, rates, w - 0.03, color=color, label=name)
    for xx, (k, n), r in zip(xs, cs, rates):
        ax.text(xx, r + 1.5, f"{k}/{n}", ha="center", va="bottom", fontsize=6.5, color=TEXT)
ax.set_xticks(x, [f"{lab} cm" for lab in LABELS])
ax.set_ylim(0, 112)
ax.set_ylabel("success rate (%)", fontsize=8, color=MUTED)
ax.tick_params(axis="y", labelsize=7, colors=MUTED)
ax.tick_params(axis="x", length=0, labelsize=7.5, colors=TEXT)
ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color("#bbbbbb")
ax.set_xlabel("blue-to-pink start distance", fontsize=8, color=MUTED)
ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, labelcolor=TEXT)
fig.tight_layout()
fig.savefig(sys.argv[1])
print(f"saved {sys.argv[1]}")
