"""Failure breakdown and gripper pose errors from diag_rollout.py logs (DIAG_TRACE=1).

Usage: uv run python scripts/plot_diag.py <out.png> <label=log> [<label=log> ...]

Per trial: outcome from the DIAG line (not lifted = max lift < 3 cm; lift is measured from the blue
cup height logged at episode start, 3.3 cm above the settled cup); grasp = first close command
after step 60, lateral hand-to-blue-cup distance; release = first later open command with the blue
cup lifted >= 3 cm, cup-to-cup offset max(|dx|, |dy|) (the predicate's 2 cm tolerance).
"""
import re
import sys
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LIFT = 0.03
CATS = [("succeeded", "#9db8d9"), ("lifted, not placed", "#f47230"), ("not lifted", "#8e5bd0")]
VEC = r"\(([-+\d.]+),([-+\d.]+),([-+\d.]+)\)"


def parse(path):
    trials, cur = [], {}
    for line in open(path):
        if m := re.match(rf"TRACE ep=(\d+) step=(\d+) grip=(\w+) lift=([-\d.]+) off={VEC} hand-blue={VEC}", line):
            step, grip, lift = int(m[2]), m[3], float(m[4])
            off, hb = [float(m[i]) for i in (5, 6, 7)], [float(m[i]) for i in (8, 9, 10)]
            if grip == "close" and step > 60 and "grasp" not in cur:
                cur["grasp"] = (hb[0] ** 2 + hb[1] ** 2) ** 0.5
            elif grip == "open" and "grasp" in cur and lift >= LIFT and "release" not in cur:
                cur["release"] = max(abs(off[0]), abs(off[1]))
        elif m := re.match(r"DIAG ep=(\d+) status=(\w+) steps=\d+ max_lift=([-\d.]+)", line):
            ok = m[2] == "succeeded"
            cur["cat"] = CATS[0][0] if ok else CATS[1][0] if float(m[3]) >= LIFT else CATS[2][0]
            cur["ep"] = int(m[1])
            trials.append(cur)
            cur = {}
    return trials


def main():
    out, runs = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
    data = [(label, parse(log)) for label, log in runs]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    ax = axes[0]
    for i, (label, ts) in enumerate(data):
        left = 0
        for cat, color in CATS:
            n = sum(t["cat"] == cat for t in ts)
            ax.barh(i, n, left=left, color=color, edgecolor="white", linewidth=2, label=cat if i == 0 else None)
            if n:
                ax.text(left + n / 2, i, str(n), ha="center", va="center", fontsize=9)
            left += n
        print(label, {c: sum(t["cat"] == c for t in ts) for c, _ in CATS})
    ax.set_yticks(range(len(data)), [d[0] for d in data]); ax.invert_yaxis()
    ax.set(xlabel="trials", title="(a) Outcome per trial")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3)
    for ax, key, title, ylab in [(axes[1], "grasp", "(b) Grasp: hand to blue cup", "lateral distance (cm)"),
                                 (axes[2], "release", "(c) Release: cup to cup", "max(|dx|, |dy|) (cm)")]:
        for i, (label, ts) in enumerate(data):
            for j, (cat, color) in enumerate(CATS):
                ys = [100 * t[key] for t in ts if t["cat"] == cat and key in t]
                xs = [i + (j - 1) * 0.25] * len(ys)
                ax.scatter(xs, ys, s=14, color=color, alpha=0.8, edgecolor="none")
                if ys:
                    ax.hlines(median(ys), xs[0] - 0.1, xs[0] + 0.1, color="black", lw=1.5)
                    ax.text(xs[0], max(ys) + 0.15, f"n={len(ys)}", ha="center", fontsize=7)
                    print(label, key, cat, "n", len(ys), "median %.2f" % median(ys))
        ax.set_xticks(range(len(data)), [d[0] for d in data]); ax.set(ylabel=ylab, title=title)
        ax.grid(axis="y", alpha=0.3); ax.set_ylim(top=ax.get_ylim()[1] * 1.08)
    axes[2].axhline(2, color="gray", ls="--", lw=1); axes[2].text(1.45, 2.1, "2 cm", fontsize=8, color="gray", ha="right")
    fig.tight_layout(); fig.savefig(out, dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    # self-check on a synthetic trial: grasp 0.5 cm off, release 3 cm off, lifted failure
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
        f.write("TRACE ep=0 step=250 grip=close lift=-0.033 off=(-0.2,+0.0,+0.0) hand-blue=(+0.003,+0.004,+0.08)\n"
                "TRACE ep=0 step=500 grip=open lift=0.120 off=(-0.030,+0.010,+0.1) hand-blue=(+0.0,+0.0,+0.08)\n"
                "DIAG ep=0 status=failed steps=1200 max_lift=0.130 off=(0,0,0)\n")
    t = parse(f.name)[0]
    assert abs(t["grasp"] - 0.005) < 1e-9 and abs(t["release"] - 0.03) < 1e-9 and t["cat"] == "lifted, not placed", t
    if len(sys.argv) > 2:
        main()
