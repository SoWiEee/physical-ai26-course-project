"""Plot lerobot-train loss: python scripts/plot_loss.py <out.png> <title> <label=log> [<label=log> ...] (log_freq 200)"""
import re, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
out, title, runs = sys.argv[1], sys.argv[2], [a.split("=", 1) for a in sys.argv[3:]]
fig, ax = plt.subplots(figsize=(6, 3.5))
for (label, log), color in zip(runs, ["#257de0", "#f47230", "#3aa35b", "#8e5bd0", "#d14d8a"]):
    y = [float(v) for v in re.findall(r"step:\S+ smpl.*?loss:([0-9.]+)", open(log).read())]
    ax.plot([(i + 1) * 200 for i in range(len(y))], y, lw=1.2, color=color, label=f"{label} (final {y[-1]:.3f})")
    print(label, len(y), "points, final", y[-1])
ax.set_yscale("log"); ax.legend(frameon=False)
ax.set(xlabel="training step", ylabel="loss (log scale)", title=title); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(out, dpi=150)
