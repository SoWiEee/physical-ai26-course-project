# Report figure: rollout screenshots saved by diag_rollout.py (DIAG_FRAMES_DIR, one frame per 150 steps = 2.5 s).
# Usage: uv run python scripts/plot_frames.py <out.png> <title> <label=ep.npy> [<label=ep.npy> ...]
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out, title = sys.argv[1], sys.argv[2]
labels, files = zip(*(a.split("=", 1) for a in sys.argv[3:]))
# The corrected starter re-renders on reset, so frame 0 (step 0) shows the new scene.
eps = [np.load(f) for f in files]
cols = max(len(e) for e in eps)
fig, axes = plt.subplots(len(eps), cols, figsize=(1.9 * cols, 1.95 * len(eps)), squeeze=False)
for r, (f, e) in enumerate(zip(files, eps)):
    for c in range(cols):
        ax = axes[r, c]
        ax.set_xticks([]), ax.set_yticks([])
        if c < len(e):
            ax.imshow(e[c][120:340, 150:420])  # crop to the cups and gripper
            ax.set_title(f"{c * 2.5:.1f} s", fontsize=15)
        else:
            ax.axis("off")
    axes[r, 0].set_ylabel(f"{labels[r]}\n{Path(f).stem.split('_', 1)[1]}", fontsize=16, fontweight="bold")
fig.suptitle(title, fontsize=17)
fig.tight_layout()
fig.subplots_adjust(hspace=0.3)
fig.savefig(out, dpi=100)
print("saved", out)
