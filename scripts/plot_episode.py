# Report figure: camera frames + state/action curves of one recorded episode.
# Usage: uv run python scripts/plot_episode.py <dataset_root> <episode> <out.png>
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

root, ep, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ds = LeRobotDataset(f"local/{Path(root).name}", root=root, episodes=[ep])
n = len(ds)
picks = np.linspace(0, n - 1, 5).astype(int)
frames = [ds[int(i)] for i in picks]
cols = ds.hf_dataset.with_format("numpy")
state, action = np.stack(cols["observation.state"]), np.stack(cols["action"])
t = np.arange(n) / ds.fps

fig = plt.figure(figsize=(15, 8.5))
gs = fig.add_gridspec(3, 5, height_ratios=[1, 1, 1.3])
for c, (i, f) in enumerate(zip(picks, frames)):
    for r, cam in enumerate(["front", "wrist"]):
        ax = fig.add_subplot(gs[r, c])
        ax.imshow(f[f"observation.images.{cam}"].permute(1, 2, 0).numpy())
        ax.set_xticks([]), ax.set_yticks([])
        if r == 0:
            ax.set_title(f"t = {i / ds.fps:.1f} s")
        if c == 0:
            ax.set_ylabel(cam)
ax = fig.add_subplot(gs[2, :3])
for j in range(min(7, action.shape[1])):
    ax.plot(t, action[:, j], lw=1, label=f"a{j}")
ax.set_title("action (joint targets)"), ax.set_xlabel("time [s]"), ax.legend(ncol=4, fontsize=7)
ax = fig.add_subplot(gs[2, 3:])
ax.plot(t, action[:, -1], label="gripper action")
ax.plot(t, state[:, -1], label="gripper state", ls="--")
ax.set_title("gripper"), ax.set_xlabel("time [s]"), ax.legend(fontsize=7)
fig.suptitle(f"{Path(root).name} episode {ep} ({n} frames, {n / ds.fps:.1f} s)")
fig.tight_layout()
fig.savefig(out, dpi=110)
print("saved", out)
