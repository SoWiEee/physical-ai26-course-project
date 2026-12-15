"""Average the weights of several checkpoints of one training run (SWA-style) into one LeRobot model.

usage: uv run python scripts/average_checkpoints.py <out_dir> <pretrained_model_dir>...
The first directory's config and processor files are copied unchanged; only model.safetensors is averaged.
"""

import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

out, srcs = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
assert len(srcs) >= 2, "need at least two checkpoints"
states = [load_file(src / "model.safetensors") for src in srcs]
assert all(s.keys() == states[0].keys() for s in states), "checkpoints have different parameters"

avg = {}
for key, first in states[0].items():
    if first.is_floating_point():
        avg[key] = torch.stack([s[key].float() for s in states]).mean(0).to(first.dtype)
    else:  # integer buffers (e.g. counters) are taken from the first checkpoint
        avg[key] = first

out.mkdir(parents=True, exist_ok=True)
for f in srcs[0].iterdir():
    if f.name != "model.safetensors":
        shutil.copy(f, out / f.name)
save_file(avg, out / "model.safetensors")
print(f"averaged {len(srcs)} checkpoints -> {out}")
