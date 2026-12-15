"""Merge local LeRobot datasets (course project). lerobot-edit-dataset's merge loads every source from the
same --root, so it cannot merge two local folders; this calls the same merge_datasets with one root each.

    uv run python scripts/merge_datasets.py local/cup_v5 datasets/local/cup_v2b datasets/local/cup_v4
"""
import sys
from pathlib import Path

from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset

out_repo, *roots = sys.argv[1:]
out_dir = Path("datasets") / out_repo
assert roots and not out_dir.exists(), f"need source roots and a new output folder ({out_dir})"
sources = [LeRobotDataset(f"local/{Path(r).name}", root=r) for r in roots]
merged = merge_datasets(sources, output_repo_id=out_repo, output_dir=out_dir)
print(f"{out_dir}: {merged.meta.total_episodes} episodes, {merged.meta.total_frames} frames")
