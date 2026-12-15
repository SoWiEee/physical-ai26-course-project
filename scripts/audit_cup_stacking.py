"""Audit recorded trajectories and terminal states and the paired cup-stacking evaluations."""

import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd


def audit_terminal(dataset: Path, split_at: int | None) -> None:
    position_columns = ["object_position.blue_cup", "object_position.pink_cup"]
    columns = ["episode_index", "frame_index", *position_columns]
    frames = pd.read_parquet(dataset / "data", columns=columns)
    if frames[columns[:2]].isna().any().any() or frames.duplicated(columns[:2]).any():
        raise ValueError("Expected one unique episode and frame index per row")
    terminal_rows = frames.groupby("episode_index")["frame_index"].idxmax()
    terminal = frames.loc[terminal_rows].sort_values("episode_index")
    episode_ids = terminal["episode_index"].to_numpy()
    metadata = json.loads((dataset / "meta/info.json").read_text())
    if len(frames) != metadata["total_frames"] or not np.array_equal(
        episode_ids, np.arange(metadata["total_episodes"])
    ):
        raise ValueError("Stored episode or frame counts do not match dataset metadata")

    blue, pink = (
        np.stack(frames[column]).astype(np.float32) for column in position_columns
    )
    if blue.shape != (len(frames), 3) or pink.shape != blue.shape:
        raise ValueError("Expected one XYZ cup position per saved frame")
    offsets = blue - pink
    if not np.isfinite(offsets).all():
        raise ValueError("Found a non-finite recorded position")

    # Same inclusive bounds as eval/cup_stacking_eval.py.
    abs_xy = np.abs(offsets[:, :2])
    height = offsets[:, 2]
    xy_ok = (abs_xy <= 0.02).all(axis=1)
    z_ok = (0.08 <= height) & (height <= 0.10)
    frame_passed = xy_ok & z_ok
    ever_passed = (
        pd.Series(frame_passed, index=frames.index)
        .groupby(frames["episode_index"])
        .any()
        .reindex(episode_ids)
        .to_numpy()
    )
    final_indices = frames.index.get_indexer(terminal.index)
    passed = frame_passed[final_indices]
    abs_xy, height = abs_xy[final_indices], height[final_indices]
    xy_ok, z_ok = xy_ok[final_indices], z_ok[final_indices]
    print(f"Any saved frame: {ever_passed.sum()}/{len(ever_passed)} pass")
    print(f"Passed earlier but missed at end: {(ever_passed & ~passed).sum()}")
    print(f"Never passed episode indices: {episode_ids[~ever_passed].tolist()}")

    max_x, max_y = 100 * abs_xy.max(axis=0)
    max_radial = 100 * np.linalg.norm(abs_xy, axis=1).max()
    print(f"{dataset.name}: {passed.sum()}/{len(passed)} pass at the final saved frame ({len(frames)} total frames)")
    print(f"Maximum offsets: |x| {max_x:.4f} cm, |y| {max_y:.4f} cm, radial XY {max_radial:.4f} cm")
    print(f"Height range: {100 * height.min():.4f}–{100 * height.max():.4f} cm")
    print(f"Lateral violations: {(~xy_ok).sum()}, height violations: {(~z_ok).sum()}")
    print(f"Failed episode indices: {episode_ids[~passed].tolist()}")
    if split_at is not None:
        if not 0 < split_at < len(passed):
            raise ValueError("Split position must be between the first and last episode")
        print(f"First block: {passed[:split_at].sum()}/{split_at}")
        print(f"Second block: {passed[split_at:].sum()}/{len(passed) - split_at}")


def read_rollout(path: Path) -> tuple[dict, dict[int, dict]]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    header, *trials = records
    indexed = {trial["episode"]: trial for trial in trials}
    if (
        header["type"] != "header"
        or set(indexed) != set(range(len(trials)))
        or any(trial["type"] != "episode" for trial in trials)
        or any(trial["status"] not in {"succeeded", "failed"} for trial in trials)
    ):
        raise ValueError(f"Expected complete and consecutively indexed trials in {path}")
    return header, indexed


def mcnemar(counts: Counter) -> float:
    regressions = counts["succeeded", "failed"]
    improvements = counts["failed", "succeeded"]
    discordant = regressions + improvements
    return min(
        1.0,
        2 * sum(comb(discordant, i) for i in range(min(regressions, improvements) + 1))
        / 2**discordant,
    )


def audit_pairs(logs: list[Path]) -> None:
    if len(logs) % 2:
        raise ValueError("Supply two log paths (v4 and v8) for every seed")
    pooled = Counter()
    seeds = set()
    protocol = ("eval_sha256", "task", "seed", "num_envs", "episode_length_s", "robot_base", "fixed_objects")
    for v4_path, v8_path in zip(logs[::2], logs[1::2]):
        v4_header, before = read_rollout(v4_path)
        v8_header, after = read_rollout(v8_path)
        seed = v4_header["seed"]
        if (
            seed in seeds
            or any(v4_header[key] != v8_header[key] for key in protocol)
            or before.keys() != after.keys()
        ):
            raise ValueError(f"Unmatched or repeated evaluation protocol for seed {seed}")

        counts = Counter()
        for episode, v4_trial in before.items():
            v8_trial = after[episode]
            if any(v4_trial[key] != v8_trial[key] for key in ("factors", "instruction")):
                raise ValueError(f"Initial factors or instruction differ at seed {seed}, episode {episode}")
            counts[v4_trial["status"], v8_trial["status"]] += 1
        print_pairs(f"Seed {seed}", counts)
        seeds.add(seed)
        pooled.update(counts)
    if len(seeds) > 1:
        print_pairs("Pooled", pooled)


def print_pairs(label: str, counts: Counter) -> None:
    regressions = counts["succeeded", "failed"]
    improvements = counts["failed", "succeeded"]
    print(
        f"{label}: {sum(counts.values())} matched trials, "
        f"{counts['succeeded', 'succeeded']} both succeeded, "
        f"{counts['failed', 'failed']} both failed, "
        f"{regressions} regressed, {improvements} improved, "
        f"exact McNemar p={mcnemar(counts):.3g}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    terminal = commands.add_parser("terminal", help="Check every saved frame and the final frame of each episode")
    terminal.add_argument("dataset", type=Path)
    terminal.add_argument("--split-at", type=int, help="Report two consecutive episode blocks")
    paired = commands.add_parser("paired", help="Compare complete evaluation logs by seed and initial state")
    paired.add_argument("logs", type=Path, nargs="+", help="v4/v8 pairs, one pair per seed")
    args = parser.parse_args()
    try:
        if args.command == "terminal":
            audit_terminal(args.dataset, args.split_at)
        else:
            audit_pairs(args.logs)
    except (IndexError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
