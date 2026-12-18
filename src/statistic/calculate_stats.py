"""Compute channel-wise, global and shared-scale XYZ statistics in one pass."""

import torch

from .shards import internal_shards, read_batches


def compute_statistics(root, batch_size=32):
    # Pool atoms across frames and shards, retaining only three sums per moment.
    atoms = 0
    total = torch.zeros(3, dtype=torch.float64)
    squares = torch.zeros_like(total)
    frames = {}
    for path in internal_shards(root):
        split = path.name.split("_", 1)[0]
        if split == "test":
            continue
        # print(f"Reading {path}", flush=True)
        for coords, lengths in read_batches(path, batch_size):
            frames[split] = frames.get(split, 0) + len(coords)

            # Only num_atoms marks padding. Real zero coordinates still count.
            valid = torch.arange(coords.size(1)) < lengths[:, None]
            xyz = coords[valid].double()
            atoms += len(xyz)
            total += xyz.sum(0)
            squares += xyz.square().sum(0)

    if not atoms:
        raise ValueError(f"No valid internal XYZ atoms found in {root}")

    # 1. Center and scale each axis independently using population variances.
    mean = total / atoms
    variance = (squares / atoms - mean.square()).clamp_min(0)

    # 2. Pool all 3N coordinate values around a single scalar mean.
    global_mean = total.sum() / (3 * atoms)
    global_variance = (squares.sum() / (3 * atoms) - global_mean.square()).clamp_min(0)

    # 3. Center each axis separately, then pool the three within-axis variances.
    shared_std = variance.mean().sqrt()

    return {
        "frames_by_split": frames,
        "atoms": atoms,
        "axes": ["x", "y", "z"],
        "per_axis": {"mean": mean.tolist(), "std": variance.sqrt().tolist()},
        "global": {"mean": global_mean.item(), "std": global_variance.sqrt().item()},
        "shared_std": {"mean": mean.tolist(), "std": shared_std.item()},
    }
