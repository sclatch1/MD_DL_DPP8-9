"""Summarize stored XYZ coordinates across available train, val and test shards."""

import argparse
import json
from pathlib import Path

from .calculate_stats import compute_statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON file")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    stats = compute_statistics(args.input_dir, args.batch_size)
    report = json.dumps(stats, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report + "\n")
    print(f"Frames by split: {stats['frames_by_split']}")
    print(f"Per axis: {stats['per_axis']}")
    print(f"Global: {stats['global']}")
    print(f"Shared standard deviation: {stats['shared_std']}")
    print(f"Saved all statistics to {args.output}")


if __name__ == "__main__":
    main()
