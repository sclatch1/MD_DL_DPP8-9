"""Build a joint histogram from normalised RGB safetensors batches."""

import argparse
from pathlib import Path

import torch

from .histogram import build_histogram


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Root containing split folders")
    parser.add_argument("--output", type=Path, required=True, help="Destination .safetensors file")
    parser.add_argument("--bins", type=int, default=256, help="Bins per channel (default 256)")
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"),
                        default=["train", "val", "test"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    build_histogram(args.input_dir, args.output, args.bins, args.splits, args.device)


if __name__ == "__main__":
    main()
