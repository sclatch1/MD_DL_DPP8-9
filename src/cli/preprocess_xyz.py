"""Copy XYZ shards unchanged or apply a fixed rigid transformation per frame."""

import argparse
import shutil
from pathlib import Path

from src.scramble.shards import scramble_shard


SPLITS = ("train", "val", "test", "external")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--split", choices=SPLITS,
        help="Write to OUTPUT_DIR/SPLIT. Omit to process all available splits.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--scramble", action=argparse.BooleanOptionalAction, default=False,
        help="Center, rotate and translate each frame. By default, copy unchanged.",
    )
    args = parser.parse_args(argv)

    source = args.input_dir.resolve()
    output = args.output_dir.resolve()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    # Group flat or nested source files by the split prefix used by the dataset writer.
    splits = (args.split,) if args.split else SPLITS
    files = {split: {} for split in splits}
    for path in source.rglob("*"):
        split = path.name.partition("_")[0]
        if split not in files or not path.is_file() or path.is_relative_to(output):
            continue
        if not (path.match(f"{split}_shard_*.safetensors") or path.name == f"{split}_metadata.pt"):
            continue
        if path.name in files[split]:
            parser.error(f"Duplicate filename in input: {path.name}")
        files[split][path.name] = path

    available = [split for split in splits if any(
        name.endswith(".safetensors") for name in files[split]
    )]
    if not available:
        parser.error(f"No {args.split or 'XYZ'} shards found in {source}")

    for split in available:
        # Claim only this split so parallel jobs can share the output root.
        directory = output / split
        try:
            directory.mkdir(parents=True)
        except FileExistsError:
            parser.error(f"Split output already exists: {directory}")

        # Publish metadata after all shards have been written.
        for path in sorted(files[split].values(), key=lambda p: (p.suffix == ".pt", p.name)):
            write_file(path, directory / path.name, args.scramble, args.batch_size)


def write_file(path, destination, scramble, batch_size):
    temporary = destination.with_suffix(destination.suffix + ".part")
    if scramble and path.suffix == ".safetensors":
        scramble_shard(path, temporary, batch_size)
    else:
        shutil.copyfile(path, temporary)
    temporary.replace(destination)
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
