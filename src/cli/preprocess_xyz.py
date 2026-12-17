"""Copy XYZ shards unchanged or apply a fixed rigid transformation per frame."""

import argparse
import shutil
from pathlib import Path

from src.scramble.shards import scramble_shard


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--scramble", action=argparse.BooleanOptionalAction, default=False,
        help="Center, rotate and translate each frame. By default, copy unchanged.",
    )
    args = parser.parse_args(argv)

    source = args.input_dir.resolve()
    output = args.output_dir.resolve()
    shards = sorted(source.rglob("*.safetensors"))
    if not shards:
        parser.error(f"No XYZ shards found in {source}")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--output-dir must be new or empty")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    # Preserve the directory layout and split metadata used by SafetensorsDataset.
    metadata = sorted(source.rglob("*_metadata.pt"))
    for path in shards + metadata:
        destination = output / path.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        if args.scramble and path.suffix == ".safetensors":
            scramble_shard(path, temporary, args.batch_size)
        else:
            shutil.copyfile(path, temporary)
        temporary.replace(destination)
        print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
