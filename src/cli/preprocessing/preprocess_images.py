"""Convert coordinate shards into batches of float32 image tensors.

Run from the repository root:
    python -m src.cli.preprocessing.preprocess_images --input-dir /path/to/shards --output-dir /path/to/images --config /path/to/training_config.json

Each output safetensors file contains images [B, 3, 168, 168], labels,
and num_atoms. Use --prepared-xyz instead of --config to normalize already
positioned coordinates without rotating, translating or centering them.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from src.training.batch_preprocessing import (
    generate_shard_scramble_targets, load_model_channel_stats, prepare_image_batch,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path, help="Model training_config.json")
    mode.add_argument("--prepared-xyz", choices=("scrambled", "unscrambled"),
                      help="Preserve stored XYZ positions and use the matching training statistics")
    args = parser.parse_args(argv)

    if args.prepared_xyz:
        model = "SCNN" if args.prepared_xyz == "scrambled" else "DCNN"
        # Preserve the translation already present in scrambled frames.
        stats = dict(load_model_channel_stats(model), center_frames=False)
        normalize = True
        config = {"scramble": False, "scramble_eval": False}
    else:
        config = json.loads(args.config.read_text())
        normalize = config.get("normalize", True)
        stats = config.get("channel_stats") if normalize else None
        if normalize and stats is None:
            parser.error("Missing training XYZ statistics in --config")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    source = args.input_dir.resolve()
    output = args.output_dir.resolve()

    files = sorted(source.rglob("*.safetensors"))
    if not files:
        parser.error(f"No safetensors files found in {source}")

    # Refuse to mix a new conversion with existing output.
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--output-dir must be new or empty")
    output.mkdir(parents=True, exist_ok=True)

    total = 0
    with torch.no_grad():
        for path in files:
            with safe_open(str(path), framework="pt", device="cpu") as f:
                keys = ("data", "labels", "num_atoms")
                if not set(keys).issubset(f.keys()):
                    raise ValueError(f"{path} is missing one of {keys}")

                # Choose the split's scrambling policy once and generate transforms for the full shard.
                count = f.get_slice("data").get_shape()[0]
                is_train = path.name.startswith("train_shard_") or "train" in path.relative_to(source).parts
                scramble = config["scramble" if is_train else "scramble_eval"]
                if scramble:
                    transforms = generate_shard_scramble_targets(path.name, count)

                destination = output / path.relative_to(source).with_suffix("")
                destination.mkdir(parents=True, exist_ok=True)

                for start in range(0, count, args.batch_size):
                    end = min(start + args.batch_size, count)
                    batch = {key: f.get_slice(key)[start:end] for key in keys}
                    if scramble:
                        batch["transforms"] = transforms[start:end]

                    # Pack XYZ into pixels using the same preprocessing function as training.
                    images, labels = prepare_image_batch(
                        batch, device="cpu", scramble=scramble, channel_stats=stats,
                    )

                    # Publish the batch only after writing its tensors and preprocessing metadata.
                    target = destination / f"batch_{start:07d}_{end:07d}.safetensors"
                    temporary = target.with_suffix(".part")
                    save_file(
                        {"images": images, "labels": labels,
                         "num_atoms": batch["num_atoms"].contiguous()},
                        str(temporary),
                        metadata={"source_shard": str(path.relative_to(source)),
                                  "start": str(start), "end_exclusive": str(end),
                                  "source_xyz": args.prepared_xyz or "raw",
                                  "scramble": str(scramble).lower(),
                                  "channel_stats": json.dumps(stats),
                                  "normalize": str(normalize).lower()},
                    )
                    temporary.replace(target)
                    total += len(images)
            print(f"Converted {path.name}: {count} images", flush=True)
    print(f"Saved {total} image tensors to {output}")


if __name__ == "__main__":
    main()
