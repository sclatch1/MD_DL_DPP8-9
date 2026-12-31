"""Convert XYZ shards to float32 RGB batches using the checkpoint's training settings.

Pass --checkpoint weights.pth or --config training_config.json. The optional
--prepared-xyz describes the input poses, never the normalization policy.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from src.training.batch_preprocessing import (
    generate_shard_scramble_targets, pack_xyz_as_image, prepare_image_batch,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path, help="Weights file next to training_config.json")
    mode.add_argument("--config", type=Path, help="Checkpoint's training_config.json")
    parser.add_argument("--prepared-xyz", choices=("scrambled", "unscrambled"),
                        help="Describe preprocessed XYZ inputs to avoid scrambling twice")
    args = parser.parse_args(argv)

    if args.checkpoint and not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    config_path = args.config or args.checkpoint.with_name("training_config.json")
    config = json.loads(config_path.read_text())
    normalize = config["normalize"]
    stats = config.get("channel_stats") if normalize else None
    if normalize and stats is None:
        parser.error(f"Missing training XYZ statistics in {config_path}")
    positioned = args.prepared_xyz == "scrambled"
    if positioned and stats is not None:
        # Keep the translation applied by the XYZ scrambling step.
        stats = dict(stats, center_frames=False)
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
                if positioned:
                    if not scramble:
                        parser.error(f"{path.name} requires unscrambled XYZ for this checkpoint")
                    scramble = False
                if scramble:
                    transforms = generate_shard_scramble_targets(path.name, count)

                destination = output / path.relative_to(source).with_suffix("")
                destination.mkdir(parents=True, exist_ok=True)

                for start in range(0, count, args.batch_size):
                    end = min(start + args.batch_size, count)
                    batch = {key: f.get_slice(key)[start:end] for key in keys}
                    if scramble:
                        batch["transforms"] = transforms[start:end]

                    if positioned and not normalize:
                        # With no scaling, these coordinates are already model-ready.
                        images = pack_xyz_as_image(batch["data"].float(), batch["num_atoms"].long())
                        labels = batch["labels"].long()
                    else:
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
