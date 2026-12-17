"""Read internal XYZ shards in batches, preserving the stored coordinates."""

from safetensors import safe_open


INTERNAL_SPLITS = ("train", "val", "test")


def internal_shards(root):
    """Support flat copies and split subdirectories without entering external/."""
    for split in INTERNAL_SPLITS:
        pattern = f"{split}_shard_*.safetensors"
        flat = sorted(root.glob(pattern))
        nested = sorted((root / split).glob(pattern))
        if flat and nested:
            raise ValueError(f"Found both flat and nested {split} shards in {root}")
        yield from flat or nested


def read_batches(path, batch_size):
    with safe_open(path, framework="pt", device="cpu") as shard:
        data = shard.get_slice("data")
        counts = shard.get_tensor("num_atoms").long()
        for start in range(0, len(counts), batch_size):
            rows = slice(start, start + batch_size)
            yield data[rows], counts[rows]
