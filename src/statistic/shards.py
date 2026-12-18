"""Read training XYZ shards in batches, preserving the stored coordinates."""

from safetensors import safe_open


def training_shards(root):
    """Find training shards in either the flat or split-directory layout."""
    pattern = "train_shard_*.safetensors"
    flat = sorted(root.glob(pattern))
    nested = sorted((root / "train").glob(pattern))
    if flat and nested:
        raise ValueError(f"Found both flat and nested training shards in {root}")
    return flat or nested


def read_batches(path, batch_size):
    with safe_open(path, framework="pt", device="cpu") as shard:
        data = shard.get_slice("data")
        counts = shard.get_tensor("num_atoms").long()
        for start in range(0, len(counts), batch_size):
            rows = slice(start, start + batch_size)
            yield data[rows], counts[rows]
