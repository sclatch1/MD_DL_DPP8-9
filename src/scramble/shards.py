"""Apply deterministic coordinate transformations without changing shard order."""

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .coordinates import (
    generate_shard_scramble_targets,
    scramble_coordinates,
)


def scramble_shard(source, destination, batch_size):
    with safe_open(source, framework="pt", device="cpu") as shard:
        tensors = {key: shard.get_tensor(key) for key in shard.keys()}
        coords = tensors["data"]
        counts = tensors["num_atoms"].long()

        # Assign targets by original row so batch size never changes the pairing.
        targets = generate_shard_scramble_targets(source.name, len(coords))
        transformed = torch.empty_like(coords)
        for index, batch in enumerate(coords.split(batch_size)):
            start = index * batch_size
            rows = slice(start, start + batch_size)
            transformed[rows] = scramble_coordinates(
                batch.float(), counts[rows], transforms=targets[rows]
            )

        # Keep all other tensors and file metadata in the original shard.
        tensors["data"] = transformed
        save_file(tensors, destination, metadata=shard.metadata())
