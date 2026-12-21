"""Fit and sample a joint RGB histogram without retaining the original pixels."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from src.scramble.coordinates import _valid_atom_mask


def _pixel_batches(files, device, reference):
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as batch:
            metadata = batch.metadata() or {}
            if metadata.get("normalize") != "true":
                raise ValueError(f"Expected normalised RGB images in {path}")
            for key in ("source_xyz", "channel_stats", "scramble"):
                if reference.setdefault(key, metadata[key]) != metadata[key]:
                    raise ValueError(f"Inconsistent {key} in {path}")

            images = batch.get_tensor("images").to(device)
            counts = batch.get_tensor("num_atoms").to(device)
            # Undo the row-major packing. A valid atom may itself be (0, 0, 0).
            pixels = images.flatten(2).transpose(1, 2)
            yield pixels[_valid_atom_mask(pixels, counts).squeeze(-1)]


@torch.no_grad()
def build_histogram(input_dir, output, bins=256, splits=("train", "val", "test"), device="cpu"):
    """Pool valid atoms across the requested splits, using common channel ranges."""
    files = {}
    for split in splits:
        folder = Path(input_dir) / split
        files[split] = sorted(folder.rglob("*.safetensors"))
        if not files[split]:
            raise FileNotFoundError(f"No RGB batches in {folder}")

    # First pass determines the grid from all selected splits, excluding padding.
    reference = {}
    minimum = torch.full((3,), torch.inf, device=device)
    maximum = -minimum
    atoms = {}
    for split, paths in files.items():
        print(f"Finding ranges in {split} ({len(paths)} batches)", flush=True)
        atoms[split] = 0
        for pixels in _pixel_batches(paths, device, reference):
            if len(pixels):
                minimum = torch.minimum(minimum, pixels.amin(0))
                maximum = torch.maximum(maximum, pixels.amax(0))
                atoms[split] += len(pixels)
        if not atoms[split] or not torch.isfinite(torch.stack((minimum, maximum))).all():
            raise ValueError(f"Empty or non-finite atom data in {split}")

    # Constant channels always map to bin zero. Keep their true bounds for sampling.
    span = maximum.double() - minimum.double()
    scale = bins / torch.where(span > 0, span, 1)
    histogram = torch.zeros((bins, bins, bins), dtype=torch.int64, device=device)
    for split, paths in files.items():
        print(f"Counting {atoms[split]:,} atoms in {split}", flush=True)
        for pixels in _pixel_batches(paths, device, reference):
            # Include the observed maximum in the last bin.
            indices = ((pixels.double() - minimum) * scale).long().clamp_(0, bins - 1)
            r, g, b = indices.unbind(1)
            flat = (r * bins + g) * bins + b
            histogram.view(-1).scatter_add_(0, flat, torch.ones_like(flat))

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tensors = {"counts": histogram.cpu(), "minimum": minimum.cpu(), "maximum": maximum.cpu()}
    metadata = {**reference, "atoms_by_split": json.dumps(atoms), "bins": str(bins)}
    save_file(tensors, str(output), metadata=metadata)
    print(f"Saved {sum(atoms.values()):,} atoms to {output}", flush=True)


class RGBSampler:
    """Load once and reuse the cumulative counts for repeated random draws."""

    def __init__(self, path, device="cpu"):
        data = load_file(str(path), device=str(device))
        counts = data["counts"]
        self.bins = counts.size(0)
        self.minimum = data["minimum"]
        self.width = (data["maximum"] - self.minimum) / self.bins
        self.cumulative = counts.flatten().cumsum(0)
        self.total = self.cumulative[-1].item()

    def sample(self, n, *, generator=None):
        """Draw n normalised RGB triplets with replacement, shaped [n, 3]."""
        device = self.minimum.device
        # Sampling integer ranks weights each cell by its count and skips empty cells.
        ranks = torch.randint(self.total, (n,), device=device, generator=generator)
        flat = torch.searchsorted(self.cumulative, ranks, right=True)
        bins = self.bins
        cells = torch.stack((flat // (bins * bins), flat // bins % bins, flat % bins), dim=1)
        offsets = torch.rand((n, 3), device=device, generator=generator)
        return self.minimum + (cells + offsets) * self.width
