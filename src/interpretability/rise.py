"""RISE (Petsiuk et al., 2018) with a sampled RGB replacement image.

Shared mask approach from https://github.com/eclique/RISE/blob/master/explanations.py
"""

from functools import lru_cache

import torch
from torch.nn import functional as F

from src.interpretability.sanity_config import RISE_SETTINGS


@lru_cache(maxsize=1)
def _shared_masks(h, w, device, count, grid, p, seed):
    """Build one full-resolution mask bank per process for the dataset."""
    # CPU draws reproduce the same masks irrespective of shard order or GPU index.
    rng = torch.Generator().manual_seed(seed)
    coarse = torch.rand(count, 1, grid, grid, generator=rng) < p
    offsets = torch.rand(count, 2, generator=rng).to(device)
    dy, dx = (h + grid - 1) // grid, (w + grid - 1) // grid
    size = ((grid + 1) * dy, (grid + 1) * dx)
    rows = torch.arange(h, device=device)[:, None]
    cols = torch.arange(w, device=device)
    indices = (rows * size[1] + cols).flatten()
    shifts = (offsets[:, 0] * dy).long() * size[1] + (offsets[:, 1] * dx).long()

    # Limit temporary storage during interpolation, independently of inference batching.
    masks = torch.empty(count, h * w, device=device, dtype=torch.float32)
    for start in range(0, count, 64):
        chunk = slice(start, start + 64)
        enlarged = F.interpolate(coarse[chunk].to(device=device, dtype=torch.float32),
                                 size=size, mode='bilinear', align_corners=False)
        crop = shifts[chunk, None] + indices
        torch.gather(enlarged.flatten(1), 1, crop, out=masks[chunk])
    return masks


class RiseMasks:
    """Pair the shared masks with this frame's valid atom count."""

    def __init__(self, sample, device):
        self.num_atoms = sample['num_atoms']
        self.p = RISE_SETTINGS['keep_probability']
        self.masks = _shared_masks(
            *sample['images'].shape[-2:], torch.device(device), RISE_SETTINGS['masks'],
            RISE_SETTINGS['resolution'], self.p, RISE_SETTINGS['seed'],
        )

    @torch.no_grad()
    def attribute(self, model, image, target, baseline, batch_size):
        """Estimate E[score * mask] / p for one frame."""
        if image.shape[0] != 1 or baseline.shape != image.shape or batch_size < 1:
            raise ValueError('RISE needs one frame, a matching baseline and positive batch size')
        h, w = image.shape[-2:]
        total = image.new_zeros(h * w)
        for masks in self.masks.split(batch_size):
            # Broadcast one visibility weight over all three coordinates.
            inputs = torch.lerp(baseline, image, masks.view(-1, 1, h, w))
            scores = model(inputs).softmax(dim=1)[:, target]
            total.add_((scores[:, None] * masks).sum(dim=0))
        total /= len(self.masks) * self.p
        total[self.num_atoms:] = 0
        return total.view(1, 1, h, w)
