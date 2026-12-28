"""RISE (Petsiuk et al., 2018) with a sampled RGB replacement image."""

import torch
from torch.nn import functional as F

from src.interpretability.rgb_baseline import frame_seed
from src.interpretability.sanity_config import RISE_SETTINGS


class RiseMasks:
    """Reuse a frame's coarse masks and crop offsets across independent resets."""

    def __init__(self, sample, device):
        self.num_atoms = sample['num_atoms']
        self.p = RISE_SETTINGS['keep_probability']
        count = RISE_SETTINGS['masks']
        grid = RISE_SETTINGS['resolution']
        # A separate random stream from the RGB baseline, stable across shard jobs.
        seed = frame_seed(sample, f"rise-{RISE_SETTINGS['seed']}")
        rng = torch.Generator().manual_seed(seed)
        self.coarse = (torch.rand(count, 1, grid, grid, generator=rng) < self.p).to(device)
        self.offsets = torch.rand(count, 2, generator=rng).to(device)

    @torch.no_grad()
    def attribute(self, model, image, target, baseline, batch_size):
        """Estimate E[score * mask] / p for one frame, streaming full-size masks."""
        if image.shape[0] != 1 or baseline.shape != image.shape or batch_size < 1:
            raise ValueError('RISE needs one frame, a matching baseline and positive batch size')
        h, w = image.shape[-2:]
        grid = self.coarse.size(-1)
        dy, dx = (h + grid - 1) // grid, (w + grid - 1) // grid
        size = ((grid + 1) * dy, (grid + 1) * dx)
        rows = torch.arange(h, device=image.device)[:, None]
        cols = torch.arange(w, device=image.device)
        indices = rows * size[1] + cols
        shifts = (self.offsets[:, 0] * dy).long() * size[1] + (self.offsets[:, 1] * dx).long()
        total = image.new_zeros(h * w)
        for start in range(0, len(self.coarse), batch_size):
            chunk = slice(start, start + batch_size)
            enlarged = F.interpolate(self.coarse[chunk].float(), size=size,
                                     mode='bilinear', align_corners=False)
            crop = shifts[chunk, None] + indices.flatten()
            masks = enlarged.flatten(1).gather(1, crop)
            # Broadcast one visibility weight over all three coordinates.
            inputs = torch.lerp(baseline, image, masks.view(-1, 1, h, w))
            scores = model(inputs).softmax(dim=1)[:, target]
            total.add_((scores[:, None] * masks).sum(dim=0))
        total /= len(self.coarse) * self.p
        total[self.num_atoms:] = 0
        return total.view(1, 1, h, w)
