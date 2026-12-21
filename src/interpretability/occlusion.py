"""Reproducible whole-atom replacements for saved-image attribution runs."""

import hashlib
from pathlib import Path

import torch
from safetensors import safe_open

from src.rgb_distribution import RGBSampler


def add_occlusion_options(parser):
    parser.add_argument('--occlusion-histogram', type=Path,
                        help='Joint RGB histogram for whole-atom occlusion (default: zero one coordinate)')
    parser.add_argument('--occlusion-seed', type=int, default=42,
                        help='Base seed for reproducible per-frame RGB draws')


def frame_seed(sample, seed):
    """Keep the same draws when a run is split across jobs."""
    key = f"{seed}:{sample['source_shard']}:{sample['source_index']}"
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), 'big')


class HistogramOcclusion:
    def __init__(self, path, seed, model):
        self.path = Path(path).resolve()
        self.seed = seed
        with safe_open(str(self.path), framework='pt') as f:
            metadata = f.metadata() or {}
        expected = {'SCNN': 'scrambled', 'DCNN': 'unscrambled'}.get(type(model).__name__)
        if expected and metadata.get('source_xyz') != expected:
            raise ValueError(f'{type(model).__name__} requires a {expected} histogram')
        self.stats = metadata.get('channel_stats')
        # Draw on CPU for identical replacements across CPU and CUDA runs.
        self.sampler = RGBSampler(self.path)

    def baseline(self, sample, device):
        if not sample['normalize'] or sample.get('channel_stats', self.stats) != self.stats:
            raise ValueError('Occlusion histogram and image normalization must match')
        generator = torch.Generator().manual_seed(frame_seed(sample, self.seed))
        n = sample['num_atoms']
        pixels = self.sampler.sample(n, generator=generator)
        # One triplet per valid atom, in the same row-major order as preprocessing.
        baseline = torch.zeros_like(sample['images'], device='cpu', memory_format=torch.contiguous_format)
        baseline.flatten(2)[0, :, :n] = pixels.T
        return baseline.to(device)
