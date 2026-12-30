"""Average trained attribution maps by class and atom count on CPU."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open

from src.interpretability.shard_results import save_shard


def aggregate(directory: Path, limit=1000):
    """Select the first eligible frames in shard/row order, or all if limit is None."""
    if limit is not None and limit < 1:
        raise ValueError('The frame limit must be positive')
    shards = sorted(directory.glob('shard_*.safetensors'))
    if not shards:
        raise FileNotFoundError(f'No map shards in {directory}')

    layout = None
    sums = {}
    counts = Counter()
    for path in shards:
        with safe_open(path, framework='pt', device='cpu') as f:
            metadata = f.metadata()
            method = json.loads(metadata['method'])
            split = json.loads(metadata['split'])
            if method not in ('saliency', 'integrated_gradients', 'rise'):
                raise ValueError(f'Unknown method in {path}: {method}')
            maps = f.get_slice(method)
            n, channels, height, width = maps.get_shape()
            if channels != (1 if method == 'rise' else 3):
                raise ValueError(f'Unexpected channel count in {path}')
            labels = f.get_tensor('labels')
            targets = f.get_tensor('targets')
            atoms = f.get_tensor('num_atoms')
            logits = f.get_tensor('logits')
            if (any(t.shape != (n,) for t in (labels, targets, atoms))
                    or logits.ndim != 2 or logits.shape[0] != n or not logits.isfinite().all()
                    or (atoms < 1).any() or (atoms > height * width).any()):
                raise ValueError(f'Invalid frame data in {path}')
            current = (method, split, height, width, logits.shape[1])
            if layout is None:
                layout = current
            elif current != layout:
                raise ValueError(f'Inconsistent map layout in {path}')

            # A fixed target may differ from the prediction even on correct frames.
            eligible = (labels == logits.argmax(1)) & (targets == labels)
            for i in eligible.nonzero().flatten().tolist():
                key = (labels[i].item(), atoms[i].item())
                if limit is not None and counts[key] >= limit:
                    continue
                if key not in sums:
                    sums[key] = torch.zeros(height * width, dtype=torch.float64)
                # Read only one selected frame. Padding never enters the sum.
                valid = maps[i:i + 1].reshape(channels, -1)[:, :key[1]]
                scores = valid[0] if method == 'rise' else valid.abs().sum(0, dtype=torch.float64)
                sums[key][:key[1]] += scores
                counts[key] += 1

    if not sums:
        raise ValueError('No correctly classified frames with matching attribution targets')
    groups = sorted(sums)
    means = torch.stack([sums[key] / counts[key] for key in groups]).view(-1, height, width)
    if not means.isfinite().all():
        raise ValueError('Non-finite attribution in selected frames')
    result = dict(mean=means, labels=torch.tensor([label for label, _ in groups]),
                  num_atoms=torch.tensor([size for _, size in groups]),
                  counts=torch.tensor([counts[key] for key in groups]))
    output = directory / 'class_means.safetensors'
    save_shard(output, result, dict(method=method, split=split, limit=limit,
                                   channel_reduction='identity' if method == 'rise' else 'sum_abs',
                                   shards=[path.name for path in shards]))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', required=True, type=Path, help='One saliency_maps directory')
    parser.add_argument('--all-frames', action='store_true',
                        help='Use all eligible frames instead of the first 1000 per class and atom count')
    args = parser.parse_args(argv)
    print(f'Saved {aggregate(args.input_dir, None if args.all_frames else 1000)}')
