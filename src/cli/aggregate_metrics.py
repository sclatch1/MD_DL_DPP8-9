"""Pool saved randomization scores on CPU without loading images or models."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from src.interpretability.adebayo_metrics import METRICS


def aggregate(directory):
    """Combine count, mean and squared deviations, weighting every valid score equally."""
    shards = sorted(directory.glob('shard_*.safetensors'))
    if not shards:
        raise FileNotFoundError(f'No metric shards in {directory}')
    total = 0
    for path in shards:
        with safe_open(path, framework='pt', device='cpu') as f:
            meta = {k: json.loads(v) for k, v in f.metadata().items()}
            layout = {key: meta[key] for key in ('method', 'split', 'layers', 'seed')}
            if not total:
                reference = layout
                shape = (len(meta['layers']), len(METRICS))
                count = torch.zeros(shape, dtype=torch.long)
                mean = torch.zeros(shape, dtype=torch.float64)
                m2 = torch.zeros_like(mean)
            elif reference != layout:
                raise ValueError(f'Inconsistent metric layout in {path}')
            # Stack the four [frames, layers] tables and reduce over frames.
            scores = torch.stack([f.get_tensor(key) for key in METRICS], dim=-1).double()
            if scores.shape[1:] != shape or not scores.shape[0]:
                raise ValueError(f'Invalid metric shape in {path}')
            total += scores.shape[0]
            valid = scores.isfinite()
            n = valid.sum(0)
            local = scores.masked_fill(~valid, 0).sum(0) / n.clamp_min(1)
            local_m2 = (scores - local).masked_fill(~valid, 0).square().sum(0)
            delta = local - mean
            combined = (count + n).clamp_min(1)
            m2 += local_m2 + delta.square() * count * n / combined
            mean += delta * n / combined
            count += n

    tensors = dict(mean=mean.masked_fill(count == 0, float('nan')),
                   std=(m2 / (count - 1).clamp_min(1)).sqrt().masked_fill(count < 2, float('nan')),
                   n_valid=count, n_undefined=total - count, n_total=torch.full_like(count, total))
    metadata = dict(reference, metrics=METRICS, shards=[p.name for p in shards], std_ddof=1)
    target = directory / 'summary.safetensors'
    with NamedTemporaryFile(dir=directory, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        save_file(tensors, temp, metadata={k: json.dumps(v) for k, v in metadata.items()})
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', required=True, type=Path, help='One layer_randomization directory')
    args = parser.parse_args(argv)
    print(f'Saved {aggregate(args.input_dir)}')


if __name__ == '__main__':
    main()
