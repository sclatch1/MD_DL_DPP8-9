"""Replay the checkpoint preprocessing on the same verified frames as the saved RGB run."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

from src.training.batch_preprocessing import prepare_image_batch


def evaluation_input(image, meta, index, label, count, xyz_dir):
    """Use source XYZ if supplied, otherwise invert the recorded affine scaling."""
    if (meta.get('source_xyz') not in ('raw', 'unscrambled') or meta.get('scramble') != 'false'
            or meta.get('normalize') != 'true'):
        raise ValueError('Comparison requires standardized, unscrambled RGB inputs')
    stats = json.loads(meta['channel_stats'])
    if not stats or stats.get('center_frames', True):
        raise ValueError('Expected uncentered XYZ with recorded channel statistics')
    mean = image.new_tensor(stats['mean'])
    scale = image.new_tensor(stats['std']) + 1e-6
    if not (scale > 0).all() or not scale.isfinite().all() or not mean.isfinite().all():
        raise ValueError('Invalid RGB channel statistics')
    pixels = image.flatten(2).transpose(1, 2)[:, :count]
    coords = pixels * scale + mean
    if xyz_dir is not None:
        source = Path(meta['source_shard']).name
        matches = list(xyz_dir.rglob(source))
        if len(matches) != 1:
            raise ValueError(f'Expected one {source} under {xyz_dir}, found {len(matches)}')
        row = int(meta['start']) + index
        with safe_open(matches[0], framework='pt', device='cpu') as f:
            for key, expected in [('labels', label), ('num_atoms', count)]:
                if f.get_slice(key)[row:row+1].item() != expected:
                    raise ValueError(f'XYZ {key} mismatch in {source} row {row}')
            coords = f.get_slice('data')[row:row+1, :count].float()
        if not torch.allclose((coords - mean) / scale, pixels, atol=1e-5, rtol=1e-5):
            raise ValueError(f'XYZ coordinates differ from the saved RGB in {source} row {row}')
    batch = dict(data=coords, labels=[label], num_atoms=[count])
    centered, _ = prepare_image_batch(batch, device='cpu', scramble=False, channel_stats=None)
    return centered


def report_comparison(labels, valid, before, after):
    print('\nPaired sample comparison')
    print('Labels', labels.tolist())
    for name, (scores, gradients) in [('Saved RGB replay', before), ('Checkpoint preprocessing', after)]:
        values = gradients.flatten(2).masked_fill(~valid[:, None], 0)
        if not scores.isfinite().all() or not values.isfinite().all():
            raise ValueError(f'Nonfinite logits or gradients in {name}')
        pred = scores.argmax(1)
        active = values.flatten(1).ne(0).any(1)
        print(f'{name} predictions={pred.tolist()}')
        print(f'  correct={(pred == labels).sum()}/{len(labels)}  '
              f'accuracy={(pred == labels).float().mean():.2%}  '
              f'nonzero gradient frames={active.sum()}/{len(labels)}  '
              f'max logit range={(scores.amax(0) - scores.amin(0)).max():.6g}')
