"""Verify an SCNN saliency run against its recorded checkpoint, without writing outputs."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from src.cli.debug_dcnn import report_saved
from src.interpretability.layer_randomization import load_model
from src.interpretability.results import _image_digest
from src.models.SCNN import SCNN


def check_metadata(meta, config, split):
    """Distinguish a stored rigid transform from one applied during RGB conversion."""
    problems = []
    source = meta.get('source_xyz')
    applied = meta.get('scramble')
    policy = 'scramble' if split == 'train' else 'scramble_eval'
    if source not in ('raw', 'scrambled', 'unscrambled') or applied not in ('true', 'false'):
        problems.append('missing or unknown scrambling metadata')
    else:
        scrambled = source == 'scrambled' or applied == 'true'
        if scrambled != config.get(policy):
            problems.append(f'effective scrambling={scrambled}, checkpoint {policy}={config.get(policy)}')
        if source == 'scrambled' and applied == 'true':
            problems.append('scrambling applied twice')
        # For prepared poses the unscrambled conversion path must preserve translation.
        stats = json.loads(meta.get('channel_stats', 'null')) or {}
        if source == 'scrambled' and applied == 'false' and stats.get('center_frames', True):
            problems.append('prepared scrambled coordinates may have been recentered')
        if not scrambled:
            expected = (config.get('channel_stats') or {}) if config.get('normalize') else {}
            if stats.get('center_frames', True) != expected.get('center_frames', True):
                problems.append('frame centering differs')
    if meta.get('normalize') not in ('true', 'false') or type(config.get('normalize')) is not bool:
        problems.append('missing normalization setting')
    elif (meta['normalize'] == 'true') != config['normalize']:
        problems.append(f"RGB normalize={meta['normalize']}, checkpoint normalize={config['normalize']}")
    elif config['normalize']:
        rgb = json.loads(meta.get('channel_stats', 'null')) or {}
        training = config.get('channel_stats') or {}
        for key in ('mean', 'std'):
            if key not in rgb or key not in training or rgb[key] != training[key]:
                problems.append(f'channel {key} missing or different')
    return problems


def sample(path, config, split, frames):
    images, maps = [], []
    profiles = set()
    problems = set()
    with safe_open(path, framework='pt', device='cpu') as f:
        meta = f.metadata()
        if json.loads(meta['split']) != split or json.loads(meta['method']) != 'saliency':
            raise ValueError(f'Shard metadata differs from settings in {path}')
        files = json.loads(meta['tensor_files'])
        n = len(f.get_tensor('labels'))
        if n < 2:
            raise ValueError('Select a shard with at least two frames')
        rows = torch.linspace(0, n - 1, min(frames, n)).round().long()
        print('Sampled rows', rows.tolist())
        cols = {k: f.get_tensor(k)[rows] for k in (
            'labels', 'num_atoms', 'file_id', 'index_in_file', 'image_sha256', 'targets', 'logits')}
        for i, row in enumerate(rows.tolist()):
            file = files[cols['file_id'][i].item()]
            j = cols['index_in_file'][i].item()
            with safe_open(file, framework='pt', device='cpu') as batch:
                info = batch.metadata() or {}
                profile = {k: info.get(k) for k in ('source_xyz', 'scramble', 'normalize', 'channel_stats')}
                signature = tuple(profile.values())
                if signature not in profiles:
                    print('RGB source', file)
                    print('RGB preprocessing', profile)
                    profiles.add(signature)
                    problems.update(check_metadata(info, config, split))
                x = batch.get_slice('images')[j:j+1]
                for key in ('labels', 'num_atoms'):
                    if batch.get_slice(key)[j:j+1].item() != cols[key][i].item():
                        raise ValueError(f'{key} changed for {file} row {j}')
            if _image_digest(x) != bytes(cols['image_sha256'][i].tolist()).hex():
                raise ValueError(f'Input checksum mismatch for {file} row {j}')
            images.append(x)
            maps.append(f.get_slice('saliency')[row:row+1])
    x = torch.cat(images)
    counts = cols['num_atoms']
    if x.shape[1:] != (3, 168, 168) or x.dtype != torch.float32 or not x.isfinite().all():
        raise ValueError('Invalid SCNN inputs')
    if not ((counts > 0) & (counts <= 168**2)).all():
        raise ValueError('Invalid atom counts')
    valid = torch.arange(168**2) < counts[:, None]
    pixels = x.flatten(2).transpose(1, 2)
    if pixels[~valid].count_nonzero():
        raise ValueError('Nonzero padding')
    xyz = pixels[valid]
    print('Verified sampled input hashes, labels, atom counts and padding')
    print('Valid XYZ mean/std', xyz.mean(0).tolist(), xyz.std(0).tolist())
    for issue in sorted(problems):
        print('WARNING', issue)
    print('Sampled preprocessing:', 'MISMATCH OR UNVERIFIED' if problems else 'MATCH')
    return x, torch.cat(maps), cols, valid


def replay(model, x, maps, cols, valid, device):
    def observe(name, value):
        v = value.detach()
        if not v.isfinite().all():
            raise ValueError(f'Nonfinite values at {name}')
        print(f'{name:10} max range across frames={(v.amax(0)-v.amin(0)).max():.6g}')

    observe('input', x)
    hooks = []
    try:
        for name, layer in model.named_children():
            hooks.append(layer.register_forward_hook(
                lambda mod, args, output, key=name: observe(key, output)))
        inputs = x.to(device).requires_grad_(True)
        logits = model(inputs)
        targets = cols['targets'].to(device)
        grad, = torch.autograd.grad(logits.gather(1, targets[:, None]).sum(), inputs)
    finally:
        for hook in hooks:
            hook.remove()
    scores = logits.detach().cpu()
    pred = scores.argmax(1)
    print('Labels', cols['labels'].tolist(), 'predictions', pred.tolist())
    print(f"Sample accuracy={(pred == cols['labels']).float().mean():.2%}")
    print('Prediction disagreements with saved logits', (pred != cols['logits'].argmax(1)).sum().item())
    print('Max absolute logit difference', (scores - cols['logits']).abs().max().item())
    for name, tensor in [('Saved saliency', maps), ('Replayed gradients', grad.cpu())]:
        values = tensor.flatten(2).masked_fill(~valid[:, None], 0)
        if not values.isfinite().all():
            raise ValueError(f'Nonfinite {name}')
        active = values.flatten(1).ne(0).any(1).sum()
        print(f'{name} nonzero frames={active}/{len(x)} max abs={values.abs().max():.6g}')
    print('Max absolute saliency difference', (grad.cpu() - maps).abs().max().item())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('output/SCNN/test/saliency'))
    parser.add_argument('--frames', type=int, default=16)
    parser.add_argument('--shard', type=int, help='Default first available shard')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)
    settings = json.loads((args.root / 'settings.json').read_text())
    run = settings['provenance']
    if run['model'].lower() != 'scnn' or settings['method'] != 'saliency':
        parser.error('Expected an SCNN saliency run')
    checkpoint = Path(run['checkpoint'])
    config = json.loads(checkpoint.with_name('training_config.json').read_text())
    print('Run', run, 'device', args.device)
    for key in ('model_class', 'model_args', 'normalize', 'channel_stats', 'scramble', 'scramble_eval'):
        print(key, config.get(key))
    folder = args.root / 'saliency_maps'
    shards = sorted(folder.glob('shard_*.safetensors'))
    if not shards or args.frames < 2:
        parser.error('Need saved saliency shards and --frames >= 2')
    selected = shards[0] if args.shard is None else folder / f'shard_{args.shard:04d}.safetensors'
    if selected not in shards:
        parser.error(f'Missing {selected}')
    report_saved(args.root, shards, selected)
    batch = sample(selected, config, run['split'], args.frames)
    model = load_model(checkpoint, args.device)
    if not isinstance(model, SCNN):
        parser.error('Recorded checkpoint is not an SCNN')
    replay(model, *batch, args.device)
