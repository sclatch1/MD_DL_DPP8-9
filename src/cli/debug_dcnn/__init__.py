"""Read-only checks for DCNN saliency runs, using the recorded checkpoint and inputs."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from .compare import evaluation_input, report_comparison
from src.interpretability.adebayo_metrics import METRICS
from src.interpretability.layer_randomization import load_model
from src.interpretability.results import _image_digest, load_rows


def report_saved(root, shards, selected):
    # Read only small columns across the split. Full maps can exceed a GB per shard.
    logits, labels = [], []
    for path in shards:
        with safe_open(path, framework='pt', device='cpu') as f:
            logits.append(f.get_tensor('logits'))
            labels.append(f.get_tensor('labels'))
    for name, scores, truth in [('All saved shards', torch.cat(logits), torch.cat(labels)),
                                (selected.name, logits[shards.index(selected)], labels[shards.index(selected)])]:
        pred = scores.argmax(1)
        print(f'{name}  frames={len(pred)}  accuracy={(pred == truth).float().mean():.3%}')
        print('  predictions', pred.bincount(minlength=scores.size(1)).tolist(),
              'labels', truth.bincount(minlength=scores.size(1)).tolist())
        print('  logit range per class', (scores.amax(0) - scores.amin(0)).tolist())
        if not scores.isfinite().all():
            print('WARNING nonfinite logits')
        if torch.equal(scores, scores[:1].expand_as(scores)):
            print('WARNING identical logits', scores[0].tolist())

    folder = root / 'layer_randomization'
    if (folder / selected.name).exists():
        with safe_open(folder / selected.name, framework='pt', device='cpu') as f:
            print('Raw similarity scores for', selected.name)
            for key in METRICS:
                values = f.get_tensor(key)
                finite = values[values.isfinite()]
                print(f'  {key} valid={finite.numel()}/{values.numel()} mean={finite.mean():.6g}')
    else:
        print('WARNING missing randomization shard')
    summary = folder / 'summary.safetensors'
    if summary.exists():
        rows = load_rows(summary)
        print('Summary across layers')
        for metric in METRICS:
            counts = [r['n_valid'] for r in rows if r['metric'] == metric]
            print(f'  {metric} valid per layer={min(counts)}..{max(counts)}')
        if rows[0]['n_total'] != sum(map(len, labels)):
            print('WARNING summary frame count differs from saved maps')


def check_metadata(meta, config, split):
    print('RGB metadata', meta)
    source = meta.get('source_xyz')
    if source == 'scrambled' or meta.get('scramble') == 'true':
        print('WARNING scrambled coordinates for DCNN')
    expected = config.get('scramble' if split == 'train' else 'scramble_eval')
    if source in ('scrambled', 'unscrambled', 'raw') and expected is not None:
        if (source == 'scrambled' or meta.get('scramble') == 'true') != expected:
            print('WARNING scrambling differs from training configuration')
    if meta.get('normalize') != str(config.get('normalize', True)).lower():
        print('WARNING normalization differs or is missing')
    stats = json.loads(meta.get('channel_stats', 'null'))
    training = config.get('channel_stats')
    if config.get('normalize', True):
        if not stats or not training:
            print('WARNING missing channel statistics, cannot verify scaling')
        else:
            for key in ('mean', 'std', 'center_frames'):
                if stats.get(key, True) != training.get(key, True):
                    print(f'WARNING {key} differs between RGB and checkpoint')


def read_inputs(path, config, split, frames, compare=False, xyz_dir=None):
    corrected = []
    if compare:
        policy = 'scramble' if split == 'train' else 'scramble_eval'
        if config.get('normalize') is not False or config.get(policy) is not False:
            raise ValueError('Comparison requires an unnormalized, unscrambled checkpoint')
    images, maps = [], []
    seen = set()
    with safe_open(path, framework='pt', device='cpu') as f:
        files = json.loads(f.metadata()['tensor_files'])
        ids, indices, hashes, labels, counts, targets, logits = (
            f.get_tensor(k) for k in ('file_id', 'index_in_file', 'image_sha256', 'labels',
                                      'num_atoms', 'targets', 'logits'))
        n = len(labels)
        if n < 2:
            raise ValueError('Select a shard with at least two frames')
        rows = torch.linspace(0, n - 1, min(n, frames)).round().long()
        print('Sampled rows', rows.tolist())
        for i in rows.tolist():
            file = files[ids[i].item()]
            j = indices[i].item()
            with safe_open(file, framework='pt', device='cpu') as batch:
                meta = batch.metadata() or {}
                if file not in seen:
                    print('RGB source', file)
                    check_metadata(meta, config, split)
                    seen.add(file)
                x = batch.get_slice('images')[j:j+1]
                for key, column in [('labels', labels), ('num_atoms', counts)]:
                    if batch.get_slice(key)[j:j+1].item() != column[i].item():
                        raise ValueError(f'{key} changed for {file} row {j}')
            if _image_digest(x) != bytes(hashes[i].tolist()).hex():
                raise ValueError(f'Input checksum mismatch for {file} row {j}')
            if compare:
                corrected.append(evaluation_input(x, meta, j, labels[i].item(), counts[i].item(), xyz_dir))
            images.append(x)
            maps.append(f.get_slice('saliency')[i:i+1])
    x = torch.cat(images)
    if x.shape[1:] != (3, 168, 168) or x.dtype != torch.float32 or not x.isfinite().all():
        raise ValueError('Expected finite float32 RGB inputs of shape [N,3,168,168]')
    if not ((counts[rows] > 0) & (counts[rows] <= 168**2)).all():
        raise ValueError('Invalid atom counts')
    valid = torch.arange(168**2) < counts[rows, None]
    pixels = x.flatten(2).transpose(1, 2)
    if pixels[~valid].count_nonzero():
        raise ValueError('Nonzero padding')
    xyz = pixels[valid]
    print('Verified input checksums, labels, atom counts and padding')
    print('Valid XYZ min/max', xyz.amin(0).tolist(), xyz.amax(0).tolist())
    print('Valid XYZ mean/std', xyz.mean(0).tolist(), xyz.std(0).tolist())
    return x, targets[rows], logits[rows], torch.cat(maps), valid, labels[rows], torch.cat(corrected) if compare else None


def trace(model, x, targets, detailed=False):
    """Observe the real forward pass before subsequent in-place ReLUs modify outputs."""
    first_constant = None

    def observe(name, value):
        nonlocal first_constant
        v = value.detach()
        spread = (v.amax(0) - v.amin(0)).amax().item()
        print(f'{name:38} {spread:12.4e} {v.mean():12.4e} {v.std(unbiased=False):12.4e} '
              f'{(v == 0).float().mean():9.2%}')
        if not v.isfinite().all():
            raise ValueError(f'Nonfinite activation at {name}')
        if spread == 0 and first_constant is None:
            first_constant = name

    print(f'{"Stage":38} {"Max range":>12} {"Mean":>12} {"Std":>12} {"Zero":>9}')
    observe('input', x)
    handles = []
    for name, module in model.named_modules():
        major = name.startswith('features.') and name.count('.') == 1
        if major or name in ('dropout', 'classifier') or (detailed and name.startswith('features.')):
            handles.append(module.register_forward_hook(
                lambda mod, args, output, key=name: observe(key, output)))
    try:
        x = x.detach().requires_grad_(True)
        logits = model(x)
        if targets is None:
            targets = logits.detach().argmax(1)
        gradient, = torch.autograd.grad(logits.gather(1, targets[:, None]).sum(), x)
    finally:
        for handle in handles:
            handle.remove()
    if first_constant:
        print('First observed stage with identical outputs across sampled frames:', first_constant)
    return logits.detach().cpu(), gradient.cpu()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('output/DCNN/test/saliency'))
    parser.add_argument('--shard', type=int, help='Shard index, default first available')
    parser.add_argument('--frames', type=int, default=8)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--detailed', action='store_true', help='Include nested DenseNet modules')
    parser.add_argument('--compare', action='store_true', help='Replay centered, unscaled evaluation inputs')
    parser.add_argument('--xyz-dir', type=Path, help='Use original XYZ shards for the comparison')
    args = parser.parse_args(argv)
    if args.xyz_dir and not args.compare:
        parser.error('--xyz-dir requires --compare')
    root = args.root
    shards = sorted((root / 'saliency_maps').glob('shard_*.safetensors'))
    if not shards or args.frames < 2:
        parser.error('Need saved saliency shards and --frames >= 2')
    selected = shards[0] if args.shard is None else root / 'saliency_maps' / f'shard_{args.shard:04d}.safetensors'
    if selected not in shards:
        parser.error(f'Missing {selected}')
    settings = json.loads((root / 'settings.json').read_text())
    provenance = settings['provenance']
    print('Run', provenance, 'device', args.device)
    if provenance['model'].lower() != 'dcnn' or settings['method'] != 'saliency':
        parser.error('Expected a DCNN saliency directory')
    report_saved(root, shards, selected)
    checkpoint = Path(provenance['checkpoint'])
    config = json.loads(checkpoint.with_name('training_config.json').read_text())
    for key in ('model_class', 'model_args', 'normalize', 'channel_stats', 'scramble', 'scramble_eval'):
        print(key, config.get(key))
    x, targets, saved, maps, valid, labels, corrected = read_inputs(
        selected, config, provenance['split'], args.frames, args.compare, args.xyz_dir)
    model = load_model(checkpoint, args.device)
    print('Model', type(model).__name__, 'training', model.training, 'targets', targets.tolist())
    for name, value in model.state_dict().items():
        if not value.isfinite().all() or (name.endswith('running_var') and (value < 0).any()):
            raise ValueError(f'Invalid checkpoint tensor {name}')
    logits, gradients = trace(model, x.to(args.device), targets.to(args.device), args.detailed)
    print('Replayed first logits', logits[0].tolist())
    for name, current, original in [('logits', logits, saved), ('saliency', gradients, maps)]:
        print(f'{name} replay vs saved max absolute difference={(current-original).abs().max():.6g}')
    for name, tensor in [('Saved saliency', maps), ('Replayed input gradients', gradients)]:
        values = tensor.flatten(2).masked_fill(~valid[:, None], 0)
        zero = (values == 0).flatten(1).all(1).sum().item()
        print(f'{name} valid coordinates: zero frames={zero}/{len(x)} max abs={values.abs().max():.6g} '
              f'nonfinite={(~values.isfinite()).sum()}')

    if args.compare:
        print('\nCheckpoint preprocessing from', args.xyz_dir or 'inverted RGB scaling (approximate XYZ)')
        print('Centered valid XYZ std', corrected.flatten(2).transpose(1, 2)[valid].std(0).tolist())
        # Preserve a fixed target if configured. Otherwise explain each new prediction.
        fixed = targets.to(args.device) if settings.get('target') is not None else None
        after = trace(model, corrected.to(args.device), fixed, args.detailed)
        report_comparison(labels, valid, (logits, gradients), after)
