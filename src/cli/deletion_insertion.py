"""Evaluate deletion and insertion on saved trained maps or preprocessed images."""

import argparse
import json
from datetime import datetime
from itertools import islice
from pathlib import Path

import torch
from safetensors import safe_open

from src.cli.run_interpretability import ROOT, SAMPLE_FIELDS
from src.cli.trained_maps import load_shards
from src.interpretability import layer_randomization as ir
from src.interpretability.deletion_insertion import STEPS, evaluate
from src.interpretability.results import save_rows
from src.interpretability.sanity_config import DEFAULT_IG_STEPS, METHODS


def training_mean(image_dir):
    """Average over training atoms, weighting each frame by its valid atom count."""
    total = torch.zeros(3, dtype=torch.float64)
    count = 0
    for sample in ir.load_images(image_dir, 'train'):
        n = sample['num_atoms']
        total += sample['images'].flatten(2)[0, :, :n].sum(1, dtype=torch.float64)
        count += n
    return (total / count).tolist()


def saved_samples(directory, methods):
    """Load the exact input saved by trained_maps, even if it was scrambled."""
    for path in sorted(directory.glob('sample_*.safetensors')):
        with safe_open(str(path), framework='pt', device='cpu') as f:
            sample = {key: json.loads(value) for key, value in f.metadata().items()}
            for key in ('label', 'num_atoms', 'source_index', 'index_in_file', 'normalize'):
                sample[key] = f.get_tensor(key).item()
            sample['images'] = f.get_tensor('images')
            maps = {}
            if f.get_tensor('target').item() == sample['label']:
                available = f.keys()
                maps = {name: f.get_tensor(name) for name in methods if name in available}
        yield sample, maps


def score_sample(model, sample, maps, methods, mean, args):
    image = sample['images'].to(args.device)
    target = sample['label']
    missing = [method for method in methods if method not in maps]
    explanation = ir.explain(
        model, image, target, methods=missing, steps=args.steps,
        ig_batch_size=args.ig_batch_size, perturbations=args.perturbations,
    )
    attributions = {name: maps[name] if name in maps else explanation.maps[name] for name in methods}
    scores = evaluate(model, image, attributions, target, sample['num_atoms'],
                      mean, args.batch_size)
    fields = {key: sample[key] for key in SAMPLE_FIELDS if key != 'sample_id'}
    prediction = explanation.prediction
    return [dict(**fields, target=target, prediction=prediction, method=name,
                 reused_map=name in maps, **scores[name]) for name in methods]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maps-dir', type=Path, help='Existing trained_maps run, e.g. RUN/val/saliency')
    parser.add_argument('--checkpoint', type=Path, help='Required unless inferred from --maps-dir')
    parser.add_argument('--image-dir', type=Path, help='Preprocessed image root, including train for raw inputs')
    parser.add_argument('--split', choices=ir.SUPPORTED_SPLITS, default='val', help='For image runs')
    parser.add_argument('--shard-start', type=int, help='First physical image shard (inclusive)')
    parser.add_argument('--shard-end', type=int, help='Stop before this image shard')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--limit', type=int, default=0, help='Number of frames (default: all)')
    parser.add_argument('--batch-size', type=int, default=32, help='Perturbed images per forward pass')
    parser.add_argument('--ig-batch-size', type=int, default=ir.DEFAULT_IG_BATCH_SIZE)
    parser.add_argument('--perturbations', type=int, default=ir.DEFAULT_PERTURBATIONS)
    parser.add_argument('--device', default=ir.DEFAULT_DEVICE)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    methods = tuple(dict.fromkeys(args.methods))

    args.steps = DEFAULT_IG_STEPS
    if args.maps_dir:
        if args.shard_start is not None or args.shard_end is not None:
            parser.error('Saved maps already follow the shard selection of their original run')
        settings = json.loads((args.maps_dir.parent / 'sanity_checks/settings.json').read_text())
        source = settings['provenance']
        checkpoint = Path(source['checkpoint'])
        if args.checkpoint and args.checkpoint.resolve() != checkpoint.resolve():
            parser.error('Use the checkpoint that generated the saved maps')
        args.checkpoint = checkpoint
        args.image_dir = args.image_dir or Path(source['image_dir'])
        args.split = source['split']
        args.steps = settings['steps']
        samples = saved_samples(args.maps_dir, methods)
    else:
        if not args.checkpoint:
            parser.error('Provide --checkpoint or --maps-dir')
        args.image_dir = args.image_dir or ROOT / 'dataset/images'
        images = load_shards(args.image_dir, args.split, start=args.shard_start, end=args.shard_end)
        samples = ((sample, {}) for sample in images)

    model = ir.load_model(args.checkpoint, args.device)
    config = json.loads(args.checkpoint.with_name('training_config.json').read_text())
    # Standardization already subtracts the training mean in prepare_sequence_batch.
    standardized = config.get('normalize', True) and config.get('channel_stats') is not None
    mean = [0., 0., 0.] if standardized else training_mean(args.image_dir)
    output = args.output_dir or ROOT / 'output/deletion_insertion' / f'{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    settings = dict(vars(args), methods=methods, baseline_mean=mean, curve_steps=STEPS,
                    target='ground_truth', replacement='valid_pixels')
    (output / 'settings.json').write_text(json.dumps(settings, indent=2, default=str))

    totals = {method: [0., 0.] for method in methods}
    count = 0
    for i, (sample, maps) in enumerate(islice(samples, args.limit or None)):
        if bool(sample['normalize']) != config.get('normalize', True):
            raise ValueError('Input normalization does not match the checkpoint')
        rows = score_sample(model, sample, maps, methods, mean, args)
        save_rows(output / f'sample_{i:08d}.safetensors', rows)
        for row in rows:
            total = totals[row['method']]
            total[0] += row['deletion_auc']
            total[1] += row['insertion_auc']
        count += 1

    if not count:
        raise ValueError('No samples selected')
    averages = []
    for method, (deletion, insertion) in totals.items():
        averages.append({'method': method, 'count': count, 'deletion_auc': deletion / count,
                         'insertion_auc': insertion / count})
        print(f'{method}: deletion={deletion/count:.5f}, insertion={insertion/count:.5f}')
    save_rows(output / 'summary.safetensors', averages)
    print(f'Saved results to {output}')


if __name__ == '__main__':
    main()
