"""Evaluate deletion and insertion on raw coordinate shards or saved attribution maps."""

import argparse
import hashlib
import json
import math
import os
from datetime import datetime
from itertools import islice
from pathlib import Path

import torch
from dotenv import dotenv_values
from safetensors import safe_open

from src.cli.run_interpretability import ROOT, SAMPLE_FIELDS
from src.interpretability import layer_randomization as ir
from src.interpretability.deletion_insertion import STEPS, evaluate
from src.interpretability.rgb_baseline import BASELINE_METHODS, RGBBaseline, add_baseline_options, frame_seed
from src.interpretability.results import load_map_image, save_rows
from src.interpretability.sanity_config import DEFAULT_IG_STEPS, METHODS
from src.training.batch_preprocessing import (
    REFERENCE_TRANSLATION_RADIUS, compute_training_channel_stats, generate_shard_scramble_targets,
    pack_xyz_as_image, prepare_sequence_batch,
)


def shard_targets(filename, count, config):
    """Use reproducible poses for older runs that resampled translations during training."""
    targets = generate_shard_scramble_targets(filename, count)
    if 'global_radius' in config and config.get('channel_stats') is None:
        # The original radius scaler used a ±70 Å cube. The subsequent version
        # with configurable evaluation scrambling sampled a 45 Å ball instead.
        if 'scramble_eval' in config:
            targets[:, 3:] *= 45 / REFERENCE_TRANSLATION_RADIUS
        else:
            digest = hashlib.sha256(filename.encode()).digest()
            generator = torch.Generator().manual_seed(int.from_bytes(digest[8:16], 'little'))
            targets[:, 3:] = (2 * torch.rand(count, 3, generator=generator) - 1) * (70 / REFERENCE_TRANSLATION_RADIUS)
    return targets


def coordinate_batches(directory, split, config, start=None, end=None):
    """Stream raw shards in file order, selecting physical shard IDs in [start, end)."""
    files = sorted(directory.rglob(f'{split}_shard_*_of_*.safetensors'))
    if not files:
        raise FileNotFoundError(f'No raw {split} shards in {directory}. Check --input-dir or SAFETENSOR_DIR.')

    for path in files:
        shard = int(path.name.split('_')[2])
        if (start is not None and shard < start) or (end is not None and shard >= end):
            continue

        with safe_open(str(path), framework='pt', device='cpu') as f:
            count = f.get_slice('data').get_shape()[0]
            # Generate targets for the whole shard so each pose matches training,
            # regardless of the frame limit or how jobs are split.
            transforms = shard_targets(path.name, count, config)
            for offset in range(0, count, 32):
                rows = slice(offset, offset + 32)
                batch = {key: f.get_slice(key)[rows] for key in ('data', 'labels', 'num_atoms')}
                batch['transforms'] = transforms[rows]
                yield path, offset, batch


def preprocessing(config, split):
    """Match the checkpoint's training or evaluation scrambling policy."""
    # Before scramble_eval was introduced, validation and test were always centered only.
    scramble = config['scramble'] if split == 'train' else config.get('scramble_eval', False)
    return dict(scramble=scramble)


def radius_scale(coords, radius):
    # Historical isotropic scaling reserved 70 Å on each axis for translation.
    return (coords / (radius + 70.) + 1.) * 0.5


def raw_samples(args, config):
    """Prepare images in memory and keep original shard indices for random rankings."""
    normalize = config.get('normalize', True)
    stats = config.get('channel_stats') if normalize else None
    options = preprocessing(config, args.split)
    batches = coordinate_batches(args.input_dir, args.split, config, args.shard_start, args.shard_end)
    for path, offset, batch in batches:
        coords, labels = prepare_sequence_batch(batch, device='cpu', channel_stats=stats, **options)
        if normalize and stats is None:
            coords = radius_scale(coords, config['global_radius'])
        # Packing zeros the padded tail after the affine offset.
        images = pack_xyz_as_image(coords, batch['num_atoms'])
        for i, image in enumerate(images):
            n = int(batch['num_atoms'][i])
            if not 0 < n <= image[0].numel() or not torch.isfinite(image).all():
                raise ValueError(f'Invalid atom count or coordinates in {path} at row {offset + i}')
            sample = dict(images=image.unsqueeze(0), normalize=normalize, label=int(labels[i]),
                          num_atoms=n, split=args.split, tensor_file=str(path.resolve()),
                          index_in_file=offset + i, source_shard=str(path.relative_to(args.input_dir)),
                          source_index=offset + i)
            yield sample, {}


def training_mean(directory, config):
    """Fit the unstandardized baseline on all training atoms, excluding padding."""
    batches = (batch for _, _, batch in coordinate_batches(directory, 'train', config))
    return compute_training_channel_stats(batches, 'cpu', **preprocessing(config, 'train'))['mean']


def saved_samples(directory, methods):
    """Load the exact input saved by trained_maps, even if it was scrambled."""
    for path in sorted(directory.glob('sample_*.safetensors')):
        with safe_open(str(path), framework='pt', device='cpu') as f:
            # Restore the exact input pose and the frame identifiers saved with the map.
            sample = {key: json.loads(value) for key, value in f.metadata().items()}
            for key in ('label', 'num_atoms', 'source_index', 'index_in_file', 'normalize'):
                sample[key] = f.get_tensor(key).item()
            sample['images'] = load_map_image(f)

            # A saved map may explain a misclassification. Recompute it for the true
            # class below if the original target differs from the frame label.
            maps = {}
            if f.get_tensor('target').item() == sample['label']:
                available = f.keys()
                maps = {name: f.get_tensor(name) for name in methods if name in available}

        yield sample, maps


def score_sample(model, sample, maps, methods, mean, args, sampler=None):
    # Step 1: Fix the target to the ground truth, even when the model predicts another class.
    image = sample['images'].to(args.device)
    target = sample['label']

    # Step 2: Reuse matching maps and compute the missing ones. Random needs only an order.
    missing = [method for method in methods if method != 'random' and method not in maps]
    baseline = sampler.baseline(sample, image.device) if BASELINE_METHODS.intersection(missing) else None
    explanation = ir.explain(
        model, image, target, methods=missing, steps=args.steps,
        baseline=baseline,
        ig_batch_size=args.ig_batch_size, perturbations=args.perturbations,
    )
    attributions = {**maps, **{name: explanation.maps[name] for name in missing}}

    # Step 3: Score all rankings against the same input and training mean.
    seed = frame_seed(sample, args.random_seed) if 'random' in methods else None
    scores = evaluate(model, image, attributions, target, sample['num_atoms'],
                      mean, args.batch_size, random_seed=seed)

    # Step 4: Keep one row per method so we can pair scores by source frame.
    fields = {key: sample[key] for key in SAMPLE_FIELDS if key != 'sample_id'}
    prediction = explanation.prediction
    return [dict(**fields, target=target, prediction=prediction, method=name,
                 reused_map=name in maps, **scores[name]) for name in methods]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)

    # Input source and frame selection.
    parser.add_argument('--maps-dir', type=Path, help='Existing trained_maps run, e.g. RUN/val/saliency')
    parser.add_argument('--checkpoint', type=Path, help='Required unless inferred from --maps-dir')
    parser.add_argument('--input-dir', type=Path,
                        help='Raw coordinate shards (default: SAFETENSOR_DIR or dataset/safetensors)')
    parser.add_argument('--split', choices=ir.SUPPORTED_SPLITS, default='val', help='For raw coordinate runs')
    parser.add_argument('--shard-start', type=int, help='First physical coordinate shard (inclusive)')
    parser.add_argument('--shard-end', type=int, help='Stop before this coordinate shard')

    # Attribution methods and optional random ranking.
    parser.add_argument('--methods', nargs='+', choices=(*METHODS, 'random'), default=METHODS,
                        help='Include random to evaluate one shuffled atom ranking per frame')
    parser.add_argument('--random-seed', type=int, default=42, help='Seed for the random ranking')

    # The frame limit and the batch sizes inside each frame are independent.
    parser.add_argument('--limit', type=int, default=0, help='Number of frames (default: all)')
    parser.add_argument('--batch-size', type=int, default=32, help='Perturbed images per forward pass')
    parser.add_argument('--ig-batch-size', type=int, default=ir.DEFAULT_IG_BATCH_SIZE)
    parser.add_argument('--perturbations', type=int, default=ir.DEFAULT_PERTURBATIONS)
    parser.add_argument('--device', default=ir.DEFAULT_DEVICE)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--plot', action='store_true', help='Save a deletion/insertion PNG per method')

    add_baseline_options(parser)
    parser.set_defaults(baseline_seed=None)
    args = parser.parse_args(argv)
    methods = tuple(dict.fromkeys(args.methods))

    # Step 1: Select frames and recover the checkpoint that produced any saved maps.
    # args.steps controls IG integration. STEPS controls the perturbation curves.
    args.steps = DEFAULT_IG_STEPS
    if args.maps_dir:
        if args.shard_start is not None or args.shard_end is not None:
            parser.error('Saved maps already follow the shard selection of their original run')

        settings = json.loads((args.maps_dir.parent / 'sanity_checks/settings.json').read_text())
        # Older runs used zero IG even when their occlusion maps used a histogram.
        # Recompute any maps whose baseline differs from the requested protocol.
        reusable = set(methods) - {'random'}
        saved_path = settings.get('rgb_histogram') or settings.get('occlusion_histogram')
        saved_seed = settings.get('baseline_seed') if settings.get('rgb_histogram') else settings.get('occlusion_seed')
        if args.rgb_histogram or args.baseline_seed is not None:
            reusable -= BASELINE_METHODS
            args.rgb_histogram = args.rgb_histogram or saved_path
        else:
            args.rgb_histogram = saved_path
            if settings.get('baseline') != 'rgb_histogram':
                reusable.discard('integrated_gradients')
                if not saved_path:
                    reusable.discard('occlusion')
        if args.baseline_seed is None:
            args.baseline_seed = saved_seed
        source = settings['provenance']
        checkpoint = Path(source['checkpoint'])
        if args.checkpoint and args.checkpoint.resolve() != checkpoint.resolve():
            parser.error('Use the checkpoint that generated the saved maps')

        args.checkpoint = checkpoint
        args.split = source['split']
        args.steps = settings['steps']
        samples = saved_samples(args.maps_dir, reusable)
    elif not args.checkpoint:
        parser.error('Provide --checkpoint or --maps-dir')

    # Step 2: Deletion/insertion curves use the training mean. Otherwise we need raw
    # training shards even when evaluating previously saved maps.
    config = json.loads(args.checkpoint.with_name('training_config.json').read_text())
    normalize = config.get('normalize', True)
    if config.get('legacy_rgb_normalization'):
        parser.error('This checkpoint uses legacy per-frame min-max RGB normalization, which is unsupported.')
    scaling = 'none'
    if normalize:
        radius = config.get('global_radius')
        if config.get('channel_stats') is not None:
            scaling = 'channel_stats'
        elif radius is not None and math.isfinite(radius) and radius > 0:
            scaling = 'global_radius'
        else:
            parser.error(f"{args.checkpoint.parent}/training_config.json has neither training channel_stats "
                         "nor a positive global_radius. Restore the original fitted config for this checkpoint.")

    if not args.input_dir and (not args.maps_dir or scaling != 'channel_stats'):
        directory = os.getenv('SAFETENSOR_DIR') or dotenv_values(ROOT / '.env').get('SAFETENSOR_DIR')
        args.input_dir = Path(directory) if directory else ROOT / 'dataset/safetensors'

    if not args.maps_dir:
        samples = raw_samples(args, config)
    if scaling == 'channel_stats':
        mean = [0., 0., 0.]
    elif scaling == 'global_radius':
        # The training centroid is zero before scaling unless translation was enabled.
        print(f"Using global_radius={radius}, scramble_eval={config.get('scramble_eval', False)}")
        center = training_mean(args.input_dir, config) if config['scramble'] else [0.] * 3
        mean = [radius_scale(value, radius) for value in center]
    else:
        mean = training_mean(args.input_dir, config)
    model = ir.load_model(args.checkpoint, args.device)

    sampler = None
    if BASELINE_METHODS.intersection(methods):
        if scaling != 'channel_stats':
            parser.error('RGB histogram attribution requires standardized coordinates')
        if args.baseline_seed is None:
            args.baseline_seed = ir.DEFAULT_SEED
        sampler = RGBBaseline(args.rgb_histogram, args.baseline_seed, model)
        args.rgb_histogram = sampler.path

    # Step 3: Record the protocol before writing the first result.
    output = args.output_dir or ROOT / 'output/deletion_insertion' / f'{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)

    settings = dict(vars(args), model=type(model).__name__, methods=methods, baseline_mean=mean, curve_steps=STEPS,
                    scaling=scaling, target='ground_truth', replacement='valid_pixels')
    (output / 'settings.json').write_text(json.dumps(settings, indent=2, default=str))

    # Step 4: Stream frames in file order. A limit selects the first frames without shuffling.
    totals = {method: [0., 0.] for method in methods}
    count = 0

    for i, (sample, maps) in enumerate(islice(samples, args.limit or None)):
        if bool(sample['normalize']) != config.get('normalize', True):
            raise ValueError('Input normalization does not match the checkpoint')

        rows = score_sample(model, sample, maps, methods, mean, args, sampler)
        save_rows(output / f'sample_{i:08d}.safetensors', rows)

        # The curves are on disk. Only the two AUC sums per method need to persist.
        for row in rows:
            total = totals[row['method']]
            total[0] += row['deletion_auc']
            total[1] += row['insertion_auc']
        count += 1

    if not count:
        raise ValueError('No samples selected')

    # Step 5: Average each method over frames, giving every frame equal weight.
    averages = []
    for method, (deletion, insertion) in totals.items():
        averages.append({'method': method, 'count': count, 'deletion_auc': deletion / count,
                         'insertion_auc': insertion / count})
        print(f'{method}: deletion={deletion/count:.5f}, insertion={insertion/count:.5f}')

    save_rows(output / 'summary.safetensors', averages)
    print(f'Saved results to {output}')

    if args.plot:
        from src.interpretability.plot_deletion_insertion import plot_deletion_insertion

        plot_deletion_insertion(output)


if __name__ == '__main__':
    main()
