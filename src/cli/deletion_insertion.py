"""Evaluate deletion and insertion on saved trained maps or preprocessed images."""

import argparse
import hashlib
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

    # Flatten the grid to [XYZ, pixels] and exclude the padded tail of each frame.
    for sample in ir.load_images(image_dir, 'train'):
        n = sample['num_atoms']
        total += sample['images'].flatten(2)[0, :, :n].sum(1, dtype=torch.float64)
        count += n

    # Divide by the total number of atoms so every atom has equal weight.
    return (total / count).tolist()


def saved_samples(directory, methods):
    """Load the exact input saved by trained_maps, even if it was scrambled."""
    for path in sorted(directory.glob('sample_*.safetensors')):
        with safe_open(str(path), framework='pt', device='cpu') as f:
            # Restore the exact input pose and the frame identifiers saved with the map.
            sample = {key: json.loads(value) for key, value in f.metadata().items()}
            for key in ('label', 'num_atoms', 'source_index', 'index_in_file', 'normalize'):
                sample[key] = f.get_tensor(key).item()
            sample['images'] = f.get_tensor('images')

            # A saved map may explain a misclassification. Recompute it for the true
            # class below if the original target differs from the frame label.
            maps = {}
            if f.get_tensor('target').item() == sample['label']:
                available = f.keys()
                maps = {name: f.get_tensor(name) for name in methods if name in available}

        yield sample, maps


def frame_seed(sample, seed):
    """Keep the same permutation when a run is split across jobs."""
    # The source index stays fixed even when a job processes only part of the split.
    key = f"{seed}:{sample['source_shard']}:{sample['source_index']}"
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), 'big')


def score_sample(model, sample, maps, methods, mean, args):
    # Step 1: Fix the target to the ground truth, even when the model predicts another class.
    image = sample['images'].to(args.device)
    target = sample['label']

    # Step 2: Reuse matching maps and compute the missing ones. Random needs only an order.
    missing = [method for method in methods if method != 'random' and method not in maps]
    explanation = ir.explain(
        model, image, target, methods=missing, steps=args.steps,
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
    parser.add_argument('--image-dir', type=Path, help='Preprocessed image root, including train for raw inputs')
    parser.add_argument('--split', choices=ir.SUPPORTED_SPLITS, default='val', help='For image runs')
    parser.add_argument('--shard-start', type=int, help='First physical image shard (inclusive)')
    parser.add_argument('--shard-end', type=int, help='Stop before this image shard')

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

    args = parser.parse_args(argv)
    methods = tuple(dict.fromkeys(args.methods))

    # Step 1: Select frames and recover the checkpoint that produced any saved maps.
    # args.steps controls IG integration. STEPS controls the perturbation curves.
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
        samples = saved_samples(args.maps_dir, [name for name in methods if name != 'random'])
    else:
        if not args.checkpoint:
            parser.error('Provide --checkpoint or --maps-dir')

        # With image files we start without maps and generate them as each frame arrives.
        args.image_dir = args.image_dir or ROOT / 'dataset/images'
        images = load_shards(args.image_dir, args.split, start=args.shard_start, end=args.shard_end)
        samples = ((sample, {}) for sample in images)

    # Step 2: Express the training mean in the same coordinate system as the inputs.
    model = ir.load_model(args.checkpoint, args.device)
    config = json.loads(args.checkpoint.with_name('training_config.json').read_text())

    # Standardization maps the training mean to zero. Otherwise measure it on training atoms.
    standardized = config.get('normalize', True) and config.get('channel_stats') is not None
    mean = [0., 0., 0.] if standardized else training_mean(args.image_dir)

    # Step 3: Record the protocol before writing the first result.
    output = args.output_dir or ROOT / 'output/deletion_insertion' / f'{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)

    settings = dict(vars(args), model=type(model).__name__, methods=methods, baseline_mean=mean, curve_steps=STEPS,
                    target='ground_truth', replacement='valid_pixels')
    (output / 'settings.json').write_text(json.dumps(settings, indent=2, default=str))

    # Step 4: Stream frames in file order. A limit selects the first frames without shuffling.
    totals = {method: [0., 0.] for method in methods}
    count = 0

    for i, (sample, maps) in enumerate(islice(samples, args.limit or None)):
        if bool(sample['normalize']) != config.get('normalize', True):
            raise ValueError('Input normalization does not match the checkpoint')

        rows = score_sample(model, sample, maps, methods, mean, args)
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
