"""Save trained maps and independent reset metrics per input shard. Aggregate separately."""

import argparse
import json
import re
from contextlib import ExitStack
from itertools import groupby, islice
from pathlib import Path

import torch

from src.interpretability import layer_randomization as ir
from src.interpretability.adebayo_metrics import METRIC_SETTINGS
from src.interpretability.results import _image_digest
from src.interpretability.rgb_baseline import BASELINE_METHODS, RGBBaseline, add_baseline_options
from src.interpretability.shard_results import ShardWriter
from src.interpretability.sanity_config import (
    DEFAULT_IG_BATCH_SIZE, DEFAULT_IG_STEPS, DEFAULT_PERTURBATIONS, DEFAULT_TARGET, METHODS,
)

ROOT = Path(__file__).resolve().parents[3]


def latest_checkpoint(models_dir):
    runs = sorted(
        p for p in models_dir.iterdir() if p.is_dir() and re.fullmatch(r'\d{8}-\d{6}', p.name)
    )
    if not runs:
        raise FileNotFoundError(f'No timestamped runs in {models_dir}')
    checkpoints = [p for p in runs[-1].glob('current_best_model*') if p.is_file()]
    if not checkpoints:
        raise FileNotFoundError(f'No current_best_model checkpoint in {runs[-1]}')
    return max(checkpoints, key=lambda p: p.stat().st_mtime)


def prepare_run(args):
    """Resolve the checkpoint, attribution baseline and layer selection."""
    checkpoint = args.checkpoint or latest_checkpoint(ROOT / 'output/models' / args.model.upper())
    model = ir.load_model(checkpoint, args.device)
    if type(model).__name__.lower() != args.model:
        raise ValueError('Checkpoint architecture does not match --model')

    sampler = None
    if BASELINE_METHODS.intersection(args.methods):
        sampler = RGBBaseline(args.rgb_histogram, args.baseline_seed, model)
    layers = args.layers or ir.default_layers(model)
    return checkpoint, model, sampler, layers


def load_shards(directory, split, *, start, end):
    """Select physical shard numbers before opening any image files."""
    if start is None and end is None:
        yield from ir.load_images(directory, split)
        return

    for shard in sorted(directory.rglob(f'{split}_shard_*_of_*')):
        if not shard.is_dir():
            continue
        index = int(shard.name.split('_')[2])
        if (start is None or index >= start) and (end is None or index < end):
            yield from ir.load_images(shard, split)


def write_shard(samples, roots, filename, args, model, sampler, layers):
    """Compute each reference and reset once, sharing the baseline across methods."""
    options = dict(methods=args.methods, steps=args.steps, perturbations=args.perturbations,
                   ig_batch_size=args.ig_batch_size)
    with ExitStack() as stack:
        for i, sample in enumerate(samples):
            if i == 0:
                writers = {m: ShardWriter(root, filename, m, layers, args.seed, sample, stack)
                           for m, root in roots.items()}
            x = sample['images'].to(args.device)
            if sampler:
                options['baseline'] = sampler.baseline(sample, x.device)
            trained = ir.explain(model, x, args.target, **options)
            rows = {m: [] for m in roots}
            for changed in ir.independent_resets(model, x, trained, layers, args.seed, **options):
                scores = ir.compare_explanations(trained, changed, sample['num_atoms'])
                for method, metrics in scores.items():
                    metrics.update(randomized_prediction=changed.prediction,
                                   randomized_target_logit=changed.target_logit)
                    if method == 'integrated_gradients':
                        metrics['ig_abs_delta'] = changed.maps['ig_convergence_delta'].abs().item()
                    rows[method].append(metrics)
                del changed
            digest = _image_digest(sample['images'])
            for method, writer in writers.items():
                writer.append(sample, trained, digest, rows[method])
        for writer in writers.values():
            writer.finish()
        return i + 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_baseline_options(parser)
    parser.add_argument('--model', choices=('scnn', 'dcnn'), required=True)
    parser.add_argument('--splits', nargs='+', choices=ir.SUPPORTED_SPLITS, default=['val'])
    parser.add_argument(
        '--limit', type=int, default=0, help='First N frames per split (default: %(default)s; 0: all)'
    )
    parser.add_argument('--image-dir', type=Path, default=ROOT / 'dataset/images')
    parser.add_argument(
        '--checkpoint', type=Path, help='Default: latest run for the selected model'
    )
    parser.add_argument(
        '--output-dir', type=Path, help='Model output root (default: output/SCNN or output/DCNN)'
    )
    parser.add_argument(
        '--layers', nargs='+', help='Explicit layer names override the model defaults'
    )
    parser.add_argument('--seed', type=int, default=ir.DEFAULT_SEED, help='One layer randomization seed')
    parser.add_argument('--steps', type=int, default=DEFAULT_IG_STEPS)
    parser.add_argument('--ig-batch-size', type=int, default=DEFAULT_IG_BATCH_SIZE)
    parser.add_argument('--perturbations', type=int, default=DEFAULT_PERTURBATIONS)
    parser.add_argument(
        '--target',
        type=int,
        default=DEFAULT_TARGET,
        help='Explain this class for every frame (default: each trained prediction)',
    )
    parser.add_argument('--device', default=ir.DEFAULT_DEVICE)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--shard-start', type=int, help='First physical shard (inclusive)')
    parser.add_argument('--shard-end', type=int, help='Stop before this physical shard')
    args = parser.parse_args(argv)
    args.methods = tuple(dict.fromkeys(args.methods))
    if args.limit < 0 or min(args.steps, args.ig_batch_size, args.perturbations) < 1:
        parser.error('Use a nonnegative limit and positive attribution batch sizes and steps')
    checkpoint, model, sampler, layers = prepare_run(args)
    ir.validate_layers(model, layers)
    torch.manual_seed(args.seed)
    output = args.output_dir or ROOT / 'output' / args.model.upper()
    print(f'Checkpoint: {checkpoint}\nOutput: {output}', flush=True)
    # A run owns each selected split/method directory. Leave sibling runs untouched.
    for split in args.splits:
        for method in args.methods:
            root = output / split / method
            if root.exists():
                raise FileExistsError(f'{root} already exists. Choose a new --output-dir.')

    for split in dict.fromkeys(args.splits):
        roots = {m: output / split / m for m in args.methods}
        for method, root in roots.items():
            uses_baseline = method in BASELINE_METHODS
            root.mkdir(parents=True)
            (root / 'saliency_maps').mkdir()
            (root / 'layer_randomization').mkdir()
            settings = dict(
                method=method, layers=layers, seed=args.seed, target=args.target, limit=args.limit,
                batchnorm='unchanged', initialization='independent layer reset',
                steps=args.steps, perturbations=args.perturbations, ig_batch_size=args.ig_batch_size,
                baseline='rgb_histogram' if uses_baseline else None,
                baseline_seed=sampler.seed if uses_baseline else None,
                rgb_histogram=str(sampler.path) if uses_baseline else None,
                metric_settings=METRIC_SETTINGS, occlusion_window=ir.OCCLUSION_WINDOW,
                provenance=dict(model=args.model, checkpoint=str(checkpoint.resolve()),
                                image_dir=str(args.image_dir.resolve()), split=split,
                                shard_start=args.shard_start, shard_end=args.shard_end))
            (root / 'settings.json').write_text(json.dumps(settings, indent=2))
        samples = load_shards(args.image_dir, split, start=args.shard_start, end=args.shard_end)
        selected = islice(samples, args.limit or None)
        counts = {}
        for source, frames in groupby(selected, key=lambda s: s['source_shard']):
            match = re.search(r'_shard_(\d+)', Path(source).name)
            index = int(match.group(1)) if match else len(counts)
            filename = f'shard_{index:04d}.safetensors'
            counts[filename] = write_shard(frames, roots, filename, args, model, sampler, layers)
            print(f'{split}: saved {filename} ({counts[filename]} frames)', flush=True)
        if not counts:
            raise ValueError(f'No {split} samples selected')
        completed = dict(shards=counts, samples=sum(counts.values()), limit=args.limit)
        for root in roots.values():
            (root / 'COMPLETED.json').write_text(json.dumps(completed, indent=2))
