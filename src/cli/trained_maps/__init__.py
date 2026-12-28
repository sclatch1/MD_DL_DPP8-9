"""Save trained maps and independent reset metrics per input shard. Aggregate separately."""

import argparse
import json
import re
import time
from contextlib import ExitStack, contextmanager
from itertools import batched, groupby, islice
from pathlib import Path

import torch

from src.interpretability import layer_randomization as ir
from src.interpretability.adebayo_metrics import METRIC_SETTINGS
from src.interpretability.results import _image_digest
from src.interpretability.rise import RiseMasks
from src.interpretability.rgb_baseline import BASELINE_METHODS, RGBBaseline, add_baseline_options
from src.interpretability.shard_results import ShardWriter
from src.interpretability.sanity_config import (
    DEFAULT_IG_BATCH_SIZE, DEFAULT_IG_STEPS, DEFAULT_PERTURBATIONS, DEFAULT_TARGET, METHODS, RISE_SETTINGS,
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


def write_shard(samples, roots, filename, args, model, sampler, resets):
    """Run each model on the batch, then write results in input order."""
    options = dict(methods=args.methods, steps=args.steps, perturbations=args.perturbations,
                   ig_batch_size=args.ig_batch_size)
    count = 0
    with ExitStack() as stack:
        for batch in batched(samples, args.batch_size):
            if count == 0:
                writers = {m: ShardWriter(root, filename, m, list(resets), args.seed, batch[0], stack)
                           for m, root in roots.items()}
            x = torch.cat([sample['images'] for sample in batch]).to(args.device)
            if sampler:
                options['baseline'] = sampler.baseline(batch[0], x.device)

            if 'rise' in args.methods:
                options['rise_masks'] = RiseMasks(batch[0], x.device)

            if args.methods == ('saliency',):
                trained = ir.explain_saliency_batch(model, x, args.target)
            else:
                trained = [ir.explain(model, x, args.target, **options)]
            targets = [reference.target for reference in trained]
            rows = [{m: [] for m in roots} for _ in batch]

            # Compare one layer at a time so reset maps never accumulate.
            for reset in resets.values():
                if args.methods == ('saliency',):
                    changed = ir.explain_saliency_batch(reset, x, targets)
                else:
                    changed = [ir.explain(reset, x, targets[0], **options)]
                for i, result in enumerate(changed):
                    scores = ir.compare_explanations(trained[i], result, batch[i]['num_atoms'])
                    for method, metrics in scores.items():
                        metrics.update(randomized_prediction=result.prediction,
                                       randomized_target_logit=result.target_logit)
                        if method == 'integrated_gradients':
                            metrics['ig_abs_delta'] = result.maps['ig_convergence_delta'].abs().item()
                        rows[i][method].append(metrics)
                del changed, result

            for sample, reference, scores in zip(batch, trained, rows, strict=True):
                digest = _image_digest(sample['images'])
                for method, writer in writers.items():
                    writer.append(sample, reference, digest, scores[method])
            count += len(batch)
        for writer in writers.values():
            writer.finish()
    return count


@contextmanager
def reservation_lock(root):
    """Serialise only the settings check and reservation, using atomic mkdir."""
    root.parent.mkdir(parents=True, exist_ok=True)
    lock = root.with_name(f'.{root.name}.lock')
    deadline = time.monotonic() + 30
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f'Could not reserve {root}. Check for an active job or stale {lock}')
            time.sleep(0.1)
    try:
        yield
    finally:
        lock.rmdir()


def reserve_outputs(jobs, start, end):
    """Check all destinations before claiming any. Range settings persist after exit."""
    shared = start is not None and end is not None
    suffix = f'_{start:04d}_{end:04d}' if shared else ''
    with ExitStack() as stack:
        # Stable lock order also covers commands selecting several splits or methods.
        for root in sorted(jobs):
            stack.enter_context(reservation_lock(root))

        common = {}
        for root, settings in jobs.items():
            protocol = dict(settings)
            if shared:
                protocol['shared_ranges'] = True
                protocol['provenance'] = {k: v for k, v in settings['provenance'].items()
                                          if k not in ('shard_start', 'shard_end')}
            common[root] = json.dumps(protocol, indent=2)
            if not root.exists():
                continue
            config = root / 'settings.json'
            if not shared or not config.is_file():
                raise FileExistsError(f'{root} already exists. Choose a new --output-dir.')
            if json.loads(config.read_text()) != json.loads(common[root]):
                raise FileExistsError(f'Incompatible settings in {root}. Choose a new --output-dir.')
            for path in root.glob('settings_*_*.json'):
                previous = json.loads(path.read_text())['provenance']
                if start < previous['shard_end'] and previous['shard_start'] < end:
                    raise FileExistsError(f'Shard range [{start}, {end}) overlaps {path}')
            for folder in ('saliency_maps', 'layer_randomization'):
                for path in (root / folder).glob('shard_*.safetensors'):
                    if start <= int(path.stem.split('_')[1]) < end:
                        raise FileExistsError(f'Existing shard: {path}')
            if (root / f'COMPLETED{suffix}.json').exists():
                raise FileExistsError(f'Range already completed in {root}')

        for root, settings in jobs.items():
            if not root.exists():
                root.mkdir()
                (root / 'saliency_maps').mkdir()
                (root / 'layer_randomization').mkdir()
                (root / 'settings.json').write_text(common[root])
            if shared:
                with (root / f'settings{suffix}.json').open('x') as file:
                    json.dump(settings, file, indent=2)
    return suffix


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
    parser.add_argument('--batch-size', type=int,
                        help='Frames per Saliency-only batch (default 64, other runs use 1)')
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
    if args.batch_size is None:
        args.batch_size = 64 if args.methods == ('saliency',) else 1
    if args.batch_size < 1 or (args.batch_size != 1 and args.methods != ('saliency',)):
        parser.error('Use a positive --batch-size. Batches above 1 require --methods saliency alone.')
    if args.limit < 0 or min(args.steps, args.ig_batch_size, args.perturbations) < 1:
        parser.error('Use a nonnegative limit and positive attribution batch sizes and steps')
    if args.shard_start is not None and args.shard_start < 0:
        parser.error('--shard-start must be nonnegative')
    if args.shard_end is not None and args.shard_end <= (args.shard_start or 0):
        parser.error('--shard-end must be greater than the first shard')
    checkpoint, model, sampler, layers = prepare_run(args)
    ir.validate_layers(model, layers)
    torch.manual_seed(args.seed)
    output = args.output_dir or ROOT / 'output' / args.model.upper()
    print(f'Checkpoint: {checkpoint}\nOutput: {output}', flush=True)
    splits = dict.fromkeys(args.splits)
    jobs = {}
    for split in splits:
        for method in args.methods:
            uses_baseline = method in BASELINE_METHODS
            jobs[output / split / method] = dict(
                method=method, layers=layers, seed=args.seed, target=args.target, limit=args.limit,
                batchnorm='unchanged', initialization='independent layer reset',
                batch_size=args.batch_size, steps=args.steps, perturbations=args.perturbations,
                ig_batch_size=args.ig_batch_size,
                baseline='rgb_histogram' if uses_baseline else None,
                baseline_seed=sampler.seed if uses_baseline else None,
                rgb_histogram=str(sampler.path) if uses_baseline else None,
                metric_settings=METRIC_SETTINGS, rise=RISE_SETTINGS if method == 'rise' else None,
                provenance=dict(model=args.model, checkpoint=str(checkpoint.resolve()),
                                image_dir=str(args.image_dir.resolve()), split=split,
                                shard_start=args.shard_start, shard_end=args.shard_end))

    suffix = reserve_outputs(jobs, args.shard_start, args.shard_end)
    # Each layer has a fixed seed and starts from the same trained checkpoint.
    resets = {layer: ir.randomize_layer(model, layer, args.seed) for layer in layers}
    for split in splits:
        roots = {m: output / split / m for m in args.methods}
        samples = load_shards(args.image_dir, split, start=args.shard_start, end=args.shard_end)
        selected = islice(samples, args.limit or None)
        counts = {}
        for source, frames in groupby(selected, key=lambda s: s['source_shard']):
            match = re.search(r'_shard_(\d+)', Path(source).name)
            if suffix and (not match or not args.shard_start <= int(match.group(1)) < args.shard_end):
                raise ValueError(f'Source shard outside reserved range: {source}')
            index = int(match.group(1)) if match else len(counts)
            filename = f'shard_{index:04d}.safetensors'
            counts[filename] = write_shard(frames, roots, filename, args, model, sampler, resets)
            print(f'{split}: saved {filename} ({counts[filename]} frames)', flush=True)
        if not counts:
            raise ValueError(f'No {split} samples selected')
        if suffix and not args.limit and len(counts) != args.shard_end - args.shard_start:
            raise ValueError(f'Missing input shards for {split} range {suffix}')
        completed = dict(shards=counts, samples=sum(counts.values()), limit=args.limit)
        for root in roots.values():
            marker = root / f'COMPLETED{suffix}.json'
            pending = marker.with_suffix('.part')
            pending.write_text(json.dumps(completed, indent=2))
            pending.replace(marker)
