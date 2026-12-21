"""Saliency maps, independent layer checks, and mean/std summaries in one run.

Example: python3 -m src.cli.run_interpretability --model scnn --splits train val test
DCNN resets the stem, both convolutions in the earlier middle layer of each
dense block, and each transition convolution independently.
Use --layers to override the selection, for example --layers features.0 classifier.
"""

import argparse
import copy
import json
import math
import re
from datetime import datetime
from itertools import islice
from pathlib import Path

import torch

from src.interpretability import layer_randomization as ir
from src.interpretability.adebayo_metrics import METRIC_SETTINGS
from src.interpretability.occlusion import HistogramOcclusion, add_occlusion_options
from src.interpretability.results import save_maps, save_rows
from src.interpretability.sanity_config import (
    DEFAULT_IG_BATCH_SIZE,
    DEFAULT_IG_STEPS,
    DEFAULT_PERTURBATIONS,
    DEFAULT_SAVE_ATTRIBUTIONS,
    DEFAULT_SEEDS,
    DEFAULT_TARGET,
    METHODS,
)
from src.models.DCNN import DCNN

ROOT = Path(__file__).resolve().parents[2]


SAMPLE_FIELDS = (
    'sample_id',
    'tensor_file',
    'index_in_file',
    'source_shard',
    'source_index',
    'split',
    'label',
    'num_atoms',
)


def _save_summaries(output_dir, summary, per_seed):
    """Report pooled observations, individual seeds and equally weighted seed means."""
    rows = summary.rows()
    save_rows(output_dir / 'summary.safetensors', rows)

    # Average within each seed first so each seed has equal weight in the final summary.
    seed_rows, seed_summary = [], ir.MetricSummary()
    for seed, accumulator in per_seed.items():
        for row in accumulator.rows():
            seed_rows.append(dict(seed=seed, **row))
            seed_summary.add(
                row['layer'],
                row['method'],
                {row['metric']: row['mean'] if row['mean'] is not None else float('nan')},
            )

    save_rows(output_dir / 'per_seed_summary.safetensors', seed_rows)
    save_rows(output_dir / 'seed_means_summary.safetensors', seed_summary.rows())
    return rows


def _metric_row(sample, sample_id, layer, seed, method, original, changed, metrics):
    """Keep provenance and predictions alongside each method's similarity scores."""
    row = {key: sample.get(key) for key in SAMPLE_FIELDS}
    row.update(
        sample_id=sample_id,
        layer=layer,
        seed=seed,
        method=method,
        target=original.target,
        trained_prediction=original.prediction,
        randomized_prediction=changed.prediction,
        trained_target_logit=original.target_logit,
        randomized_target_logit=changed.target_logit,
        ig_abs_delta=(
            float(changed.maps['ig_convergence_delta'].abs().mean())
            if method == 'integrated_gradients'
            else None
        ),
    )
    row.update({key: value if math.isfinite(value) else None for key, value in metrics.items()})
    return row


def run_independent_randomization(
    model,
    samples,
    output_dir,
    *,
    layers=None,
    methods=METHODS,
    seeds=DEFAULT_SEEDS,
    steps=DEFAULT_IG_STEPS,
    ig_batch_size=DEFAULT_IG_BATCH_SIZE,
    perturbations=DEFAULT_PERTURBATIONS,
    target=DEFAULT_TARGET,
    save_attributions=DEFAULT_SAVE_ATTRIBUTIONS,
    provenance=None,
    saliency_output_dir=None,
    occlusion=None,
):
    """Compute each trained map once, then compare independent layer resets.

    summary.safetensors pools sample/seed pairs. per_seed_summary.safetensors averages samples
    per seed; seed_means_summary.safetensors reports mean/SD across those seed means.
    SD is descriptive: correlated MD frames are not independent observations.
    Save raw maps and one score table per sample.
    """
    if layers is None:
        layers = ir.default_layers(model)
    layers, seeds = tuple(layers), tuple(seeds)
    ir.validate_layers(model, layers)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Choose at least one seed and avoid duplicate seeds')
    if min(steps, ig_batch_size, perturbations) < 1:
        raise ValueError('Steps and batch sizes must be positive')

    # Record the layer selection and metric settings before processing the first frame.
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    settings = dict(
        layers=layers,
        seeds=seeds,
        methods=methods,
        target=target,
        steps=steps,
        ig_batch_size=ig_batch_size,
        perturbations=perturbations,
        save_attributions=save_attributions,
        baseline='zero' if occlusion is None else 'histogram for occlusion, zero for IG',
        occlusion_histogram=str(occlusion.path) if occlusion else None,
        occlusion_seed=occlusion.seed if occlusion else None,
        initialization=(
            'DCNN: Kaiming normal convolutions, default linear weights, zero bias'
            if isinstance(model, DCNN)
            else 'SCNN: reset_parameters'
        ),
        batchnorm='unchanged',
        metric_settings=METRIC_SETTINGS,
        std_ddof=1,
        provenance=provenance,
        original_reference='Self-comparison repeated per seed; no randomization',
    )
    (output_dir / 'settings.json').write_text(json.dumps(settings, indent=2))

    if saliency_output_dir is not None:
        saliency_output_dir = Path(saliency_output_dir)
        saliency_output_dir.mkdir(parents=True, exist_ok=False)

    # Keep one trained reference for all independent resets.
    reference = copy.deepcopy(model).eval()
    device = next(reference.parameters()).device
    options = dict(methods=methods, steps=steps, perturbations=perturbations, ig_batch_size=ig_batch_size)

    summary = ir.MetricSummary()
    per_seed = {seed: ir.MetricSummary() for seed in seeds}
    count = 0

    for sample_id, sample in enumerate(samples):
        # Compute the trained explanation once per frame and reuse it across layers and seeds.
        x = sample['images'].to(device)
        print(f'Sample {sample_id}: trained reference', flush=True)
        # Hold the sampled positions fixed across all layer resets and seeds.
        if occlusion:
            options['occlusion_baseline'] = occlusion.baseline(sample, device)
        original = ir.explain(reference, x, target, **options)

        name = f'sample_{sample_id:08d}'
        sample_dir = output_dir / name
        sample_dir.mkdir()
        trained = (saliency_output_dir / f'{name}.safetensors' if saliency_output_dir
                   else sample_dir / 'trained.safetensors')
        save_maps(trained, original, **sample)
        rows = []

        # Score each reset immediately so the next one can reuse the memory.
        comparisons = ir.independent_resets(reference, x, original, layers, seeds, **options)
        for layer, seed, changed in comparisons:
            if layer != 'original' and save_attributions:
                save_maps(sample_dir / f'{layer}_seed_{seed}.safetensors',
                          changed, layer=layer, seed=seed)

            # Update both the pooled statistics and the statistics for this seed.
            scores = ir.compare_explanations(original, changed, sample['num_atoms'])
            for method, metrics in scores.items():
                summary.add(layer, method, metrics)
                per_seed[seed].add(layer, method, metrics)

                row = _metric_row(
                    sample, sample_id, layer, seed, method, original, changed, metrics
                )
                rows.append(row)
            del changed

        save_rows(sample_dir / 'metrics.safetensors', rows)
        count += 1

    if not count:
        raise ValueError('No samples; run is incomplete')

    rows = _save_summaries(output_dir, summary, per_seed)
    (output_dir / 'COMPLETED.json').write_text(
        json.dumps(
            dict(
                samples=count,
                randomized_models_per_sample=len(layers) * len(seeds),
                metric_rows=count * (len(layers) + 1) * len(seeds) * len(methods),
            )
        )
    )
    return rows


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


def common_parser(description, *, split, limit):
    parser = argparse.ArgumentParser(description=description)
    parser.set_defaults(methods=METHODS)
    add_occlusion_options(parser)
    parser.add_argument('--model', choices=('scnn', 'dcnn'), required=True)
    parser.add_argument('--splits', nargs='+', choices=ir.SUPPORTED_SPLITS, default=[split])
    parser.add_argument(
        '--limit', type=int, default=limit, help='First N frames per split (default: %(default)s; 0: all)'
    )
    parser.add_argument('--image-dir', type=Path, default=ROOT / 'dataset/images')
    parser.add_argument(
        '--checkpoint', type=Path, help='Default: latest run for the selected model'
    )
    parser.add_argument(
        '--output-dir', type=Path, help='Must be new; default: timestamped output directory'
    )
    parser.add_argument(
        '--layers', nargs='+', help='Explicit layer names override the model defaults'
    )
    parser.add_argument('--seeds', nargs='+', type=int, default=DEFAULT_SEEDS)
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
    return parser


def build_parser():
    parser = common_parser(__doc__, split='train', limit=3)
    parser.add_argument(
        '--save-attributions',
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_SAVE_ATTRIBUTIONS,
        help='Save randomized maps (enabled by default)',
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit < 0:
        parser.error('--limit must be zero or positive')
    run_pipeline(args, ir.load_images)


def run_pipeline(args, load_samples):
    """Stream each split through the same reference and independent reset loop."""
    checkpoint = args.checkpoint or latest_checkpoint(ROOT / 'output/models' / args.model.upper())
    model = ir.load_model(checkpoint, args.device)
    if type(model).__name__.lower() != args.model:
        raise ValueError('Checkpoint architecture does not match --model')

    occlusion = None
    if args.occlusion_histogram and 'occlusion' in args.methods:
        occlusion = HistogramOcclusion(args.occlusion_histogram, args.occlusion_seed, model)
    layers = args.layers or ir.default_layers(model)
    output = (
        args.output_dir
        or ROOT / 'output/interpretability' / f'{args.model}_{datetime.now():%Y%m%d-%H%M%S-%f}'
    )
    output.mkdir(parents=True, exist_ok=False)
    print(f'Checkpoint: {checkpoint}\nOutput: {output}\nLayers: {len(layers)}', flush=True)
    torch.manual_seed(ir.DEFAULT_SEED)

    # Keep each split's reference maps and similarity summaries separate.
    for split in dict.fromkeys(args.splits):
        print(f'{split}: saliency maps → layer checks → metric summaries', flush=True)
        samples = islice(load_samples(args.image_dir, split), args.limit or None)

        run_independent_randomization(
            model,
            samples,
            output / split / 'sanity_checks',
            layers=layers,
            occlusion=occlusion,
            methods=args.methods,
            seeds=args.seeds,
            steps=args.steps,
            ig_batch_size=args.ig_batch_size,
            perturbations=args.perturbations,
            target=args.target,
            save_attributions=args.save_attributions,
            saliency_output_dir=output / split / 'saliency',
            provenance=dict(
                model=args.model,
                checkpoint=str(checkpoint.resolve()),
                image_dir=str(args.image_dir.resolve()),
                split=split,
                limit=args.limit,
                shard_start=getattr(args, "shard_start", None),
                shard_end=getattr(args, "shard_end", None),
            ),
        )
    (output / 'COMPLETED.json').write_text(json.dumps(dict(splits=args.splits)))
    print(f'Completed pipeline: {output}', flush=True)


if __name__ == '__main__':
    main()
