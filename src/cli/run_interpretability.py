"""Saliency maps, independent layer checks, and mean/std summaries in one run.

Example: python3 -m src.cli.run_interpretability --model scnn --splits train val test
DCNN resets the stem, both convolutions in the first and earlier middle layers,
the final conv1 per block, and each transition convolution independently.
Use --layers to override the selection, for example --layers features.0 classifier.
"""

import argparse
import copy
import csv
import json
import math
import re
from datetime import datetime
from itertools import islice
from pathlib import Path

import torch

from src.interpretability import layer_randomization as ir
from src.interpretability.adebayo_metrics import METRIC_SETTINGS, METRICS
from src.interpretability.plot_sanity import plot_sanity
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
METRIC_FIELDS = (
    *SAMPLE_FIELDS,
    'layer',
    'seed',
    'method',
    'target',
    'trained_prediction',
    'randomized_prediction',
    'trained_target_logit',
    'randomized_target_logit',
    'ig_abs_delta',
    *METRICS,
)


def _write_csv(path, rows):
    """Write summary dictionaries as CSV."""
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save_summaries(output_dir, summary, per_seed):
    """Report pooled observations, individual seeds and equally weighted seed means."""
    rows = summary.rows()
    _write_csv(output_dir / 'summary.csv', rows)
    seed_rows, seed_summary = [], ir.MetricSummary()
    for seed, accumulator in per_seed.items():
        for row in accumulator.rows():
            seed_rows.append(dict(seed=seed, **row))
            seed_summary.add(
                row['layer'],
                row['method'],
                {row['metric']: row['mean'] if row['mean'] is not None else float('nan')},
            )
    _write_csv(output_dir / 'per_seed_summary.csv', seed_rows)
    _write_csv(output_dir / 'seed_means_summary.csv', seed_summary.rows())
    plot_sanity(output_dir / 'seed_means_summary.csv')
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
    seeds=DEFAULT_SEEDS,
    steps=DEFAULT_IG_STEPS,
    ig_batch_size=DEFAULT_IG_BATCH_SIZE,
    perturbations=DEFAULT_PERTURBATIONS,
    target=DEFAULT_TARGET,
    save_attributions=DEFAULT_SAVE_ATTRIBUTIONS,
    provenance=None,
    saliency_output_dir=None,
):
    """Compute each trained map once, then compare independent layer resets.

    summary.csv pools sample/seed pairs. per_seed_summary.csv averages samples
    per seed; seed_means_summary.csv reports mean/SD across those seed means.
    SD is descriptive: correlated MD frames are not independent observations.
    Optionally save reference maps/previews and randomized raw maps.
    """
    if layers is None:
        layers = ir.default_layers(model)
    layers, seeds = tuple(layers), tuple(seeds)
    ir.validate_layers(model, layers)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Choose at least one seed and avoid duplicate seeds')
    if min(steps, ig_batch_size, perturbations) < 1:
        raise ValueError('Steps and batch sizes must be positive')

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    settings = dict(
        layers=layers,
        seeds=seeds,
        methods=METHODS,
        target=target,
        steps=steps,
        ig_batch_size=ig_batch_size,
        perturbations=perturbations,
        baseline='zero',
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
    reference = copy.deepcopy(model).eval()
    device = next(reference.parameters()).device
    options = dict(steps=steps, perturbations=perturbations, ig_batch_size=ig_batch_size)
    summary = ir.MetricSummary()
    per_seed = {seed: ir.MetricSummary() for seed in seeds}
    count = 0

    with (output_dir / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        for sample_id, sample in enumerate(samples):
            x = sample['images'].to(device)
            print(f'Sample {sample_id}: trained reference', flush=True)
            original = ir.explain(reference, x, target, **options)
            name = f'sample_{sample_id:08d}'
            previews = saliency_output_dir / 'png' / name if saliency_output_dir else None
            if previews:
                torch.save(dict(sample, **original.payload()), saliency_output_dir / f'{name}.pt')
                ir.save_pngs(sample, original.maps, previews)
            if save_attributions:
                sample_dir = output_dir / name
                sample_dir.mkdir()
                torch.save(dict(sample, **original.payload()), sample_dir / 'trained.pt')

            comparisons = ir.independent_resets(reference, x, original, layers, seeds, **options)
            for layer, seed, changed in comparisons:
                if layer != 'original' and previews:
                    ir.save_pngs(
                        sample, changed.maps, previews / f'seed_{seed}' / layer, save_input=False
                    )
                if layer != 'original' and save_attributions:
                    torch.save(
                        dict(layer=layer, seed=seed, **changed.payload()),
                        sample_dir / f'{layer}_seed_{seed}.pt',
                    )

                scores = ir.compare_explanations(original, changed, sample['num_atoms'])
                for method, metrics in scores.items():
                    summary.add(layer, method, metrics)
                    per_seed[seed].add(layer, method, metrics)
                    row = _metric_row(
                        sample, sample_id, layer, seed, method, original, changed, metrics
                    )
                    writer.writerow(row)
                handle.flush()
                del changed

            if previews:
                for seed in seeds:
                    ir.save_comparisons(previews, layers, seed)
            count += 1
    if not count:
        raise ValueError('No samples; run is incomplete')
    rows = _save_summaries(output_dir, summary, per_seed)
    (output_dir / 'COMPLETED.json').write_text(
        json.dumps(
            dict(
                samples=count,
                randomized_models_per_sample=len(layers) * len(seeds),
                metric_rows=count * (len(layers) + 1) * len(seeds) * len(METHODS),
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


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('scnn', 'dcnn'), required=True)
    parser.add_argument('--splits', nargs='+', choices=ir.SUPPORTED_SPLITS, default=['train'])
    parser.add_argument(
        '--limit', type=int, default=3, help='First N frames per split (default: 3; 0: all)'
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
    parser.add_argument(
        '--save-attributions',
        action='store_true',
        default=DEFAULT_SAVE_ATTRIBUTIONS,
        help='Also save trained and randomized attribution tensors under sanity_checks',
    )
    parser.add_argument('--device', default=ir.DEFAULT_DEVICE)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit < 0:
        parser.error('--limit must be zero or positive')
    checkpoint = args.checkpoint or latest_checkpoint(ROOT / 'output/models' / args.model.upper())
    model = ir.load_model(checkpoint, args.device)
    if type(model).__name__.lower() != args.model:
        parser.error('Checkpoint architecture does not match --model')
    layers = args.layers or ir.default_layers(model)
    output = (
        args.output_dir
        or ROOT / 'output/interpretability' / f'{args.model}_{datetime.now():%Y%m%d-%H%M%S}'
    )
    output.mkdir(parents=True, exist_ok=False)
    print(f'Checkpoint: {checkpoint}\nOutput: {output}\nLayers: {len(layers)}', flush=True)
    torch.manual_seed(ir.DEFAULT_SEED)
    for split in dict.fromkeys(args.splits):
        print(f'{split}: saliency maps → layer checks → metric summaries', flush=True)
        samples = islice(ir.load_images(args.image_dir, split), args.limit or None)

        run_independent_randomization(
            model,
            samples,
            output / split / 'sanity_checks',
            layers=layers,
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
            ),
        )
    (output / 'COMPLETED.json').write_text(json.dumps(dict(splits=args.splits)))
    print(f'Completed pipeline: {output}', flush=True)


if __name__ == '__main__':
    main()
