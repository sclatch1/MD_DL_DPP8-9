"""Tune IG steps and internal batching on a balanced validation sample."""

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from time import perf_counter

from safetensors import safe_open

from src.cli.trained_maps import ROOT, prepare_run
from src.interpretability import layer_randomization as ir
from src.interpretability.rgb_baseline import add_baseline_options

from .experiment import Experiment
from .metrics import IG, MIN_GAP, THRESHOLDS
from .plot import plot
from .sampling import validation_sample


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--model', choices=('scnn', 'dcnn'), required=True)
    parser.add_argument('--checkpoint', type=Path, help='Override the latest model checkpoint')
    parser.add_argument('--image-dir', type=Path, help='Model-specific RGB root or its val directory')
    parser.add_argument('--output-dir', type=Path, help='New directory for all tuning results')
    parser.add_argument('--device', default=ir.DEFAULT_DEVICE)
    add_baseline_options(parser)
    parser.add_argument('--sample-seed', type=int, default=42)
    parser.add_argument('--frames-per-class', type=int, default=100, help='Maximum validation sample per label')
    parser.add_argument('--check-per-class', type=int, default=2, help='Frames for reference, seed and reset checks')
    parser.add_argument('--steps', nargs='+', type=int, default=[10, 25, 50, 100, 200], help='Candidate steps')
    parser.add_argument('--reference-steps', type=int, default=300, help='Reference, checked at twice this value')
    parser.add_argument('--batch-sizes', nargs='+', type=int, help='Internal batches to compare against size 1')
    parser.add_argument(
        '--sensitivity-seeds',
        nargs='*',
        type=int,
        default=[42, 43, 44, 45, 46],
        help='Other baseline draws. Pass the flag alone to skip',
    )
    reset = parser.add_mutually_exclusive_group()
    reset.add_argument('--check-layer', help='Reset this layer for verification, defaults to first convolution')
    reset.add_argument('--skip-reset', action='store_true', help='Skip the single-layer verification')
    parser.add_argument('--max-minutes', type=float, default=60, help='Total tuning time per model')
    parser.add_argument('--max-config-minutes', type=float, default=15, help='Time per tuning stage')
    parser.add_argument(
        '--max-shard-hours',
        type=float,
        default=1,
        help='Reject projected slower production runs per 1,000 frames with default resets',
    )
    parser.set_defaults(methods=(IG,), layers=None)
    args = parser.parse_args(argv)
    if args.batch_sizes is None:
        args.batch_sizes = [8, 16, 32, 50] if args.model == 'scnn' else [4, 8, 16, 32]
    if min(*args.steps, *args.batch_sizes, args.frames_per_class, args.check_per_class) < 1:
        parser.error('Steps, batch sizes and sample counts must be positive')
    if max(args.steps) >= args.reference_steps:
        parser.error('Every candidate must be smaller than --reference-steps')
    if not all(math.isfinite(x) and x > 0 for x in (args.max_minutes, args.max_config_minutes, args.max_shard_hours)):
        parser.error('Time limits must be positive and finite')
    kind = 'scrambled' if args.model == 'scnn' else 'unscrambled'
    args.image_dir = (args.image_dir or ROOT / 'dataset' / f'rgb_{kind}').resolve()
    args.output_dir = args.output_dir or (
        ROOT / 'output/ig_tuning' / args.model.upper() / datetime.now().strftime('%Y%m%d-%H%M%S')
    )
    return args


def main(argv=None):
    args = parse_args(argv)
    start = perf_counter()
    checkpoint, model, sampler, layers = prepare_run(args)
    if args.check_layer:
        ir.validate_layers(model, [args.check_layer])
    with safe_open(sampler.path, framework='pt', device='cpu') as f:
        splits = json.loads((f.metadata() or {}).get('atoms_by_split', '{}'))
    if set(splits) != {'train'}:
        print('Histogram is not verified as training-only. See --rgb-histogram.', flush=True)
    samples = validation_sample(args.image_dir, args.frames_per_class, args.sample_seed)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    print(f'Checkpoint: {checkpoint}\nOutput: {args.output_dir}', flush=True)
    settings = dict(
        vars(args),
        checkpoint=checkpoint.resolve(),
        rgb_histogram=sampler.path,
        histogram_atoms_by_split=splits,
        layers=layers,
        split='val',
        method='gausslegendre',
        reset_seed=ir.DEFAULT_SEED,
        thresholds=THRESHOLDS,
        min_logit_gap=MIN_GAP,
    )
    experiment = Experiment(args, model, sampler, layers, settings, start)
    outcome = experiment.run(samples)
    experiment.report['outcome'] = outcome
    experiment.save()
    print(outcome)
    if experiment.report['selected_steps'] is not None and not args.skip_reset:
        print('Reset convergence:', experiment.report.get('reset_converged', 'not verified'))
    plot([experiment.report], args.output_dir)
    return experiment.report


if __name__ == '__main__':
    main()
