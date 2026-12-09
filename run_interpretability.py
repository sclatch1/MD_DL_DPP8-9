"""Saliency maps, independent layer checks, and mean/std summaries in one run.

Example: python3 run_interpretability.py --model scnn --splits train val test
DCNN resets the stem, both convolutions in the first and earlier middle layers,
the final conv1 per block, and each transition convolution independently.
Use --layers to override the selection, for example --layers features.0 classifier.
"""
import argparse
import json
import re
from datetime import datetime
from itertools import islice
from pathlib import Path

import torch

from src.cli.saliency_images import load_images, load_model, SUPPORTED_SPLITS
from src.interpretability.layer_randomization import default_layers, run_independent_randomization
from src.interpretability.sanity_config import DEFAULT_SEEDS, DEFAULT_IG_STEPS, DEFAULT_IG_BATCH_SIZE, DEFAULT_PERTURBATIONS


def latest_checkpoint(models_dir):
    runs = sorted(p for p in models_dir.iterdir()
                  if p.is_dir() and re.fullmatch(r'\d{8}-\d{6}', p.name))
    if not runs:
        raise FileNotFoundError(f'No timestamped runs in {models_dir}')
    checkpoints = [p for p in runs[-1].glob('current_best_model*') if p.is_file()]
    if not checkpoints:
        raise FileNotFoundError(f'No current_best_model checkpoint in {runs[-1]}')
    return max(checkpoints, key=lambda p: p.stat().st_mtime)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('scnn', 'dcnn'), required=True)
    parser.add_argument('--splits', nargs='+', choices=SUPPORTED_SPLITS, default=['train'])
    parser.add_argument('--limit', type=int, default=3, help='First N frames per split (default: 3; 0: all)')
    parser.add_argument('--image-dir', type=Path, default=root / 'dataset/images')
    parser.add_argument('--checkpoint', type=Path, help='Default: latest run for the selected model')
    parser.add_argument('--output-dir', type=Path, help='Must be new; default: timestamped output directory')
    parser.add_argument('--layers', nargs='+', help='Explicit layer names override the model defaults')
    parser.add_argument('--dcnn-last-conv', choices=('conv1', 'conv2'), default='conv1',
                        help='Final convolution selected per dense block (default conv1)')
    parser.add_argument('--seeds', nargs='+', type=int, default=DEFAULT_SEEDS)
    parser.add_argument('--steps', type=int, default=DEFAULT_IG_STEPS)
    parser.add_argument('--ig-batch-size', type=int, default=DEFAULT_IG_BATCH_SIZE)
    parser.add_argument('--perturbations', type=int, default=DEFAULT_PERTURBATIONS)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    checkpoint = args.checkpoint or latest_checkpoint(root / 'output/models' / args.model.upper())
    model = load_model(checkpoint, args.device)
    if type(model).__name__.lower() != args.model:
        parser.error('Checkpoint architecture does not match --model')
    layers = args.layers or default_layers(model, args.dcnn_last_conv)
    output = args.output_dir or root / 'output/interpretability' / f'{args.model}_{datetime.now():%Y%m%d-%H%M%S}'
    output.mkdir(parents=True, exist_ok=False)
    print(f'Checkpoint: {checkpoint}\nOutput: {output}\nLayers: {len(layers)}', flush=True)
    torch.manual_seed(42)
    for split in dict.fromkeys(args.splits):
        print(f'{split}: saliency maps → layer checks → metric summaries', flush=True)
        samples = islice(load_images(args.image_dir, split), args.limit or None)
        
        print(f" number of sample found {len(samples)} in {split}")
        print(f" starting independent randomization of layers for model {model}")

        run_independent_randomization(
            model, samples, output / split / 'sanity_checks',
            layers=layers, seeds=args.seeds, steps=args.steps,
            ig_batch_size=args.ig_batch_size, perturbations=args.perturbations,
            saliency_output_dir=output / split / 'saliency',
            provenance=dict(model=args.model, checkpoint=str(checkpoint.resolve()),
                            image_dir=str(args.image_dir.resolve()), split=split, limit=args.limit),
        )
    (output / 'COMPLETED.json').write_text(json.dumps(dict(splits=args.splits)))
    print(f'Completed pipeline: {output}', flush=True)


if __name__ == '__main__':
    main()
