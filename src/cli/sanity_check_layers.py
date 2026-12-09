"""Run independent SCNN/DCNN layer randomization on saved images."""
import argparse
from pathlib import Path

import torch
from itertools import chain

from src.cli.saliency_images import load_images, load_model
from src.interpretability.layer_randomization import default_layers, run_independent_randomization
from src.interpretability.sanity_config import (
    DEFAULT_IG_BATCH_SIZE, DEFAULT_IG_STEPS, DEFAULT_PERTURBATIONS,
    DEFAULT_SAVE_ATTRIBUTIONS, DEFAULT_SEEDS, DEFAULT_SPLIT, DEFAULT_TARGET,
)

# CLI defaults. Captum and experiment defaults come from sanity_config.py above;
# each corresponding command-line option overrides its default for this run.
DEFAULT_DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def main():
    """Run layer checks for the selected saved-image splits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Trusted SCNN or DCNN checkpoint')
    parser.add_argument('--output-dir', type=Path, required=True, help='New directory for this run')
    parser.add_argument('--split', default=DEFAULT_SPLIT)
    parser.add_argument('--layers', nargs='+', help='Explicit layer names override the model defaults')
    parser.add_argument('--dcnn-last-conv', choices=('conv1', 'conv2'), default='conv1',
                        help='Final convolution selected per dense block (default conv1)')
    parser.add_argument('--seeds', nargs='+', type=int, default=DEFAULT_SEEDS)
    parser.add_argument('--device', default=DEFAULT_DEVICE)
    parser.add_argument('--steps', type=int, default=DEFAULT_IG_STEPS)
    parser.add_argument('--ig-batch-size', type=int, default=DEFAULT_IG_BATCH_SIZE)
    parser.add_argument('--perturbations', type=int, default=DEFAULT_PERTURBATIONS)
    parser.add_argument('--target', type=int, default=DEFAULT_TARGET)
    parser.add_argument('--save-attributions', action='store_true', default=DEFAULT_SAVE_ATTRIBUTIONS,
                        help='Also save trained and randomized maps as .pt files (large)')
    args = parser.parse_args()
    model = load_model(args.checkpoint, args.device)
    run_independent_randomization(
        model, chain.from_iterable(load_images(args.image_dir, split)
                                   for split in dict.fromkeys(args.split.split())), args.output_dir,
        layers=args.layers or default_layers(model, args.dcnn_last_conv), seeds=args.seeds, steps=args.steps,
        ig_batch_size=args.ig_batch_size, perturbations=args.perturbations,
        target=args.target, save_attributions=args.save_attributions,
        provenance=dict(checkpoint=str(args.checkpoint.resolve()),
                        image_dir=str(args.image_dir.resolve()), split=args.split, device=args.device),
    )
    print(f'Completed independent layer randomization: {args.output_dir}', flush=True)


if __name__ == '__main__':
    main()
