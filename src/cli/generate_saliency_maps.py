"""Run three attribution methods on saved images in the selected split.

Run from the repository root with python -m src.cli.generate_saliency_maps --help.
Inputs are image safetensors produced by preprocess_images, not coordinates.
"""

import argparse
import json
from itertools import islice
from pathlib import Path

import torch

from src.interpretability.layer_randomization import (
    DEFAULT_DEVICE,
    DEFAULT_SEED,
    SUPPORTED_SPLITS,
    explain,
    load_images,
    load_model,
    save_pngs,
)
from src.interpretability.occlusion import HistogramOcclusion, add_occlusion_options
from src.interpretability.sanity_config import (
    DEFAULT_IG_STEPS,
    DEFAULT_PERTURBATIONS,
    DEFAULT_SPLIT,
    OCCLUSION_WINDOW,
)


def main():
    """Generate raw attributions and PNG previews for images in one split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Trusted model checkpoint')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--split', choices=SUPPORTED_SPLITS, default=DEFAULT_SPLIT)
    parser.add_argument('--limit', type=int, default=0, help='First N images to process (0: all)')
    parser.add_argument('--steps', type=int, default=DEFAULT_IG_STEPS)
    parser.add_argument('--perturbations', type=int, default=DEFAULT_PERTURBATIONS)
    parser.add_argument('--device', default=DEFAULT_DEVICE)
    add_occlusion_options(parser)
    args = parser.parse_args()

    if args.output_dir.exists():
        parser.error('Use a new output directory')

    torch.manual_seed(DEFAULT_SEED)
    samples = load_images(args.image_dir, args.split)
    model = load_model(args.checkpoint, args.device)  # Sets eval mode.
    occlusion = (HistogramOcclusion(args.occlusion_histogram, args.occlusion_seed, model)
                 if args.occlusion_histogram else None)
    args.output_dir.mkdir(parents=True)
    settings = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    settings.update(
        seed=DEFAULT_SEED,
        target='original predicted class',
        baseline='zero' if occlusion is None else 'histogram for occlusion, zero for IG',
        occlusion_window=(3, 1, 1) if occlusion else OCCLUSION_WINDOW,
    )
    (args.output_dir / 'settings.json').write_text(json.dumps(settings, indent=2))

    processed = 0

    # Explain the model's predicted class for each frame in file order.
    for i, sample in enumerate(islice(samples, args.limit) if args.limit else samples):
        x = sample['images'].to(args.device)
        baseline = occlusion.baseline(sample, x.device) if occlusion else None
        result = explain(model, x, steps=args.steps, perturbations=args.perturbations,
                         occlusion_baseline=baseline)
        target = result.target
        print(f'Sample {i + 1}: label={sample["label"]}, target={target}', flush=True)
        # Keep the raw signed maps separate from the magnitude previews.
        results = result.maps
        target_file = args.output_dir / f'sample_{i:03d}.pt'
        temporary = target_file.with_suffix('.part')
        torch.save(dict(sample, **result.payload()), temporary)
        temporary.replace(target_file)
        png_dir = args.output_dir / 'png' / f'sample_{i:03d}'
        save_pngs(sample, results, png_dir)
        print(f'Saved {target_file}', flush=True)
        print(f'Saved PNG previews to {png_dir}', flush=True)
        processed += 1
    print(f'Finished: processed {processed} images in split {args.split}.', flush=True)


if __name__ == '__main__':
    main()
