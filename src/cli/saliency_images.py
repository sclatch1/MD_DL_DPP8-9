"""Run three attribution methods on every saved image in the selected split.

Run from the repository root with python -m src.cli.saliency_images --help.
Inputs are image safetensors produced by preprocess_images, not coordinates.
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from matplotlib import colormaps
from safetensors import safe_open

from src.interpretability.interpretability_utils import CaptumInterpreter
from src.interpretability.sanity_config import (
    DEFAULT_IG_BATCH_SIZE, DEFAULT_IG_STEPS, DEFAULT_PERTURBATIONS, DEFAULT_SPLIT,
    METHODS, OCCLUSION_PATCH_SIZE, OCCLUSION_SHIFT_SIZE, OCCLUSION_WINDOW,
    SALIENCY_ABS_VALUES,
)

from src.utils.resolvers import (
    _load_config_from_artifacts, _extract_class_name, _resolve_model_class, _load_weights,
)

# Image and display configuration. Captum defaults are imported above.
IMAGE_SHAPE = (3, 168, 168)
MAX_ATOMS = IMAGE_SHAPE[1] * IMAGE_SHAPE[2]
DEFAULT_DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DEFAULT_SEED = 42
SUPPORTED_SPLITS = ('train', 'val', 'test', 'external')
PREVIEW_COLORMAP = 'inferno'


def load_model(checkpoint, device):
    """Return a trusted checkpoint's model on device, with dropout disabled.

    Accept a full saved module or a state dictionary. The latter requires an
    adjacent training_config.json to reconstruct the architecture. Unwrap a
    compiled module when needed. Full-module loading uses pickle: trust the file.
    """
    # The current trainer saves full modules. Loading these uses Python pickle;
    # only use checkpoints you created or otherwise trust.
    raw = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if isinstance(raw, torch.nn.Module):
        model = getattr(raw, '_orig_mod', raw)
    else:
        config = _load_config_from_artifacts(None, str(checkpoint))
        if config is None:
            raise ValueError('State dictionaries require adjacent training_config.json')
        model = _resolve_model_class(_extract_class_name(config.model_class))(**config.model_args)
        state = raw.get('state_dict', raw) if isinstance(raw, dict) else raw
        _load_weights(model, state)
    return model.to(device).eval()


def load_images(directory, split=DEFAULT_SPLIT):
    """Yield every saved image in the selected split, ordered by file and row.

    Read image safetensors under directory and validate shapes, range and padding.
    Each yielded dict contains one CPU image [1, 3, 168, 168], its label, atom
    count and source file/row metadata. There is no sample limit or preprocessing.
    Raise an error for invalid data or a split with no matching images.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f'Image directory does not exist: {directory}')
    count = 0
    for path in sorted(directory.rglob('*.safetensors')):
        with safe_open(str(path), framework='pt', device='cpu') as f:
            metadata = f.metadata() or {}
            source = metadata.get('source_shard', str(path))
            if not any(p == split or p.startswith(f'{split}_shard_') for p in Path(source).parts):
                continue
            if not {'images', 'labels', 'num_atoms'}.issubset(f.keys()):
                raise ValueError(f'{path}: expected images, labels, num_atoms; use saved image files')
            shape = f.get_slice('images').get_shape()
            if len(shape) != 4 or tuple(shape[1:]) != IMAGE_SHAPE:
                raise ValueError(f'{path}: expected [N, 3, 168, 168], got {shape}')
            for key in ('labels', 'num_atoms'):
                if f.get_slice(key).get_shape() != [shape[0]]:
                    raise ValueError(f'{path}: invalid {key} shape')
            print(f'Reading {shape[0]} image(s) from {path}', flush=True)
            for i in range(shape[0]):
                x = f.get_slice('images')[i:i+1].clone().contiguous()
                label = int(f.get_slice('labels')[i:i+1].item())
                n = int(f.get_slice('num_atoms')[i:i+1].item())
                if x.dtype != torch.float32 or not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
                    raise ValueError(f'{path}: expected finite float32 images in [0, 1]')
                if not 0 < n <= MAX_ATOMS or torch.count_nonzero(x.flatten(2)[:, :, n:]):
                    raise ValueError(f'{path}: invalid atom count or padding')
                count += 1
                yield dict(images=x, label=label, num_atoms=n,
                                    tensor_file=str(path.resolve()), index_in_file=i,
                                    split=split,
                                    source_shard=source,
                                    source_index=int(metadata.get('start', '0')) + i)
    if count == 0:
        raise ValueError(f'No {split} images found in {directory}')


def run_methods(model, x, target, steps, perturbations, ig_batch_size=DEFAULT_IG_BATCH_SIZE):
    """Return all three attribution maps and IG's convergence delta on CPU.

    Explain the supplied target logit of model for input x using zero references.
    steps controls IG integration points; ig_batch_size and perturbations control
    the number of IG/occlusion inputs evaluated together. Preserve attribution
    signs and validate map shapes/finite values. x is not modified.
    """
    interpreter = CaptumInterpreter(model)
    results = {}
    print('  Integrated Gradients', flush=True)
    ig = interpreter.integrated_gradients(
        x.detach().clone().requires_grad_(True), target=target,
        baselines=torch.zeros_like(x), n_steps=steps, internal_batch_size=ig_batch_size,
    )
    results['integrated_gradients'] = ig.attributions.detach().cpu()
    results['ig_convergence_delta'] = ig.convergence_delta.detach().cpu()

    print('  Saliency', flush=True)
    saliency = interpreter.saliency(
        x.detach().clone().requires_grad_(True), target=target, abs_values=SALIENCY_ABS_VALUES,
    )
    results['saliency'] = saliency.attributions.detach().cpu()

    print('  Occlusion (one coordinate channel at a time; this can be slow)', flush=True)
    with torch.no_grad():
        occlusion = interpreter.occlusion(
            x.detach().clone(), target=target, patch_size=OCCLUSION_PATCH_SIZE,
            shift_size=OCCLUSION_SHIFT_SIZE,
            perturbations_per_eval=perturbations,
        )
    results['occlusion'] = occlusion.attributions.detach().cpu()
    for name in METHODS:
        if results[name].shape != x.shape or not torch.isfinite(results[name]).all():
            raise ValueError(f'{name}: invalid attribution output')
    return results


def save_pngs(sample, results, directory):
    """Write input.png and three attribution previews to a new directory.

    Read the sample dict and run_methods results. For display only, sum absolute
    channels per atom, hide padding and scale each map by its own maximum. Save
    those maxima in display_settings.json. Metrics use raw tensors, not PNGs.
    """
    directory.mkdir(parents=True, exist_ok=False)
    pixels = (sample['images'][0].detach().cpu().permute(1, 2, 0)
              .clamp(0, 1).mul(255).round().to(torch.uint8).numpy())
    Image.fromarray(pixels).save(directory / 'input.png')
    scales = {}
    for method in METHODS:
        # Channel magnitude per atom. Exclude padding from display and scaling.
        scores = results[method][0].detach().cpu().abs().sum(0).clone()
        scores.flatten()[sample['num_atoms']:] = 0
        maximum = float(scores.max())
        normalized = scores / maximum if maximum > 0 else torch.zeros_like(scores)
        colors = colormaps[PREVIEW_COLORMAP](normalized.numpy(), bytes=True)[..., :3].copy()
        colors.reshape(-1, 3)[sample['num_atoms']:] = 0
        Image.fromarray(colors).save(directory / f'{method}.png')
        scales[method] = maximum
    (directory / 'display_settings.json').write_text(json.dumps(dict(
        score='sum of absolute channel attributions', normalization='per-map maximum',
        maxima=scales, padding='black', colormap=PREVIEW_COLORMAP,
    ), indent=2))


def main():
    """Run trained-model attribution from CLI options for every selected image.

    Save each image's raw results to .pt and display previews to PNG. This entry
    point does not randomize layers; use sanity_check_layers for that experiment.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Trusted model checkpoint')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--split', choices=SUPPORTED_SPLITS, default=DEFAULT_SPLIT)
    parser.add_argument('--steps', type=int, default=DEFAULT_IG_STEPS)
    parser.add_argument('--perturbations', type=int, default=DEFAULT_PERTURBATIONS)
    parser.add_argument('--device', default=DEFAULT_DEVICE)
    args = parser.parse_args()
    if min(args.steps, args.perturbations) < 1:
        parser.error('Steps and perturbations must be positive')
    if args.output_dir.exists():
        parser.error('Use a new output directory')

    torch.manual_seed(DEFAULT_SEED)
    samples = load_images(args.image_dir, args.split)
    model = load_model(args.checkpoint, args.device)  # Sets eval mode.
    args.output_dir.mkdir(parents=True)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    settings.update(seed=DEFAULT_SEED, target='original predicted class', baseline='zero',
                    occlusion_window=OCCLUSION_WINDOW)
    (args.output_dir / 'settings.json').write_text(json.dumps(settings, indent=2))

    processed = 0
    for i, sample in enumerate(samples):
        x = sample['images'].to(args.device)
        with torch.no_grad():
            logits = model(x)
        target = int(logits.argmax(1).item())
        print(f'Sample {i+1}: label={sample["label"]}, target={target}', flush=True)
        results = run_methods(model, x, target, args.steps, args.perturbations)
        target_file = args.output_dir / f'sample_{i:03d}.pt'
        temporary = target_file.with_suffix('.part')
        torch.save(dict(sample, target=target, logits=logits.cpu(), results=results), temporary)
        temporary.replace(target_file)
        png_dir = args.output_dir / 'png' / f'sample_{i:03d}'
        save_pngs(sample, results, png_dir)
        print(f'Saved {target_file}', flush=True)
        print(f'Saved PNG previews to {png_dir}', flush=True)
        processed += 1
    print(f'Finished: processed all {processed} images in split {args.split}.', flush=True)


if __name__ == '__main__':
    main()
