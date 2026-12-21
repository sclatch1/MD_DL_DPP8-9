"""Independent SCNN/DCNN layer randomization against trained-model attributions.

Each (layer, seed) resets only that layer using its architecture's initialization.
All other parameters remain trained. No retraining occurs.
"""

import copy
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from captum.attr import IntegratedGradients, Occlusion, Saliency
from matplotlib import colormaps
from PIL import Image, ImageDraw
from safetensors import safe_open

from src.interpretability.adebayo_metrics import (
    METRICS as METRICS,
)
from src.interpretability.adebayo_metrics import (
    similarity_metrics,
)
from src.interpretability.rgb_baseline import BASELINE_METHODS
from src.interpretability.sanity_config import (
    DEFAULT_IG_BATCH_SIZE,
    DEFAULT_IG_STEPS,
    DEFAULT_PERTURBATIONS,
    DEFAULT_SPLIT,
    LAYERS,
    METHODS,
    OCCLUSION_SHIFT_SIZE,
    OCCLUSION_WINDOW,
    SALIENCY_ABS_VALUES,
)
from src.models.DCNN import DCNN
from src.models.SCNN import SCNN
from src.utils.resolvers import (
    _extract_class_name,
    _load_config_from_artifacts,
    _load_weights,
    _resolve_model_class,
)

# Image and display configuration. Captum defaults are imported above.
IMAGE_SHAPE = (3, 168, 168)
MAX_ATOMS = IMAGE_SHAPE[1] * IMAGE_SHAPE[2]
DEFAULT_DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DEFAULT_SEED = 42
SUPPORTED_SPLITS = ('train', 'val', 'test', 'external')
PREVIEW_COLORMAP = 'inferno'


def load_model(checkpoint, device):
    """Rebuild a trusted state-dict checkpoint using its adjacent training config."""
    config = _load_config_from_artifacts(None, str(checkpoint))
    if config is None:
        raise ValueError('State dictionaries require adjacent training_config.json')

    # Rebuild the architecture before loading the checkpoint tensors.
    model = _resolve_model_class(_extract_class_name(config.model_class))(**config.model_args)
    raw = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if not isinstance(raw, dict):
        raise TypeError('Expected a state-dictionary checkpoint')
    _load_weights(model, raw.get('state_dict', raw))
    return model.to(device).eval()


def load_images(directory, split=DEFAULT_SPLIT):
    """Stream saved image tensors with labels, valid-atom counts, and source metadata."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f'Image directory does not exist: {directory}')

    count = 0
    for path in sorted(directory.rglob('*.safetensors')):
        with safe_open(str(path), framework='pt', device='cpu') as f:
            metadata = f.metadata() or {}
            source = metadata.get('source_shard', str(path))
            normalize = metadata.get('normalize', 'true') != 'false'
            if not any(p == split or p.startswith(f'{split}_shard_') for p in Path(source).parts):
                continue

            if not {'images', 'labels', 'num_atoms'}.issubset(f.keys()):
                raise ValueError(
                    f'{path}: expected images, labels, num_atoms; use saved image files'
                )
            shape = f.get_slice('images').get_shape()
            if len(shape) != 4 or tuple(shape[1:]) != IMAGE_SHAPE:
                raise ValueError(f'{path}: expected [N, 3, 168, 168], got {shape}')
            for key in ('labels', 'num_atoms'):
                if f.get_slice(key).get_shape() != [shape[0]]:
                    raise ValueError(f'{path}: invalid {key} shape')

            # Slice one frame at a time and retain the batch dimension for Captum.
            for i in range(shape[0]):
                x = f.get_slice('images')[i : i + 1].clone().contiguous()
                label = int(f.get_slice('labels')[i : i + 1].item())
                n = int(f.get_slice('num_atoms')[i : i + 1].item())

                if x.dtype != torch.float32 or not torch.isfinite(x).all():
                    raise ValueError(f'{path}: expected finite float32 images')
                if normalize and 'channel_stats' not in metadata and metadata.get('global_radius', 'None') == 'None' and (x.min() < 0 or x.max() > 1):
                    raise ValueError(f'{path}: expected normalized images in [0, 1]')

                # Only the first n pixels represent atoms. The rest must be zero padding.
                if not 0 < n <= MAX_ATOMS or torch.count_nonzero(x.flatten(2)[:, :, n:]):
                    raise ValueError(f'{path}: invalid atom count or padding')

                count += 1
                yield dict(
                    images=x,
                    normalize=normalize,
                    channel_stats=metadata.get('channel_stats'),
                    label=label,
                    num_atoms=n,
                    tensor_file=str(path.resolve()),
                    index_in_file=i,
                    split=split,
                    source_shard=source,
                    source_index=int(metadata.get('start', '0')) + i,
                )

    if count == 0:
        raise ValueError(f'No {split} images found in {directory}')


def run_methods(model, x, target, steps, perturbations, ig_batch_size=DEFAULT_IG_BATCH_SIZE,
                methods=METHODS, baseline=None):
    """Compute signed attributions for one fixed target; return raw CPU tensors."""
    model.eval()
    results = {}
    if BASELINE_METHODS.intersection(methods) and (baseline is None or baseline.shape != x.shape):
        raise ValueError('IG and occlusion require a sampled RGB baseline matching the input')

    if 'integrated_gradients' in methods:
        # Integrate from the sampled RGB image and keep the convergence delta for diagnostics.
        ig, delta = IntegratedGradients(model).attribute(
            x.detach(), target=target, baselines=baseline,
            n_steps=steps, internal_batch_size=ig_batch_size, return_convergence_delta=True,
        )
        results['integrated_gradients'] = ig.detach().cpu()
        results['ig_convergence_delta'] = delta.detach().cpu()

    if 'saliency' in methods:
        # Keep signed gradients for the signed Spearman comparison.
        saliency = Saliency(model).attribute(
            x.detach().requires_grad_(True), target=target, abs=SALIENCY_ABS_VALUES
        )
        results['saliency'] = saliency.detach().cpu()

    if 'occlusion' in methods:
        with torch.no_grad():
            scores = Occlusion(model).attribute(
                x.detach(), target=target, baselines=baseline,
                sliding_window_shapes=OCCLUSION_WINDOW,
                strides=(1, OCCLUSION_SHIFT_SIZE, OCCLUSION_SHIFT_SIZE),
                perturbations_per_eval=perturbations,
            )
            # Captum repeats a joint window's score across XYZ. Store it only once.
            results['occlusion'] = scores[:, :1].cpu()

    for name in methods:
        expected = x[:, :1] if name == 'occlusion' else x
        if results[name].shape != expected.shape or not torch.isfinite(results[name]).all():
            raise ValueError(f'{name}: invalid attribution output')
    return results


def supported_layers(model):
    """Randomize individual weight layers; retain DCNN BatchNorm statistics."""
    if isinstance(model, SCNN):
        return LAYERS
    if isinstance(model, DCNN):
        return tuple(
            name
            for name, module in model.named_modules()
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear))
        )
    raise ValueError('Independent layer checks require an SCNN or DCNN checkpoint')


def default_layers(model):
    """Select independent resets in forward order, using the earlier middle layer."""
    if isinstance(model, SCNN):
        return LAYERS
    if not isinstance(model, DCNN):
        raise ValueError('Expected an SCNN or DCNN')

    # Include the initial convolution and the transition convolutions between dense blocks.
    names = ['features.0']
    for name, block in model.features.named_children():
        prefix = f'features.{name}'
        if name.startswith('denseblock'):
            # Sample both the 1x1 channel projection and the 3x3 spatial convolution.
            middle = (len(block.layers) - 1) // 2
            for conv in ('conv1', 'conv2'):
                names.append(f'{prefix}.layers.{middle}.{conv}')
        elif name.startswith('transition'):
            names.append(f'{prefix}.conv')
    return tuple(dict.fromkeys(names))


def validate_layers(model, layers):
    """Reject empty, duplicate, or unsupported weight-layer selections."""
    available = supported_layers(model)
    if not layers or len(set(layers)) != len(layers) or set(layers) - set(available):
        raise ValueError(f'Choose distinct layers from {available}')


def randomize_layer(model, layer, seed):
    """Reset one layer on a fresh model copy using a reproducible CPU seed."""
    validate_layers(model, (layer,))
    device = next(model.parameters()).device

    # Start from the trained weights every time so resets never accumulate.
    randomized = copy.deepcopy(model).cpu()

    # Derive a repeatable initialization for each layer and seed, independent of loop order.
    reset_seed = int.from_bytes(
        hashlib.sha256(f'{layer}:{seed}'.encode()).digest()[:8], 'little'
    ) % (2**63)

    # Restore the caller's CPU random state after initialization.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(reset_seed)
        module = randomized.get_submodule(layer)
        if isinstance(model, DCNN) and isinstance(module, torch.nn.Conv2d):
            # Match DCNN.__init__: convolutions use Kaiming normal (no bias).
            torch.nn.init.kaiming_normal_(module.weight)
        else:
            module.reset_parameters()
            if isinstance(model, DCNN) and isinstance(module, torch.nn.Linear):
                # DCNN retains default linear weights but explicitly zeros bias.
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
    return randomized.to(device).eval()


def save_pngs(sample, results, directory, *, save_input=True):
    """Save previews using absolute channel sums; hide padding and scale each map separately."""
    directory.mkdir(parents=True, exist_ok=False)
    if save_input:
        image = sample['images'][0].detach().cpu().permute(1, 2, 0).contiguous()
        if not sample.get('normalize', True):
            # Scale a preview copy using valid atoms so raw model inputs stay intact.
            image = image.clone()
            atoms = image.view(-1, 3)[:sample['num_atoms']]
            centered = atoms - atoms.mean(dim=0)
            radius = centered.norm(dim=1).max().clamp_min(1e-8)
            atoms.copy_((centered / radius + 1) * 0.5)
        pixels = image.clamp(0, 1).mul(255).round().to(torch.uint8).numpy()
        Image.fromarray(pixels).save(directory / 'input.png')

    scales = {}
    for method in METHODS:
        # Channel magnitude per atom. Exclude padding from display and scaling.
        scores = results[method][0].detach().cpu().abs().sum(0).clone()
        scores.flatten()[sample['num_atoms'] :] = 0
        maximum = float(scores.max())
        normalized = scores / maximum if maximum > 0 else torch.zeros_like(scores)
        colors = colormaps[PREVIEW_COLORMAP](normalized.numpy(), bytes=True)[..., :3].copy()
        colors.reshape(-1, 3)[sample['num_atoms'] :] = 0
        Image.fromarray(colors).save(directory / f'{method}.png')
        scales[method] = maximum
    (directory / 'display_settings.json').write_text(
        json.dumps(
            dict(
                score='sum of absolute channel attributions',
                normalization='per-map maximum',
                maxima=scales,
                padding='black',
                colormap=PREVIEW_COLORMAP,
            ),
            indent=2,
        )
    )


def save_comparisons(directory, layers, seed):
    """Repeat the input and trained reference on each page of five independent resets."""
    for method in METHODS:
        for start in range(0, len(layers), 5):
            panels = [('Input', directory / 'input.png'), ('Trained', directory / f'{method}.png')]
            for layer in layers[start : start + 5]:
                panels.append((layer, directory / f'seed_{seed}' / layer / f'{method}.png'))
            sheet = Image.new('RGB', (240 * len(panels), 310), 'white')
            draw = ImageDraw.Draw(sheet)
            draw.text(
                (8, 6), f'{method} | seed {seed} | one layer randomized at a time', fill='black'
            )
            for i, (label, path) in enumerate(panels):
                x = 240 * i + 8
                draw.text((x, 32), label, fill='black')
                with Image.open(path) as image:
                    sheet.paste(image.resize((224, 224)), (x, 54))
            draw.text((8, 286), 'Each map is scaled to its own maximum.', fill='black')
            page = start // 5 + 1
            sheet.save(directory / f'{method}_seed_{seed}_page_{page}.png')


class MetricSummary:
    """Online mean and sample SD (ddof=1), retaining undefined-value counts."""

    def __init__(self):
        """Initialize streaming metric accumulators."""
        self.groups = {}

    def add(self, layer, method, metrics):
        """Update online mean/variance; count nonfinite scores separately."""
        for metric, value in metrics.items():
            key = (layer, method, metric)
            state = self.groups.setdefault(key, dict(total=0, count=0, mean=0.0, m2=0.0))
            state['total'] += 1

            # Count undefined scores in the total but exclude them from the running moments.
            if not math.isfinite(value):
                continue
            state['count'] += 1

            # Update the mean and sum of squared deviations without storing earlier scores.
            delta = value - state['mean']
            state['mean'] += delta / state['count']
            state['m2'] += delta * (value - state['mean'])

    def rows(self):
        """Return mean, sample SD (ddof=1), and counts; undefined values are blank."""
        rows = []
        for (layer, method, metric), state in self.groups.items():
            n = state['count']
            rows.append(
                dict(
                    layer=layer,
                    method=method,
                    metric=metric,
                    mean=state['mean'] if n else None,
                    std=math.sqrt(max(0.0, state['m2']) / (n - 1)) if n > 1 else None,
                    n_valid=n,
                    n_undefined=state['total'] - n,
                    n_total=state['total'],
                )
            )
        return rows


@dataclass
class Explanation:
    """One prediction and selected attribution maps for a single fixed class."""

    logits: torch.Tensor
    target: int
    maps: dict

    @property
    def prediction(self):
        return int(self.logits.argmax(1).item())

    @property
    def target_logit(self):
        return float(self.logits[0, self.target])

    def payload(self):
        """Keep the original saved .pt format."""
        return dict(target=self.target, logits=self.logits, results=self.maps)


def explain(
    model,
    x,
    target=None,
    *,
    steps=DEFAULT_IG_STEPS,
    perturbations=DEFAULT_PERTURBATIONS,
    ig_batch_size=DEFAULT_IG_BATCH_SIZE,
    methods=METHODS,
    baseline=None,
):
    """Use the predicted class for the reference, then pass that target to every reset."""
    model.eval()
    with torch.no_grad():
        logits = model(x).cpu()

    # Use the trained prediction only when the caller did not specify a target.
    target = int(logits.argmax(1).item()) if target is None else int(target)
    if not 0 <= target < logits.shape[1]:
        raise ValueError('Target is outside the model class range')

    maps = run_methods(model, x, target, steps, perturbations, ig_batch_size, methods, baseline)
    return Explanation(logits, target, maps)


def compare_explanations(original, changed, num_atoms):
    """Compare corresponding raw maps, excluding padded positions."""
    if original.target != changed.target:
        raise ValueError('Both explanations must use the same target class')
    return {
        method: similarity_metrics(original.maps[method], changed.maps[method], num_atoms)
        for method in METHODS if method in original.maps
    }


def independent_resets(reference, x, original, layers, seeds, **options):
    """Yield the self-control and independent resets, keeping one changed map set at a time."""
    for seed in seeds:
        yield 'original', seed, original

    # Keep the original target even if a reset changes the predicted class.
    for layer in layers:
        for seed in seeds:
            print(f'Randomizing {layer}, seed={seed}', flush=True)
            reset = randomize_layer(reference, layer, seed)
            changed = explain(reset, x, original.target, **options)
            del reset
            yield layer, seed, changed
            del changed
