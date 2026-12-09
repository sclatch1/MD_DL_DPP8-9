"""Independent SCNN/DCNN layer randomization against trained-model attributions.

Each (layer, seed) resets only that layer using its architecture's initialization.
All other parameters remain trained. No retraining occurs.
"""
import copy
import csv
import hashlib
import json
import math
from pathlib import Path

import torch

from src.cli.saliency_images import run_methods, save_pngs, save_comparisons
from src.models.SCNN import SCNN
from src.interpretability.plot_sanity import plot_sanity
from src.models.DCNN import DCNN
from src.interpretability.adebayo_metrics import (
    METRICS, METRIC_SETTINGS, similarity_metrics
)
from src.interpretability.sanity_config import (
    DEFAULT_IG_BATCH_SIZE, DEFAULT_IG_STEPS, DEFAULT_PERTURBATIONS,
    DEFAULT_SAVE_ATTRIBUTIONS, DEFAULT_SEEDS, DEFAULT_TARGET,
    LAYERS, METHODS, OCCLUSION_WINDOW,
)

# Configuration defaults are imported above from sanity_config.py.
# Run-specific values are supplied to run_independent_randomization().
SAMPLE_FIELDS = ('sample_id', 'tensor_file', 'index_in_file', 'source_shard',
                 'source_index', 'split', 'label', 'num_atoms')
METRIC_FIELDS = (*SAMPLE_FIELDS, 'layer', 'seed', 'method', 'target',
                 'trained_prediction', 'randomized_prediction', 'trained_target_logit',
                 'randomized_target_logit', 'ig_abs_delta', *METRICS)


def supported_layers(model):
    """Randomize individual weight layers; retain DCNN BatchNorm statistics."""
    if isinstance(model, SCNN):
        return LAYERS
    if isinstance(model, DCNN):
        return tuple(name for name, module in model.named_modules()
                     if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)))
    raise ValueError('Independent layer checks require an SCNN or DCNN checkpoint')


def default_layers(model, last_conv='conv1'):
    """Select independent resets in forward order, using the earlier middle layer."""
    if isinstance(model, SCNN):
        return LAYERS
    if not isinstance(model, DCNN) or last_conv not in ('conv1', 'conv2'):
        raise ValueError('Expected a DCNN and last_conv equal to conv1 or conv2')
    names = ['features.0']
    for name, block in model.features.named_children():
        prefix = f'features.{name}'
        if name.startswith('denseblock'):
            last = len(block.layers) - 1
            for index in (0, last // 2):
                for conv in ('conv1', 'conv2'):
                    names.append(f'{prefix}.layers.{index}.{conv}')
            names.append(f'{prefix}.layers.{last}.{last_conv}')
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
    randomized = copy.deepcopy(model).cpu()
    reset_seed = int.from_bytes(
        hashlib.sha256(f'{layer}:{seed}'.encode()).digest()[:8], 'little'
    ) % (2**63)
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


class MetricSummary:
    """Online mean and sample SD (ddof=1), retaining undefined-value counts."""

    def __init__(self):
        """Initialize streaming metric accumulators."""
        self.groups = {}

    def add(self, layer, method, metrics):
        """Update online mean/variance; count nonfinite scores separately."""
        for metric, value in metrics.items():
            key = (layer, method, metric)
            state = self.groups.setdefault(key, dict(total=0, count=0, mean=0., m2=0.))
            state['total'] += 1
            if not math.isfinite(value):
                continue
            state['count'] += 1
            delta = value - state['mean']
            state['mean'] += delta / state['count']
            state['m2'] += delta * (value - state['mean'])

    def rows(self):
        """Return mean, sample SD (ddof=1), and counts; undefined values are blank."""
        rows = []
        for (layer, method, metric), state in self.groups.items():
            n = state['count']
            rows.append(dict(layer=layer, method=method, metric=metric,
                             mean=state['mean'] if n else None,
                             std=math.sqrt(max(0., state['m2']) / (n - 1)) if n > 1 else None,
                             n_valid=n, n_undefined=state['total'] - n,
                             n_total=state['total']))
        return rows


def _write_csv(path, rows):
    """Write summary dictionaries as CSV."""
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_independent_randomization(model, samples, output_dir, *, layers=None,
                                 seeds=DEFAULT_SEEDS, steps=DEFAULT_IG_STEPS,
                                 ig_batch_size=DEFAULT_IG_BATCH_SIZE,
                                 perturbations=DEFAULT_PERTURBATIONS, target=DEFAULT_TARGET,
                                 save_attributions=DEFAULT_SAVE_ATTRIBUTIONS,
                                 provenance=None, saliency_output_dir=None):
    """Compute each trained map once, then compare independent layer resets.

    summary.csv pools sample/seed pairs. per_seed_summary.csv averages samples
    per seed; seed_means_summary.csv reports mean/SD across those seed means.
    SD is descriptive: correlated MD frames are not independent observations.
    Optionally save reference maps/previews and randomized raw maps.
    """
    if layers is None:
        layers = default_layers(model)
    layers, seeds = tuple(layers), tuple(seeds)
    validate_layers(model, layers)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    settings = dict(layers=layers, seeds=seeds, methods=METHODS,
                    target=target, steps=steps, ig_batch_size=ig_batch_size,
                    perturbations=perturbations, baseline='zero',
                    initialization=('DCNN: Kaiming normal convolutions, default linear weights, zero bias'
                                    if isinstance(model, DCNN) else 'SCNN: reset_parameters'),
                    batchnorm='unchanged', metric_settings=METRIC_SETTINGS,
                    std_ddof=1, provenance=provenance,
                    original_reference='Self-comparison repeated per seed; no randomization')
    (output_dir / 'settings.json').write_text(json.dumps(settings, indent=2))
    if saliency_output_dir is not None:
        saliency_output_dir = Path(saliency_output_dir)
        saliency_output_dir.mkdir(parents=True, exist_ok=False)
    summary = MetricSummary()
    per_seed = {seed: MetricSummary() for seed in seeds}
    device = next(model.parameters()).device
    # Do not change the supplied model's train/eval state or its gradients.
    reference = copy.deepcopy(model).eval()
    count = 0
    with (output_dir / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        for sample_id, sample in enumerate(samples):
            x = sample['images'].to(device)
            n = sample['num_atoms']
            with torch.no_grad():
                logits = reference(x)
            predicted = int(logits.argmax(1).item())
            fixed_target = predicted if target is None else int(target)
            if not 0 <= fixed_target < logits.shape[1]:
                raise ValueError('Target is outside the model class range')
            print(f'Sample {sample_id}: trained reference, target={fixed_target}', flush=True)
            original = run_methods(reference, x, fixed_target, steps, perturbations, ig_batch_size)
            if saliency_output_dir is not None:
                torch.save(dict(sample, target=fixed_target, logits=logits.cpu(), results=original),
                           saliency_output_dir / f'sample_{sample_id:08d}.pt')
                previews = saliency_output_dir / 'png' / f'sample_{sample_id:08d}'
                save_pngs(sample, original, previews)
            if save_attributions:
                sample_dir = output_dir / f'sample_{sample_id:08d}'
                sample_dir.mkdir()
                torch.save(dict(sample, target=fixed_target, logits=logits.cpu(), results=original),
                           sample_dir / 'trained.pt')
            for layer in ('original', *layers):
                for seed in seeds:
                    if layer == 'original':
                        # Use actual metric calculations, not hardcoded perfect scores.
                        randomized_model = None
                        changed_logits, changed = logits, original
                    else:
                        print(f'Sample {sample_id}: randomizing {layer}, seed={seed}', flush=True)
                        randomized_model = randomize_layer(reference, layer, seed)
                        with torch.no_grad():
                            changed_logits = randomized_model(x)
                        changed = run_methods(randomized_model, x, fixed_target, steps,
                                              perturbations, ig_batch_size)
                        if saliency_output_dir is not None:
                            save_pngs(sample, changed, previews / f'seed_{seed}' / layer, save_input=False)
                    for method in METHODS:
                        metrics = similarity_metrics(original[method], changed[method], n)
                        summary.add(layer, method, metrics)
                        per_seed[seed].add(layer, method, metrics)
                        row = {key: sample.get(key) for key in SAMPLE_FIELDS}
                        row.update(sample_id=sample_id, layer=layer, seed=seed, method=method,
                                   target=fixed_target, trained_prediction=predicted,
                                   randomized_prediction=int(changed_logits.argmax(1).item()),
                                   trained_target_logit=float(logits[0, fixed_target]),
                                   randomized_target_logit=float(changed_logits[0, fixed_target]),
                                   ig_abs_delta=(float(changed['ig_convergence_delta'].abs().mean())
                                                 if method == 'integrated_gradients' else None),
                                   **{k: v if math.isfinite(v) else None for k, v in metrics.items()})
                        writer.writerow(row)
                    handle.flush()
                    if save_attributions and layer != 'original':
                        torch.save(dict(layer=layer, seed=seed, target=fixed_target,
                                        logits=changed_logits.cpu(), results=changed),
                                   sample_dir / f'{layer}_seed_{seed}.pt')
                    del randomized_model, changed
            if saliency_output_dir is not None:
                for seed in seeds:
                    save_comparisons(previews, layers, seed)
            count += 1
    if not count:
        raise ValueError('No samples; run is incomplete')
    rows = summary.rows()
    _write_csv(output_dir / 'summary.csv', rows)
    seed_rows, seed_summary = [], MetricSummary()
    for seed, accumulator in per_seed.items():
        for row in accumulator.rows():
            seed_rows.append(dict(seed=seed, **row))
            seed_summary.add(row['layer'], row['method'],
                             {row['metric']: row['mean'] if row['mean'] is not None else float('nan')})
    _write_csv(output_dir / 'per_seed_summary.csv', seed_rows)
    _write_csv(output_dir / 'seed_means_summary.csv', seed_summary.rows())
    plot_sanity(output_dir / 'seed_means_summary.csv')
    (output_dir / 'COMPLETED.json').write_text(json.dumps(dict(samples=count,
        randomized_models_per_sample=len(layers) * len(seeds),
        metric_rows=count * (len(layers) + 1) * len(seeds) * len(METHODS))))
    return rows
