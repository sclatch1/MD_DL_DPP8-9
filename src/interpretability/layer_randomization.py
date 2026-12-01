"""Independent SCNN layer randomization against trained-model attributions.

Each (layer, seed) resets only that layer's weights AND bias using PyTorch's
reset_parameters. All other parameters remain trained. No retraining occurs.
"""
import copy
import csv
import hashlib
import json
import math
from pathlib import Path

import captum
import torch

from src.cli.saliency_images import run_methods
from src.models.SCNN import SCNN
from src.interpretability.adebayo_metrics import (
    METRICS, METRIC_SETTINGS, similarity_metrics, spatial_dependencies,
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


def validate_layers(model, layers):
    """Check that model is an SCNN and layers are distinct supported layer names.

    Return None on success; raise ValueError for another architecture, an empty
    selection, duplicate names or names outside LAYERS. Nothing is modified.
    """
    if not isinstance(model, SCNN):
        raise ValueError('Independent layer checks require an SCNN checkpoint')
    if not layers or len(set(layers)) != len(layers) or set(layers) - set(LAYERS):
        raise ValueError(f'Choose distinct SCNN layers from {LAYERS}')


def randomize_layer(model, layer, seed):
    """Return a fresh eval-mode copy; preserve the trained model and caller RNG.

    model is the trained SCNN, layer is one name in LAYERS, and seed identifies
    a repeat. Only that layer's weights and bias change; other layers stay trained.
    Reset on CPU so a seed identifies the same weights on CPU and CUDA. Mix the
    layer name into the seed to use separate deterministic streams per layer.
    """
    validate_layers(model, (layer,))
    device = next(model.parameters()).device
    randomized = copy.deepcopy(model).cpu()
    reset_seed = int.from_bytes(
        hashlib.sha256(f'{layer}:{seed}'.encode()).digest()[:8], 'little'
    ) % (2**63)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(reset_seed)
        randomized.get_submodule(layer).reset_parameters()
    return randomized.to(device).eval()


class MetricSummary:
    """Online mean and sample SD (ddof=1), retaining undefined-value counts."""

    def __init__(self):
        """Create empty per-layer, per-method, per-metric running statistics."""
        self.groups = {}

    def add(self, layer, method, metrics):
        """Add a name-to-score dictionary to the selected layer/method groups.

        Update mean and squared deviations online (Welford's algorithm), without
        retaining every score. Nonfinite values affect only the undefined count.
        """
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
        """Return CSV-ready dictionaries of means, sample SDs and valid counts.

        Mean is None with no valid observations; SD is None below two. CSV writes
        these as blank fields. Reading rows does not reset the running statistics.
        """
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
    """Write a nonempty list of dictionaries to a Path, including a header.

    Use the first row's keys as columns. This replaces that file's contents.
    """
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_independent_randomization(model, samples, output_dir, *, layers=LAYERS,
                                 seeds=DEFAULT_SEEDS, steps=DEFAULT_IG_STEPS,
                                 ig_batch_size=DEFAULT_IG_BATCH_SIZE,
                                 perturbations=DEFAULT_PERTURBATIONS, target=DEFAULT_TARGET,
                                 save_attributions=DEFAULT_SAVE_ATTRIBUTIONS,
                                 provenance=None):
    """Stream saved-image samples (the dictionaries yielded by load_images).

    Supply a trained SCNN, a sample iterator, and a new output directory. layers
    and seeds select the experiments; steps, ig_batch_size and perturbations
    control Captum work. target=None uses each trained prediction. Optional raw
    maps are saved when save_attributions=True; provenance is recorded metadata.

    Fix each sample's target to the trained prediction (or explicit target).
    Compute its trained reference once, then evaluate every (layer, seed).
    summary.csv pools sample/seed pairs. seed_means_summary.csv first averages
    samples per seed, then reports mean/SD across seeds. Neither SD is a standard
    error or evidence of independent MD frames. Raw maps are optional for storage.
    Return the pooled summary rows and write individual metrics, all summaries,
    settings and a completion marker. Leave partial files if a run fails.
    """
    layers, seeds = tuple(layers), tuple(seeds)
    validate_layers(model, layers)
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError('Provide distinct nonnegative integer seeds')
    if min(steps, ig_batch_size, perturbations) < 1:
        raise ValueError('steps, ig_batch_size and perturbations must be positive')
    skimage, _, _ = spatial_dependencies()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    settings = dict(mode='independent', layers=layers, seeds=seeds, methods=METHODS,
                    initialization='CPU reset_parameters (weights and bias)',
                    seed_derivation='SHA256(layer:seed), first 8 bytes little endian mod 2**63',
                    target=target, target_policy='trained_prediction' if target is None else 'fixed',
                    steps=steps, ig_batch_size=ig_batch_size, perturbations=perturbations,
                    baseline='zero', occlusion_window=OCCLUSION_WINDOW, padding='excluded from metrics',
                    std_ddof=1, undefined_metrics='blank in CSV; excluded with counts',
                    summary_unit='sample/seed pairs within each layer and method',
                    seed_means_summary_unit='per-seed sample means within each layer and method',
                    save_attributions=save_attributions, provenance=provenance,
                    torch_version=str(torch.__version__))
    settings.update(metric_settings=METRIC_SETTINGS, skimage_version=skimage.__version__)
    settings['captum_version'] = captum.__version__
    (output_dir / 'settings.json').write_text(json.dumps(settings, indent=2))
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
            if x.ndim != 4 or x.shape[:2] != (1, 3) or not 0 < n <= x.shape[2] * x.shape[3]:
                raise ValueError('Each sample needs one [1, 3, H, W] image and a valid num_atoms')
            with torch.no_grad():
                logits = reference(x)
            predicted = int(logits.argmax(1).item())
            fixed_target = predicted if target is None else int(target)
            if not 0 <= fixed_target < logits.shape[1]:
                raise ValueError('Target is outside the model class range')
            print(f'Sample {sample_id}: trained reference, target={fixed_target}', flush=True)
            original = run_methods(reference, x, fixed_target, steps, perturbations, ig_batch_size)
            if save_attributions:
                sample_dir = output_dir / f'sample_{sample_id:08d}'
                sample_dir.mkdir()
                torch.save(dict(sample, target=fixed_target, logits=logits.cpu(), results=original),
                           sample_dir / 'trained.pt')
            for layer in layers:
                for seed in seeds:
                    print(f'Sample {sample_id}: randomizing {layer}, seed={seed}', flush=True)
                    randomized_model = randomize_layer(reference, layer, seed)
                    with torch.no_grad():
                        changed_logits = randomized_model(x)
                    changed = run_methods(randomized_model, x, fixed_target, steps,
                                          perturbations, ig_batch_size)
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
                    if save_attributions:
                        torch.save(dict(layer=layer, seed=seed, target=fixed_target,
                                        logits=changed_logits.cpu(), results=changed),
                                   sample_dir / f'{layer}_seed_{seed}.pt')
                    del randomized_model, changed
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
    (output_dir / 'COMPLETED.json').write_text(json.dumps(dict(samples=count,
        randomized_models_per_sample=len(layers) * len(seeds),
        metric_rows=count * len(layers) * len(seeds) * len(METHODS))))
    return rows
