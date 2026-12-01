"""Small, explicit attribution experiments and a streaming PDB-manifest runner.

Reuses the project's Captum wrappers. Does not call the legacy plot/aggregation
executor. Attributions explain normalized input coordinates, not physical forces.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import time

import torch
from src.data.data_preprocessing.utils import extract_pdb_file
from src.training.batch_preprocessing import prepare_model_batch, TARGET_PIXELS
from src.interpretability.interpretability_utils import CaptumInterpreter
from src.utils.resolvers import (
    _load_config_from_artifacts, _extract_class_name, _resolve_model_class, _load_weights,
)

METHODS = ('integrated_gradients', 'saliency', 'occlusion')


def load_model(checkpoint, device):
    """Load a TRUSTED project checkpoint (full module or state dictionary)."""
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


def prepare_pdb(path, binding_type, device):
    """Use training preprocessing with augmentation disabled; reject truncation."""
    sample = extract_pdb_file(str(path), binding_type=binding_type)
    n = sample['num_atoms']
    if not 0 < n <= TARGET_PIXELS:
        raise ValueError(f'{path}: {n} atoms; supported range is 1..{TARGET_PIXELS}')
    coords = torch.as_tensor(sample['coordinates'], dtype=torch.float32)
    if not torch.isfinite(coords).all():
        raise ValueError(f'{path}: nonfinite coordinates')
    x, y = prepare_model_batch(
        {'data': coords.unsqueeze(0), 'labels': [binding_type], 'num_atoms': [n]},
        device, scramble=False,
    )
    return x, int(y.item()), n


def attribute(model, x, target, *, steps=50, ig_batch_size=1, perturbations=8):
    """All three existing methods, same fixed target, signed raw tensors on CPU.

    Occlusion matches the legacy wrapper: (1,1,1) removes ONE coordinate
    channel at a time, not a whole atom. Baseline is zero for IG and occlusion.
    """
    interpreter = CaptumInterpreter(model)
    results, timings = {}, {}
    for name in METHODS:
        if x.device.type == 'cuda':
            torch.cuda.synchronize(x.device)
        start = time.perf_counter()
        inputs = x.detach().clone().requires_grad_(True)
        if name == 'integrated_gradients':
            result = interpreter.integrated_gradients(
                inputs, target=target, baselines=torch.zeros_like(inputs),
                n_steps=steps, internal_batch_size=ig_batch_size,
            )
        elif name == 'saliency':
            # Keep signs for diagnostics; abs is applied only in magnitude views.
            result = interpreter.saliency(inputs, target=target, abs_values=False)
        else:
            with torch.no_grad():
                result = interpreter.occlusion(
                    inputs, target=target, patch_size=1, shift_size=1,
                    perturbations_per_eval=perturbations,
                )
        if x.device.type == 'cuda':
            torch.cuda.synchronize(x.device)
        timings[name] = time.perf_counter() - start
        a = result.attributions.detach().cpu()
        if a.shape != x.shape or not torch.isfinite(a).all():
            raise ValueError(f'{name}: invalid attribution shape or nonfinite scores')
        results[name] = {
            'attributions': a,
            'convergence_delta': (None if result.convergence_delta is None
                                  else result.convergence_delta.detach().cpu()),
        }
    return results, timings


def atom_magnitude(attributions, num_atoms):
    """Sum |coordinate contributions| per atom; exclude padding from rankings."""
    return attributions[0].abs().sum(0).flatten()[:num_atoms]


def cosine(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    denom = a.norm() * b.norm()
    return float((a @ b) / denom) if denom > 0 else float('nan')


def deletion_curve(model, x, target, order, fractions=(0, .01, .05, .1, .2)):
    """Replace all 3 channels of selected valid atoms with zero; fixed target.

    This perturbs the encoded input; it does NOT remove atoms from a molecule.
    Model outputs need not decrease monotonically, especially for |attribution|.
    """
    rows = []
    model.eval()
    with torch.no_grad():
        for fraction in fractions:
            changed = x.detach().clone()
            k = int(round(float(fraction) * len(order)))
            indices = order[:k].to(x.device)
            changed.view(1, 3, -1)[:, :, indices] = 0
            logits = model(changed)
            rows.append({'fraction': fraction, 'atoms_masked': k,
                         'logit': float(logits[0, target]),
                         'probability': float(logits.softmax(1)[0, target])})
    return rows


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path):
    """CSV columns: pdb_path,binding_type; other columns retained as metadata."""
    path = Path(path).resolve()
    with path.open(newline='') as handle:
        reader = csv.DictReader(handle)
        if not {'pdb_path', 'binding_type'} <= set(reader.fieldnames or []):
            raise ValueError('Manifest needs pdb_path and binding_type columns')
        for row in reader:
            pdb = Path(row['pdb_path'])
            row['pdb_path'] = str((path.parent / pdb).resolve() if not pdb.is_absolute() else pdb)
            yield row


def run_manifest(checkpoint, manifest, output_dir, *, device='cpu', steps=50,
                 ig_batch_size=1, perturbations=8, target=None):
    """One frame at a time, raw CPU outputs, fail-fast, explicit completion marker.

    No averaging across unaligned atoms, replicas or changing target classes.
    Use a new output directory for each run; partial files remain inspectable.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device(device)
    model = load_model(checkpoint, device)
    settings = dict(checkpoint=str(Path(checkpoint).resolve()),
                    checkpoint_sha256=sha256_file(checkpoint),
                    manifest=str(Path(manifest).resolve()),
                    manifest_sha256=sha256_file(manifest),
                    steps=steps, ig_batch_size=ig_batch_size,
                    perturbations=perturbations, target=target,
                    target_policy='predicted' if target is None else 'fixed',
                    baseline='zero', occlusion_window=[1, 1, 1],
                    methods=METHODS, torch_version=str(torch.__version__),
                    preprocessing='prepare_model_batch(scramble=False)')
    import captum
    settings['captum_version'] = captum.__version__
    (output_dir / 'settings.json').write_text(json.dumps(settings, indent=2))
    count = 0
    with (output_dir / 'index.jsonl').open('w') as index:
        for i, row in enumerate(read_manifest(manifest)):
            x, true_label, num_atoms = prepare_pdb(row['pdb_path'], row['binding_type'], device)
            with torch.no_grad():
                logits = model(x)
            target_idx = int(logits.argmax(1).item()) if target is None else int(target)
            results, timings = attribute(model, x, target_idx, steps=steps,
                                         ig_batch_size=ig_batch_size, perturbations=perturbations)
            metadata = dict(row, true_label=true_label, target=target_idx,
                            num_atoms=num_atoms, timings=timings,
                            input_sha256=sha256_file(row['pdb_path']))
            filename = f'{i:08d}.pt'
            temporary = output_dir / f'{filename}.tmp'
            torch.save(dict(metadata=metadata, logits=logits.cpu(), results=results), temporary)
            temporary.replace(output_dir / filename)
            index.write(json.dumps(dict(metadata, file=filename)) + '\n')
            index.flush()
            count += 1
            print(f'{count}: {row["pdb_path"]} {timings}', flush=True)
    if count == 0:
        raise ValueError('Manifest contains no examples')
    (output_dir / 'COMPLETED.json').write_text(json.dumps({'frames': count}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--ig-batch-size', type=int, default=1)
    parser.add_argument('--perturbations', type=int, default=8)
    parser.add_argument('--target', type=int, default=None)
    run_manifest(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
