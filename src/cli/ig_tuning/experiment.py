"""Time IG on the actual device, then compare affordable settings on paired frames."""

import copy
import json
import math
from statistics import median
from time import perf_counter

import torch

from src.interpretability import layer_randomization as ir
from src.interpretability.results import save_rows
from src.interpretability.sanity_config import DEFAULT_IG_STEPS

from .metrics import IG, class_rankings, converged, diagnostics, summarize


def explain(model, sample, baseline, steps, batch, device):
    # The first trained reference sets the target for all subsequent comparisons.
    return ir.explain(
        model,
        sample['images'].to(device),
        sample.get('target'),
        methods=(IG,),
        baseline=baseline.to(device),
        steps=steps,
        ig_batch_size=batch,
    )


def choose_batch(args, model, sample, sampler, deadline, trials):
    """Time the same IG integral with different internal batches. Results return on CPU."""
    baseline = sampler.baseline(sample, args.device)
    steps = min(DEFAULT_IG_STEPS, args.reference_steps)
    sizes = {1, *(min(size, steps) for size in args.batch_sizes)}
    for size in sorted(sizes):
        if perf_counter() >= deadline:
            trials.append({'batch': size, 'status': 'time limit'})
            break
        trial = {'batch': size, 'steps': steps}
        trials.append(trial)
        try:
            # Warm up each shape once before timing.
            warm = explain(model, sample, baseline, steps, size, args.device)
            if size == 1:
                anchor = warm.maps[IG]
            elif not torch.allclose(anchor, warm.maps[IG], atol=1e-6, rtol=1e-4):
                trial.update(status='different attributions')
                continue
            durations = []
            for _ in range(3):
                if perf_counter() >= deadline:
                    break
                start = perf_counter()
                explain(model, sample, baseline, steps, size, args.device)
                durations.append(perf_counter() - start)
            if len(durations) < 3 or perf_counter() >= deadline:
                trial.update(status='time limit')
                break
            trial.update(status='ok', seconds=median(durations))
        except torch.OutOfMemoryError:
            trial.update(status='out of memory')
            # Larger batches require at least as much activation memory.
            torch.cuda.empty_cache()
            break
    valid = [trial for trial in trials if trial['status'] == 'ok']
    return min(valid, key=lambda x: x['seconds'])['batch'] if valid else None


def clean_json(value):
    """Undefined similarities are null in JSON and NaN in the per-frame tables."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean_json(item) for item in value]
    return value


class Experiment:
    def __init__(self, args, model, sampler, layers, settings, start):
        self.args = args
        self.model = model
        self.sampler = sampler
        self.layers = layers
        self.start = start
        self.pilots = {}
        self.deadline = start + 60 * args.max_minutes
        self.report = {'settings': settings, 'batch_trials': [], 'runs': {}, 'selected_steps': None}

    def save(self):
        self.report['elapsed_seconds'] = perf_counter() - self.start
        path = self.args.output_dir / 'summary.json'
        temp = path.with_suffix('.part')
        temp.write_text(json.dumps(clean_json(self.report), indent=2, allow_nan=False, default=str))
        temp.replace(path)

    def _frame(self, sample, model, sampler, steps, batch, other):
        args = self.args
        if 'baseline' not in sample:
            sample['baseline'] = self.sampler.baseline(sample, 'cpu')
        original = sampler.seed == self.sampler.seed
        baseline = sample['baseline'] if original else sampler.baseline(sample, 'cpu')
        tick = perf_counter()
        result = explain(model, sample, baseline, steps, batch, args.device)
        ig_seconds = perf_counter() - tick
        sample.setdefault('target', result.target)
        # Reuse the logit difference only for the same baseline and model.
        if model is self.model and original and 'gap' in sample:
            gap = sample['gap']
        else:
            with torch.no_grad():
                gap = result.target_logit - model(baseline.to(args.device))[0, result.target].item()
            if model is self.model and original:
                sample['gap'] = gap
        tick = perf_counter()
        row = diagnostics(result, sample, gap, other)
        return row, result, ig_seconds, perf_counter() - tick

    def measure(self, name, steps, samples, *, reference=None, model=None, seed=None, pilot=False):
        """Continue a successful five-frame pilot without recomputing its maps."""
        args = self.args
        model = self.model if model is None else model
        sampler = copy.copy(self.sampler)  # Share the loaded histogram across draws.
        if seed is not None:
            sampler.seed = seed
        batch = min(steps, self.report['batch_size'])
        info = self.report['runs'].setdefault(
            name, {'steps': steps, 'batch_size': batch, 'baseline_seed': sampler.seed}
        )
        rows, results = self.pilots.pop(name, ([], []))
        start = perf_counter()
        previous = info.get('seconds', 0.0)
        remaining = min(60 * args.max_config_minutes - previous, self.deadline - start)

        def finish(status):
            info.update(status=status, measured_frames=len(rows), seconds=previous + perf_counter() - start)
            print(f'{name}: {status} ({len(rows)} frames, {info["seconds"]:.1f}s)', flush=True)
            self.save()

        count = self.classes if pilot else len(samples)
        if rows and previous * (count - len(rows)) / len(rows) > remaining:
            finish('projected tuning time over budget')
            return
        for i in range(len(rows), count):
            if perf_counter() - start >= remaining:
                finish('time limit')
                return
            try:
                other = None if reference is None else reference[i]
                row, result, ig_time, metric_time = self._frame(samples[i], model, sampler, steps, batch, other)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                finish('out of memory')
                return
            rows.append(row)
            # Only the reference needs a full set of maps. Keep the small
            # balanced prefix for the seed and reset comparisons.
            if name == 'reference' or i < self.check_count:
                results.append(result)
            info['ig_seconds'] = info.get('ig_seconds', 0.0) + ig_time
            info['metric_seconds'] = info.get('metric_seconds', 0.0) + metric_time
            elapsed = perf_counter() - start
            if elapsed >= remaining:
                finish('time limit')
                return
            if name.startswith('steps_') and len(rows) == count:
                # One trained IG plus one IG and one comparison per reset.
                seconds = info['ig_seconds'] + len(self.layers) * (info['ig_seconds'] + info['metric_seconds'])
                info['estimated_shard_hours'] = seconds * 1000 / len(rows) / 3600
                if info['estimated_shard_hours'] > args.max_shard_hours:
                    finish('projected shard over budget')
                    return
            if len(rows) == self.classes:
                info['projected_seconds'] = elapsed * len(samples) / len(rows)
                if name != 'reference' and info['projected_seconds'] > remaining:
                    finish('projected tuning time over budget')
                    return
        if pilot:
            self.pilots[name] = rows, results
            finish('pilot')
        else:
            info['metrics'] = summarize(rows)
            save_rows(args.output_dir / f'{name}.safetensors', rows)
            finish('complete')
        return results

    def screen(self, samples):
        """Discard slow settings before committing to the full 300-point run."""
        args = self.args
        probe = self.measure('reference', args.reference_steps, samples, pilot=True)
        if probe is None:
            return [], []
        # Allow a margin for timing variability and leave time for comparisons.
        available = min(60 * args.max_config_minutes, (self.deadline - perf_counter()) / 3)
        rounds = int(0.9 * available / max(self.report['runs']['reference']['seconds'], 1e-9))
        count = min(len(samples), rounds * self.classes)
        if count < self.check_count:
            self.report['runs']['reference']['status'] = 'reference over budget'
            return [], []
        if count < len(samples):
            print(f'Reduced validation sample to {count} frames', flush=True)
        self.report['frames_per_class'] = count // self.classes
        samples = samples[:count]
        affordable = []
        for steps in sorted(set(args.steps)):
            if self.measure(f'steps_{steps}', steps, samples, reference=probe, pilot=True) is not None:
                affordable.append(steps)
        return samples, affordable

    def run(self, samples):
        args = self.args
        self.classes = len(samples) // args.frames_per_class
        self.check_count = self.classes * min(args.check_per_class, args.frames_per_class)
        batch = choose_batch(
            args,
            self.model,
            samples[0],
            self.sampler,
            min(self.deadline, perf_counter() + 60 * args.max_config_minutes),
            self.report['batch_trials'],
        )
        self.report['batch_size'] = batch
        if batch is None:
            return 'No usable internal batch size within budget'
        print(f'Selected internal batch size {batch}', flush=True)
        ref = args.reference_steps
        runs = self.report['runs']
        samples, affordable = self.screen(samples)
        if not affordable:
            return 'No affordable reference and candidate pair in the pilot'
        reference = self.measure('reference', ref, samples)
        if reference is None:
            return 'No complete reference within budget'
        subset = samples[: self.check_count]
        finer = self.measure('reference_check', 2 * ref, subset, reference=reference)
        if finer is None:
            return 'Could not verify the reference within budget'
        self.report['reference_converged'] = converged(
            runs['reference']['metrics'], completeness_only=True
        ) and converged(runs['reference_check']['metrics'])

        best = None
        for steps in affordable:
            name = f'steps_{steps}'
            trial = self.measure(name, steps, samples, reference=reference)
            if trial is None:
                continue
            runs[name]['converged'] = converged(runs[name]['metrics'])
            if best is None and runs[name]['converged'] and self.report['reference_converged']:
                best = trial
                self.report.update(selected_steps=steps, selected_batch_size=min(batch, steps))

        if not self.report['reference_converged']:
            return 'Reference failed convergence checks. Candidate scores are diagnostic only'
        if best is None:
            return 'No affordable candidate passed the convergence criteria'

        # These are sensitivity checks, separate from the step-selection criteria.
        steps = self.report['selected_steps']
        for seed in dict.fromkeys(args.sensitivity_seeds):
            if seed == self.sampler.seed:
                continue
            name = f'seed_{seed}'
            changed = self.measure(name, steps, subset, reference=best, seed=seed)
            if changed is not None:
                runs[name]['class_rankings'] = class_rankings(subset, best, changed)

        if not args.skip_reset and perf_counter() < self.deadline:
            layer = args.check_layer or self.layers[0]
            self.report['reset_layer'] = layer
            try:
                reset = ir.randomize_layer(self.model, layer, ir.DEFAULT_SEED)
                reset_ref = self.measure('reset_reference', ref, subset, model=reset)
                if reset_ref is not None:
                    check = self.measure('reset_check', steps, subset, reference=reset_ref, model=reset)
                    if check is not None:
                        self.report['reset_converged'] = converged(
                            runs['reset_reference']['metrics'], completeness_only=True
                        ) and converged(runs['reset_check']['metrics'])
            except torch.OutOfMemoryError:
                self.report['reset_status'] = 'out of memory'
        return f'Trained model selection: --steps {steps} --ig-batch-size {min(batch, steps)}'
