"""Convergence and sensitivity diagnostics on raw, signed IG maps."""

import math
from collections import defaultdict

import numpy as np

from src.interpretability.adebayo_metrics import METRICS, _spearman, similarity_metrics
from src.interpretability.deletion_insertion import atom_relevance

IG = 'integrated_gradients'
MIN_GAP = 1e-6
THRESHOLDS = {
    'median_error_pct': 1.0,
    'p95_error_pct': 5.0,
    'spearman_signed': 0.99,
    'spearman_absolute': 0.99,
    'top_1pct_overlap': 0.95,
}


def overlap(a, b):
    """Fraction of the top 1% in common, excluding uninformative constant rankings."""
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float('nan')
    k = math.ceil(len(a) / 100)
    first, second = np.argsort(-a)[:k], np.argsort(-b)[:k]
    return np.intersect1d(first, second).size / k


def diagnostics(result, sample, gap, reference=None):
    """Do not clip or normalise coordinates before the completeness check."""
    delta = result.maps['ig_convergence_delta'].item()
    if not math.isfinite(delta) or not math.isfinite(gap):
        raise ValueError('Non-finite IG delta or logit difference')
    row = {
        'source_shard': sample['source_shard'],
        'source_index': sample['source_index'],
        'label': sample['label'],
        'target': result.target,
        'num_atoms': sample['num_atoms'],
        'logit_gap': gap,
        'delta': delta,
        'abs_delta': abs(delta),
        'error_pct': 100 * abs(delta / gap) if abs(gap) > MIN_GAP else None,
    }
    if reference is not None:
        a, b = result.maps[IG], reference.maps[IG]
        n = sample['num_atoms']
        row.update(similarity_metrics(a, b, n))
        row['top_1pct_overlap'] = overlap(atom_relevance(a, n), atom_relevance(b, n))
    return row


def summarize(rows):
    """All errors are in percent except absolute deltas, which are in logit units."""
    errors = [r['error_pct'] for r in rows if r['error_pct'] is not None]
    near_zero = [r['abs_delta'] for r in rows if r['error_pct'] is None]
    summary = {
        'frames': len(rows),
        'near_zero_count': len(near_zero),
        'near_zero_max_abs_delta': max(near_zero, default=None),
        'median_abs_delta': float(np.median([r['abs_delta'] for r in rows])),
        'median_error_pct': float(np.median(errors)) if errors else None,
        'p95_error_pct': float(np.percentile(errors, 95)) if errors else None,
    }
    if 'spearman_signed' in rows[0]:
        for key in (*METRICS, 'top_1pct_overlap'):
            values = [r[key] for r in rows if math.isfinite(r[key])]
            summary[key] = float(np.median(values)) if values else None
            summary[key + '_valid'] = len(values)
    return summary


def converged(summary, *, completeness_only=False):
    for key, threshold in THRESHOLDS.items():
        value = summary.get(key)
        if key.endswith('_pct'):
            if value is None or value >= threshold:
                return False
        elif not completeness_only and (
            value is None or value < threshold or summary[key + '_valid'] != summary['frames']
        ):
            return False
    return True


def class_rankings(samples, original, changed):
    """Avoid combining different atom counts when a class includes both proteins."""
    groups = defaultdict(list)
    for sample, a, b in zip(samples, original, changed, strict=True):
        n = sample['num_atoms']
        groups[sample['label'], n].append([atom_relevance(m.maps[IG], n) for m in (a, b)])
    rows = []
    for (label, n), maps in sorted(groups.items()):
        a, b = np.mean(maps, axis=0)
        rows.append(
            {
                'label': label,
                'num_atoms': n,
                'frames': len(maps),
                'spearman': _spearman(a, b),
                'top_1pct_overlap': overlap(a, b),
            }
        )
    return rows
