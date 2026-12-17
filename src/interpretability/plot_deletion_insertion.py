"""Plot a saved run with python -m src.interpretability.plot_deletion_insertion RUN_DIR."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.interpretability.results import load_rows

METRICS = ('deletion', 'insertion')


def summarize_curves(path, methods):
    """Accumulate both curves in one pass without keeping every frame in memory."""
    stats = {}
    for file in sorted(path.glob('sample_*.safetensors')):
        for row in load_rows(file):
            method = row['method']
            if methods and method not in methods:
                continue

            # Each row contains two curves for the same frame and ranking.
            curves = np.asarray([row[f'{metric}_curve'] for metric in METRICS], dtype=float)
            if method not in stats:
                stats[method] = dict(count=0, total=np.zeros_like(curves),
                                     squares=np.zeros_like(curves), auc=np.zeros(2))
            values = stats[method]
            values['count'] += 1
            values['total'] += curves
            values['squares'] += curves ** 2
            values['auc'] += [row[f'{metric}_auc'] for metric in METRICS]

    missing = set(methods or ()) - stats.keys()
    if missing or not stats:
        raise ValueError(f"No results found for {', '.join(sorted(missing)) or 'any method'} in {path}")

    for method, values in stats.items():
        count = values['count']
        mean = values['total'] / count
        # Population SD across frames at each step. Clamp numerical roundoff near zero.
        std = np.sqrt(np.maximum(values['squares'] / count - mean ** 2, 0))
        yield method, count, mean, std, values['auc'] / count


def plot_deletion_insertion(path, methods=None, model=None, split=None, show=False):
    """Save one two-panel figure per method alongside the sample files."""
    import matplotlib.pyplot as plt

    path = Path(path)
    settings_file = path / 'settings.json'
    settings = json.loads(settings_file.read_text()) if settings_file.exists() else {}
    # Older runs only record the checkpoint path, typically models/SCNN/run/model.pth.
    checkpoint = Path(settings.get('checkpoint') or '')
    model = model or settings.get('model') or next(
        (part.upper() for part in checkpoint.parts if part.upper() in ('SCNN', 'DCNN')), None
    )
    split = split or settings.get('split', '')
    split_name = {'val': 'validation', 'train': 'training'}.get(split, split)

    for method, count, mean, std, auc in summarize_curves(path, methods):
        name = method.replace('_', ' ').title()
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
        x = np.linspace(0, 100, mean.shape[1])

        for i, (ax, metric, color) in enumerate(zip(axes, METRICS, ('tab:red', 'tab:blue'))):
            ax.plot(x, mean[i], color=color, label=f'{name} (AUC={auc[i]:.4f})')
            ax.fill_between(x, np.clip(mean[i] - std[i], 0, 1),
                            np.clip(mean[i] + std[i], 0, 1), color=color, alpha=0.15)
            action = 'removed' if metric == 'deletion' else 'restored'
            ax.set(title=metric.capitalize(), xlabel=f'Atoms {action} (%)',
                   ylabel='Ground-truth class probability', xlim=(0, 100), ylim=(0, 1.05))
            ax.grid(alpha=0.3)
            ax.legend()

        title = f'{model} – {name}' if model else name
        frames = 'frame' if count == 1 else 'frames'
        fig.suptitle(f'{title} ({count} {split_name + " " if split_name else ""}{frames})')
        output = path / f'deletion_insertion_{method}.png'
        fig.savefig(output, dpi=300)
        print(f'Saved plot to {output}')
        if not show:
            plt.close(fig)

    if show:
        plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, help='Directory containing sample_*.safetensors')
    parser.add_argument('--methods', nargs='+', help='Default: all saved methods')
    parser.add_argument('--model', help='Override the model name in the title')
    parser.add_argument('--split', help='Override the dataset split in the title')
    parser.add_argument('--show', action='store_true', help='Display the figures after saving')
    plot_deletion_insertion(**vars(parser.parse_args()))
