"""Plot existing results: python -m src.interpretability.plot_sanity OUTPUT_DIR."""
from src.interpretability.results import load_rows
from pathlib import Path

from matplotlib.figure import Figure


def plot_sanity(path):
    rows = load_rows(path)

    # Preserve the layer order from the run when aligning methods on the same axis.
    layers = list(dict.fromkeys(r['layer'] for r in rows))
    methods = dict.fromkeys(r['method'] for r in rows)
    scores = {(r['metric'], r['method'], r['layer']): r for r in rows}
    folder = path.parent / 'plots'
    folder.mkdir(exist_ok=True)

    for metric in dict.fromkeys(r['metric'] for r in rows):
        # Keep long DCNN layer names readable.
        for start in range(0, len(layers), 20):
            names = layers[start:start + 20]
            fig = Figure(figsize=(max(8, len(names) * 0.7), 6), layout='constrained')
            ax = fig.subplots()

            for i, method in enumerate(methods):
                values = [scores[metric, method, name] for name in names]
                means = [float(r['mean']) for r in values]
                # Error bars show the standard deviation recorded in the selected summary.
                errors = [float(r['std']) for r in values]
                x = [j + (i - 1) * 0.06 for j in range(len(names))]
                ax.errorbar(x, means, yerr=errors, marker='o', capsize=4,
                            label=method.replace('_', ' ').title())
            ax.set_xticks(range(len(names)), names, rotation=65 if max(map(len, names)) > 10 else 0)
            ax.set_xlabel('Independently randomized layer')
            ax.set_ylabel('Mean similarity ± 1 SD across frames')
            ax.set_title(metric.replace('_', ' ').upper())
            ax.axhline(0, color='gray', linewidth=0.8)
            ax.grid(axis='y', alpha=0.25)
            ax.legend()
            suffix = f'_{start // 20 + 1}' if len(layers) > 20 else ''
            fig.savefig(folder / f'{metric}{suffix}.png', dpi=200)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    root = parser.parse_args().output_dir
    files = [p for p in root.rglob('summary.safetensors') if p.parent.name == 'layer_randomization']
    if not files:
        parser.error('No summaries found. Aggregate the metric shards first.')
    for path in files:
        plot_sanity(path)
        print(path.parent / 'plots')
