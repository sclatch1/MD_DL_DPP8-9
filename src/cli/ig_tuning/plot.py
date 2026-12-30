"""Plot one or more IG tuning summaries without loading the models."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure


def plot(reports, output):
    for key, title, filename in [
        ('median_error_pct', 'Median relative completeness error (%)', 'convergence.png'),
        ('spearman_signed', 'Median signed Spearman correlation', 'stability.png'),
    ]:
        fig = Figure(figsize=(7, 4), layout='constrained')
        ax = fig.subplots()
        ticks = set()
        for report in reports:
            settings = report['settings']
            points = sorted(
                (run['steps'], run['metrics'][key])
                for name, run in report['runs'].items()
                if name.startswith('steps_') and run['status'] == 'complete' and run['metrics'][key] is not None
            )
            if points:
                model = settings['model'].upper()
                label = f'{model} (reference {settings["reference_steps"]})'
                if not report.get('reference_converged'):
                    label += ' · reference unverified'
                ticks.update(x for x, _ in points)
                ax.plot(*zip(*points), marker='o', label=label)
        if not ax.lines:
            continue
        ax.axhline(reports[0]['settings']['thresholds'][key], color='0.5', ls='--', lw=1)
        ax.set_xticks(sorted(ticks))
        ax.set(xlabel='Integration points', ylabel=title)
        ax.grid(axis='y', alpha=0.2)
        ax.legend()
        fig.savefig(output / filename, dpi=200)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summaries', type=Path, nargs='+')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot([json.loads(path.read_text()) for path in args.summaries], args.output_dir)
