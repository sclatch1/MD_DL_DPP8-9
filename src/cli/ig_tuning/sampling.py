"""Read validation labels first, then load just the selected RGB frames."""

import random
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open

from src.interpretability import layer_randomization as ir
from src.training.LabelEncoder import LabelEncoder


def validation_sample(directory, per_class, seed):
    directory = Path(directory)
    if (directory / 'val').is_dir():
        directory = directory / 'val'
    classes = LabelEncoder().get_classes()
    groups = [defaultdict(list) for _ in classes]
    for path in sorted(directory.rglob('*.safetensors')):
        with safe_open(path, framework='pt', device='cpu') as f:
            source = (f.metadata() or {}).get('source_shard', str(path))
            if not ir.belongs_to_split(source, 'val'):
                continue
            for index, label in enumerate(f.get_tensor('labels').tolist()):
                if label not in range(len(classes)):
                    raise ValueError(f'Unexpected validation label {label} in {path}')
                groups[label][source].append((path, index))

    # Interleave the five labels so even a short prefix is balanced. Sample
    # without replacement, visiting each available shard once per round.
    rng = random.Random(seed)
    selected = []
    for label, shards in zip(classes, groups, strict=True):
        if sum(map(len, shards.values())) < per_class:
            raise ValueError(
                f'Need {per_class} validation frames for {label} in {directory}. '
                'Check --image-dir or reduce --frames-per-class.'
            )
        for rows in shards.values():
            rng.shuffle(rows)
        chosen = []
        while len(chosen) < per_class:
            remaining = [rows for rows in shards.values() if rows]
            rng.shuffle(remaining)
            chosen.extend(rows.pop() for rows in remaining[: per_class - len(chosen)])
        selected.append(chosen)

    order = [key for group in zip(*selected, strict=True) for key in group]
    indices = defaultdict(list)
    for path, index in order:
        indices[path].append(index)
    loaded = {
        (s['tensor_file'], s['index_in_file']): s for s in ir.load_images(directory, 'val', indices_by_file=indices)
    }
    return [loaded[str(path.resolve()), i] for path, i in order]
