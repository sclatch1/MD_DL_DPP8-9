"""Lossless attribution storage and column-oriented similarity tables."""
import json

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def save_maps(path, explanation, **fields):
    fields.update(target=explanation.target, logits=explanation.logits, **explanation.maps)

    # Store independent CPU copies so saved tensors do not share model storage.
    tensors, metadata = {}, {}
    for key, value in fields.items():
        if isinstance(value, torch.Tensor):
            tensors[key] = value.detach().to(device="cpu", copy=True, memory_format=torch.contiguous_format)
        elif isinstance(value, (int, float)):
            tensors[key] = torch.tensor(value)
        else:
            metadata[key] = json.dumps(value)

    save_file(tensors, str(path), metadata=metadata)


def save_rows(path, rows):
    """Store numeric columns as tensors and text columns as JSON arrays."""
    tensors, metadata = {}, {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        if key in ('layer', 'method', 'metric', 'split', 'source_shard', 'tensor_file'):
            metadata[key] = json.dumps(values)
        elif isinstance(values[0], torch.Tensor):
            # Keep one curve per row along the leading dimension.
            tensors[key] = torch.stack(values)
        elif all(isinstance(v, int) for v in values):
            tensors[key] = torch.tensor(values, dtype=torch.long)
        else:
            # Preserve undefined scores as NaN rather than treating them as zero.
            tensors[key] = torch.tensor(
                [float('nan') if v is None else v for v in values], dtype=torch.float64
            )

    save_file(tensors, str(path), metadata=metadata)


def load_rows(path):
    with safe_open(str(path), framework='pt', device='cpu') as f:
        columns = {k: json.loads(v) for k, v in f.metadata().items()}
        columns.update({k: f.get_tensor(k).tolist() for k in f.keys()})

    return [dict(zip(columns, values)) for values in zip(*columns.values(), strict=True)]
