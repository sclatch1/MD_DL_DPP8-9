"""Lossless attribution storage and column-oriented similarity tables."""
import hashlib
import json

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def _image_digest(image):
    return hashlib.sha256(image.detach().cpu().contiguous().numpy()).hexdigest()


def save_trained_maps(path, explanation, sample):
    """Keep the original RGB batch as the single source for all method runs."""
    fields = sample.copy()
    if 'tensor_file' in fields and 'index_in_file' in fields:
        fields['image_sha256'] = _image_digest(fields.pop('images'))
    save_maps(path, explanation, **fields)


def load_map_image(file):
    """Read the referenced frame or an embedded image from an older map."""
    if 'images' in file.keys():
        return file.get_tensor('images')

    metadata = file.metadata()
    path = json.loads(metadata['tensor_file'])
    index = file.get_tensor('index_in_file').item()
    with safe_open(path, framework='pt', device='cpu') as batch:
        image = batch.get_slice('images')[index:index + 1]
    if _image_digest(image) != json.loads(metadata['image_sha256']):
        raise ValueError(f'RGB frame {index} in {path} differs from the original attribution input')
    return image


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


def save_rows(path, rows, *, shared=None):
    """Store numeric columns as tensors and text columns as JSON arrays."""
    tensors, metadata = {}, {}
    if shared:
        metadata['_shared'] = json.dumps(shared)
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
    """Expand shared sample fields while preserving the previous row format."""
    with safe_open(str(path), framework='pt', device='cpu') as f:
        columns = {k: json.loads(v) for k, v in f.metadata().items()}
        shared = columns.pop('_shared', {})
        columns.update({k: f.get_tensor(k).tolist() for k in f.keys()})

    return [shared | dict(zip(columns, values)) for values in zip(*columns.values(), strict=True)]
