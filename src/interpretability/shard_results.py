"""One trained map file and one similarity table per physical shard and method."""

import json
from tempfile import NamedTemporaryFile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from src.interpretability.results import _image_digest


def save_shard(path, tensors, metadata):
    """Keep incomplete writes out of the list of readable shards."""
    temporary = path.with_suffix('.part')
    save_file(tensors, temporary, metadata={k: json.dumps(v) for k, v in metadata.items()})
    temporary.replace(path)


class ShardWriter:
    """Spool maps sequentially to disk so memory does not grow with map volume."""

    def __init__(self, root, filename, method, layers, seed, sample, stack):
        self.map_path = root / 'saliency_maps' / filename
        self.metric_path = root / 'layer_randomization' / filename
        if self.map_path.exists() or self.metric_path.exists():
            raise FileExistsError(f'Output already exists for {root / filename}')
        self.stream = stack.enter_context(NamedTemporaryFile(dir=root))
        self.method = method
        self.layers = layers
        self.seed = seed
        self.metadata = dict(method=method, source_shard=sample['source_shard'], split=sample['split'])
        self.normalize = sample['normalize']
        self.channel_stats = sample.get('channel_stats')
        self.files = {}
        self.frames = []
        self.scores = []

    def append(self, sample, trained, digest, rows):
        if sample['normalize'] != self.normalize or sample.get('channel_stats') != self.channel_stats:
            raise ValueError(f'Inconsistent normalization within {self.map_path.name}')
        # Keep each RGB batch path once and store a small integer per frame.
        file_id = self.files.setdefault(sample['tensor_file'], len(self.files))
        frame = dict(labels=sample['label'], num_atoms=sample['num_atoms'],
                     targets=trained.target, logits=trained.logits[0].tolist(),
                     source_index=sample['source_index'], file_id=file_id,
                     index_in_file=sample['index_in_file'], image_sha256=list(bytes.fromhex(digest)))
        if self.method == 'integrated_gradients':
            frame['ig_convergence_delta'] = trained.maps['ig_convergence_delta'].item()
        self.frames.append(frame)
        self.scores.extend(rows)
        attribution = trained.maps[self.method][0].contiguous()
        self.shape = attribution.shape
        self.dtype = attribution.dtype
        attribution.numpy().tofile(self.stream)

    def finish(self):
        n = len(self.frames)
        self.stream.flush()
        maps = torch.from_file(self.stream.name, size=n * self.shape.numel(),
                               dtype=self.dtype).view(n, *self.shape)
        types = dict(image_sha256=torch.uint8, num_atoms=torch.int32, logits=torch.float32,
                     ig_convergence_delta=torch.float32)
        tensors = {key: torch.tensor([frame[key] for frame in self.frames],
                                     dtype=types.get(key, torch.long)) for key in self.frames[0]}
        tensors[self.method] = maps
        shape = (n, len(self.layers))
        metrics = {}
        for key in self.scores[0]:
            dtype = torch.long if key == 'randomized_prediction' else torch.float64
            metrics[key] = torch.tensor([row[key] for row in self.scores], dtype=dtype).view(shape)

        save_shard(self.map_path, tensors, dict(self.metadata, tensor_files=list(self.files),
                                             normalize=self.normalize, channel_stats=self.channel_stats))
        try:
            save_shard(self.metric_path, metrics, dict(self.metadata, layers=self.layers, seed=self.seed))
        except Exception:
            self.map_path.unlink()
            raise


def read_shard(path, methods):
    """Stream selected maps and verify each original RGB frame before reuse."""
    with safe_open(path, framework='pt', device='cpu') as f:
        meta = {k: json.loads(v) for k, v in f.metadata().items()}
        files = meta.pop('tensor_files')
        method = meta.pop('method')
        columns = {k: f.get_tensor(k) for k in ('labels', 'num_atoms', 'source_index', 'file_id',
                                                 'index_in_file', 'image_sha256', 'targets')}
        for i, label in enumerate(columns['labels'].tolist()):
            file = files[columns['file_id'][i].item()]
            index = columns['index_in_file'][i].item()
            with safe_open(file, framework='pt', device='cpu') as batch:
                image = batch.get_slice('images')[index:index + 1]
            if _image_digest(image) != bytes(columns['image_sha256'][i].tolist()).hex():
                raise ValueError(f'RGB frame {index} in {file} differs from the original attribution input')
            sample = dict(meta, images=image, label=label, tensor_file=file, index_in_file=index,
                          source_index=columns['source_index'][i].item(), num_atoms=columns['num_atoms'][i].item())
            maps = {}
            if method in methods and columns['targets'][i].item() == label:
                maps[method] = f.get_slice(method)[i:i + 1]
            yield sample, maps
