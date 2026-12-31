"""Replay the epoch 17 DCNN test evaluation directly on saved RGB batches."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from src.interpretability.layer_randomization import load_model
from src.models.DCNN import DCNN

CHECKPOINT = Path('output/models/DCNN/20261220-193028/current_best_model_epoch_17.pth')
RGB_ROOT = Path('dataset/rgb_unscrambled_corrected')

# Original test evaluation supplied for this checkpoint. Rows are true classes.
REFERENCE = torch.tensor([
    [44917, 15, 56, 8, 3],
    [106, 41781, 135, 59, 7],
    [28, 4, 42071, 4, 0],
    [45, 17, 76, 41879, 3],
    [12, 10, 8, 30, 20746],
])


def iter_test_batches(root):
    # The converter preserves the XYZ shard name in both flat and nested layouts.
    paths = sorted(root.rglob('test_shard_*/batch_*.safetensors'))
    if not paths:
        raise FileNotFoundError(f'No converted test batches under {root}')
    ends = {}
    for path in paths:
        with safe_open(path, framework='pt', device='cpu') as f:
            meta = f.metadata() or {}
            shard = Path(meta['source_shard']).stem
            if shard != path.parent.name:
                raise ValueError(f'Unexpected source shard in {path}')
            if (meta.get('normalize') != 'false' or meta.get('scramble') != 'false'
                    or meta.get('source_xyz') not in ('raw', 'unscrambled')
                    or json.loads(meta['channel_stats']) is not None):
                raise ValueError(f'Expected unscaled, unscrambled RGB inputs in {path}')
            start, end = int(meta['start']), int(meta['end_exclusive'])
            if start != ends.get(shard, 0) or end <= start:
                raise ValueError(f'Missing or overlapping frames in {path}')
            ends[shard] = end
            images, labels = f.get_tensor('images'), f.get_tensor('labels')
            if (images.shape != (end - start, 3, 168, 168) or images.dtype != torch.float32
                    or labels.shape != (end - start,) or labels.dtype != torch.long
                    or not ((labels >= 0) & (labels < 5)).all()):
                raise ValueError(f'Invalid image or label batch in {path}')
            yield shard, images, labels


@torch.inference_mode()
def evaluate(model, root, device):
    model.eval()
    matrix = torch.zeros_like(REFERENCE)
    previous = None
    for shard, images, labels in iter_test_batches(root):
        if shard != previous:
            print(f'Evaluating {shard}  completed={matrix.sum().item()}', flush=True)
            previous = shard
        # These tensors are already model inputs. Do not re-center or rescale.
        logits = model(images.to(device)).cpu()
        if logits.shape != (len(labels), 5) or not logits.isfinite().all():
            raise ValueError(f'Invalid model output for {shard}')
        pairs = labels * 5 + logits.argmax(1)
        matrix += torch.bincount(pairs, minlength=25).reshape(5, 5)
    return matrix


def report(matrix):
    total = matrix.sum().item()
    correct = matrix.trace().item()
    print(f'Frames={total}  correct={correct}  errors={total-correct}  accuracy={correct/total:.6%}')
    print('Confusion matrix (rows=true, columns=predicted)')
    print(matrix)
    print(f'Original frames={REFERENCE.sum().item()}  accuracy={REFERENCE.trace()/REFERENCE.sum().double():.6%}')
    if torch.equal(matrix, REFERENCE):
        print('MATCH: full confusion matrix reproduced')
        return True
    print('MISMATCH: observed minus original')
    print(matrix - REFERENCE)
    if not torch.equal(matrix.sum(1), REFERENCE.sum(1)):
        print('Test class counts differ. Check the input split and shard coverage.')
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-dir', type=Path, default=RGB_ROOT)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT, help='Location of the epoch 17 checkpoint')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)
    config = json.loads(args.checkpoint.with_name('training_config.json').read_text())
    if config.get('normalize') is not False or config.get('scramble_eval') is not False:
        parser.error('Expected the unnormalized, unscrambled DCNN evaluation configuration')
    print('Checkpoint', args.checkpoint, 'RGB', args.image_dir, 'device', args.device, flush=True)
    model = load_model(args.checkpoint, args.device)
    if not isinstance(model, DCNN):
        parser.error('Expected a DCNN checkpoint')
    if not report(evaluate(model, args.image_dir, args.device)):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
