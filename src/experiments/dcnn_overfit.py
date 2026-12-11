"""Check whether DCNN can memorize a small, balanced set of training frames."""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from safetensors import safe_open
import torch
from torch.utils.data import DataLoader

from src.data.data_loading.SafetensorsDataset import ShardedSafetensorsDataset
from src.models.DCNN import DCNN
from src.training.LabelEncoder import LabelEncoder
from src.training.batch_preprocessing import prepare_model_batch, training_radius


def load_balanced_frames(cache_dir, frames_per_class, seed):
    dataset = ShardedSafetensorsDataset(cache_dir, "train")
    # Read the small label tensors first, then fetch coordinates only for selected frames.
    labels = []
    for shard_idx in dataset.shard_start_idx:
        path = cache_dir / f"train_shard_{shard_idx:04d}_of_{dataset.n_shards:04d}.safetensors"
        with safe_open(path, framework="pt", device="cpu") as shard:
            labels.append(shard.get_tensor("labels").reshape(-1))
    if not labels:
        raise ValueError(f"No training frames found in {cache_dir}")
    labels = torch.cat(labels)

    rng = torch.Generator().manual_seed(seed)
    selected = []
    for name, label in LabelEncoder.label_mapping.items():
        candidates = torch.where(labels == label)[0]
        if len(candidates) < frames_per_class:
            raise ValueError(f"{name} has {len(candidates)} frames, requested {frames_per_class}")
        chosen = torch.randperm(len(candidates), generator=rng)[:frames_per_class]
        selected.extend(candidates[chosen].tolist())
    return [dataset[index] for index in sorted(selected)]


@torch.no_grad()
def evaluate(model, batches, criterion, device, normalize, radius):
    model.eval()
    total_loss = 0.0
    correct = 0
    counts = torch.zeros(len(LabelEncoder.label_mapping), dtype=torch.long)
    for batch in batches:
        images, labels = prepare_model_batch(batch, device, normalize=normalize, global_radius=radius)
        logits = model(images)
        predictions = logits.argmax(dim=1)
        total_loss += criterion(logits, labels).item() * labels.numel()
        correct += (predictions == labels).sum().item()
        counts += predictions.cpu().bincount(minlength=len(counts))
    return total_loss / len(batches.dataset), correct / len(batches.dataset), counts.tolist()


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=os.getenv("SAFETENSOR_DIR"))
    parser.add_argument("--frames-per-class", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scramble", action="store_true", help="Scramble frames during training only.")
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--global-radius", type=float, help="Use the radius from training_config.json.")
    args = parser.parse_args()
    if args.cache_dir is None:
        parser.error("set SAFETENSOR_DIR or pass --cache-dir")
    if min(args.frames_per_class, args.batch_size, args.epochs) < 1:
        parser.error("--frames-per-class, --batch-size, and --epochs must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    frames = load_balanced_frames(args.cache_dir, args.frames_per_class, args.seed)
    train_batches = DataLoader(
        frames, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    eval_batches = DataLoader(frames, batch_size=args.batch_size)
    radius = args.global_radius
    if args.normalize and radius is None:
        radius = training_radius(eval_batches, device)

    model = DCNN(dropout_rate=0.0, feature_dropout_rate=0.0, transition_dropout_rate=0.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    criterion = torch.nn.CrossEntropyLoss()
    print(
        f"{len(frames)} train frames ({args.frames_per_class}/class), device={device}, "
        f"scramble={args.scramble}, normalize={args.normalize}, global_radius={radius}",
        flush=True,
    )

    for epoch in range(args.epochs + 1):
        if epoch > 0:
            model.train()
            for batch in train_batches:
                images, labels = prepare_model_batch(
                    batch, device, scramble=args.scramble, normalize=args.normalize, global_radius=radius,
                )
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(images), labels)
                loss.backward()
                optimizer.step()

        loss, accuracy, counts = evaluate(model, eval_batches, criterion, device, args.normalize, radius)
        print(f"Epoch {epoch:2d} | Same-frame loss {loss:.4f} | Acc {accuracy:.1%} | Predictions {counts}", flush=True)
    print(f"Prediction order: {', '.join(LabelEncoder().get_classes())}")


if __name__ == "__main__":
    main()
