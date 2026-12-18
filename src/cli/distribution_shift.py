"""Compare SCNN/DCNN classifier inputs on internal and external MD frames.

Run python -m src.cli.distribution_shift --checkpoint /path/to/model.pth
PCA and class centroids are fitted on sampled training frames only. Distances
use full embeddings. Frames can be correlated, so all metrics are descriptive.
"""

import argparse
import json
import os
from pathlib import Path

import torch
from dotenv import load_dotenv
from safetensors.torch import save_file
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, Subset

from src.config.training_config import TrainingConfig
from src.data.data_loading.SafetensorsDataset import ShardedSafetensorsDataset
from src.models.DCNN import DCNN
from src.models.SCNN import SCNN
from src.training.LabelEncoder import LabelEncoder
from src.training.batch_preprocessing import prepare_image_batch
from src.training.utils import load_model

CLASSES = LabelEncoder().get_classes()
HEADS = {SCNN: "fc3", DCNN: "classifier"}


@torch.inference_mode()
def extract(model, head, prepare, dataset, device, scramble, limit, batch_size, seed):
    # Sort after sampling to avoid repeatedly loading the same shard.
    n = len(dataset)
    if not n:
        raise ValueError("Cannot analyze an empty split")
    if n > limit:
        rng = torch.Generator().manual_seed(seed)
        indices = torch.randperm(n, generator=rng)[:limit].sort().values
    else:
        indices = torch.arange(n)
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=batch_size)
    features, logits, labels = [], [], []

    # Capture the features entering the classifier before it reduces them to logits.
    def capture(module, inputs):
        features.append(inputs[0].detach().cpu())

    model.eval()

    handle = head.register_forward_pre_hook(capture)
    try:
        for batch in loader:
            images, targets = prepare(batch, device, scramble=scramble)
            logits.append(model(images).cpu())
            labels.append(targets.cpu())
    finally:
        handle.remove()
    x, scores = torch.cat(features), torch.cat(logits)
    if not torch.isfinite(x).all() or not torch.isfinite(scores).all():
        raise ValueError("Non-finite embeddings or logits")

    probabilities = scores.softmax(1)
    confidence, predictions = probabilities.max(1)
    return dict(frame_indices=indices, embeddings=x, labels=torch.cat(labels).long().flatten(),
                logits=scores, probabilities=probabilities, predictions=predictions,
                confidence=confidence, entropy=-torch.special.xlogy(probabilities, probabilities).sum(1))


def compare(test, external):
    """Measure location and marginal spread differences in the original feature space."""
    rows = {}
    for i, name in enumerate(["overall", *CLASSES]):
        a, b = [s["embeddings"] if not i else s["embeddings"][s["labels"] == i - 1]
                for s in (test, external)]
        row = dict(test_count=len(a), external_count=len(b), centroid_l2=None, std_l2=None)
        if len(a) and len(b):
            row["centroid_l2"] = (a.mean(0) - b.mean(0)).norm().item()
        if min(len(a), len(b)) >= 2:
            row["std_l2"] = (a.std(0, correction=0) - b.std(0, correction=0)).norm().item()
        rows[name] = row
    return rows


def analyze(samples, seed):
    train = samples["train"]
    x, labels = train["embeddings"], train["labels"]
    if len(x) < 2:
        raise ValueError("PCA needs at least two sampled training frames")

    # Fit class centers and the projection on training embeddings only.
    ids = labels.unique(sorted=True)
    centers = torch.stack([x[labels == i].mean(0) for i in ids])

    # A collapsed representation has no explained variance or meaningful axes.
    if torch.equal(x, x[:1].expand_as(x)):
        mean, axes, ratios = x[0].clone(), x.new_zeros(2, x.size(1)), x.new_zeros(2)
    else:
        pca = PCA(n_components=2, svd_solver="randomized", random_state=seed).fit(x.numpy())
        mean, axes, ratios = map(torch.tensor, (pca.mean_, pca.components_, pca.explained_variance_ratio_))
    tensors = dict(pca_mean=mean, pca_components=axes.contiguous(), pca_explained_variance_ratio=ratios,
                   centroid_class_ids=ids, train_centroids=centers)

    # Project every split onto the same axes for comparison.
    summary = {}
    for split, data in samples.items():
        features = data["embeddings"]
        data["pca"] = (features - mean) @ axes.T
        data["centroid_distances"] = torch.cdist(features, centers, compute_mode="donot_use_mm_for_euclid_dist")
        pred, true = data["predictions"], data["labels"]
        summary[split] = dict(frames=len(true), accuracy=(pred == true).float().mean().item(),
                              mean_confidence=data["confidence"].mean().item(),
                              mean_entropy_nats=data["entropy"].mean().item(),
                              true_counts=torch.bincount(true, minlength=len(CLASSES)).tolist(),
                              prediction_counts=torch.bincount(pred, minlength=len(CLASSES)).tolist())
        tensors.update({f"{split}.{key}": value.contiguous() for key, value in data.items()})

    report = dict(classes=CLASSES, splits=summary, pca_explained_variance_ratio=ratios.tolist(),
                  centroid_class_ids=ids.tolist(), test_vs_external=compare(samples["test"], samples["external"]))
    return tensors, report


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Defaults to training_config.json beside the checkpoint")
    parser.add_argument("--cache-dir", type=Path, default=os.getenv("SAFETENSOR_DIR"))
    parser.add_argument("--output-dir", type=Path, help="New or empty directory")
    parser.add_argument("--samples-per-split", type=int, default=5000, help="Uniform frame sample without replacement")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.cache_dir:
        parser.error("Set SAFETENSOR_DIR or supply --cache-dir")
    if args.samples_per_split < 2 or args.batch_size < 1 or not 0 <= args.seed < 2**32:
        parser.error("Use at least two samples, a positive batch size and a uint32 seed")
    output = args.output_dir or args.checkpoint.parent / f"distribution_shift_{args.checkpoint.stem}"
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Choose a new or empty --output-dir")

    # Recover the feature extractor and input preprocessing from the same run.
    config_path = args.config or args.checkpoint.with_name("training_config.json")
    config = TrainingConfig.load(str(config_path))
    if config.model_class not in HEADS:
        parser.error("Expected an SCNN or DCNN training config")
    prepare = config.configure_batch_preparation(prepare_image_batch)
    device = torch.device(args.device)
    model = load_model(str(args.checkpoint), device, config.model_class, config.model_args)
    layer = HEADS[config.model_class]

    samples = {}
    for offset, split in enumerate(("train", "test", "external")):
        dataset = ShardedSafetensorsDataset(str(args.cache_dir), split, fraction=config.dataset_size)
        print(f"{split}: sampling {min(len(dataset), args.samples_per_split)} of {len(dataset)} frames", flush=True)
        scramble = config.scramble if split == "train" else config.scramble_eval
        samples[split] = extract(model, getattr(model, layer), prepare, dataset, device, scramble,
                                 args.samples_per_split, args.batch_size, args.seed + offset)
        del dataset
    tensors, report = analyze(samples, args.seed)
    report.update(checkpoint=str(args.checkpoint.resolve()), config=str(config_path.resolve()),
                  layer=layer, seed=args.seed, samples_per_split=args.samples_per_split,
                  scramble=config.scramble, scramble_eval=config.scramble_eval,
                  rotate=config.rotate, translate=config.translate,
                  normalize=config.normalize, channel_stats=config.channel_stats)
    output.mkdir(parents=True, exist_ok=True)
    save_file(tensors, output / "features.safetensors")
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["test_vs_external"], indent=2))
    print(f"Saved features and summary to {output}")


if __name__ == "__main__":
    main()
