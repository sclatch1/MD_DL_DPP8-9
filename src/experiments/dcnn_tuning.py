"""Compare DCNN learning rates on the full development training and validation splits."""

import argparse
import csv
import math
import os
from pathlib import Path
from tempfile import mkdtemp

from dotenv import load_dotenv
import torch

from src.experiments.dcnn import dcnn_config
from src.training.training_setup import train_model


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning-rates", nargs="+", type=float, default=[3e-5, 1e-4, 3e-4])
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if any(not math.isfinite(rate) or rate <= 0 for rate in args.learning_rates):
        parser.error("Learning rates must be finite and positive.")
    if not os.getenv("OUTPUT_DIR"):
        parser.error("Set OUTPUT_DIR in your environment or .env file.")

    root = Path(os.environ["OUTPUT_DIR"]) / "tuning"
    root.mkdir(parents=True, exist_ok=True)
    summary = Path(mkdtemp(prefix="dcnn_", dir=root)) / "results.csv"
    print(f"Sweep results: {summary}", flush=True)
    results = []
    radius = None
    with summary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "learning_rate", "validation_loss", "validation_accuracy", "validation_macro_f1",
            "best_epoch", "seed", "run_dir",
        ])
        writer.writeheader()
        for rate in args.learning_rates:
            torch.manual_seed(args.seed)
            config = dcnn_config(normalize=args.normalize, scramble=False)
            config.learning_rate = rate
            config.global_radius = radius
            config.oom_retry_enabled = False  # Keep batch size fixed across trials.
            result = train_model(config, f"DCNN_lr_{rate}", validation_only=True)
            radius = config.global_radius
            validation = result["validation_at_best_loss"]
            row = dict(learning_rate=rate, validation_loss=result["best_validation_loss"],
                       validation_accuracy=validation["accuracy"], validation_macro_f1=validation["macro_f1"],
                       best_epoch=result["nr_epochs"], seed=args.seed, run_dir=result["run_dir"])
            writer.writerow(row)
            handle.flush()
            results.append(row)
    best = min(results, key=lambda row: row["validation_loss"])
    print(f"Best learning rate: {best['learning_rate']:g} | Validation loss: {best['validation_loss']:.5f}"
          f" | Macro-F1: {best['validation_macro_f1']:.4f} | Run: {best['run_dir']}", flush=True)


if __name__ == "__main__":
    main()
