"""Tune DCNN on the full development training and validation splits with Optuna."""

import argparse
import csv
import math
import os
from pathlib import Path
from tempfile import mkdtemp

from dotenv import load_dotenv
import optuna
import torch

from src.experiments.dcnn import dcnn_config
from src.training.training_setup import _is_cuda_oom_error, train_model


# Start with the lower-dropout configuration before exploring alternatives.
FIRST_TRIAL = {
    "learning_rate": 3e-4,
    "batch_size": 128,
    "feature_dropout_rate": 0.0,
    "transition_dropout_rate": 0.0,
    "dropout_rate": 0.2,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=10, help="Number of Optuna trials.")
    parser.add_argument("--max-epochs", type=int, default=10, help="Epoch limit per trial.")
    parser.add_argument("--learning-rates", nargs="+", type=float,
                        help="Restrict learning rates to these values (default: log scale from 1e-5 to 1e-3).")
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.trials < 1 or args.max_epochs < 1:
        parser.error("--trials and --max-epochs must be positive.")
    if args.learning_rates and any(not math.isfinite(rate) or rate <= 0 for rate in args.learning_rates):
        parser.error("Learning rates must be finite and positive.")
    if not os.getenv("OUTPUT_DIR"):
        parser.error("Set OUTPUT_DIR in your environment or .env file.")
    return args


def trial_config(trial, args):
    config = dcnn_config(normalize=args.normalize, scramble=True)
    if args.learning_rates:
        config.learning_rate = trial.suggest_categorical("learning_rate", args.learning_rates)
    else:
        config.learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
    config.batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])
    config.model_args.update(
        feature_dropout_rate=trial.suggest_categorical("feature_dropout_rate", [0.0, 0.05, 0.15]),
        transition_dropout_rate=trial.suggest_categorical("transition_dropout_rate", [0.0, 0.1]),
        dropout_rate=trial.suggest_categorical("dropout_rate", [0.2, 0.5]),
    )
    config.max_nr_epochs = args.max_epochs
    config.oom_retry_enabled = False  # Never silently change Optuna's sampled batch size.
    return config


def main():
    load_dotenv()
    args = parse_args()
    root = Path(os.environ["OUTPUT_DIR"]) / "tuning"
    root.mkdir(parents=True, exist_ok=True)
    summary = Path(mkdtemp(prefix="dcnn_", dir=root)) / "results.csv"
    print(f"Sweep results: {summary}", flush=True)

    sampler = optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=4)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    first = FIRST_TRIAL.copy()
    if args.learning_rates and first["learning_rate"] not in args.learning_rates:
        first["learning_rate"] = args.learning_rates[0]
    study.enqueue_trial(first)

    def objective(trial):
        torch.manual_seed(args.seed)
        config = trial_config(trial, args)
        try:
            result = train_model(config, f"DCNN_trial_{trial.number}", validation_only=True)
        except RuntimeError as exc:
            if not _is_cuda_oom_error(exc):
                raise
            trial.set_user_attr("reason", "GPU out of memory")
            raise optuna.TrialPruned("GPU out of memory") from exc

        validation = result["validation_at_best_loss"]
        trial.set_user_attr("run_dir", str(result["run_dir"]))
        trial.set_user_attr("best_epoch", result["nr_epochs"])
        trial.set_user_attr("validation_accuracy", float(validation["accuracy"]))
        trial.set_user_attr("validation_macro_f1", float(validation["macro_f1"]))
        return result["best_validation_loss"]

    with summary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "trial", "state", *FIRST_TRIAL, "validation_loss", "validation_accuracy",
            "validation_macro_f1", "best_epoch", "seed", "run_dir", "reason",
        ])
        writer.writeheader()

        def save_trial(study, trial):
            writer.writerow(dict(trial=trial.number, state=trial.state.name, seed=args.seed,
                                 validation_loss=trial.value, **trial.params, **trial.user_attrs))
            handle.flush()

        study.optimize(objective, n_trials=args.trials, callbacks=[save_trial], gc_after_trial=True)

    if not study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)):
        raise RuntimeError(f"No trial completed. Check {summary} for details.")
    best = study.best_trial
    print(f"Best trial {best.number}: {best.params} | Validation loss: {best.value:.5f}"
          f" | Macro-F1: {best.user_attrs['validation_macro_f1']:.4f}"
          f" | Run: {best.user_attrs['run_dir']}", flush=True)


if __name__ == "__main__":
    main()
