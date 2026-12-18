import argparse
import os

from src.models.SCNN import SCNN
from src.training.training_setup import train_model
from src.config.training_config import TrainingConfig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, help="Seed training and shuffle frames within shuffled shards.")
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True,
                        help="Standardize XYZ using training channel statistics.")
    parser.add_argument("--scramble", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable the selected transformations for training.")
    parser.add_argument("--rotate", action=argparse.BooleanOptionalAction, default=True,
                        help="Rotate frames when scrambling is enabled.")
    parser.add_argument("--translate", action=argparse.BooleanOptionalAction, default=True,
                        help="Translate frames when scrambling is enabled.")
    parser.add_argument("--scramble-eval", action=argparse.BooleanOptionalAction,
                        help="Scramble evaluation frames (defaults to the training setting).")
    args = parser.parse_args()

    # Evaluation inherits the training pose policy unless explicitly overridden.
    config_scnn = TrainingConfig(
        seed=args.seed,
        normalize=args.normalize,
        scramble=args.scramble,
        rotate=args.rotate, translate=args.translate,
        scramble_eval=args.scramble if args.scramble_eval is None else args.scramble_eval,

        model_class=SCNN,
        model_args={
            "input_size": 168,
            "dropout_rate": 0.5
        },

        batch_size=128,
        time_limit=24 * 60 * 60,  # 24 hours
        max_nr_epochs=100,
        dataset_size=1.0,  # Use the full dataset
        learning_rate = 1e-4,
    )

    # Evaluate the checkpoint selected by validation loss on both held-out splits.
    train_model(config_scnn, "SCNN", test_splits=("test", "external"))

