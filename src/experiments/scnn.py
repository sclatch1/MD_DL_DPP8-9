import argparse

from src.models.SCNN import SCNN
from src.training.training_setup import train_model
from src.config.training_config import TrainingConfig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, help="Seed training and shuffle frames within shuffled shards.")
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True,
                        help="Standardize XYZ using training channel statistics.")
    args = parser.parse_args()

    config_scnn = TrainingConfig(
        seed=args.seed,
        normalize=args.normalize,
        scramble=True,
        scramble_eval=True,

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
