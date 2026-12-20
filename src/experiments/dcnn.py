import argparse

from dotenv import load_dotenv

from src.config.training_config import TrainingConfig
from src.models.DCNN import DCNN
from src.training.training_setup import train_model


def dcnn_config(*, normalize, scramble=False, scramble_eval=None, rotate=True, translate=True, seed=None):
    # Share the architecture and preprocessing defaults with the tuning trials.
    return TrainingConfig(
        seed=seed,
        normalize=normalize,
        scramble=scramble,
        rotate=rotate, translate=translate,
        scramble_eval=scramble if scramble_eval is None else scramble_eval,

        model_class=DCNN,
        model_args={
            "growth_rate": 48,
            "block_config": (6, 12, 36, 24),  # 4 dense blocks with 6, 12, 36, 24 layers
            "num_init_features": 96,  # 96 initial filters
            "reduction_ratio": 0.5,  # reduction ratio of 0.5
            "num_classes": 5, 
            "dropout_rate": 0.5,  # dropout rate in the classifier layer
            "feature_dropout_rate": 0.15,  # dropout in dense layers
            "transition_dropout_rate": 0.1,  # dropout in transition layers
        },

        batch_size=256,
        dataset_size=1.0,  # Use the full dataset
        time_limit=86400*4,  # 96 hours
        max_nr_epochs=50,
        patience=5
     )


if __name__ == "__main__":
    load_dotenv()

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, help="Seed training and shuffle frames within shuffled shards.")
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True,
                        help="Standardize XYZ using training channel statistics.")
    parser.add_argument("--scramble", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable transformations while retaining the unscrambled DCNN statistics.")
    parser.add_argument("--rotate", action=argparse.BooleanOptionalAction, default=True,
                        help="Rotate frames when scrambling is enabled.")
    parser.add_argument("--translate", action=argparse.BooleanOptionalAction, default=True,
                        help="Translate frames when scrambling is enabled.")
    parser.add_argument("--scramble-eval", action=argparse.BooleanOptionalAction,
                        help="Scramble evaluation frames (defaults to the training setting).")
    args = parser.parse_args()

    # Score both held-out splits with the checkpoint selected by validation loss.
    train_model(dcnn_config(normalize=args.normalize, scramble=args.scramble,
                            rotate=args.rotate, translate=args.translate, seed=args.seed,
                            scramble_eval=args.scramble_eval), "DCNN", test_splits=("test", "external"))
