import argparse

from dotenv import load_dotenv

from src.config.training_config import TrainingConfig
from src.models.DCNN import DCNN
from src.training.training_setup import train_model


def dcnn_config(*, normalize, scramble, legacy_rgb_normalization=False, scramble_eval=False):
    return TrainingConfig(
        normalize=normalize,
        scramble=scramble,
        scramble_eval=scramble_eval,
        legacy_rgb_normalization=legacy_rgb_normalization,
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
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True,
                        help="Apply isotropic scaling after positioning.")
    parser.add_argument("--scramble", action=argparse.BooleanOptionalAction, default=True,
                        help="Apply random rotation and translation to training frames.")
    parser.add_argument("--scramble-eval", action="store_true",
                        help="Also scramble validation and test frames.")
    parser.add_argument("--legacy-rgb-normalization", action="store_true",
                        help="Use the former per-frame XYZ min/max scaling, with no pre-scramble centering.")
    args = parser.parse_args()
    if args.legacy_rgb_normalization and not args.normalize:
        parser.error("--legacy-rgb-normalization always normalizes; do not combine it with --no-normalize")

    train_model(dcnn_config(normalize=args.normalize, scramble=args.scramble,
                            legacy_rgb_normalization=args.legacy_rgb_normalization,
                            scramble_eval=args.scramble_eval), "DCNN")
