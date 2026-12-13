import argparse
import os


from src.models.SCNN import SCNN
from src.training.training_setup import train_model
from src.config.training_config import TrainingConfig
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True,
                        help="Apply isotropic scaling after positioning.")
    parser.add_argument("--scramble", action=argparse.BooleanOptionalAction, default=True,
                        help="Apply random rotation and translation to training frames.")
    parser.add_argument("--scramble-eval", action="store_true",
                        help="Also scramble validation and test frames.")
    args = parser.parse_args()

    config_scnn = TrainingConfig(
        normalize=args.normalize,
        scramble=args.scramble,
        scramble_eval=args.scramble_eval,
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

    train_model(config_scnn, "SCNN")

