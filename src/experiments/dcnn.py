import argparse
import os

from huggingface_hub import HfApi

from src.training.training_setup import train_model
from src.models.DCNN import DCNN
from src.transform.tranformators import apply_image_transform, apply_image_transform_noscramble
from src.config.training_config import TrainingConfig
import datasets
import os
from dotenv import load_dotenv

if __name__ == "__main__":
    load_dotenv()

    parser = argparse.ArgumentParser()
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True,
                        help="Apply isotropic scaling after positioning.")
    parser.add_argument("--scramble", action=argparse.BooleanOptionalAction, default=True,
                        help="Apply random rotation and translation to training frames.")
    args = parser.parse_args()

    config_dcnn = TrainingConfig(
        normalize=args.normalize,
        scramble=args.scramble,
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
    train_model(config_dcnn, "DCNN")
