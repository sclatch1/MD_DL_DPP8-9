from dataclasses import dataclass, field, asdict
from functools import partial
import importlib
import os
import sys
import types
from typing import Callable
import json

import torch
from torch import optim
from torch.nn import CrossEntropyLoss

from src.training.batch_preprocessing import prepare_image_batch
from src.transform.tranformators import apply_image_transform, apply_image_transform_noscramble
from src.utils.utils import calculate_num_cpus



@dataclass
class TrainingConfig:
    """Configuration for training runs"""
    # Model class constructor and keyword arguments used to instantiate it.
    model_class: type = None
    model_args: dict = None

    # Maximum wall-clock training time in seconds.
    time_limit: int = 12 * 60 * 60
    
    # L2 regularization strength used by AdamW.
    weight_decay: float = 1e-2
    # Base learning rate used by the optimizer.
    learning_rate: float = 1e-4

    # Number of samples per optimization step.
    batch_size: int = 1024
    # Upper bound on full epochs.
    max_nr_epochs: int = 600
        
    # Early stopping patience (number of eval windows without improvement).
    patience: int = 5
    # Minimum change in validation loss to qualify as an improvement.
    minimum_delta: float = 0.01
    
    # Evaluate validation metrics every N epochs
    eval_every_n_epochs: int = 1
    # Log training metrics every N train batches.
    log_every_n_batches: int = 100

    compile_model: bool = True
    # Number of explicit warmup train steps after torch.compile. Set to 0 to disable.
    compile_warmup_steps: int = 5
 
    # Automatically retry training on CUDA OOM by lowering batch size.
    oom_retry_enabled: bool = True
    # Maximum number of CUDA OOM retries per run.
    oom_max_retries: int = 3
    # Smallest batch size allowed when retrying after CUDA OOM.
    min_batch_size: int = 8

    # Loss function factory/callable.
    criterion: Callable = CrossEntropyLoss
    # Optimizer class/factory.
    optimizer: Callable  = optim.AdamW
    # Optional scheduler factory/callable.
    scheduler: Callable = None

    # Fraction of each split to use when < 1.0.
    dataset_size: float = 1.0
    # Optional cap on validation batches per evaluation.
    validation_max_batches: int | None = None
    # Optional cap on test batches.
    test_max_batches: int | None = None
    # Callable that turns a raw dataloader batch into model inputs and labels.
    batch_preparation_fn: Callable | None = prepare_image_batch
    # Batch size used inside dataset.map for preprocessing.
    transform_batch_size:int = 1024
    # CPU workers used by dataset processing/DataLoader. Derived from GPULAB_CPUS_RESERVED when available.
    num_cpus:int = field(default_factory=calculate_num_cpus)

    # Training supplies the XYZ statistics used by every split.
    normalize: bool = True
    channel_stats: dict | None = None

    # Choose when to scramble separately from which transformations to apply.
    scramble: bool = True
    scramble_eval: bool = True
    rotate: bool = True
    translate: bool = True
    seed: int | None = None

    def configure_batch_preparation(self, prepare_batch):
        if self.normalize and self.channel_stats is None:
            raise ValueError("Missing training XYZ statistics. Use a checkpoint trained with DNN normalization.")

        # Bind the shared preprocessing settings. Each caller still selects its scrambling policy.
        return partial(prepare_batch, rotate=self.rotate, translate=self.translate,
                       channel_stats=self.channel_stats if self.normalize else None)

    def save(self, path):
        torch.save(asdict(self), os.path.join(path, "training_config.pt"))
        with open(os.path.join(path, "training_config.json"), "w") as f:
            # Make sure to convert any non-serializable fields to string if necessary
            d = asdict(self)
            d = {k: (str(v) if not isinstance(v, (int, float, str, dict, list, type(None))) else v) for k, v in d.items()}
            json.dump(d, f, indent=4)

    def reset_cpus(self):
        self.num_cpus = calculate_num_cpus()

    @classmethod
    def load(cls, json_path):
        from dataclasses import fields
        # print(f"Loading TrainingConfig from {json_path}...")
        print(f"Loading TrainingConfig from {json_path}...")
        # ensure the path has .json extension
        if not json_path.endswith(".json"):
            raise ValueError(f"Expected a .json file for loading TrainingConfig, got: {json_path}")
        
        with open(json_path, "r") as f:
            data = json.load(f)

        # Remove obsolete transforms.
        data.pop("training_transform", None)
        data.pop("validation_transform", None)

        # Convert strings such as "<class 'src.Models.SCNN.SCNN'>"
        # into importable Python classes.
        def resolve_class(value):
            if not isinstance(value, str) or not value.startswith("<class '"):
                return value

            module_and_class = value[len("<class '"):-2]
            module_name, class_name = module_and_class.rsplit(".", 1)

            # Migrate the old package name.
            module_name = module_name.replace(
                "src.Models", "src.models"
            )

            module = importlib.import_module(module_name)
            return getattr(module, class_name)

        for key in ("model_class", "criterion", "optimizer", "scheduler"):
            if key in data:
                data[key] = resolve_class(data[key])

        # Keep only fields supported by the current TrainingConfig.
        valid_fields = {f.name for f in fields(cls)}
        data = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**data)




@dataclass
class TestConfig():
    """Configuration for validation runs"""
    # Number of samples per batch during evaluation.
    batch_size: int = 32
    # Fraction of the dataset split to evaluate.
    dataset_size: float = 0.15
    # Loss function callable used for reporting evaluation loss.
    critrion: Callable = CrossEntropyLoss
    # Batch size used inside dataset.map during preprocessing.
    transform_batch_size:int = 32
    # Number of CPU workers used by the evaluation pipeline.
    num_cpus:int = field(default_factory=calculate_num_cpus)


