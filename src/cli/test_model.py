import argparse
import ast
import json
import os
import re

import torch
from dotenv import load_dotenv
load_dotenv()
from src.models.DCNN import DCNN
from src.models.LongSequenceAtomTransformer import LongSequenceAtomTransformer
from src.models.OneLayer import OneLayerNet
from src.models.SCNN import SCNN
from src.data.data_loading.HFDataloader import initialize_dataloaders
from src.training.model_testing import model_testing
from src.training.batch_preprocessing import prepare_image_batch, prepare_sequence_batch
from src.config.training_config import TrainingConfig
from src.training.utils import load_model
# logging
from src.infrastructure.logger import init_logger, get_logger, DEBUG as LOGGING_DEBUG

from src.utils.resolvers import (
	MODEL_REGISTRY,
	BATCH_PREPARATION_REGISTRY,
	_extract_class_name,
	_load_config_from_artifacts,
	_build_test_dataloader,
	_resolve_model_class,
	_resolve_batch_preparation_fn,
)


def _parse_model_args(model_args: str | None) -> dict:
	if not model_args:
		return {}
	parsed = ast.literal_eval(model_args)
	if not isinstance(parsed, dict):
		raise ValueError("--model-args must evaluate to a Python dict, e.g. '{\"input_size\": 168}'.")
	return parsed


def _build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Run model testing and save confusion matrix.")
	parser.add_argument("--checkpoint", required=True, help="Path to checkpoint (.pth/.pt).")
	parser.add_argument("--config", default=None, help="Optional training config path (.pt or .json).")
	parser.add_argument(
		"--output-dir",
		default=None,
		help="Results directory. Defaults to test_results or test_results_scrambled next to the checkpoint.",
	)
	parser.add_argument(
		"--splits",
		nargs="+",
		default=["test"],
		help="Names of the splits to test on.",
	)
	parser.add_argument(
		"--model-class",
		default=None,
		choices=sorted(MODEL_REGISTRY.keys()),
		help="Model class name. If omitted, inferred from training config.",
	)
	parser.add_argument(
		"--model-args",
		default=None,
		help="Model kwargs as a Python dict string, e.g. '{\"input_size\": 168, \"dropout_rate\": 0.2}'.",
	)
 
	parser.add_argument("--dataset-location", default=None, help="Override dataset location from config.")
	parser.add_argument("--dataset-size", type=float, default=1, help="Override dataset fraction (0, 1].")
	parser.add_argument("--batch-size", type=int, default=None, help="Override evaluation batch size.")
	parser.add_argument("--num-cpus", type=int, default=None, help="Override dataloader worker count.")
	parser.add_argument("--max-batches", type=int, default=None, help="Cap number of test batches.")
	parser.add_argument("--scramble-eval", action=argparse.BooleanOptionalAction, default=None,
	                    help="Override the checkpoint's evaluation scrambling setting for the selected splits.")

	parser.add_argument(
		"--device",
		default="auto",
		choices=["auto", "cpu", "cuda"],
		help="Execution device. auto selects cuda when available.",
	)
	return parser


def test_model() -> None:
	load_dotenv()
	args = _build_parser().parse_args()

	checkpoint_path = os.path.abspath(args.checkpoint)
	checkpoint_dir = os.path.dirname(checkpoint_path)
	logging = init_logger(model_dir=checkpoint_dir, log_mode=LOGGING_DEBUG, log_file="test_debug.log")
	if not os.path.exists(checkpoint_path):
		raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

	# Recover the saved training settings before applying explicit evaluation overrides.
	config = _load_config_from_artifacts(args.config, checkpoint_path)

	if config is None:
		if not args.model_class:
			raise ValueError(
				"No training config found. Provide --config or set --model-class/--model-args explicitly."
			)
		config = TrainingConfig(model_class=args.model_class, model_args=_parse_model_args(args.model_args))

	inferred_model_name = _extract_class_name(config.model_class)
	model_name = args.model_class or inferred_model_name
	if not model_name:
		raise ValueError("Could not determine model class. Provide --model-class.")

	if args.model_args is not None:
		config.model_args = _parse_model_args(args.model_args)
	if config.model_args is None:
		config.model_args = {}

	if args.dataset_size is not None:
		if (args.dataset_size <= 0 or args.dataset_size > 1):
			raise ValueError("Invalid dataset size. Must be between 0 and 1.")
		config.dataset_size = args.dataset_size
	if args.batch_size is not None:
		config.batch_size = args.batch_size
	if args.num_cpus is not None:
		config.num_cpus = args.num_cpus
	if args.scramble_eval is not None:
		config.scramble_eval = args.scramble_eval

	if args.output_dir is None:
		results_dir = "test_results_scrambled" if config.scramble_eval else "test_results"
		args.output_dir = os.path.join(checkpoint_dir, results_dir)

	if args.device == "auto":
		device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	else:
		device = torch.device(args.device)
	if device.type == "cuda" and not torch.cuda.is_available():
		raise RuntimeError("CUDA requested but is not available.")

	# Restore the trained weights and bind preprocessing to the training statistics.
	model_class = _resolve_model_class(model_name)
	model = load_model(
		checkpoint_path,
		device=device,
		model_class=model_class,
		model_args=config.model_args,
	)

	criterion = config.criterion() if config.criterion else torch.nn.CrossEntropyLoss()
	batch_preparation_fn = config.configure_batch_preparation(
		_resolve_batch_preparation_fn(config, model_name)
	)
	test_loaders = _build_test_dataloader(config, splits=args.splits )
	logging.info(f"Evaluating checkpoint: {checkpoint_path}")
	logging.info(f"Model: {model_name} with args={config.model_args}")
	logging.info(f"Batch size: {config.batch_size}, num_cpus: {config.num_cpus}")
	logging.info(f"Device: {device}")
	logging.info(f"Evaluation scrambling: {config.scramble_eval}")

	# Keep predictions and confusion matrices separate for each evaluation split.
	for split in args.splits:
		logging.info(f"Testing on split: {split}")
		test_loader = test_loaders[split]
		output_dir = os.path.join(args.output_dir, split)
		os.makedirs(output_dir, exist_ok=True)

		model_testing(
			model=model,
			testloader=test_loader,
			criterion=criterion,
			device=device,
			output_dir=output_dir,
			max_batches=args.max_batches,
			split_name=split,
			batch_preparation_fn=batch_preparation_fn,
			log_every_n_batches=config.log_every_n_batches,
			scramble=config.scramble_eval,
		)

	logging.info(f"Testing complete. output saved to {args.output_dir}")


if __name__ == "__main__":
	test_model()
