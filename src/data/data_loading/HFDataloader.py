"""Build PyTorch dataloaders from the project’s cached safetensor splits."""

import multiprocessing as mp

from src.data.data_loading.SafetensorsDataset import ShardedSafetensorsDataset
mp.set_start_method('spawn', force=True)
import shutil

import os
import torch
torch.multiprocessing.set_sharing_strategy('file_system')
from src.infrastructure.dotenvManager import dotenvManager
from src.config.training_config import TrainingConfig
from src.infrastructure.logger import get_logger
logging = get_logger()


def _effective_worker_count(requested_cpus: int) -> int:
    """Use physical-core-like worker count on hyperthreaded systems."""
    requested = max(1, int(requested_cpus))
    return max(1, requested // 2)


# Define a type for the dataloader dict
DataLoaderDict = dict[str, torch.utils.data.DataLoader]


class ShuffledShardSampler(torch.utils.data.Sampler):
    """Shuffle each epoch while keeping reads of the same shard together."""

    def __init__(self, dataset, seed):
        self.starts = [*dataset.shard_start_idx.values(), len(dataset)]
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return self.starts[-1]

    def __iter__(self):
        # Visit each shard once per pass so shuffled frames still benefit from the shard cache.
        order = torch.randperm(len(self.starts) - 1, generator=self.generator)
        for shard in order.tolist():
            start, end = self.starts[shard:shard + 2]
            # Convert the shuffled local offsets back to dataset indices.
            offsets = torch.randperm(end - start, generator=self.generator)
            yield from (start + offsets).tolist()


def initialize_dataloaders(config: TrainingConfig, dotenv_manager: dotenvManager= None, splits=None) -> DataLoaderDict:
    """Create one PyTorch dataloader per requested dataset split.

    The cache must contain sharded safetensors with ``data``, ``labels``, and
    ``num_atoms`` fields. ``config.dataset_size`` limits each split, while
    ``config.batch_size`` and ``config.num_cpus`` control batching and worker
    count. ``keep_all_columns`` are retained for API
    compatibility with older loader implementations.

    Returns:
        Mapping from split names such as ``train`` and ``val`` to
        configured ``torch.utils.data.DataLoader`` instances.
    """
    if splits is None:
        splits = ['train', 'val', 'test']
    if dotenv_manager is None:
        dotenv_manager = dotenvManager()

    logging.info("\t...initializing_dataloader complete")
    logging.info("\tPre-encoding labels and packing coordinates into fixed-size tensors in dataset artifacts...")
    requested_workers = max(1, int(config.num_cpus))
    safetensors_directory = dotenv_manager.get_safetensors_directory()

    logging.info(f"\tLoading cached safetensors from {safetensors_directory}...")
    requested_workers = max(1, int(config.num_cpus))
    dataloader_workers = _effective_worker_count(requested_workers)
    logging.info(
        f"\tUsing {dataloader_workers} DataLoader workers for packed large-tensor batches "
        f"(requested {requested_workers}, hyperthread-aware)."
    )
    dataloader_args = {
        "batch_size": config.batch_size,
        "num_workers": dataloader_workers,
        "persistent_workers": dataloader_workers > 0,
        "pin_memory": True,  # ← Enable for faster CPU→GPU transfer
        "prefetch_factor": 4 if dataloader_workers > 0 else None,
    }
    dataloader_dict = {}
    for split in splits:
        logging.debug(f"\t\tLoading cached safetensors for {split} split from {safetensors_directory}...")
        logging.debug(f"Creating SafetensorsDataset for {split} split with batch size {config.batch_size} and num_workers {dataloader_workers}, fraction {config.dataset_size}...")
        ds = ShardedSafetensorsDataset(safetensors_directory, split, fraction=config.dataset_size)
        logging.info(f"\t\tCreating dataloader for {split} split with batch size {config.batch_size} and num_workers {dataloader_workers}...")

        # Use the seeded sampler only for training. Evaluation retains the stored order.
        sampler = None
        if split == "train" and config.seed is not None:
            sampler = ShuffledShardSampler(ds, config.seed)
        dataloader = torch.utils.data.DataLoader(dataset=ds, sampler=sampler, **dataloader_args)
        dataloader_dict[split] = dataloader

    return dataloader_dict




