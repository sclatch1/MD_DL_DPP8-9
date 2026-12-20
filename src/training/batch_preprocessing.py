"""Convert molecular coordinate batches into model-ready tensors.

Image models receive ``[B, 3, 168, 168]`` tensors, while sequence models
receive ``[B, T, 3]`` coordinate sequences. Both paths preserve
the valid-atom count so padded coordinates do not affect normalization.
"""

import json
from pathlib import Path

import torch

# Re-export the shared geometry helpers for existing preprocessing callers.
from src.scramble.coordinates import (
    REFERENCE_TRANSLATION_RADIUS, _center_coordinates, _make_seeded_generator,
    _valid_atom_mask, generate_shard_scramble_targets, rotate_coordinates,
    scramble_coordinates, translate_coordinates,
)
from src.training.LabelEncoder import LabelEncoder

label_encoder = LabelEncoder()
TARGET_SIZE = 168
TARGET_PIXELS = TARGET_SIZE * TARGET_SIZE


def _labels_to_tensor(labels, device):
    """Convert numeric or string labels to a ``torch.long`` device tensor."""
    if torch.is_tensor(labels):
        return labels.to(device=device, dtype=torch.long, non_blocking=True)

    if isinstance(labels, (list, tuple)):
        if len(labels) == 0:
            return torch.empty(0, dtype=torch.long, device=device)
        first = labels[0]
        if isinstance(first, str):
            encoded = label_encoder.encode_labels(labels)
            return torch.tensor(encoded, dtype=torch.long, device=device)
        return torch.as_tensor(labels, dtype=torch.long, device=device)

    # Scalar label fallback.
    if isinstance(labels, str):
        return torch.tensor([label_encoder.encode_label(labels)], dtype=torch.long, device=device)
    try:
        return torch.tensor([int(labels)], dtype=torch.long, device=device)
    except Exception as exc:
        raise ValueError(
            f"Unsupported label type: {type(labels)}. Expected tensor, list, tuple, numeric scalar, or string."
        ) from exc


def _coords_to_tensor(batch_data, device):
    """Convert supported collated coordinate formats to ``[B, T, 3]``."""
    # Accept already-materialized tensors first to avoid extra copies.
    if torch.is_tensor(batch_data):
        return batch_data.to(device=device, dtype=torch.float32, non_blocking=True)

    # If the dataset yields a list of tensors, stack them into a single batch.
    if isinstance(batch_data, (list, tuple)) and len(batch_data) > 0 and torch.is_tensor(batch_data[0]):
        return torch.stack([x.to(dtype=torch.float32) for x in batch_data], dim=0).to(device=device, non_blocking=True)

    # Fast path for pre-packed fixed-shape batches such as [B, TARGET_PIXELS, 3].
    if isinstance(batch_data, (list, tuple)) and len(batch_data) > 0:
        try:
            packed = torch.as_tensor(batch_data, dtype=torch.float32)
            if packed.ndim == 3 and packed.shape[-1] == 3:
                return packed.to(device=device, non_blocking=True)
        except Exception:
            pass
    raise ValueError(f"Unsupported batch data format: {type(batch_data)} with element type {type(batch_data[0]) if isinstance(batch_data, (list, tuple)) and len(batch_data) > 0 else 'N/A'}. Expected tensor or list/tuple of tensors.")


def _resolve_atom_counts(num_atoms, coords, device):
    """Return one valid-atom count per sample, defaulting to sequence length."""
    # If the batch does not carry atom counts, assume the full sequence length.
    if num_atoms is None:
        return torch.full((coords.shape[0],), coords.shape[1], dtype=torch.long, device=device)
    if torch.is_tensor(num_atoms):
        return num_atoms.to(device=device, dtype=torch.long, non_blocking=True)
    return torch.as_tensor(num_atoms, dtype=torch.long, device=device)


def _rodrigues_rotation_matrix(vector, random_vector, device):
    """Build a 3D rotation matrix aligning one unit vector with another."""
    v = torch.cross(vector, random_vector, dim=0)
    c = torch.dot(vector, random_vector)
    s = torch.linalg.norm(v)
    if s < 1e-8:
        return torch.eye(3, dtype=vector.dtype, device=device)
    v = v / s
    kmat = torch.tensor(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=vector.dtype,
        device=device,
    )
    kmat_sq = kmat @ kmat
    # K uses a unit axis: Rodrigues' coefficients are sin(theta), 1-cos(theta).
    return torch.eye(3, dtype=vector.dtype, device=device) + s * kmat + (1.0 - c) * kmat_sq


def load_model_channel_stats(model_name):
    """Load the training-set XYZ mean and one scale shared by all three axes."""
    filename = {"SCNN": "scrambled.json", "DCNN": "unscrambled.json"}[model_name]
    path = Path(__file__).resolve().parents[2] / "data_statistics" / filename
    stats = json.loads(path.read_text())["shared_std"]
    # The unscrambled statistics were measured on raw, uncentered coordinates.
    if model_name == "DCNN":
        stats["center_frames"] = False
    return stats


def _prepare_batch_coordinates(batch, device, scramble, seed=None, *, center_frames=True):
    coords = _coords_to_tensor(batch["data"], device)
    counts = _resolve_atom_counts(batch.get("num_atoms"), coords, device)

    if scramble:
        # An explicit seed overrides the per-frame transforms stored with the batch.
        transforms = batch.get("transforms") if seed is None else None
        if transforms is not None:
            transforms = transforms.to(device, non_blocking=True)
        coords = scramble_coordinates(coords, counts, seed=seed, transforms=transforms)
    elif center_frames:
        # Preserve frame centering for existing checkpoints.
        coords = _center_coordinates(coords, counts)
    return coords, counts


@torch.no_grad()
def compute_training_channel_stats(loader, device, *, scramble=True):
    """Fit population moments over positioned training atoms, excluding padding."""
    # Accumulate one atom count, three channel sums and three sums of squares.
    moments = torch.zeros(7, dtype=torch.float64)
    for batch in loader:
        coords, counts = _prepare_batch_coordinates(batch, device, scramble)
        # Positioning zeros padding. Reduce on device and accumulate in float64 on CPU.
        moments += torch.cat((counts.sum().reshape(1), coords.sum((0, 1)),
                              coords.square().sum((0, 1)))).cpu().double()

    if moments[0] <= 0 or not torch.isfinite(moments).all():
        raise ValueError("Expected finite training coordinates and at least one atom")

    # Use the population variance and guard against roundoff near zero.
    mean = moments[1:4] / moments[0]
    std = (moments[4:] / moments[0] - mean.square()).clamp_min(0).sqrt()
    return {"mean": mean.tolist(), "std": std.tolist()}


def prepare_sequence_batch(batch, device, scramble=False, log_every_steps=0, seed=None,
                           *, channel_stats=None):
    """Standardize valid atoms with the saved shared or legacy per-axis scale."""
    coords, counts = _prepare_batch_coordinates(
        batch, device, scramble, seed,
        center_frames=(channel_stats or {}).get("center_frames", True),
    )

    # Step 4: Standardize each XYZ channel using training statistics, keeping padding zero.
    if channel_stats is not None:
        mean = coords.new_tensor(channel_stats["mean"])
        std = coords.new_tensor(channel_stats["std"])
        coords = torch.where(_valid_atom_mask(coords, counts), (coords - mean) / (std + 1e-6), 0.)
    return coords.contiguous(), _labels_to_tensor(batch["labels"], device)


def pack_xyz_as_image(coords, num_atoms):
    # Keep atom order so flattening the image recovers the original coordinate sequence.
    atoms = coords[:, :TARGET_PIXELS]
    atoms = torch.where(_valid_atom_mask(atoms, num_atoms), atoms, 0.)
    packed = torch.nn.functional.pad(atoms, (0, 0, 0, TARGET_PIXELS - atoms.size(1)))
    # Move XYZ to the channel axis expected by the convolutional layers.
    return packed.reshape(len(coords), TARGET_SIZE, TARGET_SIZE, 3).permute(0, 3, 1, 2).contiguous()


def prepare_image_batch(batch, device, scramble=False, log_every_steps=0, seed=None,
                        *, channel_stats=None):
    """Pack the same positioned XYZ sequence into a channel-first image."""
    coords, labels = prepare_sequence_batch(batch, device, scramble, log_every_steps, seed,
                                            channel_stats=channel_stats)
    counts = _resolve_atom_counts(batch.get("num_atoms"), coords, device)
    # Step 5: For image models, pack one atom per pixel with XYZ as channels.
    return pack_xyz_as_image(coords, counts), labels


# Existing walkthrough notebooks import these names directly.
prepare_model_batch = prepare_image_batch
_coords_to_rgb = pack_xyz_as_image
_num_atoms_to_tensor = _resolve_atom_counts
