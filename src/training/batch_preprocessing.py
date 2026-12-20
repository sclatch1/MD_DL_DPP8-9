"""Convert molecular coordinate batches into model-ready tensors.

Image models receive ``[B, 3, 168, 168]`` tensors, while sequence models
receive ``[B, T, 3]`` coordinate sequences. Both paths preserve
the valid-atom count so padded coordinates do not affect normalization.
"""

import hashlib
import json
import math
from pathlib import Path

import torch
from src.training.LabelEncoder import LabelEncoder

label_encoder = LabelEncoder()
REFERENCE_TRANSLATION_RADIUS = 70.0  # Translation sphere diameter: 140 coordinate units.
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


def _make_seeded_generator(seed, device):
    """Create a device-local deterministic generator when ``seed`` is provided."""
    if seed is None:
        return None
    generator = torch.Generator(device=torch.device(device).type)
    generator.manual_seed(int(seed))
    return generator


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


def rotate_coordinates(coords, num_atoms, *, generator=None, directions=None):
    """Rotate valid atoms so the first-atom axis points in a random direction."""
    device = coords.device
    batch_size, seq_len, _ = coords.shape
    rand_kwargs = dict(device=device, dtype=coords.dtype)
    if generator is not None:
        rand_kwargs["generator"] = generator

    n_real = num_atoms.to(device=device, dtype=torch.long).clamp(min=1, max=seq_len)
    atom_idx = torch.arange(seq_len, device=device).unsqueeze(0)
    valid_mask = (atom_idx < n_real.unsqueeze(1)).unsqueeze(-1)

    rotated = coords
    if seq_len >= 2:
        has_two_atoms = n_real >= 2
        # Apply random rotation only to samples with at least two valid atoms. Samples with fewer than two valid atoms remain unchanged.
        if bool(has_two_atoms.any()):
            # Compute the unit vector from the first to the second atom for each sample.
            vectors = coords[:, 1, :] - coords[:, 0, :]
            vectors = vectors / torch.linalg.norm(vectors, dim=1, keepdim=True).clamp_min(1e-8)

            # Choose a target direction per frame.
            random_vectors = directions if directions is not None else torch.randn(batch_size, 3, **rand_kwargs)
            random_vectors = random_vectors / torch.linalg.norm(random_vectors, dim=1, keepdim=True).clamp_min(1e-8)

            # For unit directions a and b, v = a \times b is perpendicular to both.
            # Its length gives sin(theta), and their dot product gives cos(theta).
            v = torch.cross(vectors, random_vectors, dim=1)
            c = (vectors * random_vectors).sum(dim=1)
            s = torch.linalg.norm(v, dim=1)
            valid_rotation = has_two_atoms & (s >= 1e-8)
            axis = torch.zeros_like(v)
            axis[valid_rotation] = v[valid_rotation] / s[valid_rotation].unsqueeze(1)

            # Build the skew-symmetric matrix K so Kx = axis \times x.
            kmat = torch.zeros(batch_size, 3, 3, dtype=coords.dtype, device=device)
            kmat[:, 0, 1] = -axis[:, 2]
            kmat[:, 0, 2] = axis[:, 1]
            kmat[:, 1, 0] = axis[:, 2]
            kmat[:, 1, 2] = -axis[:, 0]
            kmat[:, 2, 0] = -axis[:, 1]
            kmat[:, 2, 1] = axis[:, 0]
            kmat_sq = torch.bmm(kmat, kmat)
            eye = torch.eye(3, dtype=coords.dtype, device=device).unsqueeze(0).expand(batch_size, -1, -1)
            # Rodrigues' formula for a unit axis: R = I + sin(theta) K + (1 - cos(theta)) K^2.
            # Use the identity if the cross product is too small to define an axis.
            rotation = eye + s[:, None, None] * kmat + (1.0 - c)[:, None, None] * kmat_sq
            rotation = torch.where(valid_rotation.view(-1, 1, 1), rotation, eye)

            # Atoms are rows, so multiply by R^T on the right to rotate the whole
            # frame with one matrix. Restore padding after the multiplication.
            rotated = torch.bmm(coords, rotation.transpose(1, 2))
            rotated = torch.where(valid_mask, rotated, coords)

    return rotated


def translate_coordinates(coords, num_atoms, *, radius=REFERENCE_TRANSLATION_RADIUS,
                          generator=None, points=None):
    """Place each valid-atom centroid at a random point inside a sphere."""
    if not math.isfinite(radius) or radius < 0:
        raise ValueError("translation radius must be finite and nonnegative")
    batch_size, seq_len, _ = coords.shape
    rand_kwargs = dict(device=coords.device, dtype=coords.dtype)
    if generator is not None:
        rand_kwargs["generator"] = generator
    n_real = num_atoms.to(device=coords.device, dtype=torch.long).clamp(min=1, max=seq_len)
    valid_mask = (torch.arange(seq_len, device=coords.device).unsqueeze(0)
                  < n_real.unsqueeze(1)).unsqueeze(-1)

    # Scale the unit-ball point to a target centroid in angstroms.
    # The radius bounds the centroid's distance from the origin. Atoms can lie farther out.
    if points is None:
        points = _sample_unit_ball_points(batch_size, **rand_kwargs)
    random_points = points * radius

    denom = n_real.to(dtype=coords.dtype).unsqueeze(1)
    com = (coords * valid_mask.to(dtype=coords.dtype)).sum(dim=1) / denom

    # Here com is the geometric centroid. Adding the same shift to every atom
    # moves the centroid to the target while preserving all interatomic distances.
    shifts = random_points - com
    translated = coords + shifts.unsqueeze(1)
    return torch.where(valid_mask, translated, coords)


def _sample_unit_ball_points(count, **kwargs):
    directions = torch.randn(count, 3, **kwargs)
    directions = torch.nn.functional.normalize(directions, dim=1)
    # A ball of radius r occupies a fraction r^3 of the unit ball.
    # For U uniform on [0, 1], r = U^(1/3) gives uniform sampling by volume.
    return directions * torch.rand(count, 1, **kwargs).pow(1 / 3)


def generate_shard_scramble_targets(filename, count):
    """Generate fixed rotation targets and unit-ball offsets once per shard."""
    # The filename gives a repeatable seed. Each shard row gets the same
    # targets on every load, even when the training order changes.
    digest = hashlib.sha256(filename.encode()).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little"))

    directions = torch.randn(count, 3, generator=generator)
    return torch.cat((directions, _sample_unit_ball_points(count, generator=generator)), dim=1)


def _valid_atom_mask(coords, num_atoms):
    indices = torch.arange(coords.size(1), device=coords.device)
    return (indices < num_atoms.reshape(-1, 1)).unsqueeze(-1)


def _center_coordinates(coords, num_atoms):
    mask = _valid_atom_mask(coords, num_atoms)
    valid = torch.where(mask, coords, 0.)

    # We calculate the geometric centroid of the molecule by averaging the coordinates of all valid atoms.
    centroid = valid.sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)

    # We then subtract this centroid from every atom.
    centered = torch.where(mask, valid - centroid, 0.)
    return centered


def scramble_coordinates(coords, num_atoms, *, seed=None, transforms=None,
                         translation_radius=REFERENCE_TRANSLATION_RADIUS, rotate=True, translate=True):
    """Center each frame, then apply the selected rotation and translation."""
    # A seed makes on-the-fly sampling reproducible when no targets are supplied.
    generator = _make_seeded_generator(seed, coords.device)

    # Step 1: Move the centroid c of the N real atoms to the origin.
    # c = (1/N) \sum_{i=1}^{N} p_i. Subtract c from each atom and zero the padding.
    centered = _center_coordinates(coords, num_atoms)

    # Each frame has six stored values. Split [B, 6] along the columns
    # (dim=1) into two [B, 3] tensors, where B is the batch size.
    #   directions = transforms[:, :3]  -> target direction for rotation
    #   points     = transforms[:, 3:]  -> target centroid in the unit ball
    # If transforms is None, each enabled helper samples its own target.
    directions, points = (None, None) if transforms is None else transforms.chunk(2, dim=1)

    # Step 2: Rotate the whole frame around the origin so the vector from
    # atom 1 to atom 2 points in the target direction.
    if rotate:
        centered = rotate_coordinates(centered, num_atoms, generator=generator, directions=directions)

    # Step 3: Place the centroid at t = translation_radius * points.
    # The full rigid transformation is p_i' = R(p_i - c) + t.
    # Disabling rotation gives R = I. Disabling translation leaves t = 0.
    if translate:
        return translate_coordinates(centered, num_atoms, radius=translation_radius,
                                     generator=generator, points=points)
    return centered


def load_model_channel_stats(model_name):
    """Load the training-set XYZ mean and one scale shared by all three axes."""
    filename = {"SCNN": "scrambled.json", "DCNN": "unscrambled.json"}[model_name]
    path = Path(__file__).resolve().parents[2] / "data_statistics" / filename
    stats = json.loads(path.read_text())["shared_std"]
    # The unscrambled statistics were measured on raw, uncentered coordinates.
    if model_name == "DCNN":
        stats["center_frames"] = False
    return stats


def _prepare_batch_coordinates(batch, device, scramble, seed=None, *, rotate=True, translate=True,
                               center_frames=True):
    coords = _coords_to_tensor(batch["data"], device)
    counts = _resolve_atom_counts(batch.get("num_atoms"), coords, device)

    if scramble:
        # An explicit seed overrides the per-frame transforms stored with the batch.
        transforms = batch.get("transforms") if seed is None else None
        if transforms is not None:
            transforms = transforms.to(device, non_blocking=True)
        coords = scramble_coordinates(coords, counts, seed=seed, transforms=transforms,
                                      rotate=rotate, translate=translate)
    elif center_frames:
        # Preserve frame centering for existing checkpoints.
        coords = _center_coordinates(coords, counts)
    return coords, counts


@torch.no_grad()
def compute_training_channel_stats(loader, device, *, scramble=True, rotate=True, translate=True):
    """Fit population moments over positioned training atoms, excluding padding."""
    # Accumulate one atom count, three channel sums and three sums of squares.
    moments = torch.zeros(7, dtype=torch.float64)
    for batch in loader:
        coords, counts = _prepare_batch_coordinates(
            batch, device, scramble, rotate=rotate, translate=translate
        )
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
                           *, channel_stats=None, rotate=True, translate=True):
    """Standardize valid atoms with the saved shared or legacy per-axis scale."""
    coords, counts = _prepare_batch_coordinates(
        batch, device, scramble, seed, rotate=rotate, translate=translate,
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
                        *, channel_stats=None, rotate=True, translate=True):
    """Pack the same positioned XYZ sequence into a channel-first image."""
    coords, labels = prepare_sequence_batch(batch, device, scramble, log_every_steps, seed,
                                            channel_stats=channel_stats, rotate=rotate, translate=translate)
    counts = _resolve_atom_counts(batch.get("num_atoms"), coords, device)
    # Step 5: For image models, pack one atom per pixel with XYZ as channels.
    return pack_xyz_as_image(coords, counts), labels


# Existing walkthrough notebooks import these names directly.
prepare_model_batch = prepare_image_batch
_coords_to_rgb = pack_xyz_as_image
_num_atoms_to_tensor = _resolve_atom_counts
