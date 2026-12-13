"""Convert molecular coordinate batches into model-ready tensors.

Image models receive ``[B, 3, 168, 168]`` tensors, while sequence models
receive ``[B, T, 3]`` coordinate sequences. Both paths preserve
the valid-atom count so padded coordinates do not affect normalization.
"""

import math
import time

import torch
from src.training.LabelEncoder import LabelEncoder

label_encoder = LabelEncoder()
TRANSLATION_LIMIT = 70.0
REFERENCE_TRANSLATION_RADIUS = 45.0
TARGET_SIZE = 168
TARGET_PIXELS = TARGET_SIZE * TARGET_SIZE

from src.infrastructure.logger import get_logger
logging = get_logger() 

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



def _num_atoms_to_tensor(num_atoms, coords, device):
    """Return one valid-atom count per sample, defaulting to sequence length."""
    # If the batch does not carry atom counts, assume the full sequence length.
    if num_atoms is None:
        return torch.full((coords.shape[0],), coords.shape[1], dtype=torch.long, device=device)
    if torch.is_tensor(num_atoms):
        return num_atoms.to(device=device, dtype=torch.long, non_blocking=True)
    return torch.as_tensor(num_atoms, dtype=torch.long, device=device)


def _make_generator(seed, device):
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


def rotate_coordinates(coords, num_atoms, *, generator=None):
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

            # Generate random unit vectors for each sample to define a rotation axis.
            random_vectors = torch.randn(batch_size, 3, **rand_kwargs)
            random_vectors = random_vectors / torch.linalg.norm(random_vectors, dim=1, keepdim=True).clamp_min(1e-8)

            # Compute the rotation matrix for each sample using Rodrigues' rotation formula.
            v = torch.cross(vectors, random_vectors, dim=1)
            c = (vectors * random_vectors).sum(dim=1)
            s = torch.linalg.norm(v, dim=1)
            valid_rotation = has_two_atoms & (s >= 1e-8)
            axis = torch.zeros_like(v)
            axis[valid_rotation] = v[valid_rotation] / s[valid_rotation].unsqueeze(1)

            # Compute the rotation matrix for each sample using Rodrigues' rotation formula.
            kmat = torch.zeros(batch_size, 3, 3, dtype=coords.dtype, device=device)
            kmat[:, 0, 1] = -axis[:, 2]
            kmat[:, 0, 2] = axis[:, 1]
            kmat[:, 1, 0] = axis[:, 2]
            kmat[:, 1, 2] = -axis[:, 0]
            kmat[:, 2, 0] = -axis[:, 1]
            kmat[:, 2, 1] = axis[:, 0]
            kmat_sq = torch.bmm(kmat, kmat)
            eye = torch.eye(3, dtype=coords.dtype, device=device).unsqueeze(0).expand(batch_size, -1, -1)
            # K uses normalized axes, so do not divide by sin(theta) squared.
            rotation = eye + s[:, None, None] * kmat + (1.0 - c)[:, None, None] * kmat_sq
            rotation = torch.where(valid_rotation.view(-1, 1, 1), rotation, eye)

            # Rotate only the real atoms; padded positions stay untouched.
            rotated = torch.bmm(coords, rotation.transpose(1, 2))
            rotated = torch.where(valid_mask, rotated, coords)

    return rotated


def translate_coordinates(coords, num_atoms, *, radius=REFERENCE_TRANSLATION_RADIUS,
                          sphere=True, generator=None):
    """Place each valid-atom centroid at a random point inside a sphere or cube."""
    if not math.isfinite(radius) or radius < 0:
        raise ValueError("translation radius must be finite and nonnegative")
    batch_size, seq_len, _ = coords.shape
    rand_kwargs = dict(device=coords.device, dtype=coords.dtype)
    if generator is not None:
        rand_kwargs["generator"] = generator
    n_real = num_atoms.to(device=coords.device, dtype=torch.long).clamp(min=1, max=seq_len)
    valid_mask = (torch.arange(seq_len, device=coords.device).unsqueeze(0)
                  < n_real.unsqueeze(1)).unsqueeze(-1)

    if sphere:
        # A uniform direction and the cube root of a uniform radius yield a
        # uniform point in the ball, as in the reference rejection sampler.
        directions = torch.randn(batch_size, 3, **rand_kwargs)
        directions = directions / directions.norm(dim=1, keepdim=True).clamp_min(1e-8)
        distances = torch.rand(batch_size, 1, **rand_kwargs).pow(1.0 / 3.0) * radius
        random_points = directions * distances
    else:
        random_points = (torch.rand(batch_size, 3, **rand_kwargs) * 2.0 - 1.0) * radius
    denom = n_real.to(dtype=coords.dtype).unsqueeze(1)
    com = (coords * valid_mask.to(dtype=coords.dtype)).sum(dim=1) / denom
    shifts = random_points - com
    translated = coords + shifts.unsqueeze(1)
    return torch.where(valid_mask, translated, coords)


def _scramble_in_place(coords, num_atoms, diameter=2 * TRANSLATION_LIMIT, seed=None):
    """Preserve the previous cube-based scramble for legacy RGB experiments."""
    generator = _make_generator(seed, coords.device)
    rotated = rotate_coordinates(coords, num_atoms, generator=generator)
    coords.copy_(translate_coordinates(rotated, num_atoms, radius=diameter / 2.0,
                                       sphere=False, generator=generator))


def _atom_mask(coords, num_atoms):
    indices = torch.arange(coords.size(1), device=coords.device)
    return (indices < num_atoms.reshape(-1, 1)).unsqueeze(-1)


def _center_coordinates(coords, num_atoms):
    mask = _atom_mask(coords, num_atoms)
    valid = torch.where(mask, coords, 0.)
    centroid = valid.sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
    centered = torch.where(mask, valid - centroid, 0.)
    return centered


def apply_transformation(coords, num_atoms, *, seed=None,
                         translation_radius=REFERENCE_TRANSLATION_RADIUS):
    """Center, rotate, then translate inside the reference radius-45 sphere."""
    generator = _make_generator(seed, coords.device)
    centered = _center_coordinates(coords, num_atoms)
    rotated = rotate_coordinates(centered, num_atoms, generator=generator)
    return translate_coordinates(rotated, num_atoms, radius=translation_radius,
                                 generator=generator)


def _position_coordinates(coords, num_atoms, scramble, seed):
    # Evaluation uses the same reference origin with zero translation.
    if scramble:
        return apply_transformation(coords, num_atoms, seed=seed)
    return _center_coordinates(coords, num_atoms)


def _radius(centered):
    return centered.norm(dim=-1, keepdim=True).amax(dim=1, keepdim=True)


@torch.no_grad()
def training_radius(loader, device):
    """Fit one scale using only training frames, streaming one batch at a time."""
    maximum = torch.zeros((), device=device)
    for batch in loader:
        coords = _coords_to_tensor(batch["data"], device)
        counts = _num_atoms_to_tensor(batch.get("num_atoms"), coords, device)
        centered = _center_coordinates(coords, counts)
        maximum = torch.maximum(maximum, _radius(centered).amax())
    radius = maximum.item()
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Training frames must have a finite positive maximum radius")
    return radius


def _coords_to_sequence(coords, num_atoms, *, normalize=True, global_radius=None):
    """Encode already positioned coordinates without moving their centroid."""
    mask = _atom_mask(coords, num_atoms)
    valid = torch.where(mask, coords, 0.)
    if not normalize:
        return valid.contiguous()
    if global_radius is None:
        radius = _radius(_center_coordinates(coords, num_atoms))
    else:
        radius = float(global_radius)
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("global_radius must be finite and positive")
    # Reserve room for the sampled translation on every axis.
    scale = radius + TRANSLATION_LIMIT
    return torch.where(mask, (valid / scale + 1.) * 0.5, 0.).contiguous()


def _coords_to_rgb(coords, num_atoms, *, normalize=True, global_radius=None):
    atoms = _coords_to_sequence(coords[:, :TARGET_PIXELS], num_atoms,
                                normalize=normalize, global_radius=global_radius)
    packed = torch.nn.functional.pad(atoms, (0, 0, 0, TARGET_PIXELS - atoms.size(1)))
    return packed.reshape(len(coords), TARGET_SIZE, TARGET_SIZE, 3).permute(0, 3, 1, 2).contiguous()


def _coords_to_rgb_legacy(coords, num_atoms):
    """Reproduce the previous per-frame, per-channel min/max RGB encoding."""
    batch_size, current_len, _ = coords.shape
    out = torch.zeros((batch_size, TARGET_PIXELS, 3), dtype=coords.dtype, device=coords.device)
    copy_len = min(current_len, TARGET_PIXELS)
    out[:, :copy_len, :] = coords[:, :copy_len, :]

    n_real = num_atoms.to(device=coords.device, dtype=torch.long).clamp(min=1, max=copy_len)
    pixel_idx = torch.arange(TARGET_PIXELS, device=coords.device).unsqueeze(0)
    valid_mask = (pixel_idx < n_real.unsqueeze(1)).unsqueeze(-1)
    finfo = torch.finfo(out.dtype)
    coords_min = torch.where(valid_mask, out, torch.full_like(out, finfo.max)).min(dim=1).values
    coords_max = torch.where(valid_mask, out, torch.full_like(out, finfo.min)).max(dim=1).values
    coords_range = (coords_max - coords_min).clamp_min(1e-8)
    out = (out - coords_min.unsqueeze(1)) / coords_range.unsqueeze(1)
    out = torch.where(valid_mask, out, torch.zeros_like(out))
    return out.view(batch_size, TARGET_SIZE, TARGET_SIZE, 3).permute(0, 3, 1, 2).contiguous()


def prepare_model_batch(batch, device, scramble=False, log_every_steps=0, seed=None, *, normalize=True, global_radius=None, legacy_rgb_normalization=False):
    """Prepare one collated batch for image models.

    Returns ``(images, labels)`` where images have shape ``[B, 3, 168, 168]``.
    When enabled, ``scramble`` applies deterministic geometric augmentation
    controlled by ``seed``. Optional timing is emitted every ``log_every_steps``
    calls.
    """
    
    timings = {}
    
    # Step 1: Get labels
    t0 = time.time()
    labels = _labels_to_tensor(batch["labels"], device)
    timings['labels'] = time.time() - t0
    
    # Step 2: Get data
    t0 = time.time()
    data = batch["data"]
    timings['get_data'] = time.time() - t0
    
    # Step 3: Convert coords to tensor
    t0 = time.time()
    coords = _coords_to_tensor(data, device)
    timings['coords_to_tensor'] = time.time() - t0
    
    # Step 4: Get num_atoms
    t0 = time.time()
    num_atoms = _num_atoms_to_tensor(batch.get("num_atoms"), coords, device)
    timings['num_atoms'] = time.time() - t0
    
    # Step 5: Scramble (if enabled)
    t0 = time.time()
    if legacy_rgb_normalization:
        # Previously, the image path did not center frames before scrambling.
        if scramble:
            _scramble_in_place(coords, num_atoms, seed=seed)
    else:
        coords = _position_coordinates(coords, num_atoms, scramble, seed)
    timings['scramble'] = time.time() - t0
    
    # Step 6: Convert to RGB images
    t0 = time.time()
    if legacy_rgb_normalization:
        images = _coords_to_rgb_legacy(coords, num_atoms)
    else:
        images = _coords_to_rgb(coords, num_atoms, normalize=normalize, global_radius=global_radius)
    timings['coords_to_rgb'] = time.time() - t0
    
    # Print timing every N calls (e.g., every 10 batches)
    if not hasattr(prepare_model_batch, 'call_count'):
        prepare_model_batch.call_count = 0
    prepare_model_batch.call_count += 1
    
    if log_every_steps and prepare_model_batch.call_count % log_every_steps == 0:
        logging.debug(f"\n[Prepare Model Batch Timing - Call {prepare_model_batch.call_count}]:")
        for step, duration in timings.items():
            logging.debug(f"  {step}: {duration*1000:.2f}ms")
        logging.debug(f"  TOTAL: {sum(timings.values())*1000:.2f}ms")
    
    return images, labels


def prepare_sequence_batch(batch, device, scramble=False, log_every_steps=0, seed=None, *, normalize=True, global_radius=None):
    """Prepare packed coordinates for sequence models as ``[B, T, 3]`` tensors."""
    labels = _labels_to_tensor(batch["labels"], device)
    coords = _coords_to_tensor(batch["data"], device)
    num_atoms = _num_atoms_to_tensor(batch.get("num_atoms"), coords, device)

    # Optional augmentation mirrors the image path so both model types see the same geometry.
    coords = _position_coordinates(coords, num_atoms, scramble, seed)

    sequence = _coords_to_sequence(coords, num_atoms, normalize=normalize, global_radius=global_radius)
    return sequence, labels
