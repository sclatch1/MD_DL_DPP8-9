"""Center, rotate and translate molecular frames independently of training."""

import hashlib
import math

import torch

REFERENCE_TRANSLATION_RADIUS = 70.0  # Angstroms


def _make_seeded_generator(seed, device):
    """Create a device-local deterministic generator when ``seed`` is provided."""
    if seed is None:
        return None
    generator = torch.Generator(device=torch.device(device).type)
    generator.manual_seed(int(seed))
    return generator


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
