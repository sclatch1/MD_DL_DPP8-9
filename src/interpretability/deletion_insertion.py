"""Mean + pixel evaluation from Vandersmissen and Oramas (2024), section 4.1."""

import math

import numpy as np
import torch

STEPS = 100


def atom_relevance(attribution, num_atoms):
    """Match the authors' normalize() and importance() on valid pixels only."""
    # Flatten [1, 3, H, W] to [3, num_atoms] in the original atom order.
    # Clip each coordinate before summing so negative values cannot cancel positive ones.
    positive = attribution.detach().cpu().flatten(2)[0, :, :num_atoms].clamp_min(0)

    # Scale all channels together. A constant map becomes all zeros without dividing by zero.
    minimum, maximum = positive.aminmax()
    normalized = (positive - minimum) / (maximum - minimum).clamp_min(5e-6)

    # One pixel represents one atom. Its score is the sum of its normalized XYZ
    # attributions. For example, [0.8, 0.1, 0.0] contributes 0.9.
    return normalized.sum(dim=0).numpy()


def rank_atoms(attribution, num_atoms):
    relevance = atom_relevance(attribution, num_atoms)
    # Sorting negative scores puts the highest score first, so order[rank] = atom index.
    return torch.from_numpy(np.argsort(-relevance))


def replacement_steps(order, height, width):
    """Give each atom its first replacement step. Padding is never selected."""
    num_atoms = len(order)
    # Only valid atom indices appear in order. Padding keeps the unreachable step 101.
    schedule = torch.full((height * width,), STEPS + 1)

    # Convert rank to the first step at which each atom changes. For 25,000 atoms,
    # ranks 0–249 change at step 1, ranks 250–499 at step 2, and so on.
    # Rounding up can exhaust the atoms early. Any remaining steps repeat the endpoint.
    atoms_per_step = math.ceil(num_atoms / STEPS)
    # Invert the ranking so schedule[atom index] gives the first step that changes it.
    schedule[order] = torch.arange(num_atoms) // atoms_per_step + 1

    # Restore the image grid with a single mask channel shared by X, Y and Z.
    return schedule.view(1, 1, height, width)


def compute_curve(model, start, end, schedule, target, batch_size):
    """Evaluate successive masks in batches, broadcasting each mask over XYZ."""
    # Each batch contains perturbation steps for one frame. Step zero is the untouched start.
    scores = []
    steps = torch.arange(STEPS + 1, device=start.device)

    for batch in steps.split(batch_size):
        # At step t, switch every atom scheduled at or before t to its end value.
        # The [batch, 1, H, W] mask changes all three coordinates together.
        changed = schedule <= batch[:, None, None, None]
        images = torch.where(changed, end, start)

        # Record p_t = P(y_target | image at step t). The CLI uses the true label
        # throughout, even if a different class becomes the most probable one.
        scores.append(model(images).softmax(dim=1)[:, target])

    return torch.cat(scores).cpu()


@torch.inference_mode()
def evaluate(model, image, maps, target, num_atoms, mean, batch_size=32, *, random_seed=None):
    """Score one frame with the same ranking in both directions for each method."""
    model.eval()

    # Step 1: Build the mean image in model input space, leaving padding at zero.
    # The CLI supplies one training mean per channel. For standardized inputs
    # this is (0, 0, 0). Replacement keeps each atom in its original pixel slot.
    baseline = torch.zeros_like(image)
    baseline.flatten(2)[:, :, :num_atoms] = image.new_tensor(mean).view(1, 3, 1)

    # Step 2: Rank once per method so deletion and insertion use exactly the same order.
    results = {}
    orders = {name: rank_atoms(attribution, num_atoms) for name, attribution in maps.items()}

    if random_seed is not None:
        # Random is a control for the ranking. Only the order changes, so it uses
        # the same mean replacement and step sizes as the attribution methods.
        generator = torch.Generator().manual_seed(random_seed)
        orders['random'] = torch.randperm(num_atoms, generator=generator)

    # Step 3: Build one schedule per ranking and reuse it for both curves.
    for method, order in orders.items():
        schedule = replacement_steps(order, *image.shape[-2:]).to(image.device)
        scores = {}

        # Step 4: Deletion replaces atoms with the mean. Insertion restores their coordinates.
        # For example, if atom 7 ranks first, deletion hides it in the first
        # group and insertion reveals it in the first group. Neither reverses the order.
        for name, start, end in (
            ('deletion', image, baseline),
            ('insertion', baseline, image),
        ):
            curve = compute_curve(model, start, end, schedule, target, batch_size)
            scores[f'{name}_curve'] = curve

            # Step 5: The 101 scores span 100 intervals on the normalized step axis.
            # AUC = sum((p_t + p_{t+1}) / 2 for t = 0, ..., 99) / 100.
            # An early drop lowers deletion AUC. An early recovery raises insertion AUC.
            scores[f'{name}_auc'] = torch.trapezoid(curve, dx=1 / STEPS).item()

        results[method] = scores

    return results
