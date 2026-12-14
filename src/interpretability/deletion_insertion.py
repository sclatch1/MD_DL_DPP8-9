"""Mean + pixel evaluation from Vandersmissen and Oramas (2024), section 4.1."""

import math

import numpy as np
import torch

STEPS = 100


def rank_atoms(attribution, num_atoms):
    """Match the authors' normalize() and importance() on valid pixels only."""
    positive = attribution.detach().cpu().flatten(2)[0, :, :num_atoms].clamp_min(0)
    minimum, maximum = positive.aminmax()
    normalized = (positive - minimum) / (maximum - minimum).clamp_min(5e-6)
    relevance = normalized.sum(dim=0).numpy()
    # Use the reference NumPy ordering, including ties at zero relevance.
    return torch.from_numpy(np.argsort(-relevance))


def replacement_steps(attribution, num_atoms):
    """Give each atom its first replacement step. Padding is never selected."""
    order = rank_atoms(attribution, num_atoms)
    height, width = attribution.shape[-2:]
    schedule = torch.full((height * width,), STEPS + 1)
    atoms_per_step = math.ceil(num_atoms / STEPS)
    schedule[order] = torch.arange(num_atoms) // atoms_per_step + 1
    return schedule.view(1, 1, height, width)


def compute_curve(model, start, end, schedule, target, batch_size):
    """Evaluate successive masks in batches, broadcasting each mask over XYZ."""
    scores = []
    steps = torch.arange(STEPS + 1, device=start.device)
    for batch in steps.split(batch_size):
        changed = schedule <= batch[:, None, None, None]
        images = torch.where(changed, end, start)
        scores.append(model(images).softmax(dim=1)[:, target])
    return torch.cat(scores).cpu()


@torch.inference_mode()
def evaluate(model, image, maps, target, num_atoms, mean, batch_size=32):
    """Score one frame with the same ranking in both directions for each method."""
    model.eval()
    baseline = torch.zeros_like(image)
    baseline.flatten(2)[:, :, :num_atoms] = image.new_tensor(mean).view(1, 3, 1)
    results = {}
    for method, attribution in maps.items():
        schedule = replacement_steps(attribution, num_atoms).to(image.device)
        scores = {}
        for name, start, end in (('deletion', image, baseline), ('insertion', baseline, image)):
            curve = compute_curve(model, start, end, schedule, target, batch_size)
            scores[f'{name}_curve'] = curve
            scores[f'{name}_auc'] = torch.trapezoid(curve, dx=1 / STEPS).item()
        results[method] = scores
    return results
