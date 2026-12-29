"""Shared defaults for the saved-image attribution and randomization runners.

CLI options override the default values for an individual run. Edit the values
here to change defaults consistently across entry points. Integrated Gradients
and rise share the same sampled RGB image for each frame.
Metric-specific SSIM/HOG settings live at the top of adebayo_metrics.py.
"""

# Attribution settings.
METHODS = ('integrated_gradients', 'saliency', 'rise')
DEFAULT_IG_STEPS = 50             # Integration points along the baseline/input path.
DEFAULT_IG_BATCH_SIZE = 1         # Integration points evaluated together.
DEFAULT_PERTURBATIONS = 8        # RISE masks evaluated together.
SALIENCY_ABS_VALUES = False      # Preserve signs for signed Spearman correlation.
RISE_SETTINGS = dict(masks=4000, resolution=84, keep_probability=0.9, seed=42, mask_scope='dataset')

# Experiment settings.
LAYERS = ('conv1', 'conv2', 'fc1', 'fc2', 'fc3')
DEFAULT_SPLIT = 'train'
DEFAULT_TARGET = None            # None explains the trained model's prediction.
