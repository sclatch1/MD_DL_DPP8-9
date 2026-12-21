"""Shared defaults for the saved-image attribution and randomization runners.

CLI options override the default values for an individual run. Edit the values
here to change defaults consistently across entry points. IG uses a zero baseline.
Occlusion defaults to coordinate-wise zero masking unless a histogram is provided.
Metric-specific SSIM/HOG settings live at the top of adebayo_metrics.py.
"""

# Captum attribution settings.
METHODS = ('integrated_gradients', 'saliency', 'occlusion')
DEFAULT_IG_STEPS = 50             # Integration points along the baseline/input path.
DEFAULT_IG_BATCH_SIZE = 1         # Integration points evaluated together.
DEFAULT_PERTURBATIONS = 8        # Occluded inputs evaluated together.
SALIENCY_ABS_VALUES = False      # Preserve signs for signed Spearman correlation.
OCCLUSION_PATCH_SIZE = 1         # Spatial window width/height in encoded pixels.
OCCLUSION_SHIFT_SIZE = 1         # Spatial step between occlusion windows.
OCCLUSION_WINDOW = (1, OCCLUSION_PATCH_SIZE, OCCLUSION_PATCH_SIZE)

# Experiment settings.
LAYERS = ('conv1', 'conv2', 'fc1', 'fc2', 'fc3')
DEFAULT_SEEDS = (42, 43, 44)
DEFAULT_SPLIT = 'train'
DEFAULT_TARGET = None            # None explains the trained model's prediction.
DEFAULT_SAVE_ATTRIBUTIONS = False
