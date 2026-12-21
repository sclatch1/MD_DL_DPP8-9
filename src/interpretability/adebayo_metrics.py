"""The four similarity measures in Adebayo et al. (NeurIPS 2018), section 2.2.

Source: https://arxiv.org/html/1810.03292v3 (section 2.2 and appendix B).
The paper specifies SSIM window=5 and HOG pixels_per_cell=(16,16).
Our MD adaptation excludes padding and explicitly defines channel reduction:
Spearman uses all valid signed/absolute coordinate entries; spatial metrics use
the signed channel sum, scaled by its maximum absolute valid value. Spatial
windows/blocks touching padding are discarded. No resizing or PNG conversion.
These are the paper's metric families, not a reproduction of ImageNet results.
"""
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.stats import rankdata



from skimage.feature import hog
from skimage.metrics import structural_similarity


# Metric configuration. The runner records these settings in settings.json.
METRICS = ('spearman_signed', 'spearman_absolute', 'ssim', 'hog_pearson')
SSIM_WINDOW = 5
HOG_CELL = 8
HOG_BLOCK = 2
METRIC_SETTINGS = dict(
    reference='https://arxiv.org/html/1810.03292v3',
    metrics=METRICS,
    spearman_input='valid coordinates or joint atom scores; average ranks for ties',
    spatial_input='signed channel sum, independently divided by max absolute valid value',
    ssim=dict(win_size=SSIM_WINDOW, data_range=2.0, gaussian_weights=False,
              use_sample_covariance=True, K1=0.01, K2=0.03),
    hog=dict(orientations=9, pixels_per_cell=[HOG_CELL, HOG_CELL],
             cells_per_block=[HOG_BLOCK, HOG_BLOCK], block_norm='L2-Hys',
             transform_sqrt=False),
    padding='Spearman: valid entries; SSIM: fully valid windows; HOG: fully valid blocks including gradient support',
    undefined='constant rank/descriptor vectors or insufficient spatial support; blank with counts',
)


def _pearson(a, b):
    """Return Pearson correlation for two matching arrays, flattened to vectors.

    Center both vectors and compare their direction. A constant vector or fewer
    than two entries makes correlation undefined, so return NaN in those cases.
    """
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if a.size < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float('nan')
    a, b = a - a.mean(), b - b.mean()
    return float(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))


def _spearman(a, b):
    """Rank both arrays, then return Pearson correlation between their ranks.

    Equal values receive their average rank. Taking absolute values before this
    call produces the absolute-value variant; otherwise signs are preserved.
    """
    return _pearson(rankdata(a, method='average'), rankdata(b, method='average'))


def _spatial_map(channels, mask):
    """Convert [3, H, W] attributions and a valid-atom mask to a signed 2D map.

    Sum channels, zero padding, then divide by the largest absolute valid value.
    The result lies within [-1, 1]; an all-zero map stays zero.
    """
    # Opposite channel contributions can cancel. Scaling each map separately
    # removes uniform positive rescaling, so spatial scores cannot tell whether
    # all attribution magnitudes doubled.
    values = np.where(mask, channels.sum(axis=0), 0.)
    scale = np.max(np.abs(values[mask]))
    return values / scale if scale else values


def _spatial_metrics(a, b, mask):
    """Return (SSIM, HOG Pearson) for normalized signed maps and a shared mask.

    Average SSIM only where the complete window contains valid atoms. Compare
    HOG descriptors only for blocks whose cells and gradient neighbors are valid.
    Return NaN for a metric when too little valid spatial support remains.
    """
    ssim = hog_pearson = float('nan')
    # SSIM compares local mean, contrast and structure in matching 5x5 windows.
    # A score of 1 means perfect agreement in the evaluated windows. Lower
    # scores indicate local differences and can be negative. Erosion keeps
    # only centers whose entire window avoids padding, so we average those
    # local scores instead of using the global score returned by skimage.
    if min(mask.shape) >= SSIM_WINDOW:
        valid_windows = binary_erosion(mask, structure=np.ones((SSIM_WINDOW, SSIM_WINDOW)),
                                       border_value=0)
        if valid_windows.any():
            _, similarity_map = structural_similarity(
                a, b, full=True, **METRIC_SETTINGS['ssim'])
            ssim = float(similarity_map[valid_windows].mean())

    # Histograms of oriented gradients (HOG) describe edges in the image grid.
    # Here each 8x8 cell accumulates gradient magnitudes in 9 orientation bins.
    # Normalizing 2x2 groups of cells reduces sensitivity to local contrast.
    # Unsigned orientations allow a global sign reversal to preserve edges.
    # Pearson compares corresponding histogram entries across valid blocks.
    # Near +1 means similar edge patterns, near 0 means little linear association,
    # and negative scores indicate an inverse association between bin values.
    # HOG discards incomplete cells at the bottom/right, as skimage normally does.
    cell_rows, cell_cols = np.array(mask.shape) // HOG_CELL
    if min(cell_rows, cell_cols) >= HOG_BLOCK:
        # A pixel's HOG gradient accesses its immediate horizontal/vertical neighbors.
        cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        valid_gradients = binary_erosion(mask, structure=cross, border_value=1)
        valid_cells = valid_gradients[:cell_rows * HOG_CELL, :cell_cols * HOG_CELL].reshape(
            cell_rows, HOG_CELL, cell_cols, HOG_CELL).all(axis=(1, 3))
        valid_blocks = np.lib.stride_tricks.sliding_window_view(
            valid_cells, (HOG_BLOCK, HOG_BLOCK)).all(axis=(-1, -2))
        if valid_blocks.any():
            kwargs = dict(METRIC_SETTINGS['hog'], feature_vector=False, channel_axis=None)
            # Boolean indexing keeps entire matched descriptors for valid blocks.
            ha, hb = hog(a, **kwargs)[valid_blocks], hog(b, **kwargs)[valid_blocks]
            hog_pearson = _pearson(ha, hb)
    return ssim, hog_pearson


def similarity_metrics(original, randomized, num_atoms):
    """Signed/absolute Spearman, signed-map SSIM and Pearson of signed-map HOG.

    Inputs are matching tensors [1, C, H, W] for C=1 or 3; num_atoms
    identifies the valid prefix of flattened spatial positions. Return a dict
    with the four names in METRICS and Python float scores. Inputs are unchanged.
    Constant Spearman/HOG inputs yield NaN. SSIM remains defined for constant
    maps if a complete valid window exists (identical constant maps score 1).
    """
    if original.shape != randomized.shape or original.ndim != 4 or original.shape[:2] not in ((1, 1), (1, 3)):
        raise ValueError('Expected matching attribution tensors with one or three channels')
    height, width = original.shape[2:]
    if not 0 < num_atoms <= height * width:
        raise ValueError('Invalid num_atoms')

    # Flatten only valid coordinates for rank correlations. Spatial metrics need the grid.
    a = original.detach().cpu().double().numpy()[0]
    b = randomized.detach().cpu().double().numpy()[0]
    mask = (np.arange(height * width) < num_atoms).reshape(height, width)
    av, bv = a[:, mask].ravel(), b[:, mask].ravel()
    if not np.isfinite(av).all() or not np.isfinite(bv).all():
        raise ValueError('Valid attributions must be finite')
    ssim, hog_pearson = _spatial_metrics(_spatial_map(a, mask), _spatial_map(b, mask), mask)
    # Signed Spearman ranks all valid atom-coordinate values together from
    # most negative to most positive. +1 means the ranking survived randomization,
    # 0 means no rank correlation, and -1 means reversed order. Individual
    # values can cross zero without changing their order.
    #
    # Absolute Spearman ranks magnitudes, so strong positive and negative
    # contributions both rank highly. Take abs BEFORE ranking. For example,
    # reversing every sign gives signed -1 and absolute +1 when both rankings
    # vary. The same coordinates still have the strongest attribution.
    return dict(spearman_signed=_spearman(av, bv),
                spearman_absolute=_spearman(np.abs(av), np.abs(bv)),
                ssim=ssim, hog_pearson=hog_pearson)
