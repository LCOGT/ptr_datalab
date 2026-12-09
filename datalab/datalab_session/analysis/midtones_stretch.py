"""Image statistics the frontend needs to apply a midtones stretch.

The stretch is intended to match the one banzai uses when creating smartstack thumbnails.
"""
import math

import numpy as np

# Longest side of the image the measurements are made on
MAX_SIZE = 1800
# Side of the tiles whose medians give the darkest sky level, in display pixels.
SKY_TILE = 38
# Default stretch: the sky is displayed at this brightness, on a scale of 0 (black) to 1 (white)
TARGET_BACKGROUND = 0.05
# Default stretch: the black point is this many sigma of noise below the sky
SHADOWS_CLIP = 2.8
# Bins of each histogram sent to the browser
HISTOGRAM_BINS = 160
# Percentiles of the image offered as the white point, as alternatives to the brightest pixel
WHITE_PERCENTILES = (99.999, 99.99, 99.9, 99.5, 99)


def midtones_transfer(midtone, x):
    """PixInsight midtones transfer function: maps 0 to 0, ``midtone`` to 0.5 and 1 to 1."""
    return (midtone - 1) * x / ((2 * midtone - 1) * x - midtone)


def estimate_noise(data):
    """Estimate the random noise per pixel of an image.

    Uses the median absolute deviation of differences between neighbouring pixels, so stars and smooth extended
    light barely affect it. Assumes the noise is independent from pixel to pixel.
    """
    differences = np.diff(np.asarray(data, dtype=np.float64), axis=1).ravel()
    differences = differences[np.isfinite(differences)]
    if differences.size == 0:
        return 0.0
    median_absolute_deviation = np.median(np.abs(differences - np.median(differences)))
    return float(1.4826 * median_absolute_deviation / math.sqrt(2))


def dark_sky_level(data):
    """The darkest smooth sky level: the 2nd percentile of the medians of ``SKY_TILE`` pixel tiles.

    Unlike the image median, this stays on empty sky when nebulosity or a galaxy fills much of the frame. Images
    smaller than one tile fall back to the median.
    """
    rows = data.shape[0] // SKY_TILE * SKY_TILE
    columns = data.shape[1] // SKY_TILE * SKY_TILE
    if rows == 0 or columns == 0:
        return float(np.median(data))
    tiles = data[:rows, :columns].reshape(rows // SKY_TILE, SKY_TILE, columns // SKY_TILE, SKY_TILE)
    tile_medians = np.median(tiles.transpose(0, 2, 1, 3).reshape(-1, SKY_TILE * SKY_TILE), axis=1)
    return float(np.percentile(tile_medians, 2))


def block_average(data, max_size):
    """Shrink an image by a whole-number factor so its longest side is at most ``max_size``, averaging each block.

    Rows and columns that do not fill a block are dropped.
    """
    factor = max(1, math.ceil(max(data.shape) / max_size))
    factor = min(factor, min(data.shape))  # keep at least one block along a very short side
    rows = data.shape[0] // factor * factor
    columns = data.shape[1] // factor * factor
    blocks = data[:rows, :columns].reshape(rows // factor, factor, columns // factor, factor)
    return blocks.mean(axis=3, dtype=np.float64).mean(axis=1)


def measure_midtones(data, max_size=MAX_SIZE):
    """Measure the statistics the midtones stretch needs from an image.

    The image is first shrunk so its longest side is at most ``max_size`` pixels, and any NaN or infinite pixels
    are replaced with the median. Everything is then measured on that smaller image.

    Returns
    -------
    dict
        ``noise`` (sigma per pixel), ``sky`` (darkest sky level), ``max`` (brightest pixel), ``whites`` (upper
        percentiles, keyed by percentile) and ``histograms`` (see measure_histograms).
    """
    display_data = block_average(np.asarray(data), max_size)

    finite_mask = np.isfinite(display_data)
    if not finite_mask.all():
        fill_value = np.median(display_data[finite_mask]) if finite_mask.any() else 0.0
        display_data = np.where(finite_mask, display_data, fill_value)

    white_levels = np.percentile(display_data, WHITE_PERCENTILES)
    noise = estimate_noise(display_data)
    sky = dark_sky_level(display_data)
    brightest = float(display_data.max())
    return {
        'noise': noise,
        'sky': sky,
        'max': brightest,
        # Keyed by the percentile as text ('99.9', '99'), which is how the frontend looks one up
        'whites': {f'{percentile:g}': float(level) for percentile, level in zip(WHITE_PERCENTILES, white_levels)},
        'histograms': measure_histograms(display_data, noise, sky, brightest),
    }


def measure_histograms(display_data, noise, sky, brightest):
    """Two histograms of the image for the stretch chart, or None if the image has no noise or no range.

    ``shadows`` has a linear x axis: pixel value, in equal-width bins. It is zoomed in on the faint end, where most
    pixels are, running from 10 sigma below the sky to a little past the value the default stretch displays as
    mid-grey.

    ``log`` has a logarithmic x axis: log10((pixel value - lower limit) / noise), so the long bright tail fits on
    the chart. It shows the whole image, from the same lower limit up to the brightest pixel.

    Each histogram is a dict of ``lo`` and ``hi`` (the ends of the x axis) and ``counts`` (pixels per bin).
    """
    black = sky - SHADOWS_CLIP * noise
    span = brightest - black
    if not (noise > 0 and span > 0):
        return None
    mid_grey = black + midtones_transfer(TARGET_BACKGROUND, (sky - black) / span) * span

    values = display_data.ravel()
    low = sky - 10 * noise
    shadows_range = (low, min(brightest, black + 2.5 * (mid_grey - black)))
    above_low = (values - low) / noise
    log_range = (0.0, math.log10((brightest - low) / noise))

    def histogram(samples, value_range):
        counts, _ = np.histogram(samples, bins=HISTOGRAM_BINS, range=value_range)
        return {'lo': float(value_range[0]), 'hi': float(value_range[1]), 'counts': counts.tolist()}

    return {
        'shadows': histogram(values, shadows_range),
        'log': histogram(np.log10(above_low[above_low > 0]), log_range),
    }
