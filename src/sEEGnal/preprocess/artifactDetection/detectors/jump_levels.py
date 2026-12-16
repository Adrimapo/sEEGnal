# -*- coding: utf-8 -*-
"""

Level-change statistics of the jump detectors on channels x samples arrays.

"""

import mne
import numpy as np
from scipy import ndimage


def mad(x, axis=-1):
    """Median absolute deviation around the median (unscaled)."""
    x = np.asarray(x, dtype=float)
    return np.median(np.abs(x - np.median(x, axis=axis, keepdims=True)), axis=axis)


def safe_scale(scale):
    """`scale` with zeros (and negatives) replaced by inf, so dividing by it gives 0 instead of inf or nan."""
    scale = np.asarray(scale, dtype=float)
    return np.where(scale > 0, scale, np.inf)


def standardised_derivative(x):
    """First difference of each channel over its MAD (channels x samples; first sample 0, flat channels 0)."""

    x = np.atleast_2d(np.asarray(x, dtype=float))
    dx = np.diff(x, axis=1, prepend=x[:, :1])
    return dx / safe_scale(mad(dx))[:, None]


def _cusum(y):
    s = np.cumsum(y, axis=1)
    return s - np.minimum(np.minimum.accumulate(s, axis=1), 0.0)


def two_sided_cusum(z, k):
    """

    max(g+, g-) of the two-sided CUSUM of each channel with drift k, never reset. Closed form: g = max(0, g + y)
    is the cumulative sum minus its running minimum clipped at 0.

    """

    z = np.atleast_2d(np.asarray(z, dtype=float))
    return np.maximum(_cusum(z - k), _cusum(-z - k))


def bandpass(x, sfreq, low, high):
    """FIR band-pass with mne.filter.filter_data defaults (as raw.filter in the gold rule), in float64."""
    return mne.filter.filter_data(np.asarray(x, dtype=float), sfreq, low, high, verbose=False)


def sliding_ratio(x, window, stat='rms'):
    """Channel-dominance ratio: each channel's RMS (or max |x|) over `window` samples, over its mean across channels."""

    x = np.atleast_2d(np.asarray(x, dtype=float))
    if stat == 'max':
        value = ndimage.maximum_filter1d(np.abs(x), window, axis=1, mode='nearest')
    elif stat == 'rms':
        value = np.sqrt(np.maximum(ndimage.uniform_filter1d(x * x, window, axis=1, mode='nearest'), 0.0))
    else:
        raise ValueError(f"Unknown window statistic {stat!r}; valid: 'rms', 'max'")
    return value / safe_scale(value.mean(axis=0, keepdims=True))


def epoch_max(x, epoch_samples):
    """Maximum of each channel over consecutive epochs of `epoch_samples` (channels x epochs; last may be partial)."""

    x = np.atleast_2d(x)
    n_channels, n_samples = x.shape
    n_epochs = -(-n_samples // epoch_samples)
    padded = np.full((n_channels, n_epochs * epoch_samples), -np.inf, dtype=float)
    padded[:, :n_samples] = x
    return padded.reshape(n_channels, n_epochs, epoch_samples).max(axis=2)
