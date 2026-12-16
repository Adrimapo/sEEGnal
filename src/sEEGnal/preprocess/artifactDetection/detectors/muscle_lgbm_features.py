# -*- coding: utf-8 -*-
"""

Window features of the muscle detector `lgbm`, with the float32 rounding the boosters were trained on.

Window k covers view samples [k hop, k hop + win). Columns: per band the mean, max, std and fraction > 3 of the
channels' robust Z (band-major), the rule max and mean, then the Z of every channel and band (channel-major).
Channels missing from the view are NaN columns, which the boosters treat as missing.

"""

import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import hann

BANDS = ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0), (45.0, 100.0), (110.0, 145.0))
RULE_BAND = (110.0, 145.0)
MAD_SCALE = 1.4826
Z_FLOOR = 0.03
FRACTION_THRESHOLD = 3.0
N_STATS = 4  # mean, max, std, fraction > FRACTION_THRESHOLD


def n_features(n_channels, n_bands=len(BANDS)):
    """Columns of window_features: per-band statistics, the 2 rule features and the per-channel values."""
    return N_STATS * n_bands + 2 + n_channels * n_bands


def window_starts(n_samples, win, hop):
    """View sample of the start of each whole window."""
    if n_samples < win:
        return np.zeros(0, dtype=int)
    return np.arange(0, n_samples - win + 1, hop, dtype=int)


def band_log_power(data, sfreq, starts, win, bands=BANDS):
    """log10 mean PSD per band of each window, (windows, channels, bands)."""
    taper = hann(win, sym=False)
    scale = 2.0 / (sfreq * np.sum(taper ** 2))
    freqs = np.fft.rfftfreq(win, 1.0 / sfreq)
    masks = [(freqs >= lo) & (freqs < hi) for lo, hi in bands]
    starts = np.asarray(starts, dtype=int)
    logpow = np.empty((len(starts), data.shape[0], len(bands)))
    for channel in range(data.shape[0]):
        segments = sliding_window_view(np.asarray(data[channel], dtype=np.float64), win)[starts]
        segments = (segments - segments.mean(axis=1, keepdims=True)) * taper
        psd = np.abs(np.fft.rfft(segments, axis=1)) ** 2 * scale
        for band, mask in enumerate(masks):
            logpow[:, channel, band] = psd[:, mask].mean(axis=1)
    return np.log10(np.maximum(logpow, 1e-30))


def across_channel_std(data, sfreq, band=None):
    """Standard deviation across channels at each sample, of the band-passed data if `band` is given."""
    data = np.asarray(data, dtype=np.float64)
    if band is not None:
        sos = butter(4, band, btype="bandpass", fs=sfreq, output="sos")
        data = sosfiltfilt(sos, data, axis=1)
    return data.std(axis=0)


def window_max_mean(series, starts, win):
    """(windows, 2): max and mean of a per-sample series over each window."""
    segments = sliding_window_view(np.asarray(series, dtype=np.float64), win)[np.asarray(starts, dtype=int)]
    return np.stack([segments.max(axis=1), segments.mean(axis=1)], axis=1)


def align_channels(values, ch_names, channels):
    """Reorder axis 1 (view channels) to `channels`; channels missing from the view become NaN."""
    names = list(ch_names)
    out = np.full((values.shape[0], len(channels)) + values.shape[2:], np.nan)
    for i, channel in enumerate(channels):
        if channel in names:
            out[:, i] = values[:, names.index(channel)]
    return out


def robust_z(x, floor=Z_FLOOR):
    """(x - median) / max(1.4826 x MAD, floor), median and MAD over axis 0 (windows); NaN columns stay NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns of missing channels
        median = np.nanmedian(x, axis=0)
        mad = np.nanmedian(np.abs(x - median), axis=0)
    return (x - median) / np.maximum(MAD_SCALE * mad, floor)


def sum_features(values, threshold=FRACTION_THRESHOLD):
    """(windows, 4 x bands): per band the mean, max, std and fraction > threshold over the available channels."""
    available = ~np.isnan(values)
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        stats = [np.nanmean(values, axis=1), np.nanmax(values, axis=1), np.nanstd(values, axis=1),
                 np.sum(values > threshold, axis=1) / np.maximum(available.sum(axis=1), 1)]
    return np.stack(stats, axis=2).reshape(values.shape[0], -1)  # band-major: band0 mean, max, std, frac, band1 ...


def window_features(view, channels, win, hop, bands=BANDS, rule_band=RULE_BAND):
    """(starts, X): view sample of each window start and float32 features (windows, n_features(len(channels)))."""

    names = list(view["ch_names"])
    present = [c for c in channels if c in names]
    data = np.asarray(view["data"][[names.index(c) for c in present]], dtype=np.float64) * 1e6  # V -> uV
    sfreq, n_samples = float(view["sfreq"]), data.shape[1]
    starts = window_starts(n_samples, win, hop)
    rule_series = across_channel_std(data, sfreq, rule_band)

    # float32, as in training
    logpow = align_channels(band_log_power(data, sfreq, starts, win, bands), present, channels).astype(np.float32)
    rule = window_max_mean(rule_series, starts, win).astype(np.float32)
    rule_std = np.float64(rule_series.std())

    values = robust_z(logpow)
    rule = rule / max(float(rule_std), 1e-12)
    X = np.concatenate([sum_features(values), rule, values.reshape(values.shape[0], -1)], axis=1)
    return starts, X.astype(np.float32)
