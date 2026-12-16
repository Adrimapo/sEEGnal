# -*- coding: utf-8 -*-
"""

The EOG rule shared by eog_rules and eog_ica_rule: the frontal mean, band-passed; samples with |x| > k x std(x)
turned into events, which are padded, shifted, joined and filtered by length. Sample i of a view is recording second
(first_samp + i) / sfreq.

"""

import numpy as np
from scipy.signal import butter, sosfiltfilt

from sEEGnal.preprocess.artifactDetection.detectors.intervals import mask_runs, merge_close

SCALES = ('std',)
CONVERSIONS = ('region', 'hysteresis')
FILTERS = ('butter',)


def frontal_mean(data):
    """Equal-weight mean of the frontal channels (channels x samples -> float64 per sample)."""

    return np.asarray(data, dtype=float).mean(axis=0)


def bandpass(x, sfreq, band, order=4):
    """Zero-phase Butterworth band-pass of one signal; band is (low, high) Hz."""

    x = np.asarray(x, dtype=float)
    return sosfiltfilt(butter(order, [band[0], band[1]], btype='bandpass', fs=sfreq, output='sos'), x)


def frontal_signal(data, sfreq, band, order=4):
    """The rule's signal: the frontal mean band-passed to `band` (Hz)."""

    return bandpass(frontal_mean(data), sfreq, band, order)


def threshold(x, k, scale='std'):
    """Detection threshold k x std(x), over the whole signal ('std' is the only scale)."""

    if scale not in SCALES:
        raise ValueError(f"Unknown scale {scale!r}; expected one of {SCALES}")
    return k * float(np.std(np.asarray(x, dtype=float)))


def hysteresis_regions(magnitude, high, low):
    """Runs of magnitude > low that contain at least one sample > high."""

    magnitude = np.asarray(magnitude, dtype=float)
    return [(a, b) for a, b in mask_runs(magnitude > low) if np.any(magnitude[a:b] > high)]


def hit_regions(magnitude, level, conversion, low_ratio=None):
    """

    Half-open (start, stop) sample runs: 'region' = runs above `level`, 'hysteresis' = runs above
    low_ratio x `level` that hold a sample above `level`.

    """

    if conversion == 'region':
        return mask_runs(magnitude > level)
    if conversion == 'hysteresis':
        return hysteresis_regions(magnitude, level, low_ratio * level)
    raise ValueError(f"Unknown conversion {conversion!r}; expected one of {CONVERSIONS}")


def regions_to_events(regions, sfreq, first_samp, pad_s=0.0, merge_gap_s=0.0, min_duration_s=0.0, shift_s=0.0):
    """

    Sample runs of a view -> sorted (start_s, end_s) recording seconds: each widened by pad_s and moved by shift_s
    (negative = earlier), then events at most merge_gap_s apart joined and those shorter than min_duration_s dropped.

    """

    events = []
    for a, b in regions:
        start, end = (first_samp + a) / sfreq, (first_samp + b) / sfreq
        events.append((start - pad_s + shift_s, end + pad_s + shift_s))
    return [(s, e) for s, e in merge_close(events, merge_gap_s) if e - s >= min_duration_s - 1e-9]


def events_from_signal(x, sfreq, first_samp, k, scale='std', conversion='region', low_ratio=0.5, pad_s=0.0,
                       merge_gap_s=0.0, min_duration_s=0.0, shift_s=0.0):
    """Events (recording seconds) of the samples with |x| > k x scale(x), via hit_regions and regions_to_events."""

    magnitude = np.abs(np.asarray(x, dtype=float))
    level = threshold(x, k, scale)
    regions = hit_regions(magnitude, level, conversion, low_ratio)
    return regions_to_events(regions, sfreq, first_samp, pad_s=pad_s, merge_gap_s=merge_gap_s,
                             min_duration_s=min_duration_s, shift_s=shift_s)


def signal_events(data, sfreq, first_samp, params):
    """

    The whole rule on frontal data (channels x samples, data[:, 0] at recording sample first_samp) -> (start_s,
    end_s) recording seconds. params: the 'signal', 'threshold' and 'events' blocks of a detector's params.json.

    """

    signal = params['signal']
    if signal['filter'] not in FILTERS:
        raise ValueError(f"Unknown filter {signal['filter']!r}; expected one of {FILTERS}")
    x = frontal_signal(data, sfreq, tuple(signal['band_hz']), order=signal['filter_order'])
    events = dict(params['events'])
    conversion = events.pop('conversion')
    return events_from_signal(x, sfreq, first_samp, params['threshold']['k'], params['threshold']['scale'],
                              conversion, **events)
