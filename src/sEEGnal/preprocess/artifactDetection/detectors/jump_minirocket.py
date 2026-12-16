# -*- coding: utf-8 -*-
"""

Jump detector `minirocket`: per frame, a window of the leading channels -> MiniRocket features -> logistic
regression, mean of the fold models; frames above a threshold become events, except those spread over several
channels. Settings in weights/jump_minirocket/params.json.

Each fold<k>.npz holds MiniRocket's fitted state, the scaler and the logistic regression as plain arrays. Inference
calls aeon's numba transform and repeats scikit-learn 1.8's arithmetic, so the probabilities match the trained
models. THREADS sets the numba threads (the result does not depend on it).

"""

import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import ndimage, signal
from scipy.special import expit

from sEEGnal.preprocess.artifactDetection.detectors import jump_events, jump_levels
from sEEGnal.preprocess.artifactDetection.detectors.intervals import mask_to_intervals
from sEEGnal.preprocess.artifactDetection.detectors.views import check_rate
from sEEGnal.preprocess.artifactDetection.detectors.weights import load_params, models_dir

WEIGHTS = 'jump_minirocket'
THREADS = 1
ROCKET_KEYS = ('n_channels_per_combination', 'channel_indices', 'dilations', 'n_features_per_dilation', 'biases')


@lru_cache(maxsize=1)
def load_settings():
    """The design, members and post-processing (weights/jump_minirocket/params.json), read once."""
    return load_params(WEIGHTS)


# ---------------------------------------------------------------- design and frame clock


@dataclass(frozen=True)
class Design:
    sfreq: float  # of the views the models were trained on
    band: tuple  # Hz, band-pass of the ranking and of 4 inputs
    decim: int  # 500 -> 100 Hz
    hop_s: float  # one window per frame
    window_s: float  # window length, centred on the frame
    select_s: float  # central region where the channels are ranked
    top_k: int  # leading channels in the inputs

    @property
    def hop(self):
        return int(round(self.hop_s * self.sfreq))

    @property
    def n_points(self):
        return int(round(self.window_s * self.sfreq / self.decim))

    @property
    def n_inputs(self):
        return self.top_k + 2


@lru_cache(maxsize=1)
def design():
    """The window design of params.json."""
    d = load_settings()['design']
    return Design(sfreq=float(d['sfreq']), band=tuple(d['band_hz']), decim=int(d['decim']), hop_s=float(d['hop_s']),
                  window_s=float(d['window_s']), select_s=float(d['select_s']), top_k=int(d['top_k']))


def frame_clock(sfreq, first_samp, design):
    """(rate, first): frame i starts at recording second (first + i) / rate."""
    return sfreq / design.hop, first_samp / design.hop


def n_frames(n_samples, design):
    """Frames of a view: one per hop, the last one possibly partial."""
    return -(-int(n_samples) // design.hop)


# ---------------------------------------------------------------- windows of the leading channels


def _windows(series, starts, rows, n_points):
    """Windows (len(starts), n_points) of series[rows[i], starts[i]:starts[i] + n_points]."""
    view = np.lib.stride_tricks.sliding_window_view(series, n_points, axis=1)
    return view[rows, starts]


def recording_windows(data, sfreq, design):
    """

    MiniRocket inputs of every frame of jump view data (channels x samples at design.sfreq), as a dict of float32:
    'x' (frames, top_k + 2, n_points): the top_k channels with the largest central band-passed peak (signed, over the
    frame's mean central peak), the mean |band| over channels, and the leading channel broadband with its step made
    positive; 'spread' (frames,): second over first central peak (near 0 when one channel dominates).

    """

    check_rate(sfreq, design.sfreq, WEIGHTS)
    sfreq = design.sfreq
    data = np.asarray(data, dtype=np.float64)
    n_channels, n_samples = data.shape
    n = n_frames(n_samples, design)
    k, half, points = design.top_k, design.n_points // 2, design.n_points
    centres = np.minimum(np.arange(n) * design.hop + design.hop // 2, n_samples - 1)  # sample of each frame centre
    select = int(round(design.select_s * sfreq)) | 1  # odd, centred

    band = jump_levels.bandpass(data, sfreq, *design.band)
    central = ndimage.maximum_filter1d(np.abs(band), select, axis=1, mode='nearest')[:, centres]  # (channels, n)
    order = np.argsort(-central, axis=0, kind='stable')[:k]  # (k, n)
    cols = np.arange(n)
    peak = central[order, cols]  # (k, n), descending
    scale = central.mean(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    spread = np.where(peak[0] > 0, peak[1] / np.where(peak[0] > 0, peak[0], 1.0), 0.0) if k > 1 else np.zeros(n)

    broad_range = (ndimage.maximum_filter1d(data, select, axis=1, mode='nearest')
                   - ndimage.minimum_filter1d(data, select, axis=1, mode='nearest'))[:, centres]
    bscale = broad_range.mean(axis=0)
    bscale = np.where(bscale > 0, bscale, 1.0)

    low_band = band[:, ::design.decim]
    low_broad = signal.decimate(data, design.decim, ftype='fir', zero_phase=True, axis=1)
    pad = ((0, 0), (half, points - half))
    low_band = np.pad(low_band, pad)
    low_broad = np.pad(low_broad, pad, mode='edge')
    mean_abs = np.abs(low_band).mean(axis=0, keepdims=True)
    starts = centres // design.decim  # window start in padded low-rate samples (centre - half + half)
    centre_index = half
    central_half = max(1, int(round(design.select_s * sfreq / design.decim / 2)))
    lo, hi = centre_index - central_half, centre_index + central_half + 1

    x = np.empty((n, design.n_inputs, points), dtype=np.float32)
    for j in range(k):
        w = _windows(low_band, starts, order[j], points)
        mid = w[:, lo:hi]
        sign = np.sign(mid[cols, np.argmax(np.abs(mid), axis=1)])
        sign = np.where(sign == 0, 1.0, sign)
        x[:, j] = (w * (sign / scale)[:, None]).astype(np.float32)
    x[:, k] = (_windows(mean_abs, starts, np.zeros(n, dtype=int), points) / scale[:, None]).astype(np.float32)
    w = _windows(low_broad, starts, order[0], points)
    w = w - w[:, [centre_index]]
    step = w[:, centre_index:hi].mean(axis=1) - w[:, lo:centre_index].mean(axis=1)
    sign = np.where(step >= 0, 1.0, -1.0)
    x[:, k + 1] = (w * (sign / bscale)[:, None]).astype(np.float32)
    return {'x': x, 'spread': spread.astype(np.float32)}


# ---------------------------------------------------------------- fold models


@dataclass(frozen=True, eq=False)
class FoldModel:
    fold: int
    C: float
    parameters: tuple  # MiniRocket's fitted state, in ROCKET_KEYS order
    mean: np.ndarray  # StandardScaler mean_ (float64)
    scale: np.ndarray  # StandardScaler scale_ (float64)
    coef: np.ndarray  # LogisticRegression coef_ (1, n_features), float64
    intercept: np.ndarray  # LogisticRegression intercept_ (1,), float64


def load_fold(path, fold=None, C=None):
    """One FoldModel from its fold<k>.npz file (fold and C are informative only)."""

    with np.load(path) as npz:
        parameters = tuple(np.ascontiguousarray(npz[key]) for key in ROCKET_KEYS)
        return FoldModel(fold=fold, C=C, parameters=parameters, mean=npz['scaler_mean'], scale=npz['scaler_scale'],
                         coef=npz['coef'], intercept=npz['intercept'])


@lru_cache(maxsize=1)
def models():
    """The fold models of params.json's members, loaded once."""
    settings = load_settings()
    _check_aeon(settings['versions']['aeon'])
    folder = models_dir(WEIGHTS)
    return tuple(load_fold(folder / member['file'], member['fold'], member['C']) for member in settings['members'])


def _check_aeon(expected):
    import aeon

    if aeon.__version__ != expected:
        warnings.warn(f"jump_minirocket was exported with aeon {expected} and calls its MiniRocket transform "
                      f"directly; aeon {aeon.__version__} is installed", RuntimeWarning, stacklevel=3)


def rocket_features(parameters, x, threads=None):
    """float32 (n, n_features) MiniRocket features of windows (n, n_inputs > 1, n_points) by aeon's numba transform."""

    import numba
    from aeon.transformations.collection.convolution_based import MiniRocket
    from aeon.transformations.collection.convolution_based._minirocket import _static_transform_multi

    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[1] < 2:
        raise ValueError(f"expected windows (n, channels > 1, points), got shape {x.shape}")
    previous = numba.get_num_threads()
    numba.set_num_threads(max(1, min(threads or THREADS, numba.config.NUMBA_NUM_THREADS)))
    try:
        return _static_transform_multi(x, parameters, MiniRocket._indices)
    finally:
        numba.set_num_threads(previous)


def fold_probability(model, x, chunk=2000, threads=None):
    """float32 (n,) probabilities of one fold model, `chunk` windows at a time to bound memory."""

    mean, scale = model.mean.astype(np.float32), model.scale.astype(np.float32)
    out = np.empty(len(x), dtype=np.float32)
    for start in range(0, len(x), chunk):
        part = np.asarray(x[start:start + chunk], dtype=np.float32)
        features = rocket_features(model.parameters, part, threads)
        # as scikit-learn 1.8: scale in float32 ...
        features -= mean
        features /= scale
        # ... then the logistic function of a float64 decision
        decision = (features @ model.coef.T + model.intercept).reshape(-1)
        out[start:start + len(part)] = expit(decision)
    return out


def mean_probability(models, x, chunk=2000, threads=None):
    """float32 (n,) mean probability of the fold models."""

    probs = [fold_probability(model, x, chunk, threads) for model in models]
    return np.mean(probs, axis=0).astype(np.float32)


# ---------------------------------------------------------------- post-processing


def probabilities_to_events(prob, threshold, rate, first, gap_s=0.1, min_len_s=0.0, dilation_s=0.0, span=None):
    """

    Frames with probability > threshold as (start, end) recording seconds, post-processed by jump_events.postprocess.
    (rate, first) is the frame clock of prob (frame_clock).

    """

    intervals = mask_to_intervals(np.asarray(prob) > threshold, rate, first)
    return jump_events.postprocess(intervals, gap_s=gap_s, min_len_s=min_len_s, dilation_s=dilation_s, span=span)


def drop_spread(events, prob, spread, rate, first, max_spread=None):
    """Events whose channel spread at their probability peak is below max_spread (None: all events)."""

    if max_spread is None:
        return list(events)
    kept = []
    for start, end in events:
        a = min(max(0, int(round(start * rate - first))), len(prob) - 1)
        b = min(len(prob), max(a + 1, int(round(end * rate - first))))
        if spread[a + int(np.argmax(prob[a:b]))] < max_spread:
            kept.append((start, end))
    return kept


def post_events(prob, spread, rate, first, span, post):
    """Events of one recording from its frame probabilities with the post-processing settings `post`."""
    events = probabilities_to_events(prob, post['threshold'], rate, first, post['gap_s'], post['min_len_s'],
                                     post['dilation_s'], span)
    return drop_spread(events, prob, spread, rate, first, post.get('max_spread'))


def detect(view, threads=None):
    """Electrode jumps of one jump view as (start, end) recording seconds."""

    settings = load_settings()
    d = design()
    windows = recording_windows(view['data'], view['sfreq'], d)
    prob = mean_probability(models(), windows['x'], settings['chunk'], threads)
    rate, first = frame_clock(float(view['sfreq']), int(view['first_samp']), d)
    return post_events(prob, windows['spread'], rate, first, jump_events.view_span(view), settings['postprocessing'])
