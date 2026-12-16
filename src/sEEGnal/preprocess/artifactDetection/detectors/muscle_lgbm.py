# -*- coding: utf-8 -*-
"""

Muscle detector `lgbm`: LightGBM on sliding windows (muscle_lgbm_features), mean of the fold boosters, then
smoothing, hysteresis, gap filling and a minimum length. Settings and boosters (fold<k>.txt.gz) from
weights/muscle_lgbm/.

"""

import gzip
from functools import lru_cache

import numpy as np

from sEEGnal.preprocess.artifactDetection.detectors import muscle_events
from sEEGnal.preprocess.artifactDetection.detectors.intervals import drop_short, merge_close
from sEEGnal.preprocess.artifactDetection.detectors.views import check_rate
from sEEGnal.preprocess.artifactDetection.detectors import muscle_lgbm_features as features
from sEEGnal.preprocess.artifactDetection.detectors.weights import load_params, models_dir

NAME = 'muscle_lgbm'


@lru_cache(maxsize=None)
def load_settings():
    """The shipped params.json of the detector (read once)."""
    return load_params(NAME)


@lru_cache(maxsize=None)
def load_boosters():
    """The fold boosters (read once)."""
    import lightgbm as lgb

    folder = models_dir(NAME)
    boosters = []
    for fold in load_settings()['folds']:
        with gzip.open(folder / fold['file'], 'rt') as fh:
            boosters.append(lgb.Booster(model_str=fh.read()))
    return tuple(boosters)


def smooth(prob, windows):
    """Centred moving average over an odd number of windows (shorter at the edges); 1 = unchanged."""
    if windows <= 1:
        return np.asarray(prob, dtype=float)
    if windows % 2 == 0:
        raise ValueError("smoothing length must be odd")
    kernel = np.ones(windows)
    prob = np.asarray(prob, dtype=float)
    return np.convolve(prob, kernel, mode='same') / np.convolve(np.ones_like(prob), kernel, mode='same')


def windows_to_events(flags, starts, win, hop, first_samp, sfreq, cover='full'):
    """

    Flagged windows -> merged (start_s, end_s) in recording seconds. `starts`, `win` and `hop` are view samples;
    cover 'full' takes each window's whole span, 'centre' only the hop centred on its centre.

    """

    flagged = np.asarray(starts, dtype=float)[np.asarray(flags, bool)]
    if cover == 'full':
        a, b = flagged, flagged + win
    elif cover == 'centre':
        centre = flagged + win / 2
        a, b = centre - hop / 2, centre + hop / 2
    else:
        raise ValueError(f"unknown cover {cover!r}")
    return merge_close([((first_samp + s) / sfreq, (first_samp + e) / sfreq) for s, e in zip(a, b)], max_gap=1e-9)


def detect_events(prob, starts, win, hop, first_samp, sfreq, threshold, cover='full', smooth_windows=1, gap=0.0,
                  min_len=0.0, low=None):
    """

    Window probabilities -> sorted (start_s, end_s) in recording seconds. `gap` and `min_len` are seconds, `low` is
    the hysteresis threshold (None: off); the other arguments are as in windows_to_events.

    """

    prob = smooth(prob, smooth_windows)
    flags = prob >= threshold
    if low is not None and low < threshold:
        flags = muscle_events.hysteresis(flags, prob >= low)
    events = windows_to_events(flags, starts, win, hop, first_samp, sfreq, cover)
    return drop_short(merge_close(events, gap), min_len)


def window_probabilities(view):
    """(starts, prob): view sample of each window start and the mean fold-booster probability (float64) per window."""

    params = load_settings()
    check_rate(view['sfreq'], params['sfreq'], NAME)
    spec = params['features']
    starts, X = features.window_features(view, params['channels'], spec['window_samples'], spec['hop_samples'],
                                         bands=tuple(map(tuple, spec['bands'])), rule_band=tuple(spec['rule_band']))
    prob = np.mean([booster.predict(X, num_iteration=-1) for booster in load_boosters()], axis=0)
    return starts, prob


def detect(view):
    """Muscle events of one muscle view (views.build_view), as sorted (start_s, end_s) recording seconds."""

    params = load_settings()
    check_rate(view['sfreq'], params['sfreq'], NAME)
    spec, post = params['features'], params['postprocessing']
    if view['data'].shape[1] < spec['window_samples']:
        return []

    starts, prob = window_probabilities(view)
    low = muscle_events.low_threshold(post['threshold'], post['low_ratio'])
    return detect_events(prob, starts, spec['window_samples'], spec['hop_samples'], int(view['first_samp']),
                         float(view['sfreq']), post['threshold'], post['cover'], post['smooth'], post['gap'],
                         post['min_len'], low)
