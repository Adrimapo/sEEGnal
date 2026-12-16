# -*- coding: utf-8 -*-
"""

Muscle detector `tcn`: the mean frame probability of the fold TCNs (muscle_tcn_model), smoothed and thresholded
with hysteresis, gap filling and a minimum length. Settings and models (fold<k>.pt) from weights/muscle_tcn/.

"""

from functools import lru_cache

import numpy as np
import torch

from sEEGnal.preprocess.artifactDetection.detectors import muscle_events
from sEEGnal.preprocess.artifactDetection.detectors.intervals import drop_short, mask_to_intervals, merge_close
from sEEGnal.preprocess.artifactDetection.detectors.views import check_rate
from sEEGnal.preprocess.artifactDetection.detectors import muscle_tcn_model as tcn_model
from sEEGnal.preprocess.artifactDetection.detectors.weights import load_params, models_dir

NAME = 'muscle_tcn'


@lru_cache(maxsize=None)
def load_settings():
    """The shipped params.json of the detector (read once)."""
    return load_params(NAME)


@lru_cache(maxsize=None)
def load_models():
    """The fold networks in eval mode, on CPU (built and loaded once)."""
    params = load_settings()
    folder = models_dir(NAME)
    models = []
    for fold in params['folds']:
        model = tcn_model.MuscleTCN(**params['model'])
        state = torch.load(folder / fold['file'], map_location='cpu', weights_only=True)
        model.load_state_dict(state)
        models.append(model.eval())
    return tuple(models)


def moving_average(prob, frames):
    """Centred moving average over `frames` frames (zero-padded at the edges); 0 or 1 = unchanged."""
    prob = np.asarray(prob, dtype=float)
    if frames <= 1:
        return prob
    return np.convolve(prob, np.ones(frames) / frames, mode='same')


def probs_to_events(prob, threshold, min_len, gap, first_samp, sfreq, frame=tcn_model.FRAME, low=None):
    """

    Frame probabilities -> sorted (start_s, end_s) in recording seconds. Frame j covers view samples
    [frame j, frame j + frame); `gap` and `min_len` are seconds; `low` is the hysteresis threshold (None: off).

    """

    prob = np.asarray(prob)
    mask = prob > threshold
    if low is not None and low < threshold:
        mask = muscle_events.hysteresis(mask, prob > low)
    intervals = mask_to_intervals(mask, sfreq / frame, first_samp / frame)
    return drop_short(merge_close(intervals, gap), min_len)


def frame_probabilities(view):
    """Mean fold-model probability per 20 ms frame of a muscle view (float32, n_samples // 10 values)."""

    params = load_settings()
    check_rate(view['sfreq'], params['sfreq'], NAME)
    x = tcn_model.model_input(view, params['channels'], **params['input'])
    return np.mean([tcn_model.predict(model, x) for model in load_models()], axis=0)


def detect(view):
    """Muscle events of one muscle view (views.build_view), as sorted (start_s, end_s) recording seconds."""

    params = load_settings()
    check_rate(view['sfreq'], params['sfreq'], NAME)
    n_samples = view['data'].shape[1]
    if n_samples // params['model']['frame'] == 0 or n_samples < tcn_model.highpass_min_samples(
            params['input']['order']):
        return []

    post = params['postprocessing']
    prob = moving_average(frame_probabilities(view), post['smooth'])
    return probs_to_events(prob, post['threshold'], post['min_len'], post['gap'], int(view['first_samp']),
                           float(view['sfreq']), frame=params['model']['frame'],
                           low=muscle_events.low_threshold(post['threshold'], post['low_ratio']))
