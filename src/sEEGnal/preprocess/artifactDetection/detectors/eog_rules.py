# -*- coding: utf-8 -*-
"""EOG detector `rules` (no training): the frontal-mean amplitude rule of eog_signal, settings in params.json."""

from sEEGnal.preprocess.artifactDetection.detectors import eog_signal
from sEEGnal.preprocess.artifactDetection.detectors.weights import load_params

WEIGHTS = 'eog_rules'


def detect(view, params=None):
    """EOG events of one EOG view as (start_s, end_s) recording seconds; params None reads params.json."""

    params = load_params(WEIGHTS) if params is None else params
    return eog_signal.signal_events(view['data'], view['sfreq'], view['first_samp'], params)
