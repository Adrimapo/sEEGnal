# -*- coding: utf-8 -*-
"""

EOG detector `ica_rule` (no training): a 3-channel ICA (eog_ica) removes the most super-Gaussian component, then
the frontal-mean rule (eog_signal) runs on what is left. Settings in weights/eog_ica_rule/params.json; the ICA is
refitted on every call (several seconds per recording, nothing cached).

"""

from sEEGnal.preprocess.artifactDetection.detectors import eog_ica, eog_signal
from sEEGnal.preprocess.artifactDetection.detectors.weights import load_params

WEIGHTS = 'eog_ica_rule'


def detect(view, params=None):
    """EOG events of one EOG view as (start_s, end_s) recording seconds; params None reads params.json."""

    params = load_params(WEIGHTS) if params is None else params
    cleaned, _, _ = eog_ica.clean(view['data'], view['sfreq'], params['ica'])
    return eog_signal.signal_events(cleaned, view['sfreq'], view['first_samp'], params)
