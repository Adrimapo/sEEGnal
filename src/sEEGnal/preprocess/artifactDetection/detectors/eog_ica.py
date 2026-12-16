# -*- coding: utf-8 -*-
"""

The per-recording ICA of eog_ica_rule. The reference EOG labels were drawn after an ICA had removed the eye
components, so this repeats that step on the frontopolar channels and removes the component with the largest kurtosis
(blinks are sparse, super-Gaussian).

A model is a dict: unmixing (components x channels), mixing (its pseudo-inverse) and mean (per channel, of the
fitted segment), with x - mean = mixing @ sources.

"""

import mne
import numpy as np
from scipy.stats import kurtosis

CRITERIA = ('kurtosis',)


def fit_ica(data, sfreq, fit_seconds=150.0, random_state=97, max_iter=500):
    """Model of an extended infomax fitted, after PCA whitening, on the first fit_seconds (s) of data."""

    fit = np.asarray(data, dtype=float)[:, :int(round(fit_seconds * sfreq))]
    mean = fit.mean(axis=1)
    centred = fit - mean[:, np.newaxis]
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(centred))
    order = np.argsort(eigenvalues)[::-1]
    whitener = (eigenvectors[:, order] / np.sqrt(eigenvalues[order])).T
    weights = mne.preprocessing.infomax((whitener @ centred).T, extended=True, random_state=random_state,
                                        max_iter=max_iter, verbose=False)
    unmixing = weights @ whitener
    return {'unmixing': unmixing, 'mixing': np.linalg.pinv(unmixing), 'mean': mean}


def sources(model, data):
    """Component time courses (components x samples) of data (channels x samples)."""

    return model['unmixing'] @ (np.asarray(data, dtype=float) - model['mean'][:, np.newaxis])


def remove_components(model, data, exclude):
    """Data (float64, channels x samples) minus the back-projection of the `exclude` components."""

    data = np.asarray(data, dtype=float)
    exclude = list(exclude)
    if not exclude:
        return data.copy()
    return data - model['mixing'][:, exclude] @ sources(model, data)[exclude]


def choose_component(model, data, criterion='kurtosis'):
    """Index of the component to remove: the largest source kurtosis over the whole data."""

    if criterion not in CRITERIA:
        raise ValueError(f"Unknown criterion {criterion!r}; expected one of {CRITERIA}")
    return int(np.argmax(kurtosis(sources(model, data), axis=1)))


def clean(data, sfreq, settings):
    """

    Fit the ICA and remove the chosen component; `settings` is the 'ica' block of params.json.
    Returns (cleaned data, float64 channels x samples; model; removed component index).

    """

    if settings['criterion'] not in CRITERIA:
        raise ValueError(f"Unknown criterion {settings['criterion']!r}; expected one of {CRITERIA}")
    model = fit_ica(data, sfreq, fit_seconds=settings['fit_seconds'], random_state=settings['random_state'],
                    max_iter=settings['max_iter'])
    chosen = choose_component(model, data, settings['criterion'])
    return remove_components(model, data, [chosen]), model, chosen
